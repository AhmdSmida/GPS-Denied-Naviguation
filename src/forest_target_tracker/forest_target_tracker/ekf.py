"""6-state 3D Constant-Velocity EKF and Breadcrumb Queue in ENU `odom` frame."""

from collections import deque
from typing import List

import numpy as np


class TargetEKF3D:
    """State: [x, y, z, vx, vy, vz] in `odom` ENU frame."""

    def __init__(
        self,
        q_pos: float = 0.08,
        q_vel: float = 0.65,
        vz_damping_coasting: float = 0.85,
    ) -> None:
        """Initialize process noise std-devs (m/s, m/s^2) and coasting vertical damping."""
        self.q_pos = float(q_pos)
        self.q_vel = float(q_vel)
        self.vz_damping = float(vz_damping_coasting)
        self.x = np.zeros(6, dtype=np.float64)
        self.P = np.eye(6, dtype=np.float64)
        self.initialized = False

    def reset(self, pos: np.ndarray, init_pos_var: float = 0.25, init_vel_var: float = 1.5) -> None:
        """Seed the filter at a 3D position [x, y, z] with zero initial velocity."""
        self.x[:3] = np.asarray(pos, dtype=np.float64)
        self.x[3:] = 0.0
        self.P = np.diag([init_pos_var] * 3 + [init_vel_var] * 3)
        self.initialized = True

    @property
    def pos(self) -> np.ndarray:
        """Return a copy of the estimated 3D position [x, y, z] (m) in `odom`."""
        return self.x[:3].copy()

    @property
    def vel(self) -> np.ndarray:
        """Return a copy of the estimated 3D velocity [vx, vy, vz] (m/s) in `odom`."""
        return self.x[3:].copy()

    def pos_cov_trace(self) -> float:
        """Return total position uncertainty (sum of diagonal variances, m^2)."""
        return float(np.trace(self.P[:3, :3]))

    def predict(self, dt: float, coasting: bool = False) -> None:
        """Propagate state and covariance forward by dt seconds.

        When ``coasting=True`` (no visual measurement), vertical and horizontal
        velocities decay gently so the estimate does not overshoot behind trunks.
        """
        if not self.initialized or dt <= 0.0:
            return
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt
        if coasting:
            # Humans stay near the ground plane; gently damp vertical velocity during occlusion
            F[5, 5] = self.vz_damping ** (dt * 10.0)
            # Mildly damp horizontal velocity over long occlusions to avoid overshooting behind trees
            F[3, 3] = 0.96 ** (dt * 5.0)
            F[4, 4] = 0.96 ** (dt * 5.0)

        self.x = F @ self.x
        Q = np.diag([
            (self.q_pos * dt) ** 2,
            (self.q_pos * dt) ** 2,
            (self.q_pos * 0.5 * dt) ** 2,
            (self.q_vel * dt) ** 2,
            (self.q_vel * dt) ** 2,
            (self.q_vel * 0.3 * dt) ** 2,
        ])
        self.P = F @ self.P @ F.T + Q

    def mahalanobis_sq(self, z_pos: np.ndarray, std_m: float = 0.25) -> float:
        """Compute squared Mahalanobis gating distance for a candidate 3D detection."""
        if not self.initialized:
            return 0.0
        H = np.zeros((3, 6), dtype=np.float64)
        H[:3, :3] = np.eye(3)
        R = np.eye(3) * (std_m ** 2)
        S = H @ self.P @ H.T + R
        y = np.asarray(z_pos, dtype=np.float64) - self.x[:3]
        try:
            return float(y.T @ np.linalg.inv(S) @ y)
        except np.linalg.LinAlgError:
            return float(np.dot(y, y) / max(std_m ** 2, 1e-4))

    def update(self, z_pos: np.ndarray, std_m: float = 0.18) -> None:
        """Correct state using a 3D position measurement with Joseph-form covariance."""
        z = np.asarray(z_pos, dtype=np.float64)
        if not self.initialized:
            self.reset(z)
            return
        H = np.zeros((3, 6), dtype=np.float64)
        H[:3, :3] = np.eye(3)
        R = np.diag([std_m ** 2, std_m ** 2, (std_m * 1.3) ** 2])
        y = z - H @ self.x
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T
        # Clamp unrealistic velocity spikes
        h_spd = float(np.hypot(self.x[3], self.x[4]))
        if h_spd > 2.8:
            scale = 2.8 / h_spd
            self.x[3] *= scale
            self.x[4] *= scale


class BreadcrumbQueue:
    """Stores verified collision-free ground points walked by the human target."""

    def __init__(self, spacing_m: float = 0.50, max_len: int = 80) -> None:
        self.spacing_m = float(spacing_m)
        self._pts: deque[np.ndarray] = deque(maxlen=max_len)

    @property
    def points(self) -> List[np.ndarray]:
        return list(self._pts)

    def clear(self) -> None:
        self._pts.clear()

    def push(self, pos: np.ndarray) -> bool:
        """Append ``pos`` if it is at least ``spacing_m`` horizontally from the last entry."""
        p = np.asarray(pos, dtype=np.float64).copy()
        if not self._pts:
            self._pts.append(p)
            return True
        if float(np.linalg.norm(p[:2] - self._pts[-1][:2])) >= self.spacing_m:
            self._pts.append(p)
            return True
        return False

    def motion_direction(self, fallback: np.ndarray = np.array([1.0, 0.0])) -> np.ndarray:
        """Estimate unit 2D travel direction from up to the last 5 breadcrumb points."""
        if len(self._pts) < 2:
            return fallback.copy()
        start = self._pts[max(0, len(self._pts) - 5)][:2]
        end = self._pts[-1][:2]
        d = end - start
        n = float(np.linalg.norm(d))
        if n < 0.25:
            return fallback.copy()
        return d / n
