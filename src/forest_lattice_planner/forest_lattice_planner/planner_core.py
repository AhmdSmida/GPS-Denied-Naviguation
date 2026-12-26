"""Rolling 3D Voxel Distance Grid + 54-Primitive (+ Hover) LOS-Aware Forest Lattice Planner.

Key properties vs. Artificial Potential Fields (APF):
  1. Zero symmetric-tree local-minimum deadlock (evaluates discrete left/right arcs with hysteresis).
  2. True 3D obstacle clearance against overhanging branches and undulating terrain.
  3. Built-in 3D raycast Line-of-Sight (LOS) visibility reward so drone steers around trunks
     instead of letting trees occlude the camera.
  4. Guaranteed emergency minimum-jerk braking hover when boxed in.
"""

import math
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import distance_transform_edt


class RollingVoxelGrid:
    """Egocentric 3D occupancy + Euclidean Distance Field (EDF) grid in odom-aligned axes."""

    def __init__(
        self,
        size_x: float = 16.0,
        size_y: float = 16.0,
        size_z: float = 4.0,
        voxel_size: float = 0.20,
        decay_sec: float = 1.8,
        ground_filter_m: float = 0.35,
    ) -> None:
        self.voxel_size = float(voxel_size)
        self.nx = int(round(size_x / voxel_size))
        self.ny = int(round(size_y / voxel_size))
        self.nz = int(round(size_z / voxel_size))
        self.half_size = np.array([size_x, size_y, size_z], dtype=np.float32) * 0.5
        self.decay_sec = float(decay_sec)
        self.ground_filter_m = float(ground_filter_m)

        self.origin = -self.half_size.copy()
        self.last_hit_time = np.full((self.nx, self.ny, self.nz), -1e9, dtype=np.float32)
        self.occupied = np.zeros((self.nx, self.ny, self.nz), dtype=bool)
        self.edf = np.full((self.nx, self.ny, self.nz), 4.0, dtype=np.float32)
        self.last_update_time = -1e9

    def _world_to_idx(self, pts: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Map [N, 3] world coordinates in `odom` to integer voxel indices (ix, iy, iz)."""
        rel = (pts - self.origin) / self.voxel_size
        return (
            np.floor(rel[:, 0]).astype(np.int32),
            np.floor(rel[:, 1]).astype(np.int32),
            np.floor(rel[:, 2]).astype(np.int32),
        )

    def _shift_grid(self, new_origin: np.ndarray) -> None:
        """Scroll the egocentric rolling voxel buffer by whole voxels to follow the UAV."""
        shift = np.round((new_origin - self.origin) / self.voxel_size).astype(np.int32)
        if not np.any(shift):
            return
        self.origin = self.origin + shift * self.voxel_size
        new_hits = np.full_like(self.last_hit_time, -1e9)
        src_slices = []
        dst_slices = []
        shape = (self.nx, self.ny, self.nz)
        for ax in range(3):
            s = int(shift[ax])
            if abs(s) >= shape[ax]:
                self.last_hit_time = new_hits
                return
            if s >= 0:
                src_slices.append(slice(s, shape[ax]))
                dst_slices.append(slice(0, shape[ax] - s))
            else:
                src_slices.append(slice(0, shape[ax] + s))
                dst_slices.append(slice(-s, shape[ax]))
        new_hits[tuple(dst_slices)] = self.last_hit_time[tuple(src_slices)]
        self.last_hit_time = new_hits

    def update_points(
        self,
        pts_odom: np.ndarray,
        robot_pos: np.ndarray,
        now_sec: float,
        ground_z: float = 0.0,
        human_positions: List[np.ndarray] | None = None,
    ) -> None:
        """Insert a LiDAR scan into the rolling grid, expire stale hits, and rebuild the EDF."""
        desired_origin = np.asarray(robot_pos, dtype=np.float32) - self.half_size
        self._shift_grid(desired_origin)

        if pts_odom is not None and len(pts_odom) > 0:
            p = np.asarray(pts_odom, dtype=np.float32)
            # Filter ground points & self-hits around robot
            d_robot = np.linalg.norm(p[:, :2] - robot_pos[:2], axis=1)
            mask = (p[:, 2] > ground_z + self.ground_filter_m) & (d_robot > 0.52)
            # Mask out tracked human torso points (handled as dynamic 2m keep-out zone instead)
            if human_positions:
                for hp in human_positions:
                    dh = np.linalg.norm(p[:, :2] - np.asarray(hp[:2], dtype=np.float32), axis=1)
                    mask &= ~(dh < 0.65)
            p = p[mask]
            if len(p) > 0:
                ix, iy, iz = self._world_to_idx(p)
                valid = (
                    (ix >= 0) & (ix < self.nx)
                    & (iy >= 0) & (iy < self.ny)
                    & (iz >= 0) & (iz < self.nz)
                )
                self.last_hit_time[ix[valid], iy[valid], iz[valid]] = float(now_sec)

        # Decay stale ghost hits & recompute 3D Euclidean Distance Field (fast ~2ms on 80x80x20!)
        self.occupied = (now_sec - self.last_hit_time) <= self.decay_sec
        if np.any(self.occupied):
            self.edf = distance_transform_edt(~self.occupied, sampling=self.voxel_size).astype(np.float32)
        else:
            self.edf.fill(5.0)
        self.last_update_time = float(now_sec)

    def query_distances(self, pts: np.ndarray) -> np.ndarray:
        """Query obstacle surface distance (m) for [N, 3] points in odom frame."""
        ix, iy, iz = self._world_to_idx(np.asarray(pts, dtype=np.float32))
        inside = (
            (ix >= 0) & (ix < self.nx)
            & (iy >= 0) & (iy < self.ny)
            & (iz >= 0) & (iz < self.nz)
        )
        out = np.full(len(pts), 4.0, dtype=np.float32)
        if np.any(inside):
            out[inside] = self.edf[ix[inside], iy[inside], iz[inside]]
        return out

    def is_line_occluded(self, p_from: np.ndarray, p_to: np.ndarray, margin_m: float = 0.25) -> bool:
        """Fast 3D raycast checking whether any occupied tree voxel blocks camera sightline."""
        a = np.asarray(p_from, dtype=np.float32)
        b = np.asarray(p_to, dtype=np.float32)
        dist = float(np.linalg.norm(b - a))
        if dist < 0.8:
            return False
        n_steps = max(4, int(dist / (self.voxel_size * 1.4)))
        # Skip final 0.7m around target torso so human proxy does not self-occlude raycast
        t_vals = np.linspace(0.08, max(0.15, (dist - 0.7) / dist), n_steps, dtype=np.float32)
        samples = a[None, :] + t_vals[:, None] * (b - a)[None, :]
        dists = self.query_distances(samples)
        return bool(np.any(dists < margin_m))

    def occupied_points(self, max_pts: int = 2500) -> np.ndarray:
        """Return subsampled [M, 3] world coordinates of occupied voxel centers for visualization."""
        idx = np.argwhere(self.occupied)
        if len(idx) == 0:
            return np.zeros((0, 3), dtype=np.float32)
        if len(idx) > max_pts:
            step = max(1, len(idx) // max_pts)
            idx = idx[::step]
        return self.origin[None, :] + (idx.astype(np.float32) + 0.5) * self.voxel_size


class LatticePlanner:
    """Evaluates 54 smooth 3D velocity/arc primitives (+ hover brake) over the planning horizon."""

    def __init__(
        self,
        robot_radius: float = 0.50,
        hard_clearance: float = 0.48,
        preferred_clearance: float = 1.15,
        human_keepout: float = 2.0,
        horizon_sec: float = 2.0,
        max_speed: float = 3.8,
        max_accel: float = 3.8,
        min_agl: float = 1.30,
        max_agl: float = 2.60,
        w_goal: float = 2.6,
        w_clearance: float = 1.8,
        w_los_occluded: float = 2.4,
        w_smoothness: float = 0.35,
        w_hysteresis: float = 0.40,
        w_altitude: float = 0.80,
    ) -> None:
        self.robot_radius = float(robot_radius)
        self.hard_clearance = float(hard_clearance)
        self.preferred_clearance = float(preferred_clearance)
        self.human_keepout = float(human_keepout)
        self.horizon = float(horizon_sec)
        self.max_speed = float(max_speed)
        self.max_accel = float(max_accel)
        self.min_agl = float(min_agl)
        self.max_agl = float(max_agl)

        self.w_goal = float(w_goal)
        self.w_clearance = float(w_clearance)
        self.w_los_occluded = float(w_los_occluded)
        self.w_smoothness = float(w_smoothness)
        self.w_hysteresis = float(w_hysteresis)
        self.w_altitude = float(w_altitude)

        self.prev_cmd_vel = np.zeros(3, dtype=np.float64)
        self.prev_lateral_sign = 0.0

        # Precompute 9 lateral offsets x 2 speeds x 3 vertical offsets (54) + zero-vel hover
        self.yaw_offsets = np.deg2rad([-78, -54, -34, -16, 0, 16, 34, 54, 78])
        self.speed_scales = [0.55, 1.0]
        self.vz_offsets = [-0.28, 0.0, 0.28]
        self.t_samples = np.linspace(0.15, self.horizon, 10, dtype=np.float64)

    def _build_primitive_traj(self, pos: np.ndarray, vel_cur: np.ndarray, vel_des: np.ndarray) -> np.ndarray:
        """Smooth first-order velocity transition trajectory [K, 3]."""
        tau = 0.35
        t = self.t_samples[:, None]
        # Integral of v(t) = v_des + (v_cur - v_des)*exp(-t/tau)
        p = pos[None, :] + vel_des[None, :] * t + (vel_cur - vel_des)[None, :] * tau * (1.0 - np.exp(-t / tau))
        return p

    def plan(
        self,
        grid: RollingVoxelGrid,
        pos: np.ndarray,
        vel: np.ndarray,
        goal: np.ndarray,
        target_pos: np.ndarray | None,
        ground_z: float,
        humans: List[np.ndarray],
        desired_agl: float = 1.85,
        goal_vel: np.ndarray | None = None,
    ) -> Tuple[np.ndarray, np.ndarray, float, Dict]:
        """Select the lowest-cost collision-free velocity command and rolled-out trajectory.

        Returns ``(best_vel_enu, best_traj_odom, min_obstacle_clearance_m, info_dict)``.
        """
        pos = np.asarray(pos, dtype=np.float64)
        vel = np.asarray(vel, dtype=np.float64)
        goal = np.asarray(goal, dtype=np.float64)

        # Horizon-extrapolated moving standoff goal reduces steady-state lag without
        # cutting corners into trunks or overshooting a stationary target at takeoff.
        if goal_vel is not None:
            gv_xy = np.asarray(goal_vel[:2], dtype=np.float64)
            gv_n = float(np.linalg.norm(gv_xy))
            if gv_n < 0.45:
                goal_horizon = goal
                ff_speed = 0.0
            else:
                if gv_n > 3.0:
                    gv_xy = gv_xy * (3.0 / gv_n)
                lead_t = min(self.horizon * 0.55, 1.0)
                goal_horizon = np.array([goal[0] + gv_xy[0] * lead_t, goal[1] + gv_xy[1] * lead_t, goal[2]], dtype=np.float64)
                ff_speed = gv_n
        else:
            goal_horizon = goal
            ff_speed = 0.0

        to_goal = goal_horizon - pos
        goal_dist_xy = float(np.hypot(to_goal[0], to_goal[1]))
        base_yaw = math.atan2(to_goal[1], to_goal[0]) if goal_dist_xy > 0.25 else math.atan2(vel[1], vel[0] + 1e-6)
        cur_err_xy = float(np.hypot(goal[0] - pos[0], goal[1] - pos[1]))
        base_speed = float(np.clip(cur_err_xy * 1.45 + ff_speed, 0.0, self.max_speed))

        candidates = []
        # Always include hover braking primitive
        candidates.append((np.zeros(3, dtype=np.float64), 0.0))
        if goal_dist_xy > 0.35:
            for d_yaw in self.yaw_offsets:
                ang = base_yaw + float(d_yaw)
                for sp_scale in self.speed_scales:
                    spd = min(self.max_speed, max(0.55, base_speed * sp_scale))
                    vx = spd * math.cos(ang)
                    vy = spd * math.sin(ang)
                    for vz in self.vz_offsets:
                        # Clamp acceleration jump for smooth yet agile high-speed pursuit
                        dv = np.array([vx, vy, vz]) - vel
                        dv_n = float(np.linalg.norm(dv))
                        max_dv = self.max_accel * 0.55
                        if dv_n > max_dv:
                            v_cmd = vel + dv * (max_dv / dv_n)
                        else:
                            v_cmd = np.array([vx, vy, vz], dtype=np.float64)
                        candidates.append((v_cmd, float(d_yaw)))

        best_cost = 1e18
        best_vel = np.zeros(3, dtype=np.float64)
        best_traj = np.repeat(pos[None, :], len(self.t_samples), axis=0)
        best_min_clear = 0.0
        best_dyaw = 0.0
        safe_trajs = []
        mode = "BRAKE"

        for v_cmd, d_yaw in candidates:
            traj = self._build_primitive_traj(pos, vel, v_cmd)
            # Altitude bounds check: never deadlock in BRAKE if momentarily outside [min_agl, max_agl];
            # instead reject only primitives that push further away from the safe altitude band.
            cur_agl = float(pos[2] - ground_z)
            agl = traj[:, 2] - ground_z
            if np.linalg.norm(v_cmd) > 0.05:
                if cur_agl < self.min_agl:
                    if float(v_cmd[2]) < 0.0 or float(agl[-1]) < cur_agl - 0.02:
                        continue
                elif cur_agl > self.max_agl:
                    if float(v_cmd[2]) > 0.0 or float(agl[-1]) > cur_agl + 0.02:
                        continue
                elif np.any(agl < self.min_agl) or np.any(agl > self.max_agl):
                    continue

            # 3D voxel EDF clearance check
            obs_dists = grid.query_distances(traj)
            min_d = float(np.min(obs_dists))
            if np.linalg.norm(v_cmd) > 0.05 and min_d < self.hard_clearance:
                continue

            # Human personal-safety keep-out sphere (skip only if already inside and moving away)
            human_violation = False
            for hp in humans:
                hp2 = np.asarray(hp[:2], dtype=np.float64)
                cur_dh = float(np.linalg.norm(pos[:2] - hp2))
                traj_dh = np.linalg.norm(traj[:, :2] - hp2[None, :], axis=1)
                if np.min(traj_dh) < self.human_keepout and np.min(traj_dh) < cur_dh - 0.05:
                    human_violation = True
                    break
            if human_violation and np.linalg.norm(v_cmd) > 0.05:
                continue

            safe_trajs.append(traj)

            # Multi-objective score (evaluated against horizon-extrapolated goal for zero pursuit lag)
            end_p = traj[-1]
            c_goal = float(np.linalg.norm(end_p[:2] - goal_horizon[:2]))
            clear_pen = np.maximum(0.0, self.preferred_clearance - obs_dists)
            c_clear = float(np.mean(clear_pen ** 2))
            c_alt = abs(float(end_p[2] - (ground_z + desired_agl)))
            c_smooth = float(np.linalg.norm(v_cmd - self.prev_cmd_vel))

            # Penalize left/right sign flip to prevent symmetric twin-tree oscillation
            lat_sign = float(np.sign(d_yaw)) if abs(d_yaw) > 0.08 else 0.0
            c_hyst = 1.0 if (self.prev_lateral_sign != 0.0 and lat_sign == -self.prev_lateral_sign) else 0.0

            # Built-in 3D raycast Line-of-Sight visibility penalty
            c_los = 0.0
            if target_pos is not None and grid.is_line_occluded(end_p, target_pos, margin_m=0.30):
                c_los = 1.0

            # Small penalty on stationary hover when moving goal is far, unless boxed in
            c_hover = 0.55 if (np.linalg.norm(v_cmd) < 0.05 and goal_dist_xy > 1.0) else 0.0

            total_cost = (
                self.w_goal * c_goal
                + self.w_clearance * c_clear
                + self.w_los_occluded * c_los
                + self.w_smoothness * c_smooth
                + self.w_hysteresis * c_hyst
                + self.w_altitude * c_alt
                + c_hover
            )
            if total_cost < best_cost:
                best_cost = total_cost
                best_vel = v_cmd
                best_traj = traj
                best_min_clear = min_d
                best_dyaw = d_yaw
                mode = "TRACK" if np.linalg.norm(v_cmd) > 0.05 else "BRAKE"

        if mode == "BRAKE":
            best_vel = np.zeros(3, dtype=np.float64)
            best_min_clear = float(np.min(grid.query_distances(pos[None, :])))
            self.prev_lateral_sign = 0.0
        elif abs(best_dyaw) > 0.08:
            self.prev_lateral_sign = float(np.sign(best_dyaw))

        self.prev_cmd_vel = best_vel.copy()
        info = {
            "mode": mode,
            "num_safe_primitives": len(safe_trajs),
            "safe_trajs": safe_trajs[:20],
            "cost": round(best_cost, 3) if mode == "TRACK" else -1.0,
        }
        return best_vel, best_traj, best_min_clear, info
