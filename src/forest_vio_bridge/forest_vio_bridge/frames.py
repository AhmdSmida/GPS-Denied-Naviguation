"""Strict REP-103 (ENU/FLU) <-> PX4 uORB (NED/FRD) coordinate frame conversions.

Conventions:
  - ROS / Gazebo world frame: ENU (x=East, y=North, z=Up), quaternion [x, y, z, w]
  - ROS / Gazebo body frame:  FLU (x=Forward, y=Left, z=Up)
  - PX4 world frame:          NED (x=North, y=East, z=Down), quaternion [w, x, y, z]
  - PX4 body frame:           FRD (x=Forward, y=Right, z=Down)
"""

import math
import numpy as np


def _quat_mul_xyzw(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """Multiply two Hamilton quaternions in [x, y, z, w] order (q1 ⊗ q2)."""
    x1, y1, z1, w1 = q1
    x2, y2, z2, w2 = q2
    return np.array([
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
    ], dtype=np.float64)


def _quat_norm(q: np.ndarray) -> np.ndarray:
    """Normalize a quaternion [x, y, z, w], returning identity if degenerate."""
    n = np.linalg.norm(q)
    return q / n if n > 1e-12 else np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)


# Fixed rotation matrices/quaternions (xyzw)
# R_NED_from_ENU: [x_N, y_E, z_D] = [y_E, x_N, -z_U]
_Q_NED_ENU = np.array([math.sqrt(0.5), math.sqrt(0.5), 0.0, 0.0], dtype=np.float64)
# R_FLU_from_FRD (self-inverse): 180 deg around X
_Q_FLU_FRD = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)


def enu_pos_to_ned(p_enu: np.ndarray) -> np.ndarray:
    """Convert [x_E, y_N, z_U] -> [x_N, y_E, z_D]."""
    return np.array([p_enu[1], p_enu[0], -p_enu[2]], dtype=np.float64)


def ned_pos_to_enu(p_ned: np.ndarray) -> np.ndarray:
    """Convert [x_N, y_E, z_D] -> [x_E, y_N, z_U]."""
    return np.array([p_ned[1], p_ned[0], -p_ned[2]], dtype=np.float64)


def frd_vec_to_flu(v_frd: np.ndarray) -> np.ndarray:
    """Convert body vector FRD [x_F, y_R, z_D] -> FLU [x_F, y_L, z_U]."""
    return np.array([v_frd[0], -v_frd[1], -v_frd[2]], dtype=np.float64)


def flu_vec_to_frd(v_flu: np.ndarray) -> np.ndarray:
    """Convert body vector FLU [x_F, y_L, z_U] -> FRD [x_F, y_R, z_D]."""
    return np.array([v_flu[0], -v_flu[1], -v_flu[2]], dtype=np.float64)


def wrap_pi(angle: float) -> float:
    """Wrap an angle in radians into the principal interval [-pi, pi]."""
    return math.atan2(math.sin(angle), math.cos(angle))


def enu_yaw_to_ned(yaw_enu: float) -> float:
    """ENU yaw (CCW from East) -> PX4 NED yaw (CW from North)."""
    return wrap_pi(math.pi / 2.0 - yaw_enu)


def ned_yaw_to_enu(yaw_ned: float) -> float:
    """PX4 NED yaw (CW from North) -> ENU yaw (CCW from East)."""
    return wrap_pi(math.pi / 2.0 - yaw_ned)


def enu_quat_to_ned(q_enu_xyzw: np.ndarray) -> np.ndarray:
    """Convert orientation q_{ENU<-FLU} [x,y,z,w] -> PX4 q_{NED<-FRD} [w,x,y,z]."""
    q = _quat_norm(np.asarray(q_enu_xyzw, dtype=np.float64))
    q_ned_frd_xyzw = _quat_norm(_quat_mul_xyzw(_quat_mul_xyzw(_Q_NED_ENU, q), _Q_FLU_FRD))
    return np.array([q_ned_frd_xyzw[3], q_ned_frd_xyzw[0], q_ned_frd_xyzw[1], q_ned_frd_xyzw[2]], dtype=np.float64)


def ned_quat_to_enu(q_ned_wxyz: np.ndarray) -> np.ndarray:
    """Convert PX4 orientation q_{NED<-FRD} [w,x,y,z] -> ROS q_{ENU<-FLU} [x,y,z,w]."""
    qw, qx, qy, qz = q_ned_wxyz
    q_xyzw = _quat_norm(np.array([qx, qy, qz, qw], dtype=np.float64))
    # Both _Q_NED_ENU and _Q_FLU_FRD are self-inverse (180-deg rotations)
    return _quat_norm(_quat_mul_xyzw(_quat_mul_xyzw(_Q_NED_ENU, q_xyzw), _Q_FLU_FRD))


def quat_to_euler_xyz(q_xyzw: np.ndarray):
    """Convert quaternion [x, y, z, w] to (roll, pitch, yaw) radians."""
    x, y, z, w = q_xyzw
    sinr = 2.0 * (w * x + y * z)
    cosr = 1.0 - 2.0 * (x * x + y * y)
    roll = math.atan2(sinr, cosr)

    sinp = 2.0 * (w * y - z * x)
    pitch = math.asin(max(-1.0, min(1.0, sinp)))

    siny = 2.0 * (w * z + x * y)
    cosy = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.atan2(siny, cosy)
    return roll, pitch, yaw


def euler_xyz_to_quat_xyzw(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Convert intrinsic ZYX Euler angles (roll, pitch, yaw in rad) to [x, y, z, w]."""
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
    return np.array([
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
        cr * cp * cy + sr * sp * sy,
    ], dtype=np.float64)
