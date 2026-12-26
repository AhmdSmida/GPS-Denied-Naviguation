#!/usr/bin/env python3
"""PX4 External Vision & Offboard Control Interface Node.

Strict boundary between ROS 2 REP-103 (ENU/FLU) and PX4 uORB (NED/FRD):
  1. Tracks dynamic PX4 clock offset (px4_time_offset_us) from /fmu/out/vehicle_status.
  2. Converts PX4 /fmu/out/sensor_combined (FRD) -> /imu/data (FLU) for 3D ICP odometry & gimbal.
  3. Subscribes to /icp_odom (ENU nav_msgs/Odometry) and publishes 50 Hz
     /fmu/in/vehicle_visual_odometry (NED) with velocity & attitude propagation.
  4. Converts planner velocity+yaw_rate commands (/planner/cmd_vel_yaw, ENU) ->
     PX4 /fmu/in/trajectory_setpoint (NED) with explicit NaN position masks.
  5. Publishes /px4/state_ready (Bool) once EKF2 validates external vision fusion,
     and handles automatic arm + takeoff + offboard switch when requested.
  6. Publishes /px4/odom_enu (EKF2 local position converted to ENU) for monitoring.
"""

import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy

from std_msgs.msg import Bool, Float32
from sensor_msgs.msg import Imu, LaserScan
from nav_msgs.msg import Odometry
from geometry_msgs.msg import TransformStamped, TwistStamped
import tf2_ros
from px4_msgs.msg import (
    OffboardControlMode,
    TrajectorySetpoint,
    VehicleCommand,
    VehicleLocalPosition,
    VehicleOdometry,
    VehicleStatus,
    SensorCombined,
)

from forest_vio_bridge.frames import (
    enu_pos_to_ned,
    enu_quat_to_ned,
    enu_yaw_to_ned,
    euler_xyz_to_quat_xyzw,
    frd_vec_to_flu,
    ned_pos_to_enu,
    ned_yaw_to_enu,
    ned_quat_to_enu,
    quat_to_euler_xyz,
    wrap_pi,
)


class PX4InterfaceNode(Node):
    """Translates frames/commands between ROS 2 ENU/FLU and PX4 NED/FRD at 50 Hz."""

    def __init__(self) -> None:
        super().__init__("px4_interface_node")

        self.declare_parameter("auto_arm_takeoff", True)
        self.declare_parameter("takeoff_alt_m", 1.85)
        self.declare_parameter("ev_pos_var", 0.02)
        self.declare_parameter("ev_vel_var", 0.05)
        self.declare_parameter("ev_ang_var", 0.03)
        self.declare_parameter("min_alt_agl_m", 1.30)
        self.declare_parameter("max_alt_agl_m", 2.60)
        self.declare_parameter("cmd_timeout_sec", 0.5)

        self.auto_arm = bool(self.get_parameter("auto_arm_takeoff").value)
        self.takeoff_alt_m = float(self.get_parameter("takeoff_alt_m").value)
        self.ev_pos_var = float(self.get_parameter("ev_pos_var").value)
        self.ev_vel_var = float(self.get_parameter("ev_vel_var").value)
        self.ev_ang_var = float(self.get_parameter("ev_ang_var").value)
        self.min_alt_agl = float(self.get_parameter("min_alt_agl_m").value)
        self.max_alt_agl = float(self.get_parameter("max_alt_agl_m").value)
        self.cmd_timeout = float(self.get_parameter("cmd_timeout_sec").value)

        # Dynamic clock synchronization offset (px4_us - ros_us)
        self.px4_time_offset_us: int | None = None

        # Latest sensor/state buffers
        self.latest_icp_odom: Odometry | None = None
        self.icp_odom_time_ns: int = 0
        self.latest_imu_quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self.initial_imu_yaw_enu: float | None = None
        self.latest_imu_gyro_flu = np.zeros(3, dtype=np.float64)
        self.latest_rng_m: float = 0.0

        # Fused world-anchored ENU pose (ICP XY/yaw + ToF-anchored Z + IMU roll/pitch)
        self.last_icp_z: float | None = None
        self.fused_pos_enu = np.array([0.0, 0.0, 0.24], dtype=np.float64)
        self.fused_yaw_enu = 0.0
        self.fused_vel_enu = np.zeros(3, dtype=np.float64)
        self.fused_quat_xyzw = np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float64)
        self._jump_candidate_xy: np.ndarray | None = None
        self._jump_confirm_count: int = 0

        self.ekf_xy_valid = False
        self.ekf_z_valid = False
        self.ekf_pos_enu = np.zeros(3, dtype=np.float64)
        self.ekf_vel_enu = np.zeros(3, dtype=np.float64)
        self.ekf_yaw_enu = 0.0
        self.nav_state = 0
        self.arming_state = 0

        # Command buffers from planner/tracker (ENU)
        self.planner_cmd_vel_enu = np.zeros(3, dtype=np.float64)
        self.planner_cmd_yaw_rate = 0.0
        self.planner_cmd_time_ns: int = 0
        self.failsafe_land = False

        # Mission lifecycle state: WAIT_EV -> PRE_OFFBOARD -> TAKEOFF -> ACTIVE -> LAND
        self.flight_phase = "WAIT_EV"
        self.phase_ticks = 0
        self.ev_ready_ticks = 0
        self.takeoff_start_enu = np.zeros(3, dtype=np.float64)
        self.takeoff_yaw_enu = 0.0
        self.ev_pub_count = 0

        px4_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
            history=HistoryPolicy.KEEP_LAST,
            depth=1,
        )
        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=5,
        )

        # Subscriptions from PX4
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status", self._status_cb, px4_qos)
        self.create_subscription(VehicleStatus, "/fmu/out/vehicle_status_v1", self._status_cb, px4_qos)
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position", self._local_pos_cb, px4_qos)
        self.create_subscription(VehicleLocalPosition, "/fmu/out/vehicle_local_position_v1", self._local_pos_cb, px4_qos)
        self.create_subscription(VehicleOdometry, "/fmu/out/vehicle_odometry", self._px4_odom_cb, px4_qos)
        self.create_subscription(SensorCombined, "/fmu/out/sensor_combined", self._sensor_combined_cb, sensor_qos)

        # Subscriptions from ROS 2 autonomy stack (ENU)
        self.create_subscription(Odometry, "/icp_odom", self._icp_odom_cb, 10)
        self.create_subscription(LaserScan, "/rangefinder/range", self._range_cb, sensor_qos)
        self.create_subscription(TwistStamped, "/planner/cmd_vel_yaw", self._cmd_cb, 10)
        self.create_subscription(Bool, "/target/failsafe_land", self._land_cb, 10)

        # Publishers to PX4
        self.ev_pub = self.create_publisher(VehicleOdometry, "/fmu/in/vehicle_visual_odometry", 10)
        self.offboard_pub = self.create_publisher(OffboardControlMode, "/fmu/in/offboard_control_mode", 10)
        self.setpoint_pub = self.create_publisher(TrajectorySetpoint, "/fmu/in/trajectory_setpoint", 10)
        self.cmd_pub = self.create_publisher(VehicleCommand, "/fmu/in/vehicle_command", 10)

        # Publishers to ROS 2 autonomy stack
        self.imu_pub = self.create_publisher(Imu, "/imu/data", 20)
        self.fused_odom_pub = self.create_publisher(Odometry, "/odom/fused", 20)
        self.ekf_odom_pub = self.create_publisher(Odometry, "/px4/odom_enu", 20)
        self.ready_pub = self.create_publisher(Bool, "/px4/state_ready", 10)
        self.agl_pub = self.create_publisher(Float32, "/px4/agl_m", 10)
        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)

        # 50 Hz loop for EV injection, fused TF/odom broadcast, offboard heartbeat, and flight phase machine
        self.create_timer(0.02, self._control_loop)
        self.get_logger().info("PX4 Interface Node initialized (strict ENU<->NED boundary, ToF+IMU+ICP fusion, EKF2 EV mode).")

    def _ros_now_us(self) -> int:
        return int(self.get_clock().now().nanoseconds // 1000)

    def _px4_timestamp_us(self) -> int:
        ros_us = self._ros_now_us()
        if self.px4_time_offset_us is None:
            return ros_us
        return max(0, ros_us + self.px4_time_offset_us)

    def _update_time_offset(self, px4_ts_us: int) -> None:
        """Track the smoothed clock offset (px4_us - ros_us) for uORB timestamp alignment."""
        if px4_ts_us <= 0:
            return
        sample_offset = int(px4_ts_us) - self._ros_now_us()
        if self.px4_time_offset_us is None:
            self.px4_time_offset_us = sample_offset
        else:
            # Smooth small jitter while tracking simulation pause/restart jumps
            if abs(sample_offset - self.px4_time_offset_us) > 500_000:
                self.px4_time_offset_us = sample_offset
            else:
                self.px4_time_offset_us = int(0.95 * self.px4_time_offset_us + 0.05 * sample_offset)

    def _status_cb(self, msg: VehicleStatus) -> None:
        self._update_time_offset(int(msg.timestamp))
        self.nav_state = int(msg.nav_state)
        self.arming_state = int(msg.arming_state)

    def _local_pos_cb(self, msg: VehicleLocalPosition) -> None:
        self._update_time_offset(int(msg.timestamp))
        self.ekf_xy_valid = bool(msg.xy_valid)
        self.ekf_z_valid = bool(msg.z_valid)
        self.ekf_pos_enu = ned_pos_to_enu(np.array([msg.x, msg.y, msg.z], dtype=np.float64))
        self.ekf_vel_enu = ned_pos_to_enu(np.array([msg.vx, msg.vy, msg.vz], dtype=np.float64))
        self.ekf_yaw_enu = ned_yaw_to_enu(float(msg.heading))

    def _px4_odom_cb(self, msg: VehicleOdometry) -> None:
        self._update_time_offset(int(msg.timestamp))
        q_enu = ned_quat_to_enu(np.array(msg.q, dtype=np.float64))
        self.latest_imu_quat_xyzw = q_enu
        _, _, yaw_enu = quat_to_euler_xyz(q_enu)
        if self.initial_imu_yaw_enu is None and math.isfinite(yaw_enu):
            self.initial_imu_yaw_enu = yaw_enu
        out = Odometry()
        out.header.stamp = self.get_clock().now().to_msg()
        out.header.frame_id = "odom"
        out.child_frame_id = "base_link"
        p_enu = ned_pos_to_enu(np.array(msg.position, dtype=np.float64))
        v_enu = ned_pos_to_enu(np.array(msg.velocity, dtype=np.float64))
        out.pose.pose.position.x, out.pose.pose.position.y, out.pose.pose.position.z = map(float, p_enu)
        out.pose.pose.orientation.x = float(q_enu[0])
        out.pose.pose.orientation.y = float(q_enu[1])
        out.pose.pose.orientation.z = float(q_enu[2])
        out.pose.pose.orientation.w = float(q_enu[3])
        out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.linear.z = map(float, v_enu)
        self.ekf_odom_pub.publish(out)

    def _sensor_combined_cb(self, msg: SensorCombined) -> None:
        self._update_time_offset(int(msg.timestamp))
        gyro_flu = frd_vec_to_flu(np.array(msg.gyro_rad, dtype=np.float64))
        acc_flu = frd_vec_to_flu(np.array(msg.accelerometer_m_s2, dtype=np.float64))
        self.latest_imu_gyro_flu = gyro_flu

        roll, pitch, yaw = quat_to_euler_xyz(self.latest_imu_quat_xyzw)
        yaw_rel = wrap_pi(yaw - (self.initial_imu_yaw_enu or 0.0))
        q_rel = euler_xyz_to_quat_xyzw(roll, pitch, yaw_rel)

        imu = Imu()
        imu.header.stamp = self.get_clock().now().to_msg()
        imu.header.frame_id = "base_link"
        imu.orientation.x = float(q_rel[0])
        imu.orientation.y = float(q_rel[1])
        imu.orientation.z = float(q_rel[2])
        imu.orientation.w = float(q_rel[3])
        imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z = map(float, gyro_flu)
        imu.linear_acceleration.x, imu.linear_acceleration.y, imu.linear_acceleration.z = map(float, acc_flu)
        imu.orientation_covariance[0] = 0.005
        imu.orientation_covariance[4] = 0.005
        imu.orientation_covariance[8] = 0.005
        self.imu_pub.publish(imu)

    def _icp_odom_cb(self, msg: Odometry) -> None:
        """Validate LiDAR ICP pose, guard against jumps, and fuse Z with tilt-compensated ToF."""
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        if not (math.isfinite(p.x) and math.isfinite(p.y) and math.isfinite(p.z)):
            return
        # Reject null/lost ICP frames (q=[0,0,0,0] or huge covariance) so odom never snaps to (0,0,0)
        q_norm = math.sqrt(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w)
        if q_norm < 0.5 or not math.isfinite(q_norm):
            return
        cov0 = float(msg.pose.covariance[0])
        if math.isfinite(cov0) and cov0 > 100.0:
            return
        # Physical jump guard: reject single-frame >2.0 m glitches, but re-sync cleanly
        # if 5 consecutive valid ICP messages agree (drone moved during a brief dropout).
        if self.last_icp_z is not None:
            pxy = np.array([float(p.x), float(p.y)], dtype=np.float64)
            jump_xy = float(np.linalg.norm(pxy - self.fused_pos_enu[:2]))
            if jump_xy > 2.0:
                if self._jump_candidate_xy is not None and float(np.linalg.norm(pxy - self._jump_candidate_xy)) < 0.8:
                    self._jump_confirm_count += 1
                    self._jump_candidate_xy = 0.5 * self._jump_candidate_xy + 0.5 * pxy
                else:
                    self._jump_candidate_xy = pxy
                    self._jump_confirm_count = 1
                if self._jump_confirm_count < 5:
                    if self._jump_confirm_count == 1:
                        self.get_logger().warn(f"Rejected ICP jump of {jump_xy:.2f} m (prev={self.fused_pos_enu[:2].round(2)}, got=({p.x:.2f},{p.y:.2f}))")
                    return
                self.get_logger().warn(
                    f"Re-synced ICP pose after {self._jump_confirm_count} consistent frames: "
                    f"{self.fused_pos_enu[:2].round(2)} -> ({p.x:.2f},{p.y:.2f})"
                )
            self._jump_candidate_xy = None
            self._jump_confirm_count = 0

        self.latest_icp_odom = msg
        self.icp_odom_time_ns = self.get_clock().now().nanoseconds

        _, _, icp_yaw = quat_to_euler_xyz([q.x, q.y, q.z, q.w])
        roll_imu, pitch_imu, _ = quat_to_euler_xyz(self.latest_imu_quat_xyzw)

        # Propagate Z with ICP delta and anchor to tilt-compensated downward ToF rangefinder
        if self.last_icp_z is None:
            self.last_icp_z = float(p.z)
            self.fused_pos_enu[2] = 0.24
        else:
            dz = float(p.z) - self.last_icp_z
            self.last_icp_z = float(p.z)
            self.fused_pos_enu[2] += float(np.clip(dz, -0.35, 0.35))

        if 0.08 < self.latest_rng_m < 8.0:
            cos_tilt = max(0.5, math.cos(roll_imu) * math.cos(pitch_imu))
            z_tof = 0.06 + self.latest_rng_m * cos_tilt
            if abs(z_tof - self.fused_pos_enu[2]) < 0.45 or self.fused_pos_enu[2] < 0.45:
                self.fused_pos_enu[2] = 0.82 * self.fused_pos_enu[2] + 0.18 * z_tof
            else:
                self.fused_pos_enu[2] = 0.97 * self.fused_pos_enu[2] + 0.03 * z_tof

        self.fused_pos_enu[0] = float(p.x)
        self.fused_pos_enu[1] = float(p.y)
        self.fused_yaw_enu = float(icp_yaw)
        self.fused_quat_xyzw = euler_xyz_to_quat_xyzw(roll_imu, pitch_imu, icp_yaw)

        # World-frame ENU linear velocity
        if self.ekf_xy_valid:
            self.fused_vel_enu = self.ekf_vel_enu.copy()
        else:
            vb = msg.twist.twist.linear
            c, s = math.cos(icp_yaw), math.sin(icp_yaw)
            self.fused_vel_enu = np.array(
                [vb.x * c - vb.y * s, vb.x * s + vb.y * c, float(vb.z)], dtype=np.float64
            )

    def _publish_fused_odom_and_tf(self) -> None:
        """Publish the fused ENU pose on /odom/fused and broadcast odom -> base_link TF."""
        if self.latest_icp_odom is None:
            return
        stamp = self.get_clock().now().to_msg()
        roll_imu, pitch_imu, _ = quat_to_euler_xyz(self.latest_imu_quat_xyzw)
        q_fused = euler_xyz_to_quat_xyzw(roll_imu, pitch_imu, self.fused_yaw_enu)
        self.fused_quat_xyzw = q_fused

        odom = Odometry()
        odom.header.stamp = stamp
        odom.header.frame_id = "odom"
        odom.child_frame_id = "base_link"
        odom.pose.pose.position.x = float(self.fused_pos_enu[0])
        odom.pose.pose.position.y = float(self.fused_pos_enu[1])
        odom.pose.pose.position.z = float(self.fused_pos_enu[2])
        odom.pose.pose.orientation.x = float(q_fused[0])
        odom.pose.pose.orientation.y = float(q_fused[1])
        odom.pose.pose.orientation.z = float(q_fused[2])
        odom.pose.pose.orientation.w = float(q_fused[3])
        v = self.ekf_vel_enu if self.ekf_xy_valid else self.fused_vel_enu
        odom.twist.twist.linear.x = float(v[0])
        odom.twist.twist.linear.y = float(v[1])
        odom.twist.twist.linear.z = float(v[2])
        odom.twist.twist.angular.x = float(self.latest_imu_gyro_flu[0])
        odom.twist.twist.angular.y = float(self.latest_imu_gyro_flu[1])
        odom.twist.twist.angular.z = float(self.latest_imu_gyro_flu[2])
        self.fused_odom_pub.publish(odom)

        tf_msg = TransformStamped()
        tf_msg.header.stamp = stamp
        tf_msg.header.frame_id = "odom"
        tf_msg.child_frame_id = "base_link"
        tf_msg.transform.translation.x = float(self.fused_pos_enu[0])
        tf_msg.transform.translation.y = float(self.fused_pos_enu[1])
        tf_msg.transform.translation.z = float(self.fused_pos_enu[2])
        tf_msg.transform.rotation.x = float(q_fused[0])
        tf_msg.transform.rotation.y = float(q_fused[1])
        tf_msg.transform.rotation.z = float(q_fused[2])
        tf_msg.transform.rotation.w = float(q_fused[3])
        self.tf_broadcaster.sendTransform(tf_msg)

    def _range_cb(self, msg: LaserScan) -> None:
        if len(msg.ranges) == 0:
            return
        r = float(msg.ranges[0])
        if math.isfinite(r) and 0.05 < r < 14.5:
            self.latest_rng_m = r
            m = Float32()
            m.data = self.latest_rng_m
            self.agl_pub.publish(m)

    def _cmd_cb(self, msg: TwistStamped) -> None:
        self.planner_cmd_vel_enu = np.array(
            [msg.twist.linear.x, msg.twist.linear.y, msg.twist.linear.z], dtype=np.float64
        )
        self.planner_cmd_yaw_rate = float(msg.twist.angular.z)
        self.planner_cmd_time_ns = self.get_clock().now().nanoseconds

    def _land_cb(self, msg: Bool) -> None:
        if msg.data:
            self.failsafe_land = True

    def _publish_vehicle_cmd(self, command: int, p1: float = 0.0, p2: float = 0.0) -> None:
        """Send a MAVLink-style VehicleCommand (e.g., arm, offboard mode, land) to PX4."""
        vc = VehicleCommand()
        vc.timestamp = self._px4_timestamp_us()
        vc.command = int(command)
        vc.param1 = float(p1)
        vc.param2 = float(p2)
        vc.target_system = 1
        vc.target_component = 1
        vc.source_system = 1
        vc.source_component = 1
        vc.from_external = True
        self.cmd_pub.publish(vc)

    def _publish_ev_odometry(self) -> None:
        """Convert latest fused ENU pose (ICP XY/yaw + ToF-anchored Z) -> PX4 NED VehicleOdometry."""
        if self.latest_icp_odom is None:
            return
        ts = self._px4_timestamp_us()
        ev = VehicleOdometry()
        ev.timestamp = ts
        ev.timestamp_sample = ts
        ev.pose_frame = VehicleOdometry.POSE_FRAME_NED
        ev.velocity_frame = VehicleOdometry.VELOCITY_FRAME_UNKNOWN

        p_ned = enu_pos_to_ned(self.fused_pos_enu)
        age_s = (self.get_clock().now().nanoseconds - self.icp_odom_time_ns) * 1e-9
        inflate = 1.0 if age_s < 0.25 else min(20.0, 1.0 + 10.0 * age_s)

        ev.position = [float(p_ned[0]), float(p_ned[1]), float(p_ned[2])]
        ev.q = [math.nan, math.nan, math.nan, math.nan]
        ev.velocity = [math.nan, math.nan, math.nan]
        ev.angular_velocity = [math.nan, math.nan, math.nan]
        ev.position_variance = [self.ev_pos_var * inflate] * 3
        ev.orientation_variance = [math.nan, math.nan, math.nan]
        ev.velocity_variance = [math.nan, math.nan, math.nan]
        self.ev_pub.publish(ev)
        self.ev_pub_count += 1

    def _publish_offboard_velocity(self, vel_enu: np.ndarray, yaw_rate_enu: float) -> None:
        """Send strictly velocity-masked TrajectorySetpoint (position = [NaN, NaN, NaN])."""
        ts = self._px4_timestamp_us()
        hb = OffboardControlMode()
        hb.timestamp = ts
        hb.position = False
        hb.velocity = True
        hb.acceleration = False
        hb.attitude = False
        hb.body_rate = False
        self.offboard_pub.publish(hb)

        vel_ned = enu_pos_to_ned(vel_enu)
        sp = TrajectorySetpoint()
        sp.timestamp = ts
        sp.position = [math.nan, math.nan, math.nan]
        sp.velocity = [float(vel_ned[0]), float(vel_ned[1]), float(vel_ned[2])]
        sp.acceleration = [math.nan, math.nan, math.nan]
        sp.yaw = math.nan
        # ENU CCW (+Z up) yaw rate -> NED CW (+Z down) yaw rate is negated
        sp.yawspeed = float(-yaw_rate_enu)
        self.setpoint_pub.publish(sp)

    def _publish_offboard_position(self, pos_enu: np.ndarray, yaw_enu: float) -> None:
        """Send a position-masked TrajectorySetpoint (used during pre-offboard and takeoff)."""
        ts = self._px4_timestamp_us()
        hb = OffboardControlMode()
        hb.timestamp = ts
        hb.position = True
        hb.velocity = False
        hb.acceleration = False
        hb.attitude = False
        hb.body_rate = False
        self.offboard_pub.publish(hb)

        pos_ned = enu_pos_to_ned(pos_enu)
        sp = TrajectorySetpoint()
        sp.timestamp = ts
        sp.position = [float(pos_ned[0]), float(pos_ned[1]), float(pos_ned[2])]
        sp.velocity = [math.nan, math.nan, math.nan]
        sp.acceleration = [math.nan, math.nan, math.nan]
        sp.yaw = float(enu_yaw_to_ned(yaw_enu))
        sp.yawspeed = math.nan
        self.setpoint_pub.publish(sp)

    def _control_loop(self) -> None:
        """50 Hz main loop: broadcast odom/TF, inject EV into PX4, and step the flight FSM."""
        self._publish_fused_odom_and_tf()
        self._publish_ev_odometry()
        self.phase_ticks += 1

        now_ns = self.get_clock().now().nanoseconds
        ready = Bool()
        ready.data = (self.flight_phase == "ACTIVE")
        self.ready_pub.publish(ready)

        if self.failsafe_land and self.flight_phase in ("TAKEOFF", "ACTIVE"):
            self.flight_phase = "LAND"
            self._publish_vehicle_cmd(VehicleCommand.VEHICLE_CMD_NAV_LAND)
            self.get_logger().warn("Failsafe landing triggered!")

        if self.flight_phase == "WAIT_EV":
            self._publish_offboard_velocity(np.zeros(3), 0.0)
            if self.ev_pub_count >= 100 and self.ekf_xy_valid and self.ekf_z_valid and self.latest_icp_odom is not None:
                self.ev_ready_ticks += 1
                if self.ev_ready_ticks >= 50:  # 1.0 s stable EV lock before arming
                    self.takeoff_start_enu = self.ekf_pos_enu.copy()
                    self.takeoff_yaw_enu = float(self.ekf_yaw_enu)
                    self.flight_phase = "PRE_OFFBOARD"
                    self.phase_ticks = 0
                    self.get_logger().info(
                        f"EKF2 EV healthy (ENU pos={self.ekf_pos_enu.round(2)}). Entering PRE_OFFBOARD."
                    )
            else:
                self.ev_ready_ticks = 0
            return

        if not self.auto_arm:
            return

        target_hover = np.array([self.takeoff_start_enu[0], self.takeoff_start_enu[1], self.takeoff_alt_m])

        if self.flight_phase == "PRE_OFFBOARD":
            self._publish_offboard_position(target_hover, self.takeoff_yaw_enu)
            if self.phase_ticks == 20:
                self._publish_vehicle_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)  # OFFBOARD
            if self.phase_ticks == 35 or (self.phase_ticks > 35 and self.phase_ticks % 50 == 0 and self.arming_state != 2):
                self._publish_vehicle_cmd(VehicleCommand.VEHICLE_CMD_DO_SET_MODE, 1.0, 6.0)
                self._publish_vehicle_cmd(VehicleCommand.VEHICLE_CMD_COMPONENT_ARM_DISARM, 1.0)
            if self.arming_state == 2 and self.nav_state == 14:  # ARMED + OFFBOARD
                self.flight_phase = "TAKEOFF"
                self.phase_ticks = 0
                self.get_logger().info("Armed in OFFBOARD mode. Taking off to AGL target.")
            return

        if self.flight_phase == "TAKEOFF":
            self._publish_offboard_position(target_hover, self.takeoff_yaw_enu)
            if abs(self.ekf_pos_enu[2] - self.takeoff_alt_m) < 0.18 and self.phase_ticks > 75:
                self.flight_phase = "ACTIVE"
                self.phase_ticks = 0
                self.get_logger().info(f"Hover reached at z={self.ekf_pos_enu[2]:.2f} m. ACTIVE pursuit enabled.")
            return

        if self.flight_phase == "ACTIVE":
            cmd_age = (now_ns - self.planner_cmd_time_ns) * 1e-9 if self.planner_cmd_time_ns > 0 else 999.0
            icp_age = (now_ns - self.icp_odom_time_ns) * 1e-9 if self.icp_odom_time_ns > 0 else 999.0
            if icp_age > 0.6:
                vel = np.zeros(3, dtype=np.float64)
                yaw_rate = 0.0
                if self.phase_ticks % 50 == 0:
                    self.get_logger().warn(f"ICP odometry stale ({icp_age:.2f}s) -> zero-velocity hold!")
            elif cmd_age > self.cmd_timeout:
                vel = np.zeros(3, dtype=np.float64)
                yaw_rate = 0.0
            else:
                vel = self.planner_cmd_vel_enu.copy()
                yaw_rate = self.planner_cmd_yaw_rate

            # Soft AGL floor/ceiling clamp using downward rangefinder when available
            agl = self.latest_rng_m if self.latest_rng_m > 0.1 else self.ekf_pos_enu[2]
            if agl < self.min_alt_agl and vel[2] < 0.0:
                vel[2] = max(0.0, 0.6 * (self.min_alt_agl - agl))
            elif agl > self.max_alt_agl and vel[2] > 0.0:
                vel[2] = min(0.0, 0.6 * (self.max_alt_agl - agl))

            self._publish_offboard_velocity(vel, yaw_rate)
            return

        if self.flight_phase == "LAND":
            pass


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PX4InterfaceNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
