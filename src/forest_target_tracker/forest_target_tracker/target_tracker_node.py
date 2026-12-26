#!/usr/bin/env python3
"""Target 3D EKF, Breadcrumb Queue, Occlusion Behavior Machine & 50 Hz 2-Axis Gimbal Stabilizer."""

import json
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import PoseStamped, Point
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import Imu
from std_msgs.msg import Bool, Float64, Float32, String

from forest_perception.depth_utils import appearance_similarity
from forest_target_tracker.ekf import TargetEKF3D, BreadcrumbQueue
from forest_vio_bridge.frames import quat_to_euler_xyz, wrap_pi


class TargetTrackerNode(Node):
    """Maintains target lock via EKF + Re-ID FSM and stabilizes the 2-axis gimbal at 50 Hz."""

    def __init__(self) -> None:
        super().__init__("target_tracker_node")

        self.declare_parameter("coasting_enter_sec", 0.25)
        self.declare_parameter("searching_enter_sec", 6.0)
        self.declare_parameter("failsafe_enter_sec", 12.0)
        self.declare_parameter("gimbal_default_pitch_rad", -0.18)
        self.declare_parameter("gimbal_pitch_min_rad", -1.18)
        self.declare_parameter("gimbal_pitch_max_rad", 0.38)
        self.declare_parameter("gimbal_roll_limit_rad", 0.55)
        self.declare_parameter("kp_yaw_visual", 1.45)
        self.declare_parameter("max_yaw_rate_rad_s", 1.05)
        self.declare_parameter("min_appearance_sim_locked", 0.48)
        self.declare_parameter("min_appearance_sim_reacq", 0.62)
        self.declare_parameter("max_mahalanobis_sq_locked", 12.0)
        self.declare_parameter("max_mahalanobis_sq_reacq", 25.0)

        self.t_coast = float(self.get_parameter("coasting_enter_sec").value)
        self.t_search = float(self.get_parameter("searching_enter_sec").value)
        self.t_fail = float(self.get_parameter("failsafe_enter_sec").value)
        self.default_pitch = float(self.get_parameter("gimbal_default_pitch_rad").value)
        self.pitch_min = float(self.get_parameter("gimbal_pitch_min_rad").value)
        self.pitch_max = float(self.get_parameter("gimbal_pitch_max_rad").value)
        self.roll_limit = float(self.get_parameter("gimbal_roll_limit_rad").value)
        self.kp_yaw = float(self.get_parameter("kp_yaw_visual").value)
        self.max_yaw_rate = float(self.get_parameter("max_yaw_rate_rad_s").value)
        self.min_app_locked = float(self.get_parameter("min_appearance_sim_locked").value)
        self.min_app_reacq = float(self.get_parameter("min_appearance_sim_reacq").value)
        self.max_maha_locked = float(self.get_parameter("max_mahalanobis_sq_locked").value)
        self.max_maha_reacq = float(self.get_parameter("max_mahalanobis_sq_reacq").value)

        self.ekf = TargetEKF3D()
        self.breadcrumbs = BreadcrumbQueue(spacing_m=0.50, max_len=80)

        self.state = "INIT"  # INIT -> LOCKED -> COASTING -> SEARCHING -> FAILSAFE_HOLD
        self.locked_id: int | None = None
        self.template_desc: np.ndarray | None = None
        self.last_seen_sec: float | None = None
        self.last_pred_sec: float | None = None
        self.search_start_sec: float | None = None
        self.coast_enter_sec: float | None = None
        self.reacq_count = 0
        self.last_reacq_sec = 0.0
        self.max_reacq_sec = 0.0

        self.uav_pos_enu = np.zeros(3, dtype=np.float64)
        self.uav_roll = 0.0
        self.uav_pitch = 0.0
        self.uav_yaw = 0.0
        self.desired_world_pitch = self.default_pitch
        self.last_err_u = 0.0
        self.last_err_v = 0.0
        self.last_det_sec = -999.0
        self.last_cand_humans = []
        self.cam_world_pitch = self.default_pitch
        self.last_id_switch_count = 0

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=5)
        self.create_subscription(String, "/perception/candidates", self._candidates_cb, 10)
        self.create_subscription(Odometry, "/odom/fused", self._odom_cb, 10)
        self.create_subscription(Imu, "/imu/data", self._imu_cb, sensor_qos)

        self.target_pose_pub = self.create_publisher(PoseStamped, "/target/ekf_pose", 10)
        self.breadcrumbs_pub = self.create_publisher(Path, "/target/breadcrumbs", 10)
        self.tracker_state_pub = self.create_publisher(String, "/target/state_json", 10)
        self.hud_status_pub = self.create_publisher(String, "/target/hud_status", 10)
        self.standoff_pub = self.create_publisher(Float32, "/diagnostics/standoff_m", 10)
        self.land_pub = self.create_publisher(Bool, "/target/failsafe_land", 10)

        # Gazebo 2-axis gimbal joint position commands (bridged via ros_gz_bridge)
        self.gimbal_roll_pub = self.create_publisher(Float64, "/x500_forest/gimbal/cmd_roll", 10)
        self.gimbal_pitch_pub = self.create_publisher(Float64, "/x500_forest/gimbal/cmd_pitch", 10)

        self.create_timer(0.02, self._loop_50hz)
        self.get_logger().info("Target Tracker + 50 Hz 2-Axis Gimbal Stabilizer ready.")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self.uav_pos_enu = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.uav_roll, self.uav_pitch, self.uav_yaw = quat_to_euler_xyz([q.x, q.y, q.z, q.w])

    def _imu_cb(self, msg: Imu) -> None:
        q = msg.orientation
        self.uav_roll, self.uav_pitch, _ = quat_to_euler_xyz([q.x, q.y, q.z, q.w])

    def _candidates_cb(self, msg: String) -> None:
        """Acquire or re-associate the locked target using HSV similarity and Mahalanobis gating."""
        now = self._now_sec()
        try:
            data = json.loads(msg.data)
        except Exception:
            return
        cands = data.get("candidates", [])
        fx = float(data.get("fx", 417.0))
        fy = float(data.get("fy", 417.0))
        cx = float(data.get("cx", 320.0))
        cy = float(data.get("cy", 240.0))

        self.last_cand_humans = [c["p_odom"] for c in cands if c.get("p_odom") is not None]

        # 1. Initialization: lock nearest person in forward frustum (privacy-safe, non-biometric)
        if self.state == "INIT":
            valid = [c for c in cands if c.get("p_odom") is not None and c["p_cam"][2] < 13.0]
            if not valid:
                return
            best = min(valid, key=lambda c: float(c["p_cam"][2]) + 0.4 * abs(c["p_cam"][0]))
            self.locked_id = int(best["id"])
            self.template_desc = np.array(best["desc"], dtype=np.float32)
            self.ekf.reset(np.array(best["p_odom"], dtype=np.float64))
            self.breadcrumbs.clear()
            self.breadcrumbs.push(self.ekf.pos)
            self.state = "LOCKED"
            self.last_seen_sec = now
            self.get_logger().info(f"Initial target lock: ID#{self.locked_id} at {self.ekf.pos.round(2)}")
            return

        # 2. Match existing lock via joint ByteTrack ID + Kinematic Mahalanobis + Appearance similarity
        matched = None
        best_score = -1.0
        is_reacq = self.state in ("COASTING", "SEARCHING", "FAILSAFE_HOLD")
        min_app = self.min_app_reacq if is_reacq else self.min_app_locked
        max_maha = self.max_maha_reacq if is_reacq else self.max_maha_locked
        if self.state in ("SEARCHING", "FAILSAFE_HOLD"):
            min_app = max(min_app, 0.72)

        for c in cands:
            if c.get("p_odom") is None:
                continue
            if float(c.get("conf", 0.0)) < 0.34:
                continue
            p_o = np.array(c["p_odom"], dtype=np.float64)
            desc = np.array(c["desc"], dtype=np.float32)
            app_sim = appearance_similarity(self.template_desc, desc) if self.template_desc is not None else 0.7
            maha = self.ekf.mahalanobis_sq(p_o, std_m=0.35 if c["depth_src"] == "rgbd" else 0.9)
            same_id = (self.locked_id is not None and int(c["id"]) == self.locked_id)

            # Reject appearance mismatch even when ByteTrack ID matches (prevents crossover hijack)
            if app_sim < min_app:
                continue
            # Enforce Mahalanobis gate in LOCKED and COASTING (relax only in SEARCHING / FAILSAFE_HOLD)
            if self.state in ("LOCKED", "COASTING") and maha > max_maha:
                continue
            if is_reacq:
                t_lost = now - (self.last_seen_sec or now)
                dist_xy = float(np.linalg.norm(p_o[:2] - self.ekf.pos[:2]))
                max_walk = 3.2 * t_lost + 2.5
                if dist_xy > max_walk and self.state != "SEARCHING":
                    continue
                if self.state in ("SEARCHING", "FAILSAFE_HOLD") and dist_xy > min(16.0, max_walk + 4.0):
                    continue

            kin_score = math.exp(-0.08 * maha)
            score = 0.72 * app_sim + 0.28 * kin_score + (0.08 if same_id else 0.0)
            if score > best_score:
                best_score = score
                matched = c

        if matched is not None:
            if is_reacq and self.coast_enter_sec is not None:
                reacq_dur = max(0.0, now - self.coast_enter_sec)
                self.reacq_count += 1
                self.last_reacq_sec = reacq_dur
                self.max_reacq_sec = max(self.max_reacq_sec, reacq_dur)
                self.coast_enter_sec = None
            if self.locked_id is not None and int(matched["id"]) != self.locked_id:
                self.get_logger().info(
                    f"Re-acquired target after {self.state}: ID#{self.locked_id} -> ID#{matched['id']}"
                )
            self.locked_id = int(matched["id"])
            std_m = 0.18 if matched["depth_src"] == "rgbd" else 1.15
            self.ekf.update(np.array(matched["p_odom"], dtype=np.float64), std_m=std_m)
            self.breadcrumbs.push(self.ekf.pos)

            # Update appearance template slowly only when confidently unoccluded
            if matched["conf"] >= 0.60 and matched["depth_src"] == "rgbd" and not is_reacq:
                new_d = np.array(matched["desc"], dtype=np.float32)
                if self.template_desc is not None:
                    ema = 0.94 * self.template_desc + 0.06 * new_d
                    n = float(np.linalg.norm(ema))
                    self.template_desc = ema / n if n > 1e-6 else ema

            u, v, _, _ = matched["uvwh"]
            self.last_err_u = (float(u) - cx) / max(fx, 1.0)
            self.last_err_v = (float(v) - cy) / max(fy, 1.0)
            self.last_det_sec = now
            self.last_seen_sec = now
            self.search_start_sec = None
            self.state = "LOCKED"

    def _loop_50hz(self) -> None:
        """Step the occlusion FSM, predict the 3D EKF, command the gimbal, and publish state."""
        now = self._now_sec()
        dt = 0.02 if self.last_pred_sec is None else float(np.clip(now - self.last_pred_sec, 0.005, 0.1))
        self.last_pred_sec = now

        # Update occlusion state machine
        t_lost = (now - self.last_seen_sec) if self.last_seen_sec is not None else 0.0
        if self.state != "INIT":
            if t_lost > self.t_fail:
                self.state = "FAILSAFE_HOLD"
            elif t_lost > self.t_search:
                if self.state != "SEARCHING":
                    self.search_start_sec = now
                    self.get_logger().warn(f"Target lost {t_lost:.1f}s -> SEARCHING yaw sweep.")
                self.state = "SEARCHING"
            elif t_lost > self.t_coast:
                if self.state == "LOCKED":
                    self.coast_enter_sec = now
                    self.get_logger().info("Target occluded -> COASTING on 3D EKF + Breadcrumb trail.")
                self.state = "COASTING"

            self.ekf.predict(dt, coasting=(self.state != "LOCKED"))

        # Compute desired world-frame camera pitch & UAV yaw rate
        yaw_rate_cmd = 0.0
        standoff = 0.0
        if self.ekf.initialized:
            rel = self.ekf.pos - self.uav_pos_enu
            horiz = float(np.hypot(rel[0], rel[1]))
            standoff = float(np.linalg.norm(rel))
            geom_pitch = math.atan2(rel[2], max(horiz, 0.5))  # negative when looking down at torso

            if self.state == "LOCKED" and (now - self.last_det_sec) < 0.25:
                # Visual servo trim on top of geometric look angle
                target_pitch = float(np.clip(geom_pitch - 0.18 * self.last_err_v, self.pitch_min, self.pitch_max))
                yaw_rate_cmd = float(np.clip(-self.kp_yaw * self.last_err_u, -self.max_yaw_rate, self.max_yaw_rate))
            elif self.state == "COASTING":
                target_pitch = float(np.clip(geom_pitch, self.pitch_min, self.pitch_max))
                desired_yaw = math.atan2(rel[1], rel[0])
                yaw_err = wrap_pi(desired_yaw - self.uav_yaw)
                yaw_rate_cmd = float(np.clip(1.2 * yaw_err, -self.max_yaw_rate, self.max_yaw_rate))
            elif self.state == "SEARCHING":
                ts = now - (self.search_start_sec or now)
                yaw_rate_cmd = 0.48 * math.cos(ts * 0.55)
                target_pitch = -0.32 + 0.14 * math.sin(ts * 1.1)
            else:
                target_pitch = self.default_pitch
        else:
            target_pitch = self.default_pitch

        self.desired_world_pitch = 0.80 * self.desired_world_pitch + 0.20 * target_pitch

        # 2-axis gimbal attitude stabilization (compensates UAV roll & pitch instantaneously!)
        # In FLU (+Y left), BOTH uav_pitch > 0 and gimbal_pitch_joint > 0 tilt nose DOWN,
        # while desired_world_pitch uses +UP / -DOWN. So world_pitch = -(uav_pitch + cmd_pitch),
        # giving cmd_pitch = -desired_world_pitch - uav_pitch clipped to joint limits [-0.42, 1.20].
        cmd_roll = float(np.clip(-self.uav_roll, -self.roll_limit, self.roll_limit))
        cmd_pitch = float(np.clip(-self.desired_world_pitch - self.uav_pitch, -0.42, 1.20))
        self.cam_world_pitch = self.desired_world_pitch

        rm = Float64()
        rm.data = cmd_roll
        pm = Float64()
        pm.data = cmd_pitch
        self.gimbal_roll_pub.publish(rm)
        self.gimbal_pitch_pub.publish(pm)

        # Publish target EKF pose & breadcrumbs for planner & Foxglove
        if self.ekf.initialized:
            ps = PoseStamped()
            ps.header.stamp = self.get_clock().now().to_msg()
            ps.header.frame_id = "odom"
            p = self.ekf.pos
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, p)
            ps.pose.orientation.w = 1.0
            self.target_pose_pub.publish(ps)

            path_msg = Path()
            path_msg.header = ps.header
            for bp in self.breadcrumbs.points:
                bps = PoseStamped()
                bps.header = ps.header
                bps.pose.position.x, bps.pose.position.y, bps.pose.position.z = map(float, bp)
                bps.pose.orientation.w = 1.0
                path_msg.poses.append(bps)
            self.breadcrumbs_pub.publish(path_msg)

        # Publish state JSON for lattice planner & evaluator
        st_payload = {
            "state": self.state,
            "locked_id": self.locked_id if self.locked_id is not None else -1,
            "t_lost_sec": round(t_lost, 3),
            "target_pos": [round(float(x), 3) for x in self.ekf.pos] if self.ekf.initialized else None,
            "target_vel": [round(float(x), 3) for x in self.ekf.vel] if self.ekf.initialized else None,
            "motion_dir": [round(float(x), 3) for x in self.breadcrumbs.motion_direction().tolist()],
            "breadcrumbs": [[round(float(x), 2) for x in bp] for bp in self.breadcrumbs.points[-20:]],
            "humans": self.last_cand_humans,
            "yaw_rate_cmd": round(yaw_rate_cmd, 3),
            "standoff_m": round(standoff, 3),
            "reacq_count": int(self.reacq_count),
            "last_reacq_sec": round(float(self.last_reacq_sec), 3),
            "max_reacq_sec": round(float(self.max_reacq_sec), 3),
        }
        sm = String()
        sm.data = json.dumps(st_payload)
        self.tracker_state_pub.publish(sm)

        hm = String()
        hm.data = json.dumps({
            "state": self.state,
            "locked_id": self.locked_id if self.locked_id is not None else -1,
            "standoff": standoff,
            "cam_pitch": self.cam_world_pitch,
        })
        self.hud_status_pub.publish(hm)

        sd = Float32()
        sd.data = float(standoff)
        self.standoff_pub.publish(sd)

        if self.state == "FAILSAFE_HOLD" and t_lost > (self.t_fail + 10.0):
            lm = Bool()
            lm.data = True
            self.land_pub.publish(lm)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = TargetTrackerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
