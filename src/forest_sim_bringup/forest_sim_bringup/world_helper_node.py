#!/usr/bin/env python3
"""Synchronizes actor torso kinematic proxies, smooth 3rd-person cinema chase camera,
dynamic camera_optical_frame TF from gimbal joint states, and ground-truth topics for eval.

Why this matters:
  - Gazebo <actor> skins lack collision/reliable GPU depth returns. Moving a torso capsule
    proxy along the exact same analytical spline guarantees crisp RGB-D & 3D LiDAR returns.
  - Publishes exact ground-truth target pose (/gt/target_pose) and tree clearance for metrics.
  - Smoothly pilots `cinema_cam` behind/above the drone while avoiding tree trunks for video!
"""

import json
import math
from pathlib import Path
from typing import List

import numpy as np
import rclpy
from rclpy.node import Node
from geometry_msgs.msg import PoseStamped, TransformStamped
from nav_msgs.msg import Odometry
from ros_gz_interfaces.msg import Entity
from ros_gz_interfaces.srv import SetEntityPose
from sensor_msgs.msg import JointState
from std_msgs.msg import String
import tf2_ros

from forest_vio_bridge.frames import euler_xyz_to_quat_xyzw, quat_to_euler_xyz


def _interp_actor_pose(timed_wps: List[dict], t_sim: float, loop: bool, delay_start: float = 12.0):
    """Linearly interpolate actor position and shortest-arc yaw at simulation time ``t_sim``."""
    t = max(0.0, t_sim - delay_start)
    if not timed_wps:
        return 4.0, 0.0, 1.0, 0.0
    t_end = float(timed_wps[-1]["time"])
    if t_end <= 1e-3:
        p = timed_wps[0]
        return p["x"], p["y"], p["z"], p["yaw"]
    if loop:
        t = t % t_end
    elif t >= t_end:
        p = timed_wps[-1]
        return p["x"], p["y"], p["z"], p["yaw"]

    for i in range(len(timed_wps) - 1):
        a, b = timed_wps[i], timed_wps[i + 1]
        if a["time"] <= t <= b["time"]:
            u = (t - a["time"]) / max(b["time"] - a["time"], 1e-5)
            x = a["x"] + u * (b["x"] - a["x"])
            y = a["y"] + u * (b["y"] - a["y"])
            z = a["z"] + u * (b["z"] - a["z"])
            dy = math.atan2(math.sin(b["yaw"] - a["yaw"]), math.cos(b["yaw"] - a["yaw"]))
            yaw = a["yaw"] + u * dy
            return x, y, z, yaw
    p = timed_wps[-1]
    return p["x"], p["y"], p["z"], p["yaw"]


class WorldHelperNode(Node):
    """Simulation helper for actor depth proxies, gimbal TF, chase cam, and ground-truth topics."""

    def __init__(self) -> None:
        super().__init__("world_helper_node")
        self.declare_parameter("meta_json_path", "")
        self.declare_parameter("world_name", "test_environment")
        self.declare_parameter("enable_cinema_cam", True)

        meta_path = Path(str(self.get_parameter("meta_json_path").value))
        self.world_name = str(self.get_parameter("world_name").value)
        self.enable_cinema = bool(self.get_parameter("enable_cinema_cam").value)

        self.meta = json.loads(meta_path.read_text()) if meta_path.exists() else {"trees": [], "actors": []}
        self.trees = self.meta.get("trees", [])
        self.actors = self.meta.get("actors", [])

        self.tf_broadcaster = tf2_ros.TransformBroadcaster(self)
        self.static_tf = tf2_ros.StaticTransformBroadcaster(self)

        # Publish static base_link -> lidar_link transform (ENU/FLU)
        t_lidar = TransformStamped()
        t_lidar.header.frame_id = "base_link"
        t_lidar.child_frame_id = "lidar_link"
        t_lidar.transform.translation.z = 0.11
        t_lidar.transform.rotation.w = 1.0
        self.static_tf.sendTransform([t_lidar])

        # Gimbal joint state tracking for dynamic camera_optical_frame TF
        self.gimbal_roll = 0.0
        self.gimbal_pitch = 0.18
        self.uav_pos = np.zeros(3, dtype=np.float64)
        self.uav_vel = np.zeros(3, dtype=np.float64)
        self.uav_yaw = 0.0
        self.has_cinema_gt = False
        self.chase_dir = np.array([1.0, 0.0], dtype=np.float64)
        self.cam_pos_smooth = np.array([-3.2, 0.0, 2.0], dtype=np.float64)

        self.create_subscription(JointState, "/x500_forest/joint_states", self._joint_cb, 10)
        self.create_subscription(Odometry, "/odom/fused", self._odom_cb, 10)
        # Spectator-only Gazebo true drone pose so 3rd-person cinema_cam never drifts off the drone
        self.create_subscription(Odometry, "/cinema/uav_gt_odom", self._cinema_gt_cb, 10)

        self.gt_target_pub = self.create_publisher(PoseStamped, "/gt/target_pose", 10)
        self.gt_all_pub = self.create_publisher(String, "/gt/actors_json", 10)

        # ROS 2 SetEntityPose service client (bridged by ros_gz_bridge to /world/<name>/set_pose)
        # Per-entity in-flight tracking ensures actor proxies never starve the chase camera.
        self._set_pose_srv_name = f"/world/{self.world_name}/set_pose"
        self._set_pose_client = self.create_client(SetEntityPose, self._set_pose_srv_name)
        self._in_flight: dict[str, list] = {}
        self.get_logger().info(f"Using ROS 2 service client: {self._set_pose_srv_name}")

        self.create_timer(0.05, self._sync_loop)  # 20 Hz
        self.create_timer(0.02, self._tf_loop)    # 50 Hz gimbal TF

    def _joint_cb(self, msg: JointState) -> None:
        for name, pos in zip(msg.name, msg.position):
            if "gimbal_roll" in name:
                self.gimbal_roll = float(pos)
            elif "gimbal_pitch" in name:
                self.gimbal_pitch = float(pos)

    def _odom_cb(self, msg: Odometry) -> None:
        if self.has_cinema_gt:
            return
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        q = msg.pose.pose.orientation
        self.uav_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.uav_vel = np.array([v.x, v.y, v.z], dtype=np.float64)
        _, _, self.uav_yaw = quat_to_euler_xyz([q.x, q.y, q.z, q.w])

    def _cinema_gt_cb(self, msg: Odometry) -> None:
        """True Gazebo pose of x500_forest used strictly to anchor the 3rd-person spectator camera."""
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        q = msg.pose.pose.orientation
        self.has_cinema_gt = True
        self.uav_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.uav_vel = np.array([v.x, v.y, v.z], dtype=np.float64)
        _, _, self.uav_yaw = quat_to_euler_xyz([q.x, q.y, q.z, q.w])

    def _tf_loop(self) -> None:
        """Broadcast 50 Hz gimbal-articulated camera_link and optical RDF frame transforms."""
        now = self.get_clock().now().to_msg()
        # base_link -> gimbal_mount -> camera_link (FLU) -> camera_optical_frame (RDF)
        t_cam = TransformStamped()
        t_cam.header.stamp = now
        t_cam.header.frame_id = "base_link"
        t_cam.child_frame_id = "camera_link"
        t_cam.transform.translation.x = 0.12
        t_cam.transform.translation.z = -0.04
        q_g = euler_xyz_to_quat_xyzw(self.gimbal_roll, self.gimbal_pitch, 0.0)
        t_cam.transform.rotation.x, t_cam.transform.rotation.y, t_cam.transform.rotation.z, t_cam.transform.rotation.w = map(float, q_g)

        t_opt = TransformStamped()
        t_opt.header.stamp = now
        t_opt.header.frame_id = "camera_link"
        t_opt.child_frame_id = "camera_optical_frame"
        # Standard REP-103 FLU -> optical RDF: [-0.5, 0.5, -0.5, 0.5]
        t_opt.transform.rotation.x = -0.5
        t_opt.transform.rotation.y = 0.5
        t_opt.transform.rotation.z = -0.5
        t_opt.transform.rotation.w = 0.5
        self.tf_broadcaster.sendTransform([t_cam, t_opt])

    def _set_model_pose(self, name: str, x: float, y: float, z: float, roll: float, pitch: float, yaw: float) -> None:
        """Asynchronously teleport a Gazebo proxy/camera model with per-entity queue caps."""
        if not self._set_pose_client.service_is_ready():
            return
        # Per-entity cap prevents actor proxy traffic from starving cinema_cam updates
        futs = [f for f in self._in_flight.get(name, []) if not f.done()]
        max_q = 4 if name == "cinema_cam" else 2
        if len(futs) >= max_q:
            self._in_flight[name] = futs
            return
        req = SetEntityPose.Request()
        req.entity.name = name
        req.entity.type = Entity.MODEL
        req.pose.position.x = float(x)
        req.pose.position.y = float(y)
        req.pose.position.z = float(z)
        qx, qy, qz, qw = euler_xyz_to_quat_xyzw(roll, pitch, yaw)
        req.pose.orientation.x = float(qx)
        req.pose.orientation.y = float(qy)
        req.pose.orientation.z = float(qz)
        req.pose.orientation.w = float(qw)
        futs.append(self._set_pose_client.call_async(req))
        self._in_flight[name] = futs

    def _is_cam_ray_blocked(self, cam_p: np.ndarray, uav_p: np.ndarray) -> bool:
        """Check if any tree trunk intersects the camera-to-drone line of sight."""
        for tr in self.trees:
            tx, ty, tr_r = tr["x"], tr["y"], tr["radius"] + 0.32
            for frac in (0.15, 0.30, 0.45, 0.60, 0.75, 0.88):
                sx = cam_p[0] + frac * (uav_p[0] - cam_p[0])
                sy = cam_p[1] + frac * (uav_p[1] - cam_p[1])
                if math.hypot(sx - tx, sy - ty) < tr_r:
                    return True
        return False

    def _sync_loop(self) -> None:
        """20 Hz loop updating actor proxies, GT eval topics, and obstacle-avoiding chase cam."""
        now_sec = self.get_clock().now().nanoseconds * 1e-9
        if now_sec <= 0.0:
            return

        all_actors = []
        target_pos = None
        for act in self.actors:
            delay_start = float(act.get("delay_start", 16.5))
            x, y, z, yaw = _interp_actor_pose(
                act["timed_waypoints"], now_sec, bool(act.get("loop", False)), delay_start=delay_start
            )
            self._set_model_pose(f"{act['name']}_proxy", x, y, z, 0.0, 0.0, yaw)
            all_actors.append({"name": act["name"], "role": act["role"], "pos": [round(x, 3), round(y, 3), round(z, 3)]})
            if act["role"] == "target":
                target_pos = np.array([x, y, z], dtype=np.float64)
                ps = PoseStamped()
                ps.header.stamp = self.get_clock().now().to_msg()
                ps.header.frame_id = "odom"
                ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = float(x), float(y), float(z)
                ps.pose.orientation.w = 1.0
                self.gt_target_pub.publish(ps)

        am = String()
        am.data = json.dumps(all_actors)
        self.gt_all_pub.publish(am)

        # True 3rd-person chase camera anchored behind the real drone facing the Drone -> Actor direction
        if self.enable_cinema and self._set_pose_client.service_is_ready():
            nose_dir = np.array([math.cos(self.uav_yaw), math.sin(self.uav_yaw)], dtype=np.float64)
            if target_pos is not None:
                dir_xy = target_pos[:2] - self.uav_pos[:2]
                dn = float(np.linalg.norm(dir_xy))
                raw_dir = (dir_xy / dn) if dn > 0.6 else nose_dir
            else:
                raw_dir = nose_dir

            # Smooth chase heading so 90-deg turns orbit smoothly around the drone without whipsaw
            blended = 0.75 * self.chase_dir + 0.25 * raw_dir
            bn = float(np.linalg.norm(blended))
            if bn > 1e-4:
                self.chase_dir = blended / bn
            back_xy = -self.chase_dir
            right_xy = np.array([self.chase_dir[1], -self.chase_dir[0]])

            # Look directly through the real drone along the Drone -> Actor line so both stay framed
            if target_pos is not None:
                look_pt = 0.82 * self.uav_pos + 0.18 * target_pos
            else:
                look_pt = np.array([
                    self.uav_pos[0] + 1.15 * self.chase_dir[0],
                    self.uav_pos[1] + 1.15 * self.chase_dir[1],
                    max(0.85, self.uav_pos[2] - 0.12),
                ], dtype=np.float64)

            def _candidate_cam(dist_back: float, side_off: float, z_off: float) -> np.ndarray:
                cp = np.array([
                    self.uav_pos[0] + dist_back * back_xy[0] + side_off * right_xy[0],
                    self.uav_pos[1] + dist_back * back_xy[1] + side_off * right_xy[1],
                    max(1.55, self.uav_pos[2] + z_off),
                ], dtype=np.float64)
                for tr in self.trees:
                    dx = cp[0] - tr["x"]
                    dy = cp[1] - tr["y"]
                    d = math.hypot(dx, dy)
                    min_d = tr["radius"] + 0.50
                    if d < min_d and d > 1e-3:
                        cp[0] = tr["x"] + dx * (min_d / d)
                        cp[1] = tr["y"] + dy * (min_d / d)
                return cp

            # Centered 3rd-person chase angle; step side/closer only if a tree blocks drone sightline
            desired_cam = _candidate_cam(3.20, 0.0, 1.20)
            if self._is_cam_ray_blocked(desired_cam, self.uav_pos):
                for d_b, s_o, z_o in [
                    (2.9, 0.55, 1.25),
                    (2.9, -0.55, 1.25),
                    (2.4, 0.35, 1.35),
                    (2.1, -0.35, 1.50),
                ]:
                    cand = _candidate_cam(d_b, s_o, z_o)
                    if not self._is_cam_ray_blocked(cand, self.uav_pos):
                        desired_cam = cand
                        break
                else:
                    desired_cam = _candidate_cam(1.95, 0.0, 1.55)

            # Snappy follow keeps the real drone locked in 3rd-person view while facing the actor
            self.cam_pos_smooth = 0.25 * self.cam_pos_smooth + 0.75 * desired_cam
            delta = look_pt - self.cam_pos_smooth
            c_yaw = math.atan2(delta[1], delta[0])
            c_pitch = -math.atan2(delta[2], max(math.hypot(delta[0], delta[1]), 0.3))
            self._set_model_pose("cinema_cam", self.cam_pos_smooth[0], self.cam_pos_smooth[1], self.cam_pos_smooth[2], 0.0, c_pitch, c_yaw)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = WorldHelperNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
