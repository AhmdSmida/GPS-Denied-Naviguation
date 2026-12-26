#!/usr/bin/env python3
"""ROS 2 node wrapping RollingVoxelGrid + 54-primitive (+ hover) LOS-aware Forest Lattice Planner."""

import json
import math
import numpy as np

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from geometry_msgs.msg import Point, PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Bool, Float32, Header, String
from visualization_msgs.msg import Marker, MarkerArray
import tf2_ros

from forest_lattice_planner.planner_core import RollingVoxelGrid, LatticePlanner


class LatticePlannerNode(Node):
    """Publishes 20 Hz collision-free ENU velocity commands and visualization paths/markers."""

    def __init__(self) -> None:
        super().__init__("lattice_planner_node")

        self.declare_parameter("standoff_distance_m", 3.4)
        self.declare_parameter("desired_agl_m", 1.85)
        self.declare_parameter("max_speed_m_s", 3.8)
        self.declare_parameter("max_accel_m_s2", 3.8)
        self.declare_parameter("horizon_sec", 1.8)
        self.declare_parameter("robot_radius_m", 0.50)
        self.declare_parameter("hard_clearance_m", 0.48)
        self.declare_parameter("preferred_clearance_m", 1.15)
        self.declare_parameter("human_keepout_radius_m", 2.0)
        self.declare_parameter("min_alt_agl_m", 1.30)
        self.declare_parameter("max_alt_agl_m", 2.60)

        self.standoff_m = float(self.get_parameter("standoff_distance_m").value)
        self.desired_agl = float(self.get_parameter("desired_agl_m").value)
        max_spd = float(self.get_parameter("max_speed_m_s").value)
        max_acc = float(self.get_parameter("max_accel_m_s2").value)

        self.grid = RollingVoxelGrid(
            size_x=16.0, size_y=16.0, size_z=4.0, voxel_size=0.20, decay_sec=1.8, ground_filter_m=0.35
        )
        self.planner = LatticePlanner(
            robot_radius=float(self.get_parameter("robot_radius_m").value),
            hard_clearance=float(self.get_parameter("hard_clearance_m").value),
            preferred_clearance=float(self.get_parameter("preferred_clearance_m").value),
            human_keepout=float(self.get_parameter("human_keepout_radius_m").value),
            horizon_sec=float(self.get_parameter("horizon_sec").value),
            max_speed=max_spd,
            max_accel=max_acc,
            min_agl=float(self.get_parameter("min_alt_agl_m").value),
            max_agl=float(self.get_parameter("max_alt_agl_m").value),
        )

        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        self.uav_pos = np.zeros(3, dtype=np.float64)
        self.uav_vel = np.zeros(3, dtype=np.float64)
        self.uav_agl = 1.85
        self.px4_active = False
        self.target_state = {"state": "INIT", "target_pos": None, "target_vel": None, "breadcrumbs": [], "humans": [], "yaw_rate_cmd": 0.0}

        sensor_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=2)
        self.create_subscription(PointCloud2, "/lidar/points", self._lidar_cb, sensor_qos)
        self.create_subscription(Odometry, "/odom/fused", self._odom_cb, 10)
        self.create_subscription(Float32, "/px4/agl_m", self._agl_cb, 10)
        self.create_subscription(Bool, "/px4/state_ready", self._ready_cb, 10)
        self.create_subscription(String, "/target/state_json", self._target_cb, 10)

        self.cmd_pub = self.create_publisher(TwistStamped, "/planner/cmd_vel_yaw", 10)
        self.path_pub = self.create_publisher(Path, "/planner/selected_path", 10)
        self.voxel_pub = self.create_publisher(PointCloud2, "/planner/voxel_cloud", 2)
        self.marker_pub = self.create_publisher(MarkerArray, "/planner/primitives", 2)
        self.clear_pub = self.create_publisher(Float32, "/diagnostics/min_tree_clearance_m", 10)

        self.tick = 0
        self.create_timer(0.05, self._plan_loop)  # 20 Hz
        self.get_logger().info("3D Voxel Lattice Planner ready (20 Hz, LOS-aware, zero APF deadlock).")

    def _now_sec(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _odom_cb(self, msg: Odometry) -> None:
        p = msg.pose.pose.position
        v = msg.twist.twist.linear
        self.uav_pos = np.array([p.x, p.y, p.z], dtype=np.float64)
        self.uav_vel = np.array([v.x, v.y, v.z], dtype=np.float64)

    def _agl_cb(self, msg: Float32) -> None:
        if math.isfinite(msg.data) and msg.data > 0.1:
            self.uav_agl = float(msg.data)

    def _ready_cb(self, msg: Bool) -> None:
        self.px4_active = bool(msg.data)

    def _target_cb(self, msg: String) -> None:
        try:
            self.target_state = json.loads(msg.data)
        except Exception:
            pass

    def _lidar_cb(self, msg: PointCloud2) -> None:
        """Transform incoming 3D LiDAR scan into `odom` and update the rolling voxel EDF."""
        try:
            tf = self.tf_buffer.lookup_transform("odom", msg.header.frame_id, rclpy.time.Time())
        except Exception:
            return

        # Fast vectorized extraction of XYZ points (returns float32 [N, 3] directly)
        pts_local = point_cloud2.read_points_numpy(msg, field_names=("x", "y", "z"), skip_nans=True).astype(np.float32)
        if pts_local.size == 0:
            return
        if pts_local.ndim == 1:
            pts_local = pts_local.reshape(-1, 3)

        # Subsample for snappy real-time voxel update
        if len(pts_local) > 2500:
            pts_local = pts_local[::2]
        r_sq = np.sum(pts_local ** 2, axis=1)
        pts_local = pts_local[(r_sq > 0.25) & (r_sq < 256.0)]
        if len(pts_local) == 0:
            return

        # Rotate & translate into odom
        t = tf.transform.translation
        q = tf.transform.rotation
        qx, qy, qz, qw = q.x, q.y, q.z, q.w
        R = np.array([
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ], dtype=np.float32)
        pts_odom = pts_local @ R.T + np.array([t.x, t.y, t.z], dtype=np.float32)

        ground_z = float(self.uav_pos[2] - self.uav_agl)
        humans = [np.array(h, dtype=np.float32) for h in self.target_state.get("humans", []) if h is not None]
        self.grid.update_points(pts_odom, self.uav_pos, self._now_sec(), ground_z=ground_z, human_positions=humans)

    def _select_subgoal(self, ground_z: float) -> tuple[np.ndarray | None, np.ndarray | None]:
        """Compute standoff goal, or a lateral flank-intercept waypoint when occluded."""
        st = self.target_state.get("state", "INIT")
        tp = self.target_state.get("target_pos")
        if tp is None or st in ("INIT", "SEARCHING", "FAILSAFE_HOLD"):
            return None, None

        t_pos = np.array(tp, dtype=np.float64)
        breadcrumbs = self.target_state.get("breadcrumbs", [])
        if len(breadcrumbs) < 3:
            # Before target builds a clear walking trail, stay cleanly along the drone->target sightline
            rel_xy = t_pos[:2] - self.uav_pos[:2]
            rn = float(np.linalg.norm(rel_xy))
            md = rel_xy / rn if rn > 0.25 else np.array([1.0, 0.0])
        else:
            md = np.array(self.target_state.get("motion_dir", [1.0, 0.0]), dtype=np.float64)
            md_n = float(np.linalg.norm(md))
            md = md / md_n if md_n > 0.1 else np.array([1.0, 0.0])

        # Desired standoff point behind the target along its walking direction
        standoff_goal = np.array([
            t_pos[0] - self.standoff_m * md[0],
            t_pos[1] - self.standoff_m * md[1],
            ground_z + self.desired_agl,
        ], dtype=np.float64)

        # If target is occluded (COASTING) or straight line is blocked, compute an active
        # flank-intercept waypoint around the exit side of the occluding tree before
        # falling back to older breadcrumbs (prevents stalling in front of a trunk!).
        if st == "COASTING" or self.grid.is_line_occluded(self.uav_pos, standoff_goal, margin_m=0.45):
            tv = self.target_state.get("target_vel")
            t_vel_xy = np.array(tv[:2], dtype=np.float64) if tv is not None else (md * 1.2)
            # Predict where the target is emerging from behind the occluding trunk
            pred_xy = t_pos[:2] + np.clip(t_vel_xy, -2.5, 2.5) * 1.4
            to_pred = pred_xy - self.uav_pos[:2]
            dist_p = float(np.linalg.norm(to_pred))
            if dist_p > 1.2:
                fwd = to_pred / dist_p
                left_n = np.array([-fwd[1], fwd[0]], dtype=np.float64)
                # Bias flank search toward the side the target is actively moving toward (emergence side)
                exit_sign = 1.0 if float(np.dot(t_vel_xy, left_n)) >= 0.0 else -1.0
                mid_xy = self.uav_pos[:2] + fwd * min(dist_p * 0.55, 3.8)
                best_flank = None
                best_flank_score = 1e9
                for side in (exit_sign, -exit_sign):
                    for lat_m in (2.4, 3.2, 1.8):
                        cand_xy = mid_xy + side * lat_m * left_n
                        cand = np.array([cand_xy[0], cand_xy[1], ground_z + self.desired_agl], dtype=np.float64)
                        if self.grid.is_line_occluded(self.uav_pos, cand, margin_m=0.60):
                            continue
                        # Strongly reward the emergence side + clear sightline to predicted exit
                        los_pen = 2.5 if self.grid.is_line_occluded(cand, np.array([pred_xy[0], pred_xy[1], t_pos[2]]), margin_m=0.35) else 0.0
                        side_pen = 0.0 if side == exit_sign else 1.8
                        score = float(np.linalg.norm(cand_xy - pred_xy)) + los_pen + side_pen
                        if score < best_flank_score:
                            best_flank_score = score
                            best_flank = cand
                if best_flank is not None:
                    return best_flank, t_pos

            # Fallback to furthest clear breadcrumb if both flanks are tight
            if breadcrumbs:
                best_bc = None
                for bp in reversed(breadcrumbs):
                    bc = np.array([bp[0], bp[1], ground_z + self.desired_agl], dtype=np.float64)
                    if np.linalg.norm(bc[:2] - t_pos[:2]) < 2.2:
                        continue
                    if not self.grid.is_line_occluded(self.uav_pos, bc, margin_m=0.40):
                        best_bc = bc
                        break
                if best_bc is not None:
                    return best_bc, t_pos

        return standoff_goal, t_pos

    def _plan_loop(self) -> None:
        """20 Hz planning tick: evaluate primitives, publish command, and throttle viz to 4 Hz."""
        self.tick += 1
        now_msg = self.get_clock().now().to_msg()
        ground_z = float(self.uav_pos[2] - self.uav_agl)
        goal, t_pos = self._select_subgoal(ground_z)
        yaw_rate = float(self.target_state.get("yaw_rate_cmd", 0.0))

        if not self.px4_active or goal is None:
            cmd = TwistStamped()
            cmd.header.stamp = now_msg
            cmd.header.frame_id = "odom"
            cmd.twist.angular.z = yaw_rate if self.px4_active else 0.0
            self.cmd_pub.publish(cmd)
            return

        humans = [np.array(h, dtype=np.float64) for h in self.target_state.get("humans", []) if h is not None]
        if t_pos is not None:
            humans.append(t_pos)

        tv = self.target_state.get("target_vel")
        goal_vel = np.array(tv, dtype=np.float64) if (tv is not None and self.target_state.get("state") == "LOCKED") else None

        cmd_vel, best_traj, min_clear, info = self.planner.plan(
            grid=self.grid,
            pos=self.uav_pos,
            vel=self.uav_vel,
            goal=goal,
            target_pos=t_pos,
            ground_z=ground_z,
            humans=humans,
            desired_agl=self.desired_agl,
            goal_vel=goal_vel,
        )

        cmd = TwistStamped()
        cmd.header.stamp = now_msg
        cmd.header.frame_id = "odom"
        cmd.twist.linear.x, cmd.twist.linear.y, cmd.twist.linear.z = map(float, cmd_vel)
        cmd.twist.angular.z = yaw_rate
        self.cmd_pub.publish(cmd)

        cm = Float32()
        cm.data = float(min_clear)
        self.clear_pub.publish(cm)

        # Publish selected path for Foxglove 3D visualization
        path = Path()
        path.header.stamp = now_msg
        path.header.frame_id = "odom"
        for pt in best_traj:
            ps = PoseStamped()
            ps.header = path.header
            ps.pose.position.x, ps.pose.position.y, ps.pose.position.z = map(float, pt)
            ps.pose.orientation.w = 1.0
            path.poses.append(ps)
        self.path_pub.publish(path)

        # Throttled 4 Hz visualization of occupied voxels & candidate arcs
        if self.tick % 5 == 0:
            occ = self.grid.occupied_points(max_pts=1800)
            if len(occ) > 0:
                hdr = Header()
                hdr.stamp = now_msg
                hdr.frame_id = "odom"
                self.voxel_pub.publish(point_cloud2.create_cloud_xyz32(hdr, occ))

            ma = MarkerArray()
            for idx, tr in enumerate(info.get("safe_trajs", [])):
                m = Marker()
                m.header.stamp = now_msg
                m.header.frame_id = "odom"
                m.ns = "primitives"
                m.id = idx
                m.type = Marker.LINE_STRIP
                m.action = Marker.ADD
                m.scale.x = 0.03
                m.color.r, m.color.g, m.color.b, m.color.a = 0.25, 0.78, 0.95, 0.35
                m.points = [Point(x=float(p[0]), y=float(p[1]), z=float(p[2])) for p in tr]
                ma.markers.append(m)
            self.marker_pub.publish(ma)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = LatticePlannerNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
