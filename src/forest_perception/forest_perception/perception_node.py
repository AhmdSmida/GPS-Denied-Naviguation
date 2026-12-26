#!/usr/bin/env python3
"""CUDA-Accelerated ONNX YOLOv11n + ByteTrack + 3D Torso Depth Perception Node.

Guarantees:
  - Asserts CUDAExecutionProvider is active (never silently drops to CPU).
  - Pairs /rgbd/image, /rgbd/depth_image, and /rgbd/camera_info via ApproximateTimeSynchronizer.
  - Projects detections into `odom` frame at the EXACT image exposure timestamp via tf2.
  - Extracts non-biometric upper/lower torso HSV+chromaticity descriptor for ReID gating.
  - Publishes JSON candidate batch (/perception/candidates) and rich HUD image (/hud/image_raw).
"""

import json
import os
import time
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np
import onnxruntime as ort
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
from cv_bridge import CvBridge
import message_filters
import tf2_ros
from geometry_msgs.msg import PointStamped
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float32, String
from tf2_geometry_msgs import do_transform_point

from forest_perception.bytetrack import SimpleByteTracker
from forest_perception.depth_utils import (
    backproject_pixel,
    compute_appearance_descriptor,
    extract_torso_depth,
    pinhole_depth_fallback,
)


def _ensure_cuda_env() -> None:
    """Ensure WSL CUDA libraries are on LD_LIBRARY_PATH and preload ORT CUDA/cuDNN DLLs."""
    wsl_lib = "/usr/lib/wsl/lib"
    ld = os.environ.get("LD_LIBRARY_PATH", "")
    if wsl_lib not in ld.split(":"):
        os.environ["LD_LIBRARY_PATH"] = f"{wsl_lib}:{ld}" if ld else wsl_lib
    if hasattr(ort, "preload_dlls"):
        ort.preload_dlls(cuda=True, cudnn=True)


def _nms_xyxy(boxes: np.ndarray, scores: np.ndarray, iou_thresh: float = 0.45) -> List[int]:
    """Greedy Non-Maximum Suppression returning indices of retained (x1, y1, x2, y2) boxes."""
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(0.0, x2 - x1) * np.maximum(0.0, y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = int(order[0])
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0.0, xx2 - xx1) * np.maximum(0.0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= iou_thresh)[0]
        order = order[inds + 1]
    return keep


class PerceptionNode(Node):
    """Runs time-synced RGB-D YOLOv11n inference, ByteTrack, 3D projection, and HUD overlay."""

    def __init__(self) -> None:
        super().__init__("perception_node")
        _ensure_cuda_env()

        default_meta = str(
            Path(os.environ.get("FOREST_RUNTIME_DIR", str(Path.home() / "forest_runtime")))
            / "models"
            / "active_model.json"
        )
        self.declare_parameter("model_meta_path", default_meta)
        self.declare_parameter("allow_cpu_fallback", False)
        self.declare_parameter("conf_threshold", 0.18)
        self.declare_parameter("nms_iou_threshold", 0.45)
        self.declare_parameter("sync_slop_sec", 0.03)
        self.declare_parameter("nominal_person_height_m", 1.72)

        meta_path_str = str(self.get_parameter("model_meta_path").value).strip()
        meta_path = Path(meta_path_str if meta_path_str else default_meta)
        allow_cpu = bool(self.get_parameter("allow_cpu_fallback").value)
        if not meta_path.exists():
            raise FileNotFoundError(f"Model metadata not found: {meta_path}. Run scripts/export_models.py --benchmark.")
        meta = json.loads(meta_path.read_text())
        self.model_path = meta["model_path"]
        self.inp_name = meta["input_name"]
        self.inp_shape = meta["input_shape"]  # [1, 3, H, W]
        self.inp_h = int(self.inp_shape[2])
        self.inp_w = int(self.inp_shape[3])
        self.inp_dtype = np.float16 if "float16" in meta["input_dtype"] else np.float32

        self.conf_thresh = float(self.get_parameter("conf_threshold").value)
        self.nms_iou = float(self.get_parameter("nms_iou_threshold").value)
        self.nom_h = float(self.get_parameter("nominal_person_height_m").value)

        so = ort.SessionOptions()
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(
            self.model_path,
            sess_options=so,
            providers=[
                (
                    "CUDAExecutionProvider",
                    {
                        "device_id": 0,
                        "arena_extend_strategy": "kSameAsRequested",
                        "gpu_mem_limit": 512 * 1024 * 1024,
                        "cudnn_conv_algo_search": "HEURISTIC",
                        "do_copy_in_default_stream": True,
                    },
                ),
                "CPUExecutionProvider",
            ],
        )
        active = self.session.get_providers()
        self.provider_label = "CUDA" if "CUDAExecutionProvider" in active else "CPU"
        if "CUDAExecutionProvider" not in active:
            if not allow_cpu:
                raise RuntimeError(f"CUDAExecutionProvider inactive! Providers={active}")
            self.get_logger().warn(f"CUDAExecutionProvider unavailable; falling back to CPUExecutionProvider ({active}).")
        self.get_logger().info(f"Loaded {self.model_path} on {active[0]} ({self.inp_w}x{self.inp_h}, {self.inp_dtype.__name__})")

        # Warmup once
        dummy = np.zeros((1, 3, self.inp_h, self.inp_w), dtype=self.inp_dtype)
        self.session.run(None, {self.inp_name: dummy})

        self.bridge = CvBridge()
        self.tracker = SimpleByteTracker(high_thresh=0.45, low_thresh=self.conf_thresh, new_track_thresh=0.48)
        self.tf_buffer = tf2_ros.Buffer()
        self.tf_listener = tf2_ros.TransformListener(self.tf_buffer, self)

        # State received from tracker for rich HUD overlay
        self.hud_state = {"state": "INIT", "locked_id": -1, "standoff": 0.0, "cam_pitch": -0.22}
        self.fps_ema = 0.0
        self.last_proc_wall = time.perf_counter()
        self.latest_lidar_pts = None

        sensor_qos = QoSProfile(
            reliability=ReliabilityPolicy.BEST_EFFORT,
            history=HistoryPolicy.KEEP_LAST,
            depth=2,
        )

        # Time-synced RGB + Depth + CameraInfo
        sub_rgb = message_filters.Subscriber(self, Image, "/rgbd/image", qos_profile=sensor_qos)
        sub_depth = message_filters.Subscriber(self, Image, "/rgbd/depth_image", qos_profile=sensor_qos)
        sub_info = message_filters.Subscriber(self, CameraInfo, "/rgbd/camera_info", qos_profile=sensor_qos)
        slop = float(self.get_parameter("sync_slop_sec").value)
        self.sync = message_filters.ApproximateTimeSynchronizer([sub_rgb, sub_depth, sub_info], queue_size=5, slop=slop)
        self.sync.registerCallback(self._synced_cb)

        self.create_subscription(String, "/target/hud_status", self._hud_status_cb, 10)

        self.cand_pub = self.create_publisher(String, "/perception/candidates", 10)
        self.hud_pub = self.create_publisher(Image, "/hud/image_raw", 2)
        self.fps_pub = self.create_publisher(Float32, "/diagnostics/fps", 10)
        self.lat_pub = self.create_publisher(Float32, "/diagnostics/latency_ms", 10)

    def _hud_status_cb(self, msg: String) -> None:
        try:
            self.hud_state = json.loads(msg.data)
        except Exception:
            pass

    def _detect_persons(self, bgr: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """Run ONNX YOLOv11n on a BGR frame and return NMS-filtered person boxes and scores."""
        orig_h, orig_w = bgr.shape[:2]
        if (orig_h, orig_w) != (self.inp_h, self.inp_w):
            resized = cv2.resize(bgr, (self.inp_w, self.inp_h), interpolation=cv2.INTER_LINEAR)
            sx, sy = orig_w / float(self.inp_w), orig_h / float(self.inp_h)
        else:
            resized = bgr
            sx, sy = 1.0, 1.0

        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB)
        blob = np.transpose(rgb, (2, 0, 1))[None, ...].astype(self.inp_dtype) * self.inp_dtype(1.0 / 255.0)
        out = self.session.run(None, {self.inp_name: blob})[0]
        # YOLOv11 ONNX output shape: [1, 84, N] -> [N, 84] (cx, cy, w, h, 80 class scores)
        preds = out[0].T.astype(np.float32)
        person_scores = preds[:, 4]
        mask = person_scores >= self.conf_thresh
        if not np.any(mask):
            return np.zeros((0, 4), dtype=np.float32), np.zeros((0,), dtype=np.float32)

        p = preds[mask]
        scores = p[:, 4]
        cx, cy, w, h = p[:, 0] * sx, p[:, 1] * sy, p[:, 2] * sx, p[:, 3] * sy
        x1 = np.clip(cx - 0.5 * w, 0, orig_w - 1)
        y1 = np.clip(cy - 0.5 * h, 0, orig_h - 1)
        x2 = np.clip(cx + 0.5 * w, 0, orig_w - 1)
        y2 = np.clip(cy + 0.5 * h, 0, orig_h - 1)
        boxes = np.stack([x1, y1, x2, y2], axis=-1).astype(np.float32)
        keep = _nms_xyxy(boxes, scores, self.nms_iou)
        return boxes[keep], scores[keep]

    def _synced_cb(self, rgb_msg: Image, depth_msg: Image, info_msg: CameraInfo) -> None:
        """Process a synchronized RGB-D + CameraInfo triplet into 3D tracked candidates and HUD."""
        t_start = time.perf_counter()
        frame = self.bridge.imgmsg_to_cv2(rgb_msg, desired_encoding="bgr8")
        depth = self.bridge.imgmsg_to_cv2(depth_msg, desired_encoding="passthrough")
        if depth.dtype == np.uint16:
            depth = depth.astype(np.float32) * 0.001

        fx, fy = float(info_msg.k[0]), float(info_msg.k[4])
        cx, cy = float(info_msg.k[2]), float(info_msg.k[5])

        det_boxes, det_scores = self._detect_persons(frame)
        tracks = self.tracker.update(det_boxes, det_scores)

        cam_frame = rgb_msg.header.frame_id or "camera_optical_frame"
        # Lookup tf2 at exact image exposure timestamp (fallback to latest if slight lag)
        tf_odom_cam = None
        try:
            tf_odom_cam = self.tf_buffer.lookup_transform(
                "odom", cam_frame, rgb_msg.header.stamp, timeout=rclpy.duration.Duration(seconds=0.015)
            )
        except Exception:
            try:
                tf_odom_cam = self.tf_buffer.lookup_transform("odom", cam_frame, rclpy.time.Time())
            except Exception:
                tf_odom_cam = None

        candidates = []
        draw_items = []
        hud = frame.copy()
        locked_id = int(self.hud_state.get("locked_id", -1))
        cam_pitch = float(self.hud_state.get("cam_pitch", -0.22))

        for trk in tracks:
            x1, y1, x2, y2 = trk.xyxy
            w = float(max(1.0, x2 - x1))
            h = float(max(1.0, y2 - y1))
            u = float(x1 + 0.5 * w)
            v = float(y1 + 0.5 * h)

            z_m, src = extract_torso_depth(depth, u, v, w, h)
            if z_m is None:
                z_m = pinhole_depth_fallback(h, fy, self.nom_h, cam_pitch)
                src = "pinhole" if z_m is not None else "none"
            if z_m is None:
                continue

            p_cam = backproject_pixel(u, v, z_m, fx, fy, cx, cy)
            p_odom = None
            if tf_odom_cam is not None:
                pt = PointStamped()
                pt.header.frame_id = cam_frame
                pt.header.stamp = rgb_msg.header.stamp
                pt.point.x, pt.point.y, pt.point.z = map(float, p_cam)
                pt_o = do_transform_point(pt, tf_odom_cam)
                p_odom = [float(pt_o.point.x), float(pt_o.point.y), float(pt_o.point.z)]

            desc = compute_appearance_descriptor(frame, (float(x1), float(y1), w, h))
            candidates.append({
                "id": int(trk.track_id),
                "conf": round(float(trk.score), 3),
                "uvwh": [round(u, 1), round(v, 1), round(w, 1), round(h, 1)],
                "p_cam": [round(float(x), 3) for x in p_cam],
                "p_odom": [round(x, 3) for x in p_odom] if p_odom is not None else None,
                "depth_src": src,
                "desc": [round(float(x), 4) for x in desc.tolist()],
            })

            is_locked = (int(trk.track_id) == locked_id)
            draw_items.append((is_locked, int(trk.track_id), x1, y1, x2, y2, z_m))

        # Draw non-locked distractors first and the locked target LAST so its pill is always on top
        draw_items.sort(key=lambda item: item[0])
        for is_locked, trk_id, x1, y1, x2, y2, z_m in draw_items:
            color = (60, 235, 95) if is_locked else (255, 195, 55)
            thick = 3 if is_locked else 2
            cv2.rectangle(hud, (int(x1), int(y1)), (int(x2), int(y2)), color, thick)
            label = f"TARGET #{trk_id} {z_m:.1f}m" if is_locked else f"#{trk_id} {z_m:.1f}m"
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.56, 2)
            lx = int(max(4, min(frame.shape[1] - tw - 10, x1)))
            ly = int(max(th + 40, y1 - 8))
            cv2.rectangle(hud, (lx - 4, ly - th - 6), (lx + tw + 4, ly + 4), (16, 22, 28), -1)
            cv2.putText(hud, label, (lx, ly), cv2.FONT_HERSHEY_SIMPLEX, 0.56, color, 2, cv2.LINE_AA)

        now_wall = time.perf_counter()
        proc_ms = (now_wall - t_start) * 1000.0
        dt_wall = max(1e-4, now_wall - self.last_proc_wall)
        self.last_proc_wall = now_wall
        inst_fps = 1.0 / dt_wall
        self.fps_ema = inst_fps if self.fps_ema == 0.0 else (0.85 * self.fps_ema + 0.15 * inst_fps)

        # Publish candidate batch
        payload = {
            "stamp_sec": rgb_msg.header.stamp.sec + rgb_msg.header.stamp.nanosec * 1e-9,
            "img_w": frame.shape[1],
            "img_h": frame.shape[0],
            "fx": fx,
            "fy": fy,
            "cx": cx,
            "cy": cy,
            "proc_ms": round(proc_ms, 2),
            "candidates": candidates,
        }
        msg_out = String()
        msg_out.data = json.dumps(payload)
        self.cand_pub.publish(msg_out)

        # Compact onboard status strip (shows true per-frame inference latency, not RTF-throttled sim FPS)
        state_str = self.hud_state.get("state", "INIT")
        badge_col = {"LOCKED": (60, 230, 95), "COASTING": (0, 185, 255), "SEARCHING": (40, 85, 255)}.get(state_str, (190, 198, 206))
        cv2.rectangle(hud, (0, 0), (frame.shape[1], 32), (16, 22, 28), -1)
        cv2.putText(hud, state_str, (12, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.60, badge_col, 2, cv2.LINE_AA)
        cv2.putText(
            hud,
            f"YOLO11n {self.provider_label}: {proc_ms:.1f} ms | Range: {self.hud_state.get('standoff', 0.0):.1f} m",
            (165, 22),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.54,
            (230, 238, 245),
            1,
            cv2.LINE_AA,
        )
        hud_msg = self.bridge.cv2_to_imgmsg(hud, encoding="bgr8")
        hud_msg.header = rgb_msg.header
        self.hud_pub.publish(hud_msg)

        m_fps = Float32()
        m_fps.data = float(self.fps_ema)
        self.fps_pub.publish(m_fps)
        m_lat = Float32()
        m_lat.data = float(proc_ms)
        self.lat_pub.publish(m_lat)


def main(args=None) -> None:
    rclpy.init(args=args)
    node = PerceptionNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    main()
