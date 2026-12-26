"""Pure NumPy/OpenCV utilities for 3D torso depth extraction & non-biometric appearance ReID."""

import math
from typing import Tuple

import cv2
import numpy as np


def extract_torso_depth(
    depth_img: np.ndarray,
    u_center: float,
    v_center: float,
    w: float,
    h: float,
    torso_w_frac: float = 0.32,
    torso_h_frac: float = 0.40,
    torso_cy_frac: float = 0.38,
    percentile: float = 30.0,
    min_depth_m: float = 0.35,
    max_depth_m: float = 16.0,
    min_valid_pixels: int = 20,
) -> Tuple[float | None, str]:
    """Extract foreground-clustered metric depth from the upper-torso sub-window.

    Using the 30th percentile (lower tertile) rather than median prevents background
    tree trunks bisecting the bounding box from corrupting the estimated range.
    """
    if depth_img is None or depth_img.size == 0:
        return None, "none"

    # Extract a central upper-torso window to avoid background pixels near box edges
    img_h, img_w = depth_img.shape[:2]
    y_top = v_center - 0.5 * h
    cy = y_top + torso_cy_frac * h
    half_w = max(3.0, 0.5 * w * torso_w_frac)
    half_h = max(4.0, 0.5 * h * torso_h_frac)

    x0 = int(np.clip(u_center - half_w, 0, img_w - 1))
    x1 = int(np.clip(u_center + half_w, x0 + 1, img_w))
    y0 = int(np.clip(cy - half_h, 0, img_h - 1))
    y1 = int(np.clip(cy + half_h, y0 + 1, img_h))

    patch = depth_img[y0:y1, x0:x1].astype(np.float32)
    valid = patch[np.isfinite(patch) & (patch >= min_depth_m) & (patch <= max_depth_m)]
    if valid.size >= min_valid_pixels:
        return float(np.percentile(valid, percentile)), "rgbd"
    return None, "none"


def pinhole_depth_fallback(
    bbox_h: float,
    fy: float,
    nominal_height_m: float = 1.72,
    cam_pitch_rad: float = 0.0,
    min_depth_m: float = 0.5,
    max_depth_m: float = 18.0,
) -> float | None:
    """Pitch-compensated pinhole bounding-box height fallback."""
    if bbox_h < 10.0:
        return None
    cos_p = max(0.35, abs(math.cos(cam_pitch_rad)))
    z = (fy * nominal_height_m * cos_p) / float(bbox_h)
    return float(np.clip(z, min_depth_m, max_depth_m))


def backproject_pixel(
    u: float, v: float, z_m: float, fx: float, fy: float, cx: float, cy: float
) -> np.ndarray:
    """Back-project pixel (u, v) and depth z into camera_optical_frame (RDF)."""
    x = (u - cx) * z_m / fx
    y = (v - cy) * z_m / fy
    return np.array([x, y, z_m], dtype=np.float64)


def compute_appearance_descriptor(
    bgr_img: np.ndarray,
    xywh_top_left: Tuple[float, float, float, float],
    hue_bins: int = 12,
    sat_bins: int = 6,
) -> np.ndarray:
    """Compute fast (<0.3ms) non-biometric clothing appearance descriptor (upper + lower torso).

    Combines L2-normalized HSV histograms for upper jacket region and lower pants region,
    yielding strong invariance across forest light/shadow changes with zero GPU overhead.
    """
    x, y, w, h = xywh_top_left
    ih, iw = bgr_img.shape[:2]
    x0 = int(np.clip(x + 0.15 * w, 0, iw - 2))
    x1 = int(np.clip(x + 0.85 * w, x0 + 1, iw))
    y_top = int(np.clip(y + 0.14 * h, 0, ih - 2))
    y_mid = int(np.clip(y + 0.55 * h, y_top + 1, ih - 1))
    y_bot = int(np.clip(y + 0.90 * h, y_mid + 1, ih))

    parts = []
    for region, weight in [(bgr_img[y_top:y_mid, x0:x1], 1.3), (bgr_img[y_mid:y_bot, x0:x1], 0.8)]:
        if region.size == 0:
            parts.append(np.zeros(hue_bins + sat_bins + 3, dtype=np.float32))
            continue
        hsv = cv2.cvtColor(region, cv2.COLOR_BGR2HSV)
        h_hist = cv2.calcHist([hsv], [0], None, [hue_bins], [0, 180]).flatten().astype(np.float32)
        s_hist = cv2.calcHist([hsv], [1], None, [sat_bins], [0, 256]).flatten().astype(np.float32)
        h_hist /= np.sum(h_hist) + 1e-6
        s_hist /= np.sum(s_hist) + 1e-6
        # Normalized mean RGB chromaticity (robust against global brightness drop under canopy)
        mean_bgr = region.reshape(-1, 3).mean(axis=0).astype(np.float32)
        chrom = mean_bgr / (np.sum(mean_bgr) + 1e-6)
        vec = np.concatenate([h_hist, 0.5 * s_hist, 0.8 * chrom]) * weight
        parts.append(vec)

    desc = np.concatenate(parts).astype(np.float32)
    norm = float(np.linalg.norm(desc))
    return desc / norm if norm > 1e-6 else desc


def appearance_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """Cosine similarity in [0, 1] between two L2-normalized clothing descriptors."""
    if a is None or b is None or a.shape != b.shape:
        return 0.0
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-6 or nb < 1e-6:
        return 0.0
    return float(np.clip(np.dot(a, b) / (na * nb), 0.0, 1.0))
