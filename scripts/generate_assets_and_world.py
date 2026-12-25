#!/usr/bin/env python3
"""Procedural PBR Forest Asset & SDF 1.9 World Generator for Gazebo Harmonic (ogre2).

Generates local, self-contained:
  - PBR bark, pine needles, birch bark, oak foliage, mossy forest floor, boulder textures
    (albedo + normal + roughness PNGs)
  - Lightweight OBJ meshes for pine, birch, oak trees, boulders, fallen logs, and terrain
  - Local walking actor assets (orange/blue target hiker + olive/gray distractor hiker)
  - SDF 1.9 world from configs/test_environment.yaml (or any scenario YAML passed via --scenario)
  - Analytical ground-height and tree-map JSON files used by eval & chase camera
"""

import argparse
import json
import math
import os
import shutil
import urllib.request
from pathlib import Path
from typing import Dict, List, Tuple

import cv2
import numpy as np
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
BRINGUP_DIR = REPO_ROOT / "src" / "forest_sim_bringup"
MODELS_DIR = BRINGUP_DIR / "models"
FOREST_ASSETS_DIR = MODELS_DIR / "forest_assets"
WORLDS_DIR = BRINGUP_DIR / "worlds"
SCENARIOS_DIR = REPO_ROOT / "configs"
ACTOR_DELAY_START_SEC = 16.5

WALK_DAE_URL = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/meshes/walk.dae"
WALK_TEX_URL = "https://fuel.gazebosim.org/1.0/Mingfei/models/actor/tip/files/materials/textures/moonwalk_texture.png"


def ground_height(x: float, y: float) -> float:
    """Smooth analytical undulating forest floor height (flat inside spawn pad r<3.5m)."""
    r = math.hypot(x, y)
    pad_blend = np.clip((r - 3.0) / 5.0, 0.0, 1.0)
    pad_blend = float(pad_blend * pad_blend * (3.0 - 2.0 * pad_blend))
    h = (
        0.04 * math.sin(0.11 * x + 0.4) * math.cos(0.09 * y - 0.2)
        + 0.02 * math.sin(0.23 * x - 0.17 * y)
    )
    return float(pad_blend * h)


def _tileable_noise(size: int, seed: int, octaves: List[Tuple[int, float]]) -> np.ndarray:
    rng = np.random.default_rng(seed)
    acc = np.zeros((size, size), dtype=np.float32)
    total_w = 0.0
    for grid, weight in octaves:
        base = rng.random((grid, grid), dtype=np.float32)
        tiled = np.tile(base, (3, 3))
        up = cv2.resize(tiled, (size * 3, size * 3), interpolation=cv2.INTER_CUBIC)
        crop = up[size : 2 * size, size : 2 * size]
        acc += weight * crop
        total_w += weight
    acc /= max(total_w, 1e-6)
    return np.clip(acc, 0.0, 1.0)


def _height_to_normal(height: np.ndarray, strength: float = 3.0) -> np.ndarray:
    gx = (np.roll(height, -1, axis=1) - np.roll(height, 1, axis=1)) * strength
    gy = (np.roll(height, -1, axis=0) - np.roll(height, 1, axis=0)) * strength
    nx = -gx
    ny = gy
    nz = np.ones_like(height)
    norm = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-6
    rgb = np.stack([(nx / norm) * 0.5 + 0.5, (ny / norm) * 0.5 + 0.5, (nz / norm) * 0.5 + 0.5], axis=-1)
    return np.clip(rgb * 255.0, 0, 255).astype(np.uint8)


def write_pbr_textures() -> None:
    """Create crisp procedural PBR texture maps (albedo, normal, roughness)."""
    FOREST_ASSETS_DIR.mkdir(parents=True, exist_ok=True)
    (FOREST_ASSETS_DIR / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>forest_assets</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Procedural PBR forest meshes and textures</description>
</model>
"""
    )
    tex_dir = FOREST_ASSETS_DIR / "textures"
    tex_dir.mkdir(parents=True, exist_ok=True)
    sz = 256

    # 1. Forest floor: mossy soil, pine needles, dappled patches
    n1 = _tileable_noise(sz, 11, [(6, 0.5), (14, 0.3), (32, 0.2)])
    n2 = _tileable_noise(sz, 12, [(10, 0.5), (28, 0.3), (64, 0.2)])
    moss = np.clip((n1 - 0.35) * 2.2, 0.0, 1.0)
    soil = np.array([78, 56, 36], dtype=np.float32)       # RGB warm brown pine needles
    green = np.array([48, 82, 38], dtype=np.float32)      # RGB forest moss
    dry = np.array([112, 88, 54], dtype=np.float32)       # RGB dry leaves
    albedo = soil * (1 - moss[..., None]) + green * moss[..., None]
    dry_mask = np.clip((n2 - 0.62) * 3.0, 0.0, 0.55)
    albedo = albedo * (1 - dry_mask[..., None]) + dry * dry_mask[..., None]
    albedo = np.clip(albedo * (0.78 + 0.42 * n2[..., None]), 0, 255).astype(np.uint8)
    cv2.imwrite(str(tex_dir / "forest_floor_albedo.png"), cv2.cvtColor(albedo, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tex_dir / "forest_floor_normal.png"), cv2.cvtColor(_height_to_normal(n1 * 0.6 + n2 * 0.4, 4.5), cv2.COLOR_RGB2BGR))
    rough = np.clip((0.76 + 0.22 * n2) * 255, 0, 255).astype(np.uint8)
    cv2.imwrite(str(tex_dir / "forest_floor_roughness.png"), rough)

    # 2. Pine / Oak bark (vertical ridges)
    nb_x = _tileable_noise(sz, 21, [(24, 0.6), (48, 0.4)])
    nb_y = _tileable_noise(sz, 22, [(6, 0.7), (14, 0.3)])
    ridges = np.clip(0.65 * nb_x + 0.35 * nb_y, 0.0, 1.0)
    bark_dark = np.array([46, 32, 22], dtype=np.float32)
    bark_light = np.array([108, 76, 50], dtype=np.float32)
    bark = np.clip(bark_dark + (bark_light - bark_dark) * ridges[..., None], 0, 255).astype(np.uint8)
    cv2.imwrite(str(tex_dir / "bark_albedo.png"), cv2.cvtColor(bark, cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tex_dir / "bark_normal.png"), cv2.cvtColor(_height_to_normal(ridges, 6.0), cv2.COLOR_RGB2BGR))

    # 3. Birch bark (white papery bark with dark horizontal lenticels)
    nbi = _tileable_noise(sz, 31, [(8, 0.5), (20, 0.3), (48, 0.2)])
    stripes = _tileable_noise(sz, 32, [(4, 0.6), (32, 0.4)])
    dark_band = (cv2.resize(stripes, (sz, sz)) > 0.72).astype(np.float32)
    dark_band = cv2.GaussianBlur(dark_band, (17, 3), 0)
    birch = np.full((sz, sz, 3), [224, 218, 206], dtype=np.float32)
    birch *= 0.88 + 0.16 * nbi[..., None]
    birch = birch * (1 - 0.78 * dark_band[..., None]) + np.array([42, 36, 32]) * (0.78 * dark_band[..., None])
    cv2.imwrite(str(tex_dir / "birch_albedo.png"), cv2.cvtColor(np.clip(birch, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))

    # 4. Pine foliage & Oak foliage
    for fname, c1, c2, seed in [
        ("pine_foliage_albedo.png", [22, 54, 28], [46, 94, 42], 41),
        ("oak_foliage_albedo.png", [40, 76, 26], [96, 134, 42], 42),
        ("birch_foliage_albedo.png", [92, 128, 38], [168, 162, 56], 43),
        ("rock_albedo.png", [78, 80, 76], [136, 138, 128], 44),
    ]:
        nf = _tileable_noise(sz, seed, [(10, 0.45), (24, 0.35), (56, 0.2)])
        col = np.array(c1, dtype=np.float32) + (np.array(c2, dtype=np.float32) - np.array(c1, dtype=np.float32)) * nf[..., None]
        cv2.imwrite(str(tex_dir / fname), cv2.cvtColor(np.clip(col, 0, 255).astype(np.uint8), cv2.COLOR_RGB2BGR))
    cv2.imwrite(str(tex_dir / "foliage_normal.png"), cv2.cvtColor(_height_to_normal(_tileable_noise(sz, 45, [(18, 0.5), (42, 0.5)]), 5.0), cv2.COLOR_RGB2BGR))


def _write_obj(path: Path, verts: List[Tuple[float, float, float]], uvs: List[Tuple[float, float]], faces: List[Tuple[int, int, int]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    mtl_path = path.parent / "default.mtl"
    if not mtl_path.exists():
        mtl_path.write_text(
            "newmtl default\nKa 1.0 1.0 1.0\nKd 1.0 1.0 1.0\nKs 0.05 0.05 0.05\nNs 10.0\nd 1.0\nillum 2\n"
        )

    v_arr = np.asarray(verts, dtype=np.float64)
    normals = np.zeros_like(v_arr)
    for a, b, c in faces:
        ia, ib, ic = a - 1, b - 1, c - 1
        fn = np.cross(v_arr[ib] - v_arr[ia], v_arr[ic] - v_arr[ia])
        normals[ia] += fn
        normals[ib] += fn
        normals[ic] += fn
    lens = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.where(lens > 1e-9, normals / np.maximum(lens, 1e-9), np.array([0.0, 0.0, 1.0]))

    lines = [
        "# Procedural PBR mesh generated by generate_assets_and_world.py\n",
        "mtllib default.mtl\n",
        "usemtl default\n",
    ]
    for vx, vy, vz in verts:
        lines.append(f"v {vx:.4f} {vy:.4f} {vz:.4f}\n")
    for u, v in uvs:
        lines.append(f"vt {u:.4f} {v:.4f}\n")
    for nx, ny, nz in normals:
        lines.append(f"vn {nx:.4f} {ny:.4f} {nz:.4f}\n")
    for a, b, c in faces:
        lines.append(f"f {a}/{a}/{a} {b}/{b}/{b} {c}/{c}/{c}\n")
    path.write_text("".join(lines))


def _add_tapered_cylinder(verts, uvs, faces, r_bot, r_top, z0, z1, segs=12, wobble=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base_idx = len(verts) + 1
    for ring_idx, (z, r) in enumerate([(z0, r_bot), (0.5 * (z0 + z1), 0.5 * (r_bot + r_top) * 1.03), (z1, r_top)]):
        v_coord = ring_idx * 0.5 * ((z1 - z0) / 3.0)
        for i in range(segs + 1):
            ang = 2.0 * math.pi * (i / segs)
            dr = 1.0 + wobble * rng.uniform(-1.0, 1.0) if wobble > 0 and ring_idx > 0 else 1.0
            verts.append((r * dr * math.cos(ang), r * dr * math.sin(ang), z))
            uvs.append((i / segs, v_coord))
    stride = segs + 1
    for ring_idx in range(2):
        for i in range(segs):
            a = base_idx + ring_idx * stride + i
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))


def _add_cone(verts, uvs, faces, r_bot, z0, z1, segs=10, jitter=0.08, seed=0):
    rng = np.random.default_rng(seed)
    base_idx = len(verts) + 1
    for i in range(segs + 1):
        ang = 2.0 * math.pi * (i / segs)
        j = 1.0 + jitter * math.sin(ang * 3.0 + seed) + jitter * 0.5 * rng.uniform(-1, 1)
        dz = -0.15 * (1.0 - math.cos(ang * 5.0 + seed)) * (z1 - z0) * 0.15
        verts.append((r_bot * j * math.cos(ang), r_bot * j * math.sin(ang), z0 + dz))
        uvs.append((i / segs, 0.0))
    apex_idx = len(verts) + 1
    verts.append((0.0, 0.0, z1))
    uvs.append((0.5, 1.0))
    center_idx = len(verts) + 1
    verts.append((0.0, 0.0, z0 + 0.08))
    uvs.append((0.5, 0.5))
    for i in range(segs):
        a = base_idx + i
        b = a + 1
        faces.append((a, b, apex_idx))
        faces.append((b, a, center_idx))


def _add_blob_sphere(verts, uvs, faces, cx, cy, cz, rx, ry, rz, rings=7, segs=10, seed=0):
    base_idx = len(verts) + 1
    for r in range(rings + 1):
        phi = math.pi * (r / rings)
        for s in range(segs + 1):
            theta = 2.0 * math.pi * (s / segs)
            disp = 1.0 + 0.14 * math.sin(3 * theta + seed) * math.sin(2 * phi) + 0.08 * math.cos(5 * theta - 3 * phi)
            vx = cx + rx * disp * math.sin(phi) * math.cos(theta)
            vy = cy + ry * disp * math.sin(phi) * math.sin(theta)
            vz = cz + rz * disp * math.cos(phi)
            verts.append((vx, vy, vz))
            uvs.append((s / segs * 2.0, r / rings * 2.0))
    stride = segs + 1
    for r in range(rings):
        for s in range(segs):
            a = base_idx + r * stride + s
            b = a + 1
            c = a + stride
            d = c + 1
            if r > 0:
                faces.append((a, c, b))
            if r < rings - 1:
                faces.append((b, c, d))


def write_meshes() -> None:
    """Write procedural PBR OBJ meshes for trees, boulders, logs, and undulating terrain."""
    mesh_dir = FOREST_ASSETS_DIR / "meshes"
    mesh_dir.mkdir(parents=True, exist_ok=True)

    # Pine tree (high trunk flare + 4 tiered conifer crowns starting at z=3.2m so drone flies underneath!)
    v, uv, f = [], [], []
    _add_tapered_cylinder(v, uv, f, 0.34, 0.14, -0.3, 6.8, segs=12, wobble=0.04, seed=1)
    _write_obj(mesh_dir / "pine_trunk.obj", v, uv, f)
    v, uv, f = [], [], []
    for k, (rb, z0, z1) in enumerate([(2.15, 3.1, 5.4), (1.75, 4.3, 6.6), (1.30, 5.5, 7.7), (0.85, 6.6, 8.8)]):
        _add_cone(v, uv, f, rb, z0, z1, segs=12, jitter=0.14, seed=10 + k)
    _write_obj(mesh_dir / "pine_foliage.obj", v, uv, f)

    # Birch tree (slender white trunk + airy golden-green crown cluster)
    v, uv, f = [], [], []
    _add_tapered_cylinder(v, uv, f, 0.24, 0.10, -0.3, 6.2, segs=10, wobble=0.05, seed=2)
    _write_obj(mesh_dir / "birch_trunk.obj", v, uv, f)
    v, uv, f = [], [], []
    for k, (cx, cy, cz, rx, ry, rz) in enumerate([
        (0.0, 0.0, 5.6, 1.45, 1.40, 1.55),
        (0.75, 0.45, 4.8, 0.95, 0.90, 0.95),
        (-0.65, -0.50, 5.0, 1.05, 0.95, 1.00),
        (0.20, -0.70, 6.5, 0.95, 0.90, 1.05),
    ]):
        _add_blob_sphere(v, uv, f, cx, cy, cz, rx, ry, rz, rings=6, segs=10, seed=20 + k)
    _write_obj(mesh_dir / "birch_foliage.obj", v, uv, f)

    # Oak tree (broad sturdy trunk + wide canopy above 3.3m)
    v, uv, f = [], [], []
    _add_tapered_cylinder(v, uv, f, 0.48, 0.26, -0.3, 5.0, segs=14, wobble=0.06, seed=3)
    _write_obj(mesh_dir / "oak_trunk.obj", v, uv, f)
    v, uv, f = [], [], []
    for k, (cx, cy, cz, rx, ry, rz) in enumerate([
        (0.0, 0.0, 5.4, 2.25, 2.15, 1.55),
        (1.25, 0.65, 4.6, 1.35, 1.25, 1.05),
        (-1.20, 0.55, 4.8, 1.30, 1.35, 1.10),
        (-0.45, -1.25, 4.7, 1.40, 1.25, 1.05),
        (0.65, -1.05, 5.8, 1.30, 1.20, 1.05),
    ]):
        _add_blob_sphere(v, uv, f, cx, cy, cz, rx, ry, rz, rings=6, segs=10, seed=30 + k)
    _write_obj(mesh_dir / "oak_foliage.obj", v, uv, f)

    # Boulder & fallen log props
    v, uv, f = [], [], []
    _add_blob_sphere(v, uv, f, 0.0, 0.0, 0.22, 0.65, 0.48, 0.36, rings=6, segs=9, seed=55)
    _write_obj(mesh_dir / "boulder.obj", v, uv, f)

    v, uv, f = [], [], []
    _add_tapered_cylinder(v, uv, f, 0.16, 0.12, -1.3, 1.3, segs=10, wobble=0.05, seed=66)
    _write_obj(mesh_dir / "fallen_log.obj", v, uv, f)

    # Undulating forest terrain mesh (144m x 144m, 64x64 grid for extended gauntlet runs)
    half = 72.0
    n = 64
    verts, uvs, faces = [], [], []
    for iy in range(n + 1):
        y = -half + 2.0 * half * (iy / n)
        for ix in range(n + 1):
            x = -half + 2.0 * half * (ix / n)
            z = ground_height(x, y)
            verts.append((x, y, z))
            uvs.append((x / 4.5, y / 4.5))
    stride = n + 1
    for iy in range(n):
        for ix in range(n):
            a = iy * stride + ix + 1
            b = a + 1
            c = a + stride
            d = c + 1
            faces.append((a, b, d))
            faces.append((a, d, c))
    _write_obj(mesh_dir / "forest_terrain.obj", verts, uvs, faces)


def _patch_dae_outfit(src_dae: Path, dst_dae: Path, shirt_rgba: str, pants_rgba: str) -> None:
    """Patch embedded COLLADA <effect> diffuse & ambient RGB colors for distinct hiker outfits."""
    import re
    xml_txt = src_dae.read_text(encoding="utf-8", errors="ignore")

    def _replace_effect(text: str, effect_id: str, new_rgba: str) -> str:
        pat = rf'(<effect id="{re.escape(effect_id)}">.*?</effect>)'
        def _sub_eff(m):
            blk = m.group(1)
            blk = re.sub(r'(<color sid="ambient">)[^<]+(</color>)', rf'\g<1>{new_rgba}\g<2>', blk)
            blk = re.sub(r'(<color sid="diffuse">)[^<]+(</color>)', rf'\g<1>{new_rgba}\g<2>', blk)
            return blk
        return re.sub(pat, _sub_eff, text, count=1, flags=re.DOTALL)

    xml_txt = _replace_effect(xml_txt, "sweater-green-effect", shirt_rgba)
    xml_txt = _replace_effect(xml_txt, "jeans-blue-effect", pants_rgba)
    dst_dae.write_text(xml_txt, encoding="utf-8")


def ensure_local_hiker_assets() -> bool:
    """Cache Gazebo walking actor DAE locally and generate distinct orange & cyan-slate variants."""
    actor_dir = MODELS_DIR / "walking_hiker"
    actor_dir.mkdir(parents=True, exist_ok=True)
    (actor_dir / "model.config").write_text(
        """<?xml version="1.0"?>
<model>
  <name>walking_hiker</name>
  <version>1.0</version>
  <sdf version="1.9">model.sdf</sdf>
  <description>Local walking hiker COLLADA actor variants (safety-orange target vs cyan-slate distractor)</description>
</model>
"""
    )
    dae_path = actor_dir / "walk.dae"
    if not dae_path.exists():
        # Check Gazebo local cache first
        for cand in [
            Path.home() / ".gz" / "fuel" / "fuel.gazebosim.org" / "mingfei" / "models" / "actor",
        ]:
            hits = list(cand.rglob("walk.dae")) if cand.exists() else []
            if hits:
                shutil.copy2(hits[0], dae_path)
                break
    if not dae_path.exists():
        try:
            print(f"[assets] Downloading {WALK_DAE_URL} -> {dae_path}")
            urllib.request.urlretrieve(WALK_DAE_URL, str(dae_path))
        except Exception as exc:
            print(f"[assets] WARNING: Could not download walk.dae ({exc}); will use URL fallback.")
            return False

    # Generate genuinely distinct COLLADA actor meshes (embedded <effect> colors used by Gazebo ogre2!)
    orange_dae = actor_dir / "walk_orange_blue.dae"
    olive_dae = actor_dir / "walk_olive_gray.dae"
    _patch_dae_outfit(dae_path, orange_dae, "0.90 0.30 0.05 1", "0.06 0.10 0.30 1")
    _patch_dae_outfit(dae_path, olive_dae, "0.08 0.44 0.58 1", "0.18 0.19 0.21 1")
    return orange_dae.exists() and olive_dae.exists()


def _point_to_segment_dist(px: float, py: float, ax: float, ay: float, bx: float, by: float) -> float:
    vx, vy = bx - ax, by - ay
    wx, wy = px - ax, py - ay
    c1 = vx * wx + vy * wy
    if c1 <= 0:
        return math.hypot(px - ax, py - ay)
    c2 = vx * vx + vy * vy
    if c2 <= c1:
        return math.hypot(px - bx, py - by)
    t = c1 / c2
    return math.hypot(px - (ax + t * vx), py - (ay + t * vy))


def _dist_to_any_actor_path(x: float, y: float, actors: List[dict]) -> float:
    d_min = 1e9
    for act in actors:
        wps = act["waypoints"]
        n = len(wps)
        end = n if act.get("loop", False) else n - 1
        for i in range(end):
            ax, ay = wps[i]
            bx, by = wps[(i + 1) % n]
            d_min = min(d_min, _point_to_segment_dist(x, y, ax, ay, bx, by))
    return d_min


def _build_actor_script_xml(actor: dict) -> Tuple[str, List[dict]]:
    """Build subdivided constant-speed trajectory waypoints along actor path.

    Subdividing segments to <= 1.0 m keeps Gazebo's Catmull-Rom spline (tension=0.5)
    aligned with piecewise-linear _interp_actor_pose() to within < 0.03 m.
    For non-looping actors, we append a +180 s terminal hold waypoint and always emit
    <loop>true</loop> to bypass Gazebo Harmonic's broken <loop>false</loop> actor branch.
    """
    wps = actor["waypoints"]
    speed = max(float(actor["speed_m_s"]), 0.2)
    loop = bool(actor.get("loop", False))
    n = len(wps)
    seg_count = n if loop else max(0, n - 1)
    t = 0.0
    timed: List[dict] = []

    for i in range(seg_count):
        ax, ay = float(wps[i][0]), float(wps[i][1])
        bx, by = float(wps[(i + 1) % n][0]), float(wps[(i + 1) % n][1])
        dist = math.hypot(bx - ax, by - ay)
        steps = max(1, int(math.ceil(dist / 1.0)))
        seg_yaw = math.atan2(by - ay, bx - ax) if dist > 1e-4 else 0.0
        for s in range(steps):
            u = s / float(steps)
            x = ax + u * (bx - ax)
            y = ay + u * (by - ay)
            z = ground_height(x, y) + 0.96
            timed.append({"time": t, "x": x, "y": y, "z": z, "yaw": seg_yaw})
            t += (dist / float(steps)) / speed

    if loop:
        x0, y0 = float(wps[0][0]), float(wps[0][1])
        z0 = ground_height(x0, y0) + 0.96
        timed.append({"time": t, "x": x0, "y": y0, "z": z0, "yaw": timed[0]["yaw"] if timed else 0.0})
    elif n > 0:
        xe, ye = float(wps[-1][0]), float(wps[-1][1])
        ze = ground_height(xe, ye) + 0.96
        last_yaw = timed[-1]["yaw"] if timed else 0.0
        timed.append({"time": t, "x": xe, "y": ye, "z": ze, "yaw": last_yaw})
        # Terminal hold waypoint (+180 s) keeps actor waiting calmly at destination under <loop>true</loop>
        hx = xe + 0.02 * math.cos(last_yaw)
        hy = ye + 0.02 * math.sin(last_yaw)
        timed.append({"time": t + 180.0, "x": hx, "y": hy, "z": ground_height(hx, hy) + 0.96, "yaw": last_yaw})

    wp_lines = []
    for p in timed:
        wp_lines.append(
            f'          <waypoint><time>{p["time"]:.3f}</time>'
            f'<pose>{p["x"]:.3f} {p["y"]:.3f} {p["z"]:.3f} 0 0 {p["yaw"]:.3f}</pose></waypoint>'
        )
    return "\n".join(wp_lines), timed


def _tree_model_xml(idx: int, x: float, y: float, kind: str, radius: float, scale: float, yaw: float, has_collision: bool = True) -> str:
    zg = ground_height(x, y)
    mesh_uri = "model://forest_assets/meshes"
    tex_uri = "model://forest_assets/textures"
    trunk_tex = "birch_albedo.png" if kind == "birch" else "bark_albedo.png"
    fol_tex = f"{kind}_foliage_albedo.png"
    trunk_h = 5.4 * scale
    col_xml = ""
    if has_collision:
        col_xml = f"""
        <collision name="trunk_col">
          <pose>0 0 {trunk_h * 0.5:.3f} 0 0 0</pose>
          <geometry><cylinder><radius>{radius:.3f}</radius><length>{trunk_h:.3f}</length></cylinder></geometry>
        </collision>"""
    return f"""
    <model name="tree_{idx}_{kind}">
      <static>true</static>
      <pose>{x:.3f} {y:.3f} {zg:.3f} 0 0 {yaw:.3f}</pose>
      <link name="link">{col_xml}
        <visual name="trunk_vis">
          <cast_shadows>{str(has_collision).lower()}</cast_shadows>
          <geometry><mesh><uri>{mesh_uri}/{kind}_trunk.obj</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>
          <material>
            <ambient>0.9 0.9 0.9 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <specular>0.06 0.06 0.06 1</specular>
            <pbr><metal>
              <albedo_map>{tex_uri}/{trunk_tex}</albedo_map>
              <normal_map>{tex_uri}/bark_normal.png</normal_map>
              <roughness>0.92</roughness><metalness>0.0</metalness>
            </metal></pbr>
          </material>
        </visual>
        <visual name="foliage_vis">
          <cast_shadows>false</cast_shadows>
          <geometry><mesh><uri>{mesh_uri}/{kind}_foliage.obj</uri><scale>{scale:.3f} {scale:.3f} {scale:.3f}</scale></mesh></geometry>
          <material>
            <ambient>0.85 0.9 0.82 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <specular>0.08 0.08 0.08 1</specular>
            <pbr><metal>
              <albedo_map>{tex_uri}/{fol_tex}</albedo_map>
              <normal_map>{tex_uri}/foliage_normal.png</normal_map>
              <roughness>0.85</roughness><metalness>0.0</metalness>
            </metal></pbr>
          </material>
        </visual>
      </link>
    </model>"""


def generate_scenario_world(scenario_path: Path, has_local_hiker: bool) -> Path:
    cfg = yaml.safe_load(scenario_path.read_text())
    name = cfg["name"]
    rng = np.random.default_rng(int(cfg["seed"]))
    trees: List[dict] = []

    # Place explicit trap/occlusion trees first
    for i, et in enumerate(cfg.get("explicit_trees", [])):
        kind = et.get("kind", "oak")
        radius = float(et.get("radius", 0.34))
        base_r = {"pine": 0.30, "birch": 0.22, "oak": 0.42}[kind]
        scale = float(np.clip(radius / base_r, 0.85, 1.45))
        trees.append({
            "name": f"tree_{i}_{kind}",
            "x": float(et["x"]),
            "y": float(et["y"]),
            "radius": radius,
            "kind": kind,
            "scale": scale,
            "yaw": float(rng.uniform(0, 2 * math.pi)),
        })

    target_count = int(cfg["tree_count"])
    min_spacing = float(cfg["min_tree_spacing_m"])
    corridor_hw = float(cfg["clear_corridor_half_width_m"])
    bounds = cfg.get("world_bounds", [-12.0, 36.0, -18.0, 18.0])
    x_min, x_max, y_min, y_max = map(float, bounds)
    actors = cfg["actors"]
    attempts = 0
    while len(trees) < target_count and attempts < 14000:
        attempts += 1
        x = float(rng.uniform(x_min, x_max))
        y = float(rng.uniform(y_min, y_max))
        if math.hypot(x, y) < 3.4:
            continue
        if _dist_to_any_actor_path(x, y, actors) < corridor_hw:
            continue
        if any(math.hypot(x - t["x"], y - t["y"]) < min_spacing for t in trees):
            continue
        kind = str(rng.choice(["pine", "pine", "birch", "oak"]))
        scale = float(rng.uniform(0.85, 1.25))
        base_r = {"pine": 0.30, "birch": 0.22, "oak": 0.42}[kind]
        trees.append({
            "name": f"tree_{len(trees)}_{kind}",
            "x": x,
            "y": y,
            "radius": round(base_r * scale, 3),
            "kind": kind,
            "scale": round(scale, 3),
            "yaw": float(rng.uniform(0, 2 * math.pi)),
        })

    # Decorative boulders & fallen logs outside paths (visual flavor for demo video)
    props_xml = []
    mesh_uri = "model://forest_assets/meshes"
    tex_uri = "model://forest_assets/textures"
    n_boulders = int(cfg.get("boulder_count", 18))
    for b_i in range(n_boulders):
        bx = float(rng.uniform(x_min + 3.0, x_max - 2.0))
        by = float(rng.uniform(y_min + 3.0, y_max - 3.0))
        if math.hypot(bx, by) < 3.0 or _dist_to_any_actor_path(bx, by, actors) < 1.3:
            continue
        bz = ground_height(bx, by) - 0.05
        sc = float(rng.uniform(0.6, 1.35))
        props_xml.append(f"""
    <model name="boulder_{b_i}">
      <static>true</static>
      <pose>{bx:.3f} {by:.3f} {bz:.3f} 0 0 {rng.uniform(0, 6.28):.3f}</pose>
      <link name="link">
        <visual name="vis">
          <cast_shadows>true</cast_shadows>
          <geometry><mesh><uri>{mesh_uri}/boulder.obj</uri><scale>{sc:.3f} {sc:.3f} {sc:.3f}</scale></mesh></geometry>
          <material>
            <ambient>0.85 0.85 0.82 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <specular>0.06 0.06 0.06 1</specular>
            <pbr><metal><albedo_map>{tex_uri}/rock_albedo.png</albedo_map><roughness>0.94</roughness><metalness>0.0</metalness></metal></pbr>
          </material>
        </visual>
      </link>
    </model>""")

    # Distant horizon ring of visual-only pines so the forest never drops off onto an empty plane
    horizon_xml = []
    h_cx, h_cy = map(float, cfg.get("horizon_center", [10.0, 0.0]))
    h_rad_base = float(cfg.get("horizon_radius", 37.5))
    h_count = int(cfg.get("horizon_count", 24))
    for h_i in range(h_count):
        ang = 2.0 * math.pi * (h_i / float(h_count)) + float(rng.uniform(-0.07, 0.07))
        rad = float(rng.uniform(h_rad_base - 3.5, h_rad_base + 3.5))
        hx = h_cx + rad * math.cos(ang)
        hy = h_cy + rad * math.sin(ang)
        horizon_xml.append(
            _tree_model_xml(1000 + h_i, hx, hy, "pine", 0.34, float(rng.uniform(1.05, 1.45)), float(rng.uniform(0, 6.28)), has_collision=False)
        )

    # Build walking actors + paired kinematic torso proxy models (guarantee RGB-D depth + LiDAR returns!)
    actors_xml = []
    actor_meta = []
    for act in actors:
        a_name = act["name"]
        jacket = act.get("jacket_variant", "orange_blue")
        if has_local_hiker:
            dae_uri = "model://walking_hiker/walk_orange_blue.dae" if jacket == "orange_blue" else "model://walking_hiker/walk_olive_gray.dae"
        else:
            dae_uri = WALK_DAE_URL
        col = (0.90, 0.30, 0.05) if jacket == "orange_blue" else (0.08, 0.44, 0.58)
        wp_xml, timed = _build_actor_script_xml(act)
        actor_meta.append({
            "name": a_name,
            "role": act["role"],
            "jacket_variant": jacket,
            "delay_start": ACTOR_DELAY_START_SEC,
            "loop": bool(act.get("loop", False)),
            "speed_m_s": float(act["speed_m_s"]),
            "timed_waypoints": timed,
        })
        p0 = timed[0]
        # Note: static=false kinematic torso proxy moved by world_helper_node along exact same
        # subdivided trajectory (raw sim clock). Always emit <loop>true</loop> + tension="0.5"
        # with a +180 s terminal hold waypoint for one-way paths so Gazebo Harmonic never stalls
        # the visual <actor> at waypoint 0 while keeping proxy & actor within < 0.03 m.
        actors_xml.append(f"""
    <actor name="{a_name}">
      <skin>
        <filename>{dae_uri}</filename>
        <scale>1.0</scale>
      </skin>
      <animation name="walk">
        <filename>{dae_uri}</filename>
        <interpolate_x>true</interpolate_x>
      </animation>
      <script>
        <loop>true</loop>
        <delay_start>{ACTOR_DELAY_START_SEC:.1f}</delay_start>
        <auto_start>true</auto_start>
        <trajectory id="0" type="walk" tension="0.5">
{wp_xml}
        </trajectory>
      </script>
    </actor>
    <model name="{a_name}_proxy">
      <pose>{p0["x"]:.3f} {p0["y"]:.3f} {p0["z"]:.3f} 0 0 {p0["yaw"]:.3f}</pose>
      <link name="torso_link">
        <gravity>false</gravity>
        <kinematic>true</kinematic>
        <collision name="torso_col">
          <pose>0 0 0.08 0 0 0</pose>
          <geometry><capsule><radius>0.12</radius><length>0.65</length></capsule></geometry>
        </collision>
        <visual name="torso_vis">
          <pose>0 0 0.18 0 0 0</pose>
          <cast_shadows>false</cast_shadows>
          <geometry><capsule><radius>0.072</radius><length>0.40</length></capsule></geometry>
          <material>
            <ambient>{col[0]:.2f} {col[1]:.2f} {col[2]:.2f} 1</ambient>
            <diffuse>{col[0]:.2f} {col[1]:.2f} {col[2]:.2f} 1</diffuse>
            <specular>0.0 0.0 0.0 1</specular>
          </material>
        </visual>
      </link>
    </model>""")

    # Dedicated 3rd-person smooth chase cinema camera (1280x720 @ 30 Hz, positioned by chase_cam_node)
    cinema_xml = """
    <model name="cinema_cam">
      <pose>-4.2 0.0 3.0 0 0.25 0</pose>
      <link name="cam_link">
        <gravity>false</gravity>
        <kinematic>true</kinematic>
        <sensor name="cinema_camera" type="camera">
          <always_on>true</always_on>
          <update_rate>20</update_rate>
          <topic>/cinema/image_raw</topic>
          <camera>
            <horizontal_fov>1.18</horizontal_fov>
            <image><width>960</width><height>540</height><format>R8G8B8</format></image>
            <clip><near>0.2</near><far>45.0</far></clip>
          </camera>
        </sensor>
      </link>
    </model>"""

    trees_xml = "\n".join(
        _tree_model_xml(i, t["x"], t["y"], t["kind"], t["radius"], t["scale"], t["yaw"])
        for i, t in enumerate(trees)
    )
    fog_density = float(cfg.get("fog_density", 0.017))

    world_sdf = f"""<?xml version="1.0" ?>
<sdf version="1.9">
  <world name="{name}">
    <physics name="250hz" type="ode">
      <max_step_size>0.004</max_step_size>
      <real_time_factor>1.0</real_time_factor>
      <real_time_update_rate>250</real_time_update_rate>
    </physics>

    <plugin filename="gz-sim-physics-system" name="gz::sim::systems::Physics"/>
    <plugin filename="gz-sim-user-commands-system" name="gz::sim::systems::UserCommands"/>
    <plugin filename="gz-sim-scene-broadcaster-system" name="gz::sim::systems::SceneBroadcaster"/>
    <plugin filename="gz-sim-sensors-system" name="gz::sim::systems::Sensors">
      <render_engine>ogre2</render_engine>
    </plugin>
    <plugin filename="gz-sim-imu-system" name="gz::sim::systems::Imu"/>
    <plugin filename="gz-sim-air-pressure-system" name="gz::sim::systems::AirPressure"/>
    <plugin filename="gz-sim-navsat-system" name="gz::sim::systems::NavSat"/>
    <plugin filename="gz-sim-magnetometer-system" name="gz::sim::systems::Magnetometer"/>
    <plugin filename="gz-sim-contact-system" name="gz::sim::systems::Contact"/>
    <magnetic_field>6e-06 2.3e-05 -4.2e-05</magnetic_field>
    <spherical_coordinates>
      <surface_model>EARTH_WGS84</surface_model>
      <world_frame_orientation>ENU</world_frame_orientation>
      <latitude_deg>47.397971</latitude_deg>
      <longitude_deg>8.546164</longitude_deg>
      <elevation>488.0</elevation>
    </spherical_coordinates>

    <scene>
      <ambient>0.46 0.49 0.52 1.0</ambient>
      <background>0.72 0.80 0.88 1.0</background>
      <shadows>true</shadows>
      <grid>false</grid>
      <sky>
        <time>16.6</time>
        <clouds><speed>1.2</speed></clouds>
      </sky>
      <fog>
        <type>exp2</type>
        <color>0.78 0.82 0.85 1.0</color>
        <density>{fog_density:.4f}</density>
      </fog>
    </scene>

    <light type="directional" name="golden_sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 25 0 0 0</pose>
      <diffuse>1.0 0.91 0.78 1</diffuse>
      <specular>0.35 0.30 0.22 1</specular>
      <direction>-0.55 0.28 -0.78</direction>
    </light>
    <light type="directional" name="sky_fill">
      <cast_shadows>false</cast_shadows>
      <pose>0 0 20 0 0 0</pose>
      <diffuse>0.32 0.40 0.52 1</diffuse>
      <specular>0.0 0.0 0.0 1</specular>
      <direction>0.6 -0.3 -0.7</direction>
    </light>

    <model name="forest_terrain">
      <static>true</static>
      <link name="link">
        <collision name="col">
          <geometry><plane><normal>0 0 1</normal><size>180 180</size></plane></geometry>
        </collision>
        <visual name="vis">
          <cast_shadows>false</cast_shadows>
          <geometry><mesh><uri>{mesh_uri}/forest_terrain.obj</uri></mesh></geometry>
          <material>
            <ambient>0.9 0.9 0.9 1</ambient>
            <diffuse>1 1 1 1</diffuse>
            <pbr><metal>
              <albedo_map>{tex_uri}/forest_floor_albedo.png</albedo_map>
              <normal_map>{tex_uri}/forest_floor_normal.png</normal_map>
              <roughness_map>{tex_uri}/forest_floor_roughness.png</roughness_map>
              <metalness>0.0</metalness>
            </metal></pbr>
          </material>
        </visual>
      </link>
    </model>

    <model name="launch_pad">
      <static>true</static>
      <pose>0 0 0.015 0 0 0</pose>
      <link name="link">
        <visual name="pad_vis">
          <geometry><cylinder><radius>0.85</radius><length>0.03</length></cylinder></geometry>
          <material><ambient>0.22 0.24 0.26 1</ambient><diffuse>0.28 0.30 0.33 1</diffuse></material>
        </visual>
        <visual name="ring_vis">
          <pose>0 0 0.016 0 0 0</pose>
          <geometry><cylinder><radius>0.55</radius><length>0.005</length></cylinder></geometry>
          <material><ambient>0.95 0.55 0.10 1</ambient><diffuse>0.95 0.55 0.10 1</diffuse></material>
        </visual>
      </link>
    </model>
    <include>
      <uri>model://x500_forest</uri>
      <name>x500_forest</name>
      <pose>0 0 0.24 0 0 0</pose>
    </include>
{trees_xml}
{"".join(horizon_xml)}
{"".join(props_xml)}
{"".join(actors_xml)}
{cinema_xml}
  </world>
</sdf>
"""
    WORLDS_DIR.mkdir(parents=True, exist_ok=True)
    out_sdf = WORLDS_DIR / f"{name}.sdf"
    out_sdf.write_text(world_sdf)

    meta = {
        "name": name,
        "duration_sec": float(cfg.get("duration_sec", 90.0)),
        "trees": trees,
        "actors": actor_meta,
    }
    (WORLDS_DIR / f"{name}_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[world] Generated {out_sdf.name}: {len(trees)} trees, {len(actors)} actors, fog={fog_density}")
    return out_sdf


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--all", action="store_true", help="Generate all scenarios")
    parser.add_argument("--scenario", type=str, default=None)
    args = parser.parse_args()

    write_pbr_textures()
    write_meshes()
    has_local = ensure_local_hiker_assets()
    # Clean legacy un-wrapped model subdirectories so all assets live cleanly inside model://forest_assets
    for legacy in (MODELS_DIR / "meshes", MODELS_DIR / "textures"):
        if legacy.exists():
            shutil.rmtree(legacy, ignore_errors=True)

    if args.scenario:
        generate_scenario_world(SCENARIOS_DIR / f"{args.scenario}.yaml", has_local)
    else:
        default_yaml = SCENARIOS_DIR / "test_environment.yaml"
        if default_yaml.exists():
            generate_scenario_world(default_yaml, has_local)
        else:
            for sp in sorted(SCENARIOS_DIR.glob("*.yaml")):
                cfg = yaml.safe_load(sp.read_text()) or {}
                if isinstance(cfg, dict) and "actors" in cfg and "tree_count" in cfg:
                    generate_scenario_world(sp, has_local)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
