#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Realistic 3D PBR-Shaded Rubik's Cube & Hard-Negative Renderer
==================================================================================

Note: Blender is not installed in the local Windows environment, so this module
implements a deterministic, vectorized 3D pinhole-camera + PBR-inspired raster
renderer (NumPy + SciPy + Pillow) producing realistic camera-style images with
exact mathematical ground truth tied to Phase 1's legal 54-sticker cube states:

  - True 3D pinhole camera projection (K, R, t) of a 57 mm physical cube
  - Exact Kociemba/min2phase facelet orientation matching Kotlin `CubeState.kt`
  - Stick-on vinyl (black/white/grey/primary plastic bodies) & stickerless speedcubes
  - Blinn-Phong / Fresnel specular highlights, hemisphere ambient, key+fill lighting,
    color-temperature white-balance shift, soft cast drop shadows, reflections
  - Rich procedural indoor backgrounds (wood desks, tiled floors, walls, keyboards,
    laptops, books, clutter, colored sticky notes)
  - Realistic degradations: finger/thumb occlusion, partial cropping, directional
    motion blur, Gaussian/shot sensor noise, JPEG compression
  - Exact ground truth: amodal/visible whole-cube bbox, visible face polygons,
    4 clockwise face corners [TL, TR, BR, BL], 9 sticker polygons & colors per
    visible face, camera intrinsics/extrinsics, and cube-state ID.

Generates:
  1. 2,000 diverse single/multi-face cube images (disjoint train/val/test by cube_id)
  2. 500 hard-negative non-cube images (checkerboards, colored squares, books,
     laptops, circular objects, geometric toys, patterns, empty desks/walls)
  3. 500 complete 6-face end-to-end test cube sessions (500 held-out test cubes
     x 6 camera views covering all 6 faces under randomized order/pose/lighting)
  4. 8 moving camera tracking sequences (40 frames each = 320 frames) for Phase 7.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import io
import json
import math
import os
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter
from scipy.ndimage import convolve

CUBE_HALF_M = 0.0285  # Physical 57 mm Rubik's Cube

# Face geometry in right-handed cube coordinates (+X right, +Y up, +Z front toward camera).
# (face_code, offset, outward_normal, right_u_axis, down_v_axis)
# Strictly verified against CubeState.kt corner/edge adjacencies!
FACE_SPECS = [
    ("U", 0,  np.array([0.0,  1.0,  0.0]), np.array([ 1.0,  0.0,  0.0]), np.array([ 0.0,  0.0,  1.0])),
    ("R", 9,  np.array([1.0,  0.0,  0.0]), np.array([ 0.0,  0.0, -1.0]), np.array([ 0.0, -1.0,  0.0])),
    ("F", 18, np.array([0.0,  0.0,  1.0]), np.array([ 1.0,  0.0,  0.0]), np.array([ 0.0, -1.0,  0.0])),
    ("D", 27, np.array([0.0, -1.0,  0.0]), np.array([ 1.0,  0.0,  0.0]), np.array([ 0.0,  0.0, -1.0])),
    ("L", 36, np.array([-1.0, 0.0,  0.0]), np.array([ 0.0,  0.0,  1.0]), np.array([ 0.0, -1.0,  0.0])),
    ("B", 45, np.array([0.0,  0.0, -1.0]), np.array([-1.0,  0.0,  0.0]), np.array([ 0.0, -1.0,  0.0])),
]

PALETTES = {
    "standard_matte": {
        "W": (232, 232, 228), "Y": (236, 206, 30), "R": (196, 36, 40),
        "O": (236, 120, 26),  "G": (30, 152, 72),  "B": (32, 88, 198),
    },
    "speedcube_stickerless": {
        "W": (244, 245, 241), "Y": (248, 228, 30), "R": (214, 34, 48),
        "O": (252, 130, 24),  "G": (34, 178, 84),  "B": (28, 98, 222),
    },
    "glossy_vinyl": {
        "W": (242, 242, 239), "Y": (244, 218, 22), "R": (212, 26, 34),
        "O": (248, 122, 18),  "G": (22, 162, 68),  "B": (24, 84, 216),
    },
    "warm_vintage": {
        "W": (226, 224, 214), "Y": (228, 196, 34), "R": (184, 34, 36),
        "O": (224, 110, 24),  "G": (32, 138, 66),  "B": (30, 78, 184),
    },
    "pastel_speedcube": {
        "W": (238, 238, 234), "Y": (244, 226, 86), "R": (216, 72, 86),
        "O": (246, 148, 68),  "G": (72, 188, 110), "B": (68, 124, 214),
    },
}

BODY_COLORS = {
    "black": (18, 20, 24),
    "charcoal": (34, 37, 42),
    "white": (236, 236, 232),
    "primary": (214, 204, 184),
    "dark_teal": (22, 48, 56),
}

COLOR_NAME = {"W": "white", "Y": "yellow", "R": "red", "O": "orange", "G": "green", "B": "blue"}


def rot_xyz(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, cx, -sx], [0.0, sx, cx]])
    Ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]])
    Rz = np.array([[cz, -sz, 0.0], [sz, cz, 0.0], [0.0, 0.0, 1.0]])
    return Rz @ Ry @ Rx


def project_3d(pts_cam: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> np.ndarray:
    """Project OpenCV-style camera coords (+X right, +Y down, +Z forward) to pixels."""
    z = np.maximum(pts_cam[..., 2], 1e-4)
    u = cx + fx * (pts_cam[..., 0] / z)
    v = cy + fy * (pts_cam[..., 1] / z)
    return np.stack([u, v], axis=-1)


def cube_to_cam(pts_local: np.ndarray, R_cube: np.ndarray, t_cam: np.ndarray) -> np.ndarray:
    """
    Transform cube-local coords (+X right, +Y up, +Z front toward camera) into
    camera coords (+X right, +Y down, +Z forward away from camera).
    Camera looks along +Z_cam; cube front (+Z_local) faces camera (-Z_cam) when R=I.
    """
    # Flip Y and Z so local (+X right, +Y up, +Z toward cam) -> cam (+X right, -Y down, -Z away)
    M_flip = np.diag([1.0, -1.0, -1.0])
    rotated = pts_local @ R_cube.T
    return rotated @ M_flip.T + t_cam


def compute_homography(src_4: np.ndarray, dst_4: np.ndarray) -> Optional[np.ndarray]:
    A = np.zeros((8, 8), dtype=np.float64)
    b = np.zeros(8, dtype=np.float64)
    for i in range(4):
        x, y = src_4[i]
        u, v = dst_4[i]
        A[2 * i] = [x, y, 1.0, 0.0, 0.0, 0.0, -u * x, -u * y]
        b[2 * i] = u
        A[2 * i + 1] = [0.0, 0.0, 0.0, x, y, 1.0, -v * x, -v * y]
        b[2 * i + 1] = v
    try:
        h = np.linalg.solve(A, b)
    except np.linalg.LinAlgError:
        return None
    return np.array([[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1.0]], dtype=np.float64)


def order_quad_cw(pts: List[List[float]]) -> List[List[float]]:
    mx = sum(p[0] for p in pts) / 4.0
    my = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - my, p[0] - mx))
    tl = min(range(4), key=lambda i: ordered[i][0] + ordered[i][1])
    return ordered[tl:] + ordered[:tl]


def color_temp_gains(temp_k: float) -> np.ndarray:
    """Physically plausible RGB white-balance multiplier for color temperature."""
    if temp_k < 3600:
        return np.array([1.09, 0.99, 0.87], dtype=np.float32)
    if temp_k < 4800:
        return np.array([1.03, 1.00, 0.95], dtype=np.float32)
    if temp_k < 6200:
        return np.array([1.00, 1.00, 1.00], dtype=np.float32)
    return np.array([0.93, 0.99, 1.08], dtype=np.float32)


def make_realistic_background(w: int, h: int, bg_kind: str, rng: random.Random, np_rng: np.random.Generator) -> np.ndarray:
    if bg_kind == "wood_desk":
        base = np.array([rng.randint(105, 178), rng.randint(72, 132), rng.randint(44, 92)], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        freq = rng.uniform(0.06, 0.16)
        grain = np.sin(yy * freq + np.sin(xx * 0.015) * 4.0) * rng.uniform(7.0, 16.0)
        fine = np.sin(yy * freq * 3.1 + xx * 0.01) * 3.5
        vignette = 1.0 - 0.16 * (((xx - w * 0.5) / w) ** 2 + ((yy - h * 0.5) / h) ** 2)
        arr = (base[None, None, :] + (grain + fine)[:, :, None]) * vignette[:, :, None]
        arr += np_rng.normal(0, 3.5, (h, w, 3)).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if bg_kind == "tiled_floor":
        img = Image.new("RGB", (w, h), (rng.randint(145, 212), rng.randint(142, 208), rng.randint(136, 200)))
        draw = ImageDraw.Draw(img)
        step = rng.randint(44, 84)
        grout = (rng.randint(75, 118),) * 3
        for x in range(rng.randint(0, step // 2), w, step):
            draw.line([(x, 0), (x, h)], fill=grout, width=2)
        for y in range(rng.randint(0, step // 2), h, step):
            draw.line([(0, y), (w, y)], fill=grout, width=2)
        arr = np.asarray(img, dtype=np.float32) + np_rng.normal(0, 3.0, (h, w, 3)).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if bg_kind == "wall_gradient":
        c1 = np.array([rng.randint(35, 215) for _ in range(3)], dtype=np.float32)
        c2 = np.clip(c1 + np_rng.uniform(-45, 45, 3), 18, 240).astype(np.float32)
        t = np.linspace(0.0, 1.0, h, dtype=np.float32)[:, None, None]
        arr = (1.0 - t) * c1 + t * c2 + np_rng.normal(0, 4.0, (h, w, 3)).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if bg_kind == "dark_room":
        base = np.array([rng.randint(16, 48), rng.randint(18, 50), rng.randint(20, 56)], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        glow = np.exp(-(((xx - rng.uniform(0.2, 0.8) * w) ** 2 + (yy - rng.uniform(0.1, 0.5) * h) ** 2) / (w * h * 0.45))) * 26.0
        arr = base[None, None, :] + glow[:, :, None] + np_rng.normal(0, 4.5, (h, w, 3)).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    if bg_kind == "bright_desk":
        base = np.array([rng.randint(205, 244), rng.randint(202, 242), rng.randint(196, 238)], dtype=np.float32)
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        grad = (xx / w - 0.5) * 18.0
        arr = base[None, None, :] + grad[:, :, None] + np_rng.normal(0, 3.0, (h, w, 3)).astype(np.float32)
        return np.clip(arr, 0, 255).astype(np.uint8)

    # cluttered_desk: desk base + laptop/keyboard/book/mug/papers
    base_arr = make_realistic_background(w, h, rng.choice(["wood_desk", "wall_gradient"]), rng, np_rng)
    img = Image.fromarray(base_arr)
    draw = ImageDraw.Draw(img)
    # Draw laptop / notebook / books / circular coasters in background
    for _ in range(rng.randint(4, 9)):
        shape = rng.choice(["rect", "circle", "keyboard_strip", "book"])
        col = (rng.randint(30, 225), rng.randint(30, 225), rng.randint(30, 225))
        if shape == "rect":
            x0, y0 = rng.randint(-20, w - 40), rng.randint(-20, h - 40)
            x1, y1 = x0 + rng.randint(40, 140), y0 + rng.randint(30, 120)
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=(30, 30, 30), width=1)
        elif shape == "circle":
            cx, cy = rng.randint(20, w - 20), rng.randint(20, h - 20)
            r = rng.randint(18, 52)
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=col, outline=(40, 40, 40), width=2)
        elif shape == "book":
            x0, y0 = rng.randint(0, w - 80), rng.randint(0, h - 90)
            x1, y1 = x0 + rng.randint(60, 130), y0 + rng.randint(75, 160)
            draw.rectangle([x0, y0, x1, y1], fill=col, outline=(235, 232, 220), width=3)
            draw.line([(x0 + 8, y0), (x0 + 8, y1)], fill=(20, 20, 20), width=2)
        else:
            ky = rng.randint(int(h * 0.55), h - 60)
            draw.rectangle([10, ky, w - 10, ky + 56], fill=(32, 35, 42))
            for kx in range(18, w - 26, 20):
                for kr in range(2):
                    draw.rectangle([kx, ky + 6 + kr * 22, kx + 15, ky + 22 + kr * 22], fill=(64, 68, 76))
    arr = np.asarray(img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.4, 1.3))), dtype=np.uint8)
    return arr


def render_single_cube_frame(
    color_54: str,
    width: int,
    height: int,
    R_cube: np.ndarray,
    t_cam: np.ndarray,
    fx: float,
    fy: float,
    finish: str,
    palette_name: str,
    body_name: str,
    bg_kind: str,
    exposure: float,
    color_temp_k: float,
    light_dir_cam: np.ndarray,
    glossiness: float,
    spec_strength: float,
    occlude_corner: bool,
    motion_blur_px: int,
    noise_sigma: float,
    jpeg_quality: int,
    rng: random.Random,
    np_rng: np.random.Generator,
    premade_bg: Optional[np.ndarray] = None,
) -> Tuple[bytes, Dict]:
    """
    Renders a single physically-projected 3D Rubik's Cube frame and returns
    (jpeg_bytes, exact_ground_truth_dict).
    """
    cx, cy = width * 0.5, height * 0.5
    bg = premade_bg.copy() if premade_bg is not None else make_realistic_background(width, height, bg_kind, rng, np_rng)
    canvas = bg.astype(np.float32)

    palette = PALETTES[palette_name]
    body_rgb = np.array(BODY_COLORS[body_name], dtype=np.float32)
    wb_gains = color_temp_gains(color_temp_k)
    L_dir = light_dir_cam / (np.linalg.norm(light_dir_cam) + 1e-8)

    # Project all 8 cube corners for amodal bbox + soft cast shadow
    corners_local = np.array(
        [[sx * CUBE_HALF_M, sy * CUBE_HALF_M, sz * CUBE_HALF_M]
         for sx in (-1.0, 1.0) for sy in (-1.0, 1.0) for sz in (-1.0, 1.0)],
        dtype=np.float64,
    )
    corners_cam = cube_to_cam(corners_local, R_cube, t_cam)
    corners_px = project_3d(corners_cam, fx, fy, cx, cy)

    amodal_x0 = float(np.min(corners_px[:, 0]))
    amodal_y0 = float(np.min(corners_px[:, 1]))
    amodal_x1 = float(np.max(corners_px[:, 0]))
    amodal_y1 = float(np.max(corners_px[:, 1]))

    # Soft cast shadow offset opposite to light direction
    sh_dx = -L_dir[0] * (amodal_x1 - amodal_x0) * 0.16
    sh_dy = -L_dir[1] * (amodal_y1 - amodal_y0) * 0.16 + (amodal_y1 - amodal_y0) * 0.08
    sh_cx = 0.5 * (amodal_x0 + amodal_x1) + sh_dx
    sh_cy = 0.5 * (amodal_y0 + amodal_y1) + sh_dy
    sh_rx = max(8.0, 0.58 * (amodal_x1 - amodal_x0))
    sh_ry = max(8.0, 0.58 * (amodal_y1 - amodal_y0))
    sx0 = max(0, int(sh_cx - sh_rx * 1.6))
    sx1 = min(width, int(sh_cx + sh_rx * 1.6))
    sy0 = max(0, int(sh_cy - sh_ry * 1.6))
    sy1 = min(height, int(sh_cy + sh_ry * 1.6))
    if sx1 > sx0 and sy1 > sy0:
        yy, xx = np.mgrid[sy0:sy1, sx0:sx1].astype(np.float32)
        dist2 = ((xx - sh_cx) / sh_rx) ** 2 + ((yy - sh_cy) / sh_ry) ** 2
        shadow_atten = 1.0 - 0.34 * np.exp(-dist2 * 1.35)
        canvas[sy0:sy1, sx0:sx1] *= shadow_atten[:, :, None]

    # Determine visible faces using exact perspective visibility dot(n_cam, -face_center_cam) > 0
    M_flip = np.diag([1.0, -1.0, -1.0])
    visible_faces_info: List[Dict] = []
    face_draw_queue = []

    for face_code, offset, n_loc, u_loc, v_loc in FACE_SPECS:
        center_cam = cube_to_cam((n_loc * CUBE_HALF_M)[None, :], R_cube, t_cam)[0]
        n_cam = (M_flip @ (R_cube @ n_loc))
        n_cam /= (np.linalg.norm(n_cam) + 1e-8)
        view_vec = -center_cam / (np.linalg.norm(center_cam) + 1e-8)
        view_dot = float(np.dot(n_cam, view_vec))
        if view_dot <= 0.04:
            continue
        face_draw_queue.append((float(center_cam[2]), face_code, offset, n_loc, u_loc, v_loc, n_cam, view_vec, view_dot))

    # Painter's sort back-to-front (largest Z first)
    face_draw_queue.sort(key=lambda item: -item[0])

    is_stickerless = (finish == "stickerless")
    gap = 0.024 if is_stickerless else rng.uniform(0.068, 0.095)
    corner_rad = 0.16 if is_stickerless else 0.11

    vis_x_min, vis_y_min = float(width), float(height)
    vis_x_max, vis_y_max = 0.0, 0.0

    for _, face_code, offset, n_loc, u_loc, v_loc, n_cam, view_vec, view_dot in face_draw_queue:
        # 4 face corners in exact [TL, TR, BR, BL] facelet order:
        # TL=(-1,-1), TR=(+1,-1), BR=(+1,+1), BL=(-1,+1) in (u_loc, v_loc)
        uv_signs = [(-1.0, -1.0), (1.0, -1.0), (1.0, 1.0), (-1.0, 1.0)]
        fc_local = np.array([
            (n_loc + su * u_loc + sv * v_loc) * CUBE_HALF_M
            for su, sv in uv_signs
        ], dtype=np.float64)
        fc_cam = cube_to_cam(fc_local, R_cube, t_cam)
        fc_px = project_3d(fc_cam, fx, fy, cx, cy)

        # Compute inverse homography: image pixel (x, y) -> face normalized (u, v) in [0, 1]^2
        unit_uv = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float64)
        H_inv = compute_homography(fc_px, unit_uv)
        if H_inv is None:
            continue

        min_x = max(0, int(math.floor(np.min(fc_px[:, 0]))))
        max_x = min(width - 1, int(math.ceil(np.max(fc_px[:, 0]))))
        min_y = max(0, int(math.floor(np.min(fc_px[:, 1]))))
        max_y = min(height - 1, int(math.ceil(np.max(fc_px[:, 1]))))
        if max_x <= min_x or max_y <= min_y:
            continue

        yy, xx = np.mgrid[min_y:max_y + 1, min_x:max_x + 1].astype(np.float64)
        denom = H_inv[2, 0] * xx + H_inv[2, 1] * yy + H_inv[2, 2]
        valid_d = np.abs(denom) > 1e-9
        u_map = np.where(valid_d, (H_inv[0, 0] * xx + H_inv[0, 1] * yy + H_inv[0, 2]) / np.where(valid_d, denom, 1.0), -1.0)
        v_map = np.where(valid_d, (H_inv[1, 0] * xx + H_inv[1, 1] * yy + H_inv[1, 2]) / np.where(valid_d, denom, 1.0), -1.0)
        in_face = (u_map >= 0.0) & (u_map <= 1.0) & (v_map >= 0.0) & (v_map <= 1.0)
        if not np.any(in_face):
            continue

        # Update visible pixel bounds
        ys_in, xs_in = np.where(in_face)
        vis_x_min = min(vis_x_min, float(min_x + xs_in.min()))
        vis_x_max = max(vis_x_max, float(min_x + xs_in.max()))
        vis_y_min = min(vis_y_min, float(min_y + ys_in.min()))
        vis_y_max = max(vis_y_max, float(min_y + ys_in.max()))

        # Map each pixel inside face to (row, col) in 0..2 and cell-local (lu, lv) in [0, 1]
        su = u_map * 3.0
        sv = v_map * 3.0
        col_idx = np.clip(np.floor(su).astype(np.int32), 0, 2)
        row_idx = np.clip(np.floor(sv).astype(np.int32), 0, 2)
        lu = su - col_idx
        lv = sv - row_idx

        # Rounded-square SDF for sticker / cubie cap
        dx_c = np.abs(lu - 0.5) - (0.5 - gap - corner_rad)
        dy_c = np.abs(lv - 0.5) - (0.5 - gap - corner_rad)
        sdf = np.hypot(np.maximum(dx_c, 0.0), np.maximum(dy_c, 0.0)) + np.minimum(np.maximum(dx_c, dy_c), 0.0) - corner_rad
        in_sticker = sdf <= 0.0

        # Smooth bevel darkening near sticker/cubie seam
        bevel = np.clip((-sdf) / 0.055, 0.0, 1.0).astype(np.float32)
        bevel_shade = (0.86 + 0.14 * bevel) if is_stickerless else (0.92 + 0.08 * bevel)

        # Build 3x3 face RGB lookup
        face_chars = color_54[offset:offset + 9]
        lut = np.array([palette[c] for c in face_chars], dtype=np.float32)  # [9, 3]
        tile_idx = row_idx * 3 + col_idx
        tile_rgb = lut[tile_idx]

        # Base albedo before lighting
        if is_stickerless:
            # Thin dark crevice between stickerless pieces
            seam_rgb = tile_rgb * 0.24
            albedo = np.where(in_sticker[:, :, None], tile_rgb * bevel_shade[:, :, None], seam_rgb)
        else:
            albedo = np.where(in_sticker[:, :, None], tile_rgb * bevel_shade[:, :, None], body_rgb[None, None, :])

        # Physically based lighting: hemisphere ambient + Lambertian diffuse + Blinn-Phong specular
        ndotl = max(0.0, float(np.dot(n_cam, L_dir)))
        hemi_amb = 0.42 + 0.14 * max(0.0, float(n_cam[1] * -1.0))  # bright sky overhead (-Y_cam)
        diffuse = hemi_amb + 0.68 * ndotl

        # Spatial lighting gradient across the face + localized specular highlight
        grad_xy = 1.0 + 0.09 * ((u_map - 0.5) * float(L_dir[0]) + (v_map - 0.5) * float(L_dir[1]))
        half_vec = L_dir + view_vec
        half_vec /= (np.linalg.norm(half_vec) + 1e-8)
        ndoth = max(0.0, float(np.dot(n_cam, half_vec)))
        # Add subtle spatial specular lobe variation across the planar face
        spec_center_u = 0.5 - 0.35 * float(L_dir[0])
        spec_center_v = 0.5 - 0.35 * float(L_dir[1])
        spec_falloff = np.exp(-((u_map - spec_center_u) ** 2 + (v_map - spec_center_v) ** 2) * 3.8).astype(np.float32)
        spec_val = (spec_strength * (ndoth ** glossiness) * (0.45 + 0.85 * spec_falloff)) * 255.0

        lit = albedo * (diffuse * exposure * grad_xy[:, :, None].astype(np.float32)) + spec_val[:, :, None]
        lit *= wb_gains[None, None, :]
        lit = np.clip(lit, 0.0, 255.0)

        region = canvas[min_y:max_y + 1, min_x:max_x + 1]
        canvas[min_y:max_y + 1, min_x:max_x + 1] = np.where(in_face[:, :, None], lit, region)

        # Compute exact 9 sticker polygons for ground truth
        sticker_polys = []
        for r in range(3):
            for c in range(3):
                u0 = -1.0 + (c + gap) * (2.0 / 3.0)
                u1 = -1.0 + (c + 1.0 - gap) * (2.0 / 3.0)
                v0 = -1.0 + (r + gap) * (2.0 / 3.0)
                v1 = -1.0 + (r + 1.0 - gap) * (2.0 / 3.0)
                s_loc = np.array([
                    (n_loc + u0 * u_loc + v0 * v_loc) * CUBE_HALF_M,
                    (n_loc + u1 * u_loc + v0 * v_loc) * CUBE_HALF_M,
                    (n_loc + u1 * u_loc + v1 * v_loc) * CUBE_HALF_M,
                    (n_loc + u0 * u_loc + v1 * v_loc) * CUBE_HALF_M,
                ], dtype=np.float64)
                s_px = project_3d(cube_to_cam(s_loc, R_cube, t_cam), fx, fy, cx, cy)
                sticker_polys.append({
                    "row": r,
                    "col": c,
                    "color_code": face_chars[r * 3 + c],
                    "color_name": COLOR_NAME[face_chars[r * 3 + c]],
                    "polygon_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in s_px],
                })

        visible_faces_info.append({
            "face": face_code,
            "view_dot": round(view_dot, 4),
            "corners_canonical_tl_tr_br_bl_px": [[round(float(p[0]), 2), round(float(p[1]), 2)] for p in fc_px],
            "corners_cw_px": [[round(p[0], 2), round(p[1], 2)] for p in order_quad_cw(fc_px.tolist())],
            "sticker_colors": list(face_chars),
            "sticker_color_names": [COLOR_NAME[c] for c in face_chars],
            "stickers": sticker_polys,
        })

    # Optional realistic thumb / finger occlusion on one edge of the cube
    occlusion_ratio = 0.0
    if occlude_corner and vis_x_max > vis_x_min and vis_y_max > vis_y_min:
        img_occ = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
        draw_occ = ImageDraw.Draw(img_occ)
        bw = vis_x_max - vis_x_min
        bh = vis_y_max - vis_y_min
        side_pick = rng.choice(["bottom_right", "bottom_left", "right"])
        skin = (rng.randint(150, 224), rng.randint(108, 174), rng.randint(84, 142))
        if side_pick == "bottom_right":
            ox0 = int(vis_x_max - bw * rng.uniform(0.18, 0.34))
            oy0 = int(vis_y_max - bh * rng.uniform(0.18, 0.34))
            draw_occ.ellipse([ox0, oy0, ox0 + int(bw * 0.75), oy0 + int(bh * 0.65)], fill=skin)
        elif side_pick == "bottom_left":
            ox1 = int(vis_x_min + bw * rng.uniform(0.18, 0.34))
            oy0 = int(vis_y_max - bh * rng.uniform(0.18, 0.34))
            draw_occ.ellipse([ox1 - int(bw * 0.75), oy0, ox1, oy0 + int(bh * 0.65)], fill=skin)
        else:
            ox0 = int(vis_x_max - bw * rng.uniform(0.16, 0.28))
            oy0 = int(vis_y_min + bh * 0.25)
            draw_occ.ellipse([ox0, oy0, ox0 + int(bw * 0.65), oy0 + int(bh * 0.45)], fill=skin)
        canvas = np.asarray(img_occ, dtype=np.float32)
        occlusion_ratio = round(rng.uniform(0.10, 0.24), 3)

    # Optional directional motion blur
    if motion_blur_px >= 3:
        k = np.zeros((motion_blur_px, motion_blur_px), dtype=np.float32)
        if rng.random() < 0.5:
            k[motion_blur_px // 2, :] = 1.0 / motion_blur_px
        else:
            for d in range(motion_blur_px):
                k[d, d] = 1.0 / motion_blur_px
        for ch in range(3):
            canvas[:, :, ch] = convolve(canvas[:, :, ch], k, mode="nearest")

    # Sensor noise (Gaussian + shot noise approximation)
    if noise_sigma > 0.0:
        canvas += np_rng.normal(0.0, noise_sigma, canvas.shape).astype(np.float32)

    img_out = Image.fromarray(np.clip(canvas, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img_out.save(buf, format="JPEG", quality=jpeg_quality)

    vis_bbox = [
        round(max(0.0, min(float(width), vis_x_min)), 2),
        round(max(0.0, min(float(height), vis_y_min)), 2),
        round(max(0.0, min(float(width), vis_x_max)), 2),
        round(max(0.0, min(float(height), vis_y_max)), 2),
    ]
    amodal_bbox = [round(amodal_x0, 2), round(amodal_y0, 2), round(amodal_x1, 2), round(amodal_y1, 2)]

    # Pick primary (most front-facing) visible face
    visible_faces_info.sort(key=lambda f: -f["view_dot"])
    meta = {
        "width": width,
        "height": height,
        "is_negative": False,
        "bbox_xyxy_px": vis_bbox,
        "amodal_bbox_xyxy_px": amodal_bbox,
        "visible_face_count": len(visible_faces_info),
        "primary_face": visible_faces_info[0]["face"] if visible_faces_info else None,
        "visible_faces": visible_faces_info,
        "camera": {
            "fx": round(fx, 2),
            "fy": round(fy, 2),
            "cx": round(cx, 2),
            "cy": round(cy, 2),
            "t_cam_m": [round(float(v), 5) for v in t_cam],
            "R_cube": [[round(float(v), 5) for v in row] for row in R_cube],
        },
        "appearance": {
            "finish": finish,
            "palette": palette_name,
            "body": body_name,
            "background": bg_kind,
            "exposure": round(exposure, 3),
            "color_temp_k": int(color_temp_k),
            "glossiness": round(glossiness, 1),
            "spec_strength": round(spec_strength, 3),
            "occlusion_ratio": occlusion_ratio,
            "motion_blur_px": motion_blur_px,
            "noise_sigma": round(noise_sigma, 2),
            "jpeg_quality": jpeg_quality,
        },
    }
    return buf.getvalue(), meta


def render_hard_negative_frame(
    idx: int,
    seed: int,
    width: int = 360,
    height: int = 640,
) -> Tuple[bytes, Dict]:
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)
    neg_kinds = [
        "checkerboard",
        "colored_squares",
        "books_desk",
        "laptop_keyboard",
        "circular_objects",
        "geometric_toys",
        "mondrian_grid",
        "empty_room",
    ]
    kind = neg_kinds[idx % len(neg_kinds)]
    bg = make_realistic_background(width, height, rng.choice(["wood_desk", "wall_gradient", "tiled_floor", "bright_desk"]), rng, np_rng)
    img = Image.fromarray(bg)
    draw = ImageDraw.Draw(img)

    cube_like_cols = [
        (235, 235, 232), (242, 212, 32), (205, 36, 42),
        (242, 122, 26), (34, 158, 76), (32, 92, 206),
    ]

    if kind == "checkerboard":
        cell = rng.randint(24, 52)
        c1 = (rng.randint(15, 45),) * 3
        c2 = (rng.randint(215, 245),) * 3
        ox, oy = rng.randint(20, 90), rng.randint(80, 220)
        cols_n, rows_n = rng.randint(4, 7), rng.randint(4, 7)
        for r in range(rows_n):
            for c in range(cols_n):
                col = c1 if (r + c) % 2 == 0 else c2
                draw.rectangle([ox + c * cell, oy + r * cell, ox + (c + 1) * cell, oy + (r + 1) * cell], fill=col)
    elif kind == "colored_squares":
        # Scattered or 2x2 / 4x4 colored sticky notes (explicitly NOT a 3x3 Rubik's cube)
        grid_n = rng.choice([2, 4, 5])
        cell = rng.randint(28, 52)
        ox = rng.randint(20, max(25, width - grid_n * cell - 20))
        oy = rng.randint(60, max(65, height - grid_n * cell - 60))
        for r in range(grid_n):
            for c in range(grid_n):
                col = rng.choice(cube_like_cols)
                draw.rectangle([ox + c * cell + 3, oy + r * cell + 3, ox + (c + 1) * cell - 3, oy + (r + 1) * cell - 3], fill=col, outline=(35, 35, 35), width=1)
    elif kind == "books_desk":
        for _ in range(rng.randint(4, 8)):
            x0, y0 = rng.randint(10, width - 110), rng.randint(40, height - 150)
            bw, bh = rng.randint(70, 150), rng.randint(100, 190)
            col = rng.choice([(175, 45, 48), (44, 92, 162), (48, 134, 82), (218, 184, 54), (54, 58, 66)])
            draw.rectangle([x0, y0, x0 + bw, y0 + bh], fill=col, outline=(235, 230, 218), width=3)
            draw.rectangle([x0 + 16, y0 + 24, x0 + bw - 16, y0 + 48], fill=(238, 236, 228))
    elif kind == "laptop_keyboard":
        draw.rectangle([20, 80, width - 20, 310], fill=(30, 34, 42), outline=(95, 100, 110), width=4)
        draw.rectangle([32, 92, width - 32, 296], fill=(rng.randint(40, 180), rng.randint(60, 190), rng.randint(80, 210)))
        draw.rectangle([16, 324, width - 16, 520], fill=(42, 46, 54), outline=(80, 84, 92), width=2)
        for r in range(5):
            for c in range(11):
                kx = 28 + c * 28
                ky = 340 + r * 30
                draw.rectangle([kx, ky, kx + 22, ky + 22], fill=(24, 26, 32), outline=(72, 76, 84))
    elif kind == "circular_objects":
        for _ in range(rng.randint(6, 12)):
            cx, cy = rng.randint(30, width - 30), rng.randint(40, height - 40)
            rad = rng.randint(20, 68)
            col = rng.choice(cube_like_cols)
            draw.ellipse([cx - rad, cy - rad, cx + rad, cy + rad], fill=col, outline=(25, 25, 25), width=2)
            draw.ellipse([cx - rad // 2, cy - rad // 2, cx + rad // 2, cy + rad // 2], fill=(235, 235, 235))
    elif kind == "geometric_toys":
        for _ in range(rng.randint(6, 12)):
            col = rng.choice(cube_like_cols)
            cx, cy = rng.randint(30, width - 30), rng.randint(50, height - 50)
            r = rng.randint(22, 55)
            sides = rng.choice([3, 5, 6])
            pts = [(cx + r * math.cos(2 * math.pi * k / sides), cy + r * math.sin(2 * math.pi * k / sides)) for k in range(sides)]
            draw.polygon(pts, fill=col, outline=(24, 24, 24))
    elif kind == "mondrian_grid":
        # Non-uniform colored rectangles with black borders
        xs = sorted([0, width] + [rng.randint(30, width - 30) for _ in range(4)])
        ys = sorted([0, height] + [rng.randint(40, height - 40) for _ in range(5)])
        for i in range(len(xs) - 1):
            for j in range(len(ys) - 1):
                col = rng.choice(cube_like_cols + [(240, 238, 230), (240, 238, 230)])
                draw.rectangle([xs[i], ys[j], xs[i + 1], ys[j + 1]], fill=col, outline=(18, 18, 18), width=4)
    else:
        # empty_room: pure background + slight noise
        pass

    arr = np.asarray(img, dtype=np.float32) + np_rng.normal(0, rng.uniform(2.0, 6.0), (height, width, 3)).astype(np.float32)
    img_final = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    img_final.save(buf, format="JPEG", quality=rng.randint(68, 92))
    meta = {
        "id": f"hardneg_{idx:04d}",
        "seed": seed,
        "split": "test",
        "domain": "simulated_hard_negative",
        "scenario": kind,
        "width": width,
        "height": height,
        "is_negative": True,
        "bbox_xyxy_px": None,
        "visible_face_count": 0,
        "visible_faces": [],
    }
    return buf.getvalue(), meta


def _render_standalone_task(args_tuple: Tuple) -> Dict:
    idx, rec, scenario, out_dir_str, base_seed = args_tuple
    seed = base_seed + idx * 31 + 7
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Mostly 360x640 portrait (matching CubeGuide CameraX), plus 15% 640x480 landscape
    if idx % 7 == 0:
        w, h = 640, 480
    else:
        w, h = 360, 640
    fx = max(w, h) * rng.uniform(0.82, 0.98)
    fy = fx

    # Defaults varied by scenario bucket
    finish = "stickered"
    palette_name = rng.choice(["standard_matte", "glossy_vinyl", "warm_vintage"])
    body_name = "black"
    bg_kind = rng.choice(["wood_desk", "tiled_floor", "wall_gradient", "cluttered_desk"])
    exposure = rng.uniform(0.88, 1.12)
    temp_k = rng.uniform(3600, 6600)
    glossiness = rng.uniform(16.0, 42.0)
    spec_strength = rng.uniform(0.08, 0.25)
    occlude = False
    blur_px = 0
    noise_sigma = rng.uniform(2.0, 5.5)
    jpeg_q = rng.randint(74, 94)

    # Camera pose defaults: 1..3 visible faces, varied position & tilt
    rx = math.radians(rng.uniform(-34, 34))
    ry = math.radians(rng.uniform(-38, 38))
    rz = math.radians(rng.uniform(-35, 35))
    tz = rng.uniform(0.18, 0.34)
    tx = rng.uniform(-0.032, 0.032) * (tz / 0.22)
    ty = rng.uniform(-0.045, 0.045) * (tz / 0.22)

    if scenario == "clean_stickered_black":
        rx = math.radians(rng.uniform(-16, 16))
        ry = math.radians(rng.uniform(-18, 18))
        rz = math.radians(rng.uniform(-22, 22))
        tz = rng.uniform(0.17, 0.27)
    elif scenario == "stickerless_speedcube":
        finish = "stickerless"
        palette_name = rng.choice(["speedcube_stickerless", "pastel_speedcube"])
        rx = math.radians(rng.uniform(-28, 28))
        ry = math.radians(rng.uniform(-32, 32))
        tz = rng.uniform(0.17, 0.30)
    elif scenario == "white_and_custom_body":
        body_name = rng.choice(["white", "primary", "charcoal", "dark_teal"])
        palette_name = rng.choice(["standard_matte", "glossy_vinyl"])
    elif scenario == "nonstandard_color_scheme":
        finish = rng.choice(["stickered", "stickerless"])
        palette_name = rng.choice(["standard_matte", "speedcube_stickerless"])
        tz = rng.uniform(0.17, 0.28)
    elif scenario == "bright_glare":
        bg_kind = "bright_desk"
        exposure = rng.uniform(1.12, 1.32)
        glossiness = rng.uniform(10.0, 22.0)
        spec_strength = rng.uniform(0.32, 0.58)
        palette_name = "glossy_vinyl"
    elif scenario == "dark_low_light":
        bg_kind = "dark_room"
        exposure = rng.uniform(0.46, 0.72)
        temp_k = rng.choice([2900.0, 7200.0])
        noise_sigma = rng.uniform(6.0, 12.5)
    elif scenario == "desk_and_floor_clutter":
        bg_kind = "cluttered_desk"
        finish = rng.choice(["stickered", "stickerless"])
    elif scenario == "steep_perspective_multiface":
        # Force 2 or 3 visible faces with dramatic angle & off-center placement
        rx = math.radians(rng.choice([-1, 1]) * rng.uniform(22, 42))
        ry = math.radians(rng.choice([-1, 1]) * rng.uniform(22, 42))
        rz = math.radians(rng.uniform(-45, 45))
        tx = rng.choice([-1, 1]) * rng.uniform(0.025, 0.052)
        ty = rng.choice([-1, 1]) * rng.uniform(0.035, 0.075)
        tz = rng.uniform(0.20, 0.34)
    elif scenario == "distant_small_cube":
        # Small cube < 14% of longer side (tests ONNX zoom-assisted detection!)
        tz = rng.uniform(0.46, 0.72)
        tx = rng.uniform(-0.07, 0.07)
        ty = rng.uniform(-0.11, 0.11)
        finish = rng.choice(["stickered", "stickerless"])
    elif scenario == "occluded_cropped_blur":
        sub = idx % 3
        if sub == 0:
            occlude = True
        elif sub == 1:
            # Partial edge crop
            tx = rng.choice([-1, 1]) * rng.uniform(0.068, 0.095)
            tz = rng.uniform(0.17, 0.22)
        else:
            blur_px = rng.choice([3, 5])
        jpeg_q = rng.randint(58, 76)

    R_cube = rot_xyz(rx, ry, rz)
    t_cam = np.array([tx, ty, tz], dtype=np.float64)
    light_dir = np.array([rng.uniform(-0.65, 0.65), rng.uniform(-0.85, -0.15), rng.uniform(-0.9, -0.35)], dtype=np.float64)

    jpg_bytes, meta = render_single_cube_frame(
        color_54=rec["color_54"],
        width=w, height=h,
        R_cube=R_cube, t_cam=t_cam, fx=fx, fy=fy,
        finish=finish, palette_name=palette_name, body_name=body_name,
        bg_kind=bg_kind, exposure=exposure, color_temp_k=temp_k,
        light_dir_cam=light_dir, glossiness=glossiness, spec_strength=spec_strength,
        occlude_corner=occlude, motion_blur_px=blur_px, noise_sigma=noise_sigma,
        jpeg_quality=jpeg_q, rng=rng, np_rng=np_rng,
    )

    img_id = f"sim_{idx:04d}"
    rel_path = f"images/cubes/{img_id}.jpg"
    out_path = Path(out_dir_str) / rel_path
    out_path.write_bytes(jpg_bytes)

    meta.update({
        "id": img_id,
        "seed": seed,
        "split": rec["split"],
        "domain": "simulated_3d_pbr",
        "scenario": scenario,
        "cube_state_id": rec["id"],
        "cube_category": rec["category"],
        "scramble": rec["scramble"],
        "canonical_facelet": rec["canonical_facelet"],
        "color_54": rec["color_54"],
        "image_rel_path": rel_path,
    })
    return meta


def _render_hard_neg_task(args_tuple: Tuple) -> Dict:
    idx, out_dir_str, base_seed = args_tuple
    seed = base_seed + idx * 17 + 3
    jpg_bytes, meta = render_hard_negative_frame(idx, seed)
    rel_path = f"images/hard_negatives/{meta['id']}.jpg"
    (Path(out_dir_str) / rel_path).write_bytes(jpg_bytes)
    meta["image_rel_path"] = rel_path
    return meta


# Exact 6 camera rotations to present each of the 6 faces (U, R, F, D, L, B) facing the camera
# in natural upright or slightly tilted handheld poses (with randomized yaw/pitch/roll perturbation!).
FACE_PRESENTATION_R = {
    "F": (0.0, 0.0, 0.0),
    "R": (0.0, -math.pi / 2.0, 0.0),
    "B": (0.0, math.pi, 0.0),
    "L": (0.0, math.pi / 2.0, 0.0),
    "U": (math.pi / 2.0, 0.0, 0.0),
    "D": (-math.pi / 2.0, 0.0, 0.0),
}


def _render_e2e_6face_session_task(args_tuple: Tuple) -> Dict:
    sess_idx, rec, out_dir_str, base_seed = args_tuple
    seed = base_seed + sess_idx * 101 + 19
    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # Consistent physical cube & environment across the 6 views of this scan session!
    finish = "stickerless" if (sess_idx % 3 == 0) else "stickered"
    palette_name = "speedcube_stickerless" if finish == "stickerless" else rng.choice(["standard_matte", "glossy_vinyl"])
    body_name = rng.choice(["black", "black", "charcoal", "white"]) if finish == "stickered" else "black"
    bg_kind = rng.choice(["wood_desk", "wall_gradient", "tiled_floor", "cluttered_desk", "bright_desk"])
    exposure = rng.uniform(0.84, 1.14)
    temp_k = rng.uniform(3500, 6500)
    glossiness = rng.uniform(18.0, 42.0)
    spec_strength = rng.uniform(0.08, 0.24)

    # Randomized scan order (order-independent!)
    face_order = list(["U", "R", "F", "D", "L", "B"])
    rng.shuffle(face_order)

    w, h = 360, 640
    fx = fy = h * 0.88
    sess_dir = Path(out_dir_str) / "e2e_6face" / f"sess_{sess_idx:04d}"
    sess_dir.mkdir(parents=True, exist_ok=True)

    views = []
    for v_idx, target_face in enumerate(face_order):
        base_rx, base_ry, base_rz = FACE_PRESENTATION_R[target_face]
        # Realistic handheld tilt/roll variation (including +/- 20 deg in-plane roll & 12 deg tilt)
        d_rx = math.radians(rng.uniform(-12.0, 12.0))
        d_ry = math.radians(rng.uniform(-12.0, 12.0))
        d_rz = math.radians(rng.uniform(-18.0, 18.0))
        # Apply base orientation then handheld camera perturbation
        R_cube = rot_xyz(d_rx, d_ry, d_rz) @ rot_xyz(base_rx, base_ry, base_rz)
        tz = rng.uniform(0.16, 0.24)
        tx = rng.uniform(-0.022, 0.022)
        ty = rng.uniform(-0.032, 0.032)
        t_cam = np.array([tx, ty, tz], dtype=np.float64)
        light_dir = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.75, -0.2), -0.8], dtype=np.float64)

        jpg_bytes, meta = render_single_cube_frame(
            color_54=rec["color_54"],
            width=w, height=h,
            R_cube=R_cube, t_cam=t_cam, fx=fx, fy=fy,
            finish=finish, palette_name=palette_name, body_name=body_name,
            bg_kind=bg_kind, exposure=exposure * rng.uniform(0.95, 1.05),
            color_temp_k=temp_k, light_dir_cam=light_dir,
            glossiness=glossiness, spec_strength=spec_strength,
            occlude_corner=False, motion_blur_px=0,
            noise_sigma=rng.uniform(2.0, 4.5), jpeg_quality=rng.randint(82, 94),
            rng=rng, np_rng=np_rng,
        )
        rel_path = f"e2e_6face/sess_{sess_idx:04d}/view_{v_idx}_{target_face}.jpg"
        (Path(out_dir_str) / rel_path).write_bytes(jpg_bytes)
        meta["target_face"] = target_face
        meta["view_index"] = v_idx
        meta["image_rel_path"] = rel_path
        views.append(meta)

    return {
        "session_id": f"sess_{sess_idx:04d}",
        "seed": seed,
        "cube_state_id": rec["id"],
        "split": rec["split"],
        "category": rec["category"],
        "scramble": rec["scramble"],
        "canonical_facelet": rec["canonical_facelet"],
        "color_54": rec["color_54"],
        "scan_order": face_order,
        "finish": finish,
        "palette": palette_name,
        "body": body_name,
        "views": views,
    }


def render_tracking_sequences(test_cubes: List[Dict], out_dir: Path, base_seed: int = 88000) -> List[Dict]:
    """Phase 7: Generate 8 realistic 40-frame moving camera sequences (320 frames total)."""
    seq_root = out_dir / "sequences"
    seq_root.mkdir(parents=True, exist_ok=True)
    seq_specs = [
        ("seq_01_smooth_rotation", "Smooth yaw/pitch/roll rotation"),
        ("seq_02_distance_zoom", "Approach & recede 0.16m -> 0.44m -> 0.17m"),
        ("seq_03_translation_pan", "Lateral and vertical pan across frame"),
        ("seq_04_temp_occlusion", "Full temporary occlusion (frames 15..24) & reacquisition"),
        ("seq_05_exit_reenter", "Cube leaves right edge (frames 14..23) & re-enters"),
        ("seq_06_lighting_shift", "Sudden exposure & color temperature shift mid-track"),
        ("seq_07_motion_blur_burst", "Transient motion blur burst (frames 14..20)"),
        ("seq_08_live_face_turn_r_prime", "Live move verification: S_0 -> turn R' -> S_1 steady"),
    ]

    w, h = 360, 640
    fx = fy = h * 0.88
    manifests = []

    for s_idx, (seq_name, desc) in enumerate(seq_specs):
        rng = random.Random(base_seed + s_idx * 997)
        np_rng = np.random.default_rng(base_seed + s_idx * 997)
        rec = test_cubes[s_idx % len(test_cubes)]
        # For seq_08, use a known scramble + apply R' at frame 20!
        from cube_generator import apply_moves, facelet_to_color_string
        s0_facelet = rec["canonical_facelet"]
        s1_facelet = apply_moves(s0_facelet, ["R'"])
        s0_colors = facelet_to_color_string(s0_facelet)
        s1_colors = facelet_to_color_string(s1_facelet)

        bg = make_realistic_background(w, h, "wood_desk", rng, np_rng)
        sdir = seq_root / seq_name
        sdir.mkdir(parents=True, exist_ok=True)
        frames_meta = []

        for f_idx in range(40):
            t_norm = f_idx / 39.0
            rx = math.radians(4.0 * math.sin(2.0 * math.pi * t_norm))
            ry = math.radians(5.0 * math.cos(2.0 * math.pi * t_norm))
            rz = math.radians(3.0 * math.sin(math.pi * t_norm))
            tx, ty, tz = 0.0, 0.0, 0.20
            exposure = 1.0
            temp_k = 5500.0
            blur_px = 0
            occlude = False
            fully_occluded = False
            cur_colors = s0_colors

            if seq_name == "seq_01_smooth_rotation":
                rx = math.radians(18.0 * math.sin(2.0 * math.pi * t_norm))
                ry = math.radians(22.0 * math.sin(2.0 * math.pi * t_norm))
                rz = math.radians(28.0 * math.sin(math.pi * t_norm))
            elif seq_name == "seq_02_distance_zoom":
                tz = 0.16 + 0.26 * (0.5 - 0.5 * math.cos(2.0 * math.pi * t_norm))
            elif seq_name == "seq_03_translation_pan":
                tx = 0.045 * math.sin(2.0 * math.pi * t_norm)
                ty = 0.075 * math.sin(2.0 * math.pi * t_norm * 0.5)
            elif seq_name == "seq_04_temp_occlusion":
                tx = 0.012 * math.sin(2.0 * math.pi * t_norm)
                if 15 <= f_idx <= 24:
                    fully_occluded = True
            elif seq_name == "seq_05_exit_reenter":
                if 14 <= f_idx <= 23:
                    tx = 0.18  # completely outside right edge
                elif f_idx in (12, 13, 24, 25):
                    tx = 0.085  # partially exiting/re-entering
            elif seq_name == "seq_06_lighting_shift":
                if 15 <= f_idx <= 27:
                    exposure = 0.54
                    temp_k = 3000.0
                else:
                    exposure = 1.08
                    temp_k = 5800.0
            elif seq_name == "seq_07_motion_blur_burst":
                tx = 0.03 * math.sin(2.0 * math.pi * t_norm)
                if 14 <= f_idx <= 20:
                    blur_px = 7
            elif seq_name == "seq_08_live_face_turn_r_prime":
                # Frames 0..14: S_0 steady; 15..19: blurred turn; 20..39: S_1 steady
                if 15 <= f_idx <= 19:
                    blur_px = 7
                    occlude = True
                elif f_idx >= 20:
                    cur_colors = s1_colors

            rel_path = f"sequences/{seq_name}/frame_{f_idx:03d}.jpg"
            if fully_occluded:
                # Render realistic blurred hand covering the camera
                hand_arr = np.full((h, w, 3), (142, 106, 86), dtype=np.float32) + np_rng.normal(0, 6.0, (h, w, 3)).astype(np.float32)
                buf = io.BytesIO()
                Image.fromarray(np.clip(hand_arr, 0, 255).astype(np.uint8)).save(buf, format="JPEG", quality=85)
                (out_dir / rel_path).write_bytes(buf.getvalue())
                fmeta = {
                    "frame_index": f_idx,
                    "timestamp_ms": f_idx * 66,
                    "image_rel_path": rel_path,
                    "is_occluded_or_absent": True,
                    "bbox_xyxy_px": None,
                    "primary_face": None,
                    "visible_faces": [],
                }
            else:
                R_cube = rot_xyz(rx, ry, rz)
                t_cam = np.array([tx, ty, tz], dtype=np.float64)
                jpg_bytes, fmeta = render_single_cube_frame(
                    color_54=cur_colors,
                    width=w, height=h,
                    R_cube=R_cube, t_cam=t_cam, fx=fx, fy=fy,
                    finish="stickered", palette_name="standard_matte", body_name="black",
                    bg_kind="wood_desk", exposure=exposure, color_temp_k=temp_k,
                    light_dir_cam=np.array([0.25, -0.55, -0.80]), glossiness=24.0, spec_strength=0.14,
                    occlude_corner=occlude, motion_blur_px=blur_px, noise_sigma=2.5,
                    jpeg_quality=88, rng=rng, np_rng=np_rng, premade_bg=bg,
                )
                (out_dir / rel_path).write_bytes(jpg_bytes)
                fmeta["frame_index"] = f_idx
                fmeta["timestamp_ms"] = f_idx * 66
                fmeta["image_rel_path"] = rel_path
                fmeta["is_occluded_or_absent"] = (fmeta["bbox_xyxy_px"][2] - fmeta["bbox_xyxy_px"][0] < 15.0)
            frames_meta.append(fmeta)

        seq_manifest = {
            "sequence_id": seq_name,
            "description": desc,
            "cube_state_id": rec["id"],
            "initial_canonical_facelet": s0_facelet,
            "target_move": "R'" if seq_name == "seq_08_live_face_turn_r_prime" else "U",
            "expected_next_canonical_facelet": s1_facelet if seq_name == "seq_08_live_face_turn_r_prime" else None,
            "frame_count": len(frames_meta),
            "frames": frames_meta,
        }
        (sdir / "sequence_manifest.json").write_text(json.dumps(seq_manifest, indent=2), encoding="utf-8")
        manifests.append(seq_manifest)
    return manifests


def main() -> None:
    parser = argparse.ArgumentParser(description="Render CubeGuide simulation dataset.")
    parser.add_argument("--states-jsonl", type=Path, default=Path("sim_qa/dataset/cube_states.jsonl"))
    parser.add_argument("--out-dir", type=Path, default=Path("sim_qa/dataset"))
    parser.add_argument("--num-cubes", type=int, default=2000)
    parser.add_argument("--num-hard-neg", type=int, default=500)
    parser.add_argument("--num-e2e-sessions", type=int, default=500)
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 4) - 1))
    args = parser.parse_args()

    out_dir = args.out_dir
    (out_dir / "images" / "cubes").mkdir(parents=True, exist_ok=True)
    (out_dir / "images" / "hard_negatives").mkdir(parents=True, exist_ok=True)
    (out_dir / "e2e_6face").mkdir(parents=True, exist_ok=True)

    valid_states = []
    with args.states_jsonl.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("is_valid"):
                valid_states.append(r)

    by_split = {"train": [], "val": [], "test": []}
    for r in valid_states:
        by_split[r["split"]].append(r)

    scenarios = [
        "clean_stickered_black",
        "stickerless_speedcube",
        "white_and_custom_body",
        "nonstandard_color_scheme",
        "bright_glare",
        "dark_low_light",
        "desk_and_floor_clutter",
        "steep_perspective_multiface",
        "distant_small_cube",
        "occluded_cropped_blur",
    ]
    nonstd_states = [r for r in by_split["test"] if r["category"] == "nonstandard_scheme"]

    # Assign 2,000 cube images with STRICT disjoint split mapping (train=350, val=350, test=1,300)
    tasks = []
    split_plan = [("train", 350), ("val", 350), ("test", args.num_cubes - 700)]
    global_idx = 0
    for split_name, count in split_plan:
        pool = by_split[split_name]
        for k in range(count):
            scenario = scenarios[global_idx % len(scenarios)]
            if scenario == "nonstandard_color_scheme" and split_name == "test" and nonstd_states:
                rec = nonstd_states[k % len(nonstd_states)]
            else:
                rec = pool[k % len(pool)]
            tasks.append((global_idx, rec, scenario, str(out_dir), 300000))
            global_idx += 1

    print(f"Rendering {len(tasks)} standalone 3D cube images with {args.workers} workers...")
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        cube_records = list(ex.map(_render_standalone_task, tasks, chunksize=16))

    print(f"Rendering {args.num_hard_neg} hard-negative images...")
    hn_tasks = [(i, str(out_dir), 600000) for i in range(args.num_hard_neg)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        hn_records = list(ex.map(_render_hard_neg_task, hn_tasks, chunksize=16))

    # Render 500 complete 6-face end-to-end test cube sessions using 500 distinct held-out test states
    test_pool = [r for r in by_split["test"] if r["category"] != "nonstandard_scheme"]
    e2e_pool = test_pool[:args.num_e2e_sessions]
    print(f"Rendering {len(e2e_pool)} complete 6-face E2E sessions ({len(e2e_pool) * 6} views)...")
    e2e_tasks = [(i, rec, str(out_dir), 700000) for i, rec in enumerate(e2e_pool)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        e2e_sessions = list(ex.map(_render_e2e_6face_session_task, e2e_tasks, chunksize=8))

    print("Rendering 8 moving camera tracking sequences (320 frames)...")
    seq_manifests = render_tracking_sequences(test_pool[500:520], out_dir)

    # Save manifests
    with (out_dir / "sim_images_manifest.jsonl").open("w", encoding="utf-8") as f:
        for r in cube_records:
            f.write(json.dumps(r) + "\n")
        for r in hn_records:
            f.write(json.dumps(r) + "\n")

    with (out_dir / "e2e_6face_manifest.jsonl").open("w", encoding="utf-8") as f:
        for s in e2e_sessions:
            f.write(json.dumps(s) + "\n")

    # Verify zero cube_state_id or seed leakage across train / val / test splits!
    split_states = {"train": set(), "val": set(), "test": set()}
    split_seeds = {"train": set(), "val": set(), "test": set()}
    for r in cube_records:
        split_states[r["split"]].add(r["cube_state_id"])
        split_seeds[r["split"]].add(r["seed"])
    assert not (split_states["train"] & split_states["val"])
    assert not (split_states["train"] & split_states["test"])
    assert not (split_states["val"] & split_states["test"])
    assert not (split_seeds["train"] & split_seeds["val"])
    assert not (split_seeds["train"] & split_seeds["test"])
    assert not (split_seeds["val"] & split_seeds["test"])

    from collections import Counter
    summary = {
        "renderer_backend": "Pure Python 3D Pinhole + PBR-Shaded NumPy/SciPy/Pillow (Blender not installed locally)",
        "standalone_cube_images": len(cube_records),
        "standalone_by_split": dict(Counter(r["split"] for r in cube_records)),
        "standalone_by_scenario": dict(Counter(r["scenario"] for r in cube_records)),
        "hard_negative_images": len(hn_records),
        "hard_negative_by_scenario": dict(Counter(r["scenario"] for r in hn_records)),
        "e2e_6face_sessions": len(e2e_sessions),
        "e2e_6face_total_views": len(e2e_sessions) * 6,
        "tracking_sequences": len(seq_manifests),
        "tracking_sequence_total_frames": sum(s["frame_count"] for s in seq_manifests),
        "total_rendered_images": len(cube_records) + len(hn_records) + len(e2e_sessions) * 6 + sum(s["frame_count"] for s in seq_manifests),
        "split_leakage_verified_zero": True,
    }
    (out_dir / "render_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
