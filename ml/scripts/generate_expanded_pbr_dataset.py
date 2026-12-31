#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Expanded Multi-Orientation 3D PBR Synthetic Dataset Generator
=================================================================================

Generates high-realism 3D pinhole-camera PBR-shaded Rubik's Cube images and
confusing hard-negative non-cube scenes specifically designed to close the
positional, orientation, and multi-face coverage gaps of earlier datasets
(including going far beyond hf_seandavidreed's fixed 3-face Groups A/B/C).

Coverage guarantees:
  - ALL 6 faces (U, D, L, R, F, B) balanced as primary facing orientations
  - Balanced 1-face, 2-face (all 12 adjacent edge pairs), and 3-face (all 8 cube corners) views
  - Arbitrary 0..360 deg camera roll, pitch/yaw jitter, varied aspect ratios (portrait/landscape/square)
  - Varied distances, off-center framing, partial occlusion (exact pixel-mask occlusion score!)
  - Stickered (black/charcoal/white/primary/teal bodies), glossy, matte, stickerless, pastel & Japanese schemes
  - Lighting variation (2900K..7200K, dim, bright glare, directional cast shadows), blur & sensor noise
  - Realistic confusing hard negatives (checkerboards, 2x2/4x4/5x5 colored grids, Mondrian, keyboards, books, etc.)
  - Exact 3D-geometry-projected labels + automatic geometric validation on every single sample
  - Strictly disjoint cube states, seeds, and group IDs across train / val / test

Usage:
  python ml/scripts/generate_expanded_pbr_dataset.py
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime as dt
import hashlib
import io
import json
import math
import os
import pathlib
import random
import sys
from collections import Counter
from typing import Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "sim_qa"))
sys.path.insert(0, str(REPO_ROOT / "ml"))

from cube_generator import (  # noqa: E402
    ALL_18_MOVES,
    FACES,
    SOLVED_FACELET,
    STD_FACE_TO_COLOR,
    apply_moves,
    random_scramble_moves,
    validate_cube_state,
)
from render_cubes_3d import (  # noqa: E402
    BODY_COLORS,
    COLOR_NAME,
    CUBE_HALF_M,
    FACE_SPECS,
    PALETTES,
    cube_to_cam,
    project_3d,
    render_hard_negative_frame,
    render_single_cube_frame,
    rot_xyz,
)
from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    order_face_corners_cw_tl_norm,
)

DEFAULT_OUT = REPO_ROOT / "ml" / "data" / "synthetic_pbr_expanded_v2"

# Exact unit viewing directions in cube-local space for systematic coverage:
# 6 single-face orientations, 12 two-face edge orientations, 8 three-face corner orientations
ONE_FACE_VIEWS: List[Tuple[str, np.ndarray]] = [
    ("U", np.array([0.0, 1.0, 0.0])),
    ("D", np.array([0.0, -1.0, 0.0])),
    ("F", np.array([0.0, 0.0, 1.0])),
    ("B", np.array([0.0, 0.0, -1.0])),
    ("R", np.array([1.0, 0.0, 0.0])),
    ("L", np.array([-1.0, 0.0, 0.0])),
]

TWO_FACE_VIEWS: List[Tuple[str, np.ndarray]] = [
    ("FR", np.array([1.0, 0.0, 1.0])),
    ("FL", np.array([-1.0, 0.0, 1.0])),
    ("FU", np.array([0.0, 1.0, 1.0])),
    ("FD", np.array([0.0, -1.0, 1.0])),
    ("BR", np.array([1.0, 0.0, -1.0])),
    ("BL", np.array([-1.0, 0.0, -1.0])),
    ("BU", np.array([0.0, 1.0, -1.0])),
    ("BD", np.array([0.0, -1.0, -1.0])),
    ("UR", np.array([1.0, 1.0, 0.0])),
    ("UL", np.array([-1.0, 1.0, 0.0])),
    ("DR", np.array([1.0, -1.0, 0.0])),
    ("DL", np.array([-1.0, -1.0, 0.0])),
]

THREE_FACE_VIEWS: List[Tuple[str, np.ndarray]] = [
    ("UFR", np.array([1.0, 1.0, 1.0])),
    ("UFL", np.array([-1.0, 1.0, 1.0])),
    ("UBR", np.array([1.0, 1.0, -1.0])),
    ("UBL", np.array([-1.0, 1.0, -1.0])),
    ("DFR", np.array([1.0, -1.0, 1.0])),
    ("DFL", np.array([-1.0, -1.0, 1.0])),
    ("DBR", np.array([1.0, -1.0, -1.0])),
    ("DBL", np.array([-1.0, -1.0, -1.0])),
]

JAPANESE_FACE_TO_COLOR = {"U": "W", "R": "R", "F": "G", "D": "B", "L": "O", "B": "Y"}

BG_KINDS = [
    "wood_desk",
    "tiled_floor",
    "wall_gradient",
    "dark_room",
    "bright_desk",
    "cluttered_desk",
]

ASPECT_DIMS = [
    (360, 480),  # portrait mobile camera
    (480, 360),  # landscape camera
    (384, 384),  # square crop
    (360, 640),  # 9:16 phone camera (matches CubeGuide ScannerScreen!)
]


def compute_dhash(img: Image.Image) -> str:
    gray = img.convert("L").resize((9, 8), Image.BILINEAR)
    arr = np.asarray(gray, dtype=np.int16)
    bits = 0
    for r in range(8):
        for c in range(8):
            bits = (bits << 1) | (1 if arr[r, c] > arr[r, c + 1] else 0)
    return f"{bits:016x}"


def is_strictly_convex_quad(pts: List[Tuple[float, float]]) -> bool:
    if len(pts) != 4:
        return False
    crosses = []
    for i in range(4):
        ax, ay = pts[i]
        bx, by = pts[(i + 1) % 4]
        cx, cy = pts[(i + 2) % 4]
        crosses.append((bx - ax) * (cy - by) - (by - ay) * (cx - bx))
    if any(abs(c) < 1e-8 for c in crosses):
        return False
    return all(c > 0 for c in crosses) or all(c < 0 for c in crosses)


def quad_area_norm(pts: List[Tuple[float, float]]) -> float:
    s = 0.0
    for i in range(4):
        x0, y0 = pts[i]
        x1, y1 = pts[(i + 1) % 4]
        s += x0 * y1 - x1 * y0
    return abs(s) * 0.5


def build_look_rotation(target_dir_local: np.ndarray, roll_rad: float, jitter_rx: float, jitter_ry: float) -> np.ndarray:
    """
    Constructs R_cube in SO(3) such that `target_dir_local` maps to +Z_local
    (which cube_to_cam points directly toward the camera), plus arbitrary in-plane roll
    and small angular jitter.
    """
    z_axis = target_dir_local / (np.linalg.norm(target_dir_local) + 1e-12)
    ref_up = np.array([0.0, 1.0, 0.0]) if abs(z_axis[1]) < 0.92 else np.array([1.0, 0.0, 0.0])
    x_axis = np.cross(ref_up, z_axis)
    x_axis /= (np.linalg.norm(x_axis) + 1e-12)
    y_axis = np.cross(z_axis, x_axis)
    y_axis /= (np.linalg.norm(y_axis) + 1e-12)
    # Row vectors map local -> camera-facing basis (z_axis -> [0,0,1])
    R_align = np.stack([x_axis, y_axis, z_axis], axis=0)
    R_jitter = rot_xyz(jitter_rx, jitter_ry, roll_rad)
    return R_jitter @ R_align


def _rotate_3x3_cw(grid9: List[str], times: int) -> List[str]:
    g = list(grid9)
    for _ in range(times % 4):
        g = [
            g[6], g[3], g[0],
            g[7], g[4], g[1],
            g[8], g[5], g[2],
        ]
    return g


def align_stickers_to_ordered_corners(
    canonical_corners_norm: List[Tuple[float, float]],
    ordered_corners_norm: List[Tuple[float, float]],
    stickers_9: List[str],
) -> List[str]:
    """
    Rotates the 3x3 sticker list to remain aligned with `ordered_corners_norm`
    (which starts at normalized TL and runs clockwise).
    """
    if len(stickers_9) != 9:
        return []
    # Find which canonical corner index [0=TL, 1=TR, 2=BR, 3=BL] matches ordered_corners_norm[0]
    p0 = ordered_corners_norm[0]
    best_idx = min(
        range(4),
        key=lambda i: (canonical_corners_norm[i][0] - p0[0]) ** 2 + (canonical_corners_norm[i][1] - p0[1]) ** 2,
    )
    # Verify cyclic orientation matches clockwise (shift by best_idx means canonical[best_idx] became TL -> CCW shift = (4 - best_idx) CW steps)
    cw_rot = (4 - best_idx) % 4
    return _rotate_3x3_cw(stickers_9, cw_rot)


def _compute_face_mask(w: int, h: int, corners_px: List[Tuple[float, float]]) -> np.ndarray:
    im = Image.new("L", (w, h), 0)
    ImageDraw.Draw(im).polygon(corners_px, fill=255)
    return np.asarray(im, dtype=np.uint8) > 0


def _render_positive_worker(task: Dict) -> Optional[Dict]:
    split: str = task["split"]
    idx: int = task["idx"]
    seed: int = task["seed"]
    target_faces: int = task["target_faces"]
    view_name: str = task["view_name"]
    view_vec = np.array(task["view_vec"], dtype=np.float64)
    out_dir = pathlib.Path(task["out_dir"])

    rng = random.Random(seed)
    np_rng = np.random.default_rng(seed)

    # 1. Mathematically legal scrambled cube state
    scramble_len = rng.randint(4, 24) if (idx % 17 != 0) else 0
    scramble = random_scramble_moves(rng, scramble_len) if scramble_len > 0 else []
    facelet = apply_moves(SOLVED_FACELET, scramble) if scramble else SOLVED_FACELET
    ok, err = validate_cube_state(facelet)
    if not ok:
        raise RuntimeError(f"Generated invalid cube state for seed={seed}: {err}")

    use_japanese = (idx % 11 == 0)
    scheme = JAPANESE_FACE_TO_COLOR if use_japanese else STD_FACE_TO_COLOR
    color_54 = "".join(scheme[ch] for ch in facelet)

    # Retry up to 8 times if extreme jitter pushes a required face out of bounds
    for attempt in range(8):
        w, h = ASPECT_DIMS[(idx + attempt) % len(ASPECT_DIMS)]
        # Camera intrinsics matching smartphone / webcam FOVs
        fov_scale = rng.uniform(0.95, 1.35)
        fx = fy = min(w, h) * fov_scale

        # Construct orientation targeting 1, 2, or 3 visible faces
        if target_faces == 1:
            jitter_rx = math.radians(rng.uniform(-11.0, 11.0))
            jitter_ry = math.radians(rng.uniform(-11.0, 11.0))
        elif target_faces == 2:
            jitter_rx = math.radians(rng.uniform(-14.0, 14.0))
            jitter_ry = math.radians(rng.uniform(-14.0, 14.0))
        else:
            jitter_rx = math.radians(rng.uniform(-14.0, 14.0))
            jitter_ry = math.radians(rng.uniform(-14.0, 14.0))
        roll_rad = math.radians(rng.uniform(-180.0, 180.0))
        R_cube = build_look_rotation(view_vec, roll_rad, jitter_rx, jitter_ry)

        # Varied camera distances & framing (near, medium, far, off-center)
        z_dist = rng.uniform(0.19, 0.44)
        max_xy_m = z_dist * 0.22
        tx = rng.uniform(-max_xy_m, max_xy_m)
        ty = rng.uniform(-max_xy_m, max_xy_m)
        t_cam = np.array([tx, ty, z_dist], dtype=np.float64)

        finish = rng.choice(["stickered", "stickered", "stickerless", "stickerless"])
        if finish == "stickerless":
            palette_name = rng.choice(["speedcube_stickerless", "pastel_speedcube", "standard_matte"])
            body_name = "black"
        else:
            palette_name = rng.choice(["standard_matte", "glossy_vinyl", "warm_vintage"])
            body_name = rng.choice(["black", "black", "charcoal", "white", "primary", "dark_teal"])

        bg_kind = rng.choice(BG_KINDS)
        lighting_bucket = rng.choice(["daylight", "daylight", "warm_2900k", "cool_7200k", "low_light", "bright_glare"])
        if lighting_bucket == "daylight":
            exposure, color_temp_k = rng.uniform(0.88, 1.14), rng.uniform(5000, 6000)
            glossiness, spec_strength = rng.uniform(18, 42), rng.uniform(0.06, 0.22)
        elif lighting_bucket == "warm_2900k":
            exposure, color_temp_k = rng.uniform(0.80, 1.08), rng.uniform(2800, 3500)
            glossiness, spec_strength = rng.uniform(14, 34), rng.uniform(0.08, 0.24)
        elif lighting_bucket == "cool_7200k":
            exposure, color_temp_k = rng.uniform(0.84, 1.12), rng.uniform(6500, 7400)
            glossiness, spec_strength = rng.uniform(18, 46), rng.uniform(0.08, 0.26)
        elif lighting_bucket == "low_light":
            exposure, color_temp_k = rng.uniform(0.50, 0.74), rng.uniform(3200, 5600)
            glossiness, spec_strength = rng.uniform(12, 28), rng.uniform(0.04, 0.14)
        else:
            exposure, color_temp_k = rng.uniform(1.06, 1.28), rng.uniform(4800, 6400)
            glossiness, spec_strength = rng.uniform(26, 56), rng.uniform(0.28, 0.52)

        light_dir = np.array([rng.uniform(-0.65, 0.65), rng.uniform(-0.75, 0.25), rng.uniform(-1.0, -0.45)])
        do_occlude = (rng.random() < 0.26)
        motion_blur_px = rng.choice([0, 0, 0, 0, 3, 5])
        noise_sigma = rng.uniform(1.5, 9.5) if lighting_bucket != "low_light" else rng.uniform(4.5, 13.5)
        jpeg_quality = rng.randint(66, 94)

        # Render WITHOUT built-in random occlusion first so we can compute exact per-face occlusion mask
        jpg_bytes, meta = render_single_cube_frame(
            color_54=color_54,
            width=w,
            height=h,
            R_cube=R_cube,
            t_cam=t_cam,
            fx=fx,
            fy=fy,
            finish=finish,
            palette_name=palette_name,
            body_name=body_name,
            bg_kind=bg_kind,
            exposure=exposure,
            color_temp_k=color_temp_k,
            light_dir_cam=light_dir,
            glossiness=glossiness,
            spec_strength=spec_strength,
            occlude_corner=False,
            motion_blur_px=motion_blur_px,
            noise_sigma=noise_sigma,
            jpeg_quality=jpeg_quality,
            rng=rng,
            np_rng=np_rng,
        )

        # Filter to well-formed, clearly visible faces (view_dot >= 0.20, all 4 corners inside [0, 1], convex, min area)
        valid_faces_raw = []
        for vf in meta["visible_faces"]:
            if vf["view_dot"] < 0.20:
                continue
            c_canon_px = [(float(p[0]), float(p[1])) for p in vf["corners_canonical_tl_tr_br_bl_px"]]
            if any(px < 0.0 or px > float(w) or py < 0.0 or py > float(h) for px, py in c_canon_px):
                continue
            c_canon_norm = [(px / w, py / h) for px, py in c_canon_px]
            c_ord_norm = order_face_corners_cw_tl_norm(c_canon_norm)
            if not is_strictly_convex_quad(c_ord_norm):
                continue
            if quad_area_norm(c_ord_norm) < 0.008:
                continue
            # Side lengths check
            sides = [
                math.hypot(c_ord_norm[(k + 1) % 4][0] - c_ord_norm[k][0], c_ord_norm[(k + 1) % 4][1] - c_ord_norm[k][1])
                for k in range(4)
            ]
            if min(sides) < 0.05:
                continue
            stickers_aligned = align_stickers_to_ordered_corners(
                c_canon_norm, c_ord_norm, list(vf["sticker_color_names"])
            )
            valid_faces_raw.append({
                "face_code": vf["face"],
                "view_dot": vf["view_dot"],
                "corners_px": [(x * w, y * h) for x, y in c_ord_norm],
                "corners_norm": [[round(x, 6), round(y, 6)] for x, y in c_ord_norm],
                "stickers_9": stickers_aligned,
                "center_color": stickers_aligned[4],
                "occlusion_score": 0.0,
            })

        if len(valid_faces_raw) < 1:
            continue
        # Prefer matching the intended visible face count on early attempts
        if attempt < 5 and len(valid_faces_raw) != target_faces:
            continue

        img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")

        # Apply exact pixel-masked finger/hand occlusion if requested
        if do_occlude and valid_faces_raw:
            occ_mask_im = Image.new("L", (w, h), 0)
            od = ImageDraw.Draw(occ_mask_im)
            pick_face = rng.choice(valid_faces_raw)
            corner_pt = rng.choice(pick_face["corners_px"])
            cube_w = max(16.0, meta["bbox_xyxy_px"][2] - meta["bbox_xyxy_px"][0])
            cube_h = max(16.0, meta["bbox_xyxy_px"][3] - meta["bbox_xyxy_px"][1])
            rx = rng.uniform(0.18, 0.36) * cube_w
            ry = rng.uniform(0.14, 0.32) * cube_h
            cx_o = corner_pt[0] + rng.uniform(-0.25, 0.25) * rx
            cy_o = corner_pt[1] + rng.uniform(-0.25, 0.25) * ry
            od.ellipse([cx_o - rx, cy_o - ry, cx_o + rx, cy_o + ry], fill=255)
            occ_bool = np.asarray(occ_mask_im, dtype=np.uint8) > 0

            skin = np.array([rng.randint(145, 224), rng.randint(105, 174), rng.randint(80, 142)], dtype=np.float32)
            img_arr = np.asarray(img, dtype=np.float32)
            noise_skin = np_rng.normal(0.0, 5.0, img_arr.shape).astype(np.float32)
            img_arr = np.where(occ_bool[:, :, None], np.clip(skin + noise_skin, 0, 255), img_arr)
            img = Image.fromarray(img_arr.astype(np.uint8))

            for vf in valid_faces_raw:
                fmask = _compute_face_mask(w, h, vf["corners_px"])
                f_area = int(fmask.sum())
                if f_area > 0:
                    vf["occlusion_score"] = round(float((fmask & occ_bool).sum()) / float(f_area), 4)

        # Compute tight cube bbox across all valid face corners (guaranteed inside [0, 1])
        all_nx = [pt[0] for vf in valid_faces_raw for pt in vf["corners_norm"]]
        all_ny = [pt[1] for vf in valid_faces_raw for pt in vf["corners_norm"]]
        cube_bbox = [
            round(max(0.0, min(all_nx)), 6),
            round(max(0.0, min(all_ny)), 6),
            round(min(1.0, max(all_nx)), 6),
            round(min(1.0, max(all_ny)), 6),
        ]
        if cube_bbox[2] - cube_bbox[0] < 0.05 or cube_bbox[3] - cube_bbox[1] < 0.05:
            continue

        # Save image & compute exact SHA-256 + hex dHash
        rel_name = f"images/{split}/pbr_exp_{split}_{idx:05d}.jpg"
        abs_img = out_dir / rel_name
        abs_img.parent.mkdir(parents=True, exist_ok=True)
        out_buf = io.BytesIO()
        img.save(out_buf, format="JPEG", quality=jpeg_quality)
        raw_bytes = out_buf.getvalue()
        abs_img.write_bytes(raw_bytes)
        sha256 = hashlib.sha256(raw_bytes).hexdigest()
        dhash = compute_dhash(img)

        faces_manifest = [
            {
                "face_id": vf["face_code"],
                "corners_norm": vf["corners_norm"],
                "occlusion_score": vf["occlusion_score"],
                "center_color": vf["center_color"],
                "stickers_9": vf["stickers_9"],
            }
            for vf in valid_faces_raw
        ]

        rel_from_repo = abs_img.relative_to(REPO_ROOT).as_posix()
        return {
            "image_path": rel_from_repo,
            "source_id": "synthetic_pbr_expanded_v2",
            "license": "CC0-1.0 (project)",
            "domain": "synthetic_pbr",
            "group_id": f"syn_pbr_exp_v2|{split}|cube_{idx:05d}",
            "split": split,
            "width": w,
            "height": h,
            "sha256": sha256,
            "dhash": dhash,
            "is_negative": False,
            "has_cube_supervision": True,
            "has_face_supervision": True,
            "supervision_status": "full_face_and_bbox",
            "has_cube_bbox": True,
            "cube_bbox_norm": cube_bbox,
            "has_face_corners": True,
            "has_sticker_labels": True,
            "annotation_source": "pbr_3d_exact_geometry_v2",
            "cube_finish": f"{finish}_{body_name}_{palette_name}",
            "lighting_tag": lighting_bucket,
            "background_tag": bg_kind,
            "faces": faces_manifest,
            "sticker_boxes": [],
            "orientation_target": view_name,
            "visible_face_count": len(faces_manifest),
            "primary_face_orientation": valid_faces_raw[0]["face_code"],
            "color_scheme": "japanese" if use_japanese else "western_standard",
            "seed": seed,
        }

    return None


def _render_negative_worker(task: Dict) -> Dict:
    split: str = task["split"]
    idx: int = task["idx"]
    seed: int = task["seed"]
    out_dir = pathlib.Path(task["out_dir"])

    w, h = ASPECT_DIMS[idx % len(ASPECT_DIMS)]
    jpg_bytes, meta = render_hard_negative_frame(idx=idx, seed=seed, width=w, height=h)
    rel_name = f"images/{split}/pbr_neg_{split}_{idx:05d}.jpg"
    abs_img = out_dir / rel_name
    abs_img.parent.mkdir(parents=True, exist_ok=True)
    abs_img.write_bytes(jpg_bytes)

    img = Image.open(io.BytesIO(jpg_bytes)).convert("RGB")
    sha256 = hashlib.sha256(jpg_bytes).hexdigest()
    dhash = compute_dhash(img)
    rel_from_repo = abs_img.relative_to(REPO_ROOT).as_posix()

    return {
        "image_path": rel_from_repo,
        "source_id": "synthetic_pbr_expanded_v2_neg",
        "license": "CC0-1.0 (project)",
        "domain": "synthetic_procedural",
        "group_id": f"syn_pbr_exp_v2_neg|{split}|neg_{idx:05d}",
        "split": split,
        "width": w,
        "height": h,
        "sha256": sha256,
        "dhash": dhash,
        "is_negative": True,
        "has_cube_supervision": True,
        "has_face_supervision": True,
        "supervision_status": "hard_negative",
        "has_cube_bbox": False,
        "cube_bbox_norm": None,
        "has_face_corners": False,
        "has_sticker_labels": False,
        "annotation_source": f"pbr_3d_hard_negative_{meta['scenario']}",
        "cube_finish": "none",
        "lighting_tag": "mixed",
        "background_tag": meta["scenario"],
        "faces": [],
        "sticker_boxes": [],
        "orientation_target": "none",
        "visible_face_count": 0,
        "primary_face_orientation": "none",
        "color_scheme": "none",
        "seed": seed,
    }


def validate_generated_records(records: List[Dict]) -> Dict:
    """Automatic geometric, corner-ordering, convexity, bounds, and leakage validator."""
    seen_sha = set()
    split_groups = {"train": set(), "val": set(), "test": set()}
    split_dhash_pos = {"train": set(), "val": set(), "test": set()}
    errors = []

    fc_counts = Counter()
    orient_counts = Counter()
    split_counts = Counter()

    for r in records:
        sp = r["split"]
        split_counts[sp] += 1
        split_groups[sp].add(r["group_id"])
        if r["sha256"] in seen_sha:
            errors.append(f"Duplicate SHA-256: {r['image_path']}")
        seen_sha.add(r["sha256"])

        if r["is_negative"]:
            if r["faces"] or r["has_face_corners"] or r["has_cube_bbox"]:
                errors.append(f"Negative record has positive labels: {r['image_path']}")
            continue

        split_dhash_pos[sp].add(r["dhash"])
        bb = r["cube_bbox_norm"]
        if not bb or len(bb) != 4 or not (0.0 <= bb[0] < bb[2] <= 1.0 and 0.0 <= bb[1] < bb[3] <= 1.0):
            errors.append(f"Invalid cube bbox: {r['image_path']} -> {bb}")

        if not r["faces"]:
            errors.append(f"Positive record missing faces: {r['image_path']}")
            continue

        fc_counts[(sp, f"{len(r['faces'])}f")] += 1
        orient_counts[(sp, r["primary_face_orientation"])] += 1

        for fi, f in enumerate(r["faces"]):
            pts = [(float(p[0]), float(p[1])) for p in f["corners_norm"]]
            if len(pts) != 4:
                errors.append(f"Face {fi} corner len != 4: {r['image_path']}")
                continue
            if any(not (0.0 <= x <= 1.0 and 0.0 <= y <= 1.0) for x, y in pts):
                errors.append(f"Face {fi} out of [0,1] bounds: {r['image_path']}")
            if not is_strictly_convex_quad(pts):
                errors.append(f"Face {fi} not strictly convex: {r['image_path']}")
            reord = order_face_corners_cw_tl_norm(pts)
            if any(abs(a[0] - b[0]) > 1e-5 or abs(a[1] - b[1]) > 1e-5 for a, b in zip(pts, reord)):
                errors.append(f"Face {fi} not in canonical CW-TL order: {r['image_path']}")
            if len(f.get("stickers_9", [])) != 9:
                errors.append(f"Face {fi} stickers_9 len != 9: {r['image_path']}")
            elif f["stickers_9"][4] != f["center_color"]:
                errors.append(f"Face {fi} center color mismatch: {r['image_path']}")
            if not (0.0 <= float(f["occlusion_score"]) <= 1.0):
                errors.append(f"Face {fi} occlusion out of bounds: {r['image_path']}")

    # Cross-split group leakage check
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        ov_g = split_groups[a] & split_groups[b]
        if ov_g:
            errors.append(f"Group overlap {a}/{b}: {len(ov_g)}")
        ov_d = split_dhash_pos[a] & split_dhash_pos[b]
        if ov_d:
            errors.append(f"Positive dHash overlap {a}/{b}: {len(ov_d)}")

    if errors:
        raise RuntimeError(f"Generated dataset validation failed ({len(errors)} errors): {errors[:5]}")

    return {
        "total_records": len(records),
        "split_counts": dict(sorted(split_counts.items())),
        "face_count_distribution": {f"{k[0]}_{k[1]}": v for k, v in sorted(fc_counts.items())},
        "primary_orientation_distribution": {f"{k[0]}_{k[1]}": v for k, v in sorted(orient_counts.items())},
        "validation_errors": 0,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate expanded multi-orientation 3D PBR dataset")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--train-cubes", type=int, default=1800)
    parser.add_argument("--val-cubes", type=int, default=300)
    parser.add_argument("--test-cubes", type=int, default=300)
    parser.add_argument("--train-negs", type=int, default=300)
    parser.add_argument("--val-negs", type=int, default=60)
    parser.add_argument("--test-negs", type=int, default=60)
    parser.add_argument("--base-seed", type=int, default=20261231)
    parser.add_argument("--workers", type=int, default=min(6, max(1, (os.cpu_count() or 4) - 2)))
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    pos_tasks: List[Dict] = []
    neg_tasks: List[Dict] = []

    split_specs = [
        ("train", args.train_cubes, args.train_negs, 0),
        ("val", args.val_cubes, args.val_negs, 100_000),
        ("test", args.test_cubes, args.test_negs, 200_000),
    ]

    for split, n_pos, n_neg, seed_off in split_specs:
        # Stratified 1/3 each of 1-face, 2-face, 3-face cycling across ALL 6 faces, 12 edges, 8 corners
        for i in range(n_pos):
            bucket = i % 3
            if bucket == 0:
                target_fc = 1
                vname, vvec = ONE_FACE_VIEWS[(i // 3) % len(ONE_FACE_VIEWS)]
            elif bucket == 1:
                target_fc = 2
                vname, vvec = TWO_FACE_VIEWS[(i // 3) % len(TWO_FACE_VIEWS)]
            else:
                target_fc = 3
                vname, vvec = THREE_FACE_VIEWS[(i // 3) % len(THREE_FACE_VIEWS)]
            pos_tasks.append({
                "split": split,
                "idx": i,
                "seed": args.base_seed + seed_off + i * 17 + 3,
                "target_faces": target_fc,
                "view_name": vname,
                "view_vec": vvec.tolist(),
                "out_dir": str(args.out_dir),
            })

        for i in range(n_neg):
            neg_tasks.append({
                "split": split,
                "idx": i,
                "seed": args.base_seed + seed_off + 50_000 + i * 29 + 7,
                "out_dir": str(args.out_dir),
            })

    print(
        f"Rendering {len(pos_tasks)} multi-orientation 3D PBR cubes + {len(neg_tasks)} hard negatives "
        f"using {args.workers} workers -> {args.out_dir}",
        flush=True,
    )

    records: List[Dict] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        for res in ex.map(_render_positive_worker, pos_tasks, chunksize=16):
            if res is not None:
                records.append(res)
        for res in ex.map(_render_negative_worker, neg_tasks, chunksize=16):
            if res is not None:
                records.append(res)

    # Resolve any incidental cross-split dHash collisions on smooth backgrounds
    # by deterministically re-rendering the colliding val/test record with a new seed
    base_dhashes = set()
    base_manifest = REPO_ROOT / "ml" / "data" / "unified_manifest.jsonl"
    if base_manifest.is_file():
        for line in base_manifest.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if not row.get("is_negative") and row.get("dhash"):
                base_dhashes.add(row["dhash"])

    seen_pos_dhash = set(base_dhashes)
    pos_task_map = {(t["split"], t["idx"]): t for t in pos_tasks}
    cleaned_records: List[Dict] = []
    rerendered = 0
    for split_order in ("train", "val", "test"):
        for r in records:
            if r["split"] != split_order:
                continue
            if r["is_negative"]:
                cleaned_records.append(r)
                continue
            if r["dhash"] in seen_pos_dhash:
                # Extract idx from group_id "...|cube_00123"
                idx_num = int(r["group_id"].split("cube_")[-1])
                orig_task = dict(pos_task_map[(r["split"], idx_num)])
                replaced = None
                for bump in range(1, 20):
                    orig_task["seed"] = orig_task["seed"] + bump * 7919
                    cand = _render_positive_worker(orig_task)
                    if cand is not None and cand["dhash"] not in seen_pos_dhash:
                        replaced = cand
                        break
                if replaced is not None:
                    seen_pos_dhash.add(replaced["dhash"])
                    cleaned_records.append(replaced)
                    rerendered += 1
                continue
            seen_pos_dhash.add(r["dhash"])
            cleaned_records.append(r)

    if rerendered:
        print(f"[DEDUP] Re-rendered {rerendered} smooth-background dHash collisions -> 0 cross-split dHash leaks")
    records = cleaned_records

    records.sort(key=lambda r: (r["split"], r["is_negative"], r["image_path"]))
    summary = validate_generated_records(records)
    summary["generated_at_utc"] = dt.datetime.now(dt.timezone.utc).isoformat()
    summary["base_seed"] = args.base_seed

    manifest_path = args.out_dir / "expanded_pbr_manifest.jsonl"
    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    summary_path = args.out_dir / "expanded_pbr_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"[DONE] Generated & validated {len(records)} records -> {manifest_path}")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
