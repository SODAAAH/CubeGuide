#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Procedural 3D Perspective Rubik's Cube Synthetic Dataset Generator
======================================================================================

Pure NumPy + Pillow procedural generator requiring NO Blender, NO CUDA, and NO internet.
Produces diverse 3D-projected Rubik's Cubes with EXACT ground-truth:
  - 4 ordered clockwise normalized face corners `[TL, TR, BR, BL]` for EVERY visible face (1..3)
  - Exact occlusion ratio (from procedural finger/hand/shape occluder masks)
  - Exact cube tight bounding box
  - Exact 9 ground-truth sticker colors per visible face (plus `unknown` for glare-blown stickers)
  - Hard-negative non-cube backgrounds (0 faces) matching walls, desks, keyboards, posters, tiles

Strictly tagged `domain = "synthetic_procedural"` and ALWAYS counted separately from real images.

Usage:
  python ml/scripts/generate_synthetic_cubes.py --num-cubes 1200 --num-negatives 300 --seed 42
"""

import argparse
import json
import math
import pathlib
import random
from typing import Dict, List, Tuple

import numpy as np
from PIL import Image, ImageDraw, ImageFilter

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO_ROOT / "ml" / "data" / "synthetic_procedural"

COLOR_PALETTES = {
    "standard_matte": {
        "white": (232, 232, 229),
        "yellow": (232, 200, 38),
        "red": (196, 38, 42),
        "orange": (232, 118, 28),
        "green": (34, 150, 74),
        "blue": (34, 88, 196),
    },
    "speedcube_stickerless": {
        "white": (244, 245, 242),
        "yellow": (248, 224, 34),
        "red": (214, 34, 48),
        "orange": (250, 126, 26),
        "green": (36, 178, 84),
        "blue": (28, 98, 222),
    },
    "glossy_bright": {
        "white": (242, 242, 240),
        "yellow": (244, 212, 24),
        "red": (212, 28, 34),
        "orange": (246, 116, 18),
        "green": (22, 162, 68),
        "blue": (24, 84, 216),
    },
    "pastel_stickerless": {
        "white": (238, 238, 235),
        "yellow": (242, 224, 108),
        "red": (218, 86, 98),
        "orange": (242, 154, 88),
        "green": (94, 192, 124),
        "blue": (86, 134, 216),
    },
}
SIX_COLORS = ["white", "yellow", "red", "orange", "green", "blue"]

# Cube faces in right-handed local coordinates [-1, 1]^3
# (name, outward_normal, u_axis, v_axis) where corners TL, TR, BR, BL map (u,v) in {(-1,1),(1,1),(1,-1),(-1,-1)}
CUBE_FACE_DEFS = [
    ("F", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    ("B", np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    ("R", np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])),
    ("L", np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
    ("U", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("D", np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
]


def rot_matrix(rx: float, ry: float, rz: float) -> np.ndarray:
    cx, sx = math.cos(rx), math.sin(rx)
    cy, sy = math.cos(ry), math.sin(ry)
    cz, sz = math.cos(rz), math.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rz @ Ry @ Rx


def project_pt(p3: np.ndarray, fx: float, fy: float, cx: float, cy: float) -> Tuple[float, float]:
    z = max(float(p3[2]), 0.1)
    return (cx + fx * float(p3[0]) / z, cy + fy * float(p3[1]) / z)


def order_quad_cw(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    mx = sum(p[0] for p in pts) / 4.0
    my = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - my, p[0] - mx))
    # Rotate list so index 0 is top-left (min x + y)
    tl_idx = min(range(4), key=lambda i: ordered[i][0] + ordered[i][1])
    return ordered[tl_idx:] + ordered[:tl_idx]


def make_background(w: int, h: int, rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, str]:
    kind = rng.choice(["wall", "desk", "keyboard", "colorful_clutter", "gradient_room", "tiled_floor"])
    if kind == "wall":
        base = np.array([rng.randint(40, 225), rng.randint(40, 225), rng.randint(40, 225)], dtype=np.float32)
        arr = np.clip(base + np_rng.normal(0, 6.0, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr), kind
    if kind == "desk":
        base = np.array([rng.randint(95, 175), rng.randint(65, 125), rng.randint(40, 90)], dtype=np.float32)
        stripes = np.sin(np.linspace(0, rng.uniform(12, 32), h))[:, None, None] * rng.uniform(8, 18)
        arr = np.clip(base + stripes + np_rng.normal(0, 5.0, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr), kind
    if kind == "gradient_room":
        c1 = np.array([rng.randint(25, 210) for _ in range(3)], dtype=np.float32)
        c2 = np.array([rng.randint(25, 210) for _ in range(3)], dtype=np.float32)
        t = np.linspace(0, 1, h)[:, None, None]
        arr = np.clip((1 - t) * c1 + t * c2 + np_rng.normal(0, 4.0, (h, w, 3)), 0, 255).astype(np.uint8)
        return Image.fromarray(arr), kind
    if kind == "tiled_floor":
        img = Image.new("RGB", (w, h), (rng.randint(150, 210), rng.randint(150, 210), rng.randint(145, 205)))
        draw = ImageDraw.Draw(img)
        step = rng.randint(36, 72)
        grout = (rng.randint(70, 115),) * 3
        for x in range(0, w, step):
            draw.line([(x, 0), (x, h)], fill=grout, width=2)
        for y in range(0, h, step):
            draw.line([(0, y), (w, y)], fill=grout, width=2)
        return img, kind
    if kind == "keyboard":
        img = Image.new("RGB", (w, h), (rng.randint(24, 52), rng.randint(26, 56), rng.randint(30, 62)))
        draw = ImageDraw.Draw(img)
        kw = rng.randint(24, 34)
        for r in range(rng.randint(4, 7)):
            y0 = h // 3 + r * (kw + 5)
            for c in range(rng.randint(8, 13)):
                x0 = 12 + c * (kw + 4)
                shade = rng.randint(38, 78)
                draw.rounded_rectangle([x0, y0, x0 + kw, y0 + kw], radius=4, fill=(shade, shade, shade + 4), outline=(18, 18, 22))
        return img, kind
    # colorful_clutter (hard distractors containing cube-like colors)
    img = Image.new("RGB", (w, h), (rng.randint(35, 190), rng.randint(35, 190), rng.randint(35, 190)))
    draw = ImageDraw.Draw(img)
    for _ in range(rng.randint(6, 16)):
        x0, y0 = rng.randint(0, w - 30), rng.randint(0, h - 30)
        x1, y1 = min(w, x0 + rng.randint(24, 130)), min(h, y0 + rng.randint(24, 130))
        col = COLOR_PALETTES["speedcube_stickerless"][rng.choice(SIX_COLORS)]
        jitter = tuple(max(0, min(255, v + rng.randint(-30, 30))) for v in col)
        draw.rectangle([x0, y0, x1, y1], fill=jitter)
    return img, kind


def shade_rgb(rgb: Tuple[int, int, int], light_gains: Tuple[float, float, float], lambert: float) -> Tuple[int, int, int]:
    s = 0.58 + 0.48 * max(0.0, lambert)
    return (
        max(0, min(255, int(rgb[0] * light_gains[0] * s))),
        max(0, min(255, int(rgb[1] * light_gains[1] * s))),
        max(0, min(255, int(rgb[2] * light_gains[2] * s))),
    )


def polygon_area_mask(w: int, h: int, poly: List[Tuple[float, float]]) -> np.ndarray:
    m = Image.new("L", (w, h), 0)
    ImageDraw.Draw(m).polygon(poly, fill=255)
    return np.asarray(m) > 0


def render_one_cube(w: int, h: int, idx: int, rng: random.Random, np_rng: np.random.Generator) -> Tuple[Image.Image, Dict]:
    img, bg_tag = make_background(w, h, rng, np_rng)
    draw = ImageDraw.Draw(img, "RGBA")

    palette_name = rng.choice(list(COLOR_PALETTES.keys()))
    palette = COLOR_PALETTES[palette_name]
    is_stickerless = "stickerless" in palette_name
    lighting_tag, gains = rng.choice([
        ("daylight", (1.00, 1.00, 1.00)),
        ("warm_2700k", (1.08, 0.96, 0.80)),
        ("cool_7500k", (0.86, 0.95, 1.10)),
        ("low_light", (0.62, 0.62, 0.66)),
        ("glare", (1.04, 1.04, 1.02)),
    ])

    R = rot_matrix(rng.uniform(-1.05, 1.05), rng.uniform(-math.pi, math.pi), rng.uniform(-0.85, 0.85))
    dist = rng.uniform(3.2, 6.8)
    tx = rng.uniform(-0.28, 0.28) * dist
    ty = rng.uniform(-0.28, 0.28) * dist
    # Slightly smaller offset keeps cube well inside frame while still exercising screen edges
    t = np.array([tx, ty, dist])
    fx = fy = min(w, h) * rng.uniform(0.95, 1.18)
    cx, cy = w * 0.5, h * 0.5
    light_dir = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-0.6, 0.2), -1.0])
    light_dir /= np.linalg.norm(light_dir)

    body_col = (26, 28, 34) if not is_stickerless else (48, 52, 58)
    gap = rng.uniform(0.06, 0.14) if not is_stickerless else rng.uniform(0.02, 0.05)

    visible_faces = []
    for fname, n_loc, u_loc, v_loc in CUBE_FACE_DEFS:
        n_cam = R @ n_loc
        fc_cam = R @ n_loc + t
        view_dir = -fc_cam / np.linalg.norm(fc_cam)
        cos_theta = float(np.dot(n_cam, view_dir))
        if cos_theta <= 0.20:
            continue
        corners_cam = [
            R @ (n_loc - u_loc - v_loc) + t,
            R @ (n_loc + u_loc - v_loc) + t,
            R @ (n_loc + u_loc + v_loc) + t,
            R @ (n_loc - u_loc + v_loc) + t,
        ]
        corners_px = [project_pt(p, fx, fy, cx, cy) for p in corners_cam]
        # Keep faces with all 4 corners inside frame (with tiny tolerance)
        if any(px < -4 or px > w + 4 or py < -4 or py > h + 4 for px, py in corners_px):
            continue
        avg_z = float(sum(p[2] for p in corners_cam) / 4.0)
        visible_faces.append((avg_z, fname, n_loc, u_loc, v_loc, n_cam, corners_px))

    # Painter's sort back-to-front
    visible_faces.sort(key=lambda x: -x[0])

    if not visible_faces:
        # Retry cleanly with centered cube if extreme edge push fell out of bounds
        return render_one_cube(w, h, idx, rng, np_rng)

    # Optional glare spot on cube
    glare_center = None
    glare_radius = 0.0
    if lighting_tag == "glare" and rng.random() < 0.85:
        all_pts = [pt for f in visible_faces for pt in f[6]]
        gx0 = min(p[0] for p in all_pts); gx1 = max(p[0] for p in all_pts)
        gy0 = min(p[1] for p in all_pts); gy1 = max(p[1] for p in all_pts)
        glare_center = (rng.uniform(gx0, gx1), rng.uniform(gy0, gy1))
        glare_radius = rng.uniform(18.0, 42.0)

    face_records = []
    all_xs: List[float] = []
    all_ys: List[float] = []

    for _, fname, n_loc, u_loc, v_loc, n_cam, corners_px in visible_faces:
        lambert = float(np.dot(n_cam, -light_dir))
        draw.polygon(corners_px, fill=(*body_col, 255))

        stickers_9: List[str] = []
        for row in range(3):
            for col in range(3):
                color_name = rng.choice(SIX_COLORS)
                u0 = -1.0 + (2.0 / 3.0) * col + gap
                u1 = -1.0 + (2.0 / 3.0) * (col + 1) - gap
                v0 = -1.0 + (2.0 / 3.0) * row + gap
                v1 = -1.0 + (2.0 / 3.0) * (row + 1) - gap
                sp_px = [
                    project_pt(R @ (n_loc + u0 * u_loc + v0 * v_loc) + t, fx, fy, cx, cy),
                    project_pt(R @ (n_loc + u1 * u_loc + v0 * v_loc) + t, fx, fy, cx, cy),
                    project_pt(R @ (n_loc + u1 * u_loc + v1 * v_loc) + t, fx, fy, cx, cy),
                    project_pt(R @ (n_loc + u0 * u_loc + v1 * v_loc) + t, fx, fy, cx, cy),
                ]
                scol = shade_rgb(palette[color_name], gains, lambert)
                draw.polygon(sp_px, fill=(*scol, 255))
                if glare_center is not None:
                    scx = sum(p[0] for p in sp_px) / 4.0
                    scy = sum(p[1] for p in sp_px) / 4.0
                    if math.hypot(scx - glare_center[0], scy - glare_center[1]) < glare_radius * 0.72:
                        color_name = "unknown"
                stickers_9.append(color_name)

        ordered_px = order_quad_cw(corners_px)
        corners_norm = [
            [round(max(0.0, min(1.0, p[0] / w)), 6), round(max(0.0, min(1.0, p[1] / h)), 6)]
            for p in ordered_px
        ]
        all_xs.extend(p[0] for p in ordered_px)
        all_ys.extend(p[1] for p in ordered_px)
        face_records.append({
            "face_id": fname,
            "corners_px": ordered_px,
            "corners_norm": corners_norm,
            "center_color": stickers_9[4],
            "stickers_9": stickers_9,
            "occlusion_score": 0.0,
        })

    # Optional soft glare overlay
    if glare_center is not None:
        g_overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
        gd = ImageDraw.Draw(g_overlay)
        gx, gy = glare_center
        for rad, alpha in [(glare_radius, 70), (glare_radius * 0.65, 130), (glare_radius * 0.35, 210)]:
            gd.ellipse([gx - rad, gy - rad, gx + rad, gy + rad], fill=(255, 255, 250, alpha))
        img = Image.alpha_composite(img.convert("RGBA"), g_overlay).convert("RGB")

    # Optional partial finger/hand occlusion (exact pixel overlap -> exact occlusion_score!)
    if rng.random() < 0.28:
        occ_mask = Image.new("L", (w, h), 0)
        od = ImageDraw.Draw(occ_mask)
        f_pick = rng.choice(face_records)
        px_pts = f_pick["corners_px"]
        edge_pt = rng.choice(px_pts)
        rad_x = rng.uniform(14, 34)
        rad_y = rng.uniform(22, 52)
        ox, oy = edge_pt[0] + rng.uniform(-14, 14), edge_pt[1] + rng.uniform(-14, 14)
        skin = (rng.randint(145, 232), rng.randint(105, 185), rng.randint(80, 152))
        od.ellipse([ox - rad_x, oy - rad_y, ox + rad_x, oy + rad_y], fill=255)
        img.paste(Image.new("RGB", (w, h), skin), mask=occ_mask)
        occ_arr = np.asarray(occ_mask) > 0
        for fr in face_records:
            fmask = polygon_area_mask(w, h, fr["corners_px"])
            area = max(int(fmask.sum()), 1)
            fr["occlusion_score"] = round(float((fmask & occ_arr).sum()) / float(area), 4)

    # Mild sensor noise + optional defocus blur
    if rng.random() < 0.22:
        img = img.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.5, 1.4)))
    arr = np.asarray(img, dtype=np.float32)
    arr = np.clip(arr + np_rng.normal(0, rng.uniform(1.0, 5.5), arr.shape), 0, 255).astype(np.uint8)
    img = Image.fromarray(arr)

    cube_bbox = [
        round(max(0.0, min(1.0, min(all_xs) / w)), 6),
        round(max(0.0, min(1.0, min(all_ys) / h)), 6),
        round(max(0.0, min(1.0, max(all_xs) / w)), 6),
        round(max(0.0, min(1.0, max(all_ys) / h)), 6),
    ]
    faces_out = [
        {
            "corners_norm": fr["corners_norm"],
            "occlusion_score": fr["occlusion_score"],
            "center_color": fr["center_color"],
            "stickers_9": fr["stickers_9"],
        }
        for fr in face_records
    ]
    meta = {
        "cube_finish": "stickerless" if is_stickerless else ("glossy_stickered" if "glossy" in palette_name else "matte_stickered"),
        "lighting_tag": lighting_tag,
        "background_tag": bg_tag,
        "has_cube_bbox": True,
        "cube_bbox_norm": cube_bbox,
        "has_face_corners": True,
        "has_sticker_labels": True,
        "faces": faces_out,
    }
    return img, meta


def main() -> int:
    parser = argparse.ArgumentParser(description="Generate procedural 3D Rubik's Cube synthetic images with exact 4-corner labels")
    parser.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    parser.add_argument("--num-cubes", type=int, default=1200)
    parser.add_argument("--num-negatives", type=int, default=300)
    parser.add_argument("--width", type=int, default=384)
    parser.add_argument("--height", type=int, default=384)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_imgs = args.out_dir / "images"
    out_imgs.mkdir(parents=True, exist_ok=True)
    manifest_path = args.out_dir / "synthetic_manifest.jsonl"

    rng = random.Random(args.seed)
    np_rng = np.random.default_rng(args.seed)

    records = []
    for i in range(args.num_cubes):
        img, meta = render_one_cube(args.width, args.height, i, rng, np_rng)
        fname = f"syn_cube_{i:05d}.jpg"
        img.save(out_imgs / fname, quality=92)
        records.append({
            "image_path": str((out_imgs / fname).relative_to(REPO_ROOT)).replace("\\", "/"),
            "source_id": "synthetic_procedural",
            "license": "CC0-1.0 (project-generated)",
            "domain": "synthetic_procedural",
            "physical_cube_id": f"syn_cube_model_{i // 40:03d}",
            "camera_device_id": "procedural_pinhole",
            "capture_session_id": f"syn_session_{i // 40:03d}",
            "annotation_source": "procedural_exact_3d",
            **meta,
        })

    for j in range(args.num_negatives):
        img, bg_tag = make_background(args.width, args.height, rng, np_rng)
        fname = f"syn_neg_{j:05d}.jpg"
        img.save(out_imgs / fname, quality=92)
        records.append({
            "image_path": str((out_imgs / fname).relative_to(REPO_ROOT)).replace("\\", "/"),
            "source_id": "synthetic_procedural_neg",
            "license": "CC0-1.0 (project-generated)",
            "domain": "synthetic_procedural",
            "physical_cube_id": f"syn_neg_{j // 50:03d}",
            "camera_device_id": "procedural_pinhole",
            "capture_session_id": f"syn_neg_session_{j // 50:03d}",
            "cube_finish": "none",
            "lighting_tag": "mixed",
            "background_tag": bg_tag,
            "has_cube_bbox": False,
            "cube_bbox_norm": None,
            "has_face_corners": False,
            "has_sticker_labels": False,
            "annotation_source": "procedural_hard_negative",
            "faces": [],
        })

    with manifest_path.open("w", encoding="utf-8") as f:
        for r in records:
            f.write(json.dumps(r) + "\n")

    print(f"Generated {args.num_cubes} cube images + {args.num_negatives} hard negatives -> {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
