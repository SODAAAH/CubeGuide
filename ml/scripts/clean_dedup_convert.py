#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Automated Data Cleaning, Deduplication, Conversion & Visual QA
===================================================================================

Processes all legally acquired datasets under `ml/raw_downloads/` plus the optional
procedural synthetic dataset (`ml/data/synthetic_procedural/synthetic_manifest.jsonl`).

Strict Engineering & Integrity Rules:
  1. Never fabricates 4-corner perspective landmarks from axis-aligned bounding boxes.
  2. Visually disqualified sources are explicitly excluded from training/real counts:
     - `kaggle_pedrogazevedo27`: flat synthetic isometric diagrams (not real camera photos)
     - `gh_tik0`: physical 2x2 puzzle clamped in robot rig (not a 3x3 Rubik's Cube)
  3. Exact SHA-256 deduplication keeps the richest-annotated copy across sources.
  4. 64-bit `dHash` near-duplicate detection (`Hamming <= 5`) clusters variants & video
     frames into one `group_id` so ZERO near-duplicates or augmented variants leak across
     the 70% / 15% / 15% train/val/test split.
  5. Strictly separates `real`, `synthetic_pbr`, and `synthetic_procedural` counts.

Outputs:
  - `ml/dataset_manifest.csv`
  - `ml/data/unified_manifest.jsonl`
  - `ml/dataset_statistics.json`
  - `ml/artifacts/contact_sheets/*.jpg`

Usage:
  python ml/scripts/clean_dedup_convert.py
"""

import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import random
import re
from collections import Counter, defaultdict
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image, ImageDraw

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ML_ROOT = REPO_ROOT / "ml"
RAW_DIR = ML_ROOT / "raw_downloads"
SYN_MANIFEST = ML_ROOT / "data" / "synthetic_procedural" / "synthetic_manifest.jsonl"
OUT_CSV = ML_ROOT / "dataset_manifest.csv"
OUT_JSONL = ML_ROOT / "data" / "unified_manifest.jsonl"
OUT_STATS = ML_ROOT / "dataset_statistics.json"
CS_DIR = ML_ROOT / "artifacts" / "contact_sheets"

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
COLOR_MAP = {
    "W": "white", "WHITE": "white",
    "Y": "yellow", "YELLOW": "yellow",
    "R": "red", "RED": "red",
    "O": "orange", "ORANGE": "orange",
    "B": "blue", "BLUE": "blue",
    "G": "green", "GREEN": "green",
}

# Local cube faces for BOP 6D pose projection (matches models_info.json half-extent)
BOP_FACE_DEFS = [
    ("F", np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    ("B", np.array([0.0, 0.0, -1.0]), np.array([-1.0, 0.0, 0.0]), np.array([0.0, -1.0, 0.0])),
    ("R", np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0]), np.array([0.0, -1.0, 0.0])),
    ("L", np.array([-1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0]), np.array([0.0, -1.0, 0.0])),
    ("U", np.array([0.0, 1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 1.0])),
    ("D", np.array([0.0, -1.0, 0.0]), np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, -1.0])),
]


def order_quad_cw(pts: List[Tuple[float, float]]) -> List[Tuple[float, float]]:
    mx = sum(p[0] for p in pts) / 4.0
    my = sum(p[1] for p in pts) / 4.0
    ordered = sorted(pts, key=lambda p: math.atan2(p[1] - my, p[0] - mx))
    tl = min(range(4), key=lambda i: ordered[i][0] + ordered[i][1])
    return ordered[tl:] + ordered[:tl]


def is_convex_quad(pts: List[Tuple[float, float]]) -> bool:
    if len(pts) != 4:
        return False
    signs = []
    for i in range(4):
        p0, p1, p2 = pts[i], pts[(i + 1) % 4], pts[(i + 2) % 4]
        cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0])
        if abs(cross) < 1e-6:
            return False
        signs.append(cross > 0)
    return len(set(signs)) == 1


def compute_dhash(img: Image.Image) -> int:
    gray = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    diff = gray[:, 1:] > gray[:, :-1]
    val = 0
    for bit in diff.ravel():
        val = (val << 1) | int(bit)
    return val


def hamming64(a: int, b: int) -> int:
    return (a ^ b).bit_count()


def extract_bop_scene_id(source_id: str, image_path: str) -> Optional[str]:
    """Returns 6-digit BOP scene directory name for hf_liujingyuan_test, else None."""
    if source_id != "hf_liujingyuan_test":
        return None
    parts = str(image_path).replace("\\", "/").split("/")
    for pt in parts:
        if len(pt) == 6 and pt.isdigit():
            return pt
    return None


def extract_original_stem(source_id: str, image_path: str) -> str:
    """Returns canonical base image stem (stripping Roboflow .rf.<hash> suffix)."""
    name = pathlib.PurePosixPath(str(image_path).replace("\\", "/")).name
    if source_id == "hf_seandavidreed":
        return name.split(".rf.")[0]
    return pathlib.PurePosixPath(name).stem


def assign_anti_leakage_groups(candidates: List[Dict[str, Any]], hamming_thresh: int = 5) -> List[str]:
    """
    Assigns group_ids without cross-source, cross-BOP-scene, or split-stem leakage.

    1. BOP scenes (`hf_liujingyuan_test`) are strictly isolated by scene_id; dHash similarity
       across distinct scenes (e.g. 000059 vs 000060) NEVER merges them.
    2. For all non-BOP sources with original stems (especially `hf_seandavidreed` `.rf.` variants),
       all records sharing `(source_id, base_stem)` are atomically bound into one Union-Find
       component BEFORE any within-source dHash clustering runs, so a stem can NEVER split.
    """
    n = len(candidates)
    if n == 0:
        return []

    parent = list(range(n))

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a: int, b: int) -> None:
        ra, rb = find(a), find(b)
        if ra != rb:
            # Keep lexicographically smaller base group key as canonical root
            if str(candidates[ra].get("group_key", "")) <= str(candidates[rb].get("group_key", "")):
                parent[rb] = ra
            else:
                parent[ra] = rb

    # Step 1: Atomically bind identical group_keys (includes BOP scenes & studio blocks)
    # and identical (source_id, original_stem) pairs.
    first_by_key: Dict[Tuple[str, ...], int] = {}
    for i, c in enumerate(candidates):
        sid = str(c.get("source_id", ""))
        gkey = str(c.get("group_key", f"{sid}|{i}"))
        rel_path = str(c.get("image_path") or c.get("path") or "")
        scene_id = extract_bop_scene_id(sid, rel_path)
        stem = extract_original_stem(sid, rel_path)

        k_group = ("gk", sid, scene_id or "", gkey)
        if k_group in first_by_key:
            union(first_by_key[k_group], i)
        else:
            first_by_key[k_group] = i

        if sid != "kaggle_bjoernjostein" and scene_id is None and stem:
            k_stem = ("st", sid, stem)
            if k_stem in first_by_key:
                union(first_by_key[k_stem], i)
            else:
                first_by_key[k_stem] = i

    # Step 2: Within-scope dHash clustering (NEVER cross source_id or BOP scene_id).
    # For stem-grouped real datasets (hf_seandavidreed, gh_phonght32, kaggle_aryan7004, etc.),
    # merging links WHOLE stem components atomically so no variant is orphaned.
    by_scope: Dict[Tuple[str, str], List[Tuple[int, int]]] = defaultdict(list)
    for i, c in enumerate(candidates):
        dh = c.get("dhash")
        if dh is None:
            continue
        dh_int = int(dh, 16) if isinstance(dh, str) else int(dh)
        sid = str(c.get("source_id", ""))
        rel_path = str(c.get("image_path") or c.get("path") or "")
        scene_id = extract_bop_scene_id(sid, rel_path)
        if sid in ("kaggle_bjoernjostein", "hf_liujingyuan_test"):
            # BOP scenes already isolated per scene_id; studio cutouts stay in train via fixed/block grouping.
            continue
        by_scope[(sid, scene_id or "")].append((i, dh_int))

    for scope_items in by_scope.values():
        m = len(scope_items)
        if m < 2:
            continue
        # Bound pairwise work safely while catching every near-duplicate in small/medium real sets
        for a_idx in range(m):
            ia, dha = scope_items[a_idx]
            for b_idx in range(a_idx + 1, m):
                ib, dhb = scope_items[b_idx]
                if hamming64(dha, dhb) <= hamming_thresh:
                    union(ia, ib)

    # Canonical group_id per component
    comp_label: Dict[int, str] = {}
    for i, c in enumerate(candidates):
        r = find(i)
        lbl = str(c.get("group_key", ""))
        if r not in comp_label or (lbl and lbl < comp_label[r]):
            comp_label[r] = lbl
    return [comp_label[find(i)] for i in range(n)]


def compute_supervision_fields(rec: Dict[str, Any]) -> Dict[str, Any]:
    """Derives explicit, honest supervision flags (never infers negative from missing labels)."""
    src = str(rec.get("source_id", ""))
    ann = str(rec.get("annotation_source", ""))
    is_neg = bool(rec.get("is_negative", False)) or src == "synthetic_procedural_neg" or ann == "procedural_hard_negative"
    has_bbox = bool(rec.get("has_cube_bbox", False)) and rec.get("cube_bbox_norm") is not None
    has_corners = bool(rec.get("has_face_corners", False)) and len(rec.get("faces") or []) > 0
    if is_neg and (has_bbox or has_corners):
        raise RuntimeError(f"Contradictory record marked is_negative with positive labels: {rec.get('image_path')}")
    has_cube_sup = has_bbox or is_neg
    has_face_sup = has_corners or is_neg
    if is_neg:
        status = "hard_negative"
    elif has_corners and has_bbox:
        status = "full_face_and_bbox"
    elif has_corners:
        status = "face_corners_only"
    elif has_bbox:
        status = "bbox_only"
    else:
        status = "unlabeled_unknown"
    return {
        "is_negative": is_neg,
        "has_cube_bbox": has_bbox,
        "has_face_corners": has_corners,
        "has_cube_supervision": has_cube_sup,
        "has_face_supervision": has_face_sup,
        "supervision_status": status,
    }


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_image(path: pathlib.Path, derive_black_bg_bbox: bool = False) -> Tuple[Optional[Tuple[int, int, int, float, Optional[List[float]]]], Optional[str]]:
    """Single-pass decode: returns ((width, height, dhash, std_dev, fg_bbox), None) or (None, reject_reason)."""
    try:
        with Image.open(path) as im:
            im.load()
            rgb = im.convert("RGB")
            w, h = rgb.size
            if w < 128 or h < 128:
                return None, "too_small"
            aspect = w / max(h, 1)
            if aspect < 0.2 or aspect > 5.0:
                return None, "extreme_aspect"
            small = np.asarray(rgb.resize((64, 64), Image.BILINEAR), dtype=np.float32)
            std_dev = float(small.std())
            if std_dev < 4.0:
                return None, "blank_frame"
            dh = compute_dhash(rgb)
            fg_bbox = compute_black_bg_tight_bbox_from_rgb(rgb) if derive_black_bg_bbox else None
            return (w, h, dh, std_dev, fg_bbox), None
    except Exception:
        return None, "corrupt"


def parse_yolo_bbox_list(lbl_path: pathlib.Path) -> List[List[float]]:
    """Parses YOLO cx,cy,w,h lines and returns all valid [x1, y1, x2, y2] boxes in [0, 1]."""
    if not lbl_path.exists():
        return []
    boxes: List[List[float]] = []
    for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        try:
            cx, cy, bw, bh = map(float, parts[1:5])
        except ValueError:
            continue
        if bw < 0.03 or bh < 0.03 or bw > 1.05 or bh > 1.05:
            continue
        x1 = max(0.0, cx - bw * 0.5)
        y1 = max(0.0, cy - bh * 0.5)
        x2 = min(1.0, cx + bw * 0.5)
        y2 = min(1.0, cy + bh * 0.5)
        if x2 - x1 >= 0.03 and y2 - y1 >= 0.03:
            boxes.append([round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)])
    return boxes


def parse_yolo_bbox_file(lbl_path: pathlib.Path) -> Optional[List[float]]:
    """Returns tight union bbox [x1, y1, x2, y2] ONLY when valid boxes exist."""
    boxes = parse_yolo_bbox_list(lbl_path)
    if not boxes:
        return None
    return [
        round(min(b[0] for b in boxes), 6),
        round(min(b[1] for b in boxes), 6),
        round(max(b[2] for b in boxes), 6),
        round(max(b[3] for b in boxes), 6),
    ]


def compute_black_bg_tight_bbox_from_rgb(rgb_img: Image.Image) -> Optional[List[float]]:
    """Single-pass tight foreground cube bbox from an already-open RGB Image (black studio bg)."""
    w, h = rgb_img.size
    rgb = np.asarray(rgb_img)
    fg = rgb.sum(axis=-1) > 24
    ys, xs = np.where(fg)
    if len(xs) < 400:
        return None
    x1, x2 = float(xs.min()) / w, float(xs.max()) / w
    y1, y2 = float(ys.min()) / h, float(ys.max()) / h
    if x2 - x1 < 0.05 or y2 - y1 < 0.05:
        return None
    return [round(x1, 6), round(y1, 6), round(x2, 6), round(y2, 6)]


def _parse_class_names_yaml(yaml_path: pathlib.Path) -> List[str]:
    if not yaml_path.exists():
        return []
    txt = yaml_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"names\s*:\s*\[([^\]]+)\]", txt, re.S)
    if m:
        raw = m.group(1)
        return [tok.strip().strip("'\"") for tok in raw.split(",") if tok.strip()]
    return []


BOP_BGR_TO_COLOR = {
    (0, 0, 255): "red",
    (0, 165, 255): "orange",
    (0, 255, 0): "green",
    (0, 255, 255): "yellow",
    (255, 0, 0): "blue",
    (255, 255, 255): "white",
}


def _map_bop_bgr(bgr) -> str:
    if bgr is None or len(bgr) != 3:
        return "unknown"
    return BOP_BGR_TO_COLOR.get((int(bgr[0]), int(bgr[1]), int(bgr[2])), "unknown")


def _extract_bop_stickers(cube_color_frame: Dict[str, Any], face_name: str) -> Tuple[str, List[str]]:
    fv = (cube_color_frame or {}).get(face_name)
    if not fv or not isinstance(fv, dict):
        return "unknown", []
    raw_colors = fv.get("colors") or []
    if len(raw_colors) != 9:
        return "unknown", []
    mapped = [_map_bop_bgr(c) for c in raw_colors]
    return mapped[4], mapped


def extract_4_corners_from_9_quads(quads: List[List[List[float]]]) -> Optional[List[Tuple[float, float]]]:
    """Computes exact 4 clockwise outer face corners from the 9 author-provided sticker quads."""
    pts_set = set()
    for q in quads:
        if not q or len(q) < 4:
            continue
        for p in q:
            if p is not None and len(p) == 2:
                pts_set.add((float(p[0]), float(p[1])))
    pts = sorted(pts_set)
    if len(pts) < 4:
        return None

    def cross(o: Tuple[float, float], a: Tuple[float, float], b: Tuple[float, float]) -> float:
        return (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0])

    lower: List[Tuple[float, float]] = []
    for p in pts:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], p) <= 0:
            lower.pop()
        lower.append(p)
    upper: List[Tuple[float, float]] = []
    for p in reversed(pts):
        while len(upper) >= 2 and cross(upper[-2], upper[-1], p) <= 0:
            upper.pop()
        upper.append(p)
    hull = lower[:-1] + upper[:-1]
    if len(hull) < 4:
        return None
    while len(hull) > 4:
        n = len(hull)
        min_idx = min(
            range(n),
            key=lambda i: abs(cross(hull[(i - 1) % n], hull[i], hull[(i + 1) % n])),
        )
        hull.pop(min_idx)
    return order_quad_cw(hull)


def collect_raw_candidates(reject_counts: Counter) -> List[Dict[str, Any]]:
    candidates: List[Dict[str, Any]] = []

    # 1. Visually disqualified sources recorded honestly in rejection stats
    for bad_sid, reason in [
        ("kaggle_pedrogazevedo27", "disqualified_2d_diagram_not_photo"),
        ("gh_tik0", "disqualified_2x2_cube_not_3x3"),
    ]:
        bad_root = RAW_DIR / bad_sid / "extracted"
        if bad_root.exists():
            cnt = sum(1 for p in bad_root.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
            reject_counts[f"{reason}:{bad_sid}"] += cnt

    # 2. kaggle_aryan7004 (CC0, real cluttered-desk stickerless 3x3 + YOLO bbox)
    k_ar = RAW_DIR / "kaggle_aryan7004" / "extracted"
    if k_ar.exists():
        for img_p in sorted((k_ar / "images").glob("*")):
            if img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_p = k_ar / "labels" / (img_p.stem + ".txt")
            bbox = parse_yolo_bbox_file(lbl_p)
            candidates.append({
                "path": img_p,
                "source_id": "kaggle_aryan7004",
                "license": "CC0: Public Domain",
                "domain": "real",
                "group_key": f"aryan7004|{img_p.stem}",
                "has_cube_bbox": bbox is not None,
                "cube_bbox_norm": bbox,
                "has_face_corners": False,
                "has_sticker_labels": False,
                "annotation_source": "ground_truth_yolo_bbox" if bbox else "unlabeled_real",
                "cube_finish": "stickerless",
                "background_tag": "cluttered_desk",
                "faces": [],
                "richness": 3 if bbox else 1,
            })

    # 3. kaggle_bjoernjostein (CC0, real studio cutout photos on black bg + xRot + single-pass tight fg bbox)
    k_bj = RAW_DIR / "kaggle_bjoernjostein" / "extracted"
    if k_bj.exists():
        bj_imgs = sorted(p for p in k_bj.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        for idx, img_p in enumerate(bj_imgs):
            subset = img_p.parent.parent.name
            candidates.append({
                "path": img_p,
                "source_id": "kaggle_bjoernjostein",
                "license": "CC0: Public Domain",
                "domain": "real",
                "group_key": f"bjoernjostein|{subset}|block_{idx // 100:03d}",
                "derive_black_bg_bbox": True,
                "has_cube_bbox": False,
                "cube_bbox_norm": None,
                "has_face_corners": False,
                "has_sticker_labels": False,
                "annotation_source": "foreground_mask_bbox",
                "cube_finish": "matte_stickered",
                "background_tag": "masked_black_studio",
                "faces": [],
                "richness": 2,
            })

    # 4. kaggle_sank3t (CC0, real white-body cube photos, unlabeled)
    k_sa = RAW_DIR / "kaggle_sank3t" / "extracted"
    if k_sa.exists():
        for img_p in sorted(k_sa.rglob("*")):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            candidates.append({
                "path": img_p,
                "source_id": "kaggle_sank3t",
                "license": "CC0: Public Domain",
                "domain": "real",
                "group_key": f"sank3t|{img_p.stem}",
                "has_cube_bbox": False,
                "cube_bbox_norm": None,
                "has_face_corners": False,
                "has_sticker_labels": False,
                "annotation_source": "unlabeled_real",
                "cube_finish": "stickered_white_body",
                "background_tag": "dark_cloth",
                "faces": [],
                "richness": 1,
            })

    # 5. gh_phonght32 (MIT, real cluttered webcam photos + YOLO bboxes)
    gh_ph = RAW_DIR / "gh_phonght32" / "extracted" / "yoloV2-detectRubik-master"
    if gh_ph.exists():
        for sub in ["BBoxLabelTool", "datasets"]:
            img_dir = gh_ph / sub / "Images" / "001"
            lbl_dir = gh_ph / sub / "Labels" / "output"
            if not img_dir.exists():
                continue
            for img_p in sorted(img_dir.glob("*")):
                if img_p.suffix.lower() not in IMAGE_EXTS:
                    continue
                boxes = parse_yolo_bbox_list(lbl_dir / (img_p.stem + ".txt"))
                single_bbox = boxes[0] if len(boxes) == 1 else None
                ann_src = (
                    "ground_truth_yolo_single_bbox"
                    if single_bbox is not None
                    else ("multi_cube_yolo_bboxes" if len(boxes) >= 2 else "unlabeled_real")
                )
                candidates.append({
                    "path": img_p,
                    "source_id": "gh_phonght32",
                    "license": "MIT",
                    "domain": "real",
                    "group_key": f"phonght32|{img_p.stem}",
                    "has_cube_bbox": single_bbox is not None,
                    "cube_bbox_norm": single_bbox,
                    "all_bboxes_norm": boxes,
                    "has_face_corners": False,
                    "has_sticker_labels": False,
                    "annotation_source": ann_src,
                    "cube_finish": "matte_stickered",
                    "background_tag": "office_webcam_clutter",
                    "faces": [],
                    "richness": 3 if single_bbox is not None else (2 if boxes else 1),
                })

    # 6. gh_itsyuimorii (MIT, real photos + LabelMe face & tile color rectangles)
    gh_it = RAW_DIR / "gh_itsyuimorii" / "extracted"
    if gh_it.exists():
        for img_p in sorted(gh_it.rglob("*")):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_p = img_p.with_suffix(".json")
            bbox = None
            has_stickers = False
            sticker_boxes = []
            if lbl_p.exists():
                try:
                    lj = json.loads(lbl_p.read_text(encoding="utf-8", errors="ignore"))
                    iw = float(lj.get("imageWidth") or 0)
                    ih = float(lj.get("imageHeight") or 0)
                    if iw <= 0 or ih <= 0:
                        with Image.open(img_p) as im:
                            iw, ih = im.size
                    xs1, ys1, xs2, ys2 = [], [], [], []
                    for sh in lj.get("shapes", []):
                        pts = sh.get("points") or []
                        if len(pts) < 2:
                            continue
                        px = [float(p[0]) / iw for p in pts]
                        py = [float(p[1]) / ih for p in pts]
                        x1, x2 = max(0.0, min(px)), min(1.0, max(px))
                        y1, y2 = max(0.0, min(py)), min(1.0, max(py))
                        label = str(sh.get("label", "")).lower()
                        if label == "face" or "_tile" in label:
                            xs1.append(x1); ys1.append(y1); xs2.append(x2); ys2.append(y2)
                        if label.endswith("_tile"):
                            col_tok = label.replace("_tile", "").upper()
                            if col_tok in COLOR_MAP:
                                sticker_boxes.append({"color": COLOR_MAP[col_tok], "bbox_norm": [round(x1, 5), round(y1, 5), round(x2, 5), round(y2, 5)]})
                    if xs1:
                        bbox = [round(min(xs1), 6), round(min(ys1), 6), round(max(xs2), 6), round(max(ys2), 6)]
                    has_stickers = len(sticker_boxes) >= 6
                except Exception:
                    pass
            candidates.append({
                "path": img_p,
                "source_id": "gh_itsyuimorii",
                "license": "MIT",
                "domain": "real",
                "group_key": f"itsyuimorii|{img_p.stem}",
                "has_cube_bbox": bbox is not None,
                "cube_bbox_norm": bbox,
                "has_face_corners": False,
                "has_sticker_labels": has_stickers,
                "sticker_boxes": sticker_boxes,
                "annotation_source": "labelme_face_and_tiles" if has_stickers else ("labelme_bbox" if bbox else "unlabeled_real"),
                "cube_finish": "matte_stickered",
                "background_tag": "mixed_real",
                "faces": [],
                "richness": 5 if has_stickers else (3 if bbox else 1),
            })

    # 7. hf_seandavidreed (Apache-2.0 / upstream CC BY 4.0, real sticker polygon segmentation)
    hf_sd = RAW_DIR / "hf_seandavidreed" / "extracted"
    if hf_sd.exists():
        names = _parse_class_names_yaml(hf_sd / "data.yaml")
        for img_p in sorted(hf_sd.rglob("*")):
            if not img_p.is_file() or img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            stem_orig = img_p.name.split(".rf.")[0]  # Group all Roboflow augmentations together!
            lbl_p = img_p.parent.parent / "labels" / (img_p.stem + ".txt")
            bbox = None
            sticker_boxes = []
            if lbl_p.exists():
                xs, ys = [], []
                for line in lbl_p.read_text(encoding="utf-8", errors="ignore").splitlines():
                    toks = line.strip().split()
                    if len(toks) < 7 or (len(toks) - 1) % 2 != 0:
                        continue
                    try:
                        cid = int(toks[0])
                        coords = list(map(float, toks[1:]))
                    except ValueError:
                        continue
                    px = coords[0::2]
                    py = coords[1::2]
                    xs.extend(px); ys.extend(py)
                    cname = names[cid] if cid < len(names) else ""
                    col_char = cname.split("_")[0].upper() if cname else ""
                    if col_char in COLOR_MAP:
                        sticker_boxes.append({
                            "color": COLOR_MAP[col_char],
                            "bbox_norm": [round(max(0.0, min(px)), 5), round(max(0.0, min(py)), 5), round(min(1.0, max(px)), 5), round(min(1.0, max(py)), 5)],
                        })
                if xs:
                    bbox = [round(max(0.0, min(xs)), 6), round(max(0.0, min(ys)), 6), round(min(1.0, max(xs)), 6), round(min(1.0, max(ys)), 6)]
            candidates.append({
                "path": img_p,
                "source_id": "hf_seandavidreed",
                "license": "Apache-2.0 / CC BY 4.0",
                "domain": "real",
                "group_key": f"seandavidreed|{stem_orig}",
                "has_cube_bbox": bbox is not None,
                "cube_bbox_norm": bbox,
                "has_face_corners": False,
                "has_sticker_labels": len(sticker_boxes) >= 6,
                "sticker_boxes": sticker_boxes,
                "annotation_source": "sticker_polygon_segmentation" if sticker_boxes else "unlabeled_real",
                "cube_finish": "matte_stickered",
                "background_tag": "mixed_real",
                "faces": [],
                "richness": 6 if sticker_boxes else 1,
            })

    # 8. hf_liujingyuan_test (Apache-2.0, SYNTHETIC 3D PBR — exact author cube_color.json 9-sticker quads!)
    # Visual QA verified 16/16 frames are synthetic PBR renders and exact quad hulls snap pixel-tightly
    # onto every visible face (0/16 misalignment vs earlier models_info/BOP matrix mismatch).
    hf_lj = RAW_DIR / "hf_liujingyuan_test" / "extracted"
    if (hf_lj / "test").exists():
        for scene_dir in sorted((hf_lj / "test").rglob("cube_color.json")):
            sd = scene_dir.parent
            scene_id = sd.name
            cc_all = json.loads(scene_dir.read_text(encoding="utf-8"))
            gti_p = sd / "scene_gt_info.json"
            gti = json.loads(gti_p.read_text(encoding="utf-8")) if gti_p.exists() else {}
            rgb_dir = sd / "rgb"
            mask_dir = sd / "mask_visib"
            if not rgb_dir.exists():
                continue
            keys = sorted(cc_all.keys(), key=lambda x: int(x) if x.isdigit() else 0)
            for k in keys:
                img_p = rgb_dir / f"{int(k):06d}.jpg"
                if not img_p.exists():
                    img_p = rgb_dir / f"{int(k):06d}.png"
                if not img_p.exists():
                    continue
                cc_frame = cc_all.get(k) or {}
                if not isinstance(cc_frame, dict) or not cc_frame:
                    continue
                w_img, h_img = 640.0, 480.0
                mask_p = mask_dir / f"{int(k):06d}_000000.png"
                mask_arr = None
                if mask_p.exists():
                    with Image.open(mask_p) as mim:
                        mask_arr = np.asarray(mim.convert("L")) > 127
                        h_img, w_img = float(mask_arr.shape[0]), float(mask_arr.shape[1])

                gti_entry = (gti.get(k) or [{}])[0] if isinstance(gti.get(k), list) else {}
                cube_occ_fallback = round(max(0.0, min(1.0, 1.0 - float(gti_entry.get("visib_fract", 1.0)))), 4)

                faces_out = []
                all_x, all_y = [], []
                any_stickers = False
                for fname, fv in cc_frame.items():
                    if not isinstance(fv, dict):
                        continue
                    quads = fv.get("quads") or []
                    if len(quads) != 9:
                        continue
                    ordered = extract_4_corners_from_9_quads(quads)
                    if not ordered or not is_convex_quad(ordered):
                        continue
                    if any(px < -4 or px > w_img + 4 or py < -4 or py > h_img + 4 for px, py in ordered):
                        continue
                    occ = cube_occ_fallback
                    if mask_arr is not None:
                        x0 = max(0, int(math.floor(min(p[0] for p in ordered))))
                        y0 = max(0, int(math.floor(min(p[1] for p in ordered))))
                        x1 = min(int(w_img), int(math.ceil(max(p[0] for p in ordered))) + 1)
                        y1 = min(int(h_img), int(math.ceil(max(p[1] for p in ordered))) + 1)
                        if x1 - x0 > 2 and y1 - y0 > 2:
                            local_pts = [(p[0] - x0, p[1] - y0) for p in ordered]
                            poly_im = Image.new("L", (x1 - x0, y1 - y0), 0)
                            ImageDraw.Draw(poly_im).polygon(local_pts, fill=255)
                            pm = np.asarray(poly_im) > 0
                            area = int(pm.sum())
                            if area > 16:
                                vis = float((pm & mask_arr[y0:y1, x0:x1]).sum()) / float(area)
                                occ = round(max(0.0, min(1.0, 1.0 - vis)), 4)
                    center_col, stickers_9 = _extract_bop_stickers(cc_frame, fname)
                    if len(stickers_9) == 9:
                        any_stickers = True
                    all_x.extend(p[0] for p in ordered)
                    all_y.extend(p[1] for p in ordered)
                    faces_out.append({
                        "corners_norm": [[round(max(0.0, min(1.0, p[0] / w_img)), 6), round(max(0.0, min(1.0, p[1] / h_img)), 6)] for p in ordered],
                        "occlusion_score": occ,
                        "center_color": center_col,
                        "stickers_9": stickers_9,
                    })

                bbox = None
                if all_x:
                    bbox = [
                        round(max(0.0, min(1.0, min(all_x) / w_img)), 6),
                        round(max(0.0, min(1.0, min(all_y) / h_img)), 6),
                        round(max(0.0, min(1.0, max(all_x) / w_img)), 6),
                        round(max(0.0, min(1.0, max(all_y) / h_img)), 6),
                    ]
                candidates.append({
                    "path": img_p,
                    "source_id": "hf_liujingyuan_test",
                    "license": "Apache-2.0",
                    "domain": "synthetic_pbr",
                    "group_key": f"liujingyuan_scene|{scene_id}",
                    "has_cube_bbox": bbox is not None,
                    "cube_bbox_norm": bbox,
                    "has_face_corners": len(faces_out) > 0,
                    "has_sticker_labels": any_stickers,
                    "annotation_source": "bop_author_9sticker_quad_hull_and_bgr_stickers" if any_stickers else ("bop_author_9sticker_quad_hull" if faces_out else "unlabeled"),
                    "cube_finish": "matte_stickered",
                    "background_tag": f"bop_pbr_scene_{scene_id}",
                    "faces": faces_out,
                    "richness": 12 if any_stickers else (10 if faces_out else 1),
                })

    # 9. wikimedia_commons (per-file verified CC0 / CC BY / CC BY-SA)
    wm = RAW_DIR / "wikimedia_commons"
    wm_attr_path = wm / "wikimedia_attribution.json"
    if wm_attr_path.exists():
        attrs = {a["file"]: a for a in json.loads(wm_attr_path.read_text(encoding="utf-8"))}
        for img_p in sorted((wm / "extracted").glob("*")):
            if img_p.suffix.lower() not in IMAGE_EXTS:
                continue
            am = attrs.get(img_p.name, {})
            candidates.append({
                "path": img_p,
                "source_id": "wikimedia_commons",
                "license": am.get("license", "CC-verified"),
                "domain": "real",
                "group_key": f"wikimedia|{img_p.stem}",
                "has_cube_bbox": False,
                "cube_bbox_norm": None,
                "has_face_corners": False,
                "has_sticker_labels": False,
                "annotation_source": "unlabeled_mixed_needs_filtering",
                "cube_finish": "mixed_real",
                "background_tag": "wikimedia_in_the_wild",
                "faces": [],
                "richness": 1,
            })

    return candidates


def _paste_letterboxed(sheet: Image.Image, img: Image.Image, x0: int, y0: int, tw: int, th: int) -> Tuple[int, int, float, float]:
    """Pastes img into (x0, y0, tw, th) preserving aspect ratio; returns (ox, oy, drawn_w, drawn_h)."""
    iw, ih = img.size
    scale = min(tw / max(iw, 1), th / max(ih, 1))
    dw = max(1, int(round(iw * scale)))
    dh = max(1, int(round(ih * scale)))
    ox = x0 + (tw - dw) // 2
    oy = y0 + (th - dh) // 2
    sheet.paste(img.convert("RGB").resize((dw, dh), Image.BILINEAR), (ox, oy))
    return ox, oy, float(dw), float(dh)


def render_contact_sheet(items: List[Dict[str, Any]], out_path: pathlib.Path, title: str, max_items: int = 16) -> None:
    if not items:
        return
    CS_DIR.mkdir(parents=True, exist_ok=True)
    cols = 4
    rows = max(1, math.ceil(min(len(items), max_items) / cols))
    tile_w, tile_h = 260, 220
    sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (16, 20, 28))
    draw = ImageDraw.Draw(sheet)
    picks = items[:max_items]
    for i, rec in enumerate(picks):
        r, c = divmod(i, cols)
        x0, y0 = c * tile_w + 4, r * tile_h + 22
        try:
            with Image.open(REPO_ROOT / rec["image_path"]) as im:
                ox, oy, dw, dh = _paste_letterboxed(sheet, im, x0, y0, tile_w - 8, tile_h - 26)
                od = ImageDraw.Draw(sheet)
                if rec.get("cube_bbox_norm"):
                    bx1, by1, bx2, by2 = rec["cube_bbox_norm"]
                    od.rectangle([ox + bx1 * dw, oy + by1 * dh, ox + bx2 * dw, oy + by2 * dh], outline=(255, 193, 7), width=2)
                for fa in rec.get("faces", []):
                    pts = [(ox + p[0] * dw, oy + p[1] * dh) for p in fa["corners_norm"]]
                    od.polygon(pts, outline=(0, 229, 255), width=2)
                    for k, pt in enumerate(pts):
                        od.ellipse([pt[0] - 3, pt[1] - 3, pt[0] + 3, pt[1] + 3], fill=(255, 64, 129))
                lbl = f"{rec['source_id']} | {rec['split']} | f={len(rec.get('faces', []))}"
                draw.text((x0 + 2, r * tile_h + 4), lbl[:34], fill=(0, 229, 255))
        except Exception as e:
            draw.text((x0 + 6, y0 + 20), f"ERR {e}", fill=(255, 80, 80))
    sheet.save(out_path, quality=88)


def main() -> int:
    reject_counts: Counter = Counter()
    raw_cands = collect_raw_candidates(reject_counts)
    print(f"Collected {len(raw_cands)} raw candidate image paths (pre-cleaning).", flush=True)

    # Sort richest annotations first so exact deduplication preserves the best label!
    raw_cands.sort(key=lambda r: -int(r.get("richness", 0)))

    seen_sha: set = set()
    kept_real_records: List[Dict[str, Any]] = []
    # Deduplicate near-identical consecutive frames strictly WITHIN (source_id, bop_scene_id)
    # without overwriting group_id across distinct scenes or splitting original stems!
    dhash_by_scope: Dict[Tuple[str, str], List[Tuple[int, str]]] = defaultdict(list)
    near_dup_count = 0

    for cand in raw_cands:
        p: pathlib.Path = cand["path"]
        info, err = validate_image(p, derive_black_bg_bbox=bool(cand.get("derive_black_bg_bbox", False)))
        if err is not None:
            reject_counts[err] += 1
            continue
        w, h, dh, _, fg_bbox = info
        if cand.get("derive_black_bg_bbox"):
            cand["cube_bbox_norm"] = fg_bbox
            cand["has_cube_bbox"] = fg_bbox is not None
            cand["annotation_source"] = "foreground_mask_bbox" if fg_bbox is not None else "unlabeled_real"
        sha = sha256_file(p)
        if sha in seen_sha:
            reject_counts["exact_duplicate"] += 1
            continue
        seen_sha.add(sha)

        rel = str(p.relative_to(REPO_ROOT)).replace("\\", "/")
        sid = cand["source_id"]
        scene_id = extract_bop_scene_id(sid, rel)
        stem = extract_original_stem(sid, rel)
        scope_key = (sid, scene_id or (stem if sid == "hf_seandavidreed" else ""))

        is_near_dup_drop = False
        for prev_dh, prev_key in dhash_by_scope[scope_key][-400:]:
            if hamming64(dh, prev_dh) <= 5:
                near_dup_count += 1
                # Drop near-identical redundant frames inside the same BOP scene or same source,
                # except keep hf_seandavidreed .rf. variants only if distinct enough (never split stems).
                if sid in (
                    "gh_phonght32", "gh_itsyuimorii", "kaggle_aryan7004",
                    "kaggle_sank3t", "wikimedia_commons", "hf_liujingyuan_test",
                ) and prev_key == cand["group_key"]:
                    is_near_dup_drop = True
                break
        if is_near_dup_drop:
            reject_counts["near_duplicate"] += 1
            continue
        dhash_by_scope[scope_key].append((dh, cand["group_key"]))

        rec = {
            "image_path": rel,
            "source_id": sid,
            "license": cand["license"],
            "domain": cand["domain"],
            "group_key": cand["group_key"],
            "group_id": cand["group_key"],
            "sha256": sha,
            "dhash": f"{dh:016x}",
            "dhash_int": dh,
            "width": w,
            "height": h,
            "has_cube_bbox": cand["has_cube_bbox"],
            "cube_bbox_norm": cand["cube_bbox_norm"],
            "has_face_corners": cand["has_face_corners"],
            "has_sticker_labels": cand["has_sticker_labels"],
            "sticker_boxes": cand.get("sticker_boxes", []),
            "annotation_source": cand["annotation_source"],
            "cube_finish": cand["cube_finish"],
            "background_tag": cand["background_tag"],
            "lighting_tag": "mixed",
            "faces": cand["faces"],
            "is_negative": False,
        }
        rec.update(compute_supervision_fields(rec))
        kept_real_records.append(rec)

    # Atomic anti-leakage grouping: binds stems first, clusters within-source real near-dups atomically,
    # and strictly preserves BOP scene boundaries (e.g. 000059 vs 000060 NEVER merge!).
    assigned_groups = assign_anti_leakage_groups(kept_real_records, hamming_thresh=5)
    for rec, gid in zip(kept_real_records, assigned_groups):
        rec["group_id"] = gid
        rec.pop("group_key", None)
        rec.pop("dhash_int", None)

    # Pin ALL kaggle_bjoernjostein studio cutouts into a single train-only group so ZERO cutouts enter val/test.
    for rec in kept_real_records:
        if rec["source_id"] == "kaggle_bjoernjostein":
            rec["group_id"] = "bjoernjostein_studio_train_only"

    # Append procedural synthetic images (strictly domain="synthetic_procedural", real hex dHash computed)
    syn_records: List[Dict[str, Any]] = []
    if SYN_MANIFEST.exists():
        with SYN_MANIFEST.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                syn_p = REPO_ROOT / row["image_path"]
                if not syn_p.exists():
                    continue
                with Image.open(syn_p) as im:
                    sw, sh = im.size
                    syn_dh = compute_dhash(im)
                rec = {
                    "image_path": row["image_path"],
                    "source_id": row["source_id"],
                    "license": row["license"],
                    "domain": "synthetic_procedural",
                    "group_id": row["capture_session_id"],
                    "sha256": sha256_file(syn_p),
                    "dhash": f"{syn_dh:016x}",
                    "width": sw,
                    "height": sh,
                    "has_cube_bbox": bool(row.get("has_cube_bbox", False)),
                    "cube_bbox_norm": row.get("cube_bbox_norm"),
                    "has_face_corners": bool(row.get("has_face_corners", False)),
                    "has_sticker_labels": bool(row.get("has_sticker_labels", False)),
                    "annotation_source": row.get("annotation_source", "procedural_exact_3d"),
                    "cube_finish": row.get("cube_finish", "mixed"),
                    "background_tag": row.get("background_tag", "procedural"),
                    "lighting_tag": row.get("lighting_tag", "mixed"),
                    "faces": row.get("faces", []),
                    "is_negative": row["source_id"] == "synthetic_procedural_neg",
                }
                rec.update(compute_supervision_fields(rec))
                syn_records.append(rec)

    all_records = kept_real_records + syn_records

    # Deterministic leakage-resistant 70% / 15% / 15% split grouped by group_id
    # Pin hf_liujingyuan_test's 6 distinct scenes cleanly to 4 train / 1 val / 1 test,
    # studio cutouts 100% to train, and procedural hard negatives 4/1/1!
    fixed_splits = {
        "bjoernjostein_studio_train_only": "train",
        "liujingyuan_scene|000055": "train",
        "liujingyuan_scene|000056": "train",
        "liujingyuan_scene|000057": "train",
        "liujingyuan_scene|000058": "train",
        "liujingyuan_scene|000059": "val",
        "liujingyuan_scene|000060": "test",
        "syn_neg_session_000": "train",
        "syn_neg_session_001": "train",
        "syn_neg_session_002": "train",
        "syn_neg_session_003": "train",
        "syn_neg_session_004": "val",
        "syn_neg_session_005": "test",
    }
    buckets: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in all_records:
        buckets[r["group_id"]].append(r)

    split_groups: Dict[str, set] = {"train": set(), "val": set(), "test": set()}
    for gid in sorted(buckets.keys()):
        if gid in fixed_splits:
            sp = fixed_splits[gid]
        else:
            hval = int(hashlib.sha256(gid.encode("utf-8")).hexdigest()[:8], 16) / 0xFFFFFFFF
            sp = "train" if hval < 0.70 else ("val" if hval < 0.85 else "test")
        split_groups[sp].add(gid)
        for r in buckets[gid]:
            r["split"] = sp

    # Assert ZERO group_id, SHA-256, BOP scene, and stem overlap across splits
    assert not (split_groups["train"] & split_groups["val"]), "Leakage train/val!"
    assert not (split_groups["train"] & split_groups["test"]), "Leakage train/test!"
    assert not (split_groups["val"] & split_groups["test"]), "Leakage val/test!"
    bop_sp: Dict[str, set] = defaultdict(set)
    stem_sp: Dict[Tuple[str, str], set] = defaultdict(set)
    sha_sp: Dict[str, set] = defaultdict(set)
    for r in all_records:
        sha_sp[r["sha256"]].add(r["split"])
        sc = extract_bop_scene_id(r["source_id"], r["image_path"])
        if sc is not None:
            bop_sp[sc].add(r["split"])
        elif r["source_id"] != "kaggle_bjoernjostein":
            stem_sp[(r["source_id"], extract_original_stem(r["source_id"], r["image_path"]))].add(r["split"])
    assert all(len(v) == 1 for v in sha_sp.values()), "SHA-256 leakage across splits!"
    assert all(len(v) == 1 for v in bop_sp.values()), f"BOP scene leakage: { {k: v for k, v in bop_sp.items() if len(v) > 1} }"
    assert all(len(v) == 1 for v in stem_sp.values()), f"Stem leakage: { {k: v for k, v in stem_sp.items() if len(v) > 1} }"

    # Write unified_manifest.jsonl
    OUT_JSONL.parent.mkdir(parents=True, exist_ok=True)
    with OUT_JSONL.open("w", encoding="utf-8") as f:
        for r in all_records:
            f.write(json.dumps(r) + "\n")

    # Write dataset_manifest.csv
    csv_cols = [
        "image_path", "source_id", "license", "domain", "split", "group_id",
        "width", "height", "sha256", "dhash", "is_negative", "has_cube_bbox",
        "has_cube_supervision", "has_face_corners", "has_face_supervision",
        "has_sticker_labels", "supervision_status", "num_faces", "annotation_source",
        "cube_finish", "background_tag",
    ]
    with OUT_CSV.open("w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=csv_cols)
        w.writeheader()
        for r in all_records:
            w.writerow({
                **{k: r.get(k, "") for k in csv_cols if k != "num_faces"},
                "num_faces": len(r.get("faces", [])),
            })

    # Compute exact honest statistics
    by_source = Counter(r["source_id"] for r in all_records)
    by_domain = Counter(r["domain"] for r in all_records)
    by_split_domain = Counter((r["split"], r["domain"]) for r in all_records)
    stats = {
        "generated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "summary": {
            "total_unique_images": len(all_records),
            "unique_real_images": sum(1 for r in all_records if r["domain"] == "real"),
            "unique_real_in_the_wild_images": sum(1 for r in all_records if r["domain"] == "real" and r["background_tag"] != "masked_black_studio"),
            "unique_real_studio_cutout_images": sum(1 for r in all_records if r["domain"] == "real" and r["background_tag"] == "masked_black_studio"),
            "unique_synthetic_pbr_images": sum(1 for r in all_records if r["domain"] == "synthetic_pbr"),
            "unique_synthetic_procedural_images": sum(1 for r in all_records if r["domain"] == "synthetic_procedural" and not r["is_negative"]),
            "unique_hard_negative_images": sum(1 for r in all_records if r["is_negative"]),
            "usable_with_cube_bbox": sum(1 for r in all_records if r["has_cube_bbox"]),
            "usable_with_4corner_faces": sum(1 for r in all_records if r["has_face_corners"]),
            "usable_with_sticker_labels": sum(1 for r in all_records if r["has_sticker_labels"]),
            "unlabeled_real_images": sum(1 for r in all_records if r["domain"] == "real" and r["supervision_status"] == "unlabeled_unknown"),
            "near_dup_clustered_pairs": near_dup_count,
            "total_rejected_entries": sum(reject_counts.values()),
            "zero_leakage_verified": True,
        },
        "by_source": dict(sorted(by_source.items())),
        "by_domain": dict(sorted(by_domain.items())),
        "by_split_and_domain": {f"{sp}:{dom}": cnt for (sp, dom), cnt in sorted(by_split_domain.items())},
        "rejection_reasons": dict(sorted(reject_counts.items())),
    }
    OUT_STATS.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    # Render QA contact sheets
    rng = random.Random(42)
    real_bbox = [r for r in kept_real_records if r["source_id"] in ("kaggle_aryan7004", "gh_phonght32", "gh_itsyuimorii", "hf_seandavidreed") and r["has_cube_bbox"]]
    rng.shuffle(real_bbox)
    render_contact_sheet(real_bbox, CS_DIR / "bbox_annotations_qa.jpg", "Real BBox QA")

    bop_items = [r for r in kept_real_records if r["source_id"] == "hf_liujingyuan_test" and r["has_face_corners"]]
    if bop_items:
        step = max(1, len(bop_items) // 16)
        render_contact_sheet(bop_items[::step][:16], CS_DIR / "bop_4corner_projections_qa.jpg", "BOP 4-Corner Projection QA")

    syn_items = [r for r in syn_records if r["has_face_corners"]]
    rng.shuffle(syn_items)
    render_contact_sheet(syn_items, CS_DIR / "synthetic_procedural_qa.jpg", "Synthetic Procedural QA")

    sticker_items = [r for r in kept_real_records if r["source_id"] in ("hf_seandavidreed", "gh_itsyuimorii") and r.get("sticker_boxes")]
    rng.shuffle(sticker_items)
    if sticker_items:
        cols, rows = 4, max(1, math.ceil(min(len(sticker_items), 16) / 4))
        tile_w, tile_h = 260, 220
        sheet = Image.new("RGB", (cols * tile_w, rows * tile_h), (16, 20, 28))
        draw = ImageDraw.Draw(sheet)
        col_rgb = {
            "white": (245, 245, 245), "yellow": (255, 225, 40), "red": (240, 60, 60),
            "orange": (255, 145, 40), "blue": (70, 140, 255), "green": (40, 210, 100),
        }
        for i, rec in enumerate(sticker_items[:16]):
            rr, cc = divmod(i, cols)
            x0, y0 = cc * tile_w + 4, rr * tile_h + 22
            with Image.open(REPO_ROOT / rec["image_path"]) as im:
                ox, oy, dw, dh = _paste_letterboxed(sheet, im, x0, y0, tile_w - 8, tile_h - 26)
                for sb in rec.get("sticker_boxes", []):
                    bx1, by1, bx2, by2 = sb["bbox_norm"]
                    draw.rectangle([ox + bx1 * dw, oy + by1 * dh, ox + bx2 * dw, oy + by2 * dh], outline=col_rgb.get(sb["color"], (0, 229, 255)), width=2)
                draw.text((x0 + 2, rr * tile_h + 4), f"{rec['source_id']} | stk={len(rec.get('sticker_boxes', []))}"[:34], fill=(0, 229, 255))
        sheet.save(CS_DIR / "sticker_polygons_qa.jpg", quality=88)

    wiki_items = [r for r in kept_real_records if r["source_id"] == "wikimedia_commons"]
    if wiki_items:
        rng.shuffle(wiki_items)
        render_contact_sheet(wiki_items, CS_DIR / "wikimedia_samples_qa.jpg", "Wikimedia Samples QA")

    print("\n=== DATASET STATISTICS ===")
    print(json.dumps(stats["summary"], indent=2))
    print("By source:", dict(sorted(by_source.items())))
    print("Rejections:", dict(sorted(reject_counts.items())))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
