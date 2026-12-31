#!/usr/bin/env python3
"""
CubeGuide Phase 9 — Automated Failure Gallery & Debug Overlay Generator
========================================================================

Collects failures from:
  - sim_qa/results/onnx_failures.jsonl
  - sim_qa/results/kotlin_vision_failures.jsonl
  - sim_qa/results/e2e_500_failures.jsonl

For each representative failure across every error category:
  - Copies original input image (or references it)
  - Renders an annotated debug overlay PNG showing GT bbox (green), predicted ONNX bbox (cyan),
    error category, confidence, IoU/corner error, scenario, and reproduction seed
  - Builds tiled failure contact sheets (`sim_qa/failure_gallery/sheet_<category>.png`)
  - Emits `sim_qa/failure_gallery/failure_index.json` for `FAILURE_ANALYSIS.md`.
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List

from PIL import Image, ImageDraw

REPO_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = REPO_ROOT / "sim_qa/results"
GALLERY_DIR = REPO_ROOT / "sim_qa/failure_gallery"


def load_jsonl(path: Path) -> List[Dict]:
    if not path.exists():
        return []
    out = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def annotate_failure_tile(item: Dict, tile_w: int = 240, tile_h: int = 360) -> Image.Image:
    img_path = Path(item.get("image_path", ""))
    if img_path.exists():
        with Image.open(img_path) as im:
            src = im.convert("RGB")
            orig_w, orig_h = src.size
            draw_src = ImageDraw.Draw(src)
            gt = item.get("gt_box_px")
            pred = item.get("pred_box_px")
            if gt and len(gt) == 4:
                draw_src.rectangle(gt, outline=(40, 235, 90), width=3)
            if pred and len(pred) == 4:
                draw_src.rectangle(pred, outline=(0, 220, 255), width=3)
            thumb = src.resize((tile_w, tile_h - 68), Image.BILINEAR)
    else:
        thumb = Image.new("RGB", (tile_w, tile_h - 68), (30, 32, 38))

    tile = Image.new("RGB", (tile_w, tile_h), (18, 22, 28))
    tile.paste(thumb, (0, 0))
    d = ImageDraw.Draw(tile)
    fid = item.get("id", item.get("session_id", "?"))
    cat = item.get("error_category", "UNKNOWN")
    scen = item.get("scenario", item.get("finish", "-"))
    score = item.get("score", item.get("onnx_score", "-"))
    iou = item.get("iou", item.get("corner_err_px", "-"))
    seed = item.get("seed", "-")
    lines = [
        f"{fid} | seed={seed}",
        f"{cat[:32]}",
        f"scen={scen} sc={score} m={iou}",
    ]
    y = tile_h - 62
    for ln in lines:
        d.text((6, y), ln, fill=(235, 240, 246))
        y += 19
    return tile


def build_contact_sheet(tiles: List[Image.Image], cols: int = 4) -> Image.Image:
    if not tiles:
        return Image.new("RGB", (320, 120), (20, 24, 30))
    tw, th = tiles[0].size
    rows = (len(tiles) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * tw, rows * th), (12, 16, 22))
    for i, t in enumerate(tiles):
        r, c = divmod(i, cols)
        sheet.paste(t, (c * tw, r * th))
    return sheet


def main() -> None:
    GALLERY_DIR.mkdir(parents=True, exist_ok=True)
    overlays_dir = GALLERY_DIR / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "onnx": load_jsonl(RESULTS_DIR / "onnx_failures.jsonl"),
        "vision": load_jsonl(RESULTS_DIR / "kotlin_vision_failures.jsonl"),
        "e2e": load_jsonl(RESULTS_DIR / "e2e_500_failures.jsonl"),
    }

    by_stage_cat: Dict[str, List[Dict]] = defaultdict(list)
    summary_counts: Dict[str, Dict[str, int]] = {}

    for stage, items in sources.items():
        summary_counts[stage] = dict(Counter(it.get("error_category", "UNKNOWN") for it in items))
        for it in items:
            by_stage_cat[f"{stage}__{it.get('error_category', 'UNKNOWN')}"].append(it)

    sheets_written = []
    index_entries = []

    for key, items in sorted(by_stage_cat.items()):
        sample = items[:12]
        tiles = []
        for idx, it in enumerate(sample):
            tile = annotate_failure_tile(it)
            tiles.append(tile)
            if idx < 4:
                ov_path = overlays_dir / f"{key}_{idx:02d}_{it.get('id', it.get('session_id', 'x'))}.png"
                tile.save(ov_path)
                index_entries.append({
                    "stage_category": key,
                    "id": it.get("id", it.get("session_id")),
                    "seed": it.get("seed"),
                    "scenario": it.get("scenario", it.get("finish")),
                    "error_category": it.get("error_category"),
                    "overlay_rel_path": str(ov_path.relative_to(REPO_ROOT)),
                    "details": {k: v for k, v in it.items() if k not in ("image_path",)},
                })
        sheet_path = GALLERY_DIR / f"sheet_{key}.png"
        build_contact_sheet(tiles, cols=4).save(sheet_path)
        sheets_written.append(str(sheet_path.relative_to(REPO_ROOT)))

    out = {
        "counts_by_stage_and_category": summary_counts,
        "contact_sheets": sheets_written,
        "sample_overlays": index_entries,
    }
    (GALLERY_DIR / "failure_index.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps({"counts": summary_counts, "sheets": len(sheets_written), "overlays": len(index_entries)}, indent=2))


if __name__ == "__main__":
    main()
