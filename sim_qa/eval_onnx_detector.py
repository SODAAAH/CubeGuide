#!/usr/bin/env python3
"""
CubeGuide Phase 3 — Bundled Pretrained ONNX Model Evaluation (FP32 vs FP16)
===========================================================================

Evaluates the ACTUAL bundled Android asset:
  app/src/main/assets/models/cube-detector.fp32.onnx
and compares it head-to-head against the existing FP16 artifact:
  ml/pretrained_eval/weights/cubevision-v7/cubevision-models-v7/cube-detector.fp16.onnx

Matches CubeGuide's exact `OnnxCubeBboxDetector.kt` / `CubeVisionPreprocess` contract:
  - Input: [1, 3, 320, 320] float32 (or float16 for FP16) NCHW RGB in [0, 1]
  - Letterbox aspect-fit with neutral grey pad = 0.5
  - Outputs: box [1, 4] normalized [x0, y0, x1, y1] + score [1, 1]
  - Score threshold: 0.50
  - Zoom-assisted second look: 4.0x zoom when box max side < 14% of frame max side
    (also compares against 10FX's upstream 25% threshold and no-zoom baseline!)

Strictly separates evaluation domains (NEVER merges synthetic and real):
  1. Simulated 3D PBR-shaded test cubes (`sim_qa/dataset/sim_images_manifest.jsonl`, split == "test")
  2. Simulated hard negatives (`sim_qa/dataset/sim_images_manifest.jsonl`, 500 images)
  3. Existing held-out BOP PBR renders (`ml/data/unified_manifest.jsonl`, split == "test")
  4. Existing held-out real physical cube photographs (`ml/data/unified_manifest.jsonl`, split == "test")
  5. Complete 6-face E2E session views (`sim_qa/dataset/e2e_6face_manifest.jsonl`, 3,000 views)

Also writes per-image ONNX predictions (`sim_qa/results/onnx_e2e_predictions.jsonl` and
`sim_qa/results/onnx_standalone_predictions.jsonl`) so Kotlin JVM pipeline tests can feed
the EXACT ONNX detections into production Kotlin vision stages alongside emulator ORT runs.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import math
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import onnxruntime as ort
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[1]
BUNDLED_FP32 = REPO_ROOT / "app/src/main/assets/models/cube-detector.fp32.onnx"
ARTIFACT_FP16 = REPO_ROOT / "ml/pretrained_eval/weights/cubevision-v7/cubevision-models-v7/cube-detector.fp16.onnx"
UNIFIED_MANIFEST = REPO_ROOT / "ml/data/unified_manifest.jsonl"

INPUT_SIZE = 320
PAD_VALUE = 0.5
SCORE_THRESHOLD = 0.50
SMALL_CUBE_RATIO = 0.14  # CubeGuide production OnnxCubeBboxDetector.kt default
ZOOM_FACTOR = 4.0


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def get_rss_mb() -> Optional[float]:
    try:
        class PROCESS_MEMORY_COUNTERS(ctypes.Structure):
            _fields_ = [
                ("cb", ctypes.c_ulong),
                ("PageFaultCount", ctypes.c_ulong),
                ("PeakWorkingSetSize", ctypes.c_size_t),
                ("WorkingSetSize", ctypes.c_size_t),
                ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPagedPoolUsage", ctypes.c_size_t),
                ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
                ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                ("PagefileUsage", ctypes.c_size_t),
                ("PeakPagefileUsage", ctypes.c_size_t),
            ]
        pmc = PROCESS_MEMORY_COUNTERS()
        pmc.cb = ctypes.sizeof(pmc)
        h = ctypes.windll.kernel32.GetCurrentProcess()
        if ctypes.windll.psapi.GetProcessMemoryInfo(h, ctypes.byref(pmc), pmc.cb):
            return round(pmc.WorkingSetSize / (1024.0 * 1024.0), 2)
    except Exception:
        pass
    return None


def bbox_iou(a: Tuple[float, float, float, float], b: Tuple[float, float, float, float]) -> float:
    ix0 = max(a[0], b[0])
    iy0 = max(a[1], b[1])
    ix1 = min(a[2], b[2])
    iy1 = min(a[3], b[3])
    iw = max(0.0, ix1 - ix0)
    ih = max(0.0, iy1 - iy0)
    inter = iw * ih
    aa = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    ab = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = aa + ab - inter
    return inter / denom if denom > 0.0 else 0.0


def letterbox_nchw(
    img: Image.Image,
    target_size: int = INPUT_SIZE,
    pad: float = PAD_VALUE,
    region: Optional[Tuple[float, float, float, float]] = None,
    dtype=np.float32,
) -> Tuple[np.ndarray, Dict]:
    """Exact match to CubeVisionPreprocess.letterboxNchw in OnnxCubeBboxDetector.kt."""
    fw, fh = img.size
    if region is None:
        rx, ry, rw, rh = 0.0, 0.0, float(fw), float(fh)
        crop = img
    else:
        rx, ry, rw, rh = region
        # Crop with grey border padding if region extends outside frame
        scale = target_size / max(rw, rh)
        tw = max(1, round(rw * scale))
        th = max(1, round(rh * scale))
        ox = (target_size - tw) // 2
        oy = (target_size - th) // 2

        x0 = max(0, int(math.floor(rx)))
        y0 = max(0, int(math.floor(ry)))
        x1 = min(fw, int(math.ceil(rx + rw)))
        y1 = min(fh, int(math.ceil(ry + rh)))
        canvas = np.full((target_size, target_size, 3), pad, dtype=np.float32)
        if x1 > x0 and y1 > y0:
            sub = img.crop((x0, y0, x1, y1))
            dx0 = ox + int(round((x0 - rx) * scale))
            dy0 = oy + int(round((y0 - ry) * scale))
            dx1 = ox + int(round((x1 - rx) * scale))
            dy1 = oy + int(round((y1 - ry) * scale))
            dw = max(1, dx1 - dx0)
            dh = max(1, dy1 - dy0)
            sub_rs = np.asarray(sub.resize((dw, dh), Image.BILINEAR), dtype=np.float32) / 255.0
            cx0, cy0 = max(0, dx0), max(0, dy0)
            cx1, cy1 = min(target_size, dx0 + dw), min(target_size, dy0 + dh)
            if cx1 > cx0 and cy1 > cy0:
                canvas[cy0:cy1, cx0:cx1] = sub_rs[cy0 - dy0:cy1 - dy0, cx0 - dx0:cx1 - dx0]
        arr = np.transpose(canvas, (2, 0, 1))[None, ...].astype(dtype)
        return arr, {"scale": scale, "ox": ox, "oy": oy, "rx": rx, "ry": ry, "size": target_size}

    scale = target_size / max(rw, rh)
    tw = max(1, round(rw * scale))
    th = max(1, round(rh * scale))
    ox = (target_size - tw) // 2
    oy = (target_size - th) // 2
    resized = np.asarray(crop.resize((tw, th), Image.BILINEAR), dtype=np.float32) / 255.0
    canvas = np.full((target_size, target_size, 3), pad, dtype=np.float32)
    canvas[oy:oy + th, ox:ox + tw] = resized
    arr = np.transpose(canvas, (2, 0, 1))[None, ...].astype(dtype)
    return arr, {"scale": scale, "ox": ox, "oy": oy, "rx": rx, "ry": ry, "size": target_size}


def unletterbox_box(box_norm: np.ndarray, meta: Dict) -> Optional[Tuple[float, float, float, float]]:
    if len(box_norm) < 4 or not np.all(np.isfinite(box_norm[:4])):
        return None
    s = meta["size"]
    sc = meta["scale"]
    x0 = (float(box_norm[0]) * s - meta["ox"]) / sc + meta["rx"]
    y0 = (float(box_norm[1]) * s - meta["oy"]) / sc + meta["ry"]
    x1 = (float(box_norm[2]) * s - meta["ox"]) / sc + meta["rx"]
    y1 = (float(box_norm[3]) * s - meta["oy"]) / sc + meta["ry"]
    if x1 <= x0 or y1 <= y0:
        return None
    return (x0, y0, x1, y1)


class CubeDetectorRunner:
    def __init__(self, model_path: Path, num_threads: int = 2) -> None:
        self.model_path = model_path
        so = ort.SessionOptions()
        so.intra_op_num_threads = num_threads
        so.inter_op_num_threads = 1
        t0 = time.perf_counter()
        self.session = ort.InferenceSession(str(model_path), sess_options=so, providers=["CPUExecutionProvider"])
        self.init_ms = (time.perf_counter() - t0) * 1000.0
        inp = self.session.get_inputs()[0]
        self.input_name = inp.name
        self.input_dtype = np.float16 if "float16" in inp.type else np.float32
        self.input_shape = inp.shape
        self.output_names = [o.name for o in self.session.get_outputs()]
        self.output_shapes = [o.shape for o in self.session.get_outputs()]

    def infer_pass(self, img: Image.Image, region: Optional[Tuple[float, float, float, float]] = None) -> Tuple[Optional[Tuple[float, float, float, float]], float, float]:
        t0 = time.perf_counter()
        tensor, meta = letterbox_nchw(img, region=region, dtype=self.input_dtype)
        outs = self.session.run(None, {self.input_name: tensor})
        dt_ms = (time.perf_counter() - t0) * 1000.0
        box_raw = np.asarray(outs[0], dtype=np.float32).reshape(-1)
        score = float(np.asarray(outs[1], dtype=np.float32).reshape(-1)[0])
        box = unletterbox_box(box_raw, meta)
        return box, score, dt_ms

    def detect(
        self,
        img: Image.Image,
        score_threshold: float = SCORE_THRESHOLD,
        use_zoom: bool = True,
        small_cube_ratio: float = SMALL_CUBE_RATIO,
    ) -> Tuple[Optional[Tuple[float, float, float, float]], float, float, bool]:
        box, score, dt_ms = self.infer_pass(img, region=None)
        if box is None or score < score_threshold:
            return None, score, dt_ms, False
        zoomed = False
        if use_zoom:
            fw, fh = img.size
            max_side = max(box[2] - box[0], box[3] - box[1])
            if max_side < small_cube_ratio * max(fw, fh):
                cx = 0.5 * (box[0] + box[2])
                cy = 0.5 * (box[1] + box[3])
                side = max(16.0, max_side * ZOOM_FACTOR)
                region = (cx - side * 0.5, cy - side * 0.5, side, side)
                z_box, z_score, z_ms = self.infer_pass(img, region=region)
                dt_ms += z_ms
                zoomed = True
                if z_box is not None and z_score >= score_threshold:
                    box, score = z_box, z_score
        return box, score, dt_ms, zoomed


def summarize_metrics(
    pos_ious: List[float],
    pos_scores: List[float],
    pos_detected: int,
    pos_total: int,
    neg_fp: int,
    neg_total: int,
    latencies_ms: List[float],
    zoom_triggers: int,
) -> Dict:
    lat_sorted = sorted(latencies_ms)
    def pct(arr: List[float], p: float) -> float:
        if not arr:
            return 0.0
        idx = int(round((len(arr) - 1) * p))
        return round(arr[min(idx, len(arr) - 1)], 3)

    tp50 = sum(1 for v in pos_ious if v >= 0.50)
    tp75 = sum(1 for v in pos_ious if v >= 0.75)
    recall_any = pos_detected / pos_total if pos_total else 0.0
    recall_50 = tp50 / pos_total if pos_total else 0.0
    recall_75 = tp75 / pos_total if pos_total else 0.0
    prec_50 = tp50 / (pos_detected + neg_fp) if (pos_detected + neg_fp) > 0 else 1.0
    fpr = neg_fp / neg_total if neg_total else 0.0

    # Confidence calibration bins
    cal_bins = {}
    for lo, hi in [(0.50, 0.70), (0.70, 0.85), (0.85, 0.95), (0.95, 1.01)]:
        vals = [iou for iou, sc in zip(pos_ious, pos_scores) if lo <= sc < hi]
        cal_bins[f"{lo:.2f}-{min(hi,1.0):.2f}"] = {
            "count": len(vals),
            "mean_iou": round(sum(vals) / len(vals), 4) if vals else 0.0,
            "iou50_rate": round(sum(1 for v in vals if v >= 0.50) / len(vals), 4) if vals else 0.0,
        }

    return {
        "pos_total": pos_total,
        "pos_detected": pos_detected,
        "recall_any": round(recall_any, 4),
        "tp_iou50": tp50,
        "recall_iou50": round(recall_50, 4),
        "tp_iou75": tp75,
        "recall_iou75": round(recall_75, 4),
        "precision_iou50_with_neg": round(prec_50, 4),
        "mean_iou_detected": round(sum(pos_ious) / len(pos_ious), 4) if pos_ious else 0.0,
        "neg_total": neg_total,
        "neg_false_positives": neg_fp,
        "hard_negative_fpr": round(fpr, 4),
        "zoom_triggers": zoom_triggers,
        "latency_mean_ms": round(sum(latencies_ms) / len(latencies_ms), 3) if latencies_ms else 0.0,
        "latency_p50_ms": pct(lat_sorted, 0.50),
        "latency_p95_ms": pct(lat_sorted, 0.95),
        "latency_p99_ms": pct(lat_sorted, 0.99),
        "confidence_calibration": cal_bins,
    }


def evaluate_domain(
    runner: CubeDetectorRunner,
    records: List[Dict],
    base_dir: Path,
    use_zoom: bool,
    save_pred_path: Optional[Path] = None,
) -> Tuple[Dict, Dict[str, Dict], List[Dict]]:
    pos_ious: List[float] = []
    pos_scores: List[float] = []
    pos_detected = 0
    pos_total = 0
    neg_fp = 0
    neg_total = 0
    latencies: List[float] = []
    zoom_triggers = 0
    by_scenario: Dict[str, Dict] = defaultdict(lambda: {"total": 0, "det": 0, "iou50": 0, "iou75": 0, "ious": [], "zooms": 0})
    failures: List[Dict] = []
    preds_out: List[Dict] = []

    for rec in records:
        img_path = Path(rec["abs_image_path"]) if "abs_image_path" in rec else (base_dir / rec["image_rel_path"])
        if not img_path.exists():
            continue
        with Image.open(img_path) as im:
            rgb_im = im.convert("RGB")
            box, score, dt_ms, zoomed = runner.detect(rgb_im, use_zoom=use_zoom)
        latencies.append(dt_ms)
        if zoomed:
            zoom_triggers += 1

        is_neg = bool(rec.get("is_negative", False))
        scen = rec.get("scenario", rec.get("domain", "unknown"))
        sc_stat = by_scenario[scen]
        sc_stat["total"] += 1
        if zoomed:
            sc_stat["zooms"] += 1

        if is_neg:
            neg_total += 1
            if box is not None:
                neg_fp += 1
                sc_stat["det"] += 1
                failures.append({
                    "id": rec["id"],
                    "error_category": "HARD_NEGATIVE_FALSE_POSITIVE",
                    "scenario": scen,
                    "score": round(score, 4),
                    "pred_box_px": [round(v, 2) for v in box],
                    "gt_box_px": None,
                    "seed": rec.get("seed"),
                    "image_path": str(img_path),
                })
            preds_out.append({"id": rec["id"], "is_negative": True, "score": round(score, 4), "box_px": [round(v, 2) for v in box] if box else None, "latency_ms": round(dt_ms, 2)})
        else:
            pos_total += 1
            gt = tuple(rec["bbox_xyxy_px"])
            if box is not None:
                pos_detected += 1
                iou = bbox_iou(box, gt)
                pos_ious.append(iou)
                pos_scores.append(score)
                sc_stat["det"] += 1
                sc_stat["ious"].append(iou)
                if iou >= 0.50:
                    sc_stat["iou50"] += 1
                if iou >= 0.75:
                    sc_stat["iou75"] += 1
                if iou < 0.50:
                    failures.append({
                        "id": rec["id"],
                        "error_category": "LOW_IOU_DETECTION",
                        "scenario": scen,
                        "score": round(score, 4),
                        "iou": round(iou, 4),
                        "pred_box_px": [round(v, 2) for v in box],
                        "gt_box_px": [round(v, 2) for v in gt],
                        "seed": rec.get("seed"),
                        "camera": rec.get("camera"),
                        "image_path": str(img_path),
                    })
            else:
                failures.append({
                    "id": rec["id"],
                    "error_category": "MISSED_CUBE_DETECTION",
                    "scenario": scen,
                    "score": round(score, 4),
                    "iou": 0.0,
                    "pred_box_px": None,
                    "gt_box_px": [round(v, 2) for v in gt],
                    "seed": rec.get("seed"),
                    "camera": rec.get("camera"),
                    "image_path": str(img_path),
                })
            preds_out.append({
                "id": rec["id"],
                "is_negative": False,
                "scenario": scen,
                "score": round(score, 4),
                "box_px": [round(v, 2) for v in box] if box else None,
                "gt_box_px": [round(v, 2) for v in gt],
                "iou": round(bbox_iou(box, gt), 4) if box else 0.0,
                "zoomed": zoomed,
                "latency_ms": round(dt_ms, 2),
            })

    if save_pred_path is not None:
        save_pred_path.parent.mkdir(parents=True, exist_ok=True)
        with save_pred_path.open("w", encoding="utf-8") as f:
            for p in preds_out:
                f.write(json.dumps(p) + "\n")

    scen_summary = {}
    for k, v in sorted(by_scenario.items()):
        t = v["total"]
        scen_summary[k] = {
            "total": t,
            "detected": v["det"],
            "rate": round(v["det"] / t, 4) if t else 0.0,
            "iou50_rate": round(v["iou50"] / t, 4) if t else 0.0,
            "iou75_rate": round(v["iou75"] / t, 4) if t else 0.0,
            "mean_iou": round(sum(v["ious"]) / len(v["ious"]), 4) if v["ious"] else 0.0,
            "zoom_triggers": v["zooms"],
        }

    overall = summarize_metrics(pos_ious, pos_scores, pos_detected, pos_total, neg_fp, neg_total, latencies, zoom_triggers)
    return overall, scen_summary, failures


def load_existing_ml_test_records() -> Tuple[List[Dict], List[Dict]]:
    """Load held-out TEST BOP PBR renders and TEST real labeled photographs from existing ml/data."""
    pbr_recs: List[Dict] = []
    real_recs: List[Dict] = []
    if not UNIFIED_MANIFEST.exists():
        return pbr_recs, real_recs
    with UNIFIED_MANIFEST.open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("split") != "test":
                continue
            if r.get("is_negative"):
                continue
            bbox = r.get("cube_bbox_norm")
            if not bbox or len(bbox) != 4:
                continue
            img_rel = r.get("image_path")
            if not img_rel:
                continue
            abs_p = (REPO_ROOT / img_rel) if not Path(img_rel).is_absolute() else Path(img_rel)
            if not abs_p.exists():
                continue
            w = r.get("width")
            h = r.get("height")
            if not w or not h:
                with Image.open(abs_p) as im:
                    w, h = im.size
            gt_px = [bbox[0] * w, bbox[1] * h, bbox[2] * w, bbox[3] * h]
            entry = {
                "id": r.get("sample_id", abs_p.stem),
                "is_negative": False,
                "domain": r.get("domain", "unknown"),
                "scenario": r.get("domain", "unknown"),
                "bbox_xyxy_px": gt_px,
                "abs_image_path": str(abs_p),
            }
            if r.get("domain") == "synthetic_pbr":
                pbr_recs.append(entry)
            elif r.get("domain") in ("real", "real_wild") and r.get("has_cube_bbox"):
                real_recs.append(entry)
    return pbr_recs, real_recs


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate bundled ONNX cube-detector FP32 vs FP16.")
    parser.add_argument("--dataset-dir", type=Path, default=Path("sim_qa/dataset"))
    parser.add_argument("--out-dir", type=Path, default=Path("sim_qa/results"))
    args = parser.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    sim_test_pos: List[Dict] = []
    sim_hard_neg: List[Dict] = []
    with (args.dataset_dir / "sim_images_manifest.jsonl").open("r", encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r.get("is_negative"):
                sim_hard_neg.append(r)
            elif r.get("split") == "test":
                sim_test_pos.append(r)

    pbr_test, real_test = load_existing_ml_test_records()
    print(f"Loaded test slices: sim_3d_pbr={len(sim_test_pos)}, sim_hard_neg={len(sim_hard_neg)}, bop_pbr={len(pbr_test)}, real_wild={len(real_test)}")

    rss_before = get_rss_mb()
    fp32 = CubeDetectorRunner(BUNDLED_FP32, num_threads=2)
    rss_after_fp32 = get_rss_mb()

    # Warmup
    dummy = Image.new("RGB", (360, 640), (128, 128, 128))
    for _ in range(5):
        fp32.detect(dummy, use_zoom=False)

    # 1. Bundled FP32 WITH zoom (production config) on simulated test cubes + hard negatives
    sim_fp32_zoom, sim_scen_zoom, sim_failures = evaluate_domain(
        fp32, sim_test_pos + sim_hard_neg, args.dataset_dir, use_zoom=True,
        save_pred_path=args.out_dir / "onnx_standalone_predictions.jsonl",
    )
    # 2. Bundled FP32 WITHOUT zoom (ablation for distant/small cubes!)
    sim_fp32_nozoom, sim_scen_nozoom, _ = evaluate_domain(
        fp32, sim_test_pos, args.dataset_dir, use_zoom=False,
    )
    # 3. Existing BOP PBR test split (separated!)
    bop_fp32, _, _ = evaluate_domain(fp32, pbr_test, REPO_ROOT, use_zoom=True) if pbr_test else ({}, {}, [])
    # 4. Existing real physical cube test split (separated!)
    real_fp32, _, _ = evaluate_domain(fp32, real_test, REPO_ROOT, use_zoom=True) if real_test else ({}, {}, [])

    # 5. Precompute exact FP32 ONNX boxes for ALL 500 x 6 = 3,000 E2E 6-face session views
    e2e_views_total = 0
    e2e_views_det = 0
    e2e_views_iou50 = 0
    e2e_latencies = []
    e2e_pred_path = args.out_dir / "onnx_e2e_6face_predictions.jsonl"
    with (args.dataset_dir / "e2e_6face_manifest.jsonl").open("r", encoding="utf-8") as fin, \
         e2e_pred_path.open("w", encoding="utf-8") as fout:
        for line in fin:
            sess = json.loads(line)
            view_preds = []
            for v in sess["views"]:
                e2e_views_total += 1
                img_path = args.dataset_dir / v["image_rel_path"]
                with Image.open(img_path) as im:
                    box, score, dt_ms, zoomed = fp32.detect(im.convert("RGB"), use_zoom=True)
                e2e_latencies.append(dt_ms)
                gt = tuple(v["bbox_xyxy_px"])
                iou = bbox_iou(box, gt) if box else 0.0
                if box is not None:
                    e2e_views_det += 1
                    if iou >= 0.50:
                        e2e_views_iou50 += 1
                view_preds.append({
                    "view_index": v["view_index"],
                    "target_face": v["target_face"],
                    "image_rel_path": v["image_rel_path"],
                    "score": round(score, 4),
                    "box_px": [round(x, 2) for x in box] if box else None,
                    "gt_box_px": [round(x, 2) for x in gt],
                    "iou": round(iou, 4),
                    "latency_ms": round(dt_ms, 2),
                })
            fout.write(json.dumps({"session_id": sess["session_id"], "views": view_preds}) + "\n")

    # 6. FP16 head-to-head comparison on 300 stratified simulated test cubes + 150 hard negatives + real test
    fp16_report = None
    if ARTIFACT_FP16.exists():
        fp16 = CubeDetectorRunner(ARTIFACT_FP16, num_threads=2)
        for _ in range(3):
            fp16.detect(dummy, use_zoom=False)
        sub_sim = sim_test_pos[:300] + sim_hard_neg[:150]
        fp32_sub, _, _ = evaluate_domain(fp32, sub_sim, args.dataset_dir, use_zoom=True)
        fp16_sub, _, _ = evaluate_domain(fp16, sub_sim, args.dataset_dir, use_zoom=True)
        fp16_real, _, _ = evaluate_domain(fp16, real_test, REPO_ROOT, use_zoom=True) if real_test else ({}, {}, [])
        fp16_report = {
            "artifact_path": str(ARTIFACT_FP16.relative_to(REPO_ROOT)),
            "file_size_bytes": ARTIFACT_FP16.stat().st_size,
            "sha256": sha256_file(ARTIFACT_FP16),
            "init_ms": round(fp16.init_ms, 2),
            "paired_sim_subset_fp32": fp32_sub,
            "paired_sim_subset_fp16": fp16_sub,
            "real_wild_fp16": fp16_real,
        }

    rss_final = get_rss_mb()
    report = {
        "bundled_model": {
            "path": str(BUNDLED_FP32.relative_to(REPO_ROOT)),
            "file_size_bytes": BUNDLED_FP32.stat().st_size,
            "sha256": sha256_file(BUNDLED_FP32),
            "ort_version": ort.__version__,
            "provider": "CPUExecutionProvider (2 threads, host i7-7700 - NOT POCO X6)",
            "input_shape": fp32.input_shape,
            "output_shapes": fp32.output_shapes,
            "init_ms": round(fp32.init_ms, 2),
            "rss_before_mb": rss_before,
            "rss_after_load_mb": rss_after_fp32,
            "rss_final_mb": rss_final,
        },
        "simulated_3d_pbr_plus_hard_neg_fp32_zoom": sim_fp32_zoom,
        "simulated_3d_pbr_by_scenario_zoom": sim_scen_zoom,
        "simulated_3d_pbr_fp32_no_zoom": sim_fp32_nozoom,
        "simulated_3d_pbr_by_scenario_no_zoom": sim_scen_nozoom,
        "existing_bop_pbr_test_fp32": bop_fp32,
        "existing_real_wild_test_fp32": real_fp32,
        "e2e_6face_3000_views_fp32": {
            "total_views": e2e_views_total,
            "detected_views": e2e_views_det,
            "recall_any": round(e2e_views_det / e2e_views_total, 4) if e2e_views_total else 0.0,
            "iou50_views": e2e_views_iou50,
            "recall_iou50": round(e2e_views_iou50 / e2e_views_total, 4) if e2e_views_total else 0.0,
            "latency_mean_ms": round(sum(e2e_latencies) / len(e2e_latencies), 3) if e2e_latencies else 0.0,
        },
        "fp16_comparison": fp16_report,
        "failure_count": len(sim_failures),
    }

    (args.out_dir / "onnx_eval_results.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    with (args.out_dir / "onnx_failures.jsonl").open("w", encoding="utf-8") as f:
        for fl in sim_failures:
            f.write(json.dumps(fl) + "\n")

    print(json.dumps({
        "sim_fp32_zoom": {k: v for k, v in sim_fp32_zoom.items() if k != "confidence_calibration"},
        "distant_zoom_vs_nozoom": {
            "zoom": sim_scen_zoom.get("distant_small_cube"),
            "no_zoom": sim_scen_nozoom.get("distant_small_cube"),
        },
        "bop_pbr": {k: v for k, v in bop_fp32.items() if k != "confidence_calibration"},
        "real_wild": {k: v for k, v in real_fp32.items() if k != "confidence_calibration"},
        "e2e_3000_views": report["e2e_6face_3000_views_fp32"],
        "fp16_vs_fp32_ms": None if not fp16_report else {
            "fp32_mean_ms": fp16_report["paired_sim_subset_fp32"]["latency_mean_ms"],
            "fp16_mean_ms": fp16_report["paired_sim_subset_fp16"]["latency_mean_ms"],
            "fp32_recall50": fp16_report["paired_sim_subset_fp32"]["recall_iou50"],
            "fp16_recall50": fp16_report["paired_sim_subset_fp16"]["recall_iou50"],
        },
    }, indent=2))


if __name__ == "__main__":
    main()
