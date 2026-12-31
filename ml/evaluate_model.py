#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Held-Out Test Evaluation Engine (5-Slice Honest Separation)
================================================================================

Evaluates FP32 and INT8 `.tflite` models against the UNCHANGED Android contract
(`MODEL_IO_CONTRACT.md`: deployed `face_keypoint_slots` `[1, 4, 11]` output only).

Strictly separates 5 evaluation slices so NO unlabeled image contaminates metrics
and NO synthetic score is ever blended with real-world figures:
  1. `real_positive_labeled`          — real images with valid bbox/face labels
  2. `real_unlabeled_excluded`        — unlabeled/uncertain real photos (EXCLUDED from metrics)
  3. `synthetic_pbr_positive`         — BOP synthetic PBR renders (4-corner + occlusion)
  4. `synthetic_procedural_positive`  — procedural 3D cube positives (4-corner)
  5. `verified_hard_negatives`        — ONLY records with `is_negative == True`

Note on auxiliary heads:
  `cube_bbox` and `sticker_logits` are auxiliary training-only heads stripped at export.
  They are NOT evaluated on the deployed Android graph, and no mAP is fabricated.

Outputs:
  - `evaluation_report.json`
  - `evaluation_report.md`
"""

import argparse
import datetime as dt
import json
import pathlib
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ml"))
from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    SampleRecord,
    compute_corner_nme,
    order_face_corners_cw_tl_norm,
    load_manifest_jsonl,
    load_resized_rgb,
)


def bbox_iou(a: List[float], b: List[float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    return inter / max(area_a + area_b - inter, 1e-6)


def corners_to_bbox(corners: List[Tuple[float, float]]) -> List[float]:
    xs = [p[0] for p in corners]
    ys = [p[1] for p in corners]
    return [min(xs), min(ys), max(xs), max(ys)]


def partition_eval_slices(records: List[SampleRecord]) -> Dict[str, List[SampleRecord]]:
    """Splits test records into 5 disjoint, honest evaluation slices."""
    slices: Dict[str, List[SampleRecord]] = {
        "real_positive_labeled": [],
        "real_unlabeled_excluded": [],
        "synthetic_pbr_positive": [],
        "synthetic_procedural_positive": [],
        "verified_hard_negatives": [],
    }
    for rec in records:
        if rec.is_negative:
            slices["verified_hard_negatives"].append(rec)
        elif rec.domain == "real":
            if rec.has_cube_bbox or (rec.has_face_corners and rec.faces):
                slices["real_positive_labeled"].append(rec)
            else:
                slices["real_unlabeled_excluded"].append(rec)
        elif rec.domain == "synthetic_pbr":
            slices["synthetic_pbr_positive"].append(rec)
        elif rec.domain == "synthetic_procedural":
            slices["synthetic_procedural_positive"].append(rec)
    return slices


def evaluate_predictions_on_records(
    records: List[SampleRecord],
    preds_by_path: Dict[str, np.ndarray],
    conf_thresh: float = 0.55,
    occ_thresh: float = 0.45,
    lm_thresh: float = 0.35,
    latencies_ms: Optional[List[float]] = None,
    informational_only: bool = False,
) -> Dict:
    """Pure-NumPy metric computation for deployed `face_keypoint_slots` outputs."""
    if not records:
        return {
            "num_images": 0,
            "excluded_from_metrics": informational_only,
            "hard_neg_count": 0,
            "hard_neg_fp_rate": None,
        }

    if informational_only:
        det_hits = 0
        for rec in records:
            preds = preds_by_path[rec.image_path]
            kept = any(
                float(s[0]) >= conf_thresh and float(s[1]) <= occ_thresh and float(s[2]) >= lm_thresh
                for s in preds
            )
            if kept:
                det_hits += 1
        return {
            "num_images": len(records),
            "excluded_from_metrics": True,
            "diagnostic_detection_rate": round(det_hits / len(records), 4),
            "hard_neg_count": 0,
            "hard_neg_fp_rate": None,
            "note": "Unlabeled/uncertain real images are excluded from precision, recall, and hard-negative FP metrics.",
        }

    face_tp = face_fp = face_fn = 0
    bbox_tp = bbox_fp = bbox_fn = 0
    neg_total = neg_fp = 0
    gt_face_total = iou50_hits = 0
    nmes: List[float] = []
    nmes_unocc: List[float] = []
    nmes_occ: List[float] = []
    nmes_heavy_occ: List[float] = []
    nmes_multi: List[float] = []

    for rec in records:
        preds = preds_by_path[rec.image_path]
        kept_faces = []
        for slot in preds:
            f_conf, occ, lm_conf = float(slot[0]), float(slot[1]), float(slot[2])
            if np.isfinite(slot).all() and f_conf >= conf_thresh and occ <= occ_thresh and lm_conf >= lm_thresh:
                pts = [(float(slot[3 + 2 * k]), float(slot[4 + 2 * k])) for k in range(4)]
                kept_faces.append((f_conf, pts))

        if rec.is_negative:
            neg_total += 1
            if kept_faces:
                neg_fp += 1
            continue

        if rec.has_face_corners and rec.faces:
            gt_face_total += len(rec.faces)
            matched_gt = set()
            for _, p_pts in sorted(kept_faces, key=lambda x: -x[0]):
                p_box = corners_to_bbox(p_pts)
                best_iou = 0.0
                best_j = -1
                for j, gt_f in enumerate(rec.faces):
                    if j in matched_gt:
                        continue
                    ov = bbox_iou(p_box, corners_to_bbox(gt_f.corners_norm))
                    if ov > best_iou:
                        best_iou = ov
                        best_j = j
                if best_j >= 0 and best_iou >= 0.50:
                    matched_gt.add(best_j)
                    face_tp += 1
                    iou50_hits += 1
                    gt_f = rec.faces[best_j]
                    err = compute_corner_nme(p_pts, order_face_corners_cw_tl_norm(gt_f.corners_norm))
                    nmes.append(err)
                    if gt_f.occlusion_score == 0.0:
                        nmes_unocc.append(err)
                    if gt_f.occlusion_score > 0.15:
                        nmes_occ.append(err)
                    if gt_f.occlusion_score > 0.45:
                        nmes_heavy_occ.append(err)
                    if len(rec.faces) >= 2:
                        nmes_multi.append(err)
                else:
                    face_fp += 1
            face_fn += len(rec.faces) - len(matched_gt)
        elif rec.has_cube_bbox and rec.cube_bbox_norm is not None:
            # Face-union proxy against whole-cube bbox (NOT mAP and NOT whole-cube head!)
            if kept_faces:
                union = [
                    min(min(p[0] for p in kf[1]) for kf in kept_faces),
                    min(min(p[1] for p in kf[1]) for kf in kept_faces),
                    max(max(p[0] for p in kf[1]) for kf in kept_faces),
                    max(max(p[1] for p in kf[1]) for kf in kept_faces),
                ]
                if bbox_iou(union, rec.cube_bbox_norm) >= 0.35:
                    bbox_tp += 1
                else:
                    bbox_fp += 1
            else:
                bbox_fn += 1

    has_face_gt = gt_face_total > 0
    has_bbox_gt = (bbox_tp + bbox_fp + bbox_fn) > 0
    face_recall = round(iou50_hits / gt_face_total, 4) if has_face_gt else None

    return {
        "num_images": len(records),
        "excluded_from_metrics": False,
        "face_tp": face_tp,
        "face_fp": face_fp,
        "face_fn": face_fn,
        "face_presence_precision": round(face_tp / max(face_tp + face_fp, 1), 4) if has_face_gt else None,
        "face_presence_recall": round(face_tp / max(face_tp + face_fn, 1), 4) if has_face_gt else None,
        "face_iou50_recall": face_recall,
        "missed_face_rate": round(1.0 - face_recall, 4) if face_recall is not None else None,
        "bbox_proxy_tp": bbox_tp,
        "bbox_proxy_fp": bbox_fp,
        "bbox_proxy_fn": bbox_fn,
        "bbox_proxy_precision": round(bbox_tp / max(bbox_tp + bbox_fp, 1), 4) if has_bbox_gt else None,
        "bbox_proxy_recall": round(bbox_tp / max(bbox_tp + bbox_fn, 1), 4) if has_bbox_gt else None,
        "hard_neg_count": neg_total,
        "hard_neg_fp_rate": round(neg_fp / max(neg_total, 1), 4) if neg_total else None,
        "corner_nme_mean": round(float(np.mean(nmes)), 4) if nmes else None,
        "corner_nme_median": round(float(np.median(nmes)), 4) if nmes else None,
        "corner_acc_lt_0_05": round(float(np.mean([e < 0.05 for e in nmes])), 4) if nmes else None,
        "corner_acc_lt_0_10": round(float(np.mean([e < 0.10 for e in nmes])), 4) if nmes else None,
        "corner_nme_unoccluded": round(float(np.mean(nmes_unocc)), 4) if nmes_unocc else None,
        "corner_nme_occluded": round(float(np.mean(nmes_occ)), 4) if nmes_occ else None,
        "corner_nme_heavy_occluded": round(float(np.mean(nmes_heavy_occ)), 4) if nmes_heavy_occ else None,
        "corner_nme_multiface": round(float(np.mean(nmes_multi)), 4) if nmes_multi else None,
        "host_latency_mean_ms": round(float(np.mean(latencies_ms)), 2) if latencies_ms else None,
        "host_latency_p95_ms": round(float(np.percentile(latencies_ms, 95)), 2) if latencies_ms else None,
    }


def compute_quantization_degradation(fp32_metrics: Dict, int8_metrics: Dict) -> Dict:
    """Computes INT8 - FP32 deltas for applicable deployed-model metrics."""
    out: Dict[str, Optional[float]] = {}
    for k in [
        "face_presence_precision",
        "face_presence_recall",
        "face_iou50_recall",
        "missed_face_rate",
        "bbox_proxy_precision",
        "bbox_proxy_recall",
        "hard_neg_fp_rate",
        "corner_nme_mean",
        "corner_acc_lt_0_05",
        "corner_nme_occluded",
    ]:
        a, b = fp32_metrics.get(k), int8_metrics.get(k)
        out[f"{k}_delta"] = round(float(b) - float(a), 6) if (a is not None and b is not None) else None
    return out


def run_tflite_predictions(
    tflite_path: pathlib.Path,
    records: List[SampleRecord],
    dataset_root: pathlib.Path,
) -> Tuple[Dict[str, np.ndarray], List[float]]:
    import tensorflow as tf

    if not records:
        return {}, []
    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]
    input_size = int(in_det["shape"][1])
    is_uint8 = in_det["dtype"] == np.uint8

    preds_by_path: Dict[str, np.ndarray] = {}
    latencies_ms: List[float] = []
    for rec in records:
        arr = load_resized_rgb(dataset_root / rec.image_path, input_size)
        inp = (np.clip(arr, 0, 255).astype(np.uint8) if is_uint8 else arr.astype(np.float32))[None, ...]
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], inp)
        interp.invoke()
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        preds_by_path[rec.image_path] = interp.get_tensor(out_det["index"])[0].copy()
    return preds_by_path, latencies_ms


def _fmt(val) -> str:
    return "N/A" if val is None else (f"{val:.4f}" if isinstance(val, float) else str(val))


def main() -> int:
    parser = argparse.ArgumentParser(description="Evaluate FP32 & INT8 LiteRT models across 5 separated slices")
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--fp32", type=pathlib.Path, required=True)
    parser.add_argument("--int8", type=pathlib.Path, required=True)
    parser.add_argument("--out-dir", type=pathlib.Path, default=REPO_ROOT / "ml" / "exports")
    args = parser.parse_args()

    test_all = [r for r in load_manifest_jsonl(args.manifest) if r.split == "test"]
    slices = partition_eval_slices(test_all)

    report: Dict = {
        "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "deployed_head": "face_keypoint_slots [1, 4, 11] FLOAT32 (MODEL_IO_CONTRACT.md unchanged)",
        "auxiliary_heads_note": "cube_bbox and sticker_logits are auxiliary training-only heads stripped at export; not evaluated on Android graph; no mAP fabricated.",
        "fp32_size_mb": round(args.fp32.stat().st_size / (1024 * 1024), 4),
        "int8_size_mb": round(args.int8.stat().st_size / (1024 * 1024), 4),
        "slices": {},
        "fp32_vs_int8_degradation": {},
    }

    for slice_name, recs in slices.items():
        info_only = slice_name == "real_unlabeled_excluded"
        p_fp32, lat_fp32 = run_tflite_predictions(args.fp32, recs, args.dataset_root)
        p_int8, lat_int8 = run_tflite_predictions(args.int8, recs, args.dataset_root)
        m_fp32 = evaluate_predictions_on_records(recs, p_fp32, latencies_ms=lat_fp32, informational_only=info_only)
        m_int8 = evaluate_predictions_on_records(recs, p_int8, latencies_ms=lat_int8, informational_only=info_only)
        report["slices"][slice_name] = {"fp32": m_fp32, "int8": m_int8}
        if not info_only:
            report["fp32_vs_int8_degradation"][slice_name] = compute_quantization_degradation(m_fp32, m_int8)

    # Backward-compatible promotion-gate summary aliases (strictly separated, never mixed)
    rp_int8 = report["slices"]["real_positive_labeled"]["int8"]
    hn_int8 = report["slices"]["verified_hard_negatives"]["int8"]
    report["int8_test_real"] = {
        "num_images": rp_int8.get("num_images", 0),
        "bbox_proxy_precision": rp_int8.get("bbox_proxy_precision"),
        "bbox_proxy_recall": rp_int8.get("bbox_proxy_recall"),
        "cube_precision": rp_int8.get("bbox_proxy_precision") or 0.0,
        "cube_recall": rp_int8.get("bbox_proxy_recall") or 0.0,
        "hard_neg_count": hn_int8.get("hard_neg_count", 0),
        "hard_neg_fp_rate": hn_int8.get("hard_neg_fp_rate"),
        "corner_nme_mean": rp_int8.get("corner_nme_mean"),
        "note": "Real positives have bbox labels ONLY (0 real 4-corner labels); hard_neg_fp_rate comes strictly from verified_hard_negatives (procedural, 0 real hard negatives).",
    }

    args.out_dir.mkdir(parents=True, exist_ok=True)
    json_path = args.out_dir / "evaluation_report.json"
    json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    md_lines = [
        "# CubeGuide Phase 2 — Model Evaluation Report",
        "",
        f"- **Evaluated UTC**: `{report['evaluated_at_utc']}`",
        f"- **Deployed Head**: `{report['deployed_head']}`",
        f"- **Auxiliary Heads**: {report['auxiliary_heads_note']}",
        f"- **FP32 Size**: `{report['fp32_size_mb']:.2f} MB` | **INT8 Size**: `{report['int8_size_mb']:.2f} MB`",
        "",
        "| Slice | Model | Images | Face Prec / Rec | IoU@0.50 Rec (Missed) | BBox Proxy P / R | Hard-Neg FP | Corner NME (Unocc / Occ) | Host Latency Mean/P95 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for sname in [
        "real_positive_labeled",
        "real_unlabeled_excluded",
        "synthetic_pbr_positive",
        "synthetic_procedural_positive",
        "verified_hard_negatives",
    ]:
        for model_tag in ("fp32", "int8"):
            m = report["slices"][sname][model_tag]
            if m.get("excluded_from_metrics"):
                md_lines.append(f"| `{sname}` | {model_tag.upper()} | {m['num_images']} | EXCLUDED | EXCLUDED | EXCLUDED | EXCLUDED | EXCLUDED | diag det={_fmt(m.get('diagnostic_detection_rate'))} |")
            else:
                md_lines.append(
                    f"| `{sname}` | {model_tag.upper()} | {m['num_images']} | "
                    f"{_fmt(m.get('face_presence_precision'))} / {_fmt(m.get('face_presence_recall'))} | "
                    f"{_fmt(m.get('face_iou50_recall'))} ({_fmt(m.get('missed_face_rate'))}) | "
                    f"{_fmt(m.get('bbox_proxy_precision'))} / {_fmt(m.get('bbox_proxy_recall'))} | "
                    f"{_fmt(m.get('hard_neg_fp_rate'))} | "
                    f"{_fmt(m.get('corner_nme_mean'))} ({_fmt(m.get('corner_nme_unoccluded'))} / {_fmt(m.get('corner_nme_occluded'))}) | "
                    f"{_fmt(m.get('host_latency_mean_ms'))} / {_fmt(m.get('host_latency_p95_ms'))} ms |"
                )
    md_lines.extend([
        "",
        "## FP32 vs INT8 Quantization Degradation (INT8 - FP32)",
        "",
        "| Slice | Face IoU@0.50 Delta | Corner NME Mean Delta | Hard-Neg FP Delta |",
        "| :--- | :---: | :---: | :---: |",
    ])
    for sname, d in report["fp32_vs_int8_degradation"].items():
        md_lines.append(f"| `{sname}` | {_fmt(d.get('face_iou50_recall_delta'))} | {_fmt(d.get('corner_nme_mean_delta'))} | {_fmt(d.get('hard_neg_fp_rate_delta'))} |")
    md_lines.extend([
        "",
        "> **Disclosure**: Real-world 4-corner accuracy is **UNMEASURED** (`0` real 4-corner test annotations). "
        "Verified hard negatives are **100% procedural** (`0` real hard negatives). "
        "Host/Colab CPU latency is NOT a POCO X6 5G benchmark.",
    ])
    md_path = args.out_dir / "evaluation_report.md"
    md_path.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    print(f"Saved {json_path} and {md_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
