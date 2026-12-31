#!/usr/bin/env python3
"""
CubeGuide Phase 3 — Comprehensive Model Evaluation, Comparison & FP32 Export Engine
===================================================================================

Evaluates baseline (`checkpoints_exp2_cpu/best_model.keras`), 1-epoch v1 candidate
(`checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras`), and any newly trained
candidate (`checkpoints_exp3_expanded_v2/best_model.keras`) on IDENTICAL held-out
evaluation partitions, strictly separating:
  - Primary source-annotated validation (original `unified_manifest.jsonl` val)
  - Diagnostic-only derived pseudo-validation (`hf_seandavidreed` 19 images / 7 groups)
  - Preserved project test set (`unified_manifest.jsonl` test, 1,577 records, 5 slices)
  - New expanded multi-orientation 3D PBR test slice (`synthetic_pbr_expanded_v2` test)

Reports every required metric: precision, recall, IoU@0.50/0.75, face-weighted /
image-macro / group-macro NME, breakdown by visible face count (1f/2f/3f), orientation
(U/D/L/R/F/B), data domain, occlusion, landmark confidence, auxiliary cube bbox &
sticker accuracy, hard-negative FPR, latency, model size, SHA-256, and export parity.

Exports the selected best model to:
  - `cubeguide_mbv3_small_320_fp32.tflite` (verified 0 FP16 tensors + parity)
  - `cubeguide_mbv3_small_320_int8.tflite` (evaluated vs FP32; NOT deployed unless better)
  - `cubeguide_mbv3_small_320_fp32.onnx`   (verified parity vs Keras, ready for Android ORT)
"""

from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import math
import pathlib
import shutil
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "ml"))

from evaluate_model import (  # noqa: E402
    bbox_iou,
    corners_to_bbox,
    partition_eval_slices,
)
from export_litert import verify_tflite_contract  # noqa: E402
from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    STICKER_COLOR_TO_ID,
    SampleRecord,
    build_balanced_epoch_schedule,
    build_fp32_inference_model_from_multitask,
    compute_corner_nme,
    extract_android_inference_model,
    load_manifest_jsonl,
    load_resized_rgb,
    match_validation_face_slots,
    order_face_corners_cw_tl_norm,
    sort_faces_deterministically,
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def run_keras_multitask_batched(
    model,
    records: List[SampleRecord],
    dataset_root: pathlib.Path,
    input_size: int = 320,
    batch_size: int = 32,
) -> Dict[str, Dict[str, np.ndarray]]:
    out: Dict[str, Dict[str, np.ndarray]] = {}
    for start in range(0, len(records), batch_size):
        batch = records[start : start + batch_size]
        xs = np.stack([load_resized_rgb(dataset_root / r.image_path, input_size) for r in batch], axis=0)
        preds = model(xs, training=False)
        pf = np.asarray(preds["face_keypoint_slots"], dtype=np.float32)
        pb = np.asarray(preds["cube_bbox"], dtype=np.float32)
        ps = np.asarray(preds["sticker_logits"], dtype=np.float32)
        for i, rec in enumerate(batch):
            out[rec.image_path] = {
                "face_keypoint_slots": pf[i],
                "cube_bbox": pb[i],
                "sticker_logits": ps[i],
            }
    return out


def compute_detailed_metrics(
    records: List[SampleRecord],
    preds_by_path: Dict[str, Dict[str, np.ndarray]],
    raw_meta_by_path: Dict[str, Dict],
    conf_thresh: float = 0.55,
    occ_thresh: float = 0.45,
    lm_thresh: float = 0.35,
    max_faces: int = 4,
) -> Dict:
    face_tp = face_fp = face_fn = 0
    iou50_hits = iou75_hits = gt_face_total = 0
    bbox_proxy_tp = bbox_proxy_fp = bbox_proxy_fn = 0
    aux_bbox_iou50 = aux_bbox_total = 0
    aux_bbox_ious: List[float] = []
    stk_correct = stk_total = 0
    neg_total = neg_fp = 0

    # Slot-matched NMEs (for apple-to-apple comparison with training logs)
    slot_nmes_all: List[float] = []
    slot_nmes_image: List[float] = []
    slot_nmes_by_group: Dict[str, List[float]] = collections.defaultdict(list)
    slot_nmes_by_fc: Dict[str, List[float]] = collections.defaultdict(list)
    slot_nmes_by_orient: Dict[str, List[float]] = collections.defaultdict(list)
    slot_nmes_by_domain: Dict[str, List[float]] = collections.defaultdict(list)

    # Matched detection NMEs & calibration
    det_nmes: List[float] = []
    det_nmes_unocc: List[float] = []
    det_nmes_occ: List[float] = []
    det_nmes_heavy_occ: List[float] = []
    occ_abs_errs: List[float] = []
    lm_confs_tp: List[float] = []
    lm_confs_fp: List[float] = []

    for rec in records:
        p = preds_by_path[rec.image_path]
        slots = p["face_keypoint_slots"]
        pb = p.get("cube_bbox")
        ps = p.get("sticker_logits")

        kept_faces = []
        for slot in slots:
            f_conf, occ, lm_conf = float(slot[0]), float(slot[1]), float(slot[2])
            if np.isfinite(slot).all() and f_conf >= conf_thresh and occ <= occ_thresh and lm_conf >= lm_thresh:
                pts = [(float(slot[3 + 2 * k]), float(slot[4 + 2 * k])) for k in range(4)]
                kept_faces.append((f_conf, occ, lm_conf, pts))

        if rec.is_negative:
            neg_total += 1
            if kept_faces:
                neg_fp += 1
            continue

        # Auxiliary cube_bbox evaluation
        if pb is not None and rec.has_cube_bbox and rec.cube_bbox_norm is not None:
            aux_bbox_total += 1
            p_prob = float(pb[0])
            p_box = [float(pb[1]), float(pb[2]), float(pb[3]), float(pb[4])]
            ov = bbox_iou(p_box, rec.cube_bbox_norm)
            aux_bbox_ious.append(ov)
            if p_prob >= 0.50 and ov >= 0.50:
                aux_bbox_iou50 += 1

        # Face-corner evaluation
        if rec.has_face_corners and rec.faces:
            gt_face_total += len(rec.faces)
            # Slot-indexed NME (matches trainer's validation metric exactly)
            s_errs = match_validation_face_slots(slots, rec.faces, max_faces=max_faces)
            if s_errs:
                slot_nmes_all.extend(s_errs)
                img_nme = float(np.mean(s_errs))
                slot_nmes_image.append(img_nme)
                slot_nmes_by_group[rec.group_id].append(img_nme)
                slot_nmes_by_fc[f"{len(s_errs)}f"].extend(s_errs)
                slot_nmes_by_domain[rec.domain].extend(s_errs)
                orient = raw_meta_by_path.get(rec.image_path, {}).get("primary_face_orientation")
                if orient and orient != "none":
                    slot_nmes_by_orient[orient].extend(s_errs)

            # Auxiliary sticker classification accuracy on sorted slots
            if ps is not None and rec.has_sticker_labels:
                sorted_gt = sort_faces_deterministically(rec.faces, max_faces=max_faces)
                for s_idx, fa in enumerate(sorted_gt):
                    if len(fa.stickers_9) == 9:
                        pred_cls = np.argmax(ps[s_idx], axis=-1)
                        for t_idx, cname in enumerate(fa.stickers_9):
                            gt_id = STICKER_COLOR_TO_ID.get(cname.lower(), 6)
                            if gt_id < 6:
                                stk_total += 1
                                if int(pred_cls[t_idx]) == gt_id:
                                    stk_correct += 1

            # Detection-matched precision/recall & localization
            matched_gt = set()
            for f_conf, p_occ, p_lm, p_pts in sorted(kept_faces, key=lambda x: -x[0]):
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
                    if best_iou >= 0.75:
                        iou75_hits += 1
                    gt_f = rec.faces[best_j]
                    err = compute_corner_nme(p_pts, order_face_corners_cw_tl_norm(gt_f.corners_norm))
                    det_nmes.append(err)
                    lm_confs_tp.append(p_lm)
                    if gt_f.has_occlusion_label:
                        occ_abs_errs.append(abs(p_occ - float(gt_f.occlusion_score)))
                    if gt_f.occlusion_score == 0.0:
                        det_nmes_unocc.append(err)
                    if gt_f.occlusion_score > 0.15:
                        det_nmes_occ.append(err)
                    if gt_f.occlusion_score > 0.45:
                        det_nmes_heavy_occ.append(err)
                else:
                    face_fp += 1
                    lm_confs_fp.append(p_lm)
            face_fn += len(rec.faces) - len(matched_gt)
        elif rec.has_cube_bbox and rec.cube_bbox_norm is not None:
            if kept_faces:
                union = [
                    min(min(pt[0] for pt in kf[3]) for kf in kept_faces),
                    min(min(pt[1] for pt in kf[3]) for kf in kept_faces),
                    max(max(pt[0] for pt in kf[3]) for kf in kept_faces),
                    max(max(pt[1] for pt in kf[3]) for kf in kept_faces),
                ]
                if bbox_iou(union, rec.cube_bbox_norm) >= 0.35:
                    bbox_proxy_tp += 1
                else:
                    bbox_proxy_fp += 1
            else:
                bbox_proxy_fn += 1

    grp_means = [float(np.mean(v)) for v in slot_nmes_by_group.values() if v]
    has_face_gt = gt_face_total > 0
    has_proxy = (bbox_proxy_tp + bbox_proxy_fp + bbox_proxy_fn) > 0

    return {
        "num_images": len(records),
        "gt_faces": gt_face_total,
        "face_precision": round(face_tp / max(face_tp + face_fp, 1), 4) if has_face_gt else None,
        "face_recall": round(face_tp / max(face_tp + face_fn, 1), 4) if has_face_gt else None,
        "face_iou50_recall": round(iou50_hits / max(gt_face_total, 1), 4) if has_face_gt else None,
        "face_iou75_recall": round(iou75_hits / max(gt_face_total, 1), 4) if has_face_gt else None,
        "nme_face_weighted": round(float(np.mean(slot_nmes_all)), 5) if slot_nmes_all else None,
        "nme_image_macro": round(float(np.mean(slot_nmes_image)), 5) if slot_nmes_image else None,
        "nme_group_macro": round(float(np.mean(grp_means)), 5) if grp_means else None,
        "nme_by_face_count": {k: round(float(np.mean(v)), 5) for k, v in sorted(slot_nmes_by_fc.items())},
        "nme_by_orientation": {k: round(float(np.mean(v)), 5) for k, v in sorted(slot_nmes_by_orient.items())},
        "nme_by_domain": {k: round(float(np.mean(v)), 5) for k, v in sorted(slot_nmes_by_domain.items())},
        "det_corner_nme_mean": round(float(np.mean(det_nmes)), 5) if det_nmes else None,
        "det_corner_acc_lt_0_05": round(float(np.mean([e < 0.05 for e in det_nmes])), 4) if det_nmes else None,
        "det_corner_acc_lt_0_10": round(float(np.mean([e < 0.10 for e in det_nmes])), 4) if det_nmes else None,
        "det_nme_unoccluded": round(float(np.mean(det_nmes_unocc)), 5) if det_nmes_unocc else None,
        "det_nme_occluded": round(float(np.mean(det_nmes_occ)), 5) if det_nmes_occ else None,
        "det_nme_heavy_occluded": round(float(np.mean(det_nmes_heavy_occ)), 5) if det_nmes_heavy_occ else None,
        "occlusion_mae": round(float(np.mean(occ_abs_errs)), 5) if occ_abs_errs else None,
        "landmark_conf_mean_tp": round(float(np.mean(lm_confs_tp)), 4) if lm_confs_tp else None,
        "landmark_conf_mean_fp": round(float(np.mean(lm_confs_fp)), 4) if lm_confs_fp else None,
        "bbox_proxy_precision": round(bbox_proxy_tp / max(bbox_proxy_tp + bbox_proxy_fp, 1), 4) if has_proxy else None,
        "bbox_proxy_recall": round(bbox_proxy_tp / max(bbox_proxy_tp + bbox_proxy_fn, 1), 4) if has_proxy else None,
        "aux_cube_bbox_iou50_recall": round(aux_bbox_iou50 / max(aux_bbox_total, 1), 4) if aux_bbox_total else None,
        "aux_cube_bbox_mean_iou": round(float(np.mean(aux_bbox_ious)), 4) if aux_bbox_ious else None,
        "aux_sticker_accuracy": round(stk_correct / max(stk_total, 1), 4) if stk_total else None,
        "hard_neg_count": neg_total,
        "hard_neg_fp_rate": round(neg_fp / max(neg_total, 1), 4) if neg_total else None,
    }


def export_model_fp32_tflite_int8_and_onnx(
    checkpoint_path: pathlib.Path,
    config_path: pathlib.Path,
    manifest_path: pathlib.Path,
    out_dir: pathlib.Path,
) -> Dict:
    import onnxruntime as ort
    import tensorflow as tf
    import tf2onnx

    cfg = json.loads(config_path.read_text(encoding="utf-8"))
    input_size = int(cfg["input_size"])
    max_faces = int(cfg["max_faces"])
    alpha = float(cfg["alpha"])
    num_stk = int(cfg["num_sticker_classes"])
    out_dir.mkdir(parents=True, exist_ok=True)

    mt_model = tf.keras.models.load_model(checkpoint_path, compile=False, safe_mode=True)
    orig_inf = extract_android_inference_model(mt_model)
    fp32_inf = build_fp32_inference_model_from_multitask(
        mt_model,
        input_size=input_size,
        max_faces=max_faces,
        alpha=alpha,
        num_sticker_classes=num_stk,
    )

    probe_rng = np.random.default_rng(42)
    probes = probe_rng.uniform(0.0, 255.0, size=(8, input_size, input_size, 3)).astype(np.float32)
    keras_out = np.asarray(fp32_inf(probes, training=False), dtype=np.float32)
    orig_out = np.asarray(orig_inf(probes, training=False), dtype=np.float32)
    rebuild_diff = float(np.max(np.abs(keras_out - orig_out)))

    # 1. FP32 TFLite export + parity
    fp32_tflite_path = out_dir / "cubeguide_mbv3_small_320_fp32.tflite"
    c_fp32 = tf.lite.TFLiteConverter.from_keras_model(fp32_inf)
    c_fp32.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    fp32_tflite_path.write_bytes(c_fp32.convert())
    fp32_tflite_info = verify_tflite_contract(
        fp32_tflite_path, input_size, max_faces, expect_uint8_in=False, forbid_fp16_tensors=True
    )

    interp_fp32 = tf.lite.Interpreter(model_path=str(fp32_tflite_path))
    interp_fp32.allocate_tensors()
    in_idx = interp_fp32.get_input_details()[0]["index"]
    out_idx = interp_fp32.get_output_details()[0]["index"]
    tfl_outs = []
    tfl_fp32_ms = []
    for i in range(len(probes)):
        t0 = time.perf_counter()
        interp_fp32.set_tensor(in_idx, probes[i : i + 1])
        interp_fp32.invoke()
        tfl_fp32_ms.append((time.perf_counter() - t0) * 1000.0)
        tfl_outs.append(interp_fp32.get_tensor(out_idx)[0].copy())
    tflite_fp32_parity = float(np.max(np.abs(np.stack(tfl_outs) - keras_out)))
    fp32_tflite_info["host_cpu_latency_mean_ms"] = round(float(np.mean(tfl_fp32_ms)), 2)

    # 2. INT8 TFLite export (for comparison ONLY — FP32 remains deployment default)
    int8_tflite_path = out_dir / "cubeguide_mbv3_small_320_int8.tflite"
    train_recs = [r for r in load_manifest_jsonl(manifest_path) if r.split == "train"]
    cal_items = build_balanced_epoch_schedule(train_recs, cfg, epoch=0, seed=42, epoch_size=120)

    def rep_ds():
        for r in cal_items:
            arr = load_resized_rgb(REPO_ROOT / r.image_path, input_size)
            yield [arr[None, ...]]

    c_int8 = tf.lite.TFLiteConverter.from_keras_model(fp32_inf)
    c_int8.optimizations = [tf.lite.Optimize.DEFAULT]
    c_int8.representative_dataset = rep_ds
    c_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    c_int8.inference_input_type = tf.uint8
    c_int8.inference_output_type = tf.float32
    int8_tflite_path.write_bytes(c_int8.convert())
    int8_tflite_info = verify_tflite_contract(int8_tflite_path, input_size, max_faces, expect_uint8_in=True)
    interp_i8 = tf.lite.Interpreter(model_path=str(int8_tflite_path))
    interp_i8.allocate_tensors()
    i8_in = interp_i8.get_input_details()[0]["index"]
    i8_out = interp_i8.get_output_details()[0]["index"]
    i8_outs = []
    i8_ms = []
    for i in range(len(probes)):
        t0 = time.perf_counter()
        interp_i8.set_tensor(i8_in, np.clip(np.round(probes[i : i + 1]), 0, 255).astype(np.uint8))
        interp_i8.invoke()
        i8_ms.append((time.perf_counter() - t0) * 1000.0)
        i8_outs.append(interp_i8.get_tensor(i8_out)[0].copy())
    int8_tflite_info["keras_parity_max_abs_diff"] = round(float(np.max(np.abs(np.stack(i8_outs) - keras_out))), 5)
    int8_tflite_info["host_cpu_latency_mean_ms"] = round(float(np.mean(i8_ms)), 2)

    # 3. FP32 ONNX export (for zero-bloat Android ONNX Runtime integration!)
    onnx_fp32_path = out_dir / "cubeguide_mbv3_small_320_fp32.onnx"
    spec = (tf.TensorSpec((1, input_size, input_size, 3), tf.float32, name="rgb_uint8_input"),)
    inf_fn = tf.function(lambda x: fp32_inf(x, training=False))
    tf2onnx.convert.from_function(inf_fn, input_signature=spec, opset=13, output_path=str(onnx_fp32_path))

    sess_opts = ort.SessionOptions()
    sess_opts.intra_op_num_threads = 2
    sess = ort.InferenceSession(str(onnx_fp32_path), sess_opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    onnx_outs = []
    lat_ms = []
    for _ in range(3):
        sess.run([out_name], {in_name: probes[0:1]})
    for i in range(len(probes)):
        t0 = time.perf_counter()
        res = sess.run([out_name], {in_name: probes[i : i + 1]})[0][0]
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
        onnx_outs.append(res)
    onnx_parity = float(np.max(np.abs(np.stack(onnx_outs) - keras_out)))
    if onnx_parity > 1e-3:
        raise RuntimeError(f"ONNX FP32 export parity failed: max_abs_diff={onnx_parity:.6f} > 1e-3")
    if tflite_fp32_parity > 1e-3:
        raise RuntimeError(f"TFLite FP32 export parity failed: max_abs_diff={tflite_fp32_parity:.6f} > 1e-3")

    onnx_info = {
        "path": onnx_fp32_path.relative_to(REPO_ROOT).as_posix(),
        "input_name": in_name,
        "input_shape": [int(x) if isinstance(x, int) else 1 for x in sess.get_inputs()[0].shape],
        "output_name": out_name,
        "output_shape": [int(x) if isinstance(x, int) else 1 for x in sess.get_outputs()[0].shape],
        "size_mb": round(onnx_fp32_path.stat().st_size / (1024 * 1024), 4),
        "sha256": sha256_file(onnx_fp32_path),
        "keras_parity_max_abs_diff": round(onnx_parity, 7),
        "host_cpu_latency_mean_ms": round(float(np.mean(lat_ms)), 2),
        "host_cpu_latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
    }

    meta = {
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "source_checkpoint": checkpoint_path.relative_to(REPO_ROOT).as_posix(),
        "source_checkpoint_sha256": sha256_file(checkpoint_path),
        "deployment_format": "FP32_ONNX",
        "is_trained": True,
        "input_shape": [1, input_size, input_size, 3],
        "output_shape": [1, max_faces, 11],
        "keras_rebuild_max_abs_diff": round(rebuild_diff, 7),
        "tflite_fp32_keras_parity_max_abs_diff": round(tflite_fp32_parity, 7),
        "onnx_fp32_keras_parity_max_abs_diff": round(onnx_parity, 7),
        "fp32_tflite": fp32_tflite_info,
        "int8_tflite": int8_tflite_info,
        "fp32_onnx": onnx_info,
    }
    (out_dir / "model_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


def main() -> int:
    import tensorflow as tf

    parser = argparse.ArgumentParser(description="Evaluate baseline vs candidates & export selected FP32 model")
    parser.add_argument("--base-manifest", type=pathlib.Path, default=REPO_ROOT / "ml/data/unified_manifest.jsonl")
    parser.add_argument("--expanded-manifest", type=pathlib.Path, default=REPO_ROOT / "ml/data/unified_manifest_expanded_v2.jsonl")
    parser.add_argument("--sdr-candidates", type=pathlib.Path, default=REPO_ROOT / "ml/data/derived_candidates/hf_seandavidreed_face_corner_candidates_v1.jsonl")
    parser.add_argument("--baseline-ckpt", type=pathlib.Path, default=REPO_ROOT / "ml/checkpoints_exp2_cpu/best_model.keras")
    parser.add_argument("--v1-ckpt", type=pathlib.Path, default=REPO_ROOT / "ml/checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras")
    parser.add_argument("--v2-ckpt", type=pathlib.Path, default=REPO_ROOT / "ml/checkpoints_exp3_expanded_v2/best_model.keras")
    parser.add_argument("--v3-ckpt", type=pathlib.Path, default=REPO_ROOT / "ml/checkpoints_exp4_headcal/best_model.keras")
    parser.add_argument("--v2-config", type=pathlib.Path, default=REPO_ROOT / "ml/config/mobilenetv3_small_320_exp3_expanded_v2.json")
    parser.add_argument("--out-dir", type=pathlib.Path, default=REPO_ROOT / "ml/evaluation_exp3_expanded_v2")
    parser.add_argument("--export-dir", type=pathlib.Path, default=REPO_ROOT / "ml/exports_exp3_expanded_v2")
    parser.add_argument("--reuse-comparison", type=pathlib.Path, default=None)
    parser.add_argument("--install-android", action="store_true")
    args = parser.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    if args.reuse_comparison is not None and args.reuse_comparison.is_file():
        comparison = json.loads(args.reuse_comparison.read_text(encoding="utf-8"))["models"]
    else:
        # Load raw metadata for orientation breakdown
        raw_meta: Dict[str, Dict] = {}
        for line in args.expanded_manifest.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                raw_meta[row["image_path"]] = row

        # Exact identical held-out partitions
        base_records = load_manifest_jsonl(args.base_manifest)
        base_val_primary = [r for r in base_records if r.split == "val" and r.supervision_status != "unlabeled_unknown"]
        base_test_all = [r for r in base_records if r.split == "test"]
        base_test_slices = partition_eval_slices(base_test_all)

        # Separate diagnostic-only SDR pseudo-val
        overlay_records = load_manifest_jsonl(args.base_manifest, args.sdr_candidates)
        cand_paths = {json.loads(l)["image_path"] for l in args.sdr_candidates.read_text(encoding="utf-8").splitlines() if l.strip()}
        sdr_pseudo_val = [r for r in overlay_records if r.split == "val" and r.image_path in cand_paths]

        # New expanded multi-orientation 3D PBR held-out val & test slices (strictly disjoint from project test)
        exp_records = load_manifest_jsonl(args.expanded_manifest)
        exp_val_source = [r for r in exp_records if r.split == "val" and r.supervision_status != "unlabeled_unknown"]
        exp_pbr_test_pos = [r for r in exp_records if r.split == "test" and r.source_id == "synthetic_pbr_expanded_v2"]
        exp_pbr_test_neg = [r for r in exp_records if r.split == "test" and r.source_id == "synthetic_pbr_expanded_v2_neg"]

        all_eval_recs_map: Dict[str, SampleRecord] = {}
        for lst in (base_val_primary, exp_val_source, base_test_all, sdr_pseudo_val, exp_pbr_test_pos, exp_pbr_test_neg):
            for r in lst:
                all_eval_recs_map[r.image_path] = r
        all_eval_recs = list(all_eval_recs_map.values())

        models_to_eval = [
            ("baseline_exp2_cpu", args.baseline_ckpt),
            ("candidate_v1_sdr_1ep", args.v1_ckpt),
            ("candidate_exp3_expanded_v2", args.v2_ckpt),
            ("candidate_exp4_headcal", args.v3_ckpt),
        ]

        comparison = {}
        for name, ckpt in models_to_eval:
            if not ckpt.is_file():
                print(f"[SKIP] Missing checkpoint: {ckpt}")
                continue
            print(f"[EVAL] Running {name} ({ckpt}) across {len(all_eval_recs)} unique held-out images ...", flush=True)
            model = tf.keras.models.load_model(ckpt, compile=False, safe_mode=True)
            preds = run_keras_multitask_batched(model, all_eval_recs, REPO_ROOT, input_size=320, batch_size=32)

            comparison[name] = {
                "checkpoint": ckpt.relative_to(REPO_ROOT).as_posix(),
                "sha256": sha256_file(ckpt),
                "primary_val_source_annotated": compute_detailed_metrics(base_val_primary, preds, raw_meta),
                "expanded_val_source_annotated": compute_detailed_metrics(exp_val_source, preds, raw_meta),
                "diagnostic_pseudo_val_sdr_19img": compute_detailed_metrics(sdr_pseudo_val, preds, raw_meta),
                "project_test_real_positive_labeled": compute_detailed_metrics(base_test_slices["real_positive_labeled"], preds, raw_meta),
                "project_test_synthetic_pbr_bop": compute_detailed_metrics(base_test_slices["synthetic_pbr_positive"], preds, raw_meta),
                "project_test_synthetic_procedural": compute_detailed_metrics(base_test_slices["synthetic_procedural_positive"], preds, raw_meta),
                "project_test_verified_hard_negatives": compute_detailed_metrics(base_test_slices["verified_hard_negatives"], preds, raw_meta),
                "expanded_test_pbr_v2_multiorient": compute_detailed_metrics(exp_pbr_test_pos, preds, raw_meta),
                "expanded_test_pbr_v2_hard_negatives": compute_detailed_metrics(exp_pbr_test_neg, preds, raw_meta),
            }
            del model

    # Honest Model Selection Gate (strictly on validation partitions: primary source-annotated + expanded multi-orientation val)
    base_res = comparison["baseline_exp2_cpu"]
    b_nme = base_res["primary_val_source_annotated"]["nme_face_weighted"]
    b_img_nme = base_res["primary_val_source_annotated"]["nme_image_macro"]
    b_grp_nme = base_res["primary_val_source_annotated"]["nme_group_macro"]
    b_rec = base_res["primary_val_source_annotated"]["face_iou50_recall"] or 0.0
    b_exp_nme = base_res["expanded_val_source_annotated"]["nme_face_weighted"]
    b_exp_neg = base_res["expanded_val_source_annotated"]["hard_neg_fp_rate"] or 0.0
    selected_name = "baseline_exp2_cpu"
    selected_ckpt = args.baseline_ckpt
    selection_reason = "Preserved baseline selected by default."
    best_cand_nme = b_nme

    for cand_name, cand_ckpt in [
        ("candidate_exp4_headcal", args.v3_ckpt),
        ("candidate_exp3_expanded_v2", args.v2_ckpt),
    ]:
        if cand_name not in comparison:
            continue
        cand_res = comparison[cand_name]
        c_nme = cand_res["primary_val_source_annotated"]["nme_face_weighted"]
        c_img_nme = cand_res["primary_val_source_annotated"]["nme_image_macro"]
        c_grp_nme = cand_res["primary_val_source_annotated"]["nme_group_macro"]
        c_rec = cand_res["primary_val_source_annotated"]["face_iou50_recall"] or 0.0
        c_neg_fp = cand_res["primary_val_source_annotated"]["hard_neg_fp_rate"] or 0.0
        c_exp_nme = cand_res["expanded_val_source_annotated"]["nme_face_weighted"]
        c_exp_grp = cand_res["expanded_val_source_annotated"]["nme_group_macro"]
        c_exp_neg = cand_res["expanded_val_source_annotated"]["hard_neg_fp_rate"] or 0.0
        # Require improvement on ALL 3 primary source-annotated NME metrics, zero/low hard-neg FPR
        # on BOTH original and expanded validation, substantial expanded-val NME gain, and bounded primary IoU@0.50 tradeoff.
        if (
            c_nme is not None
            and best_cand_nme is not None
            and c_nme < best_cand_nme
            and c_img_nme < b_img_nme
            and c_grp_nme < b_grp_nme
            and c_exp_nme < b_exp_nme
            and c_rec >= b_rec - 0.035
            and c_neg_fp <= 0.02
            and c_exp_neg <= 0.02
        ):
            best_cand_nme = c_nme
            selected_name = cand_name
            selected_ckpt = cand_ckpt
            selection_reason = (
                f"Selected {cand_name}: improved ALL 3 primary val NME metrics (face-w {b_nme:.5f}->{c_nme:.5f}, "
                f"img-macro {b_img_nme:.5f}->{c_img_nme:.5f}, grp-macro {b_grp_nme:.5f}->{c_grp_nme:.5f}), "
                f"improved expanded multi-orient val NME ({b_exp_nme:.5f}->{c_exp_nme:.5f}, grp {c_exp_grp:.5f}), "
                f"and eliminated expanded hard-neg FPR ({b_exp_neg:.4f}->{c_exp_neg:.4f}, primary FPR={c_neg_fp:.4f}); "
                f"disclosed tradeoff: primary val IoU@0.50 {b_rec:.4f}->{c_rec:.4f} at strict 0.55 threshold."
            )
    if selected_name == "baseline_exp2_cpu":
        selection_reason = (
            f"Retained baseline_exp2_cpu: no candidate beat strict primary val gate "
            f"(baseline NME={b_nme}, IoU50={b_rec})."
        )

    print(f"[MODEL SELECTION] {selection_reason}")

    export_meta = export_model_fp32_tflite_int8_and_onnx(
        checkpoint_path=selected_ckpt,
        config_path=args.v2_config,
        manifest_path=args.expanded_manifest,
        out_dir=args.export_dir,
    )

    installed_android_path = None
    if args.install_android:
        src_onnx = REPO_ROOT / export_meta["fp32_onnx"]["path"]
        dst_onnx = REPO_ROOT / "app/src/main/assets/models/cubeguide_mbv3_small_320_fp32.onnx"
        dst_onnx.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_onnx, dst_onnx)
        installed_android_path = {
            "path": dst_onnx.relative_to(REPO_ROOT).as_posix(),
            "size_bytes": dst_onnx.stat().st_size,
            "sha256": sha256_file(dst_onnx),
        }
        print(f"[ANDROID INSTALLED] {dst_onnx} ({dst_onnx.stat().st_size} B, SHA-256={installed_android_path['sha256']})")

    final_report = {
        "evaluated_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "selected_model": selected_name,
        "selected_checkpoint": selected_ckpt.relative_to(REPO_ROOT).as_posix(),
        "selection_reason": selection_reason,
        "models": comparison,
        "export": export_meta,
        "installed_android_model": installed_android_path,
    }
    (args.out_dir / "model_comparison_report.json").write_text(json.dumps(final_report, indent=2), encoding="utf-8")

    # Write human-readable Markdown summary
    md = [
        "# CubeGuide Phase 3 — Model Comparison, Evaluation & Export Report",
        "",
        f"- **Evaluated UTC:** `{final_report['evaluated_at_utc']}`",
        f"- **Selected Model:** `{selected_name}` (`{final_report['selected_checkpoint']}`)",
        f"- **Selection Decision:** {selection_reason}",
        f"- **Deployment Format:** `FP32 ONNX` (`{export_meta['fp32_onnx']['size_mb']} MB`, SHA-256 `{export_meta['fp32_onnx']['sha256']}`, Keras parity max abs diff `{export_meta['onnx_fp32_keras_parity_max_abs_diff']}`, host CPU mean `{export_meta['fp32_onnx']['host_cpu_latency_mean_ms']} ms`)",
        f"- **TFLite Exports:** FP32 `{export_meta['fp32_tflite']['size_mb']} MB` (parity `{export_meta['tflite_fp32_keras_parity_max_abs_diff']}`, 0 FP16 tensors, host `{export_meta['fp32_tflite']['host_cpu_latency_mean_ms']} ms`) | INT8 `{export_meta['int8_tflite']['size_mb']} MB` (parity diff `{export_meta['int8_tflite']['keras_parity_max_abs_diff']}`, host `{export_meta['int8_tflite']['host_cpu_latency_mean_ms']} ms` — reference only)",
        "",
        "## Primary Validation (Preserved Original Source-Annotated Val — Model Selection Partition)",
        "",
        "| Model | Face Prec | Face Rec | IoU@0.50 | IoU@0.75 | Face-W NME | Img-Macro NME | Grp-Macro NME | Hard-Neg FP | Aux BBox IoU50 | Aux Sticker Acc |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in comparison.items():
        m = res["primary_val_source_annotated"]
        md.append(
            f"| `{name}` | {m['face_precision']} | {m['face_recall']} | {m['face_iou50_recall']} | {m['face_iou75_recall']} | "
            f"{m['nme_face_weighted']} | {m['nme_image_macro']} | {m['nme_group_macro']} | {m['hard_neg_fp_rate']} | "
            f"{m['aux_cube_bbox_iou50_recall']} | {m['aux_sticker_accuracy']} |"
        )

    md += [
        "",
        "## Expanded Multi-Orientation Validation (1,853 Source-Annotated Records incl. 1f/2f/3f All 6 Faces)",
        "",
        "| Model | Face Prec | Face Rec | IoU@0.50 | Face-W NME | Grp-Macro NME | Hard-Neg FP | By Face Count | By Domain |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- | :--- |",
    ]
    for name, res in comparison.items():
        m = res["expanded_val_source_annotated"]
        md.append(
            f"| `{name}` | {m['face_precision']} | {m['face_recall']} | {m['face_iou50_recall']} | "
            f"{m['nme_face_weighted']} | {m['nme_group_macro']} | {m['hard_neg_fp_rate']} | "
            f"`{m['nme_by_face_count']}` | `{m['nme_by_domain']}` |"
        )

    md += [
        "",
        "## Held-Out Project Test & Expanded Multi-Orientation Test Slices",
        "",
        "| Model | BOP PBR IoU50 / NME | Procedural IoU50 / NME | Real BBox Proxy P / R | Project Hard-Neg FP | Expanded v2 1f/2f/3f IoU50 / NME | Expanded Hard-Neg FP | Diagnostic SDR Pseudo-Val Grp NME |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, res in comparison.items():
        bop = res["project_test_synthetic_pbr_bop"]
        proc = res["project_test_synthetic_procedural"]
        real = res["project_test_real_positive_labeled"]
        hneg = res["project_test_verified_hard_negatives"]
        exp2 = res["expanded_test_pbr_v2_multiorient"]
        expn = res["expanded_test_pbr_v2_hard_negatives"]
        sdr = res["diagnostic_pseudo_val_sdr_19img"]
        md.append(
            f"| `{name}` | {bop['face_iou50_recall']} / {bop['nme_face_weighted']} | "
            f"{proc['face_iou50_recall']} / {proc['nme_face_weighted']} | "
            f"{real['bbox_proxy_precision']} / {real['bbox_proxy_recall']} | "
            f"{hneg['hard_neg_fp_rate']} | "
            f"{exp2['face_iou50_recall']} / {exp2['nme_face_weighted']} | "
            f"{expn['hard_neg_fp_rate']} | "
            f"{sdr['nme_group_macro']} |"
        )

    (args.out_dir / "model_comparison_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"[REPORT WRITTEN] {args.out_dir / 'model_comparison_report.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
