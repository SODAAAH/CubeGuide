#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Safe FP32 & Full-Integer INT8 LiteRT Exporter + Contract Verifier
=====================================================================================

Safely exports trained weights (including checkpoints trained with `mixed_float16`) to:
  1. Pure FP32 compute model: `cubeguide_mbv3_small_320_fp32.tflite`
     (verifies zero float16 tensor/compute leftovers and numerical parity vs original graph)
  2. Full-integer INT8 Android model: `cubeguide_mbv3_small_320_int8.tflite`
     (UINT8 RGB [1,320,320,3] -> FLOAT32 [1,4,11], strictly < 10.0 MB)

Never fabricates placeholder weights; fails loudly with actionable diagnostics if conversion fails.
"""

import argparse
import datetime as dt
import hashlib
import json
import pathlib
import sys
import time
from typing import Dict, List

import numpy as np

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "ml"))
from train_mobilenetv3_cube_keypoints import (  # noqa: E402
    DEFAULT_CONFIG,
    build_balanced_epoch_schedule,
    build_fp32_inference_model_from_multitask,
    extract_android_inference_model,
    load_manifest_jsonl,
    load_resized_rgb,
)


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_tflite_contract(
    tflite_path: pathlib.Path,
    input_size: int,
    max_faces: int,
    expect_uint8_in: bool,
    forbid_fp16_tensors: bool = False,
) -> Dict:
    import tensorflow as tf

    if not tflite_path.exists() or tflite_path.stat().st_size == 0:
        raise RuntimeError(f"Missing or empty TFLite output: {tflite_path}")

    interp = tf.lite.Interpreter(model_path=str(tflite_path))
    interp.allocate_tensors()
    in_det = interp.get_input_details()[0]
    out_det = interp.get_output_details()[0]

    in_shape = [int(x) for x in in_det["shape"]]
    out_shape = [int(x) for x in out_det["shape"]]
    if in_shape != [1, input_size, input_size, 3]:
        raise RuntimeError(f"Bad input shape {in_shape}; expected [1, {input_size}, {input_size}, 3]")
    if out_shape != [1, max_faces, 11]:
        raise RuntimeError(f"Bad output shape {out_shape}; expected [1, {max_faces}, 11]")
    if expect_uint8_in and in_det["dtype"] != np.uint8:
        raise RuntimeError(f"Expected UINT8 input for INT8 model, got {in_det['dtype']}")
    if not expect_uint8_in and in_det["dtype"] != np.float32:
        raise RuntimeError(f"Expected FLOAT32 input for FP32 model, got {in_det['dtype']}")
    if out_det["dtype"] != np.float32:
        raise RuntimeError(f"Expected FLOAT32 output for Android decoder, got {out_det['dtype']}")

    fp16_tensors = []
    if forbid_fp16_tensors:
        for td in interp.get_tensor_details():
            if td["dtype"] == np.float16:
                fp16_tensors.append(td["name"])
        if fp16_tensors:
            raise RuntimeError(
                f"FP32 export contains {len(fp16_tensors)} float16 tensors (e.g. {fp16_tensors[:5]}). "
                "Weights/policy were not cast cleanly to float32 before TFLiteConverter!"
            )

    dummy = np.full(in_shape, 128, dtype=in_det["dtype"])
    for _ in range(3):
        interp.set_tensor(in_det["index"], dummy)
        interp.invoke()
    lat_ms = []
    for _ in range(15):
        t0 = time.perf_counter()
        interp.set_tensor(in_det["index"], dummy)
        interp.invoke()
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    out = interp.get_tensor(out_det["index"])
    if not np.all(np.isfinite(out)):
        raise RuntimeError("Exported model produced NaN or Inf output!")
    if np.any(out < -1e-4) or np.any(out > 1.0 + 1e-4):
        raise RuntimeError(f"Sigmoid output slot values out of [0, 1] bounds: min={out.min():.5f} max={out.max():.5f}")

    return {
        "input_shape": in_shape,
        "input_dtype": str(in_det["dtype"]),
        "output_shape": out_shape,
        "output_dtype": str(out_det["dtype"]),
        "fp16_tensor_count": len(fp16_tensors),
        "size_mb": round(tflite_path.stat().st_size / (1024 * 1024), 4),
        "sha256": sha256_file(tflite_path),
        "host_cpu_latency_mean_ms": round(float(np.mean(lat_ms)), 2),
        "host_cpu_latency_p95_ms": round(float(np.percentile(lat_ms, 95)), 2),
    }


def _check_numeric_parity(orig_inf, fp32_inf, probes: np.ndarray, tol: float = 1e-2) -> float:
    a = np.asarray(orig_inf(probes, training=False), dtype=np.float32)
    b = np.asarray(fp32_inf(probes, training=False), dtype=np.float32)
    if not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        raise RuntimeError("Non-finite predictions encountered during FP32 parity verification!")
    diff = float(np.max(np.abs(a - b)))
    if diff > tol:
        raise RuntimeError(f"FP32 rebuilt inference graph diverged from trained model: max_abs_diff={diff:.6f} > {tol}")
    return diff


def main() -> int:
    import tensorflow as tf

    parser = argparse.ArgumentParser(description="Export trained CubeGuide checkpoint to pure FP32 & INT8 LiteRT")
    parser.add_argument("--checkpoint", type=pathlib.Path, required=True)
    parser.add_argument("--manifest", type=pathlib.Path, required=True)
    parser.add_argument("--dataset-root", type=pathlib.Path, default=REPO_ROOT)
    parser.add_argument("--out-dir", type=pathlib.Path, default=REPO_ROOT / "ml" / "exports")
    parser.add_argument("--config", type=pathlib.Path, default=DEFAULT_CONFIG)
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    input_size = int(cfg["input_size"])
    max_faces = int(cfg["max_faces"])
    n_rep = int(cfg["export"]["representative_samples"])
    max_mb = float(cfg["export"]["max_int8_size_mb"])

    if not args.checkpoint.exists():
        raise FileNotFoundError(f"Checkpoint not found: {args.checkpoint}")

    # Guard against accidentally exporting a defective Experiment 1 checkpoint under Experiment 2 config
    sibling_state = args.checkpoint.parent / "training_state.json"
    if sibling_state.exists():
        st = json.loads(sibling_state.read_text(encoding="utf-8"))
        prev_pp = (st.get("config") or {}).get("include_preprocessing", True)
        cur_pp = cfg.get("include_preprocessing", False)
        if bool(prev_pp) != bool(cur_pp):
            raise RuntimeError(
                f"Refusing to export mismatched preprocessing contract: checkpoint include_preprocessing={prev_pp}, "
                f"config include_preprocessing={cur_pp}."
            )

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fp32_path = args.out_dir / cfg["export"]["fp32_filename"]
    int8_path = args.out_dir / cfg["export"]["int8_filename"]

    print(f"Loading best multi-task checkpoint: {args.checkpoint}")
    mt_model = tf.keras.models.load_model(args.checkpoint, compile=False, safe_mode=False)
    orig_inf = extract_android_inference_model(mt_model)

    # Rebuild pure float32 inference graph and verify zero mixed_float16 remnants
    fp32_inf = build_fp32_inference_model_from_multitask(
        mt_model,
        input_size=input_size,
        max_faces=max_faces,
        alpha=float(cfg["alpha"]),
        num_sticker_classes=int(cfg["num_sticker_classes"]),
    )

    # Numerical comparison on deterministic synthetic probe inputs before conversion
    probe_rng = np.random.default_rng(int(cfg["seed"]))
    probes = probe_rng.uniform(0.0, 255.0, size=(4, input_size, input_size, 3)).astype(np.float32)
    parity_max_diff = _check_numeric_parity(orig_inf, fp32_inf, probes, tol=1e-2)
    print(f"[PARITY OK] Pure FP32 vs serialized model max_abs_diff={parity_max_diff:.6f}")

    # 1. Pure FP32 export (verify zero fp16 tensors remain inside TFLite flatbuffer)
    c_fp32 = tf.lite.TFLiteConverter.from_keras_model(fp32_inf)
    c_fp32.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS]
    fp32_bytes = c_fp32.convert()
    fp32_path.write_bytes(fp32_bytes)
    fp32_info = verify_tflite_contract(
        fp32_path, input_size, max_faces, expect_uint8_in=False, forbid_fp16_tensors=True
    )
    print(f"[FP32 EXPORTED] {fp32_path} ({fp32_info['size_mb']:.2f} MB, fp16_tensors=0)")

    # 2. Domain-balanced INT8 calibration (excludes unlabeled unknown real images!)
    train_records = [r for r in load_manifest_jsonl(args.manifest) if r.split == "train"]
    cal_items = build_balanced_epoch_schedule(train_records, cfg, epoch=0, seed=int(cfg["seed"]), epoch_size=n_rep)
    print(f"Calibrating INT8 with {len(cal_items)} domain-balanced train images (0 unlabeled)")

    def representative_dataset():
        for rec in cal_items:
            arr = load_resized_rgb(args.dataset_root / rec.image_path, input_size)
            yield [arr[None, ...]]

    try:
        c_int8 = tf.lite.TFLiteConverter.from_keras_model(fp32_inf)
        c_int8.optimizations = [tf.lite.Optimize.DEFAULT]
        c_int8.representative_dataset = representative_dataset
        c_int8.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
        c_int8.inference_input_type = tf.uint8
        c_int8.inference_output_type = tf.float32
        int8_bytes = c_int8.convert()
    except Exception as exc:
        raise RuntimeError(
            "INT8 TFLite conversion failed. Inspect unsupported ops or representative dataset shapes; "
            "do NOT deploy a fallback placeholder model. Root error: " + str(exc)
        ) from exc

    int8_path.write_bytes(int8_bytes)
    int8_info = verify_tflite_contract(int8_path, input_size, max_faces, expect_uint8_in=True)
    print(f"[INT8 EXPORTED] {int8_path} ({int8_info['size_mb']:.2f} MB)")
    if int8_info["size_mb"] > max_mb:
        raise RuntimeError(f"INT8 model {int8_info['size_mb']:.2f} MB exceeds {max_mb:.1f} MB cap")

    meta = {
        "model_name": "cubeguide_mbv3_small_keypoints",
        "is_trained": True,
        "exported_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "input_shape": int8_info["input_shape"],
        "input_dtype": "UINT8",
        "color_order": "RGB",
        "output_shape": int8_info["output_shape"],
        "output_dtype": "FLOAT32",
        "slot_layout": ["face_prob", "occlusion_score", "landmark_conf", "x0", "y0", "x1", "y1", "x2", "y2", "x3", "y3"],
        "fp32_rebuild_max_abs_diff": round(parity_max_diff, 6),
        "calibration_samples": len(cal_items),
        "calibration_strategy": "domain_balanced_excluding_unlabeled",
        "fp32": fp32_info,
        "int8": int8_info,
    }
    meta_path = args.out_dir / "model_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {meta_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
