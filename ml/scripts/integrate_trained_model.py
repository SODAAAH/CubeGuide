#!/usr/bin/env python3
"""
CubeGuide Phase 2 — Safe Post-Training Model Integration Gate
=============================================================

Verifies a Google Colab-exported model bundle before placing the INT8 `.tflite`
weights into `app/src/main/assets/models/cubeguide_mbv3_small_320_int8.tflite`.

Refuses to install:
  - Missing or zero-byte `.tflite` files
  - Models exceeding 10.0 MB
  - Bundles without a real `evaluation_report.json`
  - Models that fail promotion gates (unless `--force` is explicitly passed for lab testing)

Usage:
  python ml/scripts/integrate_trained_model.py --bundle ml/exports/colab_bundle
"""

import argparse
import hashlib
import json
import pathlib
import shutil
import sys

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_TARGET = REPO_ROOT / "app" / "src" / "main" / "assets" / "models" / "cubeguide_mbv3_small_320_int8.tflite"
CONFIG_PATH = REPO_ROOT / "ml" / "config" / "mobilenetv3_small_320.json"


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description="Validate & install trained CubeGuide INT8 LiteRT model")
    parser.add_argument("--bundle", type=pathlib.Path, required=True, help="Directory with exported .tflite + reports")
    parser.add_argument("--target", type=pathlib.Path, default=DEFAULT_TARGET)
    parser.add_argument("--force", action="store_true", help="Override promotion gates (lab testing only)")
    args = parser.parse_args()

    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    gates = cfg["promotion_gates"]

    bundle = args.bundle
    tflite_path = bundle / cfg["export"]["int8_filename"]
    eval_path = bundle / "evaluation_report.json"
    meta_path = bundle / "model_metadata.json"

    errors = []
    if not tflite_path.exists():
        errors.append(f"Missing INT8 model: {tflite_path}")
    if not eval_path.exists():
        errors.append(f"Missing evaluation report: {eval_path}")
    if not meta_path.exists():
        errors.append(f"Missing model metadata: {meta_path}")
    if errors:
        for e in errors:
            print(f"[BLOCK] {e}", file=sys.stderr)
        return 2

    size_mb = tflite_path.stat().st_size / (1024 * 1024)
    if size_mb < 0.05:
        print(f"[BLOCK] Suspiciously small model ({size_mb:.3f} MB) — refusing placeholder weights", file=sys.stderr)
        return 2
    if size_mb > gates["max_int8_size_mb"]:
        print(f"[BLOCK] Model size {size_mb:.2f} MB exceeds {gates['max_int8_size_mb']} MB limit", file=sys.stderr)
        return 2

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if meta.get("is_trained") is not True:
        print("[BLOCK] model_metadata.json does not confirm is_trained=true", file=sys.stderr)
        return 2
    if meta.get("output_shape") != [1, cfg["max_faces"], 11]:
        print(f"[BLOCK] Incompatible output_shape {meta.get('output_shape')} (expected [1, {cfg['max_faces']}, 11])", file=sys.stderr)
        return 2
    in_shape = meta.get("input_shape", [])
    if len(in_shape) != 4 or in_shape[0] != 1 or in_shape[1] != in_shape[2] or in_shape[3] != 3:
        print(f"[BLOCK] Incompatible input_shape {in_shape} (expected [1, S, S, 3])", file=sys.stderr)
        return 2

    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    real_m = ev.get("int8_test_real") or {}
    gate_failures = []
    if real_m.get("num_images", 0) < gates["min_real_test_images"]:
        gate_failures.append(f"real test count {real_m.get('num_images', 0)} < {gates['min_real_test_images']}")
    if real_m.get("cube_precision", 0.0) < gates["min_cube_precision"]:
        gate_failures.append(f"real cube_precision {real_m.get('cube_precision', 0.0):.3f} < {gates['min_cube_precision']}")
    if real_m.get("cube_recall", 0.0) < gates["min_cube_recall"]:
        gate_failures.append(f"real cube_recall {real_m.get('cube_recall', 0.0):.3f} < {gates['min_cube_recall']}")
    if real_m.get("hard_neg_fp_rate", 1.0) > gates["max_hard_neg_fp_rate"]:
        gate_failures.append(f"hard_neg_fp_rate {real_m.get('hard_neg_fp_rate', 1.0):.3f} > {gates['max_hard_neg_fp_rate']}")
    if real_m.get("corner_nme_mean") is not None and real_m["corner_nme_mean"] > gates["max_corner_nme"]:
        gate_failures.append(f"real corner_nme_mean {real_m['corner_nme_mean']:.4f} > {gates['max_corner_nme']}")

    if gate_failures and not args.force:
        print("[BLOCK] Promotion gates failed:", file=sys.stderr)
        for gf in gate_failures:
            print(f"  - {gf}", file=sys.stderr)
        print("Keep Classical OpenCV fallback active or retrain/tune before bundling.", file=sys.stderr)
        return 3

    args.target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(tflite_path, args.target)
    exports_dir = REPO_ROOT / "ml" / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(eval_path, exports_dir / "evaluation_report.json")
    shutil.copy2(meta_path, exports_dir / "model_metadata.json")
    digest = sha256_file(args.target)
    print(f"[INSTALLED] {args.target} ({size_mb:.2f} MB, SHA-256={digest})")
    print("\nNext verification commands (Phase F/G):")
    print("  1. Ensure LiteRT runtime AAR is linked in app/build.gradle.kts (preserving minSdk 21 guard + 16 KB alignment).")
    print("  2. .\\gradlew.bat testDebugUnitTest --no-daemon")
    print("  3. .\\gradlew.bat assembleDebug assembleRelease -PenableAbiSplits=true --no-daemon")
    print("  4. Run connectedDebugAndroidTest on physical POCO X6 5G comparing Classical OpenCV vs Hybrid LiteRT.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
