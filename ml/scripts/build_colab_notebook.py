#!/usr/bin/env python3
"""Generates the self-contained, resumable Google Colab GPU training notebook (.ipynb)."""

import json
import pathlib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
OUT_NB = REPO_ROOT / "ml" / "CubeGuide_MobileNetV3_Colab_Training.ipynb"


def md(text: str) -> dict:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {"cell_type": "markdown", "metadata": {}, "source": lines}


def code(text: str) -> dict:
    lines = [ln + "\n" for ln in text.strip("\n").splitlines()]
    if lines:
        lines[-1] = lines[-1].rstrip("\n")
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": lines,
    }


CELLS = [
    md("""
# CubeGuide Phase 2 — Custom MobileNetV3-Small Keypoint & Detection Training (Google Colab GPU)

**Independent cloud GPU training notebook** for CubeGuide (`com.cubeguide.app`, `v1.3.0+`).

- **Recommended staging (default)**: Upload the versioned `ml/` bundle (`scripts`, `config`, `data`, `dataset_manifest.csv`) to **Google Drive** (`MyDrive/CubeGuide_Phase2_ML/ml/`). No GitHub push of images/secrets required!
- **Alternative (after user authorizes push)**: Clone `ml/` code/config from public GitHub (`REPO_URL`).
- **Hardware guard**: Requires a real cloud **T4/L4/A100 GPU** for full training (`ALLOW_CPU_SMOKE_TEST = False`).
- **Checkpointing**: Uses native `tf.train.Checkpoint` (model + AdamW momentum/variance + loss scale + epoch + RNG sidecar) saved every epoch to **Google Drive**.
- **Contract**: Unchanged `MODEL_IO_CONTRACT.md` — exports `[1, 320, 320, 3] UINT8 RGB -> [1, 4, 11] FLOAT32` (`face_keypoint_slots`), strictly `< 10 MB`.
- **Honest scope**: All `6,813` 4-corner labels and `300` hard negatives are currently **synthetic** (`0` real 4-corner labels, `0` real hard negatives). This run is **CONDITIONAL GO** for synthetic-bootstrapped training only.
"""),

    md("## 1. Mount Google Drive for Persistent Staging, Checkpoints & Exports"),
    code("""
from pathlib import Path
import os

try:
    from google.colab import drive
    drive.mount('/content/drive')
    PERSIST_DIR = Path('/content/drive/MyDrive/CubeGuide_Phase2_ML')
    IN_COLAB = True
except ImportError:
    PERSIST_DIR = Path('/kaggle/working/CubeGuide_Phase2_ML') if Path('/kaggle/working').exists() else Path('./colab_persist')
    IN_COLAB = False

CKPT_DIR = PERSIST_DIR / 'checkpoints'
EXPORT_DIR = PERSIST_DIR / 'exports'
CACHE_DIR = PERSIST_DIR / 'dataset_cache'
for d in (PERSIST_DIR, CKPT_DIR, EXPORT_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)
print(f"IN_COLAB={IN_COLAB} | PERSIST_DIR={PERSIST_DIR}")
"""),

    md("## 2. Load ML Package (Option A: Google Drive Preferred / Option B: Authorized GitHub Clone)"),
    code("""
import shutil, subprocess, sys, platform

WORKDIR = Path("/content/CubeGuide") if IN_COLAB else Path.cwd()
WORKDIR.mkdir(parents=True, exist_ok=True)

# Option A (Preferred): Versioned ml/ package uploaded to Google Drive (no GitHub push needed)
USE_GITHUB_CLONE = False
REPO_URL = "https://github.com/SODAAAH/CubeGuide.git"

drive_ml = PERSIST_DIR / "ml"
drive_zip = PERSIST_DIR / "cubeguide_ml_bundle.zip"
if not (WORKDIR / "ml" / "train_mobilenetv3_cube_keypoints.py").exists():
    if (drive_ml / "train_mobilenetv3_cube_keypoints.py").exists():
        shutil.copytree(drive_ml, WORKDIR / "ml", dirs_exist_ok=True)
        print(f"Loaded ml/ package from Google Drive: {drive_ml}")
    elif drive_zip.exists():
        shutil.unpack_archive(str(drive_zip), str(WORKDIR))
        print(f"Unpacked ml/ bundle from Google Drive: {drive_zip}")
    elif USE_GITHUB_CLONE:
        subprocess.run(["git", "clone", "--depth", "1", REPO_URL, str(WORKDIR)], check=True)
        print(f"Cloned ml/ from {REPO_URL}")
    else:
        raise FileNotFoundError(
            "ML package not found! Upload ml/ (or cubeguide_ml_bundle.zip) to "
            f"{PERSIST_DIR} — see ml/COLAB_SETUP_GUIDE.md for exact upload instructions."
        )

%cd {WORKDIR}
!pip install -q -r ml/requirements-colab.txt

import tensorflow as tf, numpy as np, PIL
print(f"Python={sys.version.split()[0]} | OS={platform.platform()} | TF={tf.__version__} | NumPy={np.__version__} | PIL={PIL.__version__}")
"""),

    md("## 3. GPU Hardware Detection & Framework Verification (Strict Honesty Guard)"),
    code("""
import subprocess, sys
sys.path.insert(0, str(Path("ml").resolve()))
from train_mobilenetv3_cube_keypoints import detect_and_verify_accelerator

# Keep False for real training. Set True ONLY for <=2-epoch pipeline wiring smoke tests.
ALLOW_CPU_SMOKE_TEST = False

try:
    print(subprocess.check_output(["nvidia-smi"], text=True, timeout=10))
except Exception:
    print("nvidia-smi unavailable")

ACCEL_INFO = detect_and_verify_accelerator(allow_cpu_smoke_test=ALLOW_CPU_SMOKE_TEST)
print("Verified accelerator:", ACCEL_INFO)
"""),

    md("## 4. Optional Roboflow API Key (Colab Secrets — Zero Bypass)"),
    code("""
try:
    from google.colab import userdata
    rf_key = userdata.get('ROBOFLOW_API_KEY')
    if rf_key:
        os.environ['ROBOFLOW_API_KEY'] = rf_key
        print("ROBOFLOW_API_KEY loaded from Colab Secrets.")
    else:
        print("ROBOFLOW_API_KEY not set — Tier 1 keyless datasets + procedural synthetic cubes only.")
except Exception:
    print("No Colab secret configured — proceeding with keyless Tier 1 datasets.")
"""),

    md("## 5. Restore Cached Datasets or Acquire Verified Sources (1,200 Cubes / 300 Hard Negs)"),
    code("""
# Set INCLUDE_HF_PBR = True to also download the optional 15.46 GB Apache-2.0 synthetic PBR archive.
INCLUDE_HF_PBR = False

cached_raw = CACHE_DIR / "raw_downloads"
local_raw = Path("ml/raw_downloads")
if cached_raw.exists() and not local_raw.exists():
    os.symlink(cached_raw, local_raw)
    print(f"Linked cached raw downloads from {cached_raw}")

# Reuse staged unified manifest if already uploaded; otherwise re-acquire keyless Tier 1 sources
if not (local_raw.exists() and any(local_raw.iterdir())):
    import subprocess, sys
    acq_cmd = [sys.executable, "ml/scripts/acquire_datasets.py"]
    if INCLUDE_HF_PBR:
        acq_cmd.append("--include-hf-pbr")
    subprocess.run(acq_cmd, check=True)
else:
    print("Reusing existing ml/raw_downloads/ cache.")

# Keep procedural counts strictly synced to verified local baseline (1,200 cubes + 300 hard negatives)
SYN_MANIFEST = Path("ml/data/synthetic_procedural/synthetic_manifest.jsonl")
if not SYN_MANIFEST.exists():
    import subprocess, sys
    subprocess.run([sys.executable, "ml/scripts/generate_synthetic_cubes.py", "--num-cubes", "1200", "--num-negatives", "300", "--seed", "42"], check=True)
else:
    print(f"Reusing existing synthetic dataset: {SYN_MANIFEST}")
"""),

    md("## 6. Regenerate (if needed), Strict Anti-Leakage Check & Dataset Completeness Pre-Flight"),
    code("""
import json, subprocess, sys
from train_mobilenetv3_cube_keypoints import load_manifest_jsonl, verify_dataset_completeness, validate_manifest_integrity

MANIFEST_PATH = Path("ml/data/unified_manifest.jsonl")
if not MANIFEST_PATH.exists():
    subprocess.run([sys.executable, "ml/scripts/clean_dedup_convert.py"], check=True)

# Fail loudly if ANY image file, annotation, negative flag, BOP scene, or stem check fails!
verify_dataset_completeness(MANIFEST_PATH, Path("."))
subprocess.run([sys.executable, "ml/train_mobilenetv3_cube_keypoints.py", "--manifest", "ml/data/unified_manifest.jsonl", "--validate-splits", "--check-near-dups"], check=True)

stats = json.loads(Path("ml/dataset_statistics.json").read_text())
print(json.dumps(stats["summary"], indent=2))
"""),

    md("## 7. Visual QA — Inspect Contact Sheets Before Training"),
    code("""
import matplotlib.pyplot as plt
from PIL import Image

cs_dir = Path("ml/artifacts/contact_sheets")
for sheet in sorted(cs_dir.glob("*.jpg")):
    print(f"=== {sheet.name} ===")
    im = Image.open(sheet)
    plt.figure(figsize=(12, 8))
    plt.imshow(im)
    plt.axis("off")
    plt.title(sheet.name)
    plt.show()
"""),

    md("## 8. Domain-Balanced Sampling & Augmentation Sanity Check"),
    code("""
import random, numpy as np
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon
from train_mobilenetv3_cube_keypoints import (
    augment_image_and_targets,
    build_balanced_epoch_schedule,
    load_manifest_jsonl,
    load_resized_rgb,
    summarize_epoch_distribution,
)

cfg = json.loads(Path("ml/config/mobilenetv3_small_320.json").read_text())
train_recs = [r for r in load_manifest_jsonl(Path("ml/data/unified_manifest.jsonl")) if r.split == "train"]
ep0 = build_balanced_epoch_schedule(train_recs, cfg, epoch=0, seed=cfg["seed"])
print("Epoch 0 domain-balanced schedule summary:")
print(json.dumps(summarize_epoch_distribution(ep0, cfg), indent=2))

corner_recs = [r for r in ep0 if r.has_face_corners][:8]
rng = random.Random(42)
np_rng = np.random.default_rng(42)
fig, axes = plt.subplots(2, 4, figsize=(14, 7))
for ax, rec in zip(axes.ravel(), corner_recs):
    arr = load_resized_rgb(Path(".") / rec.image_path, cfg["input_size"])
    aug_arr, aug_faces, _ = augment_image_and_targets(arr, rec.faces, rec.cube_bbox_norm, cfg["augmentation"], rng, np_rng)
    ax.imshow(aug_arr.astype(np.uint8))
    for fa in aug_faces:
        pts = [(x * cfg["input_size"], y * cfg["input_size"]) for x, y in fa.corners_norm]
        ax.add_patch(Polygon(pts, closed=True, fill=False, edgecolor="#00E5FF", linewidth=2))
    ax.set_title(f"{rec.domain} ({len(aug_faces)}f)")
    ax.axis("off")
plt.tight_layout()
plt.show()
"""),

    md("## 9. Build Model & Verify Checkpoint Save/Resume Smoke Test"),
    code("""
from train_mobilenetv3_cube_keypoints import build_cubeguide_multitask_model, extract_android_inference_model

mt_model = build_cubeguide_multitask_model(
    input_size=cfg["input_size"],
    max_faces=cfg["max_faces"],
    alpha=cfg["alpha"],
    num_sticker_classes=cfg["num_sticker_classes"],
)
inf_model = extract_android_inference_model(mt_model)
print(f"Multi-task params: {mt_model.count_params():,}")
print(f"Android inference params (face_keypoint_slots only): {inf_model.count_params():,}")
print("Android output shape:", inf_model.output_shape)

# Quick 2-step checkpoint/optimizer-iterations resume test before launching full training
!python ml/train_mobilenetv3_cube_keypoints.py \\
    --manifest ml/data/unified_manifest.jsonl \\
    --dataset-root . \\
    --config ml/config/mobilenetv3_small_320.json \\
    --checkpoint-dir /tmp/cubeguide_resume_smoke \\
    --smoke-test-resume --allow-cpu-smoke-test
"""),

    md("## 10. Resumable GPU Training (Deployed-Head Selection + Native TF Checkpoint)"),
    code("""
EPOCHS = 2 if (ALLOW_CPU_SMOKE_TEST and ACCEL_INFO["gpu_count"] == 0) else cfg["epochs"]
BATCH_SIZE = cfg["batch_size"]

extra_flag = "--allow-cpu-smoke-test" if (ALLOW_CPU_SMOKE_TEST and ACCEL_INFO["gpu_count"] == 0) else ""
!python ml/train_mobilenetv3_cube_keypoints.py \\
    --manifest ml/data/unified_manifest.jsonl \\
    --dataset-root . \\
    --config ml/config/mobilenetv3_small_320.json \\
    --checkpoint-dir "{CKPT_DIR}" \\
    --train --epochs {EPOCHS} --batch-size {BATCH_SIZE} {extra_flag}
"""),

    md("## 11. Plot Deployed-Head & Multi-Task Training Curves"),
    code("""
state_file = CKPT_DIR / "training_state.json"
if state_file.exists():
    st = json.loads(state_file.read_text())
    hist = st.get("history", [])
    ep = [h["epoch"] for h in hist]
    plt.figure(figsize=(10, 4.5))
    plt.plot(ep, [h["val_face_loss"] for h in hist], label="Val Face Loss (selection metric)")
    plt.plot(ep, [h["train_loss"] for h in hist], label="Train Total Loss", alpha=0.6)
    plt.plot(ep, [h["val_total_loss"] for h in hist], label="Val Total Loss", alpha=0.6)
    plt.xlabel("Epoch"); plt.ylabel("Loss")
    plt.title(f"CubeGuide MobileNetV3-Small ({st.get('accelerator', {}).get('gpu_model', 'CPU')})")
    plt.legend(); plt.grid(True, alpha=0.3)
    plt.savefig(EXPORT_DIR / "training_curves.png", dpi=140, bbox_inches="tight")
    plt.show()
else:
    print("No training_state.json found yet.")
"""),

    md("## 12. Export Pure FP32 & Full-Integer INT8 LiteRT (Strict Parity & Contract Check)"),
    code("""
BEST_CKPT = CKPT_DIR / "best_model.keras"
assert BEST_CKPT.exists(), "best_model.keras not found — run training cell first!"

!python ml/export_litert.py \\
    --checkpoint "{BEST_CKPT}" \\
    --manifest ml/data/unified_manifest.jsonl \\
    --dataset-root . \\
    --out-dir "{EXPORT_DIR}" \\
    --config ml/config/mobilenetv3_small_320.json

print(json.dumps(json.loads((EXPORT_DIR / "model_metadata.json").read_text()), indent=2))
"""),

    md("## 13. Held-Out Test Evaluation (5 Strictly Separated Slices — FP32 & INT8)"),
    code("""
FP32_MODEL = EXPORT_DIR / cfg["export"]["fp32_filename"]
INT8_MODEL = EXPORT_DIR / cfg["export"]["int8_filename"]

!python ml/evaluate_model.py \\
    --manifest ml/data/unified_manifest.jsonl \\
    --dataset-root . \\
    --fp32 "{FP32_MODEL}" \\
    --int8 "{INT8_MODEL}" \\
    --out-dir "{EXPORT_DIR}"

print((EXPORT_DIR / "evaluation_report.md").read_text())
"""),

    md("## 14. Bundle Export Artifacts for CubeGuide Android Integration"),
    code("""
import shutil

bundle_zip = PERSIST_DIR / "cubeguide_phase2_colab_bundle.zip"
stage = Path("/tmp/cubeguide_bundle")
if stage.exists():
    shutil.rmtree(stage)
stage.mkdir(parents=True)

for fn in [
    cfg["export"]["fp32_filename"],
    cfg["export"]["int8_filename"],
    "model_metadata.json",
    "evaluation_report.json",
    "evaluation_report.md",
    "training_curves.png",
]:
    p = EXPORT_DIR / fn
    if p.exists():
        shutil.copy2(p, stage / fn)

shutil.make_archive(str(bundle_zip.with_suffix("")), "zip", stage)
print(f"Exported bundle: {bundle_zip} ({bundle_zip.stat().st_size / (1024*1024):.2f} MB)")

if IN_COLAB:
    from google.colab import files
    files.download(str(bundle_zip))
"""),
]

notebook = {
    "nbformat": 4,
    "nbformat_minor": 5,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11"},
        "accelerator": "GPU",
        "colab": {"name": "CubeGuide_MobileNetV3_Colab_Training.ipynb", "provenance": []},
    },
    "cells": CELLS,
}

OUT_NB.write_text(json.dumps(notebook, indent=1), encoding="utf-8")
print(f"Wrote {OUT_NB} ({len(CELLS)} cells)")
