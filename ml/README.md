# CubeGuide ML Pipeline — Datasets, Training & Model Export

> **Current Status (Bundled FP32 Model Deployed):** Expanded multi-orientation dataset (`22,283` leak-free records across all 8 usable raw datasets + 3D PBR 1f/2f/3f all-6-face renders & confusing hard negatives), Stage-1/Stage-2 CPU-trained MobileNetV3-Small (`candidate_exp4_headcal`), and verified pure-FP32 ONNX export (`3.0e-7` Keras parity, `4.03 MB`) are complete, unit-tested (`23/23` pytest), and bundled into CubeGuide's Android APK at `app/src/main/assets/models/cubeguide_mbv3_small_320_fp32.onnx`.
>
> **Honest Scope Disclosure:** High-precision 4-corner labels come from synthetic 3D PBR & procedural geometry plus `98` derived `hf_seandavidreed` corner candidates (`79` train, `19` diagnostic-only pseudo-val across `7` groups, `0` project test). Real-world physical 4-corner validation still requires real handheld testing; CubeGuide combines the bundled neural detectors with Classical OpenCV 4.12 + CIELAB/CIEDE2000 + Pyramidal LK optical flow.

---

## Key Artifacts & Reports
- **[../SIMULATOR_AND_AI_QA_REPORT.md](../SIMULATOR_AND_AI_QA_REPORT.md)** — Complete Level 1–4 QA report, model comparison tables, export parity, latency, and APK verification
- **[evaluation_exp3_expanded_v2/model_comparison_report.md](evaluation_exp3_expanded_v2/model_comparison_report.md)** — Apples-to-apples comparison of `baseline_exp2_cpu`, `candidate_v1_sdr_1ep`, `candidate_exp3_expanded_v2`, and `candidate_exp4_headcal`
- **[exports_exp3_expanded_v2/model_metadata.json](exports_exp3_expanded_v2/model_metadata.json)** — Exported FP32 ONNX, FP32 TFLite, and reference INT8 TFLite hashes, latency, and parity
- **[data/expanded_dataset_inventory.json](data/expanded_dataset_inventory.json)** — Audit of all 8 usable raw datasets (plus 2 documented disqualified folders) and expanded manifest leak-check proof
- **[MODEL_IO_CONTRACT.md](MODEL_IO_CONTRACT.md)** — Android inference contract (`[1,320,320,3]` RGB `[0..255]` → `[1,4,11]` FLOAT32, single internal `[-1,1]` normalization)
- **[dataset_license_report.md](dataset_license_report.md)** & **[dataset_quality_report.md](dataset_quality_report.md)** — Provenance, licensing, and visual QA

## Reproducible Commands (Windows PowerShell)

```powershell
# 1. Run ML pipeline & expanded-dataset contract unit tests (23 tests)
ml\runs\.venv_ml\Scripts\python.exe -m pytest ml/tests/test_ml_pipeline.py -v

# 2. Regenerate expanded multi-orientation 3D PBR dataset & leak-free manifest
ml\runs\.venv_ml\Scripts\python.exe ml/scripts/generate_expanded_pbr_dataset.py
ml\runs\.venv_ml\Scripts\python.exe ml/scripts/build_expanded_manifest.py

# 3. Validate expanded manifest splits & near-duplicate isolation
ml\runs\.venv_ml\Scripts\python.exe ml/train_mobilenetv3_cube_keypoints.py `
  --manifest ml/data/unified_manifest_expanded_v2.jsonl --validate-splits --check-near-dups

# 4. Train Stage-1 (BN-frozen top-30 unfreeze) & Stage-2 (frozen-backbone head calibration)
$env:OMP_NUM_THREADS="4"; $env:TF_NUM_INTRAOP_THREADS="4"; $env:TF_NUM_INTEROP_THREADS="2"
ml\runs\.venv_ml\Scripts\python.exe ml/train_mobilenetv3_cube_keypoints.py `
  --manifest ml/data/unified_manifest_expanded_v2.jsonl `
  --face-corner-candidates ml/data/derived_candidates/hf_seandavidreed_face_corner_candidates_v1.jsonl `
  --config ml/config/mobilenetv3_small_320_exp3_expanded_v2.json `
  --checkpoint-dir ml/checkpoints_exp3_expanded_v2 `
  --warm-start-model ml/checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras `
  --fresh --train --epochs 4 --allow-cpu-training

ml\runs\.venv_ml\Scripts\python.exe ml/train_mobilenetv3_cube_keypoints.py `
  --manifest ml/data/unified_manifest_expanded_v2.jsonl `
  --face-corner-candidates ml/data/derived_candidates/hf_seandavidreed_face_corner_candidates_v1.jsonl `
  --config ml/config/mobilenetv3_small_320_exp4_headcal.json `
  --checkpoint-dir ml/checkpoints_exp4_headcal `
  --warm-start-model ml/checkpoints_exp3_expanded_v2/best_model.keras `
  --fresh --train --epochs 3 --allow-cpu-training

# 5. Evaluate all models on identical held-out partitions & export selected FP32 model to Android
ml\runs\.venv_ml\Scripts\python.exe ml/scripts/evaluate_and_export_models.py --install-android
```

## Preserved Checkpoints
- `ml/checkpoints_exp2_cpu/best_model.keras` — Original preserved baseline (never overwritten)
- `ml/checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras` — Original preserved 1-epoch warm-start candidate
- `ml/checkpoints_exp3_expanded_v2/best_model.keras` — Stage-1 expanded multi-orientation model
- `ml/checkpoints_exp4_headcal/best_model.keras` — Selected Stage-2 calibrated model bundled into Android APK (FP32 ONNX)
