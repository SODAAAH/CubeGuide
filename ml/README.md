# CubeGuide Phase 2 — ML Pipeline & Google Colab Guide

> **Current Status (`CONDITIONAL GO`):** All dataset remediation, anti-leakage verification, explicit supervision masking, domain-balanced sampling, native `tf.train.Checkpoint` resume logic, pure-FP32 export checks, 5-slice evaluation, and Colab staging docs are **complete and unit-tested locally (`13/13` pytest)**. **Actual GPU model training has NOT been executed yet**, and **`app/src/main/assets/models/` does not exist** — CubeGuide `v1.3.0` runs **Classical Multi-Cue OpenCV + Pyramidal Lucas-Kanade Optical Flow**.
>
> **Honest Scope Disclosure:** All `6,809` 4-corner face labels and all `300` verified hard negatives are **synthetic/procedural** (`0` real-world 4-corner annotations, `0` real-world hard negatives). Do not treat synthetic corner NME as physical-cube accuracy.

---

## Start Here
- **[COLAB_SETUP_GUIDE.md](COLAB_SETUP_GUIDE.md)** — Recommended Google Drive staging (`cubeguide_ml_bundle.zip`) and step-by-step Colab T4 GPU launch guide
- **[DATASET_GO_NO_GO.md](DATASET_GO_NO_GO.md)** — Post-remediation `CONDITIONAL GO` verdict and mandatory disclosures
- **[TRAINING_READINESS_REPORT.md](TRAINING_READINESS_REPORT.md)** — Verified counts, anti-leakage proof, Epoch 0 balanced shares, and 5-slice eval setup
- **[DATASET_DOMAIN_BREAKDOWN.csv](DATASET_DOMAIN_BREAKDOWN.csv)** — Per-source counts, splits, supervision flags, and Epoch 0 sampling shares
- **[PHASE2_REMEDIATION_CHANGELOG.md](PHASE2_REMEDIATION_CHANGELOG.md)** — Summary of Fixes #1–#8 from `NO-GO` to `CONDITIONAL GO`
- **[MODEL_IO_CONTRACT.md](MODEL_IO_CONTRACT.md)** — Unchanged Android contract (`[1,320,320,3] UINT8 RGB -> [1,4,11] FLOAT32`, `< 10 MB`)
- **[dataset_quality_report.md](dataset_quality_report.md)** & **[dataset_license_report.md](dataset_license_report.md)** — Visual QA & license/attribution inventory

## Directory Layout (Code vs Ignored Data)
```text
ml/
├── CubeGuide_MobileNetV3_Colab_Training.ipynb   # Resumable Colab T4 GPU notebook (29 cells, AST-checked)
├── config/mobilenetv3_small_320.json            # Wired sample weights, sampling quotas & loss weights
├── train_mobilenetv3_cube_keypoints.py          # Explicit masks, domain-balanced schedule, tf.train.Checkpoint
├── export_litert.py                             # Pure-FP32 rebuild + parity check + INT8 exporter
├── evaluate_model.py                            # 5-slice FP32 & INT8 evaluator (real vs synthetic separated)
├── dataset_statistics.json                      # 19,485 retained / 8,124 rejected summary
├── requirements-colab.txt                       # Colab-only TensorFlow/GPU dependencies
├── scripts/                                     # acquire, generate_synthetic, clean_dedup_convert, build_notebook, integrate
└── tests/test_ml_pipeline.py                    # 13 pure-Python/NumPy unit tests (no TF/GPU needed)
```
*(Ignored in `.gitignore`: `raw_downloads/` `~6.08 GB`, `data/` `~68 MB`, `dataset_manifest.csv` `~6.66 MB`, `artifacts/` `~23.94 MB`, `checkpoints/`, `runs/`.)*

## Local Tests (No TensorFlow / GPU Needed)
```powershell
python -m pytest ml/tests/test_ml_pipeline.py -v
python ml/train_mobilenetv3_cube_keypoints.py --manifest ml/data/unified_manifest.jsonl --validate-splits --check-near-dups
```

*Do NOT run full training locally on CPU-only PCs (Intel HD 630). Use Google Colab T4 GPU via [COLAB_SETUP_GUIDE.md](COLAB_SETUP_GUIDE.md).*
