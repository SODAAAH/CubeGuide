# CubeGuide Phase 2 — Google Colab Setup & Staging Guide

Because `ml/` is **not tracked in the public GitHub repository** (`HEAD` is `e5cbb05`, v1.1.0), **Google Drive staging (Option A)** is the default and recommended way to run training in Google Colab without committing raw datasets, unlicensed imagery, or secrets to GitHub.

> **Important Scope Note:** The remediated dataset & pipeline are **`CONDITIONAL GO`** for **synthetic-bootstrapped** training (`0` real 4-corner perspective labels, `0` real hard negatives). Do NOT run full training locally on the Intel Core i7-7700 / Intel HD 630 PC (no CUDA GPU).

---

## Option A — Recommended: Google Drive Staging (No GitHub Push Needed)

### 1. Create the persistent folder in Google Drive
Create this exact folder in your Google Drive root:
```text
MyDrive/CubeGuide_Phase2_ML/
```

### 2. Build a local staging zip of `ml/` (preserves exact `ml/...` layout)
Run in PowerShell from `C:\Users\jahnm\Downloads\cube` to stage a clean archive without disqualified datasets, backups, or secrets:
```powershell
$stage = "$env:TEMP\cubeguide_ml_stage"
if (Test-Path $stage) { Remove-Item $stage -Recurse -Force }
New-Item -ItemType Directory -Force -Path "$stage\ml\data" | Out-Null

foreach ($item in @("config","scripts","tests","dataset_manifest.csv","dataset_statistics.json","MODEL_IO_CONTRACT.md","requirements-colab.txt","train_mobilenetv3_cube_keypoints.py","evaluate_model.py","export_litert.py","CubeGuide_MobileNetV3_Colab_Training.ipynb")) {
  Copy-Item "ml\$item" "$stage\ml\$item" -Recurse -Force
}
Copy-Item "ml\data\unified_manifest.jsonl" "$stage\ml\data\unified_manifest.jsonl" -Force
Copy-Item "ml\data\synthetic_procedural" "$stage\ml\data\synthetic_procedural" -Recurse -Force
Compress-Archive -Path "$stage\ml" -DestinationPath "$env:USERPROFILE\Downloads\cubeguide_ml_bundle.zip" -Force
Remove-Item $stage -Recurse -Force
```
Upload `cubeguide_ml_bundle.zip` to `MyDrive/CubeGuide_Phase2_ML/` (Section 2 unpacks it automatically!), **OR** upload the `ml/` folder directly into `MyDrive/CubeGuide_Phase2_ML/ml/`.

Exact required Drive layout inside `MyDrive/CubeGuide_Phase2_ML/`:
```text
MyDrive/CubeGuide_Phase2_ML/
├── ml/
│   ├── config/mobilenetv3_small_320.json
│   ├── data/
│   │   ├── unified_manifest.jsonl
│   │   └── synthetic_procedural/          # 1,200 cubes + 300 hard negs (verified baseline)
│   ├── scripts/
│   │   ├── acquire_datasets.py
│   │   ├── clean_dedup_convert.py
│   │   ├── generate_synthetic_cubes.py
│   │   ├── build_colab_notebook.py
│   │   └── integrate_trained_model.py
│   ├── dataset_manifest.csv
│   ├── dataset_statistics.json
│   ├── MODEL_IO_CONTRACT.md
│   ├── requirements-colab.txt
│   ├── train_mobilenetv3_cube_keypoints.py
│   ├── evaluate_model.py
│   ├── export_litert.py
│   └── CubeGuide_MobileNetV3_Colab_Training.ipynb
├── dataset_cache/
│   └── raw_downloads/                     # Optional: upload pre-downloaded Tier 1 raw sets to skip re-download
├── checkpoints/                           # Auto-created by Colab (tf_ckpt/, best_model.keras, training_state.json)
└── exports/                               # Auto-created by Colab (FP32 + INT8 .tflite + evaluation_report.*)
```

> **Tip:** Do **not** upload `ml/artifacts/backup_pre_remediation/`, `ml/raw_downloads/kaggle_pedrogazevedo27/`, or `ml/raw_downloads/gh_tik0/` (disqualified sets, excluded from training).

### 3. Open the notebook in Google Colab
1. Open [Google Colab](https://colab.research.google.com/) → **Upload** → select `ml/CubeGuide_MobileNetV3_Colab_Training.ipynb` (or open it directly from `MyDrive/CubeGuide_Phase2_ML/ml/`).
2. **Runtime → Change runtime type → Hardware accelerator: T4 GPU** (or L4/A100).
3. Keep `ALLOW_CPU_SMOKE_TEST = False` in Section 3 (Cell 06) and `USE_GITHUB_CLONE = False` in Section 2 (Cell 04).
4. *(Optional)* Add `ROBOFLOW_API_KEY` under Colab's **Secrets** (key icon) only if you want to pull licensed Roboflow Universe sets; leave blank for the keyless Tier 1 + procedural baseline.
5. Run Cells sequentially (**Sections 1 → 14**).

### 4. What each critical gate verifies automatically inside Colab
- **Section 3 (Cell 06):** Calls `nvidia-smi` + live `/GPU:0` matmul; raises if attached to CPU while `ALLOW_CPU_SMOKE_TEST = False`.
- **Section 5 (Cell 10):** Uses cached `raw_downloads/` if present; if regenerating procedural data, uses exact verified `--num-cubes 1200 --num-negatives 300 --seed 42`.
- **Section 6 (Cell 12):** Calls `verify_dataset_completeness()` (zero missing files on disk) and `--validate-splits --check-near-dups` (zero `group_id`, SHA-256, hex `dHash`, BOP scene, and stem leakage; zero unlabeled images marked negative).
- **Section 8 (Cell 16):** Prints Epoch 0 domain-balanced sampling shares (studio cutouts capped at `16%`, `0` unlabeled images sampled).
- **Section 9 (Cell 18):** Runs `--smoke-test-resume` (saves 2-step `tf.train.Checkpoint`, restores model + `AdamW` iterations=2, runs step 3 and asserts iterations=3).
- **Section 10 (Cell 20):** Trains with native `tf.train.Checkpoint` (`model`, `optimizer`, `LossScaleOptimizer`, `epoch`, `global_step`, `best_val_face_loss`, RNG sidecar). Saves `best_model.keras` strictly by deployed `face_keypoint_slots` `val_face_loss`.
- **Section 12 (Cell 24):** Rebuilds pure `float32` inference graph (zero `fp16` tensors verified), checks numerical parity (`max_abs_diff <= 1e-2`), exports FP32 & domain-balanced calibrated INT8 (`[1,320,320,3] UINT8 -> [1,4,11] FLOAT32`, `< 10 MB`).
- **Section 13 (Cell 26):** Evaluates FP32 & INT8 across all **5 separated slices** (`real_positive_labeled`, `real_unlabeled_excluded`, `synthetic_pbr_positive`, `synthetic_procedural_positive`, `verified_hard_negatives`) plus FP32-vs-INT8 degradation deltas.
- **Section 14 (Cell 28):** Downloads `cubeguide_phase2_colab_bundle.zip` to your PC.

### 5. Resuming after a Colab disconnect
Just reconnect T4 GPU and re-run **Sections 1 → 3 → 5 → 6 → 10**. Section 10 automatically detects `checkpoints/tf_ckpt` + `checkpoints/training_state.json` on Google Drive and restores `model`, `AdamW` momentum/variance, `epoch`, `global_step`, and RNG states.

---

## Option B — Alternative: Authorized Public GitHub Repo
Only after you explicitly authorize committing and pushing `ml/` **code/config/docs only** (never raw images, `raw_downloads/`, `.jks` signing keys, or `ROBOFLOW_API_KEY`):
1. Commit/push `ml/*.py`, `ml/config/`, `ml/scripts/`, `ml/tests/`, `ml/requirements-colab.txt`, `ml/MODEL_IO_CONTRACT.md`, `ml/CubeGuide_MobileNetV3_Colab_Training.ipynb`.
2. In Cell 04, set `USE_GITHUB_CLONE = True`.
3. Note that Colab will still need `dataset_cache/raw_downloads/` on Drive (or run `acquire_datasets.py` in Section 5) plus `synthetic_procedural/` generation (`1,200/300`).

---

## Free Alternative if Colab GPU Quota Is Exhausted
Upload `CubeGuide_MobileNetV3_Colab_Training.ipynb` and the `ml/` bundle to **Kaggle Notebooks** (**Settings → Accelerator → GPU T4 x2**). Section 1 automatically detects `/kaggle/working` and sets `PERSIST_DIR = Path('/kaggle/working/CubeGuide_Phase2_ML')`.
