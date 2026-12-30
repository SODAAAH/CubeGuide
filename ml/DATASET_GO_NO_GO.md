# CubeGuide Phase 2 — Dataset Go / No-Go Gate Decision (Post-Remediation)

**Audit Date (UTC):** `2026-12-30`  
**Decision:** **`CONDITIONAL GO`** *(safe for a **synthetic-bootstrapped** Google Colab GPU training experiment — **NOT** cleared for claiming verified real-world 4-corner landmark accuracy or real-world hard-negative FP rate)*  
**Pre-Remediation Verdict:** `NO-GO` (all 8 pipeline/data-integrity blockers fixed; see [`PHASE2_REMEDIATION_CHANGELOG.md`](PHASE2_REMEDIATION_CHANGELOG.md))  
**Supporting Docs:** [`TRAINING_READINESS_REPORT.md`](TRAINING_READINESS_REPORT.md) · [`DATASET_DOMAIN_BREAKDOWN.csv`](DATASET_DOMAIN_BREAKDOWN.csv) · [`COLAB_SETUP_GUIDE.md`](COLAB_SETUP_GUIDE.md)

---

## Executive Remediation Gate Summary

| Audit Gate | Previous | Current | Verified Evidence |
| :--- | :---: | :---: | :--- |
| **1. Real vs Synthetic Inventory** | WARN | **PASS (Disclosed)** | `19,485` retained (`0` missing): `2,379` real ITW (`1,686` bbox, `693` `unlabeled_unknown`, `0` 4-corner), `9,997` studio cutouts, `5,609` synthetic PBR, `1,200` procedural cubes, `300` procedural hard negs (`0` real hard negs). |
| **2. Supervision, Weights & Balance** | FAIL | **PASS** | Explicit `is_negative`, `has_cube_supervision`, `has_face_supervision` masks verified by pure-NumPy loss tests (`0.0` loss on unlabeled real photos). Balanced Epoch 0 caps cutouts at `16.0%`, excludes `100%` of unlabeled unknowns, wires all `mobilenetv3_small_320.json` keys. |
| **3. Test-Set Integrity & Evaluation** | FAIL | **PASS** | `group_leaks=0`, `sha256_leaks=0`, `hex_dhash_leaks=0`, `bop_scene_leaks=0` (`000059` val=978 / `000060` test=885), `stem_leaks=0` (`IMG_1449_png`/`1453`/`1457` all in `test`). `evaluate_model.py` runs FP32 & INT8 across 5 disjoint slices (`real_positive_labeled=285`, `real_unlabeled_excluded=117`, `pbr=885`, `procedural=240`, `verified_hard_neg=50`). |
| **4. Model-Task Supervision** | WARN | **CONDITIONAL** | **`100%` of `6,809` 4-corner, `stickers_9`, and occlusion labels are synthetic.** Real bbox-only images (`1,686` ITW + `9,997` cutout) supervise the shared backbone via auxiliary `cube_bbox` only. Do **NOT** claim physical-cube 4-corner NME until real 4-corner test images are labeled. |
| **5. Colab, Resume & Export Safety** | FAIL | **CONDITIONAL** | Google Drive staging path implemented + documented (`COLAB_SETUP_GUIDE.md`), Cell 10 synced to `1,200/300`, completeness pre-flight added, native `tf.train.Checkpoint` + `LossScaleOptimizer` + RNG state, pure-FP32 rebuild + parity check, `val_face_loss` selection. **Local runtime caveat:** TensorFlow/Keras is not installed on this Python 3.14 Windows PC, so `--smoke-test-resume` and `export_litert.py` run first inside Colab before full training. |

---

## Mandatory Disclosures (Why `CONDITIONAL GO`, Not Full `GO`)

1. **Zero real-world 4-corner perspective annotations (`0 / 2,379`).** Every 4-corner landmark label (`6,809` images / `14,936` faces) is synthetic (`5,609` PBR + `1,200` procedural). Any `corner_nme` produced by Colab reflects **synthetic domain accuracy only** — physical-cube accuracy must be measured separately on newly labeled real phone photos and on-device POCO X6 5G testing.
2. **Zero real-world hard negatives (`0 / 300`).** All `300` `is_negative=true` records are procedural backgrounds. Real hard-negative false-positive rate on cluttered desks/hands/keyboards remains **unmeasured** until real non-cube photos are added.
3. **Runtime TF/TFLite smoke tests pending Colab execution.** On this local PC (Intel HD 630, Python 3.14, no TensorFlow/CUDA), all 13 pure-Python/NumPy unit tests, `py_compile`, and manifest checks passed; the live TensorFlow checkpoint-resume smoke test (Colab Section 9) and FP32/INT8 TFLite export check (Colab Section 12) execute inside Google Colab prior to trusting exported weights.
4. **Noisy upstream subsets disclosed.** `hf_seandavidreed` had `3/13` steep-angle polygon misalignments (used for bbox only, never corners); `wikimedia_commons` (~25–31% non-3×3 noise) is safely excluded as `unlabeled_unknown`.
5. **Cross-split `dHash` note:** `11` monotone flat/striped `synthetic_procedural_neg` backgrounds share degenerate `dHash` values across splits (all have unique `SHA-256`s); `0` positive/real/PBR images share any exact hex `dHash` across splits.

---

## Exact Next Action in Google Colab
1. Follow [`COLAB_SETUP_GUIDE.md`](COLAB_SETUP_GUIDE.md) Option A to stage `ml/` (or `cubeguide_ml_bundle.zip`) into `MyDrive/CubeGuide_Phase2_ML/`.
2. Open [`CubeGuide_MobileNetV3_Colab_Training.ipynb`](CubeGuide_MobileNetV3_Colab_Training.ipynb) in Colab → **Runtime → Change runtime type → T4 GPU**.
3. Run Sections **1 → 9** first to verify GPU matmul, dataset completeness, Epoch 0 balanced shares, and the live **2-step `tf.train.Checkpoint` resume smoke test** (`[RESUME SMOKE TEST PASSED]`), then proceed through Sections **10 → 14**.

## Release Preservation Status
- CubeGuide **`v1.3.0` (`versionCode = 4`)** untouched; `app/src/main/assets/models/` does **not** exist (`ASSETS_MODELS = 0`).
- Verified release outputs intact: `app-arm64-v8a-release.apk` (`11.54 MB`), `app-armeabi-v7a-release.apk` (`9.95 MB`), `app-universal-release.apk` (`59.06 MB`), `app-release.aab` (`61.57 MB`).
