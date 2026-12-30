# CubeGuide Phase 2 — Remediation Changelog

Date (UTC): `2026-12-30`  
Transition: **`NO-GO` → `CONDITIONAL GO`** *(synthetic-bootstrapped training experiment only; `0` real 4-corner annotations, `0` real hard negatives)*  
Pre-remediation derived manifests backed up to `ml/artifacts/backup_pre_remediation/`.

---

## Summary by Blocker Fix

- **FIX 1 — Explicit Supervision Metadata & Loss Masking**
  - Files: `ml/scripts/clean_dedup_convert.py`, `ml/train_mobilenetv3_cube_keypoints.py`, regenerated `ml/data/unified_manifest.jsonl` & `ml/dataset_manifest.csv`, `ml/tests/test_ml_pipeline.py`.
  - Added `is_negative`, `has_cube_supervision`, `has_face_supervision`, `supervision_status` (`full_face_and_bbox` | `bbox_only` | `hard_negative` | `unlabeled_unknown`).
  - Added `encode_batch_targets_with_masks` (9-tuple with independent `m_cube_cls` and `m_face_cls`) and pure-NumPy `compute_masked_losses_np`; kept backward-compatible 7-tuple `encode_batch_targets`.
  - Fixed `l_cube_cls` and `l_face_cls` so missing labels (`693` unlabeled real photos total) yield strictly **0.0** loss instead of being trained as negatives.

- **FIX 2 — Anti-Leakage Grouping & Strict Split Validator**
  - Files: `ml/scripts/clean_dedup_convert.py`, `ml/train_mobilenetv3_cube_keypoints.py`, regenerated manifests & `ml/dataset_statistics.json`, `ml/tests/test_ml_pipeline.py`.
  - Replaced global `dhash_anchors[-400:]` overwrite with `extract_bop_scene_id`, `extract_original_stem`, and Union-Find `assign_anti_leakage_groups`.
  - BOP scenes `000055–000058` (`train`), `000059` (`val=978`), `000060` (`test=885`) strictly separated (`0` leaks).
  - `hf_seandavidreed` base stems atomically bound before within-source `dHash` clustering (`0` split stems; `IMG_1449_png`, `IMG_1453_png`, `IMG_1457_png` all in `test`).
  - Computed real 64-bit hex `dHash` for all `1,500` synthetic procedural images (replaced literal `"synthetic"`).
  - Kept distinct-stem real near-duplicate bursts instead of dropping them (`18,750 → 19,485` retained; `near_duplicate` rejections `1,119 → 384`), grouping them atomically to avoid leakage.
  - Upgraded `--validate-splits` (`validate_manifest_integrity`) to independently check `group_id`, `SHA-256`, hex `dHash`, BOP scene, original stem, negative contradictions, and supervision consistency (disclosing `11` distinct-SHA flat procedural negative monotone `dHash` collisions).

- **FIX 3 — 5-Slice Honest Evaluation Engine**
  - File: `ml/evaluate_model.py`.
  - Separated `test` (`1,577`) into 5 disjoint slices: `real_positive_labeled` (`285`), `real_unlabeled_excluded` (`117`), `synthetic_pbr_positive` (`885`), `synthetic_procedural_positive` (`240`), `verified_hard_negatives` (`50`).
  - Excluded `real_unlabeled_excluded` from all precision/recall/FP metrics; restricted `hard_neg_fp_rate` strictly to `is_negative=true`.
  - Added FP32 evaluation across all 5 slices, unoccluded/occluded/heavy-occluded NME, missed-face rate, and FP32-vs-INT8 degradation deltas. Added pure-NumPy `evaluate_predictions_on_records` + `partition_eval_slices` + `compute_quantization_degradation`.

- **FIX 4 — Domain-Balanced Training & Config Wiring**
  - Files: `ml/config/mobilenetv3_small_320.json`, `ml/train_mobilenetv3_cube_keypoints.py`.
  - Removed unused `face_bbox_envelope_l1` and replaced unused weight keys with wired `sample_weights` and `sampling` config (`studio_cutout_share=0.16`, `real_in_the_wild_share=0.22`, `synthetic_pbr_share=0.42`, `synthetic_procedural_share=0.12`, `hard_negative_share=0.08`, `epoch_size=6400`).
  - Added `build_balanced_epoch_schedule` and `summarize_epoch_distribution`; strictly excludes `unlabeled_unknown` from every epoch.

- **FIX 5 — Reliable Native TF Checkpoint Resumption**
  - File: `ml/train_mobilenetv3_cube_keypoints.py`.
  - Replaced `load_model(..., compile=False)` + fresh `AdamW` with `tf.train.Checkpoint` / `CheckpointManager` (tracks `model`, `optimizer` / `LossScaleOptimizer`, `epoch`, `global_step`, `best_val_face_loss`) plus serialized Python/NumPy RNG states in `training_state.json`.
  - Added `--smoke-test-resume` (2-step save → restore → assert `opt_it=2` → step 3 `opt_it=3`; runs inside Colab Section 9 because TensorFlow is absent locally).

- **FIX 6 — Pure-FP32 Rebuild & Safe INT8 Export**
  - Files: `ml/train_mobilenetv3_cube_keypoints.py`, `ml/export_litert.py`.
  - Added `build_fp32_inference_model_from_multitask` (resets global policy to `float32`, copies trained weights cast to `np.float32`, asserts zero `float16` compute/variable dtypes).
  - Updated `export_litert.py` to verify numerical parity (`max_abs_diff <= 1e-2`), assert zero `float16` tensors inside the FP32 TFLite flatbuffer, check sigmoid `[0, 1]` bounds, calibrate INT8 with domain-balanced non-unlabeled training samples, and fail loudly on conversion errors.

- **FIX 7 — Colab Notebook & Drive Staging Guide**
  - Files: `ml/scripts/build_colab_notebook.py`, regenerated `ml/CubeGuide_MobileNetV3_Colab_Training.ipynb` (`29` cells, AST-verified), new `ml/COLAB_SETUP_GUIDE.md`.
  - Added Option A Google Drive staging (`MyDrive/CubeGuide_Phase2_ML/ml/` or `cubeguide_ml_bundle.zip`) as default since `ml/` is untracked in GitHub; kept Option B GitHub clone gated behind `USE_GITHUB_CLONE = False`.
  - Fixed Cell 10 procedural counts (`1600/400 → 1200/300`), replaced inline `!` shell calls inside `if:` blocks with `subprocess.run`, added `verify_dataset_completeness()` pre-flight, Epoch 0 distribution dump, and `--smoke-test-resume`.

- **FIX 8 — Deployed-Head Selection & Documentation Sync**
  - Selected `best_model.keras` strictly by deployed `face_keypoint_slots` `val_face_loss` (logging `val_corner_nme_synthetic`, `val_hard_neg_fp_rate_procedural`, `val_aux_loss` separately).
  - Removed stale `CoordConv` docstring claim in `ml/train_mobilenetv3_cube_keypoints.py`.
  - Corrected `gh_itsyuimorii` (`95/95` bboxes) vs `kaggle_aryan7004` (`986/988`, `2` unlabeled) attribution in `ml/dataset_quality_report.md`; synced `ml/dataset_license_report.md`, `ml/DATASET_DOMAIN_BREAKDOWN.csv`, `ml/DATASET_GO_NO_GO.md`, and `ml/TRAINING_READINESS_REPORT.md`.

## Untouched Assets
- Zero changes to Android Kotlin, Gradle, Rust solver, `ml/MODEL_IO_CONTRACT.md`, `ml/raw_downloads/`, or `v1.3.0` release APK/AAB files (`ASSETS_MODELS = 0`).
