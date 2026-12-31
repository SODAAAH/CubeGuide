# CubeGuide Experiment 2 — Integration & Root-Cause Report

**Date (UTC):** `2026-12-31`  
**Skills verified & invoked:** `systematic-debugging`, `test-driven-development`, `verification-before-completion`  
**Local PC environment:** Python `3.14.4` (`numpy 2.5.4`, `PIL 12.3.0`, `pytest 9.2.0`; **no TensorFlow/Keras/GPU locally** — TensorFlow `2.22.0` / Keras `3.15.1` / Tesla T4 checks execute in Google Colab)  
**Experiment 1 preservation:** `ml/config/mobilenetv3_small_320.json` and all Experiment 1 artifacts remain **untouched**. Zero training runs launched, zero commits/pushes, zero Android/release changes.

---

## 1. Root-Cause Report (Double Normalization Was NOT the Only Defect!)

| ID | Defect | Verified Evidence & Root Cause | Fix Applied |
| :--- | :--- | :--- | :--- |
| **EXP2-1** | **Double normalization (primary Experiment 1 defect)** | `train_mobilenetv3_cube_keypoints.py` fed external `Rescaling(1/127.5, offset=-1.0)` into `MobileNetV3Small(..., include_preprocessing=True [Keras default])`, squashing inputs into a near-constant band around `-1.0`. | Set `include_preprocessing=False` explicitly inside `build_cubeguide_multitask_model(..., include_preprocessing=False, freeze_backbone=False)`, added `verify_model_preprocessing_contract(model, 320)` asserting exactly `["norm_minus1_1"]` and `[-1, 1]` range. |
| **EXP2-2** | **Validation face-slot matching bug** | Validation previously compared every ground-truth face against `max(pf_np[bi], key=lambda s: s[0])` (the same highest-confidence slot for all faces). Note: this distorted reported `val_corner_nme_synthetic`, **not** `val_loss` deterioration. | Added `match_validation_face_slots(pred_slots, gt_faces, max_faces=4)` matching each GT face strictly to its own target slot index `s` using the exact same `sort_faces_deterministically()` order as `encode_batch_targets_with_masks()`. Also logs `val_corner_nme_by_face_count` (`1f`/`2f`/`3f`/`4f`). |
| **EXP2-3** | **965 non-square aspect-ratio cyclic corner discontinuities** | `clean_dedup_convert.py` chose top-left corner `0` using pixel-space `x+y` on `640×480` frames, while `augment_image_and_targets()` re-ordered flipped faces using normalized `[0,1]` `x+y`. On **`964` `hf_liujingyuan_test` + `1` `synthetic_procedural`** faces, unflipped and flipped views disagreed by one cyclic vertex shift under non-rotation-invariant `l_corners`. | Added canonical `order_face_corners_cw_tl_norm(pts)` applied uniformly to unflipped targets, flipped targets, target encoding, and validation (`REORDER_IDEMPOTENCY_FAIL=0` across all `14,936` faces). |
| **EXP2-4** | **2,125 shared-`corners_norm[0]` face-slot sorting ties** | Adjacent visible faces share corner 0 (`2,000` `hf_liujingyuan_test` + `125` `synthetic_procedural` = **`2,125 / 6,809` images, 31.2%**). Sorting only by `(y0, x0)` produced order-dependent slot swaps. | `sort_faces_deterministically()` sorts by `(y0, x0, cy, cx)` using centroid `(cy, cx)` as tie-breaker (`TIE_UNSTABLE=0` on all multi-face records). |
| **EXP2-5** | **Horizontal-flip `stickers_9` corruption** | `augment_image_and_targets()` mirrored images left↔right (`arr[:, ::-1, :]`) and flipped `corners_norm`/`cube_bbox`, but passed `fa.stickers_9` unchanged into the auxiliary `sticker_logits` head (~50% of training batches). | With `mask_stickers_on_horizontal_flip=true` (default), horizontally flipped faces clear `stickers_9=[]` so `m_stickers=0` instead of supervising inverted color grids. |
| **EXP2-6** | **Blind `LossScaleOptimizer` skipped updates & coarse loss logging** | `step_var.assign_add(1)` ran even when `LossScaleOptimizer` skipped non-finite updates; individual loss components, gradient norms, and loss-scale changes were not recorded. | Added `OptimizerUpdateTracker` (checks `base_opt.iterations` before/after to distinguish `attempted_batches`, `applied_updates`, and `skipped_updates`), `_compute_grad_norm_and_finiteness()`, per-component train/val logging, and `diagnostics_report.json`. |
| **EXP2-7** | **Experiment 1 resume/export contamination risk** | No guard prevented accidentally resuming Experiment 1 `best_model.keras` / `ckpt-12` / `ckpt-13` under Experiment 2 preprocessing. | Added `validate_resume_compatibility()` (refuses mismatched `experiment_name` or `include_preprocessing`), plus a missing-`training_state.json` refusal and sibling-state check in `export_litert.py`. |

### Additional Data & Preprocessing Checks Passed
- `total=19,485`, `bad_bb=0`, `bad_neg=0`, `bad_corner_bounds=0`, `bad_cw=0`, `flipped_bad_cw=0`, `flipped_bad_bounds=0`, `max_faces_exceeded=0`, `sticker_bad_len=0`.
- `load_resized_rgb` yields `float32` in `[0, 255]` identically across train and val (`real: 0–255`, `synthetic_pbr: 0–253`, `synthetic_procedural: 0–217`).
- Explicit `is_negative`, `m_cube_cls`, `m_face_cls` supervision masks remain intact (`693` unlabeled real images excluded from sampling and negative loss).

---

## 2. Modified & Created Files
- Modified: [train_mobilenetv3_cube_keypoints.py](file:///c:/Users/jahnm/Downloads/cube/ml/train_mobilenetv3_cube_keypoints.py)
- Modified: [export_litert.py](file:///c:/Users/jahnm/Downloads/cube/ml/export_litert.py)
- Modified: [test_ml_pipeline.py](file:///c:/Users/jahnm/Downloads/cube/ml/tests/test_ml_pipeline.py)
- Created: [mobilenetv3_small_320_exp2.json](file:///c:/Users/jahnm/Downloads/cube/ml/config/mobilenetv3_small_320_exp2.json)
- Created: [EXPERIMENT_2_REPORT.md](file:///c:/Users/jahnm/Downloads/cube/ml/EXPERIMENT_2_REPORT.md)
- Untouched (Experiment 1 preserved): `ml/config/mobilenetv3_small_320.json` (`epochs: 60`, legacy config).

---

## 3. Experiment 2 Configuration & Isolation
From `ml/config/mobilenetv3_small_320_exp2.json`:
- `experiment_name`: `"cubeguide_mbv3_small_320_exp2"`
- `preprocessing_contract`: `"single_external_rescaling_minus1_1_include_preprocessing_false"`
- `include_preprocessing`: `false`
- `freeze_backbone`: `true` (Stage 1 controlled run; fresh `weights="imagenet"`)
- `checkpoint_subdir`: `"checkpoints_exp2"` (separate from `checkpoints/`)
- `export_subdir`: `"exports_exp2"` (separate from `exports/`)
- `epochs`: **`5`** *(controlled run — NOT 60!)*
- `augmentation.mask_stickers_on_horizontal_flip`: `true`
- Output heads unchanged: `face_keypoint_slots [B,4,11]`, `cube_bbox [B,5]`, `sticker_logits [B,4,9,7]`.

---

## 4. Verification Results (Local Pure-Python/NumPy vs Pending Colab TF/GPU)

### Verified Locally (Fresh Runs)
- `python -m pytest ml/tests/test_ml_pipeline.py -v` → **`18 passed in 0.57s`** (after confirming all 5 new `TestExperiment2Fixes` tests failed first):
  - `test_val_slot_matching_1_2_3_4_faces_uses_sorted_slot_index`: verifies 1, 2, 3, and 4 faces match their own slot index (corrupting slot 0 leaves slots `1..n-1` at `0.0` error).
  - `test_shared_corner0_tie_break_and_flip_corner_and_sticker_safety`: verifies order-independent centroid tie-breaking, normalized TL idempotency, and horizontal flip clearing `stickers_9=[]`.
  - `test_preprocessing_and_freeze_backbone_contract_in_source`: verifies `include_preprocessing=False` default, single `Rescaling(scale=1.0 / 127.5, offset=-1.0`, and `backbone.trainable = not freeze_backbone`.
  - `test_loss_components_and_optimizer_update_tracking`: verifies all 10 finite loss dict keys and `OptimizerUpdateTracker` separating `attempted=3`, `applied=2`, `skipped=1`, `non_finite_grad_batches=1`, `loss_scale_changes=1`.
  - `test_exp2_isolation_and_exp1_resume_guard`: verifies Exp 1 vs Exp 2 isolation and `RuntimeError` when attempting to resume Exp 1 state inside Exp 2.
- `python -m py_compile ml/train_mobilenetv3_cube_keypoints.py ml/export_litert.py ml/evaluate_model.py` → **`PY_COMPILE_EXIT=0`**.
- Manifest consistency check across `19,485` records → **`REORDER_IDEMPOTENCY_FAIL=0`**, **`TIE_UNSTABLE=0`**.

### Not Executed Locally (Requires TensorFlow 2.22 / Tesla T4 in Google Colab)
- `build_cubeguide_multitask_model` live TensorFlow forward/backward pass, `516,509` trainable-parameter check, `verify_model_preprocessing_contract`, `LossScaleOptimizer` live step check, and controlled 5-epoch Experiment 2 training.

---

## 5. Exact Google Drive Sync & Controlled Colab Run Instructions

1. **Copy the 3 updated/new ML files into Google Drive** (overwrite **only** these scripts/config — do **NOT** delete `MyDrive/CubeGuide_Phase2_ML/checkpoints/` containing Experiment 1!):
   - Local `ml\train_mobilenetv3_cube_keypoints.py` → `MyDrive/CubeGuide_Phase2_ML/ml/train_mobilenetv3_cube_keypoints.py`
   - Local `ml\export_litert.py` → `MyDrive/CubeGuide_Phase2_ML/ml/export_litert.py`
   - Local `ml\config\mobilenetv3_small_320_exp2.json` → `MyDrive/CubeGuide_Phase2_ML/ml/config/mobilenetv3_small_320_exp2.json`
   *(Optional: also copy `ml\tests\test_ml_pipeline.py`.)*

2. **In Google Colab (T4 GPU runtime), copy updated `ml/` into `/content/CubeGuide/ml/`** and run the **preflight diagnostic first** (1 forward + backward batch, fresh ImageNet weights, zero resume):
   ```python
   import shutil
   shutil.copytree('/content/drive/MyDrive/CubeGuide_Phase2_ML/ml', '/content/CubeGuide/ml', dirs_exist_ok=True)
   %cd /content/CubeGuide

   # 1. Verify pure-Python regression suite on Colab
   !python -m pytest ml/tests/test_ml_pipeline.py -q

   # 2. Verify single normalization, [-1,1] range, shapes, trainable params, finite losses/grads, 1 applied AdamW update
   !python ml/train_mobilenetv3_cube_keypoints.py \
       --manifest ml/data/unified_manifest.jsonl \
       --dataset-root . \
       --config ml/config/mobilenetv3_small_320_exp2.json \
       --diagnose-preflight
   ```

3. **Run the small controlled 5-epoch Experiment 2 training (isolated in `checkpoints_exp2/`, `--fresh`):**
   ```python
   !python ml/train_mobilenetv3_cube_keypoints.py \
       --manifest ml/data/unified_manifest.jsonl \
       --dataset-root . \
       --config ml/config/mobilenetv3_small_320_exp2.json \
       --checkpoint-dir /content/drive/MyDrive/CubeGuide_Phase2_ML/checkpoints_exp2 \
       --train --epochs 5 --fresh
   ```
   Inspect `checkpoints_exp2/diagnostics_report.json` and `checkpoints_exp2/training_state.json` (confirm `skipped_updates` is low, `val_face_loss` and per-component losses decrease cleanly, and `val_corner_nme_by_face_count` behaves sensibly) **before** deciding on any longer run or backbone unfreezing.
