# CubeGuide Phase 2 — Training Readiness Verification Report (Post-Remediation)

**Updated (UTC):** `2026-12-30`  
**Verdict:** **`CONDITIONAL GO`** *(synthetic-bootstrapped training experiment only; see [`DATASET_GO_NO_GO.md`](DATASET_GO_NO_GO.md))*  
**Backup of Pre-Remediation Derived Manifests:** `ml/artifacts/backup_pre_remediation/` (`dataset_manifest.csv`, `unified_manifest.jsonl`, `dataset_statistics.json`)  
**Model Contract:** [`MODEL_IO_CONTRACT.md`](MODEL_IO_CONTRACT.md) *(unchanged: `[1,320,320,3] UINT8 RGB -> [1,4,11] FLOAT32`)*  
**Local Hardware:** Intel Core i7-7700, Intel HD Graphics 630, 16 GB RAM, Python `3.14.4` (`numpy 2.5.4`, `PIL 12.3.0`, `pytest 9.2.0`; **`tensorflow`, `keras`, `cv2` NOT installed locally**)

---

## 1. Regenerated Dataset Summary (`19,485` Unique Retained / `8,124` Rejected)

| Domain | Sources | Total | Train / Val / Test | Valid Cube BBox | 4-Corner Images (Faces) | `unlabeled_unknown` (`is_negative=false`) | `is_negative=true` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Real in-the-wild** | 6 | **`2,379`** | `1,607 / 370 / 402` | `1,686` (`1,134/267/285`) | **`0`** | **`693`** (`473/103/117`) | **`0`** |
| **2. Black-bg studio cutout** | 1 | **`9,997`** | `9,997 / 0 / 0` | `9,997` (`fg mask`) | **`0`** | `0` | **`0`** |
| **3. Synthetic PBR** | 1 | **`5,609`** | `3,746 / 978 / 885` | `5,609` | `5,609` (`13,196`) | `0` | **`0`** |
| **4. Synthetic procedural** | 1 | **`1,200`** | `760 / 200 / 240` | `1,200` | `1,200` (`1,740`) | `0` | **`0`** |
| **5. Verified hard negatives** | 1 | **`300`** | `200 / 50 / 50` | `0` | `0` | `0` | **`300`** |
| **Total Retained** | 10 | **`19,485`** | **`16,310 / 1,598 / 1,577`** | **`18,492`** | **`6,809` (`14,936`)** | **`693`** | **`300`** |

- **`unlabeled_unknown` breakdown (`693`):** `gh_phonght32` (`393` multi-cube), `wikimedia_commons` (`250`), `kaggle_sank3t` (`48`), `kaggle_aryan7004` (`2`). **`gh_itsyuimorii` = `95/95` valid bboxes (`0` missing).**
- **Occlusion coverage (synthetic only):** `hf_liujingyuan_test` = `2,974` faces `>0`, `1,119 > 0.15`, `440 > 0.45`; `synthetic_procedural` = `420` `>0`, `25 > 0.15`, `0 > 0.45`.
- **Rejections (`8,124`):** `disqualified_2d_diagram_not_photo:kaggle_pedrogazevedo27=6,816`, `disqualified_2x2_cube_not_3x3:gh_tik0=519`, `exact_duplicate=405`, `near_duplicate=384`.

---

## 2. Anti-Leakage & Integrity Verification (`--validate-splits --check-near-dups`)

Executed fresh against regenerated `ml/data/unified_manifest.jsonl`:

| Check | Result | Verified Value |
| :--- | :---: | :--- |
| `missing_files` (`verify_dataset_completeness`) | **PASS** | `0` / `19,485` |
| `group_leaks` | **PASS** | `0` |
| `sha256_leaks` | **PASS** | `0` |
| `hex_dhash_leaks` (all positive/real/PBR/cube records) | **PASS** | `0` (`11` distinct-SHA monotone flat `synthetic_procedural_neg` wall collisions disclosed) |
| `bop_scene_leaks` | **PASS** | `0` (`000055–000058` train, `000059` val=`978`, `000060` test=`885`) |
| `stem_leaks` | **PASS** | `0` (`IMG_1449_png`, `IMG_1453_png`, `IMG_1457_png` all atomically in `test`) |
| `unlabeled_unknown` marked `is_negative=true` | **PASS** | `0` |
| Cross-split `dHash <= 5` same-source real pairs | **PASS** | `0` across all 6 real sources |
| Cross-split `dHash <= 5` disclosed informational pairs | **INFO** | `cross_bop_scene:hf_liujingyuan_test=61` (distinct scenes kept apart by design), `same_source:synthetic_procedural=140`, `same_source:synthetic_procedural_neg=5,368`, `cross_source`=`625` (mostly flat neg walls vs PBR=521) |

---

## 3. Domain-Balanced Sampling Distribution (Epoch 0, `epoch_size=6,400`)

All config keys in `ml/config/mobilenetv3_small_320.json` are wired into `train_mobilenetv3_cube_keypoints.py` (unused `face_bbox_envelope_l1` removed).

| Bucket | Sample Weight | Epoch 0 Count (Raw Share) | `cube_presence_bce` | `cube_bbox_l1` | `face_presence_bce` | `face_corner_wing` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **`studio_cutout`** (`kaggle_bjoernjostein`) | `0.35` | `1,024` (**`16.00%`**) | `4.52%` | `5.00%` | `0.00%` | `0.00%` |
| **`real_in_the_wild`** (labeled only) | `2.0` | `1,408` (**`22.00%`**) | `35.48%` | **`39.29%`** | `0.00%` | `0.00%` |
| **`synthetic_pbr`** (`hf_liujingyuan_test`) | `1.2` | `2,688` (**`42.00%`**) | `40.65%` | `45.00%` | `67.74%` | **`80.77%`** |
| **`synthetic_procedural`** | `1.0` | `768` (**`12.00%`**) | `9.68%` | `10.71%` | `16.13%` | **`19.23%`** |
| **`hard_negative`** (`is_negative=true`) | `1.5` | `512` (**`8.00%`**) | `9.68%` | `0.00%` | **`16.13%`** | `0.00%` |
| **`unlabeled_unknown`** | `0.0` | **`0` (`0.00%`)** | **`0.00%`** | **`0.00%`** | **`0.00%`** | **`0.00%`** |

Justification: Caps single-cube pure-black studio cutouts at `16%` (within the 15–20% target, down from `63.09%`), preserves real-world in-the-wild backbone representation (`39.29%` of `cube_bbox_l1`), concentrates `4-corner` gradient where valid labels exist (`80.77%` PBR + `19.23%` procedural), elevates verified hard negatives to `16.13%` of `face_presence_bce`, and gives `unlabeled_unknown` strictly `0` gradient.

---

## 4. 5-Slice Honest Evaluation Setup (`ml/evaluate_model.py`)

Held-out `test` split (`1,577` images) partitions into 5 disjoint slices evaluated with **both FP32 and INT8**:
1. `real_positive_labeled`: **`285`** (face-union bbox proxy P/R only; `0` real 4-corner labels → NME=`N/A`).
2. `real_unlabeled_excluded`: **`117`** (excluded from all metrics; diagnostic detection rate logged only).
3. `synthetic_pbr_positive`: **`885`** (`face_presence` P/R, `IoU@0.50` recall, missed-face rate, NME unocc/occ/heavy-occ/multiface).
4. `synthetic_procedural_positive`: **`240`** (separated from hard negatives!).
5. `verified_hard_negatives`: **`50`** (`is_negative=true` procedural only).

Auxiliary heads (`cube_bbox`, `sticker_logits`) are stripped at export and never evaluated as deployed heads; no `mAP` is fabricated. FP32-vs-INT8 degradation deltas are computed for every non-excluded slice.

---

## 5. Verification Executed Locally vs Pending in Colab

### Executed & Passed Locally
- `python -m pytest ml/tests/test_ml_pipeline.py -v` → **`13 passed in 0.51s`** (covers original 7 tests + Fix 1 masks/NumPy losses, Fix 2 BOP/stem clustering & strict validator, Fix 3 5-slice eval & quantization delta, Fix 4 balanced sampling & exclusion, Fix 7 Colab notebook `1200/300` & pre-flight check + AST validation of all 29 cells).
- `python -m py_compile ...` across all 6 ML scripts → **`PY_COMPILE_EXIT=0`**.
- `python ml/scripts/clean_dedup_convert.py` → **`exit 0`** (`19,485` retained, `8,124` rejected).
- `python ml/train_mobilenetv3_cube_keypoints.py --manifest ml/data/unified_manifest.jsonl --validate-splits --check-near-dups` → **`ZERO_LEAKAGE_VERIFIED=true`**.
- `verify_dataset_completeness(...)` → **`missing_files: 0`**, all leak counts `0`.
- Release preservation check → `ASSETS_MODELS: 0`; `app-arm64-v8a-release.apk` (`11.54 MB`), `app-armeabi-v7a-release.apk` (`9.95 MB`), `app-universal-release.apk` (`59.06 MB`), `app-release.aab` (`61.57 MB`) untouched.

### Not Executed Locally (Requires TensorFlow — Runs in Google Colab)
- `--smoke-test-resume` (2-step native `tf.train.Checkpoint` save + AdamW `iterations` restore + step 3 verification) → **Colab Section 9**.
- `ml/export_litert.py` (pure-FP32 graph rebuild, zero-`fp16` tensor assertion, numerical parity check, INT8 conversion & size gate) → **Colab Section 12**.
- `ml/evaluate_model.py` live `.tflite` inference → **Colab Section 13**.
- Full GPU training → **Colab Section 10** (do NOT run locally on Intel HD 630).

---

## 6. Next Action
Follow [`COLAB_SETUP_GUIDE.md`](COLAB_SETUP_GUIDE.md) Option A: upload the clean `ml/` bundle to `MyDrive/CubeGuide_Phase2_ML/`, open [`CubeGuide_MobileNetV3_Colab_Training.ipynb`](CubeGuide_MobileNetV3_Colab_Training.ipynb) on **T4 GPU**, and run Sections **1 → 9** (verifying the live TF resume smoke test) before Sections **10 → 14**.
