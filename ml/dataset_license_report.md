# CubeGuide Phase 2 — Dataset License & Attribution Report

**Audit Date (UTC):** `2026-12-30`  
**Commercial Policy:** Only datasets with explicit permissive or Creative Commons commercial-compatible licenses (`CC0`, `Public Domain`, `MIT`, `Apache-2.0`, `CC BY 4.0`, `CC BY-SA 3.0/4.0`) were downloaded. Non-Commercial (`CC BY-NC-*`), `© Original Authors`, and `Unknown`/unlicensed repositories were strictly excluded. Zero login, API key, or HTTP `403` access controls were bypassed.

---

## 1. Tier 1 — Acquired & Verified Permissive Sources

| Source ID | Platform / URL | License | Commercial Use | Acquired UTC | Raw Image Files | Final Retained Unique | Notes / Attribution |
| :--- | :--- | :--- | :---: | :--- | :---: | :---: | :--- |
| **`kaggle_aryan7004`** | [aryan7004/rubiks-cube-face-dataset](https://www.kaggle.com/datasets/aryan7004/rubiks-cube-face-dataset) | **CC0: Public Domain** | Yes | `2026-12-30` | `994` | **`988`** | Real 1920×1080 cluttered-desk stickerless 3×3 photos (`986` valid YOLO bboxes + `2` unlabeled `unlabeled_unknown` with `is_negative=false`). |
| **`kaggle_bjoernjostein`** | [bjoernjostein/rubix-cube](https://www.kaggle.com/datasets/bjoernjostein/rubix-cube) | **CC0: Public Domain** | Yes | `2026-12-30` | `10,001` | **`9,997`** | Real studio-cutout 512×512 photos on solid black background (pinned 100% in `train`; capped at `16%` per balanced epoch; tight fg bbox derived). |
| **`kaggle_sank3t`** | [sank3t/rubiks-cube](https://www.kaggle.com/datasets/sank3t/rubiks-cube) | **CC0: Public Domain** | Yes | `2026-12-30` | `48` | **`48`** | Real white-body stickered 3×3 photos (`unlabeled_unknown`, `is_negative=false`). |
| **`gh_phonght32`** | [phonght32/yoloV2-detectRubik](https://github.com/phonght32/yoloV2-detectRubik) | **MIT** | Yes | `2026-12-30` | `1,202` | **`801`** | Real 640×480 webcam desk photos (`408` clean single-cube bboxes + `393` multi-cube tagged `unlabeled_unknown`, `is_negative=false`; `.weights` skipped). Copyright (c) `phonght32`. |
| **`gh_itsyuimorii`** | [itsyuimorii/model-rubik-cube-recognition-with-tensorflow.js-retinanet](https://github.com/itsyuimorii/model-rubik-cube-recognition-with-tensorflow.js-retinanet) | **MIT** | Yes | `2026-12-30` | `95` | **`95`** | Real photos + LabelMe face/tile rectangles (`95/95` valid bboxes, `0` missing; fetched ONLY dataset files; skipped 1.3 GB model weights). |
| **`hf_seandavidreed`** | [seandavidreed/rubiks_cube_segmentation](https://huggingface.co/datasets/seandavidreed/rubiks_cube_segmentation) | **Apache-2.0 / upstream CC BY 4.0** | Yes (Attribution) | `2026-12-30` | `197` | **`197`** | Per-sticker polygon labels (`197/197` bboxes; atomically grouped by base stem — `0` split stems). Credit: `seandavidreed` via Roboflow Universe v8. |
| **`hf_liujingyuan_test`** | [liujingyuan/rubiks_cube_pose_color](https://huggingface.co/datasets/liujingyuan/rubiks_cube_pose_color) | **Apache-2.0** | Yes (Attribution) | `2026-12-30` | `23,972`* | **`5,609`** | **Synthetic 3D PBR** BOP 6D pose + `cube_color.json` exact 9-sticker quads (BGR-decoded; scenes `000055–000060` strictly split). `*`Includes depth/mask/mask_visib PNGs across `5,993` RGB frames. |
| **`wikimedia_commons`** | [Category:Rubik's_Cube](https://commons.wikimedia.org/wiki/Category:Rubik%27s_Cube) | **Per-file CC0 / CC BY / CC BY-SA** | Yes (Attribution + SA note) | `2026-12-30` | `250` | **`250`** | Verified via MediaWiki `extmetadata` (`CC0`: 34, `Public domain`: 3, `CC BY`: 18, `CC BY-SA`: 195). Tagged `unlabeled_unknown` (`is_negative=false`), excluded from training & evaluation metrics. ShareAlike applies only if redistributing `CC BY-SA` images themselves. |
| **`synthetic_procedural`** | Project-generated (`ml/scripts/generate_synthetic_cubes.py`) | **CC0-1.0 (project)** | Yes | `2026-12-30` | `1,500` | **`1,500`** | `1,200` procedural 3D cubes + `300` verified hard-negative backgrounds (`is_negative=true`). |

### Acquired But Visually Disqualified (Permissive License, Excluded from Training/Counts)

| Source ID | License | Raw Images | Disqualification Reason |
| :--- | :--- | :---: | :--- |
| **`kaggle_pedrogazevedo27`** | MIT | `6,816` | Visual QA confirmed flat synthetic 2D/isometric vector diagrams on gray background, NOT real photographs. |
| **`gh_tik0`** | MIT | `519` | Visual QA confirmed physical **2×2** puzzle clamped in robot rig (NOT a 3×3 Rubik's Cube). |

### Optional Large Archive (Not Downloaded Locally to Conserve Disk)
- **`hf_liujingyuan_pbr`** (`train_pbr.zip`, `15.46 GB`, **Apache-2.0**): Available on Google Colab via `--include-hf-pbr` flag in `ml/scripts/acquire_datasets.py`.

---

## 2. Tier 2 — Roboflow Universe Candidates (`BLOCKED_REQUIRES_API_KEY`)

All 16 Roboflow Universe candidates (14 user-supplied + 2 discovered) returned **HTTP `403`** to unauthenticated HTTP requests. In compliance with platform access controls, zero bypass attempts were made. Supply your own `ROBOFLOW_API_KEY` in Google Colab Secrets to automatically query licenses (`CC BY 4.0` / `Public Domain` / `MIT` only) and download eligible YOLOv8 exports:

1. `rubiks-cube/rubik-s-cube-za7vo`
2. `objectdetection-uatgh/rubik-s-cube-vlskj`
3. `pavitras-workspace-eyov4/rubik-s-cube-solver-gkn6v`
4. `dhyan-thacker/rubik-s-cube-colors`
5. `rubik/rubik-bxuvb`
6. `lazycube/lazycube`
7. `yumi-k2bdp/rubik-s-cube-faces`
8. `cone-detect/cube-zjehs`
9. `swollens-workshop/rubik-cube-v3-f63cm`
10. `evan-thompson-adikr/rubik-s`
11. `visco/rubik-pbtpv`
12. `cubes-qa6lv/cubes-top-corner-detection`
13. `rubiks/face-cube-rubik-6a7bk`
14. `db-1ce3a/selected-k2nci`
15. `rubrik/rubric-cube-corners` *(discovered)*
16. `coco-test-9iklr/rubik-cube-last` *(discovered)*

---

## 3. Tier 3 — Explicitly Excluded Sources (Not Downloaded)

| Source ID | URL | License | Exclusion Reason |
| :--- | :--- | :--- | :--- |
| `kaggle_radac98_random_rubik` | [kaggle.com/datasets/radac98/random-rubik](https://www.kaggle.com/datasets/radac98/random-rubik) | `CC BY-NC-SA 4.0` | Non-Commercial restriction incompatible with commercial release |
| `kaggle_harinimkumar_1m` | [kaggle.com/datasets/harinimkumar/1-million-rubiks-cube-scrambles-33-cube](https://www.kaggle.com/datasets/harinimkumar/1-million-rubiks-cube-scrambles-33-cube) | `CC BY-NC-SA 4.0` | Non-Commercial + tabular scrambles only |
| `kaggle_ishaparanjpe_flags` | [kaggle.com/datasets/ishaparanjpe/rubiks-cube-patternsflags-multiclass-images](https://www.kaggle.com/datasets/ishaparanjpe/rubiks-cube-patternsflags-multiclass-images) | `© Original Authors` | No commercial ML training license |
| `kaggle_sebastianponce_faces` | [kaggle.com/datasets/sebastianponce/rubiks-cubes-faces](https://www.kaggle.com/datasets/sebastianponce/rubiks-cubes-faces) | `Contents: © Original Authors` | Image contents copyrighted by original authors |
| `kaggle_vasimkhan_rubikscube` | [kaggle.com/datasets/vasimkhan/rubikscube](https://www.kaggle.com/datasets/vasimkhan/rubikscube) | `Unknown` | Missing license declaration (`4.4 GB`) |
| `kaggle_pawan824_wca` | [kaggle.com/datasets/pawan824/rubiks-cube-wca](https://www.kaggle.com/datasets/pawan824/rubiks-cube-wca) | `Unknown` | Missing license declaration |
| `hf_programmergnome` | [huggingface.co/ProgrammerGnome](https://huggingface.co/ProgrammerGnome) | None declared | No license tag or card license |
| `hf_dannicholls_cube_faces` | [huggingface.co/datasets/DanNicholls/cube-faces](https://huggingface.co/datasets/DanNicholls/cube-faces) | None declared | No license declared |
| `gh_chail34_rubikcubear` | [github.com/Chail34/RubikCube-AR](https://github.com/Chail34/RubikCube-AR) | None declared | No `LICENSE` file |
| `gh_jakov_markic` | [github.com/Jakov-Markic/rubik_training](https://github.com/Jakov-Markic/rubik_training) | None declared | No `LICENSE` file |
| `gh_ngoquangphuc` | [github.com/ngoquangphuc29306/yolo-rubik-detect](https://github.com/ngoquangphuc29306/yolo-rubik-detect) | None declared | No `LICENSE` file |
| `gh_cubelabsnz_cubecv` | [github.com/CubeLabsNZ/CubeCV](https://github.com/CubeLabsNZ/CubeCV) | None declared | No `LICENSE` file |
| `gh_hemant_mulchandani` | [github.com/Hemant-Mulchandani/Rubiks-Cube-Face-Detection-Model](https://github.com/Hemant-Mulchandani/Rubiks-Cube-Face-Detection-Model) | None declared | No `LICENSE` file |
| `gh_eyeeco_rubik` | [github.com/eyeeco/Rubick-s-Cube-Dataset](https://github.com/eyeeco/Rubick-s-Cube-Dataset) | None declared | No `LICENSE` file + only 1 image in repo (rest are CSVs) |

## 4. Attribution Requirement Reminder
Before releasing a trained model publicly/commercially trained on **`hf_seandavidreed`** (`Apache-2.0` / upstream `CC BY 4.0`), **`hf_liujingyuan_test`** (`Apache-2.0`), **`gh_phonght32`** (`MIT`), or **`gh_itsyuimorii`** (`MIT`), include proper author/source attribution in `THIRD_PARTY_LICENSES.md` and the in-app Licenses dialog. **`wikimedia_commons`** (`195` `CC BY-SA` files) is currently **excluded from training** (`unlabeled_unknown`); if you later label and train on `wikimedia_commons` files, preserve per-file attribution from `ml/raw_downloads/wikimedia_commons/wikimedia_attribution.json` and review ShareAlike terms before redistributing any derived dataset bundle. Do NOT upload `raw_downloads/` images or secrets to public GitHub.
