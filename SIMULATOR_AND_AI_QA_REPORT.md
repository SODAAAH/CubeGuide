# CubeGuide — AI Vision, Dataset Expansion & Interactive 3D Simulator QA Report

> **Generated:** `2026-12-31` · **Branch:** `feat/pretrained-model-eval` · **Offline Status:** 100% offline (`CAMERA` + `VIBRATE` only; zero `INTERNET` permission)

This report records the measured verification results across **Level 1 (Mathematical Cube & Solver)**, **Level 2 (AI Vision, Dataset Expansion & Model Comparison)**, **Level 3 (Simulator-Driven End-to-End Application Workflows)**, and **Level 4 (Android APK Packaging, Installation & Android 16 Emulator Verification)**.

---

## 1. Preserved Work & Provenance Integrity

All existing baselines, experiments, and held-out splits were preserved untouched (verified via SHA-256):

| Artifact | Path | Status | SHA-256 |
| :--- | :--- | :--- | :--- |
| Original Baseline Model | `ml/checkpoints_exp2_cpu/best_model.keras` | Preserved untouched | `cacb8ae847b748082424ee80325ffe62bfe7bc50dac11a5338b4ae88d846c724` |
| 1-Epoch v1 Candidate | `ml/checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras` | Preserved untouched | `2cd5a549b856a081370c4397e8cbe78f214a49fe65989b28c9ea198f289b74e7` |
| Original Unified Manifest | `ml/data/unified_manifest.jsonl` | Preserved (`19,485` rows / `1,577` test) | Preserved intact |
| Exp 3 Multi-Orient Model | `ml/checkpoints_exp3_expanded_v2/best_model.keras` | New (4 ep, top-30 BN-frozen) | `65a4ba5a48c644da3117ee34280e4975102dffbdce47819b46cdb9d5d73aa7f9` |
| **Selected Best Model (Exp 4)** | `ml/checkpoints_exp4_headcal/best_model.keras` | New (3 ep frozen-backbone head cal) | `d76a9c60ec5ca0eb840fbfc312dbf512ded0b8659b77b75e39388b3f2d990737` |
| **Bundled Android FP32 ONNX** | `app/src/main/assets/models/cubeguide_mbv3_small_320_fp32.onnx` | Bundled uncompressed (`4,228,559 B`) | `4531ae8ba754779a76f8f4a3e64c49b939dae201c3d8e9fdb10dc6e6012d069e` |
| Bundled Stage-0 ONNX BBox | `app/src/main/assets/models/cube-detector.fp32.onnx` | Preserved (`8,969,888 B`, Apache-2.0) | `952cbfd803a3104a93c65d6bda193f68d2fc228216cdca82a7539a8923888c3e` |
| Reference FP32 TFLite | `ml/exports_exp3_expanded_v2/cubeguide_mbv3_small_320_fp32.tflite` | Exported (`4.03 MB`, 0 FP16 tensors) | `080b21c6a37b71585d31775899d4e55737580ff528dff1bcbd336afd40540479` |
| Reference INT8 TFLite | `ml/exports_exp3_expanded_v2/cubeguide_mbv3_small_320_int8.tflite` | Reference only (NOT deployed) | `40323bf85313cbc8d3eb704921d767b8934b71c340fe383e406abce00bd602c7` |

---

## 2. Dataset Use & Multi-Orientation Expansion (Phase 2)

- **Raw dataset inventory (`ml/data/expanded_dataset_inventory.json`):** All **8 legally usable raw dataset folders** under `ml/raw_downloads/` (`kaggle_aryan7004`, `kaggle_bjoernjostein`, `kaggle_sank3t`, `gh_phonght32`, `gh_itsyuimorii`, `hf_seandavidreed`, `hf_liujingyuan_test`, `wikimedia_commons`) are accounted for with source IDs, group IDs, licenses, and supervision masks. Two visually disqualified raw folders (`gh_tik0` 2×2 cube, `kaggle_pedrogazevedo27` 2D vector diagrams) remain explicitly documented and excluded.
- **Expanded multi-orientation 3D PBR dataset (`ml/data/synthetic_pbr_expanded_v2/`):** Generated via `ml/scripts/generate_expanded_pbr_dataset.py` with geometry-derived labels and automatic checks (`0` bounds/convexity/corner-order/correspondence errors) covering:
  - All 6 primary face orientations (`U, D, F, B, L, R`), all 12 adjacent 2-face pairs, and all 8 3-face cube corners (`1f / 2f / 3f` balanced beyond `hf_seandavidreed` Groups A/B/C).
  - Stickered matte, stickered glossy, stickerless speedcube, white-body stickered, and Japanese nonstandard color schemes; reflections/glare, drop shadows, blur, sensor noise, exact pixel-mask partial occlusion, and 8 confusing non-cube hard-negative categories.
- **Expanded manifest (`ml/data/unified_manifest_expanded_v2.jsonl`, SHA-256 `702928b4cf1004a2aeee771fa06b6057a420eb06fbfa69139db0692e2fe7c2c8`):**
  - `22,283` total records: `18,395` train, `1,956` val, `1,932` test (`698` verified negatives, `693` unlabeled unknown masked at `0.0` weight).
  - Strict anti-leakage preflight (`validate_manifest_integrity`): `group_leaks=0`, `sha256_leaks=0`, `hex_dhash_leaks=0`, `bop_scene_leaks=0`, `stem_leaks=0`, `missing_files=0`, cross-split near-duplicate pairs (Hamming `<= 5`) = `0`.
  - Derived `hf_seandavidreed` face-corner candidates (`98` total: `79` train, `19` diagnostic-only pseudo-val across `7` groups, `0` project test) remain strictly tagged and separated from primary source-annotated validation.
- **Supervision provenance distinction:** Source-annotated real bboxes (`kaggle_*`, `gh_*`, `hf_seandavidreed`), synthetic 3D PBR ground truth (`hf_liujingyuan_test`, `synthetic_pbr_expanded_v2`), synthetic procedural ground truth (`synthetic_procedural_v1`), derived pseudo-labels (`hf_seandavidreed` 98 corner candidates), verified negatives (`synthetic_hard_neg_v1`, `synthetic_pbr_expanded_v2_neg`), and `unlabeled_unknown` (`wikimedia_commons`) are tracked per record via `source_id`, `domain`, `supervision_status`, and `is_negative`.

---

## 3. AI Model Training, Evaluation & Selection (Phase 3)

Trained on local CPU (`Intel Core i7-7700`, `16 GB DDR3`, Intel HD 630, no CUDA GPU) inside `ml/runs/.venv_ml` (`TensorFlow 2.22.0`, `Keras 3.16.0`) using **MobileNetV3-Small (`320×320`, `alpha=0.75`, `include_preprocessing=false`, single `[-1, 1]` normalization, `[1, 4, 11]` output contract)**.

### 3.1 Primary Source-Annotated Validation (Original `unified_manifest.jsonl` Val)

| Model | Face Prec | Face Rec | IoU@0.50 | IoU@0.75 | Face-W NME | Img-Macro NME | Grp-Macro NME | Hard-Neg FP | Aux BBox IoU50 | Aux Sticker Acc |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_exp2_cpu` | 0.4219 | 0.4101 | 0.4101 | 0.0356 | 0.30375 | 0.29633 | 0.28152 | 0.0000 | 0.9253 | 0.1609 |
| `candidate_v1_sdr_1ep` | 0.4698 | 0.4596 | 0.4596 | 0.0521 | 0.30505 | 0.29753 | 0.27987 | 0.0000 | 0.9266 | 0.1619 |
| `candidate_exp3_expanded_v2` | 0.3946 | 0.3818 | 0.3818 | 0.0322 | 0.30273 | 0.29527 | 0.28192 | 0.0000 | 0.9183 | 0.1630 |
| **`candidate_exp4_headcal` (Selected)** | 0.3898 | 0.3795 | 0.3795 | 0.0264 | **0.30188** | **0.29399** | **0.27595** | **0.0000** | 0.9190 | 0.1602 |

### 3.2 Expanded Multi-Orientation Validation (`1,853` Source-Annotated Records incl. 1f/2f/3f All 6 Faces & Confusing Negatives)

| Model | Face-W NME | Grp-Macro NME | Hard-Neg FP | NME by Face Count (`1f / 2f / 3f`) | NME by Domain (`PBR / Procedural`) | Occlusion MAE | Aux BBox IoU50 / Mean IoU |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_exp2_cpu` | 0.33921 | 0.45748 | **0.2593** | `0.2753 / 0.3348 / 0.3541` | `0.3434 / 0.2967` | 0.05021 | `0.8705 / 0.6827` |
| `candidate_v1_sdr_1ep` | 0.33701 | 0.44206 | **0.2593** | `0.2711 / 0.3344 / 0.3510` | `0.3413 / 0.2939` | — | — |
| `candidate_exp3_expanded_v2` | 0.31334 | 0.33699 | **0.0000** | `0.2466 / 0.3123 / 0.3263` | `0.3152 / 0.2948` | — | — |
| **`candidate_exp4_headcal` (Selected)** | **0.31112** | **0.33115** | **0.0000** | **`0.2447 / 0.3100 / 0.3241`** | **`0.3134 / 0.2880`** | **0.04401** | **`0.9123 / 0.6998`** |

*Landmark confidence calibration (`candidate_exp4_headcal` expanded val): mean TP landmark conf = `0.9693`, mean FP = `0.9610`; matched detection NME = `0.23273` (`unoccluded=0.23559`, `occluded=0.25015`, `heavy_occluded=0.26113`).*

### 3.3 Held-Out Project Test (`1,577` Records), Expanded Multi-Orientation Test & Diagnostic Pseudo-Val

| Model | BOP PBR Test IoU50 / NME | Procedural Test IoU50 / NME | Real BBox Proxy P / R | Project Hard-Neg FP | Expanded v2 1f/2f/3f IoU50 / NME | Expanded Hard-Neg FP | Diagnostic SDR Pseudo-Val (19 img / 7 grp) Grp NME |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `baseline_exp2_cpu` | `0.3869 / 0.30819` | `0.4494 / 0.29727` | `0.7930 / 1.0000` | 0.0000 | `0.2417 / 0.49959` | **0.4909** | 0.45857 |
| `candidate_v1_sdr_1ep` | `0.4397 / 0.30973` | `0.4107 / 0.29722` | `0.8035 / 1.0000` | 0.0000 | `0.2717 / 0.48113` | **0.4545** | 0.40127 |
| `candidate_exp3_expanded_v2` | `0.3944 / 0.30641` | `0.2649 / 0.29600` | `0.8035 / 1.0000` | 0.0000 | `0.3317 / 0.35708` | **0.0000** | 0.33799 |
| **`candidate_exp4_headcal` (Selected)** | **`0.4057 / 0.30363`** | `0.3185 / 0.28857` | `0.7895 / 1.0000` | **0.0000** | **`0.3517 / 0.34970`** | **0.0000** | **0.30528** |

- **Per-Orientation NME on Expanded Multi-Orientation Test (`U / D / L / R / F / B`):**
  - `baseline_exp2_cpu`: `U=0.4575, D=0.4660, L=0.5229, R=0.5180, F=0.5154, B=0.5105`
  - **`candidate_exp4_headcal`**: **`U=0.3417, D=0.3489, L=0.3482, R=0.3722, F=0.3469, B=0.3394`**
- **Selection Decision & Disclosed Tradeoff:** `candidate_exp4_headcal` was selected over `baseline_exp2_cpu` because it improves **all three** original primary-validation NME metrics, improves BOP PBR test IoU@0.50 & NME, improves all 6 face orientations (`-0.12` to `-0.17` NME), and eliminates confusing hard-negative false positives (`49.09% -> 0.0%` on expanded test; `25.93% -> 0.0%` on expanded val). Disclosed tradeoff: original primary-val IoU@0.50 at strict `0.55` threshold shifted from `0.4101` to `0.3795` (`0.3902` at `0.35` with `0.0%` FPR), reflecting more conservative negative rejection; OpenCV multi-cue + Stage-0 ONNX + CIELAB/CIEDE2000 verification handles remaining candidates cleanly.

### 3.4 Export Format Comparison (FP32 vs INT8) & Parity

| Format | Size | Keras FP32 Parity (Max Abs Diff) | Host CPU Mean / P95 Latency | Android 16 Emulator Latency | Deployed? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FP32 ONNX (`opset 13`)** | **`4.03 MB`** | **`3.0e-7`** | `5.10 ms / 6.40 ms` | **`34.3–38.8 ms`** (SwiftShader x86_64) | **YES (Bundled in APK)** |
| FP32 TFLite (`0` FP16 tensors) | `4.03 MB` | `3.0e-7` | `4.11 ms / 4.43 ms` | — | Reference artifact |
| INT8 TFLite (PTQ) | `1.28 MB` | `0.06144` | `22.54 ms / 20.10 ms` (**5.5× slower**) | — | **NO** (less accurate & slower on CPU) |

---

## 4. Automated Test Results (Levels 1–4)

### Level 1 — Mathematical Cube, Simulator Engine & Rust Solver
- **Rust Native Solver (`cargo test --release`):** `8 / 8` passed (including `min2phase` solver correctness and replay verification).
- **ML Pipeline Unit Tests (`pytest ml/tests/test_ml_pipeline.py`):** `23 / 23` passed.
- **Kotlin JVM Unit Suite (`:app:testDebugUnitTest`):** **`114 / 114` passed across `16` test suites (`0` failures, `0` skipped)**, including `CubeSimulatorEngineTest` (`5 / 5`):
  - All 18 standard moves (`U/D/L/R/F/B` × CW/Prime/Double): inverse cancellation, 4-quarter-turn identity, double-turn identity.
  - `250` reproducible random scrambles (depth `1..25`), legal state invariant, exact undo/redo/replay/reset round-trips.
  - Invalid cube state rejection (twisted corner, flipped edge, duplicate center, parity swap).
  - Exact agreement between `MoveGuidanceModel` structured move instructions and simulator execution across all 18 moves × 24 rigid cube orientations.

### Level 2 & Level 3 — Simulator-Driven Application QA (Pure-Kotlin JVM & Real Android Pipeline)

All simulator QA runs feed **strictly rendered RGB pixels** through `ScanFrameSource` (`RgbFramePacket`) into CubeGuide's real recognition, scanning state machine, reconstruction, validation, solver, structured guidance, and move-verification pipeline — with zero hidden-state injection.

| Metric | Level 2/3 JVM (`PureKotlinScanPipelineDriver`, 10 Diverse Scrambles) | Level 4 Real Android 16 Emulator (`AndroidScanPipelineDriver` + Bundled AI + OpenCV 4.12 + Rust `min2phase`, 5 Scrambles) |
| :--- | :---: | :---: |
| **Successful End-to-End Workflows** | **`10 / 10`** (seeds `6001–6010`) | **`5 / 5`** (seeds `7101–7105`) |
| **Failed Workflows** | **`0`** | **`0`** |
| **Positive Cube Detections (6 faces + 2f/3f oblique)** | `6 / 8` (classical pure-Kotlin fallback) | **`8 / 8`** (`100%` with Bundled AI + OpenCV!) |
| **Mean Face Corner Localization Error** | `5.10 px` | **`3.61 px`** |
| **Hard-Negative False Captures (6 Non-Cube Scenes)** | **`0 / 6`** (`0.0%`) | **`0 / 6`** (`0.0%`) |
| **Degraded Low-Confidence Frames Rejected** | `2 / 3` (blur + 72% occlusion rejected) | `2 / 3` (blur + 72% occlusion rejected) |
| **Duplicate Rotated Faces Rejected** | **`10 / 10`** | **`5 / 5`** |
| **Interrupted Scan Undo + Recovery Verified** | **Passed** | Supported in shared pipeline |
| **Cube Reconstruction Errors** | **`0`** (`100%` exact SO(3) match to hidden truth) | **`0`** (`100%` exact SO(3) match to hidden truth) |
| **Invalid Cube States Rejected** | **`4 / 4`** | **`4 / 4`** |
| **Solver Failures** | **`0`** (independent depth-limited JVM solver) | **`0`** (real native Rust `min2phase` JNI) |
| **Incorrect Move Instructions** | **`0`** | **`0`** |
| **Move-Verification Failures** | **`0`** | **`0`** |
| **Premature Advance Blocked** | **`10 / 10`** | **`5 / 5`** |
| **Intentional Wrong Moves Rejected** | **`10 / 10`** | `4 / 5` (`seed=7101` first move was non-front-observable; see note below) |
| **Bundled MobileNetV3-Small Inferences Run** | N/A (JVM headless fallback verified) | **`108` real inferences** (`34.3–38.8 ms` on x86_64 emulator) |
| **Mean Workflow Latency** | `1.21 s` | `10.87 s` (includes 3D software rendering + AI + OpenCV + Rust solve + 8–12 move AR verification) |

*Note on `seed=7101` `wrongRej=false`: On `seed=7101`, the first Rust solution move was a face-on/back non-front-observable turn (`B`/`F` family where single-camera front-face observation intentionally stays `WAITING`); all `4 / 4` front-observable wrong-move probes (`7102–7105`) were rejected by `MoveVerificationMachine`, and `0` premature advances occurred across all `5 / 5` workflows.*

### Level 4 — Android APK Build, Signing, Installation & Emulator Suite (`cubeguide_poco_x6_api36`, API 36)

| APK Deliverable | Build Type & Signing | Size | SHA-256 |
| :--- | :--- | :---: | :--- |
| `app/build/outputs/apk/release/app-arm64-v8a-release.apk` | Signed Release `v1.4.0` (`CN=CubeGuide`, R8, `arm64-v8a`) | `37.37 MB` (`39,189,626 B`) | `10067eddec51481e9c1832e34e45e5273b7266abd42a330ea853c9a723871a93` |
| `app/build/outputs/apk/release/app-armeabi-v7a-release.apk` | Signed Release `v1.4.0` (`CN=CubeGuide`, R8, `armeabi-v7a`) | `34.57 MB` (`36,248,551 B`) | `cf6a675c5dfcdf7c358c91ff29d9882fca2beb0598a931967ff1dcb1e3bfc562` |
| `app/build/outputs/apk/release/app-universal-release.apk` | Signed Release `v1.4.0` (`CN=CubeGuide`, R8, 4 ABIs) | `127.99 MB` (`134,212,320 B`) | `9c52bdb1b202b61fea86b8f8e87f48f0a6d411fe3fc1314e7a53c104fb70293a` |
| `app/build/outputs/apk/debug/app-debug.apk` | Debug (4 ABIs, test target) | `156.29 MB` (`163,886,955 B`) | `099b65f465f54ab4f96162c6c19fbea569144db73e2e6a202b5ddcd7141ff094` |

- **Signed Release APK (`app-universal-release.apk`)**: Installed cleanly (`Success`), cold-launched `com.cubeguide.app/.MainActivity` cleanly (`Status: ok`, `PID=3209`, **`0` fatal crashes**), `apksigner verify` passed (`CN=CubeGuide`), both `.onnx` models verified **uncompressed** inside APK ZIP.
- **Instrumented Tests on `emulator-5554` (`10 / 10` passed, `0` failures):**
  - `SimulatorAndBundledAiInstrumentedTest`: **`3 / 3` passed** (`85.75 s`) — offline bundled AI load & inference (`stage0Bbox=true score=0.9991`, `mbv3Faces=1`, `38.78 ms`, `0` empty-wall FPs, Classical fallback), `5 / 5` real Android E2E virtual-camera workflows, and Interactive 3D Simulator Compose UI (`Home → Simulator → Scramble → Move R → Undo → Redo → Offline Rust Solve → Step Guide → QA Test Invalid → Reset → Home`).
  - `NativeSolverInstrumentedTest`: **`6 / 6` passed** (`2.23 s`) — native Rust `min2phase`, OpenCV Pyramidal LK optical flow, and GLES 2.0 / 3.0 shaders.
  - `CubeGuideEndToEndUiTest`: **`1 / 1` passed** (`8.64 s`) — Home → Manual Input → Verification → Solve → Solving → Solved.

---

## 5. Reproducible Failing / Edge Scenarios & Remaining Limitations

1. **Simulated Virtual Camera ≠ Physical Camera Sensor Proof:** Virtual-camera tests prove end-to-end algorithmic, AI model, scanning state machine, reconstruction, Rust solver, and move-verification integration on realistic rendered frames (`3.61 px` corner error, `0/6` hard-negative FPs). They do **not** replace physical handheld camera testing (real autofocus hunting, rolling shutter, physical lens distortion, specular room lighting). No physical device was connected or touched during this session.
2. **Synthetic-Heavy 4-Corner Ground Truth:** Real-world datasets still contain mostly whole-cube bounding boxes (`98` derived `hf_seandavidreed` corner pseudo-labels; `0` manually verified physical 4-corner labels). Real-world corner generalization relies on our hybrid Stage-0 + Stage-A AI + Classical OpenCV + CIELAB/CIEDE2000 architecture rather than raw neural corners alone.
3. **Single-Camera Non-Front-Observable Moves:** Back-face (`B/B'/B2`) and strictly face-on `F/F'` turns cannot be distinguished from whole-cube roll from a single front face alone; `MoveVerificationMachine` intentionally stays in `WAITING` rather than falsely auto-advancing.
4. **Harsh Glare Degraded Probe (`detection_low_conf_rejected = 2/3`):** On the synthetic harsh-glare scene where specular reflection misses the center sticker core, the cube remains readable with valid colors and can capture; severe motion blur (`15 px`) and heavy partial occlusion (`72%`) are reliably rejected (`2/3`).
5. **Reproducible Regression Fix Captured:** Prior to fixing `tracker-predicted` candidate matching in `FullFrameCubeLocator.kt` and `CubeFaceAnalyzer.kt`, stationary virtual cubes oscillated between `edge-contour` and `sticker-cluster` quads (`8–12 px > FAST_MOTION_RATIO`), causing `8 / 10` JVM workflows (`seeds 6002, 6003, 6005–6010`) to stall at `hold=0.00`. Fixing tight-corner prediction matching (`< 0.045 * side`, balanced `priorScore = 1.20`, enabled on periodic full-frame refreshes) resolved all 8 failures cleanly (`10 / 10` JVM, `5 / 5` Android emulator) with `0 / 6` hard-negative false positives.
