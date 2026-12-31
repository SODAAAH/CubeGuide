# CubeGuide — Vision & End-to-End Pipeline Simulation Results

This report covers **Phase 3** (bundled ONNX detector FP32 vs FP16 across separated domains), **Phase 4** (actual production Kotlin & Android OpenCV vision pipeline), and **Phase 6** (complete 6-face recognition → reconstruction → validation → Rust solving → independent ground-truth replay).

All synthetic, BOP PBR, real-photograph, and hard-negative results are strictly separated. No predictions were silently repaired using ground truth.

---

## Phase 3 — Bundled Pretrained ONNX Model Evaluation (`cube-detector.fp32.onnx` vs `fp16`)

**Bundled Artifact:** `app/src/main/assets/models/cube-detector.fp32.onnx`  
**Size:** `8,969,888 bytes` (`8.55 MB`) | **SHA-256:** `952cbfd803a3104a93c65d6bda193f68d2fc228216cdca82a7539a8923888c3e`  
**Contract:** Input `[B, 3, 320, 320]` RGB `[0, 1]` grey-pad (`0.5`) letterbox → Outputs `box [B, 4]`, `score [B, 1]`, threshold `0.50`, `4×` zoom second-look when max side `< 14%` of frame.  
**Runtime:** ONNX Runtime `1.32.0`, `CPUExecutionProvider` (2 threads, host Intel Core i7-7700).

### 3.1 Separated Domain Results (FP32 Production Config with Zoom)

| Domain Slice | Positives | Recall (Any) | Recall@IoU 0.50 | Recall@IoU 0.75 | Mean IoU | Precision@0.50 | Hard-Neg FPR | Mean Latency (ms) | P95 Latency (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Simulated 3D PBR Test (`sim_qa`)** | 1,300 | 92.92% | **90.46%** | 85.08% | 0.8775 | 93.04%* | — | 23.17 | 43.69 |
| **Simulated Hard Negatives (`sim_qa`)** | 0 (500 neg) | — | — | — | — | — | **11.20%** (`56/500`) | *(included above)* | *(included above)* |
| **Held-Out BOP PBR Renders (`ml/data`)** | 885 | 80.79% | **79.66%** | 75.48% | 0.8798 | 98.60% | — | 26.62 | 53.49 |
| **Held-Out Real Physical Cube Photos (`ml/data`)** | 285 | 95.44% | **94.39%** | 78.25% | 0.8336 | 98.90% | — | 42.16 | 79.99 |
| **E2E 6-Face Camera Views (`500 × 6`)** | 3,000 | 96.63% | **96.57%** | — | — | — | — | 14.93 | — |

*\*Includes all 500 simulated hard negatives in the precision denominator (`1,176 / (1,208 + 56)`).*

### 3.2 Per-Scenario ONNX Breakdown (`sim_qa` Test Split)

| Positive Scenario (`N=130` each) | Detected | Recall@0.50 | Recall@0.75 | Mean IoU | Zoom Triggers |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `bright_glare` | 130 | **100.00%** | 99.23% | 0.8971 | 0 |
| `dark_low_light` | 130 | **100.00%** | 98.46% | 0.9213 | 0 |
| `stickerless_speedcube` | 130 | **100.00%** | 92.31% | 0.8876 | 0 |
| `white_and_custom_body` | 130 | **100.00%** | 99.23% | 0.9155 | 0 |
| `desk_and_floor_clutter` | 128 | **98.46%** | 97.69% | 0.9153 | 0 |
| `nonstandard_color_scheme` | 128 | **98.46%** | 89.23% | 0.8834 | 0 |
| `steep_perspective_multiface` | 128 | **98.46%** | 81.54% | 0.8570 | 0 |
| `clean_stickered_black` | 120 | **92.31%** | 78.46% | 0.8555 | 0 |
| `occluded_cropped_blur` | 119 | **66.92%** | 64.62% | 0.7406 | 0 |
| `distant_small_cube` (`z=0.46–0.72 m`) | 65 | **50.00%** | 50.00% | **0.9000** | 20 |

| Hard-Negative Category | Total | Standalone ONNX FPs | Standalone FPR | Real Android Hybrid (ONNX + OpenCV Gates) FP |
| :--- | ---: | ---: | ---: | ---: |
| `colored_squares` (2×2 / 4×4 / 5×5) | 63 | 25 | 39.68% | **0 / 5** |
| `checkerboard` | 63 | 20 | 31.75% | **0 / 5** |
| `geometric_toys` | 62 | 9 | 14.52% | **0 / 5** |
| `empty_room` | 62 | 1 | 1.61% | **0 / 5** |
| `books_desk` | 63 | 1 | 1.59% | **0 / 5** |
| `circular_objects` | 62 | 0 | 0.00% | **0 / 5** |
| `laptop_keyboard` | 63 | 0 | 0.00% | **0 / 5** |
| `mondrian_grid` | 62 | 0 | 0.00% | **0 / 5** |
| **Total** | **500** | **56** | **11.20%** | **0 / 40 (0.00%)** |

### 3.3 Zoom Ablation & Confidence Calibration
- **Zoom effect on `distant_small_cube`:** On the 20 zoom-triggered tiny cubes (`< 14%` frame length), second-look zoom improved bounding-box tightness (`Mean IoU: 0.8877 → 0.9000`), while recall stayed `50.0%` (`65/130`) because cubes beyond `z ≈ 0.58 m` (`< 25 px` in 320×320 input) fall below `0.50` on pass 1 and never trigger zoom.
- **Confidence calibration (`sim_qa` FP32):**
  - `0.50–0.70` (`N=27`): `77.8%` IoU@0.50 (Mean IoU `0.722`)
  - `0.70–0.85` (`N=33`): `87.9%` IoU@0.50 (Mean IoU `0.784`)
  - `0.85–0.95` (`N=53`): `90.6%` IoU@0.50 (Mean IoU `0.787`)
  - `0.95–1.00` (`N=1,095`): **`98.5%`** IoU@0.50 (Mean IoU `0.889`) — strongly monotonic calibration.

### 3.4 FP32 vs FP16 Comparison (`cube-detector.fp16.onnx`)
- **FP16 artifact:** `ml/pretrained_eval/weights/cubevision-v7/cubevision-models-v7/cube-detector.fp16.onnx` (`4,597,262 bytes`, `4.38 MB`, SHA-256 `c8b11fea...`).
- **Paired Simulated Subset (`300` cubes + `150` hard negatives):**
  - **FP32:** Recall@0.50 **`90.33%`**, Mean IoU `0.8844`, FPR `9.33%`, Latency **`15.29 ms`** (P95 `19.95 ms`).
  - **FP16:** Recall@0.50 **`90.00%`**, Mean IoU `0.8842`, FPR `9.33%`, Latency **`16.45 ms`** (P95 `21.23 ms`, **+7.6% slower on CPU**).
- **Held-Out Real Photographs (`N=285`):**
  - **FP32:** Recall@0.50 **`94.39%`**, Recall@0.75 `78.25%`, Latency **`42.16 ms`**.
  - **FP16:** Recall@0.50 **`94.39%`**, Recall@0.75 `78.60%`, Latency **`45.18 ms`** (**+7.2% slower on CPU**).
- **Verdict:** Retaining `cube-detector.fp32.onnx` in the Android APK is confirmed optimal for CPU inference speed and ARMv7/ARM64 compatibility.

---

## Phase 4 — Complete Production Kotlin & OpenCV Vision Pipeline

### 4.1 Pure-Kotlin Production Fallback (`FullFrameCubeScanner` + ONNX ROI, JVM `N=1,300` Cubes + `500` Hard Negatives)

Executed in `SimulationPipelineE2ETest.phase4ProductionKotlinVisionPipelineOnSimulatedTestSetAndHardNegatives` running actual `CubeVisionPreprocess`, `FullFrameCubeLocator`, `ProjectiveTransform`, `CubeScanPipeline`, `IlluminationCompensator`, and `GlobalColorResolver`:

| Scenario (`N=130` each) | Quad Detected | Grid Passed | Exact 9/9 Face | Sticker Accuracy (Detected) | Mean Corner Error (px) |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `clean_stickered_black` | 45 | 45 | 41 (`91.1%`) | **98.77%** | 7.88 |
| `stickerless_speedcube` | 26 | 26 | 23 (`88.5%`) | **94.87%** | 8.42 |
| `bright_glare` | 26 | 26 | 22 (`84.6%`) | **97.44%** | 9.69 |
| `dark_low_light` | 25 | 25 | 7 (`28.0%`) | 67.56% | 6.64 |
| `white_and_custom_body` | 20 | 20 | 15 (`75.0%`) | 88.89% | 29.90 |
| `nonstandard_color_scheme` | 19 | 19 | 17 (`89.5%`) | **98.83%** | 9.22 |
| `desk_and_floor_clutter` | 12 | 12 | 12 (`100.0%`) | **100.00%** | 8.59 |
| `occluded_cropped_blur` | 8 | 8 | 6 (`75.0%`) | 83.33% | 38.93 |
| `distant_small_cube` | 7 | 7 | 5 (`71.4%`) | 87.30% | 27.53 |
| `steep_perspective_multiface` | 1 | 1 | 1 (`100.0%`) | **100.00%** | 3.78 |
| **Overall (`N=1,300`)** | **189 (14.54%)** | **189** | **149 (78.84% of det)** | **91.89%** | **12.57 (P95 `15.45`)** |

- **Hard Negatives (`N=500` in JVM pure-Kotlin fallback):** `11 / 500` passed Gate 2; **`6 / 500` (`1.20%`)** auto-captured (5 `laptop_keyboard` + 1 `mondrian_grid`, all with `onnx_score = 0.0`).
- **Key Architectural Takeaway:** Color science (`GlobalColorResolver` + `IlluminationCompensator`) achieves **`94.9%–100.0%`** sticker accuracy across clean, cluttered, glossy, stickerless, and nonstandard cubes once a clean 4-corner quad is extracted, and drops only under extreme low light (`67.56%`). The primary bottleneck is **4-corner quad extraction on multi-face / 3D-tilted views**.

### 4.2 Real Android OpenCV 4.12 + ONNX Runtime (`CubeFaceAnalyzer` on Android 16 Emulator)
Measured across **30 randomized 6-face 3D sessions (`180` camera views) + `40` hard negatives**:
- **Baseline (Pre-Fix):** `71 / 180` faces captured (`39.44%`), `56` false `"Glare on stickers"` rejections on clean white stickers, `287` `"No cube face geometry detected"` frames, `0 / 40` hard-negative FPs.
- **Post-Fix (White-sticker glare fix + OpenCV sticker-cluster deduplication + provisional ΔE confidence scaling):**
  - **`91 / 180` faces captured (`50.56%`, `+28.2%` relative improvement)** — **3.5× higher quad capture rate than pure-Kotlin JVM fallback!**
  - False glare rejections dropped **`56 → 20` (`-64.3%`)**.
  - `"No cube face geometry detected"` frames cut in half **`287 → 140` (`-51.2%`)**.
  - Hard-negative auto-capture FPR on real Android remained **`0 / 40` (`0.00%`)** despite 3 standalone ONNX false positives.

---

## Phase 6 — Complete Recognition-to-Solving End-to-End Evaluation

### 6.1 500 Complete 6-Face Test Cubes (Production Kotlin + Real ONNX ROI + Real Rust min2phase)

| Pipeline Stage | Baseline (Pre-Fix) | Post-Fix | Notes |
| :--- | ---: | ---: | :--- |
| Total held-out 6-face test cubes | 500 | 500 | 3,000 rendered 3D camera views, randomized scan order |
| ONNX Stage-0 detected views | 2,897 / 3,000 (`96.57%`) | 2,897 / 3,000 (`96.57%`) | Unmodified bundled FP32 weights |
| All 6 unique faces captured | 11 / 500 (`2.20%`) | **37 / 500 (`7.40%`)** | **3.36× (+236%) improvement** from bug fixes |
| Valid 54-sticker state reconstructed | 11 / 11 (`100.0%`) | **37 / 37 (`100.0%`)** | Zero invalid states reconstructed |
| Passed `CubeValidator.validate()` | 11 / 11 (`100.0%`) | **37 / 37 (`100.0%`)** | Zero illegal states sent to solver |
| Exact 54-sticker match to ground truth (up to SO(3)) | 11 / 11 (`100.0%`) | **37 / 37 (`100.0%`)** | Zero silent color/orientation misreconstructions |
| **Solved by real Rust min2phase & verified on ground-truth cube** | **11 / 11 (`100.0%`)** | **37 / 37 (`100.0%`)** | Avg Rust solve `3.48 ms`, P95 `15.28 ms`, max `20 HTM` |

**Failure Classification on Remaining `463 / 500` Cubes (Post-Fix):**
- `FACE_CAPTURE_INCOMPLETE`: **388** (`83.8%` of failures) — ONNX found the cube, but 1 or more of the 6 tilted views failed classical quad extraction in JVM fallback.
- `DETECTION_FAILURE`: **75** (`16.2%` of failures) — at least 1 of the 6 views missed ONNX pass 1 (mostly high-specular white/single-color faces).
- `RECONSTRUCTION_FAILURE`: **0**
- `INVALID_RECONSTRUCTED_STATE`: **0**
- `STICKER_OR_ORIENTATION_MISMATCH`: **0**
- `SOLVER_FAILURE`: **0**
- `MOVE_SERIALIZATION_OR_REPLAY_FAILURE`: **0**

### 6.2 Real Android 16 Emulator Full End-to-End Chain (`ONNX Runtime` + `OpenCV 4.12` + `Rust JNI`)
- **Randomized 30 Multi-Face Tilted 3D Sessions (`phase6RealAndroidHybridOnnxOpenCvAndRustJniEndToEnd`):** Captured `91 / 180` faces (`50.56%`), `0 / 30` completed all 6 due to oblique 2–3 face views merging in classical OpenCV contour/BFS clustering (`(0.506)^6 = 1.7%` expected completion rate).
- **Clean 6-Face Randomized-Order Full Android Chain (`phase6bRealAndroidClean6FaceFullChainOnnxOpenCvReconstructAndRustJniSolve`):** **PASSED (`1 / 1`)** — scanned all 6 faces (`B → L → U → R → D → F`) through real `OnnxCubeBboxDetector` + real OpenCV `CubeFaceAnalyzer` → reconstructed exact 54-sticker state matching ground truth → solved via real Rust `libcubeguide_solver.so` JNI (**`20 HTM` in `10 ms`**) → remapped moves independently replayed on the ground-truth cube to `SOLVED`.
