# CubeGuide — Android Application & AR Tracking E2E Test Report

This report documents **Phase 7** (moving camera sequences + Pyramidal LK optical flow + 6-DoF PnP + live move verification) and **Phase 8** (full Android application unit, integration, and emulator instrumentation tests).

**Android Execution Target:** Headless Android 16 Emulator `cubeguide_poco_x6_api36` (`emulator-5554`, `sdk_gphone64_x86_64`, API 36, WHPX + SwiftShader GLES 3.0).  
**Physical POCO X6 5G:** **Explicitly NOT targeted or modified** during this campaign (every `adb` call pinned to `-s emulator-5554`).

---

## Phase 8 — Android Application Test Suite Inventory

### 8.1 Kotlin JVM Unit & Simulation Suite (`.\gradlew.bat :app:testDebugUnitTest --no-daemon`)
- **Result:** **105 / 105 passed** (`0` failed, `0` skipped, `BUILD SUCCESSFUL`).
- Coverage includes:
  - `CubeMathAndValidatorTest` (3×3×3 group algebra, validator rejection)
  - `ColorScienceAndResolverTest` (CIELAB/CIEDE2000, Hungarian 48×48, orange vs yellow separation)
  - `ScannerFalsePositiveAndGatesTest` (13 scenarios including new `scenario9b` bright white sticker & `scenario9c` vivid speedcube confidence)
  - `FullFrameScannerTest` & `OrderIndependentScannerTest` (off-center/rotated full-frame & scan-order 180° orientation invariance)
  - `OnnxCubeBboxDetectorTest` (letterbox, fast LUT, unletterbox, zoom, ROI clamp, tensor contract, API 21–23 graceful fallback)
  - `HybridAiCvArchitectureTest` & `RecognitionAccuracyBenchmarkTest` (hybrid cadence scheduler & 22-scenario vision accuracy benchmark)
  - `TrackingAndMoveVerificationTest` (OneEuro filter, half-turns, wrong-move undo/replan, fixed-grip `F`/`F'`/`F2` symmetry, exact 9/9 same-axis tie confirmation)
  - `MoveGuidanceAndArSyncTest`, `StepByStepOrientationAndGuidanceTest`, `CubeFramingAndCoordinateTest`, `DeviceCompatibilityAndAdaptiveProfileTest`
  - `SimulationPipelineE2ETest` (1,200 legal + 200 illegal states cross-checked with Rust, 1,800 standalone vision scenes, 500 6-face E2E cubes)

### 8.2 Android 16 Emulator Instrumentation Suite (`adb -s emulator-5554 shell am instrument`)
- **Result:** **12 / 12 passed** (`0` failed, `0` skipped, `146.0 s` total).

| Test Class & Method | Result | What Was Verified on Real Android 16 Runtime |
| :--- | :---: | :--- |
| `NativeSolverInstrumentedTest` (6 tests) | **PASS** | `libcubeguide_solver.so` JNI load + 15 random 20-move solves + FewestMoves honest near-optimal badge + SQLite offline history + OpenCV 4.12 native full-frame detection + concurrent teardown race safety (20 cycles) |
| `CubeGuideEndToEndUiTest.homeToManualVerifySolveAndSettingsFlowWorks` | **PASS** | Real Jetpack Compose UI navigation: Home → Settings (Automatic Move Verification toggle) → Cube Guide → Enter cube manually → Verification → Random Scramble → Continue → Solve Config (Fast Practical / Fewest Moves) → Solve Cube (real Rust JNI) → AR Solving → Next transport control |
| `SimulationAndroidE2ETest.phase8OnnxModelLoadsNonBlockingAndFallbackBehaviorIsPreserved` | **PASS** | Real `OnnxCubeBboxDetector` loads bundled `models/cube-detector.fp32.onnx` via API 24+ `OrtApi24Bridge` (`79.9 ms`, backend `ONNX Runtime CPU (10FX cube-detector v4)`), blank frame returns `null`, missing-asset fallback cleanly switches to OpenCV without throwing (matching API 21–23 path) |
| `SimulationAndroidE2ETest.phase8InvalidInputAndErrorRecoveryNeverCrashOrReachSolver` | **PASS** | Flipped edge, twisted corner, and duplicate center strictly blocked before Rust JNI; empty/tiny/blank `Mat`s never crash `CubeFaceAnalyzer` or `ArCubeTracker` |
| `SimulationAndroidE2ETest.phase6RealAndroidHybridOnnxOpenCvAndRustJniEndToEnd` | **PASS** | 30 randomized tilted 6-face 3D sessions (`180` views, real ONNX + real OpenCV 4.12 `analyzeRgbMat`) + 40 hard negatives (`0 / 40 = 0.0%` auto-capture FP despite 3 ONNX FPs) + Classical OpenCV fallback timing comparison |
| `SimulationAndroidE2ETest.phase6bRealAndroidClean6FaceFullChainOnnxOpenCvReconstructAndRustJniSolve` | **PASS** | Complete 6-face randomized-order (`B→L→U→R→D→F`) real Android ONNX + OpenCV scan → `CubeStateReconstructor` → `CubeValidator` → real Rust JNI solve (`20 HTM` in `10 ms`) → ground-truth cube replay verified to `SOLVED` |
| `SimulationAndroidE2ETest.phase7RealAndroidArTrackingPyramidalLkAndMoveVerificationAcross8Sequences` | **PASS** | All 8 moving camera sequences (`320` rendered 3D frames) through real `ArCubeTracker` (`OpticalFlowCornerTracker` Pyramidal LK + `SOLVEPNP_IPPE_SQUARE` + `OneEuroPoseFilter` + ONNX ROI + full-frame fallback) + `MoveVerificationMachine` |

### 8.3 Compatibility & Safety Verification Checklist
- **No crashes across all 12 Android tests & 105 JVM tests:** Verified (`0` `AndroidRuntime` exceptions).
- **No invalid cube silently reaches the solver:** Verified in Rust (`200/200`), Kotlin JVM (`200/200`), and Android Emulator (`3/3` direct JNI bypass checks).
- **Model loading never blocks Compose UI:** `CubeGuideApplication` warms up `OnnxCubeBboxDetector` on `Dispatchers.IO`; `OnnxCubeBboxDetector.ensureLoaded()` runs in `71.5–113.8 ms` off main thread.
- **OpenCV fallback remains functional:** Verified in `SimulationAndroidE2ETest` (`cubeBboxDetector = null` classical path ran 10 full sessions cleanly with `0` crashes).
- **API 21–23 fallback & API 24+ bridge:** `OnnxCubeBboxDetector.kt` gates `OrtApi24Bridge` behind `Build.VERSION.SDK_INT >= Build.VERSION_CODES.N` (`OnnxCubeBboxDetectorTest` verifies contract & fallback; Android 16 API 36 emulator verified live `OrtApi24Bridge`).

---

## Phase 7 — Moving Camera Sequences & AR Tracking Evaluation (Real Android 16)

Executed on **8 deterministic 40-frame sequences (`320` total frames)** rendered at `360×640` (`15 fps`, `66 ms/frame`) using real `ArCubeTracker` (`OnnxCubeBboxDetector` + OpenCV `OpticalFlowCornerTracker` Pyramidal LK + `SOLVEPNP_IPPE_SQUARE` + `OneEuroPoseFilter`) + `MoveVerificationMachine`.

> **Important Caveat:** These simulated frame sequences verify computer-vision corner tracking, optical flow, PnP stability, occlusion handling, and state-machine verification logic. They do **not** test physical smartphone gyroscope/IMU drift, hardware autofocus hunting, or rolling-shutter distortion.

### Before vs After AR Tracking Fixes (`android_ar_tracking_results_baseline.json` → `android_ar_tracking_results.json`)

| Sequence | Description | Baseline Lock Rate | Post-Fix Lock Rate | Occlusion False Locks | Reacquire Delay (Frames) | Mean Corner Drift (px) | Mean PnP Reproj (px) | Mean Latency (ms) | Move Verify |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq_01_smooth_rotation` | Smooth yaw/pitch/roll sweep | 75.0% (`30/40`) | **97.5%** (`39/40`) | 0 / 0 | — | 7.65 | 2.22 | 53.06 | 0 false |
| `seq_02_distance_zoom` | Approach & recede `0.16 → 0.44 → 0.17 m` | 97.5% (`39/40`) | **100.0%** (`40/40`) | 0 / 0 | — | 4.45 | 1.21 | 41.70 | 0 false |
| `seq_03_translation_pan` | Fast lateral/vertical pan hitting frame edge | 17.5% (`7/40`) | **20.0%** (`8/40`) | 0 / 0 | — | 4.44 | 1.74 | 43.41 | 0 false |
| `seq_04_temp_occlusion` | 10-frame full hand occlusion & recovery | 96.7% (`29/30`) | **100.0%** (`30/30`) | **0 / 10** | **0 frames** (instant!) | 4.58 | 1.61 | 40.69 | 0 false |
| `seq_05_exit_reenter` | Cube exits right edge (10 frames) & returns | 83.3% (`25/30`) | **86.7%** (`26/30`) | **0 / 10** | **2 frames** (`132 ms`) | 6.16 | 1.51 | 38.01 | 0 false |
| `seq_06_lighting_shift` | Sudden dim `0.54×` + `3000K` warm shift | 97.5% (`39/40`) | **100.0%** (`40/40`) | 0 / 0 | — | 4.33 | 1.47 | 46.23 | 0 false |
| `seq_07_motion_blur_burst` | 7-frame directional motion blur burst | 77.5% (`31/40`) | **77.5%** (`31/40`) | 0 / 0 | — | 8.43 | 1.34 | 41.08 | 0 false |
| `seq_08_live_face_turn_r_prime` | Live `S_0` → blurred turn `R'` → `S_1` steady | 90.0% (`36/40`) | **87.5%** (`35/40`) | 0 / 0 | — | 7.99 | 1.76 | 52.33 | **CONFIRMED at frame 24** (`0` false before turn!) |

### Key AR Tracking Findings
1. **Zero stale locks during occlusion or exit:** Across all 20 occluded/out-of-frame frames (`seq_04` and `seq_05`), `ArCubeTracker` emitted **0 false locks**, preventing ghost AR arrows over empty backgrounds.
2. **Instant reacquisition:** On `seq_04_temp_occlusion`, tracking re-locked on the **very first visible frame (`0` frames delay)**; on `seq_05_exit_reenter`, it re-locked within **2 frames (`132 ms`)** once the full face re-entered bounds.
3. **End-to-end live move verification proven on Android 16:** In `seq_08_live_face_turn_r_prime`, `ArCubeTracker` tracked `S_0` (`frames 0..14`), safely dropped during the occluded/blurred physical turn (`frames 15..19`), locked onto `S_1` (`frame 20`), and `MoveVerificationMachine` automatically transitioned to `VerificationState.CONFIRMED` at **`frame 24` (`264 ms` settle time)** with zero premature confirmations.
4. **Known remaining edge-clipping weakness (`seq_03_translation_pan`):** During `frames 5..30`, the cube translated simultaneously against the right/bottom frame boundary (`x1 = 359`, `y1 = 639`) with 2–3 faces simultaneously visible; classical OpenCV contours clip open at image borders and merge multi-face hexagons, causing the low `20.0%` lock rate (documented in `FAILURE_ANALYSIS.md`).
