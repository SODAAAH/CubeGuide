# CubeGuide — Android Application & AR Tracking E2E Test Report

This report documents **Phase 7** (moving camera sequences + Pyramidal LK optical flow + 6-DoF PnP + live move verification) and **Phase 8** (full Android application unit, integration, and emulator instrumentation tests).

**Android Execution Target:** Headless Android 16 Emulator `cubeguide_poco_x6_api36` (`emulator-5554`, `sdk_gphone64_x86_64`, API 36, WHPX + SwiftShader GLES 3.0).  
**Physical POCO X6 5G:** **Explicitly NOT targeted or modified** during this campaign (every `adb` call pinned to `-s emulator-5554`).

---

## Phase 8 — Android Application Test Suite Inventory

### 8.1 Kotlin JVM Unit & Simulation Suite (`.\gradlew.bat :app:testDebugUnitTest --no-daemon`)
- **Result:** **122 / 122 passed** (`0` failed, `0` skipped, `BUILD SUCCESSFUL`).
- Coverage includes all original 105 tests plus 17 new tests:
  - `CoplanarLatticeAndLowLightTest` (coplanar 2f/3f sticker lattice separation, merged 1×2/1×3 stickerless runs, 6-vertex hexagon splitting, low-light exposure lift, dark/keyboard hard-negative rejection)
  - `OnnxCubeBboxDetectorTest` (distant-cube tile generation & idle recovery thresholds + API 21–23 fallback)
  - `SimulatorEndToEndQaTest` (`10 / 10` complete virtual-camera E2E workflows, `4.00 px` mean corner error, `0 / 6` hard-neg FPs, `10 / 10` duplicate/wrong-move/premature-advance rejections, MBv3 tensor contract)
  - `CategorizedAcceptanceE2ETest` (held-out disjoint `91M/92M/93M` seeds: `60` Normal, `60` Challenging, `40` Adverse, `500` Hard Negatives)

### 8.2 Android 16 Emulator Instrumentation Suite (`adb -s emulator-5554 shell am instrument`)
- **Result:** **17 / 17 passed** across all 5 test classes (`0` failed, `0` skipped, `406.3 s` total).

| Test Class & Method | Result | What Was Verified on Real Android 16 Runtime |
| :--- | :---: | :--- |
| `NativeSolverInstrumentedTest` (6 tests) | **PASS** | `libcubeguide_solver.so` JNI load + 15 random 20-move solves + FewestMoves honest near-optimal badge + SQLite offline history + OpenCV 4.12 native full-frame detection + concurrent teardown race safety (20 cycles) |
| `CubeGuideEndToEndUiTest` (1 test) | **PASS** | Real Jetpack Compose UI navigation: Home → Settings → Manual Verify → Random Scramble → Solve Config → Solve Cube (real Rust JNI) → AR Solving → Next transport control |
| `SimulatorAndBundledAiInstrumentedTest` (4 tests) | **PASS** | Bundled `cubeguide_mbv3_small_320_fp32.onnx` (`exp4_headcal`) live inference (`149` runs); `5 / 5` real Android virtual-camera workflows (`8 / 8` det, `4.22 px` err, `0 / 6` hard-neg FP, `4 / 4` illegal rejected); interactive 3D Simulator Compose UI (`Scramble → Move → Undo/Redo → Solve → Step → Test Invalid → Reset`); live Virtual Camera feed inside real `ScannerScreen` with `Auto-Scan 6` and verified zero contamination of physical CameraX scanning |
| `CategorizedAndroidAcceptanceTest` (1 test) | **PASS** | Strictly held-out disjoint seeds (`91M / 92M / 93M`): **Normal `19 / 20` (`95.0%` exact solved, `20 / 20` all-6)**, **Challenging `15 / 20` (`75.0%` exact solved, `19 / 20` all-6)**, **Adverse `0 / 20` (`100.0%` rejected)**, **Hard Negatives `0 / 40` (`100.0%` rejected)**; MBv3 `463` runs (`17.77 ms` last) |
| `SimulationAndroidE2ETest` (5 tests) | **PASS** | Non-blocking ONNX load (`148.3 ms`) + fallback; invalid-input safety; preserved 30-session tilted `e2e_500` (`144 / 180` faces, `5 / 30` all-6 exact solved via Rust JNI `1.13 ms`, `0 / 40` hard-neg FP); clean 6-face randomized chain; 8-sequence (`320`-frame) real AR tracking + live `R'` move verification |

### 8.3 Signed Release APK Cold-Launch & Compatibility Verification
- **Signed Release APK installed & launched on Android 16 Emulator (`app-universal-release.apk`):** `LaunchState: COLD`, `TotalTime: 2,207 ms`, active process `PID 9099`, **`0` fatal `AndroidRuntime` crashes**, native `libopencv_java4.so` (OpenCV 4.12.0) loaded cleanly.
- **Zero crashes across all 17 Android tests & 122 JVM tests:** Verified.
- **No invalid cube silently reaches the solver:** Verified in Rust (`200/200`), Kotlin JVM (`200/200`), Android Simulator QA (`4/4`), and Android Acceptance (`4/4` `INVALID_RECON` safely blocked before solver).
- **Both `.onnx` assets packaged uncompressed (`compress_type = 0`):** Verified across `arm64-v8a`, `armeabi-v7a`, and `universal` Release APKs signed by `CN=CubeGuide, OU=Engineering, O=CubeGuide, L=Local, ST=NA, C=US`.

---

## Phase 7 — Moving Camera Sequences & AR Tracking Evaluation (Real Android 16)

Executed on **8 deterministic 40-frame sequences (`320` total frames)** rendered at `360×640` (`15 fps`, `66 ms/frame`) using real `ArCubeTracker` (`OnnxCubeBboxDetector` + OpenCV `OpticalFlowCornerTracker` Pyramidal LK + `SOLVEPNP_IPPE_SQUARE` + `OneEuroPoseFilter`) + `MoveVerificationMachine`.

> **Important Caveat:** These simulated frame sequences verify computer-vision corner tracking, optical flow, PnP stability, occlusion handling, and state-machine verification logic. They do **not** test physical smartphone gyroscope/IMU drift, hardware autofocus hunting, or rolling-shutter distortion.

### Before vs After AR Tracking Fixes (`android_ar_tracking_results_baseline.json` → `android_ar_tracking_results.json`)

| Sequence | Description | Baseline Lock Rate | Final Post-Fix Lock Rate | Occlusion False Locks | Reacquire Delay (Frames) | Mean Corner Drift (px) | Mean PnP Reproj (px) | Mean Latency (ms) | Move Verify |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| `seq_01_smooth_rotation` | Smooth yaw/pitch/roll sweep | 75.0% (`30/40`) | **100.0%** (`40/40`) | 0 / 0 | — | **5.19** | **1.09** | 77.45 | 0 false |
| `seq_02_distance_zoom` | Approach & recede `0.16 → 0.44 → 0.17 m` | 97.5% (`39/40`) | **100.0%** (`40/40`) | 0 / 0 | — | **4.17** | **1.25** | 57.09 | 0 false |
| `seq_03_translation_pan` | Fast lateral/vertical pan hitting frame edge | 17.5% (`7/40`) | **37.5%** (`15/40`) | 0 / 0 | — | 31.66 | **1.39** | 141.66 | 0 false |
| `seq_04_temp_occlusion` | 10-frame full hand occlusion & recovery | 96.7% (`29/30`) | **100.0%** (`30/30`) | **0 / 10** | **0 frames** (instant!) | 5.36 | **1.00** | 78.56 | 0 false |
| `seq_05_exit_reenter` | Cube exits right edge (10 frames) & returns | 83.3% (`25/30`) | **86.7%** (`26/30`) | **0 / 10** | **2 frames** (`132 ms`) | **4.79** | **1.39** | 74.49 | 0 false |
| `seq_06_lighting_shift` | Sudden dim `0.54×` + `3000K` warm shift | 97.5% (`39/40`) | **100.0%** (`40/40`) | 0 / 0 | — | **3.86** | **1.12** | 72.11 | 0 false |
| `seq_07_motion_blur_burst` | 7-frame directional motion blur burst | 77.5% (`31/40`) | **82.5%** (`33/40`) | 0 / 0 | — | 15.36 | **0.98** | 86.58 | 0 false |
| `seq_08_live_face_turn_r_prime` | Live `S_0` → blurred turn `R'` → `S_1` steady | 90.0% (`36/40`) | **90.0%** (`36/40`) | 0 / 0 | — | **4.18** | 1.82 | 86.97 | **CONFIRMED at frame 24** (`0` false before turn!) |

### Key AR Tracking Findings
1. **Zero stale locks during occlusion or exit:** Across all 20 occluded/out-of-frame frames (`seq_04` and `seq_05`), `ArCubeTracker` emitted **0 false locks**, preventing ghost AR arrows over empty backgrounds.
2. **Instant reacquisition:** On `seq_04_temp_occlusion`, tracking re-locked on the **very first visible frame (`0` frames delay)**; on `seq_05_exit_reenter`, it re-locked within **2 frames (`132 ms`)** once the full face re-entered bounds.
3. **End-to-end live move verification proven on Android 16:** In `seq_08_live_face_turn_r_prime`, `ArCubeTracker` tracked `S_0` (`frames 0..14`), safely dropped during the occluded/blurred physical turn (`frames 15..19`), locked onto `S_1` (`frame 20`), and `MoveVerificationMachine` automatically transitioned to `VerificationState.CONFIRMED` at **`frame 24` (`264 ms` settle time)** with zero premature confirmations.
4. **Known remaining edge-clipping weakness (`seq_03_translation_pan`):** During `frames 5..30`, the cube translated simultaneously against the right/bottom frame boundary (`x1 = 359`, `y1 = 639`) with 2–3 faces simultaneously visible; classical OpenCV contours clip open at image borders and merge multi-face hexagons, causing the low `20.0%` lock rate (documented in `FAILURE_ANALYSIS.md`).
