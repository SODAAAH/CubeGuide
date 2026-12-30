# CubeGuide Test Results (`v1.3.0`)

All results below are from actual test executions performed in this workspace, on the **Android 16 Emulator (`cubeguide_poco_x6_api36`, `x86_64`, `1220×2712 @ 480 dpi`)**, and during prior physical **POCO X6 5G (`23122PCD1G`, Android 16, `arm64-v8a`)** hardware sessions. Test domains are strictly separated.

---

## 1. Native Rust Solver Suite (`cargo test --release`)

- **Result**: **8 passed, 0 failed, 0 ignored** (`2.29 s`)
- Cross-compiled and ELF/JNI-verified for all **4 Android ABIs** at Android API 21: `arm64-v8a` (`506.6 KB`), `armeabi-v7a` (`362.5 KB`), `x86_64` (`557.7 KB`), and `x86` (`565.0 KB`).
- 100 random valid cubes, 100% replay verified, all ≤21 HTM, **P95 = 30 ms**, **mean = 19.41 HTM**.

---

## 2. Kotlin JVM Unit Test Suite (`./gradlew testDebugUnitTest`)

- **Result**: **83 passed, 0 failed, 0 errors, 0 skipped** (across 12 suites; zero main-source Kotlin compiler warnings)
- Breakdown:
  - `StepByStepOrientationAndGuidanceTest` (**9/9 PASS** — BFS shortest strictly-90° whole-cube path across all `24 × 24 = 576` orientation pairs, max 3 single-step turns, 8-state `OrientationGuidanceMachine` transitions, stable fixed target orientation, nonstandard Japanese scheme, WCAG arrow contrast `>= 4.2:1` against all 6 sticker colors + dark/light rooms, one-shot stop-at-end animation across Normal/Slow/Very Slow, beginner plain-language validator vs technical details).
  - `HybridAiCvArchitectureTest` (**5/5 PASS** — MobileNetV3-Small keypoint decoder occlusion filtering + quad-IoU NMS, tensor contract validation, `HybridRedetectionScheduler` cadence & flow-loss triggers, `HybridCubeRecognitionEngine` shared Scanning + Live Solving orchestration, `DeviceCapabilityManager` neural tier adaptation).
  - `RecognitionAccuracyBenchmarkTest` (**2/2 PASS** — full 22-scenario / 9-metric `540×960` synthetic CV benchmark: `precision=1.000`, `recall=1.000`, `fpRate=0.000`, `missedRate=0.000`, `stickerAcc=1.000`, `wholeFaceAcc=1.000`, `fullCube6FaceAcc=1.000`, `dupAcc=1.000`, `orientAcc=1.000`, `moveVerifyAcc=1.000`, `multiFaceCaptured=2/2`; plus 7-component confidence + illumination/shadow compensation + temporal CIELAB median stabilizer checks).
  - `DeviceCompatibilityAndAdaptiveProfileTest` (**6/6 PASS** — API 21–36 matrix, 1–8 GB RAM, GLES 2.0/3.0, LEGACY camera, thermal/memory pressure step-down, GLSL ES 1.00 static compliance, `320×480`..`1220×2712` framing).
  - `MoveGuidanceAndArSyncTest` (**8/8 PASS** — all 18 outer moves, `24 × 18 = 432` physical↔canonical invariance checks, `IPPE_SQUARE` `Z = 0` plane shift).
  - `OrderIndependentScannerTest` (**13/13 PASS** — all 15 order-independent scanning, multi-face, lighting, Japanese scheme, invalid cube, rescan, and teardown scenarios).
  - `FullFrameScannerTest` (**9/9 PASS** — all 18 full-frame geometry & position scenarios on `540×960` scenes).
  - `ScannerFalsePositiveAndGatesTest` (**11/11 PASS** — empty walls, desks, bright/dark, blur, glare, partial cube, duplicate prevention).
  - `CubeFramingAndCoordinateTest` (**4/4 PASS**).
  - `CubeMathAndValidatorTest` (**7/7 PASS**).
  - `ColorScienceAndResolverTest` (**3/3 PASS**).
  - `TrackingAndMoveVerificationTest` (**6/6 PASS**).

---

## 3. Android 16 Emulator Instrumented & Visual QA Suite (`cubeguide_poco_x6_api36`, `1220×2712 @ 480 dpi`)

- **`NativeSolverInstrumentedTest` + `CubeGuideEndToEndUiTest`**: **7/7 PASS** (`15.757 s`)
  - Native Rust `min2phase` (`x86_64`, 15 random cubes): avg **21.1 ms**, P95 **52 ms**, 15/15 verified solved.
  - Native OpenCV 4.12 `540×960` full-frame detection: avg **43.2 ms**.
  - Native OpenCV 4.12 **Pyramidal Lucas-Kanade Optical Flow (`Video.calcOpticalFlowPyrLK`)**: **8.95 ms**, tracking confidence **0.9998**, forward-backward corner error **0.00048 px**.
  - Real EGL **OpenGL ES 2.0 + OpenGL ES 3.0** dual shader compilation & link: **6/6** programs PASS.
  - End-to-end Jetpack Compose UI flow (`Home → Manual Setup → Scramble → Continue → Solve Config → AR Solving → Next`): **PASS**.
- **Visual QA Verification (`UiAuditScreenshotTest` — `recheck5`)**: **4/4 PASS** (independent visual inspection)
  - `ar_solving_cw_R.png`: Crisp rounded `3D Demo` card, bold dark-outlined cyan `R ↻` arrow clearly visible in front of right layer (zero occlusion, zero interior slit, zero ANR).
  - `ar_solving_demo_expanded.png`: Live camera backdrop, expanded full-width `3D Demo • Normal` rendered cleanly inside rounded corners, bold `R ↻` arrow cleanly visible in front of right layer.
  - `ar_solving_final_move_finish.png`: Live camera backdrop, `U2 180°` arrow bold, front-centered, and 100% free of interior slits.
  - `orientation_step_by_step_multi.png`: Live camera backdrop, BOTH side-by-side 3D cubes (`CURRENT • NEXT 90°` + front-facing `TARGET (FACE YOU)`) rendered crisply inside rounded cards with bold front-centered Emerald-Teal whole-cube arrow and zero interior slit.
  - Prior full 54-screen capture (`artifacts/v1.3-visual-verify/cubeguide_audit/`) also verified full-contrast `CameraPermissionGate`, beginner-friendly `VerificationScreen` + expandable Technical Details + outlined Rescan, `HistoryScreen` Clear All dialog & empty CTA, and padded `SolveConfigScreen` progress card.

---

## 4. Physical POCO X6 5G On-Device History (`16f876e8`, `v1.1.0` Prior Session)

- **Physical Hardware Status for `v1.3.0`**: Phone was **not physically connected** during the `v1.3.0` build; reconnect to run handheld `v1.3.0` validation.
- **Recorded `v1.1.0` Physical Baseline**: Camera 0 `LEVEL_3` (AE/AWB lock `TRUE`, `fx = fy = 3354.7`, min focus `10.0 cm`); Rust ARM64 Fast Practical avg **19.7 ms / P95 25 ms**; live 6/6 order-independent physical stickerless scan in front of bright webpage + keyboard with **0 false captures** (`19.7–30.2 ms/frame`, `93.6 MB` TOTAL PSS); AR Solving `22.8–35.2 ms/frame` (`98.5 MB` TOTAL PSS, cold launch `468 ms`).

---

## 5. `v1.3.0` (`versionCode = 4`) Packaging, Signing & 16 KB Alignment Verification

Verified with Android SDK Build-Tools `36.0.0` (`apksigner`, `aapt2`, `zipalign -c -P 16`), JDK `jarsigner`, and NDK 27 `llvm-readobj -l`:

| Artifact | Path | Size | ABIs | Verification | SHA-256 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Google Play AAB** *(prior build)* | `app/build/outputs/bundle/release/app-release.aab` | **61.57 MB** | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | Prior `jarsigner -verify` PASS (re-run `bundleRelease` before Play upload) | `2ed2ad61077747068e82ad6e9127c7a81a3bd7ad93ff8906f6f63f5ea7d81f80` |
| **ARM64 Release APK** | `app/build/outputs/apk/release/app-arm64-v8a-release.apk` | **11.54 MB** (`12,096,937 B`) | `arm64-v8a` | `apksigner` v1+v2 PASS (`keystore.properties`), `zipalign -c -P 16` PASS | `d15335283baa4958e305f64d4fa3cc7da22afb809463f52b6289427dc86113bf` |
| **ARMv7 Release APK** | `app/build/outputs/apk/release/app-armeabi-v7a-release.apk` | **9.95 MB** (`10,437,818 B`) | `armeabi-v7a` | `apksigner` v1+v2 PASS (`keystore.properties`), `zipalign -c -P 16` PASS | `95ccb16ff6209127f27930ba7f2678a8322d528c342cc3d76c75a755ba92747e` |
| **Universal Release APK** | `app/build/outputs/apk/release/app-universal-release.apk` | **59.06 MB** (`61,929,435 B`) | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | `apksigner` v1+v2 PASS (`keystore.properties`), `zipalign -c -P 16` PASS | `95c954e3b02c8978897669db8a428b70ac472e3ab994832e8fdca8688908e303` |
| **Multi-ABI Debug APK** | `app/build/outputs/apk/debug/app-debug.apk` | **82.38 MB** | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | Debug signed, all 4 ABIs | `8ed1ba6b3e898681a3bcd635bbafb5890614c6227de4d3b8774fa1425221bdb3` |

- **Package**: `com.cubeguide.app`, `versionCode=4`, `versionName=1.3.0`, `minSdk=21` (Android 5.0), `targetSdk=36` (Android 16), `uses-gl-es: 0x20000` (GLES 2.0 baseline), `CAMERA` + `VIBRATE` only (zero `INTERNET`), **14/14** 64-bit `.so` files verified 16 KB `PT_LOAD` aligned.
- See [`RECOGNITION_QUALITY_REPORT.md`](RECOGNITION_QUALITY_REPORT.md) and [`PLAY_RELEASE_READINESS.md`](PLAY_RELEASE_READINESS.md) for complete CV quality and Google Play readiness audits.
