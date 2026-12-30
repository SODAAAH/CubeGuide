# CubeGuide Test Results

All results below are from actual test executions performed in this workspace and on the physical **POCO X6 5G (`23122PCD1G`, `garnet`, Android 16 / API 36, 1220×2712 @ 480 dpi)**.

## 1. Native Rust Solver Suite (`cargo test --release`)

- **Result**: **8 passed, 0 failed, 0 ignored** (1.65 s)
- 100 random valid cubes, 100% replay verified, all ≤21 HTM, **P95 = 30 ms**, **mean = 19.41 HTM**.

## 2. Kotlin JVM Unit Test Suite (`./gradlew testDebugUnitTest --rerun-tasks`)

- **Result**: **60 passed, 0 failed, 0 errors, 0 skipped**
- Breakdown:
  - `MoveGuidanceAndArSyncTest` (**8/8 PASS** — covering all 18 outer-face moves' beginner subtitles & arrow kinematics, all 24 orientations × 18 moves = 432 physical↔canonical invariance checks verifying AR arrow, 3D tutor cube, and subtitle never disagree, dynamic camera orientation remapping, whole-cube Orientation Assistant with actual scanned colors including a nonstandard Japanese color scheme, optimal 3D camera angles per face, wrong-move Undo / tracking-loss / desync flow, POCO X6 5G landscape-to-portrait `CameraIntrinsics.scaledTo` + `forFillCenterPreview` square-pixel projection, and `SOLVEPNP_IPPE_SQUARE` `Z = 0` front-plane to cube-center shift math).
  - `OrderIndependentScannerTest` (**12/12 PASS**, 0.78 s — covering all 15 required order-independent scenarios; measured **0.77 ms** average 3D layout + orientation reconstruction latency across 120×1024 search space):
    1. Six faces in conventional order — reconstructed & inverse-scramble solved.
    2. Six faces in 8 randomized scan orders — all reconstructed & solved.
    3. Repeated presentation of the same face — skipped (`ALREADY_SCANNED`), zero duplicates.
    4. Previously scanned face presented rotated 90°/180° at a different screen position — skipped (`ALREADY_SCANNED`), zero duplicates.
    5. Mixed arbitrary 0°/90°/180°/270° camera rotations across all 6 faces — exact 54-sticker reconstruction & solver replay.
    6. Single face rotated 90° in camera view — exact reconstruction.
    7. Single face rotated 180° in camera view — exact reconstruction.
    8. Multiple visible faces simultaneously (2 coherent adjacent faces) — both detected, adjacency recorded, unscanned captured alongside already-scanned face.
    9. Partially obscured face — 0 captures, registry untouched.
    10. Low-confidence center colors (specular glare on center & dark neutral center) — rejected (`LOW_CONFIDENCE` / `AmbiguousCenter`).
    11. Different lighting conditions (warm 2700K, cool 7500K, dim indoor) — adaptive white-point + Hungarian clustering reconstructed exact state.
    12. Nonstandard valid color arrangement (Japanese scheme: White opposite Blue, Yellow opposite Green) — scrambled, randomized order & rotations, reconstructed validly & solved.
    13. Invalid cube states (twisted corner, flipped edge) — `uniqueValidSolutionCount = 0`, rejected with `ValidationResult.Invalid`.
    14. Single-face rescan — replaces only target slot while preserving the other 5 faces untouched, then reconstructs validly.
    15. End-to-end 6/6 full-frame 540×960 order-independent capture with repeated faces & rotations — captured exactly 6 unique faces, stopped automatically (`ALL_CAPTURED`), reconstructed exact state & verified solver replay.
  - `FullFrameScannerTest` (**9/9 PASS**, 3.84 s — all 18 full-frame scenarios on 540×960 RGB scenes; **22.83 ms/frame** avg).
  - `ScannerFalsePositiveAndGatesTest` (**11/11 PASS**, 0.37 s).
  - `CubeFramingAndCoordinateTest` (**4/4 PASS**, 0.02 s).
  - `CubeMathAndValidatorTest` (**7/7 PASS**, 0.06 s).
  - `ColorScienceAndResolverTest` (**3/3 PASS**, 0.06 s).
  - `TrackingAndMoveVerificationTest` (**6/6 PASS**, 0.07 s).

## 3. Physical POCO X6 5G On-Device Validation (`16f876e8`)

- **Camera 0 Hardware**: `LEVEL_3`, AE/AWB lock `TRUE`, zoom `[1.0..10.0]`, min focus distance `10.0 cm`, factory `LENS_INTRINSIC_CALIBRATION` (`fx=fy=3354.7`).
- **Instrumented Suite (`connectedDebugAndroidTest`)**: **4/4 passed** on the final build — Rust ARM64 Fast Practical **avg 19.7 ms / P95 25 ms** (15 random cubes), OpenCV 4.12 ARM64 full-frame 540×960 detect **avg 36.6 ms**, Compose E2E flow (`Home → Manual Setup → Scramble → Continue → Solve Config → AR Solving → Next`) passed.
- **Live Order-Independent Scanner & Visual Solving Guidance Test (Release APK on POCO X6 5G)**:
  - Scanned all **6/6 unique faces** of a physical **stickerless** Rubik's Cube in free order (`Green → Red → Blue → Orange → Yellow → White`) in front of a bright webpage and mechanical keyboard with **0 false captures** (`19.7–30.2 ms/frame` ROI-locked, `TOTAL PSS = 93.6 MB`).
  - Visually verified the redesigned **AR Solving Screen** and **Orientation Assistant** live on the POCO X6 5G (`1220×2712`, Release APK cold launch `468 ms`, `TOTAL PSS = 98.5 MB`, zero OpenGL or runtime errors): verified persistent interactive 3D instruction cube with highlighted target face and animated double-chevron half-turn arrow (`D2`), plain-language subtitle hierarchy, Replay/Slow/Reset/Position controls, and full-width Orientation Assistant showing rigid whole-cube rotation with Emerald-Cyan arrow and Front/Top center swatches.
  - Real-device `CubeGuideAr` logcat inspection (`22.8–35.2 ms/frame`, `match=9/9`, `z=0.16 m`) revealed an OpenCV `SOLVEPNP_IPPE_SQUARE` plane bug (`Z = +0.0285` caused `reproj = 18.4–26.5 px` rejections); fixed in `ArCubeTracker` by solving in the `Z = 0` plane and shifting to the volumetric cube center (`t_cube = t_plane - R * [0, 0, 0.0285]^T`), covered by regression test, rebuilt, re-verified via 60/60 JVM + 4/4 device tests, and installed on the POCO X6 5G.

## 4. APK Packaging & Signing Verification

Verified with Android SDK Build-Tools `36.0.0` (`apksigner` + `aapt2`):

| Artifact | Path | Size | SHA-256 | Status |
| :--- | :--- | :--- | :--- | :--- |
| Release APK | `app/build/outputs/apk/release/app-release.apk` | **27.85 MB** | `03e6376edd125868a78fc6683ccd95233d205ce4d52a299af1a6e4e95bb93d0b` | R8-minified, `arm64-v8a`, v2-signed **VERIFIED** (`v1.1.0`, code 2) |
| Debug APK | `app/build/outputs/apk/debug/app-debug.apk` | **146.96 MB** | `fe381bb6db60380ac01681e7a9cea61e1101ff928fda5f46806ee5139077bca8` | `arm64-v8a` + `x86_64` |
| AndroidTest APK | `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk` | **2.13 MB** | `ab812ff0d12293ce1c9eca1725095d3817d53b3fc184677a60adb3cea795877c` | Compiled, packaged & **4/4 PASSED** on POCO X6 5G |

- **Package**: `com.cubeguide.app`, `versionCode=2`, `versionName=1.1.0`, `minSdk=28`, `targetSdk=36` (Android 16), `CAMERA` + `VIBRATE` only (zero `INTERNET`).
