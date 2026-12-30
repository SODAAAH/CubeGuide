# CubeGuide Test Results

All results below are from actual test executions performed in this workspace and on the physical **POCO X6 5G (`23122PCD1G`, `garnet`, Android 16 / API 36, 1220×2712 @ 480 dpi)**.

## 1. Physical POCO X6 5G On-Device Validation (`16f876e8`)

### Hardware Camera Verification (`dumpsys media.camera` — Camera 0)
- `INFO_SUPPORTED_HARDWARE_LEVEL`: **`LEVEL_3`** (full Camera2 pipeline)
- `CONTROL_AE_LOCK_AVAILABLE` / `CONTROL_AWB_LOCK_AVAILABLE`: **`TRUE` / `TRUE`**
- `CONTROL_ZOOM_RATIO_RANGE`: **`[1.0, 10.0]`** (1.0× optical main lens confirmed)
- `LENS_INFO_AVAILABLE_FOCAL_LENGTHS`: **`4.71 mm`**, `SENSOR_INFO_PHYSICAL_SIZE`: **`6.492 × 4.875 mm`**
- `LENS_INFO_MINIMUM_FOCUS_DISTANCE`: **`10.0 diopters` (~10.0 cm)** (12–15 cm working distance verified inside focus range)
- `LENS_INTRINSIC_CALIBRATION`: **`[3354.70, 3354.70, 2312.0, 1736.0, 0.0]`** (native factory calibration consumed by `Camera2InteropHelper`)

### Instrumented Tests & ARM64 Benchmarks (`./gradlew connectedDebugAndroidTest`)
- **Result**: **4/4 passed, 0 failed, 0 errors** on `23122PCD1G - 16` (6.13 s)
- **Native Rust `min2phase` ARM64 (`libcubeguide_solver.so`)**: 15 random 20-move scrambles, 100% replay verified — **avg = 19.7 ms, P95 = 25 ms, max = 72 ms** (target: P95 ≤300 ms).
- **OpenCV 4.12 ARM64 Full-Frame 540×960 Detection**: off-center rotated cube localized cleanly — **avg = 36.6 ms**.
- **Compose End-to-End UI (`CubeGuideEndToEndUiTest`)**: Home → Settings → Learn → Manual Setup → Verification → Random Scramble → Solve Config → Native Solve → AR Solving (`Next`) — **PASS**.

### Live Camera Validation (Physical Stickerless Cube + Cluttered Monitor/Keyboard Background)
- **Verified on real rear camera**:
  - **Zero false captures** on live dark code monitor & 60-key mechanical keyboard directly behind the cube.
  - Dynamic tracking polygon and perspective 3×3 grid locked accurately onto a real **stickerless** Rubik's Cube (`grid=12/12`, `std=0.8–1.0`, `glare=0.00`), accurately reading all 9 sticker colors and automatically capturing multiple distinct faces with hardware AE/AWB lock engaged.
  - 6-face duplicate protection verified live (`Face Front already captured — rotate cube`).
  - Live scanner memory footprint (`dumpsys meminfo`): **TOTAL PSS = 163.8 MB** (target ≤300 MB).
- **Three real-world issues caught from live telemetry and fixed in the subsequent tuned build**:
  1. Single-frame contour flicker & redundant candidate evaluation (`150–188 ms` spikes) → fixed by caching `CandidateEval`, removing redundant 0.5× resize on already-subsampled `360×640` frames, and verifying `tracker.predictedCorners` through full Gates 1–4 when locked (`roi=true`).
  2. Scale-dependent Laplacian sharpness (`sharp=9.3–18.6` falsely flagged as blurry on sharp distant `108–122 px` stickerless cubes) → fixed with scale-aware `(side/300)²` sharpness floor (`7.5..22.0`).
  3. Saturated dark Blue stickers triggering `Too dark` under locked AE → restricted `MIN_TILE_L` rejection to low-chroma dark tiles (`chroma < 18.0`).

## 2. Native Rust Solver Suite (`cargo test --release`)

- **Result**: **8 passed, 0 failed, 0 ignored** (1.64 s)
- 100 random valid cubes, 100% replay verified, all ≤21 HTM, **P95 = 29 ms**, **mean = 19.65 HTM**.

## 3. Kotlin JVM Unit Test Suite (`./gradlew testDebugUnitTest --rerun-tasks`)

- **Result**: **40 passed, 0 failed, 0 errors, 0 skipped** (re-run after live-camera tuning):
  - `FullFrameScannerTest`: **9/9 PASS** (all 18 full-frame scenarios on real 540×960 RGB scenes; 20.40 ms/frame isolated JVM avg).
  - `ScannerFalsePositiveAndGatesTest`: **11/11 PASS**
  - `CubeFramingAndCoordinateTest`: **4/4 PASS** (bidirectional `Preview ↔ Analysis` exact inverse + standalone 3D framing).
  - `CubeMathAndValidatorTest`: **7/7 PASS**
  - `ColorScienceAndResolverTest`: **3/3 PASS**
  - `TrackingAndMoveVerificationTest`: **6/6 PASS**

## 4. APK Packaging & Signing Verification

Verified with Android SDK Build-Tools `36.0.0` (`apksigner` + `aapt2`):

| Artifact | Path | Size | SHA-256 | Status |
| :--- | :--- | :--- | :--- | :--- |
| Release APK | `app/build/outputs/apk/release/app-release.apk` | **27.79 MB** | `d2d77002d659028dade91da475f4dcf38a31c789e735ebbc88fd2cc0551ef0e0` | R8-minified, `arm64-v8a`, v2-signed **VERIFIED** |
| Debug APK | `app/build/outputs/apk/debug/app-debug.apk` | **146.66 MB** | Built alongside post-tuning verification | `arm64-v8a` + `x86_64` |

- **Package**: `com.cubeguide.app`, `versionCode=1`, `versionName=1.0.0`, `minSdk=28`, `targetSdk=36` (Android 16), `CAMERA` + `VIBRATE` only (zero `INTERNET`).
