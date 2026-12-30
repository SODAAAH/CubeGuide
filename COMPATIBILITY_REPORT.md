# CubeGuide Universal Android Compatibility Report (`v1.3.0`)

This report documents the verified architecture, dependency audit, native ABI coverage, 16 KB page-size compliance, runtime adaptation, distribution artifacts, and honest testing status for CubeGuide's broad Android compatibility (**Android 5.0 API 21 through Android 16 API 36**).

---

## 1. Minimum Android Version (`minSdk`) & Dependency Audit

| Dependency | Version | Verified `minSdk` | Compatibility Role |
| :--- | :--- | :---: | :--- |
| **Jetpack Compose BOM** | **`2025.05.01`** (Compose 1.8.2, Material3 1.3.2) | **21** | Declarative UI across Android 5.0–16 |
| **AndroidX CameraX** | **`1.4.2`** (`core`, `camera2`, `lifecycle`, `view`) | **21** | `ResolutionSelector`, `Camera2Interop`, `PreviewView` |
| **AndroidX Core KTX / Activity / Lifecycle / DataStore** | `1.16.0` / `1.10.1` / `2.9.1` / `1.1.7` | **21** | Edge-to-edge UI, ViewModel, offline persistence |
| **OpenCV Android (`org.opencv:opencv`)** | `4.12.0` | **21** | `core`, `imgproc`, `calib3d`, `video` (`calcOpticalFlowPyrLK`) |
| **Rust Solver (`libcubeguide_solver.so`)** | NDK `27.2.12479018` API 21 clang linkers | **21** | Only `libc.so` + `libdl.so`; zero API 22+ symbols |
| **LiteRT MobileNetV3-Small Bridge (Optional Stage A)** | API 24+ runtime bridge (`NeuralFaceKeypointDetector.kt`) | **21 (no-op fallback < 24)** | Preserves API 21 & `armeabi-v7a` compatibility while ready for future trained `< 10 MB` INT8 weights |

### Runtime API Guards (API 21–30)
- **`FeedbackController.kt`**: Guards `VibrationEffect` (API 26+) and `EFFECT_CLICK` (API 29+) with legacy `Vibrator.vibrate(...)` fallback on API 21–25.
- **`Camera2InteropHelper.kt`**: Guards AE/AWB lock flags (API 23+), `LEVEL_3` (API 24+), `LEVEL_EXTERNAL` (API 28+), and `LENS_INTRINSIC_CALIBRATION` (API 28+) with focal-length/sensor-size and pinhole fallbacks.
- **`ThermalGovernor.kt`**: Guards `currentThermalStatus` (API 29+) and `getThermalHeadroom(10)` (API 30+) with `ThermalTier.COOL` fallback on API 21–28.
- **`AndroidManifest.xml`**: Declares `uses-gl-es: 0x00020000` (OpenGL ES 2.0 baseline), `targetSdk = 36`, `CAMERA` + `VIBRATE` only, zero `INTERNET`.

---

## 2. CPU Architecture, Native Binary & 16 KB ELF Page-Size Audit

Every ABI packages `libcubeguide_solver.so`, `libopencv_java4.so`, and `libc++_shared.so`; `llvm-readobj -l` verified **100% (`14/14`)** of 64-bit `.so` libraries (`arm64-v8a` & `x86_64`, including AndroidX helper `.so`s) have **`Alignment: 16384`** across all `PT_LOAD` segments:

| ABI | Target Triple | ELF Class / Machine | `libcubeguide_solver.so` | `libopencv_java4.so` | `libc++_shared.so` | 16 KB `PT_LOAD` Align | JNI Exports (7/7) |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`arm64-v8a`** | `aarch64-linux-android` | 64-bit `EM_AARCH64` | 506.6 KB | 22.38 MB | 1.23 MB | **Verified (16384 B, all 7 `.so`s)** | Verified |
| **`armeabi-v7a`** | `armv7-linux-androideabi` | 32-bit `EM_ARM` | 362.5 KB | 14.90 MB | 0.83 MB | N/A (32-bit) | Verified |
| **`x86_64`** | `x86_64-linux-android` | 64-bit `EM_X86_64` | 557.7 KB | 53.24 MB | 1.19 MB | **Verified (16384 B, all 7 `.so`s)** | Verified |
| **`x86`** | `i686-linux-android` | 32-bit `EM_386` | 565.0 KB | 39.79 MB | 1.20 MB | N/A (32-bit) | Verified |

---

## 3. Centralized Runtime Adaptation (`DeviceCapabilityManager`)

Inspects real measured hardware signals (API level, ABIs, cores, RAM, `isLowRamDevice`, OpenGL ES version, display refresh rate, smallest width, Camera2 level/AF/YUV sizes, GPU renderer, thermal status, and `onTrimMemory`/`onLowMemory`) with **zero brand or model-name allowlists**:

| Tier | Typical Hardware Profile | Graphics Path | Scan / AR Res | CV Interval | Neural Cadence (Future Weights) | Solver Threads | Live AR Overlay | Render FPS |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **HIGH (`Enhanced`)** | ≥5.5 GB RAM, 64-bit, ≥6 cores, GLES 3.0+, API 28+, non-LEGACY cam *(e.g. POCO X6 5G)* | `ENHANCED_GLES3` | `960×540` | `45 ms` / `33 ms` | `320×320` every `6` frames (`2T`) | Up to `4T` (`3.5 s`) | Enabled | Native VSync (`60/120 Hz`) |
| **MID (`Balanced`)** | 3–5 GB RAM, 4–8 cores, GLES 3.0+, API 24+ | `ENHANCED_GLES3` | `640×480` | `75 ms` / `66 ms` | `256×256` every `10` frames (`1T`) | Up to `2T` (`3.0 s`) | Enabled (non-LEGACY) | `60 fps` |
| **LOW (`Compatibility`)** | 1–2 GB RAM, `isLowRamDevice`, 32-bit/≤2 cores, GLES 2.0-only, API 21–23, or `CRITICAL` pressure | `BASELINE_GLES2` | `480×360` | `120 ms` / `110 ms` | Disabled (Classical OpenCV + LK) | `1T` (`2.2 s`) | 3D Cube Fallback | `30 fps` |

- **Dual OpenGL ES Rendering (`GLTextureView`, `Cube3DRenderer`, `CurvedArrowOverlayRenderer`)**:
  - `GLTextureView` hosts embedded 3D cubes cleanly inside Compose rounded cards (eliminating SurfaceFlinger z-order collisions and never calling `eglTerminate` on Android's shared `EGL_DEFAULT_DISPLAY`).
  - Both **`BASELINE_GLES2`** (GLSL ES 1.00, 64 px glyph atlas, 18-segment arrows) and **`ENHANCED_GLES3`** (GLSL ES 3.00, Blinn-Phong + Fresnel rim, 128 px glyph atlas, 32-segment arrows) render watertight 3D volumetric dark-outlined curved arrows with automatic GLES 3 → GLES 2 fallback.

---

## 4. Verified Distribution Artifacts (`v1.3.0`, `versionCode = 4`)

| Artifact | Path | Size | ABIs Included | Signature & Badging | SHA-256 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Google Play AAB** | `app/build/outputs/bundle/release/app-release.aab` | **61.57 MB** | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | `jarsigner` PASS, ABI/density/lang splits enabled | `2ed2ad61077747068e82ad6e9127c7a81a3bd7ad93ff8906f6f63f5ea7d81f80` |
| **ARM64 Release APK** | `app/build/outputs/apk/release/app-arm64-v8a-release.apk` | **11.54 MB** | `arm64-v8a` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS, `minSdk 21`, `targetSdk 36`, GLES `2.0` | `55e367350616a59a627124b250c4e3fecb028e06bc750946ab97f1c14a7fd6de` |
| **ARMv7 Release APK** | `app/build/outputs/apk/release/app-armeabi-v7a-release.apk` | **9.95 MB** | `armeabi-v7a` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS, `minSdk 21`, `targetSdk 36`, GLES `2.0` | `3993ae7596c4615b1b73dd685a5bbc89ac5cde77ad88d0eb25e58a02116efcbe` |
| **Universal Release APK** | `app/build/outputs/apk/release/app-universal-release.apk` | **59.06 MB** | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS, `minSdk 21`, `targetSdk 36`, GLES `2.0` | `9f17c5f3306982db848f697268f673fdab28a63487a4b9a65ddb9faab4a396f4` |
| **Multi-ABI Debug APK** | `app/build/outputs/apk/debug/app-debug.apk` | **82.38 MB** | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | Debug signed, all 4 ABIs | `8ed1ba6b3e898681a3bcd635bbafb5890614c6227de4d3b8774fa1425221bdb3` |

---

## 5. Honest Compatibility Testing Matrix (`v1.3.0`)

| Matrix Dimension | Coverage Type | Verified Result | Notes / Gaps |
| :--- | :--- | :--- | :--- |
| **Rust `min2phase` solver** | Host Release Tests (`cargo test --release`) | **8/8 PASS** (`2.29 s`) | Identical crate cross-compiled cleanly for all 4 Android ABIs at API 21 |
| **Capability Matrix, Step-by-Step Orientation, Hybrid CV & 22-Scenario Benchmark** | Automated JVM Unit Tests (`testDebugUnitTest`) | **82/82 PASS** (`0 fail, 0 err`) | Simulated API 21–36 / 1–8 GB RAM / GLES 2.0–3.0 / LEGACY camera / thermal & memory pressure + 576 orientation pairs |
| **Android 16 Emulator (`cubeguide_poco_x6_api36`, `x86_64`, `1220×2712 @ 480 dpi`)** | Instrumented & Visual QA Tests (`v1.3.0`) | **7/7 AndroidTests PASS** + **4/4 Visual QA PASS** | Verified Rust JNI (`21.1 ms`), OpenCV LK optical flow (`8.95 ms`), 6/6 GLES 2.0 + GLES 3.0 shaders, Compose E2E, and rendered 3D cubes/arrows |
| **Physical POCO X6 5G (`23122PCD1G`, Android 16, `arm64-v8a`, 8 GB)** | Real Physical Device (`v1.1.0` prior session) | **5/5 AndroidTests PASS** + live 6/6 scan (`93.6–98.5 MB PSS`) | Disconnected during `v1.3.0` build; reconnect to run physical handheld `v1.3.0` verification |
| **Physical API 21–33, 32-bit `armeabi-v7a`, GLES 2.0-only, 1–2 GB RAM hardware** | Not Physically Connected | **Not Physically Verified** | Cross-compiled at API 21, ELF/aapt2/apksigner verified, and unit-tested; real physical hardware validation pending |
