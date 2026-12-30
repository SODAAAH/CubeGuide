# CubeGuide

**CubeGuide** is an offline-first native Android AR Rubik's Cube (3×3×3) solving application engineered for the **POCO X6 5G (`garnet`, Snapdragon 7s Gen 2, Adreno 710, 120 Hz AMOLED, Android 16)**.

Core flow: **SCAN → VERIFY → SOLVE → FOLLOW THE AR ARROW → COMPLETE**

## Project Structure

- `app/` — Native Android application (Kotlin, Jetpack Compose Material 3, CameraX, OpenCV 4.12.0, OpenGL ES 3.0, SQLite, DataStore)
- `rust/cubeguide_solver/` — Isolated native Rust solver crate integrating Chen Shuang's MIT-licensed `min2phase` engine with JNI bindings (`libcubeguide_solver.so`)
- `scripts/build-rust-android.ps1` — Cross-compilation script building `arm64-v8a` and `x86_64` `.so` libraries with Android NDK
- `ARCHITECTURE.md` — System architecture and critical evaluation of blueprint trade-offs
- `POCO_X6_5G_OPTIMIZATION.md` — Snapdragon 7s Gen 2, Adreno 710, thermal, and memory notes
- `THIRD_PARTY_LICENSES.md` — Verified permissive dependency and license inventory
- `TEST_RESULTS.md` — Actual automated test execution evidence
- `KNOWN_LIMITATIONS.md` — Honest technical and device-testing limitations

## Prerequisites

- **JDK**: 17+ (tested on Temurin JDK 25 with Gradle 9.1.0 & AGP 9.0.1)
- **Android SDK**: `compileSdk 36` (`platforms;android-36`, `build-tools;36.0.0`)
- **Android NDK**: `27.2.12479018` (only required when rebuilding the Rust `.so` binaries; prebuilt `arm64-v8a` and `x86_64` binaries are included in `app/src/main/jniLibs/`)
- **Rust Toolchain**: `rustc` / `cargo` with `aarch64-linux-android` and `x86_64-linux-android` targets

## Build & Test Commands

### 1. Rebuild & Test the Native Rust Solver
```powershell
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release -- --nocapture
powershell -ExecutionPolicy Bypass -File scripts\build-rust-android.ps1 -Release
```

### 2. Run Kotlin JVM Unit Tests
```powershell
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
.\gradlew.bat testDebugUnitTest --no-daemon
```

### 3. Build Debug & Signed Release APKs
```powershell
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
.\gradlew.bat assembleDebug assembleRelease --no-daemon
```

Generated APK locations:
- **Release APK (ARM64, signed, R8-minified, 27.72 MB)**: `app/build/outputs/apk/release/app-release.apk`
- **Debug APK (`arm64-v8a` + `x86_64`, 146.98 MB)**: `app/build/outputs/apk/debug/app-debug.apk`
- **Instrumentation Test APK (2.13 MB)**: `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk`

### 4. Install & Test on a Connected POCO X6 5G via ADB
```powershell
adb install -r app\build\outputs\apk\release\app-release.apk
.\gradlew.bat connectedDebugAndroidTest --no-daemon
```

## Signing Note
Local release keystores (`*.jks`, `*.keystore`, `keystore.properties`) are excluded from version control via `.gitignore`. To produce a signed release APK after cloning, create a `keystore.properties` file pointing to your release keystore (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`), or generate a local `cubeguide-release.jks` keystore in the project root.
