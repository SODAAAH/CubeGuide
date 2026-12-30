# Development Guide

## Prerequisites
- **JDK 17+** (tested with Temurin JDK 25; Gradle `9.1.0`, AGP `9.0.1`, Kotlin `2.3.20`). On Windows where Java 8 may be first on `PATH`, set `$env:JAVA_HOME` explicitly to your JDK 17+ directory.
- **Android SDK:** `compileSdk 36`, `platforms;android-36`, `build-tools;36.0.0`.
- **Rust + Android NDK `27.2.12479018`** *(only needed when editing `rust/cubeguide_solver/` — prebuilt `.so` libraries for all 4 ABIs are already checked into `app/src/main/jniLibs/`)*:
  - Targets: `aarch64-linux-android`, `armv7-linux-androideabi`, `x86_64-linux-android`, `i686-linux-android`.
- **Python 3.11+** *(only for `ml/` unit tests & data tooling)*: `numpy`, `pillow`, `pytest`. Do **not** install TensorFlow on CPU-only developer PCs; GPU training runs in Google Colab ([ml/COLAB_SETUP_GUIDE.md](../ml/COLAB_SETUP_GUIDE.md)).

## Common Commands (Windows PowerShell)

```powershell
# Set JDK 17+ and Android SDK
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-25.0.4.101-hotspot"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"

# Test Rust solver & optionally rebuild all 4 Android ABIs
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release
powershell -ExecutionPolicy Bypass -File scripts\build-rust-android.ps1 -Release

# Run Kotlin JVM unit tests
.\gradlew.bat testDebugUnitTest --no-daemon

# Build Debug APK, Play AAB, and per-ABI Release APKs
.\gradlew.bat assembleDebug bundleRelease --no-daemon
.\gradlew.bat assembleRelease -PenableAbiSplits=true --no-daemon

# Run instrumented tests on connected device or emulator
.\gradlew.bat connectedDebugAndroidTest --no-daemon

# Run Phase 2 ML unit tests (pure Python/NumPy)
python -m pytest ml/tests/test_ml_pipeline.py -v
```

## Signing Release Builds Locally
Never commit keystores or passwords. Create a gitignored `keystore.properties` in the repo root:
```properties
storeFile=cubeguide-release.jks
storePassword=<your-store-password>
keyAlias=<your-key-alias>
keyPassword=<your-key-password>
```
See [SECURITY.md](../SECURITY.md) and [REPOSITORY_AUDIT.md](../REPOSITORY_AUDIT.md) for the tracked `app/build.gradle.kts` signing-fallback audit item.
