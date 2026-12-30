# Contributing to CubeGuide

Thanks for helping improve CubeGuide. Whether you are fixing a bug, sharpening computer-vision accuracy, improving beginner UX, or refining docs, keep changes focused, tested, and honest about what was verified on emulators versus physical hardware.

---

## Development Environment

| Tool | Requirement | Notes |
| :--- | :--- | :--- |
| **JDK** | 17+ | Tested with Temurin JDK 25 (`JAVA_HOME` must point to JDK 17+, not Java 8) |
| **Android SDK** | `compileSdk 36` | `platforms;android-36`, `build-tools;36.0.0` |
| **Gradle** | Wrapper (`./gradlew`) | Gradle `9.1.0`, AGP `9.0.1`, Kotlin `2.3.20` |
| **Rust** *(optional)* | Stable + Android targets | Needed only when modifying `rust/cubeguide_solver/` (prebuilt `.so` libs included) |
| **Android NDK** *(optional)* | `27.2.12479018` | Needed only for rebuilding Rust `.so` binaries |
| **Python** *(optional)* | 3.11+ (`numpy`, `pillow`, `pytest`) | Needed only for `ml/` unit tests (TensorFlow runs on Google Colab GPU, not locally) |

## Quick Start

```powershell
# 1. Run Kotlin JVM unit tests
.\gradlew.bat testDebugUnitTest --no-daemon

# 2. Run native Rust solver tests
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release

# 3. Run Python ML pipeline unit tests (no TensorFlow required)
python -m pytest ml/tests/test_ml_pipeline.py -v

# 4. Build Debug APK
.\gradlew.bat assembleDebug --no-daemon
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) for rebuilding Android Rust `.so` libraries and running instrumented emulator/device tests.

## Coding Conventions

- **Kotlin**: Idiomatic Kotlin with Jetpack Compose Material 3, immutable UI state, zero unnecessary main-thread blocking, and clear KDoc where behavior is non-obvious.
- **Rust**: Run `cargo fmt --check` and `cargo clippy --all-targets` before opening a PR touching `rust/`. Keep JNI boundaries panic-safe.
- **Privacy**: Never introduce `INTERNET` permission, cloud telemetry, ads, or unapproved third-party SDKs.
- **Licensing**: Every runtime dependency must be permissively licensed (`MIT`, `Apache-2.0`, `BSD`). Do not add GPL/AGPL code or libraries.
- **Honesty**: Never commit fabricated benchmarks, synthetic metrics disguised as real-world scores, or mock screenshots.

## Branches & Commits

- Branch from `main` using descriptive prefixes:
  - `feat/<short-name>`
  - `fix/<short-name>`
  - `docs/<short-name>`
  - `chore/<short-name>`
  - `perf/<short-name>`
  - `test/<short-name>`
- Use clear imperative commit messages matching repository history, e.g.:
  - `Fix scanner lifecycle teardown race on OpenCV Mat release`
  - `Add GLES 2.0 static shader compliance test`

## Pull Request Process

1. Keep PRs small and scoped to one problem or feature.
2. Add or update unit/regression tests for behavior changes.
3. Run the relevant local checks (`testDebugUnitTest`, `cargo test`, `pytest`) and record actual results in the PR template.
4. Include real screenshots (emulator or physical device, clearly labeled) for UI changes.
5. Never commit signing keystores (`*.jks`, `*.keystore`), `keystore.properties`, `local.properties`, API keys, raw ML datasets (`ml/raw_downloads/`), or large temporary artifacts.

## Reporting Bugs

Use the [Bug Report](.github/ISSUE_TEMPLATE/bug_report.yml) form and include Android version, device model/ABI, cube type (stickered/stickerless, lighting), and clear reproduction steps. Never attach private personal data or sensitive logs.
