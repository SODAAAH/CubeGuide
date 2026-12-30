<p align="center">
  <img src="docs/assets/banner.svg" alt="CubeGuide — Offline AR Rubik's Cube solver for Android" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SODAAAH/CubeGuide/releases/latest"><img src="https://img.shields.io/github/v/release/SODAAAH/CubeGuide?style=flat-square&label=Latest%20Release&color=38BDF8" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Android-5.0%20--%2016%20(API%2021--36)-22C55E?style=flat-square" alt="Android 5.0 to 16" />
  <img src="https://img.shields.io/badge/ABIs-arm64%20%7C%20armv7%20%7C%20x86%20%7C%20x86__64-64748B?style=flat-square" alt="Supported ABIs" />
  <img src="https://img.shields.io/badge/Privacy-Zero%20INTERNET%20Permission-2DD4BF?style=flat-square" alt="100% Offline" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License" /></a>
</p>

<p align="center">
  <strong>Scan any 3×3 Rubik's Cube with your camera and follow clear, one-turn-at-a-time 3D and AR guidance — no cube notation, account, or internet connection required.</strong>
</p>

<p align="center">
  <a href="#download">Download</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#architecture">Architecture</a> ·
  <a href="docs/README.md">Documentation</a> ·
  <a href="CONTRIBUTING.md">Contributing</a>
</p>

---

## Screenshots

> Actual rendered **`v1.3.0`** captures from the Android 16 emulator (`1220×2712`, `UiAuditScreenshotTest`). Emulator screenshots verify UI layout and 3D rendering, not physical camera lighting or AR tracking accuracy — see [TEST_RESULTS.md](TEST_RESULTS.md) for physical POCO X6 5G history.

| Home | Full-Frame Scanner | Scan Progress (3/6) | 3D Verification |
| :---: | :---: | :---: | :---: |
| <img src="screenshots/home.png" width="200" alt="Home screen with recent solves" /> | <img src="screenshots/scanner-detected.png" width="200" alt="Full-frame cube detection" /> | <img src="screenshots/scanner-progress.png" width="200" alt="Order-independent 3 of 6 progress" /> | <img src="screenshots/verification.png" width="200" alt="3D cube verification and sticker editor" /> |

| Solve Config | AR Solving | Expanded 3D Demo | Orientation Assistant |
| :---: | :---: | :---: | :---: |
| <img src="screenshots/solve-config.png" width="200" alt="Solve configuration screen" /> | <img src="screenshots/ar-solving.png" width="200" alt="Live AR solving with 3D demo" /> | <img src="screenshots/ar-demo-expanded.png" width="200" alt="Expanded interactive 3D demo cube" /> | <img src="screenshots/orientation-assistant.png" width="200" alt="Step-by-step whole-cube orientation assistant" /> |

<details>
<summary>More screens (Solved, History, Settings)</summary>

| Solved Summary | Solve History | Settings & Diagnostics |
| :---: | :---: | :---: |
| <img src="screenshots/solved.png" width="200" alt="Solved completion screen" /> | <img src="screenshots/history.png" width="200" alt="Offline solve history" /> | <img src="screenshots/settings.png" width="200" alt="Settings and hardware diagnostics" /> |

</details>

---

## Download

Get the latest published build from the **[Releases page](https://github.com/SODAAAH/CubeGuide/releases/latest)**:

| Release Status | File | Devices | Size |
| :--- | :--- | :--- | :---: |
| **Current public Latest (`v1.1.0`)** | `CubeGuide-v1.1.0-arm64-release.apk` | Android 9+ (`API 28+`), `arm64-v8a` | `27.85 MB` |
| **`v1.3.0` local candidate** *(pending release)* | `app-arm64-v8a-release.apk` | Android 5.0+ (`API 21+`), `arm64-v8a` | `11.54 MB` |
| **`v1.3.0` local candidate** *(pending release)* | `app-armeabi-v7a-release.apk` | Android 5.0+ (`API 21+`), 32-bit ARM | `9.95 MB` |
| **`v1.3.0` local candidate** *(pending release)* | `app-universal-release.apk` | Android 5.0+ (`API 21+`), all 4 ABIs | `59.06 MB` |
| **`v1.3.0` local candidate** *(pending release)* | `app-release.aab` | Google Play (16 KB ELF aligned) | `61.57 MB` |

See [docs/INSTALLATION.md](docs/INSTALLATION.md) for architecture selection and SHA-256 verification commands.

---

## What CubeGuide Does

- **Full-frame, order-independent scanning** — Show any face anywhere inside the camera view in any order. Center-color CIELAB signatures identify faces, reject duplicates across rotations, and support both stickered and stickerless cubes (including nonstandard layouts like Japanese schemes).
- **5-gate anti-false-positive protection** — Geometry, 3×3 grid consistency, CIEDE2000 color confidence, blur/glare checks, and temporal stability prevent walls, desks, and keyboards from auto-capturing.
- **Interactive 3D verification** — Inspect your reconstructed cube in 3D, tap any sticker to fix uncertain colors, and read plain-language validation messages with optional technical details.
- **Native Rust two-phase solver** — Fast offline `min2phase` solver with **Fast Practical Solve** (~20 ms avg on POCO X6 5G) and **Fewest Moves** (up to 3.5 s search, strictly labeled *Shortest Found — Near-Optimal*). Every solution is replay-verified in both Rust and Kotlin.
- **One-step-at-a-time visual tutor** — Pairs plain-language instructions with bold, dark-outlined curved arrows on a persistent interactive 3D demo (**Normal / Slow 0.45× / Very Slow 0.25×**, Pause, Replay, Reset, Expand). Repositioning prompts show strictly one 90° whole-cube rotation at a time using your cube's real colors.
- **Shared tracking & mistake recovery** — OpenCV Pyramidal Lucas-Kanade optical flow tracks the physical cube during solving, hides AR arrows cleanly on tracking loss, and pauses on observable wrong moves with Observed vs Expected 3D comparison, Undo arrow, and replanning.
- **Broad Android compatibility & accessibility** — Supports Android 5.0–16, OpenGL ES 2.0 baseline and 3.0+ enhanced shaders, adaptive thermal/memory scaling, colorblind glyphs, haptic cues, and TTS voice prompts.

---

## How It Works

```text
Scan any 6 faces  →  Verify in 3D  →  Solve in Rust  →  Follow 1 turn at a time  →  Solved
```

| Stage | Subsystem | Key Details |
| :--- | :--- | :--- |
| 1. Capture & Detect | CameraX + OpenCV 4.12 | Full-frame multi-cue search, perspective homography, blur/glare gates |
| 2. Identify & Reconstruct | CIEDE2000 + Hungarian + Backtracking | Order-independent 6-face registry, 5-gate cubology legality check |
| 3. Solve | `rust/cubeguide_solver` (`MIT`) | `min2phase` IDA*, 4 Android ABIs, atomic cancel, double replay check |
| 4. Guide & Verify | OpenGL ES 2.0/3.0 + LK Optical Flow | `MoveGuidanceModel` single source of truth, `OrientationGuidanceMachine` |

---

## Architecture

```mermaid
flowchart LR
    UI["Compose Material 3 UI"] --> VM["AppViewModel"]
    VM --> Solver["Rust min2phase<br/>4 ABIs"]
    VM --> Vision["CameraX + OpenCV 4.12<br/>+ LK Optical Flow"]
    VM --> Render["OpenGL ES 2.0 / 3.0<br/>3D & AR Arrows"]
    Vision -. "optional scaffold<br/>(no weights in v1.3.0)" .-> ML["LiteRT Bridge<br/>API 24+"]
```

Read the full breakdown in [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) and [ARCHITECTURE.md](ARCHITECTURE.md).

---

## Tech Stack & Compatibility

| Layer | Technology |
| :--- | :--- |
| UI & State | Kotlin `2.3.20`, Jetpack Compose BOM `2025.05.01`, Material 3, DataStore `1.1.7`, SQLite |
| Camera & CV | CameraX `1.4.2`, OpenCV `4.12.0` (`Apache-2.0`), clean-room CIEDE2000, Hungarian, 1€ filter |
| Native Solver | Rust (`edition 2021`), `cs0x7f/min2phase_rust` (`MIT`), `jni 0.21` |
| Graphics | Native OpenGL ES 2.0 baseline (`GLTextureView`) & OpenGL ES 3.0+ enhanced path |
| Compatibility | `minSdk 21` (Android 5.0), `targetSdk 36` (Android 16), `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` |
| Primary Test Device | POCO X6 5G (`garnet`, Snapdragon 7s Gen 2, Adreno 710, Android 16) |
| Build System | Gradle `9.1.0`, AGP `9.0.1`, JDK 17+ (tested on Temurin JDK 25), NDK `27.2.12479018` |

---

## Build from Source & Testing

```powershell
# Set JDK 17+ and Android SDK (Windows PowerShell)
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-25.0.4.101-hotspot"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"

# Run native Rust solver tests (prebuilt .so libs for all 4 ABIs are included)
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release

# Run Kotlin JVM unit tests
.\gradlew.bat testDebugUnitTest --no-daemon

# Build Debug APK & Google Play AAB
.\gradlew.bat assembleDebug bundleRelease --no-daemon

# Build per-ABI Release APKs
.\gradlew.bat assembleRelease -PenableAbiSplits=true --no-daemon

# Run Phase 2 ML unit tests (no TensorFlow required)
python -m pytest ml/tests/test_ml_pipeline.py -v
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md) and [docs/TESTING.md](docs/TESTING.md) for full instructions.

---

## Performance & Privacy

- **Measured baselines**: Rust solver averages `~19.7 ms` on POCO X6 5G (`v1.1.0` prior session) and `P95 = 30 ms` (`19.41 HTM` mean) on host release tests. Android 16 emulator OpenCV LK optical flow runs in `8.95 ms`. See [docs/PERFORMANCE.md](docs/PERFORMANCE.md) and [TEST_RESULTS.md](TEST_RESULTS.md).
- **100% offline privacy**: `AndroidManifest.xml` declares only `CAMERA` and `VIBRATE` — **zero `INTERNET` permission**. Camera frames stay in RAM; SQLite solve history is excluded from cloud backups. See [docs/PRIVACY.md](docs/PRIVACY.md).

---

## Known Limitations & ML Status

- **Physical `v1.3.0` re-validation pending**: POCO X6 5G (`v1.1.0` passed full live scanning) and older ARMv7/GLES 2.0 phones have not yet run `v1.3.0` handheld tests.
- **No bundled AI weights yet**: `ml/` contains the Phase 2 MobileNetV3-Small training, evaluation, and Colab T4 pipeline (`CONDITIONAL GO` for synthetic-bootstrapped training only; `0` real 4-corner annotations). `v1.3.0` runs Classical Multi-Cue OpenCV + LK optical flow.
- **Single-camera geometry limits**: Back-face (`B`) moves and strictly face-on `F` vs `Z` turns cannot be distinguished from one fixed view without tilting or tapping `Next`.

See [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md), [docs/ROADMAP.md](docs/ROADMAP.md), and [ml/README.md](ml/README.md).

---

## Documentation

Browse the full index in **[docs/README.md](docs/README.md)**, including [Changelog](CHANGELOG.md), [Security Policy](SECURITY.md), [Code of Conduct](CODE_OF_CONDUCT.md), [Repository Audit](REPOSITORY_AUDIT.md), [Compatibility Report](COMPATIBILITY_REPORT.md), [Recognition Quality Report](RECOGNITION_QUALITY_REPORT.md), and [Play Release Readiness](PLAY_RELEASE_READINESS.md).

---

## Contributing & Licensing

Contributions are welcome — read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.

- **Third-party dependencies**: Every runtime library uses a permissive license (`MIT` or `Apache-2.0`). See [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) and [NOTICE](NOTICE) for the complete inventory, including Chen Shuang's MIT-licensed `min2phase_rust`, Apache-2.0 OpenCV `4.12.0`, CameraX `1.4.2`, and Jetpack Compose.
- **Project license**: Licensed under the **[Apache License 2.0](LICENSE)** (third-party components retain their original licenses, including `rust/cubeguide_solver/LICENSE-MIN2PHASE`).
