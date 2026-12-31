<p align="center">
  <img src="docs/assets/banner.svg" alt="CubeGuide — Offline 3D and AR Rubik's Cube solver for Android" width="100%" />
</p>

<p align="center">
  <a href="https://github.com/SODAAAH/CubeGuide/releases/latest"><img src="https://img.shields.io/github/v/release/SODAAAH/CubeGuide?style=flat-square&label=Latest%20Release&color=38BDF8" alt="Latest Release" /></a>
  <img src="https://img.shields.io/badge/Android-5.0%20--%2016%20(API%2021--36)-22C55E?style=flat-square" alt="Android 5.0 to 16" />
  <img src="https://img.shields.io/badge/ABIs-arm64%20%7C%20armv7%20%7C%20x86%20%7C%20x86__64-64748B?style=flat-square" alt="Supported ABIs" />
  <img src="https://img.shields.io/badge/Privacy-100%25%20Offline-2DD4BF?style=flat-square" alt="100% Offline" />
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-Apache--2.0-blue?style=flat-square" alt="Apache-2.0 License" /></a>
</p>

<p align="center">
  <strong>Scan any 3×3 Rubik's Cube with your camera — or practice in the built-in 3D Cube Simulator — and follow simple, one-turn-at-a-time 3D and AR guidance. No cube notation, account, or internet required.</strong>
</p>

<p align="center">
  <a href="#download">Download</a> ·
  <a href="#screenshots">Screenshots</a> ·
  <a href="#features">Features</a> ·
  <a href="#how-it-works">How It Works</a> ·
  <a href="#build-from-source">Build</a> ·
  <a href="docs/README.md">Docs</a>
</p>

---

## Screenshots

> Fresh **`v1.4.0`** captures rendered on Android 16 (`1220×2712`, `UiAuditScreenshotTest`). Emulator screenshots show real app UI and 3D rendering; see [SIMULATOR_AND_AI_QA_REPORT.md](SIMULATOR_AND_AI_QA_REPORT.md) and [TEST_RESULTS.md](TEST_RESULTS.md) for test details.

| Home | 3D Cube Simulator | Simulator Guided Solve | Full-Frame Scanner |
| :---: | :---: | :---: | :---: |
| <img src="screenshots/home.png" width="200" alt="Home screen with Start Scanning and 3D Cube Simulator" /> | <img src="screenshots/simulator.png" width="200" alt="Interactive 3D Rubik's Cube Simulator scrambled state" /> | <img src="screenshots/simulator-solving.png" width="200" alt="3D Cube Simulator showing step-by-step guided solve with 3D arrow" /> | <img src="screenshots/scanner-detected.png" width="200" alt="Full-frame camera cube detection" /> |

| Scan Progress (3/6) | 3D Verification | Solve Options | Live AR Solving |
| :---: | :---: | :---: | :---: |
| <img src="screenshots/scanner-progress.png" width="200" alt="Scan any 6 faces in any order" /> | <img src="screenshots/verification.png" width="200" alt="Interactive 3D cube check and tap-to-fix colors" /> | <img src="screenshots/solve-config.png" width="200" alt="Fast Solve and Fewest Moves options" /> | <img src="screenshots/ar-solving.png" width="200" alt="Live AR solving with curved 3D turn arrows" /> |

<details>
<summary>More screens (Expanded 3D Demo, Orientation Helper, Solved, History, Settings)</summary>

| Expanded 3D Demo | Orientation Helper | Solved Summary | Solve History | Settings |
| :---: | :---: | :---: | :---: | :---: |
| <img src="screenshots/ar-demo-expanded.png" width="180" alt="Large interactive 3D move demo" /> | <img src="screenshots/orientation-assistant.png" width="180" alt="Step-by-step cube rotation helper" /> | <img src="screenshots/solved.png" width="180" alt="Solved celebration summary" /> | <img src="screenshots/history.png" width="180" alt="Offline solve history" /> | <img src="screenshots/settings.png" width="180" alt="Settings and hardware info" /> |

</details>

---

## Download

Get the latest signed Android APK (`v1.4.0`) from the **[Releases page](https://github.com/SODAAAH/CubeGuide/releases/latest)**:

| File | Best For | Android Support | Size |
| :--- | :--- | :--- | :---: |
| **`app-arm64-v8a-release.apk`** *(Recommended)* | Most modern Android phones (64-bit ARM) | Android 5.0–16 (`API 21+`) | `37.37 MB` |
| `app-armeabi-v7a-release.apk` | Older 32-bit ARM phones | Android 5.0–16 (`API 21+`) | `34.57 MB` |
| `app-universal-release.apk` | Any Android device or emulator if unsure | Android 5.0–16 (`API 21+`) | `127.99 MB` |

Need help picking or installing an APK? Read [docs/INSTALLATION.md](docs/INSTALLATION.md).

---

## Features

- **Interactive 3D Rubik's Cube Simulator** — Practice anytime without a physical cube. Drag to rotate in 3D, scramble with repeatable seeds, make any turn (`U, D, L, R, F, B`, prime `'`, and double `2`), undo/redo, replay, and watch step-by-step guided solutions with curved 3D arrows.
- **Scan Any Side in Any Order** — Point your camera at any face of your cube in any order. CubeGuide detects the cube anywhere in the frame, skips already-scanned sides automatically, and works with both stickered and stickerless cubes.
- **On-Device Offline AI + OpenCV Vision** — Bundles two offline AI models (whole-cube detector + trained MobileNetV3-Small face-corner detector) working alongside OpenCV, CIEDE2000 color matching, and 5 anti-false-positive checks so walls and desks never trigger fake captures.
- **Check & Fix Stickers in 3D** — Spin your scanned cube in 3D before solving and tap any sticker to fix a glare or lighting mistake.
- **Fast Offline Rust Solver** — Solves any valid 3×3 cube in milliseconds right on your phone with two modes: **Fast Practical Solve** (~20 ms) and **Fewest Moves** (up to 3.5 s, labeled *Shortest Found — Near-Optimal*).
- **Beginner-Friendly Step-by-Step Guidance** — Plain-English directions paired with bold curved 3D and AR arrows, adjustable playback speed (**Normal / Slow / Very Slow**), voice prompts, colorblind symbols, and gentle mistake recovery if you make a wrong turn.
- **100% Offline & Private** — Requests only `CAMERA` and `VIBRATE`. Zero `INTERNET` permission, zero accounts, zero tracking, and solve history stays strictly on your device.

---

## How It Works

```text
Scan 6 faces (or open 3D Simulator)  →  Check in 3D  →  Solve offline  →  Follow 1 turn at a time  →  Solved
```

| Step | What Happens Under the Hood |
| :--- | :--- |
| 1. Detect & Scan | CameraX + bundled offline ONNX AI models + OpenCV 4.12 + 5-gate verification |
| 2. Read Colors | CIEDE2000 color matching + automatic 3D face alignment & legality check |
| 3. Solve | Native Rust `min2phase` solver (`MIT`, all 4 Android ABIs), double-checked before display |
| 4. Guide & Practice | OpenGL ES 2.0 / 3.0 interactive 3D cube, AR curved arrows, and built-in 3D Simulator |

For architecture details, see [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

---

## Build from Source

Requires **JDK 17+** (tested on JDK 25) and the **Android SDK** (prebuilt Rust solver `.so` libraries for all 4 ABIs are already included):

```powershell
# 1. Set JDK and Android SDK paths (Windows PowerShell)
$env:JAVA_HOME = "C:\Program Files\Eclipse Adoptium\jdk-25.0.4.101-hotspot"
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"

# 2. Run unit tests (Rust solver + 114 Android JVM tests incl. 3D Simulator E2E)
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release
.\gradlew.bat :app:testDebugUnitTest --no-daemon

# 3. Build Debug and per-ABI Release APKs
.\gradlew.bat :app:assembleDebug :app:assembleRelease -PenableAbiSplits=true --no-daemon
```

See [docs/DEVELOPMENT.md](docs/DEVELOPMENT.md), [docs/TESTING.md](docs/TESTING.md), and [ml/README.md](ml/README.md) for ML training, virtual-camera QA, and emulator testing guides.

---

## Honest Scope & Known Limitations

- **Verified offline & on Android 16 emulator**: `v1.4.0` passed `8/8` Rust solver tests, `23/23` ML pipeline tests, `114/114` Android JVM unit tests (including `10/10` end-to-end virtual-camera simulator solves), `10/10` Android 16 emulator instrumented tests (including `5/5` real-APK AI + OpenCV + Rust end-to-end workflows), and signed Release APK launch (`0` crashes). See [SIMULATOR_AND_AI_QA_REPORT.md](SIMULATOR_AND_AI_QA_REPORT.md).
- **Physical handheld testing**: Emulator and virtual-camera tests verify the app logic and bundled AI models, not physical phone autofocus or real-world room lighting. Live handheld re-testing on physical phones remains pending.
- **Single-camera geometry**: Back-face (`B`) turns and strictly face-on `F` turns cannot be visually distinguished from a single camera angle without tilting the cube or tapping **Next**.

Read the full list in [KNOWN_LIMITATIONS.md](KNOWN_LIMITATIONS.md).

---

## Documentation & License

- **Docs Portal:** [docs/README.md](docs/README.md) · [Installation](docs/INSTALLATION.md) · [FAQ](docs/FAQ.md) · [Privacy](docs/PRIVACY.md) · [Changelog](CHANGELOG.md) · [QA Report](SIMULATOR_AND_AI_QA_REPORT.md)
- **Contributing:** Read [CONTRIBUTING.md](CONTRIBUTING.md) and [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md).
- **License:** Licensed under **[Apache License 2.0](LICENSE)**. All bundled models and libraries use permissive licenses (`Apache-2.0` / `MIT`) — see [NOTICE](NOTICE), [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md), and [app/src/main/assets/models/THIRD_PARTY_ATTRIBUTION.md](app/src/main/assets/models/THIRD_PARTY_ATTRIBUTION.md).
