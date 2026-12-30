# CubeGuide

**Solve any 3×3 Rubik's Cube with your phone's camera — no experience or cube notation required.**

CubeGuide is a free, offline Android app built with love for the **POCO X6 5G** (and compatible with ARM64 phones running Android 9 or newer). Point your camera at your scrambled cube, let it scan all six sides in any order, and follow clear step-by-step arrows and an animated 3D cube until it is solved.

> **100% Offline & Private** — CubeGuide has **no internet permission**. Everything happens directly on your phone: no accounts, no ads, no tracking, and no photos ever leave your device.

---

## Download

Grab the latest ready-to-install APK from the **[Releases page](https://github.com/SODAAAH/CubeGuide/releases/latest)**:

1. Download **`CubeGuide-v1.1.0-arm64-release.apk`** on your Android phone.
2. Open the downloaded file and allow **Install unknown apps** if Android asks.
3. Launch **CubeGuide**, grant **Camera** permission, and tap **Start Scanning**.

*Requirements: Android 9 (API 28) or newer, 64-bit ARM (`arm64-v8a`) processor, rear camera. Tested directly on POCO X6 5G (Android 16).*

---

## How It Works

**Scan → Check → Choose Speed → Follow the Guide → Solved**

1. **Scan in Any Order**  
   Show any side of your cube anywhere in the camera view — you don't need to line it up inside a box or remember a fixed order. CubeGuide automatically recognizes each side by its center color, skips sides you already scanned, and works with both stickered and stickerless cubes.
2. **Check Your Cube in 3D**  
   Inspect your scanned cube on an interactive 3D model. If lighting made a color look wrong, just tap that sticker to fix it before solving.
3. **Choose How to Solve**  
   - **Fast Practical Solve**: Gives you a valid solution almost instantly (under 300 ms target; ~20 ms average measured on POCO X6 5G).
   - **Fewest Moves**: Spends up to 3.5 seconds searching for a shorter solution.
4. **Follow Clear Visual Guidance**  
   Every step shows:
   - **Plain-language instructions** (like *"Turn the right face counterclockwise"*) with optional notation tucked quietly to the side.
   - **An interactive 3D demo cube** that highlights the exact layer to turn and animates it — complete with **Replay**, **Slow (0.45×)**, **Reset**, and drag-to-rotate controls.
   - **A live camera overlay** that highlights the face and curves an arrow around the turning layer once locked onto the cube.
   - **A cube positioning helper** that shows you how to hold the entire cube using your cube's actual center colors (never twists a layer when asking you to reposition).
   - **Mistake recovery** that pauses automatically if you make a wrong turn, lets you compare **Observed vs. Expected 3D**, undo in one tap, or instantly recalculate from where you are.
5. **Done!**  
   Celebrate on the Solved screen and check your solve history anytime.

---

## Key Features

- **Beginner-Friendly First**: Plain verbs instead of confusing codes like `R'` or `D2` — anyone can solve a cube on their first try.
- **Order-Independent Full-Frame Scanner**: Scans sides in any order, from any angle or position in view, and remembers what it already captured.
- **False-Scan Protection**: Multi-stage checks ignore blank walls, desks, keyboards, blur, glare, and partial hands.
- **Works with Custom Color Schemes**: Supports standard and nonstandard valid cube layouts (such as Japanese color schemes) because it reads your cube's real center colors.
- **Colorblind Symbols & Optional Voice Coaching**: Toggle accessible sticker glyphs, haptics, and spoken step instructions in Settings.
- **Smooth & Thermal-Aware**: Built around a fast native Rust solver, OpenCV 4.12, CameraX, and lightweight OpenGL ES 3.0 graphics tuned for Snapdragon 7s Gen 2 / Adreno 710.

---

## Documentation

Want the technical details? Everything is documented honestly in the repository:

- [`ARCHITECTURE.md`](ARCHITECTURE.md) — How the solver, scanner, 3D renderer, and AR tracking fit together
- [`TEST_RESULTS.md`](TEST_RESULTS.md) — Real automated and on-device POCO X6 5G test measurements
- [`KNOWN_LIMITATIONS.md`](KNOWN_LIMITATIONS.md) — Honest notes on current limits and pending live tests
- [`POCO_X6_5G_OPTIMIZATION.md`](POCO_X6_5G_OPTIMIZATION.md) — Performance, thermal, and memory notes
- [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) — Permissive open-source dependency inventory

---

## Building from Source (For Developers)

<details>
<summary>Show build & test instructions</summary>

### Prerequisites
- **JDK**: 17+ (tested on Temurin JDK 25, Gradle 9.1.0, AGP 9.0.1)
- **Android SDK**: `compileSdk 36` (`platforms;android-36`, `build-tools;36.0.0`)
- **Android NDK**: `27.2.12479018` *(only needed to rebuild the Rust solver; prebuilt `.so` libraries are included)*
- **Rust Toolchain**: `rustc` / `cargo` with `aarch64-linux-android` and `x86_64-linux-android` targets

### Commands

```powershell
# 1. Test (and optionally rebuild) the native Rust solver
cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release
powershell -ExecutionPolicy Bypass -File scripts\build-rust-android.ps1 -Release

# 2. Run Kotlin JVM unit tests
$env:ANDROID_HOME = "$env:LOCALAPPDATA\Android\Sdk"
.\gradlew.bat testDebugUnitTest --no-daemon

# 3. Build Debug & Release APKs
.\gradlew.bat assembleDebug assembleRelease --no-daemon

# 4. Install & run instrumented tests on a connected device
adb install -r app\build\outputs\apk\release\app-release.apk
.\gradlew.bat connectedDebugAndroidTest --no-daemon
```

### Signing Note
Local release keystores (`*.jks`, `*.keystore`, `keystore.properties`) are ignored by Git. To sign your own release build, add a `keystore.properties` file pointing to your keystore (`storeFile`, `storePassword`, `keyAlias`, `keyPassword`).

</details>

---

## Credits & Licensing

Built using permissively licensed open-source libraries including Chen Shuang's MIT-licensed `min2phase_rust` solver, Apache-2.0 OpenCV 4.12.0, AndroidX CameraX, and Jetpack Compose. See [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) for the complete inventory.
