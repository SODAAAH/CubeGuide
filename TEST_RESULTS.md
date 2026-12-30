# CubeGuide Test Results

All results below are from actual test executions performed in this workspace. No physical-device automated test runs are claimed because no POCO X6 5G was connected over ADB during this build (the bugs fixed here were reproduced from the user's real-world POCO X6 5G screen recording).

## 1. Native Rust Solver Suite (`cargo test --release`)

Command: `cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release -- --nocapture`

- **Result**: **8 passed, 0 failed, 0 ignored** (1.91 s)
- Key benchmark: `test_random_valid_scrambles_100_replay_and_latency` — 100 random valid cubes, 100% replay verified, all ≤21 HTM, **P95 = 31 ms**, **mean = 19.48 HTM**.
- Verified: solved cube (`ProvenOptimal`, 0 moves), short scrambles, Checkerboard (`6f*`), Superflip (`20f*`), 4-thread Fewest Moves deepening (`ShortestFoundNearOptimal`), invalid states, inverse/half-turns, cancellation.

## 2. Kotlin JVM Unit Test Suite (`./gradlew testDebugUnitTest --rerun-tasks`)

- **Result**: **30 passed, 0 failed, 0 errors, 0 skipped** (total execution time: 3.67 s)
- Breakdown:
  - `CubeFramingAndCoordinateTest` (**3/3 PASS**, 0.050 s):
    - Portrait standalone 3D cube framing across POCO X6 5G Verification (`1100×1580`), Home (`1220×2100`), and narrow (`720×1400`) viewports: isometric width verified within **50–62% of viewport width**, zero corner clipping across 25 orbit orientations, near/far planes enclose full cube.
    - Landscape (`2400×1080`) and square AR Mini-Cube (`240×240`) framing without stretching or clipping.
    - `PreviewToAnalysisMapper` exact `FILL_CENTER` coordinate synchronization on 20:9 portrait preview vs 16:9 upright `ImageAnalysis`.
  - `ScannerFalsePositiveAndGatesTest` (**11/11 PASS**, 2.988 s — real `CubeScanPipeline` on 300×300 RGB pixel buffers, zero mocked detectors):
    1. Blank uniform backgrounds (white, gray, beige walls; with & without quad) — **0 false auto-captures**, manual capture rejected.
    2. Dark background — **0 false auto-captures**, classified `UNKNOWN`, manual capture rejected.
    3. Bright overexposed background — **0 false auto-captures**, manual capture rejected.
    4. Cluttered desk & ChatGPT text monitor (reproducing real-world video bug) — **0 false auto-captures**, manual capture rejected.
    5. Solid colored objects (red book) & diagonal colored stripes — **0 false auto-captures**, fails Gate 2 3×3 grid.
    6. Partial cube visibility (corner clipped at frame edge) — rejected by Gate 1 corner visibility.
    7. Incorrectly aligned / off-center cube — enters `ALIGNING`, never captures.
    8. Heavily blurred cube — rejected by Gate 4 Laplacian sharpness.
    9. Glare-covered stickers — enters `LOW_CONFIDENCE` with glare prompt, never captures.
    10. Valid stickered AND valid stickerless cube faces — progress `CUBE_DETECTED → ANALYZING_COLORS → READY_TO_CAPTURE → CAPTURED` and emit valid `FaceLabObservation`.
    11. Repeated capture of stationary Face 1 — blocked in `WAITING_FOR_NEXT_FACE` for 2+ seconds.
    12. Transition to distinct Face 2 — unlocks cleanly and captures Face 2.
  - `CubeMathAndValidatorTest` (**7/7 PASS**, 0.227 s): 5-gate validator across all 7 invalid-state codes, 200 random scramble replays, 432 orientation move-equivariance checks.
  - `ColorScienceAndResolverTest` (**3/3 PASS**, 0.098 s): Sharma-Wu-Dalal (2005) CIEDE2000 reference vectors, Hungarian $O(n^3)$ optimality, warm 2700K global 54-sticker recovery.
  - `TrackingAndMoveVerificationTest` (**6/6 PASS**, 0.303 s): 1€ filter, MoveVerificationMachine 6-state transitions, solver replay guard.

## 3. APK Packaging & Signing Verification

Verified with Android SDK Build-Tools `36.0.0` (`apksigner`):

| Artifact | Path | Size | Status |
| :--- | :--- | :--- | :--- |
| Release APK | `app/build/outputs/apk/release/app-release.apk` | **27.74 MB** | Built, R8-minified, APK Signature Scheme v2 **VERIFIED** |
| Debug APK | `app/build/outputs/apk/debug/app-debug.apk` | **146.55 MB** | Built (`arm64-v8a` + `x86_64`) |
| AndroidTest APK | `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk` | **2.13 MB** | Compiled & packaged |

- **Release APK SHA-256**: `9308cea173ee25ef6c3e081bc1652da62a55b344eb2ac7e786cff07a38c0d228`
- **Package**: `com.cubeguide.app`, `versionCode=1`, `versionName=1.0.0`, `minSdk=28`, `targetSdk=36` (Android 16)
