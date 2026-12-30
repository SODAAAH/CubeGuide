# CubeGuide Test Results

All results below are from actual test executions performed in this workspace. No physical-device tests are claimed because no POCO X6 5G was connected over ADB during this build.

## 1. Native Rust Solver Suite (`cargo test --release`)

Command: `cargo test --manifest-path rust\cubeguide_solver\Cargo.toml --release -- --nocapture`

- **Result**: **8 passed, 0 failed, 0 ignored**
- Verified cases:
  - `test_solved_cube_proven_optimal_zero_moves` — PASS (0 moves, `ProvenOptimal`, replay verified)
  - `test_single_and_short_scrambles` — PASS (`R`, `R'`, `R2`, `U R' F2`, `R U R' U'`, `F R U R' U' F'`)
  - `test_known_benchmark_states_checkerboard_and_superflip` — PASS (Checkerboard `6f*` & Superflip `20f*`)
  - `test_random_valid_scrambles_100_replay_and_latency` — PASS (100 random valid cubes, 100% replay verified, all ≤21 HTM; unloaded host P95 = **56 ms**, mean = **19.37 HTM**; under heavy parallel Gradle CPU contention P95 = **234 ms**, mean = **19.51 HTM**)
  - `test_fewest_moves_improves_and_labels_honestly` — PASS (4-thread deepening emits live improving progress callbacks, strictly labeled `ShortestFoundNearOptimal`)
  - `test_invalid_states_strictly_rejected` — PASS (invalid length, duplicate centers, twisted corner, flipped edge, parity error, duplicate/mismatched color counts)
  - `test_inverse_and_half_turns` — PASS
  - `test_pre_cancelled_solve_returns_cancelled` — PASS

## 2. Kotlin JVM Unit Test Suite (`./gradlew testDebugUnitTest --rerun-tasks`)

- **Result**: **16 passed, 0 failed, 0 errors, 0 skipped** (total execution time: 0.36 s)
- Breakdown:
  - `CubeMathAndValidatorTest` (**7/7 PASS**, 0.095 s):
    - Solved cube canonical validation
    - Move order, inverses, half-turns, `(R U R' U')^6 == identity`
    - Benchmark scrambles (Checkerboard, Superflip)
    - 200 random valid scrambles validated + inverted replay
    - All 7 invalid-state gates (duplicate centers, color count mismatch, twisted corner, flipped edge, parity mismatch, impossible/duplicate edge, impossible/duplicate corner)
    - All **24 rigid whole-cube orientations** × all **18 HTM moves** (432 exact equivariance assertions)
    - Plain-language instructions & color-anchored dynamic move remapping
  - `ColorScienceAndResolverTest` (**3/3 PASS**, 0.128 s):
    - Exact Sharma, Wu, and Dalal (2005) CIEDE2000 reference vectors (tolerance `< 0.001`)
    - Hungarian $O(n^3)$ minimum-cost assignment optimality
    - Global 54-sticker recovery under simulated 2700K warm tungsten color shift + noise
  - `TrackingAndMoveVerificationTest` (**6/6 PASS**, 0.135 s):
    - 1€ scalar filter static jitter attenuation & dynamic step convergence
    - 1€ pose filter unit quaternion SLERP invariance
    - Move verification 350 ms settle hysteresis (rejects single-frame noise, advances on settled confirmation)
    - Wrong direction & wrong face identification with Undo move & observed replan cube state
    - Incomplete half-turn (`R2` → remaining `R`), whole-cube rotation dynamic remapping, hidden Back-face (`B`) manual gate, and `TRACKING_LOST` handling
    - `CubeSolverRepository` pre-validation blocking, solved 0-move `PROVEN_OPTIMAL` fast path, and corrupted-solution replay rejection

## 3. APK Packaging & Signing Verification

Verified with Android SDK Build-Tools `36.0.0` (`aapt2` and `apksigner`):

| Artifact | Path | Size | Status |
| :--- | :--- | :--- | :--- |
| Release APK | `app/build/outputs/apk/release/app-release.apk` | **27.72 MB** | Built, R8-minified, APK Signature Scheme v2 **VERIFIED** |
| Debug APK | `app/build/outputs/apk/debug/app-debug.apk` | **146.98 MB** | Built (`arm64-v8a` + `x86_64`) |
| AndroidTest APK | `app/build/outputs/apk/androidTest/debug/app-debug-androidTest.apk` | **2.13 MB** | Compiled & packaged (`NativeSolverInstrumentedTest` + `CubeGuideEndToEndUiTest`) |

- **Package ID & Version**: `com.cubeguide.app`, `versionCode=1`, `versionName=1.0.0`, `minSdk=28`, `targetSdk=36` (Android 16)
- **Native Libraries in Release APK**: `lib/arm64-v8a/libcubeguide_solver.so` (506.2 KB), `lib/arm64-v8a/libopencv_java4.so` (22.9 MB), `libc++_shared.so` (1.26 MB)
- **Permissions Verified**: `CAMERA`, `VIBRATE` only (**zero `INTERNET` permission**).

## 4. Physical Device & Emulator Instrumentation Status

- **Physical POCO X6 5G**: Not connected via ADB during this session (`adb devices` returned 0 devices). Real-world camera lighting, thermal soak, and on-device memory/FPS profiling on the POCO X6 5G have **not** been executed yet.
- **Local Emulator (`baonplan_x86_64_api34`)**: Existing AVD failed to start because `Android\Sdk\system-images\android-34\google_apis\x86_64\` is missing on the host machine. Instrumented test classes (`NativeSolverInstrumentedTest` and `CubeGuideEndToEndUiTest`) compiled cleanly into `app-debug-androidTest.apk` and are ready to execute via `.\gradlew.bat connectedDebugAndroidTest` once a POCO X6 5G or healthy emulator is attached.
