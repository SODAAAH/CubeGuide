# Known Limitations & Honest Engineering Scope (`v1.3.0`)

1. **Physical Device Re-Validation Pending for `v1.3.0`**:
   - **`v1.3.0` Verified Scope**: Passed **`8/8` Rust release tests**, **`82/82` Kotlin JVM unit tests** (including the 22-scenario / 9-metric `RecognitionAccuracyBenchmarkTest` and `HybridAiCvArchitectureTest`), and **Android 16 emulator (`cubeguide_poco_x6_api36`, `1220×2712 @ 480 dpi`) instrumented + visual QA verification** (`NativeSolverInstrumentedTest` 6/6 including `8.95 ms` native OpenCV Lucas-Kanade optical flow and 6/6 GLES 2.0 + GLES 3.0 shaders; `CubeGuideEndToEndUiTest` 1/1; `UiAuditScreenshotTest` full visual re-capture).
   - **POCO X6 5G (`23122PCD1G`, Android 16, `arm64-v8a`)**: Passed full live 6/6 camera scanning and AR solving validation on `v1.1.0`, but was physically disconnected during the `v1.2.0` and `v1.3.0` builds. Physical handheld re-verification of `v1.3.0`'s Lucas-Kanade optical flow tracking, illumination compensator, and step-by-step orientation camera verification remains pending until the phone is reconnected.
   - **Legacy / Low-End Physical Hardware**: Devices running Android 5.0–13 (API 21–33), 32-bit `armeabi-v7a` CPUs, OpenGL ES 2.0-only GPUs, and 1–2 GB RAM have been verified via NDK API-21 cross-compilation, ELF/JNI/`aapt2`/`apksigner` checks, and simulated `DeviceCapabilityManager` unit tests, but have not yet been tested on physical legacy hardware.

2. **Hybrid On-Device AI (`MobileNetV3-Small` INT8 LiteRT) Training Status**:
   - CubeGuide `v1.3.0` implements the complete **Stage A–E Hybrid Architecture** (`LiteRtMobileNetV3FaceDetector` API 24+ bridge + `OpticalFlowCornerTracker` + `HybridRedetectionScheduler` + deterministic OpenCV rectification + CIELAB/CIEDE2000 + `CubeStateReconstructor`) shared across both Scanning and Live Solving.
   - **No pre-trained physical-cube MobileNetV3-Small weights are bundled yet**, because no permissively licensed multi-brand 4-corner Rubik's Cube keypoint dataset exists publicly (see [`ml/DATASET_AND_EVALUATION_PROTOCOL.md`](ml/DATASET_AND_EVALUATION_PROTOCOL.md)). Stage A runs on the verified Classical Multi-Cue OpenCV detector until a real multi-brand dataset (`>= 6,000` leak-free labeled frames) is collected, trained via `ml/train_mobilenetv3_cube_keypoints.py`, and proven superior on held-out physical hardware.

3. **OpenCV Module Footprint & 16 KB Page-Size Audit**:
   - CubeGuide uses OpenCV **`core`**, **`imgproc`**, **`calib3d`**, and **`video`** (`Video.calcOpticalFlowPyrLK`); unused modules inside Maven Central `org.opencv:opencv:4.12.0` remain packaged because Android SDK `cmake` is not installed in this build environment for a custom stripped C++ rebuild.
   - Per-ABI splits + Play App Bundle keep standalone ARM APKs compact (**~11.5 MB `arm64-v8a`**, **~9.9 MB `armeabi-v7a`**), and low-RAM devices defer loading OpenCV until the camera screen opens. See [`PLAY_RELEASE_READINESS.md`](PLAY_RELEASE_READINESS.md) for the exact per-`.so` 16 KB ELF LOAD segment alignment audit.

4. **Physical Single-Camera Geometry Limits During Live Solving**:
   - **Back-face moves (`B`, `B'`, `B2`)**: Do not alter front-face stickers visible to a single rear camera. CubeGuide detects back-face steps, orbits the 3D instruction cube to reveal the back layer, and prompts manual `Next` confirmation.
   - **Front-face turns (`F`, `F'`) viewed strictly face-on**: From a single visible front face with no adjacent side stickers visible, a clockwise `F` turn and a whole-cube `Z` roll produce identical front-face sticker patterns. `MoveVerificationMachine` intentionally stays in `WAITING` rather than falsely auto-advancing; tilting the cube slightly or tapping `Next` advances cleanly.
   - **Steep 3-face corner angles (>45° foreshortening)**: Foreshortened side faces intentionally fail Gate 1/2 geometry checks so reliable single-face capture is never corrupted by a distorted side read.

5. **Symmetric / Nonstandard Solved Cube Tie-Breaking**:
   - On any scrambled cube (including nonstandard color arrangements like Japanese schemes), corner/edge piece uniqueness uniquely determines the 3D spatial layout and every face's in-plane rotation in `< 1 ms`. On a completely solved cube (9 identical stickers per face), `CubeStateReconstructor` prioritizes camera-observed multi-face adjacencies first and falls back to standard Western chirality only as a tie-breaker.

6. **Fewest Moves Optimality Labeling**:
   - `Fewest Moves` uses multi-threaded iterative `min2phase` deepening capped by an adaptive time budget (up to `3.5 s`) and is strictly labeled **Shortest Found — Near-Optimal**; only trivial 0–1 move states are labeled **Proven Optimal**.

7. **Portrait Lock Advisory on Android 16 Large-Screen Devices**:
   - `MainActivity` currently declares `android:screenOrientation="portrait"`. On Android 16 (API 36) large-screen devices (`sw >= 600dp`, tablets/foldables), Android ignores orientation restrictions unless explicitly adapted; see [`PLAY_RELEASE_READINESS.md`](PLAY_RELEASE_READINESS.md) for the Google Play tablet/foldable guidance.
