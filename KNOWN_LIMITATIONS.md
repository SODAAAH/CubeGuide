# Known Limitations & Honest Engineering Scope (`v1.3.0` / `feat/pretrained-model-eval`)

1. **Physical Device Re-Validation Pending**:
   - **Verified Automated Scope**: Passed **`8/8` Rust release tests**, **`23/23` ML pipeline pytest tests**, **`114/114` Kotlin JVM unit tests** (including `10/10` end-to-end virtual-camera simulator QA workflows and `5/5` mathematical simulator engine suites), and **Android 16 emulator (`cubeguide_poco_x6_api36`, API 36) verification** (`SimulatorAndBundledAiInstrumentedTest` 3/3 with `5/5` full virtual-camera E2E workflows + `108` live bundled MobileNetV3-Small FP32 inferences + Simulator Compose UI; `NativeSolverInstrumentedTest` 6/6; `CubeGuideEndToEndUiTest` 1/1; signed Release APK cold-launch `0` crashes).
   - **Virtual Camera vs. Physical Camera Distinction**: The integrated 3D virtual-camera simulator verifies algorithmic vision, bundled AI loading/inference, scanning state machine, reconstruction, validation, Rust solving, and move verification on realistic rendered frames (`3.61 px` corner error, `0/6` hard-negative FPs). It does **not** prove physical camera autofocus, real sensor exposure/white balance, physical lens distortion, or handheld real-world tracking reliability. Physical device testing on POCO X6 5G and legacy ARMv7/GLES 2.0 phones remains pending user authorization/connection.

2. **Bundled Hybrid On-Device AI (`MobileNetV3-Small` FP32 ONNX) Scope**:
   - CubeGuide now bundles BOTH Stage-0 (`cube-detector.fp32.onnx`, Apache-2.0, `8.97 MB`) and first-party Stage-A (`cubeguide_mbv3_small_320_fp32.onnx`, `candidate_exp4_headcal`, `4.03 MB`, Keras parity `3.0e-7`) uncompressed inside the APK, running offline via ONNX Runtime CPU (`34–39 ms` on x86_64 emulator) with automatic fallback to Classical Multi-Cue OpenCV 4.12 + CIELAB/CIEDE2000 + Pyramidal LK optical flow.
   - **FP32 vs INT8**: FP32 ONNX is deployed rather than INT8 because INT8 TFLite measured `5.5×` slower on CPU (`22.54 ms` vs `4.11 ms`) with `0.06144` max abs drift vs `3.0e-7` for FP32.
   - **Training Data Honesty**: While all 8 usable raw datasets + expanded 3D PBR 1f/2f/3f all-6-face data (`22,283` records) were used, high-precision 4-corner face labels are still predominantly synthetic/procedural plus `98` derived `hf_seandavidreed` pseudo-labels (`0` manually verified physical 4-corner ground truth). Real-world camera robustness therefore remains backed by deterministic OpenCV rectification, 5-gate verification, and CIEDE2000 color resolution.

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
