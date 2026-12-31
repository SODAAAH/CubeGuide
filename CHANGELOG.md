# Changelog

All notable changes to CubeGuide are documented here, reconstructed strictly from Git history, published GitHub releases, and verified local source. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.3.0] — Unreleased *(local build verified, pending release approval)*

### Added
- **Bundled offline AI (`MobileNetV3-Small` FP32 ONNX) + Expanded Multi-Orientation Dataset**:
  - Expanded dataset pipeline (`ml/scripts/generate_expanded_pbr_dataset.py`, `ml/scripts/build_expanded_manifest.py`) covering all 8 usable raw datasets + 2,798 validated multi-orientation 1f/2f/3f all-6-face 3D PBR cubes & 8 confusing hard-negative categories (`22,283` records, `0` cross-split leaks).
  - Trained Stage-1 BN-frozen top-30 unfreeze (`exp3_expanded_v2`) and Stage-2 head calibration (`exp4_headcal`) while preserving baseline (`cacb8ae8...`) and v1 (`2cd5a549...`) checkpoints untouched; evaluated all 4 models on identical held-out partitions (`ml/scripts/evaluate_and_export_models.py`), achieving best NME across all primary/expanded/test partitions and eliminating confusing hard-negative FPs (`49.09% -> 0.0%`).
  - Exported pure FP32 ONNX (`3.0e-7` Keras parity, `4.03 MB`) and bundled uncompressed at `app/src/main/assets/models/cubeguide_mbv3_small_320_fp32.onnx`; implemented `OnnxMobileNetV3FaceDetector` (API 24+ ONNX Runtime CPU bridge) wired into `CubeGuideApplication`, `CubeFaceAnalyzer`, and `ArCubeTracker` alongside Stage-0 `cube-detector.fp32.onnx` and Classical OpenCV fallback.
- **Interactive 3D Rubik's Cube Simulator (`SimulatorScreen`, `CubeSimulatorEngine`)**:
  - Integrated directly into the Android APK (accessible from Home, strictly isolated from real scan/history state): interactive 3D cube, all 18 standard moves (`U/D/L/R/F/B` CW/Prime/Double), reproducible scrambles, undo/redo/replay/reset, solved & invalid-state detection, offline Rust `min2phase` solving, and guided move playback.
- **Automated Virtual-Camera Application QA Harness (`ScanFrameSource`, `VirtualCubeCameraRenderer`, `SimulatorApplicationQaHarness`, `AndroidScanPipelineDriver`)**:
  - Injectable `ScanFrameSource` separating rendered pixels from the hidden ground-truth oracle; drives the real scanning state machine, reconstruction, validation, Rust solver, structured `MoveGuidanceModel` instructions, and `MoveVerificationMachine` strictly through rendered pixels (`10/10` JVM E2E, `5/5` Android 16 emulator E2E, `8/8` positive detections, `0/6` hard-negative FPs).
- **Universal Android compatibility (`minSdk 21` → `targetSdk 36`)**: Lowered minimum Android version from API 28 (Android 9) to API 21 (Android 5.0) across all 4 ABIs (`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`) with `16 KB` ELF page-size alignment verified for Android 15+/16 Google Play App Bundles (`app-release.aab`).
- **Dual OpenGL ES 2.0 / 3.0 rendering paths**: Runtime GPU detection with a static GLSL ES 1.00 baseline renderer (`GLTextureView`) and enhanced OpenGL ES 3.0+ rendering path (`uses-gl-es: 0x20000`).
- **Adaptive hardware & thermal governor**: Added `DeviceCapabilityManager` scaling analysis resolution, tracking frequency, shader tier, and solver thread count to RAM, CPU, GPU, camera level, and thermal pressure. Deferred OpenCV warmup on low-RAM devices.
- **Step-by-step orientation guidance (`OrientationGuidanceMachine`)**: BFS shortest single-step 90° whole-cube rotations across all `24 × 24 = 576` orientation pairs, displaying side-by-side **CURRENT • NEXT 90°** and front-facing **TARGET (FACE YOU)** 3D cubes with Emerald-Teal `ROTATE ENTIRE CUBE` arrows.
- **Shared Hybrid AI + CV architecture scaffold**: Added `HybridCubeRecognitionEngine`, `OpticalFlowCornerTracker` (OpenCV Pyramidal Lucas-Kanade `calcOpticalFlowPyrLK`), `HybridRedetectionScheduler`, `RecognitionConfidenceModel`, and reflection-based API 24+ `LiteRtMobileNetV3FaceDetector` contract bridge. *(No trained `.tflite` weights bundled yet — Classical Multi-Cue OpenCV + LK optical flow remains active.)*
- **Phase 2 offline ML research pipeline (`ml/`)**: Dataset acquisition/cleaning scripts, strict anti-leakage grouping & validation, explicit `is_negative` / supervision masking, domain-balanced sampling, native `tf.train.Checkpoint` resume trainer, 5-slice FP32/INT8 evaluator, safe pure-FP32 export verifier, and resumable Google Colab T4 notebook (`CONDITIONAL GO` for synthetic-bootstrapped training only).
- **Expanded automated tests**: 4 new JVM unit suites (`83/83` total), expanded `NativeSolverInstrumentedTest` (native LK optical flow + GLES 2.0/3.0 shader compilation), and `UiAuditScreenshotTest`.
- **Repository revamp**: Added Apache-2.0 `LICENSE` and `NOTICE` (preserving third-party MIT notices), `docs/` index and guides, community files (`CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`), `.github/` issue/PR templates, Dependabot, CI workflows (`cargo fmt --check` enforced), curated `screenshots/`, and vector branding assets.
- **Security hardening (`SEC-01`)**: Removed hardcoded fallback release-signing literals from `app/build.gradle.kts`; release signing now reads gitignored `keystore.properties` or `RELEASE_*` environment variables only.

### Changed
- **Bold dark-outlined directional arrows**: Higher-contrast volumetric curved arrows with interior-slit elimination, explicit `TURN ONE FACE` vs `ROTATE ENTIRE CUBE` and turn-direction badges, 3-level playback speed (`Normal`, `Slow 0.45×`, `Very Slow 0.25×`), pause/reset, and expandable 3D Demo card.
- **Beginner-friendly validation & history UX**: Plain-language invalid-cube explanations with expandable **Technical details**, outlined Rescan action, Clear All confirmation dialog with Undo, and padded solve-progress card.
- **Release packaging**: Added ABI splits (`app-arm64-v8a-release.apk`, `app-armeabi-v7a-release.apk`, `app-universal-release.apk`) and `noCompress += "tflite"` asset rule.
- **Privacy backup rules**: Excluded local SQLite solve history (`database/`) from cloud Auto Backup in `backup_rules.xml` and `data_extraction_rules.xml`.

### Fixed
- **Stationary tracker-predicted anti-oscillation & neural activation**: Fixed `CubeFaceAnalyzer` and `ArCubeTracker` gating neural inference off when `runtimeProfile == null` without calling `ensureLoaded()`, and fixed `tracker-predicted` corner-agreement matching (`< 0.045 * side`, `priorScore = 1.20`, enabled on periodic full-frame refreshes) in `FullFrameCubeLocator` and `CubeFaceAnalyzer` so stationary cubes no longer oscillate between `edge-contour` and `sticker-cluster` quads mid-hold.
- **Scanner completion stability**: Fixed lifecycle/teardown race when finishing a scan and transitioning to verification/home (`markClosing()` / `nativeLock` guards in `CubeFaceAnalyzer` and `ArCubeTracker`).
- **KDoc accuracy**: Corrected `CubeFaceAnalyzer.kt` header to reflect that live camera frame analysis currently requires OpenCV initialization rather than silently switching to a pure-Kotlin frame analyzer.

---

## [1.1.0] — 2026-12-30 *(published release, `e5cbb05`)*

### Added
- **Order-independent 6-face scanning**: Capture any side in any order; center-color CIELAB identity + rotation-invariant duplicate detection, simultaneous multi-face capture, single-face rescanning, and nonstandard color-scheme support (e.g., Japanese layout).
- **Beginner-friendly visual solving screen**: Plain-language instructions paired with a persistent interactive 3D demo cube, single-chevron 90° and double-chevron 180° curved arrows, **Replay**, **Slow (0.45×)**, **Reset**, and drag-to-rotate controls.
- **Orientation Assistant**: Dedicated 3D positioning guide using actual scanned center colors and wider whole-cube rotation arrows with auto-dismissal on lock.
- **Unified Move Guidance Engine (`MoveGuidanceModel`)**: Single source of truth synchronizing AR arrows, 3D demo cube, subtitles, and TTS coaching.

### Changed
- Improved camera stream alignment (`16:9` matched preview/analysis with `FILL_CENTER` mapping) and tall-screen solving layout (`1220×2712`).
- Updated Learn guide copy for order-independent scanning.

### Fixed
- Fixed AR pose bug from stretched landscape-to-portrait camera intrinsics.
- Fixed OpenCV `SOLVEPNP_IPPE_SQUARE` `Z = 0` front-face plane offset before shifting to cube center.
- Added automatic pause on wrong moves with Observed vs Expected 3D toggle, Undo arrow, and replanning.

---

## [1.0.0] — 2026-12-30 *(published release, `dc85922`)*

### Added
- Initial public release for Android 9+ (`minSdk 28`, `targetSdk 36`, `arm64-v8a`).
- Full-frame automatic cube scanning with zero fixed-reticle requirement and dynamic perspective outline tracking.
- 5-gate anti-false-positive pipeline (cube presence, 3×3 grid, CIEDE2000 color confidence, blur/glare quality, temporal stability).
- Interactive 3D cube verification with tap-to-edit sticker correction and 5-gate cubology validation.
- Native Rust `min2phase` solver (`Fast Practical Solve` and `Fewest Moves` up to 3.5 s with double replay verification).
- Local SQLite solve history, DataStore preferences, colorblind glyphs, haptic/TTS feedback, and thermal governor.
- Accurate 3×3×3 isometric launcher icon (`dc85922`).
- Zero `INTERNET` permission — 100% offline processing.
