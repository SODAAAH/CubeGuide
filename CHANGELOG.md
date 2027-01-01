# Changelog

All notable changes to CubeGuide are documented here, reconstructed strictly from Git history, published GitHub releases, and verified local source. Format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [1.5.1] — 2027-01-01

### Fixed
- **Back-face detection & automatic orientation reacquisition (`CubeOrientation`, `OrientationGuidanceMachine`, `ArCubeTracker`, `MoveVerificationMachine`)**: Re-enabled hysteresis-protected 24-orientation reacquisition (`220 ms` settle window) during live AR solving so turning the cube around to show a back face (`B`, `B'`, `B2`) updates the active orientation, remaps the move to the visible front face, and restores the live AR arrow. Added multi-face adjacent observation extraction, deterministic tie-breaking for solid/symmetric faces, overlap-gated corner ordering, and optical-flow/quaternion resets when the front center color changes.
- **Physical move verification & automatic step progression (`MoveVerificationMachine`, `SolveProgressionController`, `AppViewModel`)**: Resolved `F`/`F'`/`F2` vs whole-cube `Z`-roll aliasing so turning a front (or turned-around back) face verifies instead of being mistaken for a cube rotation. Added `VerificationPhase` lifecycle states with clear concise HUD messages, explicit `NOT_OBSERVABLE` prompting when a move causes no visible change from the current angle, and full move verification in Manual mode (`"Move verified — tap Next to continue"`). Added monotonic `stepGeneration` concurrency guards so duplicate frames, restarts, step-backs, replans, and delayed callbacks cannot skip steps or double-complete the final move.
- **PnP candidate fallback & stale AR arrow suppression (`ArCubeTracker`, `CurvedArrowOverlayRenderer`, `ArSolvingScreen`)**: Evaluated `SOLVEPNP_IPPE_SQUARE` across ranked candidates with a squareness bonus so a slightly rectangular cluster quad no longer hides crisp `9/9` cube matches (`PNP_REJECT` drops eliminated on emulator tests), relaxed calibrated confidence handling for verified `>= 8/9` matches, and cleared stale AR overlay projection matrices during tracking loss, reorientation, and step transitions.

### Added
- **Functional regression suites (`BackFaceReacquisitionAndAutoAdvanceTest`, `BackFaceAndAutoAdvanceInstrumentedTest`)**: 10 new JVM unit and pixel-only virtual-camera end-to-end tests plus 2 new Android 16 emulator native `ArCubeTracker` tests covering all 24 orientations, nonstandard color schemes, symmetric/solid back faces, `F` vs `Z`-roll, wrong moves, occlusion/blur, manual mode, concurrency guards, and 4-move back-face-to-solved auto-advance with zero manual Next taps.

### Verified
- Rust solver `--release` tests `8/8`, Kotlin JVM `135/135`, Android 16 emulator non-screenshot native tests `12/12` (`BackFaceAndAutoAdvance 2/2`, `NativeSolver 6/6`, `SimulatorAndBundledAi 4/4`), signed `v1.5.1` Release APKs (`versionCode = 7`, uncompressed `.onnx` assets). Automated validation used virtual-camera streams; physical handheld phone testing of `v1.5.1` remains pending.

---

## [1.5.0] — 2027-01-01

### Added
- **Complete Material 3 Expressive Dark Theme redesign**: New centralized dark palette, deliberate varied shape hierarchy, offline tabular typography, reduced-motion aware spring specs (`Color.kt`, `Shape.kt`, `Type.kt`, `Motion.kt`, `Theme.kt`), and reusable components (`CubeGuideComponents.kt`). Wallpaper dynamic color is intentionally disabled to preserve AR cyan contrast (`>= 4.15:1` outlined contrast across all 6 sticker colors and rooms).
- **Adaptive 4-destination navigation (`CubeGuideAdaptiveNavScaffold`)**: Persistent **Home**, **Practice**, **History**, and **Settings** navigation via `NavigationBar` (`<600dp`) and `NavigationRail` (`>=600dp`), automatically hidden during active Scanning, Verification, Solve Config, Live AR Solving, Solved, and Learn workflows.
- **Unfinished solve resume (`HomeScreen`, `AppViewModel`)**: Genuine conditional **"Continue your solve"** card when saving and exiting mid-solve (`Save & Exit` / `Discard` / `Stay`), automatically cleared on completion.
- **Interactive 3D Learn screen (`LearnScreen`)**: Upgraded from text-only reference cards to a live interactive 3D cube stage covering 8 beginner lessons (`Notation`, `Quarter`, `Inverse`, `Half-Turn`, `Whole Cube`, `Scanning`, `AR Arrows`, `Recovery`) with Replay and Speed controls.
- **Redesigned Live AR Solving (`ArSolvingScreen`, `CurvedArrowOverlayRenderer`)**: Minimal top header (`CubeGuide` mark | `STEP X OF Y` + progress | options sheet icon), dominant unobstructed camera view, `#4EE3FF` cyan curved arrow with pure `#000000` outline, projected `180°` anchor badge on half-turns, suppressed arrows on hidden Back faces, distinct `#2DD4BF` teal whole-cube orbital arrow, elevated 3-column bottom instruction card (Notation | Plain English | expandable live 3D mini cube), distinct Previous/Pause/Next controls, and bottom verification status row.
- **Redesigned supporting screens & QA tests**: Polished Scanner, Verification (color names + high-contrast low-confidence borders), Solve Config, Simulator, Solved (honest optimality badge + review sheet), History (mode filter chips + undo snackbar), and Settings (7 grouped sections, collapsed-by-default auto-scrolling diagnostics). Added `DesignSystemAndArGuidanceTest` (exhaustive 18 moves × 24 orientations = 432 checks) and `RedesignGalleryScreenshotTest` (42 screenshots).

### Verified
- Rust solver `--release` tests `8/8`, Kotlin JVM `125/125`, Android 16 emulator `17/17` core instrumented tests, signed `v1.5.0` Release APKs (`versionCode = 6`, uncompressed `.onnx` assets). See [CubeGuide_UI_Redesign_Report.md](CubeGuide_UI_Redesign_Report.md).

---

## [1.4.0] — 2026-12-31

### Added
- **Interactive 3D Rubik's Cube Simulator (`SimulatorScreen`, `CubeSimulatorEngine`)**: Accessible from Home (isolated from real scan/history data) with interactive 3D orbit, all 18 standard moves (`U/D/L/R/F/B`, prime `'`, double `2`), reproducible scrambles, undo/redo/replay/reset, solved & invalid-state detection, offline Rust `min2phase` solving, and guided step-by-step playback with curved 3D arrows.
- **Bundled offline AI (`MobileNetV3-Small` FP32 ONNX) + Expanded Multi-Orientation Dataset**: Expanded dataset (`22,283` leak-free records across all 8 usable raw datasets + 3D PBR 1f/2f/3f all-6-face renders & confusing hard negatives), trained Stage-1 (`exp3_expanded_v2`) & Stage-2 (`exp4_headcal`), and bundled pure-FP32 ONNX (`4.03 MB`, `3.0e-7` Keras parity, `0.0%` hard-negative FPR) uncompressed alongside Stage-0 `cube-detector.fp32.onnx` and Classical OpenCV 4.12 + CIELAB/CIEDE2000 + LK fallback.
- **Automated Virtual-Camera QA Harness (`ScanFrameSource`, `VirtualCubeCameraRenderer`, `SimulatorApplicationQaHarness`, `AndroidScanPipelineDriver`)**: Pixel-only virtual camera driving CubeGuide's real scanning, reconstruction, validation, Rust solver, structured `MoveGuidanceModel`, and `MoveVerificationMachine` pipeline (`10/10` JVM E2E, `5/5` Android 16 emulator E2E, `8/8` positive detections, `0/6` hard-negative FPs).

### Fixed
- **3D Simulator live cube updates (`InteractiveCube3D` / `Cube3DRenderer`)**: Changed `ambientAutoSpin`, `emeraldCelebrationHalo`, and `targetViewportFill` to volatile renderer fields updated via `LaunchedEffect` instead of `remember` keys so `GLTextureView` never detaches from `Cube3DRenderer` when switching between `SOLVED` and `SCRAMBLED` states.
- **Stationary tracker-predicted anti-oscillation & neural activation**: Fixed `CubeFaceAnalyzer` and `ArCubeTracker` gating neural inference off when `runtimeProfile == null`, and fixed `tracker-predicted` tight-corner matching (`< 0.045 * side`, `priorScore = 1.20`, enabled on periodic full-frame refreshes) in `FullFrameCubeLocator` and `CubeFaceAnalyzer`.

---

## [1.3.0] — 2026-12-30

### Added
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
