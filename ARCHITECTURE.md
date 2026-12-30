# CubeGuide Architecture

## System Overview

CubeGuide is an offline-first native Android application built specifically for the **POCO X6 5G (`garnet`, Snapdragon 7s Gen 2, Adreno 710, 8 GB RAM, 120 Hz AMOLED, Android 16)** using a decoupled modular architecture separating mathematical solving, perceptual color science, geometric 6-DoF vision, OpenGL ES 3.0 rendering, and Jetpack Compose Material 3 UI.

```
┌─────────────────────────────────────────────────────────────────────────┐
│                    Jetpack Compose UI & MVI Layer                       │
│  Home • Scanner • Verification • SolveConfig • AR Solving • Solved      │
│  History • Settings • Learn (Obsidian #0A0D12 + Electric Cyan #38BDF8)  │
└───────────────────────────────┬─────────────────────────────────────────┘
                                │ Immutable StateFlows / Intents
┌───────────────────────────────▼─────────────────────────────────────────┐
│               AppViewModel + ThermalGovernor + Persistence              │
│   SQLite SolveHistoryDatabase • DataStore UserPreferences • ADPF/TTS    │
└───────────┬──────────────────────────┬─────────────────────────┬────────┘
            │                          │                         │
┌───────────▼──────────┐   ┌───────────▼──────────┐   ┌──────────▼────────┐
│ Isolated Rust Solver │   │ Vision & Tracking    │   │ OpenGL ES 3.0 3D  │
│ (libcubeguide_solver)│   │ CameraX + Camera2    │   │ Cube3DRenderer    │
│ • MIT min2phase core │   │ • Stride-aware YUV   │   │ • 27-cubie mesh   │
│ • FastPractical ≤300m│   │ • OpenCV 4.12 quad + │   │ • Exact 3D raypick│
│ • FewestMoves 4T 3.5s│   │   warp + glare gate  │   │ • Colorblind atlas│
│ • Atomic cancel      │   │ • CIEDE2000 + 48x48  │   │ CurvedArrowOverlay│
│ • Replay verifier    │   │   Hungarian resolver │   │ • Z-buffer depth  │
│ • Ready for H48 IDA* │   │ • IPPE_SQUARE/SQPNP  │   │   occlusion cube  │
│                      │   │ • 1€ Pose Filter     │   │ • 3D curved ribbon│
│                      │   │ • 24-Orient matcher  │   │   arrow + 2× head │
│                      │   │ • 6-state Verifier   │   │                   │
└──────────────────────┘   └──────────────────────┘   └───────────────────┘
```

## Critical Evaluation of Blueprint Reference vs. v1.0 Engineering Decisions

1. **Solver Engine (Adopted & Extended)**:
   - The blueprint recommends Chen Shuang's MIT-licensed `min2phase` in Rust (`cs0x7f/min2phase_rust`) rather than GPL-3.0 solvers (`Cube Explorer`, `nxopt`, `vcube`, `rob-twophase`) or unverified multi-GB H48 pruning tables (`egg-solver`, `nissy-core`).
   - **CubeGuide v1.0** compiles `min2phase_rust` into `libcubeguide_solver.so` (`arm64-v8a` ~506 KB, `x86_64` ~557 KB) with ~1.5 MB runtime RAM, adding atomic cancellation, wall-clock deadlines, multi-threaded URF/inverse deepening across up to 4 threads (mapped to POCO X6 5G's 4× Cortex-A78 performance cores), live best-length JNI callbacks, and mandatory double replay verification (Rust + Kotlin).
   - Clean `CubeSolver` trait + `SolverBackend` enum prepare the architecture for an opt-in RAM-gated clean-room Rust H48 IDA* prover in v1.5+.

2. **3D & AR Rendering (Simplified to Native OpenGL ES 3.0)**:
   - The blueprint suggests Google Filament (`filament-android`).
   - **Critical evaluation**: Filament requires desktop `matc`/`cmgen` build tools for precompiled `.filamat` materials and IBL bundles and adds ~15–25 MB of native libraries. Per the simplicity principle, CubeGuide implements a dedicated **OpenGL ES 3.0** renderer (`Cube3DRenderer` + `CurvedArrowOverlayRenderer`) with Blinn-Phong + Fresnel rim lighting, exact ray-AABB 3D sticker picking, WCAG colorblind glyph atlas textures, and a transparent Z-buffer depth-only occlusion cube over CameraX live video—using <8 MB GPU memory and zero extra `.so` bloat on the Adreno 710.

3. **Full-Frame Automatic Computer Vision & Adaptive Tracking (Zero Fixed-Box Dependency)**:
   - The blueprint's custom fine-tuned YOLOX-Nano / MobileNetV3 corner detector requires curating and labeling a 3,000–5,000 photo cube-corner dataset.
   - Without shipping fake/untrained ML weights, CubeGuide implements a **full-frame multi-cue, multi-scale detection & tracking pipeline** (`CubeFaceAnalyzer` + `FullFrameCubeLocator` + `FullFrameQuadTracker` + `ProjectiveTransform` + `CubeScanPipeline`) powered by **Apache-2.0 OpenCV 4.12.0** and pure-Kotlin geometry:
     - **Full-frame search**: Searches the entire visible usable camera viewport (`PreviewToAnalysisMapper.visibleAnalysisBounds`) with zero fixed reticle or center-box constraint. Combines multi-scale luminance Canny, RGB/HSV-saturation Canny, adaptive Gaussian threshold, `RETR_LIST` nested contours (so cubes inside monitors/desks/hands are not swallowed), and a **3×3 sticker-cluster lattice finder** (grouping compact sticker blobs via lossless row-extrema convex hulls + 4-corner simplification).
     - **Perspective & rotation freedom**: Supports arbitrary 0°–360° in-plane rotation (rotation-safe `atan2` clockwise corner ordering with temporal cyclic alignment eliminating 45° corner flips), perspective trapezoids (interior angles 48°–132°, aspect 0.50–2.00), and varied readable distances, rectifying candidates via exact 8-DoF projective homography to canonical 300×300 patches.
     - **Two-tier adaptive tracking**: Once a candidate passes Gate 1 (perspective geometry) AND Gate 2 (3×3 sticker-grid structure), `FullFrameQuadTracker` switches to a fast motion-compensated expanded ROI around the predicted cube with speed-adaptive corner smoothing, periodic full-frame refresh, short occlusion grace recovery, and instant full-frame fallback on miss. `PreviewToAnalysisMapper` projects tracked analysis coordinates into exact `PreviewView` screen coordinates under `FILL_CENTER` scaling so the dynamic perspective 3×3 UI overlay hugs the physical cube wherever it moves.
     - **Order-Independent Intelligent 6-Face Identification, Duplicate Detection & Multi-Face Support (`FaceIdentityRegistry` + `CubeScanPipeline`)**:
       - Users can show ANY side of the cube in ANY order and at ANY 0°–360° camera angle.
       - Face identity is anchored to each face's adaptive white-point-normalized center CIELAB signature (supporting both standard Western and nonstandard valid color schemes like Japanese layout or custom vivid hues — never hardcoded to scan order or screen position).
       - Duplicate detection compares both normalized center CIEDE2000 distance (`< 11.5` definite match) and rotation-invariant 9-tile pattern similarity across all 4 in-plane 90° rotations (`0°/90°/180°/270°`, `>= 7/9` matching tiles within `ΔE00 < 17.5`) so already-scanned faces shown from any angle display `"This face is already scanned."` without double-counting or overwriting. Ambiguous center borders or glare-washed centers trigger `LOW_CONFIDENCE` instead of corrupting the registry.
       - **Simultaneous Multi-Face Detection**: Up to 3 non-overlapping Gate 1–4 verified faces are tracked per frame when they pass geometric cube-coherence (compatible edge scale, shared-edge vertex proximity, distinct center colors); each unscanned face stabilizes independently while recording observed spatial adjacency (`ObservedFaceAdjacency`).
       - Tapping any scanned face indicator enables single-face rescanning (`beginSingleFaceRescan`) while preserving the other 5 valid faces.
     - **Order-Independent 3D Coordinate & Face Orientation Reconstruction (`CubeStateReconstructor`)**:
       - Once 6 unique faces are captured, auto-capture stops and `GlobalColorResolver.clusterUnorderedFaces` executes order- and rotation-invariant 54-sticker illuminant-adapted **Sharma-Wu-Dalal (2005) CIEDE2000 + 48×48 Hungarian balanced assignment**.
       - `CubeStateReconstructor` pins face 0 to `U` at rotation `0°` (removing 24-fold whole-cube symmetry) and runs pruned combinatorial backtracking across all `5! = 120` spatial face layouts × `4^5 = 1024` per-face in-plane quarter-turn rotations (`0°/90°/180°/270°`), pruning immediately on shared edge uniqueness, shared corner chiral orientation, and **5-gate mathematical cubology validation** (`CubeValidator.validate`: corner/edge orientation sums and permutation parity). Average reconstruction time is **0.77 ms** on JVM.
       - Valid solutions are tie-broken by camera-observed multi-face adjacencies, standard Western chirality (gentle tie-breaker only for symmetric/solved cubes; never blocks nonstandard schemes), and minimal rotation delta, then rotated via `CubeOrientation` into an upright canonical display orientation. If zero exact valid solutions exist, no valid state is fabricated; the minimum-conflict state opens in 3D Verification with explicit `ValidationResult.Invalid` diagnostics and suspect stickers highlighted.
   - **Unified Beginner-Friendly Visual Solving Guidance & Synchronized AR/3D Architecture**:
     - `MoveGuidanceModel.kt` (`UnifiedMoveInstruction`, `ArrowKinematics`, `WholeCubeRotationStep`, `GuidanceActionKind`) acts as the immutable Single Source of Truth consumed simultaneously by `CurvedArrowOverlayRenderer`, `Cube3DRenderer`, `ArSolvingScreen`, and TTS voice coaching — mathematically guaranteeing that the live camera AR arrow, the persistent interactive 3D instruction cube, and plain-language subtitles never disagree across all 18 outer moves and all 24 whole-cube orientations.
     - **6-DoF AR Intrinsics & `IPPE_SQUARE` Geometry (`ArCubeTracker`)**: Transposes and uniformly scales landscape sensor calibration (`4624×3472`) to upright portrait analysis frames (`360×640`) preserving square pixels (`fx == fy`), maps OpenGL projection matrices through `CameraIntrinsics.forFillCenterPreview(...)` to match `PreviewView.ScaleType.FILL_CENTER`, and solves `Calib3d.SOLVEPNP_IPPE_SQUARE` on the required `Z = 0` front-face plane before shifting to the volumetric cube center (`t_cube = t_plane - R * [0, 0, 0.0285]^T`).
     - **Live AR Overlay (`CurvedArrowOverlayRenderer`) & Interactive 3D Instruction Cube (`Cube3DRenderer`)**: Both renderers share identical curved ribbon arrow geometry and OpenGL right-hand transforms — clearly distinguishing clockwise/counterclockwise quarter-turns (`132°` single chevron), 180° half-turns (`195°` double chevron), Amber undo recovery arrows, hollow luminous target-face highlights (keeping stickers unobstructed), and wider Emerald-Cyan (`#2DD4BF`) rigid whole-cube rotation arrows.
     - **Dedicated Orientation Assistant**: Uses the user's actual scanned center colors (supporting standard Western and nonstandard color schemes alike) with Front/Top center highlighting and rigid 27-cubie whole-cube rotation animation — never conflating whole-cube repositioning with single-layer turns — and auto-dismisses once the camera locks onto the held orientation.
     - **Wrong-Move Recovery**: Automatically pauses progression on `WRONG_MOVE`, surfaces an Observed vs. Expected 3D cube toggle, offers an Amber Undo arrow or `<100 ms` `min2phase` replanning from the observed valid state, and opens the Orientation Assistant on persistent desynchronization.

4. **Move Verification State Machine**:
   - Explicitly implements all six states: `WAITING`, `CONFIRMED`, `AMBIGUOUS`, `WRONG_MOVE`, `TRACKING_LOST`, `DESYNCHRONIZED`.
   - Enforces a 350 ms settle window before advancing, distinguishes incomplete half-turns (`R2` → single remaining `R`), dynamically remaps moves under whole-cube rotations, handles unobservable Back-face (`B`) moves without deadlock, and supports 1-step Undo arrows or `<100 ms` min2phase replanning from observed wrong-move states.

5. **Offline Privacy**:
   - `AndroidManifest.xml` declares **zero `INTERNET` permission**. All camera processing, solving, TTS coaching, and SQLite solve history stay 100% on-device.
