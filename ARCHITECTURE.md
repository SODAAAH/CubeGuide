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
     - **Strict 5-gate false-positive rejection & 6-face history**: Rejects blank walls, cluttered desks, keyboards, text monitors, blurred frames, glare, partial occlusion, and duplicate faces across all 4 in-plane rotations (0°/90°/180°/270°). Resolves all 54 stickers via **Sharma-Wu-Dalal (2005) CIEDE2000 + 48×48 Hungarian balanced assignment** and **5-gate mathematical cubology validation**.
   - Live AR tracking pairs full-frame acquisition with OpenCV `SOLVEPNP_IPPE_SQUARE` (temporal quaternion continuity rejecting planar flips), `SOLVEPNP_SQPNP` support, a Casiez et al. (CHI 2012) **1€ adaptive pose filter**, and **24-orientation sticker matching**. When geometric lock drops, the AR arrow transparently fades to 0% opacity and expands the synchronized interactive 3D mini-cube fallback.

4. **Move Verification State Machine**:
   - Explicitly implements all six states: `WAITING`, `CONFIRMED`, `AMBIGUOUS`, `WRONG_MOVE`, `TRACKING_LOST`, `DESYNCHRONIZED`.
   - Enforces a 350 ms settle window before advancing, distinguishes incomplete half-turns (`R2` → single remaining `R`), dynamically remaps moves under whole-cube rotations, handles unobservable Back-face (`B`) moves without deadlock, and supports 1-step Undo arrows or `<100 ms` min2phase replanning from observed wrong-move states.

5. **Offline Privacy**:
   - `AndroidManifest.xml` declares **zero `INTERNET` permission**. All camera processing, solving, TTS coaching, and SQLite solve history stay 100% on-device.
