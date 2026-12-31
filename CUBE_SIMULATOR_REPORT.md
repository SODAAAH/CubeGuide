# CubeGuide — Automated Rubik's Cube Simulator & QA Campaign Report

**Branch:** `feat/pretrained-model-eval` (`HEAD` base `975ce2a`, `main` untouched)  
**Target Package:** `com.cubeguide.app` / `com.cubeguide.app.debug`  
**Host Test Environment:** Windows 10/11, Intel Core i7-7700, 16 GB RAM, Python 3.14.4 (`numpy 2.5.4`, `onnxruntime 1.32.0`, `PIL 12.3.0`, `scipy 1.18.1`), Rust `cargo 1.99.1`, JDK 17 / Gradle 9.1.0, Android Emulator `cubeguide_poco_x6_api36` (`sdk_gphone64_x86_64`, API 36, WHPX).  
**Physical Device Policy:** Physical POCO X6 5G was **NOT** modified or installed during this automated simulation campaign.

---

## Verified Installed Agent Skills Invoked

Inspected directly from the live workspace skill registry:
- `systematic-debugging` — Root-cause diagnosis before fixes (used to diagnose false white-sticker glare, OpenCV sticker-cluster duplication, AR fast-pan ROI lockup, and provisional ΔE confidence stalling).
- `test-driven-development` — Failing regression tests written before every production fix (`scenario9b`, `scenario9c`, plus move-verification tie tests).
- `verification-before-completion` — Fresh full-suite verification runs executed after final edits before reporting any metrics.

---

## Overall QA Campaign Dashboard

| Metric | Result | Verification Tier |
| :--- | :--- | :--- |
| **Rust Unit Tests (`cargo test --release`)** | **8 / 8 passed** (0 failed, 0 skipped) | Unit-tested (Native Rust) |
| **Rust Solver Stress Suite (`stress_solver`)** | **1,200 / 1,200 valid solved (100.0%)**, **200 / 200 invalid rejected (100.0%)** | Integration-tested (Native Rust) |
| **Kotlin JVM Test Suite (`:app:testDebugUnitTest`)** | **105 / 105 passed** (0 failed, 0 skipped) | Unit + Integration-tested (JVM) |
| **Android 16 Emulator Instrumentation Suite (`emulator-5554`)** | **12 / 12 passed** (0 failed, 0 skipped) | Emulator-tested (Android 16 x86_64) |
| **Physical POCO X6 5G Campaign Installs** | **0** (explicitly gated; prior interactive device validation kept separate) | Not executed in this campaign |
| **Bundled ONNX Recall@IoU 0.50 — Simulated 3D PBR (`N=1,300`)** | **90.46%** (`1,176 / 1,300`, Mean IoU `0.8775`) | Integration-tested (ORT CPU 2T) |
| **Bundled ONNX Recall@IoU 0.50 — Held-Out BOP PBR (`N=885`)** | **79.66%** (`705 / 885`, Mean IoU `0.8798`) | Integration-tested (ORT CPU 2T) |
| **Bundled ONNX Recall@IoU 0.50 — Held-Out Real Photos (`N=285`)** | **94.39%** (`269 / 285`, Mean IoU `0.8336`) | Integration-tested (ORT CPU 2T) |
| **Bundled ONNX Recall@IoU 0.50 — E2E 6-Face Views (`N=3,000`)** | **96.57%** (`2,897 / 3,000`) | Integration-tested (ORT CPU 2T) |
| **Sticker Color Accuracy (on detected faces, `N=189` tough 3D scenes)** | **91.89%** (`98.8%` clean stickered, `94.9%` stickerless, `100%` clutter) | Integration-tested (Kotlin Production) |
| **Invalid-State Rejection Rate (Rust + Kotlin)** | **100.0%** (`200 / 200` rejected in both Rust and Kotlin) | Unit + Integration-tested |
| **Hard-Negative Auto-Capture FPR (Real Android OpenCV + ONNX)** | **0.00%** (`0 / 40` across 8 adversarial non-cube classes) | Emulator-tested (Android 16) |
| **Hard-Negative Auto-Capture FPR (Pure-Kotlin JVM Fallback)** | **1.20%** (`6 / 500`, 5 laptop keyboards + 1 Mondrian grid) | Integration-tested (JVM Fallback) |
| **E2E 6-Face Solve Success — JVM Fallback (`N=500` randomized 3D cubes)** | **7.40%** (`37 / 500`, up from `2.20%` baseline; **37/37 = 100%** accurate once all 6 faces captured) | Integration-tested (Kotlin + Rust) |
| **E2E 6-Face Face Capture — Android OpenCV+ONNX (`30` hard tilted sessions)** | **50.56%** (`91 / 180` faces, up from `39.4%` baseline; `0 / 30` completed all 6 due to oblique multi-face OpenCV contour merging) | Emulator-tested (Android 16) |
| **E2E Clean 6-Face Full Chain — Android ONNX+OpenCV+Rust JNI** | **1 / 1 passed** (6/6 randomized faces → exact 54-sticker match → 20 HTM Rust solve in `10 ms` → ground-truth replay verified) | Emulator-tested (Android 16) |
| **AR Live Tracking Lock Rate (8 Sequences, `320` frames)** | **100%** on zoom, occlusion, lighting shift; **97.5%** smooth rotation; **87.5%** live `R'` turn (**auto-verified at frame 24**) | Emulator-tested (Android 16) |
| **Host Rust Solver Latency (`N=1,200`, i7-7700)** | Avg **`9.70 ms`**, P50 **`4.45 ms`**, P95 **`22.20 ms`** | Integration-tested (Host CPU) |
| **Android Emulator ONNX + OpenCV Frame Latency (`360×640`)** | ONNX Avg **`28.20 ms`** (P95 `33.48 ms`); Full Frame Avg **`68.43 ms`** (P95 `122.49 ms`) | Emulator-tested (x86_64 SwiftShader) |

> **Honesty & Scope Caveats:**
> 1. Synthetic 3D PBR-shaded simulation results are **never** equivalent to physical real-world camera sensor behavior (autofocus hunting, rolling shutter, HDR tone-mapping, lens flare, physical IMU/gyroscope noise).
> 2. Host i7-7700 and x86_64 emulator latencies are **not** equivalent to physical POCO X6 5G (Snapdragon 7s Gen 2 / ARM64) latency or thermal behavior.

---

## Phase 1 — Mathematically Valid Rubik's Cube State Generator

Implemented in `sim_qa/cube_generator.py` with deterministic seeds (`base_seed = 20260000`) and exact Kociemba/min2phase facelet indexing (`U: 0..8, R: 9..17, F: 18..26, D: 27..35, L: 36..44, B: 45..53`).

### Legality Guarantees Enforced
Every generated valid state is constructed exclusively by applying legal face turns (and optional exact SO(3) rigid whole-cube rotations or valid 6-color center relabelings) to `SOLVED_FACELET`, then independently verified across all 7 mathematical invariants:
1. Exact 54-sticker length and canonical Kociemba serialization.
2. Exactly 9 stickers of each of the 6 colors.
3. Six distinct center stickers (`indices 4, 13, 22, 31, 40, 49`).
4. Valid 12-edge piece inventory (zero missing/duplicate edges).
5. Even edge-orientation sum (`sum % 2 == 0`).
6. Valid 8-corner piece inventory and zero-mod-3 corner-orientation sum (`sum % 3 == 0`).
7. Equal corner and edge permutation parity (`cp_parity == ep_parity`).

### Generated State Inventory (`sim_qa/dataset/cube_states.jsonl`)

| Category | Count | Notes |
| :--- | ---: | :--- |
| Solved state (`depth = 0`) | 1 | Proven-optimal 0-move baseline |
| One-move scrambles (all 18 HTM moves) | 18 | `U/U'/U2 ... B/B'/B2` |
| Inverse identity + redundant cancellation | 12 | Verifies `S · M · M^{-1} == S` |
| Order-4 repeated moves (`X^4 == I`) | 12 | All 6 faces verified |
| Famous benchmark states | 7 | Superflip (20 HTM), Checkerboard, Cube-in-a-Cube, Anaconda, `R L B2`, `L2 D2`, `D2 R2` |
| All 24 SO(3) whole-cube orientations | 24 | Complete chiral octahedral group `O` |
| Nonstandard valid 6-color schemes | 36 | Japanese scheme & permuted valid center mappings |
| Random legal scrambles — Short (`2–6` moves) | 272 | Disjoint `train` / `val` / `test` splits |
| Random legal scrambles — Medium (`7–15` moves) | 327 | Disjoint `train` / `val` / `test` splits |
| Random legal scrambles — Deep (`16–28` moves) | 491 | Disjoint `train` / `val` / `test` splits |
| **Total Valid States** | **1,200** | **`train=220`, `val=219`, `test=761`; `1,191` unique canonical states** |
| **Structured Invalid States** | **200** | 25 each: flipped edge, twisted corner, odd edge swap, odd corner swap, duplicate center, bad color count, duplicate edge, wrong length |

### Cross-Language Parity Verification (Python ↔ Kotlin ↔ Rust)
Executed in `SimulationPipelineE2ETest.phase1And5CrossVerifyAll1200LegalStates200IllegalStatesAndRustSolutionsInKotlin`:
- **Kotlin vs Python scramble algebra parity:** **`991 / 991` (100.0%)** exact bit-for-bit match on all unrotated standard-scheme states.
- **Dynamic center canonicalization (`toCanonicalFaceletString()`):** **`1,200 / 1,200` (100.0%)** including all 36 nonstandard schemes and 24 whole-cube orientations.
- **Kotlin `CubeValidator.validate()`:** **`1,200 / 1,200`** legal accepted, **`200 / 200`** illegal rejected.

---

## Phase 2 — Realistic 3D PBR-Shaded Cube & Hard-Negative Image Renderer

### Environment Audit & Renderer Selection
- **Blender check:** Not installed locally (`where.exe blender` absent, `C:\Program Files\Blender Foundation` absent).
- **Implemented solution (`sim_qa/render_cubes_3d.py`):** Deterministic, multi-process vectorized 3D pinhole-camera + PBR-inspired raster renderer (`NumPy` + `SciPy` + `Pillow`), projecting physical `57 mm` cube geometry (`K`, `R`, `t`) directly from Phase 1's legal 54-sticker states.
- **Material & camera realism modeled:**
  - Stick-on vinyl cubes (black, charcoal, white, primary, dark-teal bodies with rounded beveled stickers) and stickerless speedcubes (flush beveled tiles with dark seams).
  - 5 sticker color palettes (`standard_matte`, `speedcube_stickerless`, `glossy_vinyl`, `warm_vintage`, `pastel_speedcube`) plus Japanese & permuted center schemes.
  - Hemisphere ambient + Lambertian diffuse + Blinn-Phong specular glare lobes + soft directional drop shadows + color temperature shifts (`2900K`–`7200K`) + exposure sweeps (`0.46×`–`1.32×`).
  - Indoor backgrounds: wood-grain desks, tiled floors, gradient walls, dark rooms, bright desks, cluttered desks (books, keyboards, laptops, circular coasters).
  - Degradations: finger/thumb corner occlusion, partial frame-edge cropping, directional motion-blur PSF, Gaussian sensor noise, JPEG compression (`Q=58–94`).
- **Exact ground truth emitted per image:** Visible & amodal whole-cube bbox, every visible face polygon (exact backface culling), 4 clockwise corners `[TL, TR, BR, BL]`, all 9 sticker polygons & colors per visible face, camera `(fx, fy, cx, cy, R, t)`, cube-state ID, and deterministic seed.

### Rendered Dataset Summary (`sim_qa/dataset/render_summary.json`)

| Dataset Slice | Images | Split & Leakage Verification |
| :--- | ---: | :--- |
| Standalone 3D Cubes (10 scenarios × 200 each) | **2,000** | `train=350`, `val=350`, `test=1,300` — **0 shared cube_state_id or seed across splits** |
| Hard-Negative Non-Cube Scenes (8 categories) | **500** | `test=500` (checkerboards 63, colored squares 63, books 63, laptop/keyboard 63, circles 62, geometric toys 62, Mondrian grids 62, empty rooms 62) |
| Complete 6-Face E2E Cube Sessions (`500 × 6` views) | **3,000** | 500 distinct held-out `test`-split legal cubes, randomized scan order, stickered & stickerless |
| Moving Camera AR Tracking Sequences (`8 × 40` frames) | **320** | Rotation, zoom, pan, temporary occlusion, exit/re-enter, lighting shift, motion blur, live `R'` turn |
| **Total Rendered Simulation Images** | **5,820** | 100% deterministic & reproducible |

---

## Reproducible Test Suite Artifacts

| Artifact | Purpose |
| :--- | :--- |
| `sim_qa/cube_generator.py` | Phase 1 legal/illegal 3×3×3 cube state generator & verifier |
| `sim_qa/render_cubes_3d.py` | Phase 2 & 7 vectorized 3D pinhole PBR renderer & tracking sequence generator |
| `sim_qa/eval_onnx_detector.py` | Phase 3 bundled FP32 vs FP16 ONNX Runtime evaluator |
| `sim_qa/stage_and_real_eval.py` | Real-photo test evaluator & Android emulator staging packager |
| `sim_qa/build_failure_gallery.py` | Phase 9 annotated debug overlay & contact-sheet builder |
| `rust/cubeguide_solver/examples/stress_solver.rs` | Phase 5 real Rust min2phase 1,200-valid / 200-invalid stress runner |
| `app/src/test/kotlin/com/cubeguide/app/SimulationPipelineE2ETest.kt` | Phase 1/4/5/6 production Kotlin JVM simulation harness |
| `app/src/androidTest/kotlin/com/cubeguide/app/SimulationAndroidE2ETest.kt` | Phase 6/7/8 real Android ONNX + OpenCV + Rust JNI + AR tracking instrumented suite |
| `sim_qa/failure_gallery/` | 10 categorized failure contact sheets + 40 per-case annotated overlays |
