# CubeGuide — Failure Analysis, Failure Gallery & Regression Fixes

This report documents **Phase 9**: root-cause categorization of every failure observed across all stages of the automated simulation campaign, references to the generated annotated Failure Gallery (`sim_qa/failure_gallery/`), and **four real production bugs discovered and fixed** with before/after evidence.

All original pre-fix baseline results are preserved in `sim_qa/results/*_baseline.json`. No confidence thresholds were blindly lowered to hide false positives, and no model weights or datasets were altered.

---

## Failure Gallery Index (`sim_qa/failure_gallery/`)

Generated deterministically by `sim_qa/build_failure_gallery.py`: **10 categorized contact sheets** (`sheet_*.png`) and **40 annotated per-case debug overlays** (`overlays/*.png`, green = ground-truth bbox, cyan = predicted ONNX bbox, labeled with ID, seed, error category, scenario, confidence, and IoU/corner error).

| Stage | Error Category | Count (Post-Fix) | Contact Sheet | Representative Seeds |
| :--- | :--- | ---: | :--- | :--- |
| ONNX Stage-0 (`N=1,300+500`) | `MISSED_CUBE_DETECTION` | 92 | `sim_qa/failure_gallery/sheet_onnx__MISSED_CUBE_DETECTION.png` | `distant_small_cube` (65), `occluded_cropped_blur` (11), `clean_stickered_black` (10) |
| ONNX Stage-0 (`N=1,300`) | `LOW_IOU_DETECTION` (`IoU < 0.50`) | 32 | `sim_qa/failure_gallery/sheet_onnx__LOW_IOU_DETECTION.png` | `occluded_cropped_blur` (32, partially cropped edge cubes) |
| ONNX Stage-0 (`N=500` neg) | `HARD_NEGATIVE_FALSE_POSITIVE` | 56 | `sim_qa/failure_gallery/sheet_onnx__HARD_NEGATIVE_FALSE_POSITIVE.png` | `colored_squares` (25), `checkerboard` (20), `geometric_toys` (9), `empty_room` (1), `books_desk` (1) |
| Vision JVM (`N=1,300`) | `CV_QUAD_EXTRACTION_FAILURE` | 1,027 | `sim_qa/failure_gallery/sheet_vision__CV_QUAD_EXTRACTION_FAILURE.png` | Pure-Kotlin Sobel fallback misses tilted 2–3 face cubes |
| Vision JVM (`N=1,300`) | `DETECTION_FAILURE_ONNX_AND_CV` | 84 | `sim_qa/failure_gallery/sheet_vision__DETECTION_FAILURE_ONNX_AND_CV.png` | `distant_small_cube` (61) + extreme crops |
| Vision JVM (`N=1,300`) | `STICKER_CLASSIFICATION_FAILURE` | 43 | `sim_qa/failure_gallery/sheet_vision__STICKER_CLASSIFICATION_FAILURE.png` | `dark_low_light` (19) + white-body edge spill |
| Vision JVM (`N=1,300`) | `CORNER_LOCALIZATION_FAILURE` | 20 | `sim_qa/failure_gallery/sheet_vision__CORNER_LOCALIZATION_FAILURE.png` | `white_and_custom_body` + occluded corners |
| Vision JVM (`N=500` neg) | `HARD_NEGATIVE_AUTO_CAPTURE_FP` | 6 | `sim_qa/failure_gallery/sheet_vision__HARD_NEGATIVE_AUTO_CAPTURE_FP.png` | `hardneg_0035` (`600598`), `0139` (`602366`), `0307` (`605222`), `0339` (`605766`), `0411` (`606990`), `0358` (`606089`) |
| E2E 500 Cubes (`JVM`) | `FACE_CAPTURE_INCOMPLETE` | 388 | `sim_qa/failure_gallery/sheet_e2e__FACE_CAPTURE_INCOMPLETE.png` | `sess_0000` (`700019`), `sess_0001` (`700120`) |
| E2E 500 Cubes (`JVM`) | `DETECTION_FAILURE` | 75 | `sim_qa/failure_gallery/sheet_e2e__DETECTION_FAILURE.png` | `sess_0008` (`700827`), `sess_0011` (`701130`), `sess_0019` (`701938`) |
| Solver (`N=1,200+200`) | Any solver/replay error | **0** | *(none — 100.0% pass)* | — |

---

## Real Production Bugs Discovered & Fixed in This Campaign

Every bug below was reproduced with concrete evidence, covered by automated regression tests (TDD RED → GREEN), fixed minimally, and verified against preserved baseline snapshots:

### Bug 1 — Clean Bright-White Stickers Falsely Rejected as Specular Glare (`CubeScanPipeline.kt:1924`)
- **Symptom:** On Android 16 emulator E2E sessions, **56 clean frames** with `grid=12/12`, `std=0.2–0.3`, and `gate3Colors=true` were rejected with `"Glare on stickers — adjust the lighting or angle"` (`glare=1.00`).
- **Root Cause:** `pureBlowout` flagged any pixel with `R >= 249 && G >= 249 && B >= 249`, and `channelClip` flagged `>= 253 && L* >= 93`. Ordinary evenly-lit daylight WHITE stickers (`RGB(250, 250, 250)`) tripped 100% glare blowout.
- **Fix:** Tightened blowout detection strictly to true sensor saturation (`R >= 254 && G >= 254 && B >= 254`, `channelClip >= 255 && L* >= 97.5 && chroma < 10.0`), preserving 100% rejection of real specular glare washouts (`254–255` verified by `scenario9_glareCoveredStickersRejectedWithGlareHint`).
- **Regression Test:** `ScannerFalsePositiveAndGatesTest.scenario9b_brightEvenlyLitWhiteStickerDoesNotTriggerFalseGlareRejection`.
- **Measured Impact:** False glare rejections on Android emulator fell **`56 → 20` (`-64.3%`)**.

### Bug 2 — OpenCV Pathway C Sticker-Cluster Finder Silently Discarded Clean 9-Sticker Faces (`CubeFaceAnalyzer.kt:755`)
- **Symptom:** `extractOpenCvStickerClusterQuads` returned zero candidates on tilted/stickerless/white-body cubes even when all 9 individual stickers had crisp OpenCV contours.
- **Root Cause:** `extractAtScale` combines `RETR_LIST` Canny contours + `adaptiveThreshold` contours, producing **2–4 nested duplicate boxes per physical sticker**. BFS grouped `18–27` duplicate boxes into one cluster, which was immediately discarded by `if (cluster.size !in 5..12) continue`.
- **Fix:** Deduplicated overlapping sticker boxes by center distance (`<= 0.45 * minSide`) and size ratio (`>= 0.65`) before BFS clustering.
- **Measured Impact:** Android emulator `"No cube face geometry detected"` misses dropped **`287 → 140` (`-51.2%`)**; captured faces rose **`71/180 → 91/180` (`+28.2%`)** with **`0 / 40` hard-negative FPs**.

### Bug 3 — Vivid Speedcube Faces Stalled Permanently at `READY_TO_CAPTURE (hold = 1.0)` (`RecognitionConfidenceModel.kt:120`)
- **Symptom:** Clean stickerless speedcube faces (`sess_0000` Green & Orange) passed every Gate 1–4 check (`cubePresence=1.0, faceGeometry=0.95, stickerGrid=0.96, centerColor=0.94–1.0, faceOrientation=1.0, temporalStability=1.0, unknownCount=0`) yet hung forever at `hold = 1.0` with `stickerClassificationConfidence = 0.5105 < 0.52` (and `0.3968`).
- **Root Cause:** `avgDeScore = 1.0 - (deltaE / 28.0)` overly penalized uncalibrated single-face ΔE00 distance (`18–21`) to static sRGB `DEFAULT_PROVISIONAL` centroids prior to 6-face global calibration. Also wired `confidenceReport` onto `ScanFrameFeedback` in `READY_TO_CAPTURE` for diagnostics.
- **Fix:** Scaled provisional ΔE00 normalization to `1.0 - (deltaE / 36.0)` and margin normalization to `margin / 8.0` while keeping the quadratic `knownFrac * knownFrac` penalty that strictly blocks `UNKNOWN`/neutral backgrounds.
- **Regression Test:** `ScannerFalsePositiveAndGatesTest.scenario9c_vividSpeedcubeFaceWithProvisionalShiftMeetsAutoCaptureConfidence`.
- **Measured Impact:** Complete 6-face E2E solves on the 500-cube JVM suite jumped **3.36× (`11/500 → 37/500`)** with **37/37 (100%) exact 54-sticker reconstruction & Rust solve verification** and zero additional hard-negative FPs.

### Bug 4 — AR Tracker Fast-Pan ROI Lockup & Premature Pose Persistence (`ArCubeTracker.kt:382, 505`)
- **Symptom:** Fast camera panning (`seq_03`) dropped tracking to `17.5%`, and Frame 0 of 6 sequences logged `PNP_REJECT(reproj=131.51)` while overwriting `prevRawCorners` with the rejected quad.
- **Root Cause:** When `prevQuadBounds != null`, `ArCubeTracker` never retried full-frame search upon ROI mismatch until `LOSS_TIMEOUT_MS` elapsed, and persisted `prevQuadBounds`/`prevRawCorners`/optical flow seed *before* verifying `solvePlanarIppeSquare` (`reproj <= 12 px`).
- **Fix:** Added immediate full-frame recovery on locked-ROI miss and moved tracking-state persistence strictly after valid PnP verification.
- **Measured Impact:** Android 16 emulator AR lock rates jumped: `seq_01` (`75.0% → 97.5%`), `seq_02` (`97.5% → 100.0%`), `seq_04` (`96.7% → 100.0%`), `seq_05` (`83.3% → 86.7%`), `seq_06` (`97.5% → 100.0%`).

---

## Additional Production Bugs Discovered & Fixed in Phase 2 Closure (v1.5)

Tracked in `sim_qa/results/failure_15_categories_before.json` → `sim_qa/results/failure_15_categories_after.json` (all 15 failure categories classified with exact evidence):

### Bug 5 — Multi-Face Coplanar Basis Merging, Vector Sign/Swap Collapse, and Cross-Source Deduplication Erasure (`CoplanarFaceLatticeExtractor.kt`, `CubeFaceAnalyzer.kt`)
- **Root Causes:** (a) Adjacent faces on 2-face yaw/pitch cubes share axis angles (`0°/90°`) and merged into `> 11` sticker groups; (b) component-wise medians of unaligned `uVec`/`vVec` collapsed `det → 0` near `±45°` and `0°/90°`; (c) raw `convexHull` (`18–45` vertices) bypassed 5–6 vertex hexagon splitting; (d) `deduplicateQuads` let a 2-face-merged `opencv-contour` erase an exact `coplanar-lattice` quad; (e) repeating `tiled_floor` tiles polluted sticker clusters; (f) `isCubeLikeRgb` (`minC >= 180`) dropped dim white stickers (`exp 0.55–0.85`).
- **Fix:** Added per-axis `(uLen, vLen)` scale separation (`>= 0.74`), basis alignment before median, `approxPolyDP` on convex hulls, monochrome repeating-tile stripping (`>= 10` matching-RGB tiles), source-aware corner deduplication, merged 1×2/1×3 stickerless run splitting, and CLAHE sticker-lattice recovery.
- **Measured Impact:** Real Android `e2e_500` face capture jumped **`91/180 → 144/180` (`+58.2%`)** (`0/30 → 5/30` all-6 solved); held-out Android acceptance reached **`19/20 (95.0%)` Normal** (`20/20` all-6) and **`15/20 (75.0%)` Challenging** (`19/20` all-6) with **`0/40` hard-neg FPs**.

### Bug 6 — Outer-Ring White-Sticker vs Specular-Glare Separation (`CubeScanPipeline.kt`)
- **Root Cause:** Evenly lit daylight white stickers hitting `RGB >= 254` triggered `"Glare on stickers"`, while naive inner-core exemption let center-glared colored stickers pass.
- **Fix:** Added 8-point outer sticker-ring chroma check (`tileRingMaxChroma <= 20.0`) inside `extractCellsAndGrid`: uniform white stickers (achromatic core + rim) pass cleanly, while specular lamp hotspots on colored stickers (chromatic rim `>= 22`) and global washouts (`adv_019_washout`) remain **100% rejected** (`0/20` adverse false accepts; `OrderIndependentScannerTest` & `ScannerFalsePositiveAndGatesTest` passing).

### Bug 7 — Stale Post-Capture Tracker / Optical-Flow / ONNX Cache Carryover (`CubeFaceAnalyzer.kt`)
- **Root Cause:** After capturing face `k`, `tracker` and `opticalFlowTracker` retained face `k`'s ROI and `prevGray`, skipping Stage-0 ONNX on face `k+1` and drifting LK corners into hold resets.
- **Fix:** Reset `tracker`, `opticalFlowTracker`, `lastOnnxBox`, and `lastNeuralQuads` immediately when `newlyCapturedFaces.isNotEmpty()`, plus hoisted `usedOnnxRoi` so tight ONNX ROI misses always fall back to `fullVisibleRect`.

### Bug 8 — Virtual Camera Scanner Controls Z-Order & Fluorescent Speedcube Provisional Headroom (`ScannerScreen.kt`, `GlobalColorResolver.kt`)
- **Root Cause:** Virtual Camera controls sat beneath `DynamicMultiFaceOverlay` / HUD scrims, intercepting taps; fluorescent speedcube stickers (`chroma >= 42, L* 30..87.5`) exceeded static `DEFAULT_PROVISIONAL` ΔE before global 6-face calibration.
- **Fix:** Lifted virtual-camera controls to top-level overlay (`Alignment.TopCenter`, `top = 86.dp`); added `L* <= 87.5`-capped vivid-speedcube provisional headroom (preserving `0/20` adverse washout rejection).

---

## Remaining Open Architectural Bottlenecks (Honest Engineering Assessment)

1. **Challenging Color/Orientation Edge Cases (`4 / 20` `INVALID_RECON`, `1 / 20` `RECON_MISMATCH`):** On challenging oblique/3000K/7000K cubes, 4 of 19 complete 6-face scans were safely caught by `CubeValidator` as `INVALID_RECON` (zero illegal states sent to solver) due to single-sticker Orange/Yellow or dim-White shifts across frames; 1 normal symmetric 2-generator scramble (`norm_011`) hit a 180° orientation ambiguity without multi-face adjacency.
2. **Preserved `e2e_500` Border-Clipped Views (`331 / 500` clipped at `360×640`) & Fast Edge-Pan (`seq_03` `37.5%`):** Cubes physically clipped at image boundaries are intentionally rejected by Gate 1 (`Keep the full cube face visible in view`).
3. **MobileNetV3 Multi-Face Landmark Generalization (`exp4_headcal` vs `exp5_multiface_refined`):** CPU-bounded 2-epoch fine-tuning did not surpass `exp4_headcal` on held-out PBR/val splits; longer GPU training on diverse multi-face real photography remains future work.
4. **Physical POCO X6 5G On-Device Camera Validation:** All Phase 2 closure metrics above were collected on Android 16 x86_64 emulator + synthetic/virtual camera feeds; real physical POCO X6 5G camera, autofocus, HDR, and thermal soak testing remain explicitly required before public release.
