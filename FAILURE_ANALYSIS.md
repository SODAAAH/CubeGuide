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

## Remaining Open Architectural Bottlenecks (Honest Engineering Assessment)

1. **Multi-Face Oblique 4-Corner Extraction (PRIMARY BOTTLENECK):** When 2–3 cube faces are simultaneously visible (tilted 20°–45° or touching a frame border as in `seq_03` and tilted `e2e_6face` views), classical OpenCV outer silhouettes become 6-vertex hexagons and BFS merges stickers across adjacent faces (`> 12` stickers). **Recommendation:** Complete Experiment 2 MobileNetV3-Small 4-corner keypoint training on Google Colab GPU so Stage-1 neural landmarks directly emit per-face 4-corner quads inside the ONNX ROI.
2. **Distant Small Cubes (`z > 0.58 m`, `< 25 px` in 320×320):** Stage-0 ONNX achieves `50%` recall on `distant_small_cube` because `4×` zoom only runs after a pass-1 detection (`score >= 0.50`). Adding a center-crop fallback probe when idle (`SEARCHING_FOR_CUBE` for `> 1.5 s`) would recover distant cubes without raising normal-distance latency.
3. **Extreme Low-Light Color Classification (`dark_low_light`: `67.6%` sticker accuracy):** Under `0.46×–0.72×` exposure with strong `2900K/7200K` color temperature cast, single-face provisional classification confuses shadowed Red/Orange/Yellow before 6-face white-balance anchoring. Encouraging camera torch or AE exposure lock in low light (already available via CameraX) is recommended.
4. **Pure-Kotlin Fallback Hard-Negative Leakage on Laptop Keyboards (`6 / 500` in JVM, `0 / 40` on Android OpenCV+ONNX):** When OpenCV is absent (pure-Kotlin fallback) and `onnx_score = 0.0`, high-contrast tiled keyboard/Mondrian grids occasionally slip past `FullFrameCubeLocator` (`1.2%` FPR). On real Android builds (which always bundle OpenCV + ONNX), hard-negative auto-capture FPR was **`0.0%` (`0 / 40`)**.
