package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.ColorCalibrationConfig
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.color.StickerColorClassification
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sqrt

/**
 * Explicit 8-state scanner UX state machine.
 */
enum class ScannerState {
    SEARCHING_FOR_CUBE,
    CUBE_DETECTED,
    ALIGNING,
    ANALYZING_COLORS,
    LOW_CONFIDENCE,
    READY_TO_CAPTURE,
    CAPTURED,
    WAITING_FOR_NEXT_FACE
}

data class Pt2D(val x: Double, val y: Double)

/**
 * Candidate outer quadrilateral of a cube face in upright frame coordinates,
 * ordered clockwise: [TL, TR, BR, BL].
 */
data class QuadGeometry(
    val corners: List<Pt2D>,
    val isConvex: Boolean,
    val frameWidth: Int,
    val frameHeight: Int,
    val guideRect: PixelRect
) {
    init {
        require(corners.size == 4)
    }
}

/**
 * Canonical 300x300 RGB warped face patch (row-major 3 bytes/pixel: R, G, B).
 */
class PatchRgb(
    val width: Int,
    val height: Int,
    val rgb: ByteArray
) {
    init {
        require(rgb.size >= width * height * 3)
    }

    fun r(x: Int, y: Int): Int = rgb[(y * width + x) * 3].toInt() and 0xFF
    fun g(x: Int, y: Int): Int = rgb[(y * width + x) * 3 + 1].toInt() and 0xFF
    fun b(x: Int, y: Int): Int = rgb[(y * width + x) * 3 + 2].toInt() and 0xFF

    fun luma(x: Int, y: Int): Double = 0.299 * r(x, y) + 0.587 * g(x, y) + 0.114 * b(x, y)
}

data class GridStructureMetrics(
    val validBoundaries: Int,
    val totalBoundaries: Int,
    val meanCoreLabStd: Double,
    val maxCoreLabStd: Double,
    val uniformCellsCount: Int,
    val distinctCubeColorClusters: Int,
    val passed: Boolean,
    val reason: String
)

data class ScanGateReport(
    val gate1Presence: Boolean,
    val gate1Aligned: Boolean,
    val gate2Grid: Boolean,
    val gate3Colors: Boolean,
    val gate4Quality: Boolean,
    val gate5Stable: Boolean,
    val gate5TransitionReady: Boolean,
    val primaryReason: String
)

data class ScanFrameFeedback(
    val scannerState: ScannerState,
    val provisionalColors: List<CubeColor?>, // null == UNKNOWN
    val colorClassifications: List<StickerColorClassification>,
    val labTiles: List<CieLab>,
    val glareRatios: FloatArray,
    val sharpnessScore: Double,
    val quadDetected: Boolean,
    val gridMetrics: GridStructureMetrics?,
    val gateReport: ScanGateReport,
    val holdProgress: Float, // 0f..1f toward auto-capture
    val hintMessage: String,
    val canManualCapture: Boolean,
    val readyObservation: FaceLabObservation?
)

sealed interface ManualCaptureDecision {
    data class Accepted(val observation: FaceLabObservation) : ManualCaptureDecision
    data class Rejected(val reason: String) : ManualCaptureDecision
}

/**
 * Pure-Kotlin 5-Gate Rubik's Cube Face Verification & Auto-Capture Pipeline.
 *
 * Eliminates background/monitor/desk false positives by strictly requiring ALL FIVE gates:
 *  - Gate 1 (Cube Presence & Alignment): Valid convex outer quadrilateral inside frame margins,
 *    near-orthogonal corners, perspective consistency, and guide alignment. NEVER falls back to
 *    sampling an empty reticle.
 *  - Gate 2 (3x3 Sticker-Grid Structure): Verifies uniform tile interiors (low intra-cell CIELAB
 *    std-dev, rejecting text monitors and cluttered desks) AND structural seam/boundary evidence
 *    along the 12 internal 1/3 & 2/3 tile borders (works for both stickered and stickerless cubes).
 *  - Gate 3 (Color Confidence): CIELAB/CIEDE2000 classification with explicit UNKNOWN rejection
 *    for dark/gray/out-of-distribution surfaces.
 *  - Gate 4 (Image Quality): Sharpness (Laplacian variance), specular glare (<30%), exposure,
 *    and illumination consistency.
 *  - Gate 5 (Stability & Face Transition): Continuous hold timer resets on any gate drop;
 *    post-capture enters CAPTURED -> WAITING_FOR_NEXT_FACE and refuses repeated capture of the
 *    same stationary face or background until genuine cube rotation/face transition is confirmed.
 */
class CubeScanPipeline(
    private val autoHoldMs: Long = 460L,
    private val capturedBannerMs: Long = 650L,
    private val colorConfig: ColorCalibrationConfig = ColorCalibrationConfig(),
    private val colorProfile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL
) {
    private var currentTargetFace: Face = Face.F
    private var prevLabTiles: List<CieLab>? = null
    private var stableSinceMs: Long = 0L
    private var lastCapturedAtMs: Long = 0L
    private var lastCapturedLabTiles: List<CieLab>? = null
    private var lastCapturedColors: List<CubeColor?>? = null
    private var waitingForTransition: Boolean = false
    private var sawTransitionMotion: Boolean = false
    private var consecutiveMissingQuadFrames: Int = 0

    fun setTargetFace(face: Face, requireTransitionFromPrevious: Boolean = false, nowMs: Long = System.currentTimeMillis()) {
        currentTargetFace = face
        stableSinceMs = 0L
        prevLabTiles = null
        if (requireTransitionFromPrevious && lastCapturedLabTiles != null) {
            waitingForTransition = true
            sawTransitionMotion = false
            consecutiveMissingQuadFrames = 0
            if (lastCapturedAtMs == 0L) lastCapturedAtMs = nowMs
        } else {
            waitingForTransition = false
            sawTransitionMotion = true
            consecutiveMissingQuadFrames = 0
            lastCapturedAtMs = 0L
            lastCapturedLabTiles = null
            lastCapturedColors = null
        }
    }

    fun resetAll() {
        prevLabTiles = null
        stableSinceMs = 0L
        lastCapturedAtMs = 0L
        lastCapturedLabTiles = null
        lastCapturedColors = null
        waitingForTransition = false
        sawTransitionMotion = false
        consecutiveMissingQuadFrames = 0
    }

    fun processFrame(
        quad: QuadGeometry?,
        warpedPatch: PatchRgb?,
        nowMs: Long
    ): ScanFrameFeedback {
        // Brief celebratory CAPTURED hold right after a successful capture
        if (waitingForTransition && lastCapturedAtMs > 0L && (nowMs - lastCapturedAtMs) < capturedBannerMs) {
            return ScanFrameFeedback(
                scannerState = ScannerState.CAPTURED,
                provisionalColors = lastCapturedColors ?: List(9) { null },
                colorClassifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
                labTiles = lastCapturedLabTiles ?: List(9) { CieLab(0.0, 0.0, 0.0) },
                glareRatios = FloatArray(9),
                sharpnessScore = 0.0,
                quadDetected = quad != null,
                gridMetrics = null,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = true,
                    gate2Grid = true,
                    gate3Colors = true,
                    gate4Quality = true,
                    gate5Stable = true,
                    gate5TransitionReady = false,
                    primaryReason = "Face captured"
                ),
                holdProgress = 1f,
                hintMessage = "Face captured. Rotate to the next face.",
                canManualCapture = false,
                readyObservation = null
            )
        }

        // ---- GATE 1: Geometric Cube Presence & Alignment ----
        if (quad == null || warpedPatch == null) {
            stableSinceMs = 0L
            prevLabTiles = null
            if (waitingForTransition) {
                consecutiveMissingQuadFrames++
                if (consecutiveMissingQuadFrames >= 2) {
                    sawTransitionMotion = true
                }
            }
            val state = if (waitingForTransition && !sawTransitionMotion) {
                ScannerState.WAITING_FOR_NEXT_FACE
            } else {
                ScannerState.SEARCHING_FOR_CUBE
            }
            val hint = if (state == ScannerState.WAITING_FOR_NEXT_FACE) {
                "Rotate cube to show the ${currentTargetFace.displayName} face."
            } else {
                "Position your Rubik's Cube inside the frame."
            }
            return ScanFrameFeedback(
                scannerState = state,
                provisionalColors = List(9) { null },
                colorClassifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
                labTiles = List(9) { CieLab(0.0, 0.0, 0.0) },
                glareRatios = FloatArray(9),
                sharpnessScore = 0.0,
                quadDetected = false,
                gridMetrics = null,
                gateReport = ScanGateReport(
                    gate1Presence = false,
                    gate1Aligned = false,
                    gate2Grid = false,
                    gate3Colors = false,
                    gate4Quality = false,
                    gate5Stable = false,
                    gate5TransitionReady = !waitingForTransition || sawTransitionMotion,
                    primaryReason = "No cube face geometry detected"
                ),
                holdProgress = 0f,
                hintMessage = hint,
                canManualCapture = false,
                readyObservation = null
            )
        }

        consecutiveMissingQuadFrames = 0
        val (presenceOk, alignedOk, gate1Reason) = evaluateQuadPresence(quad)
        if (!presenceOk) {
            stableSinceMs = 0L
            prevLabTiles = null
            return ScanFrameFeedback(
                scannerState = if (waitingForTransition && !sawTransitionMotion) {
                    ScannerState.WAITING_FOR_NEXT_FACE
                } else {
                    ScannerState.SEARCHING_FOR_CUBE
                },
                provisionalColors = List(9) { null },
                colorClassifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
                labTiles = List(9) { CieLab(0.0, 0.0, 0.0) },
                glareRatios = FloatArray(9),
                sharpnessScore = 0.0,
                quadDetected = false,
                gridMetrics = null,
                gateReport = ScanGateReport(
                    gate1Presence = false,
                    gate1Aligned = false,
                    gate2Grid = false,
                    gate3Colors = false,
                    gate4Quality = false,
                    gate5Stable = false,
                    gate5TransitionReady = !waitingForTransition || sawTransitionMotion,
                    primaryReason = gate1Reason
                ),
                holdProgress = 0f,
                hintMessage = gate1Reason,
                canManualCapture = false,
                readyObservation = null
            )
        }

        // ---- GATE 2: 3x3 Sticker-Grid Structure + Cell Sampling ----
        val sample = extractCellsAndGrid(warpedPatch)
        val grid = sample.gridMetrics
        val labTiles = sample.labTiles
        val glareRatios = sample.glareRatios

        // ---- GATE 3: Perceptual Color Confidence with UNKNOWN rejection ----
        val classifications = GlobalColorResolver.classifyFaceWithConfidence(labTiles, colorProfile, colorConfig)
        val provisionalColors = classifications.map { it.color }
        val unknownCount = classifications.count { it.isUnknown }
        val lowConfCount = classifications.count { !it.isConfident }
        val gate3Ok = unknownCount == 0 && lowConfCount <= 2

        // ---- GATE 4: Image Quality (Sharpness, Glare, Exposure, Lighting Consistency) ----
        val sharpness = computeLaplacianVariance(warpedPatch)
        val maxGlare = glareRatios.maxOrNull() ?: 0f
        val meanL = labTiles.map { it.l }.average()
        val maxChroma = labTiles.maxOfOrNull { it.chroma } ?: 0.0
        val minTileL = labTiles.minOfOrNull { it.l } ?: 0.0
        val lightingSpreadBad = hasSevereSameColorLightingMismatch(labTiles, provisionalColors)

        val qualityFailureReason = when {
            maxGlare > MAX_TILE_GLARE_RATIO -> "Tilt cube slightly to clear glare."
            sharpness < MIN_LAPLACIAN_SHARPNESS -> "Hold steady — image is blurry."
            meanL < MIN_EXPOSURE_L || minTileL < MIN_TILE_L -> "Too dark — move to brighter lighting."
            meanL > MAX_EXPOSURE_L && maxChroma < 12.0 -> "Overexposed — reduce direct light."
            lightingSpreadBad -> "Uneven shadow across cube — adjust angle."
            else -> ""
        }
        val gate4Ok = qualityFailureReason.isEmpty()

        // If Gate 1 passed presence but failed guide alignment -> ALIGNING (never auto-capture!)
        if (!alignedOk) {
            stableSinceMs = 0L
            prevLabTiles = null
            if (waitingForTransition) {
                sawTransitionMotion = true
            }
            return ScanFrameFeedback(
                scannerState = ScannerState.ALIGNING,
                provisionalColors = provisionalColors,
                colorClassifications = classifications,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness,
                quadDetected = true,
                gridMetrics = grid,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = false,
                    gate2Grid = grid.passed,
                    gate3Colors = gate3Ok,
                    gate4Quality = gate4Ok,
                    gate5Stable = false,
                    gate5TransitionReady = !waitingForTransition || sawTransitionMotion,
                    primaryReason = gate1Reason
                ),
                holdProgress = 0f,
                hintMessage = gate1Reason,
                canManualCapture = false,
                readyObservation = null
            )
        }

        // If Gate 2 failed (not a genuine 3x3 sticker grid — e.g., monitor text, desk, blank box)
        if (!grid.passed) {
            stableSinceMs = 0L
            prevLabTiles = null
            return ScanFrameFeedback(
                scannerState = if (waitingForTransition && !sawTransitionMotion) {
                    ScannerState.WAITING_FOR_NEXT_FACE
                } else {
                    ScannerState.SEARCHING_FOR_CUBE
                },
                provisionalColors = List(9) { null },
                colorClassifications = classifications,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness,
                quadDetected = false,
                gridMetrics = grid,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = true,
                    gate2Grid = false,
                    gate3Colors = gate3Ok,
                    gate4Quality = gate4Ok,
                    gate5Stable = false,
                    gate5TransitionReady = !waitingForTransition || sawTransitionMotion,
                    primaryReason = grid.reason
                ),
                holdProgress = 0f,
                hintMessage = if (waitingForTransition && !sawTransitionMotion) {
                    "Rotate cube to show the ${currentTargetFace.displayName} face."
                } else {
                    "Position your Rubik's Cube inside the frame."
                },
                canManualCapture = false,
                readyObservation = null
            )
        }

        // ---- GATE 5A: Mandatory Face-Transition Check after a previous capture ----
        if (waitingForTransition) {
            val prevCapLabs = lastCapturedLabTiles
            val prevCapCols = lastCapturedColors
            val faceChanged = isDistinctFromLastCapturedFace(
                newLabs = labTiles,
                newColors = provisionalColors,
                prevLabs = prevCapLabs,
                prevColors = prevCapCols
            )
            if (faceChanged) {
                sawTransitionMotion = true
            }
            if (!sawTransitionMotion || !faceChanged) {
                stableSinceMs = 0L
                prevLabTiles = labTiles
                return ScanFrameFeedback(
                    scannerState = ScannerState.WAITING_FOR_NEXT_FACE,
                    provisionalColors = provisionalColors,
                    colorClassifications = classifications,
                    labTiles = labTiles,
                    glareRatios = glareRatios,
                    sharpnessScore = sharpness,
                    quadDetected = true,
                    gridMetrics = grid,
                    gateReport = ScanGateReport(
                        gate1Presence = true,
                        gate1Aligned = true,
                        gate2Grid = true,
                        gate3Colors = gate3Ok,
                        gate4Quality = gate4Ok,
                        gate5Stable = false,
                        gate5TransitionReady = false,
                        primaryReason = "Same face still in frame — rotate cube"
                    ),
                    holdProgress = 0f,
                    hintMessage = "Rotate cube to show the ${currentTargetFace.displayName} face.",
                    canManualCapture = false,
                    readyObservation = null
                )
            }
            // Genuine new face detected — unlock transition gate!
            waitingForTransition = false
        }

        // ---- Check Gate 4 (Quality) & Gate 3 (Color Confidence) ----
        if (!gate4Ok) {
            stableSinceMs = 0L
            prevLabTiles = labTiles
            return ScanFrameFeedback(
                scannerState = ScannerState.LOW_CONFIDENCE,
                provisionalColors = provisionalColors,
                colorClassifications = classifications,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness,
                quadDetected = true,
                gridMetrics = grid,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = true,
                    gate2Grid = true,
                    gate3Colors = gate3Ok,
                    gate4Quality = false,
                    gate5Stable = false,
                    gate5TransitionReady = true,
                    primaryReason = qualityFailureReason
                ),
                holdProgress = 0f,
                hintMessage = qualityFailureReason,
                canManualCapture = false,
                readyObservation = null
            )
        }

        if (!gate3Ok) {
            stableSinceMs = 0L
            prevLabTiles = labTiles
            val reason = if (unknownCount >= 5) {
                "Position your Rubik's Cube inside the frame."
            } else {
                "Some colors are unclear — adjust lighting or angle."
            }
            return ScanFrameFeedback(
                scannerState = if (unknownCount >= 5) ScannerState.SEARCHING_FOR_CUBE else ScannerState.LOW_CONFIDENCE,
                provisionalColors = provisionalColors,
                colorClassifications = classifications,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness,
                quadDetected = true,
                gridMetrics = grid,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = true,
                    gate2Grid = true,
                    gate3Colors = false,
                    gate4Quality = true,
                    gate5Stable = false,
                    gate5TransitionReady = true,
                    primaryReason = reason
                ),
                holdProgress = 0f,
                hintMessage = reason,
                canManualCapture = false,
                readyObservation = null
            )
        }

        // ---- GATE 5B: Continuous Temporal Stability Timer (Gates 1-4 ALL passed!) ----
        val prev = prevLabTiles
        val maxDrift = if (prev != null && prev.size == 9) {
            var worst = 0.0
            for (i in 0 until 9) {
                val d = CieLab.deltaE2000(prev[i], labTiles[i])
                if (d > worst) worst = d
            }
            worst
        } else {
            Double.POSITIVE_INFINITY
        }
        prevLabTiles = labTiles

        val isSteadyFrame = maxDrift < MAX_INTERFRAME_DELTA_E
        if (isSteadyFrame) {
            if (stableSinceMs == 0L) stableSinceMs = nowMs
        } else {
            stableSinceMs = 0L
        }

        val holdMs = if (stableSinceMs > 0L) (nowMs - stableSinceMs) else 0L
        val holdProgress = (holdMs.toFloat() / autoHoldMs.toFloat()).coerceIn(0f, 1f)

        val readyObs = if (holdProgress >= 1f) {
            val obs = FaceLabObservation(
                face = currentTargetFace,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness
            )
            // Lock post-capture transition immediately so the same face cannot double-capture!
            lastCapturedAtMs = nowMs
            lastCapturedLabTiles = labTiles
            lastCapturedColors = provisionalColors
            waitingForTransition = true
            sawTransitionMotion = false
            consecutiveMissingQuadFrames = 0
            stableSinceMs = 0L
            obs
        } else {
            null
        }

        val state = when {
            readyObs != null -> ScannerState.CAPTURED
            holdProgress >= 0.45f -> ScannerState.READY_TO_CAPTURE
            isSteadyFrame -> ScannerState.ANALYZING_COLORS
            else -> ScannerState.CUBE_DETECTED
        }

        val hint = when (state) {
            ScannerState.CAPTURED -> "Face captured. Rotate to the next face."
            ScannerState.READY_TO_CAPTURE, ScannerState.ANALYZING_COLORS -> "Hold steady..."
            else -> "Cube detected."
        }

        return ScanFrameFeedback(
            scannerState = state,
            provisionalColors = provisionalColors,
            colorClassifications = classifications,
            labTiles = labTiles,
            glareRatios = glareRatios,
            sharpnessScore = sharpness,
            quadDetected = true,
            gridMetrics = grid,
            gateReport = ScanGateReport(
                gate1Presence = true,
                gate1Aligned = true,
                gate2Grid = true,
                gate3Colors = true,
                gate4Quality = true,
                gate5Stable = holdProgress >= 1f,
                gate5TransitionReady = true,
                primaryReason = "All gates passed"
            ),
            holdProgress = holdProgress,
            hintMessage = hint,
            canManualCapture = true,
            readyObservation = readyObs
        )
    }

    /**
     * Manual capture STILL enforces Gates 1-4 so users cannot accidentally capture a blank wall,
     * dark monitor, or glare-corrupted face.
     */
    fun validateManualCapture(feedback: ScanFrameFeedback?, nowMs: Long): ManualCaptureDecision {
        if (feedback == null) {
            return ManualCaptureDecision.Rejected("Position your Rubik's Cube inside the frame.")
        }
        val g = feedback.gateReport
        if (!g.gate1Presence || !g.gate2Grid) {
            return ManualCaptureDecision.Rejected("No valid Rubik's Cube face detected in frame.")
        }
        if (!g.gate1Aligned) {
            return ManualCaptureDecision.Rejected(g.primaryReason)
        }
        if (!g.gate4Quality) {
            return ManualCaptureDecision.Rejected(g.primaryReason)
        }
        if (!g.gate3Colors) {
            return ManualCaptureDecision.Rejected("Some colors are unclear — adjust lighting before capturing.")
        }
        val obs = FaceLabObservation(
            face = currentTargetFace,
            labTiles = feedback.labTiles,
            glareRatios = feedback.glareRatios,
            sharpnessScore = feedback.sharpnessScore
        )
        lastCapturedAtMs = nowMs
        lastCapturedLabTiles = feedback.labTiles
        lastCapturedColors = feedback.provisionalColors
        waitingForTransition = true
        sawTransitionMotion = false
        consecutiveMissingQuadFrames = 0
        stableSinceMs = 0L
        return ManualCaptureDecision.Accepted(obs)
    }

    companion object {
        const val PATCH_SIZE = 300
        private const val MIN_CORNER_MARGIN_PX = 4.0
        private const val MIN_INTERIOR_ANGLE_DEG = 70.0
        private const val MAX_INTERIOR_ANGLE_DEG = 110.0
        private const val MAX_INPLANE_TILT_DEG = 20.0
        private const val MIN_ASPECT = 0.76
        private const val MAX_ASPECT = 1.32
        private const val MIN_EDGE_SYMMETRY = 0.76

        private const val MAX_CELL_CORE_STD = 10.8
        private const val MAX_MEAN_CORE_STD = 8.6
        private const val MIN_VALID_GRID_BOUNDARIES = 7
        private const val MIN_LAPLACIAN_SHARPNESS = 22.0
        private const val MAX_TILE_GLARE_RATIO = 0.30f
        private const val MIN_EXPOSURE_L = 22.0
        private const val MAX_EXPOSURE_L = 93.0
        private const val MIN_TILE_L = 14.0
        private const val MAX_INTERFRAME_DELTA_E = 4.0

        /**
         * Gate 1 evaluation: verifies convexity, corner visibility inside frame bounds,
         * orthogonal corner geometry, perspective symmetry, and alignment with the scanning guide.
         * Returns Triple(crediblePresence, alignedWithGuide, userMessage).
         */
        internal fun evaluateQuadPresence(quad: QuadGeometry): Triple<Boolean, Boolean, String> {
            if (!quad.isConvex) {
                return Triple(false, false, "Position your Rubik's Cube inside the frame.")
            }

            val pts = quad.corners
            // 1. All 4 corners strictly visible inside frame (rejects partial/clipped cubes!)
            for (p in pts) {
                if (p.x < MIN_CORNER_MARGIN_PX || p.x > quad.frameWidth - MIN_CORNER_MARGIN_PX ||
                    p.y < MIN_CORNER_MARGIN_PX || p.y > quad.frameHeight - MIN_CORNER_MARGIN_PX
                ) {
                    return Triple(false, false, "Keep all four corners of the cube inside the frame.")
                }
            }

            // 2. Edge lengths & perspective symmetry
            val topW = hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
            val botW = hypot(pts[2].x - pts[3].x, pts[2].y - pts[3].y)
            val leftH = hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y)
            val rightH = hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y)

            val avgW = 0.5 * (topW + botW)
            val avgH = 0.5 * (leftH + rightH)
            if (avgW < 42.0 || avgH < 42.0) {
                return Triple(false, false, "Position your Rubik's Cube inside the frame.")
            }

            val aspect = avgW / avgH
            val symW = min(topW, botW) / max(topW, botW)
            val symH = min(leftH, rightH) / max(leftH, rightH)
            if (aspect !in MIN_ASPECT..MAX_ASPECT || symW < MIN_EDGE_SYMMETRY || symH < MIN_EDGE_SYMMETRY) {
                return Triple(true, false, "Hold the cube face flat toward the camera.")
            }

            // 3. Interior corner angles must be near 90° (rejects skewed parallelograms/trapezoids)
            for (i in 0 until 4) {
                val prev = pts[(i + 3) % 4]
                val curr = pts[i]
                val next = pts[(i + 1) % 4]
                val angle = cornerAngleDeg(prev, curr, next)
                if (angle !in MIN_INTERIOR_ANGLE_DEG..MAX_INTERIOR_ANGLE_DEG) {
                    return Triple(true, false, "Hold the cube face flat toward the camera.")
                }
            }

            // 4. Area relative to guide box
            val area = polygonArea(pts)
            val guideArea = quad.guideRect.area.coerceAtLeast(1.0)
            val areaRatio = area / guideArea
            if (areaRatio < 0.16) {
                return Triple(false, false, "Position your Rubik's Cube inside the frame.")
            }
            if (areaRatio < 0.32) {
                return Triple(true, false, "Move the cube slightly closer.")
            }
            if (areaRatio > 1.48) {
                return Triple(true, false, "Move the cube slightly farther away.")
            }

            // 5. Guide center alignment & in-plane rotation
            val cx = pts.sumOf { it.x } * 0.25
            val cy = pts.sumOf { it.y } * 0.25
            val guideSize = 0.5 * (quad.guideRect.width + quad.guideRect.height)
            val centerDist = hypot(cx - quad.guideRect.centerX, cy - quad.guideRect.centerY)
            if (centerDist > guideSize * 0.24) {
                return Triple(true, false, "Center the cube inside the frame.")
            }

            val topEdgeAngleDeg = abs(atan2(pts[1].y - pts[0].y, pts[1].x - pts[0].x) * 180.0 / PI)
            if (topEdgeAngleDeg > MAX_INPLANE_TILT_DEG) {
                return Triple(true, false, "Straighten the cube with the guide.")
            }

            return Triple(true, true, "Aligned")
        }

        private data class CellAndGridExtraction(
            val labTiles: List<CieLab>,
            val glareRatios: FloatArray,
            val gridMetrics: GridStructureMetrics
        )

        /**
         * Gate 2 evaluation: samples inner 45% of all 9 cells with trimmed median CIELAB,
         * measures intra-cell color uniformity (rejecting text/clutter), and verifies internal
         * 3x3 grid seam structure across all 12 internal cell boundaries.
         */
        private fun extractCellsAndGrid(patch: PatchRgb): CellAndGridExtraction {
            val cellSize = patch.width / 3
            val margin = (cellSize * 0.275).toInt() // inner 45%
            val sampleLen = (cellSize - margin * 2).coerceAtLeast(8)
            val stride = 3

            val labTiles = ArrayList<CieLab>(9)
            val glareRatios = FloatArray(9)
            val coreStds = DoubleArray(9)

            val lVals = DoubleArray(400)
            val aVals = DoubleArray(400)
            val bVals = DoubleArray(400)

            for (row in 0 until 3) {
                for (col in 0 until 3) {
                    val y0 = row * cellSize + margin
                    val x0 = col * cellSize + margin
                    var count = 0
                    var glareCount = 0

                    var y = y0
                    while (y < y0 + sampleLen && count < lVals.size) {
                        var x = x0
                        while (x < x0 + sampleLen && count < lVals.size) {
                            val pr = patch.r(x, y)
                            val pg = patch.g(x, y)
                            val pb = patch.b(x, y)
                            val lab = CieLab.fromRgb(pr, pg, pb)
                            lVals[count] = lab.l
                            aVals[count] = lab.a
                            bVals[count] = lab.b
                            // True specular sensor clipping (not normal bright white stickers ~235-246)
                            if (pr >= 251 && pg >= 251 && pb >= 251) glareCount++
                            count++
                            x += stride
                        }
                        y += stride
                    }

                    val idx = row * 3 + col
                    if (count == 0) {
                        labTiles.add(CieLab(0.0, 0.0, 0.0))
                        glareRatios[idx] = 0f
                        coreStds[idx] = 99.0
                        continue
                    }

                    glareRatios[idx] = glareCount.toFloat() / count.toFloat()

                    // Trimmed median: discard darkest 15% & brightest 20%
                    val order = (0 until count).sortedBy { lVals[it] }
                    val lo = (count * 0.15).toInt().coerceIn(0, count - 1)
                    val hi = (count * 0.80).toInt().coerceIn(lo + 1, count)
                    val n = hi - lo

                    val trimL = DoubleArray(n) { lVals[order[lo + it]] }.apply { sort() }
                    val trimA = DoubleArray(n) { aVals[order[lo + it]] }.apply { sort() }
                    val trimB = DoubleArray(n) { bVals[order[lo + it]] }.apply { sort() }

                    val mid = n / 2
                    val medLab = CieLab(trimL[mid], trimA[mid], trimB[mid])
                    labTiles.add(medLab)

                    // Compute intra-cell CIELAB dispersion across ALL sampled core pixels (not just trimmed)
                    // so text characters, cluttered edges, or glare streaks inside a cell are caught!
                    var sumSq = 0.0
                    for (k in 0 until count) {
                        val dl = lVals[k] - medLab.l
                        val da = aVals[k] - medLab.a
                        val db = bVals[k] - medLab.b
                        sumSq += (dl * dl + da * da + db * db)
                    }
                    coreStds[idx] = sqrt(sumSq / count)
                }
            }

            val uniformCount = coreStds.count { it <= MAX_CELL_CORE_STD }
            val meanStd = coreStds.average()
            val maxStd = coreStds.maxOrNull() ?: 99.0

            // Inspect all 12 internal tile boundaries (6 vertical at x=1/3,2/3; 6 horizontal at y=1/3,2/3)
            var validBoundaries = 0
            // 6 vertical boundaries: between (row, col) and (row, col+1)
            for (row in 0 until 3) {
                val yStart = row * cellSize + (cellSize * 0.22).toInt()
                val yEnd = (row + 1) * cellSize - (cellSize * 0.22).toInt()
                for (col in 0 until 2) {
                    val bx = (col + 1) * cellSize
                    val cellA = labTiles[row * 3 + col]
                    val cellB = labTiles[row * 3 + col + 1]
                    if (isVerticalBoundaryConfirmed(patch, bx, yStart, yEnd, cellA, cellB)) {
                        validBoundaries++
                    }
                }
            }
            // 6 horizontal boundaries: between (row, col) and (row+1, col)
            for (row in 0 until 2) {
                val by = (row + 1) * cellSize
                for (col in 0 until 3) {
                    val xStart = col * cellSize + (cellSize * 0.22).toInt()
                    val xEnd = (col + 1) * cellSize - (cellSize * 0.22).toInt()
                    val cellA = labTiles[row * 3 + col]
                    val cellB = labTiles[(row + 1) * 3 + col]
                    if (isHorizontalBoundaryConfirmed(patch, by, xStart, xEnd, cellA, cellB)) {
                        validBoundaries++
                    }
                }
            }

            // Count distinct crisp high-separation tile clusters on the face (helps clean stickerless cubes)
            val distinctClusters = countDistinctColorClusters(labTiles)

            val uniformityOk = uniformCount >= 8 && meanStd <= MAX_MEAN_CORE_STD
            val gridOk = uniformityOk && (
                validBoundaries >= MIN_VALID_GRID_BOUNDARIES ||
                    (validBoundaries >= 5 && distinctClusters >= 4 && meanStd <= 5.5)
                )

            val reason = when {
                !uniformityOk -> "Non-uniform texture inside grid cells (meanStd=${"%.1f".format(meanStd)})"
                !gridOk -> "Missing 3x3 sticker grid boundaries ($validBoundaries/12)"
                else -> "3x3 sticker grid verified ($validBoundaries/12)"
            }

            return CellAndGridExtraction(
                labTiles = labTiles,
                glareRatios = glareRatios,
                gridMetrics = GridStructureMetrics(
                    validBoundaries = validBoundaries,
                    totalBoundaries = 12,
                    meanCoreLabStd = meanStd,
                    maxCoreLabStd = maxStd,
                    uniformCellsCount = uniformCount,
                    distinctCubeColorClusters = distinctClusters,
                    passed = gridOk,
                    reason = reason
                )
            )
        }

        private fun isVerticalBoundaryConfirmed(
            patch: PatchRgb,
            bx: Int,
            yStart: Int,
            yEnd: Int,
            cellA: CieLab,
            cellB: CieLab
        ): Boolean {
            var seamGradSum = 0.0
            var interiorGradSum = 0.0
            var seamMinLSum = 0.0
            var samples = 0

            var y = yStart
            while (y < yEnd) {
                var minL = 100.0
                var maxGrad = 0.0
                for (dx in -6..6) {
                    val x = (bx + dx).coerceIn(2, patch.width - 3)
                    val lHere = patch.luma(x, y) * (100.0 / 255.0)
                    if (lHere < minL) minL = lHere
                    val g = colorStepDist(patch, x - 2, y, x + 2, y)
                    if (g > maxGrad) maxGrad = g
                }
                seamMinLSum += minL
                seamGradSum += maxGrad

                // Interior reference gradients inside cell A (bx - 24) and cell B (bx + 24)
                val ixA = (bx - 24).coerceIn(2, patch.width - 3)
                val ixB = (bx + 24).coerceIn(2, patch.width - 3)
                val intG = 0.5 * (colorStepDist(patch, ixA - 2, y, ixA + 2, y) +
                    colorStepDist(patch, ixB - 2, y, ixB + 2, y))
                interiorGradSum += intG
                samples++
                y += 3
            }

            if (samples == 0) return false
            val avgSeamMinL = seamMinLSum / samples
            val avgSeamGrad = seamGradSum / samples
            val avgIntGrad = interiorGradSum / samples
            return classifyBoundarySignal(avgSeamMinL, avgSeamGrad, avgIntGrad, cellA, cellB)
        }

        private fun isHorizontalBoundaryConfirmed(
            patch: PatchRgb,
            by: Int,
            xStart: Int,
            xEnd: Int,
            cellA: CieLab,
            cellB: CieLab
        ): Boolean {
            var seamGradSum = 0.0
            var interiorGradSum = 0.0
            var seamMinLSum = 0.0
            var samples = 0

            var x = xStart
            while (x < xEnd) {
                var minL = 100.0
                var maxGrad = 0.0
                for (dy in -6..6) {
                    val y = (by + dy).coerceIn(2, patch.height - 3)
                    val lHere = patch.luma(x, y) * (100.0 / 255.0)
                    if (lHere < minL) minL = lHere
                    val g = colorStepDist(patch, x, y - 2, x, y + 2)
                    if (g > maxGrad) maxGrad = g
                }
                seamMinLSum += minL
                seamGradSum += maxGrad

                val iyA = (by - 24).coerceIn(2, patch.height - 3)
                val iyB = (by + 24).coerceIn(2, patch.height - 3)
                val intG = 0.5 * (colorStepDist(patch, x, iyA - 2, x, iyA + 2) +
                    colorStepDist(patch, x, iyB - 2, x, iyB + 2))
                interiorGradSum += intG
                samples++
                x += 3
            }

            if (samples == 0) return false
            val avgSeamMinL = seamMinLSum / samples
            val avgSeamGrad = seamGradSum / samples
            val avgIntGrad = interiorGradSum / samples
            return classifyBoundarySignal(avgSeamMinL, avgSeamGrad, avgIntGrad, cellA, cellB)
        }

        private fun classifyBoundarySignal(
            avgSeamMinL: Double,
            avgSeamGrad: Double,
            avgIntGrad: Double,
            cellA: CieLab,
            cellB: CieLab
        ): Boolean {
            val gradRatio = avgSeamGrad / max(avgIntGrad, 3.0)
            val coreDipL = min(cellA.l, cellB.l) - avgSeamMinL
            val colorStepDe = CieLab.deltaE2000(cellA, cellB)

            // Reject chaotic noisy patches where interior gradient is itself huge
            if (avgIntGrad > 28.0) return false

            val stickeredBorder = coreDipL >= 7.5 && avgSeamGrad >= 16.0 && gradRatio >= 1.65
            val stickerlessColorStep = colorStepDe >= 13.0 && avgSeamGrad >= 18.0 && gradRatio >= 1.60
            val stickerlessMicroBevel = coreDipL >= 3.5 && avgSeamGrad >= 11.0 && gradRatio >= 1.95
            return stickeredBorder || stickerlessColorStep || stickerlessMicroBevel
        }

        private fun colorStepDist(patch: PatchRgb, x1: Int, y1: Int, x2: Int, y2: Int): Double {
            val dr = (patch.r(x1, y1) - patch.r(x2, y2)).toDouble()
            val dg = (patch.g(x1, y1) - patch.g(x2, y2)).toDouble()
            val db = (patch.b(x1, y1) - patch.b(x2, y2)).toDouble()
            return sqrt(dr * dr + dg * dg + db * db)
        }

        private fun countDistinctColorClusters(labTiles: List<CieLab>): Int {
            val reps = mutableListOf<CieLab>()
            for (tile in labTiles) {
                if (reps.none { CieLab.deltaE2000(it, tile) < 14.0 }) {
                    reps.add(tile)
                }
            }
            return reps.size
        }

        /**
         * Discrete 3x3 Laplacian variance on the grayscale 300x300 warped patch.
         */
        internal fun computeLaplacianVariance(patch: PatchRgb): Double {
            val step = 2
            var sum = 0.0
            var sumSq = 0.0
            var count = 0
            var y = 2
            while (y < patch.height - 2) {
                var x = 2
                while (x < patch.width - 2) {
                    val lap = patch.luma(x - 1, y) + patch.luma(x + 1, y) +
                        patch.luma(x, y - 1) + patch.luma(x, y + 1) -
                        4.0 * patch.luma(x, y)
                    sum += lap
                    sumSq += lap * lap
                    count++
                    x += step
                }
                y += step
            }
            if (count == 0) return 0.0
            val mean = sum / count
            return (sumSq / count) - mean * mean
        }

        private fun hasSevereSameColorLightingMismatch(
            labTiles: List<CieLab>,
            colors: List<CubeColor?>
        ): Boolean {
            val grouped = mutableMapOf<CubeColor, MutableList<Double>>()
            for (i in 0 until 9) {
                val c = colors[i] ?: continue
                grouped.getOrPut(c) { mutableListOf() }.add(labTiles[i].l)
            }
            for ((_, ls) in grouped) {
                if (ls.size >= 2) {
                    val spread = (ls.maxOrNull() ?: 0.0) - (ls.minOrNull() ?: 0.0)
                    if (spread > 32.0) return true
                }
            }
            return false
        }

        /**
         * Confirms a newly presented face is genuinely distinct from the immediately preceding
         * captured face using BOTH full 9-tile pattern evidence and center-color evidence
         * (never relying exclusively on center color alone).
         */
        internal fun isDistinctFromLastCapturedFace(
            newLabs: List<CieLab>,
            newColors: List<CubeColor?>,
            prevLabs: List<CieLab>?,
            prevColors: List<CubeColor?>?
        ): Boolean {
            if (prevLabs == null || prevLabs.size != 9) return true
            val centerDelta = CieLab.deltaE2000(newLabs[4], prevLabs[4])
            var changedLabTiles = 0
            var changedColorTiles = 0
            for (i in 0 until 9) {
                if (CieLab.deltaE2000(newLabs[i], prevLabs[i]) >= 12.0) changedLabTiles++
                if (prevColors != null && newColors[i] != null && prevColors[i] != null &&
                    newColors[i] != prevColors[i]
                ) {
                    changedColorTiles++
                }
            }
            return centerDelta >= 12.0 || changedLabTiles >= 2 || changedColorTiles >= 2
        }

        private fun cornerAngleDeg(prev: Pt2D, curr: Pt2D, next: Pt2D): Double {
            val ux = prev.x - curr.x; val uy = prev.y - curr.y
            val vx = next.x - curr.x; val vy = next.y - curr.y
            val denom = hypot(ux, uy) * hypot(vx, vy)
            if (denom < 1e-6) return 0.0
            val cosTheta = ((ux * vx + uy * vy) / denom).coerceIn(-1.0, 1.0)
            return acos(cosTheta) * 180.0 / PI
        }

        private fun polygonArea(pts: List<Pt2D>): Double {
            var sum = 0.0
            for (i in pts.indices) {
                val a = pts[i]
                val b = pts[(i + 1) % pts.size]
                sum += (a.x * b.y - b.x * a.y)
            }
            return abs(sum) * 0.5
        }
    }
}
