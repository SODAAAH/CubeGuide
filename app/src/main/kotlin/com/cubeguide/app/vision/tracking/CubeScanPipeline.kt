package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.NormPoint
import com.cubeguide.app.vision.camera.VisibleAnalysisBounds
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
    WAITING_FOR_NEXT_FACE,
    ALREADY_SCANNED,
    ALL_CAPTURED
}

enum class FaceOverlayStatus {
    DETECTED,
    ANALYZING,
    READY,
    CAPTURED,
    ALREADY_SCANNED,
    LOW_CONFIDENCE
}

/**
 * Per-face visual overlay telemetry supporting 1, 2, or 3 simultaneously visible cube faces.
 */
data class TrackedFaceOverlay(
    val cornersAnalysisPx: List<Pt2D>,
    val cornersPreviewNorm: List<NormPoint>? = null,
    val status: FaceOverlayStatus,
    val centerColor: CubeColor?,
    val centerDisplayArgb: Long,
    val matchedSlotId: Int? = null,
    val holdProgress: Float = 0f,
    val label: String = ""
)

data class Pt2D(val x: Double, val y: Double)

/**
 * Candidate outer quadrilateral of a cube face in upright frame coordinates,
 * ordered clockwise: [c0, c1, c2, c3].
 *
 * Completely decoupled from any fixed reticle or guide box: a cube face can appear
 * anywhere inside `visibleBounds` (or full frame if null), at any in-plane rotation,
 * and with realistic perspective trapezoid foreshortening.
 */
data class QuadGeometry(
    val corners: List<Pt2D>,
    val isConvex: Boolean,
    val frameWidth: Int,
    val frameHeight: Int,
    val visibleBounds: VisibleAnalysisBounds? = null
) {
    init {
        require(corners.size == 4)
    }
}

/**
 * A single candidate cube face extracted from full-frame search (OpenCV or pure-Kotlin)
 * paired with its perspective-rectified 300x300 RGB patch.
 */
data class FaceCandidate(
    val quad: QuadGeometry,
    val warpedPatch: PatchRgb,
    val detectorPriorScore: Double = 0.0,
    var cachedEval: CubeScanPipeline.CandidateEval? = null
)

/**
 * Canonical RGB image buffer (row-major 3 bytes/pixel: R, G, B).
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
    val readyObservation: FaceLabObservation?,
    val trackedQuadAnalysisPx: List<Pt2D>? = null,
    val trackedQuadPreviewNorm: List<NormPoint>? = null,
    val trackingConfidence: Float = 0f,
    val isUsingRoiTracking: Boolean = false,
    val processingTimeMs: Double = 0.0,
    // Order-independent & multi-face scanning fields
    val trackedFaces: List<TrackedFaceOverlay> = emptyList(),
    val newlyCapturedFaces: List<RegisteredFaceRecord> = emptyList(),
    val registeredFacesSnapshot: List<RegisteredFaceRecord> = emptyList(),
    val matchedExistingSlotId: Int? = null,
    val rescanningSlotId: Int? = null,
    val confidenceReport: RecognitionConfidenceReport? = null
)

sealed interface ManualCaptureDecision {
    data class Accepted(val observation: FaceLabObservation) : ManualCaptureDecision
    data class AcceptedRecord(val record: RegisteredFaceRecord) : ManualCaptureDecision
    data class Rejected(val reason: String) : ManualCaptureDecision
}

/**
 * Snapshot of a previously captured face used to prevent repeated capture of the same face
 * (including 90°/180°/270° rotated presentations) across all 6 faces, combining center CIELAB,
 * 9-tile pattern identity, provisional colors, and orientation/tracking history.
 */
data class CapturedFaceSignature(
    val face: Face,
    val labTiles: List<CieLab>,
    val colors: List<CubeColor?>,
    val capturedAtMs: Long,
    val topEdgeAngleRad: Double
)

/**
 * Pure-Kotlin Full-Frame 5-Gate Rubik's Cube Face Verification & Auto-Capture Pipeline.
 *
 * Full-Frame Automatic Recognition guarantees:
 *  - ZERO fixed-box / reticle position, size, or horizontal-angle constraints.
 *  - Gate 1 (Full-Frame Perspective Cube Presence): Validates strict convexity, all 4 corners
 *    unclipped inside visible camera bounds, readable apparent size (multi-distance), and
 *    perspective-trapezoid consistency (interior angles 48°..132°, aspect 0.50..2.00, arbitrary 0-360° rotation).
 *  - Gate 2 (3x3 Sticker-Grid Structure): Verifies uniform tile interiors AND structural
 *    seam/boundary evidence across the 12 internal 1/3 & 2/3 tile borders (stickered & stickerless).
 *  - Gate 3 (Perceptual Color Confidence): CIELAB/CIEDE2000 classification with explicit UNKNOWN
 *    rejection for dark, gray, or out-of-distribution backgrounds/keyboards.
 *  - Gate 4 (Image Quality): Sharpness (Laplacian variance), specular glare (<30%), exposure,
 *    and illumination consistency.
 *  - Gate 5 (Stability, Motion & 6-Face Transition History): Tracks all previously captured faces
 *    across all 4 in-plane rotations, requires genuine face change + low cube motion + stable colors
 *    before auto-capturing, and never double-captures a stationary or previously scanned face.
 */
class CubeScanPipeline(
    private val autoHoldMs: Long = 460L,
    private val capturedBannerMs: Long = 650L,
    private val colorConfig: ColorCalibrationConfig = ColorCalibrationConfig(),
    private val colorProfile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
    private val confidenceThresholds: RecognitionConfidenceThresholds = RecognitionConfidenceThresholds()
) {
    private var currentTargetFace: Face = Face.F
    private var prevLabTiles: List<CieLab>? = null
    private var stableSinceMs: Long = 0L
    private var lastCapturedAtMs: Long = 0L
    private var lastCapturedFace: Face? = null
    private var lastCapturedLabTiles: List<CieLab>? = null
    private var lastCapturedColors: List<CubeColor?>? = null
    private val capturedHistory = linkedMapOf<Face, CapturedFaceSignature>()

    private var waitingForTransition: Boolean = false
    private var sawTransitionMotion: Boolean = false
    private var justUnlockedNewFace: Boolean = false
    private var consecutiveMissingQuadFrames: Int = 0
    private var lastTrackedQuadAngleRad: Double? = null

    // Order-independent persistent 6-face identity registry & per-face temporal hold trackers
    val registry: FaceIdentityRegistry = FaceIdentityRegistry()

    private data class PendingFaceHold(
        var anchorCenterLab: CieLab,
        var prevLabTiles: List<CieLab>,
        var stableSinceMs: Long,
        var lastSeenMs: Long,
        val stabilizer: TemporalColorStabilizer = TemporalColorStabilizer(maxFrames = 6),
        var lastInterFrameDeltaE: Double = 0.0
    )

    private val pendingHolds = mutableListOf<PendingFaceHold>()
    private var lastOrderFreeCapturedAtMs: Long = 0L
    private var lastOrderFreeCapturedColors: List<CubeColor?> = List(9) { null }
    private var lastOrderFreeCapturedLabs: List<CieLab> = List(9) { CieLab(0.0, 0.0, 0.0) }
    private var lastPrimaryEvalForManual: Pair<QuadGeometry, CandidateEval>? = null

    fun setTargetFace(
        face: Face,
        requireTransitionFromPrevious: Boolean = false,
        nowMs: Long = System.currentTimeMillis()
    ) {
        currentTargetFace = face
        stableSinceMs = 0L
        prevLabTiles = null
        justUnlockedNewFace = false

        // If explicitly rescanning a face that was already recorded, remove its old signature so it can be re-captured
        if (!requireTransitionFromPrevious) {
            capturedHistory.remove(face)
        }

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
            lastCapturedFace = null
            lastCapturedLabTiles = null
            lastCapturedColors = null
        }
    }

    fun removeCapturedFace(face: Face) {
        capturedHistory.remove(face)
        if (lastCapturedFace == face) {
            lastCapturedFace = null
            lastCapturedLabTiles = null
            lastCapturedColors = null
            lastCapturedAtMs = 0L
            waitingForTransition = false
        }
        stableSinceMs = 0L
        prevLabTiles = null
    }

    fun capturedFacesCount(): Int = capturedHistory.size

    fun resetAll() {
        prevLabTiles = null
        stableSinceMs = 0L
        lastCapturedAtMs = 0L
        lastCapturedFace = null
        lastCapturedLabTiles = null
        lastCapturedColors = null
        capturedHistory.clear()
        waitingForTransition = false
        sawTransitionMotion = false
        justUnlockedNewFace = false
        consecutiveMissingQuadFrames = 0
        lastTrackedQuadAngleRad = null
        registry.clear()
        pendingHolds.clear()
        lastOrderFreeCapturedAtMs = 0L
        lastPrimaryEvalForManual = null
    }

    fun beginSingleFaceRescan(slotId: Int) {
        registry.beginSingleFaceRescan(slotId)
        pendingHolds.clear()
        lastOrderFreeCapturedAtMs = 0L
    }

    fun cancelSingleFaceRescan() {
        registry.cancelSingleFaceRescan()
        pendingHolds.clear()
    }

    fun removeRegisteredFace(slotId: Int) {
        registry.removeFace(slotId)
        pendingHolds.clear()
        lastOrderFreeCapturedAtMs = 0L
    }

    fun removeLastRegisteredFace(): Int? {
        pendingHolds.clear()
        lastOrderFreeCapturedAtMs = 0L
        return registry.removeLastCaptured()
    }

    fun reconstructRegisteredCube(): CubeReconstructionResult? {
        val recs = registry.allRecords()
        if (recs.size != 6) return null
        return CubeStateReconstructor.reconstructFromRecords(recs, registry.allAdjacencies())
    }

    /**
     * Intelligent, Order-Independent, Multi-Face Scanning Pipeline.
     *
     * - Automatically discovers 1, 2, or 3 physically coherent cube faces in the frame.
     * - Identifies each face by its true center-sticker CIELAB identity (not scan order or position).
     * - Skips already-scanned faces (even rotated 90°/180°/270°) with subtle "Already scanned" feedback.
     * - Independently stabilizes and auto-captures each new unscanned face into `registry`.
     * - Records observed spatial adjacencies between simultaneously visible faces to strengthen
     *   3D cube orientation reconstruction.
     * - Stops automatic capture immediately once all 6 unique faces are registered.
     */
    fun processOrderIndependentCandidates(
        candidates: List<FaceCandidate>,
        nowMs: Long,
        tracker: FullFrameQuadTracker? = null,
        isUsingRoiTracking: Boolean = false
    ): ScanFrameFeedback {
        // Expire stale pending hold timers
        pendingHolds.removeAll { (nowMs - it.lastSeenMs) > 420L }

        if (registry.isComplete) {
            return ScanFrameFeedback(
                scannerState = ScannerState.ALL_CAPTURED,
                provisionalColors = lastOrderFreeCapturedColors,
                colorClassifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
                labTiles = lastOrderFreeCapturedLabs,
                glareRatios = FloatArray(9),
                sharpnessScore = 0.0,
                quadDetected = false,
                gridMetrics = null,
                gateReport = ScanGateReport(true, true, true, true, true, true, true, "All six faces captured"),
                holdProgress = 1f,
                hintMessage = MSG_ALL_CAPTURED,
                canManualCapture = false,
                readyObservation = null,
                registeredFacesSnapshot = registry.allRecords(),
                rescanningSlotId = registry.rescanTargetId
            )
        }

        if (candidates.isEmpty()) {
            tracker?.updateMissedFrame(nowMs)
            lastPrimaryEvalForManual = null
            return buildOrderFreeEmptyFeedback(nowMs, isUsingRoiTracking)
        }

        // 1. Evaluate all candidates (reusing cachedEval) and rank Grid-verified faces
        val validScored = ArrayList<Triple<FaceCandidate, CandidateEval, Double>>()
        var bestTiltedFallback: Pair<FaceCandidate, CandidateEval>? = null

        for (cand in candidates) {
            val eval = cand.cachedEval ?: evaluateCandidateStatic(cand.quad, cand.warpedPatch).also {
                cand.cachedEval = it
            }
            val continuity = tracker?.spatialContinuityScore(cand.quad.corners, nowMs) ?: 0.0
            if (eval.presenceOk && eval.perspectiveUsable && eval.grid.passed) {
                val score = (if (eval.gate3Ok) 45.0 else (9 - eval.unknownCount) * 3.5) +
                    (if (eval.gate4Ok) 24.0 else 0.0) +
                    eval.grid.validBoundaries * 3.0 +
                    (12.0 - eval.grid.meanCoreLabStd).coerceAtLeast(0.0) * 1.5 +
                    min(eval.sharpness, 220.0) * 0.05 +
                    cand.detectorPriorScore * 12.0 +
                    continuity * 18.0
                validScored.add(Triple(cand, eval, score))
            } else if (bestTiltedFallback == null && eval.presenceOk && !eval.perspectiveUsable &&
                eval.grid.passed && eval.unknownCount <= 3
            ) {
                bestTiltedFallback = cand to eval
            }
        }

        if (validScored.isEmpty()) {
            tracker?.updateMissedFrame(nowMs)
            lastPrimaryEvalForManual = null
            if (bestTiltedFallback != null) {
                val (cand, eval) = bestTiltedFallback
                val centerArgb = FaceIdentityRegistry.labToDisplayArgb(registry.normalizeLab(eval.labTiles[4]))
                val overlay = TrackedFaceOverlay(
                    cornersAnalysisPx = cand.quad.corners,
                    status = FaceOverlayStatus.LOW_CONFIDENCE,
                    centerColor = eval.provisionalColors[4],
                    centerDisplayArgb = centerArgb,
                    label = "Adjust angle"
                )
                return ScanFrameFeedback(
                    scannerState = ScannerState.ALIGNING,
                    provisionalColors = eval.provisionalColors,
                    colorClassifications = eval.classifications,
                    labTiles = eval.labTiles,
                    glareRatios = eval.glareRatios,
                    sharpnessScore = eval.sharpness,
                    quadDetected = true,
                    gridMetrics = eval.grid,
                    gateReport = ScanGateReport(true, false, true, eval.gate3Ok, eval.gate4Ok, false, true, eval.gate1Reason),
                    holdProgress = 0f,
                    hintMessage = eval.gate1Reason,
                    canManualCapture = false,
                    readyObservation = null,
                    trackedQuadAnalysisPx = cand.quad.corners,
                    trackingConfidence = 0.35f,
                    isUsingRoiTracking = isUsingRoiTracking,
                    trackedFaces = listOf(overlay),
                    registeredFacesSnapshot = registry.allRecords(),
                    rescanningSlotId = registry.rescanTargetId
                )
            }
            return buildOrderFreeEmptyFeedback(nowMs, isUsingRoiTracking)
        }

        validScored.sortByDescending { it.third }

        // 2. Select primary face + up to 2 geometrically coherent adjacent faces (multi-face support!)
        val visibleFaces = ArrayList<Pair<FaceCandidate, CandidateEval>>(3)
        val primary = validScored[0]
        visibleFaces.add(primary.first to primary.second)

        for (i in 1 until validScored.size) {
            if (visibleFaces.size >= 3) break
            val (cand, eval, _) = validScored[i]
            // Secondary multi-face candidates MUST independently pass quality & color gates to prevent error
            if (!eval.gate4Ok || eval.unknownCount > 0) continue
            val overlapsExisting = visibleFaces.any { (ex, _) ->
                ProjectiveTransform.quadBoundsOverlapRatio(ex.quad.corners, cand.quad.corners) > 0.20
            }
            if (overlapsExisting) continue

            val coherentWithCube = visibleFaces.any { (ex, exEval) ->
                areGeometricallyCoherentCubeFaces(
                    cornersA = ex.quad.corners,
                    centerLabA = registry.normalizeLab(exEval.labTiles[4]),
                    cornersB = cand.quad.corners,
                    centerLabB = registry.normalizeLab(eval.labTiles[4])
                )
            }
            if (coherentWithCube) {
                visibleFaces.add(cand to eval)
            }
        }

        // Update temporal tracker on primary face
        val pEval = primary.second
        val pQuality = ((pEval.grid.validBoundaries / 12.0f) * 0.5f +
            (if (pEval.gate3Ok) 0.35f else 0.1f) +
            (if (pEval.gate4Ok) 0.15f else 0.05f)).coerceIn(0.3f, 1.0f)
        val lock = tracker?.updateWithVerifiedQuad(primary.first.quad.corners, pQuality, nowMs)
        val isMovingFast = lock?.isMovingFast ?: false
        val primaryCorners = lock?.smoothedCorners ?: primary.first.quad.corners
        val trackConf = lock?.confidence ?: pQuality

        // 3. Process each visible face through FaceIdentityRegistry independently
        val overlays = ArrayList<TrackedFaceOverlay>(visibleFaces.size)
        val newlyCaptured = ArrayList<RegisteredFaceRecord>(3)
        val visibleRegisteredIds = ArrayList<Pair<Int, List<Pt2D>>>(3)

        var activeNewFaceEval: CandidateEval? = null
        var activeNewFaceCorners: List<Pt2D>? = null
        var activeNewFaceHold = 0f
        var activeNewFaceSteady = false
        var activeNewFaceQuad: QuadGeometry? = null
        var activeNewFaceConfReport: RecognitionConfidenceReport? = null

        var matchedAlreadyScannedSlot: Int? = null
        var lowConfMessage: String? = null
        var lowConfEval: CandidateEval? = null

        for ((idx, pair) in visibleFaces.withIndex()) {
            val (cand, eval) = pair
            val drawCorners = if (idx == 0) primaryCorners else cand.quad.corners
            val normCenter = registry.normalizeLab(eval.labTiles[4])
            val centerArgb = FaceIdentityRegistry.labToDisplayArgb(normCenter)

            // Check Gates 4 & 3 before consulting registry
            if (!eval.gate4Ok) {
                overlays.add(
                    TrackedFaceOverlay(
                        cornersAnalysisPx = drawCorners,
                        status = FaceOverlayStatus.LOW_CONFIDENCE,
                        centerColor = eval.provisionalColors[4],
                        centerDisplayArgb = centerArgb,
                        label = "Adjust lighting"
                    )
                )
                if (lowConfMessage == null) {
                    lowConfMessage = eval.qualityFailureReason
                    lowConfEval = eval
                }
                continue
            }

            // Allow nonstandard vivid colors while still rejecting dark/neutral backgrounds
            val standardOrVividOk = eval.gate3Ok || (eval.unknownCount <= 1 && eval.labTiles.count { t ->
                val nt = registry.normalizeLab(t)
                nt.chroma >= 24.0 || (nt.l >= 60.0 && nt.chroma <= 24.0)
            } == 9)
            if (!standardOrVividOk) {
                overlays.add(
                    TrackedFaceOverlay(
                        cornersAnalysisPx = drawCorners,
                        status = FaceOverlayStatus.LOW_CONFIDENCE,
                        centerColor = eval.provisionalColors[4],
                        centerDisplayArgb = centerArgb,
                        label = "Unclear colors"
                    )
                )
                if (lowConfMessage == null) {
                    lowConfMessage = MSG_LOW_CONFIDENCE
                    lowConfEval = eval
                }
                continue
            }

            val idMatch = registry.identifyCandidate(
                labTiles = eval.labTiles,
                provisionalColors = eval.provisionalColors,
                classifications = eval.classifications,
                glareRatios = eval.glareRatios
            )

            when (idMatch) {
                is FaceIdentityMatch.AlreadyScanned -> {
                    visibleRegisteredIds.add(idMatch.existing.id to drawCorners)
                    if (matchedAlreadyScannedSlot == null) matchedAlreadyScannedSlot = idMatch.existing.id
                    overlays.add(
                        TrackedFaceOverlay(
                            cornersAnalysisPx = drawCorners,
                            status = FaceOverlayStatus.ALREADY_SCANNED,
                            centerColor = idMatch.existing.displayColor ?: eval.provisionalColors[4],
                            centerDisplayArgb = idMatch.existing.displayArgb,
                            matchedSlotId = idMatch.existing.id,
                            holdProgress = 1f,
                            label = "Already scanned"
                        )
                    )
                }

                is FaceIdentityMatch.RegistryComplete -> {
                    overlays.add(
                        TrackedFaceOverlay(
                            cornersAnalysisPx = drawCorners,
                            status = FaceOverlayStatus.ALREADY_SCANNED,
                            centerColor = eval.provisionalColors[4],
                            centerDisplayArgb = centerArgb,
                            holdProgress = 1f,
                            label = "Complete"
                        )
                    )
                }

                is FaceIdentityMatch.AmbiguousCenter -> {
                    overlays.add(
                        TrackedFaceOverlay(
                            cornersAnalysisPx = drawCorners,
                            status = FaceOverlayStatus.LOW_CONFIDENCE,
                            centerColor = eval.provisionalColors[4],
                            centerDisplayArgb = centerArgb,
                            label = "Unclear center"
                        )
                    )
                    if (lowConfMessage == null) {
                        lowConfMessage = idMatch.reason
                        lowConfEval = eval
                    }
                }

                is FaceIdentityMatch.NewUniqueFace -> {
                    val topAngle = topEdgeAngleRad(drawCorners)
                    val holdUpdate = updatePendingHold(normCenter, eval.labTiles, topAngle, isMovingFast, nowMs)
                    val holdProg = holdUpdate.progress
                    val isSteady = holdUpdate.isSteady
                    val confReport = RecognitionConfidenceReport.compute(
                        quad = cand.quad,
                        grid = eval.grid,
                        classifications = eval.classifications,
                        centerGlareRatio = eval.glareRatios[4],
                        centerSeparationDeltaE = idMatch.minDeltaEToExisting,
                        topEdgeAngleJitterRad = holdUpdate.angularJitterRad,
                        interFrameMaxDeltaE = holdUpdate.interFrameDeltaE,
                        holdProgress = holdProg
                    )
                    val passesCalibratedConfidence = confReport.meetsAutoCapture(confidenceThresholds)

                    if (holdProg >= 1f && passesCalibratedConfidence) {
                        val stabilizedLabs = holdUpdate.stabilizedLabTiles
                        val rec = registry.registerFace(
                            slotId = idMatch.targetSlotId,
                            labTiles = stabilizedLabs,
                            provisionalColors = eval.provisionalColors,
                            glareRatios = eval.glareRatios,
                            sharpnessScore = eval.sharpness,
                            nowMs = nowMs,
                            topEdgeAngleRad = topAngle
                        )
                        newlyCaptured.add(rec)
                        visibleRegisteredIds.add(rec.id to drawCorners)
                        lastOrderFreeCapturedAtMs = nowMs
                        lastOrderFreeCapturedColors = eval.provisionalColors
                        lastOrderFreeCapturedLabs = stabilizedLabs
                        pendingHolds.removeAll { CieLab.deltaE2000(it.anchorCenterLab, normCenter) < 12.0 }
                        overlays.add(
                            TrackedFaceOverlay(
                                cornersAnalysisPx = drawCorners,
                                status = FaceOverlayStatus.CAPTURED,
                                centerColor = rec.displayColor,
                                centerDisplayArgb = rec.displayArgb,
                                matchedSlotId = rec.id,
                                holdProgress = 1f,
                                label = "Captured"
                            )
                        )
                    } else {
                        if (activeNewFaceEval == null || holdProg > activeNewFaceHold) {
                            activeNewFaceEval = eval
                            activeNewFaceCorners = drawCorners
                            activeNewFaceHold = holdProg
                            activeNewFaceSteady = isSteady
                            activeNewFaceQuad = cand.quad
                            activeNewFaceConfReport = confReport
                        }
                        val st = when {
                            holdProg >= 0.45f -> FaceOverlayStatus.READY
                            isSteady -> FaceOverlayStatus.ANALYZING
                            else -> FaceOverlayStatus.DETECTED
                        }
                        overlays.add(
                            TrackedFaceOverlay(
                                cornersAnalysisPx = drawCorners,
                                status = st,
                                centerColor = eval.provisionalColors[4],
                                centerDisplayArgb = centerArgb,
                                holdProgress = holdProg,
                                label = if (st == FaceOverlayStatus.READY) "Capturing" else "New face"
                            )
                        )
                    }
                }
            }
        }

        // 4. Record observed spatial adjacency whenever >= 2 registered faces are visible simultaneously
        if (visibleRegisteredIds.size >= 2) {
            for (i in 0 until visibleRegisteredIds.size) {
                for (j in i + 1 until visibleRegisteredIds.size) {
                    val (idA, ptsA) = visibleRegisteredIds[i]
                    val (idB, ptsB) = visibleRegisteredIds[j]
                    val dir = computeRelativeDirection(ptsA, ptsB)
                    registry.recordAdjacency(idA, idB, dir, confidence = 1.0f)
                }
            }
        }

        // Save primary valid unscanned candidate for manual Capture Now fallback
        lastPrimaryEvalForManual = if (activeNewFaceQuad != null && activeNewFaceEval != null) {
            activeNewFaceQuad to activeNewFaceEval
        } else {
            null
        }

        val allRecords = registry.allRecords()

        // 5. Determine overall scanner UX state & contextual message
        if (registry.isComplete) {
            return ScanFrameFeedback(
                scannerState = ScannerState.ALL_CAPTURED,
                provisionalColors = lastOrderFreeCapturedColors,
                colorClassifications = primary.second.classifications,
                labTiles = lastOrderFreeCapturedLabs,
                glareRatios = primary.second.glareRatios,
                sharpnessScore = primary.second.sharpness,
                quadDetected = true,
                gridMetrics = primary.second.grid,
                gateReport = ScanGateReport(true, true, true, true, true, true, true, "All six faces captured"),
                holdProgress = 1f,
                hintMessage = MSG_ALL_CAPTURED,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = primaryCorners,
                trackingConfidence = trackConf,
                isUsingRoiTracking = isUsingRoiTracking,
                trackedFaces = overlays,
                newlyCapturedFaces = newlyCaptured,
                registeredFacesSnapshot = allRecords,
                rescanningSlotId = registry.rescanTargetId,
                confidenceReport = activeNewFaceConfReport
            )
        }

        if (newlyCaptured.isNotEmpty()) {
            val latest = newlyCaptured.last()
            return ScanFrameFeedback(
                scannerState = ScannerState.CAPTURED,
                provisionalColors = latest.provisionalColors,
                colorClassifications = primary.second.classifications,
                labTiles = latest.labTiles,
                glareRatios = latest.glareRatios,
                sharpnessScore = latest.sharpnessScore,
                quadDetected = true,
                gridMetrics = primary.second.grid,
                gateReport = ScanGateReport(true, true, true, true, true, true, true, "New face captured"),
                holdProgress = 1f,
                hintMessage = MSG_NEW_FACE_CAPTURED,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = primaryCorners,
                trackingConfidence = trackConf,
                isUsingRoiTracking = isUsingRoiTracking,
                trackedFaces = overlays,
                newlyCapturedFaces = newlyCaptured,
                registeredFacesSnapshot = allRecords,
                matchedExistingSlotId = latest.id,
                rescanningSlotId = registry.rescanTargetId
            )
        }

        if (activeNewFaceEval != null && activeNewFaceCorners != null) {
            val st = when {
                activeNewFaceHold >= 0.45f -> ScannerState.READY_TO_CAPTURE
                activeNewFaceSteady -> ScannerState.ANALYZING_COLORS
                else -> ScannerState.CUBE_DETECTED
            }
            val msg = when (st) {
                ScannerState.READY_TO_CAPTURE, ScannerState.ANALYZING_COLORS -> MSG_RECOGNIZING_FACE
                else -> MSG_DETECTED
            }
            return ScanFrameFeedback(
                scannerState = st,
                provisionalColors = activeNewFaceEval.provisionalColors,
                colorClassifications = activeNewFaceEval.classifications,
                labTiles = activeNewFaceEval.labTiles,
                glareRatios = activeNewFaceEval.glareRatios,
                sharpnessScore = activeNewFaceEval.sharpness,
                quadDetected = true,
                gridMetrics = activeNewFaceEval.grid,
                gateReport = ScanGateReport(true, true, true, true, true, false, true, "All gates passed"),
                holdProgress = activeNewFaceHold,
                hintMessage = msg,
                canManualCapture = true,
                readyObservation = null,
                trackedQuadAnalysisPx = activeNewFaceCorners,
                trackingConfidence = trackConf,
                isUsingRoiTracking = isUsingRoiTracking,
                trackedFaces = overlays,
                registeredFacesSnapshot = allRecords,
                rescanningSlotId = registry.rescanTargetId,
                confidenceReport = activeNewFaceConfReport
            )
        }

        if (matchedAlreadyScannedSlot != null) {
            val withinBanner = lastOrderFreeCapturedAtMs > 0L && (nowMs - lastOrderFreeCapturedAtMs) < capturedBannerMs
            val st = if (withinBanner) ScannerState.CAPTURED else ScannerState.ALREADY_SCANNED
            val msg = if (withinBanner) MSG_ROTATE_FOR_ANOTHER else MSG_ALREADY_SCANNED
            return ScanFrameFeedback(
                scannerState = st,
                provisionalColors = primary.second.provisionalColors,
                colorClassifications = primary.second.classifications,
                labTiles = primary.second.labTiles,
                glareRatios = primary.second.glareRatios,
                sharpnessScore = primary.second.sharpness,
                quadDetected = true,
                gridMetrics = primary.second.grid,
                gateReport = ScanGateReport(true, true, true, true, true, false, false, "Face already scanned"),
                holdProgress = if (withinBanner) 1f else 0f,
                hintMessage = msg,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = primaryCorners,
                trackingConfidence = trackConf,
                isUsingRoiTracking = isUsingRoiTracking,
                trackedFaces = overlays,
                registeredFacesSnapshot = allRecords,
                matchedExistingSlotId = matchedAlreadyScannedSlot,
                rescanningSlotId = registry.rescanTargetId
            )
        }

        // Otherwise only low-confidence / ambiguous center faces were visible
        val lcEval = lowConfEval ?: primary.second
        val lcReason = lowConfMessage ?: MSG_LOW_CONFIDENCE
        return ScanFrameFeedback(
            scannerState = ScannerState.LOW_CONFIDENCE,
            provisionalColors = lcEval.provisionalColors,
            colorClassifications = lcEval.classifications,
            labTiles = lcEval.labTiles,
            glareRatios = lcEval.glareRatios,
            sharpnessScore = lcEval.sharpness,
            quadDetected = true,
            gridMetrics = lcEval.grid,
            gateReport = ScanGateReport(true, true, true, lcEval.gate3Ok, lcEval.gate4Ok, false, true, lcReason),
            holdProgress = 0f,
            hintMessage = lcReason,
            canManualCapture = false,
            readyObservation = null,
            trackedQuadAnalysisPx = primaryCorners,
            trackingConfidence = trackConf * 0.65f,
            isUsingRoiTracking = isUsingRoiTracking,
            trackedFaces = overlays,
            registeredFacesSnapshot = allRecords,
            rescanningSlotId = registry.rescanTargetId
        )
    }

    /**
     * Validated manual capture for order-independent mode: enforces full Gates 1-4 AND duplicate check.
     */
    fun validateOrderIndependentManualCapture(nowMs: Long): ManualCaptureDecision {
        if (registry.isComplete) {
            return ManualCaptureDecision.Rejected(MSG_ALL_CAPTURED)
        }
        val pair = lastPrimaryEvalForManual
            ?: return ManualCaptureDecision.Rejected("Show an unscanned face of your cube clearly first.")
        val (quad, eval) = pair
        if (!eval.presenceOk || !eval.perspectiveUsable || !eval.grid.passed) {
            return ManualCaptureDecision.Rejected("No valid Rubik's Cube face detected in frame.")
        }
        if (!eval.gate4Ok) return ManualCaptureDecision.Rejected(eval.qualityFailureReason)

        val idMatch = registry.identifyCandidate(
            labTiles = eval.labTiles,
            provisionalColors = eval.provisionalColors,
            classifications = eval.classifications,
            glareRatios = eval.glareRatios
        )
        return when (idMatch) {
            is FaceIdentityMatch.AlreadyScanned -> ManualCaptureDecision.Rejected(MSG_ALREADY_SCANNED)
            is FaceIdentityMatch.AmbiguousCenter -> ManualCaptureDecision.Rejected(idMatch.reason)
            is FaceIdentityMatch.RegistryComplete -> ManualCaptureDecision.Rejected(MSG_ALL_CAPTURED)
            is FaceIdentityMatch.NewUniqueFace -> {
                val rec = registry.registerFace(
                    slotId = idMatch.targetSlotId,
                    labTiles = eval.labTiles,
                    provisionalColors = eval.provisionalColors,
                    glareRatios = eval.glareRatios,
                    sharpnessScore = eval.sharpness,
                    nowMs = nowMs,
                    topEdgeAngleRad = topEdgeAngleRad(quad.corners)
                )
                lastOrderFreeCapturedAtMs = nowMs
                lastOrderFreeCapturedColors = eval.provisionalColors
                lastOrderFreeCapturedLabs = eval.labTiles
                lastPrimaryEvalForManual = null
                pendingHolds.clear()
                ManualCaptureDecision.AcceptedRecord(rec)
            }
        }
    }

    private fun buildOrderFreeEmptyFeedback(nowMs: Long, isUsingRoiTracking: Boolean): ScanFrameFeedback {
        val allRecs = registry.allRecords()
        val msg = if (allRecs.isNotEmpty() && lastOrderFreeCapturedAtMs > 0L && (nowMs - lastOrderFreeCapturedAtMs) < 1800L) {
            MSG_ROTATE_FOR_ANOTHER
        } else {
            MSG_SEARCHING_SHORT
        }
        return ScanFrameFeedback(
            scannerState = ScannerState.SEARCHING_FOR_CUBE,
            provisionalColors = List(9) { null },
            colorClassifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
            labTiles = List(9) { CieLab(0.0, 0.0, 0.0) },
            glareRatios = FloatArray(9),
            sharpnessScore = 0.0,
            quadDetected = false,
            gridMetrics = null,
            gateReport = ScanGateReport(false, false, false, false, false, false, true, "No cube face geometry detected"),
            holdProgress = 0f,
            hintMessage = msg,
            canManualCapture = false,
            readyObservation = null,
            trackedQuadAnalysisPx = null,
            trackingConfidence = 0f,
            isUsingRoiTracking = isUsingRoiTracking,
            trackedFaces = emptyList(),
            registeredFacesSnapshot = allRecs,
            rescanningSlotId = registry.rescanTargetId
        )
    }

    private data class HoldUpdateResult(
        val progress: Float,
        val isSteady: Boolean,
        val interFrameDeltaE: Double,
        val angularJitterRad: Double,
        val stabilizedLabTiles: List<CieLab>
    )

    private fun updatePendingHold(
        normCenter: CieLab,
        rawTiles: List<CieLab>,
        topEdgeAngleRad: Double,
        isMovingFast: Boolean,
        nowMs: Long
    ): HoldUpdateResult {
        val existing = pendingHolds.firstOrNull { CieLab.deltaE2000(it.anchorCenterLab, normCenter) < 12.0 }
        if (existing == null) {
            val hold = PendingFaceHold(
                anchorCenterLab = normCenter,
                prevLabTiles = rawTiles,
                stableSinceMs = 0L,
                lastSeenMs = nowMs
            )
            hold.stabilizer.addFrame(rawTiles, topEdgeAngleRad)
            pendingHolds.add(hold)
            return HoldUpdateResult(0f, false, 0.0, 0.0, rawTiles)
        }

        // Find the best rotation alignment (0°/90°/180°/270°) so temporal median aligns tiles cleanly
        var bestWorstDrift = Double.POSITIVE_INFINITY
        var bestRot = ROT90_INDEX_MAPS[0]
        for (rot in ROT90_INDEX_MAPS) {
            var worst = 0.0
            for (i in 0 until 9) {
                val d = CieLab.deltaE2000(existing.prevLabTiles[rot[i]], rawTiles[i])
                if (d > worst) worst = d
            }
            if (worst < bestWorstDrift) {
                bestWorstDrift = worst
                bestRot = rot
            }
        }

        val alignedTiles = List(9) { i -> rawTiles[bestRot[i]] }
        existing.prevLabTiles = rawTiles
        existing.lastSeenMs = nowMs
        existing.lastInterFrameDeltaE = bestWorstDrift
        existing.anchorCenterLab = CieLab(
            l = existing.anchorCenterLab.l * 0.7 + normCenter.l * 0.3,
            a = existing.anchorCenterLab.a * 0.7 + normCenter.a * 0.3,
            b = existing.anchorCenterLab.b * 0.7 + normCenter.b * 0.3
        )

        val steady = !isMovingFast && bestWorstDrift < MAX_INTERFRAME_DELTA_E
        if (steady) {
            if (existing.stableSinceMs == 0L) {
                existing.stableSinceMs = nowMs
                existing.stabilizer.clear()
            }
            existing.stabilizer.addFrame(alignedTiles, topEdgeAngleRad)
        } else {
            existing.stableSinceMs = 0L
            existing.stabilizer.clear()
            existing.stabilizer.addFrame(rawTiles, topEdgeAngleRad)
        }
        val elapsed = if (existing.stableSinceMs > 0L) (nowMs - existing.stableSinceMs) else 0L
        val prog = (elapsed.toFloat() / autoHoldMs.toFloat()).coerceIn(0f, 1f)
        return HoldUpdateResult(
            progress = prog,
            isSteady = steady,
            interFrameDeltaE = bestWorstDrift,
            angularJitterRad = existing.stabilizer.maxAngularJitterRad(),
            stabilizedLabTiles = existing.stabilizer.stabilizedLabTiles(rawTiles)
        )
    }

    private fun areGeometricallyCoherentCubeFaces(
        cornersA: List<Pt2D>,
        centerLabA: CieLab,
        cornersB: List<Pt2D>,
        centerLabB: CieLab
    ): Boolean {
        // Distinct center colors (a single physical cube cannot show two faces of identical center color!)
        if (CieLab.deltaE2000(centerLabA, centerLabB) < 13.0) return false

        val sideA = ProjectiveTransform.averageSideLength(cornersA).coerceAtLeast(1.0)
        val sideB = ProjectiveTransform.averageSideLength(cornersB).coerceAtLeast(1.0)
        val scaleRatio = min(sideA, sideB) / max(sideA, sideB)
        if (scaleRatio < 0.56) return false

        // Adjacent faces on the same 3D cube share an edge/corner -> minimum corner-to-corner distance is small!
        var minCornerDist = Double.POSITIVE_INFINITY
        for (a in cornersA) {
            for (b in cornersB) {
                val d = hypot(a.x - b.x, a.y - b.y)
                if (d < minCornerDist) minCornerDist = d
            }
        }
        return minCornerDist <= max(sideA, sideB) * 0.55
    }

    private fun computeRelativeDirection(ptsA: List<Pt2D>, ptsB: List<Pt2D>): RelativeFaceDirection {
        val ax = ptsA.sumOf { it.x } * 0.25
        val ay = ptsA.sumOf { it.y } * 0.25
        val bx = ptsB.sumOf { it.x } * 0.25
        val by = ptsB.sumOf { it.y } * 0.25
        val dx = bx - ax
        val dy = by - ay
        return if (abs(dx) >= abs(dy)) {
            if (dx >= 0.0) RelativeFaceDirection.RIGHT_OF else RelativeFaceDirection.LEFT_OF
        } else {
            if (dy >= 0.0) RelativeFaceDirection.BELOW else RelativeFaceDirection.ABOVE
        }
    }

    /**
     * Evaluates multiple full-frame candidate quads and routes the highest-confidence verified
     * Rubik's Cube face (if any) through the stateful pipeline.
     *
     * Background rectangles (desks, monitors, books, keyboards) that fail Gate 2 are discarded
     * so they never shadow a real cube or trigger false detections.
     */
    fun processCandidates(
        candidates: List<FaceCandidate>,
        nowMs: Long,
        tracker: FullFrameQuadTracker? = null,
        isUsingRoiTracking: Boolean = false
    ): ScanFrameFeedback {
        if (candidates.isEmpty()) {
            tracker?.updateMissedFrame(nowMs)
            return processFrame(
                quad = null,
                warpedPatch = null,
                nowMs = nowMs,
                isMovingFast = false,
                trackingConfidence = 0f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        var bestValidCandidate: FaceCandidate? = null
        var bestValidEval: CandidateEval? = null
        var bestValidScore = Double.NEGATIVE_INFINITY

        var bestGeometryFallback: FaceCandidate? = null
        var bestFallbackScore = Double.NEGATIVE_INFINITY

        for (cand in candidates) {
            val eval = cand.cachedEval ?: evaluateCandidateStatic(cand.quad, cand.warpedPatch).also {
                cand.cachedEval = it
            }
            val continuity = tracker?.spatialContinuityScore(cand.quad.corners, nowMs) ?: 0.0

            if (eval.presenceOk && eval.perspectiveUsable && eval.grid.passed) {
                val colorBonus = if (eval.gate3Ok) 45.0 else (9 - eval.unknownCount) * 3.5
                val qualityBonus = if (eval.gate4Ok) 24.0 else 0.0
                val boundaryScore = eval.grid.validBoundaries * 3.0
                val uniformityScore = (12.0 - eval.grid.meanCoreLabStd).coerceAtLeast(0.0) * 1.5
                val sharpnessBonus = min(eval.sharpness, 220.0) * 0.05
                val score = colorBonus + qualityBonus + boundaryScore + uniformityScore +
                    sharpnessBonus + cand.detectorPriorScore * 12.0 + continuity * 18.0
                if (score > bestValidScore) {
                    bestValidScore = score
                    bestValidCandidate = cand
                    bestValidEval = eval
                }
            } else if (eval.presenceOk && !eval.perspectiveUsable && eval.grid.passed && eval.unknownCount <= 3) {
                // Real cube face detected at an extreme tilt or too far away -> show actionable hint without capturing
                val score = eval.grid.validBoundaries * 2.0 + continuity * 10.0 + cand.detectorPriorScore * 5.0
                if (score > bestFallbackScore) {
                    bestFallbackScore = score
                    bestGeometryFallback = cand
                }
            }
        }

        if (bestValidCandidate != null && bestValidEval != null) {
            val qualityMetric = (
                (bestValidEval.grid.validBoundaries / 12.0f) * 0.5f +
                    (if (bestValidEval.gate3Ok) 0.35f else 0.1f) +
                    (if (bestValidEval.gate4Ok) 0.15f else 0.05f)
                ).coerceIn(0.3f, 1.0f)

            val lock = tracker?.updateWithVerifiedQuad(
                rawCorners = bestValidCandidate.quad.corners,
                verificationQuality = qualityMetric,
                nowMs = nowMs
            )
            val trackedQuad = if (lock != null) {
                bestValidCandidate.quad.copy(corners = lock.smoothedCorners)
            } else {
                bestValidCandidate.quad
            }

            return processFrame(
                quad = trackedQuad,
                warpedPatch = bestValidCandidate.warpedPatch,
                nowMs = nowMs,
                isMovingFast = lock?.isMovingFast ?: false,
                trackingConfidence = lock?.confidence ?: qualityMetric,
                isUsingRoiTracking = isUsingRoiTracking,
                precomputedEval = bestValidEval
            )
        }

        if (bestGeometryFallback != null) {
            tracker?.updateMissedFrame(nowMs)
            return processFrame(
                quad = bestGeometryFallback.quad,
                warpedPatch = bestGeometryFallback.warpedPatch,
                nowMs = nowMs,
                isMovingFast = false,
                trackingConfidence = 0.25f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        tracker?.updateMissedFrame(nowMs)
        return processFrame(
            quad = null,
            warpedPatch = null,
            nowMs = nowMs,
            isMovingFast = false,
            trackingConfidence = 0f,
            isUsingRoiTracking = isUsingRoiTracking
        )
    }

    fun processFrame(
        quad: QuadGeometry?,
        warpedPatch: PatchRgb?,
        nowMs: Long,
        isMovingFast: Boolean = false,
        trackingConfidence: Float = if (quad != null) 0.85f else 0f,
        isUsingRoiTracking: Boolean = false,
        precomputedEval: CandidateEval? = null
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
                hintMessage = capturedBannerMessage(capturedHistory.size),
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = quad?.corners,
                trackingConfidence = trackingConfidence,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        // ---- GATE 1: Full-Frame Geometric Cube Presence ----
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
                "Rotate your cube to show another face."
            } else {
                MSG_SEARCHING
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
                readyObservation = null,
                trackedQuadAnalysisPx = null,
                trackingConfidence = 0f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        consecutiveMissingQuadFrames = 0
        val eval = precomputedEval ?: evaluateCandidateStatic(quad, warpedPatch)

        if (!eval.presenceOk) {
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
                    primaryReason = eval.gate1Reason
                ),
                holdProgress = 0f,
                hintMessage = eval.gate1Reason,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = null,
                trackingConfidence = 0f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        val grid = eval.grid
        val labTiles = eval.labTiles
        val glareRatios = eval.glareRatios
        val classifications = eval.classifications
        val provisionalColors = eval.provisionalColors
        val sharpness = eval.sharpness
        val gate3Ok = eval.gate3Ok
        val gate4Ok = eval.gate4Ok

        // If Gate 1 found a cube quad but perspective tilt is extreme or cube is too tiny to read -> ALIGNING
        if (!eval.perspectiveUsable) {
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
                quadDetected = grid.passed,
                gridMetrics = grid,
                gateReport = ScanGateReport(
                    gate1Presence = true,
                    gate1Aligned = false,
                    gate2Grid = grid.passed,
                    gate3Colors = gate3Ok,
                    gate4Quality = gate4Ok,
                    gate5Stable = false,
                    gate5TransitionReady = !waitingForTransition || sawTransitionMotion,
                    primaryReason = eval.gate1Reason
                ),
                holdProgress = 0f,
                hintMessage = eval.gate1Reason,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = if (grid.passed) quad.corners else null,
                trackingConfidence = if (grid.passed) trackingConfidence * 0.5f else 0f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        // If Gate 2 failed (not a genuine 3x3 sticker grid — e.g., monitor text, desk, keyboard, blank box)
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
                    "Rotate your cube to show another face."
                } else {
                    MSG_SEARCHING
                },
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = null,
                trackingConfidence = 0f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        val currentAngleRad = topEdgeAngleRad(quad.corners)
        val angleShifted = lastTrackedQuadAngleRad?.let { prevAng ->
            var d = abs(currentAngleRad - prevAng)
            if (d > PI) d = 2.0 * PI - d
            d > 0.35 // >20° orientation change during turn
        } ?: false
        lastTrackedQuadAngleRad = currentAngleRad

        // ---- GATE 5A: Mandatory Face-Transition & Multi-Face Duplicate Check ----
        if (waitingForTransition) {
            val prevCapLabs = lastCapturedLabTiles
            val prevCapCols = lastCapturedColors
            val distinctFromLast = isDistinctFromCapturedSignature(
                newLabs = labTiles,
                newColors = provisionalColors,
                prevLabs = prevCapLabs,
                prevColors = prevCapCols
            )
            if (distinctFromLast || angleShifted) {
                sawTransitionMotion = true
            }
            if (!sawTransitionMotion || !distinctFromLast) {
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
                    hintMessage = "Rotate your cube to show another face.",
                    canManualCapture = false,
                    readyObservation = null,
                    trackedQuadAnalysisPx = quad.corners,
                    trackingConfidence = trackingConfidence,
                    isUsingRoiTracking = isUsingRoiTracking
                )
            }
            // Genuine new face detected — unlock transition gate!
            waitingForTransition = false
            justUnlockedNewFace = true
        }

        // Prevent accidentally re-capturing ANY earlier face already in the 6-face history
        val matchingPriorFace = findAlreadyCapturedMatch(labTiles, provisionalColors)
        if (matchingPriorFace != null) {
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
                    primaryReason = "Face ${matchingPriorFace.displayName} already captured — rotate cube"
                ),
                holdProgress = 0f,
                hintMessage = "Already captured. Rotate your cube to show another face.",
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = quad.corners,
                trackingConfidence = trackingConfidence,
                isUsingRoiTracking = isUsingRoiTracking
            )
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
                    primaryReason = eval.qualityFailureReason
                ),
                holdProgress = 0f,
                hintMessage = eval.qualityFailureReason,
                canManualCapture = false,
                readyObservation = null,
                trackedQuadAnalysisPx = quad.corners,
                trackingConfidence = trackingConfidence * 0.7f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        if (!gate3Ok) {
            stableSinceMs = 0L
            prevLabTiles = labTiles
            val tooManyUnknown = eval.unknownCount >= 5
            val reason = if (tooManyUnknown) MSG_SEARCHING else MSG_LOW_CONFIDENCE
            return ScanFrameFeedback(
                scannerState = if (tooManyUnknown) ScannerState.SEARCHING_FOR_CUBE else ScannerState.LOW_CONFIDENCE,
                provisionalColors = provisionalColors,
                colorClassifications = classifications,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness,
                quadDetected = !tooManyUnknown,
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
                readyObservation = null,
                trackedQuadAnalysisPx = if (tooManyUnknown) null else quad.corners,
                trackingConfidence = if (tooManyUnknown) 0f else trackingConfidence * 0.6f,
                isUsingRoiTracking = isUsingRoiTracking
            )
        }

        // ---- GATE 5B: Motion-Compensated Temporal Stability Timer (Gates 1-4 ALL passed!) ----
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

        // When the cube is actively moving across the frame, keep tracking smoothly without
        // firing auto-capture until the user holds the cube steady.
        val isSteadyFrame = !isMovingFast && maxDrift < MAX_INTERFRAME_DELTA_E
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
            recordCapturedSignature(obs, provisionalColors, nowMs, currentAngleRad)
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
            ScannerState.CAPTURED -> capturedBannerMessage(capturedHistory.size)
            ScannerState.READY_TO_CAPTURE -> MSG_READY
            ScannerState.ANALYZING_COLORS -> if (justUnlockedNewFace) MSG_NEXT_FACE else MSG_ANALYZING
            else -> if (justUnlockedNewFace) MSG_NEXT_FACE else MSG_DETECTED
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
            readyObservation = readyObs,
            trackedQuadAnalysisPx = quad.corners,
            trackingConfidence = trackingConfidence,
            isUsingRoiTracking = isUsingRoiTracking
        )
    }

    /**
     * Manual capture STILL enforces Gates 1-4 so users cannot accidentally capture a blank wall,
     * dark monitor, keyboard, or glare-corrupted face.
     */
    fun validateManualCapture(feedback: ScanFrameFeedback?, nowMs: Long): ManualCaptureDecision {
        if (feedback == null) {
            return ManualCaptureDecision.Rejected(MSG_SEARCHING)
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
            return ManualCaptureDecision.Rejected(MSG_LOW_CONFIDENCE)
        }
        val obs = FaceLabObservation(
            face = currentTargetFace,
            labTiles = feedback.labTiles,
            glareRatios = feedback.glareRatios,
            sharpnessScore = feedback.sharpnessScore
        )
        val angle = feedback.trackedQuadAnalysisPx?.let { topEdgeAngleRad(it) } ?: 0.0
        recordCapturedSignature(obs, feedback.provisionalColors, nowMs, angle)
        return ManualCaptureDecision.Accepted(obs)
    }

    private fun recordCapturedSignature(
        obs: FaceLabObservation,
        provisionalColors: List<CubeColor?>,
        nowMs: Long,
        angleRad: Double
    ) {
        val sig = CapturedFaceSignature(
            face = obs.face,
            labTiles = obs.labTiles,
            colors = provisionalColors,
            capturedAtMs = nowMs,
            topEdgeAngleRad = angleRad
        )
        capturedHistory[obs.face] = sig
        lastCapturedAtMs = nowMs
        lastCapturedFace = obs.face
        lastCapturedLabTiles = obs.labTiles
        lastCapturedColors = provisionalColors
        waitingForTransition = true
        sawTransitionMotion = false
        justUnlockedNewFace = false
        consecutiveMissingQuadFrames = 0
        stableSinceMs = 0L
    }

    private fun findAlreadyCapturedMatch(
        newLabs: List<CieLab>,
        newColors: List<CubeColor?>
    ): Face? {
        for ((face, sig) in capturedHistory) {
            if (face == currentTargetFace) continue
            if (!isDistinctFromCapturedSignature(newLabs, newColors, sig.labTiles, sig.colors)) {
                return face
            }
        }
        return null
    }

    data class CandidateEval(
        val presenceOk: Boolean,
        val perspectiveUsable: Boolean,
        val gate1Reason: String,
        val labTiles: List<CieLab>,
        val glareRatios: FloatArray,
        val grid: GridStructureMetrics,
        val classifications: List<StickerColorClassification>,
        val provisionalColors: List<CubeColor?>,
        val unknownCount: Int,
        val gate3Ok: Boolean,
        val sharpness: Double,
        val qualityFailureReason: String,
        val gate4Ok: Boolean
    )

    internal fun evaluateCandidateStatic(quad: QuadGeometry, warpedPatch: PatchRgb): CandidateEval {
        val (presenceOk, perspectiveUsable, gate1Reason) = evaluateQuadPresence(quad)
        if (!presenceOk) {
            return CandidateEval(
                presenceOk = false,
                perspectiveUsable = false,
                gate1Reason = gate1Reason,
                labTiles = List(9) { CieLab(0.0, 0.0, 0.0) },
                glareRatios = FloatArray(9),
                grid = GridStructureMetrics(0, 12, 99.0, 99.0, 0, 0, false, gate1Reason),
                classifications = List(9) { StickerColorClassification(null, 99.0, 0.0, false) },
                provisionalColors = List(9) { null },
                unknownCount = 9,
                gate3Ok = false,
                sharpness = 0.0,
                qualityFailureReason = gate1Reason,
                gate4Ok = false
            )
        }

        val sample = extractCellsAndGrid(warpedPatch)
        val grid = sample.gridMetrics
        val labTiles = sample.labTiles
        val rawGlareRatios = sample.glareRatios
        val tileCoreStds = sample.tileCoreStds
        val tileRingMaxChroma = sample.tileRingMaxChroma

        val classifications = GlobalColorResolver.classifyFaceWithConfidence(labTiles, colorProfile, colorConfig)
        val provisionalColors = classifications.map { it.color }
        val unknownCount = classifications.count { it.isUnknown }
        val lowConfCount = classifications.count { !it.isConfident }
        val gate3Ok = unknownCount == 0 && lowConfCount <= 2

        val sharpness = computeLaplacianVariance(warpedPatch)
        // Scale-aware Laplacian variance threshold: upscaling a smaller physical face (e.g. 115px -> 300px)
        // reduces discrete 1px Laplacian variance proportionally to (side / 300)^2.
        val avgSidePx = ProjectiveTransform.averageSideLength(quad.corners)
        val scaleFactor = (avgSidePx / PATCH_SIZE.toDouble()).coerceIn(0.35, 1.0)
        val effectiveMinSharpness = (MIN_LAPLACIAN_SHARPNESS * scaleFactor * scaleFactor).coerceIn(7.5, MIN_LAPLACIAN_SHARPNESS)

        val sortedRawL = labTiles.map { it.l }.sorted()
        val meanL = sortedRawL.average()
        val rawP90L = sortedRawL[7]
        val maxChroma = labTiles.maxOfOrNull { it.chroma } ?: 0.0
        // Reject truly dark/pitch-black adverse scenes and black monitors/desks BEFORE compensation!
        val hasDarkAchromaticTile = labTiles.any { it.l < MIN_TILE_L && it.chroma < 18.0 }
        val tooDarkAdverse = meanL < 20.0 || rawP90L < 28.0 || (meanL < 26.0 && maxChroma < 24.0)
        // Reject near-black/monochrome non-cube grids (laptop keyboards / dark tiled backgrounds)
        val chromaticCount = labTiles.count { it.chroma >= 20.0 }
        val brightWhiteCount = labTiles.count { it.l >= 68.0 && it.chroma <= 22.0 }
        val neutralMonochromeNonCube = chromaticCount <= 1 && brightWhiteCount < 7 && meanL < 62.0

        // Clean uniform White stickers in bright daylight often clip to RGB 254..255 with tiny coreStd (< 4.5).
        // Distinguish real specular glare (hotspot on a chromatic sticker, high coreStd, or global washout)
        // from clean uniform White stickers so daylight White-bearing faces are not falsely rejected.
        val rawBlownCount = rawGlareRatios.count { it > MAX_TILE_GLARE_RATIO }
        val isGlobalWashout = (meanL > MAX_EXPOSURE_L && chromaticCount <= 2) ||
            (rawBlownCount >= 5 && chromaticCount <= 3 && meanL > 86.0)
        val glareRatios = FloatArray(9) { i ->
            // Verify BOTH inner core uniformity AND outer sticker ring achromaticity (< 20):
            // a specular lamp highlight on a colored sticker leaves its outer sticker rim chromatic (>= 22),
            // whereas a genuinely white sticker in bright daylight is achromatic all the way to its rim.
            val isCleanUniformWhite = !isGlobalWashout &&
                classifications[i].color == CubeColor.WHITE &&
                tileCoreStds[i] <= 4.5 &&
                tileRingMaxChroma[i] <= 20.0 &&
                (chromaticCount >= 2 || (meanL <= 95.5 && grid.validBoundaries >= 8 && tileCoreStds[i] <= 3.5))
            if (isCleanUniformWhite) 0f else rawGlareRatios[i]
        }
        val maxGlare = glareRatios.maxOrNull() ?: 0f

        val lightingSpreadBad = hasSevereSameColorLightingMismatch(
            IlluminationCompensator.compensateFaceTiles(labTiles),
            provisionalColors
        )

        val qualityFailureReason = when {
            maxGlare > MAX_TILE_GLARE_RATIO -> "Glare on stickers — adjust the lighting or angle."
            sharpness < effectiveMinSharpness -> "Hold steady — image is blurry."
            tooDarkAdverse || hasDarkAchromaticTile -> "Too dark — turn on flash or move to brighter lighting."
            neutralMonochromeNonCube -> "No Rubik's Cube sticker colors detected."
            meanL > MAX_EXPOSURE_L && maxChroma < 12.0 -> "Overexposed — reduce direct light."
            lightingSpreadBad -> "Uneven shadow across cube — adjust the angle."
            else -> ""
        }
        val gate4Ok = qualityFailureReason.isEmpty()

        return CandidateEval(
            presenceOk = true,
            perspectiveUsable = perspectiveUsable,
            gate1Reason = gate1Reason,
            labTiles = labTiles,
            glareRatios = glareRatios,
            grid = grid,
            classifications = classifications,
            provisionalColors = provisionalColors,
            unknownCount = unknownCount,
            gate3Ok = gate3Ok,
            sharpness = sharpness,
            qualityFailureReason = qualityFailureReason,
            gate4Ok = gate4Ok
        )
    }

    companion object {
        const val PATCH_SIZE = 300

        const val MSG_SEARCHING = "Looking for your Rubik's Cube..."
        const val MSG_SEARCHING_SHORT = "Looking for your cube..."
        const val MSG_DETECTED = "Cube detected."
        const val MSG_ANALYZING = "Recognizing colors..."
        const val MSG_RECOGNIZING_FACE = "Recognizing face..."
        const val MSG_READY = "Face recognized."
        const val MSG_NEW_FACE_CAPTURED = "New face captured."
        const val MSG_ALREADY_SCANNED = "This face is already scanned."
        const val MSG_ROTATE_FOR_ANOTHER = "Rotate your cube to reveal another side."
        const val MSG_ALL_CAPTURED = "All six faces captured."
        const val MSG_NEXT_FACE = "New face detected. Hold steady."
        const val MSG_LOW_CONFIDENCE = "Some stickers are difficult to recognize. Adjust the lighting or angle."

        private const val MIN_CORNER_MARGIN_PX = 4.0
        private const val MIN_EDGE_PX = 40.0
        private const val MIN_FRAME_AREA_FRAC = 0.010
        private const val MAX_FRAME_AREA_FRAC = 0.86

        // Perspective-tolerant trapezoid bounds (supports 3-face oblique tilt up to ~48° AND arbitrary 0-360° rotation!)
        private const val MIN_INTERIOR_ANGLE_DEG = 43.0
        private const val MAX_INTERIOR_ANGLE_DEG = 137.0
        private const val MIN_PERSPECTIVE_ASPECT = 0.44
        private const val MAX_PERSPECTIVE_ASPECT = 2.27
        private const val MIN_EDGE_SYMMETRY = 0.46
        private const val MIN_DIAGONAL_RATIO = 0.45

        private const val MAX_CELL_CORE_STD = 11.2
        private const val MAX_MEAN_CORE_STD = 8.8
        private const val MIN_VALID_GRID_BOUNDARIES = 7
        private const val MIN_LAPLACIAN_SHARPNESS = 22.0
        private const val MAX_TILE_GLARE_RATIO = 0.30f
        private const val MIN_EXPOSURE_L = 22.0
        private const val MAX_EXPOSURE_L = 93.0
        private const val MIN_TILE_L = 14.0
        private const val MAX_INTERFRAME_DELTA_E = 4.2

        // 4 clockwise 90° permutation indices for rotation-invariant 3x3 face matching
        private val ROT90_INDEX_MAPS = arrayOf(
            intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8), // 0°
            intArrayOf(6, 3, 0, 7, 4, 1, 8, 5, 2), // 90° CW
            intArrayOf(8, 7, 6, 5, 4, 3, 2, 1, 0), // 180°
            intArrayOf(2, 5, 8, 1, 4, 7, 0, 3, 6)  // 270° CW
        )

        private fun capturedBannerMessage(capturedCount: Int): String = when {
            capturedCount <= 1 -> "First face captured. Rotate your cube."
            capturedCount >= 6 -> "All 6 faces captured."
            else -> "Face $capturedCount of 6 captured. Rotate your cube."
        }

        /**
         * Full-frame Gate 1 evaluation: verifies strict convexity, all 4 corners visible inside
         * usable camera bounds, readable physical size across varied distances, and perspective
         * trapezoid feasibility.
         *
         * ZERO dependence on center position, fixed scanning box, or horizontal alignment!
         * Returns Triple(crediblePresence, perspectiveUsable, userMessage).
         */
        internal fun evaluateQuadPresence(quad: QuadGeometry): Triple<Boolean, Boolean, String> {
            val pts = quad.corners
            if (!quad.isConvex || !ProjectiveTransform.isStrictlyConvexQuad(pts)) {
                return Triple(false, false, MSG_SEARCHING)
            }

            val bLeft = quad.visibleBounds?.leftPx ?: 0.0
            val bTop = quad.visibleBounds?.topPx ?: 0.0
            val bRight = quad.visibleBounds?.rightPx ?: quad.frameWidth.toDouble()
            val bBottom = quad.visibleBounds?.bottomPx ?: quad.frameHeight.toDouble()
            val usableW = (bRight - bLeft).coerceAtLeast(1.0)
            val usableH = (bBottom - bTop).coerceAtLeast(1.0)
            val usableArea = usableW * usableH

            // 1. All 4 corners strictly visible inside usable viewport (rejects partial/clipped cubes)
            val margin = max(MIN_CORNER_MARGIN_PX, min(usableW, usableH) * 0.007)
            for (p in pts) {
                if (p.x < bLeft + margin || p.x > bRight - margin ||
                    p.y < bTop + margin || p.y > bBottom - margin
                ) {
                    return Triple(false, false, "Keep the full cube face visible in view.")
                }
            }

            // 2. Apparent size across varied distances (rejects tiny noise/keys and full-frame border artifacts)
            val topW = hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
            val botW = hypot(pts[2].x - pts[3].x, pts[2].y - pts[3].y)
            val leftH = hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y)
            val rightH = hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y)

            val minEdge = min(min(topW, botW), min(leftH, rightH))
            val avgW = 0.5 * (topW + botW)
            val avgH = 0.5 * (leftH + rightH)
            val area = polygonArea(pts)
            val areaFrac = area / usableArea

            if (areaFrac < MIN_FRAME_AREA_FRAC * 0.55 || minEdge < 28.0) {
                return Triple(false, false, MSG_SEARCHING)
            }
            if (minEdge < MIN_EDGE_PX || areaFrac < MIN_FRAME_AREA_FRAC) {
                return Triple(true, false, "Move the cube a bit closer for clearer recognition.")
            }
            if (areaFrac > MAX_FRAME_AREA_FRAC) {
                return Triple(true, false, "Move the cube slightly farther back.")
            }

            // 3. Perspective trapezoid & aspect feasibility (no horizontal angle restriction!)
            val aspect = avgW / avgH.coerceAtLeast(1.0)
            val symW = min(topW, botW) / max(topW, botW).coerceAtLeast(1.0)
            val symH = min(leftH, rightH) / max(leftH, rightH).coerceAtLeast(1.0)
            val d1 = hypot(pts[2].x - pts[0].x, pts[2].y - pts[0].y)
            val d2 = hypot(pts[3].x - pts[1].x, pts[3].y - pts[1].y)
            val diagRatio = min(d1, d2) / max(d1, d2).coerceAtLeast(1.0)

            if (aspect !in MIN_PERSPECTIVE_ASPECT..MAX_PERSPECTIVE_ASPECT ||
                symW < MIN_EDGE_SYMMETRY ||
                symH < MIN_EDGE_SYMMETRY ||
                diagRatio < MIN_DIAGONAL_RATIO
            ) {
                return Triple(true, false, "Tilt the cube face slightly toward the camera.")
            }

            // 4. Interior angles (supports perspective trapezoids down to 48°..132°, rejects flat grazing slivers)
            for (i in 0 until 4) {
                val prev = pts[(i + 3) % 4]
                val curr = pts[i]
                val next = pts[(i + 1) % 4]
                val angle = cornerAngleDeg(prev, curr, next)
                if (angle !in MIN_INTERIOR_ANGLE_DEG..MAX_INTERIOR_ANGLE_DEG) {
                    return Triple(true, false, "Tilt the cube face slightly toward the camera.")
                }
            }

            return Triple(true, true, "Perspective geometry valid")
        }

        private data class CellAndGridExtraction(
            val labTiles: List<CieLab>,
            val glareRatios: FloatArray,
            val tileCoreStds: DoubleArray,
            val tileRingMaxChroma: DoubleArray,
            val gridMetrics: GridStructureMetrics
        )

        private fun extractCellsAndGrid(patch: PatchRgb): CellAndGridExtraction {
            val cellSize = patch.width / 3
            val margin = (cellSize * 0.275).toInt() // inner 45%
            val sampleLen = (cellSize - margin * 2).coerceAtLeast(8)
            val stride = 3

            val labTiles = ArrayList<CieLab>(9)
            val glareRatios = FloatArray(9)
            val coreStds = DoubleArray(9)
            val ringMaxChroma = DoubleArray(9)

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
                    val isGlarePixel = BooleanArray(lVals.size)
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
                            val pureBlowout = pr >= 254 && pg >= 254 && pb >= 254
                            val channelClip = (pr >= 255 || pg >= 255 || pb >= 255) && lab.l >= 97.5 && lab.chroma < 10.0
                            if (pureBlowout || channelClip) {
                                isGlarePixel[count] = true
                                glareCount++
                            }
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

                    // Exclude partial specular glare pixels before trimmed-median CIELAB estimation
                    // whenever enough non-glare pixels remain (>= 35%), preserving true glossy sticker color!
                    val cleanIndices = (0 until count).filter { !isGlarePixel[it] }
                    val pool = if (cleanIndices.size >= (count * 0.35).toInt().coerceAtLeast(6)) {
                        cleanIndices
                    } else {
                        (0 until count).toList()
                    }
                    val order = pool.sortedBy { lVals[it] }
                    val pCount = order.size
                    val lo = (pCount * 0.15).toInt().coerceIn(0, pCount - 1)
                    val hi = (pCount * 0.80).toInt().coerceIn(lo + 1, pCount)
                    val n = hi - lo

                    val trimL = DoubleArray(n) { lVals[order[lo + it]] }.apply { sort() }
                    val trimA = DoubleArray(n) { aVals[order[lo + it]] }.apply { sort() }
                    val trimB = DoubleArray(n) { bVals[order[lo + it]] }.apply { sort() }

                    val mid = n / 2
                    val medLab = CieLab(trimL[mid], trimA[mid], trimB[mid])
                    labTiles.add(medLab)

                    var sumSq = 0.0
                    for (k in pool) {
                        val dl = lVals[k] - medLab.l
                        val da = aVals[k] - medLab.a
                        val db = bVals[k] - medLab.b
                        sumSq += (dl * dl + da * da + db * db)
                    }
                    coreStds[idx] = sqrt(sumSq / pool.size.coerceAtLeast(1))

                    // Sample 8 outer-ring points strictly inside the sticker (15%..85%, outside the 22..78% glare core)
                    // to detect chromatic rims around specular highlights on colored stickers.
                    val cOriginX = col * cellSize
                    val cOriginY = row * cellSize
                    val r15 = (cellSize * 0.15).toInt()
                    val r50 = (cellSize * 0.50).toInt()
                    val r85 = (cellSize * 0.85).toInt()
                    val r17 = (cellSize * 0.17).toInt()
                    val r83 = (cellSize * 0.83).toInt()
                    val ringOffsets = arrayOf(
                        r15 to r50, r85 to r50, r50 to r15, r50 to r85,
                        r17 to r17, r83 to r17, r17 to r83, r83 to r83
                    )
                    var maxRingC = 0.0
                    for ((dx, dy) in ringOffsets) {
                        val rx = (cOriginX + dx).coerceIn(0, patch.width - 1)
                        val ry = (cOriginY + dy).coerceIn(0, patch.height - 1)
                        val c = CieLab.fromRgb(patch.r(rx, ry), patch.g(rx, ry), patch.b(rx, ry)).chroma
                        if (c > maxRingC) maxRingC = c
                    }
                    ringMaxChroma[idx] = maxRingC
                }
            }

            val uniformCount = coreStds.count { it <= MAX_CELL_CORE_STD }
            val meanStd = coreStds.average()
            val maxStd = coreStds.maxOrNull() ?: 99.0

            var validBoundaries = 0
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
                tileCoreStds = coreStds,
                tileRingMaxChroma = ringMaxChroma,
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
                for (dx in -8..8) {
                    val x = (bx + dx).coerceIn(2, patch.width - 3)
                    val lHere = patch.luma(x, y) * (100.0 / 255.0)
                    if (lHere < minL) minL = lHere
                    val g = colorStepDist(patch, x - 2, y, x + 2, y)
                    if (g > maxGrad) maxGrad = g
                }
                seamMinLSum += minL
                seamGradSum += maxGrad

                val ixA = (bx - 26).coerceIn(2, patch.width - 3)
                val ixB = (bx + 26).coerceIn(2, patch.width - 3)
                val intG = 0.5 * (colorStepDist(patch, ixA - 2, y, ixA + 2, y) +
                    colorStepDist(patch, ixB - 2, y, ixB + 2, y))
                interiorGradSum += intG
                samples++
                y += 3
            }

            if (samples == 0) return false
            return classifyBoundarySignal(
                seamMinLSum / samples,
                seamGradSum / samples,
                interiorGradSum / samples,
                cellA,
                cellB
            )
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
                for (dy in -8..8) {
                    val y = (by + dy).coerceIn(2, patch.height - 3)
                    val lHere = patch.luma(x, y) * (100.0 / 255.0)
                    if (lHere < minL) minL = lHere
                    val g = colorStepDist(patch, x, y - 2, x, y + 2)
                    if (g > maxGrad) maxGrad = g
                }
                seamMinLSum += minL
                seamGradSum += maxGrad

                val iyA = (by - 26).coerceIn(2, patch.height - 3)
                val iyB = (by + 26).coerceIn(2, patch.height - 3)
                val intG = 0.5 * (colorStepDist(patch, x, iyA - 2, x, iyA + 2) +
                    colorStepDist(patch, x, iyB - 2, x, iyB + 2))
                interiorGradSum += intG
                samples++
                x += 3
            }

            if (samples == 0) return false
            return classifyBoundarySignal(
                seamMinLSum / samples,
                seamGradSum / samples,
                interiorGradSum / samples,
                cellA,
                cellB
            )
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

            if (avgIntGrad > 28.0) return false

            val stickeredBorder = coreDipL >= 7.0 && avgSeamGrad >= 15.0 && gradRatio >= 1.60
            val stickerlessColorStep = colorStepDe >= 13.0 && avgSeamGrad >= 17.0 && gradRatio >= 1.55
            val stickerlessMicroBevel = coreDipL >= 3.2 && avgSeamGrad >= 10.5 && gradRatio >= 1.85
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
         * Rotation-invariant comparison checking whether a newly observed 3x3 face is genuinely
         * distinct from a previously captured face across all 4 in-plane rotations (0°, 90°, 180°, 270°).
         * Combines center CIELAB distance and full 9-tile pattern identity.
         */
        internal fun isDistinctFromCapturedSignature(
            newLabs: List<CieLab>,
            newColors: List<CubeColor?>,
            prevLabs: List<CieLab>?,
            prevColors: List<CubeColor?>?
        ): Boolean {
            if (prevLabs == null || prevLabs.size != 9) return true
            val centerDelta = CieLab.deltaE2000(newLabs[4], prevLabs[4])
            if (centerDelta >= 12.0) return true

            // Check if ANY 90° rotation of the previous face matches >= 8 tiles (same face rotated)
            for (rot in ROT90_INDEX_MAPS) {
                var changedLabTiles = 0
                var changedColorTiles = 0
                for (i in 0 until 9) {
                    val pi = rot[i]
                    if (CieLab.deltaE2000(newLabs[i], prevLabs[pi]) >= 12.0) changedLabTiles++
                    if (prevColors != null && newColors[i] != null && prevColors[pi] != null &&
                        newColors[i] != prevColors[pi]
                    ) {
                        changedColorTiles++
                    }
                }
                if (changedLabTiles < 2 && changedColorTiles < 2) {
                    return false // Matches this previously captured face under rotation!
                }
            }
            return true
        }

        private fun topEdgeAngleRad(pts: List<Pt2D>): Double {
            return atan2(pts[1].y - pts[0].y, pts[1].x - pts[0].x)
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
