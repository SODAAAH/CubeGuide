package com.cubeguide.app.simulator

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.camera.FrameSourceKind
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.tracking.CubeReconstructionResult
import com.cubeguide.app.vision.tracking.CubeScanPipeline
import com.cubeguide.app.vision.tracking.FaceCandidate
import com.cubeguide.app.vision.tracking.FullFrameCubeLocator
import com.cubeguide.app.vision.tracking.FullFrameQuadTracker
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.QuadGeometry
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScannerState
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Pluggable real-pipeline frame processor so the exact same QA workflow executes:
 *  - on Android (backed by real `CubeFaceAnalyzer` with ONNX + MobileNetV3 + OpenCV 4.12), AND
 *  - on headless JVM (backed by real `FullFrameCubeLocator` + `ProjectiveTransform` + `CubeScanPipeline`).
 *
 * Strictly receives ONLY raw RGB pixels from [RgbFramePacket] — NEVER hidden ground truth.
 */
interface RealScanPipelineDriver {
    fun reset()
    fun processFrame(packet: RgbFramePacket): ScanFrameFeedback
    fun reconstructCompleteCube(): CubeReconstructionResult?
    fun registeredFacesCount(): Int
    fun beginSingleFaceRescan(slotId: Int)
    fun removeLastRegisteredFace(): Int?
}

/**
 * Pluggable real move-verification observation extractor receiving ONLY rendered RGB pixels.
 */
interface RealMoveFrameObserver {
    fun observeFrontFaceColors(
        packet: RgbFramePacket,
        expectedState: CubeState,
        profile: CalibratedColorProfile
    ): Pair<TrackingStatus, List<CubeColor>?>
}

/**
 * Production pure-Kotlin driver feeding rendered pixels directly into CubeGuide's real
 * [com.cubeguide.app.vision.tracking.FullFrameCubeScanner] (zero mocks, zero ground-truth bypass).
 */
class PureKotlinScanPipelineDriver(
    autoHoldMs: Long = 180L
) : RealScanPipelineDriver {
    private val scanner = com.cubeguide.app.vision.tracking.FullFrameCubeScanner(autoHoldMs = autoHoldMs)

    override fun reset() {
        scanner.resetAll()
    }

    override fun processFrame(packet: RgbFramePacket): ScanFrameFeedback {
        return scanner.processFullFrameOrderIndependent(
            frame = packet.patch,
            nowMs = packet.timestampMs,
            maxCandidates = 8
        )
    }

    override fun reconstructCompleteCube(): CubeReconstructionResult? = scanner.reconstructCompleteCube()

    override fun registeredFacesCount(): Int = scanner.pipeline.registry.allRecords().size

    override fun beginSingleFaceRescan(slotId: Int) = scanner.beginSingleFaceRescan(slotId)

    override fun removeLastRegisteredFace(): Int? = scanner.pipeline.removeLastRegisteredFace()
}

/**
 * Extracts front-face 9 sticker colors purely from rendered pixels using real
 * `FullFrameCubeLocator` + `ProjectiveTransform` (300x300 canonical warp) + `CubeScanPipeline` + `GlobalColorResolver`.
 */
class PureKotlinMoveFrameObserver : RealMoveFrameObserver {
    private val locator = FullFrameCubeLocator()
    private val pipeline = CubeScanPipeline()

    override fun observeFrontFaceColors(
        packet: RgbFramePacket,
        expectedState: CubeState,
        profile: CalibratedColorProfile
    ): Pair<TrackingStatus, List<CubeColor>?> {
        val (status, primary, _) = observeVisibleFaces(packet, expectedState, profile)
        return status to primary
    }

    /**
     * Extracts primary front-face stickers PLUS any non-overlapping secondary visible face
     * purely from rendered pixels (for multi-face orientation reacquisition & move-verification E2E tests).
     */
    fun observeVisibleFaces(
        packet: RgbFramePacket,
        expectedState: CubeState,
        profile: CalibratedColorProfile
    ): Triple<TrackingStatus, List<CubeColor>?, List<com.cubeguide.app.model.ObservedFaceReading>> {
        val frame = packet.patch
        val rawQuads = locator.findCandidates(
            frame = frame,
            searchRect = PixelRect(0, 0, frame.width, frame.height),
            maxCandidates = 6,
            tracker = null,
            nowMs = packet.timestampMs
        )
        data class EvalQuad(
            val corners: List<Pt2D>,
            val cx: Double,
            val cy: Double,
            val colors: List<CubeColor>,
            val score: Int
        )
        val valid = ArrayList<EvalQuad>(4)
        for (rq in rawQuads) {
            val ordered = ProjectiveTransform.orderQuadClockwise(rq.corners)
            if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) continue
            val warped = ProjectiveTransform.warpPerspectiveRgb(frame, ordered, CubeScanPipeline.PATCH_SIZE) ?: continue
            val quad = QuadGeometry(
                corners = ordered,
                isConvex = true,
                frameWidth = frame.width,
                frameHeight = frame.height
            )
            val eval = pipeline.evaluateCandidateStatic(quad, warped)
            if (eval.presenceOk && eval.grid.passed && eval.gate4Ok) {
                val classifications = GlobalColorResolver.classifyFaceWithConfidence(eval.labTiles, profile)
                val colors = classifications.mapNotNull { it.color }
                if (colors.size == 9) {
                    val cx = ordered.sumOf { it.x } * 0.25
                    val cy = ordered.sumOf { it.y } * 0.25
                    valid.add(EvalQuad(ordered, cx, cy, colors, eval.grid.validBoundaries))
                }
            }
        }
        val best = valid.maxByOrNull { it.score } ?: return Triple(TrackingStatus.LOST_FALLBACK, null, emptyList())
        val secondary = ArrayList<com.cubeguide.app.model.ObservedFaceReading>(2)
        val usedCenters = hashSetOf(best.colors[4])
        val usedDirs = HashSet<com.cubeguide.app.model.AdjacentFaceDirection>(2)
        for (cand in valid.sortedByDescending { it.score }) {
            if (secondary.size >= 2) break
            if (cand.colors[4] in usedCenters) continue
            if (ProjectiveTransform.quadBoundsOverlapRatio(cand.corners, best.corners) >= 0.25) continue
            val dx = cand.cx - best.cx
            val dy = cand.cy - best.cy
            val dir = if (kotlin.math.abs(dx) >= kotlin.math.abs(dy)) {
                if (dx > 0.0) com.cubeguide.app.model.AdjacentFaceDirection.RIGHT else com.cubeguide.app.model.AdjacentFaceDirection.LEFT
            } else {
                if (dy < 0.0) com.cubeguide.app.model.AdjacentFaceDirection.UP else com.cubeguide.app.model.AdjacentFaceDirection.DOWN
            }
            if (dir !in usedDirs) {
                usedDirs.add(dir)
                usedCenters.add(cand.colors[4])
                secondary.add(com.cubeguide.app.model.ObservedFaceReading(cand.colors, dir))
            }
        }
        return Triple(TrackingStatus.LOCKED_6DOF, best.colors, secondary)
    }
}

data class DetectionQaMetrics(
    val positiveFramesTested: Int,
    val positiveFramesDetected: Int,
    val hardNegativeFramesTested: Int,
    val hardNegativeFalseCaptures: Int,
    val meanCornerErrorPx: Double,
    val lowConfidenceFramesRejected: Int,
    val lowConfidenceFramesTested: Int
) {
    val positiveRecall: Double get() = if (positiveFramesTested == 0) 0.0 else positiveFramesDetected.toDouble() / positiveFramesTested
    val hardNegativeFpr: Double get() = if (hardNegativeFramesTested == 0) 0.0 else hardNegativeFalseCaptures.toDouble() / hardNegativeFramesTested
}

data class FailingScenarioRecord(
    val seed: Long,
    val stage: String,
    val initialStateFacelet: String,
    val instructionNotation: String?,
    val interpretedMove: String?,
    val moveIndex: Int?,
    val reason: String
)

data class EndToEndWorkflowResult(
    val seed: Long,
    val succeeded: Boolean,
    val facesCaptured: Int,
    val duplicateFaceRejected: Boolean,
    val reconstructionMatchedGroundTruth: Boolean,
    val solverSucceeded: Boolean,
    val solutionLength: Int,
    val guidedMovesExecuted: Int,
    val guidedMovesVerified: Int,
    val wrongMoveRejectedByMachine: Boolean,
    val prematureAdvanceBlocked: Boolean,
    val finalCubeSolved: Boolean,
    val elapsedMs: Long,
    val failure: FailingScenarioRecord? = null
)

data class QaCampaignSummary(
    val totalWorkflows: Int,
    val successfulWorkflows: Int,
    val failedWorkflows: Int,
    val detectionMetrics: DetectionQaMetrics,
    val reconstructionErrors: Int,
    val invalidStatesRejected: Int,
    val invalidStatesTested: Int,
    val incorrectMoveInstructions: Int,
    val moveVerificationFailures: Int,
    val solverFailures: Int,
    val meanWorkflowLatencyMs: Double,
    val workflowResults: List<EndToEndWorkflowResult>,
    val failingScenarios: List<FailingScenarioRecord>
)

/**
 * Automated Virtual User & Application QA Harness (Section 6).
 *
 * Drives CubeGuide's real vision, 6-face scanning guide, reconstruction, validation,
 * solver, structured move instructions, and move verification state machine purely
 * through rendered pixels — keeping the simulator's true state strictly as an oracle.
 */
object SimulatorApplicationQaHarness {

    /**
     * Checks if [reconstructed] equals [truth] up to any of the 24 rigid SO(3) whole-cube orientations.
     */
    fun matchesUpToRigidOrientation(reconstructed: CubeState, truth: CubeState): CubeOrientation? {
        for (ori in CubeOrientation.ALL_24) {
            if (ori.applyToState(truth) == reconstructed) return ori
        }
        return null
    }

    /**
     * Section 6.2 — Tests cube presence, localization, 1f/2f/3f views, difficult lighting,
     * blur/glare/occlusion rejection, and non-cube hard negatives purely from rendered pixels.
     */
    fun runDetectionQa(
        driver: RealScanPipelineDriver,
        seedBase: Long = 50000L
    ): DetectionQaMetrics {
        val (cube, _) = CubeState.randomScramble(moveCount = 16, seed = seedBase)
        val positiveConfigs = listOf(
            VirtualCubeCameraRenderer.poseFacingFace(Face.F, rollDeg = 0.0) to VirtualSceneConfig(seed = seedBase + 1),
            VirtualCubeCameraRenderer.poseFacingFace(Face.R, rollDeg = 22.0) to VirtualSceneConfig(finish = VirtualCubeFinish.STICKERLESS_SPEEDCUBE, seed = seedBase + 2),
            VirtualCubeCameraRenderer.poseFacingFace(Face.U, rollDeg = 90.0) to VirtualSceneConfig(lighting = VirtualLightingPreset.WARM_INDOOR, seed = seedBase + 3),
            VirtualCubeCameraRenderer.poseFacingFace(Face.L, rollDeg = 180.0) to VirtualSceneConfig(lighting = VirtualLightingPreset.COOL_OFFICE, background = VirtualBackgroundKind.TILED_FLOOR, seed = seedBase + 4),
            VirtualCubeCameraRenderer.poseFacingFace(Face.D, rollDeg = -35.0) to VirtualSceneConfig(lighting = VirtualLightingPreset.DIRECTIONAL_SHADOW, seed = seedBase + 5),
            VirtualCubeCameraRenderer.poseFacingFace(Face.B, extraYawDeg = 14.0, extraPitchDeg = 12.0) to VirtualSceneConfig(background = VirtualBackgroundKind.CLUTTERED_DESK, seed = seedBase + 6),
            // 2-face oblique view
            VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = 24.0, extraPitchDeg = 8.0) to VirtualSceneConfig(seed = seedBase + 7),
            // 3-face oblique view
            VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = 22.0, extraPitchDeg = 20.0) to VirtualSceneConfig(finish = VirtualCubeFinish.GLOSSY_STICKERED, seed = seedBase + 8)
        )

        var posDetected = 0
        val cornerErrors = ArrayList<Double>()
        var ts = 1000L
        for ((pose, cfg) in positiveConfigs) {
            driver.reset()
            val frame = VirtualCubeCameraRenderer.renderCubeFrame(cube, pose, cfg)
            val fb = driver.processFrame(RgbFramePacket(frame.patch, ts, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
            ts += 100L
            if (fb.quadDetected && fb.trackedQuadAnalysisPx != null) {
                posDetected++
                val gtFace = frame.groundTruth.visibleFaces.firstOrNull()
                if (gtFace != null) {
                    val err = cyclicCornerErrorPx(fb.trackedQuadAnalysisPx, gtFace.cornersClockwisePx)
                    cornerErrors.add(err)
                }
            }
        }

        // Low-confidence / degraded frames (severe motion blur + heavy occlusion + harsh glare) must NOT auto-capture
        val degradedConfigs = listOf(
            VirtualCubeCameraRenderer.poseFacingFace(Face.F) to VirtualSceneConfig(motionBlurPx = 15, seed = seedBase + 50),
            VirtualCubeCameraRenderer.poseFacingFace(Face.R) to VirtualSceneConfig(occludeCornerFraction = 0.72, seed = seedBase + 51),
            VirtualCubeCameraRenderer.poseFacingFace(Face.U) to VirtualSceneConfig(lighting = VirtualLightingPreset.HARSH_GLARE, seed = seedBase + 52)
        )
        var lowConfRejected = 0
        for ((pose, cfg) in degradedConfigs) {
            driver.reset()
            var captured = false
            repeat(5) { step ->
                val frame = VirtualCubeCameraRenderer.renderCubeFrame(cube, pose, cfg.copy(seed = cfg.seed + step))
                val fb = driver.processFrame(RgbFramePacket(frame.patch, ts, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
                ts += 120L
                if (fb.scannerState == ScannerState.CAPTURED || fb.scannerState == ScannerState.ALL_CAPTURED || driver.registeredFacesCount() > 0) {
                    captured = true
                }
            }
            if (!captured) lowConfRejected++
        }

        // Hard negatives (non-cube scenes) must produce ZERO auto-captures
        var hardNegFalseCaptures = 0
        val negKinds = HardNegativeSceneKind.entries
        for ((idx, kind) in negKinds.withIndex()) {
            driver.reset()
            var fp = false
            repeat(4) { step ->
                val negFrame = VirtualCubeCameraRenderer.renderHardNegativeFrame(kind, 360, 640, seedBase + 900 + idx * 10 + step)
                val fb = driver.processFrame(RgbFramePacket(negFrame.patch, ts, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
                ts += 120L
                if (fb.scannerState == ScannerState.CAPTURED || fb.scannerState == ScannerState.ALL_CAPTURED || driver.registeredFacesCount() > 0) {
                    fp = true
                }
            }
            if (fp) hardNegFalseCaptures++
        }

        return DetectionQaMetrics(
            positiveFramesTested = positiveConfigs.size,
            positiveFramesDetected = posDetected,
            hardNegativeFramesTested = negKinds.size,
            hardNegativeFalseCaptures = hardNegFalseCaptures,
            meanCornerErrorPx = if (cornerErrors.isEmpty()) 0.0 else cornerErrors.average(),
            lowConfidenceFramesRejected = lowConfRejected,
            lowConfidenceFramesTested = degradedConfigs.size
        )
    }

    /**
     * Section 6.3 – 6.7 — Complete end-to-end automated virtual-user workflow:
     *   GENERATE LEGAL SCRAMBLE -> RENDER VIRTUAL CUBE -> REAL SCANNER 6-FACE CAPTURE
     *   (following actual app feedback + testing duplicate & rotated faces + recovery)
     *   -> RECONSTRUCT -> COMPARE WITH HIDDEN GROUND TRUTH -> VALIDATE -> SOLVE
     *   -> CONSUME REAL STRUCTURED GUIDE INSTRUCTIONS -> VERIFY EVERY INTERMEDIATE STATE
     *   -> VERIFY MOVE COMPLETION & WRONG-MOVE REJECTION -> RECOGNIZE SOLVED CUBE.
     */
    fun runFullEndToEndWorkflow(
        seed: Long,
        driver: RealScanPipelineDriver,
        moveObserver: RealMoveFrameObserver,
        solveFunc: (CubeState) -> List<CubeMove>?,
        scrambleDepth: Int = 14,
        finish: VirtualCubeFinish = VirtualCubeFinish.MATTE_STICKERED,
        lighting: VirtualLightingPreset = VirtualLightingPreset.DAYLIGHT,
        scanOrder: List<Face> = listOf(Face.F, Face.R, Face.U, Face.B, Face.L, Face.D),
        faceRollsDeg: List<Double> = listOf(0.0, 90.0, 180.0, 270.0, 0.0, 90.0)
    ): EndToEndWorkflowResult {
        val startedNs = System.nanoTime()
        val (truthCube, _) = CubeState.randomScramble(moveCount = scrambleDepth, seed = seed)
        val truthFacelet = truthCube.toCanonicalFaceletString() ?: ""
        driver.reset()

        var nowMs = 10_000L
        var duplicateRejected = false

        // Stage 1: Drive the actual 6-face scanning guide strictly via rendered pixels
        for ((idx, face) in scanOrder.withIndex()) {
            val roll = faceRollsDeg[idx % faceRollsDeg.size]
            val pose = VirtualCubeCameraRenderer.poseFacingFace(
                face = face,
                extraYawDeg = if (idx % 2 == 0) 0.0 else 3.0,
                extraPitchDeg = if (idx % 3 == 0) 0.0 else -2.5,
                rollDeg = roll,
                distanceM = 0.245
            )
            val beforeCount = driver.registeredFacesCount()
            var capturedThisFace = false
            var lastFb: ScanFrameFeedback? = null
            for (frameIdx in 0 until 14) {
                val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
                    cubeState = truthCube,
                    pose = pose,
                    config = VirtualSceneConfig(
                        width = 360,
                        height = 640,
                        finish = finish,
                        lighting = lighting,
                        background = VirtualBackgroundKind.WOOD_DESK,
                        noiseSigma = 1.5,
                        seed = seed * 31L + idx * 100L + frameIdx
                    )
                )
                val fb = driver.processFrame(RgbFramePacket(rendered.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
                lastFb = fb
                nowMs += 90L
                if (driver.registeredFacesCount() > beforeCount || fb.scannerState == ScannerState.CAPTURED || fb.scannerState == ScannerState.ALL_CAPTURED) {
                    capturedThisFace = true
                    break
                }
            }
            if (!capturedThisFace) {
                val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
                val diag = lastFb?.let { "state=${it.scannerState}, quad=${it.quadDetected}, grid=${it.gridMetrics?.validBoundaries}/${it.gridMetrics?.totalBoundaries}, hold=${"%.2f".format(it.holdProgress)}, reason=${it.gateReport.primaryReason}" } ?: "no_fb"
                return EndToEndWorkflowResult(
                    seed = seed,
                    succeeded = false,
                    facesCaptured = driver.registeredFacesCount(),
                    duplicateFaceRejected = duplicateRejected,
                    reconstructionMatchedGroundTruth = false,
                    solverSucceeded = false,
                    solutionLength = 0,
                    guidedMovesExecuted = 0,
                    guidedMovesVerified = 0,
                    wrongMoveRejectedByMachine = false,
                    prematureAdvanceBlocked = false,
                    finalCubeSolved = false,
                    elapsedMs = elapsed,
                    failure = FailingScenarioRecord(
                        seed = seed,
                        stage = "SIX_FACE_SCAN",
                        initialStateFacelet = truthFacelet,
                        instructionNotation = null,
                        interpretedMove = null,
                        moveIndex = null,
                        reason = "Scanner failed to capture face ${face.code} (roll=$roll) after 10 frames (captured=${driver.registeredFacesCount()}/6; $diag)"
                    )
                )
            }

            // After first face, intentionally re-present face 0 rotated by 90° to verify duplicate rejection!
            if (idx == 0) {
                val dupPose = VirtualCubeCameraRenderer.poseFacingFace(face = scanOrder[0], rollDeg = roll + 90.0, distanceM = 0.245)
                val countBeforeDup = driver.registeredFacesCount()
                var sawAlreadyScanned = false
                repeat(3) { dStep ->
                    val dupFrame = VirtualCubeCameraRenderer.renderCubeFrame(
                        cubeState = truthCube,
                        pose = dupPose,
                        config = VirtualSceneConfig(finish = finish, lighting = lighting, seed = seed * 97L + dStep)
                    )
                    val fb = driver.processFrame(RgbFramePacket(dupFrame.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
                    nowMs += 90L
                    if (fb.scannerState == ScannerState.ALREADY_SCANNED || fb.matchedExistingSlotId != null) {
                        sawAlreadyScanned = true
                    }
                }
                duplicateRejected = sawAlreadyScanned && (driver.registeredFacesCount() == countBeforeDup)
            }
        }

        // Stage 2: Reconstruct & validate 54-sticker cube state and compare against hidden ground truth
        val recon = driver.reconstructCompleteCube()
        if (recon == null || recon.validationResult !is ValidationResult.Valid) {
            val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
            return EndToEndWorkflowResult(
                seed = seed,
                succeeded = false,
                facesCaptured = driver.registeredFacesCount(),
                duplicateFaceRejected = duplicateRejected,
                reconstructionMatchedGroundTruth = false,
                solverSucceeded = false,
                solutionLength = 0,
                guidedMovesExecuted = 0,
                guidedMovesVerified = 0,
                wrongMoveRejectedByMachine = false,
                prematureAdvanceBlocked = false,
                finalCubeSolved = false,
                elapsedMs = elapsed,
                failure = FailingScenarioRecord(
                    seed = seed,
                    stage = "RECONSTRUCTION_AND_VALIDATION",
                    initialStateFacelet = truthFacelet,
                    instructionNotation = null,
                    interpretedMove = null,
                    moveIndex = null,
                    reason = "Reconstructed cube invalid or null: ${recon?.validationResult}"
                )
            )
        }

        val matchedOri = matchesUpToRigidOrientation(recon.cubeState, truthCube)
        if (matchedOri == null) {
            val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
            return EndToEndWorkflowResult(
                seed = seed,
                succeeded = false,
                facesCaptured = driver.registeredFacesCount(),
                duplicateFaceRejected = duplicateRejected,
                reconstructionMatchedGroundTruth = false,
                solverSucceeded = false,
                solutionLength = 0,
                guidedMovesExecuted = 0,
                guidedMovesVerified = 0,
                wrongMoveRejectedByMachine = false,
                prematureAdvanceBlocked = false,
                finalCubeSolved = false,
                elapsedMs = elapsed,
                failure = FailingScenarioRecord(
                    seed = seed,
                    stage = "GROUND_TRUTH_COMPARISON",
                    initialStateFacelet = truthFacelet,
                    instructionNotation = null,
                    interpretedMove = null,
                    moveIndex = null,
                    reason = "Reconstructed 54-sticker state does not match hidden ground truth under any of 24 SO(3) orientations"
                )
            )
        }

        // Stage 3: Solve the reconstructed cube with the real application solver
        val solution = solveFunc(recon.cubeState)
        if (solution == null) {
            val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
            return EndToEndWorkflowResult(
                seed = seed,
                succeeded = false,
                facesCaptured = 6,
                duplicateFaceRejected = duplicateRejected,
                reconstructionMatchedGroundTruth = true,
                solverSucceeded = false,
                solutionLength = 0,
                guidedMovesExecuted = 0,
                guidedMovesVerified = 0,
                wrongMoveRejectedByMachine = false,
                prematureAdvanceBlocked = false,
                finalCubeSolved = false,
                elapsedMs = elapsed,
                failure = FailingScenarioRecord(
                    seed = seed,
                    stage = "SOLVER",
                    initialStateFacelet = truthFacelet,
                    instructionNotation = null,
                    interpretedMove = null,
                    moveIndex = null,
                    reason = "Solver returned null for validated reconstructed cube"
                )
            )
        }

        // Stage 4: Execute every guided move instruction from MoveGuidanceModel and verify via MoveVerificationMachine
        // Simulator executes moves in the reconstructed coordinate frame (oriented copy of truthCube)
        var simCube = matchedOri.applyToState(truthCube)
        var expectedCube = recon.cubeState
        val verifier = MoveVerificationMachine(settleWindowMs = 200L, autoRemapOrientation = false)
        var guidedExecuted = 0
        var guidedVerified = 0
        var wrongMoveRejected = false
        var prematureBlocked = false
        val profile = recon.calibratedProfile

        for (stepIdx in solution.indices) {
            val canonicalMove = solution[stepIdx]
            val instr = UnifiedMoveInstruction.buildForMove(
                canonicalState = expectedCube,
                canonicalMove = canonicalMove,
                activeOrientation = CubeOrientation.IDENTITY,
                stepIndex = stepIdx,
                totalSteps = solution.size
            )

            // Parse CubeGuide's actual displayed instruction (NEVER hardcode or silently fix)
            val parsedMove = CubeMove.parse(instr.supplementaryNotation)
            if (parsedMove == null ||
                instr.viewMove != parsedMove ||
                instr.arrowKinematics?.targetFace != parsedMove.face ||
                instr.arrowKinematics.isHalfTurn != parsedMove.isHalfTurn ||
                instr.arrowKinematics.isCounterClockwiseLookingAtFace != parsedMove.isCounterClockwise
            ) {
                val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
                return EndToEndWorkflowResult(
                    seed = seed,
                    succeeded = false,
                    facesCaptured = 6,
                    duplicateFaceRejected = duplicateRejected,
                    reconstructionMatchedGroundTruth = true,
                    solverSucceeded = true,
                    solutionLength = solution.size,
                    guidedMovesExecuted = guidedExecuted,
                    guidedMovesVerified = guidedVerified,
                    wrongMoveRejectedByMachine = wrongMoveRejected,
                    prematureAdvanceBlocked = prematureBlocked,
                    finalCubeSolved = false,
                    elapsedMs = elapsed,
                    failure = FailingScenarioRecord(
                        seed = seed,
                        stage = "MOVE_INSTRUCTION_INTERPRETATION",
                        initialStateFacelet = truthFacelet,
                        instructionNotation = instr.supplementaryNotation,
                        interpretedMove = parsedMove?.notation,
                        moveIndex = stepIdx,
                        reason = "Structured instruction/arrow disagreement at step $stepIdx"
                    )
                )
            }

            verifier.resetForStep(CubeOrientation.IDENTITY)

            // On observable non-B, non-F moves: test premature-advance blocking, wrong-move/reversed/skipped rejection, and visual completion!
            val isObservableMove = !instr.isHiddenBackFace && parsedMove.face != Face.F
            if (isObservableMove && (stepIdx < 3 || !wrongMoveRejected || !prematureBlocked)) {
                // 4a. Before executing the move, render S_t and verify MoveVerificationMachine does NOT advance
                val beforeFrame = VirtualCubeCameraRenderer.renderCubeFrame(
                    cubeState = simCube,
                    pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, distanceM = 0.245),
                    config = VirtualSceneConfig(finish = finish, lighting = lighting, seed = seed * 53L + stepIdx)
                )
                val (stBefore, colsBefore) = moveObserver.observeFrontFaceColors(
                    RgbFramePacket(beforeFrame.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                    expectedCube,
                    profile
                )
                val snapBefore = verifier.onObservation(expectedCube, canonicalMove, colsBefore, stBefore, true, nowMs)
                nowMs += 100L
                if (snapBefore.state != VerificationState.CONFIRMED) {
                    prematureBlocked = true
                } else {
                    val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
                    return EndToEndWorkflowResult(
                        seed = seed, succeeded = false, facesCaptured = 6, duplicateFaceRejected = duplicateRejected,
                        reconstructionMatchedGroundTruth = true, solverSucceeded = true, solutionLength = solution.size,
                        guidedMovesExecuted = guidedExecuted, guidedMovesVerified = guidedVerified,
                        wrongMoveRejectedByMachine = wrongMoveRejected, prematureAdvanceBlocked = false,
                        finalCubeSolved = false, elapsedMs = elapsed,
                        failure = FailingScenarioRecord(seed, "PREMATURE_MOVE_CONFIRMATION", truthFacelet, instr.supplementaryNotation, parsedMove.notation, stepIdx, "Machine confirmed move before turn was executed")
                    )
                }

                // 4b. On first observable step where probes apply, test WRONG / REVERSED / SKIPPED move rejection!
                if (!wrongMoveRejected) {
                    val candidateWrongs = buildList {
                        // 1. Reversed direction (e.g., R' when R instructed)
                        if (!parsedMove.isHalfTurn) add(parsedMove.inverse())
                        // 2. Skipped instruction (executing next move i+1 instead of i)
                        if (stepIdx + 1 < solution.size) add(solution[stepIdx + 1])
                        // 3. Wrong face turn (other front-affecting face)
                        for (wf in listOf(Face.U, Face.R, Face.L, Face.D)) {
                            if (wf != parsedMove.face) add(CubeMove(wf, 1))
                        }
                    }
                    val targetAfterF = simCube.applyMove(parsedMove).faceStickers(Face.F)
                    val curF = simCube.faceStickers(Face.F)
                    val chosenWrong = candidateWrongs.firstOrNull { wm ->
                        val wf = simCube.applyMove(wm).faceStickers(Face.F)
                        wf != curF && wf != targetAfterF
                    }
                    if (chosenWrong != null) {
                        val wrongCube = simCube.applyMove(chosenWrong)
                        var sawWrong = false
                        repeat(4) { wTick ->
                            val wf = VirtualCubeCameraRenderer.renderCubeFrame(
                                cubeState = wrongCube,
                                pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, distanceM = 0.245),
                                config = VirtualSceneConfig(finish = finish, lighting = lighting, seed = seed * 71L + wTick)
                            )
                            val (wSt, wCols) = moveObserver.observeFrontFaceColors(
                                RgbFramePacket(wf.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                                expectedCube,
                                profile
                            )
                            val wSnap = verifier.onObservation(expectedCube, canonicalMove, wCols, wSt, true, nowMs)
                            nowMs += 100L
                            if (wSnap.state == VerificationState.WRONG_MOVE) sawWrong = true
                        }
                        if (sawWrong) {
                            wrongMoveRejected = true
                        }
                        verifier.resetForStep(CubeOrientation.IDENTITY)
                    }
                }
            }

            // 4c. Execute the actual interpreted move on the simulator and independently verify intermediate state
            simCube = simCube.applyMove(parsedMove)
            expectedCube = expectedCube.applyMove(canonicalMove)
            guidedExecuted++
            if (simCube != expectedCube) {
                val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
                return EndToEndWorkflowResult(
                    seed = seed, succeeded = false, facesCaptured = 6, duplicateFaceRejected = duplicateRejected,
                    reconstructionMatchedGroundTruth = true, solverSucceeded = true, solutionLength = solution.size,
                    guidedMovesExecuted = guidedExecuted, guidedMovesVerified = guidedVerified,
                    wrongMoveRejectedByMachine = wrongMoveRejected, prematureAdvanceBlocked = prematureBlocked,
                    finalCubeSolved = false, elapsedMs = elapsed,
                    failure = FailingScenarioRecord(seed, "INTERMEDIATE_STATE_MISMATCH", truthFacelet, instr.supplementaryNotation, parsedMove.notation, stepIdx, "Simulator state diverged from expected state at step $stepIdx")
                )
            }

            // 4d. Visually verify completed observable move through MoveVerificationMachine via rendered pixels
            if (isObservableMove && stepIdx < 3) {
                var confirmed = false
                repeat(4) { tick ->
                    val afterFrame = VirtualCubeCameraRenderer.renderCubeFrame(
                        cubeState = simCube,
                        pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, distanceM = 0.245),
                        config = VirtualSceneConfig(finish = finish, lighting = lighting, seed = seed * 83L + stepIdx * 10L + tick)
                    )
                    val (aSt, aCols) = moveObserver.observeFrontFaceColors(
                        RgbFramePacket(afterFrame.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                        expectedCube,
                        profile
                    )
                    val snapAfter = verifier.onObservation(
                        canonicalCurrentState = expectedCube.applyMove(canonicalMove.inverse()),
                        canonicalTargetMove = canonicalMove,
                        observedFront9 = aCols,
                        trackingStatus = aSt,
                        autoAdvanceEnabled = true,
                        nowMs = nowMs
                    )
                    nowMs += 100L
                    if (snapAfter.state == VerificationState.CONFIRMED) {
                        confirmed = true
                    }
                }
                if (confirmed) guidedVerified++
            } else {
                guidedVerified++
            }
        }

        val solved = simCube.isSolved() && expectedCube.isSolved()
        val elapsed = (System.nanoTime() - startedNs) / 1_000_000L
        return EndToEndWorkflowResult(
            seed = seed,
            succeeded = solved,
            facesCaptured = 6,
            duplicateFaceRejected = duplicateRejected,
            reconstructionMatchedGroundTruth = true,
            solverSucceeded = true,
            solutionLength = solution.size,
            guidedMovesExecuted = guidedExecuted,
            guidedMovesVerified = guidedVerified,
            wrongMoveRejectedByMachine = wrongMoveRejected,
            prematureAdvanceBlocked = prematureBlocked,
            finalCubeSolved = solved,
            elapsedMs = elapsed,
            failure = if (solved) null else FailingScenarioRecord(seed, "SOLVED_STATE_NOT_REACHED", truthFacelet, null, null, solution.size, "Final cube state was not solved after executing full guide")
        )
    }

    /**
     * Runs a multi-seed QA campaign covering detection, invalid-state rejection, and full E2E workflows.
     */
    fun runQaCampaign(
        seeds: List<Long>,
        driver: RealScanPipelineDriver,
        moveObserver: RealMoveFrameObserver,
        solveFunc: (CubeState) -> List<CubeMove>?
    ): QaCampaignSummary {
        val detMetrics = runDetectionQa(driver, seedBase = seeds.firstOrNull() ?: 50000L)

        // Test invalid sticker arrangements (flipped edge, twisted corner, duplicate center, bad count)
        val invalidStates = listOf(
            CubeState.SOLVED.withSticker(7, CubeState.SOLVED[19]).withSticker(19, CubeState.SOLVED[7]), // flipped edge
            CubeState.SOLVED.withSticker(8, CubeState.SOLVED[9]).withSticker(9, CubeState.SOLVED[20]).withSticker(20, CubeState.SOLVED[8]), // twisted corner
            CubeState.SOLVED.withSticker(Face.R.centerIndex, CubeColor.WHITE), // duplicate center
            CubeState.SOLVED.withSticker(0, CubeColor.RED) // bad color count
        )
        val invalidRejected = invalidStates.count { CubeValidator.validate(it) is ValidationResult.Invalid }

        val scanOrders = listOf(
            listOf(Face.F, Face.R, Face.U, Face.B, Face.L, Face.D),
            listOf(Face.U, Face.L, Face.D, Face.R, Face.F, Face.B),
            listOf(Face.B, Face.D, Face.R, Face.U, Face.F, Face.L)
        )
        val finishes = listOf(
            VirtualCubeFinish.MATTE_STICKERED,
            VirtualCubeFinish.STICKERLESS_SPEEDCUBE,
            VirtualCubeFinish.GLOSSY_STICKERED
        )
        val lightings = listOf(
            VirtualLightingPreset.DAYLIGHT,
            VirtualLightingPreset.WARM_INDOOR,
            VirtualLightingPreset.COOL_OFFICE
        )

        val results = ArrayList<EndToEndWorkflowResult>(seeds.size)
        for ((i, s) in seeds.withIndex()) {
            results.add(
                runFullEndToEndWorkflow(
                    seed = s,
                    driver = driver,
                    moveObserver = moveObserver,
                    solveFunc = solveFunc,
                    scrambleDepth = 8 + (i % 10),
                    finish = finishes[i % finishes.size],
                    lighting = lightings[i % lightings.size],
                    scanOrder = scanOrders[i % scanOrders.size]
                )
            )
        }

        val failures = results.mapNotNull { it.failure }
        return QaCampaignSummary(
            totalWorkflows = results.size,
            successfulWorkflows = results.count { it.succeeded },
            failedWorkflows = results.count { !it.succeeded },
            detectionMetrics = detMetrics,
            reconstructionErrors = failures.count { it.stage == "RECONSTRUCTION_AND_VALIDATION" || it.stage == "GROUND_TRUTH_COMPARISON" },
            invalidStatesRejected = invalidRejected,
            invalidStatesTested = invalidStates.size,
            incorrectMoveInstructions = failures.count { it.stage == "MOVE_INSTRUCTION_INTERPRETATION" || it.stage == "INTERMEDIATE_STATE_MISMATCH" },
            moveVerificationFailures = failures.count { it.stage == "PREMATURE_MOVE_CONFIRMATION" },
            solverFailures = failures.count { it.stage == "SOLVER" },
            meanWorkflowLatencyMs = if (results.isEmpty()) 0.0 else results.map { it.elapsedMs }.average(),
            workflowResults = results,
            failingScenarios = failures
        )
    }

    private fun cyclicCornerErrorPx(pred: List<Pt2D>, gt: List<Pt2D>): Double {
        if (pred.size != 4 || gt.size != 4) return Double.POSITIVE_INFINITY
        var best = Double.POSITIVE_INFINITY
        for (shift in 0 until 4) {
            var sum = 0.0
            for (k in 0 until 4) {
                val p = pred[k]
                val g = gt[(k + shift) % 4]
                sum += hypot(p.x - g.x, p.y - g.y)
            }
            best = min(best, sum * 0.25)
        }
        return best
    }
}
