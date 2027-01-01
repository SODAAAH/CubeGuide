package com.cubeguide.app.vision.tracking

import android.util.Log
import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.AdjacentFaceDirection
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.ObservedFaceReading
import com.cubeguide.app.vision.camera.NormPoint
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import com.cubeguide.app.vision.color.CalibratedColorProfile
import org.opencv.calib3d.Calib3d
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
import org.opencv.core.MatOfPoint2f
import org.opencv.core.MatOfPoint3f
import org.opencv.core.Point
import org.opencv.core.Point3
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.max
import kotlin.math.min

enum class TrackingStatus {
    LOCKED_6DOF,
    ACQUIRING,
    LOST_FALLBACK
}

data class CameraIntrinsics(
    val fx: Double,
    val fy: Double,
    val cx: Double,
    val cy: Double,
    val width: Int,
    val height: Int
) {
    /**
     * Scales raw sensor intrinsics cleanly to upright analysis image dimensions:
     * - Transposes (width, height) and (fx, fy) when sensor orientation (landscape) differs from
     *   upright analysis orientation (portrait) so pixels remain square (fx == fy).
     * - Uses uniform crop scaling (Camera2 center-crops 4:3 active array to 16:9 without stretching).
     */
    fun scaledTo(targetW: Int, targetH: Int): CameraIntrinsics {
        if (width <= 0 || height <= 0 || targetW <= 0 || targetH <= 0) return defaultFor(targetW, targetH)
        val rotated90 = (width > height) != (targetW > targetH)
        val srcW = if (rotated90) height.toDouble() else width.toDouble()
        val srcH = if (rotated90) width.toDouble() else height.toDouble()
        val srcFx = if (rotated90) fy else fx
        val srcFy = if (rotated90) fx else fy
        val uniformScale = max(targetW.toDouble() / srcW, targetH.toDouble() / srcH)
        val fUniform = 0.5 * (srcFx + srcFy) * uniformScale
        return CameraIntrinsics(
            fx = fUniform,
            fy = fUniform,
            cx = targetW * 0.5,
            cy = targetH * 0.5,
            width = targetW,
            height = targetH
        )
    }

    /**
     * Adjusts upright analysis-space intrinsics for a full-screen CameraX PreviewView displaying
     * the stream under `PreviewView.ScaleType.FILL_CENTER`, ensuring OpenGL 3D AR overlays project
     * pixel-for-pixel onto the physical Rubik's Cube across 20:9 / 16:9 / 4:3 screens.
     */
    fun forFillCenterPreview(previewWidth: Int, previewHeight: Int): CameraIntrinsics {
        if (previewWidth <= 0 || previewHeight <= 0 || width <= 0 || height <= 0) return this
        val bounds = PreviewToAnalysisMapper.visibleAnalysisBounds(previewWidth, previewHeight, width, height)
        val scaleX = previewWidth.toDouble() / bounds.widthPx
        val scaleY = previewHeight.toDouble() / bounds.heightPx
        return CameraIntrinsics(
            fx = fx * scaleX,
            fy = fy * scaleY,
            cx = (cx - bounds.leftPx) * scaleX,
            cy = (cy - bounds.topPx) * scaleY,
            width = previewWidth,
            height = previewHeight
        )
    }

    companion object {
        fun defaultFor(w: Int, h: Int): CameraIntrinsics {
            // Reasonable ~64° horizontal FOV approximation when LENS_INTRINSIC_CALIBRATION is absent
            val f = max(w, h) * 0.88
            return CameraIntrinsics(f, f, w * 0.5, h * 0.5, w, h)
        }
    }
}

data class TrackedCubePose(
    val status: TrackingStatus,
    val glModelViewMatrix: FloatArray,
    val glProjectionMatrix: FloatArray,
    val orientation24: CubeOrientation,
    val observedFrontColors: List<CubeColor>?,
    val reprojectionErrorPx: Double,
    val confidence: Float,
    val timestampMs: Long,
    val trackedQuadPreviewNorm: List<NormPoint>? = null,
    val orientationMatchScore: Int = 0,
    val secondaryObservedFaces: List<ObservedFaceReading> = emptyList(),
    val stepGeneration: Long = -1L
)

/**
 * Model-based 6-DoF computer vision tracker for a hand-held 57 mm Rubik's Cube:
 * - Adaptive ROI crop around prior locked quadrilateral (full search when acquiring).
 * - Closed-form planar pose via `Calib3d.solvePnPGeneric(..., SOLVEPNP_IPPE_SQUARE)` with
 *   temporal quaternion continuity rejecting planar flip ambiguity.
 * - Optional multi-face `Calib3d.SOLVEPNP_SQPNP` solver for 6-7 non-coplanar vertices.
 * - Speed-adaptive 1€ Filter smoothing on translation and SLERP quaternion.
 * - 24-Orientation sticker matching against expected state `S_t` with 3-frame hysteresis.
 * - Automatic loss detection (>250 ms without confident lock) so AR never shows a ghost arrow.
 */
class ArCubeTracker(
    private val neuralDetector: com.cubeguide.app.vision.hybrid.NeuralFaceKeypointDetector? = null,
    private val cubeBboxDetector: com.cubeguide.app.vision.hybrid.CubeBboxDetector? = null
) {

    private val nativeLock = Any()
    @Volatile private var isClosing = false
    private var matsReleased = false

    private val yuvConverter = CameraYuvConverter()
    private val poseFilter = OneEuroPoseFilter(minCutoffHz = 1.0, betaPos = 0.05, betaRot = 0.08)
    private val opticalFlowTracker = com.cubeguide.app.vision.hybrid.OpticalFlowCornerTracker()
    private val redetectScheduler = com.cubeguide.app.vision.hybrid.HybridRedetectionScheduler()
    private val stickerClusterLocator = FullFrameCubeLocator()
    private val gridVerifier = CubeScanPipeline()
    private var warpedFace: Mat? = null
    private var blurredFace: Mat? = null
    private val patchBytes = ByteArray(CubeScanPipeline.PATCH_SIZE * CubeScanPipeline.PATCH_SIZE * 3)
    private var rgbBytesScratch = ByteArray(0)

    private var lastOnnxRunMs: Long = 0L
    private var lastOnnxBox: com.cubeguide.app.vision.hybrid.CubeBboxDetection? = null
    private var lastOnnxBoxMs: Long = 0L
    private var lastOnnxLatencyMs: Double = -1.0
    private var lastConfidentStickers: Int = 0
    private var lastMaxGlare: Float = 0f

    fun markClosing() {
        isClosing = true
    }

    private var lastLockedMs: Long = 0L
    private var lastAnalyzedMs: Long = 0L
    private var lastLogMs: Long = 0L
    private var prevQuadBounds: Rect? = null
    private var prevRawCorners: List<Pt2D>? = null
    private var prevCenterColor: CubeColor? = null
    private var stableOrientation: CubeOrientation = CubeOrientation.IDENTITY
    private var candidateOrientation: CubeOrientation? = null
    private var candidateOrientationFrames: Int = 0
    private var lastModelView = FloatArray(16)
    private var lastProjection = FloatArray(16)

    @Volatile var previewWidth: Int = 0
    @Volatile var previewHeight: Int = 0

    fun updatePreviewViewport(width: Int, height: Int) {
        previewWidth = width
        previewHeight = height
    }

    // Standard 57 mm Rubik's Cube front-face 3D object points in the Z = 0 plane.
    // OpenCV SOLVEPNP_IPPE_SQUARE strictly requires Z = 0 (coplanar square centered at origin,
    // ordered TL, TR, BR, BL); after solving (R, t_plane), we shift to the cube center via
    // t_cube = t_plane - R * [0, 0, halfSize]^T so the cube center sits at (0,0,0) and the
    // front face sits at z = +halfSize (+28.5 mm toward camera).
    private var squareObjectPoints: MatOfPoint3f? = null

    private fun getOrCreateSquareObjectPoints(): MatOfPoint3f {
        return squareObjectPoints ?: run {
            val h = CUBE_HALF_SIZE_M
            MatOfPoint3f(
                Point3(-h,  h, 0.0), // TL
                Point3( h,  h, 0.0), // TR
                Point3( h, -h, 0.0), // BR
                Point3(-h, -h, 0.0)  // BL
            ).also { squareObjectPoints = it }
        }
    }

    fun reset(initialOrientation: CubeOrientation = CubeOrientation.IDENTITY) {
        poseFilter.reset()
        opticalFlowTracker.reset()
        redetectScheduler.reset()
        prevQuadBounds = null
        prevRawCorners = null
        prevCenterColor = null
        lastLockedMs = 0L
        stableOrientation = initialOrientation
        candidateOrientation = null
        candidateOrientationFrames = 0
    }

    fun processFrame(
        image: ImageProxy,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove? = null,
        targetIntervalMs: Long = 33L,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null,
        stepGeneration: Long = -1L
    ): TrackedCubePose? {
        if (isClosing) return null
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < targetIntervalMs) return null

        synchronized(nativeLock) {
            if (isClosing || matsReleased) return null
            return processFrameLocked(image, rawIntrinsics, expectedState, colorProfile, targetMove, nowMs, runtimeProfile, stepGeneration)
        }
    }

    private fun processFrameLocked(
        image: ImageProxy,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove?,
        nowMs: Long,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?,
        stepGeneration: Long
    ): TrackedCubePose? {
        lastAnalyzedMs = nowMs

        if (!OpenCvInitializer.ensureInitialized() || isClosing) {
            return lostPose(nowMs, stepGeneration)
        }

        val t0 = System.nanoTime()
        val step = if (image.width >= 960 || image.height >= 960) 2 else 1
        val rgb = yuvConverter.toUprightRgbMat(image, step = step) ?: return lostPose(nowMs, stepGeneration)
        return processRgbMatLocked(rgb, rawIntrinsics, expectedState, colorProfile, targetMove, nowMs, t0, runtimeProfile, stepGeneration)
    }

    internal fun processRgbMat(
        rgb: Mat,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove? = null,
        nowMs: Long = System.currentTimeMillis(),
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null,
        stepGeneration: Long = -1L
    ): TrackedCubePose {
        if (isClosing) return lostPose(nowMs, stepGeneration)
        synchronized(nativeLock) {
            if (isClosing || matsReleased || !OpenCvInitializer.ensureInitialized()) {
                return lostPose(nowMs, stepGeneration)
            }
            lastAnalyzedMs = nowMs
            return processRgbMatLocked(
                rgb = rgb,
                rawIntrinsics = rawIntrinsics,
                expectedState = expectedState,
                colorProfile = colorProfile,
                targetMove = targetMove,
                nowMs = nowMs,
                t0 = System.nanoTime(),
                runtimeProfile = runtimeProfile,
                stepGeneration = stepGeneration
            )
        }
    }

    private data class EvaluatedCandidateFace(
        val orderedPts: List<Pt2D>,
        val centroidX: Double,
        val centroidY: Double,
        val colors: List<CubeColor>,
        val isReliable: Boolean,
        val compositeScore: Double,
        val stateMatchCount: Int,
        val scoreCurrent: Int,
        val scoreNext: Int,
        val confidentStickers: Int,
        val maxGlare: Float
    )

    private fun processRgbMatLocked(
        rgb: Mat,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove?,
        nowMs: Long,
        t0: Long,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?,
        stepGeneration: Long
    ): TrackedCubePose {
        if (rgb.empty()) return lostPose(nowMs, stepGeneration)
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return lostPose(nowMs, stepGeneration)

        val intrinsics = rawIntrinsics?.scaledTo(w, h) ?: CameraIntrinsics.defaultFor(w, h)
        val previewIntrinsics = intrinsics.forFillCenterPreview(previewWidth, previewHeight)
        val expectedNextState = targetMove?.let { expectedState.applyMove(it) }

        val searchRect = prevQuadBounds?.let { b ->
            val padX = (b.width * 0.42).toInt().coerceAtLeast(32)
            val padY = (b.height * 0.42).toInt().coerceAtLeast(32)
            val x0 = (b.x - padX).coerceAtLeast(0)
            val y0 = (b.y - padY).coerceAtLeast(0)
            val x1 = (b.x + b.width + padX).coerceAtMost(w)
            val y1 = (b.y + b.height + padY).coerceAtMost(h)
            if (x1 - x0 >= 64 && y1 - y0 >= 64) Rect(x0, y0, x1 - x0, y1 - y0) else null
        } ?: Rect(0, 0, w, h)

        val rawCandidates = ArrayList<List<Pt2D>>(10)

        // Stage D: Continuous Pyramidal Lucas-Kanade Optical Flow corner tracking during Live Solving
        val flowResult = if (prevQuadBounds != null && opticalFlowTracker.hasTrack()) {
            opticalFlowTracker.track(rgb)
        } else {
            null
        }
        val frameAction = if (runtimeProfile != null) {
            redetectScheduler.decide(
                hasActiveFlowTrack = flowResult != null,
                flowConfidence = flowResult?.confidence ?: 0f,
                sceneChangedSignificantly = (flowResult?.meanDisplacementPx ?: 0.0) > 22.0,
                profile = runtimeProfile,
                nowMs = nowMs
            )
        } else {
            if (flowResult != null && flowResult.confidence >= 0.72f) {
                com.cubeguide.app.vision.hybrid.HybridFrameAction.TRACK_WITH_OPTICAL_FLOW
            } else {
                com.cubeguide.app.vision.hybrid.HybridFrameAction.RUN_FULL_REDETECTION
            }
        }

        if (frameAction == com.cubeguide.app.vision.hybrid.HybridFrameAction.TRACK_WITH_OPTICAL_FLOW && flowResult != null) {
            rawCandidates.add(flowResult.corners)
        } else {
            // Stage A: Cooldown-gated Stage-0 ONNX whole-cube ROI guide (when acquiring/lost & loaded)
            val effectiveRoiRect = if (prevQuadBounds == null &&
                runtimeProfile?.allowNeuralInference != false &&
                cubeBboxDetector?.status?.isModelLoaded == true
            ) {
                val activeBox = if ((nowMs - lastOnnxRunMs) >= ONNX_REDETECT_COOLDOWN_MS) {
                    val needed = w * h * 3
                    if (rgbBytesScratch.size < needed) rgbBytesScratch = ByteArray(needed)
                    rgb.get(0, 0, rgbBytesScratch)
                    val tOnnx = System.nanoTime()
                    val det = cubeBboxDetector.detect(
                        PatchRgb(w, h, rgbBytesScratch),
                        useZoom = true,
                        enableDistantRecovery = false
                    )
                    lastOnnxLatencyMs = (System.nanoTime() - tOnnx) / 1_000_000.0
                    lastOnnxRunMs = nowMs
                    lastOnnxBox = det
                    if (det != null) lastOnnxBoxMs = nowMs
                    det
                } else if (lastOnnxBox != null && (nowMs - lastOnnxBoxMs) <= ONNX_BOX_CACHE_TTL_MS) {
                    lastOnnxBox
                } else {
                    null
                }
                if (activeBox != null) {
                    val pr = com.cubeguide.app.vision.hybrid.CubeVisionPreprocess.expandToPixelRoi(
                        box = activeBox,
                        bounds = PixelRect(0, 0, w, h),
                        margin = ONNX_ROI_MARGIN
                    )
                    if (pr.width >= 64 && pr.height >= 64) Rect(pr.x, pr.y, pr.width, pr.height) else searchRect
                } else {
                    searchRect
                }
            } else {
                searchRect
            }

            // Stage B: Shared MobileNetV3-Small FP32 Face + 4-Corner Detection (ROI-guided for small cubes)
            val neuralFacesPts = ArrayList<List<Pt2D>>(3)
            if (runtimeProfile?.allowNeuralInference != false &&
                neuralDetector != null &&
                (neuralDetector.status.isModelLoaded ||
                    (neuralDetector as? com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector)?.ensureLoaded() == true)
            ) {
                val needed = w * h * 3
                if (rgbBytesScratch.size < needed) rgbBytesScratch = ByteArray(needed)
                rgb.get(0, 0, rgbBytesScratch)
                val fullPatch = PatchRgb(w, h, rgbBytesScratch)
                val mbv3 = neuralDetector as? com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
                val neuralFaces = if (mbv3 != null &&
                    (effectiveRoiRect.width < w * 0.7 || effectiveRoiRect.height < h * 0.7)
                ) {
                    mbv3.detectInRoi(
                        fullPatch,
                        PixelRect(effectiveRoiRect.x, effectiveRoiRect.y, effectiveRoiRect.width, effectiveRoiRect.height),
                        maxFaces = 3
                    ).ifEmpty { neuralDetector.detect(fullPatch, maxFaces = 3) }
                } else {
                    neuralDetector.detect(fullPatch, maxFaces = 3)
                }
                for (nf in neuralFaces) {
                    neuralFacesPts.add(nf.cornersPx)
                }
            }

            val roi = Mat(rgb, effectiveRoiRect)
            var foundAny = false
            try {
                val cvCands = CubeFaceAnalyzer.detectCandidateFaceQuads(
                    roiRgb = roi,
                    fullFrameArea = w.toDouble() * h.toDouble(),
                    maxCandidates = 4
                )
                for (c in cvCands) {
                    rawCandidates.add(c.corners.map { Pt2D(it.x + effectiveRoiRect.x, it.y + effectiveRoiRect.y) })
                    foundAny = true
                }
            } finally {
                roi.release()
            }
            // Add neural face quads as fallback/supplement after refined OpenCV/lattice quads
            rawCandidates.addAll(neuralFacesPts)
            val fullFrameRect = Rect(0, 0, w, h)
            if (!foundAny && effectiveRoiRect != fullFrameRect) {
                val fullRoi = Mat(rgb, fullFrameRect)
                try {
                    val fallbackCands = CubeFaceAnalyzer.detectCandidateFaceQuads(
                        roiRgb = fullRoi,
                        fullFrameArea = w.toDouble() * h.toDouble(),
                        maxCandidates = 6
                    )
                    for (c in fallbackCands) {
                        rawCandidates.add(c.corners)
                    }
                } finally {
                    fullRoi.release()
                }
            }

            if (flowResult != null) {
                rawCandidates.add(flowResult.corners)
            }
        }

        prevRawCorners?.let { prevPts ->
            val alreadyNear = rawCandidates.any { ProjectiveTransform.quadBoundsOverlapRatio(it, prevPts) > 0.80 }
            if (!alreadyNear) rawCandidates.add(prevPts)
        }

        if (rawCandidates.size <= 1 || prevQuadBounds == null) {
            val needed = w * h * 3
            if (rgbBytesScratch.size < needed) rgbBytesScratch = ByteArray(needed)
            rgb.get(0, 0, rgbBytesScratch)
            val framePatch = PatchRgb(w, h, rgbBytesScratch)
            val clusterCands = stickerClusterLocator.findCandidates(framePatch, PixelRect(0, 0, w, h), maxCandidates = 4)
            for (c in clusterCands) {
                rawCandidates.add(c.corners)
            }
        }

        val pSize = CubeScanPipeline.PATCH_SIZE
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(pSize - 1.0, 0.0),
            Point(pSize - 1.0, pSize - 1.0),
            Point(0.0, pSize - 1.0)
        )
        var bestOrderedPts: List<Pt2D>? = null
        var bestObservedColors: List<CubeColor>? = null
        var bestObservedConfident = false
        var bestCompositeScore = -1.0
        var bestStateMatchCount = 0
        var bestScoreCurrent = 0
        var bestScoreNext = 0
        var bestObsCodes = "-"
        val evaluatedFaces = ArrayList<EvaluatedCandidateFace>(6)

        val warped = warpedFace ?: Mat(pSize, pSize, CvType.CV_8UC3).also { warpedFace = it }
        val blurred = blurredFace ?: Mat(pSize, pSize, CvType.CV_8UC3).also { blurredFace = it }

        fun evaluateAndRecordCandidate(candRaw: List<Pt2D>, dst: MatOfPoint2f, checkNeighbors: Boolean) {
            if (isClosing || rgb.empty() || candRaw.size != 4) return
            // Only anchor corner ordering to prevRawCorners when the candidate significantly overlaps it;
            // avoids locking corner indices across a 180° whole-cube turnaround or large pan.
            val orderRef = prevRawCorners?.takeIf {
                ProjectiveTransform.quadBoundsOverlapRatio(candRaw, it) > 0.45
            }
            val ordered = ProjectiveTransform.orderQuadClockwise(candRaw, referencePrev = orderRef)
            val srcMat = MatOfPoint2f(*Array(4) { i -> Point(ordered[i].x, ordered[i].y) })
            val hMat = Imgproc.getPerspectiveTransform(srcMat, dst)
            Imgproc.warpPerspective(rgb, warped, hMat, Size(pSize.toDouble(), pSize.toDouble()))
            srcMat.release(); hMat.release()

            if (warped.empty()) return
            Imgproc.medianBlur(warped, blurred, 3)
            if (blurred.empty()) return
            blurred.get(0, 0, patchBytes)

            val quadGeo = QuadGeometry(ordered, ProjectiveTransform.isStrictlyConvexQuad(ordered), w, h)
            val eval = gridVerifier.evaluateCandidateStatic(quadGeo, PatchRgb(pSize, pSize, patchBytes))
            if (!eval.presenceOk || !eval.perspectiveUsable || !eval.grid.passed) return

            // Exposure-compensated, confidence-aware classification so glare/blur/partial occlusion
            // never fools MoveVerificationMachine into falsely advancing a move.
            val compensatedLabs = IlluminationCompensator.compensateFaceTiles(eval.labTiles)
            val calibratedClass = compensatedLabs.map { lab ->
                colorProfile.classifySingleWithMetrics(lab)
            }
            val colors = calibratedClass.map { it.first }
            val confidentStickers = calibratedClass.count { it.second <= 34.0 }
            val maxGlare = eval.glareRatios.maxOrNull() ?: 0f

            val currentMatch = CubeOrientation.matchVisibleFaces(
                expectedState = expectedState,
                observedFront9 = colors,
                preferredOrientation = stableOrientation
            )
            val scoreCurrent = currentMatch.primaryScore
            val scoreNext = expectedNextState?.let {
                CubeOrientation.matchVisibleFaces(it, colors, preferredOrientation = stableOrientation).primaryScore
            } ?: 0

            val strongKnownStateMatch =
                (scoreCurrent == 9 || scoreNext == 9) ||
                    ((scoreCurrent >= 8 || scoreNext >= 8) && confidentStickers >= 6 && maxGlare <= 0.72f)
            val isObservationReliable =
                strongKnownStateMatch ||
                    (eval.gate4Ok && confidentStickers >= 7) ||
                    (confidentStickers >= 8 && maxGlare <= 0.68f)

            var scoreNeighbor = 0
            if (checkNeighbors && max(scoreCurrent, scoreNext) < 7 && isObservationReliable) {
                for (m in CubeMove.ALL_18) {
                    if (m == targetMove) continue
                    val altScore = CubeOrientation.matchFrontFace(expectedState.applyMove(m), colors)
                        .firstOrNull()?.second ?: 0
                    if (altScore > scoreNeighbor) scoreNeighbor = altScore
                    if (scoreNeighbor == 9) break
                }
            }
            val stateMatch = max(max(scoreCurrent, scoreNext), scoreNeighbor)
            val edge0 = kotlin.math.hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
            val edge1 = kotlin.math.hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)
            val edge2 = kotlin.math.hypot(ordered[3].x - ordered[2].x, ordered[3].y - ordered[2].y)
            val edge3 = kotlin.math.hypot(ordered[0].x - ordered[3].x, ordered[0].y - ordered[3].y)
            val maxEdge = max(max(edge0, edge1), max(edge2, edge3)).coerceAtLeast(1.0)
            val minEdge = min(min(edge0, edge1), min(edge2, edge3))
            val squarenessBonus = (minEdge / maxEdge) * 4.0
            val composite = stateMatch * 10.0 + eval.grid.validBoundaries * 1.5 + squarenessBonus - eval.grid.meanCoreLabStd
            val cx = ordered.sumOf { it.x } * 0.25
            val cy = ordered.sumOf { it.y } * 0.25
            evaluatedFaces.add(
                EvaluatedCandidateFace(
                    orderedPts = ordered,
                    centroidX = cx,
                    centroidY = cy,
                    colors = colors,
                    isReliable = isObservationReliable,
                    compositeScore = composite,
                    stateMatchCount = stateMatch,
                    scoreCurrent = scoreCurrent,
                    scoreNext = scoreNext,
                    confidentStickers = confidentStickers,
                    maxGlare = maxGlare
                )
            )
            if (composite > bestCompositeScore) {
                bestCompositeScore = composite
                bestOrderedPts = ordered
                bestObservedColors = if (isObservationReliable) colors else null
                bestObservedConfident = isObservationReliable
                bestStateMatchCount = stateMatch
                bestScoreCurrent = scoreCurrent
                bestScoreNext = scoreNext
                bestObsCodes = colors.joinToString("") { it.name.first().toString() }
                lastConfidentStickers = confidentStickers
                lastMaxGlare = maxGlare
            }
        }

        try {
            for (candRaw in rawCandidates) {
                if (isClosing || rgb.empty()) break
                evaluateAndRecordCandidate(candRaw, dstMat, checkNeighbors = true)
            }
        } finally {
            dstMat.release()
        }

        if (bestOrderedPts == null || bestStateMatchCount < 4) {
            // Fast-pan / back-face turnaround recovery: if locked ROI missed the rotated cube, retry full-frame once
            val fullFrameRect = Rect(0, 0, w, h)
            if (prevQuadBounds != null && searchRect != fullFrameRect) {
                val retryCands = CubeFaceAnalyzer.detectCandidateFaceQuads(
                    roiRgb = rgb,
                    fullFrameArea = w.toDouble() * h.toDouble(),
                    maxCandidates = 6
                )
                val retryDst = MatOfPoint2f(
                    Point(0.0, 0.0), Point(pSize - 1.0, 0.0),
                    Point(pSize - 1.0, pSize - 1.0), Point(0.0, pSize - 1.0)
                )
                try {
                    for (rc in retryCands) {
                        if (isClosing || rgb.empty()) break
                        evaluateAndRecordCandidate(rc.corners, retryDst, checkNeighbors = false)
                    }
                } finally {
                    retryDst.release()
                }
            }
        }

        val primaryPts = bestOrderedPts
        if (primaryPts == null || bestStateMatchCount < 4) {
            val lostElapsed = nowMs - lastLockedMs
            if (lostElapsed > LOSS_TIMEOUT_MS) {
                prevQuadBounds = null
                prevRawCorners = null
                prevCenterColor = null
                opticalFlowTracker.reset()
                redetectScheduler.reset()
                poseFilter.reset()
                logTelemetry(nowMs, t0, "LOST", w, h, rawCandidates.size, bestStateMatchCount, Double.POSITIVE_INFINITY)
                return lostPose(nowMs, stepGeneration)
            }
            return TrackedCubePose(
                status = if (lastLockedMs > 0L) TrackingStatus.ACQUIRING else TrackingStatus.LOST_FALLBACK,
                glModelViewMatrix = lastModelView.copyOf(),
                glProjectionMatrix = lastProjection.copyOf(),
                orientation24 = stableOrientation,
                observedFrontColors = null,
                reprojectionErrorPx = Double.POSITIVE_INFINITY,
                confidence = 0.25f,
                timestampMs = nowMs,
                stepGeneration = stepGeneration
            )
        }

        // Evaluate PnP across top-ranked candidates so a loose cluster quad with slightly elevated
        // reprojection error never shadows a crisp square quad in the same frame!
        val rankedCandidates = evaluatedFaces
            .filter { it.stateMatchCount >= 4 }
            .sortedByDescending { it.compositeScore }

        var chosenFace: EvaluatedCandidateFace? = null
        var chosenPose: Triple<DoubleArray, Quat, Double>? = null
        var chosenFaceCenterChanged = false
        var fallbackCandidate: EvaluatedCandidateFace? = null
        var fallbackPose: Triple<DoubleArray, Quat, Double>? = null
        var fallbackCenterChanged = false
        var bestRejectedErr = Double.POSITIVE_INFINITY
        var bestRejectedZ = 0.0

        for (cand in rankedCandidates) {
            val candCenter = if (cand.isReliable) cand.colors[4] else null
            val candCenterChanged = candCenter != null && prevCenterColor != null && candCenter != prevCenterColor
            val priorForCand = if (candCenterChanged) null else poseFilter.lastQuaternion
            val candQuad = Array(4) { i -> Point(cand.orderedPts[i].x, cand.orderedPts[i].y) }
            val solved = solvePlanarIppeSquare(candQuad, intrinsics, priorForCand) ?: continue
            val (tVec, _, err) = solved
            if (tVec[2] !in 0.07..1.40) {
                if (err < bestRejectedErr) {
                    bestRejectedErr = err
                    bestRejectedZ = tVec[2]
                }
                continue
            }
            if (err <= 12.0) {
                chosenFace = cand
                chosenPose = solved
                chosenFaceCenterChanged = candCenterChanged
                break
            } else if (err <= 18.0 && cand.stateMatchCount >= 8 && fallbackPose == null) {
                fallbackCandidate = cand
                fallbackPose = solved
                fallbackCenterChanged = candCenterChanged
            } else if (err < bestRejectedErr) {
                bestRejectedErr = err
                bestRejectedZ = tVec[2]
            }
        }

        if (chosenFace == null && fallbackCandidate != null && fallbackPose != null) {
            chosenFace = fallbackCandidate
            chosenPose = fallbackPose
            chosenFaceCenterChanged = fallbackCenterChanged
        }

        if (chosenFace == null || chosenPose == null) {
            val tag = if (bestRejectedErr.isFinite()) {
                "PNP_REJECT(z=${"%.2f".format(bestRejectedZ)})"
            } else {
                "PNP_NULL"
            }
            logTelemetry(nowMs, t0, tag, w, h, rawCandidates.size, bestStateMatchCount, bestRejectedErr)
            return lostPose(nowMs, stepGeneration)
        }

        val selectedFace = chosenFace
        val selectedPts = selectedFace.orderedPts
        val selectedCx = selectedFace.centroidX
        val selectedCy = selectedFace.centroidY
        val selectedObservedColors = if (selectedFace.isReliable) selectedFace.colors else null
        val selectedCenterColor = selectedObservedColors?.getOrNull(4)
        bestObservedConfident = selectedFace.isReliable
        bestStateMatchCount = selectedFace.stateMatchCount
        bestScoreCurrent = selectedFace.scoreCurrent
        bestScoreNext = selectedFace.scoreNext
        bestObsCodes = selectedFace.colors.joinToString("") { it.name.first().toString() }
        lastConfidentStickers = selectedFace.confidentStickers
        lastMaxGlare = selectedFace.maxGlare

        // Extract optional non-overlapping secondary visible cube faces (zero extra inference!)
        // to disambiguate rotationally symmetric faces and F-turns vs whole-cube Z-rolls.
        val secondaryObservedFaces = ArrayList<ObservedFaceReading>(2)
        if (selectedCenterColor != null && evaluatedFaces.size > 1) {
            val usedDirs = HashSet<AdjacentFaceDirection>(2)
            val usedCenters = HashSet<CubeColor>(3).apply { add(selectedCenterColor) }
            for (cand in evaluatedFaces.sortedByDescending { it.compositeScore }) {
                if (secondaryObservedFaces.size >= 2) break
                if (!cand.isReliable) continue
                val secCenter = cand.colors[4]
                if (secCenter in usedCenters) continue
                if (ProjectiveTransform.quadBoundsOverlapRatio(cand.orderedPts, selectedPts) >= 0.25) continue
                val dx = cand.centroidX - selectedCx
                val dy = cand.centroidY - selectedCy
                val dir = if (abs(dx) >= abs(dy)) {
                    if (dx > 0.0) AdjacentFaceDirection.RIGHT else AdjacentFaceDirection.LEFT
                } else {
                    if (dy < 0.0) AdjacentFaceDirection.UP else AdjacentFaceDirection.DOWN
                }
                if (dir !in usedDirs) {
                    usedDirs.add(dir)
                    usedCenters.add(secCenter)
                    secondaryObservedFaces.add(ObservedFaceReading(cand.colors, dir))
                }
            }
        }

        // If the observed front face's center color switched (e.g. user rotated cube to expose back face),
        // reset stale optical flow and PnP quaternion prior so the new face reacquires cleanly without lag.
        if (chosenFaceCenterChanged) {
            opticalFlowTracker.reset()
            poseFilter.reset()
            candidateOrientation = null
            candidateOrientationFrames = 0
        }

        val fullQuad = Array(4) { i -> Point(selectedPts[i].x, selectedPts[i].y) }
        val (rawT, rawQ, reprojErr) = chosenPose

        // Only persist tracking bounds & seed optical flow AFTER PnP succeeds with low reprojection error
        val minX = fullQuad.minOf { it.x }.toInt().coerceIn(0, w - 1)
        val minY = fullQuad.minOf { it.y }.toInt().coerceIn(0, h - 1)
        val maxX = fullQuad.maxOf { it.x }.toInt().coerceIn(minX + 1, w)
        val maxY = fullQuad.maxOf { it.y }.toInt().coerceIn(minY + 1, h)
        prevQuadBounds = Rect(minX, minY, maxX - minX, maxY - minY)
        prevRawCorners = selectedPts
        if (selectedCenterColor != null) {
            prevCenterColor = selectedCenterColor
        }
        if (chosenFaceCenterChanged || frameAction == com.cubeguide.app.vision.hybrid.HybridFrameAction.RUN_FULL_REDETECTION || !opticalFlowTracker.hasTrack()) {
            opticalFlowTracker.seed(rgb, selectedPts)
        }

        val (smoothT, smoothQ) = poseFilter.filter(
            rawT[0], rawT[1], rawT[2],
            rawQ,
            nowMs / 1000.0
        )

        val mvGl = buildOpenGlModelView(smoothQ.toRotationMatrix3x3(), smoothT)
        val projGl = buildOpenGlProjection(previewIntrinsics, near = 0.02f, far = 4.0f)
        lastModelView = mvGl
        lastProjection = projGl
        lastLockedMs = nowMs

        val observedColors = selectedObservedColors
        var currentMatchScore = bestScoreCurrent
        if (bestObservedConfident && observedColors != null) {
            val multiCurrent = CubeOrientation.matchVisibleFaces(
                expectedState = expectedState,
                observedFront9 = observedColors,
                secondaryFaces = secondaryObservedFaces,
                preferredOrientation = stableOrientation
            )
            currentMatchScore = multiCurrent.primaryScore
            val multiNext = expectedNextState?.let {
                CubeOrientation.matchVisibleFaces(
                    expectedState = it,
                    observedFront9 = observedColors,
                    secondaryFaces = secondaryObservedFaces,
                    preferredOrientation = stableOrientation
                )
            }
            val nextScoreNow = multiNext?.primaryScore ?: 0
            bestScoreNext = max(bestScoreNext, nextScoreNow)

            // Guard: when the user executes a Front-face turn (F/F'/F2), S_{t+1} upright matches
            // while S_t rolled matches the same 9 front stickers; do not flip stableOrientation
            // to a rolled S_t orientation when S_{t+1} matches upright in stableOrientation!
            val remappedNow = targetMove?.let { stableOrientation.remapCanonicalMoveToView(it) }
            val nextMatchesUprightFrontTurn =
                remappedNow?.face == com.cubeguide.app.model.Face.F &&
                    secondaryObservedFaces.isEmpty() &&
                    expectedNextState != null &&
                    stableOrientation.applyToState(expectedNextState).faceStickers(com.cubeguide.app.model.Face.F)
                        .zip(observedColors).count { it.first == it.second } >= 8 &&
                    stableOrientation.applyToState(expectedState).faceStickers(com.cubeguide.app.model.Face.F)
                        .zip(observedColors).count { it.first == it.second } < 8

            if (!nextMatchesUprightFrontTurn && multiCurrent.isConfident && multiCurrent.totalScore >= (multiNext?.totalScore ?: 0)) {
                val matchedOri = multiCurrent.bestOrientation
                if (secondaryObservedFaces.isNotEmpty() && multiCurrent.totalScore >= 15) {
                    stableOrientation = matchedOri
                    candidateOrientation = matchedOri
                    candidateOrientationFrames = 2
                } else if (matchedOri.id == candidateOrientation?.id) {
                    candidateOrientationFrames++
                    if (candidateOrientationFrames >= 2) {
                        stableOrientation = matchedOri
                    }
                } else {
                    candidateOrientation = matchedOri
                    candidateOrientationFrames = 1
                }
            }
        }

        val previewNormQuad = selectedPts.map { pt ->
            PreviewToAnalysisMapper.mapAnalysisPointToPreview(pt.x, pt.y, previewWidth, previewHeight, w, h)
        }

        val conf = ((1.0 - reprojErr / 18.0).coerceIn(0.35, 1.0) *
            ((bestStateMatchCount) / 9.0).coerceIn(0.5, 1.0)).toFloat()

        logTelemetry(
            nowMs,
            t0,
            "LOCKED(z=${"%.2f".format(rawT[2])}m,obs=${if (observedColors != null) "OK" else "null"},sec=${secondaryObservedFaces.size},cs=$lastConfidentStickers,g=${"%.2f".format(lastMaxGlare)},tiles=$bestObsCodes,sc=$currentMatchScore,nx=$bestScoreNext)",
            w,
            h,
            rawCandidates.size,
            bestStateMatchCount,
            reprojErr
        )

        return TrackedCubePose(
            status = TrackingStatus.LOCKED_6DOF,
            glModelViewMatrix = mvGl,
            glProjectionMatrix = projGl,
            orientation24 = stableOrientation,
            observedFrontColors = observedColors,
            reprojectionErrorPx = reprojErr,
            confidence = conf,
            timestampMs = nowMs,
            trackedQuadPreviewNorm = previewNormQuad,
            orientationMatchScore = max(currentMatchScore, bestScoreNext),
            secondaryObservedFaces = secondaryObservedFaces,
            stepGeneration = stepGeneration
        )
    }

    private fun logTelemetry(
        nowMs: Long,
        t0Ns: Long,
        tag: String,
        w: Int,
        h: Int,
        cands: Int,
        match: Int,
        reproj: Double
    ) {
        if (nowMs - lastLogMs < 600L) return
        lastLogMs = nowMs
        val ms = (System.nanoTime() - t0Ns) / 1_000_000.0
        Log.i(
            "CubeGuideAr",
            "status=$tag ms=${"%.1f".format(ms)} onnx=${if (lastOnnxLatencyMs >= 0.0) "%.1f".format(lastOnnxLatencyMs) else "-"} frame=${w}x${h} pv=${previewWidth}x${previewHeight} " +
                "cands=$cands match=$match/9 reproj=${if (reproj.isFinite()) "%.2f".format(reproj) else "inf"} " +
                "ori=${stableOrientation.frontFace.code}/${stableOrientation.upFace.code}"
        )
    }

    /**
     * Closed-form planar pose via `SOLVEPNP_IPPE_SQUARE`, evaluating both candidate solutions
     * and selecting the one minimizing reprojection error + temporal quaternion discontinuity.
     */
    private fun solvePlanarIppeSquare(
        imageCorners: Array<Point>,
        intrinsics: CameraIntrinsics,
        priorQuat: Quat?
    ): Triple<DoubleArray, Quat, Double>? {
        val imgPts = MatOfPoint2f(*imageCorners)
        val camMat = Mat(3, 3, CvType.CV_64F).apply {
            put(
                0, 0,
                intrinsics.fx, 0.0, intrinsics.cx,
                0.0, intrinsics.fy, intrinsics.cy,
                0.0, 0.0, 1.0
            )
        }
        val distCoeffs = MatOfDouble(0.0, 0.0, 0.0, 0.0)
        val rvecs = ArrayList<Mat>()
        val tvecs = ArrayList<Mat>()
        val reprojErrors = Mat()

        try {
            val solutions = Calib3d.solvePnPGeneric(
                getOrCreateSquareObjectPoints(),
                imgPts,
                camMat,
                distCoeffs,
                rvecs,
                tvecs,
                false,
                Calib3d.SOLVEPNP_IPPE_SQUARE,
                Mat(),
                Mat(),
                reprojErrors
            )
            if (solutions <= 0 || rvecs.isEmpty()) return null

            var bestIdx = 0
            var bestScore = Double.POSITIVE_INFINITY
            var bestT = DoubleArray(3)
            var bestQ = Quat.IDENTITY
            var bestErr = Double.POSITIVE_INFINITY

            val rotMat = Mat(3, 3, CvType.CV_64F)
            val rArr = DoubleArray(9)
            val tArr = DoubleArray(3)

            for (i in 0 until rvecs.size) {
                tvecs[i].get(0, 0, tArr)
                if (tArr[2] <= 0.02) continue // behind camera
                Calib3d.Rodrigues(rvecs[i], rotMat)
                rotMat.get(0, 0, rArr)
                val q = Quat.fromRotationMatrix3x3(rArr)
                val err = if (reprojErrors.rows() > i) reprojErrors.get(i, 0)[0] else 1.0

                // Temporal quaternion continuity decisively eliminates IPPE planar flip ambiguity
                val flipPenalty = if (priorQuat != null) priorQuat.angularDistanceRad(q) * 4.5 else 0.0
                val score = err + flipPenalty
                if (score < bestScore) {
                    bestScore = score
                    bestIdx = i
                    // Shift origin from Z=0 front-face plane back to cube center (z = +h -> 0)
                    bestT = shiftFrontPlaneToCubeCenter(rArr, tArr, CUBE_HALF_SIZE_M)
                    bestQ = q
                    bestErr = err
                }
            }
            rotMat.release()
            val _unused = bestIdx
            return if (bestScore.isFinite()) Triple(bestT, bestQ, bestErr) else null
        } catch (_: Throwable) {
            return null
        } finally {
            imgPts.release()
            camMat.release()
            distCoeffs.release()
            rvecs.forEach { it.release() }
            tvecs.forEach { it.release() }
            reprojErrors.release()
        }
    }

    /**
     * Multi-face globally optimal non-coplanar pose solver (`SOLVEPNP_SQPNP`) for 6-7 visible cube
     * vertices when 2-3 faces are simultaneously visible.
     */
    fun solveMultiFaceSqPnp(
        objectPts3d: Array<Point3>,
        imagePts2d: Array<Point>,
        intrinsics: CameraIntrinsics
    ): Pair<DoubleArray, Quat>? {
        if (objectPts3d.size < 4 || objectPts3d.size != imagePts2d.size) return null
        val objMat = MatOfPoint3f(*objectPts3d)
        val imgMat = MatOfPoint2f(*imagePts2d)
        val camMat = Mat(3, 3, CvType.CV_64F).apply {
            put(
                0, 0,
                intrinsics.fx, 0.0, intrinsics.cx,
                0.0, intrinsics.fy, intrinsics.cy,
                0.0, 0.0, 1.0
            )
        }
        val dist = MatOfDouble(0.0, 0.0, 0.0, 0.0)
        val rvec = Mat()
        val tvec = Mat()
        val rotMat = Mat(3, 3, CvType.CV_64F)
        return try {
            val ok = Calib3d.solvePnP(objMat, imgMat, camMat, dist, rvec, tvec, false, Calib3d.SOLVEPNP_SQPNP)
            if (!ok) return null
            Calib3d.Rodrigues(rvec, rotMat)
            val rArr = DoubleArray(9)
            val tArr = DoubleArray(3)
            rotMat.get(0, 0, rArr)
            tvec.get(0, 0, tArr)
            tArr to Quat.fromRotationMatrix3x3(rArr)
        } catch (_: Throwable) {
            null
        } finally {
            objMat.release(); imgMat.release(); camMat.release(); dist.release()
            rvec.release(); tvec.release(); rotMat.release()
        }
    }

    private fun lostPose(nowMs: Long, stepGeneration: Long = -1L): TrackedCubePose = TrackedCubePose(
        status = TrackingStatus.LOST_FALLBACK,
        glModelViewMatrix = lastModelView.copyOf(),
        glProjectionMatrix = lastProjection.copyOf(),
        orientation24 = stableOrientation,
        observedFrontColors = null,
        reprojectionErrorPx = Double.POSITIVE_INFINITY,
        confidence = 0f,
        timestampMs = nowMs,
        stepGeneration = stepGeneration
    )

    fun release() {
        isClosing = true
        synchronized(nativeLock) {
            if (matsReleased) return
            matsReleased = true
            opticalFlowTracker.release()
            yuvConverter.release()
            warpedFace?.release()
            warpedFace = null
            blurredFace?.release()
            blurredFace = null
            squareObjectPoints?.release()
            squareObjectPoints = null
            rgbBytesScratch = ByteArray(0)
        }
    }

    companion object {
        private const val LOSS_TIMEOUT_MS = 280L
        private const val ONNX_REDETECT_COOLDOWN_MS = 350L
        private const val ONNX_BOX_CACHE_TTL_MS = 450L
        private const val ONNX_ROI_MARGIN = 1.45
        internal const val CUBE_HALF_SIZE_M = 0.0285 // half of 57 mm physical cube

        /**
         * Shifts an IPPE_SQUARE planar translation (`Z = 0` on the front face) into the 3D cube's
         * volumetric center coordinate frame where the front face sits at `z_local = +halfSizeM`:
         *   `t_cube = t_plane - R * [0, 0, halfSizeM]^T`
         */
        internal fun shiftFrontPlaneToCubeCenter(
            r3x3: DoubleArray,
            tPlane: DoubleArray,
            halfSizeM: Double = CUBE_HALF_SIZE_M
        ): DoubleArray = doubleArrayOf(
            tPlane[0] - r3x3[2] * halfSizeM,
            tPlane[1] - r3x3[5] * halfSizeM,
            tPlane[2] - r3x3[8] * halfSizeM
        )

        /**
         * Converts OpenCV camera-frame rigid transform (X right, Y down, Z forward)
         * to OpenGL column-major ModelView matrix (X right, Y up, Z backward).
         */
        internal fun buildOpenGlModelView(r3x3: DoubleArray, t: DoubleArray): FloatArray {
            // Pre-multiply by diag(1, -1, -1) to flip Y and Z axes into OpenGL camera space
            val m = FloatArray(16)
            // Column 0
            m[0] = r3x3[0].toFloat()
            m[1] = -r3x3[3].toFloat()
            m[2] = -r3x3[6].toFloat()
            m[3] = 0f
            // Column 1
            m[4] = r3x3[1].toFloat()
            m[5] = -r3x3[4].toFloat()
            m[6] = -r3x3[7].toFloat()
            m[7] = 0f
            // Column 2
            m[8] = r3x3[2].toFloat()
            m[9] = -r3x3[5].toFloat()
            m[10] = -r3x3[8].toFloat()
            m[11] = 0f
            // Column 3 (translation)
            m[12] = t[0].toFloat()
            m[13] = -t[1].toFloat()
            m[14] = -t[2].toFloat()
            m[15] = 1f
            return m
        }

        /**
         * Builds an OpenGL column-major perspective projection matrix matching pinhole camera intrinsics K.
         */
        internal fun buildOpenGlProjection(k: CameraIntrinsics, near: Float, far: Float): FloatArray {
            val w = k.width.toFloat().coerceAtLeast(1f)
            val h = k.height.toFloat().coerceAtLeast(1f)
            val fx = k.fx.toFloat()
            val fy = k.fy.toFloat()
            val cx = k.cx.toFloat()
            val cy = k.cy.toFloat()

            val m = FloatArray(16)
            m[0] = 2f * fx / w
            m[5] = 2f * fy / h
            m[8] = 1f - 2f * cx / w
            m[9] = 2f * cy / h - 1f
            m[10] = -(far + near) / (far - near)
            m[11] = -1f
            m[14] = -(2f * far * near) / (far - near)
            return m
        }
    }
}
