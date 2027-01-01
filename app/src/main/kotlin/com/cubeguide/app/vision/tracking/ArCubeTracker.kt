package com.cubeguide.app.vision.tracking

import android.util.Log
import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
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
    val orientationMatchScore: Int = 0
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
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null
    ): TrackedCubePose? {
        if (isClosing) return null
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < targetIntervalMs) return null

        synchronized(nativeLock) {
            if (isClosing || matsReleased) return null
            return processFrameLocked(image, rawIntrinsics, expectedState, colorProfile, targetMove, nowMs, runtimeProfile)
        }
    }

    private fun processFrameLocked(
        image: ImageProxy,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove?,
        nowMs: Long,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?
    ): TrackedCubePose? {
        lastAnalyzedMs = nowMs

        if (!OpenCvInitializer.ensureInitialized() || isClosing) {
            return lostPose(nowMs)
        }

        val t0 = System.nanoTime()
        val step = if (image.width >= 960 || image.height >= 960) 2 else 1
        val rgb = yuvConverter.toUprightRgbMat(image, step = step) ?: return lostPose(nowMs)
        return processRgbMatLocked(rgb, rawIntrinsics, expectedState, colorProfile, targetMove, nowMs, t0, runtimeProfile)
    }

    internal fun processRgbMat(
        rgb: Mat,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove? = null,
        nowMs: Long = System.currentTimeMillis(),
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null
    ): TrackedCubePose {
        if (isClosing) return lostPose(nowMs)
        synchronized(nativeLock) {
            if (isClosing || matsReleased || !OpenCvInitializer.ensureInitialized()) {
                return lostPose(nowMs)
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
                runtimeProfile = runtimeProfile
            )
        }
    }

    private fun processRgbMatLocked(
        rgb: Mat,
        rawIntrinsics: CameraIntrinsics?,
        expectedState: CubeState,
        colorProfile: CalibratedColorProfile,
        targetMove: CubeMove?,
        nowMs: Long,
        t0: Long,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?
    ): TrackedCubePose {
        if (rgb.empty()) return lostPose(nowMs)
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return lostPose(nowMs)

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
        var bestRanked: List<Pair<CubeOrientation, Int>>? = null
        var bestCompositeScore = -1.0
        var bestStateMatchCount = 0
        var bestScoreCurrent = 0
        var bestScoreNext = 0
        var bestObsCodes = "-"

        val warped = warpedFace ?: Mat(pSize, pSize, CvType.CV_8UC3).also { warpedFace = it }
        val blurred = blurredFace ?: Mat(pSize, pSize, CvType.CV_8UC3).also { blurredFace = it }

        try {
            for (candRaw in rawCandidates) {
                if (isClosing || rgb.empty()) break
                val ordered = ProjectiveTransform.orderQuadClockwise(candRaw, referencePrev = prevRawCorners)
                val srcMat = MatOfPoint2f(*Array(4) { i -> Point(ordered[i].x, ordered[i].y) })
                val hMat = Imgproc.getPerspectiveTransform(srcMat, dstMat)
                Imgproc.warpPerspective(rgb, warped, hMat, Size(pSize.toDouble(), pSize.toDouble()))
                srcMat.release(); hMat.release()

                if (warped.empty()) continue
                Imgproc.medianBlur(warped, blurred, 3)
                if (blurred.empty()) continue
                blurred.get(0, 0, patchBytes)

                val quadGeo = QuadGeometry(ordered, ProjectiveTransform.isStrictlyConvexQuad(ordered), w, h)
                val eval = gridVerifier.evaluateCandidateStatic(quadGeo, PatchRgb(pSize, pSize, patchBytes))
                if (!eval.presenceOk || !eval.perspectiveUsable || !eval.grid.passed) continue

                // Use exposure-compensated, confidence-aware classification so glare/blur/partial occlusion
                // NEVER fools MoveVerificationMachine into falsely advancing a move!
                val compensatedLabs = IlluminationCompensator.compensateFaceTiles(eval.labTiles)
                val calibratedClass = compensatedLabs.map { lab ->
                    colorProfile.classifySingleWithMetrics(lab)
                }
                val colors = calibratedClass.map { it.first }
                val confidentStickers = calibratedClass.count { it.second <= 28.0 }
                val maxGlare = eval.glareRatios.maxOrNull() ?: 0f

                val rankedCurrent = CubeOrientation.matchFrontFace(expectedState, colors)
                val scoreCurrent = rankedCurrent.firstOrNull()?.second ?: 0
                val scoreNext = expectedNextState?.let {
                    CubeOrientation.matchFrontFace(it, colors).firstOrNull()?.second ?: 0
                } ?: 0

                // An exact 9/9 match against the known S_t or S_{t+1} cannot arise from glare/noise;
                // never discard it as obs=null (which previously stalled auto-advance on glossy cubes).
                val exactKnownStateMatch = (scoreCurrent == 9 || scoreNext == 9)
                val isObservationReliable =
                    exactKnownStateMatch ||
                        (eval.gate4Ok && confidentStickers >= 7) ||
                        (confidentStickers >= 8 && maxGlare <= 0.65f)

                // Also recognize 1-move wrong turns so MoveVerificationMachine can diagnose recovery cleanly
                var scoreNeighbor = 0
                if (max(scoreCurrent, scoreNext) < 7 && isObservationReliable) {
                    for (m in CubeMove.ALL_18) {
                        if (m == targetMove) continue
                        val altScore = CubeOrientation.matchFrontFace(expectedState.applyMove(m), colors)
                            .firstOrNull()?.second ?: 0
                        if (altScore > scoreNeighbor) scoreNeighbor = altScore
                        if (scoreNeighbor == 9) break
                    }
                }
                val stateMatch = max(max(scoreCurrent, scoreNext), scoreNeighbor)
                val composite = stateMatch * 10.0 + eval.grid.validBoundaries * 1.5 - eval.grid.meanCoreLabStd

                if (composite > bestCompositeScore) {
                    bestCompositeScore = composite
                    bestOrderedPts = ordered
                    bestObservedColors = if (isObservationReliable) colors else null
                    bestObservedConfident = isObservationReliable
                    bestRanked = rankedCurrent
                    bestStateMatchCount = stateMatch
                    bestScoreCurrent = scoreCurrent
                    bestScoreNext = scoreNext
                    bestObsCodes = colors.joinToString("") { it.name.first().toString() }
                    lastConfidentStickers = confidentStickers
                    lastMaxGlare = maxGlare
                }
            }
        } finally {
            dstMat.release()
        }

        if (bestOrderedPts == null || bestStateMatchCount < 4) {
            // Fast-pan recovery: if locked ROI search missed the translated cube, retry full-frame once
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
                        val ordered = ProjectiveTransform.orderQuadClockwise(rc.corners, referencePrev = prevRawCorners)
                        val srcMat = MatOfPoint2f(*Array(4) { i -> Point(ordered[i].x, ordered[i].y) })
                        val hMat = Imgproc.getPerspectiveTransform(srcMat, retryDst)
                        Imgproc.warpPerspective(rgb, warped, hMat, Size(pSize.toDouble(), pSize.toDouble()))
                        srcMat.release(); hMat.release()
                        if (warped.empty()) continue
                        Imgproc.medianBlur(warped, blurred, 3)
                        if (blurred.empty()) continue
                        blurred.get(0, 0, patchBytes)
                        val quadGeo = QuadGeometry(ordered, ProjectiveTransform.isStrictlyConvexQuad(ordered), w, h)
                        val eval = gridVerifier.evaluateCandidateStatic(quadGeo, PatchRgb(pSize, pSize, patchBytes))
                        if (!eval.presenceOk || !eval.perspectiveUsable || !eval.grid.passed) continue
                        val compensatedLabs = IlluminationCompensator.compensateFaceTiles(eval.labTiles)
                        val calibratedClass = compensatedLabs.map { lab -> colorProfile.classifySingleWithMetrics(lab) }
                        val colors = calibratedClass.map { it.first }
                        val confidentStickers = calibratedClass.count { it.second <= 28.0 }
                        val maxGlare = eval.glareRatios.maxOrNull() ?: 0f
                        val rankedCurrent = CubeOrientation.matchFrontFace(expectedState, colors)
                        val scoreCurrent = rankedCurrent.firstOrNull()?.second ?: 0
                        val scoreNext = expectedNextState?.let {
                            CubeOrientation.matchFrontFace(it, colors).firstOrNull()?.second ?: 0
                        } ?: 0
                        val exactKnown = (scoreCurrent == 9 || scoreNext == 9)
                        val reliable = exactKnown || (eval.gate4Ok && confidentStickers >= 7) || (confidentStickers >= 8 && maxGlare <= 0.65f)
                        val stateMatch = max(scoreCurrent, scoreNext)
                        val composite = stateMatch * 10.0 + eval.grid.validBoundaries * 1.5 - eval.grid.meanCoreLabStd
                        if (composite > bestCompositeScore) {
                            bestCompositeScore = composite
                            bestOrderedPts = ordered
                            bestObservedColors = if (reliable) colors else null
                            bestObservedConfident = reliable
                            bestRanked = rankedCurrent
                            bestStateMatchCount = stateMatch
                            bestScoreCurrent = scoreCurrent
                            bestScoreNext = scoreNext
                            bestObsCodes = colors.joinToString("") { it.name.first().toString() }
                            lastConfidentStickers = confidentStickers
                            lastMaxGlare = maxGlare
                        }
                    }
                } finally {
                    retryDst.release()
                }
            }
        }

        if (bestOrderedPts == null || bestStateMatchCount < 4) {
            val lostElapsed = nowMs - lastLockedMs
            if (lostElapsed > LOSS_TIMEOUT_MS) {
                prevQuadBounds = null
                prevRawCorners = null
                opticalFlowTracker.reset()
                redetectScheduler.reset()
                poseFilter.reset()
                logTelemetry(nowMs, t0, "LOST", w, h, rawCandidates.size, bestStateMatchCount, Double.POSITIVE_INFINITY)
                return lostPose(nowMs)
            }
            return TrackedCubePose(
                status = if (lastLockedMs > 0L) TrackingStatus.ACQUIRING else TrackingStatus.LOST_FALLBACK,
                glModelViewMatrix = lastModelView.copyOf(),
                glProjectionMatrix = lastProjection.copyOf(),
                orientation24 = stableOrientation,
                observedFrontColors = null,
                reprojectionErrorPx = Double.POSITIVE_INFINITY,
                confidence = 0.25f,
                timestampMs = nowMs
            )
        }

        val fullQuad = Array(4) { i -> Point(bestOrderedPts[i].x, bestOrderedPts[i].y) }
        val poseResult = solvePlanarIppeSquare(fullQuad, intrinsics, poseFilter.lastQuaternion)
        if (poseResult == null) {
            logTelemetry(nowMs, t0, "PNP_NULL", w, h, rawCandidates.size, bestStateMatchCount, Double.POSITIVE_INFINITY)
            return lostPose(nowMs)
        }

        val (rawT, rawQ, reprojErr) = poseResult
        if (reprojErr > 12.0 || rawT[2] !in 0.07..1.40) {
            logTelemetry(nowMs, t0, "PNP_REJECT(z=${"%.2f".format(rawT[2])})", w, h, rawCandidates.size, bestStateMatchCount, reprojErr)
            return lostPose(nowMs)
        }

        // Only persist tracking bounds & seed optical flow AFTER PnP succeeds with low reprojection error
        val minX = fullQuad.minOf { it.x }.toInt().coerceIn(0, w - 1)
        val minY = fullQuad.minOf { it.y }.toInt().coerceIn(0, h - 1)
        val maxX = fullQuad.maxOf { it.x }.toInt().coerceIn(minX + 1, w)
        val maxY = fullQuad.maxOf { it.y }.toInt().coerceIn(minY + 1, h)
        prevQuadBounds = Rect(minX, minY, maxX - minX, maxY - minY)
        prevRawCorners = bestOrderedPts
        if (frameAction == com.cubeguide.app.vision.hybrid.HybridFrameAction.RUN_FULL_REDETECTION || !opticalFlowTracker.hasTrack()) {
            opticalFlowTracker.seed(rgb, bestOrderedPts)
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

        val observedColors = bestObservedColors
        val ranked = bestRanked ?: emptyList()
        val bestMatch = ranked.firstOrNull()
        val secondMatch = ranked.getOrNull(1)
        if (bestObservedConfident && bestMatch != null && bestMatch.second >= 7 &&
            (secondMatch == null || bestMatch.second > secondMatch.second)
        ) {
            if (bestMatch.first.id == candidateOrientation?.id) {
                candidateOrientationFrames++
                if (candidateOrientationFrames >= 2) {
                    stableOrientation = bestMatch.first
                }
            } else {
                candidateOrientation = bestMatch.first
                candidateOrientationFrames = 1
            }
        }

        val previewNormQuad = bestOrderedPts.map { pt ->
            PreviewToAnalysisMapper.mapAnalysisPointToPreview(pt.x, pt.y, previewWidth, previewHeight, w, h)
        }

        val conf = ((1.0 - reprojErr / 12.0).coerceIn(0.35, 1.0) *
            ((bestStateMatchCount) / 9.0).coerceIn(0.5, 1.0)).toFloat()

        logTelemetry(
            nowMs,
            t0,
            "LOCKED(z=${"%.2f".format(rawT[2])}m,obs=${if (observedColors != null) "OK" else "null"},cs=$lastConfidentStickers,g=${"%.2f".format(lastMaxGlare)},tiles=$bestObsCodes,sc=$bestScoreCurrent,nx=$bestScoreNext)",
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
            orientationMatchScore = max(bestMatch?.second ?: 0, bestScoreNext)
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

    private fun lostPose(nowMs: Long): TrackedCubePose = TrackedCubePose(
        status = TrackingStatus.LOST_FALLBACK,
        glModelViewMatrix = lastModelView.copyOf(),
        glProjectionMatrix = lastProjection.copyOf(),
        orientation24 = stableOrientation,
        observedFrontColors = null,
        reprojectionErrorPx = Double.POSITIVE_INFINITY,
        confidence = 0f,
        timestampMs = nowMs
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
