package com.cubeguide.app.vision.tracking

import android.util.Log
import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import com.cubeguide.app.vision.camera.VisibleAnalysisBounds
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.ColorCalibrationConfig
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfInt
import org.opencv.core.MatOfPoint
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Rect
import org.opencv.core.Size
import org.opencv.imgproc.Imgproc
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Full-Frame Automatic OpenCV Rubik's Cube Analyzer & Tracker feeding CubeScanPipeline.
 *
 * Architectural guarantees:
 * - ZERO fixed reticle / center-box dependency: searches the ENTIRE visible camera viewport.
 * - Multi-cue & multi-scale OpenCV candidate extraction (luminance Canny + RGB/HSV-saturation Canny
 *   + adaptive Gaussian threshold + RETR_LIST nested contours + 3x3 sticker-cluster lattice grouping)
 *   detects stickered and stickerless cubes at any position, rotation, tilt, or readable distance.
 * - Two-tier adaptive tracking via FullFrameQuadTracker: fast motion-compensated ROI when locked,
 *   immediate automatic fallback to full-frame search on miss or periodic refresh.
 * - Synchronizes detected quad coordinates to PreviewView via PreviewToAnalysisMapper so the
 *   dynamic overlay polygon hugs the physical cube under FILL_CENTER scaling.
 * - Live camera frame analysis requires OpenCV initialization (`OpenCvInitializer.ensureInitialized()`);
 *   if OpenCV is unavailable, `analyzeFrame` returns `null`. `FullFrameCubeLocator` provides
 *   pure-Kotlin clustering/convex-hull helpers and enables headless JVM CV tests.
 */
class CubeFaceAnalyzer(
    autoHoldMs: Long = 460L,
    colorConfig: ColorCalibrationConfig = ColorCalibrationConfig(),
    private val orderIndependentMode: Boolean = true,
    private val neuralDetector: com.cubeguide.app.vision.hybrid.NeuralFaceKeypointDetector? = null,
    private val cubeBboxDetector: com.cubeguide.app.vision.hybrid.CubeBboxDetector? = null
) {
    private val yuvConverter = CameraYuvConverter()
    private val pipeline = CubeScanPipeline(autoHoldMs = autoHoldMs, colorConfig = colorConfig)
    private val tracker = FullFrameQuadTracker()
    private val opticalFlowTracker = com.cubeguide.app.vision.hybrid.OpticalFlowCornerTracker()
    private val redetectScheduler = com.cubeguide.app.vision.hybrid.HybridRedetectionScheduler()
    private val kotlinFallbackLocator = FullFrameCubeLocator()

    private val nativeLock = Any()
    @Volatile private var isClosing = false
    private var matsReleased = false

    private var warpedPatch: Mat? = null
    private var blurredPatch: Mat? = null
    private var fullFrameRgbScratch = ByteArray(0)

    fun markClosing() {
        isClosing = true
    }

    private var lastAnalyzedMs: Long = 0L
    private var lastLogMs: Long = 0L
    private var lastLoggedState: ScannerState? = null
    private var lastOnnxRunMs: Long = 0L
    private var lastOnnxBox: com.cubeguide.app.vision.hybrid.CubeBboxDetection? = null
    private var lastOnnxBoxMs: Long = 0L
    private var lastOnnxLatencyMs: Double = -1.0

    @Volatile var previewWidth: Int = 0
    @Volatile var previewHeight: Int = 0

    fun updatePreviewViewport(width: Int, height: Int) {
        previewWidth = width
        previewHeight = height
    }

    fun setTargetFace(face: Face, requireTransitionFromPrevious: Boolean = false) {
        pipeline.setTargetFace(face, requireTransitionFromPrevious, System.currentTimeMillis())
    }

    fun removeCapturedFace(face: Face) {
        pipeline.removeCapturedFace(face)
    }

    fun restoreRegistry(records: Collection<RegisteredFaceRecord>, rescanSlotId: Int? = null) {
        pipeline.registry.restoreRecords(records, rescanSlotId)
    }

    fun observedAdjacencies(): List<ObservedFaceAdjacency> = pipeline.registry.allAdjacencies()

    fun beginSingleFaceRescan(slotId: Int) {
        pipeline.beginSingleFaceRescan(slotId)
    }

    fun cancelSingleFaceRescan() {
        pipeline.cancelSingleFaceRescan()
    }

    fun removeRegisteredFace(slotId: Int) {
        pipeline.removeRegisteredFace(slotId)
    }

    fun removeLastRegisteredFace(): Int? {
        return pipeline.removeLastRegisteredFace()
    }

    fun registeredFaces(): List<RegisteredFaceRecord> = pipeline.registry.allRecords()

    fun reconstructCompleteCube(): CubeReconstructionResult? = pipeline.reconstructRegisteredCube()

    fun resetHold() {
        tracker.reset()
        pipeline.resetAll()
    }

    fun validateManualCapture(feedback: ScanFrameFeedback?): ManualCaptureDecision {
        return if (orderIndependentMode) {
            pipeline.validateOrderIndependentManualCapture(System.currentTimeMillis())
        } else {
            pipeline.validateManualCapture(feedback, System.currentTimeMillis())
        }
    }

    fun analyzeFrame(
        image: ImageProxy,
        minIntervalMs: Long = 45L,
        maxCandidates: Int = 6,
        enableMultiScaleHalfPass: Boolean = true,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null
    ): ScanFrameFeedback? {
        if (isClosing) return null
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < minIntervalMs) return null

        synchronized(nativeLock) {
            if (isClosing || matsReleased) return null
            return analyzeFrameLocked(image, nowMs, maxCandidates, enableMultiScaleHalfPass, runtimeProfile)
        }
    }

    private fun analyzeFrameLocked(
        image: ImageProxy,
        nowMs: Long,
        maxCandidates: Int,
        enableMultiScaleHalfPass: Boolean,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?
    ): ScanFrameFeedback? {
        lastAnalyzedMs = nowMs

        val t0 = System.nanoTime()
        val openCvReady = OpenCvInitializer.ensureInitialized()
        if (!openCvReady || isClosing) return null

        val step = if (image.width >= 1000 || image.height >= 1000) 2 else 1
        val rgb = yuvConverter.toUprightRgbMat(image, step = step) ?: return null
        return analyzeRgbMatLocked(rgb, nowMs, t0, maxCandidates, enableMultiScaleHalfPass, runtimeProfile)
    }

    internal fun analyzeRgbMat(
        rgb: Mat,
        nowMs: Long = System.currentTimeMillis(),
        maxCandidates: Int = 6,
        enableMultiScaleHalfPass: Boolean = true,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile? = null
    ): ScanFrameFeedback? {
        if (isClosing) return null
        synchronized(nativeLock) {
            if (isClosing || matsReleased) return null
            if (!OpenCvInitializer.ensureInitialized()) return null
            lastAnalyzedMs = nowMs
            return analyzeRgbMatLocked(
                rgb = rgb,
                nowMs = nowMs,
                t0 = System.nanoTime(),
                maxCandidates = maxCandidates,
                enableMultiScaleHalfPass = enableMultiScaleHalfPass,
                runtimeProfile = runtimeProfile
            )
        }
    }

    private fun analyzeRgbMatLocked(
        rgb: Mat,
        nowMs: Long,
        t0: Long,
        maxCandidates: Int,
        enableMultiScaleHalfPass: Boolean,
        runtimeProfile: com.cubeguide.app.system.AdaptiveRuntimeProfile?
    ): ScanFrameFeedback? {
        if (rgb.empty()) return null
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return null

        val pW = previewWidth
        val pH = previewHeight
        val visibleBounds: VisibleAnalysisBounds? = if (pW > 0 && pH > 0) {
            PreviewToAnalysisMapper.visibleAnalysisBounds(pW, pH, w, h)
        } else {
            null
        }
        val fullVisibleRect = visibleBounds?.toPixelRect(w, h) ?: PixelRect(0, 0, w, h)

        val plan = tracker.nextSearchPlan(w, h, visibleBounds, nowMs)
        var usedRoi = !plan.isFullFrame

        // Stage D: Continuous Pyramidal Lucas-Kanade Optical Flow corner tracking between periodic redetections
        val flowResult = if (usedRoi && opticalFlowTracker.hasTrack()) {
            opticalFlowTracker.track(rgb)
        } else {
            null
        }
        val flowAction = if (runtimeProfile != null) {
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

        var rawQuads = if (flowAction == com.cubeguide.app.vision.hybrid.HybridFrameAction.TRACK_WITH_OPTICAL_FLOW && flowResult != null) {
            listOf(
                RawQuadCandidate(
                    corners = flowResult.corners,
                    priorScore = flowResult.confidence.toDouble(),
                    source = "optical-flow-lk"
                )
            )
        } else {
            val neuralQuads = if (runtimeProfile?.allowNeuralInference != false &&
                neuralDetector != null &&
                (neuralDetector.status.isModelLoaded ||
                    (neuralDetector as? com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector)?.ensureLoaded() == true)
            ) {
                val needed = w * h * 3
                if (fullFrameRgbScratch.size < needed) fullFrameRgbScratch = ByteArray(needed)
                rgb.get(0, 0, fullFrameRgbScratch)
                neuralDetector.detect(PatchRgb(w, h, fullFrameRgbScratch), maxFaces = 3).map { nf ->
                    RawQuadCandidate(
                        corners = nf.cornersPx,
                        priorScore = (nf.faceConfidence * nf.landmarkConfidence * (1f - nf.occlusionScore)).toDouble(),
                        source = "mbv3-fp32-keypoints"
                    )
                }
            } else {
                emptyList()
            }
            var onnxUsed = false
            val effectiveSearchRect = if (!usedRoi &&
                runtimeProfile?.allowNeuralInference != false &&
                cubeBboxDetector?.status?.isModelLoaded == true
            ) {
                val activeBox = if ((nowMs - lastOnnxRunMs) >= ONNX_REDETECT_COOLDOWN_MS) {
                    val needed = w * h * 3
                    if (fullFrameRgbScratch.size < needed) fullFrameRgbScratch = ByteArray(needed)
                    rgb.get(0, 0, fullFrameRgbScratch)
                    val tOnnx = System.nanoTime()
                    val det = cubeBboxDetector.detect(PatchRgb(w, h, fullFrameRgbScratch), useZoom = true)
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
                    onnxUsed = true
                    com.cubeguide.app.vision.hybrid.CubeVisionPreprocess.expandToPixelRoi(
                        box = activeBox,
                        bounds = fullVisibleRect,
                        margin = ONNX_ROI_MARGIN
                    )
                } else {
                    plan.searchRoi
                }
            } else {
                plan.searchRoi
            }
            var cvQuads = detectCandidatesInRect(
                fullRgb = rgb,
                searchRect = effectiveSearchRect,
                maxCandidates = maxCandidates,
                tracker = tracker,
                nowMs = nowMs,
                enableMultiScaleHalfPass = enableMultiScaleHalfPass
            )
            // If ONNX-guided ROI yielded no raw OpenCV quads, immediately fall back to full visible frame
            if (onnxUsed && cvQuads.isEmpty() && effectiveSearchRect != fullVisibleRect) {
                cvQuads = detectCandidatesInRect(
                    fullRgb = rgb,
                    searchRect = fullVisibleRect,
                    maxCandidates = maxCandidates,
                    tracker = tracker,
                    nowMs = nowMs,
                    enableMultiScaleHalfPass = enableMultiScaleHalfPass
                )
            }
            if (neuralQuads.isEmpty()) cvQuads else (neuralQuads + cvQuads)
        }

        // When stably tracking, include the motion-predicted quad as a live-verified candidate
        // so single-frame edge ripples on stickerless cubes NEVER cause flicker or reset holdProgress.
        // Every pixel is STILL strictly verified by Gate 1-4 (blank walls/removed cubes fail Gate 2 instantly!).
        val predicted = plan.predictedCorners
        if (plan.mode == QuadTrackerMode.TRACKING && predicted != null && predicted.size == 4) {
            val predSide = ProjectiveTransform.averageSideLength(predicted).coerceAtLeast(1.0)
            val alreadyNear = rawQuads.any { cand ->
                val aligned = ProjectiveTransform.orderQuadClockwise(cand.corners, predicted)
                var maxD = 0.0
                for (i in 0 until 4) {
                    val d = hypot(aligned[i].x - predicted[i].x, aligned[i].y - predicted[i].y)
                    if (d > maxD) maxD = d
                }
                maxD < predSide * 0.045
            }
            if (!alreadyNear) {
                rawQuads = rawQuads + RawQuadCandidate(
                    corners = predicted,
                    priorScore = 1.20,
                    source = "tracker-predicted"
                )
            }
        }

        var faceCandidates = warpOpenCvCandidates(rgb, rawQuads, visibleBounds)
        var evaluatedAnyValid = hasVerifiedCandidate(faceCandidates)

        // If fast ROI tracking found no Gate 1+2 verified cube, immediately run full-frame search!
        if (usedRoi && !evaluatedAnyValid) {
            rawQuads = detectCandidatesInRect(
                fullRgb = rgb,
                searchRect = fullVisibleRect,
                maxCandidates = maxCandidates,
                tracker = tracker,
                nowMs = nowMs,
                enableMultiScaleHalfPass = enableMultiScaleHalfPass
            )
            faceCandidates = warpOpenCvCandidates(rgb, rawQuads, visibleBounds)
            evaluatedAnyValid = hasVerifiedCandidate(faceCandidates)
            usedRoi = false
        }

        // Secondary sticker-cluster backup when OpenCV edge contours miss a low-contrast
        // stickerless cube against a matching/cluttered background (search ROI first when tracking!)
        if (!evaluatedAnyValid) {
            val needed = w * h * 3
            if (fullFrameRgbScratch.size < needed) fullFrameRgbScratch = ByteArray(needed)
            rgb.get(0, 0, fullFrameRgbScratch)
            val patchFrame = PatchRgb(w, h, fullFrameRgbScratch)
            val clusterQuads = kotlinFallbackLocator.findCandidates(
                frame = patchFrame,
                searchRect = fullVisibleRect,
                maxCandidates = 4,
                tracker = tracker,
                nowMs = nowMs
            )
            if (clusterQuads.isNotEmpty()) {
                val extra = warpOpenCvCandidates(rgb, clusterQuads, visibleBounds)
                faceCandidates = faceCandidates + extra
            }
        }

        val fb = if (orderIndependentMode) {
            pipeline.processOrderIndependentCandidates(
                candidates = faceCandidates,
                nowMs = nowMs,
                tracker = tracker,
                isUsingRoiTracking = usedRoi
            )
        } else {
            pipeline.processCandidates(
                candidates = faceCandidates,
                nowMs = nowMs,
                tracker = tracker,
                isUsingRoiTracking = usedRoi
            )
        }

        val previewNormQuad = fb.trackedQuadAnalysisPx?.map { pt ->
            PreviewToAnalysisMapper.mapAnalysisPointToPreview(
                xPx = pt.x,
                yPx = pt.y,
                previewWidth = pW,
                previewHeight = pH,
                analysisWidth = w,
                analysisHeight = h
            )
        }
        val mappedOverlays = fb.trackedFaces.map { faceOverlay ->
            faceOverlay.copy(
                cornersPreviewNorm = faceOverlay.cornersAnalysisPx.map { pt ->
                    PreviewToAnalysisMapper.mapAnalysisPointToPreview(
                        xPx = pt.x,
                        yPx = pt.y,
                        previewWidth = pW,
                        previewHeight = pH,
                        analysisWidth = w,
                        analysisHeight = h
                    )
                }
            )
        }
        // Seed continuous optical flow tracker whenever a Gate 1+2 verified face locks cleanly
        if (fb.quadDetected && fb.trackedQuadAnalysisPx != null && fb.trackedQuadAnalysisPx.size == 4) {
            if (!usedRoi || flowResult == null) {
                opticalFlowTracker.seed(rgb, fb.trackedQuadAnalysisPx)
            }
        } else if (!fb.quadDetected) {
            opticalFlowTracker.reset()
        }

        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        if (fb.scannerState != lastLoggedState || (nowMs - lastLogMs) >= 500L) {
            lastLoggedState = fb.scannerState
            lastLogMs = nowMs
            val gm = fb.gridMetrics
            val g = fb.gateReport
            val quadStr = fb.trackedQuadAnalysisPx?.let { q ->
                val cx = (q.sumOf { it.x } * 0.25).roundToInt()
                val cy = (q.sumOf { it.y } * 0.25).roundToInt()
                val side = ProjectiveTransform.averageSideLength(q).roundToInt()
                "quad=($cx,$cy,s=$side)"
            } ?: "quad=none"
            Log.i(
                TAG,
                "state=${fb.scannerState} reg=${fb.registeredFacesSnapshot.size}/6 faces=${mappedOverlays.size} " +
                    "ms=${"%.1f".format(elapsedMs)} onnx=${if (lastOnnxLatencyMs >= 0.0) "%.1f".format(lastOnnxLatencyMs) else "-"} " +
                    "frame=${w}x${h} pv=${pW}x${pH} " +
                    "cands=${faceCandidates.size} roi=$usedRoi $quadStr " +
                    "gates=[1p=${g.gate1Presence},1a=${g.gate1Aligned},2g=${g.gate2Grid},3c=${g.gate3Colors},4q=${g.gate4Quality}] " +
                    "grid=${gm?.validBoundaries ?: -1}/12 std=${"%.1f".format(gm?.meanCoreLabStd ?: -1.0)} " +
                    "sharp=${"%.1f".format(fb.sharpnessScore)} glare=${"%.2f".format(fb.glareRatios.maxOrNull() ?: 0f)} " +
                    "hold=${"%.2f".format(fb.holdProgress)} reason=${g.primaryReason}"
            )
        }
        return fb.copy(
            trackedQuadPreviewNorm = previewNormQuad,
            trackedFaces = mappedOverlays,
            processingTimeMs = elapsedMs
        )
    }

    private fun hasVerifiedCandidate(candidates: List<FaceCandidate>): Boolean {
        for (cand in candidates) {
            val ev = cand.cachedEval ?: pipeline.evaluateCandidateStatic(cand.quad, cand.warpedPatch).also {
                cand.cachedEval = it
            }
            if (ev.presenceOk && ev.grid.passed) return true
        }
        return false
    }

    private fun detectCandidatesInRect(
        fullRgb: Mat,
        searchRect: PixelRect,
        maxCandidates: Int,
        tracker: FullFrameQuadTracker,
        nowMs: Long,
        enableMultiScaleHalfPass: Boolean = true
    ): List<RawQuadCandidate> {
        val rx = searchRect.x.coerceIn(0, fullRgb.cols() - 1)
        val ry = searchRect.y.coerceIn(0, fullRgb.rows() - 1)
        val rw = searchRect.width.coerceIn(1, fullRgb.cols() - rx)
        val rh = searchRect.height.coerceIn(1, fullRgb.rows() - ry)
        if (rw < 64 || rh < 64) return emptyList()

        val roi = Mat(fullRgb, Rect(rx, ry, rw, rh))
        val localQuads = try {
            detectCandidateFaceQuads(
                roiRgb = roi,
                fullFrameArea = fullRgb.cols().toDouble() * fullRgb.rows().toDouble(),
                maxCandidates = maxCandidates + 4,
                enableMultiScaleHalfPass = enableMultiScaleHalfPass
            )
        } finally {
            roi.release()
        }

        if (localQuads.isEmpty()) return emptyList()

        val shifted = localQuads.map { cand ->
            val globalCorners = cand.corners.map { Pt2D(it.x + rx, it.y + ry) }
            val ordered = ProjectiveTransform.orderQuadClockwise(globalCorners, tracker.lastRawCorners)
            val cont = tracker.spatialContinuityScore(ordered, nowMs)
            cand.copy(corners = ordered, priorScore = cand.priorScore + cont * 0.45)
        }.sortedByDescending { it.priorScore }

        return deduplicateQuads(shifted, maxCandidates)
    }

    private fun warpOpenCvCandidates(
        fullRgb: Mat,
        rawCandidates: List<RawQuadCandidate>,
        visibleBounds: VisibleAnalysisBounds?
    ): List<FaceCandidate> {
        if (isClosing || matsReleased || fullRgb.empty() || rawCandidates.isEmpty()) return emptyList()
        val pSize = CubeScanPipeline.PATCH_SIZE
        val warped = warpedPatch ?: Mat(pSize, pSize, CvType.CV_8UC3).also { warpedPatch = it }
        val blurred = blurredPatch ?: Mat(pSize, pSize, CvType.CV_8UC3).also { blurredPatch = it }
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(pSize - 1.0, 0.0),
            Point(pSize - 1.0, pSize - 1.0),
            Point(0.0, pSize - 1.0)
        )
        val out = ArrayList<FaceCandidate>(rawCandidates.size)
        try {
            for (raw in rawCandidates) {
                if (isClosing || fullRgb.empty()) break
                val srcPts = Array(4) { i -> Point(raw.corners[i].x, raw.corners[i].y) }
                val srcMat = MatOfPoint2f(*srcPts)
                val homography = Imgproc.getPerspectiveTransform(srcMat, dstMat)
                Imgproc.warpPerspective(fullRgb, warped, homography, Size(pSize.toDouble(), pSize.toDouble()))
                srcMat.release()
                homography.release()

                if (warped.empty()) continue
                Imgproc.medianBlur(warped, blurred, 3)
                if (blurred.empty()) continue
                val bytes = ByteArray(pSize * pSize * 3)
                blurred.get(0, 0, bytes)

                val quad = QuadGeometry(
                    corners = raw.corners,
                    isConvex = ProjectiveTransform.isStrictlyConvexQuad(raw.corners),
                    frameWidth = fullRgb.cols(),
                    frameHeight = fullRgb.rows(),
                    visibleBounds = visibleBounds
                )
                out.add(
                    FaceCandidate(
                        quad = quad,
                        warpedPatch = PatchRgb(pSize, pSize, bytes),
                        detectorPriorScore = raw.priorScore
                    )
                )
            }
        } finally {
            dstMat.release()
        }
        return out
    }

    fun release() {
        isClosing = true
        synchronized(nativeLock) {
            if (matsReleased) return
            matsReleased = true
            opticalFlowTracker.release()
            yuvConverter.release()
            warpedPatch?.release()
            warpedPatch = null
            blurredPatch?.release()
            blurredPatch = null
            fullFrameRgbScratch = ByteArray(0)
        }
    }

    companion object {
        private const val TAG = "CubeGuideScan"
        private const val ONNX_REDETECT_COOLDOWN_MS = 220L
        private const val ONNX_BOX_CACHE_TTL_MS = 350L
        private const val ONNX_ROI_MARGIN = 1.45

        /**
         * Full-frame multi-cue, multi-scale OpenCV quadrilateral + sticker-cluster candidate finder.
         *
         * Key upgrades over the legacy single-box detector:
         * - Uses `RETR_LIST` instead of `RETR_EXTERNAL` so cubes sitting inside monitor frames,
         *   desks, windows, or hands are never swallowed by an enclosing contour.
         * - Combines luminance Canny, per-channel RGB + HSV-Saturation Canny (stickerless faces),
         *   and adaptive Gaussian threshold (stickered borders under shadows).
         * - Includes a 3x3 sticker-contour cluster pathway that groups 5..12 small square sticker
         *   contours into their convex-hull face quad even if the outer cube boundary blends into
         *   a background wall or desk.
         * - Supports perspective trapezoids (aspect 0.48..2.08, edge symmetry >= 0.50, arbitrary 0-360°).
         */
        internal fun detectCandidateFaceQuads(
            roiRgb: Mat,
            fullFrameArea: Double = roiRgb.cols().toDouble() * roiRgb.rows().toDouble(),
            maxCandidates: Int = 10,
            enableMultiScaleHalfPass: Boolean = true
        ): List<RawQuadCandidate> {
            val candidates = ArrayList<RawQuadCandidate>(20)
            extractAtScale(roiRgb, scaleBack = 1.0, fullFrameArea = fullFrameArea, out = candidates)

            // Multi-scale 0.5x pass only on larger inputs (>480px) when enabled by capability tier
            if (enableMultiScaleHalfPass && roiRgb.cols() >= 480 && roiRgb.rows() >= 480) {
                val half = Mat()
                try {
                    Imgproc.resize(roiRgb, half, Size(roiRgb.cols() * 0.5, roiRgb.rows() * 0.5), 0.0, 0.0, Imgproc.INTER_AREA)
                    extractAtScale(half, scaleBack = 2.0, fullFrameArea = fullFrameArea, out = candidates)
                } finally {
                    half.release()
                }
            }

            if (candidates.isEmpty()) return emptyList()
            return deduplicateQuads(candidates.sortedByDescending { it.priorScore }, maxCandidates)
        }

        private fun extractAtScale(
            imgRgb: Mat,
            scaleBack: Double,
            fullFrameArea: Double,
            out: MutableList<RawQuadCandidate>
        ) {
            val gray = Mat()
            val hsv = Mat()
            val blurred = Mat()
            val edgesGray = Mat()
            val adaptiveEdges = Mat()
            val channels = ArrayList<Mat>(3)
            val hsvChannels = ArrayList<Mat>(3)
            val edgeCombined = Mat.zeros(imgRgb.size(), CvType.CV_8UC1)
            val closed = Mat()
            val hierarchy = Mat()
            val contours = ArrayList<MatOfPoint>()
            val stickerContours = ArrayList<MatOfPoint>()

            try {
                // Pathway A: Luminance Canny + Adaptive Threshold (stickered black borders under shadows)
                Imgproc.cvtColor(imgRgb, gray, Imgproc.COLOR_RGB2GRAY)
                Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)
                Imgproc.Canny(blurred, edgesGray, 30.0, 100.0)
                edgesGray.copyTo(edgeCombined)

                Imgproc.adaptiveThreshold(
                    blurred,
                    adaptiveEdges,
                    255.0,
                    Imgproc.ADAPTIVE_THRESH_GAUSSIAN_C,
                    Imgproc.THRESH_BINARY_INV,
                    15,
                    5.0
                )

                // Pathway B: Per-channel RGB + HSV Saturation Canny (catches equal-luma stickerless boundaries)
                Core.split(imgRgb, channels)
                val chBlur = Mat()
                val chEdge = Mat()
                for (ch in channels) {
                    Imgproc.GaussianBlur(ch, chBlur, Size(5.0, 5.0), 0.0)
                    Imgproc.Canny(chBlur, chEdge, 35.0, 110.0)
                    Core.bitwise_or(edgeCombined, chEdge, edgeCombined)
                }
                Imgproc.cvtColor(imgRgb, hsv, Imgproc.COLOR_RGB2HSV)
                Core.split(hsv, hsvChannels)
                if (hsvChannels.size >= 2) {
                    Imgproc.GaussianBlur(hsvChannels[1], chBlur, Size(5.0, 5.0), 0.0)
                    Imgproc.Canny(chBlur, chEdge, 35.0, 110.0)
                    Core.bitwise_or(edgeCombined, chEdge, edgeCombined)
                }
                chBlur.release()
                chEdge.release()

                val kSize = if (scaleBack > 1.5) 3.0 else 5.0
                val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(kSize, kSize))
                Imgproc.morphologyEx(edgeCombined, closed, Imgproc.MORPH_CLOSE, kernel)
                kernel.release()

                // RETR_LIST finds cubes nested inside monitors, desks, tables, or hands!
                Imgproc.findContours(closed, contours, hierarchy, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
                val adaptiveContours = ArrayList<MatOfPoint>()
                val adaptiveHier = Mat()
                Imgproc.findContours(adaptiveEdges, adaptiveContours, adaptiveHier, Imgproc.RETR_LIST, Imgproc.CHAIN_APPROX_SIMPLE)
                adaptiveHier.release()
                contours.addAll(adaptiveContours)

                val areaScale = scaleBack * scaleBack
                val minFaceArea = fullFrameArea * 0.012 / areaScale
                val maxFaceArea = fullFrameArea * 0.85 / areaScale
                val minStickerArea = fullFrameArea * 0.00055 / areaScale
                val maxStickerArea = fullFrameArea * 0.075 / areaScale

                for (contour in contours) {
                    val area = Imgproc.contourArea(contour)
                    if (area < minStickerArea || area > maxFaceArea) continue

                    val c2f = MatOfPoint2f(*contour.toArray())
                    val peri = Imgproc.arcLength(c2f, true)
                    val approx = MatOfPoint2f()
                    Imgproc.approxPolyDP(c2f, approx, 0.032 * peri, true)
                    var pts = approx.toArray()

                    // Convex-hull fallback for slightly rounded speedcube corners (5-6 vertices -> 4 corners)
                    if (pts.size in 5..8 && area >= minFaceArea) {
                        val hullIdx = MatOfInt()
                        Imgproc.convexHull(contour, hullIdx)
                        val cArr = contour.toArray()
                        val hullPts = hullIdx.toArray().map { Pt2D(cArr[it].x, cArr[it].y) }
                        hullIdx.release()
                        val simplified = FullFrameCubeLocator.simplifyConvexHullToQuad(hullPts)
                        if (simplified != null) {
                            pts = Array(4) { i -> Point(simplified[i].x, simplified[i].y) }
                        }
                    }
                    c2f.release()
                    approx.release()

                    if (pts.size != 4) continue
                    val ptList = pts.map { Pt2D(it.x * scaleBack, it.y * scaleBack) }
                    val ordered = ProjectiveTransform.orderQuadClockwise(ptList)
                    if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) continue

                    // Collect small square sticker contours for Pathway C cluster grouping
                    if (area in minStickerArea..maxStickerArea && scaleBack <= 1.5) {
                        val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
                        val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
                        val sAspect = topW / leftH.coerceAtLeast(1.0)
                        if (sAspect in 0.55..1.85 && topW >= 12.0 && leftH >= 12.0) {
                            stickerContours.add(contour)
                        }
                    }

                    if (area < minFaceArea) continue
                    val score = scorePerspectiveQuad(ordered, fullFrameArea) ?: continue
                    out.add(RawQuadCandidate(ordered, priorScore = score, source = "opencv-contour"))
                }

                // Pathway C: Group 5..12 small square sticker contours into their 3x3 face quad!
                if (stickerContours.size in 5..120 && scaleBack <= 1.5) {
                    extractOpenCvStickerClusterQuads(stickerContours, fullFrameArea, out)
                }
            } finally {
                contours.forEach { it.release() }
                channels.forEach { it.release() }
                hsvChannels.forEach { it.release() }
                gray.release()
                hsv.release()
                blurred.release()
                edgesGray.release()
                adaptiveEdges.release()
                edgeCombined.release()
                closed.release()
                hierarchy.release()
            }
        }

        private fun extractOpenCvStickerClusterQuads(
            stickerContours: List<MatOfPoint>,
            fullFrameArea: Double,
            out: MutableList<RawQuadCandidate>
        ) {
            data class SBox(val cx: Double, val cy: Double, val side: Double, val pts: List<Pt2D>)
            val rawBoxes = ArrayList<SBox>(stickerContours.size)
            for (c in stickerContours) {
                val r = Imgproc.boundingRect(c)
                val side = 0.5 * (r.width + r.height)
                if (side < 12.0) continue
                val pts = c.toArray().map { Pt2D(it.x, it.y) }
                rawBoxes.add(SBox(r.x + r.width * 0.5, r.y + r.height * 0.5, side, pts))
            }
            // Deduplicate nested/overlapping RETR_LIST + adaptiveThreshold contours of the same sticker
            // before clustering so a true 9-sticker face doesn't balloon to 18-27 boxes and get rejected!
            rawBoxes.sortByDescending { it.side }
            val boxes = ArrayList<SBox>(rawBoxes.size)
            for (b in rawBoxes) {
                val isDup = boxes.any { ex ->
                    val ratio = min(b.side, ex.side) / max(b.side, ex.side)
                    ratio >= 0.65 && hypot(b.cx - ex.cx, b.cy - ex.cy) <= min(b.side, ex.side) * 0.45
                }
                if (!isDup) boxes.add(b)
            }
            val used = BooleanArray(boxes.size)
            for (i in boxes.indices) {
                if (used[i]) continue
                val cluster = ArrayList<SBox>(12)
                val q = ArrayDeque<Int>()
                q.add(i); used[i] = true
                while (q.isNotEmpty()) {
                    val cur = q.removeFirst()
                    val a = boxes[cur]
                    cluster.add(a)
                    for (j in boxes.indices) {
                        if (used[j]) continue
                        val b = boxes[j]
                        val ratio = min(a.side, b.side) / max(a.side, b.side)
                        if (ratio < 0.55) continue
                        val dist = hypot(a.cx - b.cx, a.cy - b.cy)
                        if (dist <= max(a.side, b.side) * 1.75) {
                            used[j] = true
                            q.add(j)
                        }
                    }
                }
                if (cluster.size !in 5..12) continue
                val allPts = ArrayList<Pt2D>(cluster.size * 8)
                for (b in cluster) allPts.addAll(b.pts)
                val hull = FullFrameCubeLocator.convexHull(allPts)
                val quad = FullFrameCubeLocator.simplifyConvexHullToQuad(hull) ?: continue
                val ordered = ProjectiveTransform.orderQuadClockwise(quad)
                val cx = ordered.sumOf { it.x } * 0.25
                val cy = ordered.sumOf { it.y } * 0.25
                val expanded = ordered.map { Pt2D(cx + (it.x - cx) * 1.05, cy + (it.y - cy) * 1.05) }
                val score = scorePerspectiveQuad(expanded, fullFrameArea) ?: continue
                out.add(RawQuadCandidate(expanded, priorScore = score + 0.35, source = "opencv-sticker-cluster"))
            }
        }

        private fun scorePerspectiveQuad(ordered: List<Pt2D>, fullFrameArea: Double): Double? {
            val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
            val botW = hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y)
            val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
            val rightH = hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)

            val minEdge = min(min(topW, botW), min(leftH, rightH))
            if (minEdge < 36.0) return null

            val avgW = 0.5 * (topW + botW)
            val avgH = 0.5 * (leftH + rightH)
            val aspect = avgW / avgH.coerceAtLeast(1.0)
            val symW = min(topW, botW) / max(topW, botW).coerceAtLeast(1.0)
            val symH = min(leftH, rightH) / max(leftH, rightH).coerceAtLeast(1.0)
            if (aspect !in 0.48..2.08 || symW < 0.50 || symH < 0.50) return null

            var area = 0.0
            for (i in 0 until 4) {
                val a = ordered[i]; val b = ordered[(i + 1) % 4]
                area += (a.x * b.y - b.x * a.y)
            }
            val areaFrac = abs(area) * 0.5 / fullFrameArea.coerceAtLeast(1.0)
            if (areaFrac < 0.012 || areaFrac > 0.86) return null

            val regularity = (1.0 - abs(1.0 - aspect).coerceAtMost(0.8)) * symW * symH
            val sizePreference = if (areaFrac in 0.03..0.48) 1.0 else 0.75
            return (regularity * 0.7 + sizePreference * 0.3).coerceIn(0.1, 1.0)
        }

        private fun deduplicateQuads(sorted: List<RawQuadCandidate>, maxCount: Int): List<RawQuadCandidate> {
            val kept = ArrayList<RawQuadCandidate>(maxCount)
            for (cand in sorted) {
                if (kept.size >= maxCount) break
                val dup = kept.any { ex ->
                    ProjectiveTransform.quadBoundsOverlapRatio(ex.corners, cand.corners) > 0.72
                }
                if (!dup) kept.add(cand)
            }
            return kept
        }

        /**
         * Single-best helper preserved for ArCubeTracker fast path.
         */
        internal fun detectBestFaceQuad(
            roiRgb: Mat,
            fullFrameArea: Double = roiRgb.cols().toDouble() * roiRgb.rows().toDouble()
        ): Array<Point>? {
            val best = detectCandidateFaceQuads(roiRgb, fullFrameArea = fullFrameArea, maxCandidates = 1).firstOrNull()
                ?: return null
            return Array(4) { i -> Point(best.corners[i].x, best.corners[i].y) }
        }

        /**
         * Helper reused by ArCubeTracker for 9-tile trimmed-median CIELAB extraction from a warped Mat.
         */
        internal fun sampleNineTilesTrimmedLab(patchRgb: Mat): Triple<List<CieLab>, FloatArray, Boolean> {
            val cellSize = patchRgb.cols() / 3
            val margin = (cellSize * 0.275).toInt()
            val sampleLen = (cellSize - margin * 2).coerceAtLeast(8)
            val stride = 3

            val labTiles = ArrayList<CieLab>(9)
            val glareRatios = FloatArray(9)
            val rgbRow = ByteArray(patchRgb.cols() * 3)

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
                        patchRgb.get(y, 0, rgbRow)
                        var x = x0
                        while (x < x0 + sampleLen && count < lVals.size) {
                            val off = x * 3
                            val r = rgbRow[off].toInt() and 0xFF
                            val g = rgbRow[off + 1].toInt() and 0xFF
                            val b = rgbRow[off + 2].toInt() and 0xFF
                            val lab = CieLab.fromRgb(r, g, b)
                            lVals[count] = lab.l
                            aVals[count] = lab.a
                            bVals[count] = lab.b
                            if (r >= 251 && g >= 251 && b >= 251) glareCount++
                            count++
                            x += stride
                        }
                        y += stride
                    }

                    val tileIdx = row * 3 + col
                    if (count == 0) {
                        labTiles.add(CieLab(0.0, 0.0, 0.0))
                        glareRatios[tileIdx] = 0f
                        continue
                    }

                    glareRatios[tileIdx] = glareCount.toFloat() / count.toFloat()
                    val order = (0 until count).sortedBy { lVals[it] }
                    val lo = (count * 0.15).toInt().coerceIn(0, count - 1)
                    val hi = (count * 0.80).toInt().coerceIn(lo + 1, count)
                    val n = hi - lo

                    val trimL = DoubleArray(n) { lVals[order[lo + it]] }.apply { sort() }
                    val trimA = DoubleArray(n) { aVals[order[lo + it]] }.apply { sort() }
                    val trimB = DoubleArray(n) { bVals[order[lo + it]] }.apply { sort() }

                    val mid = n / 2
                    labTiles.add(CieLab(trimL[mid], trimA[mid], trimB[mid]))
                }
            }
            return Triple(labTiles, glareRatios, true)
        }
    }
}
