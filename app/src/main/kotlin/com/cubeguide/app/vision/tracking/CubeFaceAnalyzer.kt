package com.cubeguide.app.vision.tracking

import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.NormalizedRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.ColorCalibrationConfig
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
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

/**
 * OpenCV camera-frame front-end feeding CubeScanPipeline (strict 5-gate detection & verification).
 *
 * Key guarantees:
 * - Coordinates are synchronized with CameraX PreviewView's FILL_CENTER viewport via PreviewToAnalysisMapper.
 * - Uses multi-cue outer quadrilateral detection (luminance Canny + multi-channel RGB/chroma edge map
 *   for stickerless speedcubes) with strict convexity verification.
 * - NEVER falls back to sampling an empty reticle when no credible cube face quad is detected!
 */
class CubeFaceAnalyzer(
    autoHoldMs: Long = 460L,
    colorConfig: ColorCalibrationConfig = ColorCalibrationConfig()
) {
    private val yuvConverter = CameraYuvConverter()
    private val pipeline = CubeScanPipeline(autoHoldMs = autoHoldMs, colorConfig = colorConfig)
    private val warpedPatch = Mat(CubeScanPipeline.PATCH_SIZE, CubeScanPipeline.PATCH_SIZE, CvType.CV_8UC3)
    private val blurredPatch = Mat(CubeScanPipeline.PATCH_SIZE, CubeScanPipeline.PATCH_SIZE, CvType.CV_8UC3)
    private val patchRgbBytes = ByteArray(CubeScanPipeline.PATCH_SIZE * CubeScanPipeline.PATCH_SIZE * 3)

    private var lastAnalyzedMs: Long = 0L

    @Volatile var previewWidth: Int = 0
    @Volatile var previewHeight: Int = 0
    @Volatile var guideNormRect: NormalizedRect = NormalizedRect.DEFAULT_CENTER_GUIDE

    fun updatePreviewGeometry(width: Int, height: Int, normGuide: NormalizedRect) {
        previewWidth = width
        previewHeight = height
        guideNormRect = normGuide
    }

    fun setTargetFace(face: Face, requireTransitionFromPrevious: Boolean = false) {
        pipeline.setTargetFace(face, requireTransitionFromPrevious, System.currentTimeMillis())
    }

    fun resetHold() {
        pipeline.resetAll()
    }

    fun validateManualCapture(feedback: ScanFrameFeedback?): ManualCaptureDecision {
        return pipeline.validateManualCapture(feedback, System.currentTimeMillis())
    }

    fun analyzeFrame(
        image: ImageProxy,
        minIntervalMs: Long = 50L
    ): ScanFrameFeedback? {
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < minIntervalMs) return null
        lastAnalyzedMs = nowMs

        if (!OpenCvInitializer.ensureInitialized()) return null

        val step = if (image.width >= 1000 || image.height >= 1000) 2 else 1
        val rgb = yuvConverter.toUprightRgbMat(image, step = step) ?: return null
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return null

        // Map exact on-screen reticle rectangle into upright ImageAnalysis pixel space
        val guideRect = PreviewToAnalysisMapper.mapPreviewRectToAnalysis(
            previewWidth = previewWidth,
            previewHeight = previewHeight,
            analysisWidth = w,
            analysisHeight = h,
            previewNormRect = guideNormRect
        )
        val searchRect = PreviewToAnalysisMapper.expandClamped(guideRect, 0.25f, w, h)
        val roi = Mat(rgb, Rect(searchRect.x, searchRect.y, searchRect.width, searchRect.height))
        val detectedLocal = detectBestFaceQuad(roi)
        roi.release()

        if (detectedLocal == null) {
            // STRICT GATE 1: Never sample an empty reticle!
            return pipeline.processFrame(quad = null, warpedPatch = null, nowMs = nowMs)
        }

        val fullPts = Array(4) { i ->
            Point(
                detectedLocal[i].x + searchRect.x,
                detectedLocal[i].y + searchRect.y
            )
        }

        // Perspective warp to canonical 300x300 RGB patch
        val pSize = CubeScanPipeline.PATCH_SIZE
        val srcMat = MatOfPoint2f(*fullPts)
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(pSize - 1.0, 0.0),
            Point(pSize - 1.0, pSize - 1.0),
            Point(0.0, pSize - 1.0)
        )
        val homography = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        Imgproc.warpPerspective(rgb, warpedPatch, homography, Size(pSize.toDouble(), pSize.toDouble()))
        srcMat.release()
        dstMat.release()
        homography.release()

        // Mild 3x3 median blur suppresses sensor salt-and-pepper noise without washing out sticker seams
        Imgproc.medianBlur(warpedPatch, blurredPatch, 3)
        blurredPatch.get(0, 0, patchRgbBytes)

        val quadGeo = QuadGeometry(
            corners = fullPts.map { Pt2D(it.x, it.y) },
            isConvex = true,
            frameWidth = w,
            frameHeight = h,
            guideRect = guideRect
        )
        val patchObj = PatchRgb(pSize, pSize, patchRgbBytes)
        return pipeline.processFrame(quad = quadGeo, warpedPatch = patchObj, nowMs = nowMs)
    }

    fun release() {
        yuvConverter.release()
        warpedPatch.release()
        blurredPatch.release()
    }

    companion object {
        /**
         * Multi-cue OpenCV outer quadrilateral detector supporting both traditional stickered
         * and stickerless cubes. Combines luminance edges and per-channel RGB chroma edges,
         * strictly enforcing convexity, area bounds, aspect ratio, and edge symmetry.
         * Returns 4 corners ordered clockwise [TL, TR, BR, BL] in `roiRgb` coordinates, or null.
         */
        internal fun detectBestFaceQuad(roiRgb: Mat): Array<Point>? {
            val gray = Mat()
            val blurred = Mat()
            val edgesGray = Mat()
            val channels = ArrayList<Mat>(3)
            val edgeCombined = Mat.zeros(roiRgb.size(), CvType.CV_8UC1)
            val closed = Mat()
            val hierarchy = Mat()
            val contours = ArrayList<MatOfPoint>()

            try {
                // Pathway A: Luminance Canny
                Imgproc.cvtColor(roiRgb, gray, Imgproc.COLOR_RGB2GRAY)
                Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)
                Imgproc.Canny(blurred, edgesGray, 35.0, 110.0)
                edgesGray.copyTo(edgeCombined)

                // Pathway B: Per-channel color Canny (catches stickerless tile boundaries with equal luminance)
                Core.split(roiRgb, channels)
                val chBlur = Mat()
                val chEdge = Mat()
                for (ch in channels) {
                    Imgproc.GaussianBlur(ch, chBlur, Size(5.0, 5.0), 0.0)
                    Imgproc.Canny(chBlur, chEdge, 40.0, 120.0)
                    Core.bitwise_or(edgeCombined, chEdge, edgeCombined)
                }
                chBlur.release()
                chEdge.release()

                val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
                Imgproc.morphologyEx(edgeCombined, closed, Imgproc.MORPH_CLOSE, kernel)
                kernel.release()

                Imgproc.findContours(closed, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
                val roiArea = roiRgb.cols().toDouble() * roiRgb.rows().toDouble()
                var bestQuad: Array<Point>? = null
                var bestScore = 0.0

                for (contour in contours) {
                    val area = Imgproc.contourArea(contour)
                    if (area < roiArea * 0.14 || area > roiArea * 0.94) continue

                    val c2f = MatOfPoint2f(*contour.toArray())
                    val peri = Imgproc.arcLength(c2f, true)
                    val approx = MatOfPoint2f()
                    Imgproc.approxPolyDP(c2f, approx, 0.032 * peri, true)
                    val pts = approx.toArray()
                    c2f.release()
                    approx.release()

                    if (pts.size != 4) continue

                    // Strict convexity check
                    val quadInt = MatOfPoint(*pts)
                    val isConvex = Imgproc.isContourConvex(quadInt)
                    quadInt.release()
                    if (!isConvex) continue

                    val ordered = orderQuadClockwise(pts)
                    val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
                    val botW = hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y)
                    val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
                    val rightH = hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)

                    val avgW = 0.5 * (topW + botW)
                    val avgH = 0.5 * (leftH + rightH)
                    if (avgW < 40.0 || avgH < 40.0) continue

                    val aspect = avgW / avgH
                    val symW = min(topW, botW) / max(topW, botW)
                    val symH = min(leftH, rightH) / max(leftH, rightH)
                    if (aspect !in 0.72..1.38 || symW < 0.74 || symH < 0.74) continue

                    val squareness = 1.0 - abs(1.0 - aspect)
                    val score = (area / roiArea) * squareness * symW * symH
                    if (score > bestScore) {
                        bestScore = score
                        bestQuad = ordered
                    }
                }
                return bestQuad
            } finally {
                contours.forEach { it.release() }
                channels.forEach { it.release() }
                gray.release()
                blurred.release()
                edgesGray.release()
                edgeCombined.release()
                closed.release()
                hierarchy.release()
            }
        }

        internal fun orderQuadClockwise(pts: Array<Point>): Array<Point> {
            val sortedBySum = pts.sortedBy { it.x + it.y }
            val tl = sortedBySum.first()
            val br = sortedBySum.last()
            val remaining = pts.filter { it !== tl && it !== br }
            val tr = remaining.maxBy { it.x - it.y }
            val bl = remaining.minBy { it.x - it.y }
            return arrayOf(tl, tr, br, bl)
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
