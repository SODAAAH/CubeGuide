package com.cubeguide.app.vision.tracking

import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.color.GlobalColorResolver
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfDouble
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

enum class ScanGateStatus {
    SEARCHING,
    BLURRY,
    GLARE_DETECTED,
    HOLD_STEADY,
    LOCKED
}

data class ScanFrameFeedback(
    val provisionalColors: List<CubeColor>,
    val labTiles: List<CieLab>,
    val glareRatios: FloatArray,
    val sharpnessScore: Double,
    val quadDetected: Boolean,
    val gateStatus: ScanGateStatus,
    val holdProgress: Float, // 0f..1f toward 300ms auto-capture lock
    val hintMessage: String,
    val readyObservation: FaceLabObservation?
)

/**
 * Real OpenCV computer vision analyzer for guided 6-face Rubik's Cube scanning.
 *
 * Pipeline:
 * 1. Stride-aware YUV_420_888 -> upright RGB Mat conversion.
 * 2. Multi-cue quad detection inside the 3x3 reticle ROI (supports both stickered and stickerless).
 * 3. Perspective warp (`Imgproc.getPerspectiveTransform` + `warpPerspective`) to 300x300 canonical patch.
 * 4. 5x5 median blur + Laplacian sharpness gate.
 * 5. Inner-45% core tile sampling in perceptual CIELAB with trimmed median (drops brightest 20% glare
 *    and darkest 15% shadow pixels) and >35% specular saturation glare rejection.
 * 6. ~300 ms temporal stability lock for zero-tap auto-capture.
 */
class CubeFaceAnalyzer(
    private val autoHoldMs: Long = 320L
) {
    private val yuvConverter = CameraYuvConverter()
    private val warpedPatch = Mat(PATCH_SIZE, PATCH_SIZE, CvType.CV_8UC3)
    private val blurredPatch = Mat(PATCH_SIZE, PATCH_SIZE, CvType.CV_8UC3)
    private val grayPatch = Mat(PATCH_SIZE, PATCH_SIZE, CvType.CV_8UC1)
    private val laplacianMat = Mat()

    private var prevLabTiles: List<CieLab>? = null
    private var stableSinceMs: Long = 0L
    private var capturedCurrentFace: Boolean = false
    private var currentTargetFace: Face = Face.F
    private var lastAnalyzedMs: Long = 0L

    fun setTargetFace(face: Face) {
        currentTargetFace = face
        resetHold()
    }

    fun resetHold() {
        prevLabTiles = null
        stableSinceMs = 0L
        capturedCurrentFace = false
    }

    fun analyzeFrame(
        image: ImageProxy,
        minIntervalMs: Long = 50L
    ): ScanFrameFeedback? {
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < minIntervalMs) return null
        lastAnalyzedMs = nowMs

        if (!OpenCvInitializer.ensureInitialized()) return null

        val rgb = yuvConverter.toUprightRgbMat(image, step = 1) ?: return null
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return null

        // Reticle covers 62% of the narrower screen dimension, centered
        val reticleSize = (min(w, h) * 0.62).toInt().coerceAtLeast(90)
        val rx = (w - reticleSize) / 2
        val ry = (h - reticleSize) / 2

        // Expanded search ROI around reticle (1.18x) to catch slight alignment offsets
        val expand = (reticleSize * 0.10).toInt()
        val roiRect = Rect(
            (rx - expand).coerceAtLeast(0),
            (ry - expand).coerceAtLeast(0),
            min(w - (rx - expand).coerceAtLeast(0), reticleSize + expand * 2),
            min(h - (ry - expand).coerceAtLeast(0), reticleSize + expand * 2)
        )

        val roi = Mat(rgb, roiRect)
        val detectedQuadLocal = detectBestFaceQuad(roi)
        val quadDetected = detectedQuadLocal != null

        val srcPts = if (detectedQuadLocal != null) {
            Array(4) { i ->
                Point(
                    detectedQuadLocal[i].x + roiRect.x,
                    detectedQuadLocal[i].y + roiRect.y
                )
            }
        } else {
            // Stickerless/low-contrast fallback: sample directly from the aligned 3x3 reticle square
            arrayOf(
                Point(rx.toDouble(), ry.toDouble()),
                Point((rx + reticleSize).toDouble(), ry.toDouble()),
                Point((rx + reticleSize).toDouble(), (ry + reticleSize).toDouble()),
                Point(rx.toDouble(), (ry + reticleSize).toDouble())
            )
        }
        roi.release()

        // Perspective warp to canonical 300x300 face patch
        val srcMat = MatOfPoint2f(*srcPts)
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(PATCH_SIZE - 1.0, 0.0),
            Point(PATCH_SIZE - 1.0, PATCH_SIZE - 1.0),
            Point(0.0, PATCH_SIZE - 1.0)
        )
        val homography = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        Imgproc.warpPerspective(rgb, warpedPatch, homography, Size(PATCH_SIZE.toDouble(), PATCH_SIZE.toDouble()))
        srcMat.release()
        dstMat.release()
        homography.release()

        // Sharpness via Laplacian variance on grayscale warped patch
        Imgproc.cvtColor(warpedPatch, grayPatch, Imgproc.COLOR_RGB2GRAY)
        Imgproc.Laplacian(grayPatch, laplacianMat, CvType.CV_64F)
        val mean = MatOfDouble()
        val std = MatOfDouble()
        Core.meanStdDev(laplacianMat, mean, std)
        val stdVal = std.get(0, 0)?.firstOrNull() ?: 0.0
        val sharpness = stdVal * stdVal
        mean.release()
        std.release()

        // 5x5 median blur to suppress micro-scratches and sensor grain
        Imgproc.medianBlur(warpedPatch, blurredPatch, 5)

        // Extract inner 45% square of each of the 9 cells -> trimmed-median CIELAB + glare check
        val (labTiles, glareRatios, hasCubePresence) = sampleNineTilesTrimmedLab(blurredPatch)
        val provisionalColors = GlobalColorResolver.classifyFaceProvisional(labTiles)
        val maxGlare = glareRatios.maxOrNull() ?: 0f

        val isBlurry = sharpness < SHARPNESS_MIN_THRESHOLD
        val isGlare = maxGlare > GLARE_MAX_TILE_RATIO

        // Temporal stability check against previous frame's 9 CIELAB tiles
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

        val presenceOk = quadDetected || hasCubePresence
        val steadyOk = presenceOk && !isBlurry && !isGlare && maxDrift < MAX_STEADY_DELTA_E

        if (steadyOk) {
            if (stableSinceMs == 0L) stableSinceMs = nowMs
        } else {
            stableSinceMs = 0L
        }

        val holdMs = if (stableSinceMs > 0L) (nowMs - stableSinceMs) else 0L
        val holdProgress = (holdMs.toFloat() / autoHoldMs.toFloat()).coerceIn(0f, 1f)

        val gateStatus = when {
            isGlare -> ScanGateStatus.GLARE_DETECTED
            isBlurry -> ScanGateStatus.BLURRY
            !presenceOk -> ScanGateStatus.SEARCHING
            holdProgress >= 1f -> ScanGateStatus.LOCKED
            else -> ScanGateStatus.HOLD_STEADY
        }

        val hint = when (gateStatus) {
            ScanGateStatus.GLARE_DETECTED -> "Tilt cube slightly to clear glare"
            ScanGateStatus.BLURRY -> "Hold steady — sharpening focus"
            ScanGateStatus.SEARCHING -> "Center the ${currentTargetFace.displayName} face inside the guide"
            ScanGateStatus.HOLD_STEADY -> "Hold steady — locking face..."
            ScanGateStatus.LOCKED -> "Face locked!"
        }

        val readyObs = if (gateStatus == ScanGateStatus.LOCKED && !capturedCurrentFace) {
            capturedCurrentFace = true
            FaceLabObservation(
                face = currentTargetFace,
                labTiles = labTiles,
                glareRatios = glareRatios,
                sharpnessScore = sharpness
            )
        } else {
            null
        }

        return ScanFrameFeedback(
            provisionalColors = provisionalColors,
            labTiles = labTiles,
            glareRatios = glareRatios,
            sharpnessScore = sharpness,
            quadDetected = quadDetected,
            gateStatus = gateStatus,
            holdProgress = holdProgress,
            hintMessage = hint,
            readyObservation = readyObs
        )
    }

    /**
     * Manual capture snapshot using the latest analyzed tiles (fallback if user taps capture button).
     */
    fun buildManualObservation(feedback: ScanFrameFeedback): FaceLabObservation {
        return FaceLabObservation(
            face = currentTargetFace,
            labTiles = feedback.labTiles,
            glareRatios = feedback.glareRatios,
            sharpnessScore = feedback.sharpnessScore
        )
    }

    fun release() {
        yuvConverter.release()
        warpedPatch.release()
        blurredPatch.release()
        grayPatch.release()
        laplacianMat.release()
    }

    companion object {
        private const val PATCH_SIZE = 300
        private const val SHARPNESS_MIN_THRESHOLD = 18.0
        private const val GLARE_MAX_TILE_RATIO = 0.35f
        private const val MAX_STEADY_DELTA_E = 4.2

        /**
         * Detects the best square-like quadrilateral corresponding to a cube face inside `roiRgb`.
         * Returns 4 corners ordered [TL, TR, BR, BL] in `roiRgb` coordinates, or null if absent.
         */
        internal fun detectBestFaceQuad(roiRgb: Mat): Array<Point>? {
            val gray = Mat()
            val blurred = Mat()
            val edges = Mat()
            val closed = Mat()
            val hierarchy = Mat()
            val contours = ArrayList<MatOfPoint>()

            try {
                Imgproc.cvtColor(roiRgb, gray, Imgproc.COLOR_RGB2GRAY)
                Imgproc.GaussianBlur(gray, blurred, Size(5.0, 5.0), 0.0)
                Imgproc.Canny(blurred, edges, 35.0, 110.0)
                val kernel = Imgproc.getStructuringElement(Imgproc.MORPH_RECT, Size(5.0, 5.0))
                Imgproc.morphologyEx(edges, closed, Imgproc.MORPH_CLOSE, kernel)
                kernel.release()

                Imgproc.findContours(closed, contours, hierarchy, Imgproc.RETR_EXTERNAL, Imgproc.CHAIN_APPROX_SIMPLE)
                val roiArea = roiRgb.cols().toDouble() * roiRgb.rows().toDouble()
                var bestQuad: Array<Point>? = null
                var bestScore = 0.0

                for (contour in contours) {
                    val area = Imgproc.contourArea(contour)
                    if (area < roiArea * 0.20 || area > roiArea * 0.96) continue

                    val c2f = MatOfPoint2f(*contour.toArray())
                    val peri = Imgproc.arcLength(c2f, true)
                    val approx = MatOfPoint2f()
                    Imgproc.approxPolyDP(c2f, approx, 0.035 * peri, true)
                    val pts = approx.toArray()
                    c2f.release()
                    approx.release()

                    if (pts.size != 4) continue
                    val ordered = orderQuadClockwise(pts)
                    val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
                    val botW = hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y)
                    val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
                    val rightH = hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)

                    val avgW = 0.5 * (topW + botW)
                    val avgH = 0.5 * (leftH + rightH)
                    if (avgW < 30.0 || avgH < 30.0) continue

                    val aspect = avgW / avgH
                    val symW = min(topW, botW) / max(topW, botW)
                    val symH = min(leftH, rightH) / max(leftH, rightH)
                    // Perspective tilt gate (< ~20° keeps aspect near 1:1 and opposite edges balanced)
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
                gray.release()
                blurred.release()
                edges.release()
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
         * Samples only the inner 45% square of each of the 9 cells of the canonical 300x300 patch,
         * converts to CIELAB, computes a trimmed median (dropping brightest 20% & darkest 15% pixels),
         * and flags specular glare saturation (`L* > 95 && chroma < 8`).
         */
        internal fun sampleNineTilesTrimmedLab(patchRgb: Mat): Triple<List<CieLab>, FloatArray, Boolean> {
            val cellSize = patchRgb.cols() / 3
            val margin = (cellSize * 0.275).toInt() // leaves inner 45%
            val sampleLen = (cellSize - margin * 2).coerceAtLeast(8)
            val stride = 3 // sub-sample every 3rd pixel inside inner core (~15x15 = 225 pixels/tile)

            val labTiles = ArrayList<CieLab>(9)
            val glareRatios = FloatArray(9)
            val rgbRow = ByteArray(patchRgb.cols() * 3)
            var highChromaOrDistinctTiles = 0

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
                            if (lab.l > 95.0 && lab.chroma < 8.0) {
                                glareCount++
                            }
                            count++
                            x += stride
                        }
                        y += stride
                    }

                    val tileIdx = row * 3 + col
                    if (count == 0) {
                        labTiles.add(CieLab(50.0, 0.0, 0.0))
                        glareRatios[tileIdx] = 0f
                        continue
                    }

                    glareRatios[tileIdx] = glareCount.toFloat() / count.toFloat()

                    // Sort indices by lightness L* to discard darkest 15% (shadows) & brightest 20% (glare)
                    val order = (0 until count).sortedBy { lVals[it] }
                    val lo = (count * 0.15).toInt().coerceIn(0, count - 1)
                    val hi = (count * 0.80).toInt().coerceIn(lo + 1, count)
                    val trimmedCount = hi - lo

                    val trimL = DoubleArray(trimmedCount) { lVals[order[lo + it]] }.apply { sort() }
                    val trimA = DoubleArray(trimmedCount) { aVals[order[lo + it]] }.apply { sort() }
                    val trimB = DoubleArray(trimmedCount) { bVals[order[lo + it]] }.apply { sort() }

                    val mid = trimmedCount / 2
                    val medianLab = CieLab(trimL[mid], trimA[mid], trimB[mid])
                    labTiles.add(medianLab)
                    if (medianLab.chroma > 14.0 || medianLab.l > 68.0) {
                        highChromaOrDistinctTiles++
                    }
                }
            }

            // Presence heuristic: real cube face has bright/vivid plastic colors, not uniform dark void
            val meanL = labTiles.map { it.l }.average()
            val presence = meanL > 22.0 && highChromaOrDistinctTiles >= 4
            return Triple(labTiles, glareRatios, presence)
        }
    }
}
