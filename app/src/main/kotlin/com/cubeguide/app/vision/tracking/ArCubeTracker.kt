package com.cubeguide.app.vision.tracking

import androidx.camera.core.ImageProxy
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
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
    fun scaledTo(targetW: Int, targetH: Int): CameraIntrinsics {
        if (width <= 0 || height <= 0) return defaultFor(targetW, targetH)
        val sx = targetW.toDouble() / width.toDouble()
        val sy = targetH.toDouble() / height.toDouble()
        return CameraIntrinsics(fx * sx, fy * sy, cx * sx, cy * sy, targetW, targetH)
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
    val timestampMs: Long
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
class ArCubeTracker {

    private val yuvConverter = CameraYuvConverter()
    private val poseFilter = OneEuroPoseFilter(minCutoffHz = 1.0, betaPos = 0.05, betaRot = 0.08)
    private val warpedFace = Mat(240, 240, CvType.CV_8UC3)
    private val blurredFace = Mat(240, 240, CvType.CV_8UC3)

    private var lastLockedMs: Long = 0L
    private var lastAnalyzedMs: Long = 0L
    private var prevQuadBounds: Rect? = null
    private var stableOrientation: CubeOrientation = CubeOrientation.IDENTITY
    private var candidateOrientation: CubeOrientation? = null
    private var candidateOrientationFrames: Int = 0
    private var lastModelView = FloatArray(16)
    private var lastProjection = FloatArray(16)

    // Standard 57 mm Rubik's Cube front-face 3D object points (+Z = +28.5 mm toward camera)
    // OpenCV IPPE_SQUARE requires clockwise order in local plane: TL, TR, BR, BL
    private val squareObjectPoints: MatOfPoint3f by lazy {
        val h = 0.0285 // half of 57 mm in meters
        MatOfPoint3f(
            Point3(-h,  h, h), // TL
            Point3( h,  h, h), // TR
            Point3( h, -h, h), // BR
            Point3(-h, -h, h)  // BL
        )
    }

    fun reset(initialOrientation: CubeOrientation = CubeOrientation.IDENTITY) {
        poseFilter.reset()
        prevQuadBounds = null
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
        targetIntervalMs: Long = 33L
    ): TrackedCubePose? {
        val nowMs = System.currentTimeMillis()
        if (nowMs - lastAnalyzedMs < targetIntervalMs) return null
        lastAnalyzedMs = nowMs

        if (!OpenCvInitializer.ensureInitialized()) {
            return lostPose(nowMs)
        }

        // Subsample by 2 on high-res streams so CV runs smoothly in <8 ms on Snapdragon 7s Gen 2
        val step = if (image.width >= 960 || image.height >= 960) 2 else 1
        val rgb = yuvConverter.toUprightRgbMat(image, step = step) ?: return lostPose(nowMs)
        val w = rgb.cols()
        val h = rgb.rows()
        if (w < 120 || h < 120) return lostPose(nowMs)

        val intrinsics = rawIntrinsics?.scaledTo(w, h) ?: CameraIntrinsics.defaultFor(w, h)

        // Stage 1 / Stage 2 adaptive search ROI (1.45x expanded crop around last locked box;
        // full-frame search when acquiring with zero artificial center cropping)
        val searchRect = prevQuadBounds?.let { b ->
            val padX = (b.width * 0.38).toInt().coerceAtLeast(28)
            val padY = (b.height * 0.38).toInt().coerceAtLeast(28)
            val x0 = (b.x - padX).coerceAtLeast(0)
            val y0 = (b.y - padY).coerceAtLeast(0)
            val x1 = (b.x + b.width + padX).coerceAtMost(w)
            val y1 = (b.y + b.height + padY).coerceAtMost(h)
            if (x1 - x0 >= 64 && y1 - y0 >= 64) Rect(x0, y0, x1 - x0, y1 - y0) else null
        } ?: Rect(0, 0, w, h)

        val roi = Mat(rgb, searchRect)
        var localQuad = CubeFaceAnalyzer.detectBestFaceQuad(roi, fullFrameArea = w.toDouble() * h.toDouble())
        roi.release()

        // If tight tracking ROI missed (e.g., rapid hand move), immediately retry full-frame!
        var activeSearchRect = searchRect
        if (localQuad == null && prevQuadBounds != null) {
            activeSearchRect = Rect(0, 0, w, h)
            localQuad = CubeFaceAnalyzer.detectBestFaceQuad(rgb, fullFrameArea = w.toDouble() * h.toDouble())
        }

        if (localQuad == null) {
            val lostElapsed = nowMs - lastLockedMs
            if (lostElapsed > LOSS_TIMEOUT_MS) {
                prevQuadBounds = null
                poseFilter.reset()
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

        val fullQuad = Array(4) { i ->
            Point(localQuad[i].x + activeSearchRect.x, localQuad[i].y + activeSearchRect.y)
        }
        val minX = fullQuad.minOf { it.x }.toInt().coerceIn(0, w - 1)
        val minY = fullQuad.minOf { it.y }.toInt().coerceIn(0, h - 1)
        val maxX = fullQuad.maxOf { it.x }.toInt().coerceIn(minX + 1, w)
        val maxY = fullQuad.maxOf { it.y }.toInt().coerceIn(minY + 1, h)
        prevQuadBounds = Rect(minX, minY, maxX - minX, maxY - minY)

        // Closed-form planar pose via OpenCV SOLVEPNP_IPPE_SQUARE
        val poseResult = solvePlanarIppeSquare(fullQuad, intrinsics, poseFilter.lastQuaternion)
            ?: return lostPose(nowMs)

        val (rawT, rawQ, reprojErr) = poseResult
        if (reprojErr > 12.0 || rawT[2] !in 0.08..1.20) {
            return lostPose(nowMs)
        }

        // Smooth translation & orientation with speed-adaptive 1€ Filter
        val (smoothT, smoothQ) = poseFilter.filter(
            rawT[0], rawT[1], rawT[2],
            rawQ,
            nowMs / 1000.0
        )

        val mvGl = buildOpenGlModelView(smoothQ.toRotationMatrix3x3(), smoothT)
        val projGl = buildOpenGlProjection(intrinsics, near = 0.02f, far = 4.0f)
        lastModelView = mvGl
        lastProjection = projGl
        lastLockedMs = nowMs

        // Warp front face -> sample 9 CIELAB tiles -> classify with scan-calibrated profile
        val srcMat = MatOfPoint2f(*fullQuad)
        val dstMat = MatOfPoint2f(
            Point(0.0, 0.0),
            Point(239.0, 0.0),
            Point(239.0, 239.0),
            Point(0.0, 239.0)
        )
        val hMat = Imgproc.getPerspectiveTransform(srcMat, dstMat)
        Imgproc.warpPerspective(rgb, warpedFace, hMat, Size(240.0, 240.0))
        srcMat.release(); dstMat.release(); hMat.release()

        Imgproc.medianBlur(warpedFace, blurredFace, 5)
        val (labTiles, _, _) = CubeFaceAnalyzer.sampleNineTilesTrimmedLab(blurredFace)
        val observedColors = labTiles.map { colorProfile.classifySingle(it).first }

        // 24-Orientation match with 3-frame hysteresis against expected state S_t
        val ranked = CubeOrientation.matchFrontFace(expectedState, observedColors)
        val bestMatch = ranked.firstOrNull()
        val secondMatch = ranked.getOrNull(1)
        if (bestMatch != null && bestMatch.second >= 7 &&
            (secondMatch == null || bestMatch.second > secondMatch.second)
        ) {
            if (bestMatch.first.id == candidateOrientation?.id) {
                candidateOrientationFrames++
                if (candidateOrientationFrames >= 3) {
                    stableOrientation = bestMatch.first
                }
            } else {
                candidateOrientation = bestMatch.first
                candidateOrientationFrames = 1
            }
        }

        val conf = ((1.0 - reprojErr / 12.0).coerceIn(0.3, 1.0) *
            ((bestMatch?.second ?: 5) / 9.0).coerceIn(0.5, 1.0)).toFloat()

        return TrackedCubePose(
            status = TrackingStatus.LOCKED_6DOF,
            glModelViewMatrix = mvGl,
            glProjectionMatrix = projGl,
            orientation24 = stableOrientation,
            observedFrontColors = observedColors,
            reprojectionErrorPx = reprojErr,
            confidence = conf,
            timestampMs = nowMs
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
                squareObjectPoints,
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
                    bestT = tArr.copyOf()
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
        yuvConverter.release()
        warpedFace.release()
        blurredFace.release()
        squareObjectPoints.release()
    }

    companion object {
        private const val LOSS_TIMEOUT_MS = 280L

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
