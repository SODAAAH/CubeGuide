package com.cubeguide.app.vision.hybrid

import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.MatOfByte
import org.opencv.core.MatOfFloat
import org.opencv.core.MatOfPoint2f
import org.opencv.core.Point
import org.opencv.core.Size
import org.opencv.core.TermCriteria
import org.opencv.imgproc.Imgproc
import org.opencv.video.Video
import kotlin.math.hypot
import kotlin.math.max

/**
 * Decision emitted by `HybridRedetectionScheduler` so neural / full-frame detection NEVER
 * runs unnecessarily on every camera frame, adapting cadence to hardware tier, thermal pressure,
 * and live optical-flow tracking confidence.
 */
enum class HybridFrameAction {
    TRACK_WITH_OPTICAL_FLOW,
    RUN_FULL_REDETECTION
}

/**
 * Pure-Kotlin adaptive cadence scheduler governing when to reuse lightweight corner optical flow
 * vs when to trigger neural/full-frame redetection.
 */
class HybridRedetectionScheduler {
    private var framesSinceRedetection: Int = 999
    private var lastRedetectionMs: Long = 0L

    fun reset() {
        framesSinceRedetection = 999
        lastRedetectionMs = 0L
    }

    fun decide(
        hasActiveFlowTrack: Boolean,
        flowConfidence: Float,
        sceneChangedSignificantly: Boolean,
        profile: AdaptiveRuntimeProfile,
        nowMs: Long
    ): HybridFrameAction {
        val intervalFrames = profile.neuralRedetectIntervalFrames.coerceAtLeast(3)
        val maxIntervalMs = (intervalFrames * profile.scannerMinIntervalMs).coerceIn(240L, 1200L)
        val mustRedetect = !hasActiveFlowTrack ||
            flowConfidence < 0.62f ||
            sceneChangedSignificantly ||
            framesSinceRedetection >= intervalFrames ||
            (nowMs - lastRedetectionMs) >= maxIntervalMs

        return if (mustRedetect) {
            framesSinceRedetection = 0
            lastRedetectionMs = nowMs
            HybridFrameAction.RUN_FULL_REDETECTION
        } else {
            framesSinceRedetection += 1
            HybridFrameAction.TRACK_WITH_OPTICAL_FLOW
        }
    }
}

data class OpticalFlowTrackResult(
    val corners: List<Pt2D>,
    val confidence: Float,
    val meanForwardBackwardErrorPx: Double,
    val meanDisplacementPx: Double
)

/**
 * Continuous sub-pixel corner tracker powered by OpenCV Pyramidal Lucas-Kanade Optical Flow
 * (`Video.calcOpticalFlowPyrLK`) with bidirectional forward-backward consistency gating.
 *
 * Tracks the 4 face corners + 4 mid-edge anchors at <3 ms/frame between periodic detection passes,
 * immediately flagging tracking loss when forward-backward error exceeds 2.5 px or convexity breaks.
 */
class OpticalFlowCornerTracker {
    private var prevGray: Mat? = null
    private var currGray: Mat? = null
    private var trackedCorners: List<Pt2D>? = null

    private val winSize = Size(15.0, 15.0)
    private val criteria = TermCriteria(TermCriteria.COUNT or TermCriteria.EPS, 20, 0.03)

    fun hasTrack(): Boolean = trackedCorners != null && prevGray != null && !(prevGray?.empty() ?: true)

    fun seed(rgbFrame: Mat, corners: List<Pt2D>) {
        if (corners.size != 4 || rgbFrame.empty()) return
        val g = prevGray ?: Mat().also { prevGray = it }
        Imgproc.cvtColor(rgbFrame, g, Imgproc.COLOR_RGB2GRAY)
        trackedCorners = corners
    }

    /**
     * Propagates the 4 face corners from the previous frame into `rgbFrame` via forward-backward
     * pyramidal Lucas-Kanade optical flow. Returns `null` if flow degrades or geometry becomes invalid.
     */
    fun track(rgbFrame: Mat): OpticalFlowTrackResult? {
        val pGray = prevGray ?: return null
        val prevPtsList = trackedCorners ?: return null
        if (pGray.empty() || rgbFrame.empty() || prevPtsList.size != 4) return null
        if (pGray.rows() != rgbFrame.rows() || pGray.cols() != rgbFrame.cols()) {
            reset()
            return null
        }

        val cGray = currGray ?: Mat().also { currGray = it }
        Imgproc.cvtColor(rgbFrame, cGray, Imgproc.COLOR_RGB2GRAY)

        // Track 4 corners + 4 mid-edge stabilizers (8 points total)
        val seedPoints = Array(8) { idx ->
            if (idx < 4) {
                Point(prevPtsList[idx].x, prevPtsList[idx].y)
            } else {
                val a = prevPtsList[idx - 4]
                val b = prevPtsList[(idx - 3) % 4]
                Point(0.5 * (a.x + b.x), 0.5 * (a.y + b.y))
            }
        }

        val p0 = MatOfPoint2f(*seedPoints)
        val p1 = MatOfPoint2f()
        val p0Back = MatOfPoint2f()
        val stFwd = MatOfByte()
        val stBwd = MatOfByte()
        val errFwd = MatOfFloat()
        val errBwd = MatOfFloat()

        try {
            Video.calcOpticalFlowPyrLK(pGray, cGray, p0, p1, stFwd, errFwd, winSize, 2, criteria)
            Video.calcOpticalFlowPyrLK(cGray, pGray, p1, p0Back, stBwd, errBwd, winSize, 2, criteria)

            val fwdStatus = stFwd.toArray()
            val bwdStatus = stBwd.toArray()
            val nextArr = p1.toArray()
            val backArr = p0Back.toArray()

            if (nextArr.size < 4 || backArr.size < 4) return null

            var fbSum = 0.0
            var dispSum = 0.0
            val nextCorners = ArrayList<Pt2D>(4)
            val w = rgbFrame.cols().toDouble()
            val h = rgbFrame.rows().toDouble()

            for (i in 0 until 4) {
                if (fwdStatus[i].toInt() != 1 || bwdStatus[i].toInt() != 1) return null
                val nx = nextArr[i].x
                val ny = nextArr[i].y
                if (nx !in 1.0..(w - 2.0) || ny !in 1.0..(h - 2.0)) return null
                val fbErr = hypot(seedPoints[i].x - backArr[i].x, seedPoints[i].y - backArr[i].y)
                if (fbErr > MAX_FB_ERROR_PX) return null
                fbSum += fbErr
                dispSum += hypot(nx - seedPoints[i].x, ny - seedPoints[i].y)
                nextCorners.add(Pt2D(nx, ny))
            }

            val ordered = ProjectiveTransform.orderQuadClockwise(nextCorners, referencePrev = prevPtsList)
            if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) return null
            val side = ProjectiveTransform.averageSideLength(ordered)
            if (side < 36.0) return null

            val meanFb = fbSum / 4.0
            val meanDisp = dispSum / 4.0
            val conf = (1.0 - meanFb / MAX_FB_ERROR_PX).coerceIn(0.0, 1.0).toFloat()

            // Swap gray buffers without allocating new Mats
            val tmp = prevGray
            prevGray = cGray
            currGray = tmp
            trackedCorners = ordered

            return OpticalFlowTrackResult(
                corners = ordered,
                confidence = conf,
                meanForwardBackwardErrorPx = meanFb,
                meanDisplacementPx = meanDisp
            )
        } finally {
            p0.release(); p1.release(); p0Back.release()
            stFwd.release(); stBwd.release(); errFwd.release(); errBwd.release()
        }
    }

    fun reset() {
        trackedCorners = null
    }

    fun release() {
        trackedCorners = null
        prevGray?.release(); prevGray = null
        currGray?.release(); currGray = null
    }

    companion object {
        const val MAX_FB_ERROR_PX = 2.5
    }
}
