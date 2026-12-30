package com.cubeguide.app.vision.tracking

import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import com.cubeguide.app.vision.camera.VisibleAnalysisBounds
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.roundToInt

enum class QuadTrackerMode {
    UNLOCKED,
    TRACKING,
    OCCLUDED_GRACE
}

data class TrackingSearchPlan(
    val searchRoi: PixelRect,
    val isFullFrame: Boolean,
    val predictedCorners: List<Pt2D>?,
    val mode: QuadTrackerMode
)

data class TrackerLockUpdate(
    val alignedCorners: List<Pt2D>,
    val smoothedCorners: List<Pt2D>,
    val normalizedMotion: Double,
    val isMovingFast: Boolean,
    val confidence: Float,
    val mode: QuadTrackerMode,
    val wasReacquired: Boolean
)

/**
 * Stateful full-frame Rubik's Cube face tracker.
 *
 * Responsibilities:
 * - Adaptive search scheduling: runs full-frame search when unlocked, switches to a fast
 *   motion-compensated expanded ROI around the tracked cube once locked, and periodically
 *   refreshes full-frame to avoid stale locks or background drift.
 * - Speed-adaptive corner smoothing so the dynamic UI outline stays rock-steady when held
 *   still yet follows brisk hand movement with minimal lag.
 * - Graceful short-occlusion handling (1-2 missed frames) before returning to full-frame search,
 *   never clinging to stale detections or background rectangles.
 */
class FullFrameQuadTracker(
    private val fullRefreshIntervalFrames: Int = 8,
    private val maxOcclusionGraceFrames: Int = 2,
    private val maxOcclusionGraceMs: Long = 260L
) {
    var mode: QuadTrackerMode = QuadTrackerMode.UNLOCKED
        private set

    var lastRawCorners: List<Pt2D>? = null
        private set

    var smoothedCorners: List<Pt2D>? = null
        private set

    var trackingConfidence: Float = 0f
        private set

    private var vx: Double = 0.0
    private var vy: Double = 0.0
    private var lastUpdateMs: Long = 0L
    private var framesSinceFullSearch: Int = 0
    private var consecutiveTrackedFrames: Int = 0
    private var consecutiveMissedFrames: Int = 0

    fun reset() {
        mode = QuadTrackerMode.UNLOCKED
        lastRawCorners = null
        smoothedCorners = null
        trackingConfidence = 0f
        vx = 0.0
        vy = 0.0
        lastUpdateMs = 0L
        framesSinceFullSearch = 0
        consecutiveTrackedFrames = 0
        consecutiveMissedFrames = 0
    }

    /**
     * Computes the next search window: full visible frame when unlocked/refreshing, or a fast
     * motion-compensated expanded ROI around the predicted cube face when stably locked.
     */
    fun nextSearchPlan(
        frameWidth: Int,
        frameHeight: Int,
        visibleBounds: VisibleAnalysisBounds?,
        nowMs: Long
    ): TrackingSearchPlan {
        val fullRect = visibleBounds?.toPixelRect(frameWidth, frameHeight)
            ?: PixelRect(0, 0, frameWidth, frameHeight)

        val prev = lastRawCorners
        if (prev == null || mode == QuadTrackerMode.UNLOCKED) {
            framesSinceFullSearch = 0
            return TrackingSearchPlan(fullRect, isFullFrame = true, predictedCorners = null, mode = QuadTrackerMode.UNLOCKED)
        }

        // Expire stale grace window cleanly
        if (mode == QuadTrackerMode.OCCLUDED_GRACE &&
            (consecutiveMissedFrames > maxOcclusionGraceFrames || (nowMs - lastUpdateMs) > maxOcclusionGraceMs)
        ) {
            reset()
            return TrackingSearchPlan(fullRect, isFullFrame = true, predictedCorners = null, mode = QuadTrackerMode.UNLOCKED)
        }

        // Periodic full-frame refresh prevents stale/background lock drift
        if (framesSinceFullSearch >= fullRefreshIntervalFrames || trackingConfidence < 0.45f) {
            framesSinceFullSearch = 0
            val predicted = predictCorners(prev, nowMs, frameWidth, frameHeight)
            return TrackingSearchPlan(fullRect, isFullFrame = true, predictedCorners = predicted, mode = mode)
        }

        val predicted = predictCorners(prev, nowMs, frameWidth, frameHeight)
        val minX = predicted.minOf { it.x }.roundToInt().coerceIn(0, frameWidth - 1)
        val minY = predicted.minOf { it.y }.roundToInt().coerceIn(0, frameHeight - 1)
        val maxX = predicted.maxOf { it.x }.roundToInt().coerceIn(minX + 1, frameWidth)
        val maxY = predicted.maxOf { it.y }.roundToInt().coerceIn(minY + 1, frameHeight)
        val baseRect = PixelRect(minX, minY, maxX - minX, maxY - minY)

        // Expand ROI enough to include adjacent cube faces sharing an edge (up to ~1.05x face width)
        // so simultaneous multi-face detection never starves a second visible face during hold frames.
        val expandRatio = if (mode == QuadTrackerMode.OCCLUDED_GRACE) 1.25f else 1.10f
        val roi = PreviewToAnalysisMapper.expandClamped(
            rect = baseRect,
            expandRatio = expandRatio,
            frameWidth = frameWidth,
            frameHeight = frameHeight,
            minSizePx = 180
        )

        // Intersect ROI with visible bounds so we don't chase off-screen regions
        val ix0 = max(roi.x, fullRect.x)
        val iy0 = max(roi.y, fullRect.y)
        val ix1 = minOf(roi.x + roi.width, fullRect.x + fullRect.width)
        val iy1 = minOf(roi.y + roi.height, fullRect.y + fullRect.height)
        val clampedRoi = if (ix1 - ix0 >= 120 && iy1 - iy0 >= 120) {
            PixelRect(ix0, iy0, ix1 - ix0, iy1 - iy0)
        } else {
            fullRect
        }

        framesSinceFullSearch++
        return TrackingSearchPlan(
            searchRoi = clampedRoi,
            isFullFrame = clampedRoi.area >= fullRect.area * 0.85,
            predictedCorners = predicted,
            mode = mode
        )
    }

    /**
     * Records a Gate-1 + Gate-2 verified cube face detection, aligning corner order temporally,
     * estimating motion velocity, and applying speed-adaptive corner smoothing.
     */
    fun updateWithVerifiedQuad(
        rawCorners: List<Pt2D>,
        verificationQuality: Float,
        nowMs: Long
    ): TrackerLockUpdate {
        val prevRaw = lastRawCorners
        val wasReacquired = mode != QuadTrackerMode.TRACKING || prevRaw == null
        val aligned = ProjectiveTransform.orderQuadClockwise(rawCorners, referencePrev = prevRaw)
        val avgSide = ProjectiveTransform.averageSideLength(aligned).coerceAtLeast(1.0)

        var maxCornerDisp = 0.0
        if (prevRaw != null && prevRaw.size == 4) {
            for (i in 0 until 4) {
                val d = hypot(aligned[i].x - prevRaw[i].x, aligned[i].y - prevRaw[i].y)
                if (d > maxCornerDisp) maxCornerDisp = d
            }
            val dtSec = ((nowMs - lastUpdateMs).coerceIn(16L, 400L)) / 1000.0
            val prevCx = prevRaw.sumOf { it.x } * 0.25
            val prevCy = prevRaw.sumOf { it.y } * 0.25
            val currCx = aligned.sumOf { it.x } * 0.25
            val currCy = aligned.sumOf { it.y } * 0.25
            val instVx = ((currCx - prevCx) / dtSec).coerceIn(-900.0, 900.0)
            val instVy = ((currCy - prevCy) / dtSec).coerceIn(-900.0, 900.0)
            vx = vx * 0.55 + instVx * 0.45
            vy = vy * 0.55 + instVy * 0.45
        } else {
            vx = 0.0
            vy = 0.0
        }

        val normalizedMotion = maxCornerDisp / avgSide
        val isMovingFast = !wasReacquired && normalizedMotion > FAST_MOTION_RATIO

        // Speed-adaptive exponential corner filter:
        // Small jitter -> alpha ~ 0.30 (rock-steady overlay); deliberate motion -> alpha up to 0.88 (zero lag).
        val prevSmooth = smoothedCorners
        val nextSmooth = if (prevSmooth == null || normalizedMotion > 0.35) {
            aligned
        } else {
            val alpha = (0.28 + normalizedMotion * 4.5).coerceIn(0.28, 0.90)
            List(4) { i ->
                Pt2D(
                    x = prevSmooth[i].x + alpha * (aligned[i].x - prevSmooth[i].x),
                    y = prevSmooth[i].y + alpha * (aligned[i].y - prevSmooth[i].y)
                )
            }
        }

        lastRawCorners = aligned
        smoothedCorners = nextSmooth
        lastUpdateMs = nowMs
        consecutiveMissedFrames = 0
        consecutiveTrackedFrames = (consecutiveTrackedFrames + 1).coerceAtMost(1000)
        mode = QuadTrackerMode.TRACKING

        val continuityBoost = (consecutiveTrackedFrames.coerceAtMost(4) / 4.0f) * 0.25f
        val motionPenalty = (normalizedMotion.toFloat() * 0.8f).coerceIn(0f, 0.25f)
        trackingConfidence = (verificationQuality.coerceIn(0.3f, 1f) * 0.75f + continuityBoost - motionPenalty)
            .coerceIn(0.2f, 1.0f)

        return TrackerLockUpdate(
            alignedCorners = aligned,
            smoothedCorners = nextSmooth,
            normalizedMotion = normalizedMotion,
            isMovingFast = isMovingFast,
            confidence = trackingConfidence,
            mode = mode,
            wasReacquired = wasReacquired
        )
    }

    /**
     * Handles a frame where no verified cube face was found. Keeps a brief grace state for
     * momentary blur/occlusion, then drops cleanly back to UNLOCKED full-frame search.
     */
    fun updateMissedFrame(nowMs: Long): QuadTrackerMode {
        if (mode == QuadTrackerMode.UNLOCKED || lastRawCorners == null) {
            reset()
            return QuadTrackerMode.UNLOCKED
        }
        consecutiveMissedFrames++
        consecutiveTrackedFrames = 0
        trackingConfidence = (trackingConfidence * 0.45f).coerceAtLeast(0f)
        vx *= 0.5
        vy *= 0.5

        if (consecutiveMissedFrames > maxOcclusionGraceFrames || (nowMs - lastUpdateMs) > maxOcclusionGraceMs) {
            reset()
            return QuadTrackerMode.UNLOCKED
        }
        mode = QuadTrackerMode.OCCLUDED_GRACE
        return mode
    }

    /**
     * Returns a continuity bonus in [0..1] for candidates near the predicted tracked location,
     * helping multi-candidate ranking stay glued to the user's cube rather than jumping to clutter.
     */
    fun spatialContinuityScore(candidateCorners: List<Pt2D>, nowMs: Long): Double {
        val prev = lastRawCorners ?: return 0.0
        if (mode == QuadTrackerMode.UNLOCKED) return 0.0
        val predicted = predictCorners(prev, nowMs, Int.MAX_VALUE / 2, Int.MAX_VALUE / 2)
        val overlap = ProjectiveTransform.quadBoundsOverlapRatio(candidateCorners, predicted)
        val prevCx = predicted.sumOf { it.x } * 0.25
        val prevCy = predicted.sumOf { it.y } * 0.25
        val candCx = candidateCorners.sumOf { it.x } * 0.25
        val candCy = candidateCorners.sumOf { it.y } * 0.25
        val side = ProjectiveTransform.averageSideLength(predicted).coerceAtLeast(40.0)
        val distRatio = hypot(candCx - prevCx, candCy - prevCy) / side
        val proxScore = (1.0 - distRatio * 0.65).coerceIn(0.0, 1.0)
        return (overlap * 0.65 + proxScore * 0.35).coerceIn(0.0, 1.0)
    }

    private fun predictCorners(
        prev: List<Pt2D>,
        nowMs: Long,
        frameWidth: Int,
        frameHeight: Int
    ): List<Pt2D> {
        val dtSec = ((nowMs - lastUpdateMs).coerceIn(0L, 140L)) / 1000.0
        val dx = (vx * dtSec).coerceIn(-80.0, 80.0)
        val dy = (vy * dtSec).coerceIn(-80.0, 80.0)
        return prev.map { p ->
            Pt2D(
                x = (p.x + dx).coerceIn(0.0, frameWidth.toDouble()),
                y = (p.y + dy).coerceIn(0.0, frameHeight.toDouble())
            )
        }
    }

    companion object {
        const val FAST_MOTION_RATIO = 0.065
    }
}
