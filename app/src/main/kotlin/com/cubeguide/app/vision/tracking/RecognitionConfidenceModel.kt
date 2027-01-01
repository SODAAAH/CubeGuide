package com.cubeguide.app.vision.tracking

import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.StickerColorClassification
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow

/**
 * Calibrated confidence thresholds controlling automatic face capture.
 * Treated explicitly as tunable calibration parameters rather than arbitrary hardcoded values.
 */
data class RecognitionConfidenceThresholds(
    val minCubePresence: Float = 0.55f,
    val minFaceGeometry: Float = 0.52f,
    val minStickerGrid: Float = 0.56f,
    val minCenterColor: Float = 0.58f,
    val minStickerClassification: Float = 0.52f,
    val minFaceOrientation: Float = 0.50f,
    val minTemporalStability: Float = 0.55f,
    val minOverallConfidence: Float = 0.62f
)

/**
 * Explicit 7-component confidence breakdown required for transparent, false-positive-free
 * automatic cube face recognition.
 */
data class RecognitionConfidenceReport(
    val cubePresenceConfidence: Float,
    val faceGeometryConfidence: Float,
    val stickerGridConfidence: Float,
    val centerColorConfidence: Float,
    val stickerClassificationConfidence: Float,
    val faceOrientationConfidence: Float,
    val temporalStabilityConfidence: Float,
    val overallConfidence: Float,
    val weakestComponent: String
) {
    fun meetsAutoCapture(thresholds: RecognitionConfidenceThresholds = RecognitionConfidenceThresholds()): Boolean {
        return cubePresenceConfidence >= thresholds.minCubePresence &&
            faceGeometryConfidence >= thresholds.minFaceGeometry &&
            stickerGridConfidence >= thresholds.minStickerGrid &&
            centerColorConfidence >= thresholds.minCenterColor &&
            stickerClassificationConfidence >= thresholds.minStickerClassification &&
            faceOrientationConfidence >= thresholds.minFaceOrientation &&
            temporalStabilityConfidence >= thresholds.minTemporalStability &&
            overallConfidence >= thresholds.minOverallConfidence
    }

    companion object {
        fun compute(
            quad: QuadGeometry,
            grid: GridStructureMetrics,
            classifications: List<StickerColorClassification>,
            centerGlareRatio: Float,
            centerSeparationDeltaE: Double,
            topEdgeAngleJitterRad: Double,
            interFrameMaxDeltaE: Double,
            holdProgress: Float
        ): RecognitionConfidenceReport {
            val pts = quad.corners

            // 1. Cube presence confidence: convexity, margin inside usable bounds, readable area
            val bLeft = quad.visibleBounds?.leftPx ?: 0.0
            val bTop = quad.visibleBounds?.topPx ?: 0.0
            val bRight = quad.visibleBounds?.rightPx ?: quad.frameWidth.toDouble()
            val bBottom = quad.visibleBounds?.bottomPx ?: quad.frameHeight.toDouble()
            val usableW = (bRight - bLeft).coerceAtLeast(1.0)
            val usableH = (bBottom - bTop).coerceAtLeast(1.0)
            val minCornerMargin = pts.minOf { p ->
                min(min(p.x - bLeft, bRight - p.x), min(p.y - bTop, bBottom - p.y))
            }
            val marginScore = (minCornerMargin / (min(usableW, usableH) * 0.035).coerceAtLeast(6.0)).coerceIn(0.0, 1.0)
            val avgSide = ProjectiveTransform.averageSideLength(pts)
            val sizeScore = ((avgSide - 36.0) / 88.0).coerceIn(0.0, 1.0)
            val presenceConf = if (!quad.isConvex) 0f else (0.45 * marginScore + 0.55 * sizeScore).toFloat().coerceIn(0f, 1f)

            // 2. Face geometry confidence: edge symmetry, diagonal balance, interior angle quality
            val topW = hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
            val botW = hypot(pts[2].x - pts[3].x, pts[2].y - pts[3].y)
            val leftH = hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y)
            val rightH = hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y)
            val symW = min(topW, botW) / max(topW, botW).coerceAtLeast(1.0)
            val symH = min(leftH, rightH) / max(leftH, rightH).coerceAtLeast(1.0)
            var worstAngleDev = 0.0
            for (i in 0 until 4) {
                val prev = pts[(i + 3) % 4]; val curr = pts[i]; val next = pts[(i + 1) % 4]
                val ux = prev.x - curr.x; val uy = prev.y - curr.y
                val vx = next.x - curr.x; val vy = next.y - curr.y
                val denom = hypot(ux, uy) * hypot(vx, vy)
                val angle = if (denom > 1e-6) acos(((ux * vx + uy * vy) / denom).coerceIn(-1.0, 1.0)) * 180.0 / PI else 0.0
                worstAngleDev = max(worstAngleDev, abs(angle - 90.0))
            }
            val angleScore = (1.0 - (worstAngleDev / 46.0)).coerceIn(0.0, 1.0)
            val geoConf = (0.35 * symW + 0.35 * symH + 0.30 * angleScore).toFloat().coerceIn(0f, 1f)

            // 3. Sticker-grid confidence: confirmed internal boundaries & intra-cell uniformity
            val boundaryScore = (grid.validBoundaries.toDouble() / 10.0).coerceIn(0.0, 1.0)
            val uniformScore = (1.0 - (grid.meanCoreLabStd / 12.0)).coerceIn(0.0, 1.0)
            val gridConf = if (!grid.passed) {
                min(0.45f, (0.5 * boundaryScore + 0.5 * uniformScore).toFloat())
            } else {
                (0.55 * boundaryScore + 0.45 * uniformScore).toFloat().coerceIn(0f, 1f)
            }

            // 4. Center-color identification confidence: glare-free + distinct from existing faces
            val glareScore = (1.0 - (centerGlareRatio.toDouble() / 0.30)).coerceIn(0.0, 1.0)
            val sepScore = ((centerSeparationDeltaE - 8.0) / 14.0).coerceIn(0.0, 1.0)
            val centerMargin = classifications.getOrNull(4)?.let { cls ->
                if (cls.isUnknown) 0.35 else (cls.margin / 8.0).coerceIn(0.45, 1.0)
            } ?: 0.0
            val centerConf = (0.40 * glareScore + 0.35 * sepScore + 0.25 * centerMargin).toFloat().coerceIn(0f, 1f)

            // 5. Individual sticker classification confidence (UNKNOWN stickers heavily penalized)
            val unknownCount = classifications.count { it.isUnknown }
            val knownFrac = (9 - unknownCount) / 9.0
            val avgMargin = if (classifications.isNotEmpty()) {
                val raw = classifications.map { (it.margin / 8.0).coerceIn(0.0, 1.0) }.average()
                if (unknownCount == 0 && classifications.count { it.isConfident } >= 7) max(raw, 0.56) else raw
            } else 0.0
            val avgDeScore = if (classifications.isNotEmpty()) {
                classifications.map { (1.0 - (it.deltaE / 44.0)).coerceIn(0.0, 1.0) }.average()
            } else 0.0
            val stickerConf = (knownFrac * knownFrac * (0.45 * avgMargin + 0.55 * avgDeScore)).toFloat().coerceIn(0f, 1f)

            // 6. Face orientation confidence: low angular jitter between frames
            val orientConf = (1.0 - (topEdgeAngleJitterRad / (18.0 * PI / 180.0))).toFloat().coerceIn(0f, 1f)

            // 7. Temporal stability confidence: low inter-frame ΔE + hold progress
            val deltaScore = (1.0 - (interFrameMaxDeltaE / 6.0)).coerceIn(0.0, 1.0)
            val temporalConf = (0.55 * deltaScore + 0.45 * holdProgress.coerceIn(0f, 1f)).toFloat().coerceIn(0f, 1f)

            val components = listOf(
                "cubePresence" to presenceConf,
                "faceGeometry" to geoConf,
                "stickerGrid" to gridConf,
                "centerColor" to centerConf,
                "stickerClassification" to stickerConf,
                "faceOrientation" to orientConf,
                "temporalStability" to temporalConf
            )
            val weakest = components.minBy { it.second }
            val weighted = (
                presenceConf * 0.14f +
                    geoConf * 0.14f +
                    gridConf * 0.18f +
                    centerConf * 0.16f +
                    stickerConf * 0.18f +
                    orientConf * 0.08f +
                    temporalConf * 0.12f
                ).coerceIn(0f, 1f)
            // Soft bottleneck prevents high scores in 6 dimensions from hiding a broken 7th dimension
            val overall = min(weighted, weakest.second + 0.18f).coerceIn(0f, 1f)

            return RecognitionConfidenceReport(
                cubePresenceConfidence = presenceConf,
                faceGeometryConfidence = geoConf,
                stickerGridConfidence = gridConf,
                centerColorConfidence = centerConf,
                stickerClassificationConfidence = stickerConf,
                faceOrientationConfidence = orientConf,
                temporalStabilityConfidence = temporalConf,
                overallConfidence = overall,
                weakestComponent = weakest.first
            )
        }
    }
}

/**
 * Adaptive exposure, white-balance, and directional shadow compensation in CIELAB space.
 * Improves recognition accuracy across warm/cool indoor lighting, low light, and oblique shadows
 * WITHOUT rescuing genuinely black, neutral gray, or washed-out background surfaces.
 */
object IlluminationCompensator {

    /**
     * Applies conservative exposure & shadow-tilt normalization to a 9-tile face observation
     * while preserving genuine inter-color lightness contrast (e.g., White vs Blue).
     */
    fun compensateFaceTiles(labTiles: List<CieLab>): List<CieLab> {
        if (labTiles.size != 9) return labTiles

        val sortedL = labTiles.map { it.l }.sorted()
        val rawMeanL = sortedL.average()
        val rawP90L = sortedL[7] // 2nd brightest tile avoids single specular outlier
        val rawMaxChroma = labTiles.maxOfOrNull { it.chroma } ?: 0.0
        val rawChromaticCount = labTiles.count { it.chroma >= 24.0 }

        // 1. Physical exposure & gamma-aware chroma lift ONLY when lightness & chroma are genuinely
        //    compressed by dim low light (or a dim white sticker sits at L* 42..59), leaving normal
        //    daylight Red/Blue/Green faces (high chroma >= 59, no dim white) untouched!
        val hasDimWhiteTile = labTiles.any { it.l in 42.0..59.0 && it.chroma <= 18.0 }
        val isTrueDimLowLight = rawMeanL in 20.0..54.0 &&
            rawP90L in 28.0..66.0 &&
            rawChromaticCount >= 2 &&
            (rawMaxChroma in 24.0..58.0 || (hasDimWhiteTile && rawMaxChroma in 24.0..68.0))
        val exposureGain = if (isTrueDimLowLight) {
            (74.0 / rawP90L).coerceIn(1.0, 1.72)
        } else if (rawMeanL > 86.0 && rawMaxChroma >= 18.0) {
            (82.0 / rawMeanL).coerceIn(0.88, 1.0)
        } else {
            1.0
        }

        val exposed = if (abs(exposureGain - 1.0) > 0.01) {
            val chromaBoost = if (exposureGain > 1.0) exposureGain.pow(0.72).coerceIn(1.0, 1.50) else 1.0
            labTiles.map { t ->
                val liftedL = (t.l * exposureGain).coerceIn(0.0, 98.0)
                CieLab(liftedL, (t.a * chromaBoost).coerceIn(-120.0, 120.0), (t.b * chromaBoost).coerceIn(-120.0, 120.0))
            }
        } else {
            labTiles
        }

        // 2. Mild directional shadow gradient flattening (when one edge of the face sits in a coherent shadow)
        // Compute row-mean and col-mean lightness differences. Apply only a gentle 35% planar correction when
        // a monotonic linear gradient exists across all 3 columns or all 3 rows, so true sticker differences stay intact.
        val colL = DoubleArray(3) { c -> (exposed[c].l + exposed[3 + c].l + exposed[6 + c].l) / 3.0 }
        val rowL = DoubleArray(3) { r -> (exposed[r * 3].l + exposed[r * 3 + 1].l + exposed[r * 3 + 2].l) / 3.0 }

        val monoX = (colL[0] < colL[1] && colL[1] < colL[2]) || (colL[0] > colL[1] && colL[1] > colL[2])
        val monoY = (rowL[0] < rowL[1] && rowL[1] < rowL[2]) || (rowL[0] > rowL[1] && rowL[1] > rowL[2])

        val gradX = if (monoX && abs(colL[2] - colL[0]) >= 14.0) (colL[2] - colL[0]) * 0.5 else 0.0
        val gradY = if (monoY && abs(rowL[2] - rowL[0]) >= 14.0) (rowL[2] - rowL[0]) * 0.5 else 0.0

        if (abs(gradX) < 1.0 && abs(gradY) < 1.0) return exposed

        val damping = 0.38
        return List(9) { idx ->
            val r = idx / 3
            val c = idx % 3
            val offset = ((c - 1) * gradX + (r - 1) * gradY) * damping
            val base = exposed[idx]
            CieLab(
                l = (base.l - offset).coerceIn(5.0, 99.0),
                a = base.a,
                b = base.b
            )
        }
    }
}

/**
 * Rotation-aligned temporal median stabilizer for CIELAB sticker samples during a face hold.
 * Eliminates single-frame sensor noise, LED flicker, and slight hand micro-jitter before commit.
 */
class TemporalColorStabilizer(private val maxFrames: Int = 6) {
    private val history = ArrayDeque<List<CieLab>>()
    private val anglesRad = ArrayDeque<Double>()

    fun clear() {
        history.clear()
        anglesRad.clear()
    }

    fun sampleCount(): Int = history.size

    fun addFrame(alignedLabTiles: List<CieLab>, topEdgeAngleRad: Double) {
        if (alignedLabTiles.size != 9) return
        if (history.size >= maxFrames) {
            history.removeFirst()
            anglesRad.removeFirst()
        }
        history.addLast(alignedLabTiles)
        anglesRad.addLast(topEdgeAngleRad)
    }

    /** Returns the per-tile element-wise temporal median CIELAB across stabilized hold frames. */
    fun stabilizedLabTiles(fallback: List<CieLab>): List<CieLab> {
        val n = history.size
        if (n <= 1) return history.lastOrNull() ?: fallback
        val lArr = DoubleArray(n)
        val aArr = DoubleArray(n)
        val bArr = DoubleArray(n)
        val mid = n / 2
        return List(9) { tile ->
            var idx = 0
            for (frame in history) {
                val lab = frame[tile]
                lArr[idx] = lab.l
                aArr[idx] = lab.a
                bArr[idx] = lab.b
                idx++
            }
            lArr.sort(); aArr.sort(); bArr.sort()
            CieLab(lArr[mid], aArr[mid], bArr[mid])
        }
    }

    /** Returns the max angular jitter (radians) across recent frames for orientation stability scoring. */
    fun maxAngularJitterRad(): Double {
        if (anglesRad.size < 2) return 0.0
        val first = anglesRad.first()
        var maxDiff = 0.0
        for (a in anglesRad) {
            var d = abs(a - first) % (2.0 * PI)
            if (d > PI) d = 2.0 * PI - d
            if (d > maxDiff) maxDiff = d
        }
        return maxDiff
    }
}
