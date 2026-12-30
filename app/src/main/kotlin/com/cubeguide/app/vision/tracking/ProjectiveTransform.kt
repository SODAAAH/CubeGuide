package com.cubeguide.app.vision.tracking

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min

/**
 * Pure-Kotlin 8-DoF planar projective homography, perspective RGB warper, and rotation-safe
 * quadrilateral corner ordering.
 *
 * Used for:
 * - Perspective-exact rectification of arbitrarily rotated/tilted cube faces on JVM & Android.
 * - Perspective-exact 3x3 internal grid projection for the dynamic ScannerScreen overlay.
 * - Rotation-invariant clockwise corner ordering that never jumps 90° across 45° diagonals.
 */
object ProjectiveTransform {

    /**
     * Orders 4 convex quadrilateral corners strictly clockwise in image coordinates (+X right, +Y down).
     *
     * When `referencePrev` is provided (active tracking), selects the cyclic shift (0..3) minimizing
     * total corner displacement from the previous frame, eliminating 90° jumps when held near 45°.
     * Otherwise chooses the corner closest to the top-left direction (-3*PI/4 around centroid).
     */
    fun orderQuadClockwise(pts: List<Pt2D>, referencePrev: List<Pt2D>? = null): List<Pt2D> {
        require(pts.size == 4)
        val cx = (pts[0].x + pts[1].x + pts[2].x + pts[3].x) * 0.25
        val cy = (pts[0].y + pts[1].y + pts[2].y + pts[3].y) * 0.25

        // In screen coordinates (+X right, +Y down), ascending atan2(y - cy, x - cx) walks clockwise:
        // TL (-135°) -> TR (-45°) -> BR (+45°) -> BL (+135°).
        val cw = pts.sortedBy { atan2(it.y - cy, it.x - cx) }

        if (referencePrev != null && referencePrev.size == 4) {
            var bestShift = 0
            var bestCost = Double.POSITIVE_INFINITY
            for (shift in 0 until 4) {
                var cost = 0.0
                for (i in 0 until 4) {
                    val c = cw[(i + shift) % 4]
                    val p = referencePrev[i]
                    val dx = c.x - p.x
                    val dy = c.y - p.y
                    cost += dx * dx + dy * dy
                }
                if (cost < bestCost) {
                    bestCost = cost
                    bestShift = shift
                }
            }
            return List(4) { i -> cw[(i + bestShift) % 4] }
        }

        // Default canonical start: corner whose angle around centroid is closest to -3*PI/4 (TL)
        val targetAngle = -0.75 * PI
        var bestIdx = 0
        var bestAngDiff = Double.POSITIVE_INFINITY
        for (i in 0 until 4) {
            val a = atan2(cw[i].y - cy, cw[i].x - cx)
            var d = abs(a - targetAngle)
            if (d > PI) d = 2.0 * PI - d
            if (d < bestAngDiff) {
                bestAngDiff = d
                bestIdx = i
            }
        }
        return List(4) { i -> cw[(i + bestIdx) % 4] }
    }

    /**
     * Strictly verifies that 4 ordered vertices form a non-degenerate convex quadrilateral.
     */
    fun isStrictlyConvexQuad(pts: List<Pt2D>): Boolean {
        if (pts.size != 4) return false
        var sign = 0.0
        for (i in 0 until 4) {
            val a = pts[i]
            val b = pts[(i + 1) % 4]
            val c = pts[(i + 2) % 4]
            val cross = (b.x - a.x) * (c.y - b.y) - (b.y - a.y) * (c.x - b.x)
            if (abs(cross) < 1e-4) return false
            if (sign == 0.0) {
                sign = cross
            } else if (sign * cross < 0.0) {
                return false
            }
        }
        return true
    }

    /**
     * Computes 3x3 planar homography H (row-major 9 doubles, H[8] = 1.0) mapping `src[i]` -> `dst[i]`.
     * Returns null if points are collinear or degenerate.
     */
    fun computeHomography(src: List<Pt2D>, dst: List<Pt2D>): DoubleArray? {
        if (src.size != 4 || dst.size != 4) return null
        val a = Array(8) { DoubleArray(9) }
        for (i in 0 until 4) {
            val x = src[i].x
            val y = src[i].y
            val u = dst[i].x
            val v = dst[i].y

            val r1 = 2 * i
            a[r1][0] = x; a[r1][1] = y; a[r1][2] = 1.0
            a[r1][3] = 0.0; a[r1][4] = 0.0; a[r1][5] = 0.0
            a[r1][6] = -u * x; a[r1][7] = -u * y; a[r1][8] = u

            val r2 = 2 * i + 1
            a[r2][0] = 0.0; a[r2][1] = 0.0; a[r2][2] = 0.0
            a[r2][3] = x; a[r2][4] = y; a[r2][5] = 1.0
            a[r2][6] = -v * x; a[r2][7] = -v * y; a[r2][8] = v
        }

        // Gaussian elimination with partial pivoting
        for (col in 0 until 8) {
            var pivot = col
            var maxAbs = abs(a[col][col])
            for (r in col + 1 until 8) {
                val v = abs(a[r][col])
                if (v > maxAbs) {
                    maxAbs = v
                    pivot = r
                }
            }
            if (maxAbs < 1e-10) return null
            if (pivot != col) {
                val tmp = a[col]
                a[col] = a[pivot]
                a[pivot] = tmp
            }

            val diag = a[col][col]
            for (c in col until 9) a[col][c] /= diag

            for (r in 0 until 8) {
                if (r == col) continue
                val factor = a[r][col]
                if (abs(factor) < 1e-14) continue
                for (c in col until 9) {
                    a[r][c] -= factor * a[col][c]
                }
            }
        }

        return doubleArrayOf(
            a[0][8], a[1][8], a[2][8],
            a[3][8], a[4][8], a[5][8],
            a[6][8], a[7][8], 1.0
        )
    }

    fun projectPoint(h: DoubleArray, x: Double, y: Double): Pt2D {
        val w = h[6] * x + h[7] * y + h[8]
        val invW = if (abs(w) < 1e-9) 1.0 else 1.0 / w
        val px = (h[0] * x + h[1] * y + h[2]) * invW
        val py = (h[3] * x + h[4] * y + h[5]) * invW
        return Pt2D(px, py)
    }

    /**
     * Warps the quadrilateral `srcCorners` (ordered CW: TL, TR, BR, BL) from `frame` into a
     * canonical `outSize x outSize` RGB PatchRgb using exact inverse projective mapping and
     * bilinear interpolation.
     */
    fun warpPerspectiveRgb(
        frame: PatchRgb,
        srcCorners: List<Pt2D>,
        outSize: Int = CubeScanPipeline.PATCH_SIZE,
        reusableOut: ByteArray? = null
    ): PatchRgb? {
        if (srcCorners.size != 4 || outSize < 16) return null
        val maxIdx = (outSize - 1).toDouble()
        val dstSquare = listOf(
            Pt2D(0.0, 0.0),
            Pt2D(maxIdx, 0.0),
            Pt2D(maxIdx, maxIdx),
            Pt2D(0.0, maxIdx)
        )
        // Compute inverse homography: canonical patch (u, v) -> full frame (sx, sy)
        val hInv = computeHomography(dstSquare, srcCorners) ?: return null

        val needed = outSize * outSize * 3
        val outBytes = if (reusableOut != null && reusableOut.size >= needed) reusableOut else ByteArray(needed)
        val fw = frame.width
        val fh = frame.height
        val srcRgb = frame.rgb
        val maxX = fw - 1
        val maxY = fh - 1

        var outOff = 0
        for (v in 0 until outSize) {
            val vd = v.toDouble()
            val rowNumX = hInv[1] * vd + hInv[2]
            val rowNumY = hInv[4] * vd + hInv[5]
            val rowDen = hInv[7] * vd + hInv[8]

            for (u in 0 until outSize) {
                val ud = u.toDouble()
                val den = hInv[6] * ud + rowDen
                val invDen = if (abs(den) < 1e-9) 1.0 else 1.0 / den
                val sx = (hInv[0] * ud + rowNumX) * invDen
                val sy = (hInv[3] * ud + rowNumY) * invDen

                val x0 = sx.toInt().coerceIn(0, maxX)
                val y0 = sy.toInt().coerceIn(0, maxY)
                val x1 = min(x0 + 1, maxX)
                val y1 = min(y0 + 1, maxY)
                val fx = (sx - x0).coerceIn(0.0, 1.0)
                val fy = (sy - y0).coerceIn(0.0, 1.0)

                val w00 = (1.0 - fx) * (1.0 - fy)
                val w10 = fx * (1.0 - fy)
                val w01 = (1.0 - fx) * fy
                val w11 = fx * fy

                val o00 = (y0 * fw + x0) * 3
                val o10 = (y0 * fw + x1) * 3
                val o01 = (y1 * fw + x0) * 3
                val o11 = (y1 * fw + x1) * 3

                val r = (srcRgb[o00].toInt() and 0xFF) * w00 +
                    (srcRgb[o10].toInt() and 0xFF) * w10 +
                    (srcRgb[o01].toInt() and 0xFF) * w01 +
                    (srcRgb[o11].toInt() and 0xFF) * w11
                val g = (srcRgb[o00 + 1].toInt() and 0xFF) * w00 +
                    (srcRgb[o10 + 1].toInt() and 0xFF) * w10 +
                    (srcRgb[o01 + 1].toInt() and 0xFF) * w01 +
                    (srcRgb[o11 + 1].toInt() and 0xFF) * w11
                val b = (srcRgb[o00 + 2].toInt() and 0xFF) * w00 +
                    (srcRgb[o10 + 2].toInt() and 0xFF) * w10 +
                    (srcRgb[o01 + 2].toInt() and 0xFF) * w01 +
                    (srcRgb[o11 + 2].toInt() and 0xFF) * w11

                outBytes[outOff++] = r.toInt().coerceIn(0, 255).toByte()
                outBytes[outOff++] = g.toInt().coerceIn(0, 255).toByte()
                outBytes[outOff++] = b.toInt().coerceIn(0, 255).toByte()
            }
        }
        return PatchRgb(outSize, outSize, outBytes)
    }

    /**
     * Computes perspective-projected internal 3x3 grid line segments for a quad in any coordinate system.
     * Returns 4 line segments: [vertical 1/3, vertical 2/3, horizontal 1/3, horizontal 2/3].
     */
    fun perspectiveGridLines(quad: List<Pt2D>): List<Pair<Pt2D, Pt2D>> {
        if (quad.size != 4) return emptyList()
        val unitSquare = listOf(
            Pt2D(0.0, 0.0),
            Pt2D(1.0, 0.0),
            Pt2D(1.0, 1.0),
            Pt2D(0.0, 1.0)
        )
        val h = computeHomography(unitSquare, quad) ?: return emptyList()
        val oneThird = 1.0 / 3.0
        val twoThirds = 2.0 / 3.0
        return listOf(
            projectPoint(h, oneThird, 0.0) to projectPoint(h, oneThird, 1.0),
            projectPoint(h, twoThirds, 0.0) to projectPoint(h, twoThirds, 1.0),
            projectPoint(h, 0.0, oneThird) to projectPoint(h, 1.0, oneThird),
            projectPoint(h, 0.0, twoThirds) to projectPoint(h, 1.0, twoThirds)
        )
    }

    fun averageSideLength(corners: List<Pt2D>): Double {
        if (corners.size != 4) return 0.0
        var sum = 0.0
        for (i in 0 until 4) {
            val a = corners[i]
            val b = corners[(i + 1) % 4]
            sum += hypot(b.x - a.x, b.y - a.y)
        }
        return sum * 0.25
    }

    fun quadBoundsOverlapRatio(a: List<Pt2D>, b: List<Pt2D>): Double {
        val aMinX = a.minOf { it.x }; val aMaxX = a.maxOf { it.x }
        val aMinY = a.minOf { it.y }; val aMaxY = a.maxOf { it.y }
        val bMinX = b.minOf { it.x }; val bMaxX = b.maxOf { it.x }
        val bMinY = b.minOf { it.y }; val bMaxY = b.maxOf { it.y }

        val interW = (min(aMaxX, bMaxX) - max(aMinX, bMinX)).coerceAtLeast(0.0)
        val interH = (min(aMaxY, bMaxY) - max(aMinY, bMinY)).coerceAtLeast(0.0)
        val interArea = interW * interH
        val areaA = ((aMaxX - aMinX) * (aMaxY - aMinY)).coerceAtLeast(1.0)
        val areaB = ((bMaxX - bMinX) * (bMaxY - bMinY)).coerceAtLeast(1.0)
        val union = areaA + areaB - interArea
        return if (union <= 1e-6) 0.0 else interArea / union
    }
}
