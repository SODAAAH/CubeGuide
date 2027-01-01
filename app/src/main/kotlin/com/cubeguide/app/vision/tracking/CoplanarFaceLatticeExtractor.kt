package com.cubeguide.app.vision.tracking

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Single detected sticker quadrilateral with estimated local face edge basis vectors.
 * Pure Kotlin (zero OpenCV dependency) so both Android OpenCV (`CubeFaceAnalyzer`) and
 * headless JVM fallback (`FullFrameCubeLocator`) share identical multi-face separation math.
 */
data class StickerQuadObservation(
    val corners: List<Pt2D>, // 4 clockwise corners [TL, TR, BR, BL]
    val center: Pt2D,
    val uVec: Pt2D,          // Average sticker width edge vector (normalized canonical direction)
    val vVec: Pt2D,          // Average sticker height edge vector (clockwise from uVec)
    val area: Double,
    val isCubeLikeColor: Boolean = true,
    val centerRgb: Int = 0   // Optional 0xRRGGBB (0 = unset) for monochrome repeating-background rejection
) {
    val uLen: Double get() = hypot(uVec.x, uVec.y)
    val vLen: Double get() = hypot(vVec.x, vVec.y)
    val avgSide: Double get() = 0.5 * (uLen + vLen)
}

/**
 * Coplanar Multi-Face Sticker-Lattice Extractor & Multi-Face Hexagonal Silhouette Splitter.
 *
 * Solves the #1 Rubik's Cube computer-vision bottleneck: oblique 2-face and 3-face views.
 * Instead of running orientation-blind BFS that merges all 18-27 visible stickers into a
 * rejected blob, this extractor:
 *  1. Groups individual 4-corner stickers by **edge-basis orientation compatibility** (`cosAngle >= 0.90`
 *     for both axes), cleanly partitioning stickers on different 3D cube faces into separate sets.
 *  2. Fits an exact 3x3 integer lattice `(r, c) in [0..2]^2` to each coplanar sticker set using
 *     observed sticker pitch (handling both flush stickerless and bordered stickered cubes).
 *  3. Rejects clusters embedded inside larger repeating monochrome/keyboard lattices (`> 12`
 *     aligned neighbors outside the 3x3 window), eliminating laptop-keyboard and tiled-wall FPs.
 *  4. Fits a perspective-aware outer face quad around the 3x3 lattice and preserves Gate 1-4
 *     verification downstream (every proposed quad is STILL strictly validated pixel-by-pixel).
 *  5. Decomposes 5-6 vertex convex hulls (2-face creased rectangles and 3-face Y-junction hexagons)
 *     into individual candidate face quads.
 */
object CoplanarFaceLatticeExtractor {

    /**
     * Constructs a [StickerQuadObservation] from 4 raw corners (automatically ordered clockwise
     * and canonicalized so coplanar stickers on the same 3D face share matching basis directions).
     */
    fun fromQuad(
        corners: List<Pt2D>,
        isCubeLikeColor: Boolean = true,
        centerRgb: Int = 0
    ): StickerQuadObservation? {
        if (corners.size != 4) return null
        val ordered = ProjectiveTransform.orderQuadClockwise(corners)
        if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) return null
        val area = polygonArea(ordered)
        if (area < 25.0) return null

        val e0 = Pt2D(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y) // top
        val e1 = Pt2D(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y) // right
        val e2 = Pt2D(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y) // bottom (L->R)
        val e3 = Pt2D(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y) // left (T->B)

        val avgU = Pt2D(0.5 * (e0.x + e2.x), 0.5 * (e0.y + e2.y))
        val avgV = Pt2D(0.5 * (e1.x + e3.x), 0.5 * (e1.y + e3.y))
        val uLen = hypot(avgU.x, avgU.y)
        val vLen = hypot(avgV.x, avgV.y)
        if (uLen < 4.5 || vLen < 4.5) return null
        val ratio = min(uLen, vLen) / max(uLen, vLen)
        if (ratio < 0.36) return null

        // Canonicalize edge pair to angle in [0, PI) so 90°/180°/270° cyclic corner indexing agrees
        val (uCanon, vCanon) = canonicalizeBasis(avgU, avgV)
        val cx = 0.25 * (ordered[0].x + ordered[1].x + ordered[2].x + ordered[3].x)
        val cy = 0.25 * (ordered[0].y + ordered[1].y + ordered[2].y + ordered[3].y)
        return StickerQuadObservation(
            corners = ordered,
            center = Pt2D(cx, cy),
            uVec = uCanon,
            vVec = vCanon,
            area = area,
            isCubeLikeColor = isCubeLikeColor,
            centerRgb = centerRgb
        )
    }

    /**
     * Splits an elongated merged uniform-color rectangle (2 or 3 adjacent same-color stickers on
     * a stickerless cube) into 2 or 3 unit [StickerQuadObservation] tiles along its long axis.
     */
    fun splitMergedRunQuad(
        corners: List<Pt2D>,
        isCubeLikeColor: Boolean = true,
        centerRgb: Int = 0
    ): List<StickerQuadObservation> {
        if (corners.size != 4) return emptyList()
        val ordered = ProjectiveTransform.orderQuadClockwise(corners)
        if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) return emptyList()

        val uAvg = Pt2D(
            0.5 * ((ordered[1].x - ordered[0].x) + (ordered[2].x - ordered[3].x)),
            0.5 * ((ordered[1].y - ordered[0].y) + (ordered[2].y - ordered[3].y))
        )
        val vAvg = Pt2D(
            0.5 * ((ordered[3].x - ordered[0].x) + (ordered[2].x - ordered[1].x)),
            0.5 * ((ordered[3].y - ordered[0].y) + (ordered[2].y - ordered[1].y))
        )
        val uLen = hypot(uAvg.x, uAvg.y)
        val vLen = hypot(vAvg.x, vAvg.y)
        if (uLen < 4.5 || vLen < 4.5) return emptyList()

        val longRatio = max(uLen, vLen) / min(uLen, vLen)
        val parts = when {
            longRatio in 1.65..2.55 -> 2
            longRatio in 2.55..3.55 -> 3
            else -> 1
        }
        if (parts == 1) {
            return listOfNotNull(fromQuad(ordered, isCubeLikeColor, centerRgb))
        }

        val out = ArrayList<StickerQuadObservation>(parts)
        if (uLen >= vLen) {
            for (k in 0 until parts) {
                val t0 = k.toDouble() / parts
                val t1 = (k + 1).toDouble() / parts
                val q = listOf(
                    lerp(ordered[0], ordered[1], t0),
                    lerp(ordered[0], ordered[1], t1),
                    lerp(ordered[3], ordered[2], t1),
                    lerp(ordered[3], ordered[2], t0)
                )
                fromQuad(q, isCubeLikeColor, centerRgb)?.let { out.add(it) }
            }
        } else {
            for (k in 0 until parts) {
                val t0 = k.toDouble() / parts
                val t1 = (k + 1).toDouble() / parts
                val q = listOf(
                    lerp(ordered[0], ordered[3], t0),
                    lerp(ordered[1], ordered[2], t0),
                    lerp(ordered[1], ordered[2], t1),
                    lerp(ordered[0], ordered[3], t1)
                )
                fromQuad(q, isCubeLikeColor, centerRgb)?.let { out.add(it) }
            }
        }
        return out
    }

    /**
     * Partitions all detected individual sticker quads into coplanar 3x3 face candidates.
     * Supports 1, 2, or 3 simultaneously visible faces without cross-face merging, and rejects
     * large repeating non-cube lattices (keyboards, tiled walls, 5x5+ checkerboards).
     */
    fun extractFaces(
        rawStickers: List<StickerQuadObservation>,
        frameWidth: Int,
        frameHeight: Int,
        maxFaces: Int = 6
    ): List<RawQuadCandidate> {
        if (rawStickers.size < 4) return emptyList()
        val frameArea = frameWidth.toDouble() * frameHeight.toDouble()

        // 1. Deduplicate overlapping detections of the same physical sticker (prefer larger clean quad)
        val sorted = rawStickers.sortedByDescending { it.area }
        val deduped = ArrayList<StickerQuadObservation>(sorted.size)
        for (s in sorted) {
            val isDup = deduped.any { ex ->
                val ratio = min(s.avgSide, ex.avgSide) / max(s.avgSide, ex.avgSide).coerceAtLeast(1.0)
                ratio >= 0.65 && hypot(s.center.x - ex.center.x, s.center.y - ex.center.y) <= min(s.avgSide, ex.avgSide) * 0.45
            }
            if (!isDup) deduped.add(s)
        }
        // 1b. Strip monochrome repeating background grids (tiled floors, ceiling panels, keyboards):
        //     a single Rubik's Cube face never has >= 10 identically colored, identically sized squares!
        val stickers = if (deduped.size >= 10) {
            deduped.filter { s ->
                if (s.centerRgb == 0) return@filter true
                val sr = (s.centerRgb shr 16) and 0xFF
                val sg = (s.centerRgb shr 8) and 0xFF
                val sb = s.centerRgb and 0xFF
                var sameCount = 0
                for (o in deduped) {
                    if (o.centerRgb == 0) continue
                    val sizeRatio = min(s.avgSide, o.avgSide) / max(s.avgSide, o.avgSide).coerceAtLeast(1.0)
                    if (sizeRatio < 0.78) continue
                    val or = (o.centerRgb shr 16) and 0xFF
                    val og = (o.centerRgb shr 8) and 0xFF
                    val ob = o.centerRgb and 0xFF
                    if (abs(sr - or) <= 22 && abs(sg - og) <= 22 && abs(sb - ob) <= 22) {
                        sameCount++
                        if (sameCount >= 10) break
                    }
                }
                sameCount < 10
            }
        } else {
            deduped
        }
        if (stickers.size < 4) return emptyList()

        // 2. Group coplanar stickers by matching local basis directions (uVec, vVec) and scale
        val used = BooleanArray(stickers.size)
        val candidates = ArrayList<RawQuadCandidate>(maxFaces * 2)

        for (i in stickers.indices) {
            if (used[i]) continue
            val seed = stickers[i]
            val orientGroup = ArrayList<Int>(16)
            val q = ArrayDeque<Int>()
            q.add(i)
            used[i] = true

            while (q.isNotEmpty()) {
                val curIdx = q.removeFirst()
                orientGroup.add(curIdx)
                val a = stickers[curIdx]
                for (j in stickers.indices) {
                    if (used[j]) continue
                    val b = stickers[j]
                    if (!areCoplanarCompatible(a, b)) continue
                    val dist = hypot(a.center.x - b.center.x, a.center.y - b.center.y)
                    val maxStep = max(a.avgSide, b.avgSide) * 2.55
                    if (dist <= maxStep) {
                        used[j] = true
                        q.add(j)
                    }
                }
            }

            if (orientGroup.size < 5) continue
            // Reject giant repeating monochrome / keyboard / 4x4+ colored-square grids outright!
            if (orientGroup.size > 11) continue

            val groupObs = orientGroup.map { stickers[it] }
            val fitted = fit3x3FaceFromGroup(groupObs, stickers, frameWidth, frameHeight, frameArea)
            if (fitted != null) {
                candidates.add(fitted)
            }
        }

        // Deduplicate overlapping face quads (preferring higher inlier count / score)
        val ordered = candidates.sortedByDescending { it.priorScore }
        val kept = ArrayList<RawQuadCandidate>(maxFaces)
        for (c in ordered) {
            if (kept.size >= maxFaces) break
            val dup = kept.any { ex ->
                ProjectiveTransform.quadBoundsOverlapRatio(ex.corners, c.corners) > 0.70
            }
            if (!dup) kept.add(c)
        }
        return kept
    }

    /**
     * Decomposes a 5-to-6 vertex convex hull (typical of 2-face or 3-face tilted Rubik's Cubes)
     * into individual strictly convex quadrilateral face candidates.
     * Every emitted quad is still strictly verified by Gates 1-4 downstream.
     */
    fun subdivideMultiFaceHexagon(hullPts: List<Pt2D>, fullFrameArea: Double): List<RawQuadCandidate> {
        if (hullPts.size !in 5..6) return emptyList()
        val ccw = ensureCounterClockwise(hullPts)
        val n = ccw.size
        val out = ArrayList<RawQuadCandidate>(6)

        if (n == 6) {
            // A) 3-face Y-junction cube silhouette: compute averaged interior corner O from the 3 opposite parallelogram pairs
            val o0 = Pt2D(ccw[0].x + ccw[2].x - ccw[1].x, ccw[0].y + ccw[2].y - ccw[1].y)
            val o1 = Pt2D(ccw[2].x + ccw[4].x - ccw[3].x, ccw[2].y + ccw[4].y - ccw[3].y)
            val o2 = Pt2D(ccw[4].x + ccw[0].x - ccw[5].x, ccw[4].y + ccw[0].y - ccw[5].y)
            val interiorA = Pt2D((o0.x + o1.x + o2.x) / 3.0, (o0.y + o1.y + o2.y) / 3.0)
            emitTriadQuads(ccw, 0, interiorA, fullFrameArea, out)

            // Shifted pairing (1,3,5) handles opposite winding phase
            val p0 = Pt2D(ccw[1].x + ccw[3].x - ccw[2].x, ccw[1].y + ccw[3].y - ccw[2].y)
            val p1 = Pt2D(ccw[3].x + ccw[5].x - ccw[4].x, ccw[3].y + ccw[5].y - ccw[4].y)
            val p2 = Pt2D(ccw[5].x + ccw[1].x - ccw[0].x, ccw[5].y + ccw[1].y - ccw[0].y)
            val interiorB = Pt2D((p0.x + p1.x + p2.x) / 3.0, (p0.y + p1.y + p2.y) / 3.0)
            emitTriadQuads(ccw, 1, interiorB, fullFrameArea, out)

            // B) 2-face crease splits along opposite hexagon vertices (v_i, v_{i+3})
            for (i in 0 until 3) {
                val qA = ProjectiveTransform.orderQuadClockwise(listOf(ccw[i], ccw[(i + 1) % 6], ccw[(i + 2) % 6], ccw[(i + 3) % 6]))
                val qB = ProjectiveTransform.orderQuadClockwise(listOf(ccw[(i + 3) % 6], ccw[(i + 4) % 6], ccw[(i + 5) % 6], ccw[i]))
                val sA = scoreFaceQuad(qA, fullFrameArea)
                val sB = scoreFaceQuad(qB, fullFrameArea)
                if (sA != null && sB != null) {
                    out.add(RawQuadCandidate(qA, priorScore = 0.56 + sA * 0.25, source = "hex-split-2f"))
                    out.add(RawQuadCandidate(qB, priorScore = 0.56 + sB * 0.25, source = "hex-split-2f"))
                }
            }
        } else if (n == 5) {
            // 2-face pentagon: try splitting from each vertex i to edge midpoint of opposite edge? No,
            // standard diagonal split (i, i+2) emits a quad + triangle; try each vertex pair (i, i+1, i+2, i+3)
            for (i in 0 until 5) {
                val quad = ProjectiveTransform.orderQuadClockwise(
                    listOf(ccw[i], ccw[(i + 1) % 5], ccw[(i + 2) % 5], ccw[(i + 3) % 5])
                )
                val sc = scoreFaceQuad(quad, fullFrameArea)
                if (sc != null) {
                    out.add(RawQuadCandidate(quad, priorScore = 0.48 + sc * 0.20, source = "pent-quad"))
                }
            }
        }

        return out
    }

    private fun emitTriadQuads(
        ccw: List<Pt2D>,
        offset: Int,
        center: Pt2D,
        fullFrameArea: Double,
        out: MutableList<RawQuadCandidate>
    ) {
        val f0 = ProjectiveTransform.orderQuadClockwise(listOf(ccw[(0 + offset) % 6], ccw[(1 + offset) % 6], ccw[(2 + offset) % 6], center))
        val f1 = ProjectiveTransform.orderQuadClockwise(listOf(ccw[(2 + offset) % 6], ccw[(3 + offset) % 6], ccw[(4 + offset) % 6], center))
        val f2 = ProjectiveTransform.orderQuadClockwise(listOf(ccw[(4 + offset) % 6], ccw[(5 + offset) % 6], ccw[(0 + offset) % 6], center))
        val s0 = scoreFaceQuad(f0, fullFrameArea)
        val s1 = scoreFaceQuad(f1, fullFrameArea)
        val s2 = scoreFaceQuad(f2, fullFrameArea)
        // Require at least 2 valid quads (or all 3) to avoid noisy hexagon artifacts
        val validCount = listOfNotNull(s0, s1, s2).size
        if (validCount < 2) return
        if (s0 != null) out.add(RawQuadCandidate(f0, priorScore = 0.60 + s0 * 0.28, source = "hex-split-3f"))
        if (s1 != null) out.add(RawQuadCandidate(f1, priorScore = 0.60 + s1 * 0.28, source = "hex-split-3f"))
        if (s2 != null) out.add(RawQuadCandidate(f2, priorScore = 0.60 + s2 * 0.28, source = "hex-split-3f"))
    }

    private fun fit3x3FaceFromGroup(
        group: List<StickerQuadObservation>,
        allStickers: List<StickerQuadObservation>,
        frameWidth: Int,
        frameHeight: Int,
        frameArea: Double
    ): RawQuadCandidate? {
        if (group.size < 5) return null

        // Align every sticker's (uVec, vVec) assignment & sign to group[0]'s basis BEFORE taking medians!
        // Without alignment, faces near ±45° or 0°/90° can swap u/v or flip vector sign across stickers,
        // collapsing the component-wise median determinant to ~0 and falsely dropping valid 3x3 faces.
        val refU = group[0].uVec
        val refV = group[0].vVec
        val alignedU = ArrayList<Pt2D>(group.size)
        val alignedV = ArrayList<Pt2D>(group.size)
        for (s in group) {
            val directScore = abs(cosSim(s.uVec, refU)) + abs(cosSim(s.vVec, refV))
            val swapScore = abs(cosSim(s.vVec, refU)) + abs(cosSim(s.uVec, refV))
            var su = if (directScore >= swapScore) s.uVec else s.vVec
            var sv = if (directScore >= swapScore) s.vVec else s.uVec
            if (su.x * refU.x + su.y * refU.y < 0.0) su = Pt2D(-su.x, -su.y)
            if (sv.x * refV.x + sv.y * refV.y < 0.0) sv = Pt2D(-sv.x, -sv.y)
            alignedU.add(su)
            alignedV.add(sv)
        }
        val medUx = alignedU.map { it.x }.sorted()[alignedU.size / 2]
        val medUy = alignedU.map { it.y }.sorted()[alignedU.size / 2]
        val medVx = alignedV.map { it.x }.sorted()[alignedV.size / 2]
        val medVy = alignedV.map { it.y }.sorted()[alignedV.size / 2]
        val det = medUx * medVy - medUy * medVx
        if (abs(det) < 12.0) return null

        // Inverse basis matrix converts image delta (dx, dy) into sticker-unit coords (u, v)
        val invDet = 1.0 / det
        val origin = group[0].center

        val uCoords = DoubleArray(group.size)
        val vCoords = DoubleArray(group.size)
        for (i in group.indices) {
            val dx = group[i].center.x - origin.x
            val dy = group[i].center.y - origin.y
            uCoords[i] = (dx * medVy - dy * medVx) * invDet
            vCoords[i] = (-dx * medUy + dy * medUx) * invDet
        }

        // Probe sticker pitch multiplier (1.03 for flush stickerless, 1.10/1.18 for stickered, 1.28 for wide seams)
        var bestPitch = 1.08
        var bestInliers = emptyList<Triple<Int, Int, Int>>() // (stickerIdx, col, row)
        var bestErr = Double.POSITIVE_INFINITY
        val seedRef = group[0]

        for (pitch in doubleArrayOf(1.03, 1.10, 1.18, 1.28)) {
            val cols = IntArray(group.size) { (uCoords[it] / pitch).roundToInt() }
            val rows = IntArray(group.size) { (vCoords[it] / pitch).roundToInt() }

            val minC = cols.minOrNull() ?: 0
            val maxC = cols.maxOrNull() ?: 0
            val minR = rows.minOrNull() ?: 0
            val maxR = rows.maxOrNull() ?: 0

            val candidateInliers = ArrayList<Triple<Int, Int, Int>>(9)
            for (i in group.indices) {
                val du = uCoords[i] - cols[i] * pitch
                val dv = vCoords[i] - rows[i] * pitch
                val rErr = hypot(du, dv)
                if (rErr <= 0.34 * pitch) {
                    candidateInliers.add(Triple(i, cols[i], rows[i]))
                }
            }
            if (candidateInliers.size < 5) continue

            // Slide a 3x3 window across observed coordinates to maximize inlier count
            val rLo = minR
            val rHi = maxR - 2
            val cLo = minC
            val cHi = maxC - 2
            val rRange = if (rHi >= rLo) rLo..rHi else minR..minR
            val cRange = if (cHi >= cLo) cLo..cHi else minC..minC

            for (r0 in rRange) {
                for (c0 in cRange) {
                    // Reject ANY coplanar sticker anywhere in the image landing on the surrounding ring (-1..3)^2
                    var outsideAligned = 0
                    for (other in allStickers) {
                        if (!areCoplanarCompatible(seedRef, other)) continue
                        val dx = other.center.x - origin.x
                        val dy = other.center.y - origin.y
                        val ou = (dx * medVy - dy * medVx) * invDet
                        val ov = (-dx * medUy + dy * medUx) * invDet
                        val oc = (ou / pitch).roundToInt()
                        val or = (ov / pitch).roundToInt()
                        val lr = or - r0
                        val lc = oc - c0
                        if (lr in 0..2 && lc in 0..2) continue
                        if (lr in -1..3 && lc in -1..3) {
                            val rErr = hypot(ou - oc * pitch, ov - or * pitch)
                            if (rErr <= 0.38 * pitch) {
                                outsideAligned++
                                break
                            }
                        }
                    }
                    if (outsideAligned > 0) continue

                    val cellMap = HashMap<Int, Triple<Int, Int, Int>>(9)
                    var localErr = 0.0
                    for (t in candidateInliers) {
                        val lr = t.third - r0
                        val lc = t.second - c0
                        if (lr in 0..2 && lc in 0..2) {
                            val key = lr * 3 + lc
                            if (!cellMap.containsKey(key)) {
                                cellMap[key] = Triple(t.first, lc, lr)
                                val du = uCoords[t.first] - t.second * pitch
                                val dv = vCoords[t.first] - t.third * pitch
                                localErr += hypot(du, dv)
                            }
                        }
                    }
                    val count = cellMap.size
                    if (count < 5) continue
                    val meanErr = localErr / count
                    val better = count > bestInliers.size ||
                        (count == bestInliers.size && meanErr < bestErr)
                    if (better) {
                        val cs = cellMap.values.map { it.second }
                        val rs = cellMap.values.map { it.third }
                        val colSpan = cs.toSet().size
                        val rowSpan = rs.toSet().size
                        val fullRow = rs.minOrNull() == 0 && rs.maxOrNull() == 2
                        val fullCol = cs.minOrNull() == 0 && cs.maxOrNull() == 2
                        val borderSides = (if (rs.any { it == 0 }) 1 else 0) +
                            (if (rs.any { it == 2 }) 1 else 0) +
                            (if (cs.any { it == 0 }) 1 else 0) +
                            (if (cs.any { it == 2 }) 1 else 0)
                        val spanOk = if (count >= 6) {
                            colSpan >= 2 && rowSpan >= 2 && (fullRow || fullCol)
                        } else {
                            // Exactly 5 stickers: prevent extrapolating past an occluded corner band
                            (fullRow || fullCol) && borderSides >= 3
                        }
                        if (spanOk) {
                            bestPitch = pitch
                            bestInliers = cellMap.values.toList()
                            bestErr = meanErr
                        }
                    }
                }
            }
        }

        if (bestInliers.size < 5) return null

        // Require at least 55% of inlier stickers to be cube-like chromatic/bright white tiles
        val cubeLikeCount = bestInliers.count { group[it.first].isCubeLikeColor }
        if (cubeLikeCount < (bestInliers.size * 0.55).roundToInt().coerceAtLeast(3)) return null

        // Prefer convex hull of matched sticker corners when all 4 outer bands are covered (preserves perspective taper!)
        val hasAll4Bands = bestInliers.any { it.third == 0 } &&
            bestInliers.any { it.third == 2 } &&
            bestInliers.any { it.second == 0 } &&
            bestInliers.any { it.second == 2 }
        val rawCorners = if (hasAll4Bands && bestInliers.size >= 6) {
            val allPts = ArrayList<Pt2D>(bestInliers.size * 4)
            for ((idx, _, _) in bestInliers) allPts.addAll(group[idx].corners)
            val hull = FullFrameCubeLocator.convexHull(allPts)
            val simplified = FullFrameCubeLocator.simplifyConvexHullToQuad(hull)
            if (simplified != null) {
                val cx = simplified.sumOf { it.x } * 0.25
                val cy = simplified.sumOf { it.y } * 0.25
                simplified.map { Pt2D(cx + (it.x - cx) * 1.025, cy + (it.y - cy) * 1.025) }
            } else {
                val fit = fitAffineLatticeToPixels(bestInliers.map { (idx, c, r) -> Triple(c.toDouble(), r.toDouble(), group[idx].center) })
                    ?: return null
                val outerPad = 0.515
                listOf(
                    fit.project(-outerPad, -outerPad),
                    fit.project(2.0 + outerPad, -outerPad),
                    fit.project(2.0 + outerPad, 2.0 + outerPad),
                    fit.project(-outerPad, 2.0 + outerPad)
                )
            }
        } else {
            val fit = fitAffineLatticeToPixels(bestInliers.map { (idx, c, r) -> Triple(c.toDouble(), r.toDouble(), group[idx].center) })
                ?: return null
            val outerPad = 0.515
            listOf(
                fit.project(-outerPad, -outerPad),
                fit.project(2.0 + outerPad, -outerPad),
                fit.project(2.0 + outerPad, 2.0 + outerPad),
                fit.project(-outerPad, 2.0 + outerPad)
            )
        }

        val ordered = ProjectiveTransform.orderQuadClockwise(rawCorners)
        val clamped = ordered.map { p ->
            Pt2D(p.x.coerceIn(0.0, frameWidth - 1.0), p.y.coerceIn(0.0, frameHeight - 1.0))
        }
        val qScore = scoreFaceQuad(clamped, frameArea) ?: return null
        val inlierFrac = bestInliers.size / 9.0
        val errScore = (1.0 - (bestErr / (0.35 * bestPitch))).coerceIn(0.0, 1.0)
        val prior = (0.98 + 0.25 * inlierFrac + 0.12 * errScore + 0.08 * qScore).coerceIn(0.95, 1.38)
        return RawQuadCandidate(clamped, priorScore = prior, source = "coplanar-lattice")
    }

    private data class Affine2D(
        val ox: Double, val ax: Double, val bx: Double,
        val oy: Double, val ay: Double, val by: Double
    ) {
        fun project(c: Double, r: Double): Pt2D = Pt2D(ox + ax * c + bx * r, oy + ay * c + by * r)
    }

    /** Solves ordinary least-squares 2D affine fit: x = ox + ax*c + bx*r, y = oy + ay*c + by*r. */
    private fun fitAffineLatticeToPixels(pts: List<Triple<Double, Double, Pt2D>>): Affine2D? {
        if (pts.size < 3) return null
        var s1 = 0.0; var sc = 0.0; var sr = 0.0
        var scc = 0.0; var scr = 0.0; var srr = 0.0
        var sx = 0.0; var scx = 0.0; var srx = 0.0
        var sy = 0.0; var scy = 0.0; var sry = 0.0
        for ((c, r, p) in pts) {
            s1 += 1.0; sc += c; sr += r
            scc += c * c; scr += c * r; srr += r * r
            sx += p.x; scx += c * p.x; srx += r * p.x
            sy += p.y; scy += c * p.y; sry += r * p.y
        }
        val solX = solve3x3(s1, sc, sr, sc, scc, scr, sr, scr, srr, sx, scx, srx) ?: return null
        val solY = solve3x3(s1, sc, sr, sc, scc, scr, sr, scr, srr, sy, scy, sry) ?: return null
        return Affine2D(solX[0], solX[1], solX[2], solY[0], solY[1], solY[2])
    }

    private fun solve3x3(
        a00: Double, a01: Double, a02: Double,
        a10: Double, a11: Double, a12: Double,
        a20: Double, a21: Double, a22: Double,
        b0: Double, b1: Double, b2: Double
    ): DoubleArray? {
        val det = a00 * (a11 * a22 - a12 * a21) -
            a01 * (a10 * a22 - a12 * a20) +
            a02 * (a10 * a21 - a11 * a20)
        if (abs(det) < 1e-8) return null
        val inv = 1.0 / det
        val x0 = (b0 * (a11 * a22 - a12 * a21) - a01 * (b1 * a22 - a12 * b2) + a02 * (b1 * a21 - a11 * b2)) * inv
        val x1 = (a00 * (b1 * a22 - a12 * b2) - b0 * (a10 * a22 - a12 * a20) + a02 * (a10 * b2 - b1 * a20)) * inv
        val x2 = (a00 * (a11 * b2 - b1 * a21) - a01 * (a10 * b2 - b1 * a20) + b0 * (a10 * a21 - a11 * a20)) * inv
        return doubleArrayOf(x0, x1, x2)
    }

    private fun areCoplanarCompatible(a: StickerQuadObservation, b: StickerQuadObservation): Boolean {
        val scaleRatio = min(a.avgSide, b.avgSide) / max(a.avgSide, b.avgSide).coerceAtLeast(1.0)
        if (scaleRatio < 0.56) return false
        // Require BOTH axis lengths (uLen and vLen) to match separately along matched directions:
        // on 2-face oblique yaw/pitch views, adjacent faces share identical axis angles (0°/90°)
        // but differ strongly in foreshortened width (cos θ vs sin θ), so per-axis scale matching
        // cleanly separates Face F from Face R/U instead of merging them into an 18-sticker group!
        val cU = abs(cosSim(a.uVec, b.uVec))
        val cV = abs(cosSim(a.vVec, b.vVec))
        if (cU >= 0.87 && cV >= 0.87) {
            val uRatio = min(a.uLen, b.uLen) / max(a.uLen, b.uLen).coerceAtLeast(1.0)
            val vRatio = min(a.vLen, b.vLen) / max(a.vLen, b.vLen).coerceAtLeast(1.0)
            if (uRatio >= 0.74 && vRatio >= 0.74) return true
        }
        // Handle 90°-swapped edge labeling between two stickers on the SAME face
        val cUV = abs(cosSim(a.uVec, b.vVec))
        val cVU = abs(cosSim(a.vVec, b.uVec))
        if (cUV >= 0.87 && cVU >= 0.87) {
            val uvRatio = min(a.uLen, b.vLen) / max(a.uLen, b.vLen).coerceAtLeast(1.0)
            val vuRatio = min(a.vLen, b.uLen) / max(a.vLen, b.uLen).coerceAtLeast(1.0)
            if (uvRatio >= 0.74 && vuRatio >= 0.74) return true
        }
        return false
    }

    private fun canonicalizeBasis(u: Pt2D, v: Pt2D): Pair<Pt2D, Pt2D> {
        val angU = normalizeHalfPi(atan2(u.y, u.x))
        val angV = normalizeHalfPi(atan2(v.y, v.x))
        // Pick the vector closer to horizontal [0..PI) as uVec so 90° labeling stays stable
        val uFirst = if (min(angU, PI - angU) <= min(angV, PI - angV)) u else v
        val vFirst = if (uFirst === u) v else u
        val uPos = if (uFirst.x < -1e-6 || (abs(uFirst.x) <= 1e-6 && uFirst.y < 0)) Pt2D(-uFirst.x, -uFirst.y) else uFirst
        val cross = uPos.x * vFirst.y - uPos.y * vFirst.x
        val vPos = if (cross < 0) Pt2D(-vFirst.x, -vFirst.y) else vFirst
        return uPos to vPos
    }

    private fun normalizeHalfPi(angleRad: Double): Double {
        var a = angleRad % PI
        if (a < 0) a += PI
        return a
    }

    private fun cosSim(a: Pt2D, b: Pt2D): Double {
        val denom = hypot(a.x, a.y) * hypot(b.x, b.y)
        if (denom < 1e-6) return 0.0
        return (a.x * b.x + a.y * b.y) / denom
    }

    private fun lerp(a: Pt2D, b: Pt2D, t: Double): Pt2D = Pt2D(a.x + (b.x - a.x) * t, a.y + (b.y - a.y) * t)

    private fun ensureCounterClockwise(pts: List<Pt2D>): List<Pt2D> {
        var signed = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            signed += (a.x * b.y - b.x * a.y)
        }
        return if (signed < 0.0) pts.reversed() else pts
    }

    private fun polygonArea(pts: List<Pt2D>): Double {
        var s = 0.0
        for (i in pts.indices) {
            val a = pts[i]
            val b = pts[(i + 1) % pts.size]
            s += (a.x * b.y - b.x * a.y)
        }
        return abs(s) * 0.5
    }

    private fun scoreFaceQuad(ordered: List<Pt2D>, fullFrameArea: Double): Double? {
        if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) return null
        val topW = hypot(ordered[1].x - ordered[0].x, ordered[1].y - ordered[0].y)
        val botW = hypot(ordered[2].x - ordered[3].x, ordered[2].y - ordered[3].y)
        val leftH = hypot(ordered[3].x - ordered[0].x, ordered[3].y - ordered[0].y)
        val rightH = hypot(ordered[2].x - ordered[1].x, ordered[2].y - ordered[1].y)
        val minEdge = min(min(topW, botW), min(leftH, rightH))
        if (minEdge < 34.0) return null
        val avgW = 0.5 * (topW + botW)
        val avgH = 0.5 * (leftH + rightH)
        val aspect = avgW / avgH.coerceAtLeast(1.0)
        val symW = min(topW, botW) / max(topW, botW).coerceAtLeast(1.0)
        val symH = min(leftH, rightH) / max(leftH, rightH).coerceAtLeast(1.0)
        if (aspect !in 0.45..2.22 || symW < 0.48 || symH < 0.48) return null
        val areaFrac = polygonArea(ordered) / fullFrameArea.coerceAtLeast(1.0)
        if (areaFrac < 0.0075 || areaFrac > 0.88) return null
        val regularity = (1.0 - abs(1.0 - aspect).coerceAtMost(0.8)) * symW * symH
        val sizePref = if (areaFrac in 0.025..0.48) 1.0 else 0.72
        return (regularity * 0.7 + sizePref * 0.3).coerceIn(0.1, 1.0)
    }
}
