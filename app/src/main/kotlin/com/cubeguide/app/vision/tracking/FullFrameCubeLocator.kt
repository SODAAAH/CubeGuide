package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import com.cubeguide.app.vision.camera.VisibleAnalysisBounds
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.ColorCalibrationConfig
import kotlin.math.abs
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

data class RawQuadCandidate(
    val corners: List<Pt2D>,
    val priorScore: Double,
    val source: String
)

/**
 * Pure-Kotlin full-frame multi-cue Rubik's Cube face candidate detector.
 *
 * Searches an entire camera frame (or adaptive tracker ROI) with ZERO fixed-box or center bias,
 * combining two complementary pathways:
 *  1. Uniform-Sticker Cluster Lattice Finder: extracts flat low-gradient color blobs, groups
 *     compact 3x3-like clusters (3..14 blobs, rejecting 60-key keyboards and solid walls), fits
 *     their convex hull, prunes to 4 corners, and auto-detects dark stickered borders vs
 *     stickerless edges. Works even when the cube sits on cluttered desks or matching-color walls.
 *  2. Multi-Channel RGB Edge-Contour Quad Finder: max-channel RGB Sobel gradient + connected edge
 *     components + convex hull + 4-corner simplification. Catches solved uniform faces and high-
 *     contrast stickered outlines at arbitrary rotations and perspective tilts.
 */
class FullFrameCubeLocator {

    private var gradBuf = IntArray(0)
    private var edgeMask = ByteArray(0)
    private var dilateMask = ByteArray(0)
    private var visited = ByteArray(0)
    private var bfsQueue = IntArray(0)
    private var rowMinX = IntArray(0)
    private var rowMaxX = IntArray(0)

    fun findCandidates(
        frame: PatchRgb,
        searchRect: PixelRect = PixelRect(0, 0, frame.width, frame.height),
        maxCandidates: Int = 8,
        tracker: FullFrameQuadTracker? = null,
        nowMs: Long = 0L
    ): List<RawQuadCandidate> {
        val rx0 = searchRect.x.coerceIn(0, frame.width - 1)
        val ry0 = searchRect.y.coerceIn(0, frame.height - 1)
        val rx1 = (searchRect.x + searchRect.width).coerceIn(rx0 + 1, frame.width)
        val ry1 = (searchRect.y + searchRect.height).coerceIn(ry0 + 1, frame.height)
        val rw = rx1 - rx0
        val rh = ry1 - ry0
        if (rw < 48 || rh < 48) return emptyList()

        // Multi-scale step anchored to frame dimensions (unless ROI is genuinely tiny <180px)
        // so switching from full-frame search to ROI tracking never jumps downsampling scale mid-hold.
        val step = if (rw <= 320 && rh <= 320) 1 else if (frame.width >= 320 || frame.height >= 320) 2 else 1
        val sw = rw / step
        val sh = rh / step
        if (sw < 24 || sh < 24) return emptyList()

        val n = sw * sh
        ensureScratch(n, sh)

        // 1. Compute max-channel RGB gradient magnitude on downsampled grid
        var gradSum = 0L
        val rgb = frame.rgb
        val fw = frame.width

        for (sy in 0 until sh) {
            val fy = ry0 + sy * step
            val fyUp = max(ry0, fy - step)
            val fyDn = min(ry1 - 1, fy + step)
            val rowIdx = sy * sw
            for (sx in 0 until sw) {
                val fx = rx0 + sx * step
                val fxLt = max(rx0, fx - step)
                val fxRt = min(rx1 - 1, fx + step)

                val oLt = (fy * fw + fxLt) * 3
                val oRt = (fy * fw + fxRt) * 3
                val oUp = (fyUp * fw + fx) * 3
                val oDn = (fyDn * fw + fx) * 3

                val gxR = abs((rgb[oRt].toInt() and 0xFF) - (rgb[oLt].toInt() and 0xFF))
                val gxG = abs((rgb[oRt + 1].toInt() and 0xFF) - (rgb[oLt + 1].toInt() and 0xFF))
                val gxB = abs((rgb[oRt + 2].toInt() and 0xFF) - (rgb[oLt + 2].toInt() and 0xFF))

                val gyR = abs((rgb[oDn].toInt() and 0xFF) - (rgb[oUp].toInt() and 0xFF))
                val gyG = abs((rgb[oDn + 1].toInt() and 0xFF) - (rgb[oUp + 1].toInt() and 0xFF))
                val gyB = abs((rgb[oDn + 2].toInt() and 0xFF) - (rgb[oUp + 2].toInt() and 0xFF))

                val mag = max(max(gxR, max(gxG, gxB)), max(gyR, max(gyG, gyB)))
                gradBuf[rowIdx + sx] = mag
                gradSum += mag
            }
        }

        val meanGrad = gradSum.toDouble() / n.toDouble()
        val rawCandidates = ArrayList<RawQuadCandidate>(16)

        // Pathway 2 FIRST (highest signal on cluttered scenes & stickerless cubes): Uniform-Sticker Clusters
        extractStickerClusterQuads(
            frame = frame,
            rx0 = rx0,
            ry0 = ry0,
            step = step,
            sw = sw,
            sh = sh,
            out = rawCandidates
        )

        // Pathway 1: Multi-channel edge-contour outer quads (great for stickered outlines & solved single-color faces)
        val edgeThresh = max(34, (meanGrad * 2.1).roundToInt()).coerceAtMost(95)
        extractEdgeContourQuads(
            rx0 = rx0,
            ry0 = ry0,
            step = step,
            sw = sw,
            sh = sh,
            frameWidth = frame.width,
            frameHeight = frame.height,
            edgeThresh = edgeThresh,
            out = rawCandidates
        )

        // Low-contrast secondary edge pass when primary thresholds yielded fewer than 3 candidates
        if (rawCandidates.size < 3) {
            val lowEdgeThresh = max(22, (edgeThresh * 0.65).roundToInt())
            extractEdgeContourQuads(
                rx0 = rx0,
                ry0 = ry0,
                step = step,
                sw = sw,
                sh = sh,
                frameWidth = frame.width,
                frameHeight = frame.height,
                edgeThresh = lowEdgeThresh,
                out = rawCandidates
            )
        }

        if (rawCandidates.isEmpty()) return emptyList()

        // Boost candidates spatially consistent with active tracker lock and deduplicate via NMS
        val scored = rawCandidates.map { cand ->
            val ordered = ProjectiveTransform.orderQuadClockwise(cand.corners, tracker?.lastRawCorners)
            val cont = tracker?.spatialContinuityScore(ordered, nowMs) ?: 0.0
            cand.copy(corners = ordered, priorScore = cand.priorScore + cont * 0.45)
        }.sortedByDescending { it.priorScore }

        val dedup = ArrayList<RawQuadCandidate>(maxCandidates)
        // Ensure top candidates from BOTH pathways are represented so neither starves the other
        val byEdge = scored.filter { it.source == "edge-contour" }
        val byCluster = scored.filter { it.source != "edge-contour" }
        val interleaved = ArrayList<RawQuadCandidate>(scored.size)
        var ic = 0; var ie = 0
        while (ic < byCluster.size || ie < byEdge.size) {
            if (ic < byCluster.size) interleaved.add(byCluster[ic++])
            if (ie < byEdge.size) interleaved.add(byEdge[ie++])
        }

        for (cand in interleaved) {
            if (dedup.size >= maxCandidates) break
            val duplicate = dedup.any { existing ->
                ProjectiveTransform.quadBoundsOverlapRatio(existing.corners, cand.corners) > 0.72 &&
                    maxCornerDist(existing.corners, cand.corners) < ProjectiveTransform.averageSideLength(existing.corners) * 0.14
            }
            if (!duplicate) dedup.add(cand)
        }
        return dedup
    }

    fun warpCandidate(frame: PatchRgb, corners: List<Pt2D>): PatchRgb? {
        return ProjectiveTransform.warpPerspectiveRgb(
            frame = frame,
            srcCorners = corners,
            outSize = CubeScanPipeline.PATCH_SIZE,
            reusableOut = null
        )
    }

    private data class StickerBlob(
        val hullPoints: List<Pt2D>,
        val pixelCount: Int,
        val minX: Int,
        val minY: Int,
        val maxX: Int,
        val maxY: Int,
        val estUnit: Double,
        val isCubeLikeColor: Boolean
    )

    private fun extractStickerClusterQuads(
        frame: PatchRgb,
        rx0: Int,
        ry0: Int,
        step: Int,
        sw: Int,
        sh: Int,
        out: MutableList<RawQuadCandidate>
    ) {
        val n = sw * sh
        visited.fill(0, 0, n)
        val rgb = frame.rgb
        val fw = frame.width
        val frameAreaDown = (frame.width.toDouble() * frame.height.toDouble()) / (step * step)
        val minBlobPx = max(18, (frameAreaDown * 0.00035).toInt())
        val maxBlobPx = (frameAreaDown * 0.13).toInt().coerceAtLeast(minBlobPx + 20)

        val blobs = ArrayList<StickerBlob>(96)

        for (sy in 1 until sh - 1) {
            val rowOff = sy * sw
            for (sx in 1 until sw - 1) {
                val idx = rowOff + sx
                if (visited[idx].toInt() != 0) continue
                if (gradBuf[idx] >= 22) {
                    visited[idx] = 1
                    continue
                }
                val fx0 = rx0 + sx * step
                val fy0 = ry0 + sy * step
                val o0 = (fy0 * fw + fx0) * 3
                val seedR = rgb[o0].toInt() and 0xFF
                val seedG = rgb[o0 + 1].toInt() and 0xFF
                val seedB = rgb[o0 + 2].toInt() and 0xFF
                // Skip dark plastic borders / dark monitor backgrounds
                if (max(seedR, max(seedG, seedB)) < 34) {
                    visited[idx] = 1
                    continue
                }

                // BFS uniform color sticker region using exact row-extrema for lossless convex hull
                var qHead = 0
                var qTail = 0
                bfsQueue[qTail++] = idx
                visited[idx] = 1

                var minX = sx; var maxX = sx
                var minY = sy; var maxY = sy
                var count = 0
                var borderHits = 0
                var strongBorderHits = 0

                while (qHead < qTail) {
                    val cur = bfsQueue[qHead++]
                    val cx = cur % sw
                    val cy = cur / sw
                    count++
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (rowMinX[cy] == Int.MAX_VALUE) {
                        rowMinX[cy] = cx
                        rowMaxX[cy] = cx
                    } else {
                        if (cx < rowMinX[cy]) rowMinX[cy] = cx
                        if (cx > rowMaxX[cy]) rowMaxX[cy] = cx
                    }

                    // 4-connected neighbors
                    for (dir in 0 until 4) {
                        val nx = when (dir) { 0 -> cx - 1; 1 -> cx + 1; else -> cx }
                        val ny = when (dir) { 2 -> cy - 1; 3 -> cy + 1; else -> cy }
                        if (nx <= 0 || nx >= sw - 1 || ny <= 0 || ny >= sh - 1) {
                            borderHits++
                            continue
                        }
                        val nIdx = ny * sw + nx
                        val nGrad = gradBuf[nIdx]
                        if (nGrad >= 24) {
                            borderHits++
                            if (nGrad >= 28) strongBorderHits++
                            continue
                        }
                        if (visited[nIdx].toInt() != 0) continue

                        val nfx = rx0 + nx * step
                        val nfy = ry0 + ny * step
                        val no = (nfy * fw + nfx) * 3
                        val nr = rgb[no].toInt() and 0xFF
                        val ng = rgb[no + 1].toInt() and 0xFF
                        val nb = rgb[no + 2].toInt() and 0xFF
                        val diff = abs(nr - seedR) + abs(ng - seedG) + abs(nb - seedB)
                        if (diff <= 34 && max(nr, max(ng, nb)) >= 32) {
                            visited[nIdx] = 1
                            if (qTail < bfsQueue.size) bfsQueue[qTail++] = nIdx
                        } else {
                            borderHits++
                            if (diff >= 44) strongBorderHits++
                        }
                    }
                }

                // Collect exact row-extrema boundary points and reset touched rows immediately
                val extrema = ArrayList<Pt2D>((maxY - minY + 1) * 2)
                for (y in minY..maxY) {
                    val lx = rowMinX[y]
                    val rx = rowMaxX[y]
                    rowMinX[y] = Int.MAX_VALUE
                    rowMaxX[y] = Int.MIN_VALUE
                    if (lx != Int.MAX_VALUE) {
                        extrema.add(Pt2D(lx.toDouble(), y.toDouble()))
                        if (rx != lx) extrema.add(Pt2D(rx.toDouble(), y.toDouble()))
                    }
                }

                // Uniform single-color solved stickerless face shortcut (Gate 2 still verifies >=7 bevel seams!)
                if (count > maxBlobPx && count <= (frameAreaDown * 0.65).toInt()) {
                    val chromaU = max(seedR, max(seedG, seedB)) - min(seedR, min(seedG, seedB))
                    val cubeLikeU = chromaU >= 36 || min(seedR, min(seedG, seedB)) >= 145
                    if (cubeLikeU && extrema.size >= 8) {
                        val uHull = convexHull(extrema)
                        if (uHull.size >= 4) {
                            val uQuad = simplifyConvexHullToQuad(uHull)
                            if (uQuad != null) {
                                val uFull = ProjectiveTransform.orderQuadClockwise(uQuad.map { Pt2D(rx0 + it.x * step, ry0 + it.y * step) })
                                if (passesCoarseQuadFilter(uFull, frame.width, frame.height)) {
                                    out.add(RawQuadCandidate(uFull, priorScore = 0.68, source = "uniform-face-blob"))
                                }
                            }
                        }
                    }
                    continue
                }

                if (count < minBlobPx || count > maxBlobPx) continue
                // Real stickers have crisp outer edges (black groove or color step), rejecting noisy wood grain!
                if (borderHits > 0 && strongBorderHits < borderHits * 0.36) continue

                val bw = (maxX - minX + 1).toDouble()
                val bh = (maxY - minY + 1).toDouble()
                val bboxAspect = bw / bh.coerceAtLeast(1.0)
                if (bboxAspect !in 0.24..4.2) continue

                val hull = convexHull(extrema)
                if (hull.size < 3) continue
                val hullArea = polygonArea(hull).coerceAtLeast(1.0)
                val solidity = count.toDouble() / hullArea
                if (solidity < 0.68) continue

                val estUnit = min(bw, bh)
                if (estUnit < 4.5) continue
                val chroma = max(seedR, max(seedG, seedB)) - min(seedR, min(seedG, seedB))
                val isCubeLike = chroma >= 36 || min(seedR, min(seedG, seedB)) >= 145
                // Never let dark/muddy background objects (notebooks, keyboards, shadows) bridge into sticker clusters!
                if (!isCubeLike) continue
                blobs.add(StickerBlob(hull, count, minX, minY, maxX, maxY, estUnit, true))
                if (blobs.size >= 600) break
            }
            if (blobs.size >= 600) break
        }

        if (blobs.size < 3) return

        // Coplanar Multi-Face Sticker-Lattice Extraction: cleanly separates 2-face and 3-face cubes
        // by edge-basis orientation and rejects repeating keyboard/tiled-wall grids (> 3x3).
        val latticeObs = ArrayList<StickerQuadObservation>(blobs.size * 2)
        for (b in blobs) {
            val fullHull = b.hullPoints.map { Pt2D(rx0 + it.x * step, ry0 + it.y * step) }
            val quad = simplifyConvexHullToQuad(fullHull) ?: listOf(
                Pt2D(rx0 + b.minX * step.toDouble(), ry0 + b.minY * step.toDouble()),
                Pt2D(rx0 + b.maxX * step.toDouble(), ry0 + b.minY * step.toDouble()),
                Pt2D(rx0 + b.maxX * step.toDouble(), ry0 + b.maxY * step.toDouble()),
                Pt2D(rx0 + b.minX * step.toDouble(), ry0 + b.maxY * step.toDouble())
            )
            latticeObs.addAll(CoplanarFaceLatticeExtractor.splitMergedRunQuad(quad, b.isCubeLikeColor))
        }
        val latticeFaces = CoplanarFaceLatticeExtractor.extractFaces(
            rawStickers = latticeObs,
            frameWidth = frame.width,
            frameHeight = frame.height,
            maxFaces = 6
        )
        out.addAll(latticeFaces)
        for (lf in latticeFaces) {
            if (probeDarkOuterRim(frame, lf.corners)) {
                val exp = expandQuadFromCentroid(lf.corners, 1.05, frame.width, frame.height)
                if (passesCoarseQuadFilter(exp, frame.width, frame.height)) {
                    out.add(RawQuadCandidate(exp, priorScore = lf.priorScore + 0.04, source = "coplanar-lattice-rim"))
                }
            }
        }

        // Cluster nearby similarly-sized sticker blobs into compact 3x3 cube faces (1-face fallback)
        val used = BooleanArray(blobs.size)
        for (i in blobs.indices) {
            if (used[i]) continue
            val cluster = ArrayList<Int>(16)
            val queue = IntArray(blobs.size)
            var h = 0; var t = 0
            queue[t++] = i
            used[i] = true

            while (h < t) {
                val bi = queue[h++]
                cluster.add(bi)
                val a = blobs[bi]
                for (j in blobs.indices) {
                    if (used[j]) continue
                    val b = blobs[j]
                    val unitRatio = min(a.estUnit, b.estUnit) / max(a.estUnit, b.estUnit)
                    if (unitRatio < 0.48) continue
                    val tol = (max(a.estUnit, b.estUnit) * 0.42).roundToInt().coerceAtLeast(4)
                    val overlapX = a.minX - tol <= b.maxX && a.maxX + tol >= b.minX
                    val overlapY = a.minY - tol <= b.maxY && a.maxY + tol >= b.minY
                    if (overlapX && overlapY) {
                        used[j] = true
                        queue[t++] = j
                    }
                }
            }

            // A 3x3 cube face yields ~4..11 sticker blobs (rejects 4x4 colored grids and 40-100 key keyboards!)
            if (cluster.size !in 4..11) continue

            val combinedPts = ArrayList<Pt2D>(cluster.size * 12)
            var totalBlobPx = 0
            var cubeLikeCount = 0
            for (ci in cluster) {
                val b = blobs[ci]
                combinedPts.addAll(b.hullPoints)
                totalBlobPx += b.pixelCount
                if (b.isCubeLikeColor) cubeLikeCount++
            }
            if (cubeLikeCount < (cluster.size * 0.5)) continue

            val clusterHull = convexHull(combinedPts)
            if (clusterHull.size < 4) continue
            val quadDown = simplifyConvexHullToQuad(clusterHull) ?: continue
            val hullArea = polygonArea(clusterHull).coerceAtLeast(1.0)
            val quadArea = polygonArea(quadDown)
            if (quadArea / hullArea < 0.80) continue
            // Reject hollow clutter or severely occluded faces missing >= 40% of sticker area
            if (totalBlobPx.toDouble() / quadArea < 0.40) continue

            // Convert to full-frame pixel coordinates
            val rawFull = quadDown.map { Pt2D(rx0 + it.x * step, ry0 + it.y * step) }
            val ordered = ProjectiveTransform.orderQuadClockwise(rawFull)
            if (!passesCoarseQuadFilter(ordered, frame.width, frame.height)) continue

            // Detect whether a dark plastic border frames the stickers (stickered cube) vs stickerless edge
            val hasDarkOuterRim = probeDarkOuterRim(frame, ordered)
            val expandFactor = if (hasDarkOuterRim) 1.055 else 1.018
            val expanded = expandQuadFromCentroid(ordered, expandFactor, frame.width, frame.height)
            if (passesCoarseQuadFilter(expanded, frame.width, frame.height)) {
                val score = 0.72 + (cluster.size.coerceAtMost(9) / 9.0) * 0.28
                out.add(RawQuadCandidate(expanded, priorScore = score, source = "sticker-cluster"))
            }
            // Also keep slightly tighter unexpanded version as backup candidate when dark rim probe is borderline
            if (hasDarkOuterRim) {
                val tight = expandQuadFromCentroid(ordered, 1.02, frame.width, frame.height)
                if (passesCoarseQuadFilter(tight, frame.width, frame.height)) {
                    out.add(RawQuadCandidate(tight, priorScore = 0.62, source = "sticker-cluster-tight"))
                }
            }
        }
    }

    private fun extractEdgeContourQuads(
        rx0: Int,
        ry0: Int,
        step: Int,
        sw: Int,
        sh: Int,
        frameWidth: Int,
        frameHeight: Int,
        edgeThresh: Int,
        out: MutableList<RawQuadCandidate>
    ) {
        val n = sw * sh
        for (i in 0 until n) {
            edgeMask[i] = if (gradBuf[i] >= edgeThresh) 1 else 0
        }

        // 1-pass 3x3 dilation seals 1px corner breaks
        dilateMask.fill(0, 0, n)
        for (y in 1 until sh - 1) {
            val row = y * sw
            for (x in 1 until sw - 1) {
                if (edgeMask[row + x].toInt() != 0) {
                    dilateMask[row - sw + x - 1] = 1
                    dilateMask[row - sw + x] = 1
                    dilateMask[row - sw + x + 1] = 1
                    dilateMask[row + x - 1] = 1
                    dilateMask[row + x] = 1
                    dilateMask[row + x + 1] = 1
                    dilateMask[row + sw + x - 1] = 1
                    dilateMask[row + sw + x] = 1
                    dilateMask[row + sw + x + 1] = 1
                }
            }
        }

        visited.fill(0, 0, n)
        val minSpan = max(14, (40 / step))

        for (sy in 1 until sh - 1) {
            val rowOff = sy * sw
            for (sx in 1 until sw - 1) {
                val startIdx = rowOff + sx
                if (dilateMask[startIdx].toInt() == 0 || visited[startIdx].toInt() != 0) continue

                var qHead = 0
                var qTail = 0
                bfsQueue[qTail++] = startIdx
                visited[startIdx] = 1

                var minX = sx; var maxX = sx
                var minY = sy; var maxY = sy
                var count = 0

                while (qHead < qTail) {
                    val cur = bfsQueue[qHead++]
                    val cx = cur % sw
                    val cy = cur / sw
                    count++
                    if (cx < minX) minX = cx
                    if (cx > maxX) maxX = cx
                    if (cy < minY) minY = cy
                    if (cy > maxY) maxY = cy

                    if (rowMinX[cy] == Int.MAX_VALUE) {
                        rowMinX[cy] = cx
                        rowMaxX[cy] = cx
                    } else {
                        if (cx < rowMinX[cy]) rowMinX[cy] = cx
                        if (cx > rowMaxX[cy]) rowMaxX[cy] = cx
                    }

                    for (dy in -1..1) {
                        val ny = cy + dy
                        if (ny <= 0 || ny >= sh - 1) continue
                        val nRow = ny * sw
                        for (dx in -1..1) {
                            if (dx == 0 && dy == 0) continue
                            val nx = cx + dx
                            if (nx <= 0 || nx >= sw - 1) continue
                            val nIdx = nRow + nx
                            if (dilateMask[nIdx].toInt() != 0 && visited[nIdx].toInt() == 0) {
                                visited[nIdx] = 1
                                if (qTail < bfsQueue.size) bfsQueue[qTail++] = nIdx
                            }
                        }
                    }
                }

                // Exact lossless convex hull input via per-row (minX, maxX) extrema!
                val extrema = ArrayList<Pt2D>((maxY - minY + 1) * 2)
                for (y in minY..maxY) {
                    val lx = rowMinX[y]
                    val rx = rowMaxX[y]
                    rowMinX[y] = Int.MAX_VALUE
                    rowMaxX[y] = Int.MIN_VALUE
                    if (lx != Int.MAX_VALUE) {
                        extrema.add(Pt2D(lx.toDouble(), y.toDouble()))
                        if (rx != lx) extrema.add(Pt2D(rx.toDouble(), y.toDouble()))
                    }
                }

                val bw = maxX - minX + 1
                val bh = maxY - minY + 1
                if (bw < minSpan || bh < minSpan || extrema.size < 8) continue

                val hull = convexHull(extrema)
                if (hull.size < 4) continue
                // Multi-face 5-6 vertex convex hull subdivision (2-face creases & 3-face Y-junction hexagons)
                val fullHullPts = hull.map { Pt2D(rx0 + it.x * step, ry0 + it.y * step) }
                if (hull.size in 5..6) {
                    val splits = CoplanarFaceLatticeExtractor.subdivideMultiFaceHexagon(
                        hullPts = fullHullPts,
                        fullFrameArea = frameWidth.toDouble() * frameHeight.toDouble()
                    )
                    out.addAll(splits)
                }
                val quadDown = simplifyConvexHullToQuad(hull) ?: continue
                val hullArea = polygonArea(hull).coerceAtLeast(1.0)
                val quadArea = polygonArea(quadDown)
                val quadHullRatio = quadArea / hullArea
                if (quadHullRatio < 0.84) continue

                val fullCorners = quadDown.map { Pt2D(rx0 + it.x * step, ry0 + it.y * step) }
                val ordered = ProjectiveTransform.orderQuadClockwise(fullCorners)
                if (!passesCoarseQuadFilter(ordered, frameWidth, frameHeight)) continue

                out.add(RawQuadCandidate(ordered, priorScore = 0.55 + (quadHullRatio - 0.84) * 1.5, source = "edge-contour"))
            }
        }
    }

    private fun probeDarkOuterRim(frame: PatchRgb, orderedCorners: List<Pt2D>): Boolean {
        val cx = orderedCorners.sumOf { it.x } * 0.25
        val cy = orderedCorners.sumOf { it.y } * 0.25
        var darkHits = 0
        var totalProbes = 0
        for (i in 0 until 4) {
            val a = orderedCorners[i]
            val b = orderedCorners[(i + 1) % 4]
            for (t in doubleArrayOf(0.25, 0.50, 0.75)) {
                val mx = a.x + (b.x - a.x) * t
                val my = a.y + (b.y - a.y) * t
                val px = (cx + (mx - cx) * 1.045).roundToInt().coerceIn(0, frame.width - 1)
                val py = (cy + (my - cy) * 1.045).roundToInt().coerceIn(0, frame.height - 1)
                val luma = frame.luma(px, py)
                if (luma < 48.0) darkHits++
                totalProbes++
            }
        }
        return totalProbes > 0 && darkHits >= (totalProbes * 0.55)
    }

    private fun expandQuadFromCentroid(
        corners: List<Pt2D>,
        factor: Double,
        frameW: Int,
        frameH: Int
    ): List<Pt2D> {
        val cx = corners.sumOf { it.x } * 0.25
        val cy = corners.sumOf { it.y } * 0.25
        return corners.map { p ->
            Pt2D(
                x = (cx + (p.x - cx) * factor).coerceIn(0.0, frameW - 1.0),
                y = (cy + (p.y - cy) * factor).coerceIn(0.0, frameH - 1.0)
            )
        }
    }

    private fun passesCoarseQuadFilter(pts: List<Pt2D>, frameW: Int, frameH: Int): Boolean {
        if (!ProjectiveTransform.isStrictlyConvexQuad(pts)) return false
        val topW = hypot(pts[1].x - pts[0].x, pts[1].y - pts[0].y)
        val botW = hypot(pts[2].x - pts[3].x, pts[2].y - pts[3].y)
        val leftH = hypot(pts[3].x - pts[0].x, pts[3].y - pts[0].y)
        val rightH = hypot(pts[2].x - pts[1].x, pts[2].y - pts[1].y)
        val minEdge = min(min(topW, botW), min(leftH, rightH))
        if (minEdge < 34.0) return false
        val avgW = 0.5 * (topW + botW)
        val avgH = 0.5 * (leftH + rightH)
        val aspect = avgW / avgH.coerceAtLeast(1.0)
        if (aspect !in 0.45..2.22) return false
        val area = polygonArea(pts)
        val frameArea = frameW.toDouble() * frameH.toDouble()
        return area >= frameArea * 0.010 && area <= frameArea * 0.90
    }

    private fun maxCornerDist(a: List<Pt2D>, b: List<Pt2D>): Double {
        var worst = 0.0
        for (i in 0 until 4) {
            val d = hypot(a[i].x - b[i].x, a[i].y - b[i].y)
            if (d > worst) worst = d
        }
        return worst
    }

    private fun ensureScratch(n: Int, sh: Int) {
        if (gradBuf.size < n) gradBuf = IntArray(n)
        if (edgeMask.size < n) edgeMask = ByteArray(n)
        if (dilateMask.size < n) dilateMask = ByteArray(n)
        if (visited.size < n) visited = ByteArray(n)
        if (bfsQueue.size < n) bfsQueue = IntArray(n)
        if (rowMinX.size < sh) {
            rowMinX = IntArray(sh) { Int.MAX_VALUE }
            rowMaxX = IntArray(sh) { Int.MIN_VALUE }
        } else {
            for (y in 0 until sh) {
                rowMinX[y] = Int.MAX_VALUE
                rowMaxX[y] = Int.MIN_VALUE
            }
        }
    }

    companion object {
        /**
         * Andrew's monotone chain convex hull ($O(n \log n)$).
         */
        internal fun convexHull(points: List<Pt2D>): List<Pt2D> {
            if (points.size <= 3) return points
            val sorted = points.sortedWith(compareBy<Pt2D> { it.x }.thenBy { it.y })
            val lower = ArrayList<Pt2D>(sorted.size)
            for (p in sorted) {
                while (lower.size >= 2 && cross(lower[lower.size - 2], lower[lower.size - 1], p) <= 0.0) {
                    lower.removeAt(lower.size - 1)
                }
                lower.add(p)
            }
            val upper = ArrayList<Pt2D>(sorted.size)
            for (i in sorted.indices.reversed()) {
                val p = sorted[i]
                while (upper.size >= 2 && cross(upper[upper.size - 2], upper[upper.size - 1], p) <= 0.0) {
                    upper.removeAt(upper.size - 1)
                }
                upper.add(p)
            }
            lower.removeAt(lower.size - 1)
            upper.removeAt(upper.size - 1)
            lower.addAll(upper)
            return lower
        }

        /**
         * Iteratively prunes the convex-hull vertex causing minimum area loss until exactly 4
         * corners remain — reliably recovers rotated squares and perspective trapezoids even
         * with rounded Rubik's Cube corners.
         */
        internal fun simplifyConvexHullToQuad(hull: List<Pt2D>): List<Pt2D>? {
            if (hull.size < 4) return null
            if (hull.size == 4) return hull
            val poly = ArrayList(hull)
            while (poly.size > 4) {
                var minArea = Double.POSITIVE_INFINITY
                var minIdx = 0
                val m = poly.size
                for (i in 0 until m) {
                    val prev = poly[(i + m - 1) % m]
                    val curr = poly[i]
                    val next = poly[(i + 1) % m]
                    val triArea = abs(cross(prev, curr, next)) * 0.5
                    if (triArea < minArea) {
                        minArea = triArea
                        minIdx = i
                    }
                }
                poly.removeAt(minIdx)
            }
            return poly
        }

        private fun cross(o: Pt2D, a: Pt2D, b: Pt2D): Double {
            return (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)
        }

        private fun polygonArea(pts: List<Pt2D>): Double {
            var sum = 0.0
            for (i in pts.indices) {
                val a = pts[i]
                val b = pts[(i + 1) % pts.size]
                sum += (a.x * b.y - b.x * a.y)
            }
            return abs(sum) * 0.5
        }
    }
}

/**
 * Pure-Kotlin end-to-end Full-Frame Automatic Rubik's Cube Scanner combining:
 * - FullFrameCubeLocator (zero fixed-box multi-cue full-frame search)
 * - FullFrameQuadTracker (adaptive ROI tracking + smoothing + occlusion recovery)
 * - ProjectiveTransform (exact 8-DoF homography rectification)
 * - CubeScanPipeline (strict 5-gate verification + 6-face history)
 *
 * Used both as an offline Android fallback and directly inside pixel-level JVM regression tests!
 */
class FullFrameCubeScanner(
    autoHoldMs: Long = 460L,
    capturedBannerMs: Long = 650L,
    colorConfig: ColorCalibrationConfig = ColorCalibrationConfig(),
    colorProfile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL
) {
    val locator = FullFrameCubeLocator()
    val tracker = FullFrameQuadTracker()
    val pipeline = CubeScanPipeline(
        autoHoldMs = autoHoldMs,
        capturedBannerMs = capturedBannerMs,
        colorConfig = colorConfig,
        colorProfile = colorProfile
    )

    fun setTargetFace(face: Face, requireTransitionFromPrevious: Boolean = false, nowMs: Long = System.currentTimeMillis()) {
        pipeline.setTargetFace(face, requireTransitionFromPrevious, nowMs)
    }

    fun resetAll() {
        tracker.reset()
        pipeline.resetAll()
    }

    fun validateManualCapture(feedback: ScanFrameFeedback?, nowMs: Long): ManualCaptureDecision {
        return pipeline.validateManualCapture(feedback, nowMs)
    }

    fun beginSingleFaceRescan(slotId: Int) {
        pipeline.beginSingleFaceRescan(slotId)
    }

    fun cancelSingleFaceRescan() {
        pipeline.cancelSingleFaceRescan()
    }

    fun removeRegisteredFace(slotId: Int) {
        pipeline.removeRegisteredFace(slotId)
    }

    fun reconstructCompleteCube(): CubeReconstructionResult? {
        return pipeline.reconstructRegisteredCube()
    }

    fun validateOrderIndependentManualCapture(nowMs: Long): ManualCaptureDecision {
        return pipeline.validateOrderIndependentManualCapture(nowMs)
    }

    /**
     * Full-frame order-independent + multi-face automatic scanning pass on a raw RGB frame.
     */
    fun processFullFrameOrderIndependent(
        frame: PatchRgb,
        nowMs: Long,
        previewWidth: Int = 0,
        previewHeight: Int = 0,
        maxCandidates: Int = 8,
        hintSearchRect: PixelRect? = null
    ): ScanFrameFeedback {
        val t0 = System.nanoTime()
        val w = frame.width
        val h = frame.height
        val visibleBounds: VisibleAnalysisBounds? = if (previewWidth > 0 && previewHeight > 0) {
            PreviewToAnalysisMapper.visibleAnalysisBounds(previewWidth, previewHeight, w, h)
        } else {
            null
        }
        val fullRect = visibleBounds?.toPixelRect(w, h) ?: PixelRect(0, 0, w, h)

        val plan = tracker.nextSearchPlan(w, h, visibleBounds, nowMs)
        val initialSearchRect = if (plan.isFullFrame && hintSearchRect != null) hintSearchRect else plan.searchRoi
        var rawCandidates = locator.findCandidates(
            frame = frame,
            searchRect = initialSearchRect,
            maxCandidates = maxCandidates,
            tracker = tracker,
            nowMs = nowMs
        )
        var usedRoi = !plan.isFullFrame || (hintSearchRect != null && initialSearchRect != fullRect)
        // Mirror CubeFaceAnalyzer anti-flicker lock: include motion-predicted quad as a live-verified
        // candidate (every pixel still strictly passes Gates 1-4 so blank walls/removed cubes fail instantly).
        val predicted = plan.predictedCorners
        if (plan.mode == QuadTrackerMode.TRACKING && predicted != null && predicted.size == 4) {
            val predSide = ProjectiveTransform.averageSideLength(predicted).coerceAtLeast(1.0)
            val alreadyNear = rawCandidates.any { cand ->
                val aligned = ProjectiveTransform.orderQuadClockwise(cand.corners, predicted)
                var maxD = 0.0
                for (i in 0 until 4) {
                    val d = hypot(aligned[i].x - predicted[i].x, aligned[i].y - predicted[i].y)
                    if (d > maxD) maxD = d
                }
                maxD < predSide * 0.045
            }
            if (!alreadyNear) {
                rawCandidates = rawCandidates + RawQuadCandidate(
                    corners = predicted,
                    priorScore = 1.20,
                    source = "tracker-predicted"
                )
            }
        }
        var faceCandidates = buildFaceCandidates(frame, rawCandidates, visibleBounds)

        if (usedRoi && (faceCandidates.isEmpty() || faceCandidates.none { c ->
                val ev = c.cachedEval ?: pipeline.evaluateCandidateStatic(c.quad, c.warpedPatch).also { c.cachedEval = it }
                ev.presenceOk && ev.grid.passed
            })
        ) {
            rawCandidates = locator.findCandidates(
                frame = frame,
                searchRect = fullRect,
                maxCandidates = maxCandidates,
                tracker = tracker,
                nowMs = nowMs
            )
            faceCandidates = buildFaceCandidates(frame, rawCandidates, visibleBounds)
            usedRoi = false
        }

        val fb = pipeline.processOrderIndependentCandidates(
            candidates = faceCandidates,
            nowMs = nowMs,
            tracker = tracker,
            isUsingRoiTracking = usedRoi
        )

        val previewNormQuad = fb.trackedQuadAnalysisPx?.map { pt ->
            PreviewToAnalysisMapper.mapAnalysisPointToPreview(pt.x, pt.y, previewWidth, previewHeight, w, h)
        }
        val mappedFaces = fb.trackedFaces.map { faceOverlay ->
            faceOverlay.copy(
                cornersPreviewNorm = faceOverlay.cornersAnalysisPx.map { pt ->
                    PreviewToAnalysisMapper.mapAnalysisPointToPreview(pt.x, pt.y, previewWidth, previewHeight, w, h)
                }
            )
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        return fb.copy(
            trackedQuadPreviewNorm = previewNormQuad,
            trackedFaces = mappedFaces,
            processingTimeMs = elapsedMs
        )
    }

    fun processFullFrame(
        frame: PatchRgb,
        nowMs: Long,
        previewWidth: Int = 0,
        previewHeight: Int = 0,
        maxCandidates: Int = 6
    ): ScanFrameFeedback {
        val t0 = System.nanoTime()
        val w = frame.width
        val h = frame.height
        val visibleBounds: VisibleAnalysisBounds? = if (previewWidth > 0 && previewHeight > 0) {
            PreviewToAnalysisMapper.visibleAnalysisBounds(previewWidth, previewHeight, w, h)
        } else {
            null
        }

        val plan = tracker.nextSearchPlan(w, h, visibleBounds, nowMs)
        var rawCandidates = locator.findCandidates(
            frame = frame,
            searchRect = plan.searchRoi,
            maxCandidates = maxCandidates,
            tracker = tracker,
            nowMs = nowMs
        )
        var usedRoi = !plan.isFullFrame

        var faceCandidates = buildFaceCandidates(frame, rawCandidates, visibleBounds)

        // If fast ROI search found no verified cube face, immediately fall back to full-frame search!
        if (usedRoi && (faceCandidates.isEmpty() || faceCandidates.none { c ->
                val ev = pipeline.evaluateCandidateStatic(c.quad, c.warpedPatch)
                ev.presenceOk && ev.grid.passed
            })
        ) {
            val fullRect = visibleBounds?.toPixelRect(w, h) ?: PixelRect(0, 0, w, h)
            rawCandidates = locator.findCandidates(
                frame = frame,
                searchRect = fullRect,
                maxCandidates = maxCandidates,
                tracker = tracker,
                nowMs = nowMs
            )
            faceCandidates = buildFaceCandidates(frame, rawCandidates, visibleBounds)
            usedRoi = false
        }

        val fb = pipeline.processCandidates(
            candidates = faceCandidates,
            nowMs = nowMs,
            tracker = tracker,
            isUsingRoiTracking = usedRoi
        )

        val previewNormQuad = fb.trackedQuadAnalysisPx?.map { pt ->
            PreviewToAnalysisMapper.mapAnalysisPointToPreview(
                xPx = pt.x,
                yPx = pt.y,
                previewWidth = previewWidth,
                previewHeight = previewHeight,
                analysisWidth = w,
                analysisHeight = h
            )
        }
        val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
        return fb.copy(
            trackedQuadPreviewNorm = previewNormQuad,
            processingTimeMs = elapsedMs
        )
    }

    private fun buildFaceCandidates(
        frame: PatchRgb,
        rawCandidates: List<RawQuadCandidate>,
        visibleBounds: VisibleAnalysisBounds?
    ): List<FaceCandidate> {
        val result = ArrayList<FaceCandidate>(rawCandidates.size)
        for (raw in rawCandidates) {
            val warped = locator.warpCandidate(frame, raw.corners) ?: continue
            val quad = QuadGeometry(
                corners = raw.corners,
                isConvex = ProjectiveTransform.isStrictlyConvexQuad(raw.corners),
                frameWidth = frame.width,
                frameHeight = frame.height,
                visibleBounds = visibleBounds
            )
            result.add(FaceCandidate(quad = quad, warpedPatch = warped, detectorPriorScore = raw.priorScore))
        }
        return result
    }
}
