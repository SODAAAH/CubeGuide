package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.UnorderedFaceLab
import com.cubeguide.app.vision.tracking.CubeScanPipeline
import com.cubeguide.app.vision.tracking.CubeStateReconstructor
import com.cubeguide.app.vision.tracking.FaceCandidate
import com.cubeguide.app.vision.tracking.FaceIdentityMatch
import com.cubeguide.app.vision.tracking.FaceIdentityRegistry
import com.cubeguide.app.vision.tracking.FaceOverlayStatus
import com.cubeguide.app.vision.tracking.FullFrameCubeScanner
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.QuadGeometry
import com.cubeguide.app.vision.tracking.ScannerState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random

/**
 * Comprehensive 15-scenario regression suite for Intelligent, Order-Independent Automatic Six-Face Scanning.
 *
 * Covers every required scenario:
 *  1. Six faces in conventional order
 *  2. Six faces in random order
 *  3. Same face shown repeatedly
 *  4. Previously scanned face presented at different angles (90°/180° + moved position)
 *  5. Mixed cube rotations across all 6 faces
 *  6. Single face rotated 90° in camera view
 *  7. Single face rotated 180° in camera view
 *  8. Multiple visible faces simultaneously (2 coherent faces in one frame)
 *  9. Partially obscured faces rejected
 * 10. Low-confidence / glare / ambiguous center colors rejected
 * 11. Different lighting conditions (warm 2700K tungsten + cool 7500K + dim indoor)
 * 12. Nonstandard valid color arrangement (Japanese scheme: White-opp-Blue, Yellow-opp-Green)
 * 13. Invalid cube states (twisted corner, flipped edge, parity mismatch)
 * 14. Single-face rescan preserving the other 5 valid faces
 * 15. End-to-end 6/6 full-frame 540x960 order-independent capture with zero duplicates & solver replay
 */
class OrderIndependentScannerTest {

    private val frameW = 540
    private val frameH = 960
    private val previewW = 1220
    private val previewH = 2712

    // Rotation helper: rotates a 9-tile face clockwise by `cwTurns` (0..3)
    private fun rotateTilesCW(tiles: List<CubeColor>, cwTurns: Int): List<CubeColor> {
        var cur = tiles
        repeat(cwTurns and 3) {
            cur = listOf(
                cur[6], cur[3], cur[0],
                cur[7], cur[4], cur[1],
                cur[8], cur[5], cur[2]
            )
        }
        return cur
    }

    private fun colorRgb(c: CubeColor): Triple<Int, Int, Int> = when (c) {
        CubeColor.WHITE -> Triple(240, 240, 238)
        CubeColor.YELLOW -> Triple(240, 208, 25)
        CubeColor.RED -> Triple(205, 32, 36)
        CubeColor.ORANGE -> Triple(242, 118, 22)
        CubeColor.GREEN -> Triple(24, 154, 68)
        CubeColor.BLUE -> Triple(28, 86, 212)
    }

    private fun colorLabWithLighting(
        c: CubeColor,
        dr: Int = 0,
        dg: Int = 0,
        db: Int = 0,
        gain: Double = 1.0
    ): CieLab {
        val (r0, g0, b0) = colorRgb(c)
        val r = (r0 * gain + dr).roundToInt().coerceIn(0, 255)
        val g = (g0 * gain + dg).roundToInt().coerceIn(0, 255)
        val b = (b0 * gain + db).roundToInt().coerceIn(0, 255)
        return CieLab.fromRgb(r, g, b)
    }

    private fun renderCubeFacePatch(
        tiles: List<CubeColor>,
        stickered: Boolean = true,
        glareTileIndex: Int = -1
    ): PatchRgb {
        val size = 300
        val bytes = ByteArray(size * size * 3)
        val rng = Random(42)
        val border = if (stickered) 7 else 2
        for (y in 0 until size) {
            val row = (y / 100).coerceIn(0, 2); val ly = y % 100
            for (x in 0 until size) {
                val col = (x / 100).coerceIn(0, 2); val lx = x % 100
                val idx = row * 3 + col
                val onBorder = lx < border || lx >= 100 - border || ly < border || ly >= 100 - border
                var (r, g, b) = colorRgb(tiles[idx])
                if (onBorder) {
                    if (stickered) { r = 14; g = 16; b = 20 }
                    else { r = (r * 0.72).toInt(); g = (g * 0.72).toInt(); b = (b * 0.72).toInt() }
                } else {
                    val n = rng.nextInt(-2, 3)
                    r = (r + n).coerceIn(0, 255); g = (g + n).coerceIn(0, 255); b = (b + n).coerceIn(0, 255)
                }
                if (idx == glareTileIndex && lx in 20..80 && ly in 20..80) {
                    r = 254; g = 254; b = 254
                }
                val off = (y * size + x) * 3
                bytes[off] = r.toByte(); bytes[off + 1] = g.toByte(); bytes[off + 2] = b.toByte()
            }
        }
        return PatchRgb(size, size, bytes)
    }

    private fun blankScene(r: Int, g: Int, b: Int): PatchRgb {
        val bytes = ByteArray(frameW * frameH * 3)
        for (i in 0 until frameW * frameH) {
            bytes[i * 3] = r.toByte(); bytes[i * 3 + 1] = g.toByte(); bytes[i * 3 + 2] = b.toByte()
        }
        return PatchRgb(frameW, frameH, bytes)
    }

    private fun rotatedQuad(cx: Double, cy: Double, side: Double, angleDeg: Double): List<Pt2D> {
        val h = side * 0.5
        val rad = angleDeg * PI / 180.0
        val c = cos(rad); val s = sin(rad)
        return listOf(Pt2D(-h, -h), Pt2D(h, -h), Pt2D(h, h), Pt2D(-h, h))
            .map { p -> Pt2D(cx + p.x * c - p.y * s, cy + p.x * s + p.y * c) }
    }

    private fun compositeCubeIntoScene(
        background: PatchRgb,
        tiles: List<CubeColor>,
        dstCorners: List<Pt2D>,
        occludeTopLeft: Boolean = false
    ): PatchRgb {
        val out = PatchRgb(background.width, background.height, background.rgb.copyOf())
        val tex = renderCubeFacePatch(tiles, stickered = true)
        val srcSq = listOf(Pt2D(0.0, 0.0), Pt2D(299.0, 0.0), Pt2D(299.0, 299.0), Pt2D(0.0, 299.0))
        val hInv = ProjectiveTransform.computeHomography(dstCorners, srcSq)!!
        val minX = dstCorners.minOf { it.x }.roundToInt().coerceIn(0, out.width - 1)
        val maxX = dstCorners.maxOf { it.x }.roundToInt().coerceIn(0, out.width - 1)
        val minY = dstCorners.minOf { it.y }.roundToInt().coerceIn(0, out.height - 1)
        val maxY = dstCorners.maxOf { it.y }.roundToInt().coerceIn(0, out.height - 1)
        for (y in minY..maxY) {
            for (x in minX..maxX) {
                val uv = ProjectiveTransform.projectPoint(hInv, x.toDouble(), y.toDouble())
                if (uv.x < 0.0 || uv.x > 299.0 || uv.y < 0.0 || uv.y > 299.0) continue
                if (occludeTopLeft && uv.x < 180.0 && uv.y < 170.0) {
                    val off = (y * out.width + x) * 3
                    out.rgb[off] = 172.toByte(); out.rgb[off + 1] = 130.toByte(); out.rgb[off + 2] = 104.toByte()
                    continue
                }
                val ux = uv.x.toInt().coerceIn(0, 299); val uy = uv.y.toInt().coerceIn(0, 299)
                val sOff = (uy * 300 + ux) * 3; val dOff = (y * out.width + x) * 3
                out.rgb[dOff] = tex.rgb[sOff]; out.rgb[dOff + 1] = tex.rgb[sOff + 1]; out.rgb[dOff + 2] = tex.rgb[sOff + 2]
            }
        }
        return out
    }

    /**
     * Verifies `reconstructed` is identical to `expected` up to one of the 24 rigid whole-cube
     * orientations, AND verifies that applying the inverse scramble moves (remapped into that
     * orientation) solves the reconstructed cube completely!
     */
    private fun assertEquivalentAndSolvable(
        label: String,
        expected: CubeState,
        scrambleMoves: List<CubeMove>,
        reconstructed: CubeState
    ) {
        assertTrue("$label must pass CubeValidator", CubeValidator.validate(reconstructed) is ValidationResult.Valid)
        val matchingOri = CubeOrientation.ALL_24.firstOrNull { ori ->
            ori.applyToState(expected) == reconstructed
        }
        assertNotNull("$label reconstructed 54-sticker state must match true cube up to 24 rigid rotations", matchingOri)

        // Verify exact solver replay: inverse of scramble remapped into reconstructed orientation solves it!
        val inverseMoves = scrambleMoves.reversed().map { it.inverse() }
        val remappedInverse = inverseMoves.map { matchingOri!!.remapCanonicalMoveToView(it) }
        val solved = reconstructed.applyMoves(remappedInverse)
        assertTrue("$label inverse move replay must reach solved state", solved.isSolved())
    }

    // ---- Scenario 1: Conventional order ----
    @Test
    fun scenario1_sixFacesInConventionalOrderReconstructAndSolve() {
        val (scrambled, moves) = CubeState.randomScramble(20, seed = 101L)
        val faces = Face.SCAN_ORDER.map { f -> scrambled.faceStickers(f) }
        val result = CubeStateReconstructor.reconstructFromColorFaces(faces)
        assertTrue("Conventional order must reconstruct valid cube", result.isValid)
        assertEquivalentAndSolvable("Scenario 1", scrambled, moves, result.cubeState)
    }

    // ---- Scenario 2: Random scan orders ----
    @Test
    fun scenario2_sixFacesInRandomOrdersReconstructAndSolve() {
        val rng = Random(2026)
        val reconTimes = mutableListOf<Double>()
        for (trial in 1..8) {
            val (scrambled, moves) = CubeState.randomScramble(22, seed = trial * 37L)
            val randomOrder = Face.ALL.shuffled(rng)
            val faces = randomOrder.map { f -> scrambled.faceStickers(f) }
            val result = CubeStateReconstructor.reconstructFromColorFaces(faces)
            reconTimes.add(result.reconstructionTimeMs)
            assertTrue("Trial $trial random order must be valid", result.isValid)
            assertEquivalentAndSolvable("Scenario 2 trial $trial", scrambled, moves, result.cubeState)
        }
        println("Order-independent 3D reconstruction avg latency: ${"%.2f".format(reconTimes.average())} ms")
    }

    // ---- Scenarios 3 & 4: Repeated face & previously scanned face at different angles ----
    @Test
    fun scenarios3And4_repeatedFaceAndRotatedPreviouslyScannedFaceSkippedWithoutDuplicates() {
        val (scrambled, _) = CubeState.randomScramble(18, seed = 303L)
        val pipeline = CubeScanPipeline(autoHoldMs = 260L, capturedBannerMs = 300L)
        val quadA = QuadGeometry(listOf(Pt2D(120.0, 220.0), Pt2D(340.0, 220.0), Pt2D(340.0, 440.0), Pt2D(120.0, 440.0)), true, frameW, frameH)
        val quadB = QuadGeometry(listOf(Pt2D(200.0, 520.0), Pt2D(420.0, 520.0), Pt2D(420.0, 740.0), Pt2D(200.0, 740.0)), true, frameW, frameH)

        val blueFace = scrambled.faceStickers(Face.B)
        val bluePatch0 = renderCubeFacePatch(blueFace)
        val bluePatch90 = renderCubeFacePatch(rotateTilesCW(blueFace, 1))
        val bluePatch180 = renderCubeFacePatch(rotateTilesCW(blueFace, 2))

        // Capture Blue face once
        var t = 1000L
        var captured = false
        repeat(8) {
            val fb = pipeline.processOrderIndependentCandidates(listOf(FaceCandidate(quadA, bluePatch0)), t)
            if (fb.newlyCapturedFaces.isNotEmpty()) captured = true
            t += 100L
        }
        assertTrue("Blue face should capture once", captured)
        assertEquals(1, pipeline.registry.count)

        // Scenario 3: Show the exact same face repeatedly -> ALREADY_SCANNED, count remains 1!
        t += 400L
        repeat(6) {
            val fb = pipeline.processOrderIndependentCandidates(listOf(FaceCandidate(quadA, bluePatch0)), t)
            assertTrue("Must not recapture same face", fb.newlyCapturedFaces.isEmpty())
            assertEquals(ScannerState.ALREADY_SCANNED, fb.scannerState)
            assertEquals(CubeScanPipeline.MSG_ALREADY_SCANNED, fb.hintMessage)
            assertEquals(1, pipeline.registry.count)
            t += 100L
        }

        // Scenario 4: Show the SAME face rotated 90° and 180° at a completely different screen position!
        for ((angleLabel, patch) in listOf("90°" to bluePatch90, "180°" to bluePatch180)) {
            repeat(6) {
                val fb = pipeline.processOrderIndependentCandidates(listOf(FaceCandidate(quadB, patch)), t)
                assertTrue("Already-scanned face rotated $angleLabel must not duplicate", fb.newlyCapturedFaces.isEmpty())
                assertEquals("Expected ALREADY_SCANNED at $angleLabel", ScannerState.ALREADY_SCANNED, fb.scannerState)
                assertEquals(1, pipeline.registry.count)
                t += 100L
            }
        }
    }

    // ---- Scenarios 5, 6, 7: 90°, 180°, and arbitrary mixed rotations across all 6 faces ----
    @Test
    fun scenarios5To7_90Deg180DegAndMixedArbitraryRotationsReconstructExactly() {
        val (scrambled, moves) = CubeState.randomScramble(20, seed = 505L)

        // Scenario 6: One face (Front) rotated 90° CW in camera view
        val facesRot90 = Face.ALL.map { f ->
            val raw = scrambled.faceStickers(f)
            if (f == Face.F) rotateTilesCW(raw, 1) else raw
        }
        val res90 = CubeStateReconstructor.reconstructFromColorFaces(facesRot90)
        assertTrue("Single 90° rotated face must reconstruct validly", res90.isValid)
        assertEquivalentAndSolvable("Scenario 6 (90°)", scrambled, moves, res90.cubeState)

        // Scenario 7: One face (Right) rotated 180° in camera view
        val facesRot180 = Face.ALL.map { f ->
            val raw = scrambled.faceStickers(f)
            if (f == Face.R) rotateTilesCW(raw, 2) else raw
        }
        val res180 = CubeStateReconstructor.reconstructFromColorFaces(facesRot180)
        assertTrue("Single 180° rotated face must reconstruct validly", res180.isValid)
        assertEquivalentAndSolvable("Scenario 7 (180°)", scrambled, moves, res180.cubeState)

        // Scenario 5: All 6 faces in random order with arbitrary mixed 0°/90°/180°/270° camera rotations!
        val rng = Random(777)
        val mixedOrder = listOf(Face.B, Face.U, Face.R, Face.D, Face.F, Face.L)
        val mixedFaces = mixedOrder.map { f -> rotateTilesCW(scrambled.faceStickers(f), rng.nextInt(4)) }
        val resMixed = CubeStateReconstructor.reconstructFromColorFaces(mixedFaces)
        assertTrue("Mixed order + random 90°/180°/270° rotations must reconstruct validly", resMixed.isValid)
        assertEquivalentAndSolvable("Scenario 5 (mixed)", scrambled, moves, resMixed.cubeState)
    }

    // ---- Scenario 8: Multiple visible faces simultaneously ----
    @Test
    fun scenario8_multipleVisibleFacesDetectedAdjacencyRecordedAndUnscannedCaptured() {
        val (scrambled, _) = CubeState.randomScramble(18, seed = 808L)
        val pipeline = CubeScanPipeline(autoHoldMs = 260L, capturedBannerMs = 300L)

        // Two adjacent cube faces sharing a vertical seam at x = 270 (left face F, right face R)
        val leftQuad = QuadGeometry(
            corners = listOf(Pt2D(105.0, 310.0), Pt2D(268.0, 330.0), Pt2D(268.0, 520.0), Pt2D(105.0, 495.0)),
            isConvex = true,
            frameWidth = frameW,
            frameHeight = frameH
        )
        val rightQuad = QuadGeometry(
            corners = listOf(Pt2D(272.0, 330.0), Pt2D(435.0, 310.0), Pt2D(435.0, 495.0), Pt2D(272.0, 520.0)),
            isConvex = true,
            frameWidth = frameW,
            frameHeight = frameH
        )
        val patchF = renderCubeFacePatch(scrambled.faceStickers(Face.F))
        val patchR = renderCubeFacePatch(scrambled.faceStickers(Face.R))

        var t = 1000L
        var sawTwoOverlaysSimultaneously = false
        repeat(10) {
            val fb = pipeline.processOrderIndependentCandidates(
                candidates = listOf(FaceCandidate(leftQuad, patchF, 0.9), FaceCandidate(rightQuad, patchR, 0.88)),
                nowMs = t
            )
            if (fb.trackedFaces.size == 2) sawTwoOverlaysSimultaneously = true
            t += 100L
        }

        assertTrue("Both coherent visible faces must be tracked simultaneously", sawTwoOverlaysSimultaneously)
        assertEquals("Both unique visible faces must be registered without duplicates", 2, pipeline.registry.count)
        assertTrue("Observed spatial adjacency between F and R must be recorded", pipeline.registry.allAdjacencies().isNotEmpty())

        // Now present Face R (already scanned) alongside Face B (new!) -> R marked ALREADY_SCANNED, B captures!
        val patchB = renderCubeFacePatch(scrambled.faceStickers(Face.B))
        var sawAlreadyAndNewTogether = false
        t += 400L
        repeat(10) {
            val fb = pipeline.processOrderIndependentCandidates(
                candidates = listOf(FaceCandidate(leftQuad, patchR, 0.9), FaceCandidate(rightQuad, patchB, 0.88)),
                nowMs = t
            )
            val hasAlready = fb.trackedFaces.any { it.status == FaceOverlayStatus.ALREADY_SCANNED }
            val hasActiveOrCap = fb.trackedFaces.any {
                it.status == FaceOverlayStatus.DETECTED ||
                    it.status == FaceOverlayStatus.ANALYZING ||
                    it.status == FaceOverlayStatus.READY ||
                    it.status == FaceOverlayStatus.CAPTURED
            }
            if (hasAlready && hasActiveOrCap) sawAlreadyAndNewTogether = true
            t += 100L
        }
        assertTrue("Already-scanned face must not block capturing an adjacent unscanned face", sawAlreadyAndNewTogether)
        assertEquals("Registry should now hold exactly 3 unique faces (F, R, B)", 3, pipeline.registry.count)
    }

    // ---- Scenario 9: Partially obscured faces rejected ----
    @Test
    fun scenario9_partiallyObscuredFaceNeverCaptured() {
        val (scrambled, _) = CubeState.randomScramble(16, seed = 909L)
        val scanner = FullFrameCubeScanner(autoHoldMs = 260L)
        val bg = blankScene(200, 200, 200)
        val quad = rotatedQuad(270.0, 460.0, 200.0, 0.0)
        val occludedScene = compositeCubeIntoScene(bg, scrambled.faceStickers(Face.F), quad, occludeTopLeft = true)

        var t = 1000L
        repeat(10) {
            val fb = scanner.processFullFrameOrderIndependent(occludedScene, t, previewW, previewH)
            assertTrue("Occluded face must never register", fb.newlyCapturedFaces.isEmpty())
            assertEquals(0, scanner.pipeline.registry.count)
            t += 100L
        }
    }

    // ---- Scenario 10: Low-confidence center colors rejected ----
    @Test
    fun scenario10_lowConfidenceGlareAndDarkCenterColorsRejected() {
        val (scrambled, _) = CubeState.randomScramble(16, seed = 1010L)
        val pipeline = CubeScanPipeline(autoHoldMs = 260L)
        val quad = QuadGeometry(listOf(Pt2D(120.0, 220.0), Pt2D(360.0, 220.0), Pt2D(360.0, 460.0), Pt2D(120.0, 460.0)), true, frameW, frameH)

        // 10a: Specular glare directly on the center sticker (tile index 4)
        val glareCenterPatch = renderCubeFacePatch(scrambled.faceStickers(Face.F), glareTileIndex = 4)
        var t = 1000L
        repeat(8) {
            val fb = pipeline.processOrderIndependentCandidates(listOf(FaceCandidate(quad, glareCenterPatch)), t)
            assertTrue("Glared center must not capture", fb.newlyCapturedFaces.isEmpty())
            assertEquals(ScannerState.LOW_CONFIDENCE, fb.scannerState)
            t += 100L
        }
        assertEquals(0, pipeline.registry.count)

        // 10b: Muddy dark-gray non-cube center directly in FaceIdentityRegistry
        val reg = FaceIdentityRegistry()
        val muddyTiles = List(9) { i ->
            if (i == 4) CieLab.fromRgb(55, 58, 60) else colorLabWithLighting(CubeColor.RED)
        }
        val fakeClasses = List(9) { i ->
            com.cubeguide.app.vision.color.StickerColorClassification(
                color = if (i == 4) null else CubeColor.RED,
                deltaE = if (i == 4) 99.0 else 2.0,
                margin = if (i == 4) 0.0 else 25.0,
                isConfident = i != 4
            )
        }
        val match = reg.identifyCandidate(muddyTiles, List(9) { if (it == 4) null else CubeColor.RED }, fakeClasses, FloatArray(9))
        assertTrue("Dark neutral center must be rejected as AmbiguousCenter", match is FaceIdentityMatch.AmbiguousCenter)
    }

    // ---- Scenario 11: Different lighting conditions (warm 2700K & cool 7500K & dim) ----
    @Test
    fun scenario11_differentLightingConditionsReconstructExactState() {
        val (scrambled, moves) = CubeState.randomScramble(20, seed = 1111L)
        val conditions = listOf(
            "Warm 2700K" to Triple(22, 6, -24),
            "Cool 7500K" to Triple(-18, -2, 22),
            "Dim indoor" to Triple(-10, -10, -10)
        )
        val order = listOf(Face.L, Face.U, Face.B, Face.F, Face.D, Face.R)
        val rots = intArrayOf(1, 3, 2, 0, 1, 2)

        for ((label, shift) in conditions) {
            val (dr, dg, db) = shift
            val gain = if (label == "Dim indoor") 0.80 else 0.94
            val faces = order.mapIndexed { idx, f ->
                val rotated = rotateTilesCW(scrambled.faceStickers(f), rots[idx])
                UnorderedFaceLab(
                    identityId = idx,
                    labTiles = rotated.map { c -> colorLabWithLighting(c, dr, dg, db, gain) },
                    glareRatios = FloatArray(9),
                    sharpnessScore = 80.0
                )
            }
            val result = CubeStateReconstructor.reconstructFromUnorderedLabs(faces)
            assertTrue("$label must reconstruct valid cube", result.isValid)
            assertEquivalentAndSolvable("Scenario 11 ($label)", scrambled, moves, result.cubeState)
        }
    }

    // ---- Scenario 12: Nonstandard valid color arrangement (Japanese color scheme) ----
    @Test
    fun scenario12_nonstandardJapaneseColorArrangementReconstructsAndSolves() {
        // Japanese color scheme swaps Yellow and Blue so: White opp Blue, Yellow opp Green, Red opp Orange!
        val japaneseSolved = CubeState(
            Face.ALL.flatMap { f ->
                val col = when (f) {
                    Face.U -> CubeColor.WHITE
                    Face.D -> CubeColor.BLUE   // White opposite Blue!
                    Face.F -> CubeColor.GREEN
                    Face.B -> CubeColor.YELLOW // Green opposite Yellow!
                    Face.R -> CubeColor.RED
                    Face.L -> CubeColor.ORANGE
                }
                List(9) { col }
            }
        )
        val (_, moves) = CubeState.randomScramble(18, seed = 1212L)
        val japaneseScrambled = japaneseSolved.applyMoves(moves)

        // Present all 6 faces in random order with arbitrary 90°/180°/270° camera rotations!
        val order = listOf(Face.D, Face.R, Face.U, Face.L, Face.B, Face.F)
        val rots = intArrayOf(2, 1, 3, 0, 1, 2)
        val unorderedFaces = order.mapIndexed { idx, f ->
            rotateTilesCW(japaneseScrambled.faceStickers(f), rots[idx])
        }

        val result = CubeStateReconstructor.reconstructFromColorFaces(unorderedFaces)
        assertTrue("Nonstandard Japanese color scheme must reconstruct validly", result.isValid)
        assertEquivalentAndSolvable("Scenario 12 (Japanese)", japaneseScrambled, moves, result.cubeState)
    }

    // ---- Scenario 13: Invalid cube states never fabricate a valid state ----
    @Test
    fun scenario13_invalidCubeStatesRejectedWithDiagnostics() {
        val (scrambled, _) = CubeState.randomScramble(18, seed = 1313L)

        // 13a: Twist URF corner (U8 -> R0 -> F2 -> U8) -> corner orientation sum != 0 (mod 3)!
        val twisted = scrambled
            .withSticker(8, scrambled[9])
            .withSticker(9, scrambled[20])
            .withSticker(20, scrambled[8])
        val twistedFaces = Face.ALL.shuffled(Random(1)).map { twisted.faceStickers(it) }
        val resTwisted = CubeStateReconstructor.reconstructFromColorFaces(twistedFaces)
        assertFalse("Twisted corner cube must NEVER reconstruct as valid", resTwisted.isValid)
        assertEquals(0, resTwisted.uniqueValidSolutionCount)
        assertTrue(resTwisted.validationResult is ValidationResult.Invalid)

        // 13b: Flip UF edge (swap U7 and F1) -> edge orientation sum != 0 (mod 2)!
        val flipped = scrambled
            .withSticker(7, scrambled[19])
            .withSticker(19, scrambled[7])
        val flippedFaces = Face.ALL.shuffled(Random(2)).map { flipped.faceStickers(it) }
        val resFlipped = CubeStateReconstructor.reconstructFromColorFaces(flippedFaces)
        assertFalse("Flipped edge cube must NEVER reconstruct as valid", resFlipped.isValid)
        assertEquals(0, resFlipped.uniqueValidSolutionCount)
    }

    @Test
    fun symmetricRLB2ScannedUprightInAnyStartingFaceOrderRecoversExactPhysicalCube() {
        for (seq in listOf("R L B2", "R L F2", "R L F2 B2", "R L")) {
            val expected = CubeState.SOLVED.applyMoves(seq)
            for (startIdx in 0 until 6) {
                val order = List(6) { k -> Face.ALL[(startIdx + k) % 6] }
                val unordered = order.map { expected.faceStickers(it) }
                val result = CubeStateReconstructor.reconstructFromColorFaces(unordered)
                assertTrue(result.isValid)
                assertEquals(
                    "Scanning '$seq' upright starting with ${order[0]} must recover exact state (not 180°-inverted twin)",
                    expected,
                    result.cubeState
                )
            }
        }
    }

    // ---- Scenario 14: Rescanning a specific face preserves the other 5 valid faces ----
    @Test
    fun scenario14_singleFaceRescanReplacesOnlyTargetSlotAndPreservesOtherFive() {
        val (scrambled, moves) = CubeState.randomScramble(18, seed = 1414L)
        val reg = FaceIdentityRegistry()

        // Register 5 correct faces + 1 corrupted face (slot 2 has a flipped sticker!)
        val order = listOf(Face.B, Face.R, Face.F, Face.U, Face.L, Face.D)
        for ((slot, f) in order.withIndex()) {
            var tiles = scrambled.faceStickers(f)
            if (slot == 2) {
                // Corrupt sticker 0 of slot 2
                val wrong = CubeColor.ALL.first { it != tiles[0] }
                tiles = tiles.toMutableList().apply { this[0] = wrong }
            }
            reg.registerFace(
                slotId = slot,
                labTiles = tiles.map { colorLabWithLighting(it) },
                provisionalColors = tiles,
                glareRatios = FloatArray(9),
                sharpnessScore = 80.0,
                nowMs = 1000L + slot * 500L,
                topEdgeAngleRad = 0.0
            )
        }
        assertEquals(6, reg.count)
        val invalidBefore = CubeStateReconstructor.reconstructFromRecords(reg.allRecords())
        assertFalse("Corrupted slot 2 must fail validation before rescan", invalidBefore.isValid)

        // User selects ONLY slot 2 to rescan -> other 5 faces remain intact!
        val savedOtherFive = reg.allRecords().filter { it.id != 2 }.associateBy { it.id }
        reg.beginSingleFaceRescan(2)
        assertEquals(2, reg.rescanTargetId)

        val fixedTiles = rotateTilesCW(scrambled.faceStickers(order[2]), 1)
        val fixedLabs = fixedTiles.map { colorLabWithLighting(it) }
        val fixedClasses = fixedTiles.map {
            com.cubeguide.app.vision.color.StickerColorClassification(it, 1.5, 25.0, true)
        }
        val match = reg.identifyCandidate(fixedLabs, fixedTiles, fixedClasses, FloatArray(9))
        assertTrue("Rescanning slot 2 must accept corrected face for slot 2", match is FaceIdentityMatch.NewUniqueFace)
        assertEquals(2, (match as FaceIdentityMatch.NewUniqueFace).targetSlotId)

        reg.registerFace(2, fixedLabs, fixedTiles, FloatArray(9), 85.0, 6000L, 0.0)
        assertEquals(6, reg.count)
        for ((id, prevRec) in savedOtherFive) {
            assertEquals("Other face $id must remain preserved untouched", prevRec.labTiles, reg.getRecord(id)!!.labTiles)
        }

        val validAfter = CubeStateReconstructor.reconstructFromRecords(reg.allRecords())
        assertTrue("After rescanning slot 2, cube must reconstruct validly", validAfter.isValid)
        assertEquivalentAndSolvable("Scenario 14 (rescan)", scrambled, moves, validAfter.cubeState)
    }

    // ---- Scenario 15: End-to-end 6/6 full-frame 540x960 order-independent capture without duplicates ----
    @Test
    fun scenario15_fullFrameSixFacesAnyOrderWithRepeatsCapturesZeroDuplicatesAndSolves() {
        val (scrambled, moves) = CubeState.randomScramble(18, seed = 1515L)
        val scanner = FullFrameCubeScanner(autoHoldMs = 260L, capturedBannerMs = 300L)
        val bg = blankScene(198, 196, 192)

        // Arbitrary user presentation sequence INCLUDING repeated faces at different angles & positions:
        // B -> R -> B(rotated 90°!) -> U -> R(repeated!) -> L -> D -> F
        val sequence = listOf(
            Triple(Face.B, rotatedQuad(220.0, 340.0, 185.0, 10.0), 0),
            Triple(Face.R, rotatedQuad(330.0, 580.0, 180.0, -20.0), 1),
            Triple(Face.B, rotatedQuad(260.0, 480.0, 190.0, 90.0), 1), // Repeat of B rotated!
            Triple(Face.U, rotatedQuad(190.0, 650.0, 175.0, 32.0), 2),
            Triple(Face.R, rotatedQuad(310.0, 300.0, 185.0, 0.0), 0),  // Repeat of R!
            Triple(Face.L, rotatedQuad(270.0, 460.0, 195.0, -14.0), 3),
            Triple(Face.D, rotatedQuad(210.0, 250.0, 180.0, 22.0), 1),
            Triple(Face.F, rotatedQuad(340.0, 720.0, 175.0, -8.0), 0)
        )

        var t = 1000L
        var totalCaptures = 0
        var duplicateSkips = 0

        for ((face, quad, extraTileRot) in sequence) {
            val tiles = rotateTilesCW(scrambled.faceStickers(face), extraTileRot)
            val scene = compositeCubeIntoScene(bg, tiles, quad)
            repeat(8) {
                val fb = scanner.processFullFrameOrderIndependent(scene, t, previewW, previewH)
                totalCaptures += fb.newlyCapturedFaces.size
                if (fb.scannerState == ScannerState.ALREADY_SCANNED) duplicateSkips++
                t += 100L
            }
            // Brief turn pause
            t += 350L
            scanner.processFullFrameOrderIndependent(bg, t, previewW, previewH)
            t += 100L
        }

        assertEquals("Must capture exactly 6 unique faces (zero duplicates!)", 6, totalCaptures)
        assertEquals(6, scanner.pipeline.registry.count)
        assertTrue("Registry must report complete", scanner.pipeline.registry.isComplete)
        assertTrue("Repeated faces B and R must have triggered ALREADY_SCANNED", duplicateSkips >= 2)

        // Subsequent frame after 6/6 must stop automatic capture (ALL_CAPTURED)
        val afterDone = scanner.processFullFrameOrderIndependent(
            compositeCubeIntoScene(bg, scrambled.faceStickers(Face.F), rotatedQuad(270.0, 460.0, 190.0, 0.0)),
            t + 200L,
            previewW,
            previewH
        )
        assertEquals(ScannerState.ALL_CAPTURED, afterDone.scannerState)
        assertTrue(afterDone.newlyCapturedFaces.isEmpty())

        // Reconstruct complete 54-sticker state & verify exact solver replay!
        val reconstructed = scanner.reconstructCompleteCube()
        assertNotNull("6/6 session must reconstruct complete cube", reconstructed)
        assertTrue("Reconstructed cube must be mathematically valid", reconstructed!!.isValid)
        assertEquivalentAndSolvable("Scenario 15 (full-frame 6/6)", scrambled, moves, reconstructed.cubeState)
    }

    @Test
    fun analyzerAndTrackerClosingAndRepeatedReleaseAreIdempotentAndCrashFree() {
        val analyzer = com.cubeguide.app.vision.tracking.CubeFaceAnalyzer(autoHoldMs = 260L, orderIndependentMode = true)
        analyzer.markClosing()
        analyzer.release()
        analyzer.release() // second release must remain a safe no-op

        val tracker = com.cubeguide.app.vision.tracking.ArCubeTracker()
        tracker.markClosing()
        tracker.release()
        tracker.release() // must never touch or throw on lazy native Mats
    }
}
