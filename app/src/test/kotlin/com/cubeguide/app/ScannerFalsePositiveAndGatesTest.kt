package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.tracking.CubeScanPipeline
import com.cubeguide.app.vision.tracking.GridStructureMetrics
import com.cubeguide.app.vision.tracking.ManualCaptureDecision
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.QuadGeometry
import com.cubeguide.app.vision.tracking.RecognitionConfidenceReport
import com.cubeguide.app.vision.tracking.ScannerState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

/**
 * End-to-end pixel-level regression test suite for Bug 2 (false-positive scanning).
 * Executes the REAL 5-gate CubeScanPipeline on synthetic 300x300 RGB pixel patches across
 * all 12 core gate scenarios (zero mocked detectors, zero fixed-reticle assumptions).
 */
class ScannerFalsePositiveAndGatesTest {

    private val frameW = 540
    private val frameH = 960

    private fun alignedQuad(): QuadGeometry = QuadGeometry(
        corners = listOf(
            Pt2D(130.0, 270.0),
            Pt2D(410.0, 270.0),
            Pt2D(410.0, 550.0),
            Pt2D(130.0, 550.0)
        ),
        isConvex = true,
        frameWidth = frameW,
        frameHeight = frameH
    )

    private fun colorRgb(c: CubeColor): Triple<Int, Int, Int> = when (c) {
        CubeColor.WHITE -> Triple(240, 240, 238)
        CubeColor.YELLOW -> Triple(240, 208, 25)
        CubeColor.RED -> Triple(205, 32, 36)
        CubeColor.ORANGE -> Triple(242, 118, 22)
        CubeColor.GREEN -> Triple(24, 154, 68)
        CubeColor.BLUE -> Triple(28, 86, 212)
    }

    private fun uniformPatch(r: Int, g: Int, b: Int): PatchRgb {
        val w = 300; val h = 300
        val bytes = ByteArray(w * h * 3)
        for (i in 0 until w * h) {
            bytes[i * 3] = r.toByte()
            bytes[i * 3 + 1] = g.toByte()
            bytes[i * 3 + 2] = b.toByte()
        }
        return PatchRgb(w, h, bytes)
    }

    /**
     * Renders a realistic 3x3 Rubik's Cube face (stickered with black borders OR stickerless with subtle bevel grooves).
     */
    private fun renderCubeFacePatch(
        tiles: List<CubeColor>,
        stickered: Boolean = true,
        glareTileIndex: Int = -1
    ): PatchRgb {
        val w = 300; val h = 300
        val bytes = ByteArray(w * h * 3)
        val rng = Random(42)
        val borderWidth = if (stickered) 7 else 2

        for (y in 0 until h) {
            val row = (y / 100).coerceIn(0, 2)
            val ly = y % 100
            for (x in 0 until w) {
                val col = (x / 100).coerceIn(0, 2)
                val lx = x % 100
                val tileIdx = row * 3 + col
                val nearEdge = lx < borderWidth || lx >= 100 - borderWidth || ly < borderWidth || ly >= 100 - borderWidth

                var (r, g, b) = colorRgb(tiles[tileIdx])
                if (nearEdge) {
                    if (stickered) {
                        r = 14; g = 16; b = 20 // black plastic border
                    } else {
                        // Subtle physical groove shadow on stickerless speedcubes
                        r = (r * 0.72).toInt()
                        g = (g * 0.72).toInt()
                        b = (b * 0.72).toInt()
                    }
                } else {
                    // Subtle realistic sensor grain (±2)
                    val n = rng.nextInt(-2, 3)
                    r = (r + n).coerceIn(0, 255)
                    g = (g + n).coerceIn(0, 255)
                    b = (b + n).coerceIn(0, 255)
                }

                // Optional specular lamp glare washout covering >50% of one tile's core
                if (tileIdx == glareTileIndex && lx in 22..78 && ly in 22..78) {
                    r = 254; g = 254; b = 254
                }

                val off = (y * w + x) * 3
                bytes[off] = r.toByte()
                bytes[off + 1] = g.toByte()
                bytes[off + 2] = b.toByte()
            }
        }
        return PatchRgb(w, h, bytes)
    }

    private fun boxBlur(src: PatchRgb, radius: Int): PatchRgb {
        val w = src.width; val h = src.height
        val out = ByteArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                var sr = 0; var sg = 0; var sb = 0; var cnt = 0
                for (dy in -radius..radius step 2) {
                    val yy = (y + dy).coerceIn(0, h - 1)
                    for (dx in -radius..radius step 2) {
                        val xx = (x + dx).coerceIn(0, w - 1)
                        sr += src.r(xx, yy); sg += src.g(xx, yy); sb += src.b(xx, yy); cnt++
                    }
                }
                val off = (y * w + x) * 3
                out[off] = (sr / cnt).toByte()
                out[off + 1] = (sg / cnt).toByte()
                out[off + 2] = (sb / cnt).toByte()
            }
        }
        return PatchRgb(w, h, out)
    }

    private fun assertZeroAutoCaptureOverWindow(
        pipeline: CubeScanPipeline,
        quad: QuadGeometry?,
        patch: PatchRgb?,
        label: String
    ) {
        var lastFb = pipeline.processFrame(quad, patch, 1000L)
        for (step in 1..20) {
            lastFb = pipeline.processFrame(quad, patch, 1000L + step * 100L)
            assertNull("$label must NEVER auto-capture (triggered at step $step)", lastFb.readyObservation)
            assertTrue("$label must not enter CAPTURED", lastFb.scannerState != ScannerState.CAPTURED)
        }
        // Manual capture MUST also reject invalid scenes!
        val manual = pipeline.validateManualCapture(lastFb, 3500L)
        assertTrue("$label must reject manual capture", manual is ManualCaptureDecision.Rejected)
    }

    @Test
    fun scenario1_blankUniformBackgroundsNeverCapture() {
        val walls = listOf(
            Triple(220, 215, 205), // beige wall
            Triple(140, 142, 145), // neutral gray wall
            Triple(245, 245, 245)  // white wall
        )
        for ((r, g, b) in walls) {
            val pipeline = CubeScanPipeline()
            // Even if a wall frame somehow produced a square quad, Gate 2 & 3 reject it!
            assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), uniformPatch(r, g, b), "Blank wall ($r,$g,$b)")
            assertZeroAutoCaptureOverWindow(pipeline, null, null, "Blank wall no-quad")
        }
    }

    @Test
    fun scenario2_darkBackgroundNeverCaptures() {
        val pipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), uniformPatch(14, 16, 22), "Dark background")
    }

    @Test
    fun scenario3_brightOverexposedBackgroundNeverCaptures() {
        val pipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), uniformPatch(253, 253, 252), "Bright overexposed")
    }

    @Test
    fun scenario4_clutteredDeskAndTextMonitorNeverCapture() {
        // Reproduces the exact user-video failure: dark monitor screen with crisp white text lines & blue UI bar!
        val w = 300; val h = 300
        val bytes = ByteArray(w * h * 3)
        val rng = Random(123)
        for (y in 0 until h) {
            val isTextRow = (y % 18) in 4..9
            val isBlueHeader = y in 230..275
            for (x in 0 until w) {
                val (r, g, b) = when {
                    isBlueHeader -> Triple(40, 95, 190)
                    isTextRow && (x % 9 in 1..6) && rng.nextFloat() > 0.35f -> Triple(235, 238, 242)
                    else -> Triple(18, 22, 28)
                }
                val off = (y * w + x) * 3
                bytes[off] = r.toByte(); bytes[off + 1] = g.toByte(); bytes[off + 2] = b.toByte()
            }
        }
        val monitorPatch = PatchRgb(w, h, bytes)
        val pipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), monitorPatch, "ChatGPT text monitor")

        // Cluttered multicolored desk texture (random patches, no 3x3 grid)
        val deskBytes = ByteArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val off = (y * w + x) * 3
                deskBytes[off] = rng.nextInt(40, 220).toByte()
                deskBytes[off + 1] = rng.nextInt(40, 220).toByte()
                deskBytes[off + 2] = rng.nextInt(40, 220).toByte()
            }
        }
        val deskPipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(deskPipeline, alignedQuad(), PatchRgb(w, h, deskBytes), "Cluttered desk")
    }

    @Test
    fun scenario5_solidColoredObjectsAndNonGridStripesNeverCapture() {
        val pipeline1 = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline1, alignedQuad(), uniformPatch(205, 32, 36), "Solid red book")

        // Diagonal red/blue striped box (vivid cube colors, but NO 3x3 sticker grid!)
        val w = 300; val h = 300
        val stripeBytes = ByteArray(w * h * 3)
        for (y in 0 until h) {
            for (x in 0 until w) {
                val redStripe = ((x + y) / 45) % 2 == 0
                val off = (y * w + x) * 3
                stripeBytes[off] = (if (redStripe) 205 else 28).toByte()
                stripeBytes[off + 1] = (if (redStripe) 32 else 86).toByte()
                stripeBytes[off + 2] = (if (redStripe) 36 else 212).toByte()
            }
        }
        val pipeline2 = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline2, alignedQuad(), PatchRgb(w, h, stripeBytes), "Diagonal colored stripes")
    }

    @Test
    fun scenario6_partialCubeVisibilityRejectedByCornerVisibilityGate() {
        val validPatch = renderCubeFacePatch(
            listOf(
                CubeColor.RED, CubeColor.GREEN, CubeColor.WHITE,
                CubeColor.BLUE, CubeColor.YELLOW, CubeColor.ORANGE,
                CubeColor.GREEN, CubeColor.RED, CubeColor.BLUE
            )
        )
        // Top-left corner clipped right against frame edge (x = 1.0 < margin)
        val clippedQuad = QuadGeometry(
            corners = listOf(
                Pt2D(1.0, 270.0),
                Pt2D(280.0, 270.0),
                Pt2D(280.0, 550.0),
                Pt2D(1.0, 550.0)
            ),
            isConvex = true,
            frameWidth = frameW,
            frameHeight = frameH
        )
        val pipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline, clippedQuad, validPatch, "Partial clipped cube")
    }

    @Test
    fun scenario7_extremeGrazingTiltEntersAligningAndNeverCaptures() {
        val validPatch = renderCubeFacePatch(
            listOf(
                CubeColor.RED, CubeColor.WHITE, CubeColor.BLUE,
                CubeColor.ORANGE, CubeColor.GREEN, CubeColor.YELLOW,
                CubeColor.WHITE, CubeColor.RED, CubeColor.GREEN
            )
        )
        // Extreme grazing sliver (aspect ~3.4, far beyond readable 3D perspective tilt)
        val extremeSliverQuad = QuadGeometry(
            corners = listOf(
                Pt2D(160.0, 300.0),
                Pt2D(240.0, 315.0),
                Pt2D(240.0, 575.0),
                Pt2D(160.0, 590.0)
            ),
            isConvex = true,
            frameWidth = frameW,
            frameHeight = frameH
        )
        val pipeline = CubeScanPipeline()
        val fb = pipeline.processFrame(extremeSliverQuad, validPatch, 1000L)
        assertEquals(ScannerState.ALIGNING, fb.scannerState)
        assertNull(fb.readyObservation)
        assertFalse(fb.canManualCapture)
    }

    @Test
    fun scenario8_blurredCubeRejectedByQualityGate() {
        val sharp = renderCubeFacePatch(
            listOf(
                CubeColor.WHITE, CubeColor.RED, CubeColor.BLUE,
                CubeColor.GREEN, CubeColor.YELLOW, CubeColor.ORANGE,
                CubeColor.BLUE, CubeColor.GREEN, CubeColor.RED
            ),
            stickered = false
        )
        val heavilyBlurred = boxBlur(boxBlur(sharp, radius = 10), radius = 10)
        val pipeline = CubeScanPipeline()
        assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), heavilyBlurred, "Heavily blurred cube")
    }

    @Test
    fun scenario9_glareCoveredStickersRejectedWithGlareHint() {
        val glarePatch = renderCubeFacePatch(
            listOf(
                CubeColor.RED, CubeColor.GREEN, CubeColor.BLUE,
                CubeColor.ORANGE, CubeColor.WHITE, CubeColor.YELLOW,
                CubeColor.BLUE, CubeColor.RED, CubeColor.GREEN
            ),
            stickered = true,
            glareTileIndex = 0
        )
        val pipeline = CubeScanPipeline()
        val fb = pipeline.processFrame(alignedQuad(), glarePatch, 1000L)
        assertEquals(ScannerState.LOW_CONFIDENCE, fb.scannerState)
        assertTrue("Hint should mention glare: ${fb.hintMessage}", fb.hintMessage.contains("glare", ignoreCase = true))
        assertZeroAutoCaptureOverWindow(pipeline, alignedQuad(), glarePatch, "Glare-covered cube")
    }

    @Test
    fun scenario9b_brightEvenlyLitWhiteStickerDoesNotTriggerFalseGlareRejection() {
        val brightWhitePatch = renderCubeFacePatch(
            listOf(
                CubeColor.WHITE, CubeColor.RED, CubeColor.GREEN,
                CubeColor.BLUE, CubeColor.WHITE, CubeColor.ORANGE,
                CubeColor.YELLOW, CubeColor.WHITE, CubeColor.BLUE
            ),
            stickered = true
        )
        // Bright indoor daylight white sticker RGB(251, 251, 250) must NOT trigger false glare rejection
        val cell = brightWhitePatch.width / 3
        for (idx in listOf(0, 4, 7)) {
            val r0 = (idx / 3) * cell + 14
            val c0 = (idx % 3) * cell + 14
            for (y in r0 until (r0 + cell - 28)) {
                for (x in c0 until (c0 + cell - 28)) {
                    val o = (y * brightWhitePatch.width + x) * 3
                    brightWhitePatch.rgb[o] = 251.toByte()
                    brightWhitePatch.rgb[o + 1] = 251.toByte()
                    brightWhitePatch.rgb[o + 2] = 250.toByte()
                }
            }
        }
        val pipeline = CubeScanPipeline()
        val eval = pipeline.evaluateCandidateStatic(alignedQuad(), brightWhitePatch)
        assertTrue("Bright clean white sticker must pass Gate 4 without false glare: ${eval.qualityFailureReason}", eval.gate4Ok)
    }

    @Test
    fun scenario9c_vividSpeedcubeFaceWithProvisionalShiftMeetsAutoCaptureConfidence() {
        // Real speedcube / warm-lit neon orange or green face can sit at ΔE00 ~ 19-21 from static
        // DEFAULT_PROVISIONAL sRGB centroids before 6-face global calibration while still being
        // 100% known (0 unknown), high-margin, crisp 12/12 grid, and steady (hold=1.0).
        val quad = alignedQuad()
        val grid = GridStructureMetrics(
            validBoundaries = 12,
            totalBoundaries = 12,
            meanCoreLabStd = 1.2,
            maxCoreLabStd = 2.5,
            uniformCellsCount = 9,
            distinctCubeColorClusters = 1,
            passed = true,
            reason = "Valid 3x3 grid"
        )
        val classes = List(9) {
            com.cubeguide.app.vision.color.StickerColorClassification(
                color = CubeColor.ORANGE,
                deltaE = 20.5,
                margin = 7.5,
                isConfident = true
            )
        }
        val report = RecognitionConfidenceReport.compute(
            quad = quad,
            grid = grid,
            classifications = classes,
            centerGlareRatio = 0f,
            centerSeparationDeltaE = 45.0,
            topEdgeAngleJitterRad = 0.0,
            interFrameMaxDeltaE = 0.5,
            holdProgress = 1.0f
        )
        assertTrue(
            "Valid vivid speedcube face (0 unknown, 12/12 grid) must not stall at hold=1.0: $report",
            report.meetsAutoCapture()
        )
    }

    @Test
    fun scenario10_validStickeredAndStickerlessCubeFacesCaptureCleanly() {
        val tiles = listOf(
            CubeColor.RED, CubeColor.WHITE, CubeColor.BLUE,
            CubeColor.GREEN, CubeColor.GREEN, CubeColor.ORANGE,
            CubeColor.YELLOW, CubeColor.RED, CubeColor.WHITE
        )

        for (stickered in listOf(true, false)) {
            val patch = renderCubeFacePatch(tiles, stickered = stickered)
            val pipeline = CubeScanPipeline(autoHoldMs = 400L)
            pipeline.setTargetFace(Face.F, requireTransitionFromPrevious = false, nowMs = 1000L)

            val f0 = pipeline.processFrame(alignedQuad(), patch, 1000L)
            assertEquals("Expected CUBE_DETECTED on first frame (stickered=$stickered)", ScannerState.CUBE_DETECTED, f0.scannerState)
            assertTrue(f0.canManualCapture)
            assertNull(f0.readyObservation)

            val fMid = pipeline.processFrame(alignedQuad(), patch, 1250L)
            assertTrue(fMid.scannerState == ScannerState.ANALYZING_COLORS || fMid.scannerState == ScannerState.READY_TO_CAPTURE)
            assertNull(fMid.readyObservation)

            val fReady = pipeline.processFrame(alignedQuad(), patch, 1500L)
            assertEquals(ScannerState.READY_TO_CAPTURE, fReady.scannerState)
            assertNull(fReady.readyObservation)

            val fDone = pipeline.processFrame(alignedQuad(), patch, 1700L)
            assertEquals("Expected CAPTURED after steady hold (stickered=$stickered)", ScannerState.CAPTURED, fDone.scannerState)
            assertNotNull("Expected valid FaceLabObservation (stickered=$stickered)", fDone.readyObservation)
            assertEquals(Face.F, fDone.readyObservation!!.face)
        }
    }

    @Test
    fun scenario11And12_repeatedSameFaceBlockedUntilGenuineFaceTransitionOccurs() {
        val face1Tiles = listOf(
            CubeColor.RED, CubeColor.WHITE, CubeColor.BLUE,
            CubeColor.GREEN, CubeColor.GREEN, CubeColor.ORANGE,
            CubeColor.YELLOW, CubeColor.RED, CubeColor.WHITE
        )
        val face2Tiles = listOf(
            CubeColor.BLUE, CubeColor.YELLOW, CubeColor.GREEN,
            CubeColor.WHITE, CubeColor.RED, CubeColor.BLUE,
            CubeColor.ORANGE, CubeColor.YELLOW, CubeColor.GREEN
        )
        val patch1 = renderCubeFacePatch(face1Tiles, stickered = true)
        val patch2 = renderCubeFacePatch(face2Tiles, stickered = true)

        val pipeline = CubeScanPipeline(autoHoldMs = 350L, capturedBannerMs = 500L)
        pipeline.setTargetFace(Face.F, requireTransitionFromPrevious = false, nowMs = 1000L)

        // Capture Face 1 (stableSince starts at 1150ms -> >=350ms elapsed by 1550ms)
        pipeline.processFrame(alignedQuad(), patch1, 1000L)
        pipeline.processFrame(alignedQuad(), patch1, 1150L)
        val cap1 = pipeline.processFrame(alignedQuad(), patch1, 1550L)
        assertNotNull("Face 1 should capture", cap1.readyObservation)

        // Advance target to Face R requiring transition
        pipeline.setTargetFace(Face.R, requireTransitionFromPrevious = true, nowMs = 1550L)

        // During celebratory CAPTURED window (<500 ms), state stays CAPTURED with no capture
        val duringBanner = pipeline.processFrame(alignedQuad(), patch1, 1800L)
        assertEquals(ScannerState.CAPTURED, duringBanner.scannerState)
        assertNull(duringBanner.readyObservation)

        // Scenario 11: Holding the EXACT same stationary Face 1 for 2+ seconds MUST NOT trigger a second capture!
        for (t in 2200L..4200L step 200L) {
            val repeated = pipeline.processFrame(alignedQuad(), patch1, t)
            assertEquals("Same stationary face must remain in WAITING_FOR_NEXT_FACE", ScannerState.WAITING_FOR_NEXT_FACE, repeated.scannerState)
            assertNull("Must NEVER double-capture the same stationary face", repeated.readyObservation)
        }

        // Scenario 12: User rotates cube (brief absence/motion) and presents distinct Face 2 -> unlocks & captures!
        pipeline.processFrame(null, null, 4400L)
        pipeline.processFrame(null, null, 4500L)

        val f2Start = pipeline.processFrame(alignedQuad(), patch2, 4700L)
        assertEquals(ScannerState.CUBE_DETECTED, f2Start.scannerState)
        assertNull(f2Start.readyObservation)

        pipeline.processFrame(alignedQuad(), patch2, 4850L)
        val cap2 = pipeline.processFrame(alignedQuad(), patch2, 5250L)
        assertEquals(ScannerState.CAPTURED, cap2.scannerState)
        assertNotNull("Distinct Face 2 must capture cleanly after transition", cap2.readyObservation)
        assertEquals(Face.R, cap2.readyObservation!!.face)
    }
}
