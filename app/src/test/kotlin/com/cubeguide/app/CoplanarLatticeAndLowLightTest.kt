package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.tracking.CoplanarFaceLatticeExtractor
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.StickerQuadObservation
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.cos
import kotlin.math.sin

class CoplanarLatticeAndLowLightTest {

    private fun makeSticker(cx: Double, cy: Double, w: Double, h: Double, ux: Double, uy: Double, vx: Double, vy: Double): StickerQuadObservation {
        val hw = w * 0.5; val hh = h * 0.5
        val pts = listOf(
            Pt2D(cx - ux * hw - vx * hh, cy - uy * hw - vy * hh),
            Pt2D(cx + ux * hw - vx * hh, cy + uy * hw - vy * hh),
            Pt2D(cx + ux * hw + vx * hh, cy + uy * hw + vy * hh),
            Pt2D(cx - ux * hw + vx * hh, cy - uy * hw + vy * hh)
        )
        return CoplanarFaceLatticeExtractor.fromQuad(pts, isCubeLikeColor = true)!!
    }

    @Test
    fun extractsTwoSeparateCoplanarFacesWithoutCrossFaceMerging() {
        val stickers = mutableListOf<StickerQuadObservation>()
        // Face 1 (tilted right-up): axes rotated gently
        val u1x = cos(Math.toRadians(-12.0)); val u1y = sin(Math.toRadians(-12.0))
        val v1x = 0.0; val v1y = 1.0
        for (r in 0..2) {
            for (c in 0..2) {
                stickers.add(makeSticker(100.0 + c * 28.0 * u1x, 200.0 + c * 28.0 * u1y + r * 28.0, 24.0, 24.0, u1x, u1y, v1x, v1y))
            }
        }
        // Face 2 (tilted steeply right-down adjacent to Face 1)
        val u2x = cos(Math.toRadians(36.0)); val u2y = sin(Math.toRadians(36.0))
        val v2x = 0.0; val v2y = 1.0
        for (r in 0..2) {
            for (c in 0..2) {
                stickers.add(makeSticker(205.0 + c * 26.0 * u2x, 195.0 + c * 26.0 * u2y + r * 28.0, 22.0, 24.0, u2x, u2y, v2x, v2y))
            }
        }

        val faces = CoplanarFaceLatticeExtractor.extractFaces(stickers, 360, 640, maxFaces = 4)
        assertEquals("Two tilted adjacent 3x3 faces must stay cleanly separated", 2, faces.size)
    }

    @Test
    fun rejectsLargeRepeatingKeyboardGridOutside3x3Window() {
        val keys = mutableListOf<StickerQuadObservation>()
        for (r in 0..3) {
            for (c in 0..6) {
                keys.add(makeSticker(40.0 + c * 30.0, 220.0 + r * 30.0, 24.0, 24.0, 1.0, 0.0, 0.0, 1.0))
            }
        }
        val faces = CoplanarFaceLatticeExtractor.extractFaces(keys, 360, 640, maxFaces = 4)
        assertTrue("28-key keyboard grid must produce 0 cube face candidates", faces.isEmpty())
    }

    @Test
    fun splitsMergedTwoStickerRunIntoTwoUnitTiles() {
        val merged = listOf(
            Pt2D(100.0, 100.0),
            Pt2D(160.0, 100.0),
            Pt2D(160.0, 130.0),
            Pt2D(100.0, 130.0)
        )
        val split = CoplanarFaceLatticeExtractor.splitMergedRunQuad(merged, isCubeLikeColor = true)
        assertEquals(2, split.size)
    }

    @Test
    fun subdividesHexagonal3FaceSilhouetteIntoValidQuads() {
        // Isometric regular hexagon centered at (180, 320), radius 110 px
        val hex = (0 until 6).map { k ->
            val a = Math.toRadians(k * 60.0 - 90.0)
            Pt2D(180.0 + 110.0 * cos(a), 320.0 + 110.0 * sin(a))
        }
        val quads = CoplanarFaceLatticeExtractor.subdivideMultiFaceHexagon(hex, 360.0 * 640.0)
        assertTrue("Hexagon must emit 3-face triad quads", quads.any { it.source == "hex-split-3f" })
    }

    @Test
    fun lowLightWarmAndCoolFacesClassifyCorrectlyWhileNeutralDimGrayStaysUnknown() {
        // Dim ~0.52x warm indoor lighting (matching measured dark_low_light GT sticker Lab values)
        val dimCubeFace = listOf(
            CieLab(51.3, 1.2, 4.5),    // Dim W
            CieLab(46.5, -2.5, 48.0),  // Dim Y
            CieLab(34.9, 25.0, 39.0),  // Dim O
            CieLab(22.5, 34.0, 20.0),  // Dim R
            CieLab(26.3, -26.7, 17.7), // Dim G
            CieLab(22.0, 9.7, -31.1),  // Dim B
            CieLab(50.0, 1.0, 3.8),    // Dim W
            CieLab(35.8, 24.5, 38.2),  // Dim O
            CieLab(47.2, -3.0, 47.0)   // Dim Y
        )
        val expected = listOf(
            CubeColor.WHITE, CubeColor.YELLOW, CubeColor.ORANGE,
            CubeColor.RED, CubeColor.GREEN, CubeColor.BLUE,
            CubeColor.WHITE, CubeColor.ORANGE, CubeColor.YELLOW
        )
        val res = GlobalColorResolver.classifyFaceWithConfidence(dimCubeFace)
        val matched = res.indices.count { res[it].color == expected[it] }
        assertTrue("Dim supported low-light cube face should classify >= 8/9 (got $matched/9: ${res.map { it.color }})", matched >= 8)

        // Dim neutral gray wall / keyboard surface must stay UNKNOWN
        val dimGrayWall = List(9) { CieLab(34.0, 1.0, -2.0) }
        val wallRes = GlobalColorResolver.classifyFaceWithConfidence(dimGrayWall)
        assertTrue("Dim neutral gray surface must reject every tile as UNKNOWN", wallRes.all { it.isUnknown })
        assertNotNull(wallRes[0].rejectionReason)
    }
}
