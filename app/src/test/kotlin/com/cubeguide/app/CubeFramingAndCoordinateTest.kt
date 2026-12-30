package com.cubeguide.app

import com.cubeguide.app.render.CubeCameraFraming
import com.cubeguide.app.vision.camera.NormalizedRect
import com.cubeguide.app.vision.camera.PreviewToAnalysisMapper
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.sin
import kotlin.math.tan

class CubeFramingAndCoordinateTest {

    /**
     * Pure-Kotlin perspective projection of the 8 corners of [-1.5, +1.5]^3 rotated by (yawDeg, pitchDeg)
     * and viewed from (0, 0, framing.cameraDistance) so we can verify exact NDC screen fill on JVM.
     */
    private fun projectedNdcSpan(
        framing: CubeCameraFraming,
        yawDeg: Double,
        pitchDeg: Double
    ): Pair<Double, Double> {
        val ry = yawDeg * PI / 180.0
        val rx = pitchDeg * PI / 180.0
        val cy = cos(ry); val sy = sin(ry)
        val cx = cos(rx); val sx = sin(rx)
        val f = 1.0 / tan(framing.fovyDeg * 0.5 * PI / 180.0)

        var minX = Double.POSITIVE_INFINITY
        var maxX = Double.NEGATIVE_INFINITY
        var minY = Double.POSITIVE_INFINITY
        var maxY = Double.NEGATIVE_INFINITY

        val signs = doubleArrayOf(-1.5, 1.5)
        for (px in signs) {
            for (py in signs) {
                for (pz in signs) {
                    // Matches Cube3DRenderer: pitch around X after yaw around Y
                    val x1 = px * cy + pz * sy
                    val y1 = py
                    val z1 = -px * sy + pz * cy

                    val x2 = x1
                    val y2 = y1 * cx - z1 * sx
                    val z2 = y1 * sx + z1 * cx

                    val camZ = framing.cameraDistance.toDouble() - z2
                    assertTrue("Corner must stay in front of near plane", camZ > framing.nearPlane)
                    assertTrue("Corner must stay inside far plane", camZ < framing.farPlane)

                    val ndcX = (x2 * (f / framing.aspect)) / camZ
                    val ndcY = (y2 * f) / camZ
                    if (ndcX < minX) minX = ndcX
                    if (ndcX > maxX) maxX = ndcX
                    if (ndcY < minY) minY = ndcY
                    if (ndcY > maxY) maxY = ndcY
                }
            }
        }
        val widthFraction = (maxX - minX) * 0.5
        val heightFraction = (maxY - minY) * 0.5
        return widthFraction to heightFraction
    }

    @Test
    fun portraitStandaloneCubeOccupies50To60PercentWidthWithoutClipping() {
        val portraitViewports = listOf(
            1100 to 1580, // POCO X6 5G Verification viewport
            1220 to 2100, // POCO X6 5G Home stage
            720 to 1400   // Narrow portrait phone
        )
        for ((w, h) in portraitViewports) {
            val framing = CubeCameraFraming.compute(w, h, targetVisualFill = 0.56f)
            val (isoW, isoH) = projectedNdcSpan(framing, yawDeg = -34.0, pitchDeg = 24.0)

            assertTrue(
                "Portrait ${w}x${h}: expected isometric width in [0.50, 0.62], got $isoW",
                isoW in 0.50..0.62
            )
            assertTrue("Portrait ${w}x${h}: height $isoH must fit comfortably", isoH < 0.75)

            // Verify zero clipping across arbitrary 3D orbit orientations
            for (yaw in listOf(0.0, 45.0, 90.0, 135.0, -45.0)) {
                for (pitch in listOf(-60.0, -35.0, 0.0, 35.0, 60.0)) {
                    val (rotW, rotH) = projectedNdcSpan(framing, yaw, pitch)
                    assertTrue("Clipped horizontally ($rotW) at yaw=$yaw pitch=$pitch", rotW <= 0.72)
                    assertTrue("Clipped vertically ($rotH) at yaw=$yaw pitch=$pitch", rotH <= 0.72)
                }
            }
        }
    }

    @Test
    fun landscapeAndSquareMiniCubeFrameWithoutDistortionOrClipping() {
        val landscape = CubeCameraFraming.compute(2400, 1080, targetVisualFill = 0.56f)
        val (lw, lh) = projectedNdcSpan(landscape, yawDeg = -34.0, pitchDeg = 24.0)
        assertTrue("Landscape height fill expected in [0.50, 0.62], got $lh", lh in 0.50..0.62)
        assertTrue("Landscape width must remain unstretched and < 0.40, got $lw", lw < 0.40)

        val miniCube = CubeCameraFraming.compute(240, 240, targetVisualFill = 0.72f)
        val (mw, mh) = projectedNdcSpan(miniCube, yawDeg = -34.0, pitchDeg = 24.0)
        assertTrue("Mini-cube fill expected in [0.64, 0.80], got $mw x $mh", mw in 0.64..0.80 && mh in 0.64..0.80)
    }

    @Test
    fun previewToAnalysisMapperSynchronizesFillCenterCropCoordinates() {
        // POCO X6 5G portrait preview (1220x2712, aspect 0.44985) displaying upright 16:9 analysis (540x960, aspect 0.5625)
        // Visible width fraction = 0.44985 / 0.5625 = 0.7997 -> 10% cropped off each side!
        val guide = NormalizedRect(left = 0.21f, top = 0.30f, right = 0.79f, bottom = 0.56f)
        val mapped = PreviewToAnalysisMapper.mapPreviewRectToAnalysis(
            previewWidth = 1220,
            previewHeight = 2712,
            analysisWidth = 540,
            analysisHeight = 960,
            previewNormRect = guide
        )
        // Center X stays centered at 270 px
        assertEquals(270.0, mapped.centerX, 2.0)
        // Width reflects the 0.80 FILL_CENTER visible width factor: 0.58 * 0.80 * 540 ≈ 250 px
        assertTrue("Mapped width ${mapped.width} should account for FILL_CENTER horizontal crop", mapped.width in 242..258)
        // Vertical axis is uncropped: 0.30 * 960 = 288, height = 0.26 * 960 = 250 -> square!
        assertTrue("Mapped guide should stay approximately square in pixel coords (${mapped.width}x${mapped.height})", abs(mapped.width - mapped.height) <= 8)
    }

    @Test
    fun bidirectionalAnalysisPreviewPointMappingMatchesFillCenterExactInverse() {
        val configs = listOf(
            // POCO X6 5G 20:9 portrait preview over 16:9 analysis (horizontal crop)
            intArrayOf(1220, 2712, 540, 960),
            // 16:9 preview over 4:3 analysis (vertical crop)
            intArrayOf(1080, 1920, 600, 800),
            // Landscape 20:9 preview over 16:9 analysis
            intArrayOf(2712, 1220, 960, 540),
            // Exact matching aspect ratio
            intArrayOf(1080, 1920, 540, 960)
        )

        for (cfg in configs) {
            val (pw, ph, aw, ah) = cfg
            val bounds = PreviewToAnalysisMapper.visibleAnalysisBounds(pw, ph, aw, ah)

            // Visible top-left analysis point must map to Preview (0, 0); bottom-right to (1, 1)
            val tl = PreviewToAnalysisMapper.mapAnalysisPointToPreview(bounds.leftPx, bounds.topPx, pw, ph, aw, ah)
            val br = PreviewToAnalysisMapper.mapAnalysisPointToPreview(bounds.rightPx, bounds.bottomPx, pw, ph, aw, ah)
            assertEquals(0f, tl.x, 1e-4f)
            assertEquals(0f, tl.y, 1e-4f)
            assertEquals(1f, br.x, 1e-4f)
            assertEquals(1f, br.y, 1e-4f)

            // Round-trip arbitrary off-center points (left edge, right edge, top, bottom)
            val testPoints = listOf(0.08f to 0.12f, 0.92f to 0.18f, 0.15f to 0.86f, 0.84f to 0.82f, 0.50f to 0.50f)
            for ((u, v) in testPoints) {
                val (ax, ay) = PreviewToAnalysisMapper.mapPreviewPointToAnalysis(u, v, pw, ph, aw, ah)
                val back = PreviewToAnalysisMapper.mapAnalysisPointToPreview(ax, ay, pw, ph, aw, ah)
                assertEquals("Round-trip X mismatch for ${pw}x${ph}/${aw}x${ah}", u, back.x, 1e-4f)
                assertEquals("Round-trip Y mismatch for ${pw}x${ph}/${aw}x${ah}", v, back.y, 1e-4f)
            }
        }
    }
}
