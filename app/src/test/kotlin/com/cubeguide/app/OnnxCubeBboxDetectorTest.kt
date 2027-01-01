package com.cubeguide.app

import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.hybrid.CubeBboxDetection
import com.cubeguide.app.vision.hybrid.CubeBboxDetectorConfig
import com.cubeguide.app.vision.hybrid.CubeVisionPreprocess
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.tracking.PatchRgb
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

class OnnxCubeBboxDetectorTest {

    @Test
    fun letterboxPadsLandscapeFrameWithHalfGreyAndScalesRgbToUnitRange() {
        val w = 640
        val h = 320
        val rgb = ByteArray(w * h * 3)
        // Fill entire image with bright red (255, 0, 0)
        var i = 0
        while (i < rgb.size) {
            rgb[i] = 255.toByte()
            rgb[i + 1] = 0
            rgb[i + 2] = 0
            i += 3
        }
        val frame = PatchRgb(w, h, rgb)
        val out = FloatArray(3 * 320 * 320)
        val lb = CubeVisionPreprocess.letterboxNchw(frame, targetSize = 320, pad = 0.5f, region = null, dst = out)

        assertEquals(0.5, lb.scale, 1e-6)
        assertEquals(0, lb.ox)
        assertEquals(80, lb.oy)

        val plane = 320 * 320
        // Top padding bar (row 10, col 160) -> grey 0.5 across R,G,B
        val padIdx = 10 * 320 + 160
        assertEquals(0.5f, out[padIdx], 1e-4f)
        assertEquals(0.5f, out[plane + padIdx], 1e-4f)
        assertEquals(0.5f, out[2 * plane + padIdx], 1e-4f)

        // Center image pixel (row 160, col 160) -> red (1.0, 0.0, 0.0)
        val imgIdx = 160 * 320 + 160
        assertEquals(1.0f, out[imgIdx], 1e-4f)
        assertEquals(0.0f, out[plane + imgIdx], 1e-4f)
        assertEquals(0.0f, out[2 * plane + imgIdx], 1e-4f)
    }

    @Test
    fun letterboxAndUnletterboxRoundTripMatchesFramePixelsAndRejectsInvalidBoxes() {
        val frame = PatchRgb(640, 480, ByteArray(640 * 480 * 3))
        val out = FloatArray(3 * 320 * 320)
        val lb = CubeVisionPreprocess.letterboxNchw(frame, targetSize = 320, pad = 0.5f, region = null, dst = out)

        // Box covering center of 320x240 active region placed at oy=40..280
        // Normalized square coords: x=[0.25, 0.75] -> [160, 480] px; y=[0.25, 0.75] -> (80-40)/0.5=80, (240-40)/0.5=400
        val box = CubeVisionPreprocess.unletterboxBox(floatArrayOf(0.25f, 0.25f, 0.75f, 0.75f), lb)
        assertNotNull(box)
        assertEquals(160.0, box!!.x0, 1e-3)
        assertEquals(80.0, box.y0, 1e-3)
        assertEquals(480.0, box.x1, 1e-3)
        assertEquals(400.0, box.y1, 1e-3)

        // Invalid boxes / non-finite values must return null
        assertNull(CubeVisionPreprocess.unletterboxBox(floatArrayOf(Float.NaN, 0.1f, 0.5f, 0.5f), lb))
        assertNull(CubeVisionPreprocess.unletterboxBox(floatArrayOf(0.6f, 0.1f, 0.4f, 0.5f), lb))
        assertNull(CubeVisionPreprocess.unletterboxBox(floatArrayOf(0.1f, 0.5f, 0.5f, 0.5f), lb))
    }

    @Test
    fun zoomDecisionAndRoiExpansionClampSafelyToBounds() {
        val smallBox = CubeBboxDetection(x0 = 280.0, y0 = 200.0, x1 = 360.0, y1 = 280.0, score = 0.85f)
        assertTrue(CubeVisionPreprocess.shouldZoom(smallBox, frameW = 640, frameH = 480))
        val zRegion = CubeVisionPreprocess.zoomRegion(smallBox)
        assertEquals(320.0, zRegion.w, 1e-3)
        assertEquals(320.0, zRegion.h, 1e-3)

        val largeBox = CubeBboxDetection(x0 = 100.0, y0 = 80.0, x1 = 500.0, y1 = 420.0, score = 0.96f)
        assertFalse(CubeVisionPreprocess.shouldZoom(largeBox, frameW = 640, frameH = 480))
        // Normal handheld cube (118 px / 640 = 18.4%) must NOT trigger expensive 2x zoom pass
        val normalHandheldBox = CubeBboxDetection(x0 = 200.0, y0 = 200.0, x1 = 318.0, y1 = 318.0, score = 0.92f)
        assertFalse(CubeVisionPreprocess.shouldZoom(normalHandheldBox, frameW = 640, frameH = 480))

        // Expansion near frame border clamps strictly inside fullVisibleRect
        val edgeBox = CubeBboxDetection(x0 = -10.0, y0 = 10.0, x1 = 150.0, y1 = 170.0, score = 0.91f)
        val roi = CubeVisionPreprocess.expandToPixelRoi(
            box = edgeBox,
            bounds = PixelRect(0, 0, 640, 480),
            margin = 1.45
        )
        assertEquals(0, roi.x)
        assertEquals(0, roi.y)
        assertTrue(roi.x + roi.width <= 640)
        assertTrue(roi.y + roi.height <= 480)
        assertTrue(roi.width >= 160)
    }

    @Test
    fun letterboxNchwFastMatchesGreyPaddingAndUnitRgbRange() {
        val w = 360
        val h = 640
        val rgb = ByteArray(w * h * 3)
        var i = 0
        while (i < rgb.size) {
            rgb[i] = 0
            rgb[i + 1] = 255.toByte()
            rgb[i + 2] = 128.toByte()
            i += 3
        }
        val frame = PatchRgb(w, h, rgb)
        val out = FloatArray(3 * 320 * 320)
        val lutX = IntArray(320)
        val lutY = IntArray(320)
        val meta = CubeVisionPreprocess.letterboxNchwFast(frame, 320, 0.5f, null, out, lutX, lutY)

        assertEquals(0.5, meta.scale, 1e-6)
        assertEquals(70, meta.ox)
        assertEquals(0, meta.oy)
        val plane = 320 * 320
        // Left padding bar -> grey 0.5
        val padIdx = 160 * 320 + 10
        assertEquals(0.5f, out[padIdx], 1e-4f)
        assertEquals(0.5f, out[plane + padIdx], 1e-4f)
        // Center image pixel -> green=1.0, red=0.0
        val midIdx = 160 * 320 + 160
        assertEquals(0.0f, out[midIdx], 1e-4f)
        assertEquals(1.0f, out[plane + midIdx], 1e-4f)
        assertEquals(128f / 255f, out[2 * plane + midIdx], 1e-3f)
    }

    @Test
    fun validateTensorContractAcceptsCubevisionV4AndRejectsMismatchedShapes() {
        assertNull(
            CubeVisionPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 3, 320, 320),
                boxOutputShape = longArrayOf(1, 4),
                scoreOutputShape = longArrayOf(1, 1)
            )
        )
        assertNotNull(
            CubeVisionPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 3, 640, 640),
                boxOutputShape = longArrayOf(1, 4),
                scoreOutputShape = longArrayOf(1, 1)
            )
        )
        assertNotNull(
            CubeVisionPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 3, 320, 320),
                boxOutputShape = longArrayOf(1, 11, 8400),
                scoreOutputShape = longArrayOf(1, 1)
            )
        )
    }

    @Test
    fun onnxDetectorDegradesGracefullyWithoutAndroidContext() {
        val det = OnnxCubeBboxDetector(context = null, config = CubeBboxDetectorConfig())
        assertFalse(det.status.isModelLoaded)
        assertNull(det.detect(PatchRgb(320, 240, ByteArray(320 * 240 * 3))))
        det.release()
    }

    @Test
    fun distantSearchTilesCoverPortraitAndLandscapeFramesCenterFirst() {
        val pTiles = CubeVisionPreprocess.generateDistantSearchTiles(frameW = 360, frameH = 640, sizeRatio = 0.72)
        assertEquals(7, pTiles.size)
        val center = pTiles[0]
        assertEquals(360.0 * 0.72, center.w, 1e-3)
        assertEquals(center.w, center.h, 1e-3)
        assertEquals((360.0 - center.w) * 0.5, center.x, 1e-3)
        assertEquals((640.0 - center.h) * 0.5, center.y, 1e-3)
        for (t in pTiles) {
            assertTrue(t.x >= 0.0 && t.y >= 0.0)
            assertTrue(t.x + t.w <= 360.0 + 1e-3)
            assertTrue(t.y + t.h <= 640.0 + 1e-3)
        }
        val lTiles = CubeVisionPreprocess.generateDistantSearchTiles(frameW = 640, frameH = 360, sizeRatio = 0.72)
        assertEquals(7, lTiles.size)
        assertTrue(lTiles.all { it.x + it.w <= 640.0 + 1e-3 && it.y + it.h <= 360.0 + 1e-3 })
    }

    @Test
    fun mobileNetV3RoiCropAndCoordinateMappingRoundTripAccurately() {
        val w = 360; val h = 640
        val rgb = ByteArray(w * h * 3) { (it % 251).toByte() }
        val frame = PatchRgb(w, h, rgb)
        val roi = PixelRect(x = 80, y = 200, width = 160, height = 160)
        val cropped = com.cubeguide.app.vision.hybrid.MobileNetV3OnnxPreprocess.cropRgbPatch(frame, roi)
        assertNotNull(cropped)
        assertEquals(160, cropped!!.width)
        assertEquals(160, cropped.height)
        assertEquals(frame.r(80, 200), cropped.r(0, 0))
        assertEquals(frame.g(239, 359), cropped.g(159, 159))

        val localDet = com.cubeguide.app.vision.hybrid.NeuralFaceDetection(
            cornersPx = listOf(
                com.cubeguide.app.vision.tracking.Pt2D(10.0, 20.0),
                com.cubeguide.app.vision.tracking.Pt2D(120.0, 20.0),
                com.cubeguide.app.vision.tracking.Pt2D(120.0, 130.0),
                com.cubeguide.app.vision.tracking.Pt2D(10.0, 130.0)
            ),
            faceConfidence = 0.9f,
            occlusionScore = 0.05f,
            landmarkConfidence = 0.85f
        )
        val mapped = com.cubeguide.app.vision.hybrid.MobileNetV3OnnxPreprocess.mapDetectionsFromRoi(
            listOf(localDet), roi, w, h
        )
        assertEquals(1, mapped.size)
        assertEquals(90.0, mapped[0].cornersPx[0].x, 1e-6)
        assertEquals(220.0, mapped[0].cornersPx[0].y, 1e-6)
        assertEquals(200.0, mapped[0].cornersPx[2].x, 1e-6)
        assertEquals(330.0, mapped[0].cornersPx[2].y, 1e-6)
    }
}
