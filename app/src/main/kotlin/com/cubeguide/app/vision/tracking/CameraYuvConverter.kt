package com.cubeguide.app.vision.tracking

import androidx.camera.core.ImageProxy
import org.opencv.core.Core
import org.opencv.core.CvType
import org.opencv.core.Mat

/**
 * Stride-aware YUV_420_888 to RGB Mat converter with reusable scratch buffers.
 * Explicitly honors OEM-variable rowStride and pixelStride across planar (I420)
 * and semi-planar (NV12/NV21) Camera2 buffers — critical for Android OEM/Qualcomm reliability.
 */
class CameraYuvConverter {
    private var rgbScratch: ByteArray = ByteArray(0)
    private var rawMat: Mat? = null
    private var rotatedMat: Mat? = null

    /**
     * Converts an `ImageProxy` (YUV_420_888) into an upright RGB OpenCV `Mat`
     * with `rotationDegrees` already applied. Optionally subsamples by `step` (1 or 2)
     * to keep vision processing fast (<5 ms on Snapdragon 7s Gen 2).
     *
     * The returned Mat is owned by this converter and reused on the next call (never retain
     * references across frames without cloning).
     */
    fun toUprightRgbMat(image: ImageProxy, step: Int = 1): Mat? {
        if (image.planes.size < 3) return null
        val srcW = image.width
        val srcH = image.height
        val s = step.coerceAtLeast(1)
        val outW = srcW / s
        val outH = srcH / s
        if (outW <= 0 || outH <= 0) return null

        val yPlane = image.planes[0]
        val uPlane = image.planes[1]
        val vPlane = image.planes[2]

        val yBuf = yPlane.buffer
        val uBuf = uPlane.buffer
        val vBuf = vPlane.buffer

        val yRowStride = yPlane.rowStride
        val yPixStride = yPlane.pixelStride
        val uRowStride = uPlane.rowStride
        val uPixStride = uPlane.pixelStride
        val vRowStride = vPlane.rowStride
        val vPixStride = vPlane.pixelStride

        val yCap = yBuf.capacity()
        val uCap = uBuf.capacity()
        val vCap = vBuf.capacity()

        val needed = outW * outH * 3
        if (rgbScratch.size < needed) {
            rgbScratch = ByteArray(needed)
        }

        var dstIdx = 0
        for (oy in 0 until outH) {
            val sy = oy * s
            val yRowOff = sy * yRowStride
            val uvRow = sy shr 1
            val uRowOff = uvRow * uRowStride
            val vRowOff = uvRow * vRowStride

            for (ox in 0 until outW) {
                val sx = ox * s
                val yIdx = yRowOff + sx * yPixStride
                val uvCol = sx shr 1
                val uIdx = uRowOff + uvCol * uPixStride
                val vIdx = vRowOff + uvCol * vPixStride

                val yVal = if (yIdx in 0 until yCap) (yBuf.get(yIdx).toInt() and 0xFF) else 0
                val uVal = (if (uIdx in 0 until uCap) (uBuf.get(uIdx).toInt() and 0xFF) else 128) - 128
                val vVal = (if (vIdx in 0 until vCap) (vBuf.get(vIdx).toInt() and 0xFF) else 128) - 128

                // BT.601 integer approximation (fast, zero float overhead per pixel)
                val r = (yVal + ((359 * vVal) shr 8)).coerceIn(0, 255)
                val g = (yVal - ((88 * uVal + 183 * vVal) shr 8)).coerceIn(0, 255)
                val b = (yVal + ((454 * uVal) shr 8)).coerceIn(0, 255)

                rgbScratch[dstIdx++] = r.toByte()
                rgbScratch[dstIdx++] = g.toByte()
                rgbScratch[dstIdx++] = b.toByte()
            }
        }

        var raw = rawMat
        if (raw == null || raw.rows() != outH || raw.cols() != outW) {
            raw?.release()
            raw = Mat(outH, outW, CvType.CV_8UC3)
            rawMat = raw
        }
        raw.put(0, 0, rgbScratch, 0, needed)

        val rotDeg = image.imageInfo.rotationDegrees
        if (rotDeg == 0) {
            return raw
        }

        var rot = rotatedMat
        if (rot == null) {
            rot = Mat()
            rotatedMat = rot
        }
        when (rotDeg) {
            90 -> Core.rotate(raw, rot, Core.ROTATE_90_CLOCKWISE)
            180 -> Core.rotate(raw, rot, Core.ROTATE_180)
            270 -> Core.rotate(raw, rot, Core.ROTATE_90_COUNTERCLOCKWISE)
            else -> raw.copyTo(rot)
        }
        return rot
    }

    fun release() {
        rawMat?.release()
        rawMat = null
        rotatedMat?.release()
        rotatedMat = null
        rgbScratch = ByteArray(0)
    }
}
