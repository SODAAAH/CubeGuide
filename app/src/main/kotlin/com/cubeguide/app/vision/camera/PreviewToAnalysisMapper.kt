package com.cubeguide.app.vision.camera

import kotlin.math.roundToInt

data class NormalizedRect(
    val left: Float,
    val top: Float,
    val right: Float,
    val bottom: Float
) {
    val width: Float get() = (right - left).coerceAtLeast(0f)
    val height: Float get() = (bottom - top).coerceAtLeast(0f)
    val centerX: Float get() = (left + right) * 0.5f
    val centerY: Float get() = (top + bottom) * 0.5f

    companion object {
        val DEFAULT_CENTER_GUIDE = NormalizedRect(0.19f, 0.24f, 0.81f, 0.62f)
    }
}

data class PixelRect(
    val x: Int,
    val y: Int,
    val width: Int,
    val height: Int
) {
    val centerX: Double get() = x + width * 0.5
    val centerY: Double get() = y + height * 0.5
    val area: Double get() = width.toDouble() * height.toDouble()
}

/**
 * Synchronizes on-screen CameraX PreviewView coordinates (under FILL_CENTER center-crop scaling)
 * with upright ImageAnalysis pixel coordinates so the visual scanning reticle matches the
 * computer-vision sampling region exactly across portrait/landscape and 4:3/16:9/20:9 displays.
 */
object PreviewToAnalysisMapper {

    fun mapPreviewRectToAnalysis(
        previewWidth: Int,
        previewHeight: Int,
        analysisWidth: Int,
        analysisHeight: Int,
        previewNormRect: NormalizedRect
    ): PixelRect {
        if (analysisWidth <= 0 || analysisHeight <= 0) {
            return PixelRect(0, 0, 0, 0)
        }
        if (previewWidth <= 0 || previewHeight <= 0) {
            val side = (minOf(analysisWidth, analysisHeight) * 0.56f).roundToInt().coerceAtLeast(64)
            return PixelRect((analysisWidth - side) / 2, (analysisHeight - side) / 2, side, side)
        }

        val pAspect = previewWidth.toFloat() / previewHeight.toFloat()
        val aAspect = analysisWidth.toFloat() / analysisHeight.toFloat()

        // Under PreviewView.ScaleType.FILL_CENTER, the camera buffer is scaled uniformly to cover
        // the preview and center-cropped along whichever axis overflows.
        val visibleWFrac: Float
        val visibleHFrac: Float
        if (aAspect > pAspect) {
            // Analysis buffer is wider than portrait preview -> left/right cropped in preview
            visibleWFrac = (pAspect / aAspect).coerceIn(0.1f, 1.0f)
            visibleHFrac = 1.0f
        } else {
            // Analysis buffer is taller than preview -> top/bottom cropped in preview
            visibleWFrac = 1.0f
            visibleHFrac = (aAspect / pAspect).coerceIn(0.1f, 1.0f)
        }

        val offsetX = (1f - visibleWFrac) * 0.5f
        val offsetY = (1f - visibleHFrac) * 0.5f

        val imgLeft = (offsetX + previewNormRect.left.coerceIn(0f, 1f) * visibleWFrac).coerceIn(0f, 1f)
        val imgRight = (offsetX + previewNormRect.right.coerceIn(0f, 1f) * visibleWFrac).coerceIn(imgLeft, 1f)
        val imgTop = (offsetY + previewNormRect.top.coerceIn(0f, 1f) * visibleHFrac).coerceIn(0f, 1f)
        val imgBottom = (offsetY + previewNormRect.bottom.coerceIn(0f, 1f) * visibleHFrac).coerceIn(imgTop, 1f)

        val px = (imgLeft * analysisWidth).roundToInt().coerceIn(0, analysisWidth - 1)
        val py = (imgTop * analysisHeight).roundToInt().coerceIn(0, analysisHeight - 1)
        val pw = ((imgRight - imgLeft) * analysisWidth).roundToInt().coerceIn(1, analysisWidth - px)
        val ph = ((imgBottom - imgTop) * analysisHeight).roundToInt().coerceIn(1, analysisHeight - py)

        return PixelRect(px, py, pw, ph)
    }

    /**
     * Expands a mapped guide rectangle by `expandRatio` while staying clamped inside image bounds.
     */
    fun expandClamped(rect: PixelRect, expandRatio: Float, frameWidth: Int, frameHeight: Int): PixelRect {
        val padX = (rect.width * expandRatio).roundToInt()
        val padY = (rect.height * expandRatio).roundToInt()
        val x0 = (rect.x - padX).coerceAtLeast(0)
        val y0 = (rect.y - padY).coerceAtLeast(0)
        val x1 = (rect.x + rect.width + padX).coerceAtMost(frameWidth)
        val y1 = (rect.y + rect.height + padY).coerceAtMost(frameHeight)
        return PixelRect(x0, y0, (x1 - x0).coerceAtLeast(1), (y1 - y0).coerceAtLeast(1))
    }
}
