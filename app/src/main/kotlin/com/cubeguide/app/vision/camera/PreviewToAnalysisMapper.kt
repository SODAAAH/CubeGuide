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

data class NormPoint(
    val x: Float,
    val y: Float
)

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
 * Exact region of the upright ImageAnalysis buffer that is actually visible inside the
 * CameraX PreviewView under FILL_CENTER center-crop scaling.
 */
data class VisibleAnalysisBounds(
    val leftPx: Double,
    val topPx: Double,
    val rightPx: Double,
    val bottomPx: Double,
    val visibleWidthFrac: Double,
    val visibleHeightFrac: Double,
    val offsetXFrac: Double,
    val offsetYFrac: Double
) {
    val widthPx: Double get() = (rightPx - leftPx).coerceAtLeast(1.0)
    val heightPx: Double get() = (bottomPx - topPx).coerceAtLeast(1.0)
    val areaPx: Double get() = widthPx * heightPx

    fun toPixelRect(analysisWidth: Int, analysisHeight: Int): PixelRect {
        val x0 = leftPx.roundToInt().coerceIn(0, (analysisWidth - 1).coerceAtLeast(0))
        val y0 = topPx.roundToInt().coerceIn(0, (analysisHeight - 1).coerceAtLeast(0))
        val x1 = rightPx.roundToInt().coerceIn(x0 + 1, analysisWidth.coerceAtLeast(x0 + 1))
        val y1 = bottomPx.roundToInt().coerceIn(y0 + 1, analysisHeight.coerceAtLeast(y0 + 1))
        return PixelRect(x0, y0, x1 - x0, y1 - y0)
    }
}

/**
 * Bidirectional coordinate synchronization between CameraX PreviewView (under FILL_CENTER
 * center-crop scaling) and upright ImageAnalysis pixel coordinates across portrait/landscape
 * and 4:3 / 16:9 / 20:9 displays.
 *
 * Used to:
 * 1. Compute the full usable visible region of the analysis frame (zero fixed-box cropping).
 * 2. Project detected full-frame cube quadrilaterals from ImageAnalysis pixels onto exact
 *    PreviewView overlay coordinates so the dynamic tracking outline hugs the physical cube.
 */
object PreviewToAnalysisMapper {

    fun visibleAnalysisBounds(
        previewWidth: Int,
        previewHeight: Int,
        analysisWidth: Int,
        analysisHeight: Int
    ): VisibleAnalysisBounds {
        if (analysisWidth <= 0 || analysisHeight <= 0) {
            return VisibleAnalysisBounds(0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0)
        }
        if (previewWidth <= 0 || previewHeight <= 0) {
            return VisibleAnalysisBounds(
                leftPx = 0.0,
                topPx = 0.0,
                rightPx = analysisWidth.toDouble(),
                bottomPx = analysisHeight.toDouble(),
                visibleWidthFrac = 1.0,
                visibleHeightFrac = 1.0,
                offsetXFrac = 0.0,
                offsetYFrac = 0.0
            )
        }

        val pAspect = previewWidth.toDouble() / previewHeight.toDouble()
        val aAspect = analysisWidth.toDouble() / analysisHeight.toDouble()

        val visibleWFrac: Double
        val visibleHFrac: Double
        if (aAspect > pAspect) {
            // Analysis buffer is wider than preview -> left/right cropped in PreviewView
            visibleWFrac = (pAspect / aAspect).coerceIn(0.1, 1.0)
            visibleHFrac = 1.0
        } else {
            // Analysis buffer is taller than preview -> top/bottom cropped in PreviewView
            visibleWFrac = 1.0
            visibleHFrac = (aAspect / pAspect).coerceIn(0.1, 1.0)
        }

        val offsetX = (1.0 - visibleWFrac) * 0.5
        val offsetY = (1.0 - visibleHFrac) * 0.5

        return VisibleAnalysisBounds(
            leftPx = offsetX * analysisWidth,
            topPx = offsetY * analysisHeight,
            rightPx = (offsetX + visibleWFrac) * analysisWidth,
            bottomPx = (offsetY + visibleHFrac) * analysisHeight,
            visibleWidthFrac = visibleWFrac,
            visibleHeightFrac = visibleHFrac,
            offsetXFrac = offsetX,
            offsetYFrac = offsetY
        )
    }

    /**
     * Maps a single point (xPx, yPx) in upright ImageAnalysis pixel space to normalized
     * [0..1] PreviewView coordinates under FILL_CENTER scaling.
     */
    fun mapAnalysisPointToPreview(
        xPx: Double,
        yPx: Double,
        previewWidth: Int,
        previewHeight: Int,
        analysisWidth: Int,
        analysisHeight: Int
    ): NormPoint {
        if (analysisWidth <= 0 || analysisHeight <= 0) return NormPoint(0.5f, 0.5f)
        val bounds = visibleAnalysisBounds(previewWidth, previewHeight, analysisWidth, analysisHeight)
        val nx = xPx / analysisWidth.toDouble()
        val ny = yPx / analysisHeight.toDouble()
        val u = ((nx - bounds.offsetXFrac) / bounds.visibleWidthFrac).toFloat()
        val v = ((ny - bounds.offsetYFrac) / bounds.visibleHeightFrac).toFloat()
        return NormPoint(u, v)
    }

    /**
     * Maps a single normalized PreviewView point (u, v) in [0..1] into upright ImageAnalysis
     * pixel coordinates (exact inverse of mapAnalysisPointToPreview).
     */
    fun mapPreviewPointToAnalysis(
        u: Float,
        v: Float,
        previewWidth: Int,
        previewHeight: Int,
        analysisWidth: Int,
        analysisHeight: Int
    ): Pair<Double, Double> {
        if (analysisWidth <= 0 || analysisHeight <= 0) return 0.0 to 0.0
        val bounds = visibleAnalysisBounds(previewWidth, previewHeight, analysisWidth, analysisHeight)
        val imgX = (bounds.offsetXFrac + u.toDouble() * bounds.visibleWidthFrac) * analysisWidth
        val imgY = (bounds.offsetYFrac + v.toDouble() * bounds.visibleHeightFrac) * analysisHeight
        return imgX to imgY
    }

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

        val bounds = visibleAnalysisBounds(previewWidth, previewHeight, analysisWidth, analysisHeight)
        val imgLeft = (bounds.offsetXFrac + previewNormRect.left.coerceIn(0f, 1f) * bounds.visibleWidthFrac).coerceIn(0.0, 1.0)
        val imgRight = (bounds.offsetXFrac + previewNormRect.right.coerceIn(0f, 1f) * bounds.visibleWidthFrac).coerceIn(imgLeft, 1.0)
        val imgTop = (bounds.offsetYFrac + previewNormRect.top.coerceIn(0f, 1f) * bounds.visibleHeightFrac).coerceIn(0.0, 1.0)
        val imgBottom = (bounds.offsetYFrac + previewNormRect.bottom.coerceIn(0f, 1f) * bounds.visibleHeightFrac).coerceIn(imgTop, 1.0)

        val px = (imgLeft * analysisWidth).roundToInt().coerceIn(0, analysisWidth - 1)
        val py = (imgTop * analysisHeight).roundToInt().coerceIn(0, analysisHeight - 1)
        val pw = ((imgRight - imgLeft) * analysisWidth).roundToInt().coerceIn(1, analysisWidth - px)
        val ph = ((imgBottom - imgTop) * analysisHeight).roundToInt().coerceIn(1, analysisHeight - py)

        return PixelRect(px, py, pw, ph)
    }

    /**
     * Expands a pixel rectangle by `expandRatio` while staying clamped inside `bounds` (or full frame).
     */
    fun expandClamped(
        rect: PixelRect,
        expandRatio: Float,
        frameWidth: Int,
        frameHeight: Int,
        minSizePx: Int = 1
    ): PixelRect {
        val padX = (rect.width * expandRatio).roundToInt()
        val padY = (rect.height * expandRatio).roundToInt()
        var x0 = (rect.x - padX).coerceAtLeast(0)
        var y0 = (rect.y - padY).coerceAtLeast(0)
        var x1 = (rect.x + rect.width + padX).coerceAtMost(frameWidth)
        var y1 = (rect.y + rect.height + padY).coerceAtMost(frameHeight)

        if (x1 - x0 < minSizePx && frameWidth >= minSizePx) {
            val cx = (x0 + x1) / 2
            x0 = (cx - minSizePx / 2).coerceIn(0, frameWidth - minSizePx)
            x1 = x0 + minSizePx
        }
        if (y1 - y0 < minSizePx && frameHeight >= minSizePx) {
            val cy = (y0 + y1) / 2
            y0 = (cy - minSizePx / 2).coerceIn(0, frameHeight - minSizePx)
            y1 = y0 + minSizePx
        }

        return PixelRect(x0, y0, (x1 - x0).coerceAtLeast(1), (y1 - y0).coerceAtLeast(1))
    }
}
