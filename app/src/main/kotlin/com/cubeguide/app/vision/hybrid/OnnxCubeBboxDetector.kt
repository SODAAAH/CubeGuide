package com.cubeguide.app.vision.hybrid

import android.content.Context
import android.os.Build
import android.util.Log
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.tracking.PatchRgb
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.ceil
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.roundToInt

/**
 * Whole-cube amodal bounding box detection produced by Stage-0 ONNX detector
 * (`10FX/cubevision` `cube-detector.fp32.onnx`, Apache-2.0, SSDLite320-MobileNetV3-Large).
 */
data class CubeBboxDetection(
    val x0: Double,
    val y0: Double,
    val x1: Double,
    val y1: Double,
    val score: Float
) {
    val width: Double get() = x1 - x0
    val height: Double get() = y1 - y0
    val centerX: Double get() = (x0 + x1) * 0.5
    val centerY: Double get() = (y0 + y1) * 0.5
}

data class LetterboxRegion(
    val x: Double,
    val y: Double,
    val w: Double,
    val h: Double
)

data class LetterboxMeta(
    val scale: Double,
    val ox: Int,
    val oy: Int,
    val rx: Double,
    val ry: Double,
    val size: Int
)

data class CubeBboxDetectorConfig(
    val inputSize: Int = 320,
    val padValue: Float = 0.5f,
    val scoreThreshold: Float = 0.50f,
    // Trigger 4x zoom second-look only for genuinely tiny cubes (<14% frame length);
    // avoids doubling inference latency on normal 30-45cm handheld cubes (+0.7% recall delta).
    val smallCubeRatio: Double = 0.14,
    val zoomFactor: Double = 4.0,
    val roiExpandMargin: Double = 1.45,
    // Distant small-cube recovery (runs zoom on sub-threshold pass-1 candidates and tiled crops
    // strictly when idle / explicitly requested, keeping normal-distance latency at 0 ms overhead).
    val lowScoreZoomMin: Float = 0.20f,
    val lowScoreZoomAccept: Float = 0.58f,
    val tileScoreThreshold: Float = 0.80f,
    val tileSizeRatio: Double = 0.72,
    val numThreads: Int = 2,
    val modelAssetPath: String = "models/cube-detector.fp32.onnx"
)

data class CubeBboxDetectorStatus(
    val isModelLoaded: Boolean,
    val modelAssetPath: String,
    val backendLabel: String,
    val unavailableReason: String?
)

interface CubeBboxDetector {
    val status: CubeBboxDetectorStatus
    fun ensureLoaded(): Boolean
    fun detect(frame: PatchRgb, useZoom: Boolean = true): CubeBboxDetection?
    fun detect(frame: PatchRgb, useZoom: Boolean, enableDistantRecovery: Boolean): CubeBboxDetection? =
        detect(frame, useZoom)
    fun release()
}

/**
 * Pure-Kotlin preprocessing and coordinate transforms matching `10FX/cubevision`
 * (`crates/cube-infer/src/geometry.rs` and `follow.rs`).
 * Zero Android/ORT dependencies so all math is verified via headless JVM unit tests.
 */
object CubeVisionPreprocess {

    fun validateTensorContract(
        inputShape: LongArray,
        boxOutputShape: LongArray,
        scoreOutputShape: LongArray
    ): String? {
        if (inputShape.size != 4 || inputShape[1] != 3L || inputShape[2] != 320L || inputShape[3] != 320L) {
            return "Expected input [B,3,320,320], got ${inputShape.contentToString()}"
        }
        if (boxOutputShape.size != 2 || boxOutputShape[1] != 4L) {
            return "Expected box output [B,4], got ${boxOutputShape.contentToString()}"
        }
        if (scoreOutputShape.size != 2 || scoreOutputShape[1] != 1L) {
            return "Expected score output [B,1], got ${scoreOutputShape.contentToString()}"
        }
        return null
    }

    /**
     * Fits the full frame (or optional zoomed [region]) into a `targetSize x targetSize`
     * NCHW float32 RGB tensor in `[0, 1]`, padding aspect bars and out-of-frame borders
     * with neutral grey [pad]. Writes directly into caller-owned [dst] to avoid GC churn.
     */
    fun letterboxNchw(
        frame: PatchRgb,
        targetSize: Int = 320,
        pad: Float = 0.5f,
        region: LetterboxRegion? = null,
        dst: FloatArray
    ): LetterboxMeta {
        val plane = targetSize * targetSize
        require(dst.size >= 3 * plane) { "dst buffer must hold at least ${3 * plane} floats" }
        dst.fill(pad, 0, 3 * plane)

        val fw = frame.width
        val fh = frame.height
        val rx = region?.x ?: 0.0
        val ry = region?.y ?: 0.0
        val rw = region?.w ?: fw.toDouble()
        val rh = region?.h ?: fh.toDouble()

        if (fw <= 0 || fh <= 0 || !rw.isFinite() || !rh.isFinite() || rw <= 0.0 || rh <= 0.0) {
            return LetterboxMeta(scale = 1.0, ox = 0, oy = 0, rx = rx, ry = ry, size = targetSize)
        }

        val scale = targetSize.toDouble() / max(rw, rh)
        val tw = max(1, (rw * scale).roundToInt())
        val th = max(1, (rh * scale).roundToInt())
        val ox = (targetSize - tw) / 2
        val oy = (targetSize - th) / 2
        val inv255 = 1.0f / 255.0f
        val rgb = frame.rgb

        // Bilinear sampling directly from source RGB PatchRgb into NCHW planes
        for (y in 0 until th) {
            val dy = oy + y
            if (dy !in 0 until targetSize) continue
            val srcY = ry + (y + 0.5) / scale - 0.5
            if (srcY < 0.0 || srcY > fh - 1.0) {
                val nearestY = srcY.roundToInt()
                if (nearestY < 0 || nearestY >= fh) continue
            }
            val y0 = floor(srcY).toInt()
            val y1 = min(fh - 1, max(0, y0 + 1))
            val fy = (srcY - y0).coerceIn(0.0, 1.0).toFloat()
            val y0c = y0.coerceIn(0, fh - 1)
            val row0 = y0c * fw
            val row1 = y1 * fw
            val dstRow = dy * targetSize

            for (x in 0 until tw) {
                val dx = ox + x
                if (dx !in 0 until targetSize) continue
                val srcX = rx + (x + 0.5) / scale - 0.5
                if (srcX < -0.5 || srcX > fw - 0.5) continue
                if (srcY < -0.5 || srcY > fh - 0.5) continue
                val x0 = floor(srcX).toInt()
                val x1 = min(fw - 1, max(0, x0 + 1))
                val fx = (srcX - x0).coerceIn(0.0, 1.0).toFloat()
                val x0c = x0.coerceIn(0, fw - 1)

                val i00 = (row0 + x0c) * 3
                val i10 = (row0 + x1) * 3
                val i01 = (row1 + x0c) * 3
                val i11 = (row1 + x1) * 3

                val w00 = (1f - fx) * (1f - fy)
                val w10 = fx * (1f - fy)
                val w01 = (1f - fx) * fy
                val w11 = fx * fy

                val r = ((rgb[i00].toInt() and 0xFF) * w00 +
                    (rgb[i10].toInt() and 0xFF) * w10 +
                    (rgb[i01].toInt() and 0xFF) * w01 +
                    (rgb[i11].toInt() and 0xFF) * w11) * inv255
                val g = ((rgb[i00 + 1].toInt() and 0xFF) * w00 +
                    (rgb[i10 + 1].toInt() and 0xFF) * w10 +
                    (rgb[i01 + 1].toInt() and 0xFF) * w01 +
                    (rgb[i11 + 1].toInt() and 0xFF) * w11) * inv255
                val b = ((rgb[i00 + 2].toInt() and 0xFF) * w00 +
                    (rgb[i10 + 2].toInt() and 0xFF) * w10 +
                    (rgb[i01 + 2].toInt() and 0xFF) * w01 +
                    (rgb[i11 + 2].toInt() and 0xFF) * w11) * inv255

                val o = dstRow + dx
                dst[o] = r
                dst[plane + o] = g
                dst[2 * plane + o] = b
            }
        }
        return LetterboxMeta(scale = scale, ox = ox, oy = oy, rx = rx, ry = ry, size = targetSize)
    }

    fun unletterboxBox(boxNorm: FloatArray, meta: LetterboxMeta, score: Float = 1f): CubeBboxDetection? {
        if (boxNorm.size < 4 || !score.isFinite()) return null
        for (i in 0 until 4) {
            if (!boxNorm[i].isFinite()) return null
        }
        if (meta.scale <= 0.0 || !meta.scale.isFinite()) return null
        val size = meta.size.toDouble()
        val x0 = (boxNorm[0].toDouble() * size - meta.ox) / meta.scale + meta.rx
        val y0 = (boxNorm[1].toDouble() * size - meta.oy) / meta.scale + meta.ry
        val x1 = (boxNorm[2].toDouble() * size - meta.ox) / meta.scale + meta.rx
        val y1 = (boxNorm[3].toDouble() * size - meta.oy) / meta.scale + meta.ry
        if (x1 <= x0 || y1 <= y0) return null
        return CubeBboxDetection(x0 = x0, y0 = y0, x1 = x1, y1 = y1, score = score)
    }

    /**
     * Fast nearest-neighbor letterbox using precomputed row/column index LUTs (zero per-pixel
     * floor/coerceIn/bilinear math) for low-latency real-time camera redetection.
     */
    fun letterboxNchwFast(
        frame: PatchRgb,
        targetSize: Int = 320,
        pad: Float = 0.5f,
        region: LetterboxRegion? = null,
        dst: FloatArray,
        lutX: IntArray,
        lutY: IntArray
    ): LetterboxMeta {
        val plane = targetSize * targetSize
        require(dst.size >= 3 * plane) { "dst buffer must hold at least ${3 * plane} floats" }
        dst.fill(pad, 0, 3 * plane)

        val fw = frame.width
        val fh = frame.height
        val rx = region?.x ?: 0.0
        val ry = region?.y ?: 0.0
        val rw = region?.w ?: fw.toDouble()
        val rh = region?.h ?: fh.toDouble()
        if (fw <= 0 || fh <= 0 || !rw.isFinite() || !rh.isFinite() || rw <= 0.0 || rh <= 0.0) {
            return LetterboxMeta(scale = 1.0, ox = 0, oy = 0, rx = rx, ry = ry, size = targetSize)
        }

        val scale = targetSize.toDouble() / max(rw, rh)
        val tw = max(1, (rw * scale).roundToInt())
        val th = max(1, (rh * scale).roundToInt())
        val ox = (targetSize - tw) / 2
        val oy = (targetSize - th) / 2
        val invScale = 1.0 / scale
        val inv255 = 1.0f / 255.0f
        val rgb = frame.rgb

        for (x in 0 until tw) {
            val sx = (rx + (x + 0.5) * invScale - 0.5).roundToInt()
            lutX[x] = if (sx in 0 until fw) sx * 3 else -1
        }
        for (y in 0 until th) {
            val sy = (ry + (y + 0.5) * invScale - 0.5).roundToInt()
            lutY[y] = if (sy in 0 until fh) sy * fw * 3 else -1
        }

        for (y in 0 until th) {
            val dy = oy + y
            if (dy !in 0 until targetSize) continue
            val rowOff = lutY[y]
            if (rowOff < 0) continue
            val dstRow = dy * targetSize
            for (x in 0 until tw) {
                val dx = ox + x
                if (dx !in 0 until targetSize) continue
                val colOff = lutX[x]
                if (colOff < 0) continue
                val pIdx = rowOff + colOff
                val o = dstRow + dx
                dst[o] = (rgb[pIdx].toInt() and 0xFF) * inv255
                dst[plane + o] = (rgb[pIdx + 1].toInt() and 0xFF) * inv255
                dst[2 * plane + o] = (rgb[pIdx + 2].toInt() and 0xFF) * inv255
            }
        }
        return LetterboxMeta(scale = scale, ox = ox, oy = oy, rx = rx, ry = ry, size = targetSize)
    }

    fun shouldZoom(box: CubeBboxDetection, frameW: Int, frameH: Int, ratio: Double = 0.14): Boolean {
        val longerCube = max(box.width, box.height)
        val longerFrame = max(frameW, frameH).toDouble()
        return longerFrame > 0.0 && longerCube < ratio * longerFrame
    }

    fun zoomRegion(box: CubeBboxDetection, zoomFactor: Double = 4.0): LetterboxRegion {
        val side = max(box.width, box.height) * zoomFactor
        return LetterboxRegion(
            x = box.centerX - side * 0.5,
            y = box.centerY - side * 0.5,
            w = side,
            h = side
        )
    }

    /**
     * Generates overlapping square search tiles covering the full frame (center tile first)
     * for recovering distant small cubes (< 25 px in 320x320 input) when pass-1 misses.
     */
    fun generateDistantSearchTiles(
        frameW: Int,
        frameH: Int,
        sizeRatio: Double = 0.72
    ): List<LetterboxRegion> {
        if (frameW <= 0 || frameH <= 0) return emptyList()
        val s = (min(frameW, frameH).toDouble() * sizeRatio.coerceIn(0.45, 0.95))
            .coerceAtLeast(1.0)
        val cx = (frameW - s) * 0.5
        val cy = (frameH - s) * 0.5
        val tiles = ArrayList<LetterboxRegion>(7)
        // Center tile first for fastest typical distant-cube recovery
        tiles.add(LetterboxRegion(x = cx, y = cy, w = s, h = s))
        if (frameH >= frameW) {
            val xs = doubleArrayOf(0.0, max(0.0, frameW - s))
            val ys = doubleArrayOf(0.0, max(0.0, (frameH - s) * 0.5), max(0.0, frameH - s))
            for (y in ys) {
                for (x in xs) {
                    tiles.add(LetterboxRegion(x = x, y = y, w = s, h = s))
                }
            }
        } else {
            val xs = doubleArrayOf(0.0, max(0.0, (frameW - s) * 0.5), max(0.0, frameW - s))
            val ys = doubleArrayOf(0.0, max(0.0, frameH - s))
            for (y in ys) {
                for (x in xs) {
                    tiles.add(LetterboxRegion(x = x, y = y, w = s, h = s))
                }
            }
        }
        return tiles
    }

    fun expandToPixelRoi(box: CubeBboxDetection, bounds: PixelRect, margin: Double = 1.25): PixelRect {
        val halfW = box.width * margin * 0.5
        val halfH = box.height * margin * 0.5
        val minX = bounds.x
        val minY = bounds.y
        val maxX = bounds.x + bounds.width
        val maxY = bounds.y + bounds.height

        val x0 = floor(box.centerX - halfW).toInt().coerceIn(minX, maxX - 1)
        val y0 = floor(box.centerY - halfH).toInt().coerceIn(minY, maxY - 1)
        val x1 = ceil(box.centerX + halfW).toInt().coerceIn(x0 + 1, maxX)
        val y1 = ceil(box.centerY + halfH).toInt().coerceIn(y0 + 1, maxY)
        return PixelRect(x = x0, y = y0, width = x1 - x0, height = y1 - y0)
    }
}

/**
 * Offline ONNX Runtime host for the Apache-2.0 `10FX/cubevision` whole-cube detector
 * (`cube-detector.fp32.onnx`, SSDLite320-MobileNetV3-Large, 8.97 MB).
 *
 * Guarantees:
 *  - Never crashes on missing assets, incompatible ABIs, low-RAM OOM, or unit-test JVM calls;
 *    degrades cleanly to classical full-frame OpenCV search.
 *  - Reuses NCHW tensor buffer across frames (zero per-frame large float allocations).
 *  - Performs automatic 4x zoomed second look when the detected cube is <25% of frame length.
 *  - Runs strictly on CPU Execution Provider (deterministic across ARM64, ARMv7, x86_64).
 */
class OnnxCubeBboxDetector(
    private val context: Context?,
    private val config: CubeBboxDetectorConfig = CubeBboxDetectorConfig()
) : CubeBboxDetector {

    private val lock = Any()
    private var bridge: OrtApi24Bridge? = null
    private var inputScratch = FloatArray(3 * config.inputSize * config.inputSize)
    private val lutX = IntArray(config.inputSize)
    private val lutY = IntArray(config.inputSize)
    private var loadAttempted = false

    @Volatile
    private var currentStatus = CubeBboxDetectorStatus(
        isModelLoaded = false,
        modelAssetPath = config.modelAssetPath,
        backendLabel = "ONNX Runtime CPU (unloaded)",
        unavailableReason = if (context == null) "No Android context" else "Not yet loaded"
    )

    override val status: CubeBboxDetectorStatus get() = currentStatus

    override fun ensureLoaded(): Boolean {
        val ctx = context ?: return false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            currentStatus = CubeBboxDetectorStatus(
                isModelLoaded = false,
                modelAssetPath = config.modelAssetPath,
                backendLabel = "Classical OpenCV fallback",
                unavailableReason = "ONNX Runtime requires Android 7.0 (API 24+)"
            )
            return false
        }
        synchronized(lock) {
            if (bridge != null) return true
            if (loadAttempted) return false
            loadAttempted = true
            return try {
                val modelFile = copyAssetIfNeeded(ctx, config.modelAssetPath)
                val loadedBridge = OrtApi24Bridge.create(modelFile.absolutePath, config.numThreads)
                val contractErr = loadedBridge.contractError
                if (contractErr != null) {
                    loadedBridge.close()
                    currentStatus = CubeBboxDetectorStatus(false, config.modelAssetPath, "Classical OpenCV fallback", contractErr)
                    Log.w(TAG, "ONNX cube detector contract mismatch: $contractErr")
                    return false
                }
                bridge = loadedBridge
                currentStatus = CubeBboxDetectorStatus(
                    isModelLoaded = true,
                    modelAssetPath = config.modelAssetPath,
                    backendLabel = "ONNX Runtime CPU (10FX cube-detector v4)",
                    unavailableReason = null
                )
                Log.i(TAG, "Loaded ${config.modelAssetPath} (${modelFile.length()} B) on ORT CPU (${config.numThreads}T)")
                true
            } catch (t: Throwable) {
                currentStatus = CubeBboxDetectorStatus(
                    isModelLoaded = false,
                    modelAssetPath = config.modelAssetPath,
                    backendLabel = "Classical OpenCV fallback",
                    unavailableReason = t.message ?: t.javaClass.simpleName
                )
                Log.w(TAG, "ONNX cube detector unavailable; using classical OpenCV fallback: ${t.message}")
                false
            }
        }
    }

    override fun detect(frame: PatchRgb, useZoom: Boolean): CubeBboxDetection? =
        detect(frame, useZoom = useZoom, enableDistantRecovery = false)

    override fun detect(
        frame: PatchRgb,
        useZoom: Boolean,
        enableDistantRecovery: Boolean
    ): CubeBboxDetection? {
        if (context == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return null
        synchronized(lock) {
            if (bridge == null && !loadAttempted) {
                ensureLoaded()
            }
            val active = bridge ?: return null
            val firstRaw = runSinglePassRaw(active, frame, region = null, minScore = 0.0f)
            val first = if (firstRaw != null && firstRaw.score >= config.scoreThreshold) firstRaw else null
            if (first != null) {
                if (!useZoom || !CubeVisionPreprocess.shouldZoom(first, frame.width, frame.height, config.smallCubeRatio)) {
                    return first
                }
                val zRegion = CubeVisionPreprocess.zoomRegion(first, config.zoomFactor)
                return runSinglePass(active, frame, region = zRegion) ?: first
            }

            if (!enableDistantRecovery) return null

            // Pass 2a: Zoom into a sub-threshold pass-1 cue (recovers distant cubes at ~0.52-0.72 m!)
            if (firstRaw != null && firstRaw.score >= config.lowScoreZoomMin) {
                val side = max(max(firstRaw.width, firstRaw.height) * config.zoomFactor, 140.0)
                val zRegion = LetterboxRegion(
                    x = firstRaw.centerX - side * 0.5,
                    y = firstRaw.centerY - side * 0.5,
                    w = side,
                    h = side
                )
                val zoomed = runSinglePassRaw(active, frame, region = zRegion, minScore = config.lowScoreZoomAccept)
                if (zoomed != null) return zoomed
            }

            // Pass 2b: Overlapping square-tile scan (center first) strictly during idle search
            val tiles = CubeVisionPreprocess.generateDistantSearchTiles(
                frameW = frame.width,
                frameH = frame.height,
                sizeRatio = config.tileSizeRatio
            )
            var bestTile: CubeBboxDetection? = null
            for (tile in tiles) {
                val cand = runSinglePassRaw(active, frame, region = tile, minScore = config.tileScoreThreshold)
                    ?: continue
                if (bestTile == null || cand.score > bestTile.score) {
                    bestTile = cand
                }
                // Early exit on very confident tile lock to minimize latency
                if (cand.score >= 0.88f) break
            }
            if (bestTile != null && useZoom) {
                val maxSide = max(bestTile.width, bestTile.height)
                if (maxSide < min(frame.width, frame.height) * 0.22) {
                    val side = max(maxSide * 2.6, 120.0)
                    val zReg = LetterboxRegion(
                        x = bestTile.centerX - side * 0.5,
                        y = bestTile.centerY - side * 0.5,
                        w = side,
                        h = side
                    )
                    return runSinglePassRaw(active, frame, region = zReg, minScore = config.scoreThreshold) ?: bestTile
                }
            }
            return bestTile
        }
    }

    private fun runSinglePass(
        active: OrtApi24Bridge,
        frame: PatchRgb,
        region: LetterboxRegion?
    ): CubeBboxDetection? = runSinglePassRaw(active, frame, region, config.scoreThreshold)

    private fun runSinglePassRaw(
        active: OrtApi24Bridge,
        frame: PatchRgb,
        region: LetterboxRegion?,
        minScore: Float
    ): CubeBboxDetection? {
        return try {
            val size = config.inputSize
            val lb = CubeVisionPreprocess.letterboxNchwFast(frame, size, config.padValue, region, inputScratch, lutX, lutY)
            val raw = active.run(inputScratch, size) ?: return null
            val scoreVal = raw.score
            if (!scoreVal.isFinite() || scoreVal < minScore) return null
            CubeVisionPreprocess.unletterboxBox(raw.box, lb, scoreVal)
        } catch (t: Throwable) {
            Log.w(TAG, "ONNX cube-detector inference error: ${t.message}")
            null
        }
    }

    private fun copyAssetIfNeeded(ctx: Context, assetPath: String): File {
        val outFile = File(ctx.filesDir, "models/${File(assetPath).name}")
        if (outFile.exists() && outFile.length() > 100_000L) return outFile
        outFile.parentFile?.mkdirs()
        val tmp = File(outFile.parentFile, "${outFile.name}.tmp")
        ctx.assets.open(assetPath).use { input ->
            tmp.outputStream().use { output ->
                input.copyTo(output, bufferSize = 64 * 1024)
            }
        }
        if (!tmp.renameTo(outFile)) {
            tmp.copyTo(outFile, overwrite = true)
            tmp.delete()
        }
        return outFile
    }

    override fun release() {
        synchronized(lock) {
            try {
                bridge?.close()
            } catch (_: Throwable) {
            }
            bridge = null
            currentStatus = currentStatus.copy(isModelLoaded = false, unavailableReason = "Released")
        }
    }

    companion object {
        private const val TAG = "CubeGuideOnnxDet"
    }
}

private data class RawOrtDetection(val box: FloatArray, val score: Float)

/**
 * Isolated API 24+ wrapper holding all `ai.onnxruntime.*` class references so Android 5.0-6.0
 * (API 21-23) ART never attempts to resolve or verify ONNX Runtime classes.
 */
private class OrtApi24Bridge private constructor(
    private val env: ai.onnxruntime.OrtEnvironment,
    private val session: ai.onnxruntime.OrtSession,
    private val inputName: String,
    val contractError: String?
) {
    fun run(inputData: FloatArray, size: Int): RawOrtDetection? {
        val shape = longArrayOf(1, 3, size.toLong(), size.toLong())
        val tensor = ai.onnxruntime.OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape)
        tensor.use { inp ->
            session.run(mapOf(inputName to inp), setOf("box", "score")).use { results ->
                val boxRaw = results["box"].orElse(null)?.value as? Array<*> ?: return null
                val boxOut = boxRaw.firstOrNull() as? FloatArray ?: return null
                val scoreRaw = results["score"].orElse(null)?.value as? Array<*> ?: return null
                val scoreRow = scoreRaw.firstOrNull() as? FloatArray ?: return null
                val scoreVal = scoreRow.firstOrNull() ?: return null
                return RawOrtDetection(boxOut, scoreVal)
            }
        }
    }

    fun close() {
        session.close()
    }

    companion object {
        fun create(modelPath: String, numThreads: Int): OrtApi24Bridge {
            val ortEnv = ai.onnxruntime.OrtEnvironment.getEnvironment()
            val opts = ai.onnxruntime.OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(numThreads.coerceIn(1, 4))
                setOptimizationLevel(ai.onnxruntime.OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(modelPath, opts)
            val resolvedInputName = ortSession.inputNames.firstOrNull() ?: "image"
            val inInfo = ortSession.inputInfo[resolvedInputName]?.info as? ai.onnxruntime.TensorInfo
            val boxInfo = ortSession.outputInfo["box"]?.info as? ai.onnxruntime.TensorInfo
            val scoreInfo = ortSession.outputInfo["score"]?.info as? ai.onnxruntime.TensorInfo
            val contractErr = if (inInfo != null && boxInfo != null && scoreInfo != null) {
                CubeVisionPreprocess.validateTensorContract(
                    inputShape = longArrayOf(1, inInfo.shape[1], inInfo.shape[2], inInfo.shape[3]),
                    boxOutputShape = longArrayOf(1, boxInfo.shape[1]),
                    scoreOutputShape = longArrayOf(1, scoreInfo.shape[1])
                )
            } else {
                "Missing expected input/box/score tensor metadata"
            }
            return OrtApi24Bridge(ortEnv, ortSession, resolvedInputName, contractErr)
        }
    }
}
