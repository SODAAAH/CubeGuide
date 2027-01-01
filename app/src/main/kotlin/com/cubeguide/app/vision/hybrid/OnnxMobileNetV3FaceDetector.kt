package com.cubeguide.app.vision.hybrid

import android.content.Context
import android.os.Build
import android.util.Log
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.Pt2D
import java.io.File
import java.nio.FloatBuffer
import kotlin.math.min

/**
 * Pure-Kotlin input tensor preprocessor & contract verifier for CubeGuide's custom
 * MobileNetV3-Small 4-corner face keypoint ONNX model (`[1, 320, 320, 3]` FLOAT32 RGB
 * in raw `[0..255]` range -> `[1, 4, 11]` FLOAT32 face slots).
 *
 * Preprocessing contract:
 *  - Input values remain in raw `[0.0, 255.0]` RGB order because the exported model graph
 *    contains the single `norm_minus1_1` Rescaling(1/127.5, -1.0) layer (`include_preprocessing=false`).
 *  - Zero duplicate normalization is ever applied in Kotlin.
 */
object MobileNetV3OnnxPreprocess {

    fun validateTensorContract(inputShape: LongArray, outputShape: LongArray): String? {
        if (inputShape.size != 4) {
            return "Expected rank-4 NHWC input [B,S,S,3], got ${inputShape.contentToString()}"
        }
        val h = inputShape[1]
        val w = inputShape[2]
        val c = inputShape[3]
        if (h != w || h !in 160L..512L || c != 3L) {
            return "Invalid NHWC input shape ${inputShape.contentToString()}; expected [B,S,S,3] with S in 160..512"
        }
        if (outputShape.size != 3 || outputShape[1] !in 1L..8L || outputShape[2] != MobileNetV3KeypointDecoder.STRIDE.toLong()) {
            return "Invalid output shape ${outputShape.contentToString()}; expected [B,slots,${MobileNetV3KeypointDecoder.STRIDE}]"
        }
        return null
    }

    /**
     * Bilinear-resizes RGB bytes from [frame] into caller-owned NHWC float32 buffer [dst]
     * in raw `[0f, 255f]` range (matches PIL `Image.BILINEAR` used during training).
     */
    fun fillResizedRgbFloatNhwc(
        frame: PatchRgb,
        targetSize: Int,
        dst: FloatArray,
        lutX0: IntArray,
        lutX1: IntArray,
        lutFx: FloatArray
    ) {
        val needed = targetSize * targetSize * 3
        require(dst.size >= needed) { "dst must have at least $needed floats" }
        val srcW = frame.width
        val srcH = frame.height
        if (srcW <= 0 || srcH <= 0) {
            dst.fill(0f, 0, needed)
            return
        }

        val scaleX = srcW.toFloat() / targetSize.toFloat()
        val scaleY = srcH.toFloat() / targetSize.toFloat()
        for (x in 0 until targetSize) {
            val sx = ((x + 0.5f) * scaleX - 0.5f).coerceIn(0f, (srcW - 1).toFloat())
            val x0 = sx.toInt()
            lutX0[x] = x0
            lutX1[x] = min(srcW - 1, x0 + 1)
            lutFx[x] = sx - x0
        }

        val rgb = frame.rgb
        var outPtr = 0
        for (y in 0 until targetSize) {
            val sy = ((y + 0.5f) * scaleY - 0.5f).coerceIn(0f, (srcH - 1).toFloat())
            val y0 = sy.toInt()
            val y1 = min(srcH - 1, y0 + 1)
            val fy = sy - y0
            val oneMinusFy = 1f - fy
            val row0 = y0 * srcW
            val row1 = y1 * srcW

            for (x in 0 until targetSize) {
                val x0 = lutX0[x]
                val x1 = lutX1[x]
                val fx = lutFx[x]
                val oneMinusFx = 1f - fx

                val w00 = oneMinusFx * oneMinusFy
                val w10 = fx * oneMinusFy
                val w01 = oneMinusFx * fy
                val w11 = fx * fy

                val i00 = (row0 + x0) * 3
                val i10 = (row0 + x1) * 3
                val i01 = (row1 + x0) * 3
                val i11 = (row1 + x1) * 3

                dst[outPtr++] = (rgb[i00].toInt() and 0xFF) * w00 +
                    (rgb[i10].toInt() and 0xFF) * w10 +
                    (rgb[i01].toInt() and 0xFF) * w01 +
                    (rgb[i11].toInt() and 0xFF) * w11

                dst[outPtr++] = (rgb[i00 + 1].toInt() and 0xFF) * w00 +
                    (rgb[i10 + 1].toInt() and 0xFF) * w10 +
                    (rgb[i01 + 1].toInt() and 0xFF) * w01 +
                    (rgb[i11 + 1].toInt() and 0xFF) * w11

                dst[outPtr++] = (rgb[i00 + 2].toInt() and 0xFF) * w00 +
                    (rgb[i10 + 2].toInt() and 0xFF) * w10 +
                    (rgb[i01 + 2].toInt() and 0xFF) * w01 +
                    (rgb[i11 + 2].toInt() and 0xFF) * w11
            }
        }
    }

    /**
     * Crops [roi] from [frame] into a compact RGB patch for ROI-guided MobileNetV3 inference.
     */
    fun cropRgbPatch(frame: PatchRgb, roi: PixelRect): PatchRgb? {
        if (frame.width <= 0 || frame.height <= 0) return null
        val x0 = roi.x.coerceIn(0, frame.width - 1)
        val y0 = roi.y.coerceIn(0, frame.height - 1)
        val x1 = (roi.x + roi.width).coerceIn(x0 + 1, frame.width)
        val y1 = (roi.y + roi.height).coerceIn(y0 + 1, frame.height)
        val cw = x1 - x0
        val ch = y1 - y0
        if (cw < 32 || ch < 32) return null
        val out = ByteArray(cw * ch * 3)
        val src = frame.rgb
        val rowBytes = cw * 3
        val srcStride = frame.width * 3
        for (y in 0 until ch) {
            System.arraycopy(src, (y0 + y) * srcStride + x0 * 3, out, y * rowBytes, rowBytes)
        }
        return PatchRgb(cw, ch, out)
    }

    /**
     * Maps ROI-relative neural face corner detections back into full-frame pixel coordinates.
     */
    fun mapDetectionsFromRoi(
        roiDetections: List<NeuralFaceDetection>,
        roi: PixelRect,
        frameWidth: Int,
        frameHeight: Int
    ): List<NeuralFaceDetection> {
        if (roiDetections.isEmpty()) return emptyList()
        return roiDetections.map { det ->
            det.copy(
                cornersPx = det.cornersPx.map { pt ->
                    Pt2D(
                        x = (pt.x + roi.x).coerceIn(0.0, (frameWidth - 1).toDouble()),
                        y = (pt.y + roi.y).coerceIn(0.0, (frameHeight - 1).toDouble())
                    )
                }
            )
        }
    }
}

/**
 * Diagnostics snapshot exposed safely without overwhelming normal users.
 */
data class NeuralDetectorTelemetry(
    val isLoaded: Boolean,
    val backendLabel: String,
    val modelAssetPath: String,
    val inputSize: Int,
    val totalInferences: Long,
    val lastInferenceMs: Double,
    val lastDetectedFaces: Int,
    val unavailableReason: String?
)

/**
 * Production on-device FP32 MobileNetV3-Small multi-face 4-corner keypoint detector
 * powered by ONNX Runtime (`com.microsoft.onnxruntime:onnxruntime-android`).
 *
 * Guarantees:
 *  - Isolates all `ai.onnxruntime.*` references inside `OrtKeypointApi24Bridge` so API 21-23
 *    devices remain crash-free on Classical OpenCV fallback.
 *  - Loads bundled FP32 model (`assets/models/cubeguide_mbv3_small_320_fp32.onnx`) completely offline.
 *  - Preserves exact `[1, 320, 320, 3] FLOAT32 (0..255) -> [1, 4, 11] FLOAT32` contract.
 *  - Handles missing assets, corrupt files, contract mismatches, and runtime errors safely.
 */
class OnnxMobileNetV3FaceDetector(
    private val context: Context?,
    private val config: NeuralDetectorConfig = NeuralDetectorConfig(
        modelAssetPath = DEFAULT_MODEL_ASSET_PATH
    )
) : NeuralFaceKeypointDetector {

    private val lock = Any()
    private var bridge: OrtKeypointApi24Bridge? = null
    private var loadAttempted = false
    private var activeInputSize: Int = config.inputSize
    private var activeMaxSlots: Int = config.maxFaces
    private var inputScratch = FloatArray(config.inputSize * config.inputSize * 3)
    private var lutX0 = IntArray(config.inputSize)
    private var lutX1 = IntArray(config.inputSize)
    private var lutFx = FloatArray(config.inputSize)
    private var outputFlat = FloatArray(config.maxFaces * MobileNetV3KeypointDecoder.STRIDE)

    @Volatile private var totalInferences: Long = 0L
    @Volatile private var lastInferenceMs: Double = -1.0
    @Volatile private var lastDetectedFaces: Int = 0

    @Volatile
    private var currentStatus = NeuralDetectorStatus(
        isModelLoaded = false,
        backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
        modelAssetPath = config.modelAssetPath,
        inputSize = config.inputSize,
        unavailableReason = if (context == null) "Headless JVM runtime (no Android Context)" else "Not yet loaded"
    )

    override val status: NeuralDetectorStatus get() = currentStatus

    fun telemetry(): NeuralDetectorTelemetry = NeuralDetectorTelemetry(
        isLoaded = currentStatus.isModelLoaded,
        backendLabel = currentStatus.backend.label,
        modelAssetPath = currentStatus.modelAssetPath,
        inputSize = currentStatus.inputSize,
        totalInferences = totalInferences,
        lastInferenceMs = lastInferenceMs,
        lastDetectedFaces = lastDetectedFaces,
        unavailableReason = currentStatus.unavailableReason
    )

    fun ensureLoaded(): Boolean {
        val ctx = context ?: return false
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            currentStatus = NeuralDetectorStatus(
                isModelLoaded = false,
                backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
                modelAssetPath = config.modelAssetPath,
                inputSize = config.inputSize,
                unavailableReason = "API ${Build.VERSION.SDK_INT} < 24 (ONNX Runtime requires API 24+; classical OpenCV active)"
            )
            return false
        }
        synchronized(lock) {
            if (bridge != null) return true
            if (loadAttempted) return false
            loadAttempted = true
            return try {
                val modelFile = copyAssetIfNeeded(ctx, config.modelAssetPath)
                val loaded = OrtKeypointApi24Bridge.create(modelFile.absolutePath, config.numThreads)
                val contractErr = loaded.contractError
                if (contractErr != null) {
                    loaded.close()
                    currentStatus = NeuralDetectorStatus(
                        isModelLoaded = false,
                        backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
                        modelAssetPath = config.modelAssetPath,
                        inputSize = config.inputSize,
                        unavailableReason = "Incompatible MobileNetV3 model contract: $contractErr"
                    )
                    Log.w(TAG, "Rejecting MobileNetV3 ONNX model: $contractErr")
                    return false
                }
                activeInputSize = loaded.inputSize
                activeMaxSlots = loaded.slotCount
                if (inputScratch.size != activeInputSize * activeInputSize * 3) {
                    inputScratch = FloatArray(activeInputSize * activeInputSize * 3)
                    lutX0 = IntArray(activeInputSize)
                    lutX1 = IntArray(activeInputSize)
                    lutFx = FloatArray(activeInputSize)
                }
                if (outputFlat.size != activeMaxSlots * MobileNetV3KeypointDecoder.STRIDE) {
                    outputFlat = FloatArray(activeMaxSlots * MobileNetV3KeypointDecoder.STRIDE)
                }
                bridge = loaded
                currentStatus = NeuralDetectorStatus(
                    isModelLoaded = true,
                    backend = NeuralRuntimeBackend.ONNX_RUNTIME_CPU_FP32,
                    modelAssetPath = config.modelAssetPath,
                    inputSize = activeInputSize,
                    unavailableReason = null
                )
                Log.i(
                    TAG,
                    "Loaded ${config.modelAssetPath} (${modelFile.length()} B, ${activeInputSize}x$activeInputSize, slots=$activeMaxSlots) on ORT CPU (${config.numThreads}T)"
                )
                true
            } catch (t: Throwable) {
                currentStatus = NeuralDetectorStatus(
                    isModelLoaded = false,
                    backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
                    modelAssetPath = config.modelAssetPath,
                    inputSize = config.inputSize,
                    unavailableReason = t.message ?: t.javaClass.simpleName
                )
                Log.w(TAG, "MobileNetV3 keypoint model unavailable; classical OpenCV active: ${t.message}")
                false
            }
        }
    }

    override fun detect(frame: PatchRgb, maxFaces: Int): List<NeuralFaceDetection> {
        if (context == null || Build.VERSION.SDK_INT < Build.VERSION_CODES.N) return emptyList()
        synchronized(lock) {
            if (bridge == null && !loadAttempted) {
                ensureLoaded()
            }
            val active = bridge ?: return emptyList()
            return try {
                val t0 = System.nanoTime()
                MobileNetV3OnnxPreprocess.fillResizedRgbFloatNhwc(
                    frame = frame,
                    targetSize = activeInputSize,
                    dst = inputScratch,
                    lutX0 = lutX0,
                    lutX1 = lutX1,
                    lutFx = lutFx
                )
                val ok = active.run(inputScratch, activeInputSize, outputFlat)
                val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
                lastInferenceMs = elapsedMs
                totalInferences++
                if (!ok) {
                    lastDetectedFaces = 0
                    return emptyList()
                }
                val decoded = MobileNetV3KeypointDecoder.decode(
                    rawOutput = outputFlat,
                    slotCount = activeMaxSlots,
                    frameWidth = frame.width,
                    frameHeight = frame.height,
                    config = config.copy(maxFaces = min(maxFaces, activeMaxSlots))
                )
                lastDetectedFaces = decoded.size
                decoded
            } catch (t: Throwable) {
                Log.w(TAG, "MobileNetV3 inference skipped; classical OpenCV fallback active: ${t.message}")
                emptyList()
            }
        }
    }

    fun detectInRoi(frame: PatchRgb, roi: PixelRect, maxFaces: Int = 3): List<NeuralFaceDetection> {
        val cropped = MobileNetV3OnnxPreprocess.cropRgbPatch(frame, roi) ?: return emptyList()
        val raw = detect(cropped, maxFaces = maxFaces)
        if (raw.isEmpty()) return emptyList()
        val clampedRoi = PixelRect(
            x = roi.x.coerceIn(0, (frame.width - 1).coerceAtLeast(0)),
            y = roi.y.coerceIn(0, (frame.height - 1).coerceAtLeast(0)),
            width = cropped.width,
            height = cropped.height
        )
        return MobileNetV3OnnxPreprocess.mapDetectionsFromRoi(raw, clampedRoi, frame.width, frame.height)
    }

    private fun copyAssetIfNeeded(ctx: Context, assetPath: String): File {
        val assetBytes = ctx.assets.open(assetPath).use { it.readBytes() }
        val outFile = File(ctx.filesDir, "models/${File(assetPath).name}")
        if (outFile.exists() && outFile.length() == assetBytes.size.toLong()) {
            return outFile
        }
        outFile.parentFile?.mkdirs()
        val tmp = File(outFile.parentFile, "${outFile.name}.tmp")
        tmp.writeBytes(assetBytes)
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
            currentStatus = currentStatus.copy(
                isModelLoaded = false,
                backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
                unavailableReason = "Released"
            )
        }
    }

    companion object {
        const val DEFAULT_MODEL_ASSET_PATH = "models/cubeguide_mbv3_small_320_fp32.onnx"
        private const val TAG = "CubeGuideMbV3Onnx"
    }
}

/**
 * Isolated API 24+ ONNX Runtime bridge for MobileNetV3-Small `[1, S, S, 3] -> [1, 4, 11]`.
 */
private class OrtKeypointApi24Bridge private constructor(
    private val env: ai.onnxruntime.OrtEnvironment,
    private val session: ai.onnxruntime.OrtSession,
    private val inputName: String,
    private val outputName: String,
    val inputSize: Int,
    val slotCount: Int,
    val contractError: String?
) {
    fun run(inputData: FloatArray, size: Int, dstFlat: FloatArray): Boolean {
        val shape = longArrayOf(1, size.toLong(), size.toLong(), 3)
        val tensor = ai.onnxruntime.OnnxTensor.createTensor(env, FloatBuffer.wrap(inputData), shape)
        tensor.use { inp ->
            session.run(mapOf(inputName to inp), setOf(outputName)).use { results ->
                val raw = results[outputName].orElse(null)?.value as? Array<*> ?: return false
                val batch0 = raw.firstOrNull() as? Array<*> ?: return false
                var ptr = 0
                for (s in 0 until slotCount) {
                    val row = batch0.getOrNull(s) as? FloatArray ?: return false
                    if (row.size < MobileNetV3KeypointDecoder.STRIDE) return false
                    for (k in 0 until MobileNetV3KeypointDecoder.STRIDE) {
                        dstFlat[ptr++] = row[k]
                    }
                }
                return true
            }
        }
    }

    fun close() {
        session.close()
    }

    companion object {
        fun create(modelPath: String, numThreads: Int): OrtKeypointApi24Bridge {
            val ortEnv = ai.onnxruntime.OrtEnvironment.getEnvironment()
            val opts = ai.onnxruntime.OrtSession.SessionOptions().apply {
                setIntraOpNumThreads(numThreads.coerceIn(1, 4))
                setOptimizationLevel(ai.onnxruntime.OrtSession.SessionOptions.OptLevel.ALL_OPT)
            }
            val ortSession = ortEnv.createSession(modelPath, opts)
            val resolvedIn = ortSession.inputNames.firstOrNull() ?: "rgb_uint8_input"
            val resolvedOut = ortSession.outputNames.firstOrNull { it.contains("face_keypoint_slots") }
                ?: ortSession.outputNames.firstOrNull()
                ?: "face_keypoint_slots"
            val inInfo = ortSession.inputInfo[resolvedIn]?.info as? ai.onnxruntime.TensorInfo
            val outInfo = ortSession.outputInfo[resolvedOut]?.info as? ai.onnxruntime.TensorInfo
            val inShape = inInfo?.shape ?: LongArray(0)
            val outShape = outInfo?.shape ?: LongArray(0)
            val err = MobileNetV3OnnxPreprocess.validateTensorContract(inShape, outShape)
            val resolvedSize = if (inShape.size == 4 && inShape[1] > 0) inShape[1].toInt() else 320
            val resolvedSlots = if (outShape.size == 3 && outShape[1] > 0) outShape[1].toInt() else 4
            return OrtKeypointApi24Bridge(
                env = ortEnv,
                session = ortSession,
                inputName = resolvedIn,
                outputName = resolvedOut,
                inputSize = resolvedSize,
                slotCount = resolvedSlots,
                contractError = err
            )
        }
    }
}
