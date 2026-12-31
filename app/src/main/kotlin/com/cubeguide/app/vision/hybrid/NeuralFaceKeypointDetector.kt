package com.cubeguide.app.vision.hybrid

import android.content.Context
import android.os.Build
import android.util.Log
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import java.io.FileInputStream
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.MappedByteBuffer
import java.nio.channels.FileChannel
import kotlin.math.max
import kotlin.math.min

/**
 * Single visible Rubik's Cube face detection returned by a neural MobileNetV3-Small
 * face + 4-corner landmark detector (Stage A of the Hybrid AI + CV architecture).
 */
data class NeuralFaceDetection(
    val cornersPx: List<Pt2D>,      // 4 ordered clockwise corners [TL, TR, BR, BL] in analysis image coordinates
    val faceConfidence: Float,      // 0f..1f probability that this region is a Rubik's Cube face
    val occlusionScore: Float,      // 0f..1f estimated occlusion ratio (0 = fully visible, 1 = heavily occluded)
    val landmarkConfidence: Float   // 0f..1f corner localization certainty
)

enum class NeuralRuntimeBackend(val label: String) {
    CLASSICAL_FALLBACK("Classical Multi-Cue OpenCV"),
    ONNX_RUNTIME_CPU_FP32("ONNX Runtime FP32 (MobileNetV3-Small)"),
    LITERT_CPU_XNNPACK("LiteRT INT8 (CPU XNNPACK)"),
    LITERT_GPU_DELEGATE("LiteRT INT8 (GPU Delegate)")
}

data class NeuralDetectorConfig(
    val inputSize: Int = 320,
    val maxFaces: Int = 4,
    val minFaceConfidence: Float = 0.55f,
    val maxAllowedOcclusion: Float = 0.45f,
    val nmsIouThreshold: Float = 0.45f,
    val numThreads: Int = 2,
    val preferGpuDelegate: Boolean = true,
    val modelAssetPath: String = "models/cubeguide_mbv3_small_320_int8.tflite"
)

data class NeuralDetectorStatus(
    val isModelLoaded: Boolean,
    val backend: NeuralRuntimeBackend,
    val modelAssetPath: String,
    val inputSize: Int,
    val unavailableReason: String?
)

/**
 * Pluggable contract for Stage A on-device AI Rubik's Cube face + 4-corner keypoint detection.
 * Always pairs with Stage B deterministic OpenCV geometric rectification & 3x3 validation.
 */
interface NeuralFaceKeypointDetector {
    val status: NeuralDetectorStatus
    fun detect(frame: PatchRgb, maxFaces: Int = 3): List<NeuralFaceDetection>
    fun release()
}

/**
 * Pure-Kotlin MobileNetV3-Small multi-face keypoint tensor decoder.
 *
 * Output tensor layout: `[1, maxSlots, 11]` floats (dequantized from INT8 or FP32 head):
 *   slot[0] = facePresenceProb (0..1)
 *   slot[1] = occlusionProb    (0..1, higher = more occluded)
 *   slot[2] = landmarkConf     (0..1)
 *   slot[3..10] = [x0, y0, x1, y1, x2, y2, x3, y3] normalized corner coordinates in [0, 1]
 *
 * Applies strict confidence gating, occlusion rejection, geometric convexity check,
 * clockwise corner ordering, and quad-IoU NMS before passing candidates to OpenCV Stage B.
 */
object MobileNetV3KeypointDecoder {
    const val STRIDE = 11

    /**
     * Validates that a loaded LiteRT model matches the exact CubeGuide input/output contract:
     *  - inputShape: `[1, S, S, 3]` where `S` is in `160..512`
     *  - outputShape: `[1, slots, 11]` where `slots` is in `1..8`
     * Returns `null` when valid, or a descriptive error string when incompatible.
     */
    fun validateTensorContract(inputShape: IntArray, outputShape: IntArray): String? {
        if (inputShape.size != 4) {
            return "Expected input rank 4 [1,S,S,3], got ${inputShape.contentToString()}"
        }
        if (inputShape[0] != 1 || inputShape[1] != inputShape[2] || inputShape[1] !in 160..512 || inputShape[3] != 3) {
            return "Invalid input shape ${inputShape.contentToString()}; expected [1, S, S, 3] with S in 160..512"
        }
        if (outputShape.size != 3) {
            return "Expected output rank 3 [1,slots,$STRIDE], got ${outputShape.contentToString()}"
        }
        if (outputShape[0] != 1 || outputShape[1] !in 1..8 || outputShape[2] != STRIDE) {
            return "Invalid output shape ${outputShape.contentToString()}; expected [1, slots, $STRIDE] with slots in 1..8"
        }
        return null
    }

    fun decode(
        rawOutput: FloatArray,
        slotCount: Int,
        frameWidth: Int,
        frameHeight: Int,
        config: NeuralDetectorConfig = NeuralDetectorConfig()
    ): List<NeuralFaceDetection> {
        if (frameWidth <= 0 || frameHeight <= 0 || rawOutput.size < slotCount * STRIDE) return emptyList()
        val candidates = ArrayList<NeuralFaceDetection>(slotCount)

        for (i in 0 until slotCount) {
            val base = i * STRIDE
            val faceConf = rawOutput[base]
            val occScore = rawOutput[base + 1]
            val lmConf = rawOutput[base + 2]

            if (!faceConf.isFinite() || faceConf < config.minFaceConfidence) continue
            if (!occScore.isFinite() || occScore > config.maxAllowedOcclusion) continue
            if (!lmConf.isFinite() || lmConf < 0.35f) continue

            val rawPts = listOf(
                Pt2D((rawOutput[base + 3].coerceIn(0f, 1f) * frameWidth).toDouble(), (rawOutput[base + 4].coerceIn(0f, 1f) * frameHeight).toDouble()),
                Pt2D((rawOutput[base + 5].coerceIn(0f, 1f) * frameWidth).toDouble(), (rawOutput[base + 6].coerceIn(0f, 1f) * frameHeight).toDouble()),
                Pt2D((rawOutput[base + 7].coerceIn(0f, 1f) * frameWidth).toDouble(), (rawOutput[base + 8].coerceIn(0f, 1f) * frameHeight).toDouble()),
                Pt2D((rawOutput[base + 9].coerceIn(0f, 1f) * frameWidth).toDouble(), (rawOutput[base + 10].coerceIn(0f, 1f) * frameHeight).toDouble())
            )
            val ordered = ProjectiveTransform.orderQuadClockwise(rawPts)
            if (!ProjectiveTransform.isStrictlyConvexQuad(ordered)) continue
            val avgSide = ProjectiveTransform.averageSideLength(ordered)
            if (avgSide < 32.0) continue

            candidates.add(
                NeuralFaceDetection(
                    cornersPx = ordered,
                    faceConfidence = faceConf.coerceIn(0f, 1f),
                    occlusionScore = occScore.coerceIn(0f, 1f),
                    landmarkConfidence = lmConf.coerceIn(0f, 1f)
                )
            )
        }

        // Greedy quad-IoU NMS keeping highest-confidence distinct visible cube faces
        candidates.sortByDescending { it.faceConfidence * it.landmarkConfidence }
        val kept = ArrayList<NeuralFaceDetection>(config.maxFaces)
        for (cand in candidates) {
            if (kept.size >= config.maxFaces) break
            val overlapsExisting = kept.any { prev ->
                ProjectiveTransform.quadBoundsOverlapRatio(cand.cornersPx, prev.cornersPx) > config.nmsIouThreshold
            }
            if (!overlapsExisting) {
                kept.add(cand)
            }
        }
        return kept
    }

    /**
     * Quantizes a resized RGB camera patch into a reusable INT8 / UINT8 ByteBuffer (`[1, S, S, 3]`)
     * using zero per-frame heap allocations.
     */
    fun fillResizedRgbBuffer(
        frame: PatchRgb,
        targetSize: Int,
        dstBuffer: ByteBuffer
    ) {
        dstBuffer.clear()
        val srcW = frame.width
        val srcH = frame.height
        val scaleX = srcW.toDouble() / targetSize.toDouble()
        val scaleY = srcH.toDouble() / targetSize.toDouble()
        for (y in 0 until targetSize) {
            val sy = min(srcH - 1, (y * scaleY).toInt())
            val rowOff = sy * srcW
            for (x in 0 until targetSize) {
                val sx = min(srcW - 1, (x * scaleX).toInt())
                val pIdx = (rowOff + sx) * 3
                dstBuffer.put(frame.rgb[pIdx])
                dstBuffer.put(frame.rgb[pIdx + 1])
                dstBuffer.put(frame.rgb[pIdx + 2])
            }
        }
        dstBuffer.rewind()
    }
}

/**
 * LiteRT-ready on-device INT8 MobileNetV3-Small face + 4-corner keypoint detector host.
 *
 * Design & honesty guarantees:
 *  - Preserves Android 5.0 (API 21) & ARMv7 universal compatibility: never hard-crashes when
 *    LiteRT (API 24+) is absent or when physically validated model weights are not yet bundled.
 *  - Never substitutes an off-the-shelf COCO detector; only activates if the custom-trained
 *    Rubik's Cube 4-corner keypoint model (`assets/models/cubeguide_mbv3_small_320_int8.tflite`)
 *    is physically bundled AND LiteRT Interpreter is present at runtime.
 *  - Attempts GPU delegate acceleration first when enabled, with automatic dependable CPU XNNPACK
 *    fallback, and cleanly falls back to Classical Multi-Cue OpenCV whenever unavailable.
 */
class LiteRtMobileNetV3FaceDetector(
    context: Context?,
    private val config: NeuralDetectorConfig = NeuralDetectorConfig()
) : NeuralFaceKeypointDetector {

    private var interpreterInstance: Any? = null
    private var gpuDelegateInstance: Any? = null
    private var runMethod: java.lang.reflect.Method? = null
    private var closeMethod: java.lang.reflect.Method? = null
    private var activeInputSize: Int = config.inputSize
    private var activeMaxFaces: Int = config.maxFaces
    private var inputBuffer: ByteBuffer = ByteBuffer.allocateDirect(config.inputSize * config.inputSize * 3)
        .order(ByteOrder.nativeOrder())
    private var outputFlat: FloatArray = FloatArray(config.maxFaces * MobileNetV3KeypointDecoder.STRIDE)
    private var outputBatch: Array<Array<FloatArray>> = Array(1) {
        Array(config.maxFaces) { FloatArray(MobileNetV3KeypointDecoder.STRIDE) }
    }

    override var status: NeuralDetectorStatus = NeuralDetectorStatus(
        isModelLoaded = false,
        backend = NeuralRuntimeBackend.CLASSICAL_FALLBACK,
        modelAssetPath = config.modelAssetPath,
        inputSize = config.inputSize,
        unavailableReason = "Not initialized"
    )
        private set

    init {
        if (context != null) {
            tryInitialize(context)
        } else {
            status = status.copy(unavailableReason = "Headless JVM runtime (no Android Context)")
        }
    }

    private fun tryInitialize(context: Context) {
        if (Build.VERSION.SDK_INT < Build.VERSION_CODES.N) {
            status = status.copy(unavailableReason = "API ${Build.VERSION.SDK_INT} < 24 (LiteRT requires API 24+; classical OpenCV active)")
            return
        }

        val mappedModel: MappedByteBuffer = loadModelAssetOrNull(context, config.modelAssetPath)
            ?: run {
                status = status.copy(
                    unavailableReason = "Custom trained weights '${config.modelAssetPath}' not bundled yet — classical OpenCV active"
                )
                return
            }

        // Load LiteRT / TFLite Interpreter cleanly without hard-breaking minSdk 21 builds
        val interpClass = tryLoadClass("org.tensorflow.lite.Interpreter")
        val optionsClass = tryLoadClass("org.tensorflow.lite.Interpreter\$Options")
        if (interpClass == null || optionsClass == null) {
            status = status.copy(unavailableReason = "LiteRT runtime artifact not linked — classical OpenCV active")
            return
        }

        try {
            val options = optionsClass.getDeclaredConstructor().newInstance()
            optionsClass.getMethod("setNumThreads", Int::class.javaPrimitiveType)
                .invoke(options, config.numThreads.coerceIn(1, 4))

            var activeBackend = NeuralRuntimeBackend.LITERT_CPU_XNNPACK
            if (config.preferGpuDelegate) {
                val gpu = tryAttachGpuDelegate(optionsClass, options)
                if (gpu != null) {
                    gpuDelegateInstance = gpu
                    activeBackend = NeuralRuntimeBackend.LITERT_GPU_DELEGATE
                }
            }

            val ctor = interpClass.getConstructor(ByteBuffer::class.java, optionsClass)
            val interp = try {
                ctor.newInstance(mappedModel, options)
            } catch (gpuFailure: Throwable) {
                // Dependable automatic CPU XNNPACK fallback if OEM GPU delegate fails compilation
                Log.w(TAG, "LiteRT GPU delegate failed; falling back cleanly to CPU XNNPACK", gpuFailure)
                releaseGpuDelegate()
                val cpuOptions = optionsClass.getDeclaredConstructor().newInstance()
                optionsClass.getMethod("setNumThreads", Int::class.javaPrimitiveType)
                    .invoke(cpuOptions, config.numThreads.coerceIn(1, 4))
                activeBackend = NeuralRuntimeBackend.LITERT_CPU_XNNPACK
                ctor.newInstance(mappedModel, cpuOptions)
            }

            interpreterInstance = interp
            runMethod = interpClass.getMethod("run", Any::class.java, Any::class.java)
            closeMethod = interpClass.getMethod("close")

            // Verify actual model tensor shapes dynamically so MID (256) vs HIGH (320) never mismatches
            val getInputTensor = interpClass.getMethod("getInputTensor", Int::class.javaPrimitiveType)
            val getOutputTensor = interpClass.getMethod("getOutputTensor", Int::class.javaPrimitiveType)
            val inTensor = getInputTensor.invoke(interp, 0)
            val outTensor = getOutputTensor.invoke(interp, 0)
            val inShape = inTensor.javaClass.getMethod("shape").invoke(inTensor) as IntArray
            val outShape = outTensor.javaClass.getMethod("shape").invoke(outTensor) as IntArray
            val contractError = MobileNetV3KeypointDecoder.validateTensorContract(inShape, outShape)
            if (contractError != null) {
                Log.e(TAG, "Rejecting incompatible LiteRT model: $contractError")
                release()
                status = status.copy(unavailableReason = "Incompatible model contract: $contractError")
                return
            }
            activeInputSize = inShape[1]
            activeMaxFaces = outShape[1]
            if (inputBuffer.capacity() != activeInputSize * activeInputSize * 3) {
                inputBuffer = ByteBuffer.allocateDirect(activeInputSize * activeInputSize * 3)
                    .order(ByteOrder.nativeOrder())
            }
            if (outputFlat.size != activeMaxFaces * MobileNetV3KeypointDecoder.STRIDE) {
                outputFlat = FloatArray(activeMaxFaces * MobileNetV3KeypointDecoder.STRIDE)
                outputBatch = Array(1) { Array(activeMaxFaces) { FloatArray(MobileNetV3KeypointDecoder.STRIDE) } }
            }

            status = NeuralDetectorStatus(
                isModelLoaded = true,
                backend = activeBackend,
                modelAssetPath = config.modelAssetPath,
                inputSize = activeInputSize,
                unavailableReason = null
            )
            Log.i(TAG, "Loaded custom MobileNetV3-Small INT8 detector (${activeInputSize}x${activeInputSize}, slots=$activeMaxFaces) via ${activeBackend.label}")
        } catch (t: Throwable) {
            Log.w(TAG, "LiteRT initialization failed; retaining classical OpenCV fallback", t)
            release()
            status = status.copy(unavailableReason = "LiteRT init error: ${t.message}")
        }
    }

    override fun detect(frame: PatchRgb, maxFaces: Int): List<NeuralFaceDetection> {
        val interp = interpreterInstance ?: return emptyList()
        val run = runMethod ?: return emptyList()
        return try {
            MobileNetV3KeypointDecoder.fillResizedRgbBuffer(frame, activeInputSize, inputBuffer)
            run.invoke(interp, inputBuffer, outputBatch)
            var ptr = 0
            for (slot in 0 until activeMaxFaces) {
                val row = outputBatch[0][slot]
                for (k in 0 until MobileNetV3KeypointDecoder.STRIDE) {
                    outputFlat[ptr++] = row[k]
                }
            }
            MobileNetV3KeypointDecoder.decode(
                rawOutput = outputFlat,
                slotCount = activeMaxFaces,
                frameWidth = frame.width,
                frameHeight = frame.height,
                config = config.copy(maxFaces = min(maxFaces, activeMaxFaces))
            )
        } catch (t: Throwable) {
            Log.w(TAG, "Neural inference pass skipped; classical fallback active", t)
            emptyList()
        }
    }

    override fun release() {
        try {
            interpreterInstance?.let { closeMethod?.invoke(it) }
        } catch (_: Throwable) {
        }
        interpreterInstance = null
        releaseGpuDelegate()
    }

    private fun releaseGpuDelegate() {
        try {
            gpuDelegateInstance?.let { g ->
                g.javaClass.getMethod("close").invoke(g)
            }
        } catch (_: Throwable) {
        }
        gpuDelegateInstance = null
    }

    private fun tryAttachGpuDelegate(optionsClass: Class<*>, options: Any): Any? {
        return try {
            val delegateInterface = tryLoadClass("org.tensorflow.lite.Delegate") ?: return null
            val gpuClass = tryLoadClass("org.tensorflow.lite.gpu.GpuDelegate") ?: return null
            val gpu = gpuClass.getDeclaredConstructor().newInstance()
            optionsClass.getMethod("addDelegate", delegateInterface).invoke(options, gpu)
            gpu
        } catch (_: Throwable) {
            null
        }
    }

    private fun loadModelAssetOrNull(context: Context, assetPath: String): MappedByteBuffer? {
        return try {
            context.assets.openFd(assetPath).use { afd ->
                FileInputStream(afd.fileDescriptor).channel.use { fc ->
                    fc.map(FileChannel.MapMode.READ_ONLY, afd.startOffset, afd.declaredLength)
                }
            }
        } catch (_: Throwable) {
            null
        }
    }

    private fun tryLoadClass(name: String): Class<*>? = try {
        Class.forName(name)
    } catch (_: Throwable) {
        null
    }

    companion object {
        private const val TAG = "CubeGuideNeural"
    }
}
