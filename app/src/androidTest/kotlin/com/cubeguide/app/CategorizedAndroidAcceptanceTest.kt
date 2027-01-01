package com.cubeguide.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.io.File

/**
 * Categorized Real Android 16 Acceptance Suite (Level 4 — Real APK Binaries):
 * Runs Stage-0 ONNX + Stage-A MobileNetV3-Small FP32 + Stage-B OpenCV 4.12 +
 * Coplanar Multi-Face Lattice + Rust min2phase JNI on strictly held-out seeds:
 *  - Normal Controlled     (N=20 complete 6-face cubes)
 *  - Challenging Supported (N=20 complete 6-face cubes)
 *  - Adverse               (N=20 unusable frames — 0% false accept expected)
 *  - Negative              (N=40 hard-negative non-cube scenes — 0% false capture expected)
 *
 * Reports test-method pass rate separately from per-category workflow success rates!
 */
@RunWith(AndroidJUnit4::class)
class CategorizedAndroidAcceptanceTest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun accRoot(): File {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val internal = File(ctx.filesDir, "sim_qa/acceptance")
        if (File(internal, "normal_controlled_manifest.jsonl").canRead()) return internal
        return File(ctx.getExternalFilesDir(null), "sim_qa/acceptance")
    }

    private fun hnRoot(): File {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val internal = File(ctx.filesDir, "sim_qa")
        if (File(internal, "hard_neg_subset_manifest.jsonl").canRead()) return internal
        return File(ctx.getExternalFilesDir(null), "sim_qa")
    }

    private fun decodeRgbMat(file: File): Mat {
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val bmp = BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: error("Failed to decode: ${file.absolutePath}")
        val w = bmp.width
        val h = bmp.height
        val px = IntArray(w * h)
        bmp.getPixels(px, 0, w, 0, 0, w, h)
        bmp.recycle()
        val rgb = ByteArray(w * h * 3)
        var j = 0
        for (p in px) {
            rgb[j++] = ((p shr 16) and 0xFF).toByte()
            rgb[j++] = ((p shr 8) and 0xFF).toByte()
            rgb[j++] = (p and 0xFF).toByte()
        }
        return Mat(h, w, CvType.CV_8UC3).also { it.put(0, 0, rgb) }
    }

    private fun charToCubeColor(c: Char): CubeColor = when (c) {
        'W', 'U' -> CubeColor.WHITE
        'R' -> CubeColor.RED
        'G', 'F' -> CubeColor.GREEN
        'Y', 'D' -> CubeColor.YELLOW
        'O', 'L' -> CubeColor.ORANGE
        'B' -> CubeColor.BLUE
        else -> error("Unknown color char: $c")
    }

    private fun matchesUpTo24(pred: CubeState, gt: CubeState): CubeOrientation? =
        CubeOrientation.ALL_24.firstOrNull { it.applyToState(gt).stickers == pred.stickers }

    @Test
    fun runCategorizedAndroidAcceptanceWithFullHybridPipeline(): Unit = runBlocking {
        val root = accRoot()
        val normFile = File(root, "normal_controlled_manifest.jsonl")
        val chalFile = File(root, "challenging_supported_manifest.jsonl")
        val advFile = File(root, "adverse_manifest.jsonl")
        assumeTrue("Pushed acceptance dataset must exist on emulator", normFile.exists() && chalFile.exists() && advFile.exists())

        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue(OpenCvInitializer.ensureInitialized())
        val stage0 = OnnxCubeBboxDetector(ctx)
        val mbv3 = OnnxMobileNetV3FaceDetector(ctx)
        assertTrue(stage0.ensureLoaded())
        assertTrue(mbv3.ensureLoaded())
        val profile = DeviceCapabilityManager(ctx).currentProfile
        val solver = CubeSolverRepository()
        solver.warmup()

        val failingIds = mutableListOf<String>()

        suspend fun runSessions(file: File, label: String, limit: Int): Triple<Int, Int, Int> {
            val rows = file.readLines().filter { it.isNotBlank() }.take(limit).map { json.parseToJsonElement(it).jsonObject }
            var totalFaces = 0
            var all6 = 0
            var solvedExact = 0
            for (sess in rows) {
                val sid = sess["session_id"]!!.jsonPrimitive.content
                val gtState = CubeState(sess["color_54"]!!.jsonPrimitive.content.map { charToCubeColor(it) })
                val analyzer = CubeFaceAnalyzer(
                    autoHoldMs = 80L,
                    orderIndependentMode = true,
                    neuralDetector = mbv3,
                    cubeBboxDetector = stage0
                )
                analyzer.updatePreviewViewport(360, 640)
                var tNow = 1000L
                try {
                    val views = sess["views"]!!.jsonArray
                    for (vEl in views) {
                        val mat = decodeRgbMat(File(root, vEl.jsonObject["image_rel_path"]!!.jsonPrimitive.content))
                        try {
                            val before = analyzer.registeredFaces().size
                            for (rep in 0 until 8) {
                                val fb = analyzer.analyzeRgbMat(mat, nowMs = tNow, maxCandidates = 6, runtimeProfile = profile)
                                tNow += 60L
                                if (fb != null && (fb.newlyCapturedFaces.isNotEmpty() || analyzer.registeredFaces().size > before)) break
                            }
                        } finally {
                            mat.release()
                        }
                        tNow += 120L
                    }
                    val reg = analyzer.registeredFaces().size
                    totalFaces += reg
                    if (reg == 6) {
                        all6++
                        val recon = analyzer.reconstructCompleteCube()
                        if (recon != null && CubeValidator.validate(recon.cubeState) is ValidationResult.Valid) {
                            val ori = matchesUpTo24(recon.cubeState, gtState)
                            if (ori != null) {
                                val out = solver.solve(recon.cubeState, SolveMode.FAST_PRACTICAL, 300L, 2)
                                if (out is SolveOutcome.Success && out.verifiedReplay && recon.cubeState.applyMoves(out.moves).isSolved()) {
                                    solvedExact++
                                } else {
                                    failingIds.add("$label/$sid:SOLVER_FAIL")
                                }
                            } else {
                                failingIds.add("$label/$sid:RECON_MISMATCH")
                            }
                        } else {
                            failingIds.add("$label/$sid:INVALID_RECON")
                        }
                    } else {
                        failingIds.add("$label/$sid:FACES_$reg/6")
                    }
                } finally {
                    analyzer.release()
                }
            }
            Log.i("CubeGuideAcc", "$label: solvedExact=$solvedExact/${rows.size} all6=$all6/${rows.size} faces=$totalFaces/${rows.size * 6}")
            return Triple(solvedExact, all6, rows.size)
        }

        val (normOk, normAll6, normN) = runSessions(normFile, "normal_controlled", 20)
        val (chalOk, chalAll6, chalN) = runSessions(chalFile, "challenging_supported", 20)

        // Adverse frames (first 20 covering all 5 adverse kinds)
        val advRows = advFile.readLines().filter { it.isNotBlank() }.take(20).map { json.parseToJsonElement(it).jsonObject }
        var advFalseAccept = 0
        for (row in advRows) {
            val mat = decodeRgbMat(File(root, row["image_rel_path"]!!.jsonPrimitive.content))
            val analyzer = CubeFaceAnalyzer(autoHoldMs = 80L, orderIndependentMode = true, neuralDetector = mbv3, cubeBboxDetector = stage0)
            analyzer.updatePreviewViewport(360, 640)
            try {
                var captured = false
                for (rep in 0 until 5) {
                    val fb = analyzer.analyzeRgbMat(mat, nowMs = 1000L + rep * 60L, maxCandidates = 6, runtimeProfile = profile)
                    if (fb != null && fb.newlyCapturedFaces.isNotEmpty()) captured = true
                }
                if (captured) {
                    advFalseAccept++
                    failingIds.add("adverse/${row["id"]!!.jsonPrimitive.content}_${row["adverse_kind"]!!.jsonPrimitive.content}:FALSE_ACCEPT")
                }
            } finally {
                mat.release(); analyzer.release()
            }
        }

        // Negative hard negatives (40 scenes)
        val hRoot = hnRoot()
        val hnFile = File(hRoot, "hard_neg_subset_manifest.jsonl")
        var hnTotal = 0
        var hnFalseCapture = 0
        if (hnFile.exists()) {
            val hnRows = hnFile.readLines().filter { it.isNotBlank() }.map { json.parseToJsonElement(it).jsonObject }
            for (row in hnRows) {
                hnTotal++
                val mat = decodeRgbMat(File(hRoot, row["image_rel_path"]!!.jsonPrimitive.content))
                val analyzer = CubeFaceAnalyzer(autoHoldMs = 80L, orderIndependentMode = true, neuralDetector = mbv3, cubeBboxDetector = stage0)
                analyzer.updatePreviewViewport(360, 640)
                try {
                    var captured = false
                    for (rep in 0 until 4) {
                        val fb = analyzer.analyzeRgbMat(mat, nowMs = 1000L + rep * 60L, maxCandidates = 6, runtimeProfile = profile)
                        if (fb != null && fb.newlyCapturedFaces.isNotEmpty()) captured = true
                    }
                    if (captured) {
                        hnFalseCapture++
                        failingIds.add("negative/${row["id"]?.jsonPrimitive?.content ?: hnTotal}:FALSE_CAPTURE")
                    }
                } finally {
                    mat.release(); analyzer.release()
                }
            }
        }

        val tel = mbv3.telemetry()
        stage0.release()
        mbv3.release()

        val outFile = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "acceptance_android_results.json")
        outFile.writeText(
            """
            {
              "device_model": "${android.os.Build.MODEL}",
              "sdk_int": ${android.os.Build.VERSION.SDK_INT},
              "mbv3_total_inferences": ${tel.totalInferences},
              "mbv3_last_ms": ${"%.2f".format(tel.lastInferenceMs)},
              "normal_controlled": {"exact_solved": $normOk, "all_6": $normAll6, "total": $normN, "rate": ${"%.4f".format(normOk.toDouble() / normN.coerceAtLeast(1))}},
              "challenging_supported": {"exact_solved": $chalOk, "all_6": $chalAll6, "total": $chalN, "rate": ${"%.4f".format(chalOk.toDouble() / chalN.coerceAtLeast(1))}},
              "adverse": {"false_accepts": $advFalseAccept, "total": ${advRows.size}, "rejected_rate": ${"%.4f".format((advRows.size - advFalseAccept).toDouble() / advRows.size.coerceAtLeast(1))}},
              "negative_hard_negatives": {"false_captures": $hnFalseCapture, "total": $hnTotal, "rejected_rate": ${"%.4f".format((hnTotal - hnFalseCapture).toDouble() / hnTotal.coerceAtLeast(1))}},
              "failing_ids": [${failingIds.joinToString(",") { "\"$it\"" }}]
            }
            """.trimIndent()
        )
        Log.i("CubeGuideAcc", outFile.readText())
        Unit
    }
}
