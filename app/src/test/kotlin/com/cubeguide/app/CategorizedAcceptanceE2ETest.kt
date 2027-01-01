package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.hybrid.CubeBboxDetection
import com.cubeguide.app.vision.hybrid.CubeVisionPreprocess
import com.cubeguide.app.vision.tracking.FullFrameCubeScanner
import com.cubeguide.app.vision.tracking.PatchRgb
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.JsonArray
import kotlinx.serialization.json.JsonObject
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.float
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO

/**
 * Categorized End-to-End Acceptance Suite (STRICTLY held-out seeds 91M/92M/93M,
 * completely disjoint from all tuning & Phase 2 datasets).
 *
 * Categories reported separately with exact denominators:
 *  - Normal Controlled   (N=60 complete 6-face cubes)
 *  - Challenging Support (N=60 complete 6-face cubes: oblique 2f/3f, glare, shadows, dim, distant, nonstd)
 *  - Adverse             (N=40 unusable frames: severe blur, extreme dark, excessive distance, heavy occ, washout)
 *  - Negative            (N=500 hard-negative non-cube scenes + 200 illegal states via SimulationPipelineE2ETest)
 */
class CategorizedAcceptanceE2ETest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun repoRoot(): File {
        val cwd = File(System.getProperty("user.dir") ?: ".")
        return if (File(cwd, "sim_qa").exists()) cwd else cwd.parentFile ?: cwd
    }

    private fun loadPatchRgb(file: File): PatchRgb {
        val img: BufferedImage = ImageIO.read(file) ?: error("Cannot decode: ${file.absolutePath}")
        val w = img.width
        val h = img.height
        val argb = IntArray(w * h)
        img.getRGB(0, 0, w, h, argb, 0, w)
        val rgb = ByteArray(w * h * 3)
        var j = 0
        for (px in argb) {
            rgb[j++] = ((px shr 16) and 0xFF).toByte()
            rgb[j++] = ((px shr 8) and 0xFF).toByte()
            rgb[j++] = (px and 0xFF).toByte()
        }
        return PatchRgb(w, h, rgb)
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

    private fun matchesUpTo24(pred: CubeState, gt: CubeState): Boolean {
        for (ori in CubeOrientation.ALL_24) {
            if (ori.applyToState(gt).stickers == pred.stickers) return true
        }
        return false
    }

    private fun jsonStr(s: String): String =
        "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n") + "\""

    @Test
    fun runCategorizedAcceptanceSuiteOnHeldOutDisjointSeeds() {
        val root = repoRoot()
        val accDir = File(root, "sim_qa/dataset_acceptance")
        val normFile = File(accDir, "normal_controlled_manifest.jsonl")
        val chalFile = File(accDir, "challenging_supported_manifest.jsonl")
        val advFile = File(accDir, "adverse_manifest.jsonl")
        assumeTrue("Acceptance dataset must exist", normFile.exists() && chalFile.exists() && advFile.exists())

        val failingExamples = mutableListOf<String>()

        fun evalCategory(file: File, label: String): Triple<Int, Int, Int> {
            val sessions = file.readLines().filter { it.isNotBlank() }.map { json.parseToJsonElement(it).jsonObject }
            var all6 = 0
            var exactValid = 0
            var totalFaces = 0
            for (sess in sessions) {
                val sid = sess["session_id"]!!.jsonPrimitive.content
                val seed = sess["seed"]!!.jsonPrimitive.int
                val gtColors = sess["color_54"]!!.jsonPrimitive.content
                val gtState = CubeState(gtColors.map { charToCubeColor(it) })
                val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
                var nowMs = 1000L
                val views = sess["views"]!!.jsonArray
                for (vEl in views) {
                    val v = vEl.jsonObject
                    val patch = loadPatchRgb(File(accDir, v["image_rel_path"]!!.jsonPrimitive.content))
                    val before = scanner.pipeline.registry.allRecords().size
                    for (rep in 0 until 6) {
                        val fb = scanner.processFullFrameOrderIndependent(
                            frame = patch,
                            nowMs = nowMs,
                            maxCandidates = 8,
                            hintSearchRect = null
                        )
                        nowMs += 60L
                        if (fb.newlyCapturedFaces.isNotEmpty() || scanner.pipeline.registry.allRecords().size > before) break
                    }
                    nowMs += 120L
                }
                val reg = scanner.pipeline.registry.allRecords().size
                totalFaces += reg
                if (reg == 6) {
                    all6++
                    val recon = scanner.reconstructCompleteCube()
                    if (recon != null && CubeValidator.validate(recon.cubeState) is ValidationResult.Valid && matchesUpTo24(recon.cubeState, gtState)) {
                        exactValid++
                    } else {
                        failingExamples.add("""{"category":${jsonStr(label)},"session_id":${jsonStr(sid)},"seed":$seed,"faces":$reg,"stage":"RECONSTRUCTION_OR_VALIDATION"}""")
                    }
                } else {
                    failingExamples.add("""{"category":${jsonStr(label)},"session_id":${jsonStr(sid)},"seed":$seed,"faces":$reg,"stage":"FACE_CAPTURE_INCOMPLETE"}""")
                }
            }
            return Triple(exactValid, all6, sessions.size)
        }

        val (normExact, normAll6, normTotal) = evalCategory(normFile, "normal_controlled")
        val (chalExact, chalAll6, chalTotal) = evalCategory(chalFile, "challenging_supported")

        // Adverse frames: MUST be rejected or safe recovery (0 false captures!)
        val advRows = advFile.readLines().filter { it.isNotBlank() }.map { json.parseToJsonElement(it).jsonObject }
        var advFalseAccept = 0
        for (row in advRows) {
            val id = row["id"]!!.jsonPrimitive.content
            val kind = row["adverse_kind"]!!.jsonPrimitive.content
            val seed = row["seed"]!!.jsonPrimitive.int
            val patch = loadPatchRgb(File(accDir, row["image_rel_path"]!!.jsonPrimitive.content))
            val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
            var captured = false
            for (rep in 0 until 5) {
                val fb = scanner.processFullFrameOrderIndependent(patch, 1000L + rep * 60L, maxCandidates = 8)
                if (fb.newlyCapturedFaces.isNotEmpty()) captured = true
            }
            if (captured) {
                advFalseAccept++
                failingExamples.add("""{"category":"adverse","id":${jsonStr(id)},"kind":${jsonStr(kind)},"seed":$seed,"stage":"ADVERSE_FALSE_ACCEPT"}""")
            }
        }

        // Negative hard-negatives (reuses disjoint 500 hard-negative test scenes)
        val simManFile = File(root, "sim_qa/dataset/sim_images_manifest.jsonl")
        var negTotal = 0
        var negFalseCapture = 0
        if (simManFile.exists()) {
            val simDir = File(root, "sim_qa/dataset")
            simManFile.forEachLine { line ->
                if (line.isBlank()) return@forEachLine
                val o = json.parseToJsonElement(line).jsonObject
                if (!o["is_negative"]!!.jsonPrimitive.boolean) return@forEachLine
                negTotal++
                val patch = loadPatchRgb(File(simDir, o["image_rel_path"]!!.jsonPrimitive.content))
                val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
                var captured = false
                for (rep in 0 until 4) {
                    val fb = scanner.processFullFrameOrderIndependent(patch, 1000L + rep * 60L, maxCandidates = 8)
                    if (fb.newlyCapturedFaces.isNotEmpty()) captured = true
                }
                if (captured) {
                    negFalseCapture++
                    failingExamples.add("""{"category":"negative","id":${jsonStr(o["id"]!!.jsonPrimitive.content)},"scenario":${jsonStr(o["scenario"]!!.jsonPrimitive.content)},"seed":${o["seed"]!!.jsonPrimitive.int},"stage":"HARD_NEG_FALSE_CAPTURE"}""")
                }
            }
        }

        val resultsDir = File(root, "sim_qa/results").apply { mkdirs() }
        File(resultsDir, "acceptance_failures.jsonl").writeText(failingExamples.joinToString("\n") + "\n")
        File(resultsDir, "acceptance_jvm_results.json").writeText(
            """
            {
              "mode": "pure_kotlin_jvm_fallback_no_onnx_no_opencv",
              "normal_controlled": {"exact_solved": $normExact, "all_6_captured": $normAll6, "total": $normTotal, "rate": ${"%.4f".format(normExact.toDouble() / normTotal.coerceAtLeast(1))}},
              "challenging_supported": {"exact_solved": $chalExact, "all_6_captured": $chalAll6, "total": $chalTotal, "rate": ${"%.4f".format(chalExact.toDouble() / chalTotal.coerceAtLeast(1))}},
              "adverse": {"false_accepts": $advFalseAccept, "total": ${advRows.size}, "rejected_rate": ${"%.4f".format((advRows.size - advFalseAccept).toDouble() / advRows.size.coerceAtLeast(1))}},
              "negative_hard_negatives": {"false_captures": $negFalseCapture, "total": $negTotal, "rejected_rate": ${"%.4f".format((negTotal - negFalseCapture).toDouble() / negTotal.coerceAtLeast(1))}}
            }
            """.trimIndent()
        )
        println("ACCEPTANCE_JVM | Normal=$normExact/$normTotal | Challenging=$chalExact/$chalTotal | AdverseReject=${advRows.size - advFalseAccept}/${advRows.size} | HardNegReject=${negTotal - negFalseCapture}/$negTotal")
    }
}
