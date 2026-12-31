package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.hybrid.CubeBboxDetection
import com.cubeguide.app.vision.hybrid.CubeVisionPreprocess
import com.cubeguide.app.vision.tracking.FullFrameCubeScanner
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.Pt2D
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
import org.junit.Assert.assertEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import java.awt.image.BufferedImage
import java.io.File
import javax.imageio.ImageIO
import kotlin.math.hypot
import kotlin.math.min

/**
 * Full Automated Simulation QA Suite exercising CubeGuide's ACTUAL production Kotlin code:
 *  - Phase 1 & 5 cross-language verification of 1,200 legal + 200 illegal states & Rust solutions
 *  - Phase 4 full vision pipeline evaluation on 1,300 held-out 3D test cubes + 500 hard negatives
 *  - Phase 6 complete 500-cube 6-face scan -> reconstruct -> validate -> Rust solve -> replay E2E
 *
 * Skips gracefully via JUnit Assume if `sim_qa/dataset` has not been generated locally (CI-safe).
 */
class SimulationPipelineE2ETest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun repoRoot(): File {
        val cwd = File(System.getProperty("user.dir") ?: ".")
        return if (File(cwd, "sim_qa").exists()) cwd else cwd.parentFile ?: cwd
    }

    private fun loadPatchRgb(file: File): PatchRgb {
        val img: BufferedImage = ImageIO.read(file)
            ?: error("Failed to decode image: ${file.absolutePath}")
        val w = img.width
        val h = img.height
        val argb = IntArray(w * h)
        img.getRGB(0, 0, w, h, argb, 0, w)
        val rgb = ByteArray(w * h * 3)
        var j = 0
        for (i in argb.indices) {
            val px = argb[i]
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

    private fun rotate3x3Cw(tiles: List<CubeColor?>): List<CubeColor?> = listOf(
        tiles[6], tiles[3], tiles[0],
        tiles[7], tiles[4], tiles[1],
        tiles[8], tiles[5], tiles[2]
    )

    private fun bestRotationStickerMatch(pred: List<CubeColor?>, gt: List<CubeColor>): Pair<Int, Int> {
        var cur = pred
        var best = -1
        var rot0 = 0
        for (r in 0 until 4) {
            val m = (0 until 9).count { cur[it] == gt[it] }
            if (r == 0) rot0 = m
            if (m > best) best = m
            cur = rotate3x3Cw(cur)
        }
        return best to rot0
    }

    private fun cornerErrorPx(pred: List<Pt2D>, gt: List<Pt2D>): Double {
        if (pred.size != 4 || gt.size != 4) return Double.POSITIVE_INFINITY
        var best = Double.POSITIVE_INFINITY
        for (shift in 0 until 4) {
            var sumFwd = 0.0
            var sumRev = 0.0
            for (i in 0 until 4) {
                val g = gt[(i + shift) % 4]
                sumFwd += hypot(pred[i].x - g.x, pred[i].y - g.y)
                val gRev = gt[(4 - i + shift) % 4]
                sumRev += hypot(pred[i].x - gRev.x, pred[i].y - gRev.y)
            }
            best = min(best, min(sumFwd, sumRev) / 4.0)
        }
        return best
    }

    private fun matchesUpTo24Orientations(pred: CubeState, gt: CubeState): CubeOrientation? {
        for (ori in CubeOrientation.ALL_24) {
            if (ori.applyToState(gt).stickers == pred.stickers) return ori
        }
        return null
    }

    private fun jsonStr(s: String): String =
        "\"" + s.replace("\\", "\\\\").replace("\"", "\\\"").replace("\n", "\\n") + "\""

    @Test
    fun phase1And5CrossVerifyAll1200LegalStates200IllegalStatesAndRustSolutionsInKotlin() {
        val root = repoRoot()
        val tsvFile = File(root, "sim_qa/dataset/cube_states.tsv")
        val solFile = File(root, "sim_qa/results/solver_solutions.tsv")
        assumeTrue("sim_qa/dataset/cube_states.tsv must exist", tsvFile.exists() && solFile.exists())

        val solutionsById = HashMap<String, Pair<String, String>>()
        solFile.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val cols = line.split('\t')
            if (cols.size >= 6) {
                solutionsById[cols[0]] = cols[1] to cols[5]
            }
        }

        var validChecked = 0
        var kotlinScrambleParityOk = 0
        var kotlinScrambleParityTotal = 0
        var kotlinRustReplayOk = 0
        var invalidChecked = 0
        var invalidRejected = 0

        tsvFile.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val cols = line.split('\t')
            val id = cols[0]
            val isValid = cols[1] == "1"
            val category = cols[2]
            val canonical = cols[3]
            val scramble = cols.getOrNull(4).orEmpty()
            val oriId = cols.getOrNull(5)?.toIntOrNull() ?: 0
            val color54 = cols.getOrNull(6).orEmpty()

            if (isValid) {
                validChecked++
                val state = CubeState.fromCanonicalFaceletString(canonical)
                assertNotNull("Failed to parse canonical state for $id", state)
                val valRes = CubeValidator.validate(state!!)
                assertTrue("CubeValidator rejected legal state $id ($category): $valRes", valRes is ValidationResult.Valid)

                // Verify color_54 -> toCanonicalFaceletString() dynamic center mapping!
                if (color54.length == 54) {
                    val colState = CubeState(color54.map { charToCubeColor(it) })
                    assertEquals("Dynamic center canonicalization mismatch for $id", canonical, colState.toCanonicalFaceletString())
                }

                // Verify Python scramble algebra matches Kotlin CubeState.applyMoves bit-for-bit!
                if (oriId == 0 && category != "nonstandard_scheme") {
                    kotlinScrambleParityTotal++
                    val kotlinScrambled = if (scramble.isBlank()) CubeState.SOLVED else CubeState.SOLVED.applyMoves(scramble)
                    assertEquals("Kotlin vs Python scramble mismatch on $id ($scramble)", canonical, kotlinScrambled.toCanonicalFaceletString())
                    kotlinScrambleParityOk++
                }

                // Independently replay REAL Rust solution in Kotlin CubeState!
                val solPair = solutionsById[id]
                assertNotNull("Missing Rust solution for $id", solPair)
                val rustMoves = CubeMove.parseSequence(solPair!!.second)
                val solved = state.applyMoves(rustMoves)
                assertTrue("Kotlin replay of Rust solution failed on $id: moves=${solPair.second}", solved.isSolved())
                kotlinRustReplayOk++
            } else {
                invalidChecked++
                val parsed = CubeState.fromCanonicalFaceletString(canonical)
                val rejected = parsed == null || CubeValidator.validate(parsed) is ValidationResult.Invalid
                assertTrue("Kotlin CubeValidator failed to reject invalid state $id ($category)", rejected)
                invalidRejected++
            }
        }

        assertEquals(1200, validChecked)
        assertEquals(1200, kotlinRustReplayOk)
        assertEquals(kotlinScrambleParityTotal, kotlinScrambleParityOk)
        assertEquals(200, invalidChecked)
        assertEquals(200, invalidRejected)

        val outFile = File(root, "sim_qa/results/kotlin_cross_verify_summary.json")
        outFile.parentFile?.mkdirs()
        outFile.writeText(
            """
            {
              "valid_states_verified_in_kotlin": $validChecked,
              "kotlin_python_scramble_parity_exact": "$kotlinScrambleParityOk/$kotlinScrambleParityTotal",
              "rust_solutions_replayed_to_solved_in_kotlin": $kotlinRustReplayOk,
              "invalid_states_rejected_in_kotlin": "$invalidRejected/$invalidChecked"
            }
            """.trimIndent()
        )
    }

    @Test
    fun phase4ProductionKotlinVisionPipelineOnSimulatedTestSetAndHardNegatives() {
        val root = repoRoot()
        val datasetDir = File(root, "sim_qa/dataset")
        val manifestFile = File(datasetDir, "sim_images_manifest.jsonl")
        val onnxPredFile = File(root, "sim_qa/results/onnx_standalone_predictions.jsonl")
        assumeTrue("Phase 2 & 3 outputs must exist", manifestFile.exists() && onnxPredFile.exists())

        val onnxBoxes = HashMap<String, CubeBboxDetection?>()
        onnxPredFile.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val o = json.parseToJsonElement(line).jsonObject
            val id = o["id"]!!.jsonPrimitive.content
            val boxEl = o["box_px"]
            val score = o["score"]!!.jsonPrimitive.float
            if (boxEl != null && boxEl is JsonArray && boxEl.size == 4) {
                onnxBoxes[id] = CubeBboxDetection(
                    x0 = boxEl[0].jsonPrimitive.double,
                    y0 = boxEl[1].jsonPrimitive.double,
                    x1 = boxEl[2].jsonPrimitive.double,
                    y1 = boxEl[3].jsonPrimitive.double,
                    score = score
                )
            } else {
                onnxBoxes[id] = null
            }
        }

        val testPos = mutableListOf<JsonObject>()
        val hardNeg = mutableListOf<JsonObject>()
        manifestFile.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val o = json.parseToJsonElement(line).jsonObject
            if (o["is_negative"]!!.jsonPrimitive.boolean) {
                hardNeg.add(o)
            } else if (o["split"]!!.jsonPrimitive.content == "test") {
                testPos.add(o)
            }
        }

        var posTotal = 0
        var posQuadDetected = 0
        var posGridPassed = 0
        var posExactFace9 = 0
        var posStickerCorrect = 0
        var posStickerTotal = 0
        var posExactRot0Face9 = 0
        val cornerErrors = mutableListOf<Double>()
        val hybridLatenciesMs = mutableListOf<Double>()

        // Classical vs Hybrid paired comparison on first 200 test cubes
        var classicalQuadDet = 0
        var classicalExact9 = 0
        val classicalLatenciesMs = mutableListOf<Double>()

        data class ScenAcc(
            var total: Int = 0,
            var quadDet: Int = 0,
            var gridOk: Int = 0,
            var exact9: Int = 0,
            var stickerHit: Int = 0,
            var stickerTot: Int = 0,
            val cornerErrs: MutableList<Double> = mutableListOf()
        )
        val byScenario = sortedMapOf<String, ScenAcc>()
        val failures = mutableListOf<String>()

        for ((idx, rec) in testPos.withIndex()) {
            posTotal++
            val id = rec["id"]!!.jsonPrimitive.content
            val scen = rec["scenario"]!!.jsonPrimitive.content
            val imgRel = rec["image_rel_path"]!!.jsonPrimitive.content
            val imgFile = File(datasetDir, imgRel)
            val patch = loadPatchRgb(imgFile)
            val w = patch.width
            val h = patch.height

            val onnxDet = onnxBoxes[id]
            val hintRect = onnxDet?.let {
                CubeVisionPreprocess.expandToPixelRoi(it, PixelRect(0, 0, w, h), margin = 1.45)
            }

            val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
            val t0 = System.nanoTime()
            val fb = scanner.processFullFrameOrderIndependent(
                frame = patch,
                nowMs = 1000L,
                maxCandidates = 8,
                hintSearchRect = hintRect
            )
            val dtMs = (System.nanoTime() - t0) / 1_000_000.0
            hybridLatenciesMs.add(dtMs)

            val acc = byScenario.getOrPut(scen) { ScenAcc() }
            acc.total++

            val gtFaces = rec["visible_faces"]!!.jsonArray
            val gtFacePolys = gtFaces.map { fEl ->
                val fo = fEl.jsonObject
                val corners = fo["corners_canonical_tl_tr_br_bl_px"]!!.jsonArray.map { pt ->
                    Pt2D(pt.jsonArray[0].jsonPrimitive.double, pt.jsonArray[1].jsonPrimitive.double)
                }
                val colors = fo["sticker_colors"]!!.jsonArray.map { charToCubeColor(it.jsonPrimitive.content[0]) }
                corners to colors
            }

            if (fb.quadDetected && fb.trackedQuadAnalysisPx != null && fb.trackedQuadAnalysisPx.size == 4) {
                posQuadDetected++
                acc.quadDet++
                val gridOk = fb.gateReport.gate2Grid
                if (gridOk) {
                    posGridPassed++
                    acc.gridOk++
                }
                // Match detected quad to closest GT visible face
                val bestGt = gtFacePolys.minByOrNull { (gtPts, _) -> cornerErrorPx(fb.trackedQuadAnalysisPx, gtPts) }
                if (bestGt != null) {
                    val cErr = cornerErrorPx(fb.trackedQuadAnalysisPx, bestGt.first)
                    cornerErrors.add(cErr)
                    acc.cornerErrs.add(cErr)
                    val (bestMatch, rot0Match) = bestRotationStickerMatch(fb.provisionalColors, bestGt.second)
                    posStickerCorrect += bestMatch
                    posStickerTotal += 9
                    acc.stickerHit += bestMatch
                    acc.stickerTot += 9
                    if (bestMatch == 9) {
                        posExactFace9++
                        acc.exact9++
                    }
                    if (rot0Match == 9) posExactRot0Face9++
                    if (bestMatch < 9 || cErr > 12.0) {
                        val cat = when {
                            cErr > 14.0 -> "CORNER_LOCALIZATION_FAILURE"
                            !gridOk -> "GRID_VALIDATION_FAILURE"
                            else -> "STICKER_CLASSIFICATION_FAILURE"
                        }
                        failures.add(
                            """{"id":${jsonStr(id)},"stage":"phase4_vision","error_category":${jsonStr(cat)},"scenario":${jsonStr(scen)},"corner_err_px":${"%.2f".format(cErr)},"sticker_matches":$bestMatch,"onnx_score":${onnxDet?.score ?: 0f},"seed":${rec["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(imgFile.absolutePath)}}"""
                        )
                    }
                }
            } else {
                val cat = if (onnxDet == null) "DETECTION_FAILURE_ONNX_AND_CV" else "CV_QUAD_EXTRACTION_FAILURE"
                failures.add(
                    """{"id":${jsonStr(id)},"stage":"phase4_vision","error_category":${jsonStr(cat)},"scenario":${jsonStr(scen)},"corner_err_px":-1,"sticker_matches":0,"onnx_score":${onnxDet?.score ?: 0f},"seed":${rec["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(imgFile.absolutePath)}}"""
                )
            }

            // Paired Classical (no ONNX hint) comparison on first 200 test images
            if (idx < 200) {
                val clScanner = FullFrameCubeScanner(autoHoldMs = 100L)
                val ct0 = System.nanoTime()
                val cFb = clScanner.processFullFrameOrderIndependent(frame = patch, nowMs = 1000L, maxCandidates = 8, hintSearchRect = null)
                classicalLatenciesMs.add((System.nanoTime() - ct0) / 1_000_000.0)
                if (cFb.quadDetected && cFb.trackedQuadAnalysisPx != null && cFb.trackedQuadAnalysisPx.size == 4) {
                    classicalQuadDet++
                    val bestGt = gtFacePolys.minByOrNull { (gtPts, _) -> cornerErrorPx(cFb.trackedQuadAnalysisPx, gtPts) }
                    if (bestGt != null && bestRotationStickerMatch(cFb.provisionalColors, bestGt.second).first == 9) {
                        classicalExact9++
                    }
                }
            }
        }

        // Evaluate ALL 500 Hard Negatives through the FULL production gate pipeline (Gates 1-5)!
        var negTotal = 0
        var negQuadDetected = 0
        var negAutoCaptureReady = 0
        for (rec in hardNeg) {
            negTotal++
            val id = rec["id"]!!.jsonPrimitive.content
            val scen = rec["scenario"]!!.jsonPrimitive.content
            val imgFile = File(datasetDir, rec["image_rel_path"]!!.jsonPrimitive.content)
            val patch = loadPatchRgb(imgFile)
            val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
            val onnxDet = onnxBoxes[id]
            val hintRect = onnxDet?.let {
                CubeVisionPreprocess.expandToPixelRoi(it, PixelRect(0, 0, patch.width, patch.height), margin = 1.45)
            }
            var capturedAny = false
            var quadAny = false
            for (step in 0 until 4) {
                val fb = scanner.processFullFrameOrderIndependent(
                    frame = patch,
                    nowMs = 1000L + step * 120L,
                    maxCandidates = 8,
                    hintSearchRect = hintRect
                )
                if (fb.quadDetected && fb.gateReport.gate2Grid) quadAny = true
                if (fb.newlyCapturedFaces.isNotEmpty()) capturedAny = true
            }
            if (quadAny) negQuadDetected++
            if (capturedAny) {
                negAutoCaptureReady++
                failures.add(
                    """{"id":${jsonStr(id)},"stage":"phase4_hard_negative","error_category":"HARD_NEGATIVE_AUTO_CAPTURE_FP","scenario":${jsonStr(scen)},"corner_err_px":-1,"sticker_matches":0,"onnx_score":${onnxDet?.score ?: 0f},"seed":${rec["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(imgFile.absolutePath)}}"""
                )
            }
        }

        cornerErrors.sort()
        hybridLatenciesMs.sort()
        classicalLatenciesMs.sort()
        fun pct(xs: List<Double>, p: Double): Double =
            if (xs.isEmpty()) 0.0 else xs[((xs.size - 1) * p).toInt().coerceIn(0, xs.lastIndex)]

        val scenJson = byScenario.entries.joinToString(",\n") { (k, v) ->
            val meanErr = if (v.cornerErrs.isEmpty()) 0.0 else v.cornerErrs.average()
            """    ${jsonStr(k)}: {"total": ${v.total}, "quad_detected": ${v.quadDet}, "grid_passed": ${v.gridOk}, "exact_9of9": ${v.exact9}, "sticker_acc": ${"%.4f".format(if (v.stickerTot > 0) v.stickerHit.toDouble() / v.stickerTot else 0.0)}, "mean_corner_err_px": ${"%.2f".format(meanErr)}}"""
        }

        val outResults = File(root, "sim_qa/results/kotlin_vision_standalone_results.json")
        outResults.parentFile?.mkdirs()
        outResults.writeText(
            """
            {
              "pos_total": $posTotal,
              "pos_quad_detected": $posQuadDetected,
              "pos_quad_recall": ${"%.4f".format(posQuadDetected.toDouble() / posTotal)},
              "pos_grid_passed": $posGridPassed,
              "pos_exact_9of9_rot_invariant": $posExactFace9,
              "pos_exact_9of9_rate_of_detected": ${"%.4f".format(if (posQuadDetected > 0) posExactFace9.toDouble() / posQuadDetected else 0.0)},
              "pos_exact_9of9_rate_overall": ${"%.4f".format(posExactFace9.toDouble() / posTotal)},
              "pos_exact_9of9_rot0": $posExactRot0Face9,
              "sticker_accuracy_on_detected": ${"%.4f".format(if (posStickerTotal > 0) posStickerCorrect.toDouble() / posStickerTotal else 0.0)},
              "corner_err_mean_px": ${"%.2f".format(if (cornerErrors.isEmpty()) 0.0 else cornerErrors.average())},
              "corner_err_p95_px": ${"%.2f".format(pct(cornerErrors, 0.95))},
              "hard_neg_total": $negTotal,
              "hard_neg_gate2_passed": $negQuadDetected,
              "hard_neg_auto_captured_fp": $negAutoCaptureReady,
              "hard_neg_auto_capture_fpr": ${"%.4f".format(negAutoCaptureReady.toDouble() / negTotal)},
              "hybrid_cv_latency_mean_ms": ${"%.2f".format(hybridLatenciesMs.average())},
              "hybrid_cv_latency_p95_ms": ${"%.2f".format(pct(hybridLatenciesMs, 0.95))},
              "paired_200_classical_quad_detected": $classicalQuadDet,
              "paired_200_classical_exact_9of9": $classicalExact9,
              "paired_200_classical_latency_mean_ms": ${"%.2f".format(classicalLatenciesMs.average())},
              "paired_200_classical_latency_p95_ms": ${"%.2f".format(pct(classicalLatenciesMs, 0.95))},
              "by_scenario": {
            $scenJson
              }
            }
            """.trimIndent()
        )
        File(root, "sim_qa/results/kotlin_vision_failures.jsonl").writeText(failures.joinToString("\n"))

        // Guardrail: hard-negative false-capture rate must remain extremely low (< 2%)
        assertTrue(
            "Hard-negative auto-capture FP too high: $negAutoCaptureReady / $negTotal",
            negAutoCaptureReady <= negTotal * 0.02
        )
    }

    @Test
    fun phase6Complete500CubeEndToEndRecognitionReconstructValidateAndRustSolve() {
        val root = repoRoot()
        val datasetDir = File(root, "sim_qa/dataset")
        val sessManifest = File(datasetDir, "e2e_6face_manifest.jsonl")
        val onnxPredFile = File(root, "sim_qa/results/onnx_e2e_6face_predictions.jsonl")
        val rustExe = File(root, "rust/cubeguide_solver/target/release/examples/stress_solver.exe")
        assumeTrue("Phase 2, 3, and Rust solver executable must exist", sessManifest.exists() && onnxPredFile.exists() && rustExe.exists())

        val onnxBySess = HashMap<String, List<CubeBboxDetection?>>()
        onnxPredFile.forEachLine { line ->
            if (line.isBlank()) return@forEachLine
            val o = json.parseToJsonElement(line).jsonObject
            val sid = o["session_id"]!!.jsonPrimitive.content
            val views = o["views"]!!.jsonArray.map { vEl ->
                val vo = vEl.jsonObject
                val boxEl = vo["box_px"]
                val score = vo["score"]!!.jsonPrimitive.float
                if (boxEl != null && boxEl is JsonArray && boxEl.size == 4) {
                    CubeBboxDetection(
                        boxEl[0].jsonPrimitive.double,
                        boxEl[1].jsonPrimitive.double,
                        boxEl[2].jsonPrimitive.double,
                        boxEl[3].jsonPrimitive.double,
                        score
                    )
                } else null
            }
            onnxBySess[sid] = views
        }

        val sessions = mutableListOf<JsonObject>()
        sessManifest.forEachLine { line ->
            if (line.isNotBlank()) sessions.add(json.parseToJsonElement(line).jsonObject)
        }

        var totalCubes = 0
        var all6Captured = 0
        var reconstructedOk = 0
        var validatedOk = 0
        var exactStateMatch = 0
        val failureCounts = sortedMapOf<String, Int>()
        val failureLogs = mutableListOf<String>()
        val validReconstructedForRust = mutableListOf<Triple<String, CubeState, CubeState>>() // sid, predState, gtState
        val perCubeScanMs = mutableListOf<Double>()

        for (sess in sessions) {
            totalCubes++
            val sid = sess["session_id"]!!.jsonPrimitive.content
            val gtColor54 = sess["color_54"]!!.jsonPrimitive.content
            val gtState = CubeState(gtColor54.map { charToCubeColor(it) })
            val finish = sess["finish"]!!.jsonPrimitive.content
            val views = sess["views"]!!.jsonArray
            val onnxViews = onnxBySess[sid] ?: List(views.size) { null }

            val scanner = FullFrameCubeScanner(autoHoldMs = 100L)
            var tNow = 1000L
            val tStart = System.nanoTime()
            var onnxMissCount = 0
            var viewCaptureFails = 0
            var lastFailedImg = ""

            for (vIdx in 0 until views.size) {
                val vo = views[vIdx].jsonObject
                val imgFile = File(datasetDir, vo["image_rel_path"]!!.jsonPrimitive.content)
                val patch = loadPatchRgb(imgFile)
                val onnxDet = onnxViews.getOrNull(vIdx)
                if (onnxDet == null) onnxMissCount++
                val hintRect = onnxDet?.let {
                    CubeVisionPreprocess.expandToPixelRoi(it, PixelRect(0, 0, patch.width, patch.height), margin = 1.45)
                }
                val beforeCount = scanner.pipeline.registry.count
                // Feed 4 consecutive frames of this camera view so temporal stabilizer & auto-hold settle naturally
                for (rep in 0 until 4) {
                    val fb = scanner.processFullFrameOrderIndependent(
                        frame = patch,
                        nowMs = tNow,
                        maxCandidates = 8,
                        hintSearchRect = hintRect
                    )
                    tNow += 70L
                    if (fb.newlyCapturedFaces.isNotEmpty() || scanner.pipeline.registry.count > beforeCount) break
                }
                if (scanner.pipeline.registry.count == beforeCount) {
                    viewCaptureFails++
                    lastFailedImg = imgFile.absolutePath
                }
                // Brief pause between physical cube rotations
                tNow += 120L
            }
            perCubeScanMs.add((System.nanoTime() - tStart) / 1_000_000.0)

            val captured = scanner.pipeline.registry.count
            if (captured < 6) {
                val cat = if (onnxMissCount > 0) "DETECTION_FAILURE" else "FACE_CAPTURE_INCOMPLETE"
                failureCounts[cat] = (failureCounts[cat] ?: 0) + 1
                failureLogs.add(
                    """{"session_id":${jsonStr(sid)},"error_category":${jsonStr(cat)},"captured_faces":$captured,"onnx_misses":$onnxMissCount,"finish":${jsonStr(finish)},"seed":${sess["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(lastFailedImg)}}"""
                )
                continue
            }
            all6Captured++

            val recon = scanner.reconstructCompleteCube()
            if (recon == null) {
                failureCounts["RECONSTRUCTION_FAILURE"] = (failureCounts["RECONSTRUCTION_FAILURE"] ?: 0) + 1
                failureLogs.add(
                    """{"session_id":${jsonStr(sid)},"error_category":"RECONSTRUCTION_FAILURE","captured_faces":6,"finish":${jsonStr(finish)},"seed":${sess["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(File(datasetDir, views[0].jsonObject["image_rel_path"]!!.jsonPrimitive.content).absolutePath)}}"""
                )
                continue
            }
            reconstructedOk++

            val valRes = CubeValidator.validate(recon.cubeState)
            if (valRes !is ValidationResult.Valid) {
                failureCounts["INVALID_RECONSTRUCTED_STATE"] = (failureCounts["INVALID_RECONSTRUCTED_STATE"] ?: 0) + 1
                failureLogs.add(
                    """{"session_id":${jsonStr(sid)},"error_category":"INVALID_RECONSTRUCTED_STATE","reason":${jsonStr(valRes.toString())},"finish":${jsonStr(finish)},"seed":${sess["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(File(datasetDir, views[0].jsonObject["image_rel_path"]!!.jsonPrimitive.content).absolutePath)}}"""
                )
                continue
            }
            validatedOk++

            val matchedOri = matchesUpTo24Orientations(recon.cubeState, gtState)
            if (matchedOri == null) {
                failureCounts["STICKER_OR_ORIENTATION_MISMATCH"] = (failureCounts["STICKER_OR_ORIENTATION_MISMATCH"] ?: 0) + 1
                failureLogs.add(
                    """{"session_id":${jsonStr(sid)},"error_category":"STICKER_OR_ORIENTATION_MISMATCH","pred_facelet":${jsonStr(recon.cubeState.toCanonicalFaceletString().orEmpty())},"gt_facelet":${jsonStr(sess["canonical_facelet"]!!.jsonPrimitive.content)},"finish":${jsonStr(finish)},"seed":${sess["seed"]!!.jsonPrimitive.int},"image_path":${jsonStr(File(datasetDir, views[0].jsonObject["image_rel_path"]!!.jsonPrimitive.content).absolutePath)}}"""
                )
                continue
            }
            exactStateMatch++
            validReconstructedForRust.add(Triple(sid, recon.cubeState, gtState))
        }

        // Batch-solve ALL valid reconstructed states with the ACTUAL Rust min2phase solver binary!
        val tmpTsv = File(root, "sim_qa/results/e2e_500_for_rust.tsv")
        val tmpJson = File(root, "sim_qa/results/e2e_500_rust_stats.json")
        val tmpSol = File(root, "sim_qa/results/e2e_500_rust_solutions.tsv")
        tmpTsv.parentFile?.mkdirs()
        tmpTsv.writeText(
            validReconstructedForRust.joinToString("\n") { (sid, predState, _) ->
                "$sid\t1\te2e_reconstructed\t${predState.toCanonicalFaceletString()!!}\t\t0\t"
            }
        )

        var rustSolvedAndVerifiedAgainstGt = 0
        if (validReconstructedForRust.isNotEmpty()) {
            val proc = ProcessBuilder(
                rustExe.absolutePath,
                tmpTsv.absolutePath,
                tmpJson.absolutePath,
                tmpSol.absolutePath
            ).redirectErrorStream(true).start()
            val exitCode = proc.waitFor()
            assertEquals("Rust solver failed on E2E batch: ${proc.inputStream.bufferedReader().readText()}", 0, exitCode)

            val solMap = HashMap<String, String>()
            tmpSol.forEachLine { line ->
                if (line.isBlank()) return@forEachLine
                val c = line.split('\t')
                if (c.size >= 6) solMap[c[0]] = c[5]
            }

            for ((sid, predState, gtState) in validReconstructedForRust) {
                val rawMoves = solMap[sid]
                if (rawMoves == null) {
                    failureCounts["SOLVER_FAILURE"] = (failureCounts["SOLVER_FAILURE"] ?: 0) + 1
                    continue
                }
                val moves = CubeMove.parseSequence(rawMoves)
                // Apply moves directly to predicted state AND remap into ground-truth physical frame!
                val predSolved = predState.applyMoves(moves).isSolved()
                val ori = matchesUpTo24Orientations(predState, gtState)!!
                val gtMoves = moves.map { ori.remapViewMoveToCanonical(it) }
                val gtSolved = gtState.applyMoves(gtMoves).isSolved()
                if (predSolved && gtSolved) {
                    rustSolvedAndVerifiedAgainstGt++
                } else {
                    failureCounts["MOVE_SERIALIZATION_OR_REPLAY_FAILURE"] = (failureCounts["MOVE_SERIALIZATION_OR_REPLAY_FAILURE"] ?: 0) + 1
                }
            }
        }

        perCubeScanMs.sort()
        val p95ScanMs = if (perCubeScanMs.isEmpty()) 0.0 else perCubeScanMs[((perCubeScanMs.size - 1) * 0.95).toInt()]
        val failJson = failureCounts.entries.joinToString(", ") { (k, v) -> "${jsonStr(k)}: $v" }

        File(root, "sim_qa/results/e2e_500_results.json").writeText(
            """
            {
              "total_e2e_cubes": $totalCubes,
              "all_6_faces_captured": $all6Captured,
              "reconstructed_count": $reconstructedOk,
              "validated_count": $validatedOk,
              "exact_54_sticker_state_match": $exactStateMatch,
              "rust_solved_and_verified_against_ground_truth": $rustSolvedAndVerifiedAgainstGt,
              "end_to_end_solve_success_rate": ${"%.4f".format(rustSolvedAndVerifiedAgainstGt.toDouble() / totalCubes)},
              "scan_6face_mean_ms": ${"%.2f".format(if (perCubeScanMs.isEmpty()) 0.0 else perCubeScanMs.average())},
              "scan_6face_p95_ms": ${"%.2f".format(p95ScanMs)},
              "failure_breakdown": {$failJson}
            }
            """.trimIndent()
        )
        File(root, "sim_qa/results/e2e_500_failures.jsonl").writeText(failureLogs.joinToString("\n"))

        assertTrue("Expected >= 500 E2E cubes evaluated, got $totalCubes", totalCubes >= 500)
    }
}
