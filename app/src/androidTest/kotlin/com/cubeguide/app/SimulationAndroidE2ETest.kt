package com.cubeguide.app

import android.graphics.Bitmap
import android.graphics.BitmapFactory
import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.hybrid.CubeBboxDetectorConfig
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.ArCubeTracker
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import kotlinx.coroutines.runBlocking
import kotlinx.serialization.json.Json
import kotlinx.serialization.json.boolean
import kotlinx.serialization.json.double
import kotlinx.serialization.json.int
import kotlinx.serialization.json.jsonArray
import kotlinx.serialization.json.jsonObject
import kotlinx.serialization.json.jsonPrimitive
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Assume.assumeTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.io.File
import kotlin.math.hypot
import kotlin.math.min

/**
 * Real Android Runtime End-to-End & AR Tracking Instrumented Test Suite (Phases 4, 6, 7, 8, 10).
 *
 * Exercises the ACTUAL Android binaries on an Android Emulator (never run against physical device
 * without explicit authorization):
 *  - ONNX Runtime Android 1.32.0 (`OnnxCubeBboxDetector` + `cube-detector.fp32.onnx`)
 *  - OpenCV 4.12 native (`CubeFaceAnalyzer`, `ArCubeTracker`, `OpticalFlowCornerTracker` PyrLK)
 *  - Rust min2phase JNI (`libcubeguide_solver.so` via `CubeSolverRepository`)
 */
@RunWith(AndroidJUnit4::class)
class SimulationAndroidE2ETest {

    private val json = Json { ignoreUnknownKeys = true }

    private fun simQaRoot(): File {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val internal = File(ctx.filesDir, "sim_qa")
        if (File(internal, "e2e_subset_manifest.jsonl").canRead()) return internal
        val ext = File(ctx.getExternalFilesDir(null), "sim_qa")
        if (File(ext, "e2e_subset_manifest.jsonl").canRead()) return ext
        return internal
    }

    private fun outDir(): File {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        return (ctx.getExternalFilesDir(null) ?: ctx.filesDir).apply { mkdirs() }
    }

    private fun decodeJpegToRgbMatAndPatch(file: File): Pair<Mat, PatchRgb> {
        val opts = BitmapFactory.Options().apply { inPreferredConfig = Bitmap.Config.ARGB_8888 }
        val bmp = BitmapFactory.decodeFile(file.absolutePath, opts)
            ?: error("Failed to decode bitmap: ${file.absolutePath}")
        val w = bmp.width
        val h = bmp.height
        val pixels = IntArray(w * h)
        bmp.getPixels(pixels, 0, w, 0, 0, w, h)
        bmp.recycle()
        val rgb = ByteArray(w * h * 3)
        var j = 0
        for (i in pixels.indices) {
            val p = pixels[i]
            rgb[j++] = ((p shr 16) and 0xFF).toByte()
            rgb[j++] = ((p shr 8) and 0xFF).toByte()
            rgb[j++] = (p and 0xFF).toByte()
        }
        val mat = Mat(h, w, CvType.CV_8UC3)
        mat.put(0, 0, rgb)
        return mat to PatchRgb(w, h, rgb)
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

    private fun matchesUpTo24Orientations(pred: CubeState, gt: CubeState): CubeOrientation? {
        for (ori in CubeOrientation.ALL_24) {
            if (ori.applyToState(gt).stickers == pred.stickers) return ori
        }
        return null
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

    private fun runtimeProfile(): AdaptiveRuntimeProfile {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        return DeviceCapabilityManager(ctx).currentProfile
    }

    @Test
    fun phase8OnnxModelLoadsNonBlockingAndFallbackBehaviorIsPreserved() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue("OpenCV native lib must initialize", OpenCvInitializer.ensureInitialized())
        assertTrue("Rust solver JNI must load", NativeSolverBridge.isAvailable())

        // 1. Verify API 24+ bundled ONNX model loads cleanly off-main-thread
        val detector = OnnxCubeBboxDetector(ctx)
        val t0 = System.nanoTime()
        val loaded = detector.ensureLoaded()
        val initMs = (System.nanoTime() - t0) / 1_000_000.0
        assertTrue("Bundled cube-detector.fp32.onnx must load on API 24+: ${detector.status}", loaded)
        assertTrue("Backend must report ONNX Runtime CPU: ${detector.status.backendLabel}", detector.status.backendLabel.contains("ONNX Runtime", ignoreCase = true))

        // Run smoke inference on blank grey frame -> must cleanly return null (no false detection)
        val blank = PatchRgb(360, 640, ByteArray(360 * 640 * 3) { 128.toByte() })
        val tInf = System.nanoTime()
        val blankDet = detector.detect(blank, useZoom = true)
        val infMs = (System.nanoTime() - tInf) / 1_000_000.0
        assertEquals("Blank grey image must produce null ONNX detection", null, blankDet)
        detector.release()

        // 2. Verify graceful fallback when asset is missing (simulates API 21-23 / missing model path)
        val missingDet = OnnxCubeBboxDetector(
            ctx,
            CubeBboxDetectorConfig(modelAssetPath = "models/nonexistent_model.onnx")
        )
        assertFalse("Missing model must gracefully return false without throwing", missingDet.ensureLoaded())
        assertFalse(missingDet.status.isModelLoaded)
        assertNotNull(missingDet.status.unavailableReason)
        assertEquals(null, missingDet.detect(blank, useZoom = true))
        missingDet.release()

        Log.i("CubeGuideSimQA", "ONNX load=${"%.1f".format(initMs)}ms blank_inf=${"%.1f".format(infMs)}ms backend=${detector.status.backendLabel}")
    }

    @Test
    fun phase8InvalidInputAndErrorRecoveryNeverCrashOrReachSolver() = runBlocking {
        assertTrue(OpenCvInitializer.ensureInitialized())
        assertTrue(NativeSolverBridge.isAvailable())
        val repo = CubeSolverRepository()

        // Corrupted / illegal cube states MUST be blocked strictly before reaching Rust solver
        val flippedEdge = CubeState.SOLVED.withSticker(7, CubeState.SOLVED[19]).withSticker(19, CubeState.SOLVED[7])
        val twistedCorner = CubeState.SOLVED
            .withSticker(8, CubeState.SOLVED[9])
            .withSticker(9, CubeState.SOLVED[20])
            .withSticker(20, CubeState.SOLVED[8])
        val dupCenter = CubeState.SOLVED.withSticker(4, CubeColor.RED)
        for (bad in listOf(flippedEdge, twistedCorner, dupCenter)) {
            assertTrue(CubeValidator.validate(bad) is ValidationResult.Invalid)
            val outcome = repo.solve(bad, SolveMode.FAST_PRACTICAL, 250L, 1)
            assertTrue("Illegal cube must fail before solver: $outcome", outcome is SolveOutcome.Failure)
        }

        // Empty / tiny / blank Mats MUST never crash CubeFaceAnalyzer or ArCubeTracker
        val analyzer = CubeFaceAnalyzer(autoHoldMs = 100L, orderIndependentMode = true)
        val tracker = ArCubeTracker()
        val emptyMat = Mat()
        val tinyMat = Mat(40, 40, CvType.CV_8UC3)
        val blankMat = Mat(640, 360, CvType.CV_8UC3, org.opencv.core.Scalar(180.0, 180.0, 180.0))
        try {
            assertEquals(null, analyzer.analyzeRgbMat(emptyMat, nowMs = 1000L))
            assertEquals(null, analyzer.analyzeRgbMat(tinyMat, nowMs = 1100L))
            val blankFb = analyzer.analyzeRgbMat(blankMat, nowMs = 1200L)
            assertNotNull(blankFb)
            assertFalse("Blank wall must never trigger capture", blankFb!!.newlyCapturedFaces.isNotEmpty())

            val lostEmpty = tracker.processRgbMat(emptyMat, null, CubeState.SOLVED, CalibratedColorProfile.DEFAULT_PROVISIONAL, null, 1000L)
            assertEquals(TrackingStatus.LOST_FALLBACK, lostEmpty.status)
            val lostBlank = tracker.processRgbMat(blankMat, null, CubeState.SOLVED, CalibratedColorProfile.DEFAULT_PROVISIONAL, null, 1200L)
            assertEquals(TrackingStatus.LOST_FALLBACK, lostBlank.status)
        } finally {
            emptyMat.release(); tinyMat.release(); blankMat.release()
            analyzer.release(); tracker.release()
        }
    }

    @Test
    fun phase6RealAndroidHybridOnnxOpenCvAndRustJniEndToEnd() = runBlocking {
        val root = simQaRoot()
        val sessFile = File(root, "e2e_subset_manifest.jsonl")
        val hnFile = File(root, "hard_neg_subset_manifest.jsonl")
        assumeTrue("Pushed sim_qa subset must exist on emulator", sessFile.exists())

        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue(OpenCvInitializer.ensureInitialized())
        assertTrue(NativeSolverBridge.isAvailable())

        val onnx = OnnxCubeBboxDetector(ctx)
        val mbv3 = OnnxMobileNetV3FaceDetector(ctx)
        val tLoad0 = System.nanoTime()
        assertTrue("ONNX model must load", onnx.ensureLoaded())
        assertTrue("MobileNetV3 keypoint model must load", mbv3.ensureLoaded())
        val onnxInitMs = (System.nanoTime() - tLoad0) / 1_000_000.0

        val solverRepo = CubeSolverRepository()
        val solverInitMs = solverRepo.warmup()
        val profile = runtimeProfile()

        val sessions = sessFile.readLines().filter { it.isNotBlank() }.map { json.parseToJsonElement(it).jsonObject }

        var totalSessions = 0
        var hybridTotalFacesCaptured = 0
        var hybridAll6 = 0
        var hybridExactMatch = 0
        var hybridRustSolved = 0
        val hybridFrameMs = mutableListOf<Double>()
        val hybridOnnxMs = mutableListOf<Double>()
        val rustJniMs = mutableListOf<Double>()

        var classicalAll6 = 0
        var classicalExactMatch = 0
        val classicalFrameMs = mutableListOf<Double>()

        for ((sIdx, sess) in sessions.withIndex()) {
            totalSessions++
            val gtColor54 = sess["color_54"]!!.jsonPrimitive.content
            val gtState = CubeState(gtColor54.map { charToCubeColor(it) })
            val views = sess["views"]!!.jsonArray

            // --- A. HYBRID (REAL STAGE-0 ONNX + STAGE-A MBv3 + STAGE-B OPENCV + COPLANAR LATTICE + RUST JNI) ---
            val analyzer = CubeFaceAnalyzer(
                autoHoldMs = 80L,
                orderIndependentMode = true,
                neuralDetector = mbv3,
                cubeBboxDetector = onnx
            )
            analyzer.updatePreviewViewport(360, 640)
            var tNow = 1000L
            try {
                for (vIdx in 0 until views.size) {
                    val imgRel = views[vIdx].jsonObject["image_rel_path"]!!.jsonPrimitive.content
                    val imgFile = File(root, imgRel)
                    val (mat, patch) = decodeJpegToRgbMatAndPatch(imgFile)
                    try {
                        // Measure standalone ONNX latency once per view
                        val tOnnx = System.nanoTime()
                        onnx.detect(patch, useZoom = true)
                        hybridOnnxMs.add((System.nanoTime() - tOnnx) / 1_000_000.0)

                        val before = analyzer.registeredFaces().size
                        for (rep in 0 until 8) {
                            val tf0 = System.nanoTime()
                            val fb = analyzer.analyzeRgbMat(mat, nowMs = tNow, maxCandidates = 6, runtimeProfile = profile)
                            hybridFrameMs.add((System.nanoTime() - tf0) / 1_000_000.0)
                            tNow += 60L
                            if (fb != null && (fb.newlyCapturedFaces.isNotEmpty() || analyzer.registeredFaces().size > before)) break
                        }
                    } finally {
                        mat.release()
                    }
                    tNow += 120L
                }

                hybridTotalFacesCaptured += analyzer.registeredFaces().size
                if (analyzer.registeredFaces().size == 6) {
                    hybridAll6++
                    val recon = analyzer.reconstructCompleteCube()
                    if (recon != null && CubeValidator.validate(recon.cubeState) is ValidationResult.Valid) {
                        val matchedOri = matchesUpTo24Orientations(recon.cubeState, gtState)
                        if (matchedOri != null) {
                            hybridExactMatch++
                            val ts0 = System.nanoTime()
                            val out = solverRepo.solve(recon.cubeState, SolveMode.FAST_PRACTICAL, 250L, 1)
                            rustJniMs.add((System.nanoTime() - ts0) / 1_000_000.0)
                            if (out is SolveOutcome.Success) {
                                val gtMoves = out.moves.map { matchedOri.remapViewMoveToCanonical(it) }
                                if (out.verifiedReplay && recon.cubeState.applyMoves(out.moves).isSolved() && gtState.applyMoves(gtMoves).isSolved()) {
                                    hybridRustSolved++
                                }
                            }
                        }
                    }
                }
            } finally {
                analyzer.release()
            }

            // --- B. CLASSICAL OPENCV FALLBACK (NO ONNX) ON FIRST 10 SESSIONS ---
            if (sIdx < 10) {
                val clAnalyzer = CubeFaceAnalyzer(
                    autoHoldMs = 80L,
                    orderIndependentMode = true,
                    cubeBboxDetector = null
                )
                clAnalyzer.updatePreviewViewport(360, 640)
                var ctNow = 1000L
                try {
                    for (vIdx in 0 until views.size) {
                        val imgRel = views[vIdx].jsonObject["image_rel_path"]!!.jsonPrimitive.content
                        val (mat, _) = decodeJpegToRgbMatAndPatch(File(root, imgRel))
                        try {
                            val before = clAnalyzer.registeredFaces().size
                            for (rep in 0 until 8) {
                                val tf0 = System.nanoTime()
                                val fb = clAnalyzer.analyzeRgbMat(mat, nowMs = ctNow, maxCandidates = 6, runtimeProfile = profile)
                                classicalFrameMs.add((System.nanoTime() - tf0) / 1_000_000.0)
                                ctNow += 60L
                                if (fb != null && (fb.newlyCapturedFaces.isNotEmpty() || clAnalyzer.registeredFaces().size > before)) break
                            }
                        } finally {
                            mat.release()
                        }
                        ctNow += 120L
                    }
                    if (clAnalyzer.registeredFaces().size == 6) {
                        classicalAll6++
                        val recon = clAnalyzer.reconstructCompleteCube()
                        if (recon != null && matchesUpTo24Orientations(recon.cubeState, gtState) != null) {
                            classicalExactMatch++
                        }
                    }
                } finally {
                    clAnalyzer.release()
                }
            }
        }

        // --- C. HARD NEGATIVES THROUGH FULL REAL ANDROID HYBRID PIPELINE ---
        var hnTotal = 0
        var hnOnnxFp = 0
        var hnAutoCaptureFp = 0
        if (hnFile.exists()) {
            val hns = hnFile.readLines().filter { it.isNotBlank() }.map { json.parseToJsonElement(it).jsonObject }
            for (hn in hns) {
                hnTotal++
                val imgRel = hn["image_rel_path"]!!.jsonPrimitive.content
                val (mat, patch) = decodeJpegToRgbMatAndPatch(File(root, imgRel))
                val analyzer = CubeFaceAnalyzer(autoHoldMs = 80L, orderIndependentMode = true, cubeBboxDetector = onnx)
                analyzer.updatePreviewViewport(360, 640)
                try {
                    if (onnx.detect(patch, useZoom = true) != null) hnOnnxFp++
                    var captured = false
                    for (rep in 0 until 4) {
                        val fb = analyzer.analyzeRgbMat(mat, nowMs = 1000L + rep * 60L, maxCandidates = 6, runtimeProfile = profile)
                        if (fb != null && fb.newlyCapturedFaces.isNotEmpty()) captured = true
                    }
                    if (captured) hnAutoCaptureFp++
                } finally {
                    mat.release()
                    analyzer.release()
                }
            }
        }

        onnx.release()
        mbv3.release()

        hybridFrameMs.sort(); hybridOnnxMs.sort(); rustJniMs.sort(); classicalFrameMs.sort()
        fun p95(a: List<Double>): Double = if (a.isEmpty()) 0.0 else a[((a.size - 1) * 0.95).toInt()]
        val rt = Runtime.getRuntime()
        val usedHeapMb = (rt.totalMemory() - rt.freeMemory()) / (1024.0 * 1024.0)

        val outJson = """
            {
              "device_abi": "${android.os.Build.SUPPORTED_ABIS.firstOrNull() ?: "unknown"}",
              "device_model": "${android.os.Build.MODEL}",
              "sdk_int": ${android.os.Build.VERSION.SDK_INT},
              "onnx_init_ms": ${"%.2f".format(onnxInitMs)},
              "solver_init_ms": $solverInitMs,
              "total_sessions": $totalSessions,
              "hybrid_total_faces_captured": $hybridTotalFacesCaptured,
              "hybrid_total_faces_possible": ${totalSessions * 6},
              "hybrid_all_6_captured": $hybridAll6,
              "hybrid_exact_54_match": $hybridExactMatch,
              "hybrid_rust_jni_solved_verified": $hybridRustSolved,
              "hybrid_e2e_success_rate": ${"%.4f".format(if (totalSessions > 0) hybridRustSolved.toDouble() / totalSessions else 0.0)},
              "hybrid_onnx_mean_ms": ${"%.2f".format(if (hybridOnnxMs.isEmpty()) 0.0 else hybridOnnxMs.average())},
              "hybrid_onnx_p95_ms": ${"%.2f".format(p95(hybridOnnxMs))},
              "hybrid_full_frame_mean_ms": ${"%.2f".format(if (hybridFrameMs.isEmpty()) 0.0 else hybridFrameMs.average())},
              "hybrid_full_frame_p95_ms": ${"%.2f".format(p95(hybridFrameMs))},
              "rust_jni_solve_mean_ms": ${"%.2f".format(if (rustJniMs.isEmpty()) 0.0 else rustJniMs.average())},
              "rust_jni_solve_p95_ms": ${"%.2f".format(p95(rustJniMs))},
              "classical_10_all_6_captured": $classicalAll6,
              "classical_10_exact_54_match": $classicalExactMatch,
              "classical_full_frame_mean_ms": ${"%.2f".format(if (classicalFrameMs.isEmpty()) 0.0 else classicalFrameMs.average())},
              "classical_full_frame_p95_ms": ${"%.2f".format(p95(classicalFrameMs))},
              "hard_neg_total": $hnTotal,
              "hard_neg_onnx_fp": $hnOnnxFp,
              "hard_neg_auto_capture_fp": $hnAutoCaptureFp,
              "jvm_heap_used_mb": ${"%.2f".format(usedHeapMb)}
            }
        """.trimIndent()
        File(outDir(), "android_e2e_results.json").writeText(outJson)
        Log.i("CubeGuideSimQA", outJson)
        assertEquals("Hard negative auto-capture FP on real Android must be 0", 0, hnAutoCaptureFp)
        assertTrue(
            "Real Android hybrid pipeline must capture >= 45% of faces across 30 randomized sessions ($hybridTotalFacesCaptured/180)",
            hybridTotalFacesCaptured >= 81
        )
    }

    @Test
    fun phase6bRealAndroidClean6FaceFullChainOnnxOpenCvReconstructAndRustJniSolve(): Unit = runBlocking {
        // Exercises the complete 6-face -> ONNX -> OpenCV -> Gate 1-5 -> CubeStateReconstructor
        // -> CubeValidator -> Rust JNI min2phase -> independent replay chain on Android 16!
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue(OpenCvInitializer.ensureInitialized())
        assertTrue(NativeSolverBridge.isAvailable())
        val onnx = OnnxCubeBboxDetector(ctx)
        assertTrue(onnx.ensureLoaded())
        val solverRepo = CubeSolverRepository()
        solverRepo.warmup()

        val (gtCube, _) = CubeState.randomScramble(16, seed = 202607L)
        val analyzer = CubeFaceAnalyzer(autoHoldMs = 80L, orderIndependentMode = true, cubeBboxDetector = onnx)
        analyzer.updatePreviewViewport(360, 640)
        val profile = runtimeProfile()
        var tNow = 2000L

        val colorRgb = mapOf(
            CubeColor.WHITE to org.opencv.core.Scalar(238.0, 238.0, 234.0),
            CubeColor.YELLOW to org.opencv.core.Scalar(240.0, 214.0, 28.0),
            CubeColor.RED to org.opencv.core.Scalar(204.0, 34.0, 38.0),
            CubeColor.ORANGE to org.opencv.core.Scalar(246.0, 126.0, 24.0),
            CubeColor.GREEN to org.opencv.core.Scalar(28.0, 158.0, 72.0),
            CubeColor.BLUE to org.opencv.core.Scalar(28.0, 88.0, 208.0)
        )

        try {
            // Scan all 6 faces in randomized order (B, L, U, R, D, F)
            val order = listOf(
                com.cubeguide.app.model.Face.B,
                com.cubeguide.app.model.Face.L,
                com.cubeguide.app.model.Face.U,
                com.cubeguide.app.model.Face.R,
                com.cubeguide.app.model.Face.D,
                com.cubeguide.app.model.Face.F
            )
            for (face in order) {
                val stickers = gtCube.faceStickers(face)
                val mat = Mat(640, 360, CvType.CV_8UC3, org.opencv.core.Scalar(135.0, 118.0, 96.0))
                try {
                    val x0 = 90.0; val y0 = 220.0; val side = 180.0
                    org.opencv.imgproc.Imgproc.rectangle(
                        mat,
                        org.opencv.core.Point(x0, y0),
                        org.opencv.core.Point(x0 + side, y0 + side),
                        org.opencv.core.Scalar(16.0, 18.0, 22.0),
                        -1
                    )
                    val cell = side / 3.0
                    val inset = 5.0
                    for (r in 0..2) {
                        for (c in 0..2) {
                            org.opencv.imgproc.Imgproc.rectangle(
                                mat,
                                org.opencv.core.Point(x0 + c * cell + inset, y0 + r * cell + inset),
                                org.opencv.core.Point(x0 + (c + 1) * cell - inset, y0 + (r + 1) * cell - inset),
                                colorRgb.getValue(stickers[r * 3 + c]),
                                -1
                            )
                        }
                    }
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

            assertEquals("All 6 faces must be captured in randomized order", 6, analyzer.registeredFaces().size)
            val recon = analyzer.reconstructCompleteCube()
            assertNotNull("6-face reconstruction must succeed", recon)
            assertTrue("Reconstructed cube must be valid", CubeValidator.validate(recon!!.cubeState) is ValidationResult.Valid)
            val ori = matchesUpTo24Orientations(recon.cubeState, gtCube)
            assertNotNull("Reconstructed 54-sticker state must exactly match ground truth up to SO(3)", ori)

            val solveOut = solverRepo.solve(recon.cubeState, SolveMode.FAST_PRACTICAL, 250L, 1)
            assertTrue("Rust JNI solver must solve reconstructed cube", solveOut is SolveOutcome.Success)
            val ok = solveOut as SolveOutcome.Success
            assertTrue(ok.verifiedReplay)
            assertTrue(recon.cubeState.applyMoves(ok.moves).isSolved())
            val gtMoves = ok.moves.map { ori!!.remapViewMoveToCanonical(it) }
            assertTrue("Remapped Rust JNI solution must solve ground-truth physical cube", gtCube.applyMoves(gtMoves).isSolved())
            Log.i("CubeGuideSimQA", "Clean 6-face Android E2E PASSED: moves=${ok.moves.size} solveMs=${ok.elapsedMs}")
            Unit
        } finally {
            analyzer.release()
            onnx.release()
        }
    }

    @Test
    fun phase7RealAndroidArTrackingPyramidalLkAndMoveVerificationAcross8Sequences() {
        val root = simQaRoot()
        val seqRoot = File(root, "sequences")
        assumeTrue("Pushed tracking sequences must exist on emulator", seqRoot.exists())

        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue(OpenCvInitializer.ensureInitialized())
        val onnx = OnnxCubeBboxDetector(ctx)
        val mbv3 = OnnxMobileNetV3FaceDetector(ctx)
        assertTrue(onnx.ensureLoaded())
        assertTrue(mbv3.ensureLoaded())
        val profile = runtimeProfile()

        val seqDirs = seqRoot.listFiles { f -> f.isDirectory }?.sortedBy { it.name } ?: emptyList()
        assumeTrue("Expected 8 tracking sequence directories", seqDirs.isNotEmpty())

        val seqResultsJson = mutableListOf<String>()
        var moveVerifiedOnSeq8 = false

        for (sDir in seqDirs) {
            val manifestFile = File(sDir, "sequence_manifest.json")
            if (!manifestFile.exists()) continue
            val m = json.parseToJsonElement(manifestFile.readText()).jsonObject
            val seqId = m["sequence_id"]!!.jsonPrimitive.content
            val desc = m["description"]!!.jsonPrimitive.content
            val initFacelet = m["initial_canonical_facelet"]!!.jsonPrimitive.content
            val targetMoveStr = m["target_move"]!!.jsonPrimitive.content
            val expectedState = CubeState.fromCanonicalFaceletString(initFacelet)!!
            val targetMove = CubeMove.parse(targetMoveStr)!!
            val frames = m["frames"]!!.jsonArray

            val tracker = ArCubeTracker(neuralDetector = mbv3, cubeBboxDetector = onnx)
            tracker.updatePreviewViewport(360, 640)
            val moveVerifier = MoveVerificationMachine(settleWindowMs = 260L, autoRemapOrientation = false)
            moveVerifier.resetForStep(CubeOrientation.IDENTITY)

            var visibleFrames = 0
            var lockedVisibleFrames = 0
            var occludedFrames = 0
            var falseLockedOccludedFrames = 0
            val reprojErrors = mutableListOf<Double>()
            val cornerDriftsPx = mutableListOf<Double>()
            val frameLatenciesMs = mutableListOf<Double>()
            var reacquiredAfterDropFrames = -1
            var sawDropPhase = false
            var firstPostDropFrame = -1
            var moveConfirmedFrame = -1
            var falseConfirmBeforeTurn = false

            try {
                for (fEl in frames) {
                    val fo = fEl.jsonObject
                    val fIdx = fo["frame_index"]!!.jsonPrimitive.int
                    val tsMs = fo["timestamp_ms"]!!.jsonPrimitive.int.toLong()
                    val isAbsent = fo["is_occluded_or_absent"]!!.jsonPrimitive.boolean
                    val imgRel = fo["image_rel_path"]!!.jsonPrimitive.content
                    val (mat, _) = decodeJpegToRgbMatAndPatch(File(root, imgRel))

                    try {
                        val intrinsics = CameraIntrinsics(640.0 * 0.88, 640.0 * 0.88, 180.0, 320.0, 360, 640)
                        val t0 = System.nanoTime()
                        val pose = tracker.processRgbMat(
                            rgb = mat,
                            rawIntrinsics = intrinsics,
                            expectedState = expectedState,
                            colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                            targetMove = targetMove,
                            nowMs = 10_000L + tsMs,
                            runtimeProfile = profile
                        )
                        frameLatenciesMs.add((System.nanoTime() - t0) / 1_000_000.0)

                        if (isAbsent) {
                            occludedFrames++
                            sawDropPhase = true
                            if (pose.status == TrackingStatus.LOCKED_6DOF) falseLockedOccludedFrames++
                        } else {
                            visibleFrames++
                            if (sawDropPhase && firstPostDropFrame < 0) firstPostDropFrame = fIdx
                            if (pose.status == TrackingStatus.LOCKED_6DOF) {
                                lockedVisibleFrames++
                                if (pose.reprojectionErrorPx.isFinite()) reprojErrors.add(pose.reprojectionErrorPx)
                                if (sawDropPhase && reacquiredAfterDropFrames < 0 && firstPostDropFrame >= 0) {
                                    reacquiredAfterDropFrames = fIdx - firstPostDropFrame
                                }
                                // Measure corner drift against ground-truth primary face corners
                                val gtFaces = fo["visible_faces"]!!.jsonArray
                                if (pose.trackedQuadPreviewNorm != null && gtFaces.isNotEmpty()) {
                                    val predPx = pose.trackedQuadPreviewNorm.map { Pt2D(it.x * 360.0, it.y * 640.0) }
                                    val gtPts = gtFaces[0].jsonObject["corners_canonical_tl_tr_br_bl_px"]!!.jsonArray.map { pt ->
                                        Pt2D(pt.jsonArray[0].jsonPrimitive.double, pt.jsonArray[1].jsonPrimitive.double)
                                    }
                                    val err = cornerErrorPx(predPx, gtPts)
                                    if (err.isFinite()) cornerDriftsPx.add(err)
                                }
                            }
                        }

                        val snap = moveVerifier.onObservation(
                            canonicalCurrentState = expectedState,
                            canonicalTargetMove = targetMove,
                            observedFront9 = pose.observedFrontColors,
                            trackingStatus = pose.status,
                            autoAdvanceEnabled = true,
                            nowMs = 10_000L + tsMs
                        )
                        if (snap.state == VerificationState.CONFIRMED) {
                            if (seqId == "seq_08_live_face_turn_r_prime") {
                                if (fIdx < 20) falseConfirmBeforeTurn = true
                                if (moveConfirmedFrame < 0 && fIdx >= 20) {
                                    moveConfirmedFrame = fIdx
                                    moveVerifiedOnSeq8 = true
                                }
                            } else {
                                falseConfirmBeforeTurn = true
                            }
                        }
                    } finally {
                        mat.release()
                    }
                }
            } finally {
                tracker.release()
            }

            frameLatenciesMs.sort()
            val p95Lat = if (frameLatenciesMs.isEmpty()) 0.0 else frameLatenciesMs[((frameLatenciesMs.size - 1) * 0.95).toInt()]
            val meanDrift = if (cornerDriftsPx.isEmpty()) -1.0 else cornerDriftsPx.average()
            val meanReproj = if (reprojErrors.isEmpty()) -1.0 else reprojErrors.average()
            val lockRate = if (visibleFrames > 0) lockedVisibleFrames.toDouble() / visibleFrames else 0.0

            seqResultsJson.add(
                """
                {
                  "sequence_id": "$seqId",
                  "description": "$desc",
                  "visible_frames": $visibleFrames,
                  "locked_visible_frames": $lockedVisibleFrames,
                  "visible_lock_rate": ${"%.4f".format(lockRate)},
                  "occluded_or_absent_frames": $occludedFrames,
                  "false_locked_during_occlusion": $falseLockedOccludedFrames,
                  "reacquire_frames_after_drop": $reacquiredAfterDropFrames,
                  "mean_corner_drift_px": ${"%.2f".format(meanDrift)},
                  "mean_reproj_err_px": ${"%.2f".format(meanReproj)},
                  "latency_mean_ms": ${"%.2f".format(if (frameLatenciesMs.isEmpty()) 0.0 else frameLatenciesMs.average())},
                  "latency_p95_ms": ${"%.2f".format(p95Lat)},
                  "move_confirmed_frame": $moveConfirmedFrame,
                  "false_confirm_before_turn": $falseConfirmBeforeTurn
                }
                """.trimIndent()
            )
        }

        onnx.release()
        mbv3.release()
        val out = "[\n${seqResultsJson.joinToString(",\n")}\n]"
        File(outDir(), "android_ar_tracking_results.json").writeText(out)
        Log.i("CubeGuideSimQA", "AR Tracking Sequences complete: seq8_move_verified=$moveVerifiedOnSeq8")
        assertTrue("seq_08 live R' turn must be verified cleanly by ArCubeTracker + MoveVerificationMachine", moveVerifiedOnSeq8)
    }
}
