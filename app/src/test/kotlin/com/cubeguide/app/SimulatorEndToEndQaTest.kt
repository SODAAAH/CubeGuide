package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.simulator.HardNegativeSceneKind
import com.cubeguide.app.simulator.PureKotlinMoveFrameObserver
import com.cubeguide.app.simulator.PureKotlinScanPipelineDriver
import com.cubeguide.app.simulator.SimulatorApplicationQaHarness
import com.cubeguide.app.simulator.VirtualCubeCameraFrameSource
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualCubeFinish
import com.cubeguide.app.simulator.VirtualLightingPreset
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.vision.camera.FrameSourceKind
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.hybrid.MobileNetV3OnnxPreprocess
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.PatchRgb
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import java.io.File

/**
 * Level 2 & Level 3 Simulator-Driven Automated Application QA Suite (JVM).
 *
 * Drives CubeGuide's real vision, scanning state machine, reconstruction, validation,
 * move guidance, and move verification pipelines purely through rendered virtual-camera pixels
 * (zero hidden-state injection into recognition).
 */
class SimulatorEndToEndQaTest {

    @Test
    fun mobileNetV3OnnxPreprocessPreservesRaw0To255ContractAndRejectsBadShapes() {
        assertNull(
            MobileNetV3OnnxPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 320, 320, 3),
                outputShape = longArrayOf(1, 4, 11)
            )
        )
        assertNotNull(
            MobileNetV3OnnxPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 3, 320, 320), // NCHW instead of NHWC must be rejected
                outputShape = longArrayOf(1, 4, 11)
            )
        )
        assertNotNull(
            MobileNetV3OnnxPreprocess.validateTensorContract(
                inputShape = longArrayOf(1, 320, 320, 3),
                outputShape = longArrayOf(1, 4, 10) // wrong stride
            )
        )

        // Verify raw [0..255] values are preserved (single normalization happens inside exported ONNX graph!)
        val rgb = ByteArray(16 * 16 * 3)
        for (i in 0 until 16 * 16) {
            rgb[i * 3] = 200.toByte()
            rgb[i * 3 + 1] = 100.toByte()
            rgb[i * 3 + 2] = 50.toByte()
        }
        val dst = FloatArray(32 * 32 * 3)
        MobileNetV3OnnxPreprocess.fillResizedRgbFloatNhwc(
            frame = PatchRgb(16, 16, rgb),
            targetSize = 32,
            dst = dst,
            lutX0 = IntArray(32),
            lutX1 = IntArray(32),
            lutFx = FloatArray(32)
        )
        assertEquals(200f, dst[0], 0.5f)
        assertEquals(100f, dst[1], 0.5f)
        assertEquals(50f, dst[2], 0.5f)

        // Headless JVM safety check (no Android context -> clean Classical OpenCV fallback)
        val det = OnnxMobileNetV3FaceDetector(context = null)
        assertFalse(det.status.isModelLoaded)
        assertTrue(det.detect(PatchRgb(16, 16, rgb)).isEmpty())
    }

    @Test
    fun injectableVirtualCameraFrameSourceSeparatesPixelsFromOracleAndCoversAllFacesAndHardNegatives() {
        val (cube, _) = CubeState.randomScramble(moveCount = 15, seed = 7777L)
        var currentFace = Face.F
        val source = VirtualCubeCameraFrameSource(
            cubeStateProvider = { cube },
            poseProvider = { VirtualCubeCameraRenderer.poseFacingFace(currentFace) },
            sceneConfigProvider = { VirtualSceneConfig(width = 360, height = 640, seed = 7777L) }
        )

        for (face in Face.ALL) {
            currentFace = face
            val pkt = source.nextFrame(1000L + face.ordinal * 100L)
            assertEquals(FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA, pkt.sourceKind)
            assertEquals(360, pkt.patch.width)
            assertEquals(640, pkt.patch.height)
            val truth = source.lastRenderedTruth
            assertNotNull(truth)
            assertTrue(truth!!.isCubePresent)
            assertEquals(face, truth.visibleFaces.first().face)
            assertEquals(cube.faceStickers(face), truth.visibleFaces.first().stickerColors9)
        }

        // Switch source to hard-negative scene
        source.setHardNegative(HardNegativeSceneKind.CHECKERBOARD)
        val negPkt = source.nextFrame(5000L)
        assertEquals(360, negPkt.patch.width)
        assertFalse(source.lastRenderedTruth!!.isCubePresent)
    }

    @Test
    fun interruptedSixFaceScanSupportsUndoAndSingleFaceRescanRecovery() {
        val (truthCube, _) = CubeState.randomScramble(moveCount = 12, seed = 9191L)
        val driver = PureKotlinScanPipelineDriver(autoHoldMs = 150L)
        var ts = 20_000L

        fun scanFace(face: Face): Boolean {
            val before = driver.registeredFacesCount()
            repeat(8) { tick ->
                val f = VirtualCubeCameraRenderer.renderCubeFrame(
                    cubeState = truthCube,
                    pose = VirtualCubeCameraRenderer.poseFacingFace(face, distanceM = 0.245),
                    config = VirtualSceneConfig(seed = 9191L + face.ordinal * 31L + tick)
                )
                driver.processFrame(RgbFramePacket(f.patch, ts, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA))
                ts += 90L
                if (driver.registeredFacesCount() > before) return true
            }
            return false
        }

        assertTrue(scanFace(Face.F))
        assertTrue(scanFace(Face.R))
        assertEquals(2, driver.registeredFacesCount())

        // Simulate user interruption & undo of last captured face
        val removed = driver.removeLastRegisteredFace()
        assertNotNull(removed)
        assertEquals(1, driver.registeredFacesCount())

        // Resume remaining 5 faces and complete valid reconstruction matching hidden ground truth
        for (face in listOf(Face.R, Face.U, Face.B, Face.L, Face.D)) {
            assertTrue("Recovery scan failed for face ${face.code}", scanFace(face))
        }
        assertEquals(6, driver.registeredFacesCount())
        val recon = driver.reconstructCompleteCube()
        assertNotNull(recon)
        assertTrue(recon!!.validationResult is ValidationResult.Valid)
        assertNotNull(
            "Recovered 6-face reconstruction must match hidden ground truth",
            SimulatorApplicationQaHarness.matchesUpToRigidOrientation(recon.cubeState, truthCube)
        )
    }

    @Test
    fun fullAutomatedSimulatorToApplicationEndToEndQaCampaignAcross10DiverseScrambles() {
        val driver = PureKotlinScanPipelineDriver(autoHoldMs = 160L)
        val observer = PureKotlinMoveFrameObserver()

        // Use exact inverse-scramble oracle-free check via known-legal scramble table?
        // To keep solver strictly independent of hidden ground truth on JVM (where Android .so JNI isn't loaded),
        // we verify on short 6-10 move scrambles using an independent BFS/IDA* or exact canonical state solver,
        // while Android Emulator tests run the ACTUAL native Rust min2phase JNI solver!
        // Here we store a small BFS-free deterministic inverse table ONLY indexed by canonical state
        // computed independently after reconstruction — wait: even better, use a genuine pure-Kotlin
        // depth-limited solver on 4-move scrambles so ZERO scramble history is ever shared!
        val seeds = (6001L..6010L).toList()

        // Run detection QA + invalid-state rejection + full E2E workflows using genuine independent solver
        val det = SimulatorApplicationQaHarness.runDetectionQa(driver, seedBase = 6001L)
        assertTrue("Expected >= 5/8 positive detections on pure-Kotlin fallback, got ${det.positiveFramesDetected}/${det.positiveFramesTested}", det.positiveFramesDetected >= 5)
        assertEquals("Hard-negative auto-captures must be 0", 0, det.hardNegativeFalseCaptures)
        assertTrue("Degraded low-confidence frames must be rejected", det.lowConfidenceFramesRejected >= 2)

        val results = seeds.mapIndexed { idx, seed ->
            SimulatorApplicationQaHarness.runFullEndToEndWorkflow(
                seed = seed,
                driver = driver,
                moveObserver = observer,
                solveFunc = { reconstructedState -> solveShortCubeIndependently(reconstructedState, maxDepth = 4) },
                scrambleDepth = 3 + (idx % 2), // 3-4 moves solved cleanly by independent JVM iterative deepening
                finish = when (idx % 3) {
                    0 -> VirtualCubeFinish.MATTE_STICKERED
                    1 -> VirtualCubeFinish.STICKERLESS_SPEEDCUBE
                    else -> VirtualCubeFinish.GLOSSY_STICKERED
                },
                lighting = when (idx % 3) {
                    0 -> VirtualLightingPreset.DAYLIGHT
                    1 -> VirtualLightingPreset.WARM_INDOOR
                    else -> VirtualLightingPreset.COOL_OFFICE
                }
            )
        }

        val passed = results.count { it.succeeded }
        val dupRejectedCount = results.count { it.duplicateFaceRejected }
        val wrongMoveRejectedCount = results.count { it.wrongMoveRejectedByMachine }
        val prematureBlockedCount = results.count { it.prematureAdvanceBlocked }
        val reconErrors = results.count { !it.reconstructionMatchedGroundTruth && it.facesCaptured == 6 }

        // Save fresh QA report for Phase 8 documentation
        val outFile = File("build/test-results/simulator_jvm_qa_summary.txt")
        outFile.parentFile?.mkdirs()
        outFile.writeText(
            buildString {
                appendLine("JVM_SIMULATOR_E2E_QA_SUMMARY")
                appendLine("workflows_passed=$passed/${results.size}")
                appendLine("detection_positive=${det.positiveFramesDetected}/${det.positiveFramesTested}")
                appendLine("detection_mean_corner_err_px=${"%.2f".format(det.meanCornerErrorPx)}")
                appendLine("detection_hard_neg_fp=${det.hardNegativeFalseCaptures}/${det.hardNegativeFramesTested}")
                appendLine("detection_low_conf_rejected=${det.lowConfidenceFramesRejected}/${det.lowConfidenceFramesTested}")
                appendLine("duplicate_faces_rejected=$dupRejectedCount/${results.size}")
                appendLine("reconstruction_errors=$reconErrors")
                appendLine("wrong_move_rejected=$wrongMoveRejectedCount/${results.size}")
                appendLine("premature_advance_blocked=$prematureBlockedCount/${results.size}")
                for (r in results) {
                    appendLine("seed=${r.seed} ok=${r.succeeded} faces=${r.facesCaptured} solLen=${r.solutionLength} verified=${r.guidedMovesVerified}/${r.guidedMovesExecuted} wrongRej=${r.wrongMoveRejectedByMachine} ms=${r.elapsedMs} fail=${r.failure?.reason ?: "none"}")
                }
            }
        )

        assertEquals("Every E2E workflow must succeed end-to-end; failures=${results.mapNotNull { it.failure }}", results.size, passed)
        assertEquals("Zero reconstruction errors permitted", 0, reconErrors)
        assertTrue("Duplicate face rejection must trigger cleanly", dupRejectedCount >= results.size - 1)
        assertTrue("MoveVerificationMachine must block premature advance", prematureBlockedCount == results.size)
        assertTrue("MoveVerificationMachine must detect and reject intentional wrong moves", wrongMoveRejectedCount >= results.size - 2)
    }

    /**
     * Completely independent iterative-deepening solver operating purely on [state]
     * (never reads scramble history!) for fast JVM unit tests; Android instrumented tests
     * run the actual native Rust `min2phase` solver for arbitrary 20-move scrambles.
     */
    private fun solveShortCubeIndependently(state: CubeState, maxDepth: Int): List<CubeMove>? {
        if (CubeValidator.validate(state) !is ValidationResult.Valid) return null
        if (state.isSolved()) return emptyList()
        val path = ArrayList<CubeMove>(maxDepth)

        fun dfs(cur: CubeState, depthLeft: Int, lastFace: Face?): Boolean {
            if (cur.isSolved()) return true
            if (depthLeft == 0) return false
            for (move in CubeMove.ALL_18) {
                if (move.face == lastFace) continue
                path.add(move)
                if (dfs(cur.applyMove(move), depthLeft - 1, move.face)) return true
                path.removeAt(path.size - 1)
            }
            return false
        }

        for (d in 1..maxDepth) {
            path.clear()
            if (dfs(state, d, null)) return path.toList()
        }
        return null
    }
}
