package com.cubeguide.app

import android.util.Log
import androidx.compose.ui.test.assertIsDisplayed
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onAllNodesWithText
import androidx.compose.ui.test.onFirst
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.simulator.AndroidArMoveFrameObserver
import com.cubeguide.app.simulator.AndroidScanPipelineDriver
import com.cubeguide.app.simulator.HardNegativeSceneKind
import com.cubeguide.app.simulator.SimulatorApplicationQaHarness
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.vision.hybrid.NeuralDetectorConfig
import com.cubeguide.app.vision.hybrid.NeuralRuntimeBackend
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith
import java.io.File

/**
 * Level 4 Real Android APK & Emulator Verification Suite.
 *
 * Tests inside the actual packaged APK on an Android Emulator:
 *  1. Bundled MobileNetV3-Small FP32 ONNX (`cubeguide_mbv3_small_320_fp32.onnx`) +
 *     Stage-0 ONNX (`cube-detector.fp32.onnx`) load offline, run real inference on rendered
 *     3D cube frames, stay silent on blank/hard-negative frames, and fall back cleanly.
 *  2. Full automated virtual-camera E2E workflow driving the ACTUAL Android `CubeFaceAnalyzer`
 *     (Bundled AI + OpenCV 4.12) -> `CubeStateReconstructor` -> `CubeValidator` ->
 *     ACTUAL Rust `min2phase` JNI (`libcubeguide_solver.so`) -> `MoveGuidanceModel` ->
 *     ACTUAL `ArCubeTracker` + `MoveVerificationMachine` -> Solved recognition!
 *  3. Interactive 3D Simulator Jetpack Compose UI (Home -> Simulator -> Scramble -> Move ->
 *     Undo -> Redo -> Solve with Rust -> Step Guide -> Test Invalid -> Reset -> Home).
 */
@RunWith(AndroidJUnit4::class)
class SimulatorAndBundledAiInstrumentedTest {

    @get:Rule
    val composeRule = createAndroidComposeRule<MainActivity>()

    @Test
    fun bundledMobileNetV3AndStage0ModelsLoadOfflineRunInferenceAndFallbackSafely() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext

        val mbv3 = OnnxMobileNetV3FaceDetector(ctx)
        val stage0 = OnnxCubeBboxDetector(ctx)
        val missingFallback = OnnxMobileNetV3FaceDetector(
            ctx,
            NeuralDetectorConfig(modelAssetPath = "models/nonexistent_fallback_test.onnx")
        )

        try {
            assertTrue("Stage-0 ONNX bbox model must load from APK assets", stage0.ensureLoaded())
            assertTrue("Bundled MobileNetV3-Small FP32 ONNX must load from APK assets: ${mbv3.status.unavailableReason}", mbv3.ensureLoaded())
            assertEquals(NeuralRuntimeBackend.ONNX_RUNTIME_CPU_FP32, mbv3.status.backend)
            assertEquals(320, mbv3.status.inputSize)

            // Run inference on rendered 3D cube frame
            val (cube, _) = CubeState.randomScramble(moveCount = 16, seed = 4401L)
            val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
                cubeState = cube,
                pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = 18.0, extraPitchDeg = 14.0),
                config = VirtualSceneConfig(seed = 4401L)
            )
            val bbox = stage0.detect(rendered.patch, useZoom = true)
            val faces = mbv3.detect(rendered.patch, maxFaces = 4)
            val tel = mbv3.telemetry()

            assertTrue("MobileNetV3 inference count must increment", tel.totalInferences >= 1L)
            assertTrue("MobileNetV3 inference latency must be finite & positive: ${tel.lastInferenceMs}", tel.lastInferenceMs > 0.0 && tel.lastInferenceMs < 5000.0)
            Log.i(TAG, "Bundled AI live inference: stage0Bbox=${bbox != null} (score=${bbox?.score}), mbv3Faces=${faces.size}, mbv3LatencyMs=${"%.2f".format(tel.lastInferenceMs)}")

            // Blank / hard-negative wall must not crash or emit false faces
            val blank = VirtualCubeCameraRenderer.renderHardNegativeFrame(HardNegativeSceneKind.EMPTY_WALL, 360, 640, 999L)
            val negFaces = mbv3.detect(blank.patch, maxFaces = 4)
            assertEquals("Empty wall must yield 0 neural face detections", 0, negFaces.size)

            // Missing model cleanly falls back to Classical OpenCV without throwing
            assertFalse(missingFallback.ensureLoaded())
            assertEquals(NeuralRuntimeBackend.CLASSICAL_FALLBACK, missingFallback.status.backend)
            assertTrue(missingFallback.detect(rendered.patch).isEmpty())
        } finally {
            mbv3.release()
            stage0.release()
            missingFallback.release()
        }
    }

    @Test
    fun realAndroidSimulatorQaCampaignWithBundledAiOpenCvAndRustMin2PhasePassesEndToEnd() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue("OpenCV 4.12 must initialize on Android", OpenCvInitializer.ensureInitialized())

        val mbv3 = OnnxMobileNetV3FaceDetector(ctx)
        val stage0 = OnnxCubeBboxDetector(ctx)
        assertTrue(stage0.ensureLoaded())
        assertTrue(mbv3.ensureLoaded())

        val profile = DeviceCapabilityManager(ctx).currentProfile
        val driver = AndroidScanPipelineDriver(
            neuralDetector = mbv3,
            cubeBboxDetector = stage0,
            runtimeProfile = profile,
            autoHoldMs = 150L
        )
        val observer = AndroidArMoveFrameObserver(
            neuralDetector = mbv3,
            cubeBboxDetector = stage0,
            runtimeProfile = profile
        )
        val solver = CubeSolverRepository()

        try {
            val summary = SimulatorApplicationQaHarness.runQaCampaign(
                seeds = listOf(7101L, 7102L, 7103L, 7104L, 7105L),
                driver = driver,
                moveObserver = observer,
                solveFunc = { reconstructed ->
                    runBlocking {
                        when (val out = solver.solve(reconstructed, SolveMode.FAST_PRACTICAL, 350L, 2)) {
                            is SolveOutcome.Success -> out.moves
                            else -> null
                        }
                    }
                }
            )

            val tel = mbv3.telemetry()
            val reportText = buildString {
                appendLine("ANDROID_EMULATOR_E2E_QA_SUMMARY")
                appendLine("mbv3_loaded=${tel.isLoaded} backend=${tel.backendLabel} runs=${tel.totalInferences} last_ms=${"%.2f".format(tel.lastInferenceMs)}")
                appendLine("workflows_passed=${summary.successfulWorkflows}/${summary.totalWorkflows}")
                appendLine("workflows_failed=${summary.failedWorkflows}")
                appendLine("detection_positive=${summary.detectionMetrics.positiveFramesDetected}/${summary.detectionMetrics.positiveFramesTested}")
                appendLine("detection_mean_corner_err_px=${"%.2f".format(summary.detectionMetrics.meanCornerErrorPx)}")
                appendLine("detection_hard_neg_fp=${summary.detectionMetrics.hardNegativeFalseCaptures}/${summary.detectionMetrics.hardNegativeFramesTested}")
                appendLine("detection_low_conf_rejected=${summary.detectionMetrics.lowConfidenceFramesRejected}/${summary.detectionMetrics.lowConfidenceFramesTested}")
                appendLine("invalid_states_rejected=${summary.invalidStatesRejected}/${summary.invalidStatesTested}")
                appendLine("reconstruction_errors=${summary.reconstructionErrors}")
                appendLine("incorrect_move_instructions=${summary.incorrectMoveInstructions}")
                appendLine("move_verification_failures=${summary.moveVerificationFailures}")
                appendLine("solver_failures=${summary.solverFailures}")
                appendLine("mean_workflow_latency_ms=${"%.1f".format(summary.meanWorkflowLatencyMs)}")
                for (w in summary.workflowResults) {
                    appendLine("seed=${w.seed} ok=${w.succeeded} faces=${w.facesCaptured} dupRej=${w.duplicateFaceRejected} solLen=${w.solutionLength} verified=${w.guidedMovesVerified}/${w.guidedMovesExecuted} wrongRej=${w.wrongMoveRejectedByMachine} ms=${w.elapsedMs} fail=${w.failure?.reason ?: "none"}")
                }
            }
            Log.i(TAG, reportText)
            val outFile = File(ctx.getExternalFilesDir(null) ?: ctx.filesDir, "android_simulator_e2e_qa_summary.txt")
            outFile.writeText(reportText)

            assertEquals("All 5 full Android E2E workflows must pass; failures=${summary.failingScenarios}", 5, summary.successfulWorkflows)
            assertEquals("Zero hard-negative false captures permitted on real Android", 0, summary.detectionMetrics.hardNegativeFalseCaptures)
            assertEquals("All invalid states must be rejected", summary.invalidStatesTested, summary.invalidStatesRejected)
            assertEquals(0, summary.reconstructionErrors)
            assertEquals(0, summary.incorrectMoveInstructions)
            assertEquals(0, summary.solverFailures)
            assertTrue("Bundled MobileNetV3 model must execute during real Android QA", tel.totalInferences > 0L)
        } finally {
            driver.release()
            observer.release()
            mbv3.release()
            stage0.release()
        }
    }

    @Test
    fun interactive3DSimulatorUiScrambleMoveUndoSolveAndGuideWorkInApk() {
        composeRule.waitForIdle()
        composeRule.onNodeWithContentDescription("Open 3D Cube Simulator").assertIsDisplayed().performClick()
        composeRule.waitForIdle()

        // Verify Simulator header & SOLVED badge
        composeRule.onNodeWithText("3D Cube Simulator").assertIsDisplayed()
        composeRule.onNodeWithText("SOLVED").assertIsDisplayed()

        // Scramble virtual cube deterministically
        composeRule.onNodeWithContentDescription("Scramble Virtual Cube").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("SCRAMBLED").assertIsDisplayed()

        // Execute manual face move R, then Undo and Redo
        composeRule.onNodeWithContentDescription("Turn R").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Undo").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Redo").performClick()
        composeRule.waitForIdle()

        // Solve with real offline Rust min2phase solver inside the APK
        composeRule.onNodeWithContentDescription("Solve Virtual Cube").performClick()
        composeRule.waitUntil(timeoutMillis = 10_000L) {
            composeRule.onAllNodesWithText("Play Guide").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("Play Guide").assertIsDisplayed()

        // Step guided solution forward once and verify no crash
        composeRule.onNodeWithContentDescription("Next step").performClick()
        composeRule.waitForIdle()

        // Open QA Diagnostics panel, test invalid-state detection, then Reset cleanly to SOLVED
        composeRule.onNodeWithContentDescription("Toggle Virtual Camera QA Diagnostics").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Test Invalid").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("INVALID").performScrollTo().assertIsDisplayed()

        composeRule.onAllNodesWithText("Reset").onFirst().performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("SOLVED").performScrollTo().assertIsDisplayed()

        // Return cleanly to Home
        composeRule.onNodeWithContentDescription("Back to Home").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Scan my cube").performScrollTo().assertIsDisplayed()
    }

    @Test
    fun simulatorLaunchesLiveVirtualCameraIntoRealScannerWithoutContaminatingPhysicalScan() {
        composeRule.waitForIdle()
        composeRule.onNodeWithContentDescription("Open 3D Cube Simulator").assertIsDisplayed().performClick()
        composeRule.waitForIdle()

        // Scramble virtual cube, open QA panel, launch live Virtual Camera inside the real ScannerScreen
        composeRule.onNodeWithContentDescription("Scramble Virtual Cube").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithContentDescription("Toggle Virtual Camera QA Diagnostics").performScrollTo().performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithContentDescription("Scan Virtual Cube in Real Scanner").performScrollTo().performClick()

        // Verify real ScannerScreen opens in isolated VIRTUAL CAMERA MODE (never binds physical CameraX)
        composeRule.waitUntil(timeoutMillis = 8_000L) {
            composeRule.onAllNodesWithText("VIRTUAL CAMERA MODE").fetchSemanticsNodes().isNotEmpty()
        }
        composeRule.onNodeWithText("VIRTUAL CAMERA MODE").assertIsDisplayed()

        // Enable Auto-Scan 6 so rendered RGB frames flow live through CubeFaceAnalyzer (ONNX + MBv3 + OpenCV)
        composeRule.onNodeWithText("Auto-Scan 6").performClick()
        composeRule.waitUntil(timeoutMillis = 12_000L) {
            composeRule.onAllNodesWithText("Auto: ON").fetchSemanticsNodes().isNotEmpty()
        }
        // Give real pipeline time to analyze live virtual frames & verify zero crash
        Thread.sleep(1500L)
        composeRule.waitForIdle()

        // Leave to Home and re-enter physical scanner flow: VIRTUAL CAMERA MODE must be GONE (zero contamination)
        composeRule.onNodeWithContentDescription("Close scanner").performClick()
        composeRule.waitForIdle()
        composeRule.onNodeWithText("Scan my cube").assertIsDisplayed().performClick()
        composeRule.waitForIdle()
        assertTrue(
            "Physical scanner launch must never remain in virtual camera mode",
            composeRule.onAllNodesWithText("VIRTUAL CAMERA MODE").fetchSemanticsNodes().isEmpty()
        )
    }

    companion object {
        private const val TAG = "CubeGuideSimAI"
    }
}
