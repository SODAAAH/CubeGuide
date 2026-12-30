package com.cubeguide.app

import com.cubeguide.app.system.DeviceCapabilitiesSnapshot
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.system.ThermalTier
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.hybrid.HybridCubeRecognitionEngine
import com.cubeguide.app.vision.hybrid.HybridFrameAction
import com.cubeguide.app.vision.hybrid.HybridRedetectionScheduler
import com.cubeguide.app.vision.hybrid.LiteRtMobileNetV3FaceDetector
import com.cubeguide.app.vision.hybrid.MobileNetV3KeypointDecoder
import com.cubeguide.app.vision.hybrid.NeuralDetectorConfig
import com.cubeguide.app.vision.hybrid.NeuralDetectorStatus
import com.cubeguide.app.vision.hybrid.NeuralFaceDetection
import com.cubeguide.app.vision.hybrid.NeuralFaceKeypointDetector
import com.cubeguide.app.vision.hybrid.NeuralRuntimeBackend
import com.cubeguide.app.vision.hybrid.OpticalFlowTrackResult
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.Pt2D
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertTrue
import org.junit.Test
import java.nio.ByteBuffer

class HybridAiCvArchitectureTest {

    private val pocoHigh = DeviceCapabilityManager.computeProfile(
        DeviceCapabilitiesSnapshot(
            apiLevel = 36,
            supportedAbis = listOf("arm64-v8a", "armeabi-v7a"),
            is64BitCapable = true,
            cpuCoreCount = 8,
            totalRamMb = 7680L,
            memoryClassMb = 256,
            isLowRamDevice = false,
            glEsVersionHex = 0x00030002,
            displayRefreshRateHz = 120f,
            smallestScreenWidthDp = 406,
            hasRearCamera = true,
            hasAutoFocus = true,
            cameraHardwareLevel = "LEVEL_3",
            isLegacyCamera = false
        )
    )

    private val api21Low = DeviceCapabilityManager.computeProfile(
        DeviceCapabilitiesSnapshot(
            apiLevel = 21,
            supportedAbis = listOf("armeabi-v7a"),
            is64BitCapable = false,
            cpuCoreCount = 4,
            totalRamMb = 1024L,
            memoryClassMb = 64,
            isLowRamDevice = true,
            glEsVersionHex = 0x00020000,
            displayRefreshRateHz = 60f,
            smallestScreenWidthDp = 320,
            hasRearCamera = true,
            hasAutoFocus = false,
            cameraHardwareLevel = "LEGACY",
            isLegacyCamera = true
        )
    )

    @Test
    fun mobileNetV3KeypointDecoderFiltersOcclusionLowConfidenceAndAppliesNms() {
        val raw = FloatArray(4 * MobileNetV3KeypointDecoder.STRIDE)

        // Slot 0: High-confidence face #1 (left visible face)
        val s0 = 0
        raw[s0 + 0] = 0.94f; raw[s0 + 1] = 0.05f; raw[s0 + 2] = 0.91f
        raw[s0 + 3] = 0.20f; raw[s0 + 4] = 0.30f
        raw[s0 + 5] = 0.48f; raw[s0 + 6] = 0.32f
        raw[s0 + 7] = 0.48f; raw[s0 + 8] = 0.54f
        raw[s0 + 9] = 0.20f; raw[s0 + 10] = 0.52f

        // Slot 1: Near-duplicate overlapping slot 0 (must be suppressed by quad-IoU NMS!)
        val s1 = MobileNetV3KeypointDecoder.STRIDE
        raw[s1 + 0] = 0.80f; raw[s1 + 1] = 0.08f; raw[s1 + 2] = 0.82f
        raw[s1 + 3] = 0.21f; raw[s1 + 4] = 0.31f
        raw[s1 + 5] = 0.47f; raw[s1 + 6] = 0.33f
        raw[s1 + 7] = 0.47f; raw[s1 + 8] = 0.53f
        raw[s1 + 9] = 0.21f; raw[s1 + 10] = 0.51f

        // Slot 2: High-confidence second adjacent visible face (right face — must be KEPT!)
        val s2 = 2 * MobileNetV3KeypointDecoder.STRIDE
        raw[s2 + 0] = 0.88f; raw[s2 + 1] = 0.10f; raw[s2 + 2] = 0.86f
        raw[s2 + 3] = 0.50f; raw[s2 + 4] = 0.32f
        raw[s2 + 5] = 0.78f; raw[s2 + 6] = 0.30f
        raw[s2 + 7] = 0.78f; raw[s2 + 8] = 0.52f
        raw[s2 + 9] = 0.50f; raw[s2 + 10] = 0.54f

        // Slot 3: Heavily occluded face (occlusionScore = 0.78 > 0.45 -> must be REJECTED!)
        val s3 = 3 * MobileNetV3KeypointDecoder.STRIDE
        raw[s3 + 0] = 0.90f; raw[s3 + 1] = 0.78f; raw[s3 + 2] = 0.85f
        raw[s3 + 3] = 0.25f; raw[s3 + 4] = 0.60f
        raw[s3 + 5] = 0.65f; raw[s3 + 6] = 0.60f
        raw[s3 + 7] = 0.65f; raw[s3 + 8] = 0.85f
        raw[s3 + 9] = 0.25f; raw[s3 + 10] = 0.85f

        val decoded = MobileNetV3KeypointDecoder.decode(raw, 4, frameWidth = 540, frameHeight = 960)
        assertEquals("Should keep 2 distinct visible faces after NMS and occlusion rejection", 2, decoded.size)
        assertTrue(decoded[0].faceConfidence > decoded[1].faceConfidence)

        // Verify reusable ByteBuffer quantization fills exact 320x320x3 tensor without overflow
        val dummy = PatchRgb(540, 960, ByteArray(540 * 960 * 3) { 120 })
        val buf = ByteBuffer.allocateDirect(320 * 320 * 3)
        MobileNetV3KeypointDecoder.fillResizedRgbBuffer(dummy, 320, buf)
        assertEquals(0, buf.position())
        assertEquals(320 * 320 * 3, buf.remaining())
    }

    @Test
    fun hybridSchedulerNeverRunsNeuralInferenceOnEveryFrameAndAdaptsToDeviceAndThermal() {
        val scheduler = HybridRedetectionScheduler()

        // First frame without optical flow -> must redetect
        assertEquals(
            HybridFrameAction.RUN_FULL_REDETECTION,
            scheduler.decide(false, 0f, false, pocoHigh, 1000L)
        )

        // Next 5 consecutive frames with strong optical flow -> reuse optical flow (zero neural calls!)
        for (i in 1..5) {
            assertEquals(
                "Frame $i should reuse lightweight optical flow instead of running neural inference",
                HybridFrameAction.TRACK_WITH_OPTICAL_FLOW,
                scheduler.decide(true, 0.90f, false, pocoHigh, 1000L + i * 33L)
            )
        }

        // Dropping flow confidence below threshold immediately triggers redetection
        assertEquals(
            HybridFrameAction.RUN_FULL_REDETECTION,
            scheduler.decide(true, 0.40f, false, pocoHigh, 1200L)
        )

        // Device adaptation: POCO X6 gets 320x320 & neural allowed; API 21 LOW gets classical-only fallback
        assertTrue(pocoHigh.allowNeuralInference)
        assertEquals(320, pocoHigh.neuralInputSize)
        assertFalse(api21Low.allowNeuralInference)

        val pocoHot = DeviceCapabilityManager.computeProfile(pocoHigh.capabilities, thermalTier = ThermalTier.HOT)
        assertTrue(
            "Thermal HOT must lengthen neural redetection interval",
            pocoHot.neuralRedetectIntervalFrames > pocoHigh.neuralRedetectIntervalFrames
        )
    }

    @Test
    fun hybridEngineGracefullyUsesClassicalFallbackWhenWeightsNotBundledAndIntegratesNeuralWhenLoaded() {
        // 1. Default LiteRT detector without bundled weights cleanly falls back to classical OpenCV
        val unbundled = LiteRtMobileNetV3FaceDetector(context = null, config = NeuralDetectorConfig())
        assertFalse("Must honestly report model not loaded when weights are absent", unbundled.status.isModelLoaded)
        assertEquals(NeuralRuntimeBackend.CLASSICAL_FALLBACK, unbundled.status.backend)

        // 2. Simulated loaded MobileNetV3 detector integrates cleanly with Stage B/D optical flow
        val fakeLoadedDetector = object : NeuralFaceKeypointDetector {
            override val status = NeuralDetectorStatus(
                isModelLoaded = true,
                backend = NeuralRuntimeBackend.LITERT_CPU_XNNPACK,
                modelAssetPath = "models/cubeguide_mbv3_small_320_int8.tflite",
                inputSize = 320,
                unavailableReason = null
            )
            override fun detect(frame: PatchRgb, maxFaces: Int): List<NeuralFaceDetection> = listOf(
                NeuralFaceDetection(
                    cornersPx = listOf(Pt2D(150.0, 300.0), Pt2D(350.0, 300.0), Pt2D(350.0, 500.0), Pt2D(150.0, 500.0)),
                    faceConfidence = 0.93f,
                    occlusionScore = 0.04f,
                    landmarkConfidence = 0.90f
                )
            )
            override fun release() = Unit
        }
        val engine = HybridCubeRecognitionEngine(fakeLoadedDetector)
        val blankFrame = PatchRgb(540, 960, ByteArray(540 * 960 * 3) { 128.toByte() })
        val redetectReport = engine.discoverCandidates(blankFrame, PixelRect(0, 0, 540, 960), pocoHigh, 1000L)
        assertEquals(HybridFrameAction.RUN_FULL_REDETECTION, redetectReport.actionTaken)
        assertEquals(1, redetectReport.neuralCandidatesCount)
        assertEquals(NeuralRuntimeBackend.LITERT_CPU_XNNPACK, redetectReport.activeBackend)

        // Subsequent frame with active optical flow skips neural inference completely!
        val flow = OpticalFlowTrackResult(
            corners = listOf(Pt2D(151.0, 300.0), Pt2D(351.0, 300.0), Pt2D(351.0, 500.0), Pt2D(151.0, 500.0)),
            confidence = 0.92f,
            meanForwardBackwardErrorPx = 0.2,
            meanDisplacementPx = 1.0
        )
        val trackedReport = engine.discoverCandidates(blankFrame, PixelRect(0, 0, 540, 960), pocoHigh, 1033L, opticalFlowTrack = flow)
        assertEquals(HybridFrameAction.TRACK_WITH_OPTICAL_FLOW, trackedReport.actionTaken)
        assertEquals(0, trackedReport.neuralCandidatesCount)
        assertEquals("optical_flow_lk", trackedReport.candidates.first().source)
    }

    @Test
    fun endToEndSharedHybridFlowContinuesFromScanningIntoLiveSolvingRotationTurnWrongMoveAndReacquisition() {
        // Simulates the exact full-session acceptance test across Scanning -> Solving:
        // 1. Scan 6 faces & validate exact 54-sticker cube state
        val (initialCube, scrambleMoves) = com.cubeguide.app.model.CubeState.randomScramble(14, seed = 888L)
        val solution = com.cubeguide.app.model.CubeMove.invertSequence(scrambleMoves)
        assertTrue(com.cubeguide.app.model.CubeValidator.validate(initialCube) is com.cubeguide.app.model.ValidationResult.Valid)

        // 2. Enter live solving mode with shared Hybrid scheduler & MoveVerificationMachine
        val scheduler = HybridRedetectionScheduler()
        val verifier = com.cubeguide.app.vision.tracking.MoveVerificationMachine(settleWindowMs = 200L)
        val step0Move = solution[0]
        val step1State = initialCube.applyMove(step0Move)

        // 3. Initial frame runs redetection, locks, then rotates entire cube to a grip where step0Move is observable on front/side
        assertEquals(HybridFrameAction.RUN_FULL_REDETECTION, scheduler.decide(false, 0f, false, pocoHigh, 1000L))
        val rotatedGrip = com.cubeguide.app.model.CubeOrientation.ALL_24.first { orient ->
            orient.id != com.cubeguide.app.model.CubeOrientation.IDENTITY.id &&
                orient.remapCanonicalMoveToView(step0Move).face in listOf(
                    com.cubeguide.app.model.Face.R,
                    com.cubeguide.app.model.Face.L,
                    com.cubeguide.app.model.Face.U,
                    com.cubeguide.app.model.Face.D
                )
        }
        val obsRotatedBeforeTurn = rotatedGrip.applyToState(initialCube).faceStickers(com.cubeguide.app.model.Face.F)
        val snapGrip = verifier.onObservation(
            initialCube, step0Move, obsRotatedBeforeTurn,
            com.cubeguide.app.vision.tracking.TrackingStatus.LOCKED_6DOF, true, 1050L
        )
        assertEquals(com.cubeguide.app.vision.tracking.VerificationState.WAITING, snapGrip.state)
        assertEquals(rotatedGrip.id, snapGrip.activeOrientation.id)

        // 4. Subsequent frame reuses lightweight optical flow instead of neural redetection
        assertEquals(HybridFrameAction.TRACK_WITH_OPTICAL_FLOW, scheduler.decide(true, 0.91f, false, pocoHigh, 1083L))

        // 5. User performs intentional WRONG turn on an observable side layer (physical R/L/U/D in rotatedGrip)
        //    -> caught & paused with Undo correction + observed state
        val wrongCanon = com.cubeguide.app.model.CubeMove.ALL_18.first { m ->
            val viewFace = rotatedGrip.remapCanonicalMoveToView(m).face
            m.face != step0Move.face && viewFace != com.cubeguide.app.model.Face.B && viewFace != com.cubeguide.app.model.Face.F
        }
        val wrongState = initialCube.applyMove(wrongCanon)
        val obsWrong = rotatedGrip.applyToState(wrongState).faceStickers(com.cubeguide.app.model.Face.F)
        verifier.onObservation(initialCube, step0Move, obsWrong, com.cubeguide.app.vision.tracking.TrackingStatus.LOCKED_6DOF, true, 1300L)
        val snapWrong = verifier.onObservation(initialCube, step0Move, obsWrong, com.cubeguide.app.vision.tracking.TrackingStatus.LOCKED_6DOF, true, 1550L)
        assertEquals(com.cubeguide.app.vision.tracking.VerificationState.WRONG_MOVE, snapWrong.state)
        assertEquals(wrongState, snapWrong.observedWrongCubeState)

        // 6. Tracking lost -> hides AR arrow & preserves 3D fallback; next frame triggers immediate reacquisition
        val snapLost = verifier.onObservation(initialCube, step0Move, null, com.cubeguide.app.vision.tracking.TrackingStatus.LOST_FALLBACK, true, 1800L)
        assertEquals(com.cubeguide.app.vision.tracking.VerificationState.TRACKING_LOST, snapLost.state)
        assertEquals(HybridFrameAction.RUN_FULL_REDETECTION, scheduler.decide(false, 0f, true, pocoHigh, 1850L))

        // 7. Reacquired after user executes the actual correct move -> CONFIRMED!
        val obsCorrect = rotatedGrip.applyToState(step1State).faceStickers(com.cubeguide.app.model.Face.F)
        verifier.onObservation(initialCube, step0Move, obsCorrect, com.cubeguide.app.vision.tracking.TrackingStatus.LOCKED_6DOF, true, 2000L)
        val snapConfirmed = verifier.onObservation(initialCube, step0Move, obsCorrect, com.cubeguide.app.vision.tracking.TrackingStatus.LOCKED_6DOF, true, 2260L)
        assertEquals(com.cubeguide.app.vision.tracking.VerificationState.CONFIRMED, snapConfirmed.state)
    }

    @Test
    fun mobileNetV3TensorContractValidatorAcceptsExactShapeAndRejectsMismatches() {
        assertEquals(
            null,
            MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(1, 320, 320, 3), intArrayOf(1, 4, 11))
        )
        assertEquals(
            null,
            MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(1, 256, 256, 3), intArrayOf(1, 4, 11))
        )
        // Wrong channels, non-square input, wrong output stride, or wrong tensor rank must be rejected
        assertTrue(MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(1, 320, 320, 1), intArrayOf(1, 4, 11)) != null)
        assertTrue(MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(1, 320, 240, 3), intArrayOf(1, 4, 11)) != null)
        assertTrue(MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(1, 320, 320, 3), intArrayOf(1, 4, 10)) != null)
        assertTrue(MobileNetV3KeypointDecoder.validateTensorContract(intArrayOf(320, 320, 3), intArrayOf(1, 4, 11)) != null)
    }
}
