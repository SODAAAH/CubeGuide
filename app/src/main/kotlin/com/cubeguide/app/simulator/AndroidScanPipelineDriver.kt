package com.cubeguide.app.simulator

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.hybrid.CubeBboxDetector
import com.cubeguide.app.vision.hybrid.NeuralFaceKeypointDetector
import com.cubeguide.app.vision.tracking.ArCubeTracker
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.CubeReconstructionResult
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScanGateReport
import com.cubeguide.app.vision.tracking.ScannerState
import com.cubeguide.app.vision.tracking.TrackingStatus
import org.opencv.core.CvType
import org.opencv.core.Mat

/**
 * Android runtime [RealScanPipelineDriver] driving the ACTUAL production [CubeFaceAnalyzer]
 * (bundled Stage-0 ONNX bbox + bundled Stage-A MobileNetV3-Small FP32 4-corner detector +
 * OpenCV 4.12 multi-cue fallback + CIELAB/CIEDE2000 + CubeScanPipeline).
 *
 * Receives strictly rendered RGB pixels from [RgbFramePacket] and NEVER accesses hidden
 * simulator ground truth.
 */
class AndroidScanPipelineDriver(
    neuralDetector: NeuralFaceKeypointDetector? = null,
    cubeBboxDetector: CubeBboxDetector? = null,
    private val runtimeProfile: AdaptiveRuntimeProfile? = null,
    autoHoldMs: Long = 180L
) : RealScanPipelineDriver {

    private val analyzer = CubeFaceAnalyzer(
        autoHoldMs = autoHoldMs,
        orderIndependentMode = true,
        neuralDetector = neuralDetector,
        cubeBboxDetector = cubeBboxDetector
    )

    override fun reset() {
        analyzer.resetHold()
    }

    private fun emptyFeedback(reason: String): ScanFrameFeedback = ScanFrameFeedback(
        scannerState = ScannerState.SEARCHING_FOR_CUBE,
        provisionalColors = List(9) { null },
        colorClassifications = emptyList(),
        labTiles = emptyList(),
        glareRatios = FloatArray(9),
        sharpnessScore = 0.0,
        quadDetected = false,
        gridMetrics = null,
        gateReport = ScanGateReport(false, false, false, false, false, false, false, reason),
        holdProgress = 0f,
        hintMessage = reason,
        canManualCapture = false,
        readyObservation = null
    )

    override fun processFrame(packet: RgbFramePacket): ScanFrameFeedback {
        val patch = packet.patch
        if (!OpenCvInitializer.ensureInitialized()) {
            return emptyFeedback("OpenCV unavailable")
        }
        val mat = Mat(patch.height, patch.width, CvType.CV_8UC3)
        return try {
            mat.put(0, 0, patch.rgb)
            analyzer.analyzeRgbMat(
                rgb = mat,
                nowMs = packet.timestampMs,
                maxCandidates = 6,
                enableMultiScaleHalfPass = true,
                runtimeProfile = runtimeProfile
            ) ?: emptyFeedback("Analyzer returned null")
        } finally {
            mat.release()
        }
    }

    override fun reconstructCompleteCube(): CubeReconstructionResult? = analyzer.reconstructCompleteCube()

    override fun registeredFacesCount(): Int = analyzer.registeredFaces().size

    override fun beginSingleFaceRescan(slotId: Int) = analyzer.beginSingleFaceRescan(slotId)

    override fun removeLastRegisteredFace(): Int? = analyzer.removeLastRegisteredFace()

    fun release() {
        analyzer.markClosing()
        analyzer.release()
    }
}

/**
 * Android runtime [RealMoveFrameObserver] driving the ACTUAL production [ArCubeTracker]
 * (bundled neural detectors + OpenCV Pyramidal Lucas-Kanade optical flow + SOLVEPNP_IPPE_SQUARE +
 * CIELAB calibrated color extraction) purely from rendered RGB pixels.
 */
class AndroidArMoveFrameObserver(
    neuralDetector: NeuralFaceKeypointDetector? = null,
    cubeBboxDetector: CubeBboxDetector? = null,
    private val runtimeProfile: AdaptiveRuntimeProfile? = null
) : RealMoveFrameObserver {

    private val tracker = ArCubeTracker(
        neuralDetector = neuralDetector,
        cubeBboxDetector = cubeBboxDetector
    )

    override fun observeFrontFaceColors(
        packet: RgbFramePacket,
        expectedState: CubeState,
        profile: CalibratedColorProfile
    ): Pair<TrackingStatus, List<CubeColor>?> {
        val pose = observeTrackedPose(packet, expectedState, profile, targetMove = null)
        return if (pose.status == TrackingStatus.LOCKED_6DOF && pose.observedFrontColors != null) {
            pose.status to pose.observedFrontColors
        } else {
            TrackingStatus.LOST_FALLBACK to null
        }
    }

    fun observeTrackedPose(
        packet: RgbFramePacket,
        expectedState: CubeState,
        profile: CalibratedColorProfile,
        targetMove: com.cubeguide.app.model.CubeMove? = null,
        stepGeneration: Long = -1L
    ): com.cubeguide.app.vision.tracking.TrackedCubePose {
        val patch = packet.patch
        if (!OpenCvInitializer.ensureInitialized()) {
            return com.cubeguide.app.vision.tracking.TrackedCubePose(
                status = TrackingStatus.LOST_FALLBACK,
                glModelViewMatrix = FloatArray(16),
                glProjectionMatrix = FloatArray(16),
                orientation24 = com.cubeguide.app.model.CubeOrientation.IDENTITY,
                observedFrontColors = null,
                reprojectionErrorPx = Double.POSITIVE_INFINITY,
                confidence = 0f,
                timestampMs = packet.timestampMs,
                stepGeneration = stepGeneration
            )
        }
        val mat = Mat(patch.height, patch.width, CvType.CV_8UC3)
        return try {
            mat.put(0, 0, patch.rgb)
            val intrinsics = CameraIntrinsics.defaultFor(patch.width, patch.height)
            tracker.processRgbMat(
                rgb = mat,
                rawIntrinsics = intrinsics,
                expectedState = expectedState,
                colorProfile = profile,
                targetMove = targetMove,
                nowMs = packet.timestampMs,
                runtimeProfile = runtimeProfile,
                stepGeneration = stepGeneration
            )
        } finally {
            mat.release()
        }
    }

    fun reset() {
        tracker.reset()
    }

    fun release() {
        tracker.markClosing()
        tracker.release()
    }
}
