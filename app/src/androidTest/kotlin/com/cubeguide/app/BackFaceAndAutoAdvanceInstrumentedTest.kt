package com.cubeguide.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.simulator.AndroidArMoveFrameObserver
import com.cubeguide.app.simulator.VirtualBackgroundKind
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualCubeFinish
import com.cubeguide.app.simulator.VirtualLightingPreset
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.vision.camera.FrameSourceKind
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.hybrid.OnnxCubeBboxDetector
import com.cubeguide.app.vision.hybrid.OnnxMobileNetV3FaceDetector
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.ProgressionDirective
import com.cubeguide.app.vision.tracking.SolveProgressionController
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationPhase
import com.cubeguide.app.vision.tracking.VerificationState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Android-runtime functional verification (ZERO screenshots!) running the ACTUAL production
 * OpenCV 4.12 + ONNX + MobileNetV3-Small FP32 `ArCubeTracker` against virtual-camera pixels for:
 *  - Back-face turnaround reacquisition (B -> B/U -> remapped F + restored AR arrow).
 *  - Physical move verification and automatic progression across 4 consecutive moves to SOLVED
 *    with zero manual Next taps.
 *  - Manual mode verification waiting cleanly for manual Next.
 */
@RunWith(AndroidJUnit4::class)
class BackFaceAndAutoAdvanceInstrumentedTest {

    @Test
    fun androidRuntimeArCubeTrackerReacquiresBackFaceAndAutoAdvancesToSolved() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue("OpenCV 4.12 native must initialize", OpenCvInitializer.ensureInitialized())

        val neural = OnnxMobileNetV3FaceDetector(ctx).apply { ensureLoaded() }
        val bbox = OnnxCubeBboxDetector(ctx).apply { ensureLoaded() }
        val runtimeProfile = DeviceCapabilityManager(ctx).currentProfile
        val observer = AndroidArMoveFrameObserver(
            neuralDetector = neural,
            cubeBboxDetector = bbox,
            runtimeProfile = runtimeProfile
        )

        try {
            val initialCube = CubeState.SOLVED.applyMoves("R' U F B'")
            val solution = listOf(
                CubeMove.parse("B")!!,
                CubeMove.parse("F'")!!,
                CubeMove.parse("U'")!!,
                CubeMove.parse("R")!!
            )
            val stepStates = ArrayList<CubeState>(solution.size + 1).apply {
                var s = initialCube
                add(s)
                for (m in solution) {
                    s = s.applyMove(m)
                    add(s)
                }
            }

            val machine = MoveVerificationMachine(
                settleWindowMs = 240L,
                orientationSettleWindowMs = 180L,
                autoRemapOrientation = true
            )
            val controller = SolveProgressionController()
            controller.startSolve(solution.size)
            val profile = CalibratedColorProfile.DEFAULT_PROVISIONAL

            var physicalCube = initialCube
            var cameraFace = Face.F
            var nowMs = 10_000L
            var stepIdx = 0
            var completed = false

            fun observe(step: Int, gen: Long, seed: Long): Pair<com.cubeguide.app.vision.tracking.TrackedCubePose, com.cubeguide.app.vision.tracking.VerificationSnapshot> {
                val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
                    cubeState = physicalCube,
                    pose = VirtualCubeCameraRenderer.poseFacingFace(cameraFace, distanceM = 0.245),
                    config = VirtualSceneConfig(
                        width = 360,
                        height = 640,
                        finish = VirtualCubeFinish.MATTE_STICKERED,
                        lighting = VirtualLightingPreset.DAYLIGHT,
                        background = VirtualBackgroundKind.WOOD_DESK,
                        noiseSigma = 1.2,
                        seed = seed
                    )
                )
                val pose = observer.observeTrackedPose(
                    packet = RgbFramePacket(rendered.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                    expectedState = stepStates[step],
                    profile = profile,
                    targetMove = solution[step],
                    stepGeneration = gen
                )
                val snap = machine.onObservation(
                    canonicalCurrentState = stepStates[step],
                    canonicalTargetMove = solution[step],
                    observedFront9 = pose.observedFrontColors,
                    trackingStatus = pose.status,
                    autoAdvanceEnabled = true,
                    nowMs = nowMs,
                    secondaryObservedFaces = pose.secondaryObservedFaces
                )
                nowMs += 110L
                return pose to snap
            }

            while (!completed) {
                val prog = controller.snapshot()
                val (_, initialSnap) = observe(stepIdx, prog.stepGeneration, seed = 8000L + stepIdx * 100L)
                var snap = initialSnap

                if (snap.isHiddenBackFace) {
                    cameraFace = solution[stepIdx].face
                    var reacquired = false
                    for (f in 0 until 10) {
                        val (pose, s) = observe(stepIdx, prog.stepGeneration, seed = 8100L + stepIdx * 100L + f)
                        snap = s
                        if (pose.status == TrackingStatus.LOCKED_6DOF && !snap.isHiddenBackFace && snap.activeOrientation.frontFace == cameraFace) {
                            reacquired = true
                            break
                        }
                    }
                    assertTrue("Android ArCubeTracker must reacquire exposed back face on step $stepIdx", reacquired)
                    assertEquals(Face.F, snap.remappedTargetMove!!.face)
                    assertTrue(
                        UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, snap.isHiddenBackFace, snap.activeOrientation, snap.activeOrientation)
                    )
                }

                // Perform physical turn
                val canonical = snap.activeOrientation.remapViewMoveToCanonical(snap.remappedTargetMove!!)
                assertEquals(solution[stepIdx], canonical)
                physicalCube = physicalCube.applyMove(canonical)

                var advanced = false
                for (f in 0 until 12) {
                    val (pose, s) = observe(stepIdx, prog.stepGeneration, seed = 8500L + stepIdx * 100L + f)
                    assertEquals(prog.stepGeneration, pose.stepGeneration)
                    val (dir, sched) = controller.onVerificationResult(s, pose.stepGeneration, autoAdvanceEnabled = true)
                    if (dir == ProgressionDirective.SCHEDULE_AUTO_ADVANCE) {
                        val (commitDir, nextProg) = controller.commitStepAdvance(fromAutoVerify = true, expectedGeneration = sched.stepGeneration)
                        if (commitDir == ProgressionDirective.SOLVE_COMPLETED) {
                            completed = true
                        } else {
                            assertEquals(ProgressionDirective.STEP_ADVANCED, commitDir)
                            stepIdx = nextProg.currentStepIndex
                            machine.resetForStep(s.activeOrientation)
                        }
                        advanced = true
                        break
                    }
                }
                assertTrue("Android ArCubeTracker must verify and auto-advance step $stepIdx", advanced)
            }

            assertEquals(CubeState.SOLVED, physicalCube)
            assertTrue(controller.snapshot().isCompleted)
        } finally {
            observer.release()
            neural.release()
            bbox.release()
        }
    }

    @Test
    fun androidRuntimeManualModeVerifiesWithoutAutoAdvancing() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        assertTrue(OpenCvInitializer.ensureInitialized())
        val observer = AndroidArMoveFrameObserver(runtimeProfile = DeviceCapabilityManager(ctx).currentProfile)
        try {
            val s0 = CubeState.SOLVED.applyMoves("R' U'")
            val target = CubeMove.parse("U")!!
            val s1 = s0.applyMove(target)
            val machine = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 150L, autoRemapOrientation = true)
            val controller = SolveProgressionController()
            val prog = controller.startSolve(2)
            val profile = CalibratedColorProfile.DEFAULT_PROVISIONAL

            var nowMs = 20_000L
            var sawManualVerified = false
            for (f in 0 until 10) {
                val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
                    cubeState = s1,
                    pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, distanceM = 0.245),
                    config = VirtualSceneConfig(seed = 9100L + f)
                )
                val pose = observer.observeTrackedPose(
                    RgbFramePacket(rendered.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                    expectedState = s0,
                    profile = profile,
                    targetMove = target,
                    stepGeneration = prog.stepGeneration
                )
                val snap = machine.onObservation(
                    canonicalCurrentState = s0,
                    canonicalTargetMove = target,
                    observedFront9 = pose.observedFrontColors,
                    trackingStatus = pose.status,
                    autoAdvanceEnabled = false,
                    nowMs = nowMs,
                    secondaryObservedFaces = pose.secondaryObservedFaces
                )
                nowMs += 110L
                assertNotEquals(VerificationState.CONFIRMED, snap.state)
                val (dir, _) = controller.onVerificationResult(snap, pose.stepGeneration, autoAdvanceEnabled = false)
                assertNotEquals(ProgressionDirective.SCHEDULE_AUTO_ADVANCE, dir)
                if (snap.phase == VerificationPhase.MOVE_COMPLETE_MANUAL && dir == ProgressionDirective.WAIT_FOR_MANUAL_NEXT) {
                    sawManualVerified = true
                    break
                }
            }
            assertTrue("Manual mode must verify move via real ArCubeTracker and wait for manual Next", sawManualVerified)
            assertEquals(0, controller.snapshot().currentStepIndex)
        } finally {
            observer.release()
        }
    }
}
