package com.cubeguide.app

import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.OneEuroPoseFilter
import com.cubeguide.app.vision.tracking.OneEuroScalarFilter
import com.cubeguide.app.vision.tracking.Quat
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

class TrackingAndMoveVerificationTest {

    @Test
    fun oneEuroFilterSuppressesJitterAndTracksFastMotion() {
        val filter = OneEuroScalarFilter(minCutoffHz = 1.0, beta = 0.05)
        var maxStaticError = 0.0
        // Static signal at 1.0 with ±0.05 tremor at 30 Hz
        for (i in 0 until 60) {
            val noisy = 1.0 + if (i % 2 == 0) 0.05 else -0.05
            val out = filter.filter(noisy, i / 30.0)
            if (i > 15) {
                maxStaticError = maxOf(maxStaticError, abs(out - 1.0))
            }
        }
        assertTrue("Expected jitter attenuation < 0.025, got $maxStaticError", maxStaticError < 0.025)

        // Rapid step to 10.0 should converge cleanly
        var tracked = 0.0
        for (i in 60 until 95) {
            tracked = filter.filter(10.0, i / 30.0)
        }
        assertTrue("Expected fast convergence near 10.0, got $tracked", tracked > 9.6)
    }

    @Test
    fun oneEuroPoseFilterPreservesUnitQuaternion() {
        val pf = OneEuroPoseFilter()
        val q1 = Quat(1.0, 0.0, 0.0, 0.0)
        val q2 = Quat(0.9238795, 0.0, 0.3826834, 0.0) // 45 deg around Y
        val (_, out1) = pf.filter(0.0, 0.0, 0.25, q1, 0.0)
        val (_, out2) = pf.filter(0.01, -0.01, 0.26, q2, 0.033)
        assertEquals(1.0, kotlin.math.sqrt(out1.w * out1.w + out1.x * out1.x + out1.y * out1.y + out1.z * out1.z), 1e-6)
        assertEquals(1.0, kotlin.math.sqrt(out2.w * out2.w + out2.x * out2.x + out2.y * out2.y + out2.z * out2.z), 1e-6)
    }

    @Test
    fun moveVerificationMachineConfirmsAfterSettleWindowAndRejectsSingleFrameNoise() {
        val (s0, _) = CubeState.randomScramble(14, seed = 7L)
        val target = CubeMove.parse("R'")!!
        val s1 = s0.applyMove(target)
        val machine = MoveVerificationMachine(settleWindowMs = 350L)

        // Frame 0: unchanged -> WAITING
        val f0 = machine.onObservation(s0, target, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
        assertEquals(VerificationState.WAITING, f0.state)

        // Frame at 1100ms: matches S1, but < 350ms settle -> MUST NOT auto-advance yet!
        val f1 = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1100L)
        assertEquals(VerificationState.WAITING, f1.state)

        // Frame at 1460ms: held >= 350ms -> CONFIRMED!
        val f2 = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1460L)
        assertEquals(VerificationState.CONFIRMED, f2.state)
    }

    @Test
    fun moveVerificationDetectsWrongDirectionAndWrongFaceWithUndoAndReplanState() {
        val (s0, _) = CubeState.randomScramble(15, seed = 11L)
        val target = CubeMove.parse("R'")!!
        val wrongDirMove = CubeMove.parse("R")!!
        val sWrong = s0.applyMove(wrongDirMove)

        val machine = MoveVerificationMachine(settleWindowMs = 300L)
        machine.onObservation(s0, target, sWrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 2000L)
        val settled = machine.onObservation(s0, target, sWrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 2350L)

        assertEquals(VerificationState.WRONG_MOVE, settled.state)
        assertEquals(wrongDirMove, settled.detectedWrongMove)
        assertEquals(CubeMove.parse("R'"), settled.undoCorrectionMove)
        assertEquals(sWrong, settled.observedWrongCubeState)
        assertTrue(settled.userMessage.contains("clockwise", ignoreCase = true))
    }

    @Test
    fun moveVerificationDetectsIncompleteHalfTurnAndWholeCubeRotationAndHiddenBackFace() {
        val (s0, _) = CubeState.randomScramble(12, seed = 19L)
        val halfTarget = CubeMove.parse("R2")!!
        val partialState = s0.applyMove(CubeMove.parse("R")!!)
        val machine = MoveVerificationMachine(settleWindowMs = 250L)

        // Incomplete R2 (only 90° done) -> prompts remaining quarter turn
        machine.onObservation(s0, halfTarget, partialState.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 100L)
        val halfSnap = machine.onObservation(s0, halfTarget, partialState.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 400L)
        assertEquals(VerificationState.WAITING, halfSnap.state)
        val remaining = halfSnap.halfTurnRemainingMove
        assertNotNull(remaining)
        assertEquals(Face.R, remaining!!.face)
        assertFalse(remaining.isHalfTurn)

        // Whole-cube rotation: user turns cube so R face is now facing camera -> R2 becomes F2!
        val rFront = CubeOrientation.findByFrontAndUp(Face.R, Face.U)!!
        val rotatedFront9 = rFront.applyToState(s0).faceStickers(Face.F)
        val rotSnap = machine.onObservation(s0, halfTarget, rotatedFront9, TrackingStatus.LOCKED_6DOF, true, 500L)
        assertEquals(VerificationState.WAITING, rotSnap.state)
        assertEquals("F2", rotSnap.remappedTargetMove?.notation)

        // Hidden Back-face move never deadlocks
        val backTarget = CubeMove.parse("B")!!
        val backMachine = MoveVerificationMachine()
        val backSnap = backMachine.onObservation(s0, backTarget, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 100L)
        assertTrue(backSnap.isHiddenBackFace)
        assertEquals(VerificationState.WAITING, backSnap.state)

        // Tracking lost state
        val lostSnap = backMachine.onObservation(s0, backTarget, null, TrackingStatus.LOST_FALLBACK, true, 200L)
        assertEquals(VerificationState.TRACKING_LOST, lostSnap.state)
    }

    @Test
    fun solverRepositoryPayloadReplayVerificationAndSolvedFastPath() = runBlocking {
        val repo = CubeSolverRepository()

        // Solved cube returns ProvenOptimal 0 moves without needing native library
        val solvedOut = repo.solve(CubeState.SOLVED, SolveMode.FAST_PRACTICAL, 250L, 1)
        assertTrue(solvedOut is SolveOutcome.Success)
        val ok = solvedOut as SolveOutcome.Success
        assertEquals(0, ok.moves.size)
        assertEquals(OptimalityStatus.PROVEN_OPTIMAL, ok.optimality)

        // Invalid cube is strictly blocked before solver invocation
        val badCube = CubeState.SOLVED.withSticker(7, CubeState.SOLVED[19]).withSticker(19, CubeState.SOLVED[7])
        val badOut = repo.solve(badCube, SolveMode.FAST_PRACTICAL, 250L, 1)
        assertTrue(badOut is SolveOutcome.Failure)

        // Payload parser enforces independent Kotlin replay verification!
        val scrambled = CubeState.SOLVED.applyMoves("R U")
        val canonical = scrambled.toCanonicalFaceletString()!!
        val goodPayload = CubeSolverRepository.parseAndVerifyNativePayload(
            initialState = scrambled,
            canonicalFacelet = canonical,
            mode = SolveMode.FAST_PRACTICAL,
            payload = "OK|FAST_PRACTICAL|12|5|1|0|U' R'",
            startedNs = System.nanoTime()
        )
        assertTrue(goodPayload is SolveOutcome.Success)
        assertTrue((goodPayload as SolveOutcome.Success).verifiedReplay)

        // Corrupted move payload that doesn't solve the cube MUST fail replay verification!
        val badPayload = CubeSolverRepository.parseAndVerifyNativePayload(
            initialState = scrambled,
            canonicalFacelet = canonical,
            mode = SolveMode.FAST_PRACTICAL,
            payload = "OK|FAST_PRACTICAL|12|5|1|0|F2 D2",
            startedNs = System.nanoTime()
        )
        assertTrue(badPayload is SolveOutcome.Failure)
    }
}
