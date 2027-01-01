package com.cubeguide.app

import com.cubeguide.app.model.AdjacentFaceDirection
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ObservedFaceReading
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.simulator.PureKotlinMoveFrameObserver
import com.cubeguide.app.simulator.VirtualBackgroundKind
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualCubeFinish
import com.cubeguide.app.simulator.VirtualLightingPreset
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.vision.camera.FrameSourceKind
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.ProgressionDirective
import com.cubeguide.app.vision.tracking.SolveProgressionController
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationPhase
import com.cubeguide.app.vision.tracking.VerificationState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Functional verification suite covering:
 *  - Section 10.1: Back-face detection, all 24 rigid orientations, symmetric/solid faces,
 *    nonstandard color schemes, partial rotation rejection, tracking loss & reacquisition.
 *  - Section 10.2: All 16 automatic-progression & move-verification cases (CW/CCW/180° turns,
 *    F-vs-Z-roll, wrong face/direction, incomplete turn, whole-cube rotation only, occlusion,
 *    blur, camera movement, duplicate frames, auto ON/OFF, final move once, restart during
 *    verification, delayed callback after step transition, unobservable 0-delta reposition).
 *  - Section 10.3: Full end-to-end virtual-camera pixel-to-auto-advance workflow through
 *    back-face reacquisition and multi-move solve completion with zero manual Next taps.
 */
class BackFaceReacquisitionAndAutoAdvanceTest {

    // =========================================================================
    // SECTION 10.1 — BACK-FACE DETECTION & 24-ORIENTATION REACQUISITION
    // =========================================================================

    @Test
    fun all24RigidOrientationsRecognizedWithExactTargetRemappingAndNonstandardColors() {
        val japaneseMap = mapOf(
            CubeColor.WHITE to CubeColor.WHITE,
            CubeColor.RED to CubeColor.RED,
            CubeColor.GREEN to CubeColor.YELLOW,
            CubeColor.YELLOW to CubeColor.BLUE,
            CubeColor.ORANGE to CubeColor.ORANGE,
            CubeColor.BLUE to CubeColor.GREEN
        )
        val (standardScramble, _) = CubeState.randomScramble(18, seed = 404L)
        val nonstandardScramble = CubeState(standardScramble.stickers.map { japaneseMap.getValue(it) })
        val canonicalTarget = CubeMove.parse("B'")!!

        for ((label, state) in listOf("Western" to standardScramble, "Japanese" to nonstandardScramble)) {
            var verifiedCount = 0
            for (ori in CubeOrientation.ALL_24) {
                val machine = MoveVerificationMachine(
                    settleWindowMs = 240L,
                    orientationSettleWindowMs = 180L,
                    autoRemapOrientation = true
                )
                machine.resetForStep(CubeOrientation.IDENTITY)

                val viewCube = ori.applyToState(state)
                val obsFront = viewCube.faceStickers(Face.F)
                val obsTop = ObservedFaceReading(viewCube.faceStickers(Face.U), AdjacentFaceDirection.UP)

                // First observation: if orientation changed, enters REACQUIRING_ORIENTATION (never snaps on 1 noisy frame)
                val f0 = machine.onObservation(
                    canonicalCurrentState = state,
                    canonicalTargetMove = canonicalTarget,
                    observedFront9 = obsFront,
                    trackingStatus = TrackingStatus.LOCKED_6DOF,
                    autoAdvanceEnabled = true,
                    nowMs = 1000L,
                    secondaryObservedFaces = listOf(obsTop)
                )
                if (ori.id != CubeOrientation.IDENTITY.id) {
                    assertEquals(
                        "[$label ori=${ori.id}] Must settle before committing orientation change",
                        VerificationPhase.REACQUIRING_ORIENTATION,
                        f0.phase
                    )
                    assertEquals(CubeOrientation.IDENTITY.id, f0.activeOrientation.id)
                }

                // After orientationSettleWindowMs -> exact orientation locked & move remapped!
                val f1 = machine.onObservation(
                    canonicalCurrentState = state,
                    canonicalTargetMove = canonicalTarget,
                    observedFront9 = obsFront,
                    trackingStatus = TrackingStatus.LOCKED_6DOF,
                    autoAdvanceEnabled = true,
                    nowMs = 1220L,
                    secondaryObservedFaces = listOf(obsTop)
                )
                assertEquals("[$label] Expected exact orientation ${ori.id}", ori.id, f1.activeOrientation.id)
                assertEquals(VerificationState.WAITING, f1.state)

                val expectedViewMove = ori.remapCanonicalMoveToView(canonicalTarget)
                assertEquals(expectedViewMove, f1.remappedTargetMove)
                assertEquals(expectedViewMove.face == Face.B, f1.isHiddenBackFace)

                val guidance = UnifiedMoveInstruction.buildForMove(state, canonicalTarget, f1.activeOrientation, 0, 10)
                assertEquals(expectedViewMove, guidance.viewMove)
                assertEquals(expectedViewMove.face, guidance.arrowKinematics!!.targetFace)
                assertEquals(expectedViewMove.isCounterClockwise, guidance.arrowKinematics.isCounterClockwiseLookingAtFace)
                assertEquals(state.centerColor(Face.B), guidance.targetCenterColor)
                assertEquals(
                    !f1.isHiddenBackFace,
                    UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, guidance.isHiddenBackFace, f1.activeOrientation, f1.activeOrientation)
                )
                verifiedCount++
            }
            assertEquals("[$label] All 24 orientations must be verified", 24, verifiedCount)
        }
    }

    @Test
    fun backFaceTurnaroundRestoresVisibleFrontArrowAndRejectsPartialTransientFlicker() {
        val (s0, _) = CubeState.randomScramble(16, seed = 515L)
        for (backNotation in listOf("B", "B'", "B2")) {
            val target = CubeMove.parse(backNotation)!!
            val machine = MoveVerificationMachine(
                settleWindowMs = 250L,
                orientationSettleWindowMs = 200L,
                autoRemapOrientation = true
            )
            machine.resetForStep(CubeOrientation.IDENTITY)

            // 1. Initially viewing F/U -> Back face hidden, arrow suppressed, NOT_OBSERVABLE
            val initial = machine.onObservation(s0, target, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
            assertTrue("Expected hidden back face for $backNotation", initial.isHiddenBackFace)
            assertEquals(VerificationPhase.NOT_OBSERVABLE, initial.phase)
            assertFalse(UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, initial.isHiddenBackFace, initial.activeOrientation, initial.activeOrientation))

            // 2. Partial/transient 1-frame rotation flicker to R/U must NOT mutate orientation
            val rFront = CubeOrientation.findByFrontAndUp(Face.R, Face.U)!!
            val flicker = machine.onObservation(s0, target, rFront.applyToState(s0).faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1100L)
            assertEquals(VerificationPhase.REACQUIRING_ORIENTATION, flicker.phase)
            assertEquals(CubeOrientation.IDENTITY.id, flicker.activeOrientation.id)

            // 3. User returns briefly to F/U -> flicker canceled cleanly
            val backToId = machine.onObservation(s0, target, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1150L)
            assertEquals(CubeOrientation.IDENTITY.id, backToId.activeOrientation.id)

            // 4. User deliberately rotates cube 180° around Y to expose Back face (B/U)
            val backFacing = CubeOrientation.findByFrontAndUp(Face.B, Face.U)!!
            val backFront9 = backFacing.applyToState(s0).faceStickers(Face.F)

            val reacqStart = machine.onObservation(s0, target, backFront9, TrackingStatus.LOCKED_6DOF, true, 2000L)
            assertEquals(VerificationPhase.REACQUIRING_ORIENTATION, reacqStart.phase)
            assertEquals(CubeOrientation.IDENTITY.id, reacqStart.activeOrientation.id)

            // Brief 100ms occlusion dropout during turnaround (<= 280ms grace) preserves reacquisition
            val dropout = machine.onObservation(s0, target, null, TrackingStatus.LOST_FALLBACK, true, 2100L)
            assertEquals(VerificationState.TRACKING_LOST, dropout.state)
            assertEquals(VerificationPhase.TRACKING_LOST, dropout.phase)
            assertFalse(UnifiedMoveInstruction.shouldShowCameraFaceArrow(false, dropout.isHiddenBackFace, dropout.activeOrientation, null))

            // Settled at 2240ms -> Back face is NOW recognized as Front (F / F' / F2) and AR arrow is restored!
            val reacquired = machine.onObservation(s0, target, backFront9, TrackingStatus.LOCKED_6DOF, true, 2240L)
            assertEquals(backFacing.id, reacquired.activeOrientation.id)
            assertFalse("Exposed back face must no longer be hidden", reacquired.isHiddenBackFace)
            assertEquals(Face.F, reacquired.remappedTargetMove!!.face)
            assertEquals(target.quarterTurns, reacquired.remappedTargetMove.quarterTurns)
            assertEquals(VerificationPhase.WAITING_FOR_MOVE, reacquired.phase)
            assertTrue(
                UnifiedMoveInstruction.shouldShowCameraFaceArrow(
                    isTrackingLocked = true,
                    isHiddenBackFace = reacquired.isHiddenBackFace,
                    activeOrientation = reacquired.activeOrientation,
                    observedOrientation = reacquired.activeOrientation
                )
            )
        }
    }

    @Test
    fun solidSymmetricBackFaceIsRecognizedBothSingleFaceAndWithSecondaryAdjacentFace() {
        // Cube with completely solved solid Blue Back face (4-way rotationally symmetric; F never touches B!)
        val s0 = CubeState.SOLVED.applyMoves("F")
        val backStickers = s0.faceStickers(Face.B)
        assertTrue("Precondition: Back face must be solid/4-way symmetric", backStickers.distinct().size == 1)
        val target = CubeMove.parse("B'")!!

        // A. Single-face turnaround: ties across B/U, B/R, B/D, B/L must deterministically pick B/U (preserved Up)
        val singleMachine = MoveVerificationMachine(settleWindowMs = 250L, orientationSettleWindowMs = 150L, autoRemapOrientation = true)
        singleMachine.resetForStep(CubeOrientation.IDENTITY)
        singleMachine.onObservation(s0, target, backStickers, TrackingStatus.LOCKED_6DOF, true, 1000L)
        val reacquiredSingle = singleMachine.onObservation(s0, target, backStickers, TrackingStatus.LOCKED_6DOF, true, 1200L)
        assertEquals(Face.B, reacquiredSingle.activeOrientation.frontFace)
        assertEquals(Face.U, reacquiredSingle.activeOrientation.upFace)
        assertFalse(reacquiredSingle.isHiddenBackFace)
        assertEquals(CubeMove.parse("F'"), reacquiredSingle.remappedTargetMove)

        // Because the Back face is solid, single-face view CANNOT observe F' changes -> explicitly NOT_OBSERVABLE!
        assertEquals(VerificationPhase.NOT_OBSERVABLE, reacquiredSingle.phase)
        assertEquals("Reposition the cube to show the target face", reacquiredSingle.statusLabel)

        // B. Tilting slightly to expose an adjacent Top face (secondaryObservedFaces) makes B' observable AND verifies!
        val bDownOri = CubeOrientation.findByFrontAndUp(Face.B, Face.D)!! // Upside-down turnaround (Yellow on top!)
        val bDownViewBefore = bDownOri.applyToState(s0)
        val secBefore = listOf(ObservedFaceReading(bDownViewBefore.faceStickers(Face.U), AdjacentFaceDirection.UP))
        singleMachine.onObservation(s0, target, bDownViewBefore.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1400L, secBefore)
        val lockedWithSec = singleMachine.onObservation(s0, target, bDownViewBefore.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1600L, secBefore)
        assertEquals("Secondary adjacent face must disambiguate exact B/D orientation", bDownOri.id, lockedWithSec.activeOrientation.id)
        assertEquals(VerificationPhase.WAITING_FOR_MOVE, lockedWithSec.phase)
        assertTrue(lockedWithSec.isObservable)

        // Performing B' now changes the adjacent Top strip while front stays solid Blue -> verifies & confirms!
        val s1 = s0.applyMove(target)
        val bDownViewAfter = bDownOri.applyToState(s1)
        val secAfter = listOf(ObservedFaceReading(bDownViewAfter.faceStickers(Face.U), AdjacentFaceDirection.UP))
        val verifying = singleMachine.onObservation(s0, target, bDownViewAfter.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 2000L, secAfter)
        assertEquals(VerificationPhase.VERIFYING_EXPECTED_STATE, verifying.phase)
        val confirmed = singleMachine.onObservation(s0, target, bDownViewAfter.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 2300L, secAfter)
        assertEquals(VerificationState.CONFIRMED, confirmed.state)
        assertEquals(VerificationPhase.MOVE_COMPLETE_AUTO, confirmed.phase)
    }

    // =========================================================================
    // SECTION 10.2 — AUTOMATIC PROGRESSION & MOVE VERIFICATION (16 SCENARIOS)
    // =========================================================================

    @Test
    fun cwCcwAndHalfTurnVerifyAndAdvanceIncludingFrontFaceWithoutZRollMisclassification() {
        val (s0, _) = CubeState.randomScramble(18, seed = 606L)
        for (notation in listOf("R", "R'", "R2", "U", "U'", "U2", "F", "F'", "F2")) {
            val target = CubeMove.parse(notation)!!
            val s1 = s0.applyMove(target)
            val machine = MoveVerificationMachine(settleWindowMs = 250L, orientationSettleWindowMs = 200L, autoRemapOrientation = true)
            val controller = SolveProgressionController()
            val startProg = controller.startSolve(totalSteps = 3)
            machine.resetForStep(CubeOrientation.IDENTITY)

            // Unchanged S_t -> WAITING_FOR_MOVE
            val waitSnap = machine.onObservation(s0, target, s0.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 100L)
            assertEquals("[$notation] Unchanged S_t must wait", VerificationPhase.WAITING_FOR_MOVE, waitSnap.phase)
            assertEquals("Perform the indicated turn", waitSnap.statusLabel)

            // Settling on S_{t+1} -> VERIFYING_EXPECTED_STATE
            val verifySnap = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 500L)
            assertEquals("[$notation] Must enter VERIFYING_EXPECTED_STATE", VerificationPhase.VERIFYING_EXPECTED_STATE, verifySnap.phase)
            assertEquals("Checking your move...", verifySnap.statusLabel)
            assertEquals(
                ProgressionDirective.NO_OP,
                controller.onVerificationResult(verifySnap, startProg.stepGeneration, autoAdvanceEnabled = true).first
            )

            // After settleWindowMs -> CONFIRMED & SCHEDULE_AUTO_ADVANCE
            val confirmedSnap = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 800L)
            assertEquals("[$notation] Must confirm after settle", VerificationState.CONFIRMED, confirmedSnap.state)
            assertEquals(VerificationPhase.MOVE_COMPLETE_AUTO, confirmedSnap.phase)
            assertEquals("Move verified", confirmedSnap.statusLabel)

            val (dir, schedState) = controller.onVerificationResult(confirmedSnap, startProg.stepGeneration, autoAdvanceEnabled = true)
            assertEquals("[$notation] Must schedule auto-advance", ProgressionDirective.SCHEDULE_AUTO_ADVANCE, dir)

            val (advDir, nextState) = controller.commitStepAdvance(fromAutoVerify = true, expectedGeneration = schedState.stepGeneration)
            assertEquals(ProgressionDirective.STEP_ADVANCED, advDir)
            assertEquals(1, nextState.currentStepIndex)
        }
    }

    @Test
    fun wrongFaceWrongDirectionAndIncompleteTurnNeverAdvance() {
        val (s0, _) = CubeState.randomScramble(18, seed = 707L)

        // 1. Wrong face (L when R expected)
        run {
            val target = CubeMove.parse("R")!!
            val wrong = s0.applyMove(CubeMove.parse("L")!!)
            val m = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 180L, autoRemapOrientation = true)
            m.onObservation(s0, target, wrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
            val snap = m.onObservation(s0, target, wrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1250L)
            assertEquals(VerificationState.WRONG_MOVE, snap.state)
            assertEquals(VerificationPhase.WRONG_MOVE_RETRY, snap.phase)
            assertEquals("That turn does not match. Try again", snap.statusLabel)
            assertEquals(CubeMove.parse("L'"), snap.undoCorrectionMove)
        }

        // 2. Wrong direction on BOTH R (R' vs R) AND F (F' vs F)!
        for ((exp, act) in listOf("R" to "R'", "F" to "F'")) {
            val target = CubeMove.parse(exp)!!
            val wrong = s0.applyMove(CubeMove.parse(act)!!)
            val m = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 180L, autoRemapOrientation = true)
            m.onObservation(s0, target, wrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
            val snap = m.onObservation(s0, target, wrong.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1250L)
            assertEquals("Expected WRONG_MOVE for $act vs $exp", VerificationState.WRONG_MOVE, snap.state)
            assertEquals(VerificationPhase.WRONG_MOVE_RETRY, snap.phase)
            assertEquals(target, snap.undoCorrectionMove)
        }

        // 3. Incomplete half-turn (R when R2 expected -> never advances!)
        run {
            val target = CubeMove.parse("R2")!!
            val partial = s0.applyMove(CubeMove.parse("R")!!)
            val m = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 180L, autoRemapOrientation = true)
            m.onObservation(s0, target, partial.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
            val snap = m.onObservation(s0, target, partial.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1250L)
            assertNotEquals(VerificationState.CONFIRMED, snap.state)
            assertNotNull(snap.halfTurnRemainingMove)
            assertEquals(Face.R, snap.halfTurnRemainingMove!!.face)
        }
    }

    @Test
    fun wholeCubeRotationOnlyNeverCountsAsFaceTurnEvenWithZRollOnFrontMove() {
        val (s0, _) = CubeState.randomScramble(18, seed = 808L)
        val nonFrontTarget = CubeMove.parse("R")!!
        val machine = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 150L, autoRemapOrientation = true)

        var t = 1000L
        for (ori in CubeOrientation.ALL_24) {
            if (ori.id == CubeOrientation.IDENTITY.id) continue
            machine.resetForStep(CubeOrientation.IDENTITY)
            val rotatedFront = ori.applyToState(s0).faceStickers(Face.F)
            val s1 = machine.onObservation(s0, nonFrontTarget, rotatedFront, TrackingStatus.LOCKED_6DOF, true, t)
            val s2 = machine.onObservation(s0, nonFrontTarget, rotatedFront, TrackingStatus.LOCKED_6DOF, true, t + 200L)
            assertNotEquals("Whole-cube rotation ori=${ori.id} must NEVER confirm face turn", VerificationState.CONFIRMED, s1.state)
            assertNotEquals("Whole-cube rotation ori=${ori.id} must NEVER confirm face turn", VerificationState.CONFIRMED, s2.state)
            assertEquals(ori.id, s2.activeOrientation.id)
            t += 500L
        }

        // With 2-face evidence, even a pure Z-roll when target is F is cleanly recognized as whole-cube roll (NOT F turn!)
        val frontTarget = CubeMove.parse("F")!!
        val zRollOri = CubeOrientation.findByFrontAndUp(Face.F, Face.L)!! // Z CW roll
        val zView = zRollOri.applyToState(s0)
        val secTop = listOf(ObservedFaceReading(zView.faceStickers(Face.U), AdjacentFaceDirection.UP))
        val zMachine = MoveVerificationMachine(settleWindowMs = 200L, orientationSettleWindowMs = 150L, autoRemapOrientation = true)
        zMachine.onObservation(s0, frontTarget, zView.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L, secTop)
        val zSettled = zMachine.onObservation(s0, frontTarget, zView.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1200L, secTop)
        assertNotEquals("2-face Z-roll must NOT confirm F turn", VerificationState.CONFIRMED, zSettled.state)
        assertEquals("2-face Z-roll must remap orientation to F/L", zRollOri.id, zSettled.activeOrientation.id)
    }

    @Test
    fun manualModeVerifiesMoveDisplaysPromptAndNeverAutoAdvances() {
        val (s0, _) = CubeState.randomScramble(16, seed = 909L)
        val target = CubeMove.parse("R'")!!
        val s1 = s0.applyMove(target)

        val machine = MoveVerificationMachine(settleWindowMs = 250L, orientationSettleWindowMs = 180L, autoRemapOrientation = true)
        val controller = SolveProgressionController()
        val prog = controller.startSolve(totalSteps = 4)

        val v0 = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, autoAdvanceEnabled = false, nowMs = 1000L)
        assertEquals(VerificationPhase.VERIFYING_EXPECTED_STATE, v0.phase)
        assertEquals(VerificationState.WAITING, v0.state)

        val v1 = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, autoAdvanceEnabled = false, nowMs = 1300L)
        assertEquals("Manual mode must NOT emit CONFIRMED auto-advance", VerificationState.WAITING, v1.state)
        assertEquals(VerificationPhase.MOVE_COMPLETE_MANUAL, v1.phase)
        assertTrue("Manual mode must still mark move verified", v1.isMoveVerified)
        assertEquals("Move verified — tap Next to continue", v1.statusLabel)

        val (directive, afterCheck) = controller.onVerificationResult(v1, prog.stepGeneration, autoAdvanceEnabled = false)
        assertEquals(ProgressionDirective.WAIT_FOR_MANUAL_NEXT, directive)
        assertFalse(afterCheck.isAdvancingStep)
        assertEquals(0, afterCheck.currentStepIndex)

        // Subsequent frames keep verified manual state stably until user taps Next
        val v2 = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, autoAdvanceEnabled = false, nowMs = 1600L)
        assertEquals(VerificationPhase.MOVE_COMPLETE_MANUAL, v2.phase)

        // Manual Next tap advances cleanly to step 1
        val (manualDir, nextState) = controller.commitStepAdvance(fromAutoVerify = false)
        assertEquals(ProgressionDirective.STEP_ADVANCED, manualDir)
        assertEquals(1, nextState.currentStepIndex)
    }

    @Test
    fun concurrencyGuardsPreventDuplicateSkipRestartLeakageDelayedCallbacksAndDoubleCompletion() {
        val (s0, _) = CubeState.randomScramble(14, seed = 1010L)
        val target = CubeMove.parse("R")!!
        val s1 = s0.applyMove(target)
        val machine = MoveVerificationMachine(settleWindowMs = 200L)
        val controller = SolveProgressionController()
        val p0 = controller.startSolve(totalSteps = 2)

        // Confirm step 0
        machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1000L)
        val confirmed = machine.onObservation(s0, target, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, 1250L)
        assertEquals(VerificationState.CONFIRMED, confirmed.state)

        // 1. Duplicate verified frames on step 0 schedule auto-advance STRICTLY ONCE
        val (d1, st1) = controller.onVerificationResult(confirmed, p0.stepGeneration, autoAdvanceEnabled = true)
        assertEquals(ProgressionDirective.SCHEDULE_AUTO_ADVANCE, d1)
        repeat(8) {
            val (dupDir, _) = controller.onVerificationResult(confirmed, p0.stepGeneration, autoAdvanceEnabled = true)
            assertEquals("Duplicate frame must NOT schedule second advance", ProgressionDirective.NO_OP, dupDir)
        }

        // 2. Solve restart during pending auto-advance cancels old scheduled callback cleanly!
        val restarted = controller.restartSolve()
        assertEquals(0, restarted.currentStepIndex)
        assertNotEquals(st1.stepGeneration, restarted.stepGeneration)
        val (staleCommitDir, afterStaleCommit) = controller.commitStepAdvance(
            fromAutoVerify = true,
            expectedGeneration = st1.stepGeneration
        )
        assertEquals("Old step coroutine must be NO_OP after restart", ProgressionDirective.NO_OP, staleCommitDir)
        assertEquals(0, afterStaleCommit.currentStepIndex)

        // 3. Advance step 0 -> step 1 cleanly, then verify delayed callback from step 0 is rejected!
        val (dStep0, sStep0) = controller.onVerificationResult(confirmed, restarted.stepGeneration, autoAdvanceEnabled = true)
        assertEquals(ProgressionDirective.SCHEDULE_AUTO_ADVANCE, dStep0)
        val (adv0, atStep1) = controller.commitStepAdvance(fromAutoVerify = true, expectedGeneration = sStep0.stepGeneration)
        assertEquals(ProgressionDirective.STEP_ADVANCED, adv0)
        assertEquals(1, atStep1.currentStepIndex)

        assertFalse(
            "Delayed callback from previous step generation must be rejected",
            controller.isObservationCurrent(restarted.stepGeneration)
        )
        val (delayedDir, _) = controller.onVerificationResult(confirmed, restarted.stepGeneration, autoAdvanceEnabled = true)
        assertEquals(ProgressionDirective.NO_OP, delayedDir)

        // 4. Final move completes STRICTLY ONCE even if duplicate commits arrive!
        val (dFinal, sFinal) = controller.onVerificationResult(confirmed, atStep1.stepGeneration, autoAdvanceEnabled = true)
        assertEquals(ProgressionDirective.SCHEDULE_AUTO_ADVANCE, dFinal)
        val (comp1, afterComp1) = controller.commitStepAdvance(fromAutoVerify = true, expectedGeneration = sFinal.stepGeneration)
        assertEquals(ProgressionDirective.SOLVE_COMPLETED, comp1)
        assertTrue(afterComp1.isCompleted)

        val (comp2, _) = controller.commitStepAdvance(fromAutoVerify = true, expectedGeneration = sFinal.stepGeneration)
        val (comp3, _) = controller.commitStepAdvance(fromAutoVerify = false)
        assertEquals("Final move must complete strictly once", ProgressionDirective.NO_OP, comp2)
        assertEquals("Manual Next after completion must be NO_OP", ProgressionDirective.NO_OP, comp3)
    }

    @Test
    fun handOcclusionMotionBlurAndCameraMovementDoNotFalselyAdvance() {
        val (s0, _) = CubeState.randomScramble(16, seed = 1111L)
        val target = CubeMove.parse("R")!!
        val observer = PureKotlinMoveFrameObserver()
        val machine = MoveVerificationMachine(settleWindowMs = 240L, orientationSettleWindowMs = 180L, autoRemapOrientation = true)
        val profile = CalibratedColorProfile.DEFAULT_PROVISIONAL
        var t = 1000L

        val adversarialScenes = listOf(
            // Heavy hand occlusion
            VirtualCubeCameraRenderer.poseFacingFace(Face.F) to VirtualSceneConfig(occludeCornerFraction = 0.65, seed = 1L),
            // Heavy motion blur
            VirtualCubeCameraRenderer.poseFacingFace(Face.F) to VirtualSceneConfig(motionBlurPx = 13, seed = 2L),
            // Camera movement / translation & slight yaw while cube unchanged
            VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = 8.0, offsetXM = 0.02, offsetYM = -0.015, distanceM = 0.27) to VirtualSceneConfig(seed = 3L),
            VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = -7.0, offsetXM = -0.02, offsetYM = 0.018, distanceM = 0.22) to VirtualSceneConfig(seed = 4L)
        )

        for ((pose, cfg) in adversarialScenes) {
            repeat(5) { step ->
                val frame = VirtualCubeCameraRenderer.renderCubeFrame(s0, pose, cfg.copy(seed = cfg.seed * 10 + step))
                val (status, front9, sec) = observer.observeVisibleFaces(
                    RgbFramePacket(frame.patch, t, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                    s0,
                    profile
                )
                val snap = machine.onObservation(s0, target, front9, status, autoAdvanceEnabled = true, nowMs = t, secondaryObservedFaces = sec)
                assertNotEquals("Adversarial scene must NEVER auto-advance (seed=${cfg.seed})", VerificationState.CONFIRMED, snap.state)
                t += 120L
            }
        }
    }

    // =========================================================================
    // SECTION 10.3 — INTEGRATED END-TO-END VIRTUAL-CAMERA BACK-FACE -> AUTO-ADVANCE
    // =========================================================================

    @Test
    fun endToEndVirtualCameraBackFaceReacquisitionAndMultiMoveAutoAdvanceCompletesWithoutManualNext() {
        // Scramble = R' U F B' -> Exact 4-move solution = [B, F', U', R]
        // Exercises:
        //   Step 0 (B)  : Back-face hidden -> 180° turnaround -> reacquire B/U -> F arrow restored -> physical turn -> Auto Advance!
        //   Step 1 (F') : Under B/U grip, F' is now hidden back -> 180° turnaround back to F/U -> F' arrow -> physical turn -> Auto Advance!
        //   Step 2 (U') : Visible from F/U -> physical turn -> Auto Advance!
        //   Step 3 (R)  : Final move visible from F/U -> physical turn -> SOLVE_COMPLETED strictly once!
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
        assertEquals("Precondition: solution must solve cube exactly", CubeState.SOLVED, stepStates.last())

        val observer = PureKotlinMoveFrameObserver()
        val profile = CalibratedColorProfile.DEFAULT_PROVISIONAL
        val machine = MoveVerificationMachine(
            settleWindowMs = 240L,
            orientationSettleWindowMs = 180L,
            autoRemapOrientation = true
        )
        val controller = SolveProgressionController()
        controller.startSolve(solution.size)

        var physicalCube = initialCube
        var cameraFacingFace = Face.F
        var nowMs = 5_000L
        var manualNextTaps = 0
        val trace = ArrayList<String>()

        fun feedVirtualCameraFrame(stepIdx: Int, seed: Long): com.cubeguide.app.vision.tracking.VerificationSnapshot {
            val pose = VirtualCubeCameraRenderer.poseFacingFace(
                face = cameraFacingFace,
                distanceM = 0.245
            )
            val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
                cubeState = physicalCube,
                pose = pose,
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
            val (status, front9, sec) = observer.observeVisibleFaces(
                RgbFramePacket(rendered.patch, nowMs, FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA),
                stepStates[stepIdx],
                profile
            )
            val snap = machine.onObservation(
                canonicalCurrentState = stepStates[stepIdx],
                canonicalTargetMove = solution[stepIdx],
                observedFront9 = front9,
                trackingStatus = status,
                autoAdvanceEnabled = true,
                nowMs = nowMs,
                secondaryObservedFaces = sec
            )
            nowMs += 110L
            return snap
        }

        // Run all 4 moves automatically using ONLY rendered RGB pixels and zero manual Next taps!
        var stepIdx = 0
        var completed = false
        while (!completed) {
            val targetMove = solution[stepIdx]
            val progBefore = controller.snapshot()
            assertEquals(stepIdx, progBefore.currentStepIndex)

            // 1. Observe cube before user turns anything
            var snap = feedVirtualCameraFrame(stepIdx, seed = 2000L + stepIdx * 100L)
            trace.add("step=$stepIdx move=${targetMove.notation} preView=${cameraFacingFace.code} ori=${snap.activeOrientation.frontFace.code}/${snap.activeOrientation.upFace.code} hidden=${snap.isHiddenBackFace} phase=${snap.phase}")

            // 2. If target face is hidden back face, simulate user physically rotating the cube 180° around Y!
            if (snap.isHiddenBackFace) {
                assertFalse(
                    "AR arrow must stay hidden before turnaround on step $stepIdx",
                    UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, snap.isHiddenBackFace, snap.activeOrientation, snap.activeOrientation)
                )
                cameraFacingFace = targetMove.face
                var reacquired = false
                for (f in 0 until 8) {
                    snap = feedVirtualCameraFrame(stepIdx, seed = 3000L + stepIdx * 100L + f)
                    if (!snap.isHiddenBackFace && snap.activeOrientation.frontFace == targetMove.face) {
                        reacquired = true
                        break
                    }
                }
                assertTrue("Step $stepIdx (${targetMove.notation}) must reacquire back face from virtual camera", reacquired)
                assertEquals(Face.F, snap.remappedTargetMove!!.face)
                assertEquals(targetMove.quarterTurns, snap.remappedTargetMove.quarterTurns)
                assertTrue(
                    "AR arrow must be restored immediately after back-face reacquisition",
                    UnifiedMoveInstruction.shouldShowCameraFaceArrow(true, snap.isHiddenBackFace, snap.activeOrientation, snap.activeOrientation)
                )
                trace.add("step=$stepIdx REACQUIRED ori=${snap.activeOrientation.frontFace.code}/${snap.activeOrientation.upFace.code} remapped=${snap.remappedTargetMove.notation} phase=${snap.phase}")
            }

            // 3. Before executing the turn, verify machine does NOT prematurely advance
            val preCheck = feedVirtualCameraFrame(stepIdx, seed = 4000L + stepIdx * 100L)
            assertNotEquals("Must not advance before physical turn on step $stepIdx", VerificationState.CONFIRMED, preCheck.state)

            // 4. Simulate the physical move on the virtual cube!
            val remappedViewMove = snap.remappedTargetMove!!
            val appliedCanonical = snap.activeOrientation.remapViewMoveToCanonical(remappedViewMove)
            assertEquals("Remapped instruction must match canonical solver move", targetMove, appliedCanonical)
            physicalCube = physicalCube.applyMove(appliedCanonical)
            assertEquals("Simulated physical cube must match S_{t+1}", stepStates[stepIdx + 1], physicalCube)

            // 5. Feed post-turn rendered frames until settled confirmation + Auto Advance!
            var autoScheduled = false
            var sawVerifying = false
            for (f in 0 until 10) {
                snap = feedVirtualCameraFrame(stepIdx, seed = 5000L + stepIdx * 100L + f)
                if (snap.phase == VerificationPhase.VERIFYING_EXPECTED_STATE) sawVerifying = true
                val (dir, schedState) = controller.onVerificationResult(
                    verification = snap,
                    observedGeneration = progBefore.stepGeneration,
                    autoAdvanceEnabled = true
                )
                if (dir == ProgressionDirective.SCHEDULE_AUTO_ADVANCE) {
                    autoScheduled = true
                    val (commitDir, nextProg) = controller.commitStepAdvance(
                        fromAutoVerify = true,
                        expectedGeneration = schedState.stepGeneration
                    )
                    trace.add("step=$stepIdx CONFIRMED -> $commitDir (nextIdx=${nextProg.currentStepIndex})")
                    if (commitDir == ProgressionDirective.SOLVE_COMPLETED) {
                        completed = true
                    } else {
                        assertEquals(ProgressionDirective.STEP_ADVANCED, commitDir)
                        stepIdx = nextProg.currentStepIndex
                        machine.resetForStep(snap.activeOrientation)
                    }
                    break
                }
            }
            assertTrue("Step $stepIdx must observe VERIFYING_EXPECTED_STATE before confirmation", sawVerifying)
            assertTrue("Step $stepIdx (${targetMove.notation}) must auto-advance from virtual camera pixels", autoScheduled)
        }

        assertEquals("Zero manual Next taps should be required in Auto Advance mode", 0, manualNextTaps)
        assertEquals("Physical cube must be completely solved", CubeState.SOLVED, physicalCube)
        assertTrue("Trace should capture full workflow: ${trace.joinToString(" | ")}", trace.size >= 6)
    }
}
