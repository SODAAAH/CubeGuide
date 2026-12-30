package com.cubeguide.app

import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.DirectionBadge
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.GuidanceActionKind
import com.cubeguide.app.model.OrientationGuidanceMachine
import com.cubeguide.app.model.OrientationGuidanceState
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.model.WholeCubeQuarterTurn
import com.cubeguide.app.render.ArrowContrastMetrics
import com.cubeguide.app.render.Cube3DRenderer
import com.cubeguide.app.render.CurvedArrowOverlayRenderer
import com.cubeguide.app.vision.tracking.TrackingStatus
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs
import kotlin.math.hypot

class StepByStepOrientationAndGuidanceTest {

    @Test
    fun allSixElementaryQuarterTurnsAreExact90DegreeWholeCubeRotations() {
        val (scrambled, _) = CubeState.randomScramble(18, seed = 101L)
        for (turn in WholeCubeQuarterTurn.entries) {
            // Applying the same 90° turn 4 times returns to exact starting orientation
            var cur = CubeOrientation.IDENTITY
            repeat(4) {
                cur = CubeOrientation.applyWholeCubeQuarterTurn(cur, turn)
            }
            assertEquals("4x ${turn.name} must return to IDENTITY", CubeOrientation.IDENTITY.id, cur.id)

            // Applying turn once must NOT equal identity and must match its inverse
            val once = CubeOrientation.applyWholeCubeQuarterTurn(CubeOrientation.IDENTITY, turn)
            assertNotEquals("Single 90° turn ${turn.name} must change orientation", CubeOrientation.IDENTITY.id, once.id)
            val back = CubeOrientation.applyWholeCubeQuarterTurn(once, turn.inverse())
            assertEquals("Turn + inverse must return to IDENTITY for ${turn.name}", CubeOrientation.IDENTITY.id, back.id)

            // Center color invariants stay consistent when rotating scrambled state
            val viewAfter = once.applyToState(scrambled)
            assertEquals(6, Face.ALL.map { viewAfter.centerColor(it) }.toSet().size)
        }
    }

    @Test
    fun all576OrientationPairsPlanShortestSequenceOfSingle90DegreeStepsOnly() {
        assertEquals(24, CubeOrientation.ALL_24.size)
        var maxStepsSeen = 0
        var multiStepPairs = 0

        for (from in CubeOrientation.ALL_24) {
            for (to in CubeOrientation.ALL_24) {
                val path = CubeOrientation.shortestQuarterTurnPath(from, to)
                if (from.id == to.id) {
                    assertTrue("Identical orientations must require 0 steps", path.isEmpty())
                } else {
                    assertTrue("Non-identical orientations must need 1..3 single 90° steps, got ${path.size}", path.size in 1..3)
                    if (path.size >= 2) multiStepPairs++
                    if (path.size > maxStepsSeen) maxStepsSeen = path.size
                }

                // Composing every single 90° step in order MUST reach the exact target orientation!
                var cur = from
                for (step in path) {
                    cur = CubeOrientation.applyWholeCubeQuarterTurn(cur, step)
                }
                assertEquals(
                    "Planned path from ${from.id} to ${to.id} (${path.joinToString()}) must land on exact target",
                    to.id,
                    cur.id
                )
            }
        }
        assertEquals("Diameter of octahedral group under 90° generators must be 3", 3, maxStepsSeen)
        assertTrue("Multi-step pairs (2 or 3 rotations) must exist", multiStepPairs > 200)
    }

    @Test
    fun multiStepOrientationMachineAdvancesStrictlyOne90DegreeRotationAtATimeWithVerification() {
        val (scrambled, _) = CubeState.randomScramble(16, seed = 202L)
        // Pick an orientation requiring 3 single 90° whole-cube rotations to reach IDENTITY
        val start = CubeOrientation.ALL_24.first {
            CubeOrientation.shortestQuarterTurnPath(it, CubeOrientation.IDENTITY).size == 3
        }
        val target = CubeOrientation.IDENTITY

        val machine = OrientationGuidanceMachine(settleWindowMs = 250L)
        val initial = machine.start(scrambled, start, target)

        assertEquals(OrientationGuidanceState.SHOWING_NEXT_ROTATION, initial.state)
        assertEquals(start.id, initial.currentOrientation.id)
        assertEquals(target.id, initial.targetOrientation.id)
        assertEquals(3, initial.totalPlannedSteps)
        assertEquals(0, initial.completedStepCount)
        assertNotNull(initial.activeStep)
        assertTrue("Every step must be a single 90° rotation", initial.activeStep!!.quarterTurns == 1 || initial.activeStep!!.quarterTurns == 3)

        // Finishing the single-rotation animation transitions cleanly to WAITING_FOR_USER (never auto-advances!)
        val waiting = machine.onDemoAnimationCompleted()
        assertEquals(OrientationGuidanceState.WAITING_FOR_USER, waiting.state)
        assertEquals(0, waiting.completedStepCount)
        assertEquals(start.id, waiting.currentOrientation.id)

        // Tracking loss transitions to TRACKING_LOST while keeping manual single-step confirmation available
        val lost = machine.onCameraObservation(scrambled, null, TrackingStatus.LOST_FALLBACK, 1000L)
        assertEquals(OrientationGuidanceState.TRACKING_LOST, lost.state)
        assertTrue(lost.canManualConfirm)
        assertEquals(target.id, lost.targetOrientation.id)

        // Step 1: Camera observes expected orientation after rotation #1 -> VERIFYING_ROTATION -> ROTATION_CONFIRMED
        val afterStep1 = waiting.expectedAfterActiveStep
        val step1Front = afterStep1.applyToState(scrambled).faceStickers(Face.F)
        val verifying1 = machine.onCameraObservation(scrambled, step1Front, TrackingStatus.LOCKED_6DOF, 2000L)
        assertEquals(OrientationGuidanceState.VERIFYING_ROTATION, verifying1.state)
        assertEquals(start.id, verifying1.currentOrientation.id)

        val confirmed1 = machine.onCameraObservation(scrambled, step1Front, TrackingStatus.LOCKED_6DOF, 2300L)
        assertEquals(OrientationGuidanceState.ROTATION_CONFIRMED, confirmed1.state)
        assertEquals(afterStep1.id, confirmed1.currentOrientation.id)
        assertEquals("Target orientation MUST remain fixed throughout correction", target.id, confirmed1.targetOrientation.id)
        assertEquals(1, confirmed1.completedStepCount)
        assertEquals(2, confirmed1.remainingSteps.size)

        // Step 2: Advance manually by ONLY ONE rotation (must NOT skip step 3!)
        val manualStep2 = machine.confirmCurrentStepManually(scrambled)
        assertEquals(OrientationGuidanceState.ROTATION_CONFIRMED, manualStep2.state)
        assertEquals(2, manualStep2.completedStepCount)
        assertEquals(1, manualStep2.remainingSteps.size)
        assertEquals(target.id, manualStep2.targetOrientation.id)
        assertNotEquals(target.id, manualStep2.currentOrientation.id)

        // Step 3: Camera confirms final rotation -> TARGET_ORIENTATION_REACHED
        val finalFront = target.applyToState(scrambled).faceStickers(Face.F)
        machine.onCameraObservation(scrambled, finalFront, TrackingStatus.LOCKED_6DOF, 3000L)
        val reached = machine.onCameraObservation(scrambled, finalFront, TrackingStatus.LOCKED_6DOF, 3300L)
        assertEquals(OrientationGuidanceState.TARGET_ORIENTATION_REACHED, reached.state)
        assertEquals(target.id, reached.currentOrientation.id)
        assertEquals(target.id, reached.targetOrientation.id)
        assertNull(reached.activeStep)
        assertTrue(reached.remainingSteps.isEmpty())
    }

    @Test
    fun wrongOrientationRotationIsDetectedAndReplannedWithoutMutatingTarget() {
        val (scrambled, _) = CubeState.randomScramble(16, seed = 303L)
        val start = CubeOrientation.findByFrontAndUp(Face.R, Face.U)!!
        val target = CubeOrientation.IDENTITY // Front=F, Up=U

        val machine = OrientationGuidanceMachine(settleWindowMs = 200L)
        machine.start(scrambled, start, target)
        machine.onDemoAnimationCompleted()

        // Instead of rotating left (to Face.F), user accidentally rotates to Face.B!
        val wrongOrient = CubeOrientation.findByFrontAndUp(Face.B, Face.U)!!
        val wrongFront = wrongOrient.applyToState(scrambled).faceStickers(Face.F)
        machine.onCameraObservation(scrambled, wrongFront, TrackingStatus.LOCKED_6DOF, 4000L)
        val wrongSnap = machine.onCameraObservation(scrambled, wrongFront, TrackingStatus.LOCKED_6DOF, 4250L)

        assertEquals(OrientationGuidanceState.WRONG_ORIENTATION, wrongSnap.state)
        assertEquals(wrongOrient.id, wrongSnap.currentOrientation.id)
        assertEquals("Target must stay fixed on WRONG_ORIENTATION", target.id, wrongSnap.targetOrientation.id)
        assertEquals("From Back->Front takes 2 single 90° rotations", 2, wrongSnap.remainingSteps.size)
        assertNotNull(wrongSnap.activeStep)
    }

    @Test
    fun frontFacingTargetCubeUsesDirectViewingAnglesAndActualNonstandardColors() {
        val japaneseMap = mapOf(
            CubeColor.WHITE to CubeColor.WHITE,
            CubeColor.RED to CubeColor.RED,
            CubeColor.GREEN to CubeColor.YELLOW,
            CubeColor.YELLOW to CubeColor.BLUE,
            CubeColor.ORANGE to CubeColor.ORANGE,
            CubeColor.BLUE to CubeColor.GREEN
        )
        val nonstandard = CubeState(CubeState.SOLVED.applyMoves("R U F' L2").stickers.map { japaneseMap.getValue(it) })
        val from = CubeOrientation.findByFrontAndUp(Face.B, Face.D)!!
        val target = CubeOrientation.IDENTITY

        val instruction = UnifiedMoveInstruction.buildOrientationCorrection(
            canonicalState = nonstandard,
            currentOrientation = from,
            targetOrientation = target,
            stepIndex = 2,
            totalSteps = 15
        )
        // Reference cube faces the user directly (yaw == 0°, gentle top visibility pitch)
        assertEquals(0f, UnifiedMoveInstruction.FRONT_FACING_YAW_DEG, 1e-4f)
        assertTrue(UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG in 12f..22f)
        assertEquals(GuidanceActionKind.WHOLE_CUBE_ROTATION, instruction.kind)
        assertEquals(DirectionBadge.WHOLE_CUBE, instruction.directionBadge)
        assertEquals("ROTATE ENTIRE CUBE", instruction.actionCategoryLabel)
        assertEquals(CubeColor.YELLOW, instruction.expectedFrontColor)
        assertEquals(CubeColor.WHITE, instruction.expectedTopColor)
        val wholeStep = instruction.wholeCubeRotation
        assertNotNull(wholeStep)
        assertTrue(
            "Single rotation must be 90° only, not combined 180°",
            wholeStep!!.quarterTurns == 1 || wholeStep.quarterTurns == 3
        )
        assertTrue(
            "Whole-cube instruction must explicitly state 90°",
            wholeStep.shortTitle.contains("90°")
        )
    }

    @Test
    fun faceTurnAndWholeCubeDistinctionAndDirectionBadgesAreUnambiguous() {
        val r = UnifiedMoveInstruction.buildForMove(CubeState.SOLVED, CubeMove.parse("R"), CubeOrientation.IDENTITY, 0, 12)
        val rp = UnifiedMoveInstruction.buildForMove(CubeState.SOLVED, CubeMove.parse("R'"), CubeOrientation.IDENTITY, 1, 12)
        val r2 = UnifiedMoveInstruction.buildForMove(CubeState.SOLVED, CubeMove.parse("R2"), CubeOrientation.IDENTITY, 2, 12)

        assertEquals("TURN ONE FACE", r.actionCategoryLabel)
        assertEquals(DirectionBadge.CLOCKWISE, r.directionBadge)
        assertEquals("CLOCKWISE", r.directionBadge.label)

        assertEquals("TURN ONE FACE", rp.actionCategoryLabel)
        assertEquals(DirectionBadge.COUNTERCLOCKWISE, rp.directionBadge)
        assertEquals("COUNTERCLOCKWISE", rp.directionBadge.label)

        assertEquals("TURN ONE FACE", r2.actionCategoryLabel)
        assertEquals(DirectionBadge.HALF_TURN, r2.directionBadge)
        assertEquals("HALF-TURN", r2.directionBadge.label)
    }

    @Test
    fun volumetricArrowsHaveRadialAndAxialThicknessAndHighContrastAgainstAllColors() {
        // Verify volumetric arrow mesh has BOTH radial thickness (visible face-on!) AND axial thickness (visible side-on!)
        val radius = 1.92f
        val (buf, vertCount) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = radius,
            ribbonHalfWidth = 0.28f,
            sweepDeg = 138f,
            doubleHead = false,
            segments = 24
        )
        assertTrue(vertCount > 100)
        var minR = Float.POSITIVE_INFINITY
        var maxR = Float.NEGATIVE_INFINITY
        var minZ = Float.POSITIVE_INFINITY
        var maxZ = Float.NEGATIVE_INFINITY
        for (i in 0 until vertCount) {
            val x = buf.get(i * 5)
            val y = buf.get(i * 5 + 1)
            val z = buf.get(i * 5 + 2)
            val r = hypot(x, y)
            if (r < minR) minR = r
            if (r > maxR) maxR = r
            if (z < minZ) minZ = z
            if (z > maxZ) maxZ = z
        }
        val radialSpan = maxR - minR
        val axialSpan = maxZ - minZ
        assertTrue("Arrow must have substantial radial thickness when viewed face-on, got $radialSpan", radialSpan >= 0.45f)
        assertTrue("Arrow must have substantial axial thickness when viewed side-on, got $axialSpan", axialSpan >= 0.24f)

        // Verify dark-outlined electric cyan arrow achieves high WCAG contrast against ALL 6 cube colors + light/dark rooms
        val backgrounds = CubeColor.ALL.map { it.displayName to it.rgbFloat } + listOf(
            "PureWhiteRoom" to floatArrayOf(1f, 1f, 1f),
            "PureBlackRoom" to floatArrayOf(0f, 0f, 0f)
        )
        for ((name, bgRgb) in backgrounds) {
            val effectiveContrast = ArrowContrastMetrics.effectiveOutlinedContrast(
                fillRgb = ArrowContrastMetrics.ELECTRIC_CYAN_CORE,
                outlineRgb = ArrowContrastMetrics.OBSIDIAN_OUTLINE,
                backgroundRgb = bgRgb
            )
            assertTrue(
                "Outlined electric cyan arrow must maintain >= 4.0:1 contrast (exceeding WCAG 1.4.11 3.0:1) against $name, got $effectiveContrast",
                effectiveContrast >= 4.0
            )
            val wholeContrast = ArrowContrastMetrics.effectiveOutlinedContrast(
                fillRgb = ArrowContrastMetrics.WHOLE_CUBE_EMERALD,
                outlineRgb = ArrowContrastMetrics.OBSIDIAN_OUTLINE,
                backgroundRgb = bgRgb
            )
            assertTrue(
                "Outlined emerald whole-cube arrow must maintain >= 4.0:1 contrast (exceeding WCAG 1.4.11 3.0:1) against $name, got $wholeContrast",
                wholeContrast >= 4.0
            )
        }
    }

    @Test
    fun oneShotMoveAnimationCompletesOnceAndStopsAtExpectedResultAcrossAllSpeeds() {
        assertEquals(3, AnimationSpeed.entries.size)
        assertTrue(AnimationSpeed.NORMAL.speedMultiplier > AnimationSpeed.SLOW.speedMultiplier)
        assertTrue(AnimationSpeed.SLOW.speedMultiplier > AnimationSpeed.VERY_SLOW.speedMultiplier)

        val baseDuration = 1.6f
        val normalDur = Cube3DRenderer.computeOneShotDurationSec(baseDuration, AnimationSpeed.NORMAL)
        val slowDur = Cube3DRenderer.computeOneShotDurationSec(baseDuration, AnimationSpeed.SLOW)
        val verySlowDur = Cube3DRenderer.computeOneShotDurationSec(baseDuration, AnimationSpeed.VERY_SLOW)
        assertTrue(slowDur > normalDur * 1.5f)
        assertTrue(verySlowDur > slowDur * 1.3f)

        // Start phase holds at 0.0
        val startEval = Cube3DRenderer.evaluateOneShotPhase(elapsedSec = 0.05f, durationSec = normalDur, reduceMotion = false)
        assertEquals(0f, startEval.easedProgress, 1e-4f)
        assertFalse(startEval.isComplete)

        // Mid phase smoothly animates strictly inside (0, 1)
        val midEval = Cube3DRenderer.evaluateOneShotPhase(elapsedSec = normalDur * 0.55f, durationSec = normalDur, reduceMotion = false)
        assertTrue("Mid animation must be in (0.1, 0.9), got ${midEval.easedProgress}", midEval.easedProgress in 0.1f..0.9f)
        assertFalse(midEval.isComplete)

        // End phase STOPS and HOLDS at 1.0 (never snaps back to 0.0 unless Replay is tapped!)
        val endEval = Cube3DRenderer.evaluateOneShotPhase(elapsedSec = normalDur + 5.0f, durationSec = normalDur, reduceMotion = false)
        assertEquals(1f, endEval.easedProgress, 1e-4f)
        assertTrue(endEval.isComplete)
    }

    @Test
    fun validatorSeparatesBeginnerExplanationFromTechnicalDiagnostics() {
        val twistedCorner = CubeState.SOLVED.let { s ->
            val t = s.stickers.toMutableList()
            val u8 = t[8]; val r0 = t[9]; val f2 = t[20]
            t[8] = f2; t[9] = u8; t[20] = r0
            CubeState(t)
        }
        val res = CubeValidator.validate(twistedCorner)
        assertTrue(res is ValidationResult.Invalid)
        val inv = res as ValidationResult.Invalid
        assertFalse(
            "Primary beginner explanation must not expose raw 'mod 3' math jargon: ${inv.explanation}",
            inv.explanation.contains("mod 3", ignoreCase = true)
        )
        assertTrue(
            "Technical details field must preserve diagnostic detail for expandable view",
            inv.technicalDetails.contains("mod 3", ignoreCase = true)
        )
    }
}
