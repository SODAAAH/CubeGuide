package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.DirectionBadge
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.GuidanceActionKind
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.render.ArrowContrastMetrics
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.abs

/**
 * Verifies WCAG 2.2 AA contrast of the redesigned Material 3 Dark AR arrow palette
 * and exhaustively checks all 18 standard Rubik's Cube moves x 24 rigid orientations (432 pairs)
 * for single-source-of-truth kinematics, hidden Back-face suppression, and half-turn badges.
 */
class DesignSystemAndArGuidanceTest {

    private val standardMoves: List<CubeMove> = Face.entries.flatMap { face ->
        listOf(1, 2, 3).map { q -> CubeMove(face, q) }
    }

    @Test
    fun all18MovesAcrossAll24OrientationsMaintainConsistentKinematics() {
        assertEquals(18, standardMoves.size)
        assertEquals(24, CubeOrientation.ALL_24.size)

        val scrambled = CubeState.SOLVED.applyMoves("R U2 F' D L2 B R' U'")
        var checked = 0

        for (ori in CubeOrientation.ALL_24) {
            for (canonicalMove in standardMoves) {
                val instr = UnifiedMoveInstruction.buildForMove(
                    canonicalState = scrambled,
                    canonicalMove = canonicalMove,
                    activeOrientation = ori,
                    stepIndex = 2,
                    totalSteps = 18
                )
                assertEquals(GuidanceActionKind.FACE_TURN, instr.kind)
                assertEquals(3, instr.stepNumber)
                assertEquals(18, instr.totalSteps)
                val vm = instr.viewMove
                assertNotNull("View move must resolve for ori=${ori.id}, move=${canonicalMove.notation}", vm)
                vm!!

                val kin = instr.arrowKinematics
                assertNotNull("Arrow kinematics required for ${vm.notation}", kin)
                kin!!

                assertEquals(vm.face, kin.targetFace)
                assertEquals(vm.isHalfTurn, kin.isHalfTurn)
                assertEquals(vm.isHalfTurn, kin.doubleArrowhead)
                assertEquals(vm.isCounterClockwise, kin.isCounterClockwiseLookingAtFace)

                when (vm.quarterTurns) {
                    1 -> {
                        assertEquals(-90f, kin.layerSweepAngleDeg, 0.01f)
                        assertEquals(DirectionBadge.CLOCKWISE, instr.directionBadge)
                    }
                    2 -> {
                        assertEquals(-180f, kin.layerSweepAngleDeg, 0.01f)
                        assertEquals(DirectionBadge.HALF_TURN, instr.directionBadge)
                    }
                    3 -> {
                        assertEquals(90f, kin.layerSweepAngleDeg, 0.01f)
                        assertEquals(DirectionBadge.COUNTERCLOCKWISE, instr.directionBadge)
                    }
                }

                // Back face must NEVER show a live camera front-face arrow
                val showArrow = UnifiedMoveInstruction.shouldShowCameraFaceArrow(
                    isTrackingLocked = true,
                    isHiddenBackFace = instr.isHiddenBackFace,
                    activeOrientation = ori,
                    observedOrientation = ori
                )
                if (vm.face == Face.B) {
                    assertTrue(instr.isHiddenBackFace)
                    assertFalse("Hidden back face must suppress live AR arrow", showArrow)
                } else {
                    assertFalse(instr.isHiddenBackFace)
                    assertTrue("Visible face must allow live AR arrow when locked & aligned", showArrow)
                }

                // Mismatched observed grip must suppress face arrow
                val altOri = CubeOrientation.ALL_24[(ori.id + 1) % 24]
                assertFalse(
                    "Mismatched physical orientation must suppress face arrow",
                    UnifiedMoveInstruction.shouldShowCameraFaceArrow(
                        isTrackingLocked = true,
                        isHiddenBackFace = false,
                        activeOrientation = ori,
                        observedOrientation = altOri
                    )
                )

                // Tracking loss must suppress face arrow
                assertFalse(
                    UnifiedMoveInstruction.shouldShowCameraFaceArrow(
                        isTrackingLocked = false,
                        isHiddenBackFace = false,
                        activeOrientation = ori,
                        observedOrientation = ori
                    )
                )

                // Non-empty plain language copy & notation
                assertTrue(instr.primaryInstruction.isNotBlank())
                assertEquals(vm.notation, instr.supplementaryNotation)

                // Applying canonical move matches applying remapped view move
                val nextCanonical = ori.applyToState(scrambled.applyMove(canonicalMove))
                val nextView = ori.applyToState(scrambled).applyMove(vm)
                assertEquals(
                    "Canonical vs remapped state mismatch at ori=${ori.id}, move=${canonicalMove.notation}",
                    nextCanonical.toCanonicalFaceletString(),
                    nextView.toCanonicalFaceletString()
                )

                checked++
            }
        }
        assertEquals(432, checked)
    }

    @Test
    fun arrowContrastMetricsRemainReadableAcrossAllSixStickerColors() {
        val backgrounds = CubeColor.ALL.map { color ->
            val argb = color.argbHex
            floatArrayOf(
                ((argb shr 16) and 0xFF) / 255f,
                ((argb shr 8) and 0xFF) / 255f,
                (argb and 0xFF) / 255f
            )
        } + listOf(
            floatArrayOf(0.06f, 0.08f, 0.10f), // dark room
            floatArrayOf(0.95f, 0.95f, 0.95f)  // bright glare
        )

        val arrows = listOf(
            "cyan" to ArrowContrastMetrics.ELECTRIC_CYAN_CORE,
            "teal" to ArrowContrastMetrics.WHOLE_CUBE_EMERALD,
            "amber" to ArrowContrastMetrics.WARNING_AMBER
        )

        for ((name, fill) in arrows) {
            val internal = ArrowContrastMetrics.contrastRatio(fill, ArrowContrastMetrics.OBSIDIAN_OUTLINE)
            assertTrue("$name internal fill-vs-outline contrast too low: $internal", internal >= 7.0)
            for (bg in backgrounds) {
                val eff = ArrowContrastMetrics.effectiveOutlinedContrast(fill, ArrowContrastMetrics.OBSIDIAN_OUTLINE, bg)
                assertTrue("$name effective outlined contrast too low: $eff", eff >= 3.0)
            }
        }
    }

    @Test
    fun wholeCubeOrientationStepIsDistinctFromSingleFaceTurn() {
        val cube = CubeState.SOLVED
        val target = CubeOrientation.ALL_24.first { it.id != CubeOrientation.IDENTITY.id }
        val instr = UnifiedMoveInstruction.buildOrientationCorrection(
            canonicalState = cube,
            currentOrientation = CubeOrientation.IDENTITY,
            targetOrientation = target,
            stepIndex = 0,
            totalSteps = 12
        )
        assertEquals(GuidanceActionKind.WHOLE_CUBE_ROTATION, instr.kind)
        assertEquals(DirectionBadge.WHOLE_CUBE, instr.directionBadge)
        assertEquals("ROTATE ENTIRE CUBE", instr.actionCategoryLabel)
        assertNotNull(instr.wholeCubeRotation)
        assertTrue(abs(instr.wholeCubeRotation!!.glRotationAngleDeg) == 90f)
    }
}
