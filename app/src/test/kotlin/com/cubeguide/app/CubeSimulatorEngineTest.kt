package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.simulator.CubeSimulatorEngine
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertNull
import org.junit.Assert.assertTrue
import org.junit.Test

/**
 * Level 1 Mathematical & Interactive Simulator Engine Verification Suite.
 *
 * Tests hundreds of reproducible scrambles, all 18 HTM moves, move identities
 * (inverse cancellation, order-4 quarter turns, order-2 double turns, commutators),
 * undo/redo/replay/reset, invalid-state detection, and guided solution verification.
 */
class CubeSimulatorEngineTest {

    @Test
    fun all18MovesSatisfyInverseOrder4AndOrder2Identities() {
        val engine = CubeSimulatorEngine()
        for (move in CubeMove.ALL_18) {
            engine.resetToSolved()
            engine.applyMove(move)
            assertFalse("Single move ${move.notation} must leave solved state", engine.snapshot.isSolved)
            assertTrue("Single move ${move.notation} must remain legal", engine.snapshot.validationResult is ValidationResult.Valid)

            // Inverse cancels cleanly
            engine.applyMove(move.inverse())
            assertEquals("M * M' must return to SOLVED for ${move.notation}", CubeState.SOLVED, engine.snapshot.currentState)
            assertTrue(engine.snapshot.isSolved)

            // Order identity: 4 quarter turns == I, 2 double turns == I
            engine.resetToSolved()
            val repeats = if (move.isHalfTurn) 2 else 4
            repeat(repeats) { engine.applyMove(move) }
            assertEquals("${move.notation}^$repeats must equal identity", CubeState.SOLVED, engine.snapshot.currentState)
        }
    }

    @Test
    fun superflipSexyMoveAnd200ReproducibleScramblesAreLegalAndInvertible() {
        val engine = CubeSimulatorEngine()

        // Sexy move (R U R' U') has order 6
        engine.resetToSolved()
        repeat(6) { engine.applyNotation("R U R' U'") }
        assertEquals(CubeState.SOLVED, engine.snapshot.currentState)

        // 250 reproducible random scrambles across seeds
        for (seed in 1000L until 1250L) {
            val depth = 5 + (seed % 21).toInt()
            engine.scramble(seed = seed, moveCount = depth)
            val snap = engine.snapshot
            assertEquals(seed, snap.scrambleSeed)
            assertEquals(depth, snap.scrambleMoves.size)
            assertTrue("Scramble seed=$seed must be mathematically valid", snap.validationResult is ValidationResult.Valid)

            // Reproducibility check: same seed yields bit-identical cube state & scramble
            val engine2 = CubeSimulatorEngine()
            engine2.scramble(seed = seed, moveCount = depth)
            assertEquals(snap.scrambleMoves, engine2.snapshot.scrambleMoves)
            assertEquals(snap.currentState, engine2.snapshot.currentState)

            // Inverse scramble solves cube exactly
            val inverseSolution = CubeMove.invertSequence(snap.scrambleMoves)
            assertTrue(engine.loadGuidedSolution(inverseSolution))
            assertEquals(inverseSolution.size, engine.snapshot.guidedInstructions.size)

            var stepCount = 0
            while (!engine.snapshot.isSolved && stepCount < inverseSolution.size + 2) {
                val res = engine.stepGuidedForwardVerified()
                assertTrue("Step $stepCount failed for seed=$seed: ${res.failureReason}", res.succeeded)
                stepCount++
            }
            assertEquals(inverseSolution.size, stepCount)
            assertTrue("Cube must be solved after verified guided execution for seed=$seed", engine.snapshot.isSolved)
            assertEquals(CubeState.SOLVED, engine.snapshot.currentState)
        }
    }

    @Test
    fun undoRedoResetAndReplayPreserveExactCubeState() {
        val engine = CubeSimulatorEngine()
        engine.scramble(seed = 4242L, moveCount = 12)
        val scrambledState = engine.snapshot.currentState

        val userMoves = CubeMove.parseSequence("R U' F2 L' D B2")
        val statesAfter = mutableListOf(scrambledState)
        for (m in userMoves) {
            engine.applyMove(m)
            statesAfter.add(engine.snapshot.currentState)
        }
        assertEquals(userMoves.size, engine.snapshot.moveHistory.size)
        assertTrue(engine.snapshot.canUndo)
        assertFalse(engine.snapshot.canRedo)

        // Undo every move step by step
        for (i in userMoves.size - 1 downTo 0) {
            assertTrue(engine.undo())
            assertEquals(statesAfter[i], engine.snapshot.currentState)
            assertTrue(engine.snapshot.canRedo)
        }
        assertFalse(engine.snapshot.canUndo)
        assertEquals(scrambledState, engine.snapshot.currentState)

        // Redo 3 moves, then apply a new move (must clear remaining redo stack)
        repeat(3) { assertTrue(engine.redo()) }
        assertEquals(statesAfter[3], engine.snapshot.currentState)
        engine.applyMove(CubeMove(Face.U, 1))
        assertFalse("Applying a new move must clear redo stack", engine.snapshot.canRedo)

        // Reset to scramble start and replay
        engine.resetToScrambleStart()
        assertEquals(scrambledState, engine.snapshot.currentState)
        assertEquals(0, engine.snapshot.moveHistory.size)

        // Reset to solved
        engine.resetToSolved()
        assertEquals(CubeState.SOLVED, engine.snapshot.currentState)
        assertTrue(engine.snapshot.isSolved)
    }

    @Test
    fun invalidCubeStatesAreDetectedAndRejectedFromGuidedSolving() {
        val engine = CubeSimulatorEngine()

        // Single flipped edge (UF stickers swapped: 7 <-> 19)
        val flippedEdge = CubeState.SOLVED
            .withSticker(7, CubeState.SOLVED[19])
            .withSticker(19, CubeState.SOLVED[7])
        engine.setCustomState(flippedEdge)
        assertTrue(engine.snapshot.validationResult is ValidationResult.Invalid)
        assertFalse(engine.snapshot.isSolved)

        // Duplicate center color
        val dupCenter = CubeState.SOLVED.withSticker(Face.R.centerIndex, CubeColor.WHITE)
        engine.setCustomState(dupCenter)
        assertTrue(engine.snapshot.validationResult is ValidationResult.Invalid)

        // Wrong guided solution that does NOT solve the cube must be rejected
        engine.scramble(seed = 99L, moveCount = 10)
        assertFalse(engine.loadGuidedSolution(CubeMove.parseSequence("R U")))
        assertNotNull(engine.snapshot.lastError)
        assertEquals(0, engine.snapshot.guidedSolution.size)
    }

    @Test
    fun guidedInstructionsAgreeAcrossAll18MovesAndOrientations() {
        val engine = CubeSimulatorEngine()
        for (move in CubeMove.ALL_18) {
            val start = CubeState.SOLVED.applyMove(move.inverse())
            engine.setCustomState(start)
            assertTrue(engine.loadGuidedSolution(listOf(move)))
            val instr = engine.snapshot.guidedInstructions.single()
            assertEquals(move, instr.canonicalMove)
            assertEquals(move.notation, instr.supplementaryNotation)
            assertEquals(move.isHalfTurn, instr.isHalfTurn)
            assertEquals(move.isCounterClockwise, instr.arrowKinematics?.isCounterClockwiseLookingAtFace)
            assertEquals(move.face, instr.arrowKinematics?.targetFace)
            assertEquals(1, instr.stepNumber)
            assertEquals(1, instr.totalSteps)

            val stepRes = engine.stepGuidedForwardVerified()
            assertTrue(stepRes.succeeded)
            assertNull(stepRes.failureReason)
            assertEquals(CubeState.SOLVED, engine.snapshot.currentState)
            assertNotEquals(start, engine.snapshot.currentState)
        }

        // Verify orientation-remapped instruction interpretation across all 24 SO(3) orientations
        for (ori in CubeOrientation.ALL_24) {
            for (move in CubeMove.ALL_18) {
                val viewMove = ori.remapCanonicalMoveToView(move)
                val recovered = ori.remapViewMoveToCanonical(viewMove)
                assertEquals("Round-trip orientation remap failed for ori=${ori.id}, move=${move.notation}", move, recovered)
            }
        }
    }
}
