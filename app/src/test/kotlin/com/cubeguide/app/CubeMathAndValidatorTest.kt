package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationErrorCode
import com.cubeguide.app.model.ValidationResult
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotEquals
import org.junit.Assert.assertTrue
import org.junit.Test

class CubeMathAndValidatorTest {

    @Test
    fun solvedCubeIsValidAndCanonical() {
        val res = CubeValidator.validate(CubeState.SOLVED)
        assertTrue(res is ValidationResult.Valid)
        assertEquals(
            "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB",
            (res as ValidationResult.Valid).canonicalFacelet
        )
        assertTrue(CubeState.SOLVED.isSolved())
    }

    @Test
    fun moveOrderInverseAndHalfTurns() {
        // Every single move repeated 4 times returns solved; half-turns repeated twice return solved
        for (face in Face.ALL) {
            val cw = CubeMove(face, 1)
            val half = CubeMove(face, 2)
            val ccw = CubeMove(face, 3)

            assertEquals(ccw, cw.inverse())
            assertEquals(cw, ccw.inverse())
            assertEquals(half, half.inverse())

            assertEquals(CubeState.SOLVED, CubeState.SOLVED.applyMoves(listOf(cw, cw, cw, cw)))
            assertEquals(CubeState.SOLVED, CubeState.SOLVED.applyMoves(listOf(half, half)))
            assertEquals(CubeState.SOLVED, CubeState.SOLVED.applyMoves(listOf(cw, ccw)))
            assertEquals(CubeState.SOLVED.applyMove(half), CubeState.SOLVED.applyMoves(listOf(cw, cw)))
        }

        // Sexy move (R U R' U') has order 6
        val sexy = CubeMove.parseSequence("R U R' U'")
        var s = CubeState.SOLVED
        repeat(6) { s = s.applyMoves(sexy) }
        assertTrue(s.isSolved())
    }

    @Test
    fun knownBenchmarkStatesValidateAndInvert() {
        val benchmarks = listOf(
            "F2 B2 U2 D2 L2 R2", // Checkerboard (6f*)
            "U R2 F B R B2 R U2 L B2 R U' D' R2 F R' L B2 U2 F2", // Superflip (20f*)
            "R U2 F' D L2 B R' U' F2 D' L U B2 R2"
        )
        for (seqStr in benchmarks) {
            val seq = CubeMove.parseSequence(seqStr)
            val scrambled = CubeState.SOLVED.applyMoves(seq)
            assertFalse(scrambled.isSolved())
            assertTrue(CubeValidator.validate(scrambled) is ValidationResult.Valid)
            val solvedBack = scrambled.applyMoves(CubeMove.invertSequence(seq))
            assertEquals(CubeState.SOLVED, solvedBack)
        }
    }

    @Test
    fun randomValidScrambles200ValidateAndReplay() {
        for (seed in 1L..200L) {
            val (scrambled, moves) = CubeState.randomScramble(22, seed = seed)
            val validation = CubeValidator.validate(scrambled)
            assertTrue("Seed $seed must be valid", validation is ValidationResult.Valid)
            val inv = CubeMove.invertSequence(moves)
            assertEquals(CubeState.SOLVED, scrambled.applyMoves(inv))
        }
    }

    @Test
    fun invalidStatesAreStrictlyRejectedByFiveGateValidator() {
        // 1. Duplicate centers
        val dupCenter = CubeState.SOLVED.withSticker(Face.U.centerIndex, CubeColor.RED)
        val r1 = CubeValidator.validate(dupCenter)
        assertTrue(r1 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.DUPLICATE_CENTERS, (r1 as ValidationResult.Invalid).code)

        // 2. Color count mismatch (10 red, 8 white)
        val badCount = CubeState.SOLVED.withSticker(0, CubeColor.RED)
        val r2 = CubeValidator.validate(badCount)
        assertTrue(r2 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.INVALID_COLOR_COUNTS, (r2 as ValidationResult.Invalid).code)

        // 3. Single twisted corner (UFR: U8=8, R0=9, F2=20 cycled)
        val twisted = CubeState.SOLVED
            .withSticker(8, CubeState.SOLVED[9])
            .withSticker(9, CubeState.SOLVED[20])
            .withSticker(20, CubeState.SOLVED[8])
        val r3 = CubeValidator.validate(twisted)
        assertTrue(r3 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.CORNER_ORIENTATION_ERROR, (r3 as ValidationResult.Invalid).code)

        // 4. Single flipped edge (UF: U7=7 <-> F1=19)
        val flipped = CubeState.SOLVED
            .withSticker(7, CubeState.SOLVED[19])
            .withSticker(19, CubeState.SOLVED[7])
        val r4 = CubeValidator.validate(flipped)
        assertTrue(r4 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.EDGE_ORIENTATION_ERROR, (r4 as ValidationResult.Invalid).code)

        // 5. Parity mismatch (swap 2 edges only: UF (7,19) <-> UR (5,10))
        val badParity = CubeState.SOLVED
            .withSticker(7, CubeState.SOLVED[5])
            .withSticker(5, CubeState.SOLVED[7])
            .withSticker(19, CubeState.SOLVED[10])
            .withSticker(10, CubeState.SOLVED[19])
        val r5 = CubeValidator.validate(badParity)
        assertTrue(r5 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.PARITY_MISMATCH, (r5 as ValidationResult.Invalid).code)

        // 6. Impossible / duplicate edge piece (swap U7=White on UF with F7=Green on DF -> UF=(G,G), DF=(Y,W))
        val badEdge = CubeState.SOLVED
            .withSticker(7, CubeColor.GREEN)
            .withSticker(25, CubeColor.WHITE)
        val r6 = CubeValidator.validate(badEdge)
        assertTrue(r6 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.INVALID_EDGE_INVENTORY, (r6 as ValidationResult.Invalid).code)

        // 7. Impossible / duplicate corner piece (swap U8=White on UFR with F8=Green on DFR -> UFR=(G,R,G), DFR=(Y,W,R))
        val badCorner = CubeState.SOLVED
            .withSticker(8, CubeColor.GREEN)
            .withSticker(26, CubeColor.WHITE)
        val r7 = CubeValidator.validate(badCorner)
        assertTrue(r7 is ValidationResult.Invalid)
        assertEquals(ValidationErrorCode.INVALID_CORNER_INVENTORY, (r7 as ValidationResult.Invalid).code)
    }

    @Test
    fun all24RigidOrientationsSatisfyMoveEquivariance() {
        val all24 = CubeOrientation.ALL_24
        assertEquals(24, all24.size)

        val (scrambled, _) = CubeState.randomScramble(16, seed = 42L)
        // For EVERY orientation g in O(24) and EVERY move m in all 18 HTM moves:
        // g(apply(s, m)) == apply(g(s), g.remapCanonicalMoveToView(m))
        for (orient in all24) {
            val rotatedBefore = orient.applyToState(scrambled)
            assertTrue(CubeValidator.validate(rotatedBefore) is ValidationResult.Valid)

            for (move in CubeMove.ALL_18) {
                val afterCanonical = orient.applyToState(scrambled.applyMove(move))
                val viewMove = orient.remapCanonicalMoveToView(move)
                val afterView = rotatedBefore.applyMove(viewMove)
                assertEquals(
                    "Equivariance mismatch for orientation ${orient.id} (${orient.frontFace}/${orient.upFace}) and move ${move.notation} -> ${viewMove.notation}",
                    afterCanonical,
                    afterView
                )
                assertEquals(move, orient.remapViewMoveToCanonical(viewMove))
            }
        }
    }

    @Test
    fun movePlainLanguageAndColorAnchoring() {
        val m = CubeMove.parse("R'")!!
        assertEquals("R'", m.notation)
        assertEquals("Turn the right face counterclockwise", m.plainLanguageInstruction())
        val anchored = m.anchorToColor(CubeState.SOLVED)
        assertEquals(CubeColor.RED, anchored.centerColor)

        // If user rotates cube so Red center is now Front, anchored R' must remap to F'
        val redFrontOrient = CubeOrientation.findByFrontAndUp(Face.R, Face.U)!!
        val remapped = redFrontOrient.resolveColorMove(anchored, CubeState.SOLVED)
        assertEquals("F'", remapped.notation)
        assertNotEquals(m.notation, remapped.notation)
    }
}
