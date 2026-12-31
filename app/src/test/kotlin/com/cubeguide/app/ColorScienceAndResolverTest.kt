package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.color.HungarianSolver
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.random.Random

class ColorScienceAndResolverTest {

    /**
     * Exact reference test pairs from Sharma, Wu, and Dalal (2005),
     * "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data",
     * Table 1 (pairs 1, 2, 17, 20, 25).
     */
    @Test
    fun ciede2000MatchesSharma2005ReferenceVectors() {
        val pairs = listOf(
            Triple(CieLab(50.0, 2.6772, -79.7751), CieLab(50.0, 0.0, -82.7485), 2.0425),
            Triple(CieLab(50.0, 3.1571, -77.2803), CieLab(50.0, 0.0, -82.7485), 2.8615),
            Triple(CieLab(50.0, 2.5, 0.0), CieLab(50.0, 0.0, -2.5), 4.3065),
            Triple(CieLab(50.0, 2.5, 0.0), CieLab(73.0, 25.0, -18.0), 27.1492),
            Triple(CieLab(2.0776, 0.0795, -1.1350), CieLab(0.9033, -0.0636, -0.5514), 0.9082)
        )
        for ((c1, c2, expected) in pairs) {
            val actual = CieLab.deltaE2000(c1, c2)
            assertEquals("CIEDE2000 mismatch for $c1 vs $c2", expected, actual, 0.001)
        }
        // Identity distance is strictly 0
        assertEquals(0.0, CieLab.deltaE2000(CieLab(65.0, 32.0, -14.0), CieLab(65.0, 32.0, -14.0)), 1e-9)
    }

    @Test
    fun hungarianSolverFindsExactMinimumAssignment() {
        val cost = arrayOf(
            doubleArrayOf(9.0, 2.0, 7.0, 8.0),
            doubleArrayOf(6.0, 4.0, 3.0, 7.0),
            doubleArrayOf(5.0, 8.0, 1.0, 8.0),
            doubleArrayOf(7.0, 6.0, 9.0, 4.0)
        )
        val assignment = HungarianSolver.solve(cost)
        val totalCost = assignment.indices.sumOf { r -> cost[r][assignment[r]] }
        // Optimal: (0->1:2) + (1->0:6) + (2->2:1) + (3->3:4) = 13.0
        assertEquals(13.0, totalCost, 1e-6)
        assertEquals(4, assignment.toSet().size)
    }

    @Test
    fun globalColorResolverRecoversScrambledCubeUnderWarmTungstenLighting() {
        val (groundTruth, _) = CubeState.randomScramble(20, seed = 99L)
        val rng = Random(2026)

        // Simulate realistic 2700K warm indoor tungsten lighting + compressed red/orange + sensor noise
        val warmPalette = mapOf(
            CubeColor.WHITE to CieLab(86.0, 4.0, 15.0),     // Warm yellowish-white!
            CubeColor.YELLOW to CieLab(84.0, 8.0, 62.0),
            CubeColor.RED to CieLab(44.0, 56.0, 36.0),      // Shifted close to orange
            CubeColor.ORANGE to CieLab(60.0, 45.0, 56.0),
            CubeColor.GREEN to CieLab(52.0, -44.0, 34.0),
            CubeColor.BLUE to CieLab(34.0, 10.0, -48.0)
        )

        val observations = Face.ALL.associateWith { face ->
            val tiles = groundTruth.faceStickers(face).map { col ->
                val base = warmPalette.getValue(col)
                CieLab(
                    l = (base.l + rng.nextDouble(-2.5, 2.5)).coerceIn(0.0, 100.0),
                    a = base.a + rng.nextDouble(-2.5, 2.5),
                    b = base.b + rng.nextDouble(-2.5, 2.5)
                )
            }
            FaceLabObservation(
                face = face,
                labTiles = tiles,
                glareRatios = FloatArray(9) { 0.02f },
                sharpnessScore = 85.0
            )
        }

        val resolved = GlobalColorResolver.resolveAll54(observations)
        assertEquals(groundTruth, resolved.cubeState)
        assertTrue(CubeValidator.validate(resolved.cubeState) is ValidationResult.Valid)
        assertTrue("Centers must be well separated", resolved.minCenterSeparation > 15.0)
    }

    @Test
    fun defaultProvisionalSeparatesLitStickerlessOrangeFromShadowedYellow() {
        val profile = CalibratedColorProfile.DEFAULT_PROVISIONAL
        val samples = listOf(
            "lit orange F00" to Triple(255, 188, 97) to CubeColor.ORANGE,
            "lit orange F12" to Triple(255, 184, 92) to CubeColor.ORANGE,
            "shadowed orange D01" to Triple(203, 100, 33) to CubeColor.ORANGE,
            "front orange F10" to Triple(227, 111, 43) to CubeColor.ORANGE,
            "front orange F22" to Triple(227, 107, 42) to CubeColor.ORANGE,
            "shadowed yellow D11" to Triple(181, 150, 40) to CubeColor.YELLOW,
            "shadowed yellow D12" to Triple(177, 152, 39) to CubeColor.YELLOW,
            "front yellow F20" to Triple(198, 165, 49) to CubeColor.YELLOW,
            "shadowed red D00" to Triple(126, 40, 23) to CubeColor.RED
        )
        for ((meta, expected) in samples) {
            val (label, rgb) = meta
            val (actual, _) = profile.classifySingle(CieLab.fromRgb(rgb.first, rgb.second, rgb.third))
            assertEquals("Wrong provisional color for $label RGB=$rgb", expected, actual)
        }
    }
}
