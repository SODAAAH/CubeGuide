package com.cubeguide.app

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.data.SolveHistoryDatabase
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.Pt2D
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class NativeSolverInstrumentedTest {

    @Test
    fun nativeRustSolverAndOpenCvLoadAndSolveOnAndroid() = runBlocking {
        assertTrue("Rust JNI libcubeguide_solver.so must load", NativeSolverBridge.isAvailable())
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())

        val repo = CubeSolverRepository()
        val initMs = repo.warmup()
        assertTrue("Warmup returned $initMs", initMs >= 0L)

        // Fast Practical across 15 random valid cubes
        val solveTimes = mutableListOf<Long>()
        for (seed in 1L..15L) {
            val (cube, _) = CubeState.randomScramble(20, seed = seed)
            val t0 = System.nanoTime()
            val outcome = repo.solve(cube, SolveMode.FAST_PRACTICAL, budgetMs = 250L, maxThreads = 1)
            val dtMs = (System.nanoTime() - t0) / 1_000_000L
            assertTrue("Solve failed for seed $seed: $outcome", outcome is SolveOutcome.Success)
            val ok = outcome as SolveOutcome.Success
            solveTimes.add(dtMs)
            assertTrue(ok.verifiedReplay)
            assertTrue(ok.moves.size <= 21)
            assertTrue(cube.applyMoves(ok.moves).isSolved())
        }
        solveTimes.sort()
        val p95 = solveTimes[((solveTimes.size - 1) * 0.95).toInt()]
        Log.i("CubeGuideBench", "ARM64 FastPractical 15 cubes: avg=${solveTimes.average()}ms p95=${p95}ms max=${solveTimes.last()}ms")

        // Fewest Moves reports honest Near-Optimal badge
        val (hardCube, _) = CubeState.randomScramble(24, seed = 777L)
        var progressCount = 0
        val fm = repo.solve(
            state = hardCube,
            mode = SolveMode.FEWEST_MOVES,
            budgetMs = 1200L,
            maxThreads = 2,
            onProgress = { progressCount++ }
        )
        assertTrue(fm is SolveOutcome.Success)
        val fmOk = fm as SolveOutcome.Success
        assertEquals(OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL, fmOk.optimality)
        assertTrue(fmOk.verifiedReplay)
        assertTrue(progressCount >= 1)
    }

    @Test
    fun solveHistorySqlitePersistsRecordsOffline() = runBlocking {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val db = SolveHistoryDatabase(ctx)
        db.clearAll()
        val id = db.insertSolve(
            canonicalFacelet = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB",
            movesNotation = "R U R' U'",
            moveCount = 4,
            solveComputeMs = 18L,
            userElapsedMs = 45_000L,
            mode = SolveMode.FAST_PRACTICAL,
            optimality = OptimalityStatus.FAST_PRACTICAL
        )
        assertTrue(id > 0L)
        assertEquals(1, db.records.value.size)
        assertEquals(4, db.records.value.first().moveCount)
        db.deleteSolve(id)
        assertEquals(0, db.records.value.size)
    }

    @Test
    fun openCvFullFrameMultiScaleDetectorRunsFastOnArm64() {
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())

        val mat = Mat(960, 540, CvType.CV_8UC3, Scalar(185.0, 180.0, 175.0))
        try {
            // Draw a 3x3 stickered Rubik's Cube near the lower-right (completely outside old center reticle!)
            val cx = 360.0
            val cy = 720.0
            val side = 190.0
            val angleRad = 28.0 * PI / 180.0
            val c = cos(angleRad)
            val s = sin(angleRad)
            fun rot(lx: Double, ly: Double): Point = Point(cx + lx * c - ly * s, cy + lx * s + ly * c)

            // Black outer body
            val half = side * 0.5
            val outerPts = org.opencv.core.MatOfPoint(
                rot(-half, -half), rot(half, -half), rot(half, half), rot(-half, half)
            )
            Imgproc.fillConvexPoly(mat, outerPts, Scalar(16.0, 18.0, 22.0))
            outerPts.release()

            val palette = listOf(
                Scalar(205.0, 32.0, 36.0), Scalar(240.0, 240.0, 238.0), Scalar(28.0, 86.0, 212.0),
                Scalar(24.0, 154.0, 68.0), Scalar(240.0, 208.0, 25.0), Scalar(242.0, 118.0, 22.0),
                Scalar(28.0, 86.0, 212.0), Scalar(205.0, 32.0, 36.0), Scalar(24.0, 154.0, 68.0)
            )
            val cell = side / 3.0
            val inset = 5.0
            for (row in 0..2) {
                for (col in 0..2) {
                    val x0 = -half + col * cell + inset
                    val y0 = -half + row * cell + inset
                    val x1 = -half + (col + 1) * cell - inset
                    val y1 = -half + (row + 1) * cell - inset
                    val tile = org.opencv.core.MatOfPoint(rot(x0, y0), rot(x1, y0), rot(x1, y1), rot(x0, y1))
                    Imgproc.fillConvexPoly(mat, tile, palette[row * 3 + col])
                    tile.release()
                }
            }

            // Warmup + timed 5-frame benchmark
            val warmup = CubeFaceAnalyzer.detectCandidateFaceQuads(mat)
            assertTrue("OpenCV full-frame detector must find off-center rotated cube", warmup.isNotEmpty())

            val times = mutableListOf<Double>()
            var matched = false
            for (i in 0 until 5) {
                val t0 = System.nanoTime()
                val cands = CubeFaceAnalyzer.detectCandidateFaceQuads(mat)
                times.add((System.nanoTime() - t0) / 1_000_000.0)
                if (cands.any { cand ->
                        val dcx = cand.corners.sumOf { it.x } * 0.25
                        val dcy = cand.corners.sumOf { it.y } * 0.25
                        hypot(dcx - cx, dcy - cy) < side * 0.18
                    }
                ) {
                    matched = true
                }
            }
            Log.i("CubeGuideBench", "ARM64 OpenCV full-frame 540x960 detect avg=${"%.1f".format(times.average())}ms cands=${warmup.size}")
            assertTrue("OpenCV candidate must localize off-center rotated cube at ($cx,$cy)", matched)
        } finally {
            mat.release()
        }
    }
}
