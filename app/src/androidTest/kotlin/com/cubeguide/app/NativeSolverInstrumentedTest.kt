package com.cubeguide.app

import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.data.SolveHistoryDatabase
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith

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
        for (seed in 1L..15L) {
            val (cube, _) = CubeState.randomScramble(20, seed = seed)
            val outcome = repo.solve(cube, SolveMode.FAST_PRACTICAL, budgetMs = 250L, maxThreads = 1)
            assertTrue("Solve failed for seed $seed: $outcome", outcome is SolveOutcome.Success)
            val ok = outcome as SolveOutcome.Success
            assertTrue(ok.verifiedReplay)
            assertTrue(ok.moves.size <= 21)
            assertTrue(cube.applyMoves(ok.moves).isSolved())
        }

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
}
