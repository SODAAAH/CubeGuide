package com.cubeguide.app.solver

import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState

enum class SolveMode(val id: Int, val title: String, val shortSummary: String) {
    FAST_PRACTICAL(
        id = 0,
        title = "Fast Practical Solve",
        shortSummary = "Instant • typically 19–20 moves • <300 ms target"
    ),
    FEWEST_MOVES(
        id = 1,
        title = "Fewest Moves",
        shortSummary = "Deepening search • ~18–19 moves • up to 3.5 s"
    )
}

/**
 * Default optimization metric is Half-Turn Metric (HTM).
 * QTM is modeled in the solver contract for staged future expansion without burdening v1.0 UI.
 */
enum class MoveMetric(val code: String, val label: String) {
    HTM("HTM", "Half-Turn Metric (90° and 180° each count as 1 move)"),
    QTM("QTM", "Quarter-Turn Metric (future)")
}

/**
 * Honest optimality status badge displayed to the user.
 * PROVEN_OPTIMAL is strictly reserved for mathematically verified optimal solutions.
 */
enum class OptimalityStatus(val wireName: String, val badgeLabel: String, val detail: String) {
    FAST_PRACTICAL(
        wireName = "FAST_PRACTICAL",
        badgeLabel = "Fast Practical",
        detail = "Near-optimal practical two-phase solution optimized for speed."
    ),
    SHORTEST_FOUND_NEAR_OPTIMAL(
        wireName = "SHORTEST_FOUND_NEAR_OPTIMAL",
        badgeLabel = "Shortest Found — Near-Optimal",
        detail = "Shortest verified solution found within the search budget; not mathematically proven globally minimal."
    ),
    PROVEN_OPTIMAL(
        wireName = "PROVEN_OPTIMAL",
        badgeLabel = "Proven Optimal",
        detail = "Mathematically verified minimum-move solution."
    );

    companion object {
        fun fromWire(name: String): OptimalityStatus =
            entries.firstOrNull { it.wireName == name } ?: FAST_PRACTICAL
    }
}

data class SolveProgress(
    val bestLengthSoFar: Int,
    val probes: Long,
    val elapsedMs: Long
)

sealed interface SolveOutcome {
    data class Success(
        val initialState: CubeState,
        val canonicalFacelet: String,
        val moves: List<CubeMove>,
        val optimality: OptimalityStatus,
        val elapsedMs: Long,
        val probes: Long,
        val verifiedReplay: Boolean,
        val mode: SolveMode,
        val metric: MoveMetric = MoveMetric.HTM
    ) : SolveOutcome

    data class Cancelled(val elapsedMs: Long) : SolveOutcome

    data class Failure(
        val code: Int,
        val message: String
    ) : SolveOutcome
}

/**
 * Puzzle-agnostic isolated solver interface (prepared for future H48 IDA* optimal solver,
 * 2x2x2 exact solver, and 4x4x4 TPR solver).
 */
interface CubeSolverContract {
    val engineName: String
    val isNativeAvailable: Boolean
    suspend fun warmup(): Long
    suspend fun solve(
        state: CubeState,
        mode: SolveMode,
        budgetMs: Long,
        maxThreads: Int,
        onProgress: ((SolveProgress) -> Unit)? = null
    ): SolveOutcome
    fun cancelActiveSolve()
}
