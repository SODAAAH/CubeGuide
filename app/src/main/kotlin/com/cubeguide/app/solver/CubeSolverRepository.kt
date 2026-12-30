package com.cubeguide.app.solver

import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.ValidationResult
import kotlinx.coroutines.CancellationException
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.withContext
import java.util.concurrent.atomic.AtomicLong

/**
 * Isolated solver repository wrapping the native Rust min2phase JNI engine.
 * Enforces:
 *  - Pre-solve 5-gate mathematical validation (invalid cubes NEVER reach the native engine).
 *  - Post-solve independent Kotlin replay verification against the original CubeState.
 *  - Clean cancellation propagation into native worker threads.
 *  - Thermal-aware thread budgeting for Snapdragon 7s Gen 2 (POCO X6 5G).
 */
class CubeSolverRepository : CubeSolverContract {

    override val engineName: String = "min2phase-rust (MIT, Native ARM64 JNI)"
    override val isNativeAvailable: Boolean get() = NativeSolverBridge.isAvailable()

    private val activeRequestId = AtomicLong(0L)

    override suspend fun warmup(): Long = withContext(Dispatchers.Default) {
        if (!NativeSolverBridge.isAvailable()) return@withContext -1L
        NativeSolverBridge.nativeInitTables()
    }

    override fun cancelActiveSolve() {
        if (!NativeSolverBridge.isAvailable()) return
        val id = activeRequestId.getAndSet(0L)
        if (id > 0L) {
            NativeSolverBridge.nativeCancelSolve(id)
        } else {
            NativeSolverBridge.nativeCancelSolve(0L)
        }
    }

    override suspend fun solve(
        state: CubeState,
        mode: SolveMode,
        budgetMs: Long,
        maxThreads: Int,
        onProgress: ((SolveProgress) -> Unit)?
    ): SolveOutcome = withContext(Dispatchers.Default) {
        val startedNs = System.nanoTime()

        // 1. Strict mathematical pre-validation gate
        val validation = CubeValidator.validate(state)
        if (validation is ValidationResult.Invalid) {
            return@withContext SolveOutcome.Failure(
                code = -10,
                message = "Invalid cube state (${validation.headline}): ${validation.explanation}"
            )
        }
        val canonicalFacelet = (validation as ValidationResult.Valid).canonicalFacelet

        // 2. Fast-path already-solved cube -> Proven Optimal (0 moves)
        if (state.isSolved()) {
            return@withContext SolveOutcome.Success(
                initialState = state,
                canonicalFacelet = canonicalFacelet,
                moves = emptyList(),
                optimality = OptimalityStatus.PROVEN_OPTIMAL,
                elapsedMs = (System.nanoTime() - startedNs) / 1_000_000L,
                probes = 0L,
                verifiedReplay = true,
                mode = mode
            )
        }

        if (!NativeSolverBridge.isAvailable()) {
            return@withContext SolveOutcome.Failure(
                code = -100,
                message = "Native Rust solver library unavailable: ${NativeSolverBridge.getLoadError()}"
            )
        }

        val reqId = NativeSolverBridge.nativeNextRequestId()
        activeRequestId.set(reqId)

        val callback = onProgress?.let { listener ->
            object : NativeSolveProgressCallback {
                override fun onBestLengthFound(bestLen: Int, probes: Long, elapsedMs: Long) {
                    listener(SolveProgress(bestLen, probes, elapsedMs))
                }
            }
        }

        try {
            val payload = NativeSolverBridge.nativeSolve(
                requestId = reqId,
                facelet = canonicalFacelet,
                modeId = mode.id,
                budgetMs = budgetMs,
                maxThreads = maxThreads.coerceIn(1, 4),
                progressCallback = callback
            )
            parseAndVerifyNativePayload(state, canonicalFacelet, mode, payload, startedNs)
        } catch (ce: CancellationException) {
            NativeSolverBridge.nativeCancelSolve(reqId)
            throw ce
        } finally {
            activeRequestId.compareAndSet(reqId, 0L)
        }
    }

    /**
     * Quick single-threaded replan (<100ms typical) from an observed wrong-move state during live AR.
     */
    suspend fun replanFast(state: CubeState): SolveOutcome = solve(
        state = state,
        mode = SolveMode.FAST_PRACTICAL,
        budgetMs = 200L,
        maxThreads = 1,
        onProgress = null
    )

    companion object {
        internal fun parseAndVerifyNativePayload(
            initialState: CubeState,
            canonicalFacelet: String,
            mode: SolveMode,
            payload: String,
            startedNs: Long
        ): SolveOutcome {
            val parts = payload.split("|", limit = 7)
            if (parts.isEmpty()) {
                return SolveOutcome.Failure(-99, "Empty solver payload")
            }
            if (parts[0] == "ERR") {
                val code = parts.getOrNull(1)?.toIntOrNull() ?: -99
                val msg = parts.getOrNull(2) ?: "Solver error"
                if (code == -7) {
                    return SolveOutcome.Cancelled((System.nanoTime() - startedNs) / 1_000_000L)
                }
                return SolveOutcome.Failure(code, msg)
            }
            if (parts[0] != "OK" || parts.size < 7) {
                return SolveOutcome.Failure(-98, "Malformed solver response: $payload")
            }

            val optimality = OptimalityStatus.fromWire(parts[1])
            val elapsedMs = parts[2].toLongOrNull() ?: ((System.nanoTime() - startedNs) / 1_000_000L)
            val probes = parts[3].toLongOrNull() ?: 0L
            val nativeVerified = parts[4] == "1"
            val rawMoves = parts[6].trim()

            val moves = try {
                CubeMove.parseSequence(rawMoves)
            } catch (e: Exception) {
                return SolveOutcome.Failure(-97, "Move parse failed: ${e.message}")
            }

            // Independent Kotlin replay verification against the original CubeState!
            val finalState = initialState.applyMoves(moves)
            val kotlinVerified = finalState.isSolved()
            if (!nativeVerified || !kotlinVerified) {
                return SolveOutcome.Failure(
                    code = -9,
                    message = "Replay verification failed (native=$nativeVerified, kotlin=$kotlinVerified) for '$rawMoves'"
                )
            }

            return SolveOutcome.Success(
                initialState = initialState,
                canonicalFacelet = canonicalFacelet,
                moves = moves,
                optimality = optimality,
                elapsedMs = elapsedMs,
                probes = probes,
                verifiedReplay = true,
                mode = mode
            )
        }
    }
}
