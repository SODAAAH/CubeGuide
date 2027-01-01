package com.cubeguide.app.vision.tracking

/**
 * Outcome emitted by [SolveProgressionController] when processing a move-verification snapshot
 * or step transition request.
 */
enum class ProgressionDirective {
    NO_OP,
    SCHEDULE_AUTO_ADVANCE,
    WAIT_FOR_MANUAL_NEXT,
    STEP_ADVANCED,
    SOLVE_COMPLETED
}

/**
 * Immutable snapshot of step progression and concurrency-generation identity.
 *
 * Every step transition, restart, replan, or recalibration advances [stepGeneration] monotonically
 * so delayed CV callbacks or superseded coroutines can never mutate or double-advance a new step.
 */
data class StepProgressionState(
    val solveSessionId: Long = 0L,
    val stepGeneration: Long = 0L,
    val currentStepIndex: Int = 0,
    val totalSteps: Int = 0,
    val isAdvancingStep: Boolean = false,
    val isCompleted: Boolean = false
)

/**
 * Thread-safe progression controller coordinating verified physical moves with step advancement
 * and lifecycle-safe concurrency protection.
 *
 * Guarantees:
 *  - Each step has a unique monotonic [StepProgressionState.stepGeneration].
 *  - Duplicate verified frames within a step schedule at most ONE auto-advance.
 *  - Delayed camera callbacks or coroutines stamped with an older generation are ignored.
 *  - Restarting, stepping back, or replanning invalidates any in-flight verification immediately.
 *  - Manual mode (`autoAdvanceEnabled = false`) reports [ProgressionDirective.WAIT_FOR_MANUAL_NEXT]
 *    and never schedules automatic progression.
 *  - The final move emits [ProgressionDirective.SOLVE_COMPLETED] strictly once.
 */
class SolveProgressionController {
    private var state = StepProgressionState()
    private var sessionCounter: Long = 0L
    private var generationCounter: Long = 0L
    private var autoScheduledGeneration: Long = -1L
    private var autoCommittedGeneration: Long = -1L

    @Synchronized
    fun snapshot(): StepProgressionState = state

    @Synchronized
    fun startSolve(totalSteps: Int): StepProgressionState {
        sessionCounter += 1L
        generationCounter += 1L
        autoScheduledGeneration = -1L
        autoCommittedGeneration = -1L
        val safeTotal = totalSteps.coerceAtLeast(0)
        state = StepProgressionState(
            solveSessionId = sessionCounter,
            stepGeneration = generationCounter,
            currentStepIndex = 0,
            totalSteps = safeTotal,
            isAdvancingStep = false,
            isCompleted = safeTotal == 0
        )
        return state
    }

    @Synchronized
    fun isObservationCurrent(observedGeneration: Long): Boolean {
        return observedGeneration < 0L || observedGeneration == state.stepGeneration
    }

    @Synchronized
    fun onVerificationResult(
        verification: VerificationSnapshot,
        observedGeneration: Long,
        autoAdvanceEnabled: Boolean
    ): Pair<ProgressionDirective, StepProgressionState> {
        if (!isObservationCurrent(observedGeneration) || state.isCompleted || state.totalSteps <= 0) {
            return ProgressionDirective.NO_OP to state
        }
        if (state.isAdvancingStep) {
            return ProgressionDirective.NO_OP to state
        }

        if (verification.state == VerificationState.CONFIRMED && autoAdvanceEnabled) {
            if (autoScheduledGeneration == state.stepGeneration) {
                return ProgressionDirective.NO_OP to state
            }
            autoScheduledGeneration = state.stepGeneration
            state = state.copy(isAdvancingStep = true)
            return ProgressionDirective.SCHEDULE_AUTO_ADVANCE to state
        }

        if (verification.phase == VerificationPhase.MOVE_COMPLETE_MANUAL) {
            return ProgressionDirective.WAIT_FOR_MANUAL_NEXT to state
        }

        return ProgressionDirective.NO_OP to state
    }

    @Synchronized
    fun commitStepAdvance(
        fromAutoVerify: Boolean,
        expectedGeneration: Long? = null
    ): Pair<ProgressionDirective, StepProgressionState> {
        if (state.isCompleted || state.totalSteps <= 0) {
            return ProgressionDirective.NO_OP to state
        }
        if (expectedGeneration != null && expectedGeneration != state.stepGeneration) {
            return ProgressionDirective.NO_OP to state
        }
        if (fromAutoVerify && autoCommittedGeneration == state.stepGeneration) {
            return ProgressionDirective.NO_OP to state
        }
        if (fromAutoVerify) {
            autoCommittedGeneration = state.stepGeneration
        }

        val nextIdx = state.currentStepIndex + 1
        generationCounter += 1L
        autoScheduledGeneration = -1L

        state = if (nextIdx >= state.totalSteps) {
            state.copy(
                currentStepIndex = state.totalSteps,
                stepGeneration = generationCounter,
                isAdvancingStep = false,
                isCompleted = true
            )
        } else {
            state.copy(
                currentStepIndex = nextIdx,
                stepGeneration = generationCounter,
                isAdvancingStep = false,
                isCompleted = false
            )
        }

        val directive = if (state.isCompleted) {
            ProgressionDirective.SOLVE_COMPLETED
        } else {
            ProgressionDirective.STEP_ADVANCED
        }
        return directive to state
    }

    @Synchronized
    fun stepBack(): StepProgressionState {
        if (state.totalSteps <= 0) return state
        generationCounter += 1L
        autoScheduledGeneration = -1L
        val prevIdx = (state.currentStepIndex - 1).coerceAtLeast(0)
        state = state.copy(
            currentStepIndex = prevIdx,
            stepGeneration = generationCounter,
            isAdvancingStep = false,
            isCompleted = false
        )
        return state
    }

    @Synchronized
    fun restartSolve(): StepProgressionState {
        return startSolve(state.totalSteps)
    }

    @Synchronized
    fun replan(newTotalSteps: Int): StepProgressionState {
        return startSolve(newTotalSteps)
    }

    @Synchronized
    fun bumpGeneration(): StepProgressionState {
        generationCounter += 1L
        autoScheduledGeneration = -1L
        state = state.copy(
            stepGeneration = generationCounter,
            isAdvancingStep = false
        )
        return state
    }

    @Synchronized
    fun clear(): StepProgressionState {
        generationCounter += 1L
        autoScheduledGeneration = -1L
        autoCommittedGeneration = -1L
        state = StepProgressionState(
            solveSessionId = sessionCounter,
            stepGeneration = generationCounter,
            currentStepIndex = 0,
            totalSteps = 0,
            isAdvancingStep = false,
            isCompleted = false
        )
        return state
    }
}
