package com.cubeguide.app.simulator

import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.ValidationResult

/**
 * Independent verification record produced for every guided simulator move step.
 */
data class GuidedStepVerification(
    val succeeded: Boolean,
    val stepIndex: Int,
    val instructionNotation: String,
    val interpretedMove: CubeMove?,
    val expectedState: CubeState,
    val actualState: CubeState,
    val failureReason: String? = null
)

/**
 * Immutable UI / test snapshot of [CubeSimulatorEngine].
 * Completely isolated from physical scanner / AR solving session state.
 */
data class CubeSimulatorSnapshot(
    val currentState: CubeState = CubeState.SOLVED,
    val initialState: CubeState = CubeState.SOLVED,
    val scrambleSeed: Long = 202601L,
    val scrambleMoves: List<CubeMove> = emptyList(),
    val moveHistory: List<CubeMove> = emptyList(),
    val redoStack: List<CubeMove> = emptyList(),
    val validationResult: ValidationResult = CubeValidator.validate(CubeState.SOLVED),
    val guidedSolution: List<CubeMove> = emptyList(),
    val guidedInstructions: List<UnifiedMoveInstruction> = emptyList(),
    val guidedStepIndex: Int = 0,
    val activeOrientation: CubeOrientation = CubeOrientation.IDENTITY,
    val lastAnimatedMove: CubeMove? = null,
    val animationNonce: Int = 0,
    val verifiedStepsCount: Int = 0,
    val lastError: String? = null
) {
    val isSolved: Boolean get() = currentState.isSolved()
    val isValid: Boolean get() = validationResult is ValidationResult.Valid
    val canUndo: Boolean get() = moveHistory.isNotEmpty()
    val canRedo: Boolean get() = redoStack.isNotEmpty()
    val hasGuidedSolution: Boolean get() = guidedSolution.isNotEmpty()
    val currentGuidedInstruction: UnifiedMoveInstruction?
        get() = guidedInstructions.getOrNull(guidedStepIndex)
    val guidedComplete: Boolean
        get() = guidedSolution.isNotEmpty() && guidedStepIndex >= guidedSolution.size && isSolved
}

/**
 * Mathematically exact 3x3x3 Rubik's Cube simulator core.
 *
 * Guarantees:
 *  - Every face rotation (U, D, L, R, F, B, prime, double) updates the exact underlying
 *    54-sticker [CubeState] permutation (never visual-only animations).
 *  - Supports reproducible seeded scrambles, full move history, undo, redo, replay, reset,
 *    solved-state detection, invalid-state detection via [CubeValidator], and structured
 *    guided solution playback consuming CubeGuide's real [UnifiedMoveInstruction] model.
 */
class CubeSimulatorEngine(
    initialState: CubeState = CubeState.SOLVED
) {
    private var state: CubeSimulatorSnapshot = CubeSimulatorSnapshot(
        currentState = initialState,
        initialState = initialState,
        validationResult = CubeValidator.validate(initialState)
    )

    val snapshot: CubeSimulatorSnapshot get() = state

    fun applyMove(move: CubeMove): CubeSimulatorSnapshot {
        val nextCube = state.currentState.applyMove(move)
        state = state.copy(
            currentState = nextCube,
            moveHistory = state.moveHistory + move,
            redoStack = emptyList(),
            validationResult = CubeValidator.validate(nextCube),
            guidedSolution = emptyList(),
            guidedInstructions = emptyList(),
            guidedStepIndex = 0,
            lastAnimatedMove = move,
            animationNonce = state.animationNonce + 1,
            lastError = null
        )
        return state
    }

    fun applyNotation(sequence: String): CubeSimulatorSnapshot {
        val moves = CubeMove.parseSequence(sequence)
        for (m in moves) {
            applyMove(m)
        }
        return state
    }

    fun scramble(seed: Long, moveCount: Int = 20): CubeSimulatorSnapshot {
        val clampedLen = moveCount.coerceIn(1, 40)
        val (scrambled, moves) = CubeState.randomScramble(moveCount = clampedLen, seed = seed)
        val validation = CubeValidator.validate(scrambled)
        require(validation is ValidationResult.Valid) {
            "Generated scramble must be mathematically valid for seed=$seed"
        }
        state = CubeSimulatorSnapshot(
            currentState = scrambled,
            initialState = scrambled,
            scrambleSeed = seed,
            scrambleMoves = moves,
            moveHistory = emptyList(),
            redoStack = emptyList(),
            validationResult = validation,
            lastAnimatedMove = moves.lastOrNull(),
            animationNonce = state.animationNonce + 1
        )
        return state
    }

    fun setCustomState(customState: CubeState): CubeSimulatorSnapshot {
        val validation = CubeValidator.validate(customState)
        state = CubeSimulatorSnapshot(
            currentState = customState,
            initialState = customState,
            scrambleSeed = state.scrambleSeed,
            scrambleMoves = emptyList(),
            moveHistory = emptyList(),
            redoStack = emptyList(),
            validationResult = validation,
            animationNonce = state.animationNonce + 1
        )
        return state
    }

    fun resetToSolved(): CubeSimulatorSnapshot {
        state = CubeSimulatorSnapshot(
            currentState = CubeState.SOLVED,
            initialState = CubeState.SOLVED,
            scrambleSeed = state.scrambleSeed,
            validationResult = CubeValidator.validate(CubeState.SOLVED),
            animationNonce = state.animationNonce + 1
        )
        return state
    }

    fun resetToScrambleStart(): CubeSimulatorSnapshot {
        val start = state.initialState
        state = state.copy(
            currentState = start,
            moveHistory = emptyList(),
            redoStack = emptyList(),
            validationResult = CubeValidator.validate(start),
            guidedStepIndex = 0,
            lastAnimatedMove = null,
            animationNonce = state.animationNonce + 1,
            verifiedStepsCount = 0,
            lastError = null
        )
        return state
    }

    fun undo(): Boolean {
        if (state.moveHistory.isEmpty()) return false
        val undone = state.moveHistory.last()
        val remaining = state.moveHistory.dropLast(1)
        val prevState = state.currentState.applyMove(undone.inverse())
        // Double-check exact state consistency against replaying initialState + remaining history
        val replayed = state.initialState.applyMoves(remaining)
        check(prevState == replayed) { "Simulator undo invariant mismatch!" }
        state = state.copy(
            currentState = prevState,
            moveHistory = remaining,
            redoStack = state.redoStack + undone,
            validationResult = CubeValidator.validate(prevState),
            guidedSolution = emptyList(),
            guidedInstructions = emptyList(),
            guidedStepIndex = 0,
            lastAnimatedMove = undone.inverse(),
            animationNonce = state.animationNonce + 1,
            lastError = null
        )
        return true
    }

    fun redo(): Boolean {
        if (state.redoStack.isEmpty()) return false
        val redone = state.redoStack.last()
        val nextRedo = state.redoStack.dropLast(1)
        val nextState = state.currentState.applyMove(redone)
        state = state.copy(
            currentState = nextState,
            moveHistory = state.moveHistory + redone,
            redoStack = nextRedo,
            validationResult = CubeValidator.validate(nextState),
            guidedSolution = emptyList(),
            guidedInstructions = emptyList(),
            guidedStepIndex = 0,
            lastAnimatedMove = redone,
            animationNonce = state.animationNonce + 1,
            lastError = null
        )
        return true
    }

    /**
     * Loads a real solution produced by CubeGuide's solver and builds structured
     * [UnifiedMoveInstruction] steps using [UnifiedMoveInstruction.buildForMove].
     * Rejects invalid cube states or solutions that do not solve the current state.
     */
    fun loadGuidedSolution(
        moves: List<CubeMove>,
        orientation: CubeOrientation = CubeOrientation.IDENTITY
    ): Boolean {
        val validation = CubeValidator.validate(state.currentState)
        if (validation is ValidationResult.Invalid) {
            state = state.copy(lastError = "Cannot solve invalid cube: ${validation.headline}")
            return false
        }
        val expectedFinal = state.currentState.applyMoves(moves)
        if (!expectedFinal.isSolved()) {
            state = state.copy(
                guidedSolution = emptyList(),
                guidedInstructions = emptyList(),
                guidedStepIndex = 0,
                lastError = "Solution replay failed: applying ${moves.size} moves does not solve the cube"
            )
            return false
        }

        val instructions = ArrayList<UnifiedMoveInstruction>(moves.size)
        var cursor = state.currentState
        for (idx in moves.indices) {
            val m = moves[idx]
            instructions.add(
                UnifiedMoveInstruction.buildForMove(
                    canonicalState = cursor,
                    canonicalMove = m,
                    activeOrientation = orientation,
                    stepIndex = idx,
                    totalSteps = moves.size
                )
            )
            cursor = cursor.applyMove(m)
        }

        state = state.copy(
            initialState = state.currentState,
            moveHistory = emptyList(),
            redoStack = emptyList(),
            guidedSolution = moves,
            guidedInstructions = instructions,
            guidedStepIndex = 0,
            activeOrientation = orientation,
            verifiedStepsCount = 0,
            lastError = null
        )
        return true
    }

    /**
     * Consumes the current structured [UnifiedMoveInstruction] emitted by CubeGuide,
     * parses its actual notation/view move back into a canonical move without silently
     * fixing wrong instructions, executes it on the simulator, and independently verifies
     * the resulting cube state.
     */
    fun stepGuidedForwardVerified(): GuidedStepVerification {
        val idx = state.guidedStepIndex
        val instr = state.guidedInstructions.getOrNull(idx)
            ?: return GuidedStepVerification(
                succeeded = false,
                stepIndex = idx,
                instructionNotation = "",
                interpretedMove = null,
                expectedState = state.currentState,
                actualState = state.currentState,
                failureReason = "No guided instruction at step index $idx"
            )

        val parsedViewMove = CubeMove.parse(instr.supplementaryNotation)
            ?: return GuidedStepVerification(
                succeeded = false,
                stepIndex = idx,
                instructionNotation = instr.supplementaryNotation,
                interpretedMove = null,
                expectedState = state.currentState,
                actualState = state.currentState,
                failureReason = "Unparseable instruction notation '${instr.supplementaryNotation}'"
            )

        // Verify internal consistency of structured instruction representation
        if (instr.viewMove != null && instr.viewMove != parsedViewMove) {
            val msg = "Instruction mismatch at step $idx: viewMove=${instr.viewMove.notation} != notation=${instr.supplementaryNotation}"
            state = state.copy(lastError = msg)
            return GuidedStepVerification(false, idx, instr.supplementaryNotation, parsedViewMove, state.currentState, state.currentState, msg)
        }
        val arrow = instr.arrowKinematics
        if (arrow != null) {
            if (arrow.targetFace != parsedViewMove.face ||
                arrow.isHalfTurn != parsedViewMove.isHalfTurn ||
                arrow.isCounterClockwiseLookingAtFace != parsedViewMove.isCounterClockwise
            ) {
                val msg = "Arrow kinematics disagree with move ${parsedViewMove.notation} at step $idx"
                state = state.copy(lastError = msg)
                return GuidedStepVerification(false, idx, instr.supplementaryNotation, parsedViewMove, state.currentState, state.currentState, msg)
            }
        }

        // Convert view move back to canonical move using the instruction's own orientation reference
        val canonicalFromGuide = instr.activeOrientation.remapViewMoveToCanonical(parsedViewMove)
        val expectedMove = state.guidedSolution.getOrNull(idx)
        val expectedNext = if (expectedMove != null) {
            state.currentState.applyMove(expectedMove)
        } else {
            state.currentState.applyMove(canonicalFromGuide)
        }

        val actualNext = state.currentState.applyMove(canonicalFromGuide)
        if (actualNext != expectedNext) {
            val msg = "Guided move mismatch at step $idx: interpreted=${canonicalFromGuide.notation}, expected=${expectedMove?.notation}"
            state = state.copy(lastError = msg)
            return GuidedStepVerification(false, idx, instr.supplementaryNotation, canonicalFromGuide, expectedNext, actualNext, msg)
        }

        state = state.copy(
            currentState = actualNext,
            moveHistory = state.moveHistory + canonicalFromGuide,
            redoStack = emptyList(),
            validationResult = CubeValidator.validate(actualNext),
            guidedStepIndex = idx + 1,
            lastAnimatedMove = canonicalFromGuide,
            animationNonce = state.animationNonce + 1,
            verifiedStepsCount = state.verifiedStepsCount + 1,
            lastError = null
        )
        return GuidedStepVerification(
            succeeded = true,
            stepIndex = idx,
            instructionNotation = instr.supplementaryNotation,
            interpretedMove = canonicalFromGuide,
            expectedState = expectedNext,
            actualState = actualNext,
            failureReason = null
        )
    }

    fun stepGuidedBackward(): Boolean {
        if (state.guidedStepIndex <= 0 || state.moveHistory.isEmpty()) return false
        val lastMove = state.moveHistory.last()
        val prevState = state.currentState.applyMove(lastMove.inverse())
        state = state.copy(
            currentState = prevState,
            moveHistory = state.moveHistory.dropLast(1),
            validationResult = CubeValidator.validate(prevState),
            guidedStepIndex = state.guidedStepIndex - 1,
            lastAnimatedMove = lastMove.inverse(),
            animationNonce = state.animationNonce + 1,
            lastError = null
        )
        return true
    }
}
