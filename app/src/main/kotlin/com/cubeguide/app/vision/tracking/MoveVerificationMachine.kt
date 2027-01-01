package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ObservedFaceReading

/**
 * Coarse verification state kept stable for existing UI and regression contracts.
 */
enum class VerificationState {
    WAITING,
    CONFIRMED,
    AMBIGUOUS,
    WRONG_MOVE,
    TRACKING_LOST,
    DESYNCHRONIZED
}

/**
 * Granular lifecycle phase matching the complete automatic-progression state machine:
 *   WAITING_FOR_MOVE -> MOVEMENT_DETECTED -> VERIFYING_EXPECTED_STATE
 *     -> STABLE_CONFIRMATION -> MOVE_COMPLETE_AUTO / MOVE_COMPLETE_MANUAL
 *   plus WRONG_MOVE_RETRY, NOT_OBSERVABLE, REACQUIRING_ORIENTATION, TRACKING_LOST, DESYNCHRONIZED.
 */
enum class VerificationPhase(val conciseStatusText: String) {
    WAITING_FOR_MOVE("Perform the indicated turn"),
    MOVEMENT_DETECTED("Move detected"),
    VERIFYING_EXPECTED_STATE("Checking your move..."),
    STABLE_CONFIRMATION("Move verified"),
    MOVE_COMPLETE_AUTO("Move verified"),
    MOVE_COMPLETE_MANUAL("Move verified — tap Next to continue"),
    WRONG_MOVE_RETRY("That turn does not match. Try again"),
    NOT_OBSERVABLE("Reposition the cube to show the target face"),
    REACQUIRING_ORIENTATION("Reacquiring cube"),
    TRACKING_LOST("Reacquiring cube"),
    DESYNCHRONIZED("Reposition the cube to show the target face")
}

data class VerificationSnapshot(
    val state: VerificationState,
    val activeOrientation: CubeOrientation,
    val remappedTargetMove: CubeMove?,
    val isHiddenBackFace: Boolean,
    val halfTurnRemainingMove: CubeMove? = null,
    val detectedWrongMove: CubeMove? = null,
    val undoCorrectionMove: CubeMove? = null,
    val observedWrongCubeState: CubeState? = null,
    val userMessage: String = "",
    val phase: VerificationPhase = VerificationPhase.WAITING_FOR_MOVE,
    val isObservable: Boolean = !isHiddenBackFace,
    val isMoveVerified: Boolean = (state == VerificationState.CONFIRMED)
) {
    /** Concise single-line status bar text aligned with the AR guidance specification. */
    val statusLabel: String get() = phase.conciseStatusText
}

/**
 * Explicit Smart Hybrid Move Verification & Orientation Reacquisition State Machine.
 *
 * Compares settled front-face (+ optional secondary adjacent visible face) observations against:
 *  - S_t (expected current state across all 24 whole-cube rigid orientations)
 *  - S_{t+1} (expected next state after applying target move)
 *  - Intermediate 90° state when the target move is a 180° half-turn (R2 -> remaining R)
 *  - All 17 alternate 1-move neighbors S_t · m_wrong (identifying wrong direction or wrong face)
 *
 * Safety & accuracy guarantees:
 *  - Supports all 24 rigid orientations including symmetric / solid back faces and nonstandard schemes.
 *  - Hysteresis-protected orientation reacquisition (`orientationSettleWindowMs`) prevents mid-rotation
 *    flicker while reliably restoring AR guidance when the user rotates the cube to expose a back face.
 *  - Distinguishes whole-cube rotations from layer turns (including F/F'/F2 vs Z-roll via multi-face
 *    evidence or active-grip Front-turn priority).
 *  - Explicitly detects unobservable views (hidden Back face or 0-delta front view) instead of hanging.
 *  - Verifies moves in BOTH Automatic mode (`MOVE_COMPLETE_AUTO` / `CONFIRMED`) and Manual mode
 *    (`MOVE_COMPLETE_MANUAL` / `WAITING`, waiting for manual Next).
 *  - Never advances on ambiguous evidence, optical flow alone, tracking loss, or timers.
 */
class MoveVerificationMachine(
    private val settleWindowMs: Long = 350L,
    private val desyncTimeoutMs: Long = 2600L,
    private val dropoutGraceMs: Long = 280L,
    private val autoRemapOrientation: Boolean = true,
    private val orientationSettleWindowMs: Long = 0L
) {
    private var currentState: VerificationState = VerificationState.WAITING
    private var currentPhase: VerificationPhase = VerificationPhase.WAITING_FOR_MOVE
    private var activeOrientation: CubeOrientation = CubeOrientation.IDENTITY

    private var pendingKind: CandidateKind = CandidateKind.NONE
    private var pendingMove: CubeMove? = null
    private var pendingOrientation: CubeOrientation? = null
    private var pendingSinceMs: Long = 0L
    private var lastValidPendingMs: Long = 0L

    private var pendingReacqOrientation: CubeOrientation? = null
    private var pendingReacqSinceMs: Long = 0L
    private var lastValidReacqMs: Long = 0L

    private var unmatchedSinceMs: Long = 0L
    private var manualMoveVerifiedForStep: Boolean = false

    private enum class CandidateKind {
        NONE,
        CONFIRMED_NEXT,
        HALF_TURN_PARTIAL,
        WRONG_MOVE
    }

    fun resetForStep(orientation: CubeOrientation = activeOrientation) {
        currentState = VerificationState.WAITING
        currentPhase = VerificationPhase.WAITING_FOR_MOVE
        activeOrientation = orientation
        clearPending()
        clearPendingReacq()
        unmatchedSinceMs = 0L
        manualMoveVerifiedForStep = false
    }

    fun setOrientation(orientation: CubeOrientation) {
        activeOrientation = orientation
        clearPendingReacq()
    }

    fun currentSnapshot(
        canonicalCurrentState: CubeState,
        canonicalTargetMove: CubeMove?
    ): VerificationSnapshot {
        val remapped = canonicalTargetMove?.let { activeOrientation.remapCanonicalMoveToView(it) }
        val isBack = remapped?.face == Face.B
        val observable = canonicalTargetMove == null ||
            (!isBack && CubeOrientation.isMoveObservableFromView(canonicalCurrentState, canonicalTargetMove, activeOrientation))
        val phase = when {
            manualMoveVerifiedForStep -> VerificationPhase.MOVE_COMPLETE_MANUAL
            !observable -> VerificationPhase.NOT_OBSERVABLE
            else -> currentPhase
        }
        return VerificationSnapshot(
            state = currentState,
            activeOrientation = activeOrientation,
            remappedTargetMove = remapped,
            isHiddenBackFace = isBack,
            userMessage = if (!observable) phase.conciseStatusText else "",
            phase = phase,
            isObservable = observable,
            isMoveVerified = manualMoveVerifiedForStep || currentState == VerificationState.CONFIRMED
        )
    }

    /**
     * Feeds a new camera tracking observation into the state machine.
     *
     * @param secondaryObservedFaces Optional adjacent visible cube face readings from the same frame
     *   (disambiguates rotationally symmetric faces and F-turns vs whole-cube Z-rolls).
     */
    fun onObservation(
        canonicalCurrentState: CubeState,
        canonicalTargetMove: CubeMove?,
        observedFront9: List<CubeColor>?,
        trackingStatus: TrackingStatus,
        autoAdvanceEnabled: Boolean,
        nowMs: Long,
        secondaryObservedFaces: List<ObservedFaceReading> = emptyList()
    ): VerificationSnapshot {
        if (canonicalTargetMove == null) {
            currentState = VerificationState.CONFIRMED
            currentPhase = VerificationPhase.MOVE_COMPLETE_AUTO
            return VerificationSnapshot(
                state = VerificationState.CONFIRMED,
                activeOrientation = activeOrientation,
                remappedTargetMove = null,
                isHiddenBackFace = false,
                phase = VerificationPhase.MOVE_COMPLETE_AUTO,
                isObservable = true,
                isMoveVerified = true
            )
        }

        if (trackingStatus == TrackingStatus.LOST_FALLBACK || observedFront9 == null || observedFront9.size != 9) {
            currentState = VerificationState.TRACKING_LOST
            currentPhase = VerificationPhase.TRACKING_LOST
            // Preserve in-flight settle timers across brief glare/blur dropouts (<= dropoutGraceMs)
            // so real handheld micro-flicker cannot reset verification or reacquisition forever.
            if (pendingKind == CandidateKind.NONE || (nowMs - lastValidPendingMs) > dropoutGraceMs) {
                clearPending()
            }
            if (pendingReacqOrientation == null || (nowMs - lastValidReacqMs) > dropoutGraceMs) {
                clearPendingReacq()
            }
            val remapped = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
            return VerificationSnapshot(
                state = VerificationState.TRACKING_LOST,
                activeOrientation = activeOrientation,
                remappedTargetMove = remapped,
                isHiddenBackFace = remapped.face == Face.B,
                userMessage = VerificationPhase.TRACKING_LOST.conciseStatusText,
                phase = VerificationPhase.TRACKING_LOST,
                isObservable = remapped.face != Face.B,
                isMoveVerified = manualMoveVerifiedForStep
            )
        }

        val secondaryDirs = secondaryObservedFaces.map { it.directionFromPrimary }
        val remappedNow = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
        val isHiddenBack = remappedNow.face == Face.B
        val isObservableNow = !isHiddenBack && CubeOrientation.isMoveObservableFromView(
            canonicalState = canonicalCurrentState,
            canonicalMove = canonicalTargetMove,
            orientation = activeOrientation,
            visibleSecondaryDirections = secondaryDirs
        )

        val expectedNextState = canonicalCurrentState.applyMove(canonicalTargetMove)

        // Score S_t across all 24 orientations using primary + optional secondary visible faces
        val currentMatch = CubeOrientation.matchVisibleFaces(
            expectedState = canonicalCurrentState,
            observedFront9 = observedFront9,
            secondaryFaces = secondaryObservedFaces,
            preferredOrientation = activeOrientation
        )
        val currentInActiveScore = countFrontMatch(canonicalCurrentState, observedFront9, activeOrientation)
        val nextInActiveScore = if (!isHiddenBack) {
            countFrontMatch(expectedNextState, observedFront9, activeOrientation)
        } else {
            0
        }
        val nextMatchEarly = if (!isHiddenBack) {
            bestVisibleMatch(expectedNextState, observedFront9, secondaryObservedFaces, activeOrientation)
        } else {
            MultiScore(activeOrientation, 0, 0)
        }

        // Exact S_{t+1} beating S_t (e.g. 1-sticker diff where S_t=8/9 and S_{t+1}=9/9,
        // or 2-face view where secondary face proves S_{t+1} over a rolled S_t).
        val nextStrictlyBeatsCurrent =
            !isHiddenBack && isObservableNow && (
                (nextMatchEarly.primaryScore == 9 && currentMatch.primaryScore < 9) ||
                    (secondaryObservedFaces.isNotEmpty() &&
                        nextMatchEarly.primaryScore >= 8 &&
                        nextMatchEarly.totalScore > currentMatch.totalScore)
                )

        // For Front-face turns (F, F', F2 — including Back-face moves remapped to F after turning
        // the cube around!), rotating the Front layer 90°/180° yields the EXACT same 9 front stickers
        // as rolling the entire cube around Z (same frontFace, rotated upFace).
        // When only the front face is visible and the active instruction is F/F'/F2:
        //  - If the front face still has the same center (frontFace == activeOrientation.frontFace)
        //    and upright S_t no longer matches (<8/9), check whether this is a Front layer turn
        //    (F, F', F2) instead of silently remapping a Z-roll!
        val isSingleFaceFrontTurnAlias =
            remappedNow.face == Face.F &&
                isObservableNow &&
                secondaryObservedFaces.isEmpty() &&
                currentMatch.bestOrientation.frontFace == activeOrientation.frontFace &&
                currentMatch.bestOrientation.id != activeOrientation.id &&
                currentInActiveScore < 8 &&
                (nextInActiveScore >= 8 || matchesAnyFrontFaceTurn(canonicalCurrentState, observedFront9, activeOrientation))

        // In fixed-grip mode (!autoRemapOrientation), trust upright S_{t+1} (>=8/9) once upright S_t
        // no longer matches (<8/9).
        val fixedGripNextWins =
            !autoRemapOrientation &&
                !isHiddenBack &&
                isObservableNow &&
                ((nextInActiveScore >= 8 && currentInActiveScore < 8) ||
                    (nextInActiveScore == 9 && currentInActiveScore < 9))

        val scoreNeighborsInActiveGrip = fixedGripNextWins || isSingleFaceFrontTurnAlias

        // 1. Check if observation matches S_t (unchanged, or whole-cube rotated to any of 24 orientations).
        if (currentMatch.primaryScore >= 8 &&
            !nextStrictlyBeatsCurrent &&
            !fixedGripNextWins &&
            !isSingleFaceFrontTurnAlias
        ) {
            val matchedOri = currentMatch.bestOrientation
            clearPending()
            unmatchedSinceMs = 0L

            if (autoRemapOrientation && currentMatch.isConfident && matchedOri.id != activeOrientation.id) {
                val settledReacq = advanceOrientationPending(matchedOri, nowMs)
                if (!settledReacq) {
                    currentState = VerificationState.WAITING
                    currentPhase = VerificationPhase.REACQUIRING_ORIENTATION
                    return VerificationSnapshot(
                        state = VerificationState.WAITING,
                        activeOrientation = activeOrientation,
                        remappedTargetMove = remappedNow,
                        isHiddenBackFace = isHiddenBack,
                        userMessage = VerificationPhase.REACQUIRING_ORIENTATION.conciseStatusText,
                        phase = VerificationPhase.REACQUIRING_ORIENTATION,
                        isObservable = isObservableNow,
                        isMoveVerified = manualMoveVerifiedForStep
                    )
                }
                activeOrientation = matchedOri
                clearPendingReacq()
            } else if (matchedOri.id == activeOrientation.id) {
                clearPendingReacq()
            }

            val updatedRemapped = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
            val updatedBack = updatedRemapped.face == Face.B
            val updatedObservable = !updatedBack && CubeOrientation.isMoveObservableFromView(
                canonicalState = canonicalCurrentState,
                canonicalMove = canonicalTargetMove,
                orientation = activeOrientation,
                visibleSecondaryDirections = secondaryDirs
            )

            currentState = VerificationState.WAITING
            currentPhase = if (updatedObservable) {
                VerificationPhase.WAITING_FOR_MOVE
            } else {
                VerificationPhase.NOT_OBSERVABLE
            }
            val msg = when {
                !updatedObservable -> VerificationPhase.NOT_OBSERVABLE.conciseStatusText
                matchedOri.id != activeOrientation.id && currentInActiveScore < 8 ->
                    "Cube rotated — turn to match Front & Top"
                else -> VerificationPhase.WAITING_FOR_MOVE.conciseStatusText
            }
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = updatedRemapped,
                isHiddenBackFace = updatedBack,
                userMessage = msg,
                phase = currentPhase,
                isObservable = updatedObservable,
                isMoveVerified = false
            )
        }

        // Cannot verify a hidden Back-face move or a 0-delta unobservable view from this vantage point;
        // guide user to reposition the cube instead of silently hanging or falsely confirming.
        if (isHiddenBack || !isObservableNow) {
            clearPending()
            clearPendingReacq()
            currentState = VerificationState.WAITING
            currentPhase = VerificationPhase.NOT_OBSERVABLE
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = isHiddenBack,
                userMessage = VerificationPhase.NOT_OBSERVABLE.conciseStatusText,
                phase = VerificationPhase.NOT_OBSERVABLE,
                isObservable = false,
                isMoveVerified = false
            )
        }

        clearPendingReacq()

        // 2. Score S_{t+1} (expected next state) and all 17 alternate 1-move neighbors
        val nextMatch = nextMatchEarly

        var bestWrongMove: CubeMove? = null
        var bestWrongPrimaryScore = -1
        var bestWrongTotalScore = -1
        var bestWrongOrient = activeOrientation
        var wrongTieCount = 0

        for (altMove in CubeMove.ALL_18) {
            if (altMove == canonicalTargetMove) continue
            val altState = canonicalCurrentState.applyMove(altMove)
            val m = if (scoreNeighborsInActiveGrip) {
                scoreInFixedOrientation(altState, observedFront9, secondaryObservedFaces, activeOrientation)
            } else {
                bestVisibleMatch(altState, observedFront9, secondaryObservedFaces, activeOrientation)
            }
            if (m.totalScore > bestWrongTotalScore ||
                (m.totalScore == bestWrongTotalScore && m.primaryScore > bestWrongPrimaryScore)
            ) {
                bestWrongTotalScore = m.totalScore
                bestWrongPrimaryScore = m.primaryScore
                bestWrongMove = altMove
                bestWrongOrient = m.orientation
                wrongTieCount = 1
            } else if (m.totalScore == bestWrongTotalScore && m.primaryScore == bestWrongPrimaryScore) {
                wrongTieCount++
            }
        }

        val effectiveNextPrimary = if (scoreNeighborsInActiveGrip) nextInActiveScore else nextMatch.primaryScore
        val effectiveNextTotal = if (scoreNeighborsInActiveGrip) {
            scoreInFixedOrientation(expectedNextState, observedFront9, secondaryObservedFaces, activeOrientation).totalScore
        } else {
            nextMatch.totalScore
        }
        val effectiveNextOrient = if (scoreNeighborsInActiveGrip) activeOrientation else nextMatch.orientation

        // 3. Check for incomplete half-turn (target is X2, user performed X or X' -> 90° done)
        if (canonicalTargetMove.isHalfTurn && bestWrongMove != null &&
            bestWrongMove.face == canonicalTargetMove.face &&
            bestWrongPrimaryScore >= 8 && bestWrongTotalScore > effectiveNextTotal
        ) {
            val settled = advancePending(CandidateKind.HALF_TURN_PARTIAL, bestWrongMove, bestWrongOrient, nowMs)
            unmatchedSinceMs = 0L
            val remainingCanonical = CubeMove(canonicalTargetMove.face, bestWrongMove.quarterTurns)
            val orientForRemaining = if (autoRemapOrientation && !scoreNeighborsInActiveGrip && settled) {
                bestWrongOrient
            } else {
                activeOrientation
            }
            val remainingView = orientForRemaining.remapCanonicalMoveToView(remainingCanonical)
            currentState = VerificationState.WAITING
            currentPhase = if (settled) VerificationPhase.WAITING_FOR_MOVE else VerificationPhase.VERIFYING_EXPECTED_STATE
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = orientForRemaining,
                remappedTargetMove = remainingView,
                isHiddenBackFace = remainingView.face == Face.B,
                halfTurnRemainingMove = if (settled) remainingView else null,
                userMessage = if (settled) {
                    "Halfway there — one more quarter turn (${remainingView.notation})"
                } else {
                    VerificationPhase.VERIFYING_EXPECTED_STATE.conciseStatusText
                },
                phase = currentPhase,
                isObservable = true,
                isMoveVerified = false
            )
        }

        // 4. Unambiguous match for S_{t+1} (expected move succeeded), or exact 9/9 front-face
        // match to S_{t+1} that genuinely changed from S_t and ties only because another move
        // produces the mathematically identical visible stickers from this viewpoint.
        val currentBaselinePrimary = if (scoreNeighborsInActiveGrip) currentInActiveScore else currentMatch.primaryScore
        val unresolvableExactNextTie =
            effectiveNextPrimary == 9 &&
                bestWrongPrimaryScore == 9 &&
                effectiveNextTotal == bestWrongTotalScore &&
                currentBaselinePrimary < 9
        if (effectiveNextPrimary >= 8 && (effectiveNextTotal > bestWrongTotalScore || unresolvableExactNextTie)) {
            unmatchedSinceMs = 0L

            // If manual mode already verified this step, keep presenting verified manual state cleanly
            if (!autoAdvanceEnabled && manualMoveVerifiedForStep) {
                currentState = VerificationState.WAITING
                currentPhase = VerificationPhase.MOVE_COMPLETE_MANUAL
                return VerificationSnapshot(
                    state = VerificationState.WAITING,
                    activeOrientation = activeOrientation,
                    remappedTargetMove = remappedNow,
                    isHiddenBackFace = false,
                    userMessage = VerificationPhase.MOVE_COMPLETE_MANUAL.conciseStatusText,
                    phase = VerificationPhase.MOVE_COMPLETE_MANUAL,
                    isObservable = true,
                    isMoveVerified = true
                )
            }

            val settled = advancePending(CandidateKind.CONFIRMED_NEXT, canonicalTargetMove, effectiveNextOrient, nowMs)
            if (settled) {
                if (autoRemapOrientation && !scoreNeighborsInActiveGrip) {
                    activeOrientation = effectiveNextOrient
                }
                clearPending()
                val updatedRemapped = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
                return if (autoAdvanceEnabled) {
                    currentState = VerificationState.CONFIRMED
                    currentPhase = VerificationPhase.MOVE_COMPLETE_AUTO
                    VerificationSnapshot(
                        state = VerificationState.CONFIRMED,
                        activeOrientation = activeOrientation,
                        remappedTargetMove = updatedRemapped,
                        isHiddenBackFace = false,
                        userMessage = VerificationPhase.MOVE_COMPLETE_AUTO.conciseStatusText,
                        phase = VerificationPhase.MOVE_COMPLETE_AUTO,
                        isObservable = true,
                        isMoveVerified = true
                    )
                } else {
                    manualMoveVerifiedForStep = true
                    currentState = VerificationState.WAITING
                    currentPhase = VerificationPhase.MOVE_COMPLETE_MANUAL
                    VerificationSnapshot(
                        state = VerificationState.WAITING,
                        activeOrientation = activeOrientation,
                        remappedTargetMove = updatedRemapped,
                        isHiddenBackFace = false,
                        userMessage = VerificationPhase.MOVE_COMPLETE_MANUAL.conciseStatusText,
                        phase = VerificationPhase.MOVE_COMPLETE_MANUAL,
                        isObservable = true,
                        isMoveVerified = true
                    )
                }
            }

            currentState = VerificationState.WAITING
            currentPhase = VerificationPhase.VERIFYING_EXPECTED_STATE
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = VerificationPhase.VERIFYING_EXPECTED_STATE.conciseStatusText,
                phase = VerificationPhase.VERIFYING_EXPECTED_STATE,
                isObservable = true,
                isMoveVerified = false
            )
        }

        // 5. Unambiguous match for a wrong 1-move neighbor S_t · m_wrong
        if (bestWrongMove != null &&
            bestWrongPrimaryScore >= 8 &&
            bestWrongTotalScore > effectiveNextTotal &&
            wrongTieCount == 1
        ) {
            unmatchedSinceMs = 0L
            val settled = advancePending(CandidateKind.WRONG_MOVE, bestWrongMove, bestWrongOrient, nowMs)
            if (settled) {
                currentState = VerificationState.WRONG_MOVE
                currentPhase = VerificationPhase.WRONG_MOVE_RETRY
                val wrongOrientForHud = if (autoRemapOrientation && !scoreNeighborsInActiveGrip) {
                    bestWrongOrient
                } else {
                    activeOrientation
                }
                val wrongView = wrongOrientForHud.remapCanonicalMoveToView(bestWrongMove)
                val undoView = wrongView.inverse()
                val wrongState = canonicalCurrentState.applyMove(bestWrongMove)
                val explanation = buildWrongMoveExplanation(remappedNow, wrongView)
                return VerificationSnapshot(
                    state = VerificationState.WRONG_MOVE,
                    activeOrientation = wrongOrientForHud,
                    remappedTargetMove = remappedNow,
                    isHiddenBackFace = false,
                    detectedWrongMove = wrongView,
                    undoCorrectionMove = undoView,
                    observedWrongCubeState = wrongState,
                    userMessage = explanation,
                    phase = VerificationPhase.WRONG_MOVE_RETRY,
                    isObservable = true,
                    isMoveVerified = false
                )
            }
            currentState = VerificationState.AMBIGUOUS
            currentPhase = VerificationPhase.VERIFYING_EXPECTED_STATE
            return VerificationSnapshot(
                state = VerificationState.AMBIGUOUS,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = VerificationPhase.VERIFYING_EXPECTED_STATE.conciseStatusText,
                phase = VerificationPhase.VERIFYING_EXPECTED_STATE,
                isObservable = true,
                isMoveVerified = false
            )
        }

        // 6. Ambiguous tie (never auto-advance!)
        if (effectiveNextPrimary >= 7 && effectiveNextTotal == bestWrongTotalScore) {
            clearPending()
            currentState = VerificationState.AMBIGUOUS
            currentPhase = VerificationPhase.VERIFYING_EXPECTED_STATE
            return VerificationSnapshot(
                state = VerificationState.AMBIGUOUS,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Hold steady or tap Next to confirm",
                phase = VerificationPhase.VERIFYING_EXPECTED_STATE,
                isObservable = true,
                isMoveVerified = false
            )
        }

        // 7. Mid-turn / unmatched transition -> MOVEMENT_DETECTED briefly, then DESYNCHRONIZED after timeout
        clearPending()
        if (unmatchedSinceMs == 0L) unmatchedSinceMs = nowMs
        val unmatchedElapsed = nowMs - unmatchedSinceMs
        if (unmatchedElapsed >= desyncTimeoutMs) {
            currentState = VerificationState.DESYNCHRONIZED
            currentPhase = VerificationPhase.DESYNCHRONIZED
            return VerificationSnapshot(
                state = VerificationState.DESYNCHRONIZED,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Cube doesn't match this step — step back or resync",
                phase = VerificationPhase.DESYNCHRONIZED,
                isObservable = true,
                isMoveVerified = false
            )
        }

        currentState = VerificationState.AMBIGUOUS
        currentPhase = if (unmatchedElapsed < 650L) {
            VerificationPhase.MOVEMENT_DETECTED
        } else {
            VerificationPhase.VERIFYING_EXPECTED_STATE
        }
        return VerificationSnapshot(
            state = VerificationState.AMBIGUOUS,
            activeOrientation = activeOrientation,
            remappedTargetMove = remappedNow,
            isHiddenBackFace = false,
            userMessage = currentPhase.conciseStatusText,
            phase = currentPhase,
            isObservable = true,
            isMoveVerified = false
        )
    }

    private data class MultiScore(
        val orientation: CubeOrientation,
        val primaryScore: Int,
        val totalScore: Int
    )

    private fun countFrontMatch(
        state: CubeState,
        observedFront9: List<CubeColor>,
        orientation: CubeOrientation
    ): Int {
        val rotated = orientation.applyToState(state).faceStickers(Face.F)
        var score = 0
        for (i in 0 until 9) {
            if (rotated[i] == observedFront9[i]) score++
        }
        return score
    }

    private fun scoreInFixedOrientation(
        state: CubeState,
        observedFront9: List<CubeColor>,
        secondaryFaces: List<ObservedFaceReading>,
        orientation: CubeOrientation
    ): MultiScore {
        val rotated = orientation.applyToState(state)
        val front = rotated.faceStickers(Face.F)
        var pScore = 0
        for (i in 0 until 9) {
            if (front[i] == observedFront9[i]) pScore++
        }
        var sScore = 0
        for (sec in secondaryFaces) {
            if (sec.colors9.size != 9) continue
            val expectedSec = rotated.faceStickers(sec.directionFromPrimary.viewFace)
            sScore += CubeOrientation.bestInPlaneRotationMatchCount(expectedSec, sec.colors9)
        }
        return MultiScore(orientation, pScore, pScore + sScore)
    }

    private fun bestVisibleMatch(
        state: CubeState,
        observedFront9: List<CubeColor>,
        secondaryFaces: List<ObservedFaceReading>,
        preferredOrientation: CubeOrientation
    ): MultiScore {
        val pref = scoreInFixedOrientation(state, observedFront9, secondaryFaces, preferredOrientation)
        val maxPossible = 9 * (1 + secondaryFaces.count { it.colors9.size == 9 })
        if (pref.totalScore == maxPossible) return pref

        val matched = CubeOrientation.matchVisibleFaces(
            expectedState = state,
            observedFront9 = observedFront9,
            secondaryFaces = secondaryFaces,
            preferredOrientation = preferredOrientation
        )
        return if (pref.totalScore >= matched.totalScore && pref.primaryScore >= matched.primaryScore) {
            pref
        } else {
            MultiScore(matched.bestOrientation, matched.primaryScore, matched.totalScore)
        }
    }

    private fun matchesAnyFrontFaceTurn(
        canonicalState: CubeState,
        observedFront9: List<CubeColor>,
        orientation: CubeOrientation
    ): Boolean {
        val frontCanonicalFace = orientation.viewToCanonicalFace[Face.F] ?: Face.F
        for (q in 1..3) {
            val turned = canonicalState.applyMove(CubeMove(frontCanonicalFace, q))
            if (countFrontMatch(turned, observedFront9, orientation) >= 8) return true
        }
        return false
    }

    private fun advancePending(
        kind: CandidateKind,
        move: CubeMove,
        orientation: CubeOrientation,
        nowMs: Long
    ): Boolean {
        if (pendingKind == kind && pendingMove == move) {
            lastValidPendingMs = nowMs
            return (nowMs - pendingSinceMs) >= settleWindowMs
        }
        pendingKind = kind
        pendingMove = move
        pendingOrientation = orientation
        pendingSinceMs = nowMs
        lastValidPendingMs = nowMs
        return settleWindowMs <= 0L
    }

    private fun advanceOrientationPending(
        orientation: CubeOrientation,
        nowMs: Long
    ): Boolean {
        if (orientationSettleWindowMs <= 0L) return true
        if (pendingReacqOrientation?.id == orientation.id) {
            lastValidReacqMs = nowMs
            return (nowMs - pendingReacqSinceMs) >= orientationSettleWindowMs
        }
        pendingReacqOrientation = orientation
        pendingReacqSinceMs = nowMs
        lastValidReacqMs = nowMs
        return false
    }

    private fun clearPending() {
        pendingKind = CandidateKind.NONE
        pendingMove = null
        pendingOrientation = null
        pendingSinceMs = 0L
        lastValidPendingMs = 0L
    }

    private fun clearPendingReacq() {
        pendingReacqOrientation = null
        pendingReacqSinceMs = 0L
        lastValidReacqMs = 0L
    }

    private fun buildWrongMoveExplanation(expected: CubeMove, actual: CubeMove): String {
        val detail = if (expected.face == actual.face) {
            when {
                expected.isCounterClockwise && actual.isClockwise ->
                    "Turned ${actual.face.plainName} face clockwise instead of counterclockwise"
                expected.isClockwise && actual.isCounterClockwise ->
                    "Turned ${actual.face.plainName} face counterclockwise instead of clockwise"
                else ->
                    "Turned ${actual.notation} instead of ${expected.notation}"
            }
        } else {
            "Turned the ${actual.face.plainName} face (${actual.notation}) instead of ${expected.face.plainName} (${expected.notation})"
        }
        return "${VerificationPhase.WRONG_MOVE_RETRY.conciseStatusText} — $detail"
    }
}
