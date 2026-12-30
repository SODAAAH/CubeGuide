package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face

/**
 * Explicit Move Verification State Machine states required by specification.
 */
enum class VerificationState {
    WAITING,
    CONFIRMED,
    AMBIGUOUS,
    WRONG_MOVE,
    TRACKING_LOST,
    DESYNCHRONIZED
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
    val userMessage: String = ""
)

/**
 * Explicit Smart Hybrid Move Verification State Machine.
 *
 * Compares settled (~350 ms) front-face sticker observations against:
 *  - S_t (expected current state across all 24 whole-cube rotations)
 *  - S_{t+1} (expected next state after applying target move)
 *  - Intermediate 90° state when the target move is a 180° half-turn (R2 -> remaining R)
 *  - All 17 alternate 1-move neighbors S_t · m_wrong (identifying wrong direction or wrong face)
 *
 * Safety guarantees:
 *  - Never automatically advances on ambiguous visual evidence (multiple states tie or < 8/9 match).
 *  - Never deadlocks on unobservable Back-face (B) moves (explicitly flags manual confirmation).
 *  - Recognizes whole-cube rotations cleanly and dynamically remaps the intended move to the new grip.
 */
class MoveVerificationMachine(
    private val settleWindowMs: Long = 350L,
    private val desyncTimeoutMs: Long = 2600L
) {
    private var currentState: VerificationState = VerificationState.WAITING
    private var activeOrientation: CubeOrientation = CubeOrientation.IDENTITY

    private var pendingKind: CandidateKind = CandidateKind.NONE
    private var pendingMove: CubeMove? = null
    private var pendingOrientation: CubeOrientation? = null
    private var pendingSinceMs: Long = 0L
    private var unmatchedSinceMs: Long = 0L

    private enum class CandidateKind {
        NONE,
        CONFIRMED_NEXT,
        HALF_TURN_PARTIAL,
        WRONG_MOVE
    }

    fun resetForStep(orientation: CubeOrientation = activeOrientation) {
        currentState = VerificationState.WAITING
        activeOrientation = orientation
        clearPending()
        unmatchedSinceMs = 0L
    }

    fun setOrientation(orientation: CubeOrientation) {
        activeOrientation = orientation
    }

    fun currentSnapshot(
        canonicalCurrentState: CubeState,
        canonicalTargetMove: CubeMove?
    ): VerificationSnapshot {
        val remapped = canonicalTargetMove?.let { activeOrientation.remapCanonicalMoveToView(it) }
        val isBack = remapped?.face == Face.B
        return VerificationSnapshot(
            state = currentState,
            activeOrientation = activeOrientation,
            remappedTargetMove = remapped,
            isHiddenBackFace = isBack,
            userMessage = if (isBack) "Back face hidden — tap Next after turning" else ""
        )
    }

    /**
     * Feeds a new camera tracking observation into the state machine.
     */
    fun onObservation(
        canonicalCurrentState: CubeState,
        canonicalTargetMove: CubeMove?,
        observedFront9: List<CubeColor>?,
        trackingStatus: TrackingStatus,
        autoAdvanceEnabled: Boolean,
        nowMs: Long
    ): VerificationSnapshot {
        if (canonicalTargetMove == null) {
            return VerificationSnapshot(
                state = VerificationState.CONFIRMED,
                activeOrientation = activeOrientation,
                remappedTargetMove = null,
                isHiddenBackFace = false
            )
        }

        if (trackingStatus == TrackingStatus.LOST_FALLBACK || observedFront9 == null || observedFront9.size != 9) {
            currentState = VerificationState.TRACKING_LOST
            clearPending()
            val remapped = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
            return VerificationSnapshot(
                state = VerificationState.TRACKING_LOST,
                activeOrientation = activeOrientation,
                remappedTargetMove = remapped,
                isHiddenBackFace = remapped.face == Face.B,
                userMessage = "Bring cube into frame or use the 3D guide"
            )
        }

        val remappedNow = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
        val isHiddenBack = remappedNow.face == Face.B

        // 1. Check if observation matches S_t (unchanged, or whole-cube rotated)
        val currentMatches = CubeOrientation.matchFrontFace(canonicalCurrentState, observedFront9)
        val bestCurrent = currentMatches.first()
        if (bestCurrent.second >= 8) {
            // Check if user rotated the whole cube cleanly in their hands
            val secondCurrent = currentMatches.getOrNull(1)
            val uniqueCurrent = secondCurrent == null || bestCurrent.second > secondCurrent.second
            if (uniqueCurrent && bestCurrent.first.id != activeOrientation.id) {
                activeOrientation = bestCurrent.first
            }
            val updatedRemapped = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove)
            val updatedBack = updatedRemapped.face == Face.B
            currentState = VerificationState.WAITING
            clearPending()
            unmatchedSinceMs = 0L
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = updatedRemapped,
                isHiddenBackFace = updatedBack,
                userMessage = if (updatedBack) "Back face hidden — tap Next after turning" else ""
            )
        }

        // If auto-advance is paused/disabled or move is a hidden Back face turn, do not auto-advance
        if (!autoAdvanceEnabled || isHiddenBack) {
            currentState = VerificationState.WAITING
            clearPending()
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = isHiddenBack,
                userMessage = if (isHiddenBack) "Tap Next after turning the back face" else "Manual pacing active"
            )
        }

        // 2. Score S_{t+1} (expected next state) and all 17 alternate 1-move neighbors
        val expectedNextState = canonicalCurrentState.applyMove(canonicalTargetMove)
        val nextMatch = bestFaceMatch(expectedNextState, observedFront9, activeOrientation)

        var bestWrongMove: CubeMove? = null
        var bestWrongScore = -1
        var bestWrongOrient = activeOrientation
        var wrongTieCount = 0

        for (altMove in CubeMove.ALL_18) {
            if (altMove == canonicalTargetMove) continue
            val altState = canonicalCurrentState.applyMove(altMove)
            val (orient, score) = bestFaceMatch(altState, observedFront9, activeOrientation)
            if (score > bestWrongScore) {
                bestWrongScore = score
                bestWrongMove = altMove
                bestWrongOrient = orient
                wrongTieCount = 1
            } else if (score == bestWrongScore) {
                wrongTieCount++
            }
        }

        // 3. Check for incomplete half-turn (target is X2, user performed X or X' -> 90° done)
        if (canonicalTargetMove.isHalfTurn && bestWrongMove != null &&
            bestWrongMove.face == canonicalTargetMove.face &&
            bestWrongScore >= 8 && bestWrongScore > nextMatch.second
        ) {
            val settled = advancePending(CandidateKind.HALF_TURN_PARTIAL, bestWrongMove, bestWrongOrient, nowMs)
            unmatchedSinceMs = 0L
            val remainingCanonical = CubeMove(canonicalTargetMove.face, bestWrongMove.quarterTurns)
            val remainingView = bestWrongOrient.remapCanonicalMoveToView(remainingCanonical)
            currentState = VerificationState.WAITING
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = if (settled) bestWrongOrient else activeOrientation,
                remappedTargetMove = remainingView,
                isHiddenBackFace = remainingView.face == Face.B,
                halfTurnRemainingMove = if (settled) remainingView else null,
                userMessage = if (settled) "Halfway there — one more quarter turn (${remainingView.notation})" else "Completing half-turn..."
            )
        }

        // 4. Unambiguous match for S_{t+1} (expected move succeeded)
        if (nextMatch.second >= 8 && nextMatch.second > bestWrongScore) {
            unmatchedSinceMs = 0L
            val settled = advancePending(CandidateKind.CONFIRMED_NEXT, canonicalTargetMove, nextMatch.first, nowMs)
            if (settled) {
                activeOrientation = nextMatch.first
                currentState = VerificationState.CONFIRMED
                clearPending()
                return VerificationSnapshot(
                    state = VerificationState.CONFIRMED,
                    activeOrientation = activeOrientation,
                    remappedTargetMove = activeOrientation.remapCanonicalMoveToView(canonicalTargetMove),
                    isHiddenBackFace = false,
                    userMessage = "Move verified"
                )
            }
            currentState = VerificationState.WAITING
            return VerificationSnapshot(
                state = VerificationState.WAITING,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Verifying turn..."
            )
        }

        // 5. Unambiguous match for a wrong 1-move neighbor S_t · m_wrong
        if (bestWrongMove != null && bestWrongScore >= 8 && bestWrongScore > nextMatch.second && wrongTieCount == 1) {
            unmatchedSinceMs = 0L
            val settled = advancePending(CandidateKind.WRONG_MOVE, bestWrongMove, bestWrongOrient, nowMs)
            if (settled) {
                currentState = VerificationState.WRONG_MOVE
                val wrongView = bestWrongOrient.remapCanonicalMoveToView(bestWrongMove)
                val undoView = wrongView.inverse()
                val wrongState = canonicalCurrentState.applyMove(bestWrongMove)
                val explanation = buildWrongMoveExplanation(remappedNow, wrongView)
                return VerificationSnapshot(
                    state = VerificationState.WRONG_MOVE,
                    activeOrientation = bestWrongOrient,
                    remappedTargetMove = remappedNow,
                    isHiddenBackFace = false,
                    detectedWrongMove = wrongView,
                    undoCorrectionMove = undoView,
                    observedWrongCubeState = wrongState,
                    userMessage = explanation
                )
            }
            currentState = VerificationState.AMBIGUOUS
            return VerificationSnapshot(
                state = VerificationState.AMBIGUOUS,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Checking move..."
            )
        }

        // 6. Ambiguous tie (never auto-advance!)
        if (nextMatch.second >= 7 && nextMatch.second == bestWrongScore) {
            clearPending()
            currentState = VerificationState.AMBIGUOUS
            return VerificationSnapshot(
                state = VerificationState.AMBIGUOUS,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Hold steady or tap Next to confirm"
            )
        }

        // 7. Unmatched face persisting > desyncTimeoutMs -> DESYNCHRONIZED
        clearPending()
        if (unmatchedSinceMs == 0L) unmatchedSinceMs = nowMs
        if (nowMs - unmatchedSinceMs >= desyncTimeoutMs) {
            currentState = VerificationState.DESYNCHRONIZED
            return VerificationSnapshot(
                state = VerificationState.DESYNCHRONIZED,
                activeOrientation = activeOrientation,
                remappedTargetMove = remappedNow,
                isHiddenBackFace = false,
                userMessage = "Cube doesn't match this step — step back or resync"
            )
        }

        currentState = VerificationState.AMBIGUOUS
        return VerificationSnapshot(
            state = VerificationState.AMBIGUOUS,
            activeOrientation = activeOrientation,
            remappedTargetMove = remappedNow,
            isHiddenBackFace = false,
            userMessage = "Adjust cube angle to verify"
        )
    }

    private fun bestFaceMatch(
        state: CubeState,
        observedFront9: List<CubeColor>,
        preferredOrientation: CubeOrientation
    ): Pair<CubeOrientation, Int> {
        val prefRotated = preferredOrientation.applyToState(state).faceStickers(Face.F)
        var prefScore = 0
        for (i in 0 until 9) {
            if (prefRotated[i] == observedFront9[i]) prefScore++
        }
        if (prefScore == 9) return preferredOrientation to 9

        val all = CubeOrientation.matchFrontFace(state, observedFront9)
        val top = all.first()
        // Prefer staying in current orientation if tied
        return if (prefScore >= top.second) preferredOrientation to prefScore else top
    }

    private fun advancePending(
        kind: CandidateKind,
        move: CubeMove,
        orientation: CubeOrientation,
        nowMs: Long
    ): Boolean {
        if (pendingKind == kind && pendingMove == move) {
            return (nowMs - pendingSinceMs) >= settleWindowMs
        }
        pendingKind = kind
        pendingMove = move
        pendingOrientation = orientation
        pendingSinceMs = nowMs
        return settleWindowMs <= 0L
    }

    private fun clearPending() {
        pendingKind = CandidateKind.NONE
        pendingMove = null
        pendingOrientation = null
        pendingSinceMs = 0L
    }

    private fun buildWrongMoveExplanation(expected: CubeMove, actual: CubeMove): String {
        return if (expected.face == actual.face) {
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
    }
}
