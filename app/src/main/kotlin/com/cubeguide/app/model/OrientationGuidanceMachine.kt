package com.cubeguide.app.model

import com.cubeguide.app.vision.tracking.TrackingStatus

/**
 * Explicit state machine for step-by-step whole-cube orientation guidance.
 *
 * Guarantees:
 *  - Demonstrates strictly ONE 90° whole-cube rotation at a time.
 *  - Never combines multiple rotations into one confusing sequence.
 *  - Never silently skips rotations; only advances after camera verification
 *    (settled match) or explicit single-step manual confirmation.
 *  - Keeps `targetOrientation` completely stable throughout the entire flow while
 *    updating `currentOrientation` after every confirmed rotation.
 */
enum class OrientationGuidanceState(val badgeLabel: String) {
    ORIENTATION_REQUIRED("Position Cube"),
    SHOWING_NEXT_ROTATION("Watch Rotation"),
    WAITING_FOR_USER("Your Turn"),
    VERIFYING_ROTATION("Checking Turn..."),
    ROTATION_CONFIRMED("Rotation Confirmed"),
    WRONG_ORIENTATION("Different Turn"),
    TRACKING_LOST("Camera Fallback"),
    TARGET_ORIENTATION_REACHED("Position Matched")
}

data class OrientationGuidanceSnapshot(
    val state: OrientationGuidanceState,
    val currentOrientation: CubeOrientation,
    val targetOrientation: CubeOrientation,
    val remainingSteps: List<WholeCubeRotationStep>,
    val completedStepCount: Int,
    val totalPlannedSteps: Int,
    val expectedAfterActiveStep: CubeOrientation,
    val currentFrontColor: CubeColor,
    val currentTopColor: CubeColor,
    val targetFrontColor: CubeColor,
    val targetTopColor: CubeColor,
    val statusMessage: String,
    val canManualConfirm: Boolean = true
) {
    val activeStep: WholeCubeRotationStep? get() = remainingSteps.firstOrNull()
    val currentStepNumber: Int get() = (completedStepCount + 1).coerceAtMost(totalPlannedSteps.coerceAtLeast(1))
    val isReached: Boolean get() = state == OrientationGuidanceState.TARGET_ORIENTATION_REACHED

    val holdingTargetReferenceLine: String
        get() = "Place the ${targetFrontColor.displayName.uppercase()} center facing you and the ${targetTopColor.displayName.uppercase()} center on top."
}

class OrientationGuidanceMachine(
    private val settleWindowMs: Long = 280L,
    private val dropoutGraceMs: Long = 280L
) {
    private var state: OrientationGuidanceState = OrientationGuidanceState.ORIENTATION_REQUIRED
    private var currentOrientation: CubeOrientation = CubeOrientation.IDENTITY
    private var targetOrientation: CubeOrientation = CubeOrientation.IDENTITY
    private var plannedTurns: List<WholeCubeQuarterTurn> = emptyList()
    private var completedSteps: Int = 0
    private var totalPlannedSteps: Int = 0
    private var lastCanonicalState: CubeState = CubeState.SOLVED
    private var statusMessage: String = ""

    private var pendingOrientId: Int = -1
    private var pendingSinceMs: Long = 0L
    private var lastValidPendingMs: Long = 0L

    fun start(
        canonicalState: CubeState,
        current: CubeOrientation,
        target: CubeOrientation
    ): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        currentOrientation = current
        targetOrientation = target
        clearPending()

        plannedTurns = CubeOrientation.shortestQuarterTurnPath(current, target)
        completedSteps = 0
        totalPlannedSteps = plannedTurns.size

        if (plannedTurns.isEmpty()) {
            state = OrientationGuidanceState.ORIENTATION_REQUIRED
            val targetView = target.applyToState(canonicalState)
            statusMessage = "Hold your cube so ${targetView.centerColor(Face.F).displayName} faces you and ${targetView.centerColor(Face.U).displayName} is on top."
        } else {
            state = OrientationGuidanceState.SHOWING_NEXT_ROTATION
            statusMessage = plannedTurns.first().plainInstruction
        }
        return buildSnapshot(canonicalState)
    }

    fun currentSnapshot(canonicalState: CubeState = lastCanonicalState): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        return buildSnapshot(canonicalState)
    }

    /**
     * Called once when the 3D demonstration finishes playing the single 90° rotation and stops.
     * Never advances the rotation — transitions cleanly into WAITING_FOR_USER.
     */
    fun onDemoAnimationCompleted(canonicalState: CubeState = lastCanonicalState): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        if (state == OrientationGuidanceState.SHOWING_NEXT_ROTATION || state == OrientationGuidanceState.ROTATION_CONFIRMED) {
            state = OrientationGuidanceState.WAITING_FOR_USER
            val step = buildRotationSteps(canonicalState).firstOrNull()
            statusMessage = if (step != null) {
                "Now do this turn: ${step.shortTitle}"
            } else {
                "Show your cube to the camera or tap Confirm."
            }
        }
        return buildSnapshot(canonicalState)
    }

    /**
     * Processes a camera observation during step-by-step orientation guidance.
     */
    fun onCameraObservation(
        canonicalState: CubeState,
        observedFront9: List<CubeColor>?,
        trackingStatus: TrackingStatus,
        nowMs: Long,
        secondaryObservedFaces: List<ObservedFaceReading> = emptyList()
    ): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        if (state == OrientationGuidanceState.TARGET_ORIENTATION_REACHED) {
            return buildSnapshot(canonicalState)
        }

        if (trackingStatus == TrackingStatus.LOST_FALLBACK || observedFront9 == null || observedFront9.size != 9) {
            if (pendingOrientId < 0 || (nowMs - lastValidPendingMs) > dropoutGraceMs) {
                clearPending()
            }
            state = OrientationGuidanceState.TRACKING_LOST
            statusMessage = "Camera lost sight of the cube — follow the 3D cubes and confirm below."
            return buildSnapshot(canonicalState)
        }

        val match = CubeOrientation.matchVisibleFaces(
            expectedState = canonicalState,
            observedFront9 = observedFront9,
            secondaryFaces = secondaryObservedFaces,
            preferredOrientation = currentOrientation
        )
        val isConfident = match.isConfident

        if (!isConfident) {
            clearPending()
            if (state == OrientationGuidanceState.TRACKING_LOST || state == OrientationGuidanceState.VERIFYING_ROTATION) {
                state = OrientationGuidanceState.WAITING_FOR_USER
                statusMessage = "Hold your cube steady in view after completing this 90° rotation."
            }
            return buildSnapshot(canonicalState)
        }

        val observedOrient = match.bestOrientation

        // Case A: Zero remaining steps (waiting to confirm user is holding the exact target orientation)
        if (plannedTurns.isEmpty()) {
            if (observedOrient.id == targetOrientation.id) {
                if (advancePending(observedOrient.id, nowMs)) {
                    currentOrientation = targetOrientation
                    state = OrientationGuidanceState.TARGET_ORIENTATION_REACHED
                    statusMessage = "Target orientation reached — ready to solve!"
                    clearPending()
                } else {
                    state = OrientationGuidanceState.VERIFYING_ROTATION
                    statusMessage = "Verifying cube orientation..."
                }
            } else {
                // Camera discovered actual starting orientation differs from target -> plan exact single 90° steps!
                if (advancePending(observedOrient.id, nowMs)) {
                    currentOrientation = observedOrient
                    plannedTurns = CubeOrientation.shortestQuarterTurnPath(observedOrient, targetOrientation)
                    completedSteps = 0
                    totalPlannedSteps = plannedTurns.size
                    state = OrientationGuidanceState.SHOWING_NEXT_ROTATION
                    statusMessage = plannedTurns.first().plainInstruction
                    clearPending()
                } else {
                    state = OrientationGuidanceState.VERIFYING_ROTATION
                    statusMessage = "Detecting your current cube orientation..."
                }
            }
            return buildSnapshot(canonicalState)
        }

        val nextTurn = plannedTurns.first()
        val expectedAfterNext = CubeOrientation.applyWholeCubeQuarterTurn(currentOrientation, nextTurn)

        // Case B: User hasn't moved yet (still at currentOrientation)
        if (observedOrient.id == currentOrientation.id) {
            clearPending()
            if (state != OrientationGuidanceState.SHOWING_NEXT_ROTATION) {
                state = OrientationGuidanceState.WAITING_FOR_USER
                statusMessage = "Now do this turn: ${nextTurn.plainInstruction}"
            }
            return buildSnapshot(canonicalState)
        }

        // Case C: Observed orientation matches the exact expected result of the active single 90° rotation!
        if (observedOrient.id == expectedAfterNext.id) {
            if (advancePending(observedOrient.id, nowMs)) {
                currentOrientation = expectedAfterNext
                completedSteps += 1
                plannedTurns = plannedTurns.drop(1)
                clearPending()

                if (currentOrientation.id == targetOrientation.id || plannedTurns.isEmpty()) {
                    currentOrientation = targetOrientation
                    plannedTurns = emptyList()
                    state = OrientationGuidanceState.TARGET_ORIENTATION_REACHED
                    statusMessage = "Target orientation reached — ready to solve!"
                } else {
                    state = OrientationGuidanceState.ROTATION_CONFIRMED
                    statusMessage = "Rotation confirmed! Next: ${plannedTurns.first().plainInstruction}"
                }
            } else {
                state = OrientationGuidanceState.VERIFYING_ROTATION
                statusMessage = "Hold steady — verifying your rotation..."
            }
            return buildSnapshot(canonicalState)
        }

        // Case D: Observed orientation is a DIFFERENT orientation (user rotated the wrong way)
        if (advancePending(observedOrient.id, nowMs)) {
            currentOrientation = observedOrient
            clearPending()
            if (observedOrient.id == targetOrientation.id) {
                plannedTurns = emptyList()
                state = OrientationGuidanceState.TARGET_ORIENTATION_REACHED
                statusMessage = "Target orientation reached — ready to solve!"
            } else {
                plannedTurns = CubeOrientation.shortestQuarterTurnPath(observedOrient, targetOrientation)
                totalPlannedSteps = completedSteps + plannedTurns.size
                state = OrientationGuidanceState.WRONG_ORIENTATION
                statusMessage = "That turned a different way. Next single turn: ${plannedTurns.first().plainInstruction}"
            }
        } else {
            state = OrientationGuidanceState.VERIFYING_ROTATION
            statusMessage = "Checking cube orientation..."
        }
        return buildSnapshot(canonicalState)
    }

    /**
     * Advances strictly ONE 90° whole-cube rotation when visual verification is unavailable
     * or the user prefers manual confirmation. Never silently skips multiple rotations!
     */
    fun confirmCurrentStepManually(canonicalState: CubeState = lastCanonicalState): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        clearPending()

        if (plannedTurns.isEmpty()) {
            currentOrientation = targetOrientation
            state = OrientationGuidanceState.TARGET_ORIENTATION_REACHED
            statusMessage = "Target orientation confirmed — ready to solve!"
            return buildSnapshot(canonicalState)
        }

        val nextTurn = plannedTurns.first()
        currentOrientation = CubeOrientation.applyWholeCubeQuarterTurn(currentOrientation, nextTurn)
        completedSteps += 1
        plannedTurns = plannedTurns.drop(1)

        if (currentOrientation.id == targetOrientation.id || plannedTurns.isEmpty()) {
            currentOrientation = targetOrientation
            plannedTurns = emptyList()
            state = OrientationGuidanceState.TARGET_ORIENTATION_REACHED
            statusMessage = "Target orientation reached — ready to solve!"
        } else {
            state = OrientationGuidanceState.ROTATION_CONFIRMED
            statusMessage = "Step confirmed! Next: ${plannedTurns.first().plainInstruction}"
        }
        return buildSnapshot(canonicalState)
    }

    /**
     * Transitions from ROTATION_CONFIRMED into SHOWING_NEXT_ROTATION for the upcoming single 90° step.
     */
    fun beginShowingNextStep(canonicalState: CubeState = lastCanonicalState): OrientationGuidanceSnapshot {
        lastCanonicalState = canonicalState
        if (plannedTurns.isNotEmpty() && state != OrientationGuidanceState.TARGET_ORIENTATION_REACHED) {
            state = OrientationGuidanceState.SHOWING_NEXT_ROTATION
            statusMessage = plannedTurns.first().plainInstruction
        }
        return buildSnapshot(canonicalState)
    }

    private fun advancePending(orientId: Int, nowMs: Long): Boolean {
        if (pendingOrientId == orientId) {
            lastValidPendingMs = nowMs
            return (nowMs - pendingSinceMs) >= settleWindowMs
        }
        pendingOrientId = orientId
        pendingSinceMs = nowMs
        lastValidPendingMs = nowMs
        return settleWindowMs <= 0L
    }

    private fun clearPending() {
        pendingOrientId = -1
        pendingSinceMs = 0L
        lastValidPendingMs = 0L
    }

    private fun buildRotationSteps(canonicalState: CubeState): List<WholeCubeRotationStep> {
        val targetView = targetOrientation.applyToState(canonicalState)
        val targetFront = targetView.centerColor(Face.F)
        val targetTop = targetView.centerColor(Face.U)
        val holdLine = "Place the ${targetFront.displayName.uppercase()} center facing you and the ${targetTop.displayName.uppercase()} center on top."
        return plannedTurns.map { turn ->
            WholeCubeRotationStep(
                axis = turn.axis,
                quarterTurns = turn.quarterTurns,
                targetFrontColor = targetFront,
                targetTopColor = targetTop,
                shortTitle = turn.plainInstruction,
                holdInstruction = holdLine
            )
        }
    }

    private fun buildSnapshot(canonicalState: CubeState): OrientationGuidanceSnapshot {
        val curView = currentOrientation.applyToState(canonicalState)
        val tgtView = targetOrientation.applyToState(canonicalState)
        val steps = buildRotationSteps(canonicalState)
        val expectedAfter = plannedTurns.firstOrNull()?.let {
            CubeOrientation.applyWholeCubeQuarterTurn(currentOrientation, it)
        } ?: targetOrientation

        return OrientationGuidanceSnapshot(
            state = state,
            currentOrientation = currentOrientation,
            targetOrientation = targetOrientation,
            remainingSteps = steps,
            completedStepCount = completedSteps,
            totalPlannedSteps = totalPlannedSteps,
            expectedAfterActiveStep = expectedAfter,
            currentFrontColor = curView.centerColor(Face.F),
            currentTopColor = curView.centerColor(Face.U),
            targetFrontColor = tgtView.centerColor(Face.F),
            targetTopColor = tgtView.centerColor(Face.U),
            statusMessage = statusMessage,
            canManualConfirm = state != OrientationGuidanceState.TARGET_ORIENTATION_REACHED
        )
    }
}
