package com.cubeguide.app.model

import kotlin.math.PI
import kotlin.math.abs

/**
 * Distinct categories of physical guidance actions so a single-layer turn is NEVER
 * confused with rotating the entire cube in the user's hands.
 */
enum class GuidanceActionKind {
    FACE_TURN,
    WHOLE_CUBE_ROTATION,
    UNDO_CORRECTION,
    COMPLETE
}

/**
 * Whole-cube rigid rotation axes following standard WCA notation:
 *  - X: pitch around Right-Left axis (quarterTurns=1 rotates Front -> Top, like R)
 *  - Y: yaw around Up-Down axis (quarterTurns=1 rotates Right -> Front, like U)
 *  - Z: roll around Front-Back axis (quarterTurns=1 rotates Top -> Right, like F)
 */
enum class WholeCubeAxis {
    X,
    Y,
    Z
}

/**
 * Explicit whole-cube rotation guidance (rotates all 27 cubies rigidly without twisting any layer).
 */
data class WholeCubeRotationStep(
    val axis: WholeCubeAxis,
    val quarterTurns: Int, // 1 = +90° (x/y/z), 2 = 180°, 3 = -90° (x'/y'/z')
    val targetFrontColor: CubeColor,
    val targetTopColor: CubeColor,
    val shortTitle: String,
    val holdInstruction: String
) {
    init {
        require(quarterTurns in 1..3)
    }

    /** Right-hand rule angle in degrees around the positive OpenGL axis (+X, +Y, or +Z). */
    val glRotationAngleDeg: Float
        get() = when (quarterTurns) {
            1 -> -90f
            2 -> -180f
            3 -> 90f
            else -> 0f
        }

    val glAxisVector: Triple<Float, Float, Float>
        get() = when (axis) {
            WholeCubeAxis.X -> Triple(1f, 0f, 0f)
            WholeCubeAxis.Y -> Triple(0f, 1f, 0f)
            WholeCubeAxis.Z -> Triple(0f, 0f, 1f)
        }
}

/**
 * Canonical 3D arrow kinematics shared verbatim by BOTH the live camera AR overlay
 * (`CurvedArrowOverlayRenderer`) and the interactive 3D instruction cube (`Cube3DRenderer`).
 */
data class ArrowKinematics(
    val targetFace: Face,
    val outwardNormal: Triple<Float, Float, Float>,
    val isCounterClockwiseLookingAtFace: Boolean,
    val isHalfTurn: Boolean,
    val layerSweepAngleDeg: Float, // Signed right-hand angle around outwardNormal (-90 CW, -180 half, +90 CCW)
    val arrowSweepDeg: Float,      // Visual arc length of the curved arrow
    val doubleArrowhead: Boolean
)

/**
 * Single Source of Truth for every solving step.
 *
 * The live camera AR overlay, the interactive 3D instruction cube, the plain-language HUD,
 * the Orientation Assistant, and voice coaching ALL read from this single immutable model so
 * they can NEVER disagree on which physical face turns, which direction it moves, or how the
 * cube should be held.
 */
data class UnifiedMoveInstruction(
    val kind: GuidanceActionKind,
    val stepNumber: Int,
    val totalSteps: Int,
    val canonicalMove: CubeMove?,
    val viewMove: CubeMove?,
    val activeOrientation: CubeOrientation,
    val targetCenterColor: CubeColor?,
    val expectedFrontColor: CubeColor,
    val expectedTopColor: CubeColor,
    val primaryInstruction: String,       // Level 1: Large plain-language action
    val touchAndDirectionDetail: String,  // Level 2: Which colored face to grip & viewing perspective
    val supplementaryNotation: String,    // Level 3: Small optional secondary notation (e.g. "R'")
    val isHalfTurn: Boolean,
    val isHiddenBackFace: Boolean,
    val arrowKinematics: ArrowKinematics?,
    val wholeCubeRotation: WholeCubeRotationStep?,
    val optimal3DYawDeg: Float,
    val optimal3DPitchDeg: Float
) {
    /**
     * Exact human-readable orientation anchor using the user's ACTUAL scanned center colors
     * (works for standard Western AND nonstandard color arrangements alike).
     */
    val holdingReferenceLine: String
        get() = "Hold the cube with the ${expectedFrontColor.displayName.uppercase()} center facing you and the ${expectedTopColor.displayName.uppercase()} center on top."

    companion object {
        /**
         * Builds the guaranteed-consistent guidance model for the active step.
         */
        fun buildForMove(
            canonicalState: CubeState,
            canonicalMove: CubeMove?,
            activeOrientation: CubeOrientation,
            stepIndex: Int,
            totalSteps: Int,
            overrideViewMove: CubeMove? = null,
            isCorrection: Boolean = false
        ): UnifiedMoveInstruction {
            val viewCube = activeOrientation.applyToState(canonicalState)
            val frontColor = viewCube.centerColor(Face.F)
            val topColor = viewCube.centerColor(Face.U)

            val resolvedViewMove = overrideViewMove ?: canonicalMove?.let {
                activeOrientation.remapCanonicalMoveToView(it)
            }

            if (resolvedViewMove == null) {
                return UnifiedMoveInstruction(
                    kind = GuidanceActionKind.COMPLETE,
                    stepNumber = totalSteps,
                    totalSteps = totalSteps,
                    canonicalMove = null,
                    viewMove = null,
                    activeOrientation = activeOrientation,
                    targetCenterColor = null,
                    expectedFrontColor = frontColor,
                    expectedTopColor = topColor,
                    primaryInstruction = "Cube solved",
                    touchAndDirectionDetail = "Every face is complete.",
                    supplementaryNotation = "",
                    isHalfTurn = false,
                    isHiddenBackFace = false,
                    arrowKinematics = null,
                    wholeCubeRotation = null,
                    optimal3DYawDeg = -34f,
                    optimal3DPitchDeg = 24f
                )
            }

            val targetColor = viewCube.centerColor(resolvedViewMove.face)
            val primary = if (isCorrection) {
                "Undo: ${resolvedViewMove.plainLanguageInstruction()}"
            } else {
                resolvedViewMove.plainLanguageInstruction()
            }
            val detail = buildBeginnerDetail(resolvedViewMove, targetColor, isCorrection)
            val (yaw, pitch) = optimalCameraAnglesForFace(resolvedViewMove.face)

            return UnifiedMoveInstruction(
                kind = if (isCorrection) GuidanceActionKind.UNDO_CORRECTION else GuidanceActionKind.FACE_TURN,
                stepNumber = (stepIndex + 1).coerceAtLeast(1),
                totalSteps = totalSteps.coerceAtLeast(1),
                canonicalMove = canonicalMove,
                viewMove = resolvedViewMove,
                activeOrientation = activeOrientation,
                targetCenterColor = targetColor,
                expectedFrontColor = frontColor,
                expectedTopColor = topColor,
                primaryInstruction = primary,
                touchAndDirectionDetail = detail,
                supplementaryNotation = resolvedViewMove.notation,
                isHalfTurn = resolvedViewMove.isHalfTurn,
                isHiddenBackFace = resolvedViewMove.face == Face.B,
                arrowKinematics = arrowKinematicsFor(resolvedViewMove),
                wholeCubeRotation = null,
                optimal3DYawDeg = yaw,
                optimal3DPitchDeg = pitch
            )
        }

        /**
         * Builds a dedicated Whole-Cube Orientation Assistant step (never rotates a single layer).
         * Dynamically uses the actual scanned center colors of `canonicalState`.
         */
        fun buildOrientationCorrection(
            canonicalState: CubeState,
            currentOrientation: CubeOrientation,
            targetOrientation: CubeOrientation,
            stepIndex: Int,
            totalSteps: Int
        ): UnifiedMoveInstruction {
            val targetView = targetOrientation.applyToState(canonicalState)
            val targetFrontColor = targetView.centerColor(Face.F)
            val targetTopColor = targetView.centerColor(Face.U)
            val rotStep = computeWholeCubeRotationHint(
                fromOrientation = currentOrientation,
                toOrientation = targetOrientation,
                targetFrontColor = targetFrontColor,
                targetTopColor = targetTopColor
            )
            return UnifiedMoveInstruction(
                kind = GuidanceActionKind.WHOLE_CUBE_ROTATION,
                stepNumber = (stepIndex + 1).coerceAtLeast(1),
                totalSteps = totalSteps.coerceAtLeast(1),
                canonicalMove = null,
                viewMove = null,
                activeOrientation = targetOrientation,
                targetCenterColor = targetFrontColor,
                expectedFrontColor = targetFrontColor,
                expectedTopColor = targetTopColor,
                primaryInstruction = "Let's position your cube",
                touchAndDirectionDetail = rotStep.holdInstruction,
                supplementaryNotation = "WHOLE CUBE",
                isHalfTurn = rotStep.quarterTurns == 2,
                isHiddenBackFace = false,
                arrowKinematics = null,
                wholeCubeRotation = rotStep,
                optimal3DYawDeg = -28f,
                optimal3DPitchDeg = 24f
            )
        }

        /**
         * Exact kinematics mapping a `CubeMove` to its OpenGL outward normal, signed layer rotation
         * angle, and directional arrow sweep (guaranteed consistent across AR overlay & 3D cube).
         */
        fun arrowKinematicsFor(move: CubeMove): ArrowKinematics {
            val normal = outwardNormalFor(move.face)
            val layerAngle = when (move.quarterTurns) {
                1 -> -90f  // Clockwise looking directly at face (negative right-hand around outward normal)
                2 -> -180f // Half-turn (180°)
                3 -> 90f   // Counterclockwise looking directly at face (positive right-hand around outward normal)
                else -> 0f
            }
            return ArrowKinematics(
                targetFace = move.face,
                outwardNormal = normal,
                isCounterClockwiseLookingAtFace = move.isCounterClockwise,
                isHalfTurn = move.isHalfTurn,
                layerSweepAngleDeg = layerAngle,
                arrowSweepDeg = if (move.isHalfTurn) 195f else 132f,
                doubleArrowhead = move.isHalfTurn
            )
        }

        fun outwardNormalFor(face: Face): Triple<Float, Float, Float> = when (face) {
            Face.U -> Triple(0f, 1f, 0f)
            Face.D -> Triple(0f, -1f, 0f)
            Face.R -> Triple(1f, 0f, 0f)
            Face.L -> Triple(-1f, 0f, 0f)
            Face.F -> Triple(0f, 0f, 1f)
            Face.B -> Triple(0f, 0f, -1f)
        }

        /**
         * Returns the clearest 3D camera orbit angle (yawDeg, pitchDeg) for demonstrating `face`
         * so beginners immediately see both the Front reference face and the turning layer.
         */
        fun optimalCameraAnglesForFace(face: Face): Pair<Float, Float> = when (face) {
            Face.R -> -38f to 22f   // Front + Right + Top clearly visible
            Face.L -> 38f to 22f    // Front + Left + Top clearly visible
            Face.U -> -28f to 36f   // Elevated view showcasing Top layer
            Face.D -> -30f to -28f  // Upward tilt showcasing Bottom layer
            Face.F -> -20f to 18f   // Near-straight view showcasing Front face
            Face.B -> -148f to 22f  // Rotated around to reveal Back layer clearly
        }

        private fun buildBeginnerDetail(
            move: CubeMove,
            centerColor: CubeColor,
            isCorrection: Boolean
        ): String {
            val sideName = move.face.plainName
            val colorName = centerColor.displayName
            val prefix = if (isCorrection) "To recover, hold the cube steady and turn" else "Hold the cube steady and turn"
            return when (move.quarterTurns) {
                1 -> "$prefix the $colorName $sideName layer 90° clockwise (looking at that face)."
                2 -> "$prefix the $colorName $sideName layer a full 180° half-turn."
                3 -> "$prefix the $colorName $sideName layer 90° counterclockwise (looking at that face)."
                else -> "$prefix the $colorName $sideName layer."
            }
        }

        /**
         * Computes a clear whole-cube rotation demonstration (X, Y, or Z axis) to help the user
         * bring their physical cube into `targetOrientation`.
         */
        internal fun computeWholeCubeRotationHint(
            fromOrientation: CubeOrientation,
            toOrientation: CubeOrientation,
            targetFrontColor: CubeColor,
            targetTopColor: CubeColor
        ): WholeCubeRotationStep {
            val holdLine = "Hold the cube with the ${targetFrontColor.displayName.uppercase()} center facing you and the ${targetTopColor.displayName.uppercase()} center on top."

            if (fromOrientation.id == toOrientation.id) {
                // Default gentle Y-axis whole-cube demonstration when orientation is unknown/recalibrating
                return WholeCubeRotationStep(
                    axis = WholeCubeAxis.Y,
                    quarterTurns = 1,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Rotate the entire cube into position",
                    holdInstruction = holdLine
                )
            }

            // Determine where the desired targetFront currently sits in `fromOrientation`'s view
            val targetFrontCanonical = toOrientation.viewToCanonicalFace.getValue(Face.F)
            val currentPosOfTargetFront = fromOrientation.canonicalToViewFace.getValue(targetFrontCanonical)

            return when (currentPosOfTargetFront) {
                Face.R -> WholeCubeRotationStep(
                    axis = WholeCubeAxis.Y,
                    quarterTurns = 1,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Rotate the entire cube left",
                    holdInstruction = holdLine
                )
                Face.L -> WholeCubeRotationStep(
                    axis = WholeCubeAxis.Y,
                    quarterTurns = 3,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Rotate the entire cube right",
                    holdInstruction = holdLine
                )
                Face.B -> WholeCubeRotationStep(
                    axis = WholeCubeAxis.Y,
                    quarterTurns = 2,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Turn the entire cube halfway around",
                    holdInstruction = holdLine
                )
                Face.D -> WholeCubeRotationStep(
                    axis = WholeCubeAxis.X,
                    quarterTurns = 1,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Tilt the entire cube upward",
                    holdInstruction = holdLine
                )
                Face.U -> WholeCubeRotationStep(
                    axis = WholeCubeAxis.X,
                    quarterTurns = 3,
                    targetFrontColor = targetFrontColor,
                    targetTopColor = targetTopColor,
                    shortTitle = "Tilt the entire cube downward",
                    holdInstruction = holdLine
                )
                Face.F -> {
                    // Front is already facing user; check if Top needs a Z roll!
                    val targetTopCanonical = toOrientation.viewToCanonicalFace.getValue(Face.U)
                    val currentPosOfTargetTop = fromOrientation.canonicalToViewFace.getValue(targetTopCanonical)
                    val (q, title) = when (currentPosOfTargetTop) {
                        Face.L -> 1 to "Roll the entire cube clockwise"
                        Face.R -> 3 to "Roll the entire cube counterclockwise"
                        Face.D -> 2 to "Turn the entire cube upside down"
                        else -> 1 to "Rotate the entire cube into position"
                    }
                    WholeCubeRotationStep(
                        axis = WholeCubeAxis.Z,
                        quarterTurns = q,
                        targetFrontColor = targetFrontColor,
                        targetTopColor = targetTopColor,
                        shortTitle = title,
                        holdInstruction = holdLine
                    )
                }
            }
        }
    }
}
