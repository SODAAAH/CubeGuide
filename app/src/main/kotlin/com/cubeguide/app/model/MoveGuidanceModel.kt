package com.cubeguide.app.model

import kotlin.math.PI
import kotlin.math.abs

/**
 * Adjustable instructional animation playback speed (applies ONLY to 3D move demonstrations,
 * never throttles camera preview frame rate).
 */
enum class AnimationSpeed(
    val speedMultiplier: Float,
    val label: String,
    val shortBadge: String
) {
    NORMAL(1.0f, "Normal", "1.0×"),
    SLOW(0.55f, "Slow", "0.55×"),
    VERY_SLOW(0.33f, "Very Slow", "0.33×");

    fun next(): AnimationSpeed = when (this) {
        NORMAL -> SLOW
        SLOW -> VERY_SLOW
        VERY_SLOW -> NORMAL
    }
}

/**
 * Explicit textual direction indicator paired alongside every 3D/AR arrow so beginners never
 * have to guess direction from arrow shape alone.
 */
enum class DirectionBadge(
    val label: String,
    val glyph: String
) {
    CLOCKWISE("CLOCKWISE", "↻"),
    COUNTERCLOCKWISE("COUNTERCLOCKWISE", "↺"),
    HALF_TURN("HALF-TURN", "180°"),
    WHOLE_CUBE("ROTATE ENTIRE CUBE", "⟳")
}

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
     * Explicit action category badge clearly distinguishing turning ONE layer from rotating the ENTIRE cube.
     */
    val actionCategoryLabel: String
        get() = when (kind) {
            GuidanceActionKind.WHOLE_CUBE_ROTATION -> "ROTATE ENTIRE CUBE"
            GuidanceActionKind.UNDO_CORRECTION -> "UNDO ONE FACE"
            GuidanceActionKind.FACE_TURN -> "TURN ONE FACE"
            GuidanceActionKind.COMPLETE -> "SOLVED"
        }

    /**
     * Unambiguous textual direction badge paired with the visual arrow.
     */
    val directionBadge: DirectionBadge
        get() = when {
            kind == GuidanceActionKind.WHOLE_CUBE_ROTATION -> DirectionBadge.WHOLE_CUBE
            isHalfTurn -> DirectionBadge.HALF_TURN
            arrowKinematics?.isCounterClockwiseLookingAtFace == true -> DirectionBadge.COUNTERCLOCKWISE
            else -> DirectionBadge.CLOCKWISE
        }

    /**
     * Exact human-readable orientation anchor using the user's ACTUAL scanned center colors
     * (works for standard Western AND nonstandard color arrangements alike).
     */
    val holdingReferenceLine: String
        get() = "Hold the cube with the ${expectedFrontColor.displayName.uppercase()} center facing you and the ${expectedTopColor.displayName.uppercase()} center on top."

    companion object {
        /** Exact front-facing camera angles for target reference cubes (Front face square-on, Top clearly visible). */
        const val FRONT_FACING_YAW_DEG = 0f
        const val FRONT_FACING_PITCH_DEG = 18f

        /**
         * Only draw a single-layer AR arrow on the live camera when the cube is locked, the target
         * face is visible (never hidden Back face), and the user's physical grip matches the guide.
         */
        fun shouldShowCameraFaceArrow(
            isTrackingLocked: Boolean,
            isHiddenBackFace: Boolean,
            activeOrientation: CubeOrientation,
            observedOrientation: CubeOrientation?
        ): Boolean {
            if (!isTrackingLocked || isHiddenBackFace) return false
            if (observedOrientation != null && observedOrientation.id != activeOrientation.id) return false
            return true
        }

        /**
         * Returns a concise, single-line camera text cue ONLY when the cube needs to be turned
         * around (hidden Back face or held rotated/upside-down relative to the guide).
         */
        fun turnAroundCameraText(
            instruction: UnifiedMoveInstruction,
            isTrackingLocked: Boolean,
            observedOrientation: CubeOrientation?
        ): String? {
            if (instruction.isHiddenBackFace) {
                val color = instruction.targetCenterColor?.displayName ?: "Back"
                return "Turn cube around — $color back face (or tap Next)"
            }
            if (!isTrackingLocked || observedOrientation == null || observedOrientation.id == instruction.activeOrientation.id) {
                return null
            }
            val steps = CubeOrientation.shortestQuarterTurnPath(observedOrientation, instruction.activeOrientation)
            return when {
                steps.size == 1 -> steps.first().plainInstruction
                steps.size == 2 && steps[0] == steps[1] &&
                    (steps[0] == WholeCubeQuarterTurn.Z_CW || steps[0] == WholeCubeQuarterTurn.Z_CCW) ->
                    "Cube upside down — put ${instruction.expectedTopColor.displayName} on top"
                steps.size == 2 && steps[0] == steps[1] &&
                    (steps[0] == WholeCubeQuarterTurn.Y_LEFT || steps[0] == WholeCubeQuarterTurn.Y_RIGHT) ->
                    "Turn cube around — face ${instruction.expectedFrontColor.displayName} toward you"
                else ->
                    "Turn cube to ${instruction.expectedFrontColor.displayName} front • ${instruction.expectedTopColor.displayName} top"
            }
        }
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
                optimal3DYawDeg = FRONT_FACING_YAW_DEG,
                optimal3DPitchDeg = FRONT_FACING_PITCH_DEG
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
            Face.R -> -28f to 18f   // Front-referenced view clearly showing Right + Front + Top
            Face.L -> 28f to 18f    // Front-referenced view clearly showing Left + Front + Top
            Face.U -> -14f to 30f   // Front-referenced elevated view showcasing Top layer
            Face.D -> -16f to -24f  // Front-referenced upward tilt showcasing Bottom layer
            Face.F -> 0f to 16f     // Direct front-facing view showcasing Front face
            Face.B -> -152f to 18f  // Clean rear orbit revealing Back layer clearly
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
         * Computes ONLY the FIRST single 90° whole-cube rotation (X, Y, or Z axis) along the exact
         * shortest path from `fromOrientation` to `toOrientation`. Never combines multiple rotations
         * into a single 180° step.
         */
        internal fun computeWholeCubeRotationHint(
            fromOrientation: CubeOrientation,
            toOrientation: CubeOrientation,
            targetFrontColor: CubeColor,
            targetTopColor: CubeColor
        ): WholeCubeRotationStep {
            val holdLine = "Place the ${targetFrontColor.displayName.uppercase()} center facing you and the ${targetTopColor.displayName.uppercase()} center on top."
            val firstTurn = CubeOrientation.shortestQuarterTurnPath(fromOrientation, toOrientation).firstOrNull()
                ?: WholeCubeQuarterTurn.Y_LEFT

            return WholeCubeRotationStep(
                axis = firstTurn.axis,
                quarterTurns = firstTurn.quarterTurns,
                targetFrontColor = targetFrontColor,
                targetTopColor = targetTopColor,
                shortTitle = firstTurn.plainInstruction,
                holdInstruction = holdLine
            )
        }
    }
}
