package com.cubeguide.app.model

import kotlinx.serialization.Serializable

/**
 * Standard outer-face move in Half-Turn Metric (HTM).
 * quarterTurns: 1 = 90° clockwise, 2 = 180° half-turn, 3 = 90° counterclockwise.
 */
@Serializable
data class CubeMove(
    val face: Face,
    val quarterTurns: Int
) {
    init {
        require(quarterTurns in 1..3) { "quarterTurns must be 1 (CW), 2 (180), or 3 (CCW)" }
    }

    val isHalfTurn: Boolean get() = quarterTurns == 2
    val isClockwise: Boolean get() = quarterTurns == 1
    val isCounterClockwise: Boolean get() = quarterTurns == 3

    val notation: String
        get() = when (quarterTurns) {
            1 -> face.code.toString()
            2 -> "${face.code}2"
            3 -> "${face.code}'"
            else -> face.code.toString()
        }

    fun inverse(): CubeMove = CubeMove(face, (4 - quarterTurns) % 4)

    fun plainLanguageInstruction(): String {
        val facePhrase = "the ${face.plainName} face"
        return when (quarterTurns) {
            1 -> "Turn $facePhrase clockwise"
            2 -> "Turn $facePhrase halfway around (180°)"
            3 -> "Turn $facePhrase counterclockwise"
            else -> "Turn $facePhrase"
        }
    }

    fun shortDirectionCue(): String = when (quarterTurns) {
        1 -> "90° clockwise"
        2 -> "180° half-turn"
        3 -> "90° counterclockwise"
        else -> ""
    }

    /**
     * Converts this canonical move into a color-anchored move using the cube's fixed center stickers,
     * so whole-cube rotations in the user's hands never invert or lose the intended turn.
     */
    fun anchorToColor(state: CubeState): ColorAnchoredMove {
        return ColorAnchoredMove(
            centerColor = state.centerColor(face),
            quarterTurns = quarterTurns
        )
    }

    companion object {
        val ALL_18: List<CubeMove> = Face.ALL.flatMap { f ->
            listOf(CubeMove(f, 1), CubeMove(f, 2), CubeMove(f, 3))
        }

        fun parse(token: String): CubeMove? {
            val t = token.trim()
            if (t.isEmpty()) return null
            val face = Face.fromCode(t[0]) ?: return null
            val suffix = t.substring(1)
            val q = when (suffix) {
                "", "1", "+" -> 1
                "2", "2'" -> 2
                "'", "3", "-" -> 3
                else -> return null
            }
            return CubeMove(face, q)
        }

        fun parseSequence(raw: String): List<CubeMove> {
            if (raw.isBlank()) return emptyList()
            return raw.trim()
                .split(Regex("\\s+"))
                .filter { it.isNotEmpty() && it != "." }
                .map { parse(it) ?: throw IllegalArgumentException("Invalid move token: '$it'") }
        }

        fun formatSequence(moves: List<CubeMove>): String = moves.joinToString(" ") { it.notation }

        fun invertSequence(moves: List<CubeMove>): List<CubeMove> = moves.asReversed().map { it.inverse() }
    }
}

/**
 * A move anchored in physical center-color space (e.g., "Red center face, 90° counterclockwise").
 */
@Serializable
data class ColorAnchoredMove(
    val centerColor: CubeColor,
    val quarterTurns: Int
)
