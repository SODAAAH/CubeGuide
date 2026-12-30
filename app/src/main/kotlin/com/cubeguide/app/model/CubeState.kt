package com.cubeguide.app.model

import kotlin.random.Random

/**
 * Immutable 54-sticker 3x3x3 cube state using Kociemba/min2phase facelet indexing:
 * U: 0..8, R: 9..17, F: 18..26, D: 27..35, L: 36..44, B: 45..53.
 *
 * Facelet layout per face (looking directly at that face):
 *   0 1 2
 *   3 4 5
 *   6 7 8
 */
data class CubeState(val stickers: List<CubeColor>) {
    init {
        require(stickers.size == 54) { "CubeState requires exactly 54 stickers, got ${stickers.size}" }
    }

    operator fun get(index: Int): CubeColor = stickers[index]

    fun faceStickers(face: Face): List<CubeColor> = stickers.subList(face.offset, face.offset + 9)

    fun centerColor(face: Face): CubeColor = stickers[face.centerIndex]

    fun withSticker(index: Int, color: CubeColor): CubeState {
        val next = stickers.toMutableList()
        next[index] = color
        return CubeState(next)
    }

    fun withFace(face: Face, faceColors: List<CubeColor>): CubeState {
        require(faceColors.size == 9)
        val next = stickers.toMutableList()
        for (i in 0 until 9) {
            next[face.offset + i] = faceColors[i]
        }
        return CubeState(next)
    }

    fun isSolved(): Boolean {
        for (face in Face.ALL) {
            val c = centerColor(face)
            for (i in 0 until 9) {
                if (stickers[face.offset + i] != c) return false
            }
        }
        // Also ensure all 6 centers are distinct
        return Face.ALL.map { centerColor(it) }.toSet().size == 6
    }

    /**
     * Maps current stickers to Kociemba/min2phase canonical facelet string (U,R,F,D,L,B)
     * anchored dynamically to whatever 6 distinct center colors the physical cube currently holds.
     */
    fun toCanonicalFaceletString(): String? {
        val centerToFaceChar = mutableMapOf<CubeColor, Char>()
        for (face in Face.ALL) {
            val center = centerColor(face)
            if (centerToFaceChar.containsKey(center)) return null
            centerToFaceChar[center] = face.code
        }
        val sb = StringBuilder(54)
        for (s in stickers) {
            val ch = centerToFaceChar[s] ?: return null
            sb.append(ch)
        }
        return sb.toString()
    }

    fun applyMove(move: CubeMove): CubeState {
        var current = this.stickers.toTypedArray()
        repeat(move.quarterTurns) {
            current = applyQuarterTurnCW(current, move.face)
        }
        return CubeState(current.toList())
    }

    fun applyMoves(moves: List<CubeMove>): CubeState {
        var state = this
        for (m in moves) {
            state = state.applyMove(m)
        }
        return state
    }

    fun applyMoves(notation: String): CubeState = applyMoves(CubeMove.parseSequence(notation))

    companion object {
        val SOLVED: CubeState = CubeState(
            Face.ALL.flatMap { face -> List(9) { CubeColor.fromFace(face) } }
        )

        fun fromCanonicalFaceletString(facelet: String): CubeState? {
            if (facelet.length != 54) return null
            val list = ArrayList<CubeColor>(54)
            for (ch in facelet) {
                val color = CubeColor.fromChar(ch) ?: return null
                list.add(color)
            }
            return CubeState(list)
        }

        fun randomScramble(moveCount: Int = 20, seed: Long = System.nanoTime()): Pair<CubeState, List<CubeMove>> {
            val rng = Random(seed)
            val moves = ArrayList<CubeMove>(moveCount)
            var lastFace: Face? = null
            var secondLastFace: Face? = null
            while (moves.size < moveCount) {
                val f = Face.ALL[rng.nextInt(6)]
                if (f == lastFace) continue
                if (secondLastFace != null && f == secondLastFace && lastFace == f.opposite()) continue
                val q = rng.nextInt(1, 4)
                moves.add(CubeMove(f, q))
                secondLastFace = lastFace
                lastFace = f
            }
            return SOLVED.applyMoves(moves) to moves
        }

        private fun rotateFaceCW(s: Array<CubeColor>, dst: Array<CubeColor>, base: Int) {
            dst[base + 0] = s[base + 6]
            dst[base + 1] = s[base + 3]
            dst[base + 2] = s[base + 0]
            dst[base + 3] = s[base + 7]
            dst[base + 4] = s[base + 4]
            dst[base + 5] = s[base + 1]
            dst[base + 6] = s[base + 8]
            dst[base + 7] = s[base + 5]
            dst[base + 8] = s[base + 2]
        }

        private fun cycle4(
            s: Array<CubeColor>,
            dst: Array<CubeColor>,
            a0: Int, a1: Int, a2: Int,
            b0: Int, b1: Int, b2: Int,
            c0: Int, c1: Int, c2: Int,
            d0: Int, d1: Int, d2: Int
        ) {
            // a -> b -> c -> d -> a (so dst[b] = s[a], etc.)
            dst[b0] = s[a0]; dst[b1] = s[a1]; dst[b2] = s[a2]
            dst[c0] = s[b0]; dst[c1] = s[b1]; dst[c2] = s[b2]
            dst[d0] = s[c0]; dst[d1] = s[c1]; dst[d2] = s[c2]
            dst[a0] = s[d0]; dst[a1] = s[d1]; dst[a2] = s[d2]
        }

        /**
         * Exact Singmaster / Kociemba clockwise 90° face turn permutations, matching min2phase.
         */
        private fun applyQuarterTurnCW(s: Array<CubeColor>, face: Face): Array<CubeColor> {
            val d = s.copyOf()
            rotateFaceCW(s, d, face.offset)
            when (face) {
                Face.U -> {
                    // Looking down at U: F top -> L top -> B top -> R top -> F top
                    cycle4(
                        s, d,
                        18, 19, 20, // F0,F1,F2
                        36, 37, 38, // L0,L1,L2
                        45, 46, 47, // B0,B1,B2
                        9, 10, 11   // R0,R1,R2
                    )
                }
                Face.D -> {
                    // Looking up at D: F bottom -> R bottom -> B bottom -> L bottom -> F bottom
                    cycle4(
                        s, d,
                        24, 25, 26, // F6,F7,F8
                        15, 16, 17, // R6,R7,R8
                        51, 52, 53, // B6,B7,B8
                        42, 43, 44  // L6,L7,L8
                    )
                }
                Face.F -> {
                    // Looking at F: U bottom (6,7,8) -> R left (0,3,6) -> D top (2,1,0) -> L right (8,5,2)
                    cycle4(
                        s, d,
                        6, 7, 8,     // U6,U7,U8
                        9, 12, 15,   // R0,R3,R6
                        29, 28, 27,  // D2,D1,D0
                        44, 41, 38   // L8,L5,L2
                    )
                }
                Face.B -> {
                    // Looking at B: U top (2,1,0) -> L left (0,3,6) -> D bottom (6,7,8) -> R right (8,5,2)
                    cycle4(
                        s, d,
                        2, 1, 0,     // U2,U1,U0
                        36, 39, 42,  // L0,L3,L6
                        33, 34, 35,  // D6,D7,D8
                        17, 14, 11   // R8,R5,R2
                    )
                }
                Face.R -> {
                    // Looking at R: F right (2,5,8) -> U right (2,5,8) -> B left (6,3,0) -> D right (2,5,8)
                    cycle4(
                        s, d,
                        20, 23, 26,  // F2,F5,F8
                        2, 5, 8,     // U2,U5,U8
                        51, 48, 45,  // B6,B3,B0
                        29, 32, 35   // D2,D5,D8
                    )
                }
                Face.L -> {
                    // Looking at L: U left (0,3,6) -> F left (0,3,6) -> D left (0,3,6) -> B right (8,5,2)
                    cycle4(
                        s, d,
                        0, 3, 6,     // U0,U3,U6
                        18, 21, 24,  // F0,F3,F6
                        27, 30, 33,  // D0,D3,D6
                        53, 50, 47   // B8,B5,B2
                    )
                }
            }
            return d
        }
    }
}
