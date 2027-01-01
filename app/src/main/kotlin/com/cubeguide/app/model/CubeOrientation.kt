package com.cubeguide.app.model

/**
 * Relative direction of an adjacent visible cube face in upright camera space
 * relative to the primary front-facing quad.
 */
enum class AdjacentFaceDirection(val viewFace: Face) {
    UP(Face.U),
    DOWN(Face.D),
    LEFT(Face.L),
    RIGHT(Face.R)
}

/**
 * Color reading from a secondary visible cube face observed alongside the primary face.
 */
data class ObservedFaceReading(
    val colors9: List<CubeColor>,
    val directionFromPrimary: AdjacentFaceDirection
)

/**
 * Structured result of matching one or more visible physical faces against all 24 rigid
 * whole-cube orientations of an expected logical cube state.
 */
data class OrientationMatchResult(
    val bestOrientation: CubeOrientation,
    val primaryScore: Int,
    val secondaryScore: Int,
    val totalScore: Int,
    val maxPossibleScore: Int,
    val isUniqueBest: Boolean,
    val tiedOrientations: List<CubeOrientation>,
    val allTiesShareFrontFace: Boolean
) {
    /**
     * Confident orientation match:
     *  - Primary face matches at least 8/9 (or 7/9 when reinforced by a matching secondary face), AND
     *  - Either uniquely determines the exact 3D orientation, OR all tied orientations expose the
     *    exact same physical front face (e.g. a solid or rotationally symmetric face).
     */
    val isConfident: Boolean
        get() = (primaryScore >= 8 || (primaryScore >= 7 && secondaryScore >= 7)) &&
            (isUniqueBest || allTiesShareFrontFace)
}

/**
 * The six elementary 90° whole-cube rigid rotations expressed from the user's physical viewpoint.
 * Every single step rotates the entire cube by strictly 90° (never a combined 180° flip).
 */
enum class WholeCubeQuarterTurn(
    val axis: WholeCubeAxis,
    val quarterTurns: Int, // strictly 1 (+90° WCA) or 3 (-90° WCA)
    val plainInstruction: String,
    val shortDirectionLabel: String
) {
    Y_LEFT(WholeCubeAxis.Y, 1, "Rotate the entire cube 90° to your left.", "90° LEFT"),
    Y_RIGHT(WholeCubeAxis.Y, 3, "Rotate the entire cube 90° to your right.", "90° RIGHT"),
    X_UP(WholeCubeAxis.X, 1, "Tilt the entire cube 90° upward.", "90° UPWARD"),
    X_DOWN(WholeCubeAxis.X, 3, "Tilt the entire cube 90° downward.", "90° DOWNWARD"),
    Z_CW(WholeCubeAxis.Z, 1, "Roll the entire cube 90° clockwise.", "90° CLOCKWISE"),
    Z_CCW(WholeCubeAxis.Z, 3, "Roll the entire cube 90° counterclockwise.", "90° COUNTERCLOCKWISE");

    fun inverse(): WholeCubeQuarterTurn = when (this) {
        Y_LEFT -> Y_RIGHT
        Y_RIGHT -> Y_LEFT
        X_UP -> X_DOWN
        X_DOWN -> X_UP
        Z_CW -> Z_CCW
        Z_CCW -> Z_CW
    }
}

/**
 * Exact 24 rigid whole-cube 3D rotations (chiral octahedral group O, order 24).
 *
 * Each CubeOrientation maps canonical cube coordinates into the user's current held view:
 * - `applyToState(state)` returns the 54-sticker state as seen when held in this orientation.
 * - `remapCanonicalFaceToView(canonicalFace)` returns which physical side (U/R/F/D/L/B)
 *   the canonical face currently occupies in the user's hands.
 * - `remapMoveToView(move)` remaps a canonical solver move so AR arrows and subtitles always
 *   match the user's live grip even when they rotate the entire cube!
 */
data class CubeOrientation(
    val id: Int,
    val frontFace: Face,
    val upFace: Face,
    val stickerPermutation: IntArray, // newIdx -> oldIdx in canonical CubeState
    val canonicalToViewFace: Map<Face, Face>,
    val viewToCanonicalFace: Map<Face, Face>
) {
    fun applyToState(state: CubeState): CubeState {
        val out = ArrayList<CubeColor>(54)
        for (i in 0 until 54) {
            out.add(state.stickers[stickerPermutation[i]])
        }
        return CubeState(out)
    }

    /**
     * Given a move defined in canonical cube coordinates, returns the equivalent physical
     * move in the user's current held viewpoint.
     */
    fun remapCanonicalMoveToView(move: CubeMove): CubeMove {
        val viewFace = canonicalToViewFace[move.face] ?: move.face
        return CubeMove(viewFace, move.quarterTurns)
    }

    /**
     * Given a physical move performed in the user's current held viewpoint, returns the
     * corresponding canonical move on the internal digital twin.
     */
    fun remapViewMoveToCanonical(viewMove: CubeMove): CubeMove {
        val canonicalFace = viewToCanonicalFace[viewMove.face] ?: viewMove.face
        return CubeMove(canonicalFace, viewMove.quarterTurns)
    }

    /**
     * Given a color-anchored move and the canonical cube state, returns the physical move
     * in this held orientation (guaranteed invariant under whole-cube rotations).
     */
    fun resolveColorMove(colorMove: ColorAnchoredMove, canonicalState: CubeState): CubeMove {
        val canonicalFace = Face.ALL.firstOrNull { canonicalState.centerColor(it) == colorMove.centerColor }
            ?: Face.F
        return remapCanonicalMoveToView(CubeMove(canonicalFace, colorMove.quarterTurns))
    }

    companion object {
        /**
         * Generates all 24 exact rigid rotations by BFS closure over the 3 elementary
         * 90° whole-cube rotations: x (like R), y (like U), z (like F).
         */
        val ALL_24: List<CubeOrientation> by lazy { buildAll24() }

        val IDENTITY: CubeOrientation get() = ALL_24[0]

        fun findByFrontAndUp(front: Face, up: Face): CubeOrientation? =
            ALL_24.firstOrNull { it.frontFace == front && it.upFace == up }

        private val permToOrientation: Map<List<Int>, CubeOrientation> by lazy {
            ALL_24.associateBy { it.stickerPermutation.toList() }
        }

        private val quarterTurnGenerators: Map<WholeCubeQuarterTurn, IntArray> by lazy {
            val x = genX()
            val y = genY()
            val z = genZ()
            mapOf(
                WholeCubeQuarterTurn.Y_LEFT to y,
                WholeCubeQuarterTurn.Y_RIGHT to compose(y, compose(y, y)),
                WholeCubeQuarterTurn.X_UP to x,
                WholeCubeQuarterTurn.X_DOWN to compose(x, compose(x, x)),
                WholeCubeQuarterTurn.Z_CW to z,
                WholeCubeQuarterTurn.Z_CCW to compose(z, compose(z, z))
            )
        }

        /**
         * Applies exactly ONE 90° whole-cube rigid rotation from the user's viewing perspective
         * onto `orientation`, returning the exact resulting `CubeOrientation`.
         */
        fun applyWholeCubeQuarterTurn(
            orientation: CubeOrientation,
            turn: WholeCubeQuarterTurn
        ): CubeOrientation {
            val gen = quarterTurnGenerators.getValue(turn)
            val nextPerm = compose(gen, orientation.stickerPermutation)
            return permToOrientation.getValue(nextPerm.toList())
        }

        /**
         * Computes the shortest exact sequence of elementary 90° whole-cube rotations (0 to 3 steps)
         * transforming `from` into `to` via BFS over the 24-orientation Cayley graph.
         * Prefers intuitive yaw (left/right) and pitch (up/down) turns before roll (Z).
         */
        fun shortestQuarterTurnPath(
            from: CubeOrientation,
            to: CubeOrientation
        ): List<WholeCubeQuarterTurn> {
            if (from.id == to.id) return emptyList()
            val visited = BooleanArray(24)
            val parentId = IntArray(24) { -1 }
            val parentTurn = arrayOfNulls<WholeCubeQuarterTurn>(24)
            val queue = ArrayDeque<CubeOrientation>()
            visited[from.id] = true
            queue.add(from)

            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                for (turn in WholeCubeQuarterTurn.entries) {
                    val next = applyWholeCubeQuarterTurn(cur, turn)
                    if (!visited[next.id]) {
                        visited[next.id] = true
                        parentId[next.id] = cur.id
                        parentTurn[next.id] = turn
                        if (next.id == to.id) {
                            val path = ArrayList<WholeCubeQuarterTurn>(3)
                            var walk = to.id
                            while (walk != from.id && walk >= 0) {
                                path.add(parentTurn[walk]!!)
                                walk = parentId[walk]
                            }
                            path.reverse()
                            return path
                        }
                        queue.add(next)
                    }
                }
            }
            return emptyList()
        }

        /**
         * Scores an observed 9-sticker front face against all 24 rigid rotations of `expectedState`.
         * Returns the top matches sorted by matching sticker count descending.
         */
        fun matchFrontFace(
            expectedState: CubeState,
            observedFront9: List<CubeColor>
        ): List<Pair<CubeOrientation, Int>> {
            require(observedFront9.size == 9)
            return ALL_24.map { orient ->
                val rotated = orient.applyToState(expectedState)
                val front = rotated.faceStickers(Face.F)
                var matches = 0
                for (i in 0 until 9) {
                    if (front[i] == observedFront9[i]) matches++
                }
                orient to matches
            }.sortedByDescending { it.second }
        }

        /**
         * Scores the primary observed front face PLUS any secondary adjacent visible faces against
         * all 24 rigid rotations of `expectedState`.
         *
         * Handles:
         * - Full 24-orientation matching for arbitrary (including nonstandard) color schemes.
         * - Multi-face disambiguation of solid or rotationally symmetric faces (e.g. solved Back face).
         * - Deterministic tie-breaking via `preferredOrientation` when all tied orientations share the
         *   same physical front face (preferring unchanged grip -> preserved top face -> minimum turns).
         */
        fun matchVisibleFaces(
            expectedState: CubeState,
            observedFront9: List<CubeColor>,
            secondaryFaces: List<ObservedFaceReading> = emptyList(),
            preferredOrientation: CubeOrientation? = null
        ): OrientationMatchResult {
            require(observedFront9.size == 9)
            val validSecondaries = secondaryFaces.filter { it.colors9.size == 9 }

            data class ScoredOri(
                val ori: CubeOrientation,
                val primary: Int,
                val secondary: Int,
                val centerBonus: Int
            ) {
                val total: Int get() = primary + secondary
                val rankScore: Int get() = primary * 100 + secondary * 100 + centerBonus * 35
            }

            val scored = ALL_24.map { orient ->
                val rotated = orient.applyToState(expectedState)
                val front = rotated.faceStickers(Face.F)
                var pMatches = 0
                for (i in 0 until 9) {
                    if (front[i] == observedFront9[i]) pMatches++
                }
                var sMatches = 0
                var cBonus = 0
                for (sec in validSecondaries) {
                    val expectedSec = rotated.faceStickers(sec.directionFromPrimary.viewFace)
                    if (expectedSec[4] == sec.colors9[4]) cBonus += 1
                    sMatches += bestInPlaneRotationMatchCount(expectedSec, sec.colors9)
                }
                ScoredOri(orient, pMatches, sMatches, cBonus)
            }

            val maxRank = scored.maxOf { it.rankScore }
            val topGroup = scored.filter { it.rankScore == maxRank }
            val tiedOrientations = topGroup.map { it.ori }
            val chosenOri = selectBestOrientationFromTies(tiedOrientations, preferredOrientation)
            val chosen = topGroup.first { it.ori.id == chosenOri.id }
            val sameFront = tiedOrientations.map { it.frontFace }.distinct().size == 1

            return OrientationMatchResult(
                bestOrientation = chosen.ori,
                primaryScore = chosen.primary,
                secondaryScore = chosen.secondary,
                totalScore = chosen.total,
                maxPossibleScore = 9 * (1 + validSecondaries.size),
                isUniqueBest = topGroup.size == 1,
                tiedOrientations = tiedOrientations,
                allTiesShareFrontFace = sameFront
            )
        }

        /**
         * Deterministically selects the most physically plausible orientation among equally-scoring
         * candidates (for example, 4-way symmetric solid faces):
         *  1. Keep `preferred` if it is already in `candidates`.
         *  2. Prefer preserving `preferred.upFace` (natural horizontal turnaround without rolling).
         *  3. Prefer minimum quarter-turn distance from `preferred`.
         */
        fun selectBestOrientationFromTies(
            candidates: List<CubeOrientation>,
            preferred: CubeOrientation?
        ): CubeOrientation {
            require(candidates.isNotEmpty())
            if (candidates.size == 1 || preferred == null) return candidates.first()
            candidates.firstOrNull { it.id == preferred.id }?.let { return it }
            candidates.firstOrNull { it.upFace == preferred.upFace }?.let { return it }
            return candidates.minBy { cand ->
                val path = shortestQuarterTurnPath(preferred, cand)
                val zCount = path.count { it == WholeCubeQuarterTurn.Z_CW || it == WholeCubeQuarterTurn.Z_CCW }
                path.size * 10 + zCount
            }
        }

        /**
         * Returns true if applying `canonicalMove` to `canonicalState` produces at least one
         * observable sticker change on the currently viewed front face or any secondary visible face.
         */
        fun isMoveObservableFromView(
            canonicalState: CubeState,
            canonicalMove: CubeMove,
            orientation: CubeOrientation,
            visibleSecondaryDirections: Collection<AdjacentFaceDirection> = emptyList()
        ): Boolean {
            val viewBefore = orientation.applyToState(canonicalState)
            val viewAfter = orientation.applyToState(canonicalState.applyMove(canonicalMove))
            val beforeF = viewBefore.faceStickers(Face.F)
            val afterF = viewAfter.faceStickers(Face.F)
            for (i in 0 until 9) {
                if (beforeF[i] != afterF[i]) return true
            }
            for (dir in visibleSecondaryDirections) {
                val b = viewBefore.faceStickers(dir.viewFace)
                val a = viewAfter.faceStickers(dir.viewFace)
                for (i in 0 until 9) {
                    if (b[i] != a[i]) return true
                }
            }
            return false
        }

        /**
         * Counts the maximum sticker overlap between two 3x3 face arrays over all 4 in-plane
         * 90° rotations (center index 4 is invariant).
         */
        internal fun bestInPlaneRotationMatchCount(
            expected9: List<CubeColor>,
            observed9: List<CubeColor>
        ): Int {
            var best = 0
            // 0°
            var m0 = 0
            for (i in 0 until 9) if (expected9[i] == observed9[i]) m0++
            if (m0 > best) best = m0
            // 90° CW: rot[i] = obs[CW_MAP[i]]
            val cw = intArrayOf(6, 3, 0, 7, 4, 1, 8, 5, 2)
            var m1 = 0
            for (i in 0 until 9) if (expected9[i] == observed9[cw[i]]) m1++
            if (m1 > best) best = m1
            // 180°
            var m2 = 0
            for (i in 0 until 9) if (expected9[i] == observed9[8 - i]) m2++
            if (m2 > best) best = m2
            // 270° CW (90° CCW)
            val ccw = intArrayOf(2, 5, 8, 1, 4, 7, 0, 3, 6)
            var m3 = 0
            for (i in 0 until 9) if (expected9[i] == observed9[ccw[i]]) m3++
            if (m3 > best) best = m3
            return best
        }

        private fun compose(outer: IntArray, inner: IntArray): IntArray {
            // result[i] = inner[outer[i]]
            return IntArray(54) { i -> inner[outer[i]] }
        }

        private fun rotateFaceCWPerm(p: IntArray, base: Int) {
            val copy = IntArray(9) { p[base + it] }
            p[base + 0] = copy[6]
            p[base + 1] = copy[3]
            p[base + 2] = copy[0]
            p[base + 3] = copy[7]
            p[base + 4] = copy[4]
            p[base + 5] = copy[1]
            p[base + 6] = copy[8]
            p[base + 7] = copy[5]
            p[base + 8] = copy[2]
        }

        private fun rotateFaceCCWPerm(p: IntArray, base: Int) {
            repeat(3) { rotateFaceCWPerm(p, base) }
        }

        private fun rotateFace180Perm(p: IntArray, base: Int) {
            repeat(2) { rotateFaceCWPerm(p, base) }
        }

        private fun copyFace(src: IntArray, dst: IntArray, from: Face, to: Face) {
            for (i in 0 until 9) {
                dst[to.offset + i] = src[from.offset + i]
            }
        }

        /**
         * Whole-cube rotation y (90° clockwise looking from U):
         * F -> L, L -> B, B -> R, R -> F; U rotates CW, D rotates CCW.
         * So new F comes from old R, new L from old F, new B from old L, new R from old B.
         */
        private fun genY(): IntArray {
            val id = IntArray(54) { it }
            val p = id.copyOf()
            copyFace(id, p, from = Face.R, to = Face.F)
            copyFace(id, p, from = Face.F, to = Face.L)
            copyFace(id, p, from = Face.L, to = Face.B)
            copyFace(id, p, from = Face.B, to = Face.R)
            rotateFaceCWPerm(p, Face.U.offset)
            rotateFaceCCWPerm(p, Face.D.offset)
            return p
        }

        /**
         * Whole-cube rotation x (90° clockwise looking from R, i.e., F tilts up to U):
         * F -> U -> B (180°) -> D -> F; R rotates CW, L rotates CCW.
         * So new U = old F, new F = old D, new D = old B (rotated 180), new B = old U (rotated 180).
         */
        private fun genX(): IntArray {
            val id = IntArray(54) { it }
            val p = id.copyOf()
            copyFace(id, p, from = Face.F, to = Face.U)
            copyFace(id, p, from = Face.D, to = Face.F)
            copyFace(id, p, from = Face.B, to = Face.D)
            rotateFace180Perm(p, Face.D.offset)
            copyFace(id, p, from = Face.U, to = Face.B)
            rotateFace180Perm(p, Face.B.offset)
            rotateFaceCWPerm(p, Face.R.offset)
            rotateFaceCCWPerm(p, Face.L.offset)
            return p
        }

        /**
         * Whole-cube rotation z (90° clockwise looking from F, i.e., U tilts to R):
         * U -> R -> D -> L -> U (each rotated 90° CW in face coords); F CW, B CCW.
         */
        private fun genZ(): IntArray {
            val id = IntArray(54) { it }
            val p = id.copyOf()
            copyFace(id, p, from = Face.L, to = Face.U)
            rotateFaceCWPerm(p, Face.U.offset)
            copyFace(id, p, from = Face.U, to = Face.R)
            rotateFaceCWPerm(p, Face.R.offset)
            copyFace(id, p, from = Face.R, to = Face.D)
            rotateFaceCWPerm(p, Face.D.offset)
            copyFace(id, p, from = Face.D, to = Face.L)
            rotateFaceCWPerm(p, Face.L.offset)
            rotateFaceCWPerm(p, Face.F.offset)
            rotateFaceCCWPerm(p, Face.B.offset)
            return p
        }

        private fun buildAll24(): List<CubeOrientation> {
            val id = IntArray(54) { it }
            val gens = listOf(genX(), genY(), genZ())
            val visited = LinkedHashMap<List<Int>, IntArray>()
            val queue = ArrayDeque<IntArray>()
            visited[id.toList()] = id
            queue.add(id)

            while (queue.isNotEmpty()) {
                val cur = queue.removeFirst()
                for (g in gens) {
                    val next = compose(g, cur)
                    val key = next.toList()
                    if (!visited.containsKey(key)) {
                        visited[key] = next
                        queue.add(next)
                    }
                }
            }

            check(visited.size == 24) { "Expected 24 rigid cube orientations, got ${visited.size}" }

            return visited.values.mapIndexed { idx, perm ->
                val viewToCan = mutableMapOf<Face, Face>()
                val canToView = mutableMapOf<Face, Face>()
                for (viewFace in Face.ALL) {
                    val origCenterIdx = perm[viewFace.centerIndex]
                    val origFace = Face.fromIndex(origCenterIdx / 9)
                    viewToCan[viewFace] = origFace
                    canToView[origFace] = viewFace
                }
                CubeOrientation(
                    id = idx,
                    frontFace = viewToCan.getValue(Face.F),
                    upFace = viewToCan.getValue(Face.U),
                    stickerPermutation = perm,
                    canonicalToViewFace = canToView,
                    viewToCanonicalFace = viewToCan
                )
            }
        }
    }
}
