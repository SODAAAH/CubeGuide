package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.color.UnorderedFaceLab

/**
 * Output of order-independent 3D cube coordinate and face-orientation reconstruction.
 */
data class CubeReconstructionResult(
    val cubeState: CubeState,
    val validationResult: ValidationResult,
    val faceSlotAssignment: Map<Face, Int>,    // Canonical Face (U,R,F,D,L,B) -> RegisteredFaceRecord.id
    val faceRotationsCW: Map<Face, Int>,       // Applied 90° CW quarter-turns (0..3) per canonical face
    val confidenceMargins: FloatArray,         // 54 margins mapped into canonical U,R,F,D,L,B order
    val lowConfidenceIndices: List<Int>,
    val calibratedProfile: CalibratedColorProfile,
    val uniqueValidSolutionCount: Int,
    val orientationAmbiguous: Boolean,
    val reconstructionTimeMs: Double
) {
    val isValid: Boolean get() = validationResult is ValidationResult.Valid
}

/**
 * Order-Independent 3D Cube Coordinate & Face Orientation Reconstructor.
 *
 * Given 6 unique physical cube faces captured in ANY order and at ANY camera in-plane rotations
 * (0°, 90°, 180°, 270°), under standard OR nonstandard physically valid color arrangements:
 *  1. Runs order-invariant global 54-sticker CIELAB + CIEDE2000 balanced Hungarian clustering
 *     (`GlobalColorResolver.clusterUnorderedFaces`) to assign every sticker to its physical center ID (0..5).
 *  2. Solves the exact 3D cube coordinate assignment `(U, R, F, D, L, B)` AND per-face in-plane
 *     rotation `(r_U, r_R, r_F, r_D, r_L, r_B) ∈ {0,1,2,3}^6` via heavily pruned combinatorial
 *     backtracking enforcing:
 *       - Shared edge compatibility (no opposite-color edges, all 12 edges unique)
 *       - Shared corner compatibility & chiral orientation (all 8 corners unique, exact cyclic order)
 *       - Complete Fundamental Theorem of Cubology validation (`CubeValidator.validate`: corner
 *         orientation sum ≡ 0 mod 3, edge orientation sum ≡ 0 mod 2, matching permutation parity).
 *  3. Ranks valid solutions using camera-observed multi-face adjacencies, canonical Western
 *     color-scheme alignment (purely as a tie-breaker on symmetric/solved cubes; never blocks
 *     nonstandard color arrangements like Japanese scheme), and minimal rotation delta.
 *  4. If zero exact valid solutions exist (e.g. a physically impossible state or scan error),
 *     never fabricates a valid state: returns the minimum-conflict best-fit reconstruction paired
 *     with the exact `ValidationResult.Invalid` diagnostics and suspect stickers.
 */
object CubeStateReconstructor {

    // Canonical facelet indices matching CubeValidator / min2phase
    private val CORNER_FACELETS = arrayOf(
        intArrayOf(8, 9, 20),   // 0: URF (U8, R0, F2)
        intArrayOf(6, 18, 38),  // 1: UFL (U6, F0, L2)
        intArrayOf(0, 36, 47),  // 2: ULB (U0, L0, B2)
        intArrayOf(2, 45, 11),  // 3: UBR (U2, B0, R2)
        intArrayOf(29, 26, 15), // 4: DFR (D2, F8, R6)
        intArrayOf(27, 44, 24), // 5: DLF (D0, L8, F6)
        intArrayOf(33, 53, 42), // 6: DBL (D6, B8, L6)
        intArrayOf(35, 17, 51)  // 7: DRB (D8, R8, B6)
    )

    private val CORNER_CANONICAL_FACES = CORNER_FACELETS.map { arr -> IntArray(3) { arr[it] / 9 } }

    private val EDGE_FACELETS = arrayOf(
        intArrayOf(5, 10),  // 0: UR
        intArrayOf(7, 19),  // 1: UF
        intArrayOf(3, 37),  // 2: UL
        intArrayOf(1, 46),  // 3: UB
        intArrayOf(32, 16), // 4: DR
        intArrayOf(28, 25), // 5: DF
        intArrayOf(30, 43), // 6: DL
        intArrayOf(34, 52), // 7: DB
        intArrayOf(23, 12), // 8: FR
        intArrayOf(21, 41), // 9: FL
        intArrayOf(50, 39), // 10: BL
        intArrayOf(48, 14)  // 11: BR
    )

    private val EDGE_CANONICAL_FACES = EDGE_FACELETS.map { arr -> IntArray(2) { arr[it] / 9 } }

    // Rotation lookup table: ROT_PERM[rotCW][dstIdx] = srcIdx
    private val ROT_PERM = arrayOf(
        intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8), // 0° CW
        intArrayOf(6, 3, 0, 7, 4, 1, 8, 5, 2), // 90° CW
        intArrayOf(8, 7, 6, 5, 4, 3, 2, 1, 0), // 180° CW
        intArrayOf(2, 5, 8, 1, 4, 7, 0, 3, 6)  // 270° CW
    )

    fun reconstructFromRecords(
        records: List<RegisteredFaceRecord>,
        adjacencies: List<ObservedFaceAdjacency> = emptyList()
    ): CubeReconstructionResult {
        require(records.size == 6) { "Exactly 6 unique faces are required, got ${records.size}" }
        val unordered = records.map { it.toUnorderedFaceLab() }
        return reconstructFromUnorderedLabs(unordered, adjacencies)
    }

    fun reconstructFromUnorderedLabs(
        faces: List<UnorderedFaceLab>,
        adjacencies: List<ObservedFaceAdjacency> = emptyList()
    ): CubeReconstructionResult {
        val t0 = System.nanoTime()
        require(faces.size == 6) { "Exactly 6 unique faces are required, got ${faces.size}" }

        // Step 1: Order- and rotation-invariant 54-sticker global CIELAB balanced clustering
        val clustered = GlobalColorResolver.clusterUnorderedFaces(faces)
        val identityIds = IntArray(6) { faces[it].identityId }

        return solveFromClusteredIds(
            faceColorIds = clustered.faceColorIds,
            identityIds = identityIds,
            clusterDisplayColors = clustered.clusterDisplayColors,
            faceMargins = clustered.faceMargins,
            faceGlare = faces.map { it.glareRatios },
            faceAssignedDe = clustered.faceAssignedDeltaE,
            minCenterSep = clustered.minCenterSeparation,
            calibratedProfile = clustered.calibratedProfile,
            adjacencies = adjacencies,
            startNs = t0
        )
    }

    /**
     * Direct symbolic entry point useful for deterministic testing (6 unordered faces of 9 CubeColors
     * with arbitrary scan order, arbitrary 90°/180°/270° rotations, and standard or nonstandard schemes).
     */
    fun reconstructFromColorFaces(
        faces: List<List<CubeColor>>,
        adjacencies: List<ObservedFaceAdjacency> = emptyList()
    ): CubeReconstructionResult {
        val t0 = System.nanoTime()
        require(faces.size == 6) { "Exactly 6 unique faces are required" }
        val centers = faces.map { it[4] }
        require(centers.toSet().size == 6) { "All 6 faces must have distinct center colors" }
        val colorToId = centers.withIndex().associate { (idx, c) -> c to idx }
        val faceColorIds = faces.map { tiles ->
            IntArray(9) { i -> colorToId[tiles[i]] ?: -1 }
        }
        return solveFromClusteredIds(
            faceColorIds = faceColorIds,
            identityIds = IntArray(6) { it },
            clusterDisplayColors = centers,
            faceMargins = List(6) { FloatArray(9) { 100f } },
            faceGlare = List(6) { FloatArray(9) { 0f } },
            faceAssignedDe = List(6) { FloatArray(9) { 0f } },
            minCenterSep = 50.0,
            calibratedProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
            adjacencies = adjacencies,
            startNs = t0
        )
    }

    private data class CandidateSolution(
        val layout: IntArray, // canonicalFaceIdx (0=U,1=R,2=F,3=D,4=L,5=B) -> inputFaceIdx (0..5)
        val rots: IntArray,   // canonicalFaceIdx -> CW quarter turns (0..3)
        val state: CubeState,
        val canonicalFacelet: String,
        val score: Double
    )

    private fun solveFromClusteredIds(
        faceColorIds: List<IntArray>,
        identityIds: IntArray,
        clusterDisplayColors: List<CubeColor>,
        faceMargins: List<FloatArray>,
        faceGlare: List<FloatArray>,
        faceAssignedDe: List<FloatArray>,
        minCenterSep: Double,
        calibratedProfile: CalibratedColorProfile,
        adjacencies: List<ObservedFaceAdjacency>,
        startNs: Long
    ): CubeReconstructionResult {
        // Precompute all 4 rotated 9-tile arrays for each of the 6 input faces
        val rotTiles = Array(6) { f ->
            Array(4) { r ->
                val perm = ROT_PERM[r]
                val src = faceColorIds[f]
                IntArray(9) { dst -> src[perm[dst]] }
            }
        }

        // Pin U = input face 0 with rotation 0 (eliminates 24-fold whole-cube rotational redundancy!).
        // Enumerate all 5! = 120 assignments of the remaining 5 faces to (R, F, D, L, B).
        val remaining = intArrayOf(1, 2, 3, 4, 5)
        val validSolutions = mutableListOf<CandidateSolution>()
        val seenCanonicalStates = HashSet<List<CubeColor>>()

        var bestInvalidScore = -1
        var bestInvalidLayout = intArrayOf(0, 1, 2, 3, 4, 5)
        var bestInvalidRots = IntArray(6)

        val layout = IntArray(6)
        layout[0] = 0 // U = input face 0
        val inputToCanon = IntArray(6)
        val rots = IntArray(6)
        val usedEdge = BooleanArray(12)
        val usedCorner = BooleanArray(8)
        val stickersIdx = IntArray(54)

        fun forEachPerm5(idx: Int) {
            if (idx == 5) {
                // Assign R, F, D, L, B
                layout[1] = remaining[0] // R
                layout[2] = remaining[1] // F
                layout[3] = remaining[2] // D
                layout[4] = remaining[3] // L
                layout[5] = remaining[3 + 1] // B

                for (cf in 0 until 6) inputToCanon[layout[cf]] = cf

                // Helper: map input color ID -> canonical face index (0..5)
                fun toCanon(cId: Int): Int = if (cId in 0..5) inputToCanon[cId] else -1

                // Pre-map all 6 faces' 4 rotations into canonical face indices (0..5)
                val uTile = IntArray(9) { toCanon(rotTiles[layout[0]][0][it]) }
                val rTiles = Array(4) { r -> IntArray(9) { toCanon(rotTiles[layout[1]][r][it]) } }
                val fTiles = Array(4) { r -> IntArray(9) { toCanon(rotTiles[layout[2]][r][it]) } }
                val dTiles = Array(4) { r -> IntArray(9) { toCanon(rotTiles[layout[3]][r][it]) } }
                val lTiles = Array(4) { r -> IntArray(9) { toCanon(rotTiles[layout[4]][r][it]) } }
                val bTiles = Array(4) { r -> IntArray(9) { toCanon(rotTiles[layout[5]][r][it]) } }

                // Depth 1: F rotation (checks edge UF = (U7, F1))
                for (rF in 0 until 4) {
                    val fT = fTiles[rF]
                    val eUF = matchEdge(uTile[7], fT[1])
                    if (eUF < 0) continue

                    // Depth 2: R rotation (checks edges UR, FR and chiral corner URF!)
                    for (rR in 0 until 4) {
                        val rT = rTiles[rR]
                        val eUR = matchEdge(uTile[5], rT[1])
                        if (eUR < 0 || eUR == eUF) continue
                        val eFR = matchEdge(fT[5], rT[3])
                        if (eFR < 0 || eFR == eUF || eFR == eUR) continue
                        val cURF = matchCorner(uTile[8], rT[0], fT[2])
                        if (cURF < 0) continue

                        // Depth 3: B rotation (checks edges UB, BR and chiral corner UBR!)
                        for (rB in 0 until 4) {
                            val bT = bTiles[rB]
                            val eUB = matchEdge(uTile[1], bT[1])
                            if (eUB < 0 || eUB == eUF || eUB == eUR || eUB == eFR) continue
                            val eBR = matchEdge(bT[3], rT[5])
                            if (eBR < 0 || eBR == eUF || eBR == eUR || eBR == eFR || eBR == eUB) continue
                            val cUBR = matchCorner(uTile[2], bT[0], rT[2])
                            if (cUBR < 0 || cUBR == cURF) continue

                            // Depth 4: L rotation (checks UL, FL, BL and corners UFL, ULB!)
                            for (rL in 0 until 4) {
                                val lT = lTiles[rL]
                                val eUL = matchEdge(uTile[3], lT[1])
                                if (eUL < 0) continue
                                val eFL = matchEdge(fT[3], lT[5])
                                if (eFL < 0 || eFL == eUL) continue
                                val eBL = matchEdge(bT[5], lT[3])
                                if (eBL < 0 || eBL == eUL || eBL == eFL) continue

                                // Ensure all 8 upper/middle edges are unique
                                if (eUL == eUF || eUL == eUR || eUL == eFR || eUL == eUB || eUL == eBR) continue
                                if (eFL == eUF || eFL == eUR || eFL == eFR || eFL == eUB || eFL == eBR) continue
                                if (eBL == eUF || eBL == eUR || eBL == eFR || eBL == eUB || eBL == eBR) continue

                                val cUFL = matchCorner(uTile[6], fT[0], lT[2])
                                if (cUFL < 0 || cUFL == cURF || cUFL == cUBR) continue
                                val cULB = matchCorner(uTile[0], lT[0], bT[2])
                                if (cULB < 0 || cULB == cURF || cULB == cUBR || cULB == cUFL) continue

                                // Depth 5: D rotation (checks remaining 4 edges + 4 corners + full parity/orientation!)
                                for (rD in 0 until 4) {
                                    val dT = dTiles[rD]
                                    val eDR = matchEdge(dT[5], rT[7])
                                    if (eDR < 0) continue
                                    val eDF = matchEdge(dT[1], fT[7])
                                    if (eDF < 0 || eDF == eDR) continue
                                    val eDL = matchEdge(dT[3], lT[7])
                                    if (eDL < 0 || eDL == eDR || eDL == eDF) continue
                                    val eDB = matchEdge(dT[7], bT[7])
                                    if (eDB < 0 || eDB == eDR || eDB == eDF || eDB == eDL) continue

                                    // Check all 12 edges unique
                                    usedEdge.fill(false)
                                    usedEdge[eUF] = true; usedEdge[eUR] = true; usedEdge[eFR] = true
                                    usedEdge[eUB] = true; usedEdge[eBR] = true; usedEdge[eUL] = true
                                    usedEdge[eFL] = true; usedEdge[eBL] = true
                                    if (usedEdge[eDR] || usedEdge[eDF] || usedEdge[eDL] || usedEdge[eDB]) continue

                                    val cDFR = matchCorner(dT[2], fT[8], rT[6])
                                    if (cDFR < 0) continue
                                    val cDLF = matchCorner(dT[0], lT[8], fT[6])
                                    if (cDLF < 0 || cDLF == cDFR) continue
                                    val cDBL = matchCorner(dT[6], bT[8], lT[6])
                                    if (cDBL < 0 || cDBL == cDFR || cDBL == cDLF) continue
                                    val cDRB = matchCorner(dT[8], rT[8], bT[6])
                                    if (cDRB < 0 || cDRB == cDFR || cDRB == cDLF || cDRB == cDBL) continue

                                    usedCorner.fill(false)
                                    usedCorner[cURF] = true; usedCorner[cUBR] = true
                                    usedCorner[cUFL] = true; usedCorner[cULB] = true
                                    if (usedCorner[cDFR] || usedCorner[cDLF] || usedCorner[cDBL] || usedCorner[cDRB]) continue

                                    // All 8 corners + 12 edges valid & unique! Now verify full CubeValidator
                                    // (corner ori mod 3, edge ori mod 2, matching permutation parity)!
                                    rots[0] = 0; rots[1] = rR; rots[2] = rF; rots[3] = rD; rots[4] = rL; rots[5] = rB
                                    val state = assembleState(layout, rots, rotTiles, clusterDisplayColors)
                                    val valRes = CubeValidator.validate(state)
                                    if (valRes is ValidationResult.Valid) {
                                        if (seenCanonicalStates.add(state.stickers)) {
                                            val score = scoreSolution(
                                                layout = layout,
                                                rots = rots,
                                                rotTiles = rotTiles,
                                                faceColorIds = faceColorIds,
                                                identityIds = identityIds,
                                                clusterDisplayColors = clusterDisplayColors,
                                                adjacencies = adjacencies
                                            )
                                            validSolutions.add(
                                                CandidateSolution(
                                                    layout = layout.copyOf(),
                                                    rots = rots.copyOf(),
                                                    state = state,
                                                    canonicalFacelet = valRes.canonicalFacelet,
                                                    score = score
                                                )
                                            )
                                        }
                                    }
                                }
                            }
                        }
                    }
                }

                // Track best-fit fallback layout in case the cube state is invalid (0 valid solutions)
                if (validSolutions.isEmpty()) {
                    // Quick greedy score for this layout at r=0..3
                    val quickRots = intArrayOf(0, 0, 0, 0, 0, 0)
                    val s0 = countValidPieces(uTile, rTiles[0], fTiles[0], dTiles[0], lTiles[0], bTiles[0])
                    if (s0 > bestInvalidScore) {
                        bestInvalidScore = s0
                        bestInvalidLayout = layout.copyOf()
                        bestInvalidRots = quickRots
                    }
                }
                return
            }

            for (i in idx until 5) {
                val tmp = remaining[idx]; remaining[idx] = remaining[i]; remaining[i] = tmp
                forEachPerm5(idx + 1)
                val tmp2 = remaining[idx]; remaining[idx] = remaining[i]; remaining[i] = tmp2
            }
        }

        forEachPerm5(0)

        val elapsedMs = (System.nanoTime() - startNs) / 1_000_000.0

        if (validSolutions.isNotEmpty()) {
            // Re-orient the winning valid solution into a clean canonical display orientation
            // (e.g., White on U and Green on F if standard Western cube, preserving exact 3D equivalence!)
            val best = validSolutions.maxBy { it.score }
            val (orientedState, orientedLayout, orientedRots) = normalizeToCanonicalDisplayOrientation(
                best.state,
                best.layout,
                best.rots,
                clusterDisplayColors
            )
            val (margins54, lowConf) = assembleMargins54(
                orientedLayout,
                orientedRots,
                faceMargins,
                faceGlare,
                faceAssignedDe,
                minCenterSep
            )
            val finalValidation = CubeValidator.validate(orientedState, margins54)

            // Check whether multiple genuinely distinct valid solutions tied on score
            val sortedValid = validSolutions.sortedByDescending { it.score }
            val ambiguous = sortedValid.size > 1 &&
                (sortedValid[0].score - sortedValid[1].score) < 0.5 &&
                !areOrientationEquivalent(sortedValid[0].state, sortedValid[1].state)

            return CubeReconstructionResult(
                cubeState = orientedState,
                validationResult = finalValidation,
                faceSlotAssignment = Face.ALL.associateWith { f -> identityIds[orientedLayout[f.index]] },
                faceRotationsCW = Face.ALL.associateWith { f -> orientedRots[f.index] },
                confidenceMargins = margins54,
                lowConfidenceIndices = lowConf,
                calibratedProfile = calibratedProfile,
                uniqueValidSolutionCount = validSolutions.size,
                orientationAmbiguous = ambiguous,
                reconstructionTimeMs = elapsedMs
            )
        }

        // ZERO valid solutions exist -> never fabricate a valid state! Return best-fit with real ValidationResult.Invalid
        val invalidState = assembleState(bestInvalidLayout, bestInvalidRots, rotTiles, clusterDisplayColors)
        val (margins54, lowConf) = assembleMargins54(
            bestInvalidLayout,
            bestInvalidRots,
            faceMargins,
            faceGlare,
            faceAssignedDe,
            minCenterSep
        )
        val invalidResult = CubeValidator.validate(invalidState, margins54)

        return CubeReconstructionResult(
            cubeState = invalidState,
            validationResult = invalidResult,
            faceSlotAssignment = Face.ALL.associateWith { f -> identityIds[bestInvalidLayout[f.index]] },
            faceRotationsCW = Face.ALL.associateWith { f -> bestInvalidRots[f.index] },
            confidenceMargins = margins54,
            lowConfidenceIndices = lowConf,
            calibratedProfile = calibratedProfile,
            uniqueValidSolutionCount = 0,
            orientationAmbiguous = false,
            reconstructionTimeMs = elapsedMs
        )
    }

    private fun assembleState(
        layout: IntArray,
        rots: IntArray,
        rotTiles: Array<Array<IntArray>>,
        clusterDisplayColors: List<CubeColor>
    ): CubeState {
        val stickers = ArrayList<CubeColor>(54)
        for (cf in 0 until 6) {
            val tiles = rotTiles[layout[cf]][rots[cf]]
            for (t in 0 until 9) {
                val cId = tiles[t].coerceIn(0, 5)
                stickers.add(clusterDisplayColors[cId])
            }
        }
        return CubeState(stickers)
    }

    private fun assembleMargins54(
        layout: IntArray,
        rots: IntArray,
        faceMargins: List<FloatArray>,
        faceGlare: List<FloatArray>,
        faceAssignedDe: List<FloatArray>,
        minCenterSep: Double
    ): Pair<FloatArray, List<Int>> {
        val margins54 = FloatArray(54)
        val lowConf = mutableListOf<Int>()
        for (cf in 0 until 6) {
            val inputIdx = layout[cf]
            val perm = ROT_PERM[rots[cf]]
            val srcMargins = faceMargins[inputIdx]
            val srcGlare = faceGlare[inputIdx]
            val srcDe = faceAssignedDe[inputIdx]
            for (t in 0 until 9) {
                val srcT = perm[t]
                val gIdx = cf * 9 + t
                val m = srcMargins[srcT]
                margins54[gIdx] = m
                if (t == 4) {
                    if (minCenterSep < GlobalColorResolver.MIN_CENTER_SEPARATION_THRESHOLD) {
                        lowConf.add(gIdx)
                    }
                } else if (m < GlobalColorResolver.MARGIN_LOW_CONFIDENCE_THRESHOLD ||
                    srcDe[srcT] > GlobalColorResolver.ABSOLUTE_DE_HIGH_THRESHOLD ||
                    srcGlare[srcT] > 0.28f
                ) {
                    lowConf.add(gIdx)
                }
            }
        }
        return margins54 to lowConf.sortedBy { margins54[it] }
    }

    private fun matchEdge(a: Int, b: Int): Int {
        if (a < 0 || b < 0 || a == b) return -1
        for (j in 0 until 12) {
            val target = EDGE_CANONICAL_FACES[j]
            if ((a == target[0] && b == target[1]) || (a == target[1] && b == target[0])) {
                return j
            }
        }
        return -1
    }

    private fun matchCorner(f0: Int, f1: Int, f2: Int): Int {
        if (f0 < 0 || f1 < 0 || f2 < 0) return -1
        val t0: Int; val t1: Int; val t2: Int
        when {
            f0 == 0 || f0 == 3 -> { t0 = f0; t1 = f1; t2 = f2 }
            f1 == 0 || f1 == 3 -> { t0 = f1; t1 = f2; t2 = f0 }
            f2 == 0 || f2 == 3 -> { t0 = f2; t1 = f0; t2 = f1 }
            else -> return -1
        }
        for (j in 0 until 8) {
            val target = CORNER_CANONICAL_FACES[j]
            if (t0 == target[0] && t1 == target[1] && t2 == target[2]) return j
        }
        return -1
    }

    private fun countValidPieces(
        uT: IntArray, rT: IntArray, fT: IntArray,
        dT: IntArray, lT: IntArray, bT: IntArray
    ): Int {
        val faces = arrayOf(uT, rT, fT, dT, lT, bT)
        var score = 0
        for (e in EDGE_FACELETS) {
            val a = faces[e[0] / 9][e[0] % 9]
            val b = faces[e[1] / 9][e[1] % 9]
            if (matchEdge(a, b) >= 0) score++
        }
        for (c in CORNER_FACELETS) {
            val a = faces[c[0] / 9][c[0] % 9]
            val b = faces[c[1] / 9][c[1] % 9]
            val d = faces[c[2] / 9][c[2] % 9]
            if (matchCorner(a, b, d) >= 0) score += 2
        }
        return score
    }

    /**
     * Scores valid solutions for tie-breaking (e.g., solved/symmetric cubes):
     * 1. Observed simultaneous multi-face adjacencies (highest weight).
     * 2. Standard Western opposite pairs & chirality as gentle tie-breaker (never overrides valid nonstandard schemes).
     * 3. Minimal rotation delta (prefers upright r=0 on symmetric faces).
     */
    private fun scoreSolution(
        layout: IntArray,
        rots: IntArray,
        rotTiles: Array<Array<IntArray>>,
        faceColorIds: List<IntArray>,
        identityIds: IntArray,
        clusterDisplayColors: List<CubeColor>,
        adjacencies: List<ObservedFaceAdjacency>
    ): Double {
        var score = 0.0

        // 1. Reward matching observed multi-face adjacencies (two visible faces must NOT be opposite!)
        val idToCanonFace = mutableMapOf<Int, Face>()
        for (cf in 0 until 6) {
            idToCanonFace[identityIds[layout[cf]]] = Face.fromIndex(cf)
        }
        for (adj in adjacencies) {
            val fA = idToCanonFace[adj.faceIdA] ?: continue
            val fB = idToCanonFace[adj.faceIdB] ?: continue
            if (fA.opposite() != fB) {
                score += 10.0 * adj.confidence
            } else {
                score -= 20.0 * adj.confidence
            }
        }

        // 2. Gentle standard-Western tie-breaker (only breaks ties when multiple layouts are valid, e.g. solved cube)
        val uColor = clusterDisplayColors[layout[0]]
        val rColor = clusterDisplayColors[layout[1]]
        val fColor = clusterDisplayColors[layout[2]]
        val dColor = clusterDisplayColors[layout[3]]
        val lColor = clusterDisplayColors[layout[4]]
        val bColor = clusterDisplayColors[layout[5]]

        fun isStandardOpp(a: CubeColor, b: CubeColor): Boolean =
            (a == CubeColor.WHITE && b == CubeColor.YELLOW) || (a == CubeColor.YELLOW && b == CubeColor.WHITE) ||
                (a == CubeColor.RED && b == CubeColor.ORANGE) || (a == CubeColor.ORANGE && b == CubeColor.RED) ||
                (a == CubeColor.GREEN && b == CubeColor.BLUE) || (a == CubeColor.BLUE && b == CubeColor.GREEN)

        if (isStandardOpp(uColor, dColor)) score += 1.5
        if (isStandardOpp(fColor, bColor)) score += 1.5
        if (isStandardOpp(rColor, lColor)) score += 1.5

        // Check standard Western chirality (White-U, Green-F, Red-R) across any of the 24 rigid rotations
        val testState = CubeState(
            listOf(uColor, rColor, fColor, dColor, lColor, bColor).flatMap { c -> List(9) { c } }
        )
        val matchesWesternChirality = CubeOrientation.ALL_24.any { ori ->
            val rot = ori.applyToState(testState)
            rot.centerColor(Face.U) == CubeColor.WHITE &&
                rot.centerColor(Face.F) == CubeColor.GREEN &&
                rot.centerColor(Face.R) == CubeColor.RED
        }
        if (matchesWesternChirality) score += 2.5

        // 3. Scan-order-invariant uprightness tie-breaker:
        // Taking max upright faces across all 24 rigid rotations eliminates arbitrary U=input[0]
        // bias, and breaking exact 24-orientation ties (like x2 twins where U/D=0 and F/B/R/L=2)
        // using upright faces in the canonical White-Up/Green-Front display orientation recovers
        // the exact physical cube regardless of which face was scanned first.
        var maxUprightFaces = 0
        var canonicalUprightFaces = 0
        val canonicalOri = CubeOrientation.ALL_24.firstOrNull { ori ->
            val s = ori.applyToState(testState)
            s.centerColor(Face.U) == CubeColor.WHITE && s.centerColor(Face.F) == CubeColor.GREEN
        } ?: CubeOrientation.ALL_24.firstOrNull { ori ->
            ori.applyToState(testState).centerColor(Face.U) == CubeColor.WHITE
        }
        for (ori in CubeOrientation.ALL_24) {
            var upright = 0
            for (newF in Face.ALL) {
                val oldF = ori.viewToCanonicalFace.getValue(newF)
                val p0 = ori.stickerPermutation[newF.offset] % 9
                val extraRot = when (p0) {
                    0 -> 0
                    6 -> 1
                    8 -> 2
                    2 -> 3
                    else -> 0
                }
                val effRot = (rots[oldF.index] + extraRot) % 4
                val inputIdx = layout[oldF.index]
                if (effRot == 0 || rotTiles[inputIdx][effRot].contentEquals(faceColorIds[inputIdx])) {
                    upright++
                }
            }
            if (upright > maxUprightFaces) maxUprightFaces = upright
            if (canonicalOri != null && ori.id == canonicalOri.id) {
                canonicalUprightFaces = upright
            }
        }
        score += maxUprightFaces * 0.80 + canonicalUprightFaces * 0.25

        return score
    }

    /**
     * Rotates the reconstructed 3D cube by one of the 24 exact rigid whole-cube rotations so the
     * 3D Verification screen opens in a familiar upright orientation (White on Up, Green on Front
     * whenever present, otherwise keeping the cleanest upright layout).
     */
    private fun normalizeToCanonicalDisplayOrientation(
        state: CubeState,
        layout: IntArray,
        rots: IntArray,
        clusterDisplayColors: List<CubeColor>
    ): Triple<CubeState, IntArray, IntArray> {
        val preferredOri = CubeOrientation.ALL_24.firstOrNull { ori ->
            val s = ori.applyToState(state)
            s.centerColor(Face.U) == CubeColor.WHITE && s.centerColor(Face.F) == CubeColor.GREEN
        } ?: CubeOrientation.ALL_24.firstOrNull { ori ->
            ori.applyToState(state).centerColor(Face.U) == CubeColor.WHITE
        } ?: return Triple(state, layout, rots)

        val newState = preferredOri.applyToState(state)
        val newLayout = IntArray(6)
        val newRots = IntArray(6)
        for (newF in Face.ALL) {
            val oldF = preferredOri.viewToCanonicalFace.getValue(newF)
            newLayout[newF.index] = layout[oldF.index]
            // Determine effective extra CW rotation applied to this face by preferredOri
            val p0 = preferredOri.stickerPermutation[newF.offset] % 9
            val extraRot = when (p0) {
                0 -> 0
                6 -> 1
                8 -> 2
                2 -> 3
                else -> 0
            }
            newRots[newF.index] = (rots[oldF.index] + extraRot) % 4
        }
        return Triple(newState, newLayout, newRots)
    }

    private fun areOrientationEquivalent(a: CubeState, b: CubeState): Boolean {
        return CubeOrientation.ALL_24.any { ori -> ori.applyToState(a) == b }
    }
}
