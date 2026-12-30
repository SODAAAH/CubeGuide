package com.cubeguide.app.model

enum class ValidationErrorCode {
    DUPLICATE_CENTERS,
    INVALID_COLOR_COUNTS,
    INVALID_CORNER_INVENTORY,
    INVALID_EDGE_INVENTORY,
    CORNER_ORIENTATION_ERROR,
    EDGE_ORIENTATION_ERROR,
    PARITY_MISMATCH
}

sealed interface ValidationResult {
    data class Valid(val canonicalFacelet: String) : ValidationResult
    data class Invalid(
        val code: ValidationErrorCode,
        val headline: String,
        val explanation: String,
        val suspectIndices: List<Int>,
        val technicalDetails: String = ""
    ) : ValidationResult
}

/**
 * Pure functional 5-Gate Fundamental Theorem of Cubology validator.
 * Strictly blocks any mathematically impossible state from ever reaching the solver:
 *  1. Six distinct center colors.
 *  2. Exactly 9 stickers per color.
 *  3. Valid corner inventory (all 8 unique corners) and edge inventory (all 12 unique edges).
 *  4. Corner orientation sum ≡ 0 (mod 3) and edge orientation sum ≡ 0 (mod 2).
 *  5. Matching corner and edge permutation parity.
 */
object CubeValidator {
    // Matches min2phase / Kociemba CORNER_FACELET order:
    // URF, UFL, ULB, UBR, DFR, DLF, DBL, DRB
    private val CORNER_FACELETS = arrayOf(
        intArrayOf(8, 9, 20),   // U8, R0, F2
        intArrayOf(6, 18, 38),  // U6, F0, L2
        intArrayOf(0, 36, 47),  // U0, L0, B2
        intArrayOf(2, 45, 11),  // U2, B0, R2
        intArrayOf(29, 26, 15), // D2, F8, R6
        intArrayOf(27, 44, 24), // D0, L8, F6
        intArrayOf(33, 53, 42), // D6, B8, L6
        intArrayOf(35, 17, 51)  // D8, R8, B6
    )

    // Matches min2phase / Kociemba EDGE_FACELET order:
    // UR, UF, UL, UB, DR, DF, DL, DB, FR, FL, BL, BR
    private val EDGE_FACELETS = arrayOf(
        intArrayOf(5, 10),  // U5, R1
        intArrayOf(7, 19),  // U7, F1
        intArrayOf(3, 37),  // U3, L1
        intArrayOf(1, 46),  // U1, B1
        intArrayOf(32, 16), // D5, R7
        intArrayOf(28, 25), // D1, F7
        intArrayOf(30, 43), // D3, L7
        intArrayOf(34, 52), // D7, B7
        intArrayOf(23, 12), // F5, R3
        intArrayOf(21, 41), // F3, L5
        intArrayOf(50, 39), // B5, L3
        intArrayOf(48, 14)  // B3, R5
    )

    private val CORNER_CANONICAL_FACES = CORNER_FACELETS.map { arr -> IntArray(3) { arr[it] / 9 } }
    private val EDGE_CANONICAL_FACES = EDGE_FACELETS.map { arr -> IntArray(2) { arr[it] / 9 } }

    fun validate(
        state: CubeState,
        confidenceMargins: FloatArray? = null
    ): ValidationResult {
        // Gate 1: Six distinct centers
        val centerColors = Face.ALL.map { state.centerColor(it) }
        val centerMap = mutableMapOf<CubeColor, Int>()
        val dupCenterIndices = mutableListOf<Int>()
        for (face in Face.ALL) {
            val c = state.centerColor(face)
            if (centerMap.containsKey(c)) {
                dupCenterIndices.add(face.centerIndex)
                val firstFace = Face.fromIndex(centerMap.getValue(c))
                dupCenterIndices.add(firstFace.centerIndex)
            } else {
                centerMap[c] = face.index
            }
        }
        if (centerMap.size != 6) {
            return ValidationResult.Invalid(
                code = ValidationErrorCode.DUPLICATE_CENTERS,
                headline = "Duplicate center colors",
                explanation = "Each of the 6 center stickers must be a distinct color. Tap the highlighted centers to fix them.",
                suspectIndices = dupCenterIndices.distinct()
            )
        }

        // Convert all 54 stickers to face-index space (0..5) anchored by the 6 centers
        val faceIdx = IntArray(54) { i ->
            centerMap[state.stickers[i]] ?: -1
        }

        // Gate 2: Exactly 9 stickers per color
        val counts = IntArray(6)
        for (i in 0 until 54) {
            if (faceIdx[i] < 0) {
                return ValidationResult.Invalid(
                    code = ValidationErrorCode.INVALID_COLOR_COUNTS,
                    headline = "Unmatched sticker color",
                    explanation = "A sticker does not match any of the 6 center colors.",
                    suspectIndices = listOf(i)
                )
            }
            counts[faceIdx[i]]++
        }
        val wrongCountFaces = (0 until 6).filter { counts[it] != 9 }
        if (wrongCountFaces.isNotEmpty()) {
            val overFaces = wrongCountFaces.filter { counts[it] > 9 }.toSet()
            val detail = wrongCountFaces.joinToString(", ") { f ->
                "${centerColors[f].displayName}: ${counts[f]}/9"
            }
            val suspects = (0 until 54)
                .filter { idx -> (idx % 9 != 4) && faceIdx[idx] in overFaces }
                .let { rankByConfidence(it, confidenceMargins) }
                .take(4)
            return ValidationResult.Invalid(
                code = ValidationErrorCode.INVALID_COLOR_COUNTS,
                headline = "Color count mismatch",
                explanation = "Each color needs 9 stickers total. Tap the highlighted stickers to fix any misread colors.",
                suspectIndices = suspects,
                technicalDetails = "Per-color counts: $detail"
            )
        }

        // Gate 3a & 4a: Corner inventory & corner orientation sum (mod 3)
        val cornerPerm = IntArray(8) { -1 }
        val cornerOri = IntArray(8)
        val seenCorners = BooleanArray(8)
        val badCornerStickers = mutableListOf<Int>()

        for (i in 0 until 8) {
            val f0 = faceIdx[CORNER_FACELETS[i][0]]
            val f1 = faceIdx[CORNER_FACELETS[i][1]]
            val f2 = faceIdx[CORNER_FACELETS[i][2]]
            val triplet = intArrayOf(f0, f1, f2)
            // Find U (0) or D (3) sticker position to determine orientation
            var ori = -1
            for (o in 0 until 3) {
                if (triplet[o] == 0 || triplet[o] == 3) {
                    ori = o
                    break
                }
            }
            if (ori < 0) {
                badCornerStickers.addAll(CORNER_FACELETS[i].toList())
                continue
            }
            val col0 = triplet[ori]
            val col1 = triplet[(ori + 1) % 3]
            val col2 = triplet[(ori + 2) % 3]
            var matched = -1
            for (j in 0 until 8) {
                val target = CORNER_CANONICAL_FACES[j]
                if (col0 == target[0] && col1 == target[1] && col2 == target[2]) {
                    matched = j
                    break
                }
            }
            if (matched < 0 || seenCorners[matched]) {
                badCornerStickers.addAll(CORNER_FACELETS[i].toList())
            } else {
                seenCorners[matched] = true
                cornerPerm[i] = matched
                cornerOri[i] = ori
            }
        }

        if (badCornerStickers.isNotEmpty() || seenCorners.any { !it }) {
            return ValidationResult.Invalid(
                code = ValidationErrorCode.INVALID_CORNER_INVENTORY,
                headline = "Invalid corner piece",
                explanation = "Two corners share identical colors or an impossible opposite-color corner was scanned.",
                suspectIndices = rankByConfidence(badCornerStickers.distinct(), confidenceMargins).take(6)
            )
        }

        // Gate 3b & 4b: Edge inventory & edge orientation sum (mod 2)
        val edgePerm = IntArray(12) { -1 }
        val edgeOri = IntArray(12)
        val seenEdges = BooleanArray(12)
        val badEdgeStickers = mutableListOf<Int>()

        for (i in 0 until 12) {
            val a = faceIdx[EDGE_FACELETS[i][0]]
            val b = faceIdx[EDGE_FACELETS[i][1]]
            var matched = -1
            var ori = 0
            for (j in 0 until 12) {
                val target = EDGE_CANONICAL_FACES[j]
                if (a == target[0] && b == target[1]) {
                    matched = j
                    ori = 0
                    break
                }
                if (a == target[1] && b == target[0]) {
                    matched = j
                    ori = 1
                    break
                }
            }
            if (matched < 0 || seenEdges[matched]) {
                badEdgeStickers.addAll(EDGE_FACELETS[i].toList())
            } else {
                seenEdges[matched] = true
                edgePerm[i] = matched
                edgeOri[i] = ori
            }
        }

        if (badEdgeStickers.isNotEmpty() || seenEdges.any { !it }) {
            return ValidationResult.Invalid(
                code = ValidationErrorCode.INVALID_EDGE_INVENTORY,
                headline = "Invalid edge piece",
                explanation = "An edge piece is duplicated or combines two opposite colors. Inspect highlighted edge tiles.",
                suspectIndices = rankByConfidence(badEdgeStickers.distinct(), confidenceMargins).take(4)
            )
        }

        // Gate 4a: Corner twist sum ≡ 0 (mod 3)
        val cornerTwistSum = cornerOri.sum() % 3
        if (cornerTwistSum != 0) {
            val cornerStickers = CORNER_FACELETS.flatMap { it.toList() }
            return ValidationResult.Invalid(
                code = ValidationErrorCode.CORNER_ORIENTATION_ERROR,
                headline = "Twisted corner detected",
                explanation = "One corner looks twisted or misread — check the highlighted corner stickers, or verify a corner wasn't twisted on your cube.",
                suspectIndices = rankByConfidence(cornerStickers, confidenceMargins).take(3),
                technicalDetails = "Corner orientation sum mod 3 = $cornerTwistSum (expected 0)"
            )
        }

        // Gate 4b: Edge flip sum ≡ 0 (mod 2)
        val edgeFlipSum = edgeOri.sum() % 2
        if (edgeFlipSum != 0) {
            val edgeStickers = EDGE_FACELETS.flatMap { it.toList() }
            return ValidationResult.Invalid(
                code = ValidationErrorCode.EDGE_ORIENTATION_ERROR,
                headline = "Flipped edge detected",
                explanation = "One edge looks flipped or misread — check the highlighted edge stickers (often red/orange or white/yellow).",
                suspectIndices = rankByConfidence(edgeStickers, confidenceMargins).take(3),
                technicalDetails = "Edge orientation flip sum mod 2 = $edgeFlipSum (expected 0)"
            )
        }

        // Gate 5: Permutation parity (corner parity == edge parity)
        val cParity = permutationParity(cornerPerm)
        val eParity = permutationParity(edgePerm)
        if (cParity != eParity) {
            val nonCenters = (0 until 54).filter { it % 9 != 4 }
            return ValidationResult.Invalid(
                code = ValidationErrorCode.PARITY_MISMATCH,
                headline = "Swapped sticker detected",
                explanation = "Two pieces look swapped — check the highlighted stickers for a color mix-up, or check if two pieces were reassembled swapped.",
                suspectIndices = rankByConfidence(nonCenters, confidenceMargins).take(3),
                technicalDetails = "Permutation parity mismatch: corner parity=$cParity, edge parity=$eParity"
            )
        }

        val canonical = state.toCanonicalFaceletString()
            ?: return ValidationResult.Invalid(
                code = ValidationErrorCode.DUPLICATE_CENTERS,
                headline = "Invalid cube centers",
                explanation = "Could not build canonical facelet encoding.",
                suspectIndices = Face.ALL.map { it.centerIndex }
            )

        return ValidationResult.Valid(canonical)
    }

    private fun permutationParity(perm: IntArray): Int {
        var inversions = 0
        for (i in perm.indices) {
            for (j in i + 1 until perm.size) {
                if (perm[i] > perm[j]) inversions++
            }
        }
        return inversions and 1
    }

    private fun rankByConfidence(indices: List<Int>, margins: FloatArray?): List<Int> {
        if (margins == null || margins.size < 54) return indices
        return indices.sortedBy { margins[it] }
    }
}
