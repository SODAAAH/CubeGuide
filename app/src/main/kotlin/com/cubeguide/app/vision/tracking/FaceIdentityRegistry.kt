package com.cubeguide.app.vision.tracking

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.color.StickerColorClassification
import com.cubeguide.app.vision.color.UnorderedFaceLab
import kotlin.math.abs

/**
 * Relative direction observed between two simultaneously visible faces on the same physical cube.
 */
enum class RelativeFaceDirection {
    RIGHT_OF,
    LEFT_OF,
    BELOW,
    ABOVE
}

/**
 * Spatial adjacency hint observed when multiple faces are visible simultaneously in the camera.
 */
data class ObservedFaceAdjacency(
    val faceIdA: Int,
    val faceIdB: Int,
    val directionBFromA: RelativeFaceDirection,
    val confidence: Float = 1.0f
)

/**
 * A single unique physical cube face registered in order-independent scanning.
 * Identity is anchored to its center CIELAB signature (supporting standard AND nonstandard
 * physical color arrangements) — NEVER to scan order or camera screen position.
 */
data class RegisteredFaceRecord(
    val id: Int,                                // Stable registry slot ID (0..5)
    val centerLab: CieLab,                      // Raw trimmed-median center CIELAB
    val normalizedCenterLab: CieLab,            // Illuminant-adapted center CIELAB
    val displayColor: CubeColor?,               // Provisional display color (null if nonstandard custom hue)
    val displayArgb: Long,                      // Exact visual RGB preview color from observed center sticker
    val labTiles: List<CieLab>,                 // All 9 raw trimmed-median CIELAB tiles
    val provisionalColors: List<CubeColor?>,    // All 9 provisional color labels
    val glareRatios: FloatArray,                // All 9 glare ratios
    val sharpnessScore: Double,
    val capturedAtMs: Long,
    val cameraTopEdgeAngleRad: Double
) {
    fun toUnorderedFaceLab(): UnorderedFaceLab = UnorderedFaceLab(
        identityId = id,
        labTiles = labTiles,
        glareRatios = glareRatios,
        sharpnessScore = sharpnessScore
    )
}

/**
 * Result of matching a newly observed candidate face against the persistent 6-face registry.
 */
sealed interface FaceIdentityMatch {
    /** Face matches an already-captured physical face (including 90°/180°/270° rotated presentations). */
    data class AlreadyScanned(
        val existing: RegisteredFaceRecord,
        val centerDeltaE: Double,
        val matchedRotationQuarterTurns: Int,
        val matchingTileCount: Int
    ) : FaceIdentityMatch

    /** Face is unambiguously a new, previously unscanned side of the cube. */
    data class NewUniqueFace(
        val targetSlotId: Int,
        val minDeltaEToExisting: Double,
        val centerConfidence: Float
    ) : FaceIdentityMatch

    /** Center color sits in an ambiguous zone relative to an existing face or fails center confidence. */
    data class AmbiguousCenter(
        val reason: String,
        val nearestExisting: RegisteredFaceRecord?,
        val centerDeltaE: Double
    ) : FaceIdentityMatch

    /** Registry already holds all 6 unique faces (and no single-face rescan is active). */
    data object RegistryComplete : FaceIdentityMatch
}

/**
 * Persistent, color-scheme-agnostic 6-face identity registry for order-independent scanning.
 *
 * Key properties:
 * - Adaptive white-point lighting compensation learned online from bright low-chroma stickers.
 * - Combines CIELAB/CIEDE2000 center distance AND rotation-invariant 9-tile pattern matching
 *   (all 4 in-plane rotations: 0°, 90°, 180°, 270°) to detect duplicates accurately even when
 *   an already-scanned face is presented rotated or under shifted viewing angles.
 * - Supports nonstandard valid Rubik's Cube color arrangements (e.g., Japanese scheme or
 *   custom sticker hues) without hardcoding any color order or opposite-pair assumptions.
 * - Supports targeted single-face rescanning (`rescanTargetId`) without wiping the other 5 faces.
 */
class FaceIdentityRegistry {
    private val records = linkedMapOf<Int, RegisteredFaceRecord>()
    private val adjacencies = mutableListOf<ObservedFaceAdjacency>()
    private var whiteShiftA: Double = 0.0
    private var whiteShiftB: Double = 0.0
    private var hasWhiteEstimate: Boolean = false

    /** When non-null, the scanner is explicitly rescanning this specific registered slot ID. */
    var rescanTargetId: Int? = null
        private set

    val count: Int get() = records.size
    val isComplete: Boolean get() = records.size >= 6 && rescanTargetId == null

    fun allRecords(): List<RegisteredFaceRecord> = records.values.sortedBy { it.id }
    fun getRecord(id: Int): RegisteredFaceRecord? = records[id]
    fun allAdjacencies(): List<ObservedFaceAdjacency> = adjacencies.toList()

    fun beginSingleFaceRescan(slotId: Int) {
        if (slotId in 0..5) {
            rescanTargetId = slotId
        }
    }

    fun cancelSingleFaceRescan() {
        rescanTargetId = null
    }

    fun removeFace(slotId: Int) {
        records.remove(slotId)
        adjacencies.removeAll { it.faceIdA == slotId || it.faceIdB == slotId }
        if (rescanTargetId == slotId) {
            rescanTargetId = null
        }
        recomputeAdaptiveWhitePoint()
    }

    fun removeLastCaptured(): Int? {
        val last = records.values.maxByOrNull { it.capturedAtMs } ?: return null
        removeFace(last.id)
        return last.id
    }

    fun restoreRecords(records: Collection<RegisteredFaceRecord>, rescanTarget: Int? = null) {
        clear()
        for (rec in records) {
            this.records[rec.id] = rec
        }
        rescanTargetId = rescanTarget
        recomputeAdaptiveWhitePoint()
    }

    fun clear() {
        records.clear()
        adjacencies.clear()
        whiteShiftA = 0.0
        whiteShiftB = 0.0
        hasWhiteEstimate = false
        rescanTargetId = null
    }

    fun normalizeLab(raw: CieLab): CieLab = CieLab(
        l = raw.l,
        a = raw.a - whiteShiftA,
        b = raw.b - whiteShiftB
    )

    /**
     * Evaluates a validated candidate face (9 CIELAB tiles + center classification + glare)
     * against the 6-face registry using adaptive CIEDE2000 + rotation-invariant 9-tile matching.
     */
    fun identifyCandidate(
        labTiles: List<CieLab>,
        provisionalColors: List<CubeColor?>,
        classifications: List<StickerColorClassification>,
        glareRatios: FloatArray
    ): FaceIdentityMatch {
        require(labTiles.size == 9)
        val centerRaw = labTiles[4]
        val centerGlare = glareRatios[4]
        val centerClass = classifications[4]

        // 1. Center confidence gate: never guess face identity from a glare-washed or dark-neutral center
        if (centerGlare > MAX_CENTER_GLARE) {
            return FaceIdentityMatch.AmbiguousCenter(
                reason = "Glare on center sticker — tilt the cube slightly.",
                nearestExisting = null,
                centerDeltaE = 99.0
            )
        }

        // Update transient lighting estimate from any bright low-chroma sticker on this face if none locked yet
        val effectiveShift = computeEffectiveWhiteShift(labTiles)
        val centerNorm = CieLab(centerRaw.l, centerRaw.a - effectiveShift.first, centerRaw.b - effectiveShift.second)

        // Reject muddy/dark achromatic non-cube centers while still allowing vivid nonstandard hues
        val isPlausibleCubeSticker = !centerClass.isUnknown ||
            centerNorm.chroma >= NONSTANDARD_MIN_CHROMA ||
            (centerNorm.l >= 62.0 && centerNorm.chroma <= 22.0)
        if (!isPlausibleCubeSticker) {
            return FaceIdentityMatch.AmbiguousCenter(
                reason = "Center color is unclear. Adjust the lighting or angle.",
                nearestExisting = null,
                centerDeltaE = 99.0
            )
        }

        // If user explicitly tapped a specific slot to rescan, compare against OTHER slots only
        val rescanId = rescanTargetId
        val activeOthers = records.values.filter { it.id != rescanId }

        if (rescanId == null && records.size >= 6) {
            // Check if it matches one of the 6 registered faces for clean UI feedback
            val nearest = findNearestRegistered(centerNorm, labTiles, effectiveShift, records.values)
            if (nearest != null) {
                return FaceIdentityMatch.AlreadyScanned(
                    existing = nearest.record,
                    centerDeltaE = nearest.centerDe,
                    matchedRotationQuarterTurns = nearest.bestRot,
                    matchingTileCount = nearest.bestMatchedTiles
                )
            }
            return FaceIdentityMatch.RegistryComplete
        }

        // Check against all active registered faces (excluding rescan target)
        val nearest = findNearestRegistered(centerNorm, labTiles, effectiveShift, activeOthers)
        if (nearest != null) {
            val de = nearest.centerDe
            val tilesMatched = nearest.bestMatchedTiles

            // Case A: Clear center match (CIEDE2000 < 11.5) -> definite duplicate!
            // Case B: Slight lighting shift (11.5 <= de < 17.5) AND >= 7/9 tiles match under some 90° rotation -> definite duplicate!
            if (de < DEFINITE_DUPLICATE_CENTER_DE ||
                (de < ROTATED_PATTERN_DUPLICATE_CENTER_DE && tilesMatched >= 7)
            ) {
                return FaceIdentityMatch.AlreadyScanned(
                    existing = nearest.record,
                    centerDeltaE = de,
                    matchedRotationQuarterTurns = nearest.bestRot,
                    matchingTileCount = tilesMatched
                )
            }

            // Case C: Ambiguous border zone (e.g., Red vs Orange in dim light) where center ΔE is close
            // AND the 9-tile pattern is NOT strongly distinct -> ask user to adjust angle/lighting rather than corrupting registry!
            if (de < CLEAR_NEW_CENTER_DE && tilesMatched >= 5) {
                return FaceIdentityMatch.AmbiguousCenter(
                    reason = "Center color is too close to an already scanned face. Adjust lighting or angle.",
                    nearestExisting = nearest.record,
                    centerDeltaE = de
                )
            }
        }

        // Ensure center itself is confident when standard palette matches (for nonstandard vivid hues, chroma gate applies)
        val minExistingDe = nearest?.centerDe ?: 99.0
        if (!centerClass.isConfident && centerClass.color != null && centerClass.margin < 2.2 && minExistingDe < 18.0) {
            return FaceIdentityMatch.AmbiguousCenter(
                reason = "Center color is unclear. Adjust the lighting or angle.",
                nearestExisting = nearest?.record,
                centerDeltaE = minExistingDe
            )
        }

        val targetSlot = rescanId ?: nextAvailableSlotId()
        if (targetSlot !in 0..5) return FaceIdentityMatch.RegistryComplete

        val confidence = when {
            minExistingDe >= 22.0 -> 0.98f
            minExistingDe >= 16.0 -> 0.88f
            else -> 0.76f
        }
        return FaceIdentityMatch.NewUniqueFace(
            targetSlotId = targetSlot,
            minDeltaEToExisting = minExistingDe,
            centerConfidence = confidence
        )
    }

    /**
     * Commits a newly captured (or rescanned) face into the persistent registry.
     */
    fun registerFace(
        slotId: Int,
        labTiles: List<CieLab>,
        provisionalColors: List<CubeColor?>,
        glareRatios: FloatArray,
        sharpnessScore: Double,
        nowMs: Long,
        topEdgeAngleRad: Double
    ): RegisteredFaceRecord {
        require(slotId in 0..5)
        require(labTiles.size == 9)

        val effectiveShift = computeEffectiveWhiteShift(labTiles)
        val centerRaw = labTiles[4]
        val centerNorm = CieLab(centerRaw.l, centerRaw.a - effectiveShift.first, centerRaw.b - effectiveShift.second)
        val displayArgb = labToDisplayArgb(centerNorm)

        val rec = RegisteredFaceRecord(
            id = slotId,
            centerLab = centerRaw,
            normalizedCenterLab = centerNorm,
            displayColor = provisionalColors[4],
            displayArgb = displayArgb,
            labTiles = labTiles.toList(),
            provisionalColors = provisionalColors.toList(),
            glareRatios = glareRatios.copyOf(),
            sharpnessScore = sharpnessScore,
            capturedAtMs = nowMs,
            cameraTopEdgeAngleRad = topEdgeAngleRad
        )
        records[slotId] = rec
        if (rescanTargetId == slotId) {
            rescanTargetId = null
        }
        recomputeAdaptiveWhitePoint()
        return rec
    }

    /**
     * Records a spatial adjacency relationship observed when two distinct faces are simultaneously
     * visible in the same camera frame (feeds directly into CubeStateReconstructor tie-breaking).
     */
    fun recordAdjacency(faceIdA: Int, faceIdB: Int, directionBFromA: RelativeFaceDirection, confidence: Float = 1.0f) {
        if (faceIdA == faceIdB) return
        val existingIdx = adjacencies.indexOfFirst {
            (it.faceIdA == faceIdA && it.faceIdB == faceIdB) ||
                (it.faceIdA == faceIdB && it.faceIdB == faceIdA)
        }
        if (existingIdx >= 0) {
            if (confidence > adjacencies[existingIdx].confidence) {
                adjacencies[existingIdx] = ObservedFaceAdjacency(faceIdA, faceIdB, directionBFromA, confidence)
            }
        } else {
            adjacencies.add(ObservedFaceAdjacency(faceIdA, faceIdB, directionBFromA, confidence))
        }
    }

    private fun nextAvailableSlotId(): Int {
        for (i in 0 until 6) {
            if (!records.containsKey(i)) return i
        }
        return -1
    }

    private data class NearestMatch(
        val record: RegisteredFaceRecord,
        val centerDe: Double,
        val bestRot: Int,
        val bestMatchedTiles: Int
    )

    private fun findNearestRegistered(
        candCenterNorm: CieLab,
        candRawTiles: List<CieLab>,
        candShift: Pair<Double, Double>,
        pool: Collection<RegisteredFaceRecord>
    ): NearestMatch? {
        if (pool.isEmpty()) return null
        val candNormTiles = candRawTiles.map { CieLab(it.l, it.a - candShift.first, it.b - candShift.second) }

        var best: NearestMatch? = null
        for (rec in pool) {
            val recCenterNorm = normalizeLab(rec.centerLab)
            val centerDe = CieLab.deltaE2000(candCenterNorm, recCenterNorm)
            val recNormTiles = rec.labTiles.map { normalizeLab(it) }

            // Check all 4 in-plane 90° rotations to recognize already-scanned faces from any angle!
            var bestRot = 0
            var bestMatched = 0
            for (rotIdx in ROT90_MAPS.indices) {
                val map = ROT90_MAPS[rotIdx]
                var matched = 0
                for (i in 0 until 9) {
                    val tileDe = CieLab.deltaE2000(candNormTiles[i], recNormTiles[map[i]])
                    if (tileDe < TILE_MATCH_DE) matched++
                }
                if (matched > bestMatched) {
                    bestMatched = matched
                    bestRot = rotIdx
                }
            }

            if (best == null || centerDe < best.centerDe) {
                best = NearestMatch(rec, centerDe, bestRot, bestMatched)
            }
        }
        return best
    }

    private fun computeEffectiveWhiteShift(candTiles: List<CieLab>): Pair<Double, Double> {
        if (hasWhiteEstimate) return whiteShiftA to whiteShiftB
        val whiteTile = candTiles
            .filter { it.l >= 64.0 && it.chroma <= 26.0 }
            .minByOrNull { (100.0 - it.l) * 1.3 + it.chroma * 1.8 }
            ?: return 0.0 to 0.0
        val sa = (whiteTile.a * 0.55).coerceIn(-20.0, 20.0)
        val sb = (whiteTile.b * 0.55).coerceIn(-20.0, 20.0)
        return sa to sb
    }

    private fun recomputeAdaptiveWhitePoint() {
        val allTiles = records.values.flatMap { it.labTiles }
        val whiteCandidate = allTiles
            .filter { it.l >= 64.0 && it.chroma <= 28.0 }
            .minByOrNull { (100.0 - it.l) * 1.4 + it.chroma * 1.8 }
        if (whiteCandidate != null) {
            whiteShiftA = (whiteCandidate.a * 0.60).coerceIn(-24.0, 24.0)
            whiteShiftB = (whiteCandidate.b * 0.60).coerceIn(-24.0, 24.0)
            hasWhiteEstimate = true
        } else {
            whiteShiftA = 0.0
            whiteShiftB = 0.0
            hasWhiteEstimate = false
        }
    }

    companion object {
        private const val MAX_CENTER_GLARE = 0.25f
        private const val DEFINITE_DUPLICATE_CENTER_DE = 11.5
        private const val ROTATED_PATTERN_DUPLICATE_CENTER_DE = 17.5
        private const val CLEAR_NEW_CENTER_DE = 13.5
        private const val TILE_MATCH_DE = 13.5
        private const val NONSTANDARD_MIN_CHROMA = 26.0

        private val ROT90_MAPS = arrayOf(
            intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8), // 0°
            intArrayOf(6, 3, 0, 7, 4, 1, 8, 5, 2), // 90° CW
            intArrayOf(8, 7, 6, 5, 4, 3, 2, 1, 0), // 180°
            intArrayOf(2, 5, 8, 1, 4, 7, 0, 3, 6)  // 270° CW
        )

        /**
         * Approximate CIELAB -> sRGB conversion for rendering exact observed center colors
         * on the 6-face progress strip (even for custom nonstandard cube color schemes).
         */
        internal fun labToDisplayArgb(lab: CieLab): Long {
            val fy = (lab.l + 16.0) / 116.0
            val fx = lab.a / 500.0 + fy
            val fz = fy - lab.b / 200.0

            fun invF(t: Double): Double {
                val t3 = t * t * t
                return if (t3 > 0.008856) t3 else (t - 16.0 / 116.0) / 7.787
            }

            val x = invF(fx) * 0.95047
            val y = invF(fy) * 1.00000
            val z = invF(fz) * 1.08883

            val rLin = 3.2406 * x - 1.5372 * y - 0.4986 * z
            val gLin = -0.9689 * x + 1.8758 * y + 0.0415 * z
            val bLin = 0.0557 * x - 0.2040 * y + 1.0570 * z

            fun gamma(u: Double): Int {
                val c = u.coerceIn(0.0, 1.0)
                val s = if (c <= 0.0031308) 12.92 * c else 1.055 * Math.pow(c, 1.0 / 2.4) - 0.055
                return (s * 255.0).toInt().coerceIn(0, 255)
            }

            val r = gamma(rLin)
            val g = gamma(gLin)
            val b = gamma(bLin)
            return (0xFFL shl 24) or (r.toLong() shl 16) or (g.toLong() shl 8) or b.toLong()
        }
    }
}
