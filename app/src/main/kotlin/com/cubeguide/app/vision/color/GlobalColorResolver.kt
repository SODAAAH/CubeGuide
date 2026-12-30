package com.cubeguide.app.vision.color

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import kotlin.math.abs

/**
 * Captured trimmed-median CIELAB observation for one cube face during guided scanning.
 */
data class FaceLabObservation(
    val face: Face,
    val labTiles: List<CieLab>,     // 9 tiles in row-major order (0..8)
    val glareRatios: FloatArray,    // 9 ratios (0..1) of specular-saturated pixels
    val sharpnessScore: Double
) {
    init {
        require(labTiles.size == 9)
        require(glareRatios.size == 9)
    }
}

/**
 * Scan-calibrated 6-color CIELAB profile persisted across the live AR session so the tracker
 * and move verifier classify stickers under the exact lighting and cube plastic palette scanned.
 */
data class CalibratedColorProfile(
    val centroids: Map<CubeColor, CieLab>,
    val whiteChromaShiftA: Double,
    val whiteChromaShiftB: Double
) {
    fun normalize(raw: CieLab): CieLab = CieLab(
        l = raw.l,
        a = raw.a - whiteChromaShiftA,
        b = raw.b - whiteChromaShiftB
    )

    fun classifySingle(raw: CieLab): Pair<CubeColor, Double> {
        val norm = normalize(raw)
        var bestColor = CubeColor.WHITE
        var bestDe = Double.POSITIVE_INFINITY
        var secondDe = Double.POSITIVE_INFINITY
        for ((color, centroid) in centroids) {
            val de = CieLab.deltaE2000(norm, centroid)
            if (de < bestDe) {
                secondDe = bestDe
                bestDe = de
                bestColor = color
            } else if (de < secondDe) {
                secondDe = de
            }
        }
        return bestColor to (secondDe - bestDe)
    }

    companion object {
        /**
         * Canonical sRGB-derived fallback centroids used only for provisional live preview
         * before all 6 faces have been scanned globally.
         */
        val DEFAULT_PROVISIONAL = CalibratedColorProfile(
            centroids = mapOf(
                CubeColor.WHITE to CieLab.fromRgb(245, 245, 245),
                CubeColor.YELLOW to CieLab.fromRgb(245, 210, 20),
                CubeColor.RED to CieLab.fromRgb(205, 30, 35),
                CubeColor.ORANGE to CieLab.fromRgb(245, 115, 20),
                CubeColor.GREEN to CieLab.fromRgb(20, 155, 65),
                CubeColor.BLUE to CieLab.fromRgb(25, 85, 215)
            ),
            whiteChromaShiftA = 0.0,
            whiteChromaShiftB = 0.0
        )
    }
}

data class GlobalColorResolutionResult(
    val cubeState: CubeState,
    val confidenceMargins: FloatArray,      // 54 margins Δm_i = ΔE00(2nd) - ΔE00(assigned)
    val assignedDeltaE: FloatArray,         // 54 absolute ΔE00 distances to assigned cluster
    val lowConfidenceIndices: List<Int>,    // tiles flagged for verification attention
    val minCenterSeparation: Double,        // minimum pairwise ΔE00 among the 6 centers
    val calibratedProfile: CalibratedColorProfile
)

/**
 * Tunable calibration parameters for out-of-distribution sticker color rejection.
 * Treated explicitly as calibration parameters rather than universal physical constants.
 */
data class ColorCalibrationConfig(
    val maxOutOfDistributionDeltaE: Double = 26.0,
    val minConfidenceMargin: Double = 4.5,
    val minWhiteLightness: Double = 60.0,
    val maxWhiteChroma: Double = 25.0,
    val minDarkLightnessFloor: Double = 20.0,
    val minMidNeutralChromaFloor: Double = 18.0
)

/**
 * Per-sticker perceptual classification result supporting explicit UNKNOWN rejection
 * when a sampled region falls outside valid Rubik's Cube sticker color distributions.
 */
data class StickerColorClassification(
    val color: CubeColor?, // null == UNKNOWN
    val deltaE: Double,
    val margin: Double,
    val isConfident: Boolean,
    val rejectionReason: String? = null
) {
    val isUnknown: Boolean get() = color == null
}

/**
 * Global 54-sticker CIELAB + CIEDE2000 + Center-Anchored Balanced Hungarian Color Resolver.
 *
 * Key properties:
 * - Never commits per-face classifications against static RGB thresholds.
 * - Normalizes warm-light illuminant bias using the brightest lowest-chroma center tile.
 * - Maps the 6 physical center tiles to canonical CubeColors via 6x6 Hungarian matching.
 * - Solves the global 48x48 balanced assignment (48 non-center stickers -> 6 colors x 8 slots)
 *   using exact Sharma-Wu-Dalal CIEDE2000 distances with 3 iterations of balanced centroid
 *   refinement while keeping the 6 center anchors fixed.
 * - Flags narrow-margin (Δm < 6.0) or high-distance (ΔE00 > 22.0) stickers as low-confidence.
 */
object GlobalColorResolver {

    const val MARGIN_LOW_CONFIDENCE_THRESHOLD = 6.0
    const val ABSOLUTE_DE_HIGH_THRESHOLD = 22.0
    const val MIN_CENTER_SEPARATION_THRESHOLD = 12.0

    fun resolveAll54(observations: Map<Face, FaceLabObservation>): GlobalColorResolutionResult {
        require(observations.size == 6) { "All 6 faces are required for global color resolution" }

        // Gather all 54 raw CIELAB values in canonical U,R,F,D,L,B order
        val raw54 = Array(54) { idx ->
            val face = Face.fromIndex(idx / 9)
            observations.getValue(face).labTiles[idx % 9]
        }

        // Step 1: Illuminant white-point chroma adaptation anchored on brightest lowest-chroma center
        val centerIndices = Face.ALL.map { it.centerIndex }
        val whiteCandidateCenter = centerIndices
            .map { raw54[it] }
            .minBy { lab -> (100.0 - lab.l) * 1.4 + lab.chroma * 1.8 }
        val shiftA = (whiteCandidateCenter.a * 0.65).coerceIn(-25.0, 25.0)
        val shiftB = (whiteCandidateCenter.b * 0.65).coerceIn(-25.0, 25.0)

        val norm54 = Array(54) { idx ->
            val raw = raw54[idx]
            CieLab(raw.l, raw.a - shiftA, raw.b - shiftB)
        }

        // Step 2: Assign the 6 distinct center stickers to canonical display CubeColor labels
        // via 6x6 Hungarian matching against reference palette so the 3D digital twin shows
        // intuitive colors (White/Yellow/Red/Orange/Green/Blue) regardless of how the user started.
        val centerLabs = Face.ALL.map { norm54[it.centerIndex] }
        val refColors = CubeColor.ALL
        val refCentroids = refColors.map { CalibratedColorProfile.DEFAULT_PROVISIONAL.centroids.getValue(it) }
        val centerCost = Array(6) { f ->
            DoubleArray(6) { c ->
                CieLab.deltaE2000(centerLabs[f], refCentroids[c])
            }
        }
        val centerColorMapping = HungarianSolver.solve(centerCost)
        val classToCubeColor = Array(6) { f -> refColors[centerColorMapping[f]] }

        // Compute minimum pairwise separation among the 6 centers
        var minCenterDe = Double.POSITIVE_INFINITY
        for (i in 0 until 6) {
            for (j in i + 1 until 6) {
                val de = CieLab.deltaE2000(centerLabs[i], centerLabs[j])
                if (de < minCenterDe) minCenterDe = de
            }
        }

        // Step 3: Build non-center index list (48 stickers)
        val nonCenterIndices = IntArray(48)
        var ptr = 0
        for (i in 0 until 54) {
            if (i % 9 != 4) nonCenterIndices[ptr++] = i
        }

        // Initialize centroids at the 6 fixed center anchors
        val centroids = Array(6) { f -> centerLabs[f] }
        var assignment48 = IntArray(48)

        // Step 4: 3 iterations of Center-Anchored Balanced k-Means using 48x48 Hungarian assignment
        val cost48 = Array(48) { DoubleArray(48) }
        repeat(3) {
            for (r in 0 until 48) {
                val lab = norm54[nonCenterIndices[r]]
                for (cls in 0 until 6) {
                    val de = CieLab.deltaE2000(lab, centroids[cls])
                    val baseCol = cls * 8
                    for (slot in 0 until 8) {
                        cost48[r][baseCol + slot] = de
                    }
                }
            }
            val rawAssign = HungarianSolver.solve(cost48)
            assignment48 = IntArray(48) { r -> rawAssign[r] / 8 }

            // Update class centroids using assigned stickers + weighted center anchor (weight = 3)
            for (cls in 0 until 6) {
                var sumL = centerLabs[cls].l * 3.0
                var sumA = centerLabs[cls].a * 3.0
                var sumB = centerLabs[cls].b * 3.0
                var count = 3.0
                for (r in 0 until 48) {
                    if (assignment48[r] == cls) {
                        val lab = norm54[nonCenterIndices[r]]
                        sumL += lab.l
                        sumA += lab.a
                        sumB += lab.b
                        count += 1.0
                    }
                }
                centroids[cls] = CieLab(sumL / count, sumA / count, sumB / count)
            }
        }

        // Step 5: Assemble 54-sticker CubeState and compute per-sticker Δm_i confidence margins
        val finalStickers = Array(54) { CubeColor.WHITE }
        val margins = FloatArray(54) { 100f }
        val assignedDe = FloatArray(54) { 0f }
        val lowConfidence = mutableListOf<Int>()

        for (f in 0 until 6) {
            val cIdx = Face.fromIndex(f).centerIndex
            finalStickers[cIdx] = classToCubeColor[f]
            margins[cIdx] = minCenterDe.toFloat()
            assignedDe[cIdx] = 0f
            if (minCenterDe < MIN_CENTER_SEPARATION_THRESHOLD) {
                lowConfidence.add(cIdx)
            }
        }

        for (r in 0 until 48) {
            val stickerIdx = nonCenterIndices[r]
            val assignedCls = assignment48[r]
            finalStickers[stickerIdx] = classToCubeColor[assignedCls]

            val lab = norm54[stickerIdx]
            val deAssigned = CieLab.deltaE2000(lab, centroids[assignedCls])
            var secondNearest = Double.POSITIVE_INFINITY
            for (cls in 0 until 6) {
                if (cls == assignedCls) continue
                val d = CieLab.deltaE2000(lab, centroids[cls])
                if (d < secondNearest) secondNearest = d
            }
            val margin = secondNearest - deAssigned
            margins[stickerIdx] = margin.toFloat()
            assignedDe[stickerIdx] = deAssigned.toFloat()

            val faceObs = observations.getValue(Face.fromIndex(stickerIdx / 9))
            val tileGlare = faceObs.glareRatios[stickerIdx % 9]
            if (margin < MARGIN_LOW_CONFIDENCE_THRESHOLD ||
                deAssigned > ABSOLUTE_DE_HIGH_THRESHOLD ||
                tileGlare > 0.28f
            ) {
                lowConfidence.add(stickerIdx)
            }
        }

        val profileMap = (0 until 6).associate { cls -> classToCubeColor[cls] to centroids[cls] }
        val calibratedProfile = CalibratedColorProfile(
            centroids = profileMap,
            whiteChromaShiftA = shiftA,
            whiteChromaShiftB = shiftB
        )

        return GlobalColorResolutionResult(
            cubeState = CubeState(finalStickers.toList()),
            confidenceMargins = margins,
            assignedDeltaE = assignedDe,
            lowConfidenceIndices = lowConfidence.sortedBy { margins[it] },
            minCenterSeparation = minCenterDe,
            calibratedProfile = calibratedProfile
        )
    }

    /**
     * Strict perceptual sticker classifier for live scanning with explicit UNKNOWN
     * out-of-distribution rejection. Never forces dark screens, gray walls, or muddy
     * background surfaces into one of the six cube colors.
     */
    fun classifyFaceWithConfidence(
        labTiles: List<CieLab>,
        profile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
        config: ColorCalibrationConfig = ColorCalibrationConfig()
    ): List<StickerColorClassification> {
        // Gentle per-face illuminant adaptation only when a genuine bright neutral (white) tile exists
        val whiteCandidate = labTiles
            .filter { it.l >= config.minWhiteLightness && it.chroma <= config.maxWhiteChroma + 6.0 }
            .minByOrNull { (100.0 - it.l) + it.chroma * 1.5 }
        val shiftA = if (whiteCandidate != null) (whiteCandidate.a * 0.45).coerceIn(-14.0, 14.0) else 0.0
        val shiftB = if (whiteCandidate != null) (whiteCandidate.b * 0.45).coerceIn(-14.0, 14.0) else 0.0

        return labTiles.map { raw ->
            val lab = CieLab(raw.l, raw.a - shiftA, raw.b - shiftB)

            // 1. Reject dark / black achromatic pixels (screens, shadows, black desks)
            if (lab.l < config.minDarkLightnessFloor && lab.chroma < config.minMidNeutralChromaFloor + 6.0) {
                return@map StickerColorClassification(
                    color = null,
                    deltaE = 99.0,
                    margin = 0.0,
                    isConfident = false,
                    rejectionReason = "Dark/black surface"
                )
            }

            // 2. Reject mid-tone neutral grays/browns/beiges (walls, wood desks, skin tones)
            if (lab.l < config.minWhiteLightness && lab.chroma < config.minMidNeutralChromaFloor) {
                return@map StickerColorClassification(
                    color = null,
                    deltaE = 99.0,
                    margin = 0.0,
                    isConfident = false,
                    rejectionReason = "Low-chroma neutral background"
                )
            }

            // 3. Score exact CIEDE2000 against all 6 reference cube colors
            var bestColor: CubeColor = CubeColor.WHITE
            var bestDe = Double.POSITIVE_INFINITY
            var secondDe = Double.POSITIVE_INFINITY

            for ((cubeColor, centroid) in profile.centroids) {
                // Prevent dark/low-lightness tiles from matching WHITE, and high-chroma tiles from matching WHITE
                if (cubeColor == CubeColor.WHITE &&
                    (lab.l < config.minWhiteLightness || lab.chroma > config.maxWhiteChroma)
                ) {
                    continue
                }
                val de = CieLab.deltaE2000(lab, centroid)
                if (de < bestDe) {
                    secondDe = bestDe
                    bestDe = de
                    bestColor = cubeColor
                } else if (de < secondDe) {
                    secondDe = de
                }
            }

            val margin = if (secondDe.isFinite()) (secondDe - bestDe) else 0.0
            if (!bestDe.isFinite() || bestDe > config.maxOutOfDistributionDeltaE) {
                return@map StickerColorClassification(
                    color = null,
                    deltaE = bestDe.coerceAtMost(99.0),
                    margin = margin,
                    isConfident = false,
                    rejectionReason = "Out-of-distribution color (ΔE00=${"%.1f".format(bestDe)})"
                )
            }

            val confident = margin >= config.minConfidenceMargin &&
                bestDe <= (config.maxOutOfDistributionDeltaE * 0.85)

            StickerColorClassification(
                color = bestColor,
                deltaE = bestDe,
                margin = margin,
                isConfident = confident,
                rejectionReason = if (confident) null else "Ambiguous color margin"
            )
        }
    }

    /**
     * Fast provisional classification returning nullable colors (null == UNKNOWN).
     */
    fun classifyFaceProvisional(
        labTiles: List<CieLab>,
        profile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
        config: ColorCalibrationConfig = ColorCalibrationConfig()
    ): List<CubeColor?> {
        return classifyFaceWithConfidence(labTiles, profile, config).map { it.color }
    }
}
