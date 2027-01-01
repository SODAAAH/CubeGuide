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
        val (color, _, margin) = classifySingleWithMetrics(raw)
        return color to margin
    }

    /** Returns (bestColor, bestDeltaE2000, marginToSecondBest). */
    fun classifySingleWithMetrics(raw: CieLab): Triple<CubeColor, Double, Double> {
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
        return Triple(bestColor, bestDe, secondDe - bestDe)
    }

    companion object {
        /**
         * Canonical sRGB-derived fallback centroids used only for provisional live preview
         * before all 6 faces have been scanned globally.
         * Lemon yellow + vivid orange keep bright stickerless orange from collapsing into yellow.
         */
        val DEFAULT_PROVISIONAL = CalibratedColorProfile(
            centroids = mapOf(
                CubeColor.WHITE to CieLab.fromRgb(245, 245, 245),
                CubeColor.YELLOW to CieLab.fromRgb(235, 228, 25),
                CubeColor.RED to CieLab.fromRgb(205, 30, 35),
                CubeColor.ORANGE to CieLab.fromRgb(255, 138, 35),
                CubeColor.GREEN to CieLab.fromRgb(20, 155, 65),
                CubeColor.BLUE to CieLab.fromRgb(25, 85, 215)
            ),
            whiteChromaShiftA = 0.0,
            whiteChromaShiftB = 0.0
        )
    }
}

data class UnorderedFaceLab(
    val identityId: Int,
    val labTiles: List<CieLab>,
    val glareRatios: FloatArray,
    val sharpnessScore: Double
) {
    init {
        require(labTiles.size == 9)
        require(glareRatios.size == 9)
    }
}

data class UnorderedClusterResult(
    val faceColorIds: List<IntArray>,          // 6 arrays of 9 sticker cluster IDs (0..5), center [4] == i
    val clusterDisplayColors: List<CubeColor>, // display CubeColor assigned to each cluster 0..5
    val faceMargins: List<FloatArray>,         // 6 arrays of 9 Δm_i confidence margins
    val faceAssignedDeltaE: List<FloatArray>,  // 6 arrays of 9 ΔE00 distances
    val minCenterSeparation: Double,
    val calibratedProfile: CalibratedColorProfile
)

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
        val ordered = Face.ALL.mapIndexed { idx, face ->
            val obs = observations.getValue(face)
            UnorderedFaceLab(
                identityId = idx,
                labTiles = obs.labTiles,
                glareRatios = obs.glareRatios,
                sharpnessScore = obs.sharpnessScore
            )
        }
        val clustered = clusterUnorderedFaces(ordered)
        val finalStickers = ArrayList<CubeColor>(54)
        val margins = FloatArray(54)
        val assignedDe = FloatArray(54)
        val lowConfidence = mutableListOf<Int>()

        for (f in 0 until 6) {
            val ids = clustered.faceColorIds[f]
            val fMargins = clustered.faceMargins[f]
            val fDe = clustered.faceAssignedDeltaE[f]
            val obs = observations.getValue(Face.fromIndex(f))
            for (t in 0 until 9) {
                val gIdx = f * 9 + t
                finalStickers.add(clustered.clusterDisplayColors[ids[t]])
                margins[gIdx] = fMargins[t]
                assignedDe[gIdx] = fDe[t]
                if (t == 4) {
                    if (clustered.minCenterSeparation < MIN_CENTER_SEPARATION_THRESHOLD) {
                        lowConfidence.add(gIdx)
                    }
                } else if (fMargins[t] < MARGIN_LOW_CONFIDENCE_THRESHOLD ||
                    fDe[t] > ABSOLUTE_DE_HIGH_THRESHOLD ||
                    obs.glareRatios[t] > 0.28f
                ) {
                    lowConfidence.add(gIdx)
                }
            }
        }

        return GlobalColorResolutionResult(
            cubeState = CubeState(finalStickers),
            confidenceMargins = margins,
            assignedDeltaE = assignedDe,
            lowConfidenceIndices = lowConfidence.sortedBy { margins[it] },
            minCenterSeparation = clustered.minCenterSeparation,
            calibratedProfile = clustered.calibratedProfile
        )
    }

    /**
     * Order-independent and rotation-invariant global 54-sticker CIELAB + CIEDE2000 balanced
     * Hungarian clustering. Anchors on the 6 physical center stickers in `faces` (regardless of
     * scan order, in-plane rotation, or nonstandard color scheme) so every face `i` gets exact
     * 9-tile cluster IDs (0..5) with exactly 9 stickers per cluster ID.
     */
    fun clusterUnorderedFaces(faces: List<UnorderedFaceLab>): UnorderedClusterResult {
        require(faces.size == 6) { "All 6 unique faces are required for global clustering" }

        val compensated54 = ArrayList<CieLab>(54)
        for (f in 0 until 6) {
            compensated54.addAll(
                com.cubeguide.app.vision.tracking.IlluminationCompensator.compensateFaceTiles(faces[f].labTiles)
            )
        }
        val raw54 = Array(54) { idx -> compensated54[idx] }

        // Step 1: Illuminant white-point chroma adaptation anchored on brightest lowest-chroma center
        val whiteCandidateCenter = (0 until 6)
            .map { raw54[it * 9 + 4] }
            .minBy { lab -> (100.0 - lab.l) * 1.4 + lab.chroma * 1.8 }
        val shiftA = (whiteCandidateCenter.a * 0.65).coerceIn(-25.0, 25.0)
        val shiftB = (whiteCandidateCenter.b * 0.65).coerceIn(-25.0, 25.0)

        val norm54 = Array(54) { idx ->
            val raw = raw54[idx]
            CieLab(raw.l, raw.a - shiftA, raw.b - shiftB)
        }

        // Step 2: Assign the 6 distinct center stickers to canonical display CubeColor labels
        val centerLabs = (0 until 6).map { norm54[it * 9 + 4] }
        val refColors = CubeColor.ALL
        val refCentroids = refColors.map { CalibratedColorProfile.DEFAULT_PROVISIONAL.centroids.getValue(it) }
        val centerCost = Array(6) { f ->
            DoubleArray(6) { c ->
                CieLab.deltaE2000(centerLabs[f], refCentroids[c])
            }
        }
        val centerColorMapping = HungarianSolver.solve(centerCost)
        val classToCubeColor = List(6) { f -> refColors[centerColorMapping[f]] }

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

        val faceColorIds = List(6) { IntArray(9) }
        val faceMargins = List(6) { FloatArray(9) }
        val faceAssignedDe = List(6) { FloatArray(9) }

        for (f in 0 until 6) {
            faceColorIds[f][4] = f
            faceMargins[f][4] = minCenterDe.toFloat()
            faceAssignedDe[f][4] = 0f
        }

        for (r in 0 until 48) {
            val gIdx = nonCenterIndices[r]
            val f = gIdx / 9
            val t = gIdx % 9
            val assignedCls = assignment48[r]
            faceColorIds[f][t] = assignedCls

            val lab = norm54[gIdx]
            val deAssigned = CieLab.deltaE2000(lab, centroids[assignedCls])
            var secondNearest = Double.POSITIVE_INFINITY
            for (cls in 0 until 6) {
                if (cls == assignedCls) continue
                val d = CieLab.deltaE2000(lab, centroids[cls])
                if (d < secondNearest) secondNearest = d
            }
            faceMargins[f][t] = (secondNearest - deAssigned).toFloat()
            faceAssignedDe[f][t] = deAssigned.toFloat()
        }

        val profileMap = (0 until 6).associate { cls -> classToCubeColor[cls] to centroids[cls] }
        val calibratedProfile = CalibratedColorProfile(
            centroids = profileMap,
            whiteChromaShiftA = shiftA,
            whiteChromaShiftB = shiftB
        )

        return UnorderedClusterResult(
            faceColorIds = faceColorIds,
            clusterDisplayColors = classToCubeColor,
            faceMargins = faceMargins,
            faceAssignedDeltaE = faceAssignedDe,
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
        val compensated = com.cubeguide.app.vision.tracking.IlluminationCompensator.compensateFaceTiles(labTiles)
        val chromaticCount = compensated.count { it.chroma >= 24.0 }
        val maxCompL = compensated.maxOfOrNull { it.l } ?: 0.0
        // Adaptive illuminant white-balance shift strictly anchored on low-chroma white tiles
        // (chroma <= 18.0 prevents tan skin tone / wood from acting as a white anchor!).
        val whiteAnchorFloor = if (chromaticCount >= 3) maxOf(55.0, maxCompL - 12.0) else config.minWhiteLightness
        val whiteCandidate = compensated
            .filter { it.l >= whiteAnchorFloor && it.chroma <= 18.0 }
            .minByOrNull { (100.0 - it.l) + it.chroma * 1.5 }
        val wbGain = if (chromaticCount >= 2) 0.60 else 0.45
        val shiftA = if (whiteCandidate != null) (whiteCandidate.a * wbGain).coerceIn(-18.0, 18.0) else 0.0
        val shiftB = if (whiteCandidate != null) (whiteCandidate.b * wbGain).coerceIn(-18.0, 18.0) else 0.0
        val rawBrightLowChromaExists = compensated.any { it.l >= 55.0 && it.chroma <= 16.0 }
        val effectiveWhiteMinL = if (chromaticCount >= 3 && rawBrightLowChromaExists) 55.0 else config.minWhiteLightness

        return compensated.map { raw ->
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
            if (lab.l < effectiveWhiteMinL && lab.chroma < config.minMidNeutralChromaFloor) {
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
                // Prevent dark/low-lightness tiles AND tan skin/wood from matching WHITE
                val maxChromaForWhite = if (lab.l < config.minWhiteLightness) 16.0 else config.maxWhiteChroma
                if (cubeColor == CubeColor.WHITE &&
                    (lab.l < effectiveWhiteMinL || lab.chroma > maxChromaForWhite)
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
            val isVividSpeedcubeSticker = lab.chroma >= 42.0 && lab.l in 30.0..87.5
            val effectiveMaxDe = if (isVividSpeedcubeSticker) {
                config.maxOutOfDistributionDeltaE + 6.0
            } else {
                config.maxOutOfDistributionDeltaE
            }
            if (!bestDe.isFinite() || bestDe > effectiveMaxDe) {
                return@map StickerColorClassification(
                    color = null,
                    deltaE = bestDe.coerceAtMost(99.0),
                    margin = margin,
                    isConfident = false,
                    rejectionReason = "Out-of-distribution color (ΔE00=${"%.1f".format(bestDe)})"
                )
            }

            val confident = if (isVividSpeedcubeSticker) {
                margin >= 2.2 || lab.chroma >= 52.0
            } else {
                margin >= config.minConfidenceMargin &&
                    bestDe <= (config.maxOutOfDistributionDeltaE * 0.85)
            }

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
