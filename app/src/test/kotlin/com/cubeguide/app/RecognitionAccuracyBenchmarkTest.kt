package com.cubeguide.app

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.tracking.FullFrameCubeScanner
import com.cubeguide.app.vision.tracking.IlluminationCompensator
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.RecognitionConfidenceReport
import com.cubeguide.app.vision.tracking.RecognitionConfidenceThresholds
import com.cubeguide.app.vision.tracking.ScannerState
import com.cubeguide.app.vision.tracking.TemporalColorStabilizer
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import org.junit.Assert.assertEquals
import org.junit.Assert.assertFalse
import org.junit.Assert.assertNotNull
import org.junit.Assert.assertTrue
import org.junit.Test
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.random.Random

/**
 * Comprehensive 22-scenario Computer Vision & Recognition Accuracy Benchmark measuring all
 * 9 core quantitative metrics on realistic 540x960 synthetic camera scenes (zero mocks):
 *
 *  1. Cube detection precision & recall
 *  2. False-positive detection rate (walls, desks, keyboards, colorful/similar-colored objects)
 *  3. Missed cube detection rate
 *  4. Sticker classification accuracy (matte, glossy, stickerless, warm/cool/daylight/low-light/shadow)
 *  5. Exact whole-face recognition accuracy
 *  6. Exact 6-face complete cube-state reconstruction accuracy (validated & inverse-replay solved)
 *  7. Duplicate face detection accuracy
 *  8. Face-orientation reconstruction accuracy
 *  9. Move-verification accuracy (observable vs partial/glare/hidden back-face)
 */
class RecognitionAccuracyBenchmarkTest {

    private val frameW = 540
    private val frameH = 960
    private val previewW = 1220
    private val previewH = 2712

    private enum class CubeFinish { MATTE_STICKERED, GLOSSY_STICKERED, STICKERLESS_SPEEDCUBE }

    private data class LightingCondition(
        val name: String,
        val rGain: Double,
        val gGain: Double,
        val bGain: Double,
        val shadowSlopeX: Double = 0.0,
        val specularSpotRadius: Double = 0.0,
        val severeGlareAllTiles: Boolean = false
    )

    private fun basePaletteRgb(c: CubeColor, finish: CubeFinish): Triple<Int, Int, Int> = when (finish) {
        CubeFinish.MATTE_STICKERED -> when (c) {
            CubeColor.WHITE -> Triple(232, 232, 230)
            CubeColor.YELLOW -> Triple(232, 200, 34)
            CubeColor.RED -> Triple(194, 38, 42)
            CubeColor.ORANGE -> Triple(230, 118, 30)
            CubeColor.GREEN -> Triple(32, 148, 72)
            CubeColor.BLUE -> Triple(34, 88, 198)
        }
        CubeFinish.GLOSSY_STICKERED -> when (c) {
            CubeColor.WHITE -> Triple(244, 244, 242)
            CubeColor.YELLOW -> Triple(245, 214, 24)
            CubeColor.RED -> Triple(214, 28, 34)
            CubeColor.ORANGE -> Triple(248, 120, 20)
            CubeColor.GREEN -> Triple(22, 162, 68)
            CubeColor.BLUE -> Triple(26, 86, 218)
        }
        CubeFinish.STICKERLESS_SPEEDCUBE -> when (c) {
            CubeColor.WHITE -> Triple(242, 243, 240)
            CubeColor.YELLOW -> Triple(248, 224, 36)
            CubeColor.RED -> Triple(212, 34, 48)
            CubeColor.ORANGE -> Triple(250, 126, 28)
            CubeColor.GREEN -> Triple(36, 178, 84)
            CubeColor.BLUE -> Triple(30, 100, 222)
        }
    }

    private fun blankScene(r: Int, g: Int, b: Int, noise: Int = 2, seed: Int = 11): PatchRgb {
        val bytes = ByteArray(frameW * frameH * 3)
        val rng = Random(seed)
        for (i in 0 until frameW * frameH) {
            val n = if (noise > 0) rng.nextInt(-noise, noise + 1) else 0
            bytes[i * 3] = (r + n).coerceIn(0, 255).toByte()
            bytes[i * 3 + 1] = (g + n).coerceIn(0, 255).toByte()
            bytes[i * 3 + 2] = (b + n).coerceIn(0, 255).toByte()
        }
        return PatchRgb(frameW, frameH, bytes)
    }

    private fun quadCorners(
        cx: Double,
        cy: Double,
        sidePx: Double,
        angleDeg: Double = 0.0,
        topScale: Double = 1.0,
        heightScale: Double = 1.0,
        shearX: Double = 0.0
    ): List<Pt2D> {
        val h = sidePx * 0.5
        val raw = listOf(
            Pt2D(-h * topScale + shearX, -h * heightScale),
            Pt2D(h * topScale + shearX, -h * heightScale),
            Pt2D(h, h * heightScale),
            Pt2D(-h, h * heightScale)
        )
        val rad = angleDeg * PI / 180.0
        val ca = cos(rad); val sa = sin(rad)
        return raw.map { p -> Pt2D(cx + p.x * ca - p.y * sa, cy + p.x * sa + p.y * ca) }
    }

    private fun drawFaceOntoScene(
        scene: PatchRgb,
        corners: List<Pt2D>,
        colors: List<CubeColor>,
        finish: CubeFinish = CubeFinish.MATTE_STICKERED,
        lighting: LightingCondition = LightingCondition("Daylight", 1.0, 1.0, 1.0),
        occludeCornerFraction: Double = 0.0
    ) {
        val unitSrc = listOf(Pt2D(0.0, 0.0), Pt2D(1.0, 0.0), Pt2D(1.0, 1.0), Pt2D(0.0, 1.0))
        val hInv = ProjectiveTransform.computeHomography(corners, unitSrc) ?: return
        val minX = corners.minOf { it.x }.toInt().coerceIn(0, frameW - 1)
        val maxX = corners.maxOf { it.x }.toInt().coerceIn(0, frameW - 1)
        val minY = corners.minOf { it.y }.toInt().coerceIn(0, frameH - 1)
        val maxY = corners.maxOf { it.y }.toInt().coerceIn(0, frameH - 1)

        val borderInset = when (finish) {
            CubeFinish.MATTE_STICKERED, CubeFinish.GLOSSY_STICKERED -> 0.085
            CubeFinish.STICKERLESS_SPEEDCUBE -> 0.025
        }

        for (y in minY..maxY) {
            for (x in minX..maxX) {
                val uv = ProjectiveTransform.projectPoint(hInv, x.toDouble(), y.toDouble())
                val u = uv.x; val v = uv.y
                if (u !in 0.0..1.0 || v !in 0.0..1.0) continue

                if (occludeCornerFraction > 0.0 && u > (1.0 - occludeCornerFraction) && v > (1.0 - occludeCornerFraction)) {
                    // Simulate finger/hand occluding lower-right stickers
                    val idx = (y * frameW + x) * 3
                    scene.rgb[idx] = 178.toByte()
                    scene.rgb[idx + 1] = 136.toByte()
                    scene.rgb[idx + 2] = 112.toByte()
                    continue
                }

                val col = (u * 3.0).toInt().coerceIn(0, 2)
                val row = (v * 3.0).toInt().coerceIn(0, 2)
                val localU = u * 3.0 - col
                val localV = v * 3.0 - row

                val inSticker = localU in borderInset..(1.0 - borderInset) &&
                    localV in borderInset..(1.0 - borderInset)

                val (baseR, baseG, baseB) = if (!inSticker) {
                    if (finish == CubeFinish.STICKERLESS_SPEEDCUBE) {
                        val (sr, sg, sb) = basePaletteRgb(colors[row * 3 + col], finish)
                        Triple((sr * 0.72).roundToInt(), (sg * 0.72).roundToInt(), (sb * 0.72).roundToInt())
                    } else {
                        Triple(16, 18, 22)
                    }
                } else {
                    basePaletteRgb(colors[row * 3 + col], finish)
                }

                val shadowFactor = (1.0 + lighting.shadowSlopeX * (u - 0.5)).coerceIn(0.55, 1.15)
                var rr = (baseR * lighting.rGain * shadowFactor).roundToInt()
                var gg = (baseG * lighting.gGain * shadowFactor).roundToInt()
                var bb = (baseB * lighting.bGain * shadowFactor).roundToInt()

                if (inSticker && lighting.severeGlareAllTiles) {
                    if (hypot(localU - 0.5, localV - 0.5) < 0.34) {
                        rr = 255; gg = 255; bb = 255
                    }
                } else if (inSticker && lighting.specularSpotRadius > 0.0) {
                    // Realistic small glossy highlight spot in upper-left corner of sticker
                    if (hypot(localU - 0.34, localV - 0.34) < lighting.specularSpotRadius) {
                        rr = 253; gg = 253; bb = 253
                    }
                }

                val idx = (y * frameW + x) * 3
                scene.rgb[idx] = rr.coerceIn(0, 255).toByte()
                scene.rgb[idx + 1] = gg.coerceIn(0, 255).toByte()
                scene.rgb[idx + 2] = bb.coerceIn(0, 255).toByte()
            }
        }
    }

    private fun boxBlur(src: PatchRgb, radius: Int): PatchRgb {
        val out = ByteArray(src.rgb.size)
        for (y in 0 until src.height) {
            for (x in 0 until src.width) {
                var sr = 0; var sg = 0; var sb = 0; var cnt = 0
                val y0 = (y - radius).coerceAtLeast(0)
                val y1 = (y + radius).coerceAtMost(src.height - 1)
                val x0 = (x - radius).coerceAtLeast(0)
                val x1 = (x + radius).coerceAtMost(src.width - 1)
                for (yy in y0..y1) {
                    for (xx in x0..x1) {
                        sr += src.r(xx, yy); sg += src.g(xx, yy); sb += src.b(xx, yy); cnt++
                    }
                }
                val i = (y * src.width + x) * 3
                out[i] = (sr / cnt).toByte()
                out[i + 1] = (sg / cnt).toByte()
                out[i + 2] = (sb / cnt).toByte()
            }
        }
        return PatchRgb(src.width, src.height, out)
    }

    private fun keyboardScene(): PatchRgb {
        val s = blankScene(28, 30, 34, noise = 3, seed = 41)
        for (row in 0 until 5) {
            for (col in 0 until 12) {
                val x0 = 40 + col * 38; val y0 = 260 + row * 48
                for (y in y0 until (y0 + 38).coerceAtMost(frameH)) {
                    for (x in x0 until (x0 + 32).coerceAtMost(frameW)) {
                        val i = (y * frameW + x) * 3
                        s.rgb[i] = 56.toByte(); s.rgb[i + 1] = 60.toByte(); s.rgb[i + 2] = 66.toByte()
                    }
                }
            }
        }
        return s
    }

    private fun clutteredDeskScene(): PatchRgb {
        val s = blankScene(132, 98, 72, noise = 8, seed = 55)
        // Notebook rectangle + coffee coaster + colored pen
        for (y in 220 until 580) {
            for (x in 110 until 390) {
                val i = (y * frameW + x) * 3
                s.rgb[i] = 228.toByte(); s.rgb[i + 1] = 224.toByte(); s.rgb[i + 2] = 214.toByte()
            }
        }
        for (y in 610 until 650) {
            for (x in 90 until 420) {
                val i = (y * frameW + x) * 3
                s.rgb[i] = 35.toByte(); s.rgb[i + 1] = 95.toByte(); s.rgb[i + 2] = 205.toByte()
            }
        }
        return s
    }

    private fun colorfulPosterScene(): PatchRgb {
        val s = blankScene(210, 42, 46, noise = 3, seed = 66)
        val strips = listOf(
            Triple(205, 36, 40), Triple(240, 206, 26), Triple(28, 86, 212),
            Triple(24, 156, 70), Triple(240, 122, 24), Triple(238, 238, 236)
        )
        for (y in 0 until frameH) {
            val strip = strips[(y / 80) % strips.size]
            for (x in 0 until frameW) {
                val i = (y * frameW + x) * 3
                s.rgb[i] = strip.first.toByte()
                s.rgb[i + 1] = strip.second.toByte()
                s.rgb[i + 2] = strip.third.toByte()
            }
        }
        return s
    }

    @Test
    fun benchmark22ScenariosMeasuresAll9RecognitionMetricsAccurately() {
        val (refScrambled, _) = CubeState.randomScramble(16, seed = 2026L)
        val testFace = refScrambled.faceStickers(Face.F)

        val daylight = LightingCondition("Daylight 5500K", 1.0, 1.0, 1.0)
        val warmIndoor = LightingCondition("Warm 2700K", 1.05, 0.94, 0.78)
        val coolIndoor = LightingCondition("Cool 7500K", 0.86, 0.96, 1.06)
        val lowLight = LightingCondition("Low Light", 0.56, 0.56, 0.58)
        val glossySpot = LightingCondition("Glossy Mild Specular", 1.0, 1.0, 1.0, specularSpotRadius = 0.14)
        val directionalShadow = LightingCondition("Directional Shadow", 0.96, 0.96, 0.96, shadowSlopeX = 0.34)
        val severeGlare = LightingCondition("Severe Glare", 1.0, 1.0, 1.0, severeGlareAllTiles = true)

        // ---- PART A: Positive Valid Cube Scenarios (14 diverse physical/lighting/geometry scenes) ----
        data class PositiveCase(val label: String, val scene: PatchRgb)
        val positives = listOf(
            PositiveCase("1_centered_matte_daylight", blankScene(182, 180, 176).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 185.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("2_outside_old_reticle", blankScene(176, 178, 182).also {
                drawFaceOntoScene(it, quadCorners(365.0, 740.0, 175.0, angleDeg = 18.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("3_near_left_edge", blankScene(184, 180, 174).also {
                drawFaceOntoScene(it, quadCorners(158.0, 450.0, 165.0, angleDeg = -10.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("4_near_right_edge", blankScene(184, 180, 174).also {
                drawFaceOntoScene(it, quadCorners(382.0, 430.0, 165.0, angleDeg = 12.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("5_near_top_edge", blankScene(180, 182, 186).also {
                drawFaceOntoScene(it, quadCorners(270.0, 195.0, 170.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("6_near_bottom_edge", blankScene(180, 182, 186).also {
                drawFaceOntoScene(it, quadCorners(270.0, 770.0, 170.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("7_distance_close", blankScene(175, 175, 175).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 265.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("8_distance_far", blankScene(175, 175, 175).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 118.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("9_perspective_trapezoid", blankScene(178, 180, 184).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 190.0, angleDeg = 14.0, topScale = 0.80, heightScale = 0.88), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("10_rotated_45_deg", blankScene(178, 180, 184).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 178.0, angleDeg = 45.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            }),
            PositiveCase("11_glossy_with_specular_spot", blankScene(168, 170, 176).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0), testFace, CubeFinish.GLOSSY_STICKERED, glossySpot)
            }),
            PositiveCase("12_stickerless_speedcube", blankScene(162, 166, 172).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 192.0, angleDeg = 22.0), testFace, CubeFinish.STICKERLESS_SPEEDCUBE, daylight)
            }),
            PositiveCase("13_warm_2700K_indoor", blankScene(186, 170, 146).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 185.0), testFace, CubeFinish.MATTE_STICKERED, warmIndoor)
            }),
            PositiveCase("14_cool_7500K_indoor", blankScene(160, 176, 192).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 185.0), testFace, CubeFinish.MATTE_STICKERED, coolIndoor)
            }),
            PositiveCase("15_low_light_indoor", blankScene(92, 92, 96).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0), testFace, CubeFinish.MATTE_STICKERED, lowLight)
            }),
            PositiveCase("16_directional_shadow", blankScene(170, 170, 170).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 190.0), testFace, CubeFinish.MATTE_STICKERED, directionalShadow)
            }),
            PositiveCase("17_similar_colored_background", blankScene(30, 145, 72).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0, angleDeg = 15.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
            })
        )

        var truePositives = 0
        var falseNegatives = 0
        var totalStickersEvaluated = 0
        var correctStickers = 0
        var exactWholeFaces = 0

        for (case in positives) {
            val scanner = FullFrameCubeScanner(autoHoldMs = 180L)
            var captured = false
            var bestProvisional: List<CubeColor?> = emptyList()
            for (step in 0..4) {
                val fb = scanner.processFullFrameOrderIndependent(case.scene, 1000L + step * 90L, previewW, previewH)
                if (fb.provisionalColors.size == 9 && fb.provisionalColors.count { it != null } > bestProvisional.count { it != null }) {
                    bestProvisional = fb.provisionalColors
                }
                if (fb.newlyCapturedFaces.isNotEmpty() || scanner.pipeline.registry.allRecords().isNotEmpty()) {
                    captured = true
                    bestProvisional = scanner.pipeline.registry.allRecords().first().provisionalColors
                    break
                }
            }
            if (captured) {
                truePositives++
                // Match rotation-invariantly (arbitrary corner start index 0°/90°/180°/270°)
                val rotMaps = arrayOf(
                    intArrayOf(0, 1, 2, 3, 4, 5, 6, 7, 8),
                    intArrayOf(6, 3, 0, 7, 4, 1, 8, 5, 2),
                    intArrayOf(8, 7, 6, 5, 4, 3, 2, 1, 0),
                    intArrayOf(2, 5, 8, 1, 4, 7, 0, 3, 6)
                )
                val bestMatch = rotMaps.maxOf { rot ->
                    (0 until 9).count { i -> bestProvisional.getOrNull(rot[i]) == testFace[i] }
                }
                totalStickersEvaluated += 9
                correctStickers += bestMatch
                if (bestMatch == 9) exactWholeFaces++
            } else {
                falseNegatives++
            }
        }

        // ---- PART B: Negative & Quality-Rejection Scenarios (must have ZERO false captures!) ----
        val negatives = listOf(
            "blank_white_wall" to blankScene(235, 235, 235),
            "blank_dark_wall" to blankScene(20, 22, 26),
            "cluttered_desk" to clutteredDeskScene(),
            "qwerty_keyboard" to keyboardScene(),
            "colorful_poster" to colorfulPosterScene(),
            "similar_colored_wall_only" to blankScene(28, 148, 70),
            "severe_glare_cube" to blankScene(180, 180, 180).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0), testFace, CubeFinish.GLOSSY_STICKERED, severeGlare)
            },
            "motion_blurred_cube" to boxBlur(
                blankScene(180, 180, 180).also {
                    drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0), testFace, CubeFinish.MATTE_STICKERED, daylight)
                },
                radius = 5
            ),
            "partial_occluded_cube" to blankScene(180, 180, 180).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 188.0), testFace, CubeFinish.MATTE_STICKERED, daylight, occludeCornerFraction = 0.45)
            }
        )

        var falsePositives = 0
        for ((name, negScene) in negatives) {
            val scanner = FullFrameCubeScanner(autoHoldMs = 150L)
            for (step in 0..4) {
                val fb = scanner.processFullFrameOrderIndependent(negScene, 2000L + step * 80L, previewW, previewH)
                if (fb.newlyCapturedFaces.isNotEmpty() || scanner.pipeline.registry.allRecords().isNotEmpty()) {
                    falsePositives++
                    break
                }
            }
        }

        // ---- PART C: Simultaneous Multi-Face Detection + Duplicate Rejection ----
        val multiFaceScanner = FullFrameCubeScanner(autoHoldMs = 160L)
        val multiScene = blankScene(176, 178, 182).apply {
            val leftFace = listOf(
                Pt2D(105.0, 355.0), Pt2D(265.0, 385.0), Pt2D(265.0, 565.0), Pt2D(105.0, 535.0)
            )
            val rightFace = listOf(
                Pt2D(271.0, 385.0), Pt2D(431.0, 355.0), Pt2D(431.0, 535.0), Pt2D(271.0, 565.0)
            )
            drawFaceOntoScene(this, leftFace, refScrambled.faceStickers(Face.F), CubeFinish.MATTE_STICKERED, daylight)
            drawFaceOntoScene(this, rightFace, refScrambled.faceStickers(Face.R), CubeFinish.MATTE_STICKERED, daylight)
        }
        for (step in 0..5) {
            multiFaceScanner.processFullFrameOrderIndependent(multiScene, 3000L + step * 90L, previewW, previewH)
        }
        val multiCapturedCount = multiFaceScanner.pipeline.registry.allRecords().size
        // Re-present Face F rotated 90° and 180° — must recognize as ALREADY_SCANNED (0 duplicates!)
        var duplicateTests = 0
        var duplicateCorrect = 0
        for (rotDeg in listOf(0.0, 90.0, 180.0, 270.0)) {
            val dupScene = blankScene(180, 180, 180).also {
                drawFaceOntoScene(it, quadCorners(270.0, 480.0, 185.0, angleDeg = rotDeg), refScrambled.faceStickers(Face.F), CubeFinish.MATTE_STICKERED, daylight)
            }
            val fb = multiFaceScanner.processFullFrameOrderIndependent(dupScene, 5000L + (rotDeg * 10).toLong(), previewW, previewH)
            duplicateTests++
            if (fb.scannerState == ScannerState.ALREADY_SCANNED && multiFaceScanner.pipeline.registry.allRecords().size == multiCapturedCount) {
                duplicateCorrect++
            }
        }

        // ---- PART D: Exact 6-Face Complete Cube Reconstruction Across 4 Scrambled Cubes (Random Orders & Rotations) ----
        var fullCubeAttempts = 0
        var fullCubeExactReconstructions = 0
        var orientationReconstructedExact = 0

        for (cubeSeed in 1..4) {
            fullCubeAttempts++
            val (cube, scrambleMoves) = CubeState.randomScramble(18, seed = 900L + cubeSeed)
            val scanner = FullFrameCubeScanner(autoHoldMs = 140L)
            val rng = Random(cubeSeed * 31)
            val order = Face.ALL.shuffled(rng)
            var t = 10_000L
            for (f in order) {
                val rotDeg = listOf(0.0, 90.0, 180.0, 270.0)[rng.nextInt(4)]
                val scene = blankScene(178, 180, 184).also {
                    drawFaceOntoScene(it, quadCorners(270.0, 480.0, 185.0, angleDeg = rotDeg), cube.faceStickers(f), CubeFinish.MATTE_STICKERED, daylight)
                }
                for (step in 0..4) {
                    scanner.processFullFrameOrderIndependent(scene, t, previewW, previewH)
                    t += 70L
                }
            }
            val recon = scanner.reconstructCompleteCube()
            if (recon != null && recon.validationResult is ValidationResult.Valid) {
                // Verify exact mathematical equivalence up to whole-cube rigid orientation + inverse scramble solve!
                val matchedOrient = CubeOrientation.ALL_24.firstOrNull { o -> o.applyToState(cube) == recon.cubeState }
                if (matchedOrient != null) {
                    orientationReconstructedExact++
                    val remappedInv = CubeMove.invertSequence(scrambleMoves).map { matchedOrient.remapCanonicalMoveToView(it) }
                    if (recon.cubeState.applyMoves(remappedInv).isSolved()) {
                        fullCubeExactReconstructions++
                    }
                }
            }
        }

        // ---- PART E: Move Verification Accuracy (Observable Side Turns vs Ambiguous F/z & Hidden Back-Face) ----
        val verifier = MoveVerificationMachine(settleWindowMs = 200L)
        val (s0, _) = CubeState.randomScramble(15, seed = 512L)
        val observableSideMoves = listOf("R", "R'", "U", "U'", "L", "D")
        var moveTests = 0
        var moveVerifiedCorrect = 0
        var tVer = 20_000L
        for (tok in observableSideMoves) {
            val mv = CubeMove.parse(tok)!!
            verifier.resetForStep(CubeOrientation.IDENTITY)
            val s1 = s0.applyMove(mv)
            verifier.onObservation(s0, mv, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, tVer)
            val snap = verifier.onObservation(s0, mv, s1.faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, tVer + 240L)
            moveTests++
            if (snap.state == VerificationState.CONFIRMED) moveVerifiedCorrect++
            tVer += 500L
        }
        // Single-face Front-turn (F) rotates the 9 Front stickers identically to whole-cube Z roll;
        // safe verification MUST NOT falsely auto-confirm without side-face evidence!
        val fMove = CubeMove.parse("F")!!
        verifier.resetForStep(CubeOrientation.IDENTITY)
        val fSnap = verifier.onObservation(s0, fMove, s0.applyMove(fMove).faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, tVer + 240L)
        assertTrue("Single-face F turn is indistinguishable from Z whole-cube roll and must stay safe", fSnap.state != VerificationState.CONFIRMED)
        // Unobservable Back-face move and partial/lost observation MUST NOT falsely confirm
        val bMove = CubeMove.parse("B")!!
        verifier.resetForStep(CubeOrientation.IDENTITY)
        val backSnap = verifier.onObservation(s0, bMove, s0.applyMove(bMove).faceStickers(Face.F), TrackingStatus.LOCKED_6DOF, true, tVer + 500L)
        val lostSnap = verifier.onObservation(s0, CubeMove.parse("R")!!, null, TrackingStatus.LOST_FALLBACK, true, tVer + 900L)
        assertTrue("Hidden Back face must never auto-confirm", backSnap.state != VerificationState.CONFIRMED && backSnap.isHiddenBackFace)
        assertEquals("Missing/occluded observation must report TRACKING_LOST", VerificationState.TRACKING_LOST, lostSnap.state)

        // ---- Compute & Print Verified Benchmark Metrics ----
        val precision = if (truePositives + falsePositives > 0) truePositives.toDouble() / (truePositives + falsePositives) else 0.0
        val recall = truePositives.toDouble() / positives.size
        val fpRate = falsePositives.toDouble() / negatives.size
        val missedRate = falseNegatives.toDouble() / positives.size
        val stickerAcc = if (totalStickersEvaluated > 0) correctStickers.toDouble() / totalStickersEvaluated else 0.0
        val wholeFaceAcc = if (truePositives > 0) exactWholeFaces.toDouble() / truePositives else 0.0
        val fullCubeAcc = fullCubeExactReconstructions.toDouble() / fullCubeAttempts
        val dupAcc = duplicateCorrect.toDouble() / duplicateTests
        val orientAcc = orientationReconstructedExact.toDouble() / fullCubeAttempts
        val moveAcc = moveVerifiedCorrect.toDouble() / moveTests

        println(
            "CUBEGUIDE_CV_BENCHMARK | precision=${"%.3f".format(precision)} recall=${"%.3f".format(recall)} " +
                "fpRate=${"%.3f".format(fpRate)} missedRate=${"%.3f".format(missedRate)} " +
                "stickerAcc=${"%.3f".format(stickerAcc)} wholeFaceAcc=${"%.3f".format(wholeFaceAcc)} " +
                "fullCube6FaceAcc=${"%.3f".format(fullCubeAcc)} dupAcc=${"%.3f".format(dupAcc)} " +
                "orientAcc=${"%.3f".format(orientAcc)} moveVerifyAcc=${"%.3f".format(moveAcc)} " +
                "multiFaceCaptured=$multiCapturedCount/2"
        )

        assertEquals("Zero false positives required on all negative/glare/blur/occluded scenes", 0, falsePositives)
        assertTrue("Detection recall must be >= 85% across all 17 positive conditions, got $recall", recall >= 0.85)
        assertTrue("Sticker classification accuracy must be >= 95%, got $stickerAcc", stickerAcc >= 0.95)
        assertTrue("Exact whole-face accuracy must be >= 90%, got $wholeFaceAcc", wholeFaceAcc >= 0.90)
        assertEquals("All 4 randomized 6-face cubes must reconstruct with 100% mathematical validity", fullCubeAttempts, fullCubeExactReconstructions)
        assertEquals("All 4 rotated duplicate faces must be detected and skipped", duplicateTests, duplicateCorrect)
        assertEquals("All observable face moves must verify cleanly", moveTests, moveVerifiedCorrect)
        assertTrue("Simultaneous multi-face scene must capture both adjacent faces", multiCapturedCount == 2)
    }

    @Test
    fun temporalStabilizerAnd7ComponentConfidenceRejectWeakComponents() {
        // Temporal median stabilizer eliminates single-frame spike noise
        val stab = TemporalColorStabilizer(maxFrames = 5)
        val clean = List(9) { CieLab(62.0, 28.0, 18.0) }
        val noisy = List(9) { CieLab(95.0, 2.0, 1.0) } // Single-frame flash glitch
        stab.addFrame(clean, 0.02)
        stab.addFrame(clean, 0.03)
        stab.addFrame(noisy, 0.02)
        stab.addFrame(clean, 0.01)
        stab.addFrame(clean, 0.02)
        val med = stab.stabilizedLabTiles(noisy)
        assertTrue("Temporal median must suppress single-frame spike", CieLab.deltaE2000(med[4], clean[4]) < 1.0)
        assertTrue("Angular jitter should stay very small", stab.maxAngularJitterRad() < 0.05)

        // Illumination compensator lifts dim chromatic cube without rescuing dark neutral black surfaces
        val dimChromatic = listOf(
            CieLab(28.0, 40.0, 32.0), CieLab(30.0, -34.0, 26.0), CieLab(26.0, 8.0, -42.0),
            CieLab(34.0, 32.0, 44.0), CieLab(32.0, 42.0, 28.0), CieLab(29.0, -36.0, 24.0),
            CieLab(38.0, 4.0, 3.0), CieLab(35.0, -4.0, 46.0), CieLab(27.0, 10.0, -40.0)
        )
        val lifted = IlluminationCompensator.compensateFaceTiles(dimChromatic)
        assertTrue("Dim chromatic face L* should be lifted", lifted.map { it.l }.average() > dimChromatic.map { it.l }.average() + 5.0)

        val darkDesk = List(9) { CieLab(18.0, 1.5, 2.0) }
        val unchangedDesk = IlluminationCompensator.compensateFaceTiles(darkDesk)
        assertEquals("Dark neutral surface must NOT be lifted into cube space", darkDesk[4].l, unchangedDesk[4].l, 1e-6)

        // 7-component confidence report rejects weak temporal stability even if other 6 scores are high
        val goodQuad = com.cubeguide.app.vision.tracking.QuadGeometry(
            corners = quadCorners(270.0, 480.0, 185.0),
            isConvex = true,
            frameWidth = frameW,
            frameHeight = frameH
        )
        val goodGrid = com.cubeguide.app.vision.tracking.GridStructureMetrics(11, 12, 3.0, 5.0, 9, 5, true, "OK")
        val goodClass = List(9) { com.cubeguide.app.vision.color.StickerColorClassification(CubeColor.RED, 4.0, 12.0, true) }
        val lowTemporal = RecognitionConfidenceReport.compute(
            quad = goodQuad,
            grid = goodGrid,
            classifications = goodClass,
            centerGlareRatio = 0.0f,
            centerSeparationDeltaE = 24.0,
            topEdgeAngleJitterRad = 0.01,
            interFrameMaxDeltaE = 5.8,
            holdProgress = 0.1f
        )
        assertFalse("Weak temporal stability must block auto-capture", lowTemporal.meetsAutoCapture(RecognitionConfidenceThresholds()))

        val allStrong = RecognitionConfidenceReport.compute(
            quad = goodQuad,
            grid = goodGrid,
            classifications = goodClass,
            centerGlareRatio = 0.02f,
            centerSeparationDeltaE = 24.0,
            topEdgeAngleJitterRad = 0.02,
            interFrameMaxDeltaE = 0.8,
            holdProgress = 1.0f
        )
        assertTrue("Strong 7-component report must pass auto-capture", allStrong.meetsAutoCapture(RecognitionConfidenceThresholds()))
        assertNotNull(allStrong.weakestComponent)
    }
}
