package com.cubeguide.app.simulator

import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.vision.camera.FrameSourceKind
import com.cubeguide.app.vision.camera.RgbFramePacket
import com.cubeguide.app.vision.camera.ScanFrameSource
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.ceil
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.floor
import kotlin.math.hypot
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.roundToInt
import kotlin.math.sin
import kotlin.math.sqrt
import kotlin.random.Random

/**
 * Virtual camera extrinsics in degrees & meters relative to the cube center.
 */
data class VirtualCameraPose(
    val yawDeg: Double = 0.0,
    val pitchDeg: Double = 0.0,
    val rollDeg: Double = 0.0,
    val distanceM: Double = 0.25,
    val offsetXM: Double = 0.0,
    val offsetYM: Double = 0.0
)

enum class VirtualCubeFinish {
    MATTE_STICKERED,
    GLOSSY_STICKERED,
    STICKERLESS_SPEEDCUBE,
    WHITE_BODY_STICKERED
}

enum class VirtualLightingPreset(
    val exposure: Double,
    val gainR: Double,
    val gainG: Double,
    val gainB: Double,
    val specStrength: Double,
    val glossiness: Double
) {
    DAYLIGHT(1.02, 1.00, 1.00, 1.00, 0.08, 28.0),
    WARM_INDOOR(0.96, 1.07, 0.99, 0.88, 0.10, 24.0),
    COOL_OFFICE(0.98, 0.93, 0.99, 1.08, 0.10, 30.0),
    DIM_LOW_LIGHT(0.58, 0.96, 0.96, 1.00, 0.04, 18.0),
    HARSH_GLARE(1.18, 1.02, 1.02, 1.01, 0.65, 16.0),
    DIRECTIONAL_SHADOW(0.92, 1.00, 0.98, 0.95, 0.08, 26.0)
}

enum class VirtualBackgroundKind {
    NEUTRAL_WALL,
    WOOD_DESK,
    TILED_FLOOR,
    CLUTTERED_DESK,
    DARK_ROOM
}

enum class HardNegativeSceneKind {
    EMPTY_WALL,
    CHECKERBOARD,
    COLORED_SQUARES_4X4,
    LAPTOP_KEYBOARD,
    MONDRIAN_GRID,
    BOOKS_ON_DESK
}

data class VirtualSceneConfig(
    val width: Int = 360,
    val height: Int = 640,
    val finish: VirtualCubeFinish = VirtualCubeFinish.MATTE_STICKERED,
    val lighting: VirtualLightingPreset = VirtualLightingPreset.DAYLIGHT,
    val background: VirtualBackgroundKind = VirtualBackgroundKind.WOOD_DESK,
    val occludeCornerFraction: Double = 0.0, // 0.0 = none, 0.2..0.6 = finger occlusion
    val motionBlurPx: Int = 0,               // 0 = sharp, 5..11 = blurred
    val noiseSigma: Double = 2.0,
    val seed: Long = 1001L
)

/**
 * Oracle-only ground-truth face geometry emitted alongside rendered pixels.
 * NEVER passed into CubeGuide's recognition, tracking, or scanning pipeline.
 */
data class VirtualVisibleFaceTruth(
    val face: Face,
    val viewDot: Double,
    val cornersClockwisePx: List<Pt2D>,
    val stickerColors9: List<CubeColor>,
    val centerColor: CubeColor
)

data class VirtualFrameGroundTruth(
    val isCubePresent: Boolean,
    val cubeState: CubeState?,
    val visibleFaces: List<VirtualVisibleFaceTruth>,
    val bboxPx: DoubleArray?, // [x0, y0, x1, y1]
    val pose: VirtualCameraPose?,
    val sceneLabel: String
)

data class RenderedVirtualFrame(
    val patch: PatchRgb,
    val groundTruth: VirtualFrameGroundTruth
)

/**
 * Pure-Kotlin 3D pinhole-camera perspective Rubik's Cube renderer for on-device & JVM
 * automated QA simulation.
 *
 * Uses exact 3D cube geometry (57 mm physical cube), Kociemba facelet mapping matching
 * [CubeState], painter's algorithm, inverse projective homography per visible face,
 * rounded sticker SDFs, Blinn-Phong specular highlights, cast shadows, partial occlusion,
 * directional blur, Gaussian noise, and adversarial non-cube hard-negative scenes.
 */
object VirtualCubeCameraRenderer {

    private const val CUBE_HALF_M = 0.0285

    private data class FaceSpec(
        val face: Face,
        val n: DoubleArray,
        val u: DoubleArray,
        val v: DoubleArray
    )

    private val FACE_SPECS = listOf(
        FaceSpec(Face.U, doubleArrayOf(0.0, 1.0, 0.0), doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 1.0)),
        FaceSpec(Face.R, doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, -1.0), doubleArrayOf(0.0, -1.0, 0.0)),
        FaceSpec(Face.F, doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, -1.0, 0.0)),
        FaceSpec(Face.D, doubleArrayOf(0.0, -1.0, 0.0), doubleArrayOf(1.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, -1.0)),
        FaceSpec(Face.L, doubleArrayOf(-1.0, 0.0, 0.0), doubleArrayOf(0.0, 0.0, 1.0), doubleArrayOf(0.0, -1.0, 0.0)),
        FaceSpec(Face.B, doubleArrayOf(0.0, 0.0, -1.0), doubleArrayOf(-1.0, 0.0, 0.0), doubleArrayOf(0.0, -1.0, 0.0))
    )

    /**
     * Returns a [VirtualCameraPose] that presents [face] cleanly toward the virtual camera,
     * with optional extra yaw/pitch/roll tilt and distance.
     */
    fun poseFacingFace(
        face: Face,
        extraYawDeg: Double = 0.0,
        extraPitchDeg: Double = 0.0,
        rollDeg: Double = 0.0,
        distanceM: Double = 0.25,
        offsetXM: Double = 0.0,
        offsetYM: Double = 0.0
    ): VirtualCameraPose {
        val (baseYaw, basePitch) = when (face) {
            Face.F -> 0.0 to 0.0
            Face.R -> -90.0 to 0.0
            Face.B -> 180.0 to 0.0
            Face.L -> 90.0 to 0.0
            Face.U -> 0.0 to 90.0
            Face.D -> 0.0 to -90.0
        }
        return VirtualCameraPose(
            yawDeg = baseYaw + extraYawDeg,
            pitchDeg = basePitch + extraPitchDeg,
            rollDeg = rollDeg,
            distanceM = distanceM,
            offsetXM = offsetXM,
            offsetYM = offsetYM
        )
    }

    fun renderCubeFrame(
        cubeState: CubeState,
        pose: VirtualCameraPose,
        config: VirtualSceneConfig = VirtualSceneConfig()
    ): RenderedVirtualFrame {
        val w = config.width
        val h = config.height
        val rng = Random(config.seed)
        val canvas = FloatArray(w * h * 3)
        fillBackground(canvas, w, h, config.background, rng)

        val fx = min(w, h) * 1.15
        val fy = fx
        val cx = w * 0.5
        val cy = h * 0.5

        val rot = rotationMatrix(
            Math.toRadians(pose.pitchDeg),
            Math.toRadians(pose.yawDeg),
            Math.toRadians(pose.rollDeg)
        )
        val tCam = doubleArrayOf(pose.offsetXM, pose.offsetYM, pose.distanceM)
        val lightDir = normalize(doubleArrayOf(-0.22, -0.35, -0.91))

        // Project all 8 corners for shadow & amodal bounds
        var minBx = w.toDouble()
        var minBy = h.toDouble()
        var maxBx = 0.0
        var maxBy = 0.0
        for (sx in listOf(-1.0, 1.0)) {
            for (sy in listOf(-1.0, 1.0)) {
                for (sz in listOf(-1.0, 1.0)) {
                    val c = cubeToCam(doubleArrayOf(sx * CUBE_HALF_M, sy * CUBE_HALF_M, sz * CUBE_HALF_M), rot, tCam)
                    val px = cx + fx * (c[0] / max(c[2], 1e-4))
                    val py = cy + fy * (c[1] / max(c[2], 1e-4))
                    minBx = min(minBx, px); maxBx = max(maxBx, px)
                    minBy = min(minBy, py); maxBy = max(maxBy, py)
                }
            }
        }

        // Soft cast drop shadow
        val shCx = (minBx + maxBx) * 0.5 + (maxBx - minBx) * 0.12
        val shCy = (minBy + maxBy) * 0.5 + (maxBy - minBy) * 0.14
        val shRx = max(10.0, (maxBx - minBx) * 0.55)
        val shRy = max(10.0, (maxBy - minBy) * 0.55)
        val sy0 = max(0, (shCy - shRy * 1.4).toInt())
        val sy1 = min(h - 1, (shCy + shRy * 1.4).toInt())
        val sx0 = max(0, (shCx - shRx * 1.4).toInt())
        val sx1 = min(w - 1, (shCx + shRx * 1.4).toInt())
        for (y in sy0..sy1) {
            val dy = (y - shCy) / shRy
            for (x in sx0..sx1) {
                val dx = (x - shCx) / shRx
                val d2 = dx * dx + dy * dy
                if (d2 < 2.2) {
                    val atten = (1.0 - 0.30 * exp(-d2 * 1.4)).toFloat()
                    val off = (y * w + x) * 3
                    canvas[off] *= atten
                    canvas[off + 1] *= atten
                    canvas[off + 2] *= atten
                }
            }
        }

        // Backface culling + painter's sort
        data class DrawFace(
            val spec: FaceSpec,
            val centerZ: Double,
            val nCam: DoubleArray,
            val viewVec: DoubleArray,
            val viewDot: Double
        )

        val queue = ArrayList<DrawFace>(3)
        for (spec in FACE_SPECS) {
            val centerCam = cubeToCam(
                doubleArrayOf(spec.n[0] * CUBE_HALF_M, spec.n[1] * CUBE_HALF_M, spec.n[2] * CUBE_HALF_M),
                rot,
                tCam
            )
            val rn = mulMatVec(rot, spec.n)
            val nCam = normalize(doubleArrayOf(rn[0], -rn[1], -rn[2]))
            val viewVec = normalize(doubleArrayOf(-centerCam[0], -centerCam[1], -centerCam[2]))
            val dot = dot(nCam, viewVec)
            if (dot > 0.08) {
                queue.add(DrawFace(spec, centerCam[2], nCam, viewVec, dot))
            }
        }
        queue.sortByDescending { it.centerZ }

        val isStickerless = config.finish == VirtualCubeFinish.STICKERLESS_SPEEDCUBE
        val gap = if (isStickerless) 0.025 else 0.075
        val cornerRad = if (isStickerless) 0.14 else 0.09
        val bodyRgb = when (config.finish) {
            VirtualCubeFinish.WHITE_BODY_STICKERED -> floatArrayOf(234f, 234f, 230f)
            else -> floatArrayOf(18f, 20f, 24f)
        }
        val lighting = config.lighting

        val truthFaces = ArrayList<VirtualVisibleFaceTruth>(queue.size)
        var visMinX = w.toDouble()
        var visMinY = h.toDouble()
        var visMaxX = 0.0
        var visMaxY = 0.0

        val unitCorners = listOf(Pt2D(0.0, 0.0), Pt2D(1.0, 0.0), Pt2D(1.0, 1.0), Pt2D(0.0, 1.0))

        for (df in queue) {
            val spec = df.spec
            val uvSigns = arrayOf(-1.0 to -1.0, 1.0 to -1.0, 1.0 to 1.0, -1.0 to 1.0)
            val fcPx = uvSigns.map { (su, sv) ->
                val loc = doubleArrayOf(
                    (spec.n[0] + su * spec.u[0] + sv * spec.v[0]) * CUBE_HALF_M,
                    (spec.n[1] + su * spec.u[1] + sv * spec.v[1]) * CUBE_HALF_M,
                    (spec.n[2] + su * spec.u[2] + sv * spec.v[2]) * CUBE_HALF_M
                )
                val cam = cubeToCam(loc, rot, tCam)
                Pt2D(cx + fx * (cam[0] / max(cam[2], 1e-4)), cy + fy * (cam[1] / max(cam[2], 1e-4)))
            }

            val hInv = ProjectiveTransform.computeHomography(fcPx, unitCorners) ?: continue
            val minX = max(0, floor(fcPx.minOf { it.x }).toInt())
            val maxX = min(w - 1, ceil(fcPx.maxOf { it.x }).toInt())
            val minY = max(0, floor(fcPx.minOf { it.y }).toInt())
            val maxY = min(h - 1, ceil(fcPx.maxOf { it.y }).toInt())
            if (maxX <= minX || maxY <= minY) continue

            val faceColors = cubeState.faceStickers(spec.face)
            val palette = Array(9) { i -> stickerRgb(faceColors[i], config.finish) }

            val ndotl = max(0.0, dot(df.nCam, lightDir))
            val diffuseBase = (0.42 + 0.48 * ndotl) * lighting.exposure
            val halfVec = normalize(
                doubleArrayOf(
                    lightDir[0] + df.viewVec[0],
                    lightDir[1] + df.viewVec[1],
                    lightDir[2] + df.viewVec[2]
                )
            )
            val ndoth = max(0.0, dot(df.nCam, halfVec))
            val specBase = lighting.specStrength * ndoth.pow(lighting.glossiness) * 255.0

            val h00 = hInv[0]; val h01 = hInv[1]; val h02 = hInv[2]
            val h10 = hInv[3]; val h11 = hInv[4]; val h12 = hInv[5]
            val h20 = hInv[6]; val h21 = hInv[7]; val h22 = hInv[8]

            for (y in minY..maxY) {
                val yd = y.toDouble()
                for (x in minX..maxX) {
                    val xd = x.toDouble()
                    val denom = h20 * xd + h21 * yd + h22
                    if (abs(denom) < 1e-9) continue
                    val u = (h00 * xd + h01 * yd + h02) / denom
                    val v = (h10 * xd + h11 * yd + h12) / denom
                    if (u < 0.0 || u > 1.0 || v < 0.0 || v > 1.0) continue

                    visMinX = min(visMinX, xd); visMaxX = max(visMaxX, xd)
                    visMinY = min(visMinY, yd); visMaxY = max(visMaxY, yd)

                    val su = u * 3.0
                    val sv = v * 3.0
                    val colIdx = min(2, max(0, su.toInt()))
                    val rowIdx = min(2, max(0, sv.toInt()))
                    val lu = su - colIdx
                    val lv = sv - rowIdx

                    val dx = abs(lu - 0.5) - (0.5 - gap - cornerRad)
                    val dy = abs(lv - 0.5) - (0.5 - gap - cornerRad)
                    val sdf = hypot(max(dx, 0.0), max(dy, 0.0)) + min(max(dx, dy), 0.0) - cornerRad
                    val inSticker = sdf <= 0.0

                    val tile = palette[rowIdx * 3 + colIdx]
                    val r0: Float
                    val g0: Float
                    val b0: Float
                    if (inSticker) {
                        val bevel = (0.90 + 0.10 * ((-sdf / 0.055).coerceIn(0.0, 1.0))).toFloat()
                        r0 = tile[0] * bevel
                        g0 = tile[1] * bevel
                        b0 = tile[2] * bevel
                    } else if (isStickerless) {
                        r0 = tile[0] * 0.22f
                        g0 = tile[1] * 0.22f
                        b0 = tile[2] * 0.22f
                    } else {
                        r0 = bodyRgb[0]
                        g0 = bodyRgb[1]
                        b0 = bodyRgb[2]
                    }

                    val shadowGrad = if (lighting == VirtualLightingPreset.DIRECTIONAL_SHADOW) {
                        0.68 + 0.42 * u
                    } else {
                        1.0 + 0.05 * ((u - 0.5) + (v - 0.5))
                    }
                    val glareLobe = if (lighting == VirtualLightingPreset.HARSH_GLARE) {
                        val du = u - 0.48
                        val dv = v - 0.46
                        exp(-(du * du + dv * dv) * 6.5) * 190.0
                    } else {
                        0.0
                    }
                    val mult = diffuseBase * shadowGrad
                    val off = (y * w + x) * 3
                    canvas[off] = ((r0 * mult + specBase + glareLobe) * lighting.gainR).toFloat().coerceIn(0f, 255f)
                    canvas[off + 1] = ((g0 * mult + specBase + glareLobe) * lighting.gainG).toFloat().coerceIn(0f, 255f)
                    canvas[off + 2] = ((b0 * mult + specBase + glareLobe) * lighting.gainB).toFloat().coerceIn(0f, 255f)
                }
            }

            truthFaces.add(
                VirtualVisibleFaceTruth(
                    face = spec.face,
                    viewDot = df.viewDot,
                    cornersClockwisePx = ProjectiveTransform.orderQuadClockwise(fcPx),
                    stickerColors9 = faceColors,
                    centerColor = faceColors[4]
                )
            )
        }

        // Optional finger / hand partial occlusion
        if (config.occludeCornerFraction > 0.01 && visMaxX > visMinX && visMaxY > visMinY) {
            val bw = visMaxX - visMinX
            val bh = visMaxY - visMinY
            val occCx = visMaxX - bw * 0.15
            val occCy = visMaxY - bh * 0.15
            val rx = bw * config.occludeCornerFraction
            val ry = bh * config.occludeCornerFraction
            val oy0 = max(0, (occCy - ry).toInt())
            val oy1 = min(h - 1, (occCy + ry).toInt())
            val ox0 = max(0, (occCx - rx).toInt())
            val ox1 = min(w - 1, (occCx + rx).toInt())
            for (y in oy0..oy1) {
                val dy = (y - occCy) / max(1.0, ry)
                for (x in ox0..ox1) {
                    val dx = (x - occCx) / max(1.0, rx)
                    if (dx * dx + dy * dy <= 1.0) {
                        val off = (y * w + x) * 3
                        canvas[off] = 196f
                        canvas[off + 1] = 148f
                        canvas[off + 2] = 118f
                    }
                }
            }
        }

        // Optional horizontal box motion blur
        if (config.motionBlurPx >= 3) {
            applyHorizontalBlur(canvas, w, h, config.motionBlurPx)
        }

        // Sensor Gaussian noise
        val outBytes = ByteArray(w * h * 3)
        val sigma = config.noiseSigma
        for (i in outBytes.indices) {
            val n = if (sigma > 0.0) ((rng.nextDouble() - 0.5) * 2.4 * sigma) else 0.0
            outBytes[i] = (canvas[i] + n).roundToInt().coerceIn(0, 255).toByte()
        }

        truthFaces.sortByDescending { it.viewDot }
        val bbox = if (visMaxX > visMinX && visMaxY > visMinY) {
            doubleArrayOf(visMinX, visMinY, visMaxX, visMaxY)
        } else {
            null
        }
        return RenderedVirtualFrame(
            patch = PatchRgb(w, h, outBytes),
            groundTruth = VirtualFrameGroundTruth(
                isCubePresent = true,
                cubeState = cubeState,
                visibleFaces = truthFaces,
                bboxPx = bbox,
                pose = pose,
                sceneLabel = "cube_${config.finish.name.lowercase()}_${config.lighting.name.lowercase()}"
            )
        )
    }

    /**
     * Renders realistic confusing non-cube hard-negative scenes (zero cube present).
     */
    fun renderHardNegativeFrame(
        kind: HardNegativeSceneKind,
        width: Int = 360,
        height: Int = 640,
        seed: Long = 9001L
    ): RenderedVirtualFrame {
        val rng = Random(seed)
        val canvas = FloatArray(width * height * 3)
        fillBackground(canvas, width, height, VirtualBackgroundKind.WOOD_DESK, rng)

        fun fillRect(x0: Int, y0: Int, x1: Int, y1: Int, r: Float, g: Float, b: Float) {
            val lx0 = max(0, x0); val lx1 = min(width - 1, x1)
            val ly0 = max(0, y0); val ly1 = min(height - 1, y1)
            for (y in ly0..ly1) {
                for (x in lx0..lx1) {
                    val off = (y * width + x) * 3
                    canvas[off] = r; canvas[off + 1] = g; canvas[off + 2] = b
                }
            }
        }

        val palette = listOf(
            floatArrayOf(232f, 232f, 228f),
            floatArrayOf(236f, 206f, 30f),
            floatArrayOf(196f, 36f, 40f),
            floatArrayOf(236f, 120f, 26f),
            floatArrayOf(30f, 152f, 72f),
            floatArrayOf(32f, 88f, 198f)
        )

        when (kind) {
            HardNegativeSceneKind.EMPTY_WALL -> {
                fillBackground(canvas, width, height, VirtualBackgroundKind.NEUTRAL_WALL, rng)
            }
            HardNegativeSceneKind.CHECKERBOARD -> {
                val cell = 34
                val ox = 40; val oy = 140
                for (r in 0 until 6) {
                    for (c in 0 until 6) {
                        val v = if ((r + c) % 2 == 0) 24f else 232f
                        fillRect(ox + c * cell, oy + r * cell, ox + (c + 1) * cell - 1, oy + (r + 1) * cell - 1, v, v, v)
                    }
                }
            }
            HardNegativeSceneKind.COLORED_SQUARES_4X4 -> {
                val cell = 42
                val ox = 48; val oy = 160
                for (r in 0 until 4) {
                    for (c in 0 until 4) {
                        val col = palette[rng.nextInt(palette.size)]
                        fillRect(ox + c * cell + 3, oy + r * cell + 3, ox + (c + 1) * cell - 4, oy + (r + 1) * cell - 4, col[0], col[1], col[2])
                    }
                }
            }
            HardNegativeSceneKind.LAPTOP_KEYBOARD -> {
                fillRect(18, 90, width - 18, 290, 28f, 32f, 40f)
                fillRect(30, 102, width - 30, 278, 70f, 115f, 165f)
                fillRect(16, 310, width - 16, 510, 42f, 46f, 54f)
                for (r in 0 until 5) {
                    for (c in 0 until 10) {
                        fillRect(28 + c * 30, 326 + r * 32, 50 + c * 30, 348 + r * 32, 22f, 24f, 30f)
                    }
                }
            }
            HardNegativeSceneKind.MONDRIAN_GRID -> {
                val xs = intArrayOf(0, 75, 190, 275, width)
                val ys = intArrayOf(0, 140, 290, 470, height)
                for (i in 0 until xs.size - 1) {
                    for (j in 0 until ys.size - 1) {
                        val col = palette[rng.nextInt(palette.size)]
                        fillRect(xs[i] + 3, ys[j] + 3, xs[i + 1] - 3, ys[j + 1] - 3, col[0], col[1], col[2])
                    }
                }
            }
            HardNegativeSceneKind.BOOKS_ON_DESK -> {
                fillRect(30, 120, 160, 310, 175f, 44f, 48f)
                fillRect(175, 150, 325, 360, 42f, 88f, 162f)
                fillRect(60, 350, 280, 520, 48f, 134f, 82f)
            }
        }

        val outBytes = ByteArray(width * height * 3)
        for (i in outBytes.indices) {
            val n = (rng.nextDouble() - 0.5) * 6.0
            outBytes[i] = (canvas[i] + n).roundToInt().coerceIn(0, 255).toByte()
        }

        return RenderedVirtualFrame(
            patch = PatchRgb(width, height, outBytes),
            groundTruth = VirtualFrameGroundTruth(
                isCubePresent = false,
                cubeState = null,
                visibleFaces = emptyList(),
                bboxPx = null,
                pose = null,
                sceneLabel = "hardneg_${kind.name.lowercase()}"
            )
        )
    }

    private fun stickerRgb(color: CubeColor, finish: VirtualCubeFinish): FloatArray {
        return when (finish) {
            VirtualCubeFinish.STICKERLESS_SPEEDCUBE -> when (color) {
                CubeColor.WHITE -> floatArrayOf(240f, 242f, 238f)
                CubeColor.YELLOW -> floatArrayOf(246f, 224f, 28f)
                CubeColor.RED -> floatArrayOf(212f, 32f, 46f)
                CubeColor.ORANGE -> floatArrayOf(248f, 126f, 22f)
                CubeColor.GREEN -> floatArrayOf(32f, 176f, 82f)
                CubeColor.BLUE -> floatArrayOf(26f, 94f, 218f)
            }
            else -> when (color) {
                CubeColor.WHITE -> floatArrayOf(232f, 232f, 228f)
                CubeColor.YELLOW -> floatArrayOf(236f, 206f, 30f)
                CubeColor.RED -> floatArrayOf(196f, 36f, 40f)
                CubeColor.ORANGE -> floatArrayOf(236f, 120f, 26f)
                CubeColor.GREEN -> floatArrayOf(30f, 152f, 72f)
                CubeColor.BLUE -> floatArrayOf(32f, 88f, 198f)
            }
        }
    }

    private fun fillBackground(canvas: FloatArray, w: Int, h: Int, kind: VirtualBackgroundKind, rng: Random) {
        for (y in 0 until h) {
            val ty = y.toDouble() / max(1, h)
            val grain = sin(ty * 28.0) * 10.0
            for (x in 0 until w) {
                val off = (y * w + x) * 3
                when (kind) {
                    VirtualBackgroundKind.NEUTRAL_WALL -> {
                        val v = (176.0 - ty * 24.0).toFloat()
                        canvas[off] = v; canvas[off + 1] = v; canvas[off + 2] = (v + 4f)
                    }
                    VirtualBackgroundKind.WOOD_DESK -> {
                        canvas[off] = (142.0 + grain).toFloat().coerceIn(0f, 255f)
                        canvas[off + 1] = (98.0 + grain * 0.7).toFloat().coerceIn(0f, 255f)
                        canvas[off + 2] = (64.0 + grain * 0.5).toFloat().coerceIn(0f, 255f)
                    }
                    VirtualBackgroundKind.TILED_FLOOR -> {
                        val grout = (x % 56 < 2) || (y % 56 < 2)
                        val v = if (grout) 96f else 188f
                        canvas[off] = v; canvas[off + 1] = v; canvas[off + 2] = v
                    }
                    VirtualBackgroundKind.CLUTTERED_DESK -> {
                        val v = (118.0 + sin((x + y) * 0.04) * 28.0).toFloat()
                        canvas[off] = v; canvas[off + 1] = (v * 0.92f); canvas[off + 2] = (v * 0.84f)
                    }
                    VirtualBackgroundKind.DARK_ROOM -> {
                        val v = (34.0 + ty * 12.0).toFloat()
                        canvas[off] = v; canvas[off + 1] = v; canvas[off + 2] = (v + 6f)
                    }
                }
            }
        }
        if (kind == VirtualBackgroundKind.CLUTTERED_DESK) {
            repeat(5) {
                val bx = rng.nextInt(0, max(1, w - 60))
                val by = rng.nextInt(0, max(1, h - 60))
                val r = rng.nextInt(40, 140).toFloat()
                val g = rng.nextInt(40, 140).toFloat()
                val b = rng.nextInt(40, 140).toFloat()
                for (y in by until min(h, by + 48)) {
                    for (x in bx until min(w, bx + 64)) {
                        val off = (y * w + x) * 3
                        canvas[off] = r; canvas[off + 1] = g; canvas[off + 2] = b
                    }
                }
            }
        }
    }

    private fun applyHorizontalBlur(canvas: FloatArray, w: Int, h: Int, radius: Int) {
        val half = radius / 2
        val copy = canvas.copyOf()
        val inv = 1f / (half * 2 + 1)
        for (y in 0 until h) {
            val rowOff = y * w
            for (x in 0 until w) {
                var sr = 0f; var sg = 0f; var sb = 0f
                for (k in -half..half) {
                    val cx = (x + k).coerceIn(0, w - 1)
                    val o = (rowOff + cx) * 3
                    sr += copy[o]; sg += copy[o + 1]; sb += copy[o + 2]
                }
                val dst = (rowOff + x) * 3
                canvas[dst] = sr * inv
                canvas[dst + 1] = sg * inv
                canvas[dst + 2] = sb * inv
            }
        }
    }

    private fun rotationMatrix(rx: Double, ry: Double, rz: Double): DoubleArray {
        val cx = cos(rx); val sx = sin(rx)
        val cy = cos(ry); val sy = sin(ry)
        val cz = cos(rz); val sz = sin(rz)
        // Rz * Ry * Rx
        return doubleArrayOf(
            cz * cy, cz * sy * sx - sz * cx, cz * sy * cx + sz * sx,
            sz * cy, sz * sy * sx + cz * cx, sz * sy * cx - cz * sx,
            -sy, cy * sx, cy * cx
        )
    }

    private fun mulMatVec(m: DoubleArray, v: DoubleArray): DoubleArray = doubleArrayOf(
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2]
    )

    private fun cubeToCam(loc: DoubleArray, rot: DoubleArray, tCam: DoubleArray): DoubleArray {
        val r = mulMatVec(rot, loc)
        return doubleArrayOf(r[0] + tCam[0], -r[1] + tCam[1], -r[2] + tCam[2])
    }

    private fun dot(a: DoubleArray, b: DoubleArray): Double = a[0] * b[0] + a[1] * b[1] + a[2] * b[2]

    private fun normalize(v: DoubleArray): DoubleArray {
        val len = sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).coerceAtLeast(1e-12)
        return doubleArrayOf(v[0] / len, v[1] / len, v[2] / len)
    }
}

/**
 * Injectable [ScanFrameSource] backed by [VirtualCubeCameraRenderer].
 * Emits ONLY raw RGB pixel packets to the application vision pipeline, while
 * exposing hidden ground truth strictly to the separate test oracle.
 */
class VirtualCubeCameraFrameSource(
    private var cubeStateProvider: () -> CubeState,
    private var poseProvider: () -> VirtualCameraPose,
    private var sceneConfigProvider: () -> VirtualSceneConfig = { VirtualSceneConfig() },
    private var hardNegativeKind: HardNegativeSceneKind? = null
) : ScanFrameSource {
    override val sourceKind: FrameSourceKind = FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA

    var lastRenderedTruth: VirtualFrameGroundTruth? = null
        private set

    fun setHardNegative(kind: HardNegativeSceneKind?) {
        hardNegativeKind = kind
    }

    override fun nextFrame(nowMs: Long): RgbFramePacket {
        val cfg = sceneConfigProvider()
        val rendered = hardNegativeKind?.let { neg ->
            VirtualCubeCameraRenderer.renderHardNegativeFrame(neg, cfg.width, cfg.height, cfg.seed + nowMs)
        } ?: VirtualCubeCameraRenderer.renderCubeFrame(
            cubeState = cubeStateProvider(),
            pose = poseProvider(),
            config = cfg.copy(seed = cfg.seed + nowMs)
        )
        lastRenderedTruth = rendered.groundTruth
        return RgbFramePacket(
            patch = rendered.patch,
            timestampMs = nowMs,
            sourceKind = FrameSourceKind.SIMULATOR_VIRTUAL_CAMERA
        )
    }
}
