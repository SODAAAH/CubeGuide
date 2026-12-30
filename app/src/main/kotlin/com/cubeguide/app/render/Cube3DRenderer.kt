package com.cubeguide.app.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.WholeCubeRotationStep
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.cos
import kotlin.math.floor
import kotlin.math.max
import kotlin.math.min
import kotlin.math.sin

/**
 * Pure-math responsive camera framing for the 3x3x3 cube (side length 3.0, [-1.5, 1.5]^3).
 * Computes camera distance from the exact perspective tangent-sphere relation along the
 * limiting viewport axis (horizontal in portrait, vertical in landscape) so the cube
 * occupies ~50-60% of portrait width without ever touching or clipping viewport edges.
 */
data class CubeCameraFraming(
    val fovyDeg: Float,
    val aspect: Float,
    val cameraDistance: Float,
    val nearPlane: Float,
    val farPlane: Float
) {
    companion object {
        // 3x3x3 cubies at [-1.5, 1.5]^3 + 0.01 sticker protrusion -> bounding sphere radius 1.5*sqrt(3) ≈ 2.61
        const val CUBE_BOUNDING_RADIUS = 2.61f
        // Typical isometric projection spans ~86% of the full corner-to-corner bounding sphere diameter
        private const val ISOMETRIC_TO_SPHERE_RATIO = 0.86f

        fun compute(
            viewportWidth: Int,
            viewportHeight: Int,
            targetVisualFill: Float = 0.56f,
            fovyDeg: Float = 35f
        ): CubeCameraFraming {
            val w = max(1, viewportWidth).toFloat()
            val h = max(1, viewportHeight).toFloat()
            val aspect = (w / h).coerceIn(0.25f, 4.0f)
            val clampedFill = targetVisualFill.coerceIn(0.35f, 0.78f)

            val halfFovYRad = (fovyDeg * 0.5 * PI / 180.0)
            val tanHalfV = kotlin.math.tan(halfFovYRad).toFloat()
            val tanHalfH = tanHalfV * aspect
            val limitingTanHalf = min(tanHalfV, tanHalfH).coerceAtLeast(0.05f)

            // Convert desired typical isometric visual fill (50-60%) into worst-case bounding-sphere fill
            val sphereFill = (clampedFill / ISOMETRIC_TO_SPHERE_RATIO).coerceIn(0.42f, 0.88f)
            val denom = sphereFill * limitingTanHalf
            val distance = (CUBE_BOUNDING_RADIUS * kotlin.math.sqrt(1f + 1f / (denom * denom)))
                .coerceIn(7.5f, 45f)

            val near = max(0.5f, distance - 6.5f)
            val far = max(40f, distance + 14f)
            return CubeCameraFraming(
                fovyDeg = fovyDeg,
                aspect = aspect,
                cameraDistance = distance,
                nearPlane = near,
                farPlane = far
            )
        }
    }
}

/**
 * Native OpenGL ES 3.0 renderer for CubeGuide's interactive 3D Rubik's Cube.
 * Designed specifically for Adreno 710 (POCO X6 5G): lightweight (<8 MB GPU footprint),
 * 60/120 fps capable, Blinn-Phong + cyan Fresnel rim lighting, exact 3D raycast sticker picking,
 * pulsing amber low-confidence rings, animated layer turn preview, and WCAG colorblind glyphs.
 */
class Cube3DRenderer(
    private val backgroundColor: FloatArray = floatArrayOf(0.039f, 0.051f, 0.071f, 1.0f), // #0A0D12
    private val ambientAutoSpin: Boolean = false,
    private val emeraldCelebrationHalo: Boolean = false,
    private val targetViewportFill: Float = 0.56f
) : GLSurfaceView.Renderer {

    @Volatile var cubeState: CubeState = CubeState.SOLVED
    @Volatile var lowConfidenceIndices: Set<Int> = emptySet()
    @Volatile var selectedStickerIndex: Int? = null
    @Volatile var showColorblindGlyphs: Boolean = false
    @Volatile var animatedMove: CubeMove? = null
    @Volatile var animatedWholeCubeRotation: WholeCubeRotationStep? = null
    @Volatile var highlightTargetFace: Face? = null
    @Volatile var highlightFrontAndTopCenters: Boolean = false
    @Volatile var isCorrectionMove: Boolean = false
    @Volatile var slowMotion: Boolean = false
    @Volatile var animationPaused: Boolean = false
    @Volatile var reduceMotion: Boolean = false

    // Camera orbit angles (degrees)
    @Volatile var yawDeg: Float = -34f
    @Volatile var pitchDeg: Float = 24f
    @Volatile private var targetYawDeg: Float? = null
    @Volatile private var targetPitchDeg: Float? = null
    @Volatile private var animPhaseSec: Float = 0f

    private var viewportWidth = 1
    private var viewportHeight = 1
    @Volatile private var cameraDistance = 16.0f
    private val projectionMatrix = FloatArray(16)
    private val viewMatrix = FloatArray(16)
    private val modelMatrix = FloatArray(16)
    private val mvpMatrix = FloatArray(16)
    private val invVpMatrix = FloatArray(16)
    private val scratchMatrix = FloatArray(16)
    private val moveRotMatrix = FloatArray(16)
    private val cubieModelMatrix = FloatArray(16)

    private var shaderProgram = 0
    private var uMvpLoc = 0
    private var uModelLoc = 0
    private var uColorLoc = 0
    private var uRimColorLoc = 0
    private var uCameraPosLoc = 0
    private var uHighlightModeLoc = 0
    private var uTimeLoc = 0
    private var uUseGlyphLoc = 0
    private var uGlyphIndexLoc = 0
    private var uGlyphDarkLoc = 0
    private var uGlyphTexLoc = 0

    private var boxVertexBuffer: FloatBuffer? = null
    private var quadVertexBuffer: FloatBuffer? = null
    private var glyphTextureId = 0

    // In-scene 3D directional arrow resources (reusing CurvedArrowOverlayRenderer shaders & mesh!)
    private var arrowProgram = 0
    private var uArrowMvpLoc = 0
    private var uArrowColorLoc = 0
    private var uArrowOpacityLoc = 0
    private var uArrowSweepLoc = 0
    private var uArrowIsOutlineLoc = 0
    private var quarterArrowBuf: FloatBuffer? = null
    private var quarterArrowCount = 0
    private var halfArrowBuf: FloatBuffer? = null
    private var halfArrowCount = 0
    private var wholeCubeArrowBuf: FloatBuffer? = null
    private var wholeCubeArrowCount = 0
    private val arrowTransform = FloatArray(16)
    private val arrowOutlineMat = FloatArray(16)
    private val wholeCubeModelMat = FloatArray(16)

    private var startTimeNs = System.nanoTime()
    private var lastFrameNs = System.nanoTime()

    fun rotateBy(deltaYaw: Float, deltaPitch: Float) {
        targetYawDeg = null
        targetPitchDeg = null
        yawDeg = (yawDeg + deltaYaw) % 360f
        pitchDeg = (pitchDeg + deltaPitch).coerceIn(-78f, 78f)
    }

    fun setTargetViewAngles(yaw: Float, pitch: Float) {
        targetYawDeg = yaw
        targetPitchDeg = pitch.coerceIn(-78f, 78f)
    }

    fun replayAnimation() {
        animPhaseSec = 0f
    }

    /**
     * Smoothly orbits the 3D cube to bring the given facelet (0..53) directly toward the viewer.
     */
    fun focusOnSticker(stickerIndex: Int) {
        val face = Face.fromIndex((stickerIndex / 9).coerceIn(0, 5))
        val (yaw, pitch) = when (face) {
            Face.F -> -12f to 14f
            Face.R -> -102f to 14f
            Face.B -> 168f to 14f
            Face.L -> 78f to 14f
            Face.U -> -18f to 68f
            Face.D -> -18f to -68f
        }
        targetYawDeg = yaw
        targetPitchDeg = pitch
    }

    /**
     * Exact ray-AABB intersection in cube local space (`[-1.5, 1.5]^3`) to pick a sticker index (0..53).
     */
    fun pickSticker(touchX: Float, touchY: Float): Int? {
        if (viewportWidth <= 0 || viewportHeight <= 0) return null
        val ndcX = (2f * touchX / viewportWidth) - 1f
        val ndcY = 1f - (2f * touchY / viewportHeight)

        // Build current VP matrix matching onDrawFrame
        val vp = FloatArray(16)
        val curModel = FloatArray(16)
        Matrix.setIdentityM(curModel, 0)
        Matrix.rotateM(curModel, 0, pitchDeg, 1f, 0f, 0f)
        Matrix.rotateM(curModel, 0, yawDeg, 0f, 1f, 0f)
        val mv = FloatArray(16)
        Matrix.multiplyMM(mv, 0, viewMatrix, 0, curModel, 0)
        Matrix.multiplyMM(vp, 0, projectionMatrix, 0, mv, 0)

        val inv = FloatArray(16)
        if (!Matrix.invertM(inv, 0, vp, 0)) return null

        val nearWorld = FloatArray(4)
        val farWorld = FloatArray(4)
        Matrix.multiplyMV(nearWorld, 0, inv, 0, floatArrayOf(ndcX, ndcY, -1f, 1f), 0)
        Matrix.multiplyMV(farWorld, 0, inv, 0, floatArrayOf(ndcX, ndcY, 1f, 1f), 0)
        if (abs(nearWorld[3]) < 1e-6f || abs(farWorld[3]) < 1e-6f) return null

        val ox = nearWorld[0] / nearWorld[3]
        val oy = nearWorld[1] / nearWorld[3]
        val oz = nearWorld[2] / nearWorld[3]
        val fx = farWorld[0] / farWorld[3]
        val fy = farWorld[1] / farWorld[3]
        val fz = farWorld[2] / farWorld[3]

        val dx = fx - ox
        val dy = fy - oy
        val dz = fz - oz

        // Slab intersection against cube bounds [-1.5, 1.5]^3
        val half = 1.5f
        var tMin = Float.NEGATIVE_INFINITY
        var tMax = Float.POSITIVE_INFINITY
        var hitAxis = -1
        var hitSign = 1

        val origins = floatArrayOf(ox, oy, oz)
        val dirs = floatArrayOf(dx, dy, dz)

        for (axis in 0..2) {
            val d = dirs[axis]
            if (abs(d) < 1e-6f) {
                if (origins[axis] < -half || origins[axis] > half) return null
            } else {
                var t1 = (-half - origins[axis]) / d
                var t2 = (half - origins[axis]) / d
                var sign1 = -1
                if (t1 > t2) {
                    val tmp = t1; t1 = t2; t2 = tmp
                    sign1 = 1
                }
                if (t1 > tMin) {
                    tMin = t1
                    hitAxis = axis
                    hitSign = sign1
                }
                tMax = min(tMax, t2)
                if (tMin > tMax) return null
            }
        }
        if (tMin < 0f || hitAxis < 0) return null

        val hx = ox + dx * tMin
        val hy = oy + dy * tMin
        val hz = oz + dz * tMin

        // Map hit point (hx, hy, hz) in [-1.5, 1.5] to (face, row, col)
        val (face, u, v) = when {
            hitAxis == 1 && hitSign > 0 -> Triple(Face.U, hx, hz)     // U: x left->right, z top->bottom (-1.5 -> +1.5)
            hitAxis == 1 && hitSign < 0 -> Triple(Face.D, hx, -hz)    // D: x left->right, -z top->bottom (+1.5 -> -1.5)
            hitAxis == 2 && hitSign > 0 -> Triple(Face.F, hx, -hy)    // F: x left->right, -y top->bottom
            hitAxis == 2 && hitSign < 0 -> Triple(Face.B, -hx, -hy)   // B: -x left->right, -y top->bottom
            hitAxis == 0 && hitSign > 0 -> Triple(Face.R, -hz, -hy)   // R: -z left->right, -y top->bottom
            else -> Triple(Face.L, hz, -hy)                           // L: z left->right, -y top->bottom
        }

        val col = floor((u + half) / 1.0f).toInt().coerceIn(0, 2)
        val row = floor((v + half) / 1.0f).toInt().coerceIn(0, 2)
        return face.offset + row * 3 + col
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(backgroundColor[0], backgroundColor[1], backgroundColor[2], backgroundColor[3])
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glEnable(GLES30.GL_CULL_FACE)
        GLES30.glCullFace(GLES30.GL_BACK)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        shaderProgram = compileProgram(VERTEX_SHADER, FRAGMENT_SHADER)
        uMvpLoc = GLES30.glGetUniformLocation(shaderProgram, "uMVP")
        uModelLoc = GLES30.glGetUniformLocation(shaderProgram, "uModel")
        uColorLoc = GLES30.glGetUniformLocation(shaderProgram, "uBaseColor")
        uRimColorLoc = GLES30.glGetUniformLocation(shaderProgram, "uRimColor")
        uCameraPosLoc = GLES30.glGetUniformLocation(shaderProgram, "uCameraPos")
        uHighlightModeLoc = GLES30.glGetUniformLocation(shaderProgram, "uHighlightMode")
        uTimeLoc = GLES30.glGetUniformLocation(shaderProgram, "uTime")
        uUseGlyphLoc = GLES30.glGetUniformLocation(shaderProgram, "uUseGlyph")
        uGlyphIndexLoc = GLES30.glGetUniformLocation(shaderProgram, "uGlyphIndex")
        uGlyphDarkLoc = GLES30.glGetUniformLocation(shaderProgram, "uGlyphDark")
        uGlyphTexLoc = GLES30.glGetUniformLocation(shaderProgram, "uGlyphAtlas")

        boxVertexBuffer = buildUnitBoxBuffer(0.475f)
        quadVertexBuffer = buildStickerQuadBuffer(0.405f)
        glyphTextureId = buildColorblindGlyphAtlasTexture()

        arrowProgram = compileProgram(CurvedArrowOverlayRenderer.ARROW_VS, CurvedArrowOverlayRenderer.ARROW_FS)
        uArrowMvpLoc = GLES30.glGetUniformLocation(arrowProgram, "uMVP")
        uArrowColorLoc = GLES30.glGetUniformLocation(arrowProgram, "uColor")
        uArrowOpacityLoc = GLES30.glGetUniformLocation(arrowProgram, "uOpacity")
        uArrowSweepLoc = GLES30.glGetUniformLocation(arrowProgram, "uSweepPhase")
        uArrowIsOutlineLoc = GLES30.glGetUniformLocation(arrowProgram, "uIsOutline")

        val (qBuf, qCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 1.92f,
            ribbonHalfWidth = 0.25f,
            sweepDeg = 132f,
            doubleHead = false
        )
        quarterArrowBuf = qBuf
        quarterArrowCount = qCnt

        val (hBuf, hCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 1.96f,
            ribbonHalfWidth = 0.26f,
            sweepDeg = 195f,
            doubleHead = true
        )
        halfArrowBuf = hBuf
        halfArrowCount = hCnt

        val (wBuf, wCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.26f,
            ribbonHalfWidth = 0.28f,
            sweepDeg = 165f,
            doubleHead = false
        )
        wholeCubeArrowBuf = wBuf
        wholeCubeArrowCount = wCnt

        startTimeNs = System.nanoTime()
        lastFrameNs = startTimeNs
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = max(1, width)
        viewportHeight = max(1, height)
        GLES30.glViewport(0, 0, viewportWidth, viewportHeight)
        val framing = CubeCameraFraming.compute(
            viewportWidth = viewportWidth,
            viewportHeight = viewportHeight,
            targetVisualFill = targetViewportFill
        )
        cameraDistance = framing.cameraDistance
        Matrix.perspectiveM(
            projectionMatrix,
            0,
            framing.fovyDeg,
            framing.aspect,
            framing.nearPlane,
            framing.farPlane
        )
        Matrix.setLookAtM(viewMatrix, 0, 0f, 0f, framing.cameraDistance, 0f, 0f, 0f, 0f, 1f, 0f)
    }

    override fun onDrawFrame(gl: GL10?) {
        val nowNs = System.nanoTime()
        val dt = ((nowNs - lastFrameNs) / 1_000_000_000.0f).coerceIn(0f, 0.05f)
        lastFrameNs = nowNs
        val elapsedSec = (nowNs - startTimeNs) / 1_000_000_000.0f

        // Smooth auto-orbit toward target sticker if requested
        val ty = targetYawDeg
        val tp = targetPitchDeg
        if (ty != null && tp != null) {
            val dy = shortestAngleDiff(yawDeg, ty)
            val dp = tp - pitchDeg
            val factor = if (reduceMotion) 1f else (1f - kotlin.math.exp(-8.5f * dt))
            yawDeg = (yawDeg + dy * factor) % 360f
            pitchDeg = (pitchDeg + dp * factor).coerceIn(-78f, 78f)
            if (abs(dy) < 0.3f && abs(dp) < 0.3f) {
                yawDeg = ty
                pitchDeg = tp
                targetYawDeg = null
                targetPitchDeg = null
            }
        } else if (ambientAutoSpin && !animationPaused && !reduceMotion) {
            yawDeg = (yawDeg + dt * 16f) % 360f
        }

        GLES30.glClearColor(backgroundColor[0], backgroundColor[1], backgroundColor[2], backgroundColor[3])
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        GLES30.glUseProgram(shaderProgram)
        GLES30.glUniform1f(uTimeLoc, elapsedSec)
        GLES30.glUniform3f(uCameraPosLoc, 0f, 0f, cameraDistance)
        if (emeraldCelebrationHalo) {
            GLES30.glUniform3f(uRimColorLoc, 0.133f, 0.773f, 0.369f) // #22C55E
        } else {
            GLES30.glUniform3f(uRimColorLoc, 0.220f, 0.741f, 0.973f) // #38BDF8
        }

        GLES30.glActiveTexture(GLES30.GL_TEXTURE0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, glyphTextureId)
        GLES30.glUniform1i(uGlyphTexLoc, 0)

        // Base cube orientation matrix
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.rotateM(modelMatrix, 0, pitchDeg, 1f, 0f, 0f)
        Matrix.rotateM(modelMatrix, 0, yawDeg, 0f, 1f, 0f)

        // Advance smooth move/whole-cube animation phase (supports Pause, Replay, and 0.45x Slow-Mo!)
        val move = animatedMove
        val wholeRot = animatedWholeCubeRotation
        val baseCycleSec = when {
            wholeRot != null -> 2.1f
            move?.isHalfTurn == true -> 1.85f
            else -> 1.55f
        }
        val cycleSec = if (slowMotion) baseCycleSec * 2.1f else baseCycleSec
        if (!animationPaused && !reduceMotion && (move != null || wholeRot != null)) {
            animPhaseSec = (animPhaseSec + dt) % cycleSec
        }
        val cycle = (animPhaseSec / cycleSec).coerceIn(0f, 1f)
        val easedT = when {
            reduceMotion -> 0f
            cycle < 0.16f -> 0f
            cycle < 0.74f -> smoothStep((cycle - 0.16f) / 0.58f)
            else -> 1f
        }

        // Apply optional whole-cube rigid rotation to ALL 27 cubies together
        if (wholeRot != null && abs(easedT) > 0.005f) {
            val (wax, way, waz) = wholeRot.glAxisVector
            Matrix.setRotateM(moveRotMatrix, 0, wholeRot.glRotationAngleDeg * easedT, wax, way, waz)
            Matrix.multiplyMM(wholeCubeModelMat, 0, modelMatrix, 0, moveRotMatrix, 0)
        } else {
            System.arraycopy(modelMatrix, 0, wholeCubeModelMat, 0, 16)
        }

        val animAngleDeg = if (move != null && wholeRot == null && !reduceMotion) {
            UnifiedMoveInstruction.arrowKinematicsFor(move).layerSweepAngleDeg * easedT
        } else {
            0f
        }

        val state = cubeState
        val lowConf = lowConfidenceIndices
        val selected = selectedStickerIndex
        val useGlyphs = showColorblindGlyphs
        val activeFace = highlightTargetFace ?: move?.face

        // Draw all 27 cubies (26 outer + core)
        for (cx in -1..1) {
            for (cy in -1..1) {
                for (cz in -1..1) {
                    if (cx == 0 && cy == 0 && cz == 0) continue

                    // Apply single-layer rotation ONLY when demonstrating a face turn (never whole-cube rotation!)
                    Matrix.setIdentityM(cubieModelMatrix, 0)
                    if (move != null && wholeRot == null && isCubieInFace(cx, cy, cz, move.face) && abs(animAngleDeg) > 0.01f) {
                        val (ax, ay, az) = UnifiedMoveInstruction.outwardNormalFor(move.face)
                        Matrix.setRotateM(moveRotMatrix, 0, animAngleDeg, ax, ay, az)
                        Matrix.multiplyMM(scratchMatrix, 0, wholeCubeModelMat, 0, moveRotMatrix, 0)
                        Matrix.translateM(cubieModelMatrix, 0, scratchMatrix, 0, cx.toFloat(), cy.toFloat(), cz.toFloat())
                    } else {
                        Matrix.translateM(cubieModelMatrix, 0, wholeCubeModelMat, 0, cx.toFloat(), cy.toFloat(), cz.toFloat())
                    }

                    // 1. Draw dark graphite cubie plastic body
                    drawGeometry(
                        buffer = boxVertexBuffer!!,
                        vertexCount = 36,
                        localModel = cubieModelMatrix,
                        color = CUBIE_BODY_COLOR,
                        highlightMode = 0,
                        useGlyph = false,
                        glyphIndex = 0,
                        glyphDark = false
                    )

                    // 2. Draw stickers on exposed outer faces of this cubie
                    if (cy == 1) drawSticker(Face.U, cz + 1, cx + 1, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, 0f, 0.482f, 0f, -90f, 1f, 0f, 0f)
                    if (cy == -1) drawSticker(Face.D, 1 - cz, cx + 1, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, 0f, -0.482f, 0f, 90f, 1f, 0f, 0f)
                    if (cz == 1) drawSticker(Face.F, 1 - cy, cx + 1, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, 0f, 0f, 0.482f, 0f, 0f, 1f, 0f)
                    if (cz == -1) drawSticker(Face.B, 1 - cy, 1 - cx, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, 0f, 0f, -0.482f, 180f, 0f, 1f, 0f)
                    if (cx == 1) drawSticker(Face.R, 1 - cy, 1 - cz, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, 0.482f, 0f, 0f, 90f, 0f, 1f, 0f)
                    if (cx == -1) drawSticker(Face.L, 1 - cy, cz + 1, state, lowConf, selected, activeFace, useGlyphs, cubieModelMatrix, -0.482f, 0f, 0f, -90f, 0f, 1f, 0f)
                }
            }
        }

        // Draw in-scene 3D directional curved arrow around the active layer OR entire cube!
        if (wholeRot != null && wholeCubeArrowBuf != null) {
            CurvedArrowOverlayRenderer.buildWholeCubeArrowTransform(wholeRot, arrowTransform)
            drawInScene3DArrow(
                transform = arrowTransform,
                buf = wholeCubeArrowBuf!!,
                count = wholeCubeArrowCount,
                sweepPhase = cycle,
                r = 0.176f, g = 0.831f, b = 0.749f // Emerald-Cyan for whole-cube rotation
            )
        } else if (move != null && quarterArrowBuf != null && halfArrowBuf != null) {
            CurvedArrowOverlayRenderer.buildLayerArrowTransform(move, layerOffset = 1.02f, out = arrowTransform)
            val (cr, cg, cb) = if (isCorrectionMove) {
                Triple(0.961f, 0.620f, 0.043f)
            } else {
                Triple(0.220f, 0.741f, 0.973f)
            }
            val buf = if (move.isHalfTurn) halfArrowBuf!! else quarterArrowBuf!!
            val cnt = if (move.isHalfTurn) halfArrowCount else quarterArrowCount
            drawInScene3DArrow(arrowTransform, buf, cnt, sweepPhase = cycle, r = cr, g = cg, b = cb)
        }
    }

    private fun drawInScene3DArrow(
        transform: FloatArray,
        buf: FloatBuffer,
        count: Int,
        sweepPhase: Float,
        r: Float,
        g: Float,
        b: Float
    ) {
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)
        GLES30.glDepthMask(false)
        GLES30.glDisable(GLES30.GL_CULL_FACE)
        GLES30.glUseProgram(arrowProgram)
        GLES30.glUniform1f(uArrowOpacityLoc, 1.0f)
        GLES30.glUniform1f(uArrowSweepLoc, sweepPhase)

        // Contrast outline
        Matrix.scaleM(arrowOutlineMat, 0, transform, 0, 1.04f, 1.04f, 1.18f)
        Matrix.multiplyMM(scratchMatrix, 0, modelMatrix, 0, arrowOutlineMat, 0)
        Matrix.multiplyMM(cubieModelMatrix, 0, viewMatrix, 0, scratchMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, projectionMatrix, 0, cubieModelMatrix, 0)
        GLES30.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniform3f(uArrowColorLoc, 0.039f, 0.051f, 0.071f)
        GLES30.glUniform1i(uArrowIsOutlineLoc, 1)
        CurvedArrowOverlayRenderer.drawArrowBuffer(buf, count)

        // Luminous body
        Matrix.multiplyMM(scratchMatrix, 0, modelMatrix, 0, transform, 0)
        Matrix.multiplyMM(cubieModelMatrix, 0, viewMatrix, 0, scratchMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, projectionMatrix, 0, cubieModelMatrix, 0)
        GLES30.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniform3f(uArrowColorLoc, r, g, b)
        GLES30.glUniform1i(uArrowIsOutlineLoc, 0)
        CurvedArrowOverlayRenderer.drawArrowBuffer(buf, count)

        GLES30.glDepthMask(true)
        GLES30.glEnable(GLES30.GL_CULL_FACE)
    }

    private fun drawSticker(
        face: Face,
        row: Int,
        col: Int,
        state: CubeState,
        lowConf: Set<Int>,
        selected: Int?,
        activeTurnFace: Face?,
        useGlyphs: Boolean,
        cubieMatrix: FloatArray,
        tx: Float, ty: Float, tz: Float,
        rotDeg: Float, rx: Float, ry: Float, rz: Float
    ) {
        val stickerIdx = face.offset + row * 3 + col
        val color = state.stickers[stickerIdx]
        val stickerMat = FloatArray(16)
        Matrix.translateM(stickerMat, 0, cubieMatrix, 0, tx, ty, tz)
        if (abs(rotDeg) > 0.01f) {
            Matrix.rotateM(stickerMat, 0, rotDeg, rx, ry, rz)
        }
        val highlightMode = when {
            selected == stickerIdx -> 2 // Electric cyan selected ring
            stickerIdx in lowConf -> 1  // Pulsing amber low-confidence ring
            highlightFrontAndTopCenters && stickerIdx == Face.F.centerIndex -> 2 // Cyan Front center anchor
            highlightFrontAndTopCenters && stickerIdx == Face.U.centerIndex -> 4 // Emerald Top center anchor
            activeTurnFace == face -> 3 // Target turning face highlight!
            else -> 0
        }
        drawGeometry(
            buffer = quadVertexBuffer!!,
            vertexCount = 6,
            localModel = stickerMat,
            color = color.rgbFloat,
            highlightMode = highlightMode,
            useGlyph = useGlyphs,
            glyphIndex = color.ordinal,
            glyphDark = color.glyphDarkInk
        )
    }

    private fun drawGeometry(
        buffer: FloatBuffer,
        vertexCount: Int,
        localModel: FloatArray,
        color: FloatArray,
        highlightMode: Int,
        useGlyph: Boolean,
        glyphIndex: Int,
        glyphDark: Boolean
    ) {
        Matrix.multiplyMM(scratchMatrix, 0, viewMatrix, 0, localModel, 0)
        Matrix.multiplyMM(mvpMatrix, 0, projectionMatrix, 0, scratchMatrix, 0)

        GLES30.glUniformMatrix4fv(uMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniformMatrix4fv(uModelLoc, 1, false, localModel, 0)
        GLES30.glUniform3fv(uColorLoc, 1, color, 0)
        GLES30.glUniform1i(uHighlightModeLoc, highlightMode)
        GLES30.glUniform1i(uUseGlyphLoc, if (useGlyph) 1 else 0)
        GLES30.glUniform1i(uGlyphIndexLoc, glyphIndex)
        GLES30.glUniform1i(uGlyphDarkLoc, if (glyphDark) 1 else 0)

        val strideBytes = 8 * 4 // 3 pos + 3 normal + 2 uv
        buffer.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, strideBytes, buffer)

        buffer.position(3)
        GLES30.glEnableVertexAttribArray(1)
        GLES30.glVertexAttribPointer(1, 3, GLES30.GL_FLOAT, false, strideBytes, buffer)

        buffer.position(6)
        GLES30.glEnableVertexAttribArray(2)
        GLES30.glVertexAttribPointer(2, 2, GLES30.GL_FLOAT, false, strideBytes, buffer)

        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, vertexCount)

        GLES30.glDisableVertexAttribArray(0)
        GLES30.glDisableVertexAttribArray(1)
        GLES30.glDisableVertexAttribArray(2)
    }

    private fun isCubieInFace(cx: Int, cy: Int, cz: Int, face: Face): Boolean = when (face) {
        Face.U -> cy == 1
        Face.D -> cy == -1
        Face.R -> cx == 1
        Face.L -> cx == -1
        Face.F -> cz == 1
        Face.B -> cz == -1
    }

    private fun faceRotationAxis(face: Face): Triple<Float, Float, Float> = when (face) {
        Face.U -> Triple(0f, 1f, 0f)
        Face.D -> Triple(0f, -1f, 0f)
        Face.R -> Triple(1f, 0f, 0f)
        Face.L -> Triple(-1f, 0f, 0f)
        Face.F -> Triple(0f, 0f, 1f)
        Face.B -> Triple(0f, 0f, -1f)
    }

    private fun smoothStep(x: Float): Float {
        val c = x.coerceIn(0f, 1f)
        return c * c * (3f - 2f * c)
    }

    private fun shortestAngleDiff(from: Float, to: Float): Float {
        var diff = (to - from) % 360f
        if (diff > 180f) diff -= 360f
        if (diff < -180f) diff += 360f
        return diff
    }

    private fun buildColorblindGlyphAtlasTexture(): Int {
        val cellSize = 128
        val bmp = Bitmap.createBitmap(cellSize * 6, cellSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            textSize = 68f
            textAlign = Paint.Align.CENTER
            typeface = Typeface.DEFAULT_BOLD
        }
        val fm = paint.fontMetrics
        val baselineOffset = -(fm.ascent + fm.descent) / 2f
        CubeColor.ALL.forEachIndexed { idx, cubeColor ->
            val cx = idx * cellSize + cellSize / 2f
            val cy = cellSize / 2f + baselineOffset
            canvas.drawText(cubeColor.colorblindGlyph, cx, cy, paint)
        }
        val texIds = IntArray(1)
        GLES30.glGenTextures(1, texIds, 0)
        GLES30.glBindTexture(GLES30.GL_TEXTURE_2D, texIds[0])
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MIN_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_MAG_FILTER, GLES30.GL_LINEAR)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_S, GLES30.GL_CLAMP_TO_EDGE)
        GLES30.glTexParameteri(GLES30.GL_TEXTURE_2D, GLES30.GL_TEXTURE_WRAP_T, GLES30.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES30.GL_TEXTURE_2D, 0, bmp, 0)
        bmp.recycle()
        return texIds[0]
    }

    companion object {
        private val CUBIE_BODY_COLOR = floatArrayOf(0.068f, 0.086f, 0.122f)

        internal fun compileProgram(vsSrc: String, fsSrc: String): Int {
            val vs = compileShader(GLES30.GL_VERTEX_SHADER, vsSrc)
            val fs = compileShader(GLES30.GL_FRAGMENT_SHADER, fsSrc)
            val prog = GLES30.glCreateProgram()
            GLES30.glAttachShader(prog, vs)
            GLES30.glAttachShader(prog, fs)
            GLES30.glLinkProgram(prog)
            GLES30.glDeleteShader(vs)
            GLES30.glDeleteShader(fs)
            return prog
        }

        private fun compileShader(type: Int, src: String): Int {
            val s = GLES30.glCreateShader(type)
            GLES30.glShaderSource(s, src)
            GLES30.glCompileShader(s)
            return s
        }

        internal fun buildUnitBoxBuffer(h: Float): FloatBuffer {
            val data = floatArrayOf(
                // Front (+Z)
                -h, -h,  h,  0f, 0f, 1f, 0f, 1f,
                 h, -h,  h,  0f, 0f, 1f, 1f, 1f,
                 h,  h,  h,  0f, 0f, 1f, 1f, 0f,
                -h, -h,  h,  0f, 0f, 1f, 0f, 1f,
                 h,  h,  h,  0f, 0f, 1f, 1f, 0f,
                -h,  h,  h,  0f, 0f, 1f, 0f, 0f,
                // Back (-Z)
                 h, -h, -h,  0f, 0f,-1f, 0f, 1f,
                -h, -h, -h,  0f, 0f,-1f, 1f, 1f,
                -h,  h, -h,  0f, 0f,-1f, 1f, 0f,
                 h, -h, -h,  0f, 0f,-1f, 0f, 1f,
                -h,  h, -h,  0f, 0f,-1f, 1f, 0f,
                 h,  h, -h,  0f, 0f,-1f, 0f, 0f,
                // Right (+X)
                 h, -h,  h,  1f, 0f, 0f, 0f, 1f,
                 h, -h, -h,  1f, 0f, 0f, 1f, 1f,
                 h,  h, -h,  1f, 0f, 0f, 1f, 0f,
                 h, -h,  h,  1f, 0f, 0f, 0f, 1f,
                 h,  h, -h,  1f, 0f, 0f, 1f, 0f,
                 h,  h,  h,  1f, 0f, 0f, 0f, 0f,
                // Left (-X)
                -h, -h, -h, -1f, 0f, 0f, 0f, 1f,
                -h, -h,  h, -1f, 0f, 0f, 1f, 1f,
                -h,  h,  h, -1f, 0f, 0f, 1f, 0f,
                -h, -h, -h, -1f, 0f, 0f, 0f, 1f,
                -h,  h,  h, -1f, 0f, 0f, 1f, 0f,
                -h,  h, -h, -1f, 0f, 0f, 0f, 0f,
                // Top (+Y)
                -h,  h,  h,  0f, 1f, 0f, 0f, 1f,
                 h,  h,  h,  0f, 1f, 0f, 1f, 1f,
                 h,  h, -h,  0f, 1f, 0f, 1f, 0f,
                -h,  h,  h,  0f, 1f, 0f, 0f, 1f,
                 h,  h, -h,  0f, 1f, 0f, 1f, 0f,
                -h,  h, -h,  0f, 1f, 0f, 0f, 0f,
                // Bottom (-Y)
                -h, -h, -h,  0f,-1f, 0f, 0f, 1f,
                 h, -h, -h,  0f,-1f, 0f, 1f, 1f,
                 h, -h,  h,  0f,-1f, 0f, 1f, 0f,
                -h, -h, -h,  0f,-1f, 0f, 0f, 1f,
                 h, -h,  h,  0f,-1f, 0f, 1f, 0f,
                -h, -h,  h,  0f,-1f, 0f, 0f, 0f
            )
            return ByteBuffer.allocateDirect(data.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply { put(data); position(0) }
        }

        private fun buildStickerQuadBuffer(h: Float): FloatBuffer {
            val data = floatArrayOf(
                -h, -h, 0f, 0f, 0f, 1f, 0f, 1f,
                 h, -h, 0f, 0f, 0f, 1f, 1f, 1f,
                 h,  h, 0f, 0f, 0f, 1f, 1f, 0f,
                -h, -h, 0f, 0f, 0f, 1f, 0f, 1f,
                 h,  h, 0f, 0f, 0f, 1f, 1f, 0f,
                -h,  h, 0f, 0f, 0f, 1f, 0f, 0f
            )
            return ByteBuffer.allocateDirect(data.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply { put(data); position(0) }
        }

        private const val VERTEX_SHADER = """#version 300 es
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec3 aNormal;
            layout(location = 2) in vec2 aUv;
            uniform mat4 uMVP;
            uniform mat4 uModel;
            out vec3 vNormal;
            out vec3 vWorldPos;
            out vec2 vUv;
            void main() {
                vec4 worldPos = uModel * vec4(aPos, 1.0);
                vWorldPos = worldPos.xyz;
                vNormal = normalize(mat3(uModel) * aNormal);
                vUv = aUv;
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        private const val FRAGMENT_SHADER = """#version 300 es
            precision mediump float;
            in vec3 vNormal;
            in vec3 vWorldPos;
            in vec2 vUv;
            uniform vec3 uBaseColor;
            uniform vec3 uRimColor;
            uniform vec3 uCameraPos;
            uniform int uHighlightMode;
            uniform float uTime;
            uniform int uUseGlyph;
            uniform int uGlyphIndex;
            uniform int uGlyphDark;
            uniform sampler2D uGlyphAtlas;
            out vec4 fragColor;

            void main() {
                // Rounded sticker corner mask when drawing stickers (uHighlightMode >= 0 & uv active)
                vec2 p = abs(vUv - vec2(0.5)) * 2.0;
                float cornerDist = length(max(p - vec2(0.78), vec2(0.0)));
                if (cornerDist > 0.22) {
                    discard;
                }

                vec3 N = normalize(vNormal);
                vec3 V = normalize(uCameraPos - vWorldPos);
                vec3 L1 = normalize(vec3(3.2, 4.5, 6.0));
                vec3 L2 = normalize(vec3(-4.0, -2.0, 3.0));

                float diff1 = max(dot(N, L1), 0.0);
                float diff2 = max(dot(N, L2), 0.0) * 0.28;
                vec3 H = normalize(L1 + V);
                float spec = pow(max(dot(N, H), 0.0), 36.0) * 0.24;
                float fresnel = pow(1.0 - max(dot(N, V), 0.0), 3.2) * 0.22;

                vec3 col = uBaseColor * (0.36 + 0.64 * diff1 + diff2) + vec3(spec) + uRimColor * fresnel;

                // Optional WCAG colorblind symbol overlay
                if (uUseGlyph == 1) {
                    vec2 atlasUv = vec2((float(uGlyphIndex) + vUv.x) / 6.0, vUv.y);
                    float mask = texture(uGlyphAtlas, atlasUv).a;
                    vec3 glyphInk = (uGlyphDark == 1) ? vec3(0.039, 0.051, 0.071) : vec3(0.98, 0.99, 1.0);
                    col = mix(col, glyphInk, mask * 0.92);
                }

                // Highlight borders:
                // 1 = pulsing amber low-confidence, 2 = electric cyan selected/front anchor,
                // 3 = target turning face luminous rim, 4 = emerald top center anchor
                float edge = max(p.x, p.y);
                if (uHighlightMode == 1 && edge > 0.78) {
                    float pulse = 0.55 + 0.45 * sin(uTime * 5.2);
                    col = mix(col, vec3(0.961, 0.620, 0.043), 0.85 * pulse);
                } else if (uHighlightMode == 2 && edge > 0.74) {
                    col = vec3(0.220, 0.741, 0.973);
                } else if (uHighlightMode == 3) {
                    float pulse = 0.65 + 0.35 * sin(uTime * 4.0);
                    if (edge > 0.80) {
                        col = mix(col, vec3(0.220, 0.741, 0.973), 0.82 * pulse);
                    } else {
                        col = mix(col, vec3(0.220, 0.741, 0.973), 0.09 * pulse);
                    }
                } else if (uHighlightMode == 4 && edge > 0.72) {
                    col = vec3(0.133, 0.773, 0.369);
                }

                fragColor = vec4(col, 1.0);
            }
        """
    }
}
