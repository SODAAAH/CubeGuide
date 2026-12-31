package com.cubeguide.app.render

import android.graphics.Bitmap
import android.graphics.Canvas
import android.graphics.Paint
import android.graphics.Typeface
import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.GLUtils
import android.opengl.Matrix
import android.util.Log
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.WholeCubeRotationStep
import com.cubeguide.app.system.GraphicsPath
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
 * Dual-path native OpenGL ES 2.0 (baseline) & OpenGL ES 3.0+ (enhanced) renderer for CubeGuide's
 * interactive 3D Rubik's Cube.
 *
 * - BASELINE_GLES2: GLSL ES 1.00, single-directional diffuse+ambient lighting, 64px glyph atlas,
 *   18-segment simplified arrows, single-pass arrow draw, zero per-frame allocations.
 * - ENHANCED_GLES3: GLSL ES 3.00, Blinn-Phong + Fresnel rim lighting, pulsing highlights,
 *   128px glyph atlas, 36-segment contrast-outlined glowing curved arrows, 60/120 Hz capable.
 * - Automatically falls back to BASELINE_GLES2 shaders if an OEM GLES3 driver fails compilation.
 */
class Cube3DRenderer(
    private val backgroundColor: FloatArray = floatArrayOf(0.039f, 0.051f, 0.071f, 1.0f), // #0A0D12
    @Volatile var ambientAutoSpin: Boolean = false,
    @Volatile var emeraldCelebrationHalo: Boolean = false,
    @Volatile var targetViewportFill: Float = 0.56f,
    private val requestedGraphicsPath: GraphicsPath = GraphicsPath.ENHANCED_GLES3,
    private val useCompactGlyphAtlas: Boolean = requestedGraphicsPath == GraphicsPath.BASELINE_GLES2,
    @Volatile var targetFps: Int = 0,
    private val onGpuInfoDetected: ((String?, String?) -> Unit)? = null
) : GLSurfaceView.Renderer {

    @Volatile var activeGraphicsPath: GraphicsPath = requestedGraphicsPath
        private set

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
    @Volatile var animationSpeed: AnimationSpeed = AnimationSpeed.NORMAL
    @Volatile var oneShotDemo: Boolean = true
    @Volatile var animationPaused: Boolean = false
    @Volatile var reduceMotion: Boolean = false
    @Volatile var onDemoAnimationComplete: (() -> Unit)? = null

    // Camera orbit angles (degrees)
    @Volatile var yawDeg: Float = -34f
    @Volatile var pitchDeg: Float = 24f
    @Volatile private var targetYawDeg: Float? = null
    @Volatile private var targetPitchDeg: Float? = null
    @Volatile private var animPhaseSec: Float = 0f
    @Volatile private var lastAnimKey: Any? = null
    @Volatile private var completionNotified: Boolean = false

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
    private val stickerMatrix = FloatArray(16)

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
    private var quarterOutlineBuf: FloatBuffer? = null
    private var quarterOutlineCount = 0
    private var halfArrowBuf: FloatBuffer? = null
    private var halfArrowCount = 0
    private var halfOutlineBuf: FloatBuffer? = null
    private var halfOutlineCount = 0
    private var wholeCubeArrowBuf: FloatBuffer? = null
    private var wholeCubeArrowCount = 0
    private var wholeCubeOutlineBuf: FloatBuffer? = null
    private var wholeCubeOutlineCount = 0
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
        completionNotified = false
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
        GLES20.glClearColor(backgroundColor[0], backgroundColor[1], backgroundColor[2], backgroundColor[3])
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
        GLES20.glCullFace(GLES20.GL_BACK)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

        if (gl != null && onGpuInfoDetected != null) {
            try {
                val rendererStr = gl.glGetString(GL10.GL_RENDERER)
                val extStr = gl.glGetString(GL10.GL_EXTENSIONS)
                onGpuInfoDetected.invoke(rendererStr, extStr)
            } catch (_: Throwable) {
            }
        }

        val cubeAttribs = listOf(0 to "aPos", 1 to "aNormal", 2 to "aUv")
        var useEnhanced = requestedGraphicsPath == GraphicsPath.ENHANCED_GLES3
        var prog = if (useEnhanced) {
            compileProgram(VERTEX_SHADER_GLES3, FRAGMENT_SHADER_GLES3, cubeAttribs)
        } else {
            0
        }
        if (prog == 0) {
            useEnhanced = false
            prog = compileProgram(VERTEX_SHADER_GLES2, FRAGMENT_SHADER_GLES2, cubeAttribs)
        }
        activeGraphicsPath = if (useEnhanced) GraphicsPath.ENHANCED_GLES3 else GraphicsPath.BASELINE_GLES2
        shaderProgram = prog

        uMvpLoc = GLES20.glGetUniformLocation(shaderProgram, "uMVP")
        uModelLoc = GLES20.glGetUniformLocation(shaderProgram, "uModel")
        uColorLoc = GLES20.glGetUniformLocation(shaderProgram, "uBaseColor")
        uRimColorLoc = GLES20.glGetUniformLocation(shaderProgram, "uRimColor")
        uCameraPosLoc = GLES20.glGetUniformLocation(shaderProgram, "uCameraPos")
        uHighlightModeLoc = GLES20.glGetUniformLocation(shaderProgram, "uHighlightMode")
        uTimeLoc = GLES20.glGetUniformLocation(shaderProgram, "uTime")
        uUseGlyphLoc = GLES20.glGetUniformLocation(shaderProgram, "uUseGlyph")
        uGlyphIndexLoc = GLES20.glGetUniformLocation(shaderProgram, "uGlyphIndex")
        uGlyphDarkLoc = GLES20.glGetUniformLocation(shaderProgram, "uGlyphDark")
        uGlyphTexLoc = GLES20.glGetUniformLocation(shaderProgram, "uGlyphAtlas")

        boxVertexBuffer = buildUnitBoxBuffer(0.475f)
        quadVertexBuffer = buildStickerQuadBuffer(0.405f)
        glyphTextureId = buildColorblindGlyphAtlasTexture(compact = useCompactGlyphAtlas || !useEnhanced)

        val arrowAttribs = listOf(0 to "aPos", 1 to "aUv")
        arrowProgram = if (useEnhanced) {
            val p3 = compileProgram(
                CurvedArrowOverlayRenderer.ARROW_VS_GLES3,
                CurvedArrowOverlayRenderer.ARROW_FS_GLES3,
                arrowAttribs
            )
            if (p3 != 0) p3 else compileProgram(
                CurvedArrowOverlayRenderer.ARROW_VS_GLES2,
                CurvedArrowOverlayRenderer.ARROW_FS_GLES2,
                arrowAttribs
            )
        } else {
            compileProgram(
                CurvedArrowOverlayRenderer.ARROW_VS_GLES2,
                CurvedArrowOverlayRenderer.ARROW_FS_GLES2,
                arrowAttribs
            )
        }
        uArrowMvpLoc = GLES20.glGetUniformLocation(arrowProgram, "uMVP")
        uArrowColorLoc = GLES20.glGetUniformLocation(arrowProgram, "uColor")
        uArrowOpacityLoc = GLES20.glGetUniformLocation(arrowProgram, "uOpacity")
        uArrowSweepLoc = GLES20.glGetUniformLocation(arrowProgram, "uSweepPhase")
        uArrowIsOutlineLoc = GLES20.glGetUniformLocation(arrowProgram, "uIsOutline")

        // Cube spans [-1.5, 1.5]^3; corner diagonal radius = 1.5 * sqrt(2) = 2.121.
        // Keep arrow inner edge >= 2.12 so zero triangles slice through cube corners!
        val segs = if (useEnhanced) 32 else 18
        val (qBuf, qCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.40f,
            ribbonHalfWidth = 0.115f,
            sweepDeg = 118f,
            doubleHead = false,
            segments = segs
        )
        quarterArrowBuf = qBuf
        quarterArrowCount = qCnt
        val (qOutBuf, qOutCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.40f,
            ribbonHalfWidth = 0.115f,
            sweepDeg = 118f,
            doubleHead = false,
            segments = segs,
            outlineExpand = 0.035f
        )
        quarterOutlineBuf = qOutBuf
        quarterOutlineCount = qOutCnt

        val (hBuf, hCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.44f,
            ribbonHalfWidth = 0.115f,
            sweepDeg = 192f,
            doubleHead = false,
            segments = segs
        )
        halfArrowBuf = hBuf
        halfArrowCount = hCnt
        val (hOutBuf, hOutCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.44f,
            ribbonHalfWidth = 0.115f,
            sweepDeg = 192f,
            doubleHead = false,
            segments = segs,
            outlineExpand = 0.035f
        )
        halfOutlineBuf = hOutBuf
        halfOutlineCount = hOutCnt

        val (wBuf, wCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.66f,
            ribbonHalfWidth = 0.130f,
            sweepDeg = 155f,
            doubleHead = false,
            segments = segs
        )
        wholeCubeArrowBuf = wBuf
        wholeCubeArrowCount = wCnt
        val (wOutBuf, wOutCnt) = CurvedArrowOverlayRenderer.buildCurvedRibbonArrow(
            radius = 2.66f,
            ribbonHalfWidth = 0.130f,
            sweepDeg = 155f,
            doubleHead = false,
            segments = segs,
            outlineExpand = 0.040f
        )
        wholeCubeOutlineBuf = wOutBuf
        wholeCubeOutlineCount = wOutCnt

        startTimeNs = System.nanoTime()
        lastFrameNs = startTimeNs
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        viewportWidth = max(1, width)
        viewportHeight = max(1, height)
        GLES20.glViewport(0, 0, viewportWidth, viewportHeight)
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

        GLES20.glClearColor(backgroundColor[0], backgroundColor[1], backgroundColor[2], backgroundColor[3])
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        if (shaderProgram == 0) return
        GLES20.glUseProgram(shaderProgram)
        if (uTimeLoc >= 0) GLES20.glUniform1f(uTimeLoc, elapsedSec)
        if (uCameraPosLoc >= 0) GLES20.glUniform3f(uCameraPosLoc, 0f, 0f, cameraDistance)
        if (uRimColorLoc >= 0) {
            if (emeraldCelebrationHalo) {
                GLES20.glUniform3f(uRimColorLoc, 0.133f, 0.773f, 0.369f) // #22C55E
            } else {
                GLES20.glUniform3f(uRimColorLoc, 0.220f, 0.741f, 0.973f) // #38BDF8
            }
        }

        GLES20.glActiveTexture(GLES20.GL_TEXTURE0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, glyphTextureId)
        if (uGlyphTexLoc >= 0) GLES20.glUniform1i(uGlyphTexLoc, 0)

        // Base cube orientation matrix
        Matrix.setIdentityM(modelMatrix, 0)
        Matrix.rotateM(modelMatrix, 0, pitchDeg, 1f, 0f, 0f)
        Matrix.rotateM(modelMatrix, 0, yawDeg, 0f, 1f, 0f)

        // Advance single-move / single-rotation demonstration animation:
        // Plays EXACTLY ONE turn from 0% -> 100% and STOPS at the expected resulting state
        // (Replay resets cleanly to 0% without advancing the solver).
        val move = animatedMove
        val wholeRot = animatedWholeCubeRotation
        val currentAnimKey: Any? = wholeRot ?: move
        if (currentAnimKey != lastAnimKey) {
            lastAnimKey = currentAnimKey
            animPhaseSec = 0f
            completionNotified = false
        }

        val resolvedSpeed = if (animationSpeed == AnimationSpeed.NORMAL && slowMotion) {
            AnimationSpeed.SLOW
        } else {
            animationSpeed
        }
        val baseDurationSec = when {
            wholeRot != null -> 1.80f
            move?.isHalfTurn == true -> 1.75f
            else -> 1.45f
        }
        val durationSec = computeOneShotDurationSec(baseDurationSec, resolvedSpeed)

        val easedT: Float
        if (move == null && wholeRot == null) {
            easedT = 0f
        } else if (oneShotDemo) {
            if (!animationPaused && !reduceMotion) {
                animPhaseSec = (animPhaseSec + dt).coerceAtMost(durationSec + 0.5f)
            }
            val eval = evaluateOneShotPhase(animPhaseSec, durationSec, reduceMotion)
            easedT = eval.easedProgress
            if (eval.isComplete && !completionNotified) {
                completionNotified = true
                onDemoAnimationComplete?.invoke()
            }
        } else {
            val cycleSec = durationSec + 0.75f
            if (!animationPaused && !reduceMotion) {
                animPhaseSec = (animPhaseSec + dt) % cycleSec
            }
            val eval = evaluateOneShotPhase(animPhaseSec, durationSec, reduceMotion)
            easedT = eval.easedProgress
            if (eval.isComplete && !completionNotified) {
                completionNotified = true
                onDemoAnimationComplete?.invoke()
            }
        }

        val arrowSweepPhase = if (animationPaused || reduceMotion) {
            0.55f
        } else {
            val pulsePeriod = if (resolvedSpeed == AnimationSpeed.VERY_SLOW) 2.2f else 1.45f
            ((elapsedSec % pulsePeriod) / pulsePeriod)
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

        // Draw bold volumetric in-scene 3D directional curved arrow around the active layer OR entire cube!
        if (wholeRot != null && wholeCubeArrowBuf != null && wholeCubeOutlineBuf != null) {
            CurvedArrowOverlayRenderer.buildWholeCubeArrowTransform(wholeRot, arrowTransform)
            val wc = ArrowContrastMetrics.WHOLE_CUBE_EMERALD
            drawInScene3DArrow(
                transform = arrowTransform,
                buf = wholeCubeArrowBuf!!,
                count = wholeCubeArrowCount,
                outlineBuf = wholeCubeOutlineBuf!!,
                outlineCount = wholeCubeOutlineCount,
                sweepPhase = arrowSweepPhase,
                r = wc[0], g = wc[1], b = wc[2]
            )
        } else if (move != null && quarterArrowBuf != null && halfArrowBuf != null && quarterOutlineBuf != null && halfOutlineBuf != null) {
            val layerOffset = if (move.face == Face.F || move.face == Face.B) 1.56f else 1.06f
            CurvedArrowOverlayRenderer.buildLayerArrowTransform(move, layerOffset = layerOffset, out = arrowTransform)
            val core = if (isCorrectionMove) ArrowContrastMetrics.WARNING_AMBER else ArrowContrastMetrics.ELECTRIC_CYAN_CORE
            val buf = if (move.isHalfTurn) halfArrowBuf!! else quarterArrowBuf!!
            val cnt = if (move.isHalfTurn) halfArrowCount else quarterArrowCount
            val outBuf = if (move.isHalfTurn) halfOutlineBuf!! else quarterOutlineBuf!!
            val outCnt = if (move.isHalfTurn) halfOutlineCount else quarterOutlineCount
            drawInScene3DArrow(arrowTransform, buf, cnt, outBuf, outCnt, sweepPhase = arrowSweepPhase, r = core[0], g = core[1], b = core[2])
        }

        // Optional lightweight frame pacing for LOW/MID devices (0 = unconstrained 60/120 Hz VSync)
        val fpsCap = targetFps
        if (fpsCap > 0) {
            val frameBudgetMs = 1000L / fpsCap
            val spentMs = (System.nanoTime() - nowNs) / 1_000_000L
            val sleepMs = frameBudgetMs - spentMs
            if (sleepMs in 2L..40L) {
                try {
                    Thread.sleep(sleepMs)
                } catch (_: InterruptedException) {
                }
            }
        }
    }

    private fun drawInScene3DArrow(
        transform: FloatArray,
        buf: FloatBuffer,
        count: Int,
        outlineBuf: FloatBuffer,
        outlineCount: Int,
        sweepPhase: Float,
        r: Float,
        g: Float,
        b: Float
    ) {
        if (arrowProgram == 0) return
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)
        GLES20.glDepthMask(false)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glUseProgram(arrowProgram)
        if (uArrowOpacityLoc >= 0) GLES20.glUniform1f(uArrowOpacityLoc, 1.0f)
        if (uArrowSweepLoc >= 0) GLES20.glUniform1f(uArrowSweepLoc, sweepPhase)

        Matrix.multiplyMM(scratchMatrix, 0, modelMatrix, 0, transform, 0)
        Matrix.multiplyMM(cubieModelMatrix, 0, viewMatrix, 0, scratchMatrix, 0)
        Matrix.multiplyMM(mvpMatrix, 0, projectionMatrix, 0, cubieModelMatrix, 0)
        GLES20.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)

        // High-contrast dark obsidian outline on BOTH GLES 2.0 and GLES 3.0 with polygon offset
        // so the dark border cleanly frames the core with zero Z-fighting seams at the arrowhead tip.
        val outCol = ArrowContrastMetrics.OBSIDIAN_OUTLINE
        GLES20.glEnable(GLES20.GL_POLYGON_OFFSET_FILL)
        GLES20.glPolygonOffset(2.5f, 2.5f)
        GLES20.glUniform3f(uArrowColorLoc, outCol[0], outCol[1], outCol[2])
        if (uArrowIsOutlineLoc >= 0) GLES20.glUniform1i(uArrowIsOutlineLoc, 1)
        CurvedArrowOverlayRenderer.drawArrowBuffer(outlineBuf, outlineCount)
        GLES20.glDisable(GLES20.GL_POLYGON_OFFSET_FILL)

        // Luminous volumetric arrow core
        GLES20.glUniform3f(uArrowColorLoc, r, g, b)
        if (uArrowIsOutlineLoc >= 0) GLES20.glUniform1i(uArrowIsOutlineLoc, 0)
        CurvedArrowOverlayRenderer.drawArrowBuffer(buf, count)

        GLES20.glDepthMask(true)
        GLES20.glEnable(GLES20.GL_CULL_FACE)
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
        Matrix.translateM(stickerMatrix, 0, cubieMatrix, 0, tx, ty, tz)
        if (abs(rotDeg) > 0.01f) {
            Matrix.rotateM(stickerMatrix, 0, rotDeg, rx, ry, rz)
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
            localModel = stickerMatrix,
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

        GLES20.glUniformMatrix4fv(uMvpLoc, 1, false, mvpMatrix, 0)
        if (uModelLoc >= 0) GLES20.glUniformMatrix4fv(uModelLoc, 1, false, localModel, 0)
        GLES20.glUniform3fv(uColorLoc, 1, color, 0)
        if (uHighlightModeLoc >= 0) GLES20.glUniform1i(uHighlightModeLoc, highlightMode)
        if (uUseGlyphLoc >= 0) GLES20.glUniform1i(uUseGlyphLoc, if (useGlyph) 1 else 0)
        if (uGlyphIndexLoc >= 0) GLES20.glUniform1i(uGlyphIndexLoc, glyphIndex)
        if (uGlyphDarkLoc >= 0) GLES20.glUniform1i(uGlyphDarkLoc, if (glyphDark) 1 else 0)

        val strideBytes = 8 * 4 // 3 pos + 3 normal + 2 uv
        buffer.position(0)
        GLES20.glEnableVertexAttribArray(0)
        GLES20.glVertexAttribPointer(0, 3, GLES20.GL_FLOAT, false, strideBytes, buffer)

        buffer.position(3)
        GLES20.glEnableVertexAttribArray(1)
        GLES20.glVertexAttribPointer(1, 3, GLES20.GL_FLOAT, false, strideBytes, buffer)

        buffer.position(6)
        GLES20.glEnableVertexAttribArray(2)
        GLES20.glVertexAttribPointer(2, 2, GLES20.GL_FLOAT, false, strideBytes, buffer)

        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, vertexCount)

        GLES20.glDisableVertexAttribArray(0)
        GLES20.glDisableVertexAttribArray(1)
        GLES20.glDisableVertexAttribArray(2)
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

    private fun buildColorblindGlyphAtlasTexture(compact: Boolean): Int {
        val cellSize = if (compact) 64 else 128
        val bmp = Bitmap.createBitmap(cellSize * 6, cellSize, Bitmap.Config.ARGB_8888)
        val canvas = Canvas(bmp)
        val paint = Paint(Paint.ANTI_ALIAS_FLAG).apply {
            color = android.graphics.Color.WHITE
            textSize = if (compact) 34f else 68f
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
        GLES20.glGenTextures(1, texIds, 0)
        GLES20.glBindTexture(GLES20.GL_TEXTURE_2D, texIds[0])
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MIN_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_MAG_FILTER, GLES20.GL_LINEAR)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_S, GLES20.GL_CLAMP_TO_EDGE)
        GLES20.glTexParameteri(GLES20.GL_TEXTURE_2D, GLES20.GL_TEXTURE_WRAP_T, GLES20.GL_CLAMP_TO_EDGE)
        GLUtils.texImage2D(GLES20.GL_TEXTURE_2D, 0, bmp, 0)
        bmp.recycle()
        return texIds[0]
    }

    data class OneShotPhaseEvaluation(
        val easedProgress: Float,
        val isComplete: Boolean
    )

    companion object {
        private const val TAG = "CubeGuideGL"
        private val CUBIE_BODY_COLOR = floatArrayOf(0.068f, 0.086f, 0.122f)

        /**
         * Computes the duration of a single-move or single-rotation demonstration at the
         * requested beginner playback speed (Normal / Slow / Very Slow).
         */
        fun computeOneShotDurationSec(baseDurationSec: Float, speed: AnimationSpeed): Float =
            (baseDurationSec / speed.speedMultiplier.coerceAtLeast(0.15f)).coerceIn(0.6f, 8.0f)

        /**
         * Evaluates a single-move one-shot animation:
         *  - Brief lead-in hold at 0.0 so the user sees the exact starting cube state.
         *  - Smooth eased single rotation from 0.0 -> 1.0.
         *  - STOPS and HOLDS at 1.0 (exact resulting state) until the user taps Replay or advances.
         */
        fun evaluateOneShotPhase(
            elapsedSec: Float,
            durationSec: Float,
            reduceMotion: Boolean
        ): OneShotPhaseEvaluation {
            if (reduceMotion) return OneShotPhaseEvaluation(easedProgress = 1f, isComplete = true)
            val safeDur = durationSec.coerceAtLeast(0.25f)
            val norm = (elapsedSec / safeDur).coerceIn(0f, 1f)
            if (norm < 0.16f) return OneShotPhaseEvaluation(0f, false)
            if (norm >= 0.88f) return OneShotPhaseEvaluation(1f, true)
            val t = ((norm - 0.16f) / 0.72f).coerceIn(0f, 1f)
            val smooth = t * t * (3f - 2f * t)
            return OneShotPhaseEvaluation(smooth, false)
        }

        /**
         * Compiles & links a GLSL program with explicit attribute locations (`glBindAttribLocation`)
         * and strict status checking so GLES 2.0 and GLES 3.0 shaders both work cleanly without
         * relying on `layout(location = ...)` support. Returns 0 on failure for automatic fallback.
         */
        internal fun compileProgram(
            vsSrc: String,
            fsSrc: String,
            attribBindings: List<Pair<Int, String>> = emptyList()
        ): Int {
            val vs = compileShader(GLES20.GL_VERTEX_SHADER, vsSrc)
            if (vs == 0) return 0
            val fs = compileShader(GLES20.GL_FRAGMENT_SHADER, fsSrc)
            if (fs == 0) {
                GLES20.glDeleteShader(vs)
                return 0
            }
            val prog = GLES20.glCreateProgram()
            GLES20.glAttachShader(prog, vs)
            GLES20.glAttachShader(prog, fs)
            for ((loc, name) in attribBindings) {
                GLES20.glBindAttribLocation(prog, loc, name)
            }
            GLES20.glLinkProgram(prog)
            val linkStatus = IntArray(1)
            GLES20.glGetProgramiv(prog, GLES20.GL_LINK_STATUS, linkStatus, 0)
            GLES20.glDeleteShader(vs)
            GLES20.glDeleteShader(fs)
            if (linkStatus[0] == 0) {
                Log.w(TAG, "Shader link failed: ${GLES20.glGetProgramInfoLog(prog)}")
                GLES20.glDeleteProgram(prog)
                return 0
            }
            return prog
        }

        private fun compileShader(type: Int, src: String): Int {
            val s = GLES20.glCreateShader(type)
            GLES20.glShaderSource(s, src)
            GLES20.glCompileShader(s)
            val compiled = IntArray(1)
            GLES20.glGetShaderiv(s, GLES20.GL_COMPILE_STATUS, compiled, 0)
            if (compiled[0] == 0) {
                Log.w(TAG, "Shader compile failed: ${GLES20.glGetShaderInfoLog(s)}")
                GLES20.glDeleteShader(s)
                return 0
            }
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

        // ---- Baseline OpenGL ES 2.0 Shaders (GLSL ES 1.00 — low-end & older GPU safe) ----
        internal const val VERTEX_SHADER_GLES2 = """
            attribute vec3 aPos;
            attribute vec3 aNormal;
            attribute vec2 aUv;
            uniform mat4 uMVP;
            uniform mat4 uModel;
            varying vec3 vNormal;
            varying vec2 vUv;
            void main() {
                vNormal = normalize((uModel * vec4(aNormal, 0.0)).xyz);
                vUv = aUv;
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val FRAGMENT_SHADER_GLES2 = """
            precision mediump float;
            varying vec3 vNormal;
            varying vec2 vUv;
            uniform vec3 uBaseColor;
            uniform int uHighlightMode;
            uniform int uUseGlyph;
            uniform int uGlyphIndex;
            uniform int uGlyphDark;
            uniform sampler2D uGlyphAtlas;

            void main() {
                vec2 p = abs(vUv - vec2(0.5)) * 2.0;
                float cornerDist = length(max(p - vec2(0.78), vec2(0.0)));
                if (cornerDist > 0.22) {
                    discard;
                }

                vec3 N = normalize(vNormal);
                vec3 L1 = normalize(vec3(3.2, 4.5, 6.0));
                float diff = max(dot(N, L1), 0.0);
                vec3 col = uBaseColor * (0.48 + 0.52 * diff);

                if (uUseGlyph == 1) {
                    vec2 atlasUv = vec2((float(uGlyphIndex) + vUv.x) / 6.0, vUv.y);
                    float mask = texture2D(uGlyphAtlas, atlasUv).a;
                    vec3 glyphInk = (uGlyphDark == 1) ? vec3(0.039, 0.051, 0.071) : vec3(0.98, 0.99, 1.0);
                    col = mix(col, glyphInk, mask * 0.92);
                }

                float edge = max(p.x, p.y);
                if (uHighlightMode == 1 && edge > 0.78) {
                    col = vec3(0.961, 0.620, 0.043);
                } else if (uHighlightMode == 2 && edge > 0.74) {
                    col = vec3(0.220, 0.741, 0.973);
                } else if (uHighlightMode == 3 && edge > 0.80) {
                    col = vec3(0.220, 0.741, 0.973);
                } else if (uHighlightMode == 4 && edge > 0.72) {
                    col = vec3(0.133, 0.773, 0.369);
                }

                gl_FragColor = vec4(col, 1.0);
            }
        """

        // ---- Enhanced OpenGL ES 3.0 Shaders (Blinn-Phong + Fresnel rim + animated pulse) ----
        internal const val VERTEX_SHADER_GLES3 = """#version 300 es
            in vec3 aPos;
            in vec3 aNormal;
            in vec2 aUv;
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

        internal const val FRAGMENT_SHADER_GLES3 = """#version 300 es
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

                vec3 col = uBaseColor * (0.42 + 0.58 * diff1 + diff2) + vec3(spec) + uRimColor * fresnel;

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
