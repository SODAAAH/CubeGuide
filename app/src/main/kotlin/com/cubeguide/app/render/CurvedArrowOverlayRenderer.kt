package com.cubeguide.app.render

import android.opengl.GLES30
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.WholeCubeAxis
import com.cubeguide.app.model.WholeCubeRotationStep
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.sin

/**
 * Transparent OpenGL ES 3.0 AR overlay renderer composited pixel-accurately over CameraX live video.
 *
 * Driven directly by `UnifiedMoveInstruction` so it can NEVER disagree with the 3D instruction cube:
 *  - Pass 1: Depth-only occlusion cube matching the physical 57 mm puzzle (`glColorMask(false,...)`).
 *  - Pass 2: High-contrast hollow perimeter highlight frame on the exact physical target face
 *            (keeps inner 85% of sticker colors crisp and unobstructed!).
 *  - Pass 3: Luminous dark-rimmed curved 3D directional arrow:
 *              • Quarter-turn (90° CW / CCW): 132° sweep with crisp single arrowhead.
 *              • Half-turn (180°): 195° sweep with distinct double-chevron arrowhead.
 *              • Undo correction: high-contrast Warning Amber (#F59E0B).
 *              • Whole-cube rotation: wider center-mounted Emerald-Cyan (#2DD4BF) orbital arc
 *                unmistakably distinct from turning a single outer layer.
 *  - Smoothly fades to 0% opacity when tracking is lost — never displays an inaccurate ghost arrow.
 */
class CurvedArrowOverlayRenderer : GLSurfaceView.Renderer {

    @Volatile var trackingLocked: Boolean = false
    @Volatile var currentViewMove: CubeMove? = null
    @Volatile var currentWholeCubeRotation: WholeCubeRotationStep? = null
    @Volatile var isCorrectionMove: Boolean = false
    @Volatile var isPaused: Boolean = false
    @Volatile var reduceMotion: Boolean = false

    private val poseLock = Any()
    private val modelViewMatrix = FloatArray(16).apply { Matrix.setIdentityM(this, 0) }
    private val projectionMatrix = FloatArray(16).apply { Matrix.setIdentityM(this, 0) }
    private var hasValidMatrices = false

    private var occlusionProgram = 0
    private var arrowProgram = 0
    private var uOccMvpLoc = 0
    private var uArrowMvpLoc = 0
    private var uArrowColorLoc = 0
    private var uArrowOpacityLoc = 0
    private var uArrowSweepLoc = 0
    private var uArrowIsOutlineLoc = 0

    private var occlusionCubeBuf: FloatBuffer? = null
    private var targetFaceFrameBuf: FloatBuffer? = null
    private var targetFaceFrameVerts = 0
    private var quarterArrowBuf: FloatBuffer? = null
    private var quarterArrowVertexCount = 0
    private var halfArrowBuf: FloatBuffer? = null
    private var halfArrowVertexCount = 0
    private var wholeCubeArrowBuf: FloatBuffer? = null
    private var wholeCubeArrowVertexCount = 0

    private var currentOpacity = 0f
    private var startTimeNs = System.nanoTime()
    private var lastFrameNs = System.nanoTime()

    private val layerTransform = FloatArray(16)
    private val faceTransform = FloatArray(16)
    private val outlineMat = FloatArray(16)
    private val finalModelView = FloatArray(16)
    private val mvpMatrix = FloatArray(16)

    fun updateTrackedPose(
        mvMat: FloatArray,
        projMat: FloatArray,
        locked: Boolean
    ) {
        synchronized(poseLock) {
            if (mvMat.size == 16 && projMat.size == 16) {
                System.arraycopy(mvMat, 0, modelViewMatrix, 0, 16)
                System.arraycopy(projMat, 0, projectionMatrix, 0, 16)
                hasValidMatrices = true
            }
            trackingLocked = locked
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES30.glClearColor(0f, 0f, 0f, 0f)
        GLES30.glEnable(GLES30.GL_DEPTH_TEST)
        GLES30.glDepthFunc(GLES30.GL_LEQUAL)
        GLES30.glEnable(GLES30.GL_BLEND)
        GLES30.glBlendFunc(GLES30.GL_SRC_ALPHA, GLES30.GL_ONE_MINUS_SRC_ALPHA)

        occlusionProgram = Cube3DRenderer.compileProgram(OCCLUSION_VS, OCCLUSION_FS)
        uOccMvpLoc = GLES30.glGetUniformLocation(occlusionProgram, "uMVP")

        arrowProgram = Cube3DRenderer.compileProgram(ARROW_VS, ARROW_FS)
        uArrowMvpLoc = GLES30.glGetUniformLocation(arrowProgram, "uMVP")
        uArrowColorLoc = GLES30.glGetUniformLocation(arrowProgram, "uColor")
        uArrowOpacityLoc = GLES30.glGetUniformLocation(arrowProgram, "uOpacity")
        uArrowSweepLoc = GLES30.glGetUniformLocation(arrowProgram, "uSweepPhase")
        uArrowIsOutlineLoc = GLES30.glGetUniformLocation(arrowProgram, "uIsOutline")

        // Standard 57mm Rubik's Cube -> half-extent = 0.0285m (28.5 mm)
        occlusionCubeBuf = Cube3DRenderer.buildUnitBoxBuffer(0.0282f)

        // Hollow glowing frame right on the target face surface (leaves stickers clearly visible!)
        val (fBuf, fCount) = buildHollowFaceHighlightFrame(outerHalf = 0.0294f, innerHalf = 0.0252f)
        targetFaceFrameBuf = fBuf
        targetFaceFrameVerts = fCount

        val (qBuf, qCount) = buildCurvedRibbonArrow(
            radius = 0.0365f,
            ribbonHalfWidth = 0.0054f,
            sweepDeg = 132f,
            doubleHead = false
        )
        quarterArrowBuf = qBuf
        quarterArrowVertexCount = qCount

        val (hBuf, hCount) = buildCurvedRibbonArrow(
            radius = 0.0372f,
            ribbonHalfWidth = 0.0056f,
            sweepDeg = 195f,
            doubleHead = true
        )
        halfArrowBuf = hBuf
        halfArrowVertexCount = hCount

        // Distinct wider orbital arrow for Whole-Cube Rotation (centered at cube origin, not a single layer!)
        val (wBuf, wCount) = buildCurvedRibbonArrow(
            radius = 0.0448f,
            ribbonHalfWidth = 0.0062f,
            sweepDeg = 165f,
            doubleHead = false
        )
        wholeCubeArrowBuf = wBuf
        wholeCubeArrowVertexCount = wCount

        startTimeNs = System.nanoTime()
        lastFrameNs = startTimeNs
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES30.glViewport(0, 0, max(1, width), max(1, height))
    }

    override fun onDrawFrame(gl: GL10?) {
        val nowNs = System.nanoTime()
        val dt = ((nowNs - lastFrameNs) / 1_000_000_000f).coerceIn(0f, 0.05f)
        lastFrameNs = nowNs
        val elapsedSec = (nowNs - startTimeNs) / 1_000_000_000f

        GLES30.glClearColor(0f, 0f, 0f, 0f)
        GLES30.glClear(GLES30.GL_COLOR_BUFFER_BIT or GLES30.GL_DEPTH_BUFFER_BIT)

        val mv = FloatArray(16)
        val proj = FloatArray(16)
        val locked: Boolean
        synchronized(poseLock) {
            if (!hasValidMatrices) return
            System.arraycopy(modelViewMatrix, 0, mv, 0, 16)
            System.arraycopy(projectionMatrix, 0, proj, 0, 16)
            locked = trackingLocked
        }

        val move = currentViewMove
        val wholeRot = currentWholeCubeRotation
        val hasGuidance = move != null || wholeRot != null
        val targetAlpha = if (locked && hasGuidance) 1f else 0f
        val fadeSpeed = if (targetAlpha > currentOpacity) 7.5f else 9.0f
        currentOpacity += (targetAlpha - currentOpacity) * (1f - kotlin.math.exp(-fadeSpeed * dt))
        if (currentOpacity < 0.015f || !hasGuidance) return

        // PASS 1: Invisible depth-only occlusion cube matching physical 57 mm puzzle
        GLES30.glColorMask(false, false, false, false)
        GLES30.glDepthMask(true)
        GLES30.glUseProgram(occlusionProgram)
        Matrix.multiplyMM(mvpMatrix, 0, proj, 0, mv, 0)
        GLES30.glUniformMatrix4fv(uOccMvpLoc, 1, false, mvpMatrix, 0)
        drawBufferPositionsOnly(occlusionCubeBuf!!, 36, strideFloats = 8)

        GLES30.glColorMask(true, true, true, true)
        GLES30.glDepthMask(false)
        GLES30.glDisable(GLES30.GL_CULL_FACE)
        GLES30.glUseProgram(arrowProgram)

        val sweepPeriod = if (move?.isHalfTurn == true) 1.35f else 1.05f
        val sweepPhase = if (isPaused || reduceMotion) 0.55f else ((elapsedSec % sweepPeriod) / sweepPeriod)
        GLES30.glUniform1f(uArrowOpacityLoc, currentOpacity)
        GLES30.glUniform1f(uArrowSweepLoc, sweepPhase)

        if (wholeRot != null) {
            // Whole-Cube Rotation Mode: distinct wide Emerald-Cyan orbital arrow around cube center
            buildWholeCubeArrowTransform(wholeRot, layerTransform)
            drawOutlinedRibbon(
                mv = mv,
                proj = proj,
                transform = layerTransform,
                buf = wholeCubeArrowBuf!!,
                count = wholeCubeArrowVertexCount,
                r = 0.176f, g = 0.831f, b = 0.749f // #2DD4BF Emerald-Cyan
            )
        } else if (move != null) {
            val (cr, cg, cb) = if (isCorrectionMove) {
                Triple(0.961f, 0.620f, 0.043f) // #F59E0B Amber
            } else {
                Triple(0.220f, 0.741f, 0.973f) // #38BDF8 Electric Cyan
            }

            // PASS 2: High-contrast hollow highlight frame on the exact physical target face
            buildTargetFaceSurfaceTransform(move.face, 0.0290f, faceTransform)
            Matrix.multiplyMM(finalModelView, 0, mv, 0, faceTransform, 0)
            Matrix.multiplyMM(mvpMatrix, 0, proj, 0, finalModelView, 0)
            GLES30.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
            GLES30.glUniform3f(uArrowColorLoc, cr, cg, cb)
            GLES30.glUniform1i(uArrowIsOutlineLoc, 2) // Pulsing target-face rim mode
            drawArrowBuffer(targetFaceFrameBuf!!, targetFaceFrameVerts)

            // PASS 3: Curved 3D ribbon arrow orbiting around the target outer layer
            buildLayerArrowTransform(move, layerOffset = 0.0190f, out = layerTransform)
            val buf = if (move.isHalfTurn) halfArrowBuf!! else quarterArrowBuf!!
            val count = if (move.isHalfTurn) halfArrowVertexCount else quarterArrowVertexCount
            drawOutlinedRibbon(mv, proj, layerTransform, buf, count, cr, cg, cb)
        }

        GLES30.glDepthMask(true)
    }

    private fun drawOutlinedRibbon(
        mv: FloatArray,
        proj: FloatArray,
        transform: FloatArray,
        buf: FloatBuffer,
        count: Int,
        r: Float,
        g: Float,
        b: Float
    ) {
        // Dark #0A0D12 contrast rim backing for >9:1 readability over bright white/yellow stickers
        Matrix.scaleM(outlineMat, 0, transform, 0, 1.035f, 1.035f, 1.16f)
        Matrix.multiplyMM(finalModelView, 0, mv, 0, outlineMat, 0)
        Matrix.multiplyMM(mvpMatrix, 0, proj, 0, finalModelView, 0)
        GLES30.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniform3f(uArrowColorLoc, 0.039f, 0.051f, 0.071f)
        GLES30.glUniform1i(uArrowIsOutlineLoc, 1)
        drawArrowBuffer(buf, count)

        // Luminous body
        Matrix.multiplyMM(finalModelView, 0, mv, 0, transform, 0)
        Matrix.multiplyMM(mvpMatrix, 0, proj, 0, finalModelView, 0)
        GLES30.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
        GLES30.glUniform3f(uArrowColorLoc, r, g, b)
        GLES30.glUniform1i(uArrowIsOutlineLoc, 0)
        drawArrowBuffer(buf, count)
    }

    private fun drawBufferPositionsOnly(buf: FloatBuffer, count: Int, strideFloats: Int) {
        buf.position(0)
        GLES30.glEnableVertexAttribArray(0)
        GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, strideFloats * 4, buf)
        GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, count)
        GLES30.glDisableVertexAttribArray(0)
    }

    companion object {
        internal fun drawArrowBuffer(buf: FloatBuffer, count: Int) {
            val strideBytes = 5 * 4 // 3 pos + 2 uv (u = arc progress 0..1, v = width -1..1)
            buf.position(0)
            GLES30.glEnableVertexAttribArray(0)
            GLES30.glVertexAttribPointer(0, 3, GLES30.GL_FLOAT, false, strideBytes, buf)
            buf.position(3)
            GLES30.glEnableVertexAttribArray(1)
            GLES30.glVertexAttribPointer(1, 2, GLES30.GL_FLOAT, false, strideBytes, buf)
            GLES30.glDrawArrays(GLES30.GL_TRIANGLES, 0, count)
            GLES30.glDisableVertexAttribArray(0)
            GLES30.glDisableVertexAttribArray(1)
        }

        internal fun buildTargetFaceSurfaceTransform(face: Face, surfaceOffset: Float, out: FloatArray) {
            Matrix.setIdentityM(out, 0)
            when (face) {
                Face.F -> Matrix.translateM(out, 0, 0f, 0f, surfaceOffset)
                Face.B -> {
                    Matrix.translateM(out, 0, 0f, 0f, -surfaceOffset)
                    Matrix.rotateM(out, 0, 180f, 0f, 1f, 0f)
                }
                Face.R -> {
                    Matrix.translateM(out, 0, surfaceOffset, 0f, 0f)
                    Matrix.rotateM(out, 0, 90f, 0f, 1f, 0f)
                }
                Face.L -> {
                    Matrix.translateM(out, 0, -surfaceOffset, 0f, 0f)
                    Matrix.rotateM(out, 0, -90f, 0f, 1f, 0f)
                }
                Face.U -> {
                    Matrix.translateM(out, 0, 0f, surfaceOffset, 0f)
                    Matrix.rotateM(out, 0, -90f, 1f, 0f, 0f)
                }
                Face.D -> {
                    Matrix.translateM(out, 0, 0f, -surfaceOffset, 0f)
                    Matrix.rotateM(out, 0, 90f, 1f, 0f, 0f)
                }
            }
        }

        /**
         * Positions the canonical XY-plane ribbon arrow (which sweeps CCW around +Z at Z=0)
         * around the requested cube layer with exact clockwise / counterclockwise handedness,
         * driven by `UnifiedMoveInstruction.arrowKinematicsFor(move)` so AR and 3D always agree.
         */
        internal fun buildLayerArrowTransform(move: CubeMove, layerOffset: Float, out: FloatArray) {
            val kinematics = UnifiedMoveInstruction.arrowKinematicsFor(move)
            buildTargetFaceSurfaceTransform(kinematics.targetFace, layerOffset, out)
            if (!kinematics.isCounterClockwiseLookingAtFace) {
                // Mirror Y to convert CCW sweep into exact CW sweep around outward face normal +Z
                Matrix.scaleM(out, 0, 1f, -1f, 1f)
            }
        }

        /**
         * Positions a wide orbital arrow around the ENTIRE cube's center `(0,0,0)` matching
         * `WholeCubeRotationStep` axis & direction.
         */
        internal fun buildWholeCubeArrowTransform(rot: WholeCubeRotationStep, out: FloatArray) {
            Matrix.setIdentityM(out, 0)
            when (rot.axis) {
                WholeCubeAxis.Z -> Unit // +Z already aligned
                WholeCubeAxis.X -> Matrix.rotateM(out, 0, 90f, 0f, 1f, 0f)   // +Z -> +X
                WholeCubeAxis.Y -> Matrix.rotateM(out, 0, -90f, 1f, 0f, 0f)  // +Z -> +Y
            }
            // quarterTurns == 1 or 2 rotates negatively (CW looking from positive axis), 3 rotates positively (CCW)
            if (rot.quarterTurns != 3) {
                Matrix.scaleM(out, 0, 1f, -1f, 1f)
            }
        }

        /**
         * Builds a hollow glowing rectangular frame in XY plane (Z=0) around a cube face
         * so the turning face is highlighted without obstructing interior sticker colors.
         */
        internal fun buildHollowFaceHighlightFrame(outerHalf: Float, innerHalf: Float): Pair<FloatBuffer, Int> {
            val o = outerHalf
            val i = innerHalf
            val verts = ArrayList<Float>(24 * 5)
            fun quad(x0: Float, y0: Float, x1: Float, y1: Float) {
                verts.add(x0); verts.add(y0); verts.add(0f); verts.add(0.5f); verts.add(0f)
                verts.add(x1); verts.add(y0); verts.add(0f); verts.add(0.5f); verts.add(0f)
                verts.add(x1); verts.add(y1); verts.add(0f); verts.add(0.5f); verts.add(0f)
                verts.add(x0); verts.add(y0); verts.add(0f); verts.add(0.5f); verts.add(0f)
                verts.add(x1); verts.add(y1); verts.add(0f); verts.add(0.5f); verts.add(0f)
                verts.add(x0); verts.add(y1); verts.add(0f); verts.add(0.5f); verts.add(0f)
            }
            quad(-o, i, o, o)    // Top bar
            quad(-o, -o, o, -i)  // Bottom bar
            quad(-o, -i, -i, i)  // Left bar
            quad(i, -i, o, i)    // Right bar

            val arr = verts.toFloatArray()
            val buf = ByteBuffer.allocateDirect(arr.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply { put(arr); position(0) }
            return buf to (arr.size / 5)
        }

        internal fun buildCurvedRibbonArrow(
            radius: Float,
            ribbonHalfWidth: Float,
            sweepDeg: Float,
            doubleHead: Boolean
        ): Pair<FloatBuffer, Int> {
            val segments = 36
            val verts = ArrayList<Float>((segments * 6 + 18) * 5)
            val startDeg = -sweepDeg * 0.5f
            val bodyEndDeg = startDeg + sweepDeg * 0.80f

            fun pushVert(x: Float, y: Float, z: Float, u: Float, v: Float) {
                verts.add(x); verts.add(y); verts.add(z); verts.add(u); verts.add(v)
            }

            for (i in 0 until segments) {
                val u0 = i.toFloat() / segments
                val u1 = (i + 1).toFloat() / segments
                val a0 = ((startDeg + (bodyEndDeg - startDeg) * u0) * PI / 180.0).toFloat()
                val a1 = ((startDeg + (bodyEndDeg - startDeg) * u1) * PI / 180.0).toFloat()
                val x0 = radius * cos(a0); val y0 = radius * sin(a0)
                val x1 = radius * cos(a1); val y1 = radius * sin(a1)
                val w0 = ribbonHalfWidth * (0.45f + 0.55f * u0)
                val w1 = ribbonHalfWidth * (0.45f + 0.55f * u1)

                pushVert(x0, y0, -w0, u0 * 0.82f, -1f)
                pushVert(x1, y1, -w1, u1 * 0.82f, -1f)
                pushVert(x1, y1,  w1, u1 * 0.82f,  1f)

                pushVert(x0, y0, -w0, u0 * 0.82f, -1f)
                pushVert(x1, y1,  w1, u1 * 0.82f,  1f)
                pushVert(x0, y0,  w0, u0 * 0.82f,  1f)
            }

            fun addChevron(baseDeg: Float, tipDeg: Float, uBase: Float, uTip: Float, halfW: Float) {
                val ab = (baseDeg * PI / 180.0).toFloat()
                val at = (tipDeg * PI / 180.0).toFloat()
                val xb = radius * cos(ab); val yb = radius * sin(ab)
                val xt = radius * cos(at); val yt = radius * sin(at)
                pushVert(xb, yb, -halfW, uBase, -1f)
                pushVert(xt, yt, 0f, uTip, 0f)
                pushVert(xb, yb,  halfW, uBase,  1f)
            }

            if (doubleHead) {
                val midTip = bodyEndDeg + sweepDeg * 0.10f
                val finalTip = startDeg + sweepDeg
                addChevron(bodyEndDeg - 6f, midTip, 0.80f, 0.90f, ribbonHalfWidth * 1.95f)
                addChevron(midTip - 4f, finalTip, 0.90f, 1.00f, ribbonHalfWidth * 1.95f)
            } else {
                addChevron(bodyEndDeg - 3f, startDeg + sweepDeg, 0.82f, 1.0f, ribbonHalfWidth * 2.05f)
            }

            val arr = verts.toFloatArray()
            val buf = ByteBuffer.allocateDirect(arr.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply { put(arr); position(0) }
            return buf to (arr.size / 5)
        }

        private const val OCCLUSION_VS = """#version 300 es
            layout(location = 0) in vec3 aPos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        private const val OCCLUSION_FS = """#version 300 es
            precision lowp float;
            out vec4 fragColor;
            void main() {
                fragColor = vec4(0.0);
            }
        """

        internal const val ARROW_VS = """#version 300 es
            layout(location = 0) in vec3 aPos;
            layout(location = 1) in vec2 aUv;
            uniform mat4 uMVP;
            out vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val ARROW_FS = """#version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform vec3 uColor;
            uniform float uOpacity;
            uniform float uSweepPhase;
            uniform int uIsOutline;
            out vec4 fragColor;
            void main() {
                if (uIsOutline == 2) {
                    float pulse = 0.68 + 0.32 * sin(uSweepPhase * 6.283185);
                    fragColor = vec4(uColor, 0.86 * pulse * uOpacity);
                    return;
                }
                float tailFade = smoothstep(0.0, 0.20, vUv.x);
                if (uIsOutline == 1) {
                    fragColor = vec4(uColor, 0.78 * tailFade * uOpacity);
                    return;
                }
                float dist = abs(vUv.x - uSweepPhase);
                float glow = exp(-dist * dist * 22.0) * 0.48;
                vec3 lit = min(uColor + vec3(glow * 0.85, glow * 0.95, glow), vec3(1.0));
                float alpha = (0.82 + 0.16 * glow) * tailFade * uOpacity;
                fragColor = vec4(lit, alpha);
            }
        """
    }
}
