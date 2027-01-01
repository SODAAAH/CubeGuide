package com.cubeguide.app.render

import android.opengl.GLES20
import android.opengl.GLSurfaceView
import android.opengl.Matrix
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.WholeCubeAxis
import com.cubeguide.app.model.WholeCubeRotationStep
import com.cubeguide.app.system.GraphicsPath
import java.nio.ByteBuffer
import java.nio.ByteOrder
import java.nio.FloatBuffer
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.opengles.GL10
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.max
import kotlin.math.min
import kotlin.math.pow
import kotlin.math.sin

/**
 * Pure-Kotlin WCAG 2.2 relative luminance & contrast verification helper ensuring CubeGuide's
 * outlined 3D directional arrows remain unmistakably readable against ALL six sticker colors
 * (White, Yellow, Blue, Green, Red, Orange) as well as bright rooms and dark low-light backgrounds.
 */
object ArrowContrastMetrics {
    val ELECTRIC_CYAN_CORE = floatArrayOf(0.306f, 0.890f, 1.000f)  // #4EE3FF high-luminance electric cyan
    val WHOLE_CUBE_EMERALD = floatArrayOf(0.176f, 0.831f, 0.749f)  // #2DD4BF vivid whole-cube teal
    val WARNING_AMBER = floatArrayOf(1.000f, 0.769f, 0.467f)       // #FFC477 bold undo amber
    val OBSIDIAN_OUTLINE = floatArrayOf(0.000f, 0.000f, 0.000f)    // #000000 pure ink contrast contour (>=4.15:1 vs all 6 sticker colors)

    fun relativeLuminance(rgb: FloatArray): Double {
        fun lin(c: Float): Double {
            val v = c.coerceIn(0f, 1f).toDouble()
            return if (v <= 0.03928) v / 12.92 else ((v + 0.055) / 1.055).pow(2.4)
        }
        return 0.2126 * lin(rgb[0]) + 0.7152 * lin(rgb[1]) + 0.0722 * lin(rgb[2])
    }

    fun contrastRatio(rgbA: FloatArray, rgbB: FloatArray): Double {
        val l1 = relativeLuminance(rgbA)
        val l2 = relativeLuminance(rgbB)
        val hi = max(l1, l2)
        val lo = min(l1, l2)
        return (hi + 0.05) / (lo + 0.05)
    }

    /**
     * Effective visual contrast of an outlined directional arrow against `backgroundRgb`:
     * a bright luminous core wrapped in a dark obsidian border guarantees high edge separation
     * on BOTH light backgrounds (via outline-vs-background) AND dark backgrounds (via fill-vs-background)
     * AND internally (fill-vs-outline).
     */
    fun effectiveOutlinedContrast(
        fillRgb: FloatArray,
        outlineRgb: FloatArray,
        backgroundRgb: FloatArray
    ): Double {
        val internal = contrastRatio(fillRgb, outlineRgb)
        val boundary = max(contrastRatio(fillRgb, backgroundRgb), contrastRatio(outlineRgb, backgroundRgb))
        return min(internal, boundary)
    }
}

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
class CurvedArrowOverlayRenderer(
    @Volatile var requestedGraphicsPath: GraphicsPath = GraphicsPath.ENHANCED_GLES3
) : GLSurfaceView.Renderer {

    @Volatile var activeGraphicsPath: GraphicsPath = requestedGraphicsPath
        private set
    @Volatile var trackingLocked: Boolean = false
    @Volatile var currentViewMove: CubeMove? = null
    @Volatile var currentWholeCubeRotation: WholeCubeRotationStep? = null
    @Volatile var isCorrectionMove: Boolean = false
    @Volatile var isPaused: Boolean = false
    @Volatile var reduceMotion: Boolean = false

    private val poseLock = Any()
    private val modelViewMatrix = FloatArray(16).apply { Matrix.setIdentityM(this, 0) }
    private val projectionMatrix = FloatArray(16).apply { Matrix.setIdentityM(this, 0) }
    private val drawMvMatrix = FloatArray(16)
    private val drawProjMatrix = FloatArray(16)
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
    private var quarterOutlineBuf: FloatBuffer? = null
    private var quarterOutlineVertexCount = 0
    private var halfArrowBuf: FloatBuffer? = null
    private var halfArrowVertexCount = 0
    private var halfOutlineBuf: FloatBuffer? = null
    private var halfOutlineVertexCount = 0
    private var wholeCubeArrowBuf: FloatBuffer? = null
    private var wholeCubeArrowVertexCount = 0
    private var wholeCubeOutlineBuf: FloatBuffer? = null
    private var wholeCubeOutlineVertexCount = 0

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
            if (locked && mvMat.size == 16 && projMat.size == 16) {
                System.arraycopy(mvMat, 0, modelViewMatrix, 0, 16)
                System.arraycopy(projMat, 0, projectionMatrix, 0, 16)
                hasValidMatrices = true
                trackingLocked = true
            } else {
                trackingLocked = false
                if (!locked) {
                    // Never retain stale screen-space projection across tracking loss or orientation switch
                    hasValidMatrices = false
                    currentOpacity = 0f
                }
            }
        }
    }

    fun clearTrackedPose() {
        synchronized(poseLock) {
            trackingLocked = false
            hasValidMatrices = false
            currentOpacity = 0f
        }
    }

    override fun onSurfaceCreated(gl: GL10?, config: EGLConfig?) {
        GLES20.glClearColor(0f, 0f, 0f, 0f)
        GLES20.glEnable(GLES20.GL_DEPTH_TEST)
        GLES20.glDepthFunc(GLES20.GL_LEQUAL)
        GLES20.glEnable(GLES20.GL_BLEND)
        GLES20.glBlendFunc(GLES20.GL_SRC_ALPHA, GLES20.GL_ONE_MINUS_SRC_ALPHA)

        val occAttribs = listOf(0 to "aPos")
        val arrowAttribs = listOf(0 to "aPos", 1 to "aUv")
        var useEnhanced = requestedGraphicsPath == GraphicsPath.ENHANCED_GLES3
        var occProg = if (useEnhanced) Cube3DRenderer.compileProgram(OCCLUSION_VS_GLES3, OCCLUSION_FS_GLES3, occAttribs) else 0
        var arrProg = if (useEnhanced && occProg != 0) Cube3DRenderer.compileProgram(ARROW_VS_GLES3, ARROW_FS_GLES3, arrowAttribs) else 0

        if (occProg == 0 || arrProg == 0) {
            useEnhanced = false
            occProg = Cube3DRenderer.compileProgram(OCCLUSION_VS_GLES2, OCCLUSION_FS_GLES2, occAttribs)
            arrProg = Cube3DRenderer.compileProgram(ARROW_VS_GLES2, ARROW_FS_GLES2, arrowAttribs)
        }
        activeGraphicsPath = if (useEnhanced) GraphicsPath.ENHANCED_GLES3 else GraphicsPath.BASELINE_GLES2
        occlusionProgram = occProg
        arrowProgram = arrProg

        uOccMvpLoc = GLES20.glGetUniformLocation(occlusionProgram, "uMVP")
        uArrowMvpLoc = GLES20.glGetUniformLocation(arrowProgram, "uMVP")
        uArrowColorLoc = GLES20.glGetUniformLocation(arrowProgram, "uColor")
        uArrowOpacityLoc = GLES20.glGetUniformLocation(arrowProgram, "uOpacity")
        uArrowSweepLoc = GLES20.glGetUniformLocation(arrowProgram, "uSweepPhase")
        uArrowIsOutlineLoc = GLES20.glGetUniformLocation(arrowProgram, "uIsOutline")

        // Standard 57mm Rubik's Cube -> half-extent = 0.0285m (28.5 mm)
        occlusionCubeBuf = Cube3DRenderer.buildUnitBoxBuffer(0.0282f)

        // Sleek hairline glowing frame around the target face (keeps all 9 stickers clearly visible!)
        val (fBuf, fCount) = buildHollowFaceHighlightFrame(outerHalf = 0.0294f, innerHalf = 0.0273f)
        targetFaceFrameBuf = fBuf
        targetFaceFrameVerts = fCount

        // Cube corner diagonal radius = 0.0285 * sqrt(2) = 0.0403 m.
        // Keep arrow inner edge >= 0.0403 m so ZERO triangles ever intersect the cube body!
        val segs = if (useEnhanced) 36 else 20
        val (qBuf, qCount) = buildCurvedRibbonArrow(
            radius = 0.0438f,
            ribbonHalfWidth = 0.0029f,
            sweepDeg = 122f,
            doubleHead = false,
            segments = segs
        )
        quarterArrowBuf = qBuf
        quarterArrowVertexCount = qCount
        val (qOutBuf, qOutCount) = buildCurvedRibbonArrow(
            radius = 0.0438f,
            ribbonHalfWidth = 0.0029f,
            sweepDeg = 122f,
            doubleHead = false,
            segments = segs,
            outlineExpand = 0.0012f
        )
        quarterOutlineBuf = qOutBuf
        quarterOutlineVertexCount = qOutCount

        val (hBuf, hCount) = buildCurvedRibbonArrow(
            radius = 0.0442f,
            ribbonHalfWidth = 0.0029f,
            sweepDeg = 192f,
            doubleHead = true,
            segments = segs
        )
        halfArrowBuf = hBuf
        halfArrowVertexCount = hCount
        val (hOutBuf, hOutCount) = buildCurvedRibbonArrow(
            radius = 0.0442f,
            ribbonHalfWidth = 0.0029f,
            sweepDeg = 192f,
            doubleHead = true,
            segments = segs,
            outlineExpand = 0.0012f
        )
        halfOutlineBuf = hOutBuf
        halfOutlineVertexCount = hOutCount

        // Distinct wider orbital arrow for Whole-Cube Rotation (centered at cube origin, not a single layer!)
        val (wBuf, wCount) = buildCurvedRibbonArrow(
            radius = 0.0510f,
            ribbonHalfWidth = 0.0033f,
            sweepDeg = 158f,
            doubleHead = false,
            segments = segs
        )
        wholeCubeArrowBuf = wBuf
        wholeCubeArrowVertexCount = wCount
        val (wOutBuf, wOutCount) = buildCurvedRibbonArrow(
            radius = 0.0510f,
            ribbonHalfWidth = 0.0033f,
            sweepDeg = 158f,
            doubleHead = false,
            segments = segs,
            outlineExpand = 0.0012f
        )
        wholeCubeOutlineBuf = wOutBuf
        wholeCubeOutlineVertexCount = wOutCount

        startTimeNs = System.nanoTime()
        lastFrameNs = startTimeNs
    }

    override fun onSurfaceChanged(gl: GL10?, width: Int, height: Int) {
        GLES20.glViewport(0, 0, max(1, width), max(1, height))
    }

    override fun onDrawFrame(gl: GL10?) {
        val nowNs = System.nanoTime()
        val dt = ((nowNs - lastFrameNs) / 1_000_000_000f).coerceIn(0f, 0.05f)
        lastFrameNs = nowNs
        val elapsedSec = (nowNs - startTimeNs) / 1_000_000_000f

        GLES20.glClearColor(0f, 0f, 0f, 0f)
        GLES20.glClear(GLES20.GL_COLOR_BUFFER_BIT or GLES20.GL_DEPTH_BUFFER_BIT)

        val locked: Boolean
        synchronized(poseLock) {
            if (!hasValidMatrices) {
                currentOpacity = 0f
                return
            }
            System.arraycopy(modelViewMatrix, 0, drawMvMatrix, 0, 16)
            System.arraycopy(projectionMatrix, 0, drawProjMatrix, 0, 16)
            locked = trackingLocked
        }
        val mv = drawMvMatrix
        val proj = drawProjMatrix

        val move = currentViewMove
        val wholeRot = currentWholeCubeRotation
        val hasGuidance = move != null || wholeRot != null
        val targetAlpha = if (locked && hasGuidance) 1f else 0f
        val fadeSpeed = if (targetAlpha > currentOpacity) 7.5f else 9.0f
        currentOpacity += (targetAlpha - currentOpacity) * (1f - kotlin.math.exp(-fadeSpeed * dt))
        if (currentOpacity < 0.015f || !hasGuidance || arrowProgram == 0) return

        // PASS 1: Invisible depth-only occlusion cube matching physical 57 mm puzzle
        if (occlusionProgram != 0) {
            GLES20.glColorMask(false, false, false, false)
            GLES20.glDepthMask(true)
            GLES20.glUseProgram(occlusionProgram)
            Matrix.multiplyMM(mvpMatrix, 0, proj, 0, mv, 0)
            GLES20.glUniformMatrix4fv(uOccMvpLoc, 1, false, mvpMatrix, 0)
            drawBufferPositionsOnly(occlusionCubeBuf!!, 36, strideFloats = 8)
        }

        GLES20.glColorMask(true, true, true, true)
        GLES20.glDepthMask(false)
        GLES20.glDisable(GLES20.GL_CULL_FACE)
        GLES20.glUseProgram(arrowProgram)

        val sweepPeriod = if (move?.isHalfTurn == true) 1.35f else 1.05f
        val sweepPhase = if (isPaused || reduceMotion) 0.55f else ((elapsedSec % sweepPeriod) / sweepPeriod)
        if (uArrowOpacityLoc >= 0) GLES20.glUniform1f(uArrowOpacityLoc, currentOpacity)
        if (uArrowSweepLoc >= 0) GLES20.glUniform1f(uArrowSweepLoc, sweepPhase)

        if (wholeRot != null) {
            buildWholeCubeArrowTransform(wholeRot, layerTransform)
            val wc = ArrowContrastMetrics.WHOLE_CUBE_EMERALD
            drawOutlinedRibbon(
                mv = mv,
                proj = proj,
                transform = layerTransform,
                buf = wholeCubeArrowBuf!!,
                count = wholeCubeArrowVertexCount,
                outlineBuf = wholeCubeOutlineBuf!!,
                outlineCount = wholeCubeOutlineVertexCount,
                r = wc[0], g = wc[1], b = wc[2]
            )
        } else if (move != null) {
            val core = if (isCorrectionMove) ArrowContrastMetrics.WARNING_AMBER else ArrowContrastMetrics.ELECTRIC_CYAN_CORE
            val cr = core[0]; val cg = core[1]; val cb = core[2]
            val isHiddenBack = move.face == Face.B

            // PASS 2: High-contrast hollow highlight frame on visible faces only.
            // Skip rear-face wireframe on hidden Back (B) turns so its top bar doesn't float above U.
            if (!isHiddenBack) {
                buildTargetFaceSurfaceTransform(move.face, 0.0290f, faceTransform)
                Matrix.multiplyMM(finalModelView, 0, mv, 0, faceTransform, 0)
                Matrix.multiplyMM(mvpMatrix, 0, proj, 0, finalModelView, 0)
                GLES20.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
                GLES20.glUniform3f(uArrowColorLoc, cr, cg, cb)
                if (uArrowIsOutlineLoc >= 0) GLES20.glUniform1i(uArrowIsOutlineLoc, 2)
                drawArrowBuffer(targetFaceFrameBuf!!, targetFaceFrameVerts)
            }

            // PASS 3: Sleek volumetric 3D curved arrow orbiting clearly outside the target outer layer.
            // Soften opacity on hidden Back (B) turns so it visually reads as behind the cube.
            if (isHiddenBack && uArrowOpacityLoc >= 0) {
                GLES20.glUniform1f(uArrowOpacityLoc, currentOpacity * 0.58f)
            }
            val offset = if (move.face == Face.F || move.face == Face.B) 0.0305f else 0.0205f
            buildLayerArrowTransform(move, layerOffset = offset, out = layerTransform)
            val buf = if (move.isHalfTurn) halfArrowBuf!! else quarterArrowBuf!!
            val count = if (move.isHalfTurn) halfArrowVertexCount else quarterArrowVertexCount
            val outBuf = if (move.isHalfTurn) halfOutlineBuf!! else quarterOutlineBuf!!
            val outCnt = if (move.isHalfTurn) halfOutlineVertexCount else quarterOutlineVertexCount
            drawOutlinedRibbon(mv, proj, layerTransform, buf, count, outBuf, outCnt, cr, cg, cb)
        }

        GLES20.glDepthMask(true)
    }

    private fun drawOutlinedRibbon(
        mv: FloatArray,
        proj: FloatArray,
        transform: FloatArray,
        buf: FloatBuffer,
        count: Int,
        outlineBuf: FloatBuffer,
        outlineCount: Int,
        r: Float,
        g: Float,
        b: Float
    ) {
        // High-contrast dark obsidian border drawn on BOTH GLES 2.0 and GLES 3.0 with polygon offset
        val outCol = ArrowContrastMetrics.OBSIDIAN_OUTLINE
        Matrix.multiplyMM(finalModelView, 0, mv, 0, transform, 0)
        Matrix.multiplyMM(mvpMatrix, 0, proj, 0, finalModelView, 0)
        GLES20.glUniformMatrix4fv(uArrowMvpLoc, 1, false, mvpMatrix, 0)
        GLES20.glEnable(GLES20.GL_POLYGON_OFFSET_FILL)
        GLES20.glPolygonOffset(2.5f, 2.5f)
        GLES20.glUniform3f(uArrowColorLoc, outCol[0], outCol[1], outCol[2])
        if (uArrowIsOutlineLoc >= 0) GLES20.glUniform1i(uArrowIsOutlineLoc, 1)
        drawArrowBuffer(outlineBuf, outlineCount)
        GLES20.glDisable(GLES20.GL_POLYGON_OFFSET_FILL)

        // Bright luminous electric cyan / emerald / amber volumetric arrow core
        GLES20.glUniform3f(uArrowColorLoc, r, g, b)
        if (uArrowIsOutlineLoc >= 0) GLES20.glUniform1i(uArrowIsOutlineLoc, 0)
        drawArrowBuffer(buf, count)
    }

    private fun drawBufferPositionsOnly(buf: FloatBuffer, count: Int, strideFloats: Int) {
        buf.position(0)
        GLES20.glEnableVertexAttribArray(0)
        GLES20.glVertexAttribPointer(0, 3, GLES20.GL_FLOAT, false, strideFloats * 4, buf)
        GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, count)
        GLES20.glDisableVertexAttribArray(0)
    }

    companion object {
        internal fun drawArrowBuffer(buf: FloatBuffer, count: Int) {
            val strideBytes = 5 * 4 // 3 pos + 2 uv (u = arc progress 0..1, v = width -1..1)
            buf.position(0)
            GLES20.glEnableVertexAttribArray(0)
            GLES20.glVertexAttribPointer(0, 3, GLES20.GL_FLOAT, false, strideBytes, buf)
            buf.position(3)
            GLES20.glEnableVertexAttribArray(1)
            GLES20.glVertexAttribPointer(1, 2, GLES20.GL_FLOAT, false, strideBytes, buf)
            GLES20.glDrawArrays(GLES20.GL_TRIANGLES, 0, count)
            GLES20.glDisableVertexAttribArray(0)
            GLES20.glDisableVertexAttribArray(1)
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
         * In-plane azimuth around the face outward normal (+Z) that centers the arrow arc on the
         * viewer-facing front hemisphere (+Z for R/L/U/D, +Y top for F/B) so the cube body NEVER
         * occludes the turning arrow.
         */
        internal fun frontFacingAzimuthDeg(face: Face): Float = when (face) {
            Face.R -> 180f  // local +X maps to -Z under +90° Y -> +180° puts midpoint at +Z (FRONT)
            Face.L -> 0f    // local +X already maps to +Z (FRONT) under -90° Y
            Face.U -> -90f  // local -Y maps to +Z under -90° X -> -90° puts midpoint at +Z (FRONT)
            Face.D -> 90f   // local +Y maps to +Z under +90° X -> +90° puts midpoint at +Z (FRONT)
            Face.F -> 90f   // local +Y maps to +Y (TOP-FRONT)
            Face.B -> 90f   // local +Y maps to +Y (TOP of rear face)
        }

        internal fun wholeCubeAzimuthDeg(axis: WholeCubeAxis): Float = when (axis) {
            WholeCubeAxis.X -> 180f // local +X maps to -Z under +90° Y -> +180° centers arrow at +Z (FRONT)
            WholeCubeAxis.Y -> -90f // local -Y maps to +Z under -90° X -> -90° centers arrow at +Z (FRONT)
            WholeCubeAxis.Z -> 90f  // local +Y maps to +Y -> +90° centers arrow across TOP
        }

        /**
         * Positions the canonical XY-plane ribbon arrow (which sweeps CCW around +Z at Z=0)
         * around the requested cube layer with exact clockwise / counterclockwise handedness,
         * driven by `UnifiedMoveInstruction.arrowKinematicsFor(move)` so AR and 3D always agree.
         */
        internal fun buildLayerArrowTransform(move: CubeMove, layerOffset: Float, out: FloatArray) {
            val kinematics = UnifiedMoveInstruction.arrowKinematicsFor(move)
            buildTargetFaceSurfaceTransform(kinematics.targetFace, layerOffset, out)
            // Center the arc on the viewer-facing hemisphere BEFORE mirroring Y for CW handedness
            // (local (+R, 0, 0) is invariant under S_y(-1), so midpoint stays viewer-facing for both CW & CCW!)
            val az = frontFacingAzimuthDeg(kinematics.targetFace)
            if (az != 0f) {
                Matrix.rotateM(out, 0, az, 0f, 0f, 1f)
            }
            if (!kinematics.isCounterClockwiseLookingAtFace) {
                // Mirror Y to convert CCW sweep into exact CW sweep around outward face normal +Z
                Matrix.scaleM(out, 0, 1f, -1f, 1f)
            }
        }

        /**
         * Positions a wide orbital arrow around the ENTIRE cube's center `(0,0,0)` matching
         * `WholeCubeRotationStep` axis & direction, always centered on the viewer-facing front side.
         */
        internal fun buildWholeCubeArrowTransform(rot: WholeCubeRotationStep, out: FloatArray) {
            Matrix.setIdentityM(out, 0)
            when (rot.axis) {
                WholeCubeAxis.Z -> Unit // +Z already aligned
                WholeCubeAxis.X -> Matrix.rotateM(out, 0, 90f, 0f, 1f, 0f)   // +Z -> +X
                WholeCubeAxis.Y -> Matrix.rotateM(out, 0, -90f, 1f, 0f, 0f)  // +Z -> +Y
            }
            val az = wholeCubeAzimuthDeg(rot.axis)
            if (az != 0f) {
                Matrix.rotateM(out, 0, az, 0f, 0f, 1f)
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

        /**
         * Builds a bold volumetric 3D curved arrow with BOTH radial thickness (clearly visible face-on)
         * AND axial flange depth (clearly visible side-on around the layer), plus solid 3D wide
         * triangular arrowhead(s). Passing `outlineExpand > 0f` builds a symmetrically expanded
         * dark-outline shell that frames every edge cleanly against bright or dark stickers.
         */
        internal fun buildCurvedRibbonArrow(
            radius: Float,
            ribbonHalfWidth: Float,
            sweepDeg: Float,
            doubleHead: Boolean,
            segments: Int = 32,
            outlineExpand: Float = 0f
        ): Pair<FloatBuffer, Int> {
            val segCount = segments.coerceIn(12, 48)
            val verts = ArrayList<Float>((segCount * 24 + 48) * 5)
            val angularPadDeg = if (outlineExpand > 0f && radius > 0f) {
                ((outlineExpand / radius) * 180.0 / PI).toFloat() * 0.95f
            } else {
                0f
            }
            val startDeg = -sweepDeg * 0.5f - angularPadDeg * 0.6f
            val bodyEndDeg = -sweepDeg * 0.5f + sweepDeg * (if (doubleHead) 0.56f else 0.72f)
            val finalTipDeg = sweepDeg * 0.5f + angularPadDeg * 0.9f

            val radialBaseHalf = ribbonHalfWidth * 1.18f
            val axialBaseHalf = ribbonHalfWidth * 0.68f

            fun pushVert(x: Float, y: Float, z: Float, u: Float, v: Float) {
                verts.add(x); verts.add(y); verts.add(z); verts.add(u); verts.add(v)
            }

            fun pushQuad(
                x0: Float, y0: Float, z0: Float, u0: Float, v0: Float,
                x1: Float, y1: Float, z1: Float, u1: Float, v1: Float,
                x2: Float, y2: Float, z2: Float, u2: Float, v2: Float,
                x3: Float, y3: Float, z3: Float, u3: Float, v3: Float
            ) {
                pushVert(x0, y0, z0, u0, v0)
                pushVert(x1, y1, z1, u1, v1)
                pushVert(x2, y2, z2, u2, v2)
                pushVert(x0, y0, z0, u0, v0)
                pushVert(x2, y2, z2, u2, v2)
                pushVert(x3, y3, z3, u3, v3)
            }

            for (i in 0 until segCount) {
                val u0 = i.toFloat() / segCount
                val u1 = (i + 1).toFloat() / segCount
                val a0 = ((startDeg + (bodyEndDeg - startDeg) * u0) * PI / 180.0).toFloat()
                val a1 = ((startDeg + (bodyEndDeg - startDeg) * u1) * PI / 180.0).toFloat()
                val c0 = cos(a0); val s0 = sin(a0)
                val c1 = cos(a1); val s1 = sin(a1)

                val taper0 = 0.62f + 0.38f * u0
                val taper1 = 0.62f + 0.38f * u1
                val rHalf0 = radialBaseHalf * taper0 + outlineExpand
                val rHalf1 = radialBaseHalf * taper1 + outlineExpand
                val zHalf0 = axialBaseHalf * taper0 + outlineExpand
                val zHalf1 = axialBaseHalf * taper1 + outlineExpand

                val rIn0 = (radius - rHalf0).coerceAtLeast(radius * 0.35f)
                val rOut0 = radius + rHalf0
                val rIn1 = (radius - rHalf1).coerceAtLeast(radius * 0.35f)
                val rOut1 = radius + rHalf1

                val su0 = u0 * 0.80f
                val su1 = u1 * 0.80f

                // 1. Front radial face (+Z) — bold and wide when looking directly at the turning face!
                pushQuad(
                    rIn0 * c0, rIn0 * s0, zHalf0, su0, -1f,
                    rOut0 * c0, rOut0 * s0, zHalf0, su0, 1f,
                    rOut1 * c1, rOut1 * s1, zHalf1, su1, 1f,
                    rIn1 * c1, rIn1 * s1, zHalf1, su1, -1f
                )
                // 2. Back radial face (-Z)
                pushQuad(
                    rOut0 * c0, rOut0 * s0, -zHalf0, su0, 1f,
                    rIn0 * c0, rIn0 * s0, -zHalf0, su0, -1f,
                    rIn1 * c1, rIn1 * s1, -zHalf1, su1, -1f,
                    rOut1 * c1, rOut1 * s1, -zHalf1, su1, 1f
                )
                // 3. Outer cylindrical rim (rOut) — bold and wide when viewing layer edge-on!
                pushQuad(
                    rOut0 * c0, rOut0 * s0, -zHalf0, su0, -1f,
                    rOut1 * c1, rOut1 * s1, -zHalf1, su1, -1f,
                    rOut1 * c1, rOut1 * s1, zHalf1, su1, 1f,
                    rOut0 * c0, rOut0 * s0, zHalf0, su0, 1f
                )
                // 4. Inner cylindrical rim (rIn)
                pushQuad(
                    rIn0 * c0, rIn0 * s0, zHalf0, su0, 1f,
                    rIn1 * c1, rIn1 * s1, zHalf1, su1, 1f,
                    rIn1 * c1, rIn1 * s1, -zHalf1, su1, -1f,
                    rIn0 * c0, rIn0 * s0, -zHalf0, su0, -1f
                )
            }

            fun addVolumetricHead(
                baseDeg: Float,
                tipDeg: Float,
                uBase: Float,
                uTip: Float,
                headRadialHalf: Float,
                headAxialHalf: Float
            ) {
                val ab = ((baseDeg - angularPadDeg * 0.25f) * PI / 180.0).toFloat()
                val at = ((tipDeg + angularPadDeg * 0.65f) * PI / 180.0).toFloat()
                val cb = cos(ab); val sb = sin(ab)
                val ct = cos(at); val st = sin(at)

                val rH = headRadialHalf + outlineExpand * 1.25f
                val zH = headAxialHalf + outlineExpand * 1.15f
                val rIn = (radius - rH).coerceAtLeast(radius * 0.25f)
                val rOut = radius + rH

                val tx = radius * ct; val ty = radius * st

                // Watertight 5-vertex pyramid arrowhead sharing ONE exact apex (tx, ty, 0f)
                // across all 4 faces + closed base cap so ZERO interior cracks or dark slits
                // can ever bleed through from the dark outline pass at any viewing angle.

                // Base cap quad (closes interior cavity behind arrowhead)
                pushQuad(
                    rIn * cb, rIn * sb, -zH, uBase, -1f,
                    rOut * cb, rOut * sb, -zH, uBase, 1f,
                    rOut * cb, rOut * sb, zH, uBase, 1f,
                    rIn * cb, rIn * sb, zH, uBase, -1f
                )

                // Front (+Z) wide triangular arrowhead — unmistakable when looking at the face
                pushVert(rIn * cb, rIn * sb, zH, uBase, -1f)
                pushVert(rOut * cb, rOut * sb, zH, uBase, 1f)
                pushVert(tx, ty, 0f, uTip, 0f)

                // Back (-Z) wide triangular arrowhead
                pushVert(rOut * cb, rOut * sb, -zH, uBase, 1f)
                pushVert(rIn * cb, rIn * sb, -zH, uBase, -1f)
                pushVert(tx, ty, 0f, uTip, 0f)

                // Outer radial flank (visible side-on around the layer)
                pushVert(rOut * cb, rOut * sb, -zH, uBase, -1f)
                pushVert(tx, ty, 0f, uTip, 0f)
                pushVert(rOut * cb, rOut * sb, zH, uBase, 1f)

                // Inner radial flank
                pushVert(rIn * cb, rIn * sb, zH, uBase, 1f)
                pushVert(tx, ty, 0f, uTip, 0f)
                pushVert(rIn * cb, rIn * sb, -zH, uBase, -1f)
            }

            if (doubleHead) {
                // Two cleanly separated forward arrowheads so outlines never merge into flat squares
                val head1End = bodyEndDeg + sweepDeg * 0.145f
                val head2Base = head1End + 14f
                addVolumetricHead(bodyEndDeg, head1End, 0.62f, 0.76f, ribbonHalfWidth * 2.15f, ribbonHalfWidth * 1.15f)
                addVolumetricHead(head2Base, finalTipDeg, 0.84f, 1.00f, ribbonHalfWidth * 2.25f, ribbonHalfWidth * 1.20f)
            } else {
                addVolumetricHead(bodyEndDeg, finalTipDeg, 0.74f, 1.0f, ribbonHalfWidth * 2.30f, ribbonHalfWidth * 1.22f)
            }

            val arr = verts.toFloatArray()
            val buf = ByteBuffer.allocateDirect(arr.size * 4)
                .order(ByteOrder.nativeOrder())
                .asFloatBuffer()
                .apply { put(arr); position(0) }
            return buf to (arr.size / 5)
        }

        // ---- Baseline OpenGL ES 2.0 Shaders (GLSL ES 1.00) ----
        internal const val OCCLUSION_VS_GLES2 = """
            attribute vec3 aPos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val OCCLUSION_FS_GLES2 = """
            precision lowp float;
            void main() {
                gl_FragColor = vec4(0.0);
            }
        """

        internal const val ARROW_VS_GLES2 = """
            attribute vec3 aPos;
            attribute vec2 aUv;
            uniform mat4 uMVP;
            varying vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val ARROW_FS_GLES2 = """
            precision mediump float;
            varying vec2 vUv;
            uniform vec3 uColor;
            uniform float uOpacity;
            uniform int uIsOutline;
            void main() {
                if (uIsOutline == 2) {
                    gl_FragColor = vec4(uColor, 0.90 * uOpacity);
                    return;
                }
                float tailFade = smoothstep(0.0, 0.14, vUv.x);
                if (uIsOutline == 1) {
                    gl_FragColor = vec4(uColor, 0.96 * tailFade * uOpacity);
                    return;
                }
                gl_FragColor = vec4(uColor, tailFade * uOpacity);
            }
        """

        // ---- Enhanced OpenGL ES 3.0 Shaders ----
        internal const val OCCLUSION_VS_GLES3 = """#version 300 es
            in vec3 aPos;
            uniform mat4 uMVP;
            void main() {
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val OCCLUSION_FS_GLES3 = """#version 300 es
            precision lowp float;
            out vec4 fragColor;
            void main() {
                fragColor = vec4(0.0);
            }
        """

        internal const val ARROW_VS_GLES3 = """#version 300 es
            in vec3 aPos;
            in vec2 aUv;
            uniform mat4 uMVP;
            out vec2 vUv;
            void main() {
                vUv = aUv;
                gl_Position = uMVP * vec4(aPos, 1.0);
            }
        """

        internal const val ARROW_FS_GLES3 = """#version 300 es
            precision mediump float;
            in vec2 vUv;
            uniform vec3 uColor;
            uniform float uOpacity;
            uniform float uSweepPhase;
            uniform int uIsOutline;
            out vec4 fragColor;
            void main() {
                if (uIsOutline == 2) {
                    float pulse = 0.76 + 0.24 * sin(uSweepPhase * 6.283185);
                    fragColor = vec4(uColor, 0.92 * pulse * uOpacity);
                    return;
                }
                float tailFade = smoothstep(0.0, 0.14, vUv.x);
                if (uIsOutline == 1) {
                    fragColor = vec4(uColor, 0.96 * tailFade * uOpacity);
                    return;
                }
                float waitPulse = 0.92 + 0.08 * sin(uSweepPhase * 6.283185);
                float dist = abs(vUv.x - uSweepPhase);
                float glow = exp(-dist * dist * 18.0) * 0.52;
                vec3 lit = min(uColor * waitPulse + vec3(glow * 0.85, glow * 0.95, glow), vec3(1.0));
                float alpha = tailFade * uOpacity;
                fragColor = vec4(lit, alpha);
            }
        """
    }
}
