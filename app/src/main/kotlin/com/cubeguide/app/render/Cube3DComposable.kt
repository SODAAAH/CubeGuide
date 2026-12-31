package com.cubeguide.app.render

import android.annotation.SuppressLint
import android.graphics.PixelFormat
import android.opengl.GLSurfaceView
import android.provider.Settings
import android.view.MotionEvent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.CubeGuideApplication
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.WholeCubeRotationStep
import com.cubeguide.app.system.GraphicsPath
import kotlin.math.hypot

/**
 * Reusable Compose wrapper around Cube3DRenderer hosted inside `GLTextureView` (OpenGL ES 2.0 / 3.0).
 *
 * Using `GLTextureView` guarantees:
 *  - Clean Jetpack Compose rounded-corner clipping & overlays (no sharp opaque SurfaceView seams).
 *  - Zero z-order or SurfaceFlinger collisions with CameraX PreviewView or AR Arrow Overlay.
 *  - Reliable rendering across step transitions and simultaneous dual-cube Orientation Guidance.
 */
@SuppressLint("ClickableViewAccessibility")
@Composable
fun InteractiveCube3D(
    cubeState: CubeState,
    modifier: Modifier = Modifier,
    lowConfidenceIndices: Set<Int> = emptySet(),
    selectedStickerIndex: Int? = null,
    showColorblindGlyphs: Boolean = false,
    animatedMove: CubeMove? = null,
    animatedWholeCubeRotation: WholeCubeRotationStep? = null,
    highlightTargetFace: Face? = null,
    highlightFrontAndTopCenters: Boolean = false,
    isCorrectionMove: Boolean = false,
    slowMotion: Boolean = false,
    animationSpeed: AnimationSpeed = AnimationSpeed.NORMAL,
    oneShotDemo: Boolean = true,
    replayNonce: Int = 0,
    animationPaused: Boolean = false,
    ambientAutoSpin: Boolean = false,
    emeraldCelebrationHalo: Boolean = false,
    interactive: Boolean = true,
    targetViewportFill: Float = 0.56f,
    zOrderOnTop: Boolean = false, // Retained for API compatibility; GLTextureView composes cleanly in-tree
    graphicsPath: GraphicsPath? = null,
    useCompactGlyphAtlas: Boolean? = null,
    targetFps: Int? = null,
    focusStickerTrigger: Pair<Int, Int>? = null, // (nonce, stickerIndex)
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>? = null, // (nonce, yaw to pitch)
    backgroundColor: FloatArray = floatArrayOf(0.039f, 0.051f, 0.071f, 1.0f),
    onDemoAnimationComplete: (() -> Unit)? = null,
    onStickerTapped: ((Int) -> Unit)? = null
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val mainExecutor = remember(context) { androidx.core.content.ContextCompat.getMainExecutor(context) }
    val latestOnComplete by rememberUpdatedState(onDemoAnimationComplete)
    val latestOnStickerTapped by rememberUpdatedState(onStickerTapped)
    val capabilityMgr = remember(context) {
        (context.applicationContext as? CubeGuideApplication)?.deviceCapabilities
    }
    val resolvedGraphicsPath = remember(graphicsPath, capabilityMgr) {
        graphicsPath ?: capabilityMgr?.currentProfile?.graphicsPath ?: GraphicsPath.BASELINE_GLES2
    }
    val resolvedCompactAtlas = remember(useCompactGlyphAtlas, resolvedGraphicsPath, capabilityMgr) {
        useCompactGlyphAtlas ?: capabilityMgr?.currentProfile?.useCompactGlyphAtlas
            ?: (resolvedGraphicsPath == GraphicsPath.BASELINE_GLES2)
    }
    val resolvedTargetFps = targetFps ?: capabilityMgr?.currentProfile?.targetRenderFps ?: 0

    val reduceMotion = remember(context) {
        val scale = try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        } catch (_: Throwable) {
            1f
        }
        scale == 0f
    }

    // Never recreate Cube3DRenderer after AndroidView.factory binds it to GLTextureView;
    // update dynamic visual flags (ambientAutoSpin, emeraldCelebrationHalo, targetViewportFill) in LaunchedEffect.
    val renderer = remember {
        Cube3DRenderer(
            backgroundColor = backgroundColor,
            ambientAutoSpin = ambientAutoSpin,
            emeraldCelebrationHalo = emeraldCelebrationHalo,
            targetViewportFill = targetViewportFill,
            requestedGraphicsPath = resolvedGraphicsPath,
            useCompactGlyphAtlas = resolvedCompactAtlas,
            targetFps = resolvedTargetFps,
            onGpuInfoDetected = { gpuName, ext ->
                capabilityMgr?.updateGpuMetadata(gpuName, ext)
            }
        )
    }

    val glViewRef = remember { arrayOfNulls<GLTextureView>(1) }
    val isStaticReference = animatedMove == null &&
        animatedWholeCubeRotation == null &&
        !ambientAutoSpin &&
        !interactive
    val effectiveIntervalMs = when {
        isStaticReference -> 80L
        resolvedTargetFps > 0 -> (1000L / resolvedTargetFps).coerceIn(16L, 66L)
        else -> 16L
    }

    LaunchedEffect(resolvedTargetFps, effectiveIntervalMs) {
        renderer.targetFps = resolvedTargetFps
        glViewRef[0]?.setTargetFrameIntervalMs(effectiveIntervalMs)
    }

    LaunchedEffect(
        cubeState,
        lowConfidenceIndices,
        selectedStickerIndex,
        showColorblindGlyphs,
        animatedMove,
        animatedWholeCubeRotation,
        highlightTargetFace,
        highlightFrontAndTopCenters,
        isCorrectionMove,
        slowMotion,
        animationSpeed,
        oneShotDemo,
        animationPaused,
        reduceMotion,
        ambientAutoSpin,
        emeraldCelebrationHalo,
        targetViewportFill
    ) {
        renderer.cubeState = cubeState
        renderer.lowConfidenceIndices = lowConfidenceIndices
        renderer.selectedStickerIndex = selectedStickerIndex
        renderer.showColorblindGlyphs = showColorblindGlyphs
        renderer.animatedMove = animatedMove
        renderer.animatedWholeCubeRotation = animatedWholeCubeRotation
        renderer.highlightTargetFace = highlightTargetFace
        renderer.highlightFrontAndTopCenters = highlightFrontAndTopCenters
        renderer.isCorrectionMove = isCorrectionMove
        renderer.slowMotion = slowMotion
        renderer.animationSpeed = animationSpeed
        renderer.oneShotDemo = oneShotDemo
        renderer.animationPaused = animationPaused
        renderer.reduceMotion = reduceMotion
        renderer.ambientAutoSpin = ambientAutoSpin
        renderer.emeraldCelebrationHalo = emeraldCelebrationHalo
        renderer.targetViewportFill = targetViewportFill
        renderer.onDemoAnimationComplete = {
            val cb = latestOnComplete
            if (cb != null) {
                mainExecutor.execute { cb() }
            }
        }
    }

    LaunchedEffect(replayNonce) {
        if (replayNonce > 0) {
            renderer.replayAnimation()
        }
    }

    LaunchedEffect(viewAnglesTrigger) {
        val angles = viewAnglesTrigger?.second ?: return@LaunchedEffect
        renderer.setTargetViewAngles(angles.first, angles.second)
    }

    LaunchedEffect(focusStickerTrigger) {
        val target = focusStickerTrigger?.second ?: return@LaunchedEffect
        renderer.focusOnSticker(target)
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glViewRef[0]?.onResume()
                Lifecycle.Event.ON_PAUSE -> glViewRef[0]?.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            glViewRef[0]?.onPause()
            glViewRef[0] = null
        }
    }

    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            GLTextureView(ctx).apply {
                setEGLContextClientVersion(if (resolvedGraphicsPath == GraphicsPath.ENHANCED_GLES3) 3 else 2)
                setTargetFrameIntervalMs(effectiveIntervalMs)
                setRenderer(renderer)

                if (interactive) {
                    var downX = 0f
                    var downY = 0f
                    var lastX = 0f
                    var lastY = 0f
                    var dragged = false

                    setOnTouchListener { v, event ->
                        when (event.actionMasked) {
                            MotionEvent.ACTION_DOWN -> {
                                downX = event.x; downY = event.y
                                lastX = event.x; lastY = event.y
                                dragged = false
                                v.parent?.requestDisallowInterceptTouchEvent(true)
                                true
                            }
                            MotionEvent.ACTION_MOVE -> {
                                val dx = event.x - lastX
                                val dy = event.y - lastY
                                if (hypot(event.x - downX, event.y - downY) > 14f) {
                                    dragged = true
                                }
                                renderer.rotateBy(dx * 0.42f, dy * 0.42f)
                                lastX = event.x; lastY = event.y
                                true
                            }
                            MotionEvent.ACTION_UP -> {
                                val tapCb = latestOnStickerTapped
                                if (!dragged && tapCb != null) {
                                    val picked = renderer.pickSticker(event.x, event.y)
                                    if (picked != null) {
                                        tapCb(picked)
                                    }
                                }
                                v.parent?.requestDisallowInterceptTouchEvent(false)
                                true
                            }
                            MotionEvent.ACTION_CANCEL -> {
                                v.parent?.requestDisallowInterceptTouchEvent(false)
                                true
                            }
                            else -> false
                        }
                    }
                }
                glViewRef[0] = this
            }
        }
    )
}

/**
 * Transparent OpenGL ES 3.0 AR curved arrow overlay composited directly over CameraX preview.
 */
@Composable
fun ArArrowOverlayView(
    renderer: CurvedArrowOverlayRenderer,
    currentViewMove: CubeMove?,
    currentWholeCubeRotation: WholeCubeRotationStep? = null,
    isCorrectionMove: Boolean,
    isPaused: Boolean,
    graphicsPath: GraphicsPath? = null,
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val resolvedGraphicsPath = remember(graphicsPath, context) {
        graphicsPath
            ?: (context.applicationContext as? CubeGuideApplication)?.deviceCapabilities?.currentProfile?.graphicsPath
            ?: GraphicsPath.BASELINE_GLES2
    }
    val reduceMotion = remember(context) {
        val scale = try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        } catch (_: Throwable) {
            1f
        }
        scale == 0f
    }

    var glViewRef = remember { arrayOfNulls<GLSurfaceView>(1) }

    LaunchedEffect(currentViewMove, currentWholeCubeRotation, isCorrectionMove, isPaused, reduceMotion, resolvedGraphicsPath) {
        renderer.requestedGraphicsPath = resolvedGraphicsPath
        renderer.currentViewMove = currentViewMove
        renderer.currentWholeCubeRotation = currentWholeCubeRotation
        renderer.isCorrectionMove = isCorrectionMove
        renderer.isPaused = isPaused
        renderer.reduceMotion = reduceMotion
    }

    DisposableEffect(lifecycleOwner) {
        val observer = LifecycleEventObserver { _, event ->
            when (event) {
                Lifecycle.Event.ON_RESUME -> glViewRef[0]?.onResume()
                Lifecycle.Event.ON_PAUSE -> glViewRef[0]?.onPause()
                else -> Unit
            }
        }
        lifecycleOwner.lifecycle.addObserver(observer)
        onDispose {
            lifecycleOwner.lifecycle.removeObserver(observer)
            glViewRef[0]?.onPause()
            glViewRef[0] = null
        }
    }

    AndroidView(
        modifier = modifier,
        factory = { ctx ->
            renderer.requestedGraphicsPath = resolvedGraphicsPath
            GLSurfaceView(ctx).apply {
                setEGLContextClientVersion(if (resolvedGraphicsPath == GraphicsPath.ENHANCED_GLES3) 3 else 2)
                preserveEGLContextOnPause = true
                setEGLConfigChooser(8, 8, 8, 8, 16, 0)
                holder.setFormat(PixelFormat.TRANSLUCENT)
                setZOrderMediaOverlay(true)
                setRenderer(renderer)
                renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY
                glViewRef[0] = this
            }
        }
    )
}
