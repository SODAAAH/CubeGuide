package com.cubeguide.app.render

import android.annotation.SuppressLint
import android.graphics.PixelFormat
import android.opengl.GLSurfaceView
import android.provider.Settings
import android.view.MotionEvent
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.remember
import androidx.compose.ui.Modifier
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.viewinterop.AndroidView
import androidx.lifecycle.Lifecycle
import androidx.lifecycle.LifecycleEventObserver
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.WholeCubeRotationStep
import kotlin.math.hypot

/**
 * Reusable Compose wrapper around Cube3DRenderer (OpenGL ES 3.0).
 * Supports smooth 1-finger orbit drag, exact 3D raycast tap-to-pick sticker selection,
 * auto-focus on suspect stickers, animated layer turn demonstrations, and lifecycle pause/resume.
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
    replayNonce: Int = 0,
    animationPaused: Boolean = false,
    ambientAutoSpin: Boolean = false,
    emeraldCelebrationHalo: Boolean = false,
    interactive: Boolean = true,
    targetViewportFill: Float = 0.56f,
    zOrderOnTop: Boolean = false,
    focusStickerTrigger: Pair<Int, Int>? = null, // (nonce, stickerIndex)
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>? = null, // (nonce, yaw to pitch)
    backgroundColor: FloatArray = floatArrayOf(0.039f, 0.051f, 0.071f, 1.0f),
    onStickerTapped: ((Int) -> Unit)? = null
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val reduceMotion = remember(context) {
        val scale = try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        } catch (_: Throwable) {
            1f
        }
        scale == 0f
    }

    val renderer = remember(ambientAutoSpin, emeraldCelebrationHalo, targetViewportFill) {
        Cube3DRenderer(
            backgroundColor = backgroundColor,
            ambientAutoSpin = ambientAutoSpin,
            emeraldCelebrationHalo = emeraldCelebrationHalo,
            targetViewportFill = targetViewportFill
        )
    }

    var glViewRef = remember { arrayOfNulls<GLSurfaceView>(1) }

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
        animationPaused,
        reduceMotion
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
        renderer.animationPaused = animationPaused
        renderer.reduceMotion = reduceMotion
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
            GLSurfaceView(ctx).apply {
                setEGLContextClientVersion(3)
                setEGLConfigChooser(8, 8, 8, 8, 16, 0)
                if (zOrderOnTop) {
                    setZOrderOnTop(true)
                }
                setRenderer(renderer)
                renderMode = GLSurfaceView.RENDERMODE_CONTINUOUSLY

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
                                if (!dragged && onStickerTapped != null) {
                                    val picked = renderer.pickSticker(event.x, event.y)
                                    if (picked != null) {
                                        onStickerTapped(picked)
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
    modifier: Modifier = Modifier
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val reduceMotion = remember(context) {
        val scale = try {
            Settings.Global.getFloat(context.contentResolver, Settings.Global.ANIMATOR_DURATION_SCALE, 1f)
        } catch (_: Throwable) {
            1f
        }
        scale == 0f
    }

    var glViewRef = remember { arrayOfNulls<GLSurfaceView>(1) }

    LaunchedEffect(currentViewMove, currentWholeCubeRotation, isCorrectionMove, isPaused, reduceMotion) {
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
            GLSurfaceView(ctx).apply {
                setEGLContextClientVersion(3)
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
