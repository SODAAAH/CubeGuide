package com.cubeguide.app.render

import android.content.Context
import android.graphics.SurfaceTexture
import android.opengl.EGL14
import android.opengl.GLSurfaceView
import android.util.Log
import android.view.TextureView
import java.util.ArrayDeque
import javax.microedition.khronos.egl.EGL10
import javax.microedition.khronos.egl.EGL11
import javax.microedition.khronos.egl.EGLConfig
import javax.microedition.khronos.egl.EGLContext
import javax.microedition.khronos.egl.EGLDisplay
import javax.microedition.khronos.egl.EGLSurface
import javax.microedition.khronos.opengles.GL10

/**
 * Lightweight TextureView-backed OpenGL ES 2.0 / 3.0 host compatible with `GLSurfaceView.Renderer`.
 *
 * Why TextureView instead of `zOrderOnTop = true` GLSurfaceView for embedded 3D cubes:
 *  - Obeys Jetpack Compose `clip(RoundedCornerShape(...))`, borders, overlays, and `AlertDialog`s.
 *  - Eliminates SurfaceFlinger 3-SurfaceView z-order collisions with CameraX `PreviewView` and
 *    `ArArrowOverlayView` that caused blank black frames during step transitions.
 *  - Allows two simultaneous side-by-side 3D cubes (Current Orientation + Target Orientation)
 *    reliably across Android 5.0 (API 21) through Android 16 (API 36).
 *  - Recovers cleanly from `EGL_CONTEXT_LOST`, pause/resume, and surface resize events.
 */
class GLTextureView(context: Context) : TextureView(context), TextureView.SurfaceTextureListener {

    private var requestedClientVersion: Int = 2
    private var renderer: GLSurfaceView.Renderer? = null
    private var glThread: RenderThread? = null
    private var paused: Boolean = false
    @Volatile private var targetFrameIntervalMs: Long = 16L

    init {
        surfaceTextureListener = this
        isOpaque = false
    }

    fun setEGLContextClientVersion(version: Int) {
        requestedClientVersion = version.coerceIn(2, 3)
    }

    fun setTargetFrameIntervalMs(intervalMs: Long) {
        targetFrameIntervalMs = intervalMs.coerceIn(8L, 120L)
        glThread?.setFrameIntervalMs(targetFrameIntervalMs)
    }

    fun setRenderer(r: GLSurfaceView.Renderer) {
        renderer = r
        val st = surfaceTexture
        if (st != null && isAvailable && glThread == null) {
            startThread(st, width.coerceAtLeast(1), height.coerceAtLeast(1))
        }
    }

    fun onPause() {
        paused = true
        glThread?.setPaused(true)
    }

    fun onResume() {
        paused = false
        val t = glThread
        if (t != null) {
            t.setPaused(false)
        } else {
            val st = surfaceTexture
            if (st != null && isAvailable && renderer != null) {
                startThread(st, width.coerceAtLeast(1), height.coerceAtLeast(1))
            }
        }
    }

    fun queueEvent(r: Runnable) {
        glThread?.queueEvent(r)
    }

    override fun onSurfaceTextureAvailable(surface: SurfaceTexture, width: Int, height: Int) {
        startThread(surface, width.coerceAtLeast(1), height.coerceAtLeast(1))
    }

    override fun onSurfaceTextureSizeChanged(surface: SurfaceTexture, width: Int, height: Int) {
        glThread?.onSizeChanged(width.coerceAtLeast(1), height.coerceAtLeast(1))
    }

    override fun onSurfaceTextureDestroyed(surface: SurfaceTexture): Boolean {
        stopThread()
        return true
    }

    override fun onSurfaceTextureUpdated(surface: SurfaceTexture) {
        // Frame posted directly to HWUI composer
    }

    override fun onAttachedToWindow() {
        super.onAttachedToWindow()
        val st = surfaceTexture
        if (st != null && isAvailable && glThread == null && renderer != null) {
            startThread(st, width.coerceAtLeast(1), height.coerceAtLeast(1))
        }
    }

    override fun onDetachedFromWindow() {
        stopThread()
        super.onDetachedFromWindow()
    }

    private fun startThread(surface: SurfaceTexture, width: Int, height: Int) {
        val r = renderer ?: return
        stopThread()
        val thread = RenderThread(
            surfaceTexture = surface,
            renderer = r,
            requestedVersion = requestedClientVersion,
            initialWidth = width,
            initialHeight = height,
            initiallyPaused = paused,
            initialFrameIntervalMs = targetFrameIntervalMs
        )
        glThread = thread
        thread.start()
    }

    private fun stopThread() {
        val t = glThread ?: return
        glThread = null
        t.requestExitAndWait()
    }

    private class RenderThread(
        private val surfaceTexture: SurfaceTexture,
        private val renderer: GLSurfaceView.Renderer,
        private val requestedVersion: Int,
        initialWidth: Int,
        initialHeight: Int,
        initiallyPaused: Boolean,
        initialFrameIntervalMs: Long
    ) : Thread("CubeGuide-GLTex") {

        private val lock = java.util.concurrent.locks.ReentrantLock()
        private val condition = lock.newCondition()
        private var shouldExit = false
        private var paused = initiallyPaused
        private var width = initialWidth
        private var height = initialHeight
        private var sizeChanged = true
        @Volatile private var frameIntervalMs = initialFrameIntervalMs
        private val eventQueue = ArrayDeque<Runnable>()

        fun setFrameIntervalMs(ms: Long) {
            frameIntervalMs = ms.coerceIn(8L, 120L)
        }

        private var egl: EGL10? = null
        private var eglDisplay: EGLDisplay = EGL10.EGL_NO_DISPLAY
        private var eglConfig: EGLConfig? = null
        private var eglContext: EGLContext = EGL10.EGL_NO_CONTEXT
        private var eglSurface: EGLSurface = EGL10.EGL_NO_SURFACE
        private var gl: GL10? = null

        fun setPaused(p: Boolean) {
            lock.lock()
            try {
                paused = p
                condition.signalAll()
            } finally {
                lock.unlock()
            }
        }

        fun onSizeChanged(w: Int, h: Int) {
            lock.lock()
            try {
                if (width != w || height != h) {
                    width = w
                    height = h
                    sizeChanged = true
                    condition.signalAll()
                }
            } finally {
                lock.unlock()
            }
        }

        fun queueEvent(r: Runnable) {
            lock.lock()
            try {
                eventQueue.addLast(r)
                condition.signalAll()
            } finally {
                lock.unlock()
            }
        }

        fun requestExitAndWait() {
            lock.lock()
            try {
                shouldExit = true
                condition.signalAll()
            } finally {
                lock.unlock()
            }
            try {
                if (currentThread() !== this) {
                    join(1200L)
                }
            } catch (_: InterruptedException) {
            }
        }

        override fun run() {
            try {
                guardedRun()
            } catch (t: Throwable) {
                Log.w(TAG, "GLTextureView render thread terminated", t)
            } finally {
                destroyEgl()
            }
        }

        private fun guardedRun() {
            var surfaceReady = false
            while (true) {
                var w: Int
                var h: Int
                var needSizeCallback: Boolean
                var nextEvent: Runnable? = null

                lock.lock()
                try {
                    while (!shouldExit && paused) {
                        try {
                            condition.await()
                        } catch (_: InterruptedException) {
                            return
                        }
                    }
                    if (shouldExit) return
                    if (eventQueue.isNotEmpty()) {
                        nextEvent = eventQueue.removeFirst()
                    }
                    w = width
                    h = height
                    needSizeCallback = sizeChanged
                    sizeChanged = false
                } finally {
                    lock.unlock()
                }

                if (!surfaceReady) {
                    if (!initEgl()) {
                        // Brief backoff before retrying or exiting on transient EGL unavailability
                        try {
                            sleep(32L)
                        } catch (_: InterruptedException) {
                            return
                        }
                        continue
                    }
                    renderer.onSurfaceCreated(gl, eglConfig)
                    needSizeCallback = true
                    surfaceReady = true
                }

                nextEvent?.run()

                if (needSizeCallback) {
                    renderer.onSurfaceChanged(gl, w, h)
                }

                val frameStartMs = System.nanoTime() / 1_000_000L
                renderer.onDrawFrame(gl)

                val eglInst = egl
                if (eglInst != null && eglDisplay !== EGL10.EGL_NO_DISPLAY && eglSurface !== EGL10.EGL_NO_SURFACE) {
                    if (!eglInst.eglSwapBuffers(eglDisplay, eglSurface)) {
                        val err = eglInst.eglGetError()
                        if (err == EGL11.EGL_CONTEXT_LOST || err == EGL10.EGL_BAD_SURFACE) {
                            Log.w(TAG, "EGL surface/context lost (0x${err.toString(16)}), rebuilding")
                            destroyEgl()
                            surfaceReady = false
                            lock.lock()
                            try {
                                sizeChanged = true
                            } finally {
                                lock.unlock()
                            }
                        }
                    }
                }

                // Cooperative frame pacing prevents unthrottled GL busy-loops from starving
                // newly mounted sibling GLTextureViews or CameraX frames on software/budget GPUs.
                val spentMs = (System.nanoTime() / 1_000_000L) - frameStartMs
                val sleepMs = frameIntervalMs - spentMs
                if (sleepMs >= 2L) {
                    try {
                        sleep(sleepMs)
                    } catch (_: InterruptedException) {
                        return
                    }
                } else {
                    yield()
                }
            }
        }

        private fun initEgl(): Boolean {
            val eglInst = (EGLContext.getEGL() as? EGL10) ?: return false
            egl = eglInst
            val display = eglInst.eglGetDisplay(EGL10.EGL_DEFAULT_DISPLAY)
            if (display === EGL10.EGL_NO_DISPLAY) {
                Log.w(TAG, "eglGetDisplay failed: 0x${eglInst.eglGetError().toString(16)}")
                return false
            }
            val version = IntArray(2)
            if (!eglInst.eglInitialize(display, version)) {
                Log.w(TAG, "eglInitialize failed: 0x${eglInst.eglGetError().toString(16)}")
                return false
            }
            eglDisplay = display

            val config = chooseBestConfig(eglInst, display)
            if (config == null) {
                Log.w(TAG, "chooseBestConfig failed: 0x${eglInst.eglGetError().toString(16)}")
                return false
            }
            eglConfig = config

            val ctx = createContextWithFallback(eglInst, display, config, requestedVersion)
            if (ctx === EGL10.EGL_NO_CONTEXT) {
                Log.w(TAG, "eglCreateContext failed: 0x${eglInst.eglGetError().toString(16)}")
                return false
            }
            eglContext = ctx

            val surface = eglInst.eglCreateWindowSurface(display, config, surfaceTexture, null)
            if (surface == null || surface === EGL10.EGL_NO_SURFACE) {
                Log.w(TAG, "eglCreateWindowSurface failed: 0x${eglInst.eglGetError().toString(16)}")
                destroyEgl()
                return false
            }
            eglSurface = surface

            if (!eglInst.eglMakeCurrent(display, surface, surface, ctx)) {
                Log.w(TAG, "eglMakeCurrent failed: 0x${eglInst.eglGetError().toString(16)}")
                destroyEgl()
                return false
            }
            gl = ctx.gl as? GL10
            return true
        }

        private fun chooseBestConfig(eglInst: EGL10, display: EGLDisplay): EGLConfig? {
            val renderType = EGL14.EGL_OPENGL_ES2_BIT
            val candidates = listOf(
                intArrayOf(
                    EGL10.EGL_RENDERABLE_TYPE, renderType,
                    EGL10.EGL_RED_SIZE, 8,
                    EGL10.EGL_GREEN_SIZE, 8,
                    EGL10.EGL_BLUE_SIZE, 8,
                    EGL10.EGL_ALPHA_SIZE, 8,
                    EGL10.EGL_DEPTH_SIZE, 16,
                    EGL10.EGL_STENCIL_SIZE, 0,
                    EGL10.EGL_NONE
                ),
                intArrayOf(
                    EGL10.EGL_RENDERABLE_TYPE, renderType,
                    EGL10.EGL_RED_SIZE, 5,
                    EGL10.EGL_GREEN_SIZE, 6,
                    EGL10.EGL_BLUE_SIZE, 5,
                    EGL10.EGL_DEPTH_SIZE, 16,
                    EGL10.EGL_NONE
                )
            )
            val numConfig = IntArray(1)
            val configs = arrayOfNulls<EGLConfig>(1)
            for (spec in candidates) {
                if (eglInst.eglChooseConfig(display, spec, configs, 1, numConfig) && numConfig[0] > 0) {
                    return configs[0]
                }
            }
            return null
        }

        private fun createContextWithFallback(
            eglInst: EGL10,
            display: EGLDisplay,
            config: EGLConfig,
            desiredVersion: Int
        ): EGLContext {
            if (desiredVersion >= 3) {
                val attr3 = intArrayOf(EGL_CONTEXT_CLIENT_VERSION, 3, EGL10.EGL_NONE)
                val ctx3 = eglInst.eglCreateContext(display, config, EGL10.EGL_NO_CONTEXT, attr3)
                if (ctx3 != null && ctx3 !== EGL10.EGL_NO_CONTEXT) {
                    return ctx3
                }
            }
            val attr2 = intArrayOf(EGL_CONTEXT_CLIENT_VERSION, 2, EGL10.EGL_NONE)
            return eglInst.eglCreateContext(display, config, EGL10.EGL_NO_CONTEXT, attr2)
                ?: EGL10.EGL_NO_CONTEXT
        }

        private fun destroyEgl() {
            val eglInst = egl ?: return
            if (eglDisplay !== EGL10.EGL_NO_DISPLAY) {
                try {
                    eglInst.eglMakeCurrent(
                        eglDisplay,
                        EGL10.EGL_NO_SURFACE,
                        EGL10.EGL_NO_SURFACE,
                        EGL10.EGL_NO_CONTEXT
                    )
                } catch (_: Throwable) {
                }
                if (eglSurface !== EGL10.EGL_NO_SURFACE) {
                    try {
                        eglInst.eglDestroySurface(eglDisplay, eglSurface)
                    } catch (_: Throwable) {
                    }
                    eglSurface = EGL10.EGL_NO_SURFACE
                }
                if (eglContext !== EGL10.EGL_NO_CONTEXT) {
                    try {
                        eglInst.eglDestroyContext(eglDisplay, eglContext)
                    } catch (_: Throwable) {
                    }
                    eglContext = EGL10.EGL_NO_CONTEXT
                }
                // IMPORTANT: Never call eglTerminate(EGL_DEFAULT_DISPLAY) on Android!
                // EGL_DEFAULT_DISPLAY is shared process-wide by HWUI/Compose, CameraX,
                // GLSurfaceView, and sibling GLTextureViews (matches AOSP GLSurfaceView).
                eglDisplay = EGL10.EGL_NO_DISPLAY
            }
            gl = null
        }
    }

    companion object {
        private const val TAG = "CubeGuideGLTex"
        private const val EGL_CONTEXT_CLIENT_VERSION = 0x3098
    }
}
