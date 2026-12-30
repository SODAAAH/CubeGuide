package com.cubeguide.app

import android.util.Log
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.data.SolveHistoryDatabase
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.solver.CubeSolverRepository
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.Pt2D
import kotlinx.coroutines.runBlocking
import org.junit.Assert.assertEquals
import org.junit.Assert.assertTrue
import org.junit.Test
import org.junit.runner.RunWith
import org.opencv.core.CvType
import org.opencv.core.Mat
import org.opencv.core.Point
import org.opencv.core.Scalar
import org.opencv.imgproc.Imgproc
import kotlin.math.PI
import kotlin.math.cos
import kotlin.math.hypot
import kotlin.math.sin

@RunWith(AndroidJUnit4::class)
class NativeSolverInstrumentedTest {

    @Test
    fun nativeRustSolverAndOpenCvLoadAndSolveOnAndroid() = runBlocking {
        assertTrue("Rust JNI libcubeguide_solver.so must load", NativeSolverBridge.isAvailable())
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())

        val repo = CubeSolverRepository()
        val initMs = repo.warmup()
        assertTrue("Warmup returned $initMs", initMs >= 0L)

        // Fast Practical across 15 random valid cubes
        val solveTimes = mutableListOf<Long>()
        for (seed in 1L..15L) {
            val (cube, _) = CubeState.randomScramble(20, seed = seed)
            val t0 = System.nanoTime()
            val outcome = repo.solve(cube, SolveMode.FAST_PRACTICAL, budgetMs = 250L, maxThreads = 1)
            val dtMs = (System.nanoTime() - t0) / 1_000_000L
            assertTrue("Solve failed for seed $seed: $outcome", outcome is SolveOutcome.Success)
            val ok = outcome as SolveOutcome.Success
            solveTimes.add(dtMs)
            assertTrue(ok.verifiedReplay)
            assertTrue(ok.moves.size <= 21)
            assertTrue(cube.applyMoves(ok.moves).isSolved())
        }
        solveTimes.sort()
        val p95 = solveTimes[((solveTimes.size - 1) * 0.95).toInt()]
        Log.i("CubeGuideBench", "ARM64 FastPractical 15 cubes: avg=${solveTimes.average()}ms p95=${p95}ms max=${solveTimes.last()}ms")

        // Fewest Moves reports honest Near-Optimal badge
        val (hardCube, _) = CubeState.randomScramble(24, seed = 777L)
        var progressCount = 0
        val fm = repo.solve(
            state = hardCube,
            mode = SolveMode.FEWEST_MOVES,
            budgetMs = 1200L,
            maxThreads = 2,
            onProgress = { progressCount++ }
        )
        assertTrue(fm is SolveOutcome.Success)
        val fmOk = fm as SolveOutcome.Success
        assertEquals(OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL, fmOk.optimality)
        assertTrue(fmOk.verifiedReplay)
        assertTrue(progressCount >= 1)
    }

    @Test
    fun solveHistorySqlitePersistsRecordsOffline() = runBlocking {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val db = SolveHistoryDatabase(ctx)
        db.clearAll()
        val id = db.insertSolve(
            canonicalFacelet = "UUUUUUUUURRRRRRRRRFFFFFFFFFDDDDDDDDDLLLLLLLLLBBBBBBBBB",
            movesNotation = "R U R' U'",
            moveCount = 4,
            solveComputeMs = 18L,
            userElapsedMs = 45_000L,
            mode = SolveMode.FAST_PRACTICAL,
            optimality = OptimalityStatus.FAST_PRACTICAL
        )
        assertTrue(id > 0L)
        assertEquals(1, db.records.value.size)
        assertEquals(4, db.records.value.first().moveCount)
        db.deleteSolve(id)
        assertEquals(0, db.records.value.size)
    }

    @Test
    fun openCvFullFrameMultiScaleDetectorRunsFastOnArm64() {
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())

        val mat = Mat(960, 540, CvType.CV_8UC3, Scalar(185.0, 180.0, 175.0))
        try {
            // Draw a 3x3 stickered Rubik's Cube near the lower-right (completely outside old center reticle!)
            val cx = 360.0
            val cy = 720.0
            val side = 190.0
            val angleRad = 28.0 * PI / 180.0
            val c = cos(angleRad)
            val s = sin(angleRad)
            fun rot(lx: Double, ly: Double): Point = Point(cx + lx * c - ly * s, cy + lx * s + ly * c)

            // Black outer body
            val half = side * 0.5
            val outerPts = org.opencv.core.MatOfPoint(
                rot(-half, -half), rot(half, -half), rot(half, half), rot(-half, half)
            )
            Imgproc.fillConvexPoly(mat, outerPts, Scalar(16.0, 18.0, 22.0))
            outerPts.release()

            val palette = listOf(
                Scalar(205.0, 32.0, 36.0), Scalar(240.0, 240.0, 238.0), Scalar(28.0, 86.0, 212.0),
                Scalar(24.0, 154.0, 68.0), Scalar(240.0, 208.0, 25.0), Scalar(242.0, 118.0, 22.0),
                Scalar(28.0, 86.0, 212.0), Scalar(205.0, 32.0, 36.0), Scalar(24.0, 154.0, 68.0)
            )
            val cell = side / 3.0
            val inset = 5.0
            for (row in 0..2) {
                for (col in 0..2) {
                    val x0 = -half + col * cell + inset
                    val y0 = -half + row * cell + inset
                    val x1 = -half + (col + 1) * cell - inset
                    val y1 = -half + (row + 1) * cell - inset
                    val tile = org.opencv.core.MatOfPoint(rot(x0, y0), rot(x1, y0), rot(x1, y1), rot(x0, y1))
                    Imgproc.fillConvexPoly(mat, tile, palette[row * 3 + col])
                    tile.release()
                }
            }

            // Warmup + timed 5-frame benchmark
            val warmup = CubeFaceAnalyzer.detectCandidateFaceQuads(mat)
            assertTrue("OpenCV full-frame detector must find off-center rotated cube", warmup.isNotEmpty())

            val times = mutableListOf<Double>()
            var matched = false
            for (i in 0 until 5) {
                val t0 = System.nanoTime()
                val cands = CubeFaceAnalyzer.detectCandidateFaceQuads(mat)
                times.add((System.nanoTime() - t0) / 1_000_000.0)
                if (cands.any { cand ->
                        val dcx = cand.corners.sumOf { it.x } * 0.25
                        val dcy = cand.corners.sumOf { it.y } * 0.25
                        hypot(dcx - cx, dcy - cy) < side * 0.18
                    }
                ) {
                    matched = true
                }
            }
            Log.i("CubeGuideBench", "ARM64 OpenCV full-frame 540x960 detect avg=${"%.1f".format(times.average())}ms cands=${warmup.size}")
            assertTrue("OpenCV candidate must localize off-center rotated cube at ($cx,$cy)", matched)
        } finally {
            mat.release()
        }
    }

    @Test
    fun analyzerAndTrackerConcurrentTeardownNeverCrashesOpenCv() {
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())
        val exec = java.util.concurrent.Executors.newSingleThreadExecutor()
        try {
            repeat(20) {
                val analyzer = CubeFaceAnalyzer(autoHoldMs = 260L, orderIndependentMode = true)
                val tracker = com.cubeguide.app.vision.tracking.ArCubeTracker()
                // Simulate rapid Scanner -> Verification / AR -> Solved teardown racing with queued worker tasks
                exec.execute {
                    analyzer.resetHold()
                    tracker.reset()
                }
                analyzer.markClosing()
                tracker.markClosing()
                exec.execute {
                    analyzer.release()
                    tracker.release()
                }
                // Idempotent duplicate release from caller thread must also stay synchronized & safe
                analyzer.release()
                tracker.release()
            }
        } finally {
            exec.shutdown()
            assertTrue(exec.awaitTermination(5, java.util.concurrent.TimeUnit.SECONDS))
        }
    }

    @Test
    fun deviceCapabilityManagerAndBothGles2AndGles3ShadersWorkOnRealDevice() {
        val ctx = InstrumentationRegistry.getInstrumentation().targetContext
        val mgr = com.cubeguide.app.system.DeviceCapabilityManager(ctx)
        val profile = mgr.currentProfile
        Log.i(
            "CubeGuideCompat",
            "Device caps: api=${profile.capabilities.apiLevel} abi=${profile.capabilities.primaryAbi} " +
                "ram=${profile.capabilities.totalRamMb}MB cores=${profile.capabilities.cpuCoreCount} " +
                "gles=${profile.capabilities.glEsVersionString} tier=${profile.effectiveTier} " +
                "graphics=${profile.graphicsPath} scan=${profile.scannerAnalysisWidth}x${profile.scannerAnalysisHeight} " +
                "threads=${profile.fewestMovesThreads}"
        )
        assertTrue(profile.capabilities.apiLevel >= 21)
        assertTrue(profile.capabilities.cpuCoreCount >= 1)
        assertTrue(profile.capabilities.totalRamMb > 256L)
        assertTrue(profile.scannerAnalysisWidth >= 480)

        // Create a real offscreen EGL 1.4 pbuffer context for OpenGL ES 2.0 and compile/link ALL GLES2 shaders!
        val egl = javax.microedition.khronos.egl.EGLContext.getEGL() as javax.microedition.khronos.egl.EGL10
        val display = egl.eglGetDisplay(javax.microedition.khronos.egl.EGL10.EGL_DEFAULT_DISPLAY)
        val version = IntArray(2)
        assertTrue("eglInitialize failed", egl.eglInitialize(display, version))

        fun verifyShadersInEglContext(glesVersion: Int, vs: String, fs: String, attribs: List<Pair<Int, String>>) {
            val renderableBit = if (glesVersion >= 3) 0x0040 else 0x0004 // EGL_OPENGL_ES3_BIT / EGL_OPENGL_ES2_BIT
            val cfgAttribs = intArrayOf(
                javax.microedition.khronos.egl.EGL10.EGL_RENDERABLE_TYPE, renderableBit,
                javax.microedition.khronos.egl.EGL10.EGL_SURFACE_TYPE, javax.microedition.khronos.egl.EGL10.EGL_PBUFFER_BIT,
                javax.microedition.khronos.egl.EGL10.EGL_RED_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_GREEN_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_BLUE_SIZE, 8,
                javax.microedition.khronos.egl.EGL10.EGL_NONE
            )
            val configs = arrayOfNulls<javax.microedition.khronos.egl.EGLConfig>(1)
            val numConfig = IntArray(1)
            assertTrue("eglChooseConfig GLES$glesVersion failed", egl.eglChooseConfig(display, cfgAttribs, configs, 1, numConfig) && numConfig[0] > 0)
            val ctxAttribs = intArrayOf(0x3098, glesVersion, javax.microedition.khronos.egl.EGL10.EGL_NONE)
            val eglCtx = egl.eglCreateContext(display, configs[0], javax.microedition.khronos.egl.EGL10.EGL_NO_CONTEXT, ctxAttribs)
            assertTrue("eglCreateContext GLES$glesVersion failed", eglCtx != javax.microedition.khronos.egl.EGL10.EGL_NO_CONTEXT)
            val surfAttribs = intArrayOf(
                javax.microedition.khronos.egl.EGL10.EGL_WIDTH, 64,
                javax.microedition.khronos.egl.EGL10.EGL_HEIGHT, 64,
                javax.microedition.khronos.egl.EGL10.EGL_NONE
            )
            val surface = egl.eglCreatePbufferSurface(display, configs[0], surfAttribs)
            assertTrue("eglMakeCurrent GLES$glesVersion failed", egl.eglMakeCurrent(display, surface, surface, eglCtx))
            try {
                val prog = com.cubeguide.app.render.Cube3DRenderer.compileProgram(vs, fs, attribs)
                assertTrue("GLES$glesVersion shader compile/link returned 0!", prog != 0)
                android.opengl.GLES20.glDeleteProgram(prog)
            } finally {
                egl.eglMakeCurrent(display, javax.microedition.khronos.egl.EGL10.EGL_NO_SURFACE, javax.microedition.khronos.egl.EGL10.EGL_NO_SURFACE, javax.microedition.khronos.egl.EGL10.EGL_NO_CONTEXT)
                egl.eglDestroySurface(display, surface)
                egl.eglDestroyContext(display, eglCtx)
            }
        }

        try {
            val cubeAttribs = listOf(0 to "aPos", 1 to "aNormal", 2 to "aUv")
            val arrowAttribs = listOf(0 to "aPos", 1 to "aUv")
            val occAttribs = listOf(0 to "aPos")

            // Verify OpenGL ES 2.0 baseline path compiles & links cleanly on real GPU!
            verifyShadersInEglContext(2, com.cubeguide.app.render.Cube3DRenderer.VERTEX_SHADER_GLES2, com.cubeguide.app.render.Cube3DRenderer.FRAGMENT_SHADER_GLES2, cubeAttribs)
            verifyShadersInEglContext(2, com.cubeguide.app.render.CurvedArrowOverlayRenderer.ARROW_VS_GLES2, com.cubeguide.app.render.CurvedArrowOverlayRenderer.ARROW_FS_GLES2, arrowAttribs)
            verifyShadersInEglContext(2, com.cubeguide.app.render.CurvedArrowOverlayRenderer.OCCLUSION_VS_GLES2, com.cubeguide.app.render.CurvedArrowOverlayRenderer.OCCLUSION_FS_GLES2, occAttribs)

            // Verify OpenGL ES 3.0 enhanced path on GLES 3.0+ GPUs!
            if (profile.capabilities.supportsGles3) {
                verifyShadersInEglContext(3, com.cubeguide.app.render.Cube3DRenderer.VERTEX_SHADER_GLES3, com.cubeguide.app.render.Cube3DRenderer.FRAGMENT_SHADER_GLES3, cubeAttribs)
                verifyShadersInEglContext(3, com.cubeguide.app.render.CurvedArrowOverlayRenderer.ARROW_VS_GLES3, com.cubeguide.app.render.CurvedArrowOverlayRenderer.ARROW_FS_GLES3, arrowAttribs)
                verifyShadersInEglContext(3, com.cubeguide.app.render.CurvedArrowOverlayRenderer.OCCLUSION_VS_GLES3, com.cubeguide.app.render.CurvedArrowOverlayRenderer.OCCLUSION_FS_GLES3, occAttribs)
            }
        } finally {
            egl.eglTerminate(display)
        }
    }

    @Test
    fun opticalFlowCornerTrackerTracksShiftedCubeCornersOnAndroid() {
        assertTrue("OpenCV 4.12 native lib must load", OpenCvInitializer.ensureInitialized())

        fun makeCubeMat(cx: Double, cy: Double): Mat {
            val mat = Mat(480, 360, CvType.CV_8UC3, Scalar(170.0, 172.0, 176.0))
            val half = 72.0
            val outer = org.opencv.core.MatOfPoint(
                Point(cx - half, cy - half), Point(cx + half, cy - half),
                Point(cx + half, cy + half), Point(cx - half, cy + half)
            )
            Imgproc.fillConvexPoly(mat, outer, Scalar(16.0, 18.0, 22.0))
            outer.release()
            val colors = listOf(
                Scalar(205.0, 32.0, 36.0), Scalar(240.0, 240.0, 238.0), Scalar(28.0, 86.0, 212.0),
                Scalar(24.0, 154.0, 68.0), Scalar(240.0, 208.0, 25.0), Scalar(242.0, 118.0, 22.0),
                Scalar(28.0, 86.0, 212.0), Scalar(205.0, 32.0, 36.0), Scalar(24.0, 154.0, 68.0)
            )
            val cell = (half * 2.0) / 3.0
            for (r in 0..2) {
                for (c in 0..2) {
                    val x0 = cx - half + c * cell + 4.0
                    val y0 = cy - half + r * cell + 4.0
                    val tile = org.opencv.core.MatOfPoint(
                        Point(x0, y0), Point(x0 + cell - 8.0, y0),
                        Point(x0 + cell - 8.0, y0 + cell - 8.0), Point(x0, y0 + cell - 8.0)
                    )
                    Imgproc.fillConvexPoly(mat, tile, colors[r * 3 + c])
                    tile.release()
                }
            }
            return mat
        }

        val f0 = makeCubeMat(180.0, 240.0)
        val f1 = makeCubeMat(186.0, 245.0) // Shifted (+6, +5) px between consecutive frames
        val flowTracker = com.cubeguide.app.vision.hybrid.OpticalFlowCornerTracker()
        try {
            val seed = listOf(
                Pt2D(108.0, 168.0), Pt2D(252.0, 168.0), Pt2D(252.0, 312.0), Pt2D(108.0, 312.0)
            )
            flowTracker.seed(f0, seed)
            assertTrue(flowTracker.hasTrack())
            val t0 = System.nanoTime()
            val tracked = flowTracker.track(f1)
            val elapsedMs = (System.nanoTime() - t0) / 1_000_000.0
            Log.i("CubeGuideFlow", "LK optical flow tracked in ${"%.2f".format(elapsedMs)}ms, conf=${tracked?.confidence}, fbErr=${tracked?.meanForwardBackwardErrorPx}")
            assertTrue("Lucas-Kanade optical flow must track shifted cube corners", tracked != null)
            assertTrue("Optical flow confidence must be high (${tracked!!.confidence})", tracked.confidence >= 0.70f)
            val trackedCx = tracked.corners.sumOf { it.x } * 0.25
            val trackedCy = tracked.corners.sumOf { it.y } * 0.25
            assertTrue("Tracked center X ($trackedCx) must follow shift to ~186", kotlin.math.abs(trackedCx - 186.0) < 3.5)
            assertTrue("Tracked center Y ($trackedCy) must follow shift to ~245", kotlin.math.abs(trackedCy - 245.0) < 3.5)
        } finally {
            flowTracker.release()
            f0.release()
            f1.release()
        }
    }
}
