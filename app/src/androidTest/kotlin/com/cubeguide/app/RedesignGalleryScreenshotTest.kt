package com.cubeguide.app

import android.graphics.Bitmap
import android.opengl.Matrix
import android.os.Build
import android.os.ParcelFileDescriptor
import android.view.WindowInsetsController
import androidx.activity.ComponentActivity
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.runtime.Composable
import androidx.compose.runtime.MutableState
import androidx.compose.runtime.mutableStateOf
import androidx.compose.ui.Modifier
import androidx.compose.ui.test.junit4.createAndroidComposeRule
import androidx.compose.ui.test.onNodeWithContentDescription
import androidx.compose.ui.test.onNodeWithText
import androidx.compose.ui.test.performClick
import androidx.compose.ui.test.performScrollTo
import androidx.test.ext.junit.runners.AndroidJUnit4
import androidx.test.platform.app.InstrumentationRegistry
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.OrientationGuidanceMachine
import com.cubeguide.app.simulator.CubeSimulatorEngine
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveProgress
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.DeviceCapabilitiesSnapshot
import com.cubeguide.app.system.DeviceCapabilityManager
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.system.ThermalTier
import com.cubeguide.app.ui.ArSolvingUiState
import com.cubeguide.app.ui.ScannerUiState
import com.cubeguide.app.ui.SolveConfigUiState
import com.cubeguide.app.ui.SolvedSummaryUiState
import com.cubeguide.app.ui.VerificationUiState
import com.cubeguide.app.ui.components.CubeGuideAdaptiveNavScaffold
import com.cubeguide.app.ui.components.PrimaryDestination
import com.cubeguide.app.ui.screens.ArSolvingScreen
import com.cubeguide.app.ui.screens.HistoryScreen
import com.cubeguide.app.ui.screens.HomeScreen
import com.cubeguide.app.ui.screens.LearnScreen
import com.cubeguide.app.ui.screens.ScannerScreen
import com.cubeguide.app.ui.screens.SettingsScreen
import com.cubeguide.app.ui.screens.SimulatorScreen
import com.cubeguide.app.ui.screens.SimulatorUiState
import com.cubeguide.app.ui.screens.SolveConfigScreen
import com.cubeguide.app.ui.screens.SolvedScreen
import com.cubeguide.app.ui.screens.VerificationScreen
import com.cubeguide.app.ui.theme.CubeGuideTheme
import com.cubeguide.app.vision.camera.NormPoint
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.CieLab
import com.cubeguide.app.vision.tracking.FaceOverlayStatus
import com.cubeguide.app.vision.tracking.RegisteredFaceRecord
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScanGateReport
import com.cubeguide.app.vision.tracking.ScannerState
import com.cubeguide.app.vision.tracking.TrackedFaceOverlay
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationSnapshot
import com.cubeguide.app.vision.tracking.VerificationState
import org.junit.Before
import org.junit.Rule
import org.junit.Test
import org.junit.runner.RunWith

/**
 * Captures the complete Material 3 Expressive Dark redesign gallery (`artifacts/redesign-v1.5/after/`).
 * Uses real rendered 3D cube fixtures (explicitly labeled) for AR 6-DoF arrow visual verification.
 */
@RunWith(AndroidJUnit4::class)
class RedesignGalleryScreenshotTest {

    @get:Rule
    val rule = createAndroidComposeRule<ComponentActivity>()

    private lateinit var activeSlot: MutableState<@Composable () -> Unit>
    private val outRoot = "/sdcard/cubeguide_redesign_after"

    private val profile: AdaptiveRuntimeProfile = DeviceCapabilityManager.computeProfile(
        DeviceCapabilitiesSnapshot(
            apiLevel = Build.VERSION.SDK_INT,
            supportedAbis = Build.SUPPORTED_ABIS.toList(),
            is64BitCapable = true,
            cpuCoreCount = 8,
            totalRamMb = 7680L,
            memoryClassMb = 256,
            isLowRamDevice = false,
            glEsVersionHex = 0x00030002,
            displayRefreshRateHz = 120f,
            smallestScreenWidthDp = 406,
            hasRearCamera = true,
            hasAutoFocus = true,
            cameraHardwareLevel = "LEVEL_3",
            isLegacyCamera = false,
            supportedYuvResolutionCount = 18
        )
    )

    private val sampleHistory = listOf(
        SolveHistoryRecord(
            id = 1L,
            timestampMs = 1798640000000L,
            canonicalFacelet = CubeState.SOLVED.toCanonicalFaceletString() ?: "",
            movesNotation = "R U' F2 D L2 B' R2 U F' D2",
            moveCount = 18,
            solveComputeMs = 19L,
            userElapsedMs = 46_000L,
            mode = SolveMode.FAST_PRACTICAL,
            optimality = OptimalityStatus.FAST_PRACTICAL
        ),
        SolveHistoryRecord(
            id = 2L,
            timestampMs = 1798636400000L,
            canonicalFacelet = CubeState.SOLVED.toCanonicalFaceletString() ?: "",
            movesNotation = "U2 R2 F' L B2 D' R U2 F L'",
            moveCount = 17,
            solveComputeMs = 2840L,
            userElapsedMs = 112_000L,
            mode = SolveMode.FEWEST_MOVES,
            optimality = OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL
        )
    )

    @Before
    fun setup() {
        val inst = InstrumentationRegistry.getInstrumentation()
        inst.uiAutomation.executeShellCommand(
            "mkdir -p $outRoot/home $outRoot/scanner $outRoot/verification $outRoot/solve-config $outRoot/ar-solving $outRoot/solved $outRoot/simulator $outRoot/history $outRoot/settings $outRoot/learn $outRoot/dialogs $outRoot/compact_360dp_font130"
        ).use { ParcelFileDescriptor.AutoCloseInputStream(it).readBytes() }
        activeSlot = mutableStateOf(@Composable {})
        rule.activityRule.scenario.onActivity { act ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                act.window.insetsController?.setSystemBarsAppearance(
                    0,
                    WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS
                )
            }
            act.window.statusBarColor = android.graphics.Color.TRANSPARENT
            act.window.navigationBarColor = android.graphics.Color.TRANSPARENT
        }
        rule.setContent {
            CubeGuideTheme {
                Box(modifier = Modifier.fillMaxSize()) {
                    activeSlot.value()
                }
            }
        }
    }

    private fun capture(relativePath: String, settleMs: Long = 1650L, content: @Composable () -> Unit) {
        rule.runOnIdle { activeSlot.value = content }
        rule.waitForIdle()
        Thread.sleep(settleMs)
        rule.waitForIdle()
        snapNow(relativePath)
    }

    private fun snapNow(relativePath: String) {
        val inst = InstrumentationRegistry.getInstrumentation()
        val pfd = inst.uiAutomation.executeShellCommand("screencap -p $outRoot/$relativePath")
        ParcelFileDescriptor.AutoCloseInputStream(pfd).use { it.readBytes() }
    }

    private fun buildStates(initial: CubeState, moves: List<CubeMove>): List<CubeState> {
        val list = ArrayList<CubeState>(moves.size + 1)
        var s = initial
        list.add(s)
        for (m in moves) {
            s = s.applyMove(m)
            list.add(s)
        }
        return list
    }

    private fun renderCubeFixtureBitmap(cube: CubeState): Pair<Bitmap, Pair<FloatArray, FloatArray>> {
        val rendered = VirtualCubeCameraRenderer.renderCubeFrame(
            cubeState = cube,
            pose = VirtualCubeCameraRenderer.poseFacingFace(Face.F, extraYawDeg = -22.0, extraPitchDeg = 18.0),
            config = VirtualSceneConfig(width = 720, height = 1280, seed = 4242L)
        )
        val bmp = Bitmap.createBitmap(rendered.patch.width, rendered.patch.height, Bitmap.Config.ARGB_8888)
        val pixels = IntArray(rendered.patch.width * rendered.patch.height)
        val rgb = rendered.patch.rgb
        for (i in pixels.indices) {
            val r = rgb[i * 3].toInt() and 0xFF
            val g = rgb[i * 3 + 1].toInt() and 0xFF
            val b = rgb[i * 3 + 2].toInt() and 0xFF
            pixels[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
        }
        bmp.setPixels(pixels, 0, rendered.patch.width, 0, 0, rendered.patch.width, rendered.patch.height)

        // Matching right-handed perspective & 6-DoF view matrix for the 57 mm virtual cube
        val mv = FloatArray(16)
        Matrix.setIdentityM(mv, 0)
        Matrix.translateM(mv, 0, 0f, 0.012f, -0.22f)
        Matrix.rotateM(mv, 0, 20f, 1f, 0f, 0f)
        Matrix.rotateM(mv, 0, -24f, 0f, 1f, 0f)

        val proj = FloatArray(16)
        Matrix.perspectiveM(proj, 0, 48f, 720f / 1280f, 0.02f, 2.0f)
        return bmp to (mv to proj)
    }

    private fun sampleRegistered(count: Int): Map<Int, RegisteredFaceRecord> {
        val colors = listOf(CubeColor.WHITE, CubeColor.GREEN, CubeColor.RED, CubeColor.BLUE, CubeColor.ORANGE, CubeColor.YELLOW)
        val map = LinkedHashMap<Int, RegisteredFaceRecord>()
        for (i in 0 until count.coerceAtMost(6)) {
            val c = colors[i]
            map[i] = RegisteredFaceRecord(
                id = i,
                centerLab = CieLab(50.0, 0.0, 0.0),
                normalizedCenterLab = CieLab(if (c == CubeColor.WHITE || c == CubeColor.YELLOW) 88.0 else 48.0, 0.0, 0.0),
                displayColor = c,
                displayArgb = c.argbHex,
                labTiles = List(9) { CieLab(50.0, 0.0, 0.0) },
                provisionalColors = List(9) { c },
                glareRatios = FloatArray(9),
                sharpnessScore = 180.0,
                capturedAtMs = 1798640000000L + i * 1000L,
                cameraTopEdgeAngleRad = 0.0
            )
        }
        return map
    }

    @Test
    fun captureCompleteRedesignGallery() {
        val scrambleSeq = CubeMove.parseSequence("R U2 F' D L2 B R' U' F2 D'")
        val scrambled = CubeState.SOLVED.applyMoves(CubeMove.formatSequence(scrambleSeq))
        // Exact verified inverse solution (no cancelling R R' and solves scrambled cleanly!)
        val moves = scrambleSeq.reversed().map { it.inverse() }
        val stepStates = buildStates(scrambled, moves)
        val (fixtureBmp, fixtureMatrices) = renderCubeFixtureBitmap(scrambled)
        val centerQuad = listOf(
            NormPoint(0.32f, 0.36f),
            NormPoint(0.68f, 0.36f),
            NormPoint(0.68f, 0.56f),
            NormPoint(0.32f, 0.56f)
        )

        // ============================================================
        // HOME (Empty, Populated, Active Unfinished Solve)
        // ============================================================
        capture("home/home_empty.png", 1000L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HOME, {}) {
                HomeScreen(UserPreferences(lightingTipDismissed = true), emptyList(), {}, {}, {}, {}, {}, {}, {})
            }
        }
        capture("home/home_history.png", 900L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HOME, {}) {
                HomeScreen(UserPreferences(lightingTipDismissed = false), sampleHistory, {}, {}, {}, {}, {}, {}, {})
            }
        }
        val activeAr = ArSolvingUiState(
            initialState = scrambled,
            moves = moves,
            stepStates = stepStates,
            currentStepIndex = 2,
            solveMode = SolveMode.FAST_PRACTICAL
        )
        capture("home/home_unfinished_solve.png", 900L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HOME, {}) {
                HomeScreen(
                    preferences = UserPreferences(lightingTipDismissed = true),
                    recentSolves = sampleHistory,
                    onStartScanning = {}, onOpenSimulator = {}, onManualInput = {},
                    onOpenHistory = {}, onOpenSettings = {}, onOpenLearn = {}, onDismissTip = {},
                    activeSolve = activeAr
                )
            }
        }

        // ============================================================
        // AR SOLVING (HIGHEST PRIORITY — Reference Layout & Fixtures)
        // ============================================================
        val lockedVerCw = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[0], false)
        capture("ar-solving/ar_cw_locked_fixture.png", 2100L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 0,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerCw,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 14_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC CAMERA FIXTURE • CW (${moves[0].notation})"
            )
        }

        val lockedVerCcw = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, CubeMove(Face.R, 3), false)
        capture("ar-solving/ar_ccw_locked_fixture.png", 1900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 1,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerCcw,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 22_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC CAMERA FIXTURE • CCW (R')"
            )
        }

        val lockedVerHalf = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, CubeMove(Face.U, 2), false)
        capture("ar-solving/ar_180_half_turn_fixture.png", 1900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 2,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerHalf,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 29_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC CAMERA FIXTURE • 180° (U2)"
            )
        }

        val backVer = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, CubeMove(Face.B, 1), true)
        capture("ar-solving/ar_back_face_guidance.png", 1800L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 3,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = backVer,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 35_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC FIXTURE • BACK FACE (B)"
            )
        }

        val targetOri = CubeOrientation.ALL_24.first { it.id == 1 }
        val oriSnap = OrientationGuidanceMachine().start(stepStates[2], CubeOrientation.IDENTITY, targetOri)
        capture("ar-solving/ar_whole_cube_orientation.png", 2400L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 2,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerHalf,
                    showOrientationAssistant = true, orientationGuidance = oriSnap, elapsedMs = 31_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC FIXTURE • WHOLE CUBE"
            )
        }

        capture("ar-solving/ar_tracking_lost_fallback.png", 950L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 4,
                    trackingStatus = TrackingStatus.LOST_FALLBACK, verification = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[4], false),
                    elapsedMs = 42_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {}
            )
        }

        val wrongVer = VerificationSnapshot(
            state = VerificationState.WRONG_MOVE,
            activeOrientation = CubeOrientation.IDENTITY,
            remappedTargetMove = moves[0],
            isHiddenBackFace = false,
            undoCorrectionMove = CubeMove(Face.U, 3), // exact undo of accidentally turning U!
            observedWrongCubeState = scrambled.applyMove(CubeMove(Face.U, 1)),
            userMessage = "Looks like U was turned instead of ${moves[0].notation}."
        )
        capture("ar-solving/ar_wrong_move_recovery.png", 1800L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 0,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = wrongVer,
                    showWrongMoveCorrectionArrow = true, elapsedMs = 19_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC FIXTURE • WRONG MOVE"
            )
        }

        capture("ar-solving/ar_paused.png", 900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 5,
                    isPaused = true, trackingStatus = TrackingStatus.LOCKED_6DOF,
                    verification = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[5], false),
                    elapsedMs = 50_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices
            )
        }

        capture("ar-solving/ar_final_move.png", 900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = moves.lastIndex,
                    trackingStatus = TrackingStatus.LOCKED_6DOF,
                    verification = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves.last(), false),
                    elapsedMs = 88_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices
            )
        }

        // Options sheet
        rule.onNodeWithContentDescription("Solving options & guidance").performClick()
        rule.waitForIdle()
        Thread.sleep(500L)
        snapNow("ar-solving/ar_options_sheet.png")

        // Exit solve dialog
        rule.onNodeWithText("Leave solve").performClick()
        rule.waitForIdle()
        Thread.sleep(400L)
        snapNow("dialogs/dialog_exit_solve.png")

        // Uncertain tracking (desynchronized orientation)
        val desyncVer = VerificationSnapshot(
            state = VerificationState.DESYNCHRONIZED,
            activeOrientation = CubeOrientation.IDENTITY,
            remappedTargetMove = moves[0],
            isHiddenBackFace = false,
            userMessage = "Cube orientation doesn't match this step — tap Position Cube."
        )
        capture("ar-solving/ar_tracking_uncertain.png", 900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 0,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = desyncVer, elapsedMs = 20_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC FIXTURE • UNCERTAIN"
            )
        }

        // Expanded 3D demonstration drawer fallback
        capture("ar-solving/ar_3d_expanded_fallback.png", 950L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 0,
                    trackingStatus = TrackingStatus.LOST_FALLBACK, demoExpanded = true,
                    verification = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[0], false),
                    elapsedMs = 24_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "SYNTHETIC FIXTURE • 3D EXPANDED"
            )
        }

        // ============================================================
        // VERIFICATION (Valid 3D, Invalid, 2D Net)
        // ============================================================
        capture("verification/verification_valid_3d.png", 950L) {
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, emptyList(), FloatArray(54) { 100f }, emptySet(), 12, CubeColor.RED, CubeValidator.validate(scrambled)),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        val twistedCorner = CubeState.SOLVED.let { s ->
            val t = s.stickers.toMutableList()
            val u8 = t[8]; val r0 = t[9]; val f2 = t[20]
            t[8] = f2; t[9] = u8; t[20] = r0
            CubeState(t)
        }
        capture("verification/verification_invalid.png", 900L) {
            VerificationScreen(
                VerificationUiState(twistedCorner, twistedCorner, emptyList(), FloatArray(54) { 100f }, setOf(8, 9, 20), 8, CubeColor.RED, CubeValidator.validate(twistedCorner)),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        capture("verification/verification_2d_net.png", 700L) {
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, emptyList(), FloatArray(54) { 100f }, setOf(11), 11, CubeColor.ORANGE, CubeValidator.validate(scrambled), show2DNet = true),
                true, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }

        // ============================================================
        // SOLVE CONFIG (Default & Loading)
        // ============================================================
        capture("solve-config/solve_config_fast.png", 700L) {
            SolveConfigScreen(SolveConfigUiState(SolveMode.FAST_PRACTICAL), UserPreferences(), ThermalStateSnapshot(), profile, {}, {}, {}, {}, {}, {})
        }
        capture("solve-config/solve_config_fewest_loading.png", 700L) {
            SolveConfigScreen(
                SolveConfigUiState(
                    selectedMode = SolveMode.FEWEST_MOVES,
                    isSolving = true,
                    liveProgress = SolveProgress(bestLengthSoFar = 18, elapsedMs = 1420L, probes = 42000L)
                ),
                UserPreferences(), ThermalStateSnapshot(), profile, {}, {}, {}, {}, {}, {}
            )
        }

        // ============================================================
        // SOLVED
        // ============================================================
        capture("solved/solved_main.png", 1000L) {
            SolvedScreen(
                SolvedSummaryUiState(moves, 19L, 88_000L, OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL, SolveMode.FEWEST_MOVES),
                false, {}, {}
            )
        }
        rule.onNodeWithText("Review Solution").performClick()
        rule.waitForIdle()
        Thread.sleep(500L)
        snapNow("solved/solved_review_sheet.png")

        // ============================================================
        // SIMULATOR (Scrambled + Guided Playback)
        // ============================================================
        val simEngine = CubeSimulatorEngine()
        val simSolvedSnap = simEngine.snapshot
        capture("simulator/simulator_solved.png", 900L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.PRACTICE, {}) {
                SimulatorScreen(
                    state = SimulatorUiState(engineSnapshot = simSolvedSnap, aiStatusSummary = "MobileNetV3 + Stage-0 ONNX ready"),
                    showColorblindGlyphs = false,
                    onBack = {}, onApplyMove = {}, onScramble = {}, onUndo = {}, onRedo = {},
                    onResetSolved = {}, onReplayFromStart = {}, onSolve = {}, onGuidedNext = {},
                    onGuidedPrev = {}, onToggleAutoPlay = {}, onCycleSpeed = {}, onToggleQaDiagnostics = {},
                    onRunVirtualQa = {}, onTestInvalidState = {}
                )
            }
        }
        val simScr = simEngine.scramble(seed = 202604L, moveCount = 16)
        val simVerifiedSolution = simScr.scrambleMoves.reversed().map { it.inverse() }
        capture("simulator/simulator_scrambled.png", 1600L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.PRACTICE, {}) {
                SimulatorScreen(
                    state = SimulatorUiState(engineSnapshot = simScr, aiStatusSummary = "MobileNetV3 + Stage-0 ONNX ready"),
                    showColorblindGlyphs = false,
                    onBack = {}, onApplyMove = {}, onScramble = {}, onUndo = {}, onRedo = {},
                    onResetSolved = {}, onReplayFromStart = {}, onSolve = {}, onGuidedNext = {},
                    onGuidedPrev = {}, onToggleAutoPlay = {}, onCycleSpeed = {}, onToggleQaDiagnostics = {},
                    onRunVirtualQa = {}, onTestInvalidState = {}
                )
            }
        }
        simEngine.loadGuidedSolution(simVerifiedSolution)
        capture("simulator/simulator_playback.png", 1600L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.PRACTICE, {}) {
                SimulatorScreen(
                    state = SimulatorUiState(engineSnapshot = simEngine.snapshot, solveLatencyMs = 14L),
                    showColorblindGlyphs = false,
                    onBack = {}, onApplyMove = {}, onScramble = {}, onUndo = {}, onRedo = {},
                    onResetSolved = {}, onReplayFromStart = {}, onSolve = {}, onGuidedNext = {},
                    onGuidedPrev = {}, onToggleAutoPlay = {}, onCycleSpeed = {}, onToggleQaDiagnostics = {},
                    onRunVirtualQa = {}, onTestInvalidState = {}
                )
            }
        }

        // ============================================================
        // HISTORY & SETTINGS & LEARN
        // ============================================================
        capture("history/history_populated.png", 700L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HISTORY, {}) {
                HistoryScreen(sampleHistory, {}, {}, {})
            }
        }
        rule.onNodeWithText("Clear All").performClick()
        rule.waitForIdle()
        Thread.sleep(400L)
        snapNow("dialogs/dialog_clear_history.png")
        capture("history/history_empty.png", 700L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HISTORY, {}) {
                HistoryScreen(emptyList(), {}, {}, {})
            }
        }
        capture("settings/settings_main.png", 700L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.SETTINGS, {}) {
                SettingsScreen(UserPreferences(), ThermalStateSnapshot(), profile, {}, {}, {}, {}, {}, {}, {})
            }
        }
        rule.onNodeWithText("Performance & Diagnostics").performScrollTo().performClick()
        rule.waitForIdle()
        Thread.sleep(700L)
        rule.onNodeWithText("100% offline • Zero INTERNET permission").performScrollTo()
        rule.waitForIdle()
        Thread.sleep(400L)
        snapNow("settings/settings_diagnostics_expanded.png")

        capture("learn/learn_quarter_turn.png", 950L) {
            LearnScreen(onBack = {})
        }
        rule.onNodeWithText("Whole Cube").performClick()
        rule.waitForIdle()
        Thread.sleep(750L)
        snapNow("learn/learn_whole_cube.png")

        // ============================================================
        // SCANNER (Searching & 6-Faces Complete — camera unavailable safe state)
        // ============================================================
        capture("scanner/scanner_searching.png", 800L) {
            ScannerScreen(
                state = ScannerUiState(registeredFaces = emptyMap(), cameraHardwareLevel = "LEVEL_3"),
                thermalState = ThermalStateSnapshot(),
                runtimeProfile = profile,
                showColorblindGlyphs = false,
                onCameraInspected = {}, onHardwareInfo = {}, onAeAwbLocked = {}, onFrameFeedback = { _, _ -> },
                onToggleTorch = {}, onSelectSlotToRescan = {}, onCancelSlotRescan = {}, onUndoLastFace = {},
                onResetAllFaces = {}, onManualRecordCaptured = { _, _ -> }, onManualCaptureRejected = {},
                onOpenManualSetup = {}, onClose = {}
            )
        }
        capture("scanner/scanner_5_of_6.png", 800L) {
            ScannerScreen(
                state = ScannerUiState(
                    registeredFaces = sampleRegistered(5),
                    cameraHardwareLevel = "LEVEL_3",
                    liveFeedback = ScanFrameFeedback(
                        scannerState = ScannerState.CUBE_DETECTED,
                        provisionalColors = List(9) { CubeColor.YELLOW },
                        colorClassifications = emptyList(),
                        labTiles = emptyList(),
                        glareRatios = FloatArray(9),
                        sharpnessScore = 150.0,
                        quadDetected = true,
                        gridMetrics = null,
                        gateReport = ScanGateReport(true, true, true, true, true, false, false, ""),
                        holdProgress = 0.65f,
                        hintMessage = "Hold steady — capturing Yellow face",
                        canManualCapture = true,
                        readyObservation = null,
                        trackedFaces = emptyList()
                    )
                ),
                thermalState = ThermalStateSnapshot(),
                runtimeProfile = profile,
                showColorblindGlyphs = false,
                onCameraInspected = {}, onHardwareInfo = {}, onAeAwbLocked = {}, onFrameFeedback = { _, _ -> },
                onToggleTorch = {}, onSelectSlotToRescan = {}, onCancelSlotRescan = {}, onUndoLastFace = {},
                onResetAllFaces = {}, onManualRecordCaptured = { _, _ -> }, onManualCaptureRejected = {},
                onOpenManualSetup = {}, onClose = {}
            )
        }

        capture("scanner/scanner_6_complete.png", 800L) {
            ScannerScreen(
                state = ScannerUiState(
                    registeredFaces = sampleRegistered(6),
                    isReconstructing = false,
                    cameraHardwareLevel = "LEVEL_3",
                    liveFeedback = ScanFrameFeedback(
                        scannerState = ScannerState.ALL_CAPTURED,
                        provisionalColors = List(9) { CubeColor.YELLOW },
                        colorClassifications = emptyList(),
                        labTiles = emptyList(),
                        glareRatios = FloatArray(9),
                        sharpnessScore = 170.0,
                        quadDetected = true,
                        gridMetrics = null,
                        gateReport = ScanGateReport(true, true, true, true, true, true, true, ""),
                        holdProgress = 1.0f,
                        hintMessage = "All 6 faces captured — verifying cube",
                        canManualCapture = false,
                        readyObservation = null,
                        trackedFaces = emptyList()
                    )
                ),
                thermalState = ThermalStateSnapshot(),
                runtimeProfile = profile,
                showColorblindGlyphs = false,
                onCameraInspected = {}, onHardwareInfo = {}, onAeAwbLocked = {}, onFrameFeedback = { _, _ -> },
                onToggleTorch = {}, onSelectSlotToRescan = {}, onCancelSlotRescan = {}, onUndoLastFace = {},
                onResetAllFaces = {}, onManualRecordCaptured = { _, _ -> }, onManualCaptureRejected = {},
                onOpenManualSetup = {}, onClose = {}
            )
        }
        capture("scanner/scanner_low_confidence.png", 800L) {
            ScannerScreen(
                state = ScannerUiState(
                    registeredFaces = sampleRegistered(2),
                    cameraHardwareLevel = "LEVEL_3",
                    liveFeedback = ScanFrameFeedback(
                        scannerState = ScannerState.LOW_CONFIDENCE,
                        provisionalColors = List(9) { CubeColor.ORANGE },
                        colorClassifications = emptyList(),
                        labTiles = emptyList(),
                        glareRatios = FloatArray(9),
                        sharpnessScore = 62.0,
                        quadDetected = true,
                        gridMetrics = null,
                        gateReport = ScanGateReport(true, true, true, false, false, false, false, "Low color margin"),
                        holdProgress = 0.0f,
                        hintMessage = "Glare or low light detected — tilt slightly",
                        canManualCapture = false,
                        readyObservation = null,
                        trackedFaces = emptyList()
                    )
                ),
                thermalState = ThermalStateSnapshot(),
                runtimeProfile = profile,
                showColorblindGlyphs = false,
                onCameraInspected = {}, onHardwareInfo = {}, onAeAwbLocked = {}, onFrameFeedback = { _, _ -> },
                onToggleTorch = {}, onSelectSlotToRescan = {}, onCancelSlotRescan = {}, onUndoLastFace = {},
                onResetAllFaces = {}, onManualRecordCaptured = { _, _ -> }, onManualCaptureRejected = {},
                onOpenManualSetup = {}, onClose = {}
            )
        }

        fixtureBmp.recycle()
    }

    @Test
    fun captureCompact360dpFont130SpotChecks() {
        val scrambleSeq = CubeMove.parseSequence("R U2 F' D L2 B R' U' F2 D'")
        val scrambled = CubeState.SOLVED.applyMoves(CubeMove.formatSequence(scrambleSeq))
        // Exact verified inverse solution (no cancelling R R' and solves scrambled cleanly!)
        val moves = scrambleSeq.reversed().map { it.inverse() }
        val stepStates = buildStates(scrambled, moves)
        val (fixtureBmp, fixtureMatrices) = renderCubeFixtureBitmap(scrambled)
        val centerQuad = listOf(
            NormPoint(0.32f, 0.36f),
            NormPoint(0.68f, 0.36f),
            NormPoint(0.68f, 0.56f),
            NormPoint(0.32f, 0.56f)
        )
        val activeAr = ArSolvingUiState(
            initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 2,
            solveMode = SolveMode.FAST_PRACTICAL
        )
        capture("compact_360dp_font130/home_unfinished_solve.png", 900L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.HOME, {}) {
                HomeScreen(
                    preferences = UserPreferences(lightingTipDismissed = true),
                    recentSolves = sampleHistory,
                    onStartScanning = {}, onOpenSimulator = {}, onManualInput = {},
                    onOpenHistory = {}, onOpenSettings = {}, onOpenLearn = {}, onDismissTip = {},
                    activeSolve = activeAr
                )
            }
        }
        val lockedVerCw = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[0], false)
        capture("compact_360dp_font130/ar_cw_locked_fixture.png", 950L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 0,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerCw,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 14_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "360dp 1.3× • CW (R)"
            )
        }
        val lockedVerHalf = VerificationSnapshot(VerificationState.WAITING, CubeOrientation.IDENTITY, moves[2], false)
        capture("compact_360dp_font130/ar_180_half_turn_fixture.png", 900L) {
            ArSolvingScreen(
                state = ArSolvingUiState(
                    initialState = scrambled, moves = moves, stepStates = stepStates, currentStepIndex = 2,
                    trackingStatus = TrackingStatus.LOCKED_6DOF, verification = lockedVerHalf,
                    trackedQuadPreviewNorm = centerQuad, lastOrientationMatchScore = 9,
                    lastObservedOrientation = CubeOrientation.IDENTITY, elapsedMs = 29_000L
                ),
                colorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
                preferences = UserPreferences(), thermalState = ThermalStateSnapshot(), runtimeProfile = profile,
                onCameraInspected = {}, onTrackedPose = {}, onPrevious = {}, onTogglePause = {}, onNext = {},
                onRestartSolve = {}, onShowUndoArrow = {}, onToggleObservedWrongCube = {}, onReplanWrongMove = {},
                onOpenOrientationAssistant = {}, onConfirmOrientationHeld = {}, onRecalibrate = {}, onRescan = {}, onExit = {},
                debugCameraBackdrop = fixtureBmp, debugTrackedPose = fixtureMatrices,
                debugFixtureLabel = "360dp 1.3× • 180° (U2)"
            )
        }
        capture("compact_360dp_font130/verification_valid_3d.png", 850L) {
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, emptyList(), FloatArray(54) { 100f }, emptySet(), 12, CubeColor.RED, CubeValidator.validate(scrambled)),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        capture("compact_360dp_font130/settings_main.png", 700L) {
            CubeGuideAdaptiveNavScaffold(PrimaryDestination.SETTINGS, {}) {
                SettingsScreen(UserPreferences(), ThermalStateSnapshot(), profile, {}, {}, {}, {}, {}, {}, {})
            }
        }
        fixtureBmp.recycle()
    }
}
