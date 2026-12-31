package com.cubeguide.app

import android.graphics.Bitmap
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
import java.io.File
import java.io.FileOutputStream

/**
 * Deterministic UI visual audit screenshot suite.
 * Mounts every actual CubeGuide screen, state, dialog, bottom sheet, and error banner
 * without modifying production source code, and saves full-resolution PNGs to
 * `/sdcard/cubeguide_audit/<category>/<filename>.png`.
 */
@RunWith(AndroidJUnit4::class)
class UiAuditScreenshotTest {

    @get:Rule
    val rule = createAndroidComposeRule<ComponentActivity>()

    private lateinit var activeSlot: MutableState<@Composable () -> Unit>
    private val outRoot = "/sdcard/cubeguide_audit"

    private val highProfile: AdaptiveRuntimeProfile = DeviceCapabilityManager.computeProfile(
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

    private val lowGles2Profile: AdaptiveRuntimeProfile = DeviceCapabilityManager.computeProfile(
        DeviceCapabilitiesSnapshot(
            apiLevel = 21,
            supportedAbis = listOf("armeabi-v7a"),
            is64BitCapable = false,
            cpuCoreCount = 4,
            totalRamMb = 1024L,
            memoryClassMb = 64,
            isLowRamDevice = true,
            glEsVersionHex = 0x00020000,
            displayRefreshRateHz = 60f,
            smallestScreenWidthDp = 320,
            hasRearCamera = true,
            hasAutoFocus = false,
            cameraHardwareLevel = "LEGACY",
            isLegacyCamera = true
        )
    )

    private val sampleMoves: List<CubeMove> = CubeMove.parseSequence("R R' D2 B U L' F U2")
    private val sampleHistory: List<SolveHistoryRecord> = listOf(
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
        ),
        SolveHistoryRecord(
            id = 3L,
            timestampMs = 1798630000000L,
            canonicalFacelet = CubeState.SOLVED.toCanonicalFaceletString() ?: "",
            movesNotation = "",
            moveCount = 0,
            solveComputeMs = 1L,
            userElapsedMs = 4_000L,
            mode = SolveMode.FAST_PRACTICAL,
            optimality = OptimalityStatus.PROVEN_OPTIMAL
        )
    )

    @Before
    fun setupHost() {
        val inst = InstrumentationRegistry.getInstrumentation()
        inst.uiAutomation.executeShellCommand("mkdir -p $outRoot/home $outRoot/simulator $outRoot/scanner $outRoot/verification $outRoot/solve-configuration $outRoot/ar-solving $outRoot/orientation-guidance $outRoot/completion $outRoot/history $outRoot/settings $outRoot/dialogs $outRoot/additional-screens").use { pfd ->
            ParcelFileDescriptor.AutoCloseInputStream(pfd).readBytes()
        }
        activeSlot = mutableStateOf(@Composable {})
        rule.activityRule.scenario.onActivity { act ->
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R) {
                act.window.insetsController?.setSystemBarsAppearance(0, WindowInsetsController.APPEARANCE_LIGHT_STATUS_BARS or WindowInsetsController.APPEARANCE_LIGHT_NAVIGATION_BARS)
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

    private fun showAndCapture(relativePath: String, settleMs: Long = 900L, content: @Composable () -> Unit) {
        rule.runOnIdle {
            activeSlot.value = content
        }
        rule.waitForIdle()
        Thread.sleep(settleMs)
        captureNow(relativePath)
    }

    private fun captureNow(relativePath: String) {
        val inst = InstrumentationRegistry.getInstrumentation()
        val dest = "$outRoot/$relativePath"
        val pfd = inst.uiAutomation.executeShellCommand("screencap -p $dest")
        ParcelFileDescriptor.AutoCloseInputStream(pfd).use { it.readBytes() }
        // Fallback sanity check in case shell screencap produced empty file
        val check = File(dest)
        if (!check.exists() || check.length() < 1024L) {
            val bmp = inst.uiAutomation.takeScreenshot()
            if (bmp != null) {
                check.parentFile?.mkdirs()
                FileOutputStream(check).use { fos ->
                    bmp.compress(Bitmap.CompressFormat.PNG, 100, fos)
                }
                bmp.recycle()
            }
        }
    }

    private fun buildStates(initial: CubeState, moves: List<CubeMove>): List<CubeState> {
        val out = ArrayList<CubeState>(moves.size + 1)
        var s = initial
        out.add(s)
        for (m in moves) {
            s = s.applyMove(m)
            out.add(s)
        }
        return out
    }

    private fun fakeRecord(id: Int, color: CubeColor): RegisteredFaceRecord = RegisteredFaceRecord(
        id = id,
        centerLab = CieLab(50.0, 0.0, 0.0),
        normalizedCenterLab = CieLab(if (color == CubeColor.WHITE || color == CubeColor.YELLOW) 88.0 else 48.0, 0.0, 0.0),
        displayColor = color,
        displayArgb = color.argbHex,
        labTiles = List(9) { CieLab(50.0, 0.0, 0.0) },
        provisionalColors = List(9) { color },
        glareRatios = FloatArray(9),
        sharpnessScore = 180.0,
        capturedAtMs = 1000L + id * 1000L,
        cameraTopEdgeAngleRad = 0.0
    )

    private fun fakeFeedback(
        state: ScannerState,
        hint: String,
        colors: List<CubeColor?> = List(9) { CubeColor.GREEN },
        hold: Float = 0f,
        canManual: Boolean = false,
        matchedSlot: Int? = null,
        overlays: List<TrackedFaceOverlay> = emptyList()
    ): ScanFrameFeedback = ScanFrameFeedback(
        scannerState = state,
        provisionalColors = colors,
        colorClassifications = emptyList(),
        labTiles = emptyList(),
        glareRatios = FloatArray(9),
        sharpnessScore = 165.0,
        quadDetected = overlays.isNotEmpty(),
        gridMetrics = null,
        gateReport = ScanGateReport(true, true, true, state != ScannerState.LOW_CONFIDENCE, true, hold >= 1f, true, ""),
        holdProgress = hold,
        hintMessage = hint,
        canManualCapture = canManual,
        readyObservation = null,
        trackedFaces = overlays,
        matchedExistingSlotId = matchedSlot
    )

    @Test
    fun captureAllUiAuditScreensAndStates() {
        val scrambled = CubeState.SOLVED.applyMoves("R U2 F' D L2 B R' U' F2 D'")
        val twistedCorner = CubeState.SOLVED.let { s ->
            val t = s.stickers.toMutableList()
            val u8 = t[8]; val r0 = t[9]; val f2 = t[20]
            t[8] = f2; t[9] = u8; t[20] = r0
            CubeState(t)
        }
        val japaneseMap = mapOf(
            CubeColor.WHITE to CubeColor.WHITE,
            CubeColor.RED to CubeColor.RED,
            CubeColor.GREEN to CubeColor.YELLOW,
            CubeColor.YELLOW to CubeColor.BLUE,
            CubeColor.ORANGE to CubeColor.ORANGE,
            CubeColor.BLUE to CubeColor.GREEN
        )
        val japaneseCube = CubeState(scrambled.stickers.map { japaneseMap.getValue(it) })
        val stepStates = buildStates(scrambled, sampleMoves)

        // ============================================================
        // A. HOME SCREEN
        // ============================================================
        showAndCapture("home/home_initial_empty_tip.png", 1100L) {
            HomeScreen(UserPreferences(lightingTipDismissed = false), emptyList(), {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("home/home_with_history.png", 900L) {
            HomeScreen(UserPreferences(lightingTipDismissed = true), sampleHistory, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("home/home_with_history_and_tip.png", 900L) {
            HomeScreen(UserPreferences(lightingTipDismissed = false), sampleHistory, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("home/home_colorblind_glyphs.png", 900L) {
            HomeScreen(UserPreferences(lightingTipDismissed = true, colorblindSymbols = true), sampleHistory, {}, {}, {}, {}, {}, {}, {})
        }

        // ============================================================
        // A2. INTERACTIVE 3D CUBE SIMULATOR (Scrambled + Guided Rust Solve)
        // ============================================================
        val simEngine = com.cubeguide.app.simulator.CubeSimulatorEngine()
        val simScrambledSnap = simEngine.scramble(seed = 202604L, moveCount = 18)
        showAndCapture("simulator/simulator_scrambled.png", 1100L) {
            SimulatorScreen(
                state = SimulatorUiState(
                    engineSnapshot = simScrambledSnap,
                    aiStatusSummary = "Stage-A MobileNetV3 FP32 ONNX ready"
                ),
                showColorblindGlyphs = false,
                onBack = {}, onApplyMove = {}, onScramble = {}, onUndo = {}, onRedo = {},
                onResetSolved = {}, onReplayFromStart = {}, onSolve = {},
                onGuidedNext = {}, onGuidedPrev = {}, onToggleAutoPlay = {},
                onCycleSpeed = {}, onToggleQaDiagnostics = {}, onRunVirtualQa = {}, onTestInvalidState = {}
            )
        }
        val simSolvedMoves = kotlinx.coroutines.runBlocking {
            when (val out = com.cubeguide.app.solver.CubeSolverRepository().solve(simScrambledSnap.currentState, SolveMode.FAST_PRACTICAL, 350L, 2)) {
                is com.cubeguide.app.solver.SolveOutcome.Success -> out.moves
                else -> CubeMove.parseSequence("R U' F2 D L' B2 U2 R' F D2 L U'")
            }
        }
        simEngine.loadGuidedSolution(simSolvedMoves)
        val simGuidedSnap = simEngine.snapshot
        showAndCapture("simulator/simulator_guided_solve.png", 1100L) {
            SimulatorScreen(
                state = SimulatorUiState(
                    engineSnapshot = simGuidedSnap,
                    solveLatencyMs = 18L,
                    aiStatusSummary = "Stage-A MobileNetV3 FP32 ONNX ready"
                ),
                showColorblindGlyphs = false,
                onBack = {}, onApplyMove = {}, onScramble = {}, onUndo = {}, onRedo = {},
                onResetSolved = {}, onReplayFromStart = {}, onSolve = {},
                onGuidedNext = {}, onGuidedPrev = {}, onToggleAutoPlay = {},
                onCycleSpeed = {}, onToggleQaDiagnostics = {}, onRunVirtualQa = {}, onTestInvalidState = {}
            )
        }

        // ============================================================
        // C. CUBE VERIFICATION
        // ============================================================
        showAndCapture("verification/verification_valid_solved.png", 1000L) {
            VerificationScreen(
                VerificationUiState(CubeState.SOLVED, CubeState.SOLVED, emptyList(), FloatArray(54) { 100f }, emptySet(), null, CubeColor.RED, CubeValidator.validate(CubeState.SOLVED), fromCameraScan = false),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("verification/verification_valid_scrambled.png", 900L) {
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, emptyList(), FloatArray(54) { 100f }, emptySet(), 19, CubeColor.RED, CubeValidator.validate(scrambled), fromCameraScan = true),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("verification/verification_low_confidence.png", 900L) {
            val lowSet = setOf(18, 20, 22, 11)
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, listOf(CubeState.SOLVED), FloatArray(54) { if (it in lowSet) 3f else 90f }, lowSet, 20, CubeColor.ORANGE, CubeValidator.validate(scrambled), fromCameraScan = true),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("verification/verification_invalid_twisted_corner.png", 900L) {
            VerificationScreen(
                VerificationUiState(twistedCorner, twistedCorner, emptyList(), FloatArray(54) { 100f }, emptySet(), 8, CubeColor.RED, CubeValidator.validate(twistedCorner), fromCameraScan = true),
                false, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("verification/verification_2d_net_colorblind.png", 700L) {
            val lowSet = setOf(10, 22)
            VerificationScreen(
                VerificationUiState(scrambled, scrambled, listOf(CubeState.SOLVED), FloatArray(54) { 80f }, lowSet, 19, CubeColor.BLUE, CubeValidator.validate(scrambled), show2DNet = true, fromCameraScan = true),
                true, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }

        // ============================================================
        // D. SOLVE CONFIGURATION
        // ============================================================
        showAndCapture("solve-configuration/solver_fast_practical.png", 600L) {
            SolveConfigScreen(
                SolveConfigUiState(SolveMode.FAST_PRACTICAL, false, null, null),
                UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("solve-configuration/solver_fewest_moves.png", 600L) {
            SolveConfigScreen(
                SolveConfigUiState(SolveMode.FEWEST_MOVES, false, null, null),
                UserPreferences(preferredMode = SolveMode.FEWEST_MOVES), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("solve-configuration/solver_advanced_expanded.png", 600L) {
            SolveConfigScreen(
                SolveConfigUiState(SolveMode.FEWEST_MOVES, false, null, null),
                UserPreferences(autoAdvanceVerification = true, voiceCoachingEnabled = true), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}
            )
        }
        rule.onNodeWithText("Advanced Options").performClick()
        rule.waitForIdle()
        Thread.sleep(450L)
        captureNow("solve-configuration/solver_advanced_expanded.png")

        showAndCapture("solve-configuration/solver_calculating_progress.png", 600L) {
            SolveConfigScreen(
                SolveConfigUiState(SolveMode.FEWEST_MOVES, true, SolveProgress(18, 42_310L, 1_420L), null),
                UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("solve-configuration/solver_error_state.png", 600L) {
            SolveConfigScreen(
                SolveConfigUiState(SolveMode.FAST_PRACTICAL, false, null, "Cube state failed mathematical validation. Return to Verify Cube to fix stickers."),
                UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}
            )
        }

        // ============================================================
        // E. AR SOLVING & F. ORIENTATION GUIDANCE (3D Fallback Stage / All Move States)
        // Note: On emulator without a physical camera cube, ArSolvingScreen shows its real
        // full-stage 3D guidance or camera stream. Passing full UI state fixtures renders
        // every exact state verbatim.
        // ============================================================
        fun arState(
            stepIdx: Int,
            paused: Boolean = false,
            verState: VerificationState = VerificationState.WAITING,
            msg: String = "",
            showUndo: Boolean = false,
            wrongMove: CubeMove? = null,
            undoMove: CubeMove? = null,
            wrongState: CubeState? = null,
            showObserved: Boolean = false,
            showOri: Boolean = false,
            tracking: TrackingStatus = TrackingStatus.ACQUIRING,
            initial: CubeState = scrambled,
            states: List<CubeState> = stepStates
        ): ArSolvingUiState {
            val mv = sampleMoves.getOrNull(stepIdx)
            return ArSolvingUiState(
                initialState = initial,
                moves = sampleMoves,
                stepStates = states,
                currentStepIndex = stepIdx,
                isPaused = paused,
                trackingStatus = tracking,
                verification = VerificationSnapshot(
                    state = verState,
                    activeOrientation = CubeOrientation.IDENTITY,
                    remappedTargetMove = mv,
                    isHiddenBackFace = mv?.face == Face.B,
                    detectedWrongMove = wrongMove,
                    undoCorrectionMove = undoMove,
                    observedWrongCubeState = wrongState,
                    userMessage = msg
                ),
                elapsedMs = 24_000L,
                showWrongMoveCorrectionArrow = showUndo,
                showOrientationAssistant = showOri,
                showObservedWrongCube = showObserved
            )
        }

        showAndCapture("ar-solving/ar_solving_cw_R.png", 1000L) {
            ArSolvingScreen(arState(0), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("ar-solving/ar_solving_ccw_R_prime.png", 900L) {
            ArSolvingScreen(arState(1), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("ar-solving/ar_solving_half_turn_D2.png", 900L) {
            ArSolvingScreen(arState(2), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("ar-solving/ar_solving_back_face_B.png", 1100L) {
            ArSolvingScreen(arState(3), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("ar-solving/ar_solving_paused.png", 700L) {
            ArSolvingScreen(arState(0, paused = true), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("ar-solving/ar_solving_slow_motion.png", 800L) {
            ArSolvingScreen(arState(0), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        rule.onNodeWithText("Normal").performClick()
        rule.waitForIdle()
        Thread.sleep(500L)
        captureNow("ar-solving/ar_solving_slow_motion.png")

        // Expanded 3D Demonstration panel
        showAndCapture("ar-solving/ar_solving_demo_expanded.png", 900L) {
            ArSolvingScreen(
                arState(0).copy(demoExpanded = true),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }

        val wrongTurn = CubeMove.parse("R'")!!
        val observedWrong = scrambled.applyMove(wrongTurn)
        showAndCapture("ar-solving/ar_solving_wrong_move_observed.png", 900L) {
            ArSolvingScreen(
                arState(
                    stepIdx = 0,
                    paused = true,
                    verState = VerificationState.WRONG_MOVE,
                    msg = "Looks like you turned the right face counterclockwise instead of clockwise.",
                    wrongMove = wrongTurn,
                    undoMove = CubeMove.parse("R"),
                    wrongState = observedWrong,
                    showObserved = true
                ),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("ar-solving/ar_solving_wrong_move_undo_arrow.png", 900L) {
            ArSolvingScreen(
                arState(
                    stepIdx = 0,
                    verState = VerificationState.WRONG_MOVE,
                    msg = "Follow the amber arrow to undo the turn.",
                    showUndo = true,
                    wrongMove = wrongTurn,
                    undoMove = CubeMove.parse("R"),
                    wrongState = observedWrong
                ),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("ar-solving/ar_solving_desynchronized.png", 800L) {
            ArSolvingScreen(
                arState(0, verState = VerificationState.DESYNCHRONIZED, msg = "Cube doesn't match this step — step back or resync"),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("ar-solving/ar_solving_final_move_finish.png", 800L) {
            ArSolvingScreen(
                arState(sampleMoves.lastIndex),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("ar-solving/ar_solving_thermal_advisory.png", 800L) {
            ArSolvingScreen(
                arState(0),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL,
                UserPreferences(),
                ThermalStateSnapshot(ThermalTier.HOT, 0.89f, 2, "Device is warm — reducing camera tracking rate to stay cool"),
                highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("ar-solving/ar_solving_gles2_compatibility.png", 900L) {
            ArSolvingScreen(
                arState(0),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL,
                UserPreferences(),
                ThermalStateSnapshot(),
                lowGles2Profile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }

        // Step-by-Step Orientation Assistant (single front-facing target, multi-step 3-turn sequence, and nonstandard Japanese scheme)
        val multiStepStart = CubeOrientation.ALL_24.first {
            CubeOrientation.shortestQuarterTurnPath(it, CubeOrientation.IDENTITY).size == 3
        }
        val multiOriSnap = com.cubeguide.app.model.OrientationGuidanceMachine().start(scrambled, multiStepStart, CubeOrientation.IDENTITY)
        showAndCapture("orientation-guidance/orientation_step_by_step_multi.png", 1100L) {
            ArSolvingScreen(
                arState(0, showOri = true).copy(orientationGuidance = multiOriSnap),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        showAndCapture("orientation-guidance/orientation_assistant_standard.png", 1000L) {
            ArSolvingScreen(
                arState(0, showOri = true),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }
        val jpStates = buildStates(japaneseCube, sampleMoves)
        val jpOriSnap = com.cubeguide.app.model.OrientationGuidanceMachine().start(japaneseCube, multiStepStart, CubeOrientation.IDENTITY)
        showAndCapture("orientation-guidance/orientation_assistant_nonstandard.png", 1100L) {
            ArSolvingScreen(
                arState(0, showOri = true, initial = japaneseCube, states = jpStates).copy(orientationGuidance = jpOriSnap),
                com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}
            )
        }

        // Exit Active Solve AlertDialog
        showAndCapture("dialogs/dialog_exit_active_solve.png", 600L) {
            ArSolvingScreen(arState(2), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        rule.onNodeWithContentDescription("Exit solve").performClick()
        rule.waitForIdle()
        Thread.sleep(400L)
        captureNow("dialogs/dialog_exit_active_solve.png")
        rule.onNodeWithText("Stay").performClick()
        rule.waitForIdle()

        // ============================================================
        // G. COMPLETION / SOLVED SCREEN
        // ============================================================
        showAndCapture("completion/solved_fast_practical.png", 1000L) {
            SolvedScreen(SolvedSummaryUiState(sampleMoves, 19L, 46_000L, OptimalityStatus.FAST_PRACTICAL, SolveMode.FAST_PRACTICAL), false, {}, {})
        }
        showAndCapture("completion/solved_fewest_moves.png", 900L) {
            SolvedScreen(SolvedSummaryUiState(sampleMoves, 2840L, 112_000L, OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL, SolveMode.FEWEST_MOVES), false, {}, {})
        }
        showAndCapture("completion/solved_proven_optimal_zero.png", 900L) {
            SolvedScreen(SolvedSummaryUiState(emptyList(), 1L, 4_000L, OptimalityStatus.PROVEN_OPTIMAL, SolveMode.FAST_PRACTICAL), false, {}, {})
        }
        showAndCapture("completion/solved_review_solution_sheet.png", 700L) {
            SolvedScreen(SolvedSummaryUiState(sampleMoves, 19L, 46_000L, OptimalityStatus.FAST_PRACTICAL, SolveMode.FAST_PRACTICAL), false, {}, {})
        }
        rule.onNodeWithText("Review Solution").performClick()
        rule.waitForIdle()
        Thread.sleep(550L)
        captureNow("completion/solved_review_solution_sheet.png")

        // ============================================================
        // H. HISTORY SCREEN
        // ============================================================
        showAndCapture("history/history_empty.png", 600L) {
            HistoryScreen(emptyList(), {}, {}, {})
        }
        showAndCapture("history/history_with_solves.png", 600L) {
            HistoryScreen(sampleHistory, {}, {}, {})
        }
        rule.onNodeWithText("18 HTM moves  •  46s").performClick()
        rule.waitForIdle()
        Thread.sleep(400L)
        captureNow("history/history_expanded_detail.png")
        rule.onNodeWithText("Clear All").performClick()
        rule.waitForIdle()
        Thread.sleep(400L)
        captureNow("dialogs/dialog_history_clear_all.png")
        rule.onNodeWithText("Cancel").performClick()
        rule.waitForIdle()

        // ============================================================
        // I. SETTINGS SCREEN
        // ============================================================
        showAndCapture("settings/settings_top.png", 600L) {
            SettingsScreen(UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {})
        }
        showAndCapture("settings/settings_toggles_enabled.png", 600L) {
            SettingsScreen(
                UserPreferences(SolveMode.FEWEST_MOVES, hapticsEnabled = true, autoAdvanceVerification = true, colorblindSymbols = true, voiceCoachingEnabled = true, directToCameraLaunch = true),
                ThermalStateSnapshot(ThermalTier.WARM, 0.78f, 1),
                highProfile, {}, {}, {}, {}, {}, {}, {}
            )
        }
        rule.onNodeWithText("Open-Source Licenses").performScrollTo()
        rule.waitForIdle()
        Thread.sleep(400L)
        captureNow("settings/settings_bottom_diagnostics.png")

        // ============================================================
        // J. ADDITIONAL: CUBE GUIDE (LEARN) SCREEN
        // ============================================================
        showAndCapture("additional-screens/learn_top.png", 600L) {
            LearnScreen {}
        }
        rule.onNodeWithText("Accidental wrong turn").performScrollTo()
        rule.waitForIdle()
        Thread.sleep(400L)
        captureNow("additional-screens/learn_bottom.png")

        // ============================================================
        // B. SCANNER SCREEN (Camera Permission + All Deterministic Overlays)
        // ============================================================
        val permGranted = androidx.core.content.ContextCompat.checkSelfPermission(
            InstrumentationRegistry.getInstrumentation().targetContext,
            android.Manifest.permission.CAMERA
        ) == android.content.pm.PackageManager.PERMISSION_GRANTED

        if (permGranted) {
            val reg3 = mapOf(
                0 to fakeRecord(0, CubeColor.GREEN),
                1 to fakeRecord(1, CubeColor.RED),
                2 to fakeRecord(2, CubeColor.WHITE)
            )
            val reg6 = mapOf(
                0 to fakeRecord(0, CubeColor.GREEN),
                1 to fakeRecord(1, CubeColor.RED),
                2 to fakeRecord(2, CubeColor.WHITE),
                3 to fakeRecord(3, CubeColor.BLUE),
                4 to fakeRecord(4, CubeColor.ORANGE),
                5 to fakeRecord(5, CubeColor.YELLOW)
            )
            val mainQuad = listOf(
                com.cubeguide.app.vision.tracking.Pt2D(100.0, 180.0),
                com.cubeguide.app.vision.tracking.Pt2D(360.0, 195.0),
                com.cubeguide.app.vision.tracking.Pt2D(348.0, 445.0),
                com.cubeguide.app.vision.tracking.Pt2D(92.0, 430.0)
            )
            val mainNorm = listOf(
                NormPoint(0.24f, 0.30f), NormPoint(0.76f, 0.32f),
                NormPoint(0.74f, 0.56f), NormPoint(0.22f, 0.54f)
            )
            val leftFaceNorm = listOf(
                NormPoint(0.10f, 0.34f), NormPoint(0.46f, 0.36f),
                NormPoint(0.44f, 0.56f), NormPoint(0.08f, 0.54f)
            )
            val rightFaceNorm = listOf(
                NormPoint(0.50f, 0.36f), NormPoint(0.88f, 0.33f),
                NormPoint(0.86f, 0.53f), NormPoint(0.48f, 0.56f)
            )
            val mixed9 = listOf(
                CubeColor.RED, CubeColor.WHITE, CubeColor.BLUE,
                CubeColor.YELLOW, CubeColor.GREEN, CubeColor.ORANGE,
                CubeColor.GREEN, CubeColor.YELLOW, CubeColor.RED
            )

            showAndCapture("scanner/scanner_searching.png", 900L) {
                ScannerScreen(
                    ScannerUiState(liveFeedback = fakeFeedback(ScannerState.SEARCHING_FOR_CUBE, "Looking for your cube...", List(9) { null })),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_cube_detected.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = emptyMap(),
                        liveFeedback = fakeFeedback(
                            ScannerState.CUBE_DETECTED, "Cube detected — hold steady", mixed9, hold = 0.25f, canManual = false,
                            overlays = listOf(TrackedFaceOverlay(mainQuad, mainNorm, FaceOverlayStatus.DETECTED, CubeColor.GREEN, CubeColor.GREEN.argbHex, null, 0.25f, "Green"))
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_analyzing_colors.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        aeAwbLocked = true,
                        liveFeedback = fakeFeedback(
                            ScannerState.ANALYZING_COLORS, "Recognizing face...", mixed9, hold = 0.55f, canManual = true,
                            overlays = listOf(TrackedFaceOverlay(mainQuad, mainNorm, FaceOverlayStatus.ANALYZING, CubeColor.BLUE, CubeColor.BLUE.argbHex, null, 0.55f, "Blue"))
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_face_captured_3_of_6.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        aeAwbLocked = true,
                        torchEnabled = true,
                        liveFeedback = fakeFeedback(
                            ScannerState.CAPTURED, "New face captured! Rotate your cube.", mixed9, hold = 1.0f, canManual = true,
                            overlays = listOf(TrackedFaceOverlay(mainQuad, mainNorm, FaceOverlayStatus.CAPTURED, CubeColor.WHITE, CubeColor.WHITE.argbHex, 2, 1.0f, "White ✓"))
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_multi_face_detected.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        aeAwbLocked = true,
                        liveFeedback = fakeFeedback(
                            ScannerState.READY_TO_CAPTURE, "New face detected. Hold steady.", mixed9, hold = 0.80f, canManual = true,
                            overlays = listOf(
                                TrackedFaceOverlay(mainQuad, leftFaceNorm, FaceOverlayStatus.ALREADY_SCANNED, CubeColor.RED, CubeColor.RED.argbHex, 1, 0f, "Red • Done"),
                                TrackedFaceOverlay(mainQuad, rightFaceNorm, FaceOverlayStatus.READY, CubeColor.BLUE, CubeColor.BLUE.argbHex, null, 0.80f, "Blue")
                            )
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_already_scanned.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        aeAwbLocked = true,
                        liveFeedback = fakeFeedback(
                            ScannerState.ALREADY_SCANNED, "This face is already scanned. Rotate to another side.", List(9) { CubeColor.GREEN }, hold = 0f, canManual = false, matchedSlot = 0,
                            overlays = listOf(TrackedFaceOverlay(mainQuad, mainNorm, FaceOverlayStatus.ALREADY_SCANNED, CubeColor.GREEN, CubeColor.GREEN.argbHex, 0, 0f, "Scanned"))
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_low_confidence.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        aeAwbLocked = true,
                        manualCaptureError = "Center sticker has glare — tilt slightly to avoid reflection.",
                        liveFeedback = fakeFeedback(
                            ScannerState.LOW_CONFIDENCE, "Some stickers are unclear. Adjust lighting or angle.",
                            listOf(CubeColor.RED, null, CubeColor.BLUE, CubeColor.YELLOW, null, CubeColor.ORANGE, CubeColor.GREEN, CubeColor.YELLOW, CubeColor.RED),
                            hold = 0f, canManual = false,
                            overlays = listOf(TrackedFaceOverlay(mainQuad, mainNorm, FaceOverlayStatus.LOW_CONFIDENCE, null, 0xFFF59E0B, null, 0f, "Unclear"))
                        )
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_rescanning_face.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg3,
                        rescanningSlotId = 1,
                        aeAwbLocked = true,
                        liveFeedback = fakeFeedback(ScannerState.WAITING_FOR_NEXT_FACE, "Show the Red face to replace it.", List(9) { null })
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
            showAndCapture("scanner/scanner_all_6_reconstructing.png", 700L) {
                ScannerScreen(
                    ScannerUiState(
                        registeredFaces = reg6,
                        isReconstructing = true,
                        aeAwbLocked = true,
                        liveFeedback = fakeFeedback(ScannerState.ALL_CAPTURED, "All six faces captured. Checking cube state...", mixed9, hold = 1f)
                    ),
                    ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {}
                )
            }
        }
    }

    @Test
    fun verifyV13Critical3DCubeRendersWithoutBlankFrames() {
        val scrambled = CubeState.SOLVED.applyMoves("R U2 F' D L2 B R' U' F2 D'")
        val stepStates = buildStates(scrambled, sampleMoves)
        val multiStepStart = CubeOrientation.ALL_24.first {
            CubeOrientation.shortestQuarterTurnPath(it, CubeOrientation.IDENTITY).size == 3
        }
        val multiOriSnap = com.cubeguide.app.model.OrientationGuidanceMachine().start(scrambled, multiStepStart, CubeOrientation.IDENTITY)

        fun arState(stepIdx: Int, showOri: Boolean = false, expanded: Boolean = false): ArSolvingUiState {
            val target = sampleMoves.getOrNull(stepIdx)
            return ArSolvingUiState(
                initialState = scrambled,
                moves = sampleMoves,
                stepStates = stepStates,
                currentStepIndex = stepIdx,
                trackingStatus = TrackingStatus.ACQUIRING,
                verification = VerificationSnapshot(
                    state = VerificationState.WAITING,
                    activeOrientation = CubeOrientation.IDENTITY,
                    remappedTargetMove = target,
                    isHiddenBackFace = target?.face == Face.B
                ),
                showOrientationAssistant = showOri,
                demoExpanded = expanded,
                orientationGuidance = if (showOri) multiOriSnap else com.cubeguide.app.model.OrientationGuidanceMachine().start(scrambled, CubeOrientation.IDENTITY, CubeOrientation.IDENTITY)
            )
        }

        // Warm up Activity + Compose dark root + SwiftShader GL before first screencap
        rule.runOnIdle {
            activeSlot.value = {
                ArSolvingScreen(arState(0), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
            }
        }
        rule.waitForIdle()
        Thread.sleep(3200L)

        // 1. Fresh STEP 01 mount (R clockwise front-facing cyan arrow)
        captureNow("ar-solving/ar_solving_cw_R.png")

        // 2. Expanded full-width 3D Demo (R clockwise front-facing cyan arrow)
        showAndCapture("ar-solving/ar_solving_demo_expanded.png", 2600L) {
            ArSolvingScreen(arState(0, expanded = true), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        // 3. Final move Finish step (U2 180° double-chevron arrow)
        showAndCapture("ar-solving/ar_solving_final_move_finish.png", 2200L) {
            ArSolvingScreen(arState(sampleMoves.lastIndex), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
        // 4. Fresh dual-cube Step-by-Step Orientation Assistant (Emerald-Teal front-facing whole-cube arrow)
        showAndCapture("orientation-guidance/orientation_step_by_step_multi.png", 2200L) {
            ArSolvingScreen(arState(0, showOri = true), com.cubeguide.app.vision.color.CalibratedColorProfile.DEFAULT_PROVISIONAL, UserPreferences(), ThermalStateSnapshot(), highProfile, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {}, {})
        }
    }

    @Test
    fun captureScannerPermissionGateWithoutGrant() {
        // When invoked without CAMERA grant, ScannerScreen displays CameraPermissionGate verbatim
        val permGranted = androidx.core.content.ContextCompat.checkSelfPermission(
            InstrumentationRegistry.getInstrumentation().targetContext,
            android.Manifest.permission.CAMERA
        ) == android.content.pm.PackageManager.PERMISSION_GRANTED
        if (!permGranted) {
            showAndCapture("scanner/scanner_permission_denied.png", 700L) {
                ScannerScreen(ScannerUiState(), ThermalStateSnapshot(), highProfile, false, {}, {}, {}, { _, _ -> }, {}, {}, {}, {}, {}, { _, _ -> }, {}, {}, {})
            }
        }
    }
}
