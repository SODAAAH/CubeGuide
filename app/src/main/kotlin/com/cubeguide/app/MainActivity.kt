package com.cubeguide.app

import android.graphics.Color
import android.os.Bundle
import androidx.activity.ComponentActivity
import androidx.activity.SystemBarStyle
import androidx.activity.compose.BackHandler
import androidx.activity.compose.setContent
import androidx.activity.enableEdgeToEdge
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.runtime.Composable
import androidx.compose.runtime.collectAsState
import androidx.compose.runtime.getValue
import androidx.compose.ui.Modifier
import androidx.lifecycle.viewmodel.compose.viewModel
import com.cubeguide.app.ui.AppScreen
import com.cubeguide.app.ui.AppViewModel
import com.cubeguide.app.ui.components.CubeGuideAdaptiveNavScaffold
import com.cubeguide.app.ui.components.PrimaryDestination
import com.cubeguide.app.ui.screens.ArSolvingScreen
import com.cubeguide.app.ui.screens.HistoryScreen
import com.cubeguide.app.ui.screens.HomeScreen
import com.cubeguide.app.ui.screens.LearnScreen
import com.cubeguide.app.ui.screens.ScannerScreen
import com.cubeguide.app.ui.screens.SettingsScreen
import com.cubeguide.app.ui.screens.SimulatorScreen
import com.cubeguide.app.ui.screens.SolveConfigScreen
import com.cubeguide.app.ui.screens.SolvedScreen
import com.cubeguide.app.ui.screens.VerificationScreen
import com.cubeguide.app.ui.theme.CubeGuideTheme

class MainActivity : ComponentActivity() {
    override fun onCreate(savedInstanceState: Bundle?) {
        super.onCreate(savedInstanceState)
        enableEdgeToEdge(
            statusBarStyle = SystemBarStyle.dark(Color.TRANSPARENT),
            navigationBarStyle = SystemBarStyle.dark(Color.TRANSPARENT)
        )
        setContent {
            CubeGuideTheme {
                Surface(
                    modifier = Modifier.fillMaxSize(),
                    color = MaterialTheme.colorScheme.background
                ) {
                    CubeGuideAppRoot()
                }
            }
        }
    }
}

@Composable
fun CubeGuideAppRoot(vm: AppViewModel = viewModel()) {
    val screen by vm.screen.collectAsState()
    val preferences by vm.preferences.collectAsState()
    val history by vm.history.collectAsState()
    val thermalState by vm.thermalState.collectAsState()
    val runtimeProfile by vm.runtimeProfile.collectAsState()
    val scannerState by vm.scanner.collectAsState()
    val verificationState by vm.verification.collectAsState()
    val solveConfigState by vm.solveConfig.collectAsState()
    val arSolvingState by vm.arSolving.collectAsState()
    val solvedSummary by vm.solvedSummary.collectAsState()
    val simulatorState by vm.simulator.collectAsState()
    val virtualCameraSource by vm.virtualCameraSource.collectAsState()

    BackHandler(enabled = screen != AppScreen.HOME) {
        when (screen) {
            AppScreen.SCANNER -> vm.navigateTo(AppScreen.HOME)
            AppScreen.VERIFICATION -> vm.navigateTo(if (verificationState.fromCameraScan) AppScreen.SCANNER else AppScreen.HOME)
            AppScreen.SOLVE_CONFIG -> vm.navigateTo(AppScreen.VERIFICATION)
            AppScreen.AR_SOLVING -> vm.navigateTo(AppScreen.SOLVE_CONFIG)
            AppScreen.SOLVED, AppScreen.HISTORY, AppScreen.SETTINGS, AppScreen.LEARN, AppScreen.SIMULATOR -> vm.navigateTo(AppScreen.HOME)
            AppScreen.HOME -> Unit
        }
    }

    val primaryDest = PrimaryDestination.fromScreen(screen)
    val contentBlock: @Composable () -> Unit = {
        when (screen) {
            AppScreen.HOME -> HomeScreen(
                preferences = preferences,
                recentSolves = history,
                activeSolve = arSolvingState.takeIf { it.hasUnfinishedSolve },
                onStartScanning = { vm.startNewScan() },
                onOpenSimulator = { vm.openSimulator() },
                onResumeSolve = vm::resumeActiveSolve,
                onDiscardActiveSolve = vm::discardActiveSolve,
                onManualInput = { vm.openManualCubeSetup(scrambled = false) },
                onOpenHistory = { vm.navigateTo(AppScreen.HISTORY) },
                onOpenSettings = { vm.navigateTo(AppScreen.SETTINGS) },
                onOpenLearn = { vm.navigateTo(AppScreen.LEARN) },
                onDismissTip = { vm.dismissLightingTip() }
            )

            AppScreen.SCANNER -> ScannerScreen(
            state = scannerState,
            thermalState = thermalState,
            runtimeProfile = runtimeProfile,
            showColorblindGlyphs = preferences.colorblindSymbols,
            virtualCameraSource = virtualCameraSource,
            onVirtualCameraFaceSelected = vm::setVirtualCameraPose,
            onSwitchToPhysicalCamera = { vm.startNewScan() },
            onCameraInspected = vm::onCameraHardwareInspected,
            onHardwareInfo = vm::onScannerHardwareInfo,
            onAeAwbLocked = vm::setScannerAeAwbLocked,
            onFrameFeedback = vm::onScanFrameFeedback,
            onToggleTorch = vm::toggleScannerTorch,
            onSelectSlotToRescan = vm::selectSlotToRescan,
            onCancelSlotRescan = vm::cancelSlotRescan,
            onUndoLastFace = vm::undoLastRegisteredFace,
            onResetAllFaces = vm::clearAllScannedFaces,
            onManualRecordCaptured = vm::onManualRecordCaptured,
            onManualCaptureRejected = vm::onManualCaptureRejected,
            onOpenManualSetup = { vm.openManualCubeSetup(scrambled = false) },
            onClose = { vm.navigateTo(AppScreen.HOME) }
        )

        AppScreen.VERIFICATION -> VerificationScreen(
            state = verificationState,
            showColorblindGlyphs = preferences.colorblindSymbols,
            onBack = { vm.navigateTo(if (verificationState.fromCameraScan) AppScreen.SCANNER else AppScreen.HOME) },
            onSelectSticker = vm::selectVerificationSticker,
            onPaintSelected = vm::paintSelectedSticker,
            onUndo = vm::undoVerificationEdit,
            onResetToOriginal = vm::resetVerificationToOriginalScan,
            onToggle2DNet = vm::toggleVerification2DView,
            onFocusSuspect = vm::focusNextSuspectSticker,
            onRescanFace = vm::startSingleFaceRescan,
            onPracticeScramble = vm::applyRandomPracticeScrambleInVerification,
            onContinue = vm::proceedToSolveConfig
        )

        AppScreen.SOLVE_CONFIG -> SolveConfigScreen(
            state = solveConfigState,
            preferences = preferences,
            thermalState = thermalState,
            runtimeProfile = runtimeProfile,
            onBack = { vm.navigateTo(AppScreen.VERIFICATION) },
            onSelectMode = vm::selectSolveMode,
            onToggleAutoAdvance = vm::setAutoAdvance,
            onToggleVoice = vm::setVoiceCoaching,
            onSolveCube = vm::startSolving,
            onCancelSolve = vm::cancelSolve
        )

        AppScreen.AR_SOLVING -> ArSolvingScreen(
            state = arSolvingState,
            colorProfile = verificationState.calibratedProfile,
            preferences = preferences,
            thermalState = thermalState,
            runtimeProfile = runtimeProfile,
            onCameraInspected = vm::onCameraHardwareInspected,
            onTrackedPose = vm::onArTrackedPose,
            onPrevious = vm::previousStep,
            onTogglePause = vm::toggleArPause,
            onNext = { vm.nextStep(fromAutoVerify = false) },
            onRestartSolve = vm::restartArSolve,
            onShowUndoArrow = vm::showUndoCorrectionArrow,
            onToggleObservedWrongCube = vm::toggleObservedWrongCube,
            onReplanWrongMove = vm::replanFromObservedWrongMove,
            onOpenOrientationAssistant = vm::openOrientationAssistant,
            onConfirmOrientationHeld = vm::confirmOrientationHeld,
            onOrientationDemoComplete = vm::onOrientationDemoAnimationCompleted,
            onCycleAnimationSpeed = vm::cycleAnimationSpeed,
            onToggleDemoPaused = vm::toggleDemoPaused,
            onToggleDemoExpanded = vm::toggleDemoExpanded,
            onDismissOrientationAssistant = vm::dismissOrientationAssistant,
            onRecalibrate = vm::recalibrateTracking,
            onRescan = { vm.startNewScan() },
            onExit = { vm.discardActiveSolve() },
            onSaveAndExit = { vm.saveAndExitArSolve() }
        )

        AppScreen.SOLVED -> SolvedScreen(
            summary = solvedSummary,
            showColorblindGlyphs = preferences.colorblindSymbols,
            onScanAnother = { vm.startNewScan() },
            onDoneHome = { vm.navigateTo(AppScreen.HOME) }
        )

        AppScreen.HISTORY -> HistoryScreen(
            records = history,
            onBack = { vm.navigateTo(AppScreen.HOME) },
            onStartScanning = { vm.startNewScan() },
            onDeleteRecord = vm::deleteHistoryRecord,
            onRestoreRecord = vm::restoreDeletedHistoryRecord,
            onClearAll = vm::clearHistory
        )

        AppScreen.SETTINGS -> SettingsScreen(
            preferences = preferences,
            thermalState = thermalState,
            runtimeProfile = runtimeProfile,
            onBack = { vm.navigateTo(AppScreen.HOME) },
            onSelectMode = vm::selectSolveMode,
            onSetHaptics = vm::setHaptics,
            onSetAutoAdvance = vm::setAutoAdvance,
            onSetColorblind = vm::setColorblindSymbols,
            onSetVoice = vm::setVoiceCoaching,
            onSetDirectCamera = vm::setDirectCameraLaunch
        )

        AppScreen.LEARN -> LearnScreen(
            onBack = { vm.navigateTo(AppScreen.HOME) }
        )

        AppScreen.SIMULATOR -> SimulatorScreen(
            state = simulatorState,
            showColorblindGlyphs = preferences.colorblindSymbols,
            onBack = { vm.navigateTo(AppScreen.HOME) },
            onApplyMove = vm::simulatorApplyMove,
            onScramble = vm::simulatorScramble,
            onUndo = vm::simulatorUndo,
            onRedo = vm::simulatorRedo,
            onResetSolved = vm::simulatorResetSolved,
            onReplayFromStart = vm::simulatorReplayFromStart,
            onSolve = vm::simulatorSolve,
            onGuidedNext = vm::simulatorGuidedNext,
            onGuidedPrev = vm::simulatorGuidedPrev,
            onToggleAutoPlay = vm::simulatorToggleAutoPlay,
            onCycleSpeed = vm::simulatorCycleSpeed,
            onToggleQaDiagnostics = vm::simulatorToggleQaDiagnostics,
            onRunVirtualQa = vm::simulatorRunVirtualQa,
            onOpenVirtualCameraScanner = vm::openVirtualCameraScannerFromSimulator,
            onTestInvalidState = vm::simulatorTestInvalidState
        )
    }
    }

    if (primaryDest != null) {
        CubeGuideAdaptiveNavScaffold(
            currentDestination = primaryDest,
            onSelectDestination = { dest ->
                when (dest) {
                    PrimaryDestination.HOME -> vm.navigateTo(AppScreen.HOME)
                    PrimaryDestination.PRACTICE -> vm.openSimulator()
                    PrimaryDestination.HISTORY -> vm.navigateTo(AppScreen.HISTORY)
                    PrimaryDestination.SETTINGS -> vm.navigateTo(AppScreen.SETTINGS)
                }
            },
            content = contentBlock
        )
    } else {
        contentBlock()
    }
}
