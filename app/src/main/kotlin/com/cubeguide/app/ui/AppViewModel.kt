package com.cubeguide.app.ui

import android.app.Application
import androidx.lifecycle.AndroidViewModel
import androidx.lifecycle.viewModelScope
import com.cubeguide.app.CubeGuideApplication
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeOrientation
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.CubeValidator
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.OrientationGuidanceMachine
import com.cubeguide.app.model.OrientationGuidanceSnapshot
import com.cubeguide.app.model.OrientationGuidanceState
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.solver.SolveOutcome
import com.cubeguide.app.solver.SolveProgress
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.simulator.AndroidArMoveFrameObserver
import com.cubeguide.app.simulator.AndroidScanPipelineDriver
import com.cubeguide.app.simulator.CubeSimulatorEngine
import com.cubeguide.app.simulator.SimulatorApplicationQaHarness
import com.cubeguide.app.simulator.VirtualCameraPose
import com.cubeguide.app.simulator.VirtualCubeCameraFrameSource
import com.cubeguide.app.simulator.VirtualCubeCameraRenderer
import com.cubeguide.app.simulator.VirtualSceneConfig
import com.cubeguide.app.ui.screens.SimulatorUiState
import com.cubeguide.app.vision.camera.CameraHardwareProfile
import com.cubeguide.app.vision.camera.NormPoint
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.color.GlobalColorResolver
import com.cubeguide.app.vision.tracking.CubeStateReconstructor
import com.cubeguide.app.vision.tracking.MoveVerificationMachine
import com.cubeguide.app.vision.tracking.ObservedFaceAdjacency
import com.cubeguide.app.vision.tracking.ProgressionDirective
import com.cubeguide.app.vision.tracking.RegisteredFaceRecord
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.SolveProgressionController
import com.cubeguide.app.vision.tracking.TrackedCubePose
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationPhase
import com.cubeguide.app.vision.tracking.VerificationSnapshot
import com.cubeguide.app.vision.tracking.VerificationState
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.Job
import kotlinx.coroutines.delay
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.SharingStarted
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlinx.coroutines.flow.stateIn
import kotlinx.coroutines.flow.update
import kotlinx.coroutines.isActive
import kotlinx.coroutines.launch
import kotlinx.coroutines.withContext

enum class AppScreen {
    HOME,
    SCANNER,
    VERIFICATION,
    SOLVE_CONFIG,
    AR_SOLVING,
    SOLVED,
    HISTORY,
    SETTINGS,
    LEARN,
    SIMULATOR
}

data class ScannerUiState(
    val registeredFaces: Map<Int, RegisteredFaceRecord> = emptyMap(),
    val observedAdjacencies: List<ObservedFaceAdjacency> = emptyMap<Face, Int>().let { emptyList() },
    val rescanningSlotId: Int? = null,
    val lastReconstructionSlotMap: Map<Face, Int> = emptyMap(),
    val isReconstructing: Boolean = false,
    val liveFeedback: ScanFrameFeedback? = null,
    val manualCaptureError: String? = null,
    val torchEnabled: Boolean = false,
    val aeAwbLocked: Boolean = false,
    val cameraHardwareLevel: String = "CHECKING",
    val isVirtualCameraMode: Boolean = false
) {
    val capturedCount: Int get() = registeredFaces.size
}

data class VerificationUiState(
    val originalScannedState: CubeState = CubeState.SOLVED,
    val editedState: CubeState = CubeState.SOLVED,
    val undoStack: List<CubeState> = emptyList(),
    val confidenceMargins: FloatArray = FloatArray(54) { 100f },
    val lowConfidenceIndices: Set<Int> = emptySet(),
    val selectedStickerIndex: Int? = null,
    val selectedBrushColor: CubeColor = CubeColor.RED,
    val validationResult: ValidationResult = CubeValidator.validate(CubeState.SOLVED),
    val calibratedProfile: CalibratedColorProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
    val focusStickerTrigger: Pair<Int, Int>? = null,
    val show2DNet: Boolean = false,
    val fromCameraScan: Boolean = false
)

data class SolveConfigUiState(
    val selectedMode: SolveMode = SolveMode.FAST_PRACTICAL,
    val isSolving: Boolean = false,
    val liveProgress: SolveProgress? = null,
    val errorMessage: String? = null
)

data class ArSolvingUiState(
    val initialState: CubeState = CubeState.SOLVED,
    val canonicalFacelet: String = "",
    val moves: List<CubeMove> = emptyList(),
    val stepStates: List<CubeState> = listOf(CubeState.SOLVED),
    val currentStepIndex: Int = 0,
    val stepGeneration: Long = 0L,
    val isAdvancingStep: Boolean = false,
    val isPaused: Boolean = false,
    val isReplanning: Boolean = false,
    val trackingStatus: TrackingStatus = TrackingStatus.ACQUIRING,
    val verification: VerificationSnapshot = VerificationSnapshot(
        state = VerificationState.WAITING,
        activeOrientation = CubeOrientation.IDENTITY,
        remappedTargetMove = null,
        isHiddenBackFace = false
    ),
    val optimality: OptimalityStatus = OptimalityStatus.FAST_PRACTICAL,
    val solveMode: SolveMode = SolveMode.FAST_PRACTICAL,
    val solveComputeMs: Long = 0L,
    val elapsedMs: Long = 0L,
    val showWrongMoveCorrectionArrow: Boolean = false,
    val miniCubeExpanded: Boolean = false,
    val trackedQuadPreviewNorm: List<NormPoint>? = null,
    val lastOrientationMatchScore: Int = 0,
    val lastObservedOrientation: CubeOrientation? = null,
    val showOrientationAssistant: Boolean = false,
    val orientationAssistantDismissedManually: Boolean = false,
    val showObservedWrongCube: Boolean = false,
    val animationSpeed: AnimationSpeed = AnimationSpeed.NORMAL,
    val demoPaused: Boolean = false,
    val demoExpanded: Boolean = false,
    val lastVerifiedNotice: String? = null,
    val orientationGuidance: OrientationGuidanceSnapshot = OrientationGuidanceMachine().start(
        canonicalState = initialState,
        current = verification.activeOrientation,
        target = verification.activeOrientation
    )
) {
    val currentCanonicalState: CubeState
        get() = stepStates.getOrElse(currentStepIndex) { initialState }

    val currentCanonicalMove: CubeMove?
        get() = moves.getOrNull(currentStepIndex)

    val displayedViewMove: CubeMove?
        get() = when {
            showWrongMoveCorrectionArrow && verification.undoCorrectionMove != null ->
                verification.undoCorrectionMove
            verification.halfTurnRemainingMove != null ->
                verification.halfTurnRemainingMove
            else ->
                verification.remappedTargetMove ?: currentCanonicalMove?.let {
                    verification.activeOrientation.remapCanonicalMoveToView(it)
                }
        }

    val activeInstruction: UnifiedMoveInstruction
        get() = UnifiedMoveInstruction.buildForMove(
            canonicalState = currentCanonicalState,
            canonicalMove = currentCanonicalMove,
            activeOrientation = verification.activeOrientation,
            stepIndex = currentStepIndex,
            totalSteps = totalSteps,
            overrideViewMove = displayedViewMove,
            isCorrection = showWrongMoveCorrectionArrow && verification.undoCorrectionMove != null
        )

    val orientationCorrectionInstruction: UnifiedMoveInstruction
        get() = UnifiedMoveInstruction.buildOrientationCorrection(
            canonicalState = currentCanonicalState,
            currentOrientation = orientationGuidance.currentOrientation,
            targetOrientation = orientationGuidance.targetOrientation,
            stepIndex = currentStepIndex,
            totalSteps = totalSteps
        )

    val totalSteps: Int get() = moves.size
    val completedSteps: Int get() = currentStepIndex.coerceIn(0, moves.size)
    val remainingSteps: Int get() = (moves.size - currentStepIndex).coerceAtLeast(0)
    val hasUnfinishedSolve: Boolean get() = moves.isNotEmpty() && currentStepIndex < moves.size
}

data class SolvedSummaryUiState(
    val finalMoves: List<CubeMove> = emptyList(),
    val solveComputeMs: Long = 0L,
    val userElapsedMs: Long = 0L,
    val optimality: OptimalityStatus = OptimalityStatus.FAST_PRACTICAL,
    val mode: SolveMode = SolveMode.FAST_PRACTICAL
)

class AppViewModel(application: Application) : AndroidViewModel(application) {
    private val app = application as CubeGuideApplication
    private val solver = app.solverRepository
    private val historyDb = app.historyDb
    private val prefsRepo = app.preferencesRepository
    private val thermalGov = app.thermalGovernor
    private val deviceCaps = app.deviceCapabilities
    private val feedback = app.feedbackController

    private val _screen = MutableStateFlow(AppScreen.HOME)
    val screen: StateFlow<AppScreen> = _screen.asStateFlow()

    val preferences: StateFlow<UserPreferences> = prefsRepo.preferencesFlow.stateIn(
        scope = viewModelScope,
        started = SharingStarted.Eagerly,
        initialValue = UserPreferences()
    )

    val history: StateFlow<List<SolveHistoryRecord>> = historyDb.records
    val thermalState: StateFlow<ThermalStateSnapshot> = thermalGov.thermalState
    val runtimeProfile: StateFlow<AdaptiveRuntimeProfile> = deviceCaps.profile

    private val _scanner = MutableStateFlow(ScannerUiState())
    val scanner: StateFlow<ScannerUiState> = _scanner.asStateFlow()

    private val _verification = MutableStateFlow(VerificationUiState())
    val verification: StateFlow<VerificationUiState> = _verification.asStateFlow()

    private val _solveConfig = MutableStateFlow(SolveConfigUiState())
    val solveConfig: StateFlow<SolveConfigUiState> = _solveConfig.asStateFlow()

    private val _arSolving = MutableStateFlow(ArSolvingUiState())
    val arSolving: StateFlow<ArSolvingUiState> = _arSolving.asStateFlow()

    private val _solvedSummary = MutableStateFlow(SolvedSummaryUiState())
    val solvedSummary: StateFlow<SolvedSummaryUiState> = _solvedSummary.asStateFlow()

    // Strictly isolated 3D Simulator state — NEVER contaminates real camera scan or user solve history
    private val simulatorEngine = CubeSimulatorEngine()
    private val _simulator = MutableStateFlow(SimulatorUiState(engineSnapshot = simulatorEngine.snapshot))
    val simulator: StateFlow<SimulatorUiState> = _simulator.asStateFlow()
    private var simulatorSeedCounter: Long = 202601L
    private var simulatorJob: Job? = null

    // Hysteresis-protected 24-orientation reacquisition + expected-state move verification.
    // orientationSettleWindowMs prevents mid-rotation flicker while restoring AR guidance
    // cleanly when the user turns the cube around to expose the back face.
    private val moveVerifier = MoveVerificationMachine(
        settleWindowMs = 300L,
        orientationSettleWindowMs = 220L,
        autoRemapOrientation = true
    )
    private val progressionController = SolveProgressionController()
    private val orientationMachine = OrientationGuidanceMachine(settleWindowMs = 260L)
    private var solveJob: Job? = null
    private var arTimerJob: Job? = null
    private var verifiedAdvanceJob: Job? = null
    private var manualVerifiedNotifiedGen: Long = -1L
    private var focusNonce = 0
    private var didCheckDirectCamera = false

    private fun cancelPendingAdvance() {
        verifiedAdvanceJob?.cancel()
        verifiedAdvanceJob = null
    }

    init {
        // Periodic thermal & memory pressure polling (strictly >= 11s interval inside ThermalGovernor)
        viewModelScope.launch {
            while (isActive) {
                val snap = thermalGov.refreshIfDue()
                deviceCaps.updateThermalTier(snap.tier)
                deviceCaps.refreshMemoryPressure()
                delay(12_000L)
            }
        }
        viewModelScope.launch {
            preferences.collect { prefs ->
                if (!didCheckDirectCamera) {
                    didCheckDirectCamera = true
                    _solveConfig.update { it.copy(selectedMode = prefs.preferredMode) }
                    if (prefs.directToCameraLaunch && _screen.value == AppScreen.HOME) {
                        startNewScan()
                    }
                }
            }
        }
    }

    // ---- Navigation ----

    private val _virtualCameraSource = MutableStateFlow<VirtualCubeCameraFrameSource?>(null)
    val virtualCameraSource: StateFlow<VirtualCubeCameraFrameSource?> = _virtualCameraSource.asStateFlow()

    @Volatile
    private var virtualTargetPose: VirtualCameraPose = VirtualCubeCameraRenderer.poseFacingFace(Face.F)
    @Volatile
    private var virtualSceneSeed: Long = 9100L

    fun navigateTo(target: AppScreen) {
        if (_screen.value == AppScreen.AR_SOLVING && target != AppScreen.AR_SOLVING) {
            cancelPendingAdvance()
            stopArTimer()
            feedback.stopSpeaking()
        }
        if (_screen.value == AppScreen.SOLVE_CONFIG && target != AppScreen.SOLVE_CONFIG) {
            cancelSolve()
        }
        // Always isolate virtual-camera sessions from physical scanning when leaving scan/verify flow
        if (target == AppScreen.HOME || target == AppScreen.SIMULATOR) {
            _virtualCameraSource.value = null
            _scanner.update { if (it.isVirtualCameraMode) it.copy(isVirtualCameraMode = false) else it }
        }
        _screen.value = target
    }

    fun startNewScan() {
        // Strictly force physical camera mode — zero virtual-camera contamination
        _virtualCameraSource.value = null
        _scanner.value = ScannerUiState(isVirtualCameraMode = false)
        _screen.value = AppScreen.SCANNER
    }

    /**
     * Opens the real [ScannerScreen] backed ONLY by raw rendered RGB frames from the
     * simulator's current cube snapshot (hidden ground truth is NEVER injected into recognition,
     * reconstruction, validation, or solving).
     */
    fun openVirtualCameraScannerFromSimulator() {
        val snap = simulatorEngine.snapshot
        if (!snap.isValid) {
            _simulator.update {
                it.copy(engineSnapshot = snap.copy(lastError = "Cannot scan an invalid cube state in virtual camera mode."))
            }
            return
        }
        val isolatedCubeCopy = CubeState(snap.currentState.stickers.toList())
        virtualTargetPose = VirtualCubeCameraRenderer.poseFacingFace(Face.F)
        virtualSceneSeed = snap.scrambleSeed
        _virtualCameraSource.value = VirtualCubeCameraFrameSource(
            cubeStateProvider = { isolatedCubeCopy },
            poseProvider = { virtualTargetPose },
            sceneConfigProvider = { VirtualSceneConfig(seed = virtualSceneSeed) }
        )
        _scanner.value = ScannerUiState(
            isVirtualCameraMode = true,
            cameraHardwareLevel = "VIRTUAL_CAM"
        )
        _screen.value = AppScreen.SCANNER
    }

    fun setVirtualCameraPose(face: Face, tiltOblique: Boolean) {
        virtualTargetPose = if (tiltOblique) {
            VirtualCubeCameraRenderer.poseFacingFace(face, extraYawDeg = 20.0, extraPitchDeg = 14.0)
        } else {
            VirtualCubeCameraRenderer.poseFacingFace(face, rollDeg = 0.0)
        }
    }

    fun openManualCubeSetup(scrambled: Boolean = false) {
        val state = if (scrambled) CubeState.randomScramble(18).first else CubeState.SOLVED
        _verification.value = VerificationUiState(
            originalScannedState = state,
            editedState = state,
            undoStack = emptyList(),
            confidenceMargins = FloatArray(54) { 100f },
            lowConfidenceIndices = emptySet(),
            selectedStickerIndex = null,
            validationResult = CubeValidator.validate(state),
            calibratedProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
            fromCameraScan = false
        )
        _screen.value = AppScreen.VERIFICATION
    }

    // ---- Interactive 3D Simulator & Isolated Virtual QA ----

    fun openSimulator() {
        _simulator.update {
            it.copy(
                engineSnapshot = simulatorEngine.snapshot,
                aiStatusSummary = buildAiDetectorSummary()
            )
        }
        _screen.value = AppScreen.SIMULATOR
    }

    fun simulatorApplyMove(move: CubeMove) {
        val snap = simulatorEngine.applyMove(move)
        _simulator.update {
            it.copy(engineSnapshot = snap, isAutoPlaying = false, solveLatencyMs = null)
        }
    }

    fun simulatorScramble() {
        val seed = simulatorSeedCounter++
        val snap = simulatorEngine.scramble(seed = seed, moveCount = 18)
        _simulator.update {
            it.copy(engineSnapshot = snap, isAutoPlaying = false, solveLatencyMs = null)
        }
    }

    fun simulatorUndo() {
        if (simulatorEngine.undo()) {
            _simulator.update { it.copy(engineSnapshot = simulatorEngine.snapshot, isAutoPlaying = false) }
        }
    }

    fun simulatorRedo() {
        if (simulatorEngine.redo()) {
            _simulator.update { it.copy(engineSnapshot = simulatorEngine.snapshot, isAutoPlaying = false) }
        }
    }

    fun simulatorResetSolved() {
        val snap = simulatorEngine.resetToSolved()
        _simulator.update {
            it.copy(engineSnapshot = snap, isAutoPlaying = false, solveLatencyMs = null)
        }
    }

    fun simulatorReplayFromStart() {
        val snap = simulatorEngine.resetToScrambleStart()
        _simulator.update { it.copy(engineSnapshot = snap, isAutoPlaying = false) }
    }

    fun simulatorSolve() {
        val cur = simulatorEngine.snapshot
        if (cur.isSolved || !cur.isValid) return
        simulatorJob?.cancel()
        _simulator.update { it.copy(isSolving = true, isAutoPlaying = false) }
        simulatorJob = viewModelScope.launch {
            val outcome = solver.solve(
                state = cur.currentState,
                mode = SolveMode.FAST_PRACTICAL,
                budgetMs = 300L,
                maxThreads = deviceCaps.currentProfile.fastSolverThreads
            )
            when (outcome) {
                is SolveOutcome.Success -> {
                    simulatorEngine.loadGuidedSolution(outcome.moves)
                    _simulator.update {
                        it.copy(
                            engineSnapshot = simulatorEngine.snapshot,
                            isSolving = false,
                            solveLatencyMs = outcome.elapsedMs
                        )
                    }
                }
                is SolveOutcome.Failure -> {
                    _simulator.update {
                        it.copy(
                            engineSnapshot = simulatorEngine.snapshot.copy(lastError = outcome.message),
                            isSolving = false
                        )
                    }
                }
                is SolveOutcome.Cancelled -> {
                    _simulator.update { it.copy(isSolving = false) }
                }
            }
        }
    }

    fun simulatorGuidedNext() {
        val res = simulatorEngine.stepGuidedForwardVerified()
        val snap = simulatorEngine.snapshot
        _simulator.update {
            it.copy(
                engineSnapshot = snap,
                isAutoPlaying = if (!res.succeeded || snap.guidedComplete) false else it.isAutoPlaying
            )
        }
    }

    fun simulatorGuidedPrev() {
        if (simulatorEngine.stepGuidedBackward()) {
            _simulator.update { it.copy(engineSnapshot = simulatorEngine.snapshot, isAutoPlaying = false) }
        }
    }

    fun simulatorToggleAutoPlay() {
        _simulator.update { it.copy(isAutoPlaying = !it.isAutoPlaying) }
    }

    fun simulatorCycleSpeed() {
        _simulator.update { it.copy(animationSpeed = it.animationSpeed.next()) }
    }

    fun simulatorToggleQaDiagnostics() {
        _simulator.update {
            it.copy(
                showQaDiagnostics = !it.showQaDiagnostics,
                aiStatusSummary = buildAiDetectorSummary()
            )
        }
    }

    fun simulatorTestInvalidState() {
        val base = CubeState.SOLVED
        val flippedEdge = base.withSticker(7, base[19]).withSticker(19, base[7])
        val snap = simulatorEngine.setCustomState(flippedEdge)
        _simulator.update { it.copy(engineSnapshot = snap, isAutoPlaying = false) }
    }

    fun simulatorRunVirtualQa() {
        if (_simulator.value.isRunningQa) return
        _simulator.update { it.copy(isRunningQa = true, aiStatusSummary = buildAiDetectorSummary()) }
        viewModelScope.launch(Dispatchers.Default) {
            app.sharedCubeBboxDetector.ensureLoaded()
            app.sharedNeuralDetector.ensureLoaded()
            val driver = AndroidScanPipelineDriver(
                neuralDetector = app.sharedNeuralDetector,
                cubeBboxDetector = app.sharedCubeBboxDetector,
                runtimeProfile = deviceCaps.currentProfile
            )
            val observer = AndroidArMoveFrameObserver(
                neuralDetector = app.sharedNeuralDetector,
                cubeBboxDetector = app.sharedCubeBboxDetector,
                runtimeProfile = deviceCaps.currentProfile
            )
            try {
                val summary = SimulatorApplicationQaHarness.runQaCampaign(
                    seeds = listOf(8801L, 8802L, 8803L),
                    driver = driver,
                    moveObserver = observer,
                    solveFunc = { cubeState ->
                        kotlinx.coroutines.runBlocking {
                            when (val out = solver.solve(cubeState, SolveMode.FAST_PRACTICAL, 300L, 2)) {
                                is SolveOutcome.Success -> out.moves
                                else -> null
                            }
                        }
                    }
                )
                _simulator.update {
                    it.copy(
                        isRunningQa = false,
                        qaSummary = summary,
                        aiStatusSummary = buildAiDetectorSummary()
                    )
                }
            } finally {
                driver.release()
                observer.release()
            }
        }
    }

    private fun buildAiDetectorSummary(): String {
        val stage0 = app.sharedCubeBboxDetector.status
        val stageA = app.sharedNeuralDetector.telemetry()
        val s0 = if (stage0.isModelLoaded) "Stage-0 BBox: ${stage0.backendLabel}" else "Stage-0 BBox: OpenCV fallback (${stage0.unavailableReason})"
        val sA = if (stageA.isLoaded) "Stage-A 4-Corner: ${stageA.backendLabel} (${stageA.inputSize}px, ${stageA.totalInferences} runs)" else "Stage-A 4-Corner: OpenCV fallback (${stageA.unavailableReason})"
        return "$s0\n$sA"
    }

    // ---- Scanner Actions ----

    fun onScannerHardwareInfo(levelName: String) {
        _scanner.update { it.copy(cameraHardwareLevel = levelName) }
    }

    fun onCameraHardwareInspected(profile: CameraHardwareProfile) {
        deviceCaps.updateCameraProfile(profile)
        _scanner.update { it.copy(cameraHardwareLevel = profile.hardwareLevelName) }
    }

    fun setScannerAeAwbLocked(locked: Boolean) {
        _scanner.update { it.copy(aeAwbLocked = locked) }
    }

    fun toggleScannerTorch() {
        _scanner.update { it.copy(torchEnabled = !it.torchEnabled) }
    }

    fun onScanFrameFeedback(fb: ScanFrameFeedback, adjacencies: List<ObservedFaceAdjacency> = emptyList()) {
        val cur = _scanner.value
        if (cur.isReconstructing) return

        val updatedMap = cur.registeredFaces.toMutableMap()
        if (fb.newlyCapturedFaces.isNotEmpty()) {
            feedback.tickHaptic(preferences.value.hapticsEnabled)
            for (rec in fb.newlyCapturedFaces) {
                updatedMap[rec.id] = rec
            }
        }
        val nextRescan = if (cur.rescanningSlotId != null && fb.newlyCapturedFaces.any { it.id == cur.rescanningSlotId }) {
            null
        } else {
            cur.rescanningSlotId
        }

        val mergedAdj = if (adjacencies.isNotEmpty()) adjacencies else cur.observedAdjacencies

        _scanner.value = cur.copy(
            registeredFaces = updatedMap,
            observedAdjacencies = mergedAdj,
            rescanningSlotId = nextRescan,
            liveFeedback = fb,
            manualCaptureError = if (fb.canManualCapture || fb.newlyCapturedFaces.isNotEmpty()) null else cur.manualCaptureError
        )

        if (updatedMap.size >= 6 && nextRescan == null) {
            finalizeOrderIndependentSixFaces(updatedMap, mergedAdj)
        }
    }

    fun onManualRecordCaptured(rec: RegisteredFaceRecord, adjacencies: List<ObservedFaceAdjacency> = emptyList()) {
        feedback.tickHaptic(preferences.value.hapticsEnabled)
        val cur = _scanner.value
        val updatedMap = cur.registeredFaces.toMutableMap().apply { put(rec.id, rec) }
        val nextRescan = if (cur.rescanningSlotId == rec.id) null else cur.rescanningSlotId
        val mergedAdj = if (adjacencies.isNotEmpty()) adjacencies else cur.observedAdjacencies

        _scanner.value = cur.copy(
            registeredFaces = updatedMap,
            observedAdjacencies = mergedAdj,
            rescanningSlotId = nextRescan,
            manualCaptureError = null
        )

        if (updatedMap.size >= 6 && nextRescan == null) {
            finalizeOrderIndependentSixFaces(updatedMap, mergedAdj)
        }
    }

    fun onManualCaptureRejected(reason: String) {
        feedback.warningDoubleHaptic(preferences.value.hapticsEnabled)
        _scanner.update { it.copy(manualCaptureError = reason) }
    }

    fun selectSlotToRescan(slotId: Int) {
        _scanner.update { cur ->
            val nextRescan = if (cur.rescanningSlotId == slotId) null else slotId
            cur.copy(rescanningSlotId = nextRescan, manualCaptureError = null)
        }
    }

    fun cancelSlotRescan() {
        _scanner.update { it.copy(rescanningSlotId = null, manualCaptureError = null) }
    }

    fun undoLastRegisteredFace() {
        val cur = _scanner.value
        if (cur.rescanningSlotId != null) {
            _scanner.update { it.copy(rescanningSlotId = null, manualCaptureError = null) }
            return
        }
        val last = cur.registeredFaces.values.maxByOrNull { it.capturedAtMs } ?: return
        val nextMap = cur.registeredFaces.toMutableMap().apply { remove(last.id) }
        _scanner.value = cur.copy(
            registeredFaces = nextMap,
            liveFeedback = null,
            manualCaptureError = null
        )
    }

    fun clearAllScannedFaces() {
        _scanner.value = ScannerUiState(
            torchEnabled = _scanner.value.torchEnabled,
            cameraHardwareLevel = _scanner.value.cameraHardwareLevel
        )
    }

    fun startSingleFaceRescan(face: Face) {
        val cur = _scanner.value
        val slotId = cur.lastReconstructionSlotMap[face]
            ?: cur.registeredFaces.values.firstOrNull { it.displayColor == _verification.value.editedState.centerColor(face) }?.id
            ?: 0
        _scanner.value = cur.copy(
            rescanningSlotId = slotId,
            isReconstructing = false,
            liveFeedback = null,
            manualCaptureError = null
        )
        _screen.value = AppScreen.SCANNER
    }

    private fun finalizeOrderIndependentSixFaces(
        recordsMap: Map<Int, RegisteredFaceRecord>,
        adjacencies: List<ObservedFaceAdjacency>
    ) {
        if (_scanner.value.isReconstructing) return
        feedback.successHaptic(preferences.value.hapticsEnabled)
        _scanner.update { it.copy(isReconstructing = true, manualCaptureError = null) }

        val snapshotList = recordsMap.values.sortedBy { it.id }
        viewModelScope.launch {
            val result = withContext(Dispatchers.Default) {
                CubeStateReconstructor.reconstructFromRecords(snapshotList, adjacencies)
            }
            val firstSuspect = when (val v = result.validationResult) {
                is ValidationResult.Invalid -> v.suspectIndices.firstOrNull()
                is ValidationResult.Valid -> result.lowConfidenceIndices.firstOrNull()
            }
            _scanner.update {
                it.copy(
                    isReconstructing = false,
                    lastReconstructionSlotMap = result.faceSlotAssignment,
                    liveFeedback = null
                )
            }
            _verification.value = VerificationUiState(
                originalScannedState = result.cubeState,
                editedState = result.cubeState,
                undoStack = emptyList(),
                confidenceMargins = result.confidenceMargins,
                lowConfidenceIndices = result.lowConfidenceIndices.toSet(),
                selectedStickerIndex = firstSuspect,
                validationResult = result.validationResult,
                calibratedProfile = result.calibratedProfile,
                focusStickerTrigger = firstSuspect?.let { (++focusNonce) to it },
                fromCameraScan = true
            )
            _screen.value = AppScreen.VERIFICATION
        }
    }

    // ---- Verification Actions ----

    fun selectVerificationSticker(index: Int) {
        val cur = _verification.value
        _verification.value = cur.copy(
            selectedStickerIndex = index,
            selectedBrushColor = cur.editedState[index]
        )
        feedback.tickHaptic(preferences.value.hapticsEnabled)
    }

    fun paintSelectedSticker(color: CubeColor) {
        val cur = _verification.value
        val idx = cur.selectedStickerIndex ?: return
        if (cur.editedState[idx] == color) {
            _verification.value = cur.copy(selectedBrushColor = color)
            return
        }
        val nextState = cur.editedState.withSticker(idx, color)
        val nextLowConf = cur.lowConfidenceIndices - idx
        val nextValidation = CubeValidator.validate(nextState, cur.confidenceMargins)
        _verification.value = cur.copy(
            editedState = nextState,
            undoStack = (cur.undoStack + cur.editedState).takeLast(30),
            lowConfidenceIndices = nextLowConf,
            selectedBrushColor = color,
            validationResult = nextValidation
        )
        feedback.tickHaptic(preferences.value.hapticsEnabled)
    }

    fun undoVerificationEdit() {
        val cur = _verification.value
        val previous = cur.undoStack.lastOrNull() ?: return
        _verification.value = cur.copy(
            editedState = previous,
            undoStack = cur.undoStack.dropLast(1),
            validationResult = CubeValidator.validate(previous, cur.confidenceMargins)
        )
    }

    fun resetVerificationToOriginalScan() {
        val cur = _verification.value
        _verification.value = cur.copy(
            editedState = cur.originalScannedState,
            undoStack = emptyList(),
            validationResult = CubeValidator.validate(cur.originalScannedState, cur.confidenceMargins)
        )
    }

    fun toggleVerification2DView() {
        _verification.update { it.copy(show2DNet = !it.show2DNet) }
    }

    fun applyRandomPracticeScrambleInVerification() {
        val (scrambled, _) = CubeState.randomScramble(18)
        _verification.value = VerificationUiState(
            originalScannedState = scrambled,
            editedState = scrambled,
            undoStack = emptyList(),
            confidenceMargins = FloatArray(54) { 100f },
            lowConfidenceIndices = emptySet(),
            selectedStickerIndex = null,
            validationResult = CubeValidator.validate(scrambled),
            calibratedProfile = CalibratedColorProfile.DEFAULT_PROVISIONAL,
            fromCameraScan = false
        )
    }

    fun focusNextSuspectSticker() {
        val cur = _verification.value
        val target = when (val v = cur.validationResult) {
            is ValidationResult.Invalid -> v.suspectIndices.firstOrNull()
            is ValidationResult.Valid -> cur.lowConfidenceIndices.firstOrNull()
        } ?: return
        _verification.value = cur.copy(
            selectedStickerIndex = target,
            focusStickerTrigger = (++focusNonce) to target
        )
    }

    fun proceedToSolveConfig() {
        val cur = _verification.value
        if (cur.validationResult !is ValidationResult.Valid) return
        _solveConfig.value = SolveConfigUiState(
            selectedMode = preferences.value.preferredMode,
            isSolving = false,
            liveProgress = null,
            errorMessage = null
        )
        _screen.value = AppScreen.SOLVE_CONFIG
    }

    // ---- Solve Configuration Actions ----

    fun selectSolveMode(mode: SolveMode) {
        _solveConfig.update { it.copy(selectedMode = mode, errorMessage = null) }
        viewModelScope.launch { prefsRepo.setPreferredMode(mode) }
    }

    fun startSolving() {
        val ver = _verification.value
        if (ver.validationResult !is ValidationResult.Valid) return
        if (_solveConfig.value.isSolving) return

        val mode = _solveConfig.value.selectedMode
        val thermal = thermalGov.refreshIfDue()
        deviceCaps.updateThermalTier(thermal.tier)
        deviceCaps.refreshMemoryPressure()
        val activeProfile = deviceCaps.currentProfile
        val budgetMs = if (mode == SolveMode.FEWEST_MOVES) activeProfile.fewestMovesBudgetMs else 250L
        val maxThreads = if (mode == SolveMode.FEWEST_MOVES) activeProfile.fewestMovesThreads else activeProfile.fastSolverThreads

        _solveConfig.update { it.copy(isSolving = true, liveProgress = null, errorMessage = null) }

        solveJob?.cancel()
        solveJob = viewModelScope.launch {
            val outcome = solver.solve(
                state = ver.editedState,
                mode = mode,
                budgetMs = budgetMs,
                maxThreads = maxThreads,
                onProgress = { progress ->
                    _solveConfig.update { it.copy(liveProgress = progress) }
                }
            )
            when (outcome) {
                is SolveOutcome.Success -> {
                    _solveConfig.update { it.copy(isSolving = false) }
                    launchArGuidance(outcome)
                }
                is SolveOutcome.Cancelled -> {
                    _solveConfig.update { it.copy(isSolving = false, errorMessage = null) }
                }
                is SolveOutcome.Failure -> {
                    _solveConfig.update { it.copy(isSolving = false, errorMessage = outcome.message) }
                }
            }
        }
    }

    fun cancelSolve() {
        solver.cancelActiveSolve()
        solveJob?.cancel()
        solveJob = null
        _solveConfig.update { it.copy(isSolving = false) }
    }

    // ---- AR Solving Actions ----

    private fun launchArGuidance(result: SolveOutcome.Success) {
        val states = ArrayList<CubeState>(result.moves.size + 1)
        var s = result.initialState
        states.add(s)
        for (m in result.moves) {
            s = s.applyMove(m)
            states.add(s)
        }

        if (result.moves.isEmpty()) {
            // Already solved cube!
            _solvedSummary.value = SolvedSummaryUiState(
                finalMoves = emptyList(),
                solveComputeMs = result.elapsedMs,
                userElapsedMs = 0L,
                optimality = result.optimality,
                mode = result.mode
            )
            saveHistoryRecord(result.canonicalFacelet, emptyList(), result.elapsedMs, 0L, result.mode, result.optimality)
            _screen.value = AppScreen.SOLVED
            return
        }

        cancelPendingAdvance()
        manualVerifiedNotifiedGen = -1L
        val progState = progressionController.startSolve(result.moves.size)
        moveVerifier.resetForStep(CubeOrientation.IDENTITY)
        val initialSnap = moveVerifier.currentSnapshot(states[0], result.moves.firstOrNull())
        val initialOri = orientationMachine.start(states[0], CubeOrientation.IDENTITY, CubeOrientation.IDENTITY)

        _arSolving.value = ArSolvingUiState(
            initialState = result.initialState,
            canonicalFacelet = result.canonicalFacelet,
            moves = result.moves,
            stepStates = states,
            currentStepIndex = 0,
            stepGeneration = progState.stepGeneration,
            isAdvancingStep = false,
            isPaused = false,
            isReplanning = false,
            trackingStatus = TrackingStatus.ACQUIRING,
            verification = initialSnap,
            optimality = result.optimality,
            solveMode = result.mode,
            solveComputeMs = result.elapsedMs,
            elapsedMs = 0L,
            orientationGuidance = initialOri
        )
        _screen.value = AppScreen.AR_SOLVING
        startArTimer()
        announceCurrentStep()
    }

    private fun startArTimer() {
        stopArTimer()
        arTimerJob = viewModelScope.launch {
            var lastTick = System.currentTimeMillis()
            while (isActive) {
                delay(250L)
                val now = System.currentTimeMillis()
                val dt = now - lastTick
                lastTick = now
                val cur = _arSolving.value
                if (!cur.isPaused && _screen.value == AppScreen.AR_SOLVING) {
                    _arSolving.update { it.copy(elapsedMs = it.elapsedMs + dt) }
                }
            }
        }
    }

    private fun stopArTimer() {
        arTimerJob?.cancel()
        arTimerJob = null
    }

    fun onArTrackedPose(pose: TrackedCubePose) {
        val cur = _arSolving.value
        if ((cur.isPaused && !cur.showOrientationAssistant) || cur.isReplanning || _screen.value != AppScreen.AR_SOLVING) return
        if (!cur.showOrientationAssistant && (cur.isAdvancingStep || verifiedAdvanceJob?.isActive == true)) return
        if (!progressionController.isObservationCurrent(pose.stepGeneration)) return

        val lockedQuad = if (pose.status == TrackingStatus.LOCKED_6DOF) pose.trackedQuadPreviewNorm else null
        val confidentObservedOri = when {
            pose.status == TrackingStatus.LOCKED_6DOF && pose.orientationMatchScore >= 8 -> pose.orientation24
            pose.status == TrackingStatus.LOST_FALLBACK -> null
            else -> cur.lastObservedOrientation
        }

        // Step-by-step Whole-Cube Orientation Verification while Orientation Assistant is active
        if (cur.showOrientationAssistant) {
            val prevOriState = cur.orientationGuidance.state
            val prevCompleted = cur.orientationGuidance.completedStepCount
            val oriSnap = orientationMachine.onCameraObservation(
                canonicalState = cur.currentCanonicalState,
                observedFront9 = pose.observedFrontColors,
                trackingStatus = pose.status,
                nowMs = pose.timestampMs,
                secondaryObservedFaces = pose.secondaryObservedFaces
            )

            if (oriSnap.state == OrientationGuidanceState.TARGET_ORIENTATION_REACHED) {
                feedback.successHaptic(preferences.value.hapticsEnabled)
                cancelPendingAdvance()
                val bumped = progressionController.bumpGeneration()
                moveVerifier.resetForStep(oriSnap.targetOrientation)
                val syncedVer = moveVerifier.currentSnapshot(cur.currentCanonicalState, cur.currentCanonicalMove)
                _arSolving.update {
                    it.copy(
                        stepGeneration = bumped.stepGeneration,
                        isAdvancingStep = false,
                        trackingStatus = pose.status,
                        trackedQuadPreviewNorm = lockedQuad,
                        lastOrientationMatchScore = pose.orientationMatchScore,
                        lastObservedOrientation = oriSnap.targetOrientation,
                        verification = syncedVer,
                        orientationGuidance = oriSnap,
                        showOrientationAssistant = false,
                        orientationAssistantDismissedManually = false,
                        isPaused = false,
                        lastVerifiedNotice = "Cube position matched!"
                    )
                }
                scheduleClearVerifiedNotice()
                return
            }

            if (oriSnap.state == OrientationGuidanceState.ROTATION_CONFIRMED && oriSnap.completedStepCount > prevCompleted) {
                feedback.tickHaptic(preferences.value.hapticsEnabled)
                val nextShow = orientationMachine.beginShowingNextStep(cur.currentCanonicalState)
                _arSolving.update {
                    it.copy(
                        trackingStatus = pose.status,
                        trackedQuadPreviewNorm = lockedQuad,
                        lastOrientationMatchScore = pose.orientationMatchScore,
                        orientationGuidance = nextShow
                    )
                }
                nextShow.activeStep?.let { step ->
                    feedback.speakIfEnabled(step.shortTitle, preferences.value.voiceCoachingEnabled)
                }
                return
            }

            if (oriSnap.state == OrientationGuidanceState.WRONG_ORIENTATION && prevOriState != OrientationGuidanceState.WRONG_ORIENTATION) {
                feedback.warningDoubleHaptic(preferences.value.hapticsEnabled)
            }

                _arSolving.update {
                    it.copy(
                        trackingStatus = pose.status,
                        trackedQuadPreviewNorm = lockedQuad,
                        lastOrientationMatchScore = pose.orientationMatchScore,
                        lastObservedOrientation = confidentObservedOri,
                        orientationGuidance = oriSnap
                    )
                }
            return
        }

        val autoAdvanceEnabled = preferences.value.autoAdvanceVerification
        val prevOrientationId = cur.verification.activeOrientation.id
        val snap = moveVerifier.onObservation(
            canonicalCurrentState = cur.currentCanonicalState,
            canonicalTargetMove = cur.currentCanonicalMove,
            observedFront9 = pose.observedFrontColors,
            trackingStatus = pose.status,
            autoAdvanceEnabled = autoAdvanceEnabled,
            nowMs = pose.timestampMs,
            secondaryObservedFaces = pose.secondaryObservedFaces
        )

        val orientationReacquired = snap.activeOrientation.id != prevOrientationId
        val syncedObservedOri = when {
            pose.status == TrackingStatus.LOST_FALLBACK -> null
            orientationReacquired -> snap.activeOrientation
            snap.phase == VerificationPhase.REACQUIRING_ORIENTATION -> confidentObservedOri
            else -> confidentObservedOri
        }

        val prevState = cur.verification.state
        val shouldExpandMini = pose.status != TrackingStatus.LOCKED_6DOF || snap.isHiddenBackFace
        val (directive, progState) = progressionController.onVerificationResult(
            verification = snap,
            observedGeneration = pose.stepGeneration,
            autoAdvanceEnabled = autoAdvanceEnabled
        )

        if (directive == ProgressionDirective.SCHEDULE_AUTO_ADVANCE) {
            feedback.successHaptic(preferences.value.hapticsEnabled)
            val expectedGen = progState.stepGeneration
            _arSolving.update {
                it.copy(
                    trackingStatus = pose.status,
                    verification = snap,
                    isAdvancingStep = true,
                    trackedQuadPreviewNorm = lockedQuad,
                    lastOrientationMatchScore = pose.orientationMatchScore,
                    lastObservedOrientation = snap.activeOrientation,
                    showWrongMoveCorrectionArrow = false,
                    showObservedWrongCube = false,
                    miniCubeExpanded = shouldExpandMini,
                    lastVerifiedNotice = "Move verified"
                )
            }
            cancelPendingAdvance()
            verifiedAdvanceJob = viewModelScope.launch {
                delay(420L)
                nextStep(fromAutoVerify = true, expectedGeneration = expectedGen)
            }
            return
        }

        if (directive == ProgressionDirective.WAIT_FOR_MANUAL_NEXT) {
            if (manualVerifiedNotifiedGen != cur.stepGeneration) {
                manualVerifiedNotifiedGen = cur.stepGeneration
                feedback.successHaptic(preferences.value.hapticsEnabled)
            }
            _arSolving.update {
                it.copy(
                    trackingStatus = pose.status,
                    verification = snap,
                    isAdvancingStep = false,
                    trackedQuadPreviewNorm = lockedQuad,
                    lastOrientationMatchScore = pose.orientationMatchScore,
                    lastObservedOrientation = snap.activeOrientation,
                    showWrongMoveCorrectionArrow = false,
                    showObservedWrongCube = false,
                    miniCubeExpanded = shouldExpandMini,
                    lastVerifiedNotice = null
                )
            }
            return
        }

        if (snap.state == VerificationState.WRONG_MOVE && prevState != VerificationState.WRONG_MOVE) {
            feedback.warningDoubleHaptic(preferences.value.hapticsEnabled)
            _arSolving.update {
                it.copy(
                    trackingStatus = pose.status,
                    verification = snap,
                    isAdvancingStep = false,
                    trackedQuadPreviewNorm = lockedQuad,
                    lastOrientationMatchScore = pose.orientationMatchScore,
                    lastObservedOrientation = syncedObservedOri,
                    isPaused = true,
                    showObservedWrongCube = true,
                    miniCubeExpanded = true
                )
            }
            return
        }

        // Do not auto-hijack the active solve screen into OrientationAssistant on transient DESYNCHRONIZED
        // states (which caused an Orientation <-> AR loop whenever the user held an alternate grip or hit glare).
        // The user can still open the Position guide manually via the HUD chip at any time.
        _arSolving.update {
            it.copy(
                trackingStatus = pose.status,
                verification = snap,
                isAdvancingStep = false,
                trackedQuadPreviewNorm = lockedQuad,
                lastOrientationMatchScore = pose.orientationMatchScore,
                lastObservedOrientation = syncedObservedOri,
                miniCubeExpanded = shouldExpandMini
            )
        }
    }

    private fun scheduleClearVerifiedNotice() {
        viewModelScope.launch {
            delay(1800L)
            _arSolving.update { it.copy(lastVerifiedNotice = null) }
        }
    }

    fun nextStep(fromAutoVerify: Boolean = false, expectedGeneration: Long? = null) {
        if (fromAutoVerify) {
            verifiedAdvanceJob = null
        } else {
            cancelPendingAdvance()
        }
        val cur = _arSolving.value
        if (cur.moves.isEmpty() || cur.currentStepIndex >= cur.moves.size) return

        // Keep progressionController synchronized if tests populated _arSolving directly
        if (progressionController.snapshot().totalSteps != cur.moves.size) {
            progressionController.startSolve(cur.moves.size)
        }
        val (directive, progState) = progressionController.commitStepAdvance(
            fromAutoVerify = fromAutoVerify,
            expectedGeneration = expectedGeneration
        )
        if (directive == ProgressionDirective.NO_OP) return

        feedback.tickHaptic(preferences.value.hapticsEnabled)

        if (directive == ProgressionDirective.SOLVE_COMPLETED) {
            // Solved — strictly once!
            cancelPendingAdvance()
            stopArTimer()
            feedback.successHaptic(preferences.value.hapticsEnabled)
            _solvedSummary.value = SolvedSummaryUiState(
                finalMoves = cur.moves,
                solveComputeMs = cur.solveComputeMs,
                userElapsedMs = cur.elapsedMs,
                optimality = cur.optimality,
                mode = cur.solveMode
            )
            saveHistoryRecord(
                canonicalFacelet = cur.canonicalFacelet,
                moves = cur.moves,
                solveComputeMs = cur.solveComputeMs,
                userElapsedMs = cur.elapsedMs,
                mode = cur.solveMode,
                optimality = cur.optimality
            )
            _arSolving.value = ArSolvingUiState()
            _screen.value = AppScreen.SOLVED
            return
        }

        val nextIdx = progState.currentStepIndex
        moveVerifier.resetForStep(cur.verification.activeOrientation)
        val nextSnap = moveVerifier.currentSnapshot(cur.stepStates[nextIdx], cur.moves[nextIdx])
        _arSolving.update {
            it.copy(
                currentStepIndex = nextIdx,
                stepGeneration = progState.stepGeneration,
                isAdvancingStep = false,
                isPaused = false,
                verification = nextSnap,
                lastObservedOrientation = null,
                showWrongMoveCorrectionArrow = false,
                showObservedWrongCube = false,
                showOrientationAssistant = false,
                orientationAssistantDismissedManually = false,
                demoPaused = false,
                lastVerifiedNotice = if (fromAutoVerify) "Move verified" else null
            )
        }
        if (fromAutoVerify) {
            scheduleClearVerifiedNotice()
        }
        if (!fromAutoVerify || preferences.value.voiceCoachingEnabled) {
            announceCurrentStep()
        }
    }

    fun previousStep() {
        cancelPendingAdvance()
        val cur = _arSolving.value
        val progState = progressionController.stepBack()
        val prevIdx = (cur.currentStepIndex - 1).coerceAtLeast(0)
        moveVerifier.resetForStep(cur.verification.activeOrientation)
        val prevSnap = moveVerifier.currentSnapshot(cur.stepStates[prevIdx], cur.moves.getOrNull(prevIdx))
        _arSolving.update {
            it.copy(
                currentStepIndex = prevIdx,
                stepGeneration = progState.stepGeneration,
                isAdvancingStep = false,
                isPaused = false,
                verification = prevSnap,
                lastObservedOrientation = null,
                showWrongMoveCorrectionArrow = false,
                showObservedWrongCube = false,
                showOrientationAssistant = false,
                lastVerifiedNotice = null
            )
        }
        feedback.tickHaptic(preferences.value.hapticsEnabled)
        announceCurrentStep()
    }

    fun toggleArPause() {
        _arSolving.update { it.copy(isPaused = !it.isPaused) }
    }

    fun saveAndExitArSolve() {
        cancelPendingAdvance()
        stopArTimer()
        _arSolving.update { it.copy(isPaused = true, isAdvancingStep = false) }
        _screen.value = AppScreen.HOME
    }

    fun resumeActiveSolve() {
        if (!_arSolving.value.hasUnfinishedSolve) return
        _arSolving.update { it.copy(isPaused = false) }
        _screen.value = AppScreen.AR_SOLVING
        startArTimer()
        announceCurrentStep()
    }

    fun discardActiveSolve() {
        cancelPendingAdvance()
        progressionController.clear()
        stopArTimer()
        _arSolving.value = ArSolvingUiState()
        _screen.value = AppScreen.HOME
    }

    fun restartArSolve() {
        cancelPendingAdvance()
        manualVerifiedNotifiedGen = -1L
        val cur = _arSolving.value
        val progState = progressionController.restartSolve()
        moveVerifier.resetForStep(CubeOrientation.IDENTITY)
        val snap = moveVerifier.currentSnapshot(cur.stepStates[0], cur.moves.firstOrNull())
        _arSolving.update {
            it.copy(
                currentStepIndex = 0,
                stepGeneration = progState.stepGeneration,
                isAdvancingStep = false,
                isPaused = false,
                verification = snap,
                lastObservedOrientation = null,
                showWrongMoveCorrectionArrow = false,
                showObservedWrongCube = false,
                showOrientationAssistant = false,
                orientationAssistantDismissedManually = false,
                trackedQuadPreviewNorm = null,
                lastVerifiedNotice = null,
                elapsedMs = 0L
            )
        }
        announceCurrentStep()
    }

    fun showUndoCorrectionArrow() {
        _arSolving.update {
            it.copy(
                showWrongMoveCorrectionArrow = true,
                showObservedWrongCube = false,
                isPaused = false
            )
        }
    }

    fun toggleObservedWrongCube() {
        _arSolving.update { it.copy(showObservedWrongCube = !it.showObservedWrongCube) }
    }

    fun openOrientationAssistant() {
        val cur = _arSolving.value
        // Always keep Position Guide synced with the active 3D guide grip (never hardcode Green/White).
        val targetOrient = cur.verification.activeOrientation
        val initialCurrent = cur.lastObservedOrientation ?: cur.verification.activeOrientation
        val oriSnap = orientationMachine.start(
            canonicalState = cur.currentCanonicalState,
            current = initialCurrent,
            target = targetOrient
        )
        _arSolving.update {
            it.copy(
                showOrientationAssistant = true,
                orientationAssistantDismissedManually = false,
                showObservedWrongCube = false,
                orientationGuidance = oriSnap
            )
        }
        oriSnap.activeStep?.let { step ->
            feedback.speakIfEnabled(step.shortTitle, preferences.value.voiceCoachingEnabled)
        }
    }

    fun dismissOrientationAssistant() {
        _arSolving.update {
            it.copy(
                showOrientationAssistant = false,
                orientationAssistantDismissedManually = true
            )
        }
    }

    fun onOrientationDemoAnimationCompleted() {
        val cur = _arSolving.value
        if (!cur.showOrientationAssistant) return
        val updated = orientationMachine.onDemoAnimationCompleted(cur.currentCanonicalState)
        _arSolving.update { it.copy(orientationGuidance = updated) }
    }

    /**
     * Manual confirmation inside the Step-by-Step Orientation Assistant.
     * Advances strictly ONE 90° whole-cube rotation per tap (never silently skips multiple rotations),
     * and returns to solving once `TARGET_ORIENTATION_REACHED`.
     */
    fun confirmOrientationHeld() {
        val cur = _arSolving.value
        val afterStep = orientationMachine.confirmCurrentStepManually(cur.currentCanonicalState)
        feedback.tickHaptic(preferences.value.hapticsEnabled)

        if (afterStep.state == OrientationGuidanceState.TARGET_ORIENTATION_REACHED) {
            cancelPendingAdvance()
            val bumped = progressionController.bumpGeneration()
            moveVerifier.resetForStep(afterStep.targetOrientation)
            val snap = moveVerifier.currentSnapshot(cur.currentCanonicalState, cur.currentCanonicalMove)
            _arSolving.update {
                it.copy(
                    stepGeneration = bumped.stepGeneration,
                    isAdvancingStep = false,
                    verification = snap,
                    orientationGuidance = afterStep,
                    lastObservedOrientation = afterStep.targetOrientation,
                    showOrientationAssistant = false,
                    orientationAssistantDismissedManually = true,
                    isPaused = false,
                    showObservedWrongCube = false,
                    lastVerifiedNotice = "Cube positioned!"
                )
            }
            scheduleClearVerifiedNotice()
        } else {
            val nextShow = orientationMachine.beginShowingNextStep(cur.currentCanonicalState)
            _arSolving.update {
                it.copy(orientationGuidance = nextShow)
            }
            nextShow.activeStep?.let { step ->
                feedback.speakIfEnabled(step.shortTitle, preferences.value.voiceCoachingEnabled)
            }
        }
    }

    fun cycleAnimationSpeed() {
        _arSolving.update { it.copy(animationSpeed = it.animationSpeed.next()) }
    }

    fun toggleDemoPaused() {
        _arSolving.update { it.copy(demoPaused = !it.demoPaused) }
    }

    fun toggleDemoExpanded() {
        _arSolving.update { it.copy(demoExpanded = !it.demoExpanded) }
    }

    fun recalibrateTracking() {
        cancelPendingAdvance()
        val cur = _arSolving.value
        val bumped = progressionController.bumpGeneration()
        moveVerifier.resetForStep(CubeOrientation.IDENTITY)
        val snap = moveVerifier.currentSnapshot(cur.currentCanonicalState, cur.currentCanonicalMove)
        _arSolving.update {
            it.copy(
                stepGeneration = bumped.stepGeneration,
                isAdvancingStep = false,
                verification = snap,
                lastObservedOrientation = null,
                showWrongMoveCorrectionArrow = false,
                showObservedWrongCube = false,
                trackedQuadPreviewNorm = null,
                trackingStatus = TrackingStatus.ACQUIRING
            )
        }
        feedback.tickHaptic(preferences.value.hapticsEnabled)
    }

    /**
     * Instant <100 ms min2phase replanning directly from the observed valid wrong-move state
     * — recovers without forcing the user through a 6-face rescan!
     */
    fun replanFromObservedWrongMove() {
        val cur = _arSolving.value
        val wrongState = cur.verification.observedWrongCubeState ?: return
        if (cur.isReplanning) return

        cancelPendingAdvance()
        _arSolving.update { it.copy(isReplanning = true, isAdvancingStep = false) }
        viewModelScope.launch {
            val outcome = solver.replanFast(wrongState)
            if (outcome is SolveOutcome.Success) {
                val newStates = ArrayList<CubeState>(outcome.moves.size + 1)
                var s = wrongState
                newStates.add(s)
                for (m in outcome.moves) {
                    s = s.applyMove(m)
                    newStates.add(s)
                }
                val progState = progressionController.replan(outcome.moves.size)
                moveVerifier.resetForStep(cur.verification.activeOrientation)
                val snap = moveVerifier.currentSnapshot(newStates[0], outcome.moves.firstOrNull())
                _arSolving.update {
                    it.copy(
                        initialState = wrongState,
                        canonicalFacelet = outcome.canonicalFacelet,
                        moves = outcome.moves,
                        stepStates = newStates,
                        currentStepIndex = 0,
                        stepGeneration = progState.stepGeneration,
                        isAdvancingStep = false,
                        isPaused = false,
                        isReplanning = false,
                        showWrongMoveCorrectionArrow = false,
                        showObservedWrongCube = false,
                        showOrientationAssistant = false,
                        verification = snap,
                        optimality = outcome.optimality
                    )
                }
                feedback.successHaptic(preferences.value.hapticsEnabled)
                announceCurrentStep()
            } else {
                _arSolving.update { it.copy(isReplanning = false) }
            }
        }
    }

    private fun announceCurrentStep() {
        val cur = _arSolving.value
        val instruction = cur.activeInstruction
        if (instruction.viewMove == null) return
        val spoken = "Step ${instruction.stepNumber} of ${instruction.totalSteps}: ${instruction.primaryInstruction}"
        feedback.speakIfEnabled(spoken, preferences.value.voiceCoachingEnabled)
    }

    // ---- History & Preferences ----

    private fun saveHistoryRecord(
        canonicalFacelet: String,
        moves: List<CubeMove>,
        solveComputeMs: Long,
        userElapsedMs: Long,
        mode: SolveMode,
        optimality: OptimalityStatus
    ) {
        viewModelScope.launch {
            historyDb.insertSolve(
                canonicalFacelet = canonicalFacelet,
                movesNotation = CubeMove.formatSequence(moves),
                moveCount = moves.size,
                solveComputeMs = solveComputeMs,
                userElapsedMs = userElapsedMs,
                mode = mode,
                optimality = optimality
            )
        }
    }

    fun deleteHistoryRecord(id: Long) {
        viewModelScope.launch { historyDb.deleteSolve(id) }
    }

    fun restoreDeletedHistoryRecord(record: SolveHistoryRecord) {
        viewModelScope.launch {
            historyDb.insertSolve(
                canonicalFacelet = record.canonicalFacelet,
                movesNotation = record.movesNotation,
                moveCount = record.moveCount,
                solveComputeMs = record.solveComputeMs,
                userElapsedMs = record.userElapsedMs,
                mode = record.mode,
                optimality = record.optimality,
                timestampMs = record.timestampMs
            )
        }
    }

    fun clearHistory() {
        viewModelScope.launch { historyDb.clearAll() }
    }

    fun setHaptics(enabled: Boolean) {
        viewModelScope.launch { prefsRepo.setHapticsEnabled(enabled) }
    }

    fun setAutoAdvance(enabled: Boolean) {
        viewModelScope.launch { prefsRepo.setAutoAdvanceVerification(enabled) }
    }

    fun setColorblindSymbols(enabled: Boolean) {
        viewModelScope.launch { prefsRepo.setColorblindSymbols(enabled) }
    }

    fun setVoiceCoaching(enabled: Boolean) {
        viewModelScope.launch { prefsRepo.setVoiceCoachingEnabled(enabled) }
    }

    fun setDirectCameraLaunch(enabled: Boolean) {
        viewModelScope.launch { prefsRepo.setDirectToCameraLaunch(enabled) }
    }

    fun dismissLightingTip() {
        viewModelScope.launch { prefsRepo.dismissLightingTip() }
    }

    override fun onCleared() {
        super.onCleared()
        cancelSolve()
        stopArTimer()
        feedback.shutdown()
    }
}
