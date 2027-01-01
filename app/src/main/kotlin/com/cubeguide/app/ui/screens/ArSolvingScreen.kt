package com.cubeguide.app.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.graphics.Bitmap
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.offset
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ExitToApp
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.CloseFullscreen
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.OpenInFull
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Replay
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.outlined.SkipNext
import androidx.compose.material.icons.outlined.SkipPrevious
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.HorizontalDivider
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.DisposableEffect
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.platform.LocalDensity
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.IntOffset
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.OrientationGuidanceSnapshot
import com.cubeguide.app.model.OrientationGuidanceState
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.render.ArArrowOverlayView
import com.cubeguide.app.render.CurvedArrowOverlayRenderer
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.ArSolvingUiState
import com.cubeguide.app.ui.components.CubeColorDot
import com.cubeguide.app.ui.components.CubeGuideBrandMark
import com.cubeguide.app.ui.components.MoveNotationBadge
import com.cubeguide.app.ui.theme.CubeGuideCustomShapes
import com.cubeguide.app.ui.theme.CubeGuideTextStyles
import com.cubeguide.app.ui.theme.CubeGuideTheme
import com.cubeguide.app.ui.theme.rememberReducedMotionEnabled
import com.cubeguide.app.vision.camera.Camera2InteropHelper
import com.cubeguide.app.vision.camera.CameraHardwareProfile
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.tracking.ArCubeTracker
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import com.cubeguide.app.vision.tracking.TrackedCubePose
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationPhase
import com.cubeguide.app.vision.tracking.VerificationState
import java.util.concurrent.Executors
import kotlin.math.roundToInt

@OptIn(ExperimentalMaterial3Api::class)
@Composable
fun ArSolvingScreen(
    state: ArSolvingUiState,
    colorProfile: CalibratedColorProfile,
    preferences: UserPreferences,
    thermalState: ThermalStateSnapshot,
    runtimeProfile: AdaptiveRuntimeProfile,
    onCameraInspected: (CameraHardwareProfile) -> Unit,
    onTrackedPose: (TrackedCubePose) -> Unit,
    onPrevious: () -> Unit,
    onTogglePause: () -> Unit,
    onNext: () -> Unit,
    onRestartSolve: () -> Unit,
    onShowUndoArrow: () -> Unit,
    onToggleObservedWrongCube: () -> Unit,
    onReplanWrongMove: () -> Unit,
    onOpenOrientationAssistant: () -> Unit,
    onConfirmOrientationHeld: () -> Unit,
    onRecalibrate: () -> Unit,
    onRescan: () -> Unit,
    onExit: () -> Unit,
    onSaveAndExit: () -> Unit = onExit,
    onOrientationDemoComplete: () -> Unit = {},
    onCycleAnimationSpeed: () -> Unit = {},
    onToggleDemoPaused: () -> Unit = {},
    onToggleDemoExpanded: () -> Unit = {},
    onDismissOrientationAssistant: () -> Unit = {},
    debugCameraBackdrop: Bitmap? = null,
    debugTrackedPose: Pair<FloatArray, FloatArray>? = null,
    debugFixtureLabel: String? = null
) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val reducedMotion = rememberReducedMotionEnabled()

    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val hasCameraPermission = remember(context) {
        ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    }

    val sharedNeural = remember(context) {
        (context.applicationContext as? com.cubeguide.app.CubeGuideApplication)?.sharedNeuralDetector
    }
    val sharedCubeBbox = remember(context) {
        (context.applicationContext as? com.cubeguide.app.CubeGuideApplication)?.sharedCubeBboxDetector
    }
    val arOverlayRenderer = remember { CurvedArrowOverlayRenderer(runtimeProfile.graphicsPath) }
    val tracker = remember(sharedNeural, sharedCubeBbox) {
        ArCubeTracker(neuralDetector = sharedNeural, cubeBboxDetector = sharedCubeBbox)
    }
    val cvExecutor = remember { Executors.newSingleThreadExecutor() }
    var boundImageAnalysis by remember { mutableStateOf<ImageAnalysis?>(null) }
    var isDisposed by remember { mutableStateOf(false) }
    var cameraIntrinsics by remember { mutableStateOf<CameraIntrinsics?>(null) }
    var cameraUnavailable by remember { mutableStateOf(false) }
    var showExitConfirm by remember { mutableStateOf(false) }
    var showOptionsSheet by remember { mutableStateOf(false) }

    LaunchedEffect(reducedMotion) {
        arOverlayRenderer.reduceMotion = reducedMotion
    }

    val screenConfig = LocalConfiguration.current
    val isCompactScreen = screenConfig.screenHeightDp < 690 || screenConfig.screenWidthDp < 365

    var localSpeedOverride by remember { mutableStateOf<AnimationSpeed?>(null) }
    var localDemoPaused by remember { mutableStateOf<Boolean?>(null) }
    var localDemoExpanded by remember { mutableStateOf<Boolean?>(null) }
    var replayNonce by remember { mutableIntStateOf(0) }
    var viewAnglesTrigger by remember { mutableStateOf<Pair<Int, Pair<Float, Float>>?>(null) }
    var viewResetCounter by remember { mutableIntStateOf(0) }

    val effectiveSpeed = localSpeedOverride ?: state.animationSpeed
    val effectiveDemoPaused = (localDemoPaused ?: state.demoPaused) || state.isPaused
    val effectiveDemoExpanded = localDemoExpanded ?: state.demoExpanded

    val latestState by rememberUpdatedState(state)
    val latestThermal by rememberUpdatedState(thermalState)
    val latestRuntimeProfile by rememberUpdatedState(runtimeProfile)
    val latestProfile by rememberUpdatedState(colorProfile)

    DisposableEffect(Unit) {
        onDispose {
            isDisposed = true
            tracker.markClosing()
            try {
                boundImageAnalysis?.clearAnalyzer()
            } catch (_: Throwable) {
            }
            try {
                cvExecutor.execute { tracker.release() }
            } catch (_: Throwable) {
                tracker.release()
            }
            cvExecutor.shutdown()
        }
    }

    val activeInstruction = remember(
        state.currentStepIndex,
        state.verification.activeOrientation.id,
        state.displayedViewMove,
        state.showWrongMoveCorrectionArrow,
        state.moves.size
    ) {
        state.activeInstruction
    }
    val orientationGuidance = state.orientationGuidance
    val currentOrientationCube = remember(state.currentCanonicalState, orientationGuidance.currentOrientation) {
        orientationGuidance.currentOrientation.applyToState(state.currentCanonicalState)
    }
    val targetOrientationCube = remember(state.currentCanonicalState, orientationGuidance.targetOrientation) {
        orientationGuidance.targetOrientation.applyToState(state.currentCanonicalState)
    }
    val rotatedExpectedCube = remember(state.currentCanonicalState, state.verification.activeOrientation) {
        state.verification.activeOrientation.applyToState(state.currentCanonicalState)
    }
    val rotatedObservedWrongCube = remember(state.verification.observedWrongCubeState, state.verification.activeOrientation) {
        state.verification.observedWrongCubeState?.let {
            state.verification.activeOrientation.applyToState(it)
        }
    }

    val observedWrongCube = if (state.verification.state == VerificationState.WRONG_MOVE && state.showObservedWrongCube) {
        rotatedObservedWrongCube
    } else {
        null
    }
    val showingObservedWrong = observedWrongCube != null
    val displayedTutorCube = observedWrongCube ?: rotatedExpectedCube
    val displayedTutorMove = if (showingObservedWrong) null else activeInstruction.viewMove

    val isUsingDebugBackdrop = debugCameraBackdrop != null
    val isLiveCameraAvailable = (hasCameraPermission && !cameraUnavailable) || isUsingDebugBackdrop
    val isTrackingLocked = state.trackingStatus == TrackingStatus.LOCKED_6DOF && (!cameraUnavailable || isUsingDebugBackdrop)

    LaunchedEffect(debugTrackedPose, isTrackingLocked) {
        if (debugTrackedPose != null && isTrackingLocked) {
            arOverlayRenderer.updateTrackedPose(
                mvMat = debugTrackedPose.first,
                projMat = debugTrackedPose.second,
                locked = true
            )
        }
    }

    LaunchedEffect(
        state.currentStepIndex,
        activeInstruction.viewMove,
        state.showOrientationAssistant,
        orientationGuidance.completedStepCount
    ) {
        viewResetCounter += 1
        val targetAngles = if (state.showOrientationAssistant) {
            UnifiedMoveInstruction.FRONT_FACING_YAW_DEG to UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG
        } else {
            activeInstruction.optimal3DYawDeg to activeInstruction.optimal3DPitchDeg
        }
        viewAnglesTrigger = viewResetCounter to targetAngles
    }

    val showCameraFaceArrow = UnifiedMoveInstruction.shouldShowCameraFaceArrow(
        isTrackingLocked = isTrackingLocked,
        isHiddenBackFace = activeInstruction.isHiddenBackFace,
        activeOrientation = state.verification.activeOrientation,
        observedOrientation = state.lastObservedOrientation
    ) && state.verification.phase != VerificationPhase.REACQUIRING_ORIENTATION &&
        state.verification.state != VerificationState.DESYNCHRONIZED

    LaunchedEffect(
        isTrackingLocked,
        showCameraFaceArrow,
        state.verification.activeOrientation.id,
        state.stepGeneration,
        state.isPaused,
        state.showOrientationAssistant
    ) {
        if (!isTrackingLocked || (!showCameraFaceArrow && !state.showOrientationAssistant)) {
            arOverlayRenderer.clearTrackedPose()
        }
    }

    var stageWidthPx by remember { mutableIntStateOf(0) }
    var stageHeightPx by remember { mutableIntStateOf(0) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .onGloballyPositioned { coords ->
                stageWidthPx = coords.size.width
                stageHeightPx = coords.size.height
            }
    ) {
        // =========================================================================
        // LAYER 1: Dominant Unobstructed Camera Preview (or Test Fixture Backdrop)
        // =========================================================================

        if (isUsingDebugBackdrop) {
            Image(
                bitmap = debugCameraBackdrop.asImageBitmap(),
                contentDescription = "Synthetic camera fixture",
                contentScale = ContentScale.Crop,
                modifier = Modifier.fillMaxSize()
            )
        } else if (isLiveCameraAvailable) {
            AndroidView(
                modifier = Modifier
                    .fillMaxSize()
                    .onGloballyPositioned { coords ->
                        tracker.updatePreviewViewport(coords.size.width, coords.size.height)
                    },
                factory = { ctx ->
                    val previewView = PreviewView(ctx).apply {
                        implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }
                    val providerFuture = ProcessCameraProvider.getInstance(ctx)
                    providerFuture.addListener({
                        if (isDisposed) return@addListener
                        try {
                            val provider = providerFuture.get()
                            val targetW = latestRuntimeProfile.arAnalysisWidth
                            val targetH = latestRuntimeProfile.arAnalysisHeight
                            val useWideAspect = targetW * 9 == targetH * 16
                            val aspectStrategy = if (useWideAspect) {
                                AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY
                            } else {
                                AspectRatioStrategy.RATIO_4_3_FALLBACK_AUTO_STRATEGY
                            }
                            val aspectSelector = ResolutionSelector.Builder()
                                .setAspectRatioStrategy(aspectStrategy)
                                .build()
                            val preview = Preview.Builder()
                                .setResolutionSelector(aspectSelector)
                                .build()
                                .also { it.surfaceProvider = previewView.surfaceProvider }

                            val analysisSelector = ResolutionSelector.Builder()
                                .setAspectRatioStrategy(aspectStrategy)
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        Size(targetW, targetH),
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                    )
                                )
                                .build()
                            val analysis = ImageAnalysis.Builder()
                                .setResolutionSelector(analysisSelector)
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                                .build()
                            boundImageAnalysis = analysis

                            analysis.setAnalyzer(cvExecutor) { imageProxy ->
                                try {
                                    if (isDisposed) return@setAnalyzer
                                    val st = latestState
                                    val rProf = latestRuntimeProfile
                                    if (!st.isPaused || st.showOrientationAssistant) {
                                        val baseInt = maxOf(rProf.arMinIntervalMs, latestThermal.tier.cvIntervalMs)
                                        val intervalMs = when {
                                            st.trackingStatus == TrackingStatus.LOCKED_6DOF -> baseInt
                                            else -> baseInt.coerceAtLeast(66L)
                                        }
                                        val frameStepGen = st.stepGeneration
                                        val pose = tracker.processFrame(
                                            image = imageProxy,
                                            rawIntrinsics = cameraIntrinsics,
                                            expectedState = st.currentCanonicalState,
                                            colorProfile = latestProfile,
                                            targetMove = st.currentCanonicalMove,
                                            targetIntervalMs = intervalMs,
                                            runtimeProfile = rProf,
                                            stepGeneration = frameStepGen
                                        )
                                        if (pose != null && !isDisposed) {
                                            val poseAlignedForArrow = if (st.showOrientationAssistant) {
                                                pose.status == TrackingStatus.LOCKED_6DOF && rProf.enableLiveArOverlay
                                            } else {
                                                pose.status == TrackingStatus.LOCKED_6DOF &&
                                                    rProf.enableLiveArOverlay &&
                                                    !st.activeInstruction.isHiddenBackFace &&
                                                    st.verification.phase != VerificationPhase.REACQUIRING_ORIENTATION &&
                                                    st.verification.state != VerificationState.DESYNCHRONIZED &&
                                                    (pose.orientationMatchScore < 8 ||
                                                        pose.orientation24.id == st.verification.activeOrientation.id)
                                            }
                                            arOverlayRenderer.updateTrackedPose(
                                                mvMat = pose.glModelViewMatrix,
                                                projMat = pose.glProjectionMatrix,
                                                locked = poseAlignedForArrow
                                            )
                                            ContextCompat.getMainExecutor(ctx).execute {
                                                if (!isDisposed) {
                                                    onTrackedPose(pose)
                                                }
                                            }
                                        }
                                    }
                                } catch (t: Throwable) {
                                    android.util.Log.w("CubeGuideAr", "AR frame interrupted", t)
                                } finally {
                                    imageProxy.close()
                                }
                            }

                            provider.unbindAll()
                            val cam = provider.bindToLifecycle(
                                lifecycleOwner,
                                CameraSelector.DEFAULT_BACK_CAMERA,
                                preview,
                                analysis
                            )
                            try {
                                cam.cameraControl.setZoomRatio(1.0f)
                            } catch (_: Throwable) {
                            }
                            val hw = Camera2InteropHelper.inspectCamera(cam, targetW, targetH)
                            cameraIntrinsics = hw.intrinsics
                            onCameraInspected(hw)
                        } catch (_: Throwable) {
                            cameraUnavailable = true
                        }
                    }, ContextCompat.getMainExecutor(ctx))
                    previewView
                }
            )
        } else {
            // Honest full-stage 3D fallback when camera permission/hardware is unavailable
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .background(cs.surfaceContainerLowest)
                    .padding(top = 76.dp, bottom = 216.dp),
                contentAlignment = Alignment.Center
            ) {
                InteractiveCube3D(
                    cubeState = if (state.showOrientationAssistant) currentOrientationCube else displayedTutorCube,
                    animatedMove = if (state.showOrientationAssistant) null else displayedTutorMove,
                    animatedWholeCubeRotation = if (state.showOrientationAssistant) orientationGuidance.activeStep else null,
                    highlightTargetFace = if (state.showOrientationAssistant) null else displayedTutorMove?.face,
                    highlightFrontAndTopCenters = state.showOrientationAssistant,
                    isCorrectionMove = state.showWrongMoveCorrectionArrow,
                    animationSpeed = effectiveSpeed,
                    oneShotDemo = state.showOrientationAssistant,
                    replayNonce = replayNonce,
                    animationPaused = if (state.showOrientationAssistant) false else effectiveDemoPaused,
                    showColorblindGlyphs = preferences.colorblindSymbols,
                    viewAnglesTrigger = viewAnglesTrigger,
                    targetViewportFill = 0.56f,
                    backgroundColor = ext.stageBackgroundGl,
                    onDemoAnimationComplete = if (state.showOrientationAssistant) onOrientationDemoComplete else null,
                    modifier = Modifier.fillMaxSize()
                )
            }
        }

        // =========================================================================
        // LAYER 2A: Subtle Tracked Cube Quad Outline (ONLY when 6-DoF is locked)
        // =========================================================================
        if (isLiveCameraAvailable) {
            val quadNorm = state.trackedQuadPreviewNorm
            if (isTrackingLocked && quadNorm != null && quadNorm.size == 4) {
                Canvas(modifier = Modifier.fillMaxSize()) {
                    val path = Path().apply {
                        val p0 = Offset(quadNorm[0].x * size.width, quadNorm[0].y * size.height)
                        moveTo(p0.x, p0.y)
                        for (i in 1..3) {
                            lineTo(quadNorm[i].x * size.width, quadNorm[i].y * size.height)
                        }
                        close()
                    }
                    val strokeColor = when {
                        state.showOrientationAssistant -> ext.wholeCubeTeal
                        state.showWrongMoveCorrectionArrow -> ext.warning
                        else -> ext.arCyan
                    }
                    drawPath(
                        path = path,
                        color = strokeColor.copy(alpha = 0.65f),
                        style = Stroke(width = 2.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
                    )
                    for (pt in quadNorm) {
                        drawCircle(
                            color = strokeColor,
                            radius = 3.5.dp.toPx(),
                            center = Offset(pt.x * size.width, pt.y * size.height)
                        )
                    }
                }
            }

            // =========================================================================
            // LAYER 2B: Transparent OpenGL ES 3D Curved AR Arrow (6-DoF Pose-Locked)
            // =========================================================================
            if (runtimeProfile.enableLiveArOverlay) {
                ArArrowOverlayView(
                    renderer = arOverlayRenderer,
                    currentViewMove = if (state.showOrientationAssistant || !showCameraFaceArrow) null else activeInstruction.viewMove,
                    currentWholeCubeRotation = if (state.showOrientationAssistant) orientationGuidance.activeStep else null,
                    isCorrectionMove = state.showWrongMoveCorrectionArrow,
                    isPaused = state.isPaused && !state.showOrientationAssistant,
                    graphicsPath = runtimeProfile.graphicsPath,
                    modifier = Modifier.fillMaxSize()
                )
            }

            // Projected 180° label anchored to the tracked cube top edge on half-turns
            if (activeInstruction.isHalfTurn && showCameraFaceArrow && !state.showOrientationAssistant &&
                quadNorm != null && quadNorm.size == 4 && stageWidthPx > 0 && stageHeightPx > 0
            ) {
                val density = LocalDensity.current
                val cxPx = (quadNorm.sumOf { it.x.toDouble() } / 4.0).toFloat() * stageWidthPx
                val minYPx = quadNorm.minOf { it.y } * stageHeightPx
                val badgeHalfW = with(density) { 28.dp.toPx() }
                val badgeOffsetY = with(density) { 34.dp.toPx() }
                Surface(
                    shape = MaterialTheme.shapes.extraSmall,
                    color = ext.cameraHudSurface,
                    border = BorderStroke(1.dp, ext.arCyan),
                    modifier = Modifier.offset {
                        IntOffset(
                            x = (cxPx - badgeHalfW).roundToInt().coerceIn(8, (stageWidthPx - 120).coerceAtLeast(8)),
                            y = (minYPx - badgeOffsetY).roundToInt().coerceIn(84, (stageHeightPx - 240).coerceAtLeast(84))
                        )
                    }
                ) {
                    Text(
                        text = "180°",
                        style = CubeGuideTextStyles.stepCounter.copy(fontWeight = FontWeight.Bold),
                        color = ext.arCyan,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
            }
        }

        // =========================================================================
        // LAYER 3: Minimal Dark Top Header (Reference Layout: Brand | Step | Action)
        // =========================================================================
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
        ) {
            Surface(
                color = ext.cameraHudSurface,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier
                        .statusBarsPadding()
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 8.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    CubeGuideBrandMark(
                        compact = true,
                        modifier = Modifier.clickable { showExitConfirm = true }
                    )

                    Column(
                        horizontalAlignment = Alignment.CenterHorizontally,
                        modifier = Modifier.weight(1f)
                    ) {
                        val stepNum = (state.currentStepIndex + 1).coerceAtLeast(1)
                        val total = state.totalSteps.coerceAtLeast(1)
                        val progress = if (state.totalSteps > 0) {
                            (state.currentStepIndex.toFloat() / state.totalSteps.toFloat()).coerceIn(0f, 1f)
                        } else 1f
                        Text(
                            text = "STEP $stepNum OF $total",
                            style = CubeGuideTextStyles.stepCounter,
                            color = cs.onSurface,
                            maxLines = 1,
                            softWrap = false
                        )
                        Spacer(Modifier.height(4.dp))
                        LinearProgressIndicator(
                            progress = { progress },
                            color = ext.arCyan,
                            trackColor = cs.surfaceContainerHighest,
                            drawStopIndicator = {},
                            modifier = Modifier
                                .fillMaxWidth(0.92f)
                                .height(4.dp)
                                .clip(MaterialTheme.shapes.extraSmall)
                        )
                    }

                    IconButton(
                        onClick = { showOptionsSheet = true },
                        modifier = Modifier.size(44.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Tune,
                            contentDescription = "Solving options & guidance",
                            tint = cs.onSurface
                        )
                    }
                }
            }

            // Explicit fixture badge ONLY when UiAuditScreenshotTest injects a synthetic backdrop
            if (!debugFixtureLabel.isNullOrBlank()) {
                Surface(
                    shape = MaterialTheme.shapes.extraSmall,
                    color = ext.warningContainer,
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .padding(top = 6.dp)
                ) {
                    Text(
                        text = debugFixtureLabel,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = ext.onWarningContainer,
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 3.dp)
                    )
                }
            }

            if (thermalState.advisoryMessage != null) {
                Surface(
                    color = ext.warningContainer,
                    shape = MaterialTheme.shapes.small,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = thermalState.advisoryMessage,
                        style = MaterialTheme.typography.bodySmall,
                        color = ext.onWarningContainer,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }

            // Wrong-Move / Desync Recovery Banner (shown ONLY when actionable!)
            val verState = state.verification.state
            AnimatedVisibility(
                visible = !state.showOrientationAssistant &&
                    (verState == VerificationState.WRONG_MOVE || verState == VerificationState.DESYNCHRONIZED)
            ) {
                Surface(
                    color = ext.cameraInstructionSurface,
                    border = BorderStroke(1.5.dp, ext.warning),
                    shape = MaterialTheme.shapes.medium,
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 6.dp)
                ) {
                    Column(modifier = Modifier.padding(12.dp), verticalArrangement = Arrangement.spacedBy(8.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            Icon(
                                imageVector = Icons.Outlined.WarningAmber,
                                contentDescription = null,
                                tint = ext.warning,
                                modifier = Modifier.size(18.dp)
                            )
                            Text(
                                text = state.verification.userMessage.ifBlank {
                                    if (verState == VerificationState.WRONG_MOVE) {
                                        "Wrong turn detected — solve paused"
                                    } else {
                                        "Cube orientation doesn't match this step"
                                    }
                                },
                                style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium),
                                color = cs.onSurface
                            )
                        }
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (verState == VerificationState.WRONG_MOVE && state.verification.undoCorrectionMove != null) {
                                OutlinedButton(
                                    onClick = onShowUndoArrow,
                                    border = BorderStroke(1.dp, ext.warning),
                                    shape = MaterialTheme.shapes.small,
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                    modifier = Modifier.height(36.dp)
                                ) {
                                    Text(
                                        "Undo (${state.verification.undoCorrectionMove.notation})",
                                        color = ext.warning,
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                }
                                Button(
                                    onClick = onReplanWrongMove,
                                    enabled = !state.isReplanning,
                                    shape = MaterialTheme.shapes.small,
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                    colors = ButtonDefaults.buttonColors(containerColor = cs.primary, contentColor = cs.onPrimary),
                                    modifier = Modifier.height(36.dp)
                                ) {
                                    Text(
                                        if (state.isReplanning) "Replanning..." else "Replan Now",
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                }
                                if (rotatedObservedWrongCube != null) {
                                    OutlinedButton(
                                        onClick = onToggleObservedWrongCube,
                                        border = BorderStroke(1.dp, cs.outlineVariant),
                                        shape = MaterialTheme.shapes.small,
                                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                        modifier = Modifier.height(36.dp)
                                    ) {
                                        Text(
                                            if (showingObservedWrong) "Expected" else "Observed",
                                            color = cs.onSurface,
                                            style = MaterialTheme.typography.labelMedium
                                        )
                                    }
                                }
                            } else {
                                Button(
                                    onClick = onOpenOrientationAssistant,
                                    shape = MaterialTheme.shapes.small,
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = ext.wholeCubeTeal,
                                        contentColor = ext.onWholeCubeTeal
                                    ),
                                    modifier = Modifier.height(36.dp)
                                ) {
                                    Text("Position Cube", style = MaterialTheme.typography.labelMedium)
                                }
                                OutlinedButton(
                                    onClick = onPrevious,
                                    border = BorderStroke(1.dp, cs.outlineVariant),
                                    shape = MaterialTheme.shapes.small,
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                    modifier = Modifier.height(36.dp)
                                ) {
                                    Text("Step Back", color = cs.onSurface, style = MaterialTheme.typography.labelMedium)
                                }
                                OutlinedButton(
                                    onClick = {
                                        tracker.reset()
                                        onRecalibrate()
                                    },
                                    border = BorderStroke(1.dp, cs.primary),
                                    shape = MaterialTheme.shapes.small,
                                    contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp),
                                    modifier = Modifier.height(36.dp)
                                ) {
                                    Text("Resync", color = cs.primary, style = MaterialTheme.typography.labelMedium)
                                }
                            }
                        }
                    }
                }
            }

            // Concise turn-around cue ONLY for hidden Back face or rotated grip
            val turnAroundText = if (!state.showOrientationAssistant &&
                verState != VerificationState.WRONG_MOVE &&
                verState != VerificationState.DESYNCHRONIZED
            ) {
                UnifiedMoveInstruction.turnAroundCameraText(
                    instruction = activeInstruction,
                    isTrackingLocked = isTrackingLocked,
                    observedOrientation = state.lastObservedOrientation
                )
            } else {
                null
            }
            if (turnAroundText != null) {
                Surface(
                    color = if (activeInstruction.isHiddenBackFace) ext.warningContainer else ext.wholeCubeTealContainer,
                    shape = MaterialTheme.shapes.small,
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .padding(horizontal = 16.dp, vertical = 6.dp)
                        .clickable(onClick = onOpenOrientationAssistant)
                ) {
                    Text(
                        text = turnAroundText,
                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold),
                        color = if (activeInstruction.isHiddenBackFace) ext.onWarningContainer else ext.onWholeCubeTealContainer,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }
        }

        // =========================================================================
        // LAYER 4: Bottom Guidance Dock OR Step-by-Step Orientation Assistant
        // =========================================================================
        if (state.showOrientationAssistant) {
            OrientationAssistantPanel(
                guidance = orientationGuidance,
                currentCube = currentOrientationCube,
                targetCube = targetOrientationCube,
                showColorblindGlyphs = preferences.colorblindSymbols,
                isLiveCameraAvailable = isLiveCameraAvailable,
                isCompactScreen = isCompactScreen,
                animationSpeed = effectiveSpeed,
                replayNonce = replayNonce,
                viewAnglesTrigger = viewAnglesTrigger,
                onReplay = { replayNonce += 1 },
                onCycleSpeed = {
                    localSpeedOverride = effectiveSpeed.next()
                    onCycleAnimationSpeed()
                },
                onDemoComplete = onOrientationDemoComplete,
                onDismiss = onDismissOrientationAssistant,
                onConfirmStep = onConfirmOrientationHeld,
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
            )
        } else {
            ArReferenceBottomDock(
                state = state,
                instruction = activeInstruction,
                tutorCube = displayedTutorCube,
                tutorMove = displayedTutorMove,
                showingObservedWrong = showingObservedWrong,
                isLiveCameraAvailable = isLiveCameraAvailable,
                isCompactScreen = isCompactScreen,
                isTrackingLocked = isTrackingLocked,
                showColorblindGlyphs = preferences.colorblindSymbols,
                animationSpeed = effectiveSpeed,
                demoPaused = effectiveDemoPaused,
                demoExpanded = effectiveDemoExpanded,
                replayNonce = replayNonce,
                viewAnglesTrigger = viewAnglesTrigger,
                onReplay = {
                    localDemoPaused = false
                    replayNonce += 1
                },
                onCycleSpeed = {
                    localSpeedOverride = effectiveSpeed.next()
                    onCycleAnimationSpeed()
                },
                onToggleDemoPaused = {
                    localDemoPaused = !effectiveDemoPaused
                    onToggleDemoPaused()
                },
                onToggleDemoExpanded = {
                    localDemoExpanded = !effectiveDemoExpanded
                    onToggleDemoExpanded()
                },
                onResetView = {
                    viewResetCounter += 1
                    viewAnglesTrigger = viewResetCounter to (
                        activeInstruction.optimal3DYawDeg to activeInstruction.optimal3DPitchDeg
                    )
                },
                onOpenOrientationAssistant = onOpenOrientationAssistant,
                onPrevious = onPrevious,
                onTogglePause = onTogglePause,
                onNext = onNext,
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
            )
        }
    }

    // Compact Solving Options Sheet (replaces cluttered top bar icons!)
    if (showOptionsSheet) {
        ModalBottomSheet(
            onDismissRequest = { showOptionsSheet = false },
            containerColor = cs.surfaceContainerHigh,
            contentColor = cs.onSurface
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 8.dp),
                verticalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                Text(
                    text = "Solving options",
                    style = MaterialTheme.typography.titleLarge,
                    color = cs.onSurface,
                    modifier = Modifier.padding(bottom = 6.dp)
                )
                SheetActionRow(Icons.Outlined.ViewInAr, "How to hold cube (Position guide)") {
                    showOptionsSheet = false
                    onOpenOrientationAssistant()
                }
                SheetActionRow(
                    if (effectiveDemoExpanded) Icons.Outlined.CloseFullscreen else Icons.Outlined.OpenInFull,
                    if (effectiveDemoExpanded) "Collapse 3D demonstration" else "Expand 3D demonstration"
                ) {
                    showOptionsSheet = false
                    localDemoExpanded = !effectiveDemoExpanded
                    onToggleDemoExpanded()
                }
                SheetActionRow(Icons.Outlined.Replay, "Replay 3D move animation") {
                    showOptionsSheet = false
                    localDemoPaused = false
                    replayNonce += 1
                }
                SheetActionRow(Icons.Outlined.Speed, "Animation speed: ${effectiveSpeed.label}") {
                    localSpeedOverride = effectiveSpeed.next()
                    onCycleAnimationSpeed()
                }
                SheetActionRow(Icons.Outlined.CenterFocusStrong, "Recalibrate tracking") {
                    showOptionsSheet = false
                    tracker.reset()
                    onRecalibrate()
                }
                SheetActionRow(Icons.Outlined.CameraAlt, "Rescan cube") {
                    showOptionsSheet = false
                    onRescan()
                }
                SheetActionRow(Icons.Outlined.Refresh, "Restart solve from Step 1") {
                    showOptionsSheet = false
                    onRestartSolve()
                }
                HorizontalDivider(
                    color = cs.outlineVariant.copy(alpha = 0.5f),
                    modifier = Modifier.padding(vertical = 6.dp)
                )
                SheetActionRow(Icons.AutoMirrored.Outlined.ExitToApp, "Leave solve") {
                    showOptionsSheet = false
                    showExitConfirm = true
                }
                Spacer(Modifier.height(24.dp))
            }
        }
    }

    if (showExitConfirm) {
        AlertDialog(
            onDismissRequest = { showExitConfirm = false },
            containerColor = cs.surfaceContainerHigh,
            title = { Text("Leave active solve?", color = cs.onSurface) },
            text = {
                Text(
                    "You are on step ${state.currentStepIndex + 1} of ${state.totalSteps}. Save your progress to resume from Home, or discard this session.",
                    color = cs.onSurfaceVariant
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        showExitConfirm = false
                        onSaveAndExit()
                    },
                    colors = ButtonDefaults.buttonColors(containerColor = cs.primary, contentColor = cs.onPrimary)
                ) {
                    Text("Save")
                }
            },
            dismissButton = {
                Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                    TextButton(onClick = {
                        showExitConfirm = false
                        onExit()
                    }) {
                        Text("Discard", color = cs.error)
                    }
                    TextButton(onClick = { showExitConfirm = false }) {
                        Text("Stay", color = cs.onSurfaceVariant)
                    }
                }
            }
        )
    }
}

@Composable
private fun SheetActionRow(
    icon: ImageVector,
    label: String,
    onClick: () -> Unit
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .clip(MaterialTheme.shapes.small)
            .clickable(onClick = onClick)
            .padding(horizontal = 10.dp, vertical = 13.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        Icon(
            imageVector = icon,
            contentDescription = null,
            tint = MaterialTheme.colorScheme.primary,
            modifier = Modifier.size(20.dp)
        )
        Text(
            text = label,
            style = MaterialTheme.typography.bodyLarge,
            color = MaterialTheme.colorScheme.onSurface
        )
    }
}

@Composable
private fun ArReferenceBottomDock(
    state: ArSolvingUiState,
    instruction: UnifiedMoveInstruction,
    tutorCube: CubeState,
    tutorMove: com.cubeguide.app.model.CubeMove?,
    showingObservedWrong: Boolean,
    isLiveCameraAvailable: Boolean,
    isCompactScreen: Boolean,
    isTrackingLocked: Boolean,
    showColorblindGlyphs: Boolean,
    animationSpeed: AnimationSpeed,
    demoPaused: Boolean,
    demoExpanded: Boolean,
    replayNonce: Int,
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>?,
    onReplay: () -> Unit,
    onCycleSpeed: () -> Unit,
    onToggleDemoPaused: () -> Unit,
    onToggleDemoExpanded: () -> Unit,
    onResetView: () -> Unit,
    onOpenOrientationAssistant: () -> Unit,
    onPrevious: () -> Unit,
    onTogglePause: () -> Unit,
    onNext: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val isWarning = state.showWrongMoveCorrectionArrow

    Column(
        modifier = modifier
            .background(cs.surfaceContainerLowest.copy(alpha = 0.88f))
            .navigationBarsPadding()
            .padding(horizontal = 14.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Optional Expanded 3D Demonstration Drawer (only when user expands it!)
        AnimatedVisibility(visible = demoExpanded && isLiveCameraAvailable) {
            Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(if (isCompactScreen) 170.dp else 210.dp)
                        .clip(MaterialTheme.shapes.large)
                        .background(cs.surfaceContainerLowest)
                        .border(
                            1.dp,
                            if (showingObservedWrong || instruction.isHiddenBackFace) ext.warning else cs.outlineVariant,
                            MaterialTheme.shapes.large
                        )
                ) {
                    InteractiveCube3D(
                        cubeState = tutorCube,
                        animatedMove = tutorMove,
                        highlightTargetFace = tutorMove?.face,
                        isCorrectionMove = isWarning,
                        animationSpeed = animationSpeed,
                        oneShotDemo = false,
                        replayNonce = replayNonce,
                        animationPaused = demoPaused,
                        showColorblindGlyphs = showColorblindGlyphs,
                        interactive = true,
                        targetViewportFill = 0.54f,
                        viewAnglesTrigger = viewAnglesTrigger,
                        backgroundColor = ext.stageBackgroundGl,
                        modifier = Modifier.fillMaxSize()
                    )
                    Surface(
                        color = ext.cameraHudSurface,
                        shape = MaterialTheme.shapes.extraSmall,
                        modifier = Modifier.align(Alignment.TopStart).padding(8.dp)
                    ) {
                        Text(
                            text = if (showingObservedWrong) "Observed cube" else "3D Demo • ${animationSpeed.label}",
                            style = MaterialTheme.typography.labelSmall,
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                        )
                    }
                    Surface(
                        color = ext.cameraHudSurface,
                        shape = MaterialTheme.shapes.extraSmall,
                        modifier = Modifier
                            .align(Alignment.TopEnd)
                            .padding(8.dp)
                            .clickable(onClick = onToggleDemoExpanded)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.CloseFullscreen,
                            contentDescription = "Collapse 3D demo",
                            tint = cs.primary,
                            modifier = Modifier.padding(6.dp).size(16.dp)
                        )
                    }
                }
                Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                    TutorControlChip(Icons.Outlined.Replay, "Replay", false, onReplay, Modifier.weight(1f))
                    TutorControlChip(Icons.Outlined.Speed, animationSpeed.label, animationSpeed != AnimationSpeed.NORMAL, onCycleSpeed, Modifier.weight(1f))
                    TutorControlChip(if (demoPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause, if (demoPaused) "Play 3D" else "Pause 3D", demoPaused, onToggleDemoPaused, Modifier.weight(1f))
                    TutorControlChip(Icons.Outlined.RestartAlt, "Reset", false, onResetView, Modifier.weight(0.9f))
                }
            }
        }

        // Primary Elevated M3 Instruction Surface (Section 0.2 Reference: Notation | Plain English | 3D Preview)
        Surface(
            color = ext.cameraInstructionSurface,
            shape = MaterialTheme.shapes.large,
            border = BorderStroke(
                1.dp,
                if (isWarning) ext.warning.copy(alpha = 0.65f) else cs.outlineVariant.copy(alpha = 0.45f)
            ),
            modifier = Modifier
                .fillMaxWidth()
                .semantics {
                    liveRegion = LiveRegionMode.Polite
                    contentDescription = "Step ${instruction.stepNumber} of ${instruction.totalSteps}: ${instruction.primaryInstruction}, ${instruction.directionBadge.label}"
                }
        ) {
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .padding(horizontal = 12.dp, vertical = 12.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(12.dp)
            ) {
                // LEFT: Large Move Notation + compact direction indicator
                if (instruction.supplementaryNotation.isNotEmpty()) {
                    MoveNotationBadge(
                        notation = instruction.supplementaryNotation,
                        directionGlyph = instruction.directionBadge.glyph,
                        isWarning = isWarning,
                        isCompact = false
                    )
                }

                // MIDDLE: Plain-English Action + Target Color + Tappable Grip Anchor
                Column(
                    modifier = Modifier.weight(1f),
                    verticalArrangement = Arrangement.spacedBy(3.dp)
                ) {
                    Text(
                        text = instruction.primaryInstruction,
                        style = MaterialTheme.typography.titleMedium.copy(
                            fontWeight = FontWeight.SemiBold,
                            lineHeight = 21.sp
                        ),
                        color = if (isWarning) ext.warning else cs.onSurface,
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        instruction.targetCenterColor?.let { CubeColorDot(it, size = 9.dp) }
                        Text(
                            text = when {
                                instruction.isHalfTurn -> "180° • ${instruction.targetCenterColor?.displayName ?: ""} side"
                                instruction.directionBadge == com.cubeguide.app.model.DirectionBadge.COUNTERCLOCKWISE ->
                                    "CCW • ${instruction.targetCenterColor?.displayName ?: ""} side"
                                else ->
                                    "CW • ${instruction.targetCenterColor?.displayName ?: ""} side"
                            },
                            style = MaterialTheme.typography.bodySmall,
                            color = cs.onSurfaceVariant,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(5.dp),
                        modifier = Modifier
                            .clip(MaterialTheme.shapes.extraSmall)
                            .clickable(onClick = onOpenOrientationAssistant)
                            .padding(vertical = 2.dp)
                    ) {
                        CubeColorDot(instruction.expectedFrontColor, size = 8.dp)
                        Text(
                            text = "Front ${instruction.expectedFrontColor.displayName}",
                            style = MaterialTheme.typography.labelSmall,
                            color = cs.onSurfaceVariant,
                            maxLines = 1
                        )
                        Text("•", style = MaterialTheme.typography.labelSmall, color = ext.mutedText)
                        CubeColorDot(instruction.expectedTopColor, size = 8.dp)
                        Text(
                            text = "Top ${instruction.expectedTopColor.displayName}",
                            style = MaterialTheme.typography.labelSmall,
                            color = cs.onSurfaceVariant,
                            maxLines = 1
                        )
                    }
                }

                // RIGHT: Compact Live 3D Cube / Target-Face Preview (tapping expands demo drawer!)
                if (isLiveCameraAvailable && !demoExpanded) {
                    val previewSize = if (isCompactScreen) 72.dp else 84.dp
                    Box(
                        modifier = Modifier
                            .size(previewSize)
                            .clip(MaterialTheme.shapes.medium)
                            .background(cs.surfaceContainerLowest)
                            .border(
                                1.dp,
                                if (instruction.isHiddenBackFace) ext.warning.copy(alpha = 0.7f) else cs.outlineVariant.copy(alpha = 0.6f),
                                MaterialTheme.shapes.medium
                            )
                            .clickable(onClick = onToggleDemoExpanded)
                            .semantics { contentDescription = "Expand 3D demonstration" }
                    ) {
                        InteractiveCube3D(
                            cubeState = tutorCube,
                            animatedMove = tutorMove,
                            highlightTargetFace = tutorMove?.face,
                            isCorrectionMove = isWarning,
                            animationSpeed = animationSpeed,
                            oneShotDemo = false,
                            replayNonce = replayNonce,
                            animationPaused = demoPaused,
                            showColorblindGlyphs = showColorblindGlyphs,
                            interactive = false,
                            targetViewportFill = 0.56f,
                            viewAnglesTrigger = viewAnglesTrigger,
                            backgroundColor = ext.stageBackgroundGl,
                            modifier = Modifier.fillMaxSize()
                        )
                        Icon(
                            imageVector = Icons.Outlined.OpenInFull,
                            contentDescription = null,
                            tint = cs.primary.copy(alpha = 0.85f),
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(4.dp)
                                .size(12.dp)
                        )
                    }
                }
            }
        }

        // Three Hierarchically Distinct Movement Controls (Previous | Pause/Resume | Next)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp),
            verticalAlignment = Alignment.CenterVertically
        ) {
            OutlinedButton(
                onClick = onPrevious,
                enabled = state.currentStepIndex > 0,
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(
                    1.dp,
                    if (state.currentStepIndex > 0) cs.outlineVariant else cs.outlineVariant.copy(alpha = 0.35f)
                ),
                contentPadding = PaddingValues(horizontal = 10.dp),
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp)
                    .semantics { contentDescription = "Previous move" }
            ) {
                Icon(Icons.Outlined.SkipPrevious, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(4.dp))
                Text("Previous", style = MaterialTheme.typography.labelLarge, maxLines = 1)
            }

            FilledTonalButton(
                onClick = onTogglePause,
                shape = MaterialTheme.shapes.small,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = if (state.isPaused) ext.warningContainer else cs.surfaceContainerHigh,
                    contentColor = if (state.isPaused) ext.onWarningContainer else cs.onSurface
                ),
                contentPadding = PaddingValues(horizontal = 10.dp),
                modifier = Modifier
                    .weight(1f)
                    .height(50.dp)
                    .semantics { contentDescription = if (state.isPaused) "Resume guidance" else "Pause guidance" }
            ) {
                Icon(
                    imageVector = if (state.isPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                    contentDescription = null,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(4.dp))
                Text(if (state.isPaused) "Resume" else "Pause", style = MaterialTheme.typography.labelLarge, maxLines = 1)
            }

            val isFinalStep = state.currentStepIndex + 1 >= state.totalSteps
            Button(
                onClick = onNext,
                shape = MaterialTheme.shapes.medium,
                colors = ButtonDefaults.buttonColors(
                    containerColor = cs.primary,
                    contentColor = cs.onPrimary
                ),
                contentPadding = PaddingValues(horizontal = 12.dp),
                modifier = Modifier
                    .weight(1.25f)
                    .height(50.dp)
                    .semantics { contentDescription = if (isFinalStep) "Complete solve" else "Next move" }
            ) {
                Text(
                    text = if (isFinalStep) "Finish" else "Next",
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Bold),
                    maxLines = 1
                )
                Spacer(Modifier.width(4.dp))
                Icon(Icons.Outlined.SkipNext, contentDescription = null, modifier = Modifier.size(18.dp))
            }
        }

        // Compact Bottom Verification Status Row (Section 9 concise state messages)
        val verPhase = state.verification.phase
        val (statusDot, statusMsg) = when {
            state.isAdvancingStep -> ext.success to "Loading next move"
            state.lastVerifiedNotice != null -> ext.success to state.lastVerifiedNotice
            state.isPaused -> ext.warning to "Guidance paused — tap Resume to continue"
            !isLiveCameraAvailable -> ext.warning to "3D guide active — tap Next after each turn"
            verPhase == VerificationPhase.MOVE_COMPLETE_MANUAL ->
                ext.success to VerificationPhase.MOVE_COMPLETE_MANUAL.conciseStatusText
            verPhase == VerificationPhase.MOVE_COMPLETE_AUTO || state.verification.state == VerificationState.CONFIRMED ->
                ext.success to VerificationPhase.MOVE_COMPLETE_AUTO.conciseStatusText
            state.verification.state == VerificationState.WRONG_MOVE ->
                ext.warning to VerificationPhase.WRONG_MOVE_RETRY.conciseStatusText
            verPhase == VerificationPhase.NOT_OBSERVABLE || instruction.isHiddenBackFace ->
                ext.warning to VerificationPhase.NOT_OBSERVABLE.conciseStatusText
            !isTrackingLocked ||
                state.verification.state == VerificationState.TRACKING_LOST ||
                verPhase == VerificationPhase.REACQUIRING_ORIENTATION ->
                ext.mutedText to VerificationPhase.TRACKING_LOST.conciseStatusText
            state.verification.state == VerificationState.DESYNCHRONIZED ->
                ext.warning to VerificationPhase.DESYNCHRONIZED.conciseStatusText
            verPhase == VerificationPhase.MOVEMENT_DETECTED || verPhase == VerificationPhase.VERIFYING_EXPECTED_STATE ->
                cs.primary to verPhase.conciseStatusText
            else -> cs.primary to VerificationPhase.WAITING_FOR_MOVE.conciseStatusText
        }
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Box(
                modifier = Modifier
                    .size(7.dp)
                    .clip(CircleShape)
                    .background(statusDot)
            )
            Spacer(Modifier.width(7.dp))
            Text(
                text = statusMsg,
                style = MaterialTheme.typography.labelMedium,
                color = cs.onSurfaceVariant,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun OrientationAssistantPanel(
    guidance: OrientationGuidanceSnapshot,
    currentCube: CubeState,
    targetCube: CubeState,
    showColorblindGlyphs: Boolean,
    isLiveCameraAvailable: Boolean,
    isCompactScreen: Boolean,
    animationSpeed: AnimationSpeed,
    replayNonce: Int,
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>?,
    onReplay: () -> Unit,
    onCycleSpeed: () -> Unit,
    onDemoComplete: () -> Unit,
    onDismiss: () -> Unit,
    onConfirmStep: () -> Unit,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val activeStep = guidance.activeStep
    val stateColor = when (guidance.state) {
        OrientationGuidanceState.TARGET_ORIENTATION_REACHED,
        OrientationGuidanceState.ROTATION_CONFIRMED -> ext.success
        OrientationGuidanceState.WRONG_ORIENTATION,
        OrientationGuidanceState.TRACKING_LOST -> ext.warning
        else -> ext.wholeCubeTeal
    }

    Surface(
        color = cs.surfaceContainerHigh,
        border = BorderStroke(1.5.dp, ext.wholeCubeTeal.copy(alpha = 0.72f)),
        shape = CubeGuideCustomShapes.BottomDock,
        modifier = modifier
    ) {
        Column(
            modifier = Modifier
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 14.dp),
            verticalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = MaterialTheme.shapes.extraSmall,
                    color = ext.wholeCubeTealContainer
                ) {
                    Text(
                        text = "ROTATE ENTIRE CUBE",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = ext.onWholeCubeTealContainer,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                Surface(
                    shape = MaterialTheme.shapes.extraSmall,
                    color = cs.surfaceContainerHighest
                ) {
                    Text(
                        text = guidance.state.badgeLabel,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = stateColor,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                Spacer(Modifier.weight(1f))
                if (guidance.totalPlannedSteps > 0) {
                    Text(
                        text = "Turn ${guidance.currentStepNumber}/${guidance.totalPlannedSteps}",
                        style = MaterialTheme.typography.labelSmall,
                        color = cs.onSurfaceVariant
                    )
                }
                IconButton(onClick = onDismiss, modifier = Modifier.size(32.dp)) {
                    Icon(Icons.Outlined.Close, contentDescription = "Close position guide", tint = cs.onSurfaceVariant, modifier = Modifier.size(18.dp))
                }
            }

            Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
                Text(
                    text = activeStep?.shortTitle ?: guidance.holdingTargetReferenceLine,
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                    color = cs.onSurface
                )
                Text(
                    text = if (activeStep != null) {
                        "Rotate the whole cube 90° as one piece — do not twist any single layer."
                    } else {
                        guidance.statusMessage.ifBlank { "Match the target orientation below without twisting any layer." }
                    },
                    style = MaterialTheme.typography.bodySmall,
                    color = if (guidance.state == OrientationGuidanceState.WRONG_ORIENTATION) ext.warning else ext.wholeCubeTeal
                )
            }

            Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                OrientationAnchorChip("Facing you (Front)", guidance.targetFrontColor, cs.primary, Modifier.weight(1f))
                OrientationAnchorChip("On top (Up)", guidance.targetTopColor, ext.wholeCubeTeal, Modifier.weight(1f))
            }

            if (isLiveCameraAvailable) {
                val boxHeight = if (isCompactScreen) 132.dp else 156.dp
                if (activeStep != null) {
                    Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(boxHeight)
                                .clip(MaterialTheme.shapes.medium)
                                .background(cs.surfaceContainerLowest)
                                .border(1.dp, ext.wholeCubeTeal.copy(alpha = 0.7f), MaterialTheme.shapes.medium)
                        ) {
                            InteractiveCube3D(
                                cubeState = currentCube,
                                animatedMove = null,
                                animatedWholeCubeRotation = activeStep,
                                animationSpeed = animationSpeed,
                                oneShotDemo = false,
                                replayNonce = replayNonce,
                                animationPaused = false,
                                showColorblindGlyphs = showColorblindGlyphs,
                                interactive = true,
                                targetViewportFill = 0.48f,
                                viewAnglesTrigger = viewAnglesTrigger,
                                backgroundColor = ext.stageBackgroundGl,
                                onDemoAnimationComplete = onDemoComplete,
                                modifier = Modifier.fillMaxSize()
                            )
                            Surface(
                                color = ext.cameraHudSurface,
                                shape = MaterialTheme.shapes.extraSmall,
                                modifier = Modifier.align(Alignment.TopStart).padding(6.dp)
                            ) {
                                Text("CURRENT • 90°", style = MaterialTheme.typography.labelSmall, color = ext.wholeCubeTeal, modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp))
                            }
                        }

                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(boxHeight)
                                .clip(MaterialTheme.shapes.medium)
                                .background(cs.surfaceContainerLowest)
                                .border(1.dp, cs.primary.copy(alpha = 0.7f), MaterialTheme.shapes.medium)
                        ) {
                            InteractiveCube3D(
                                cubeState = targetCube,
                                highlightFrontAndTopCenters = true,
                                showColorblindGlyphs = showColorblindGlyphs,
                                interactive = false,
                                targetViewportFill = 0.54f,
                                viewAnglesTrigger = 1 to (UnifiedMoveInstruction.FRONT_FACING_YAW_DEG to UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG),
                                backgroundColor = ext.stageBackgroundGl,
                                modifier = Modifier.fillMaxSize()
                            )
                            Surface(
                                color = ext.cameraHudSurface,
                                shape = MaterialTheme.shapes.extraSmall,
                                modifier = Modifier.align(Alignment.TopStart).padding(6.dp)
                            ) {
                                Text("TARGET (FACE YOU)", style = MaterialTheme.typography.labelSmall, color = cs.primary, modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp))
                            }
                        }
                    }
                } else {
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(if (isCompactScreen) 140.dp else 172.dp)
                            .clip(MaterialTheme.shapes.medium)
                            .background(cs.surfaceContainerLowest)
                            .border(1.dp, cs.primary.copy(alpha = 0.65f), MaterialTheme.shapes.medium)
                    ) {
                        InteractiveCube3D(
                            cubeState = targetCube,
                            highlightFrontAndTopCenters = true,
                            showColorblindGlyphs = showColorblindGlyphs,
                            interactive = true,
                            targetViewportFill = 0.54f,
                            viewAnglesTrigger = 1 to (UnifiedMoveInstruction.FRONT_FACING_YAW_DEG to UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG),
                            backgroundColor = ext.stageBackgroundGl,
                            modifier = Modifier.fillMaxSize()
                        )
                        Surface(
                            color = ext.cameraHudSurface,
                            shape = MaterialTheme.shapes.extraSmall,
                            modifier = Modifier.align(Alignment.TopStart).padding(8.dp)
                        ) {
                            Text("TARGET ORIENTATION", style = MaterialTheme.typography.labelSmall, color = cs.primary, modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp))
                        }
                    }
                }
            }

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (activeStep != null) {
                    TutorControlChip(Icons.Outlined.Replay, "Replay", false, onReplay, Modifier.weight(0.75f), ext.wholeCubeTeal)
                    TutorControlChip(Icons.Outlined.Speed, animationSpeed.label, animationSpeed != AnimationSpeed.NORMAL, onCycleSpeed, Modifier.weight(0.85f), ext.wholeCubeTeal)
                }
                Button(
                    onClick = onConfirmStep,
                    shape = MaterialTheme.shapes.medium,
                    colors = ButtonDefaults.buttonColors(
                        containerColor = ext.wholeCubeTeal,
                        contentColor = ext.onWholeCubeTeal
                    ),
                    modifier = Modifier.weight(1.55f).height(48.dp)
                ) {
                    Icon(Icons.Outlined.CheckCircle, contentDescription = null, modifier = Modifier.size(18.dp))
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = when {
                            guidance.isReached -> "Continue"
                            activeStep != null -> "I rotated it"
                            else -> "Holding it"
                        },
                        style = MaterialTheme.typography.labelLarge,
                        maxLines = 1
                    )
                }
            }
        }
    }
}

@Composable
private fun OrientationAnchorChip(
    roleLabel: String,
    color: CubeColor,
    accentColor: Color,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        shape = MaterialTheme.shapes.small,
        color = cs.surfaceContainerLow,
        border = BorderStroke(1.dp, accentColor.copy(alpha = 0.45f)),
        modifier = modifier
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            Box(
                modifier = Modifier
                    .size(18.dp)
                    .clip(CubeGuideCustomShapes.StickerTile)
                    .background(Color(color.argbHex))
                    .border(1.dp, cs.outline.copy(alpha = 0.6f), CubeGuideCustomShapes.StickerTile)
            )
            Column {
                Text(roleLabel, style = MaterialTheme.typography.labelSmall, color = cs.onSurfaceVariant, maxLines = 1)
                Text("${color.displayName} center", style = MaterialTheme.typography.labelLarge, color = cs.onSurface, maxLines = 1)
            }
        }
    }
}

@Composable
private fun TutorControlChip(
    icon: ImageVector,
    label: String,
    active: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    accentColor: Color = MaterialTheme.colorScheme.primary
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        shape = MaterialTheme.shapes.small,
        color = if (active) accentColor.copy(alpha = 0.16f) else cs.surfaceContainerHigh,
        border = BorderStroke(1.dp, if (active) accentColor else cs.outlineVariant.copy(alpha = 0.6f)),
        modifier = modifier
            .height(40.dp)
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(icon, contentDescription = null, tint = if (active) accentColor else cs.onSurface, modifier = Modifier.size(15.dp))
            Spacer(Modifier.width(4.dp))
            Text(label, style = MaterialTheme.typography.labelSmall, color = if (active) accentColor else cs.onSurface, maxLines = 1, overflow = TextOverflow.Ellipsis)
        }
    }
}
