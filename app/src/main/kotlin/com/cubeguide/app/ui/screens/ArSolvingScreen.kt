package com.cubeguide.app.ui.screens

import android.Manifest
import android.content.pm.PackageManager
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
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CenterFocusStrong
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.CloseFullscreen
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.OpenInFull
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.Replay
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.outlined.SkipNext
import androidx.compose.material.icons.outlined.SkipPrevious
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.OrientationGuidanceSnapshot
import com.cubeguide.app.model.OrientationGuidanceState
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.render.ArArrowOverlayView
import com.cubeguide.app.render.CurvedArrowOverlayRenderer
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.ArSolvingUiState
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.camera.Camera2InteropHelper
import com.cubeguide.app.vision.camera.CameraHardwareProfile
import com.cubeguide.app.vision.color.CalibratedColorProfile
import com.cubeguide.app.vision.tracking.ArCubeTracker
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import com.cubeguide.app.vision.tracking.TrackedCubePose
import com.cubeguide.app.vision.tracking.TrackingStatus
import com.cubeguide.app.vision.tracking.VerificationState
import java.util.concurrent.Executors

private val WholeCubeEmerald = Color(0xFF2DD4BF)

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
    onOrientationDemoComplete: () -> Unit = {},
    onCycleAnimationSpeed: () -> Unit = {},
    onToggleDemoPaused: () -> Unit = {},
    onToggleDemoExpanded: () -> Unit = {},
    onDismissOrientationAssistant: () -> Unit = {}
) {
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

    // Responsive screen sizing for small / low-resolution displays vs tall modern phones
    val screenConfig = LocalConfiguration.current
    val isCompactScreen = screenConfig.screenHeightDp < 680 || screenConfig.screenWidthDp < 360

    // Interactive 3D instruction cube local triggers (speed/pause/expand live in state + local fallback)
    var localSpeedOverride by remember { mutableStateOf<AnimationSpeed?>(null) }
    var localDemoPaused by remember { mutableStateOf<Boolean?>(null) }
    var localDemoExpanded by remember { mutableStateOf<Boolean?>(null) }
    var compactDemoCollapsed by remember { mutableStateOf(false) }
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

    // Single Source of Truth instruction model shared by AR overlay, 3D tutor cube, and HUD
    val activeInstruction = remember(
        state.currentStepIndex,
        state.verification.activeOrientation.id,
        state.displayedViewMove,
        state.showWrongMoveCorrectionArrow,
        state.moves.size
    ) {
        state.activeInstruction
    }
    val orientationInstruction = remember(
        state.currentStepIndex,
        state.verification.activeOrientation.id,
        state.moves.size
    ) {
        state.orientationCorrectionInstruction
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

    val isTrackingLocked = state.trackingStatus == TrackingStatus.LOCKED_6DOF && !cameraUnavailable
    val isLiveCameraAvailable = hasCameraPermission && !cameraUnavailable

    // Automatically orient the 3D instruction cube to the clearest front-referenced viewing angle for each move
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

    LaunchedEffect(isTrackingLocked, state.isPaused, state.showOrientationAssistant) {
        if (!isTrackingLocked) {
            arOverlayRenderer.trackingLocked = false
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
    ) {
        // =========================================================================
        // LAYER 1: Live Full-Bleed CameraX Preview (1x lens, matched 16:9 streams)
        // =========================================================================
        if (isLiveCameraAvailable) {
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
                                        val pose = tracker.processFrame(
                                            image = imageProxy,
                                            rawIntrinsics = cameraIntrinsics,
                                            expectedState = st.currentCanonicalState,
                                            colorProfile = latestProfile,
                                            targetMove = st.currentCanonicalMove,
                                            targetIntervalMs = intervalMs,
                                            runtimeProfile = rProf
                                        )
                                        if (pose != null && !isDisposed) {
                                            arOverlayRenderer.updateTrackedPose(
                                                mvMat = pose.glModelViewMatrix,
                                                projMat = pose.glProjectionMatrix,
                                                locked = pose.status == TrackingStatus.LOCKED_6DOF && rProf.enableLiveArOverlay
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

            // =========================================================================
            // LAYER 2A: Live Tracked Cube Outline (rendered ONLY when 6-DoF is locked)
            // =========================================================================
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
                        state.showOrientationAssistant -> WholeCubeEmerald
                        state.showWrongMoveCorrectionArrow -> CubeGuideColors.WarningAmber
                        else -> CubeGuideColors.AccentCyan
                    }
                    drawPath(
                        path = path,
                        color = strokeColor.copy(alpha = 0.72f),
                        style = Stroke(
                            width = 2.5.dp.toPx(),
                            cap = StrokeCap.Round,
                            join = StrokeJoin.Round
                        )
                    )
                    for (pt in quadNorm) {
                        drawCircle(
                            color = strokeColor,
                            radius = 4.dp.toPx(),
                            center = Offset(pt.x * size.width, pt.y * size.height)
                        )
                    }
                }
            }

            // =========================================================================
            // LAYER 2B: Transparent OpenGL ES AR Target-Face Highlight + 3D Arrow
            // Never draw an occluded rear arrow on hidden Back moves or a wrong-layer
            // arrow when the user is holding a different orientation!
            // =========================================================================
            val showCameraFaceArrow = UnifiedMoveInstruction.shouldShowCameraFaceArrow(
                isTrackingLocked = isTrackingLocked,
                isHiddenBackFace = activeInstruction.isHiddenBackFace,
                activeOrientation = state.verification.activeOrientation,
                observedOrientation = state.lastObservedOrientation
            )
            if (runtimeProfile.enableLiveArOverlay) {
                ArArrowOverlayView(
                    renderer = arOverlayRenderer,
                    currentViewMove = if (state.showOrientationAssistant || !showCameraFaceArrow) null else activeInstruction.viewMove,
                    currentWholeCubeRotation = if (state.showOrientationAssistant) {
                        orientationGuidance.activeStep
                    } else {
                        null
                    },
                    isCorrectionMove = state.showWrongMoveCorrectionArrow,
                    isPaused = state.isPaused && !state.showOrientationAssistant,
                    graphicsPath = runtimeProfile.graphicsPath,
                    modifier = Modifier.fillMaxSize()
                )
            }
        } else {
            // Honest full-stage 3D synchronized stage when camera hardware/permission is absent
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = 104.dp, bottom = 260.dp),
                contentAlignment = Alignment.Center
            ) {
                InteractiveCube3D(
                    cubeState = if (state.showOrientationAssistant) currentOrientationCube else displayedTutorCube,
                    animatedMove = if (state.showOrientationAssistant) null else displayedTutorMove,
                    animatedWholeCubeRotation = if (state.showOrientationAssistant) {
                        orientationGuidance.activeStep
                    } else {
                        null
                    },
                    highlightTargetFace = if (state.showOrientationAssistant) null else displayedTutorMove?.face,
                    highlightFrontAndTopCenters = state.showOrientationAssistant,
                    isCorrectionMove = state.showWrongMoveCorrectionArrow,
                    animationSpeed = effectiveSpeed,
                    oneShotDemo = state.showOrientationAssistant,
                    replayNonce = replayNonce,
                    animationPaused = if (state.showOrientationAssistant) false else effectiveDemoPaused,
                    showColorblindGlyphs = preferences.colorblindSymbols,
                    viewAnglesTrigger = viewAnglesTrigger,
                    targetViewportFill = 0.58f,
                    onDemoAnimationComplete = if (state.showOrientationAssistant) onOrientationDemoComplete else null,
                    modifier = Modifier.fillMaxSize()
                )
            }
        }

        // =========================================================================
        // LAYER 3: Top Translucent Progress HUD + Status Strip + Recovery Banners
        // =========================================================================
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
        ) {
            Surface(
                color = CubeGuideColors.HudScrim,
                border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
                shape = RoundedCornerShape(bottomStart = 20.dp, bottomEnd = 20.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .statusBarsPadding()
                        .padding(horizontal = 12.dp, vertical = 8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        IconButton(
                            onClick = { showExitConfirm = true },
                            modifier = Modifier.size(40.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Outlined.Close,
                                contentDescription = "Exit solve",
                                tint = CubeGuideColors.TextPrimary
                            )
                        }

                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier.weight(1f)
                        ) {
                            val stepNum = state.currentStepIndex + 1
                            val stepText = if (state.totalSteps >= 10) {
                                "STEP %02d OF %02d".format(stepNum, state.totalSteps)
                            } else {
                                "STEP %02d OF %02d".format(stepNum, state.totalSteps.coerceAtLeast(1))
                            }
                            Text(
                                text = stepText,
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold),
                                color = CubeGuideColors.TextPrimary,
                                maxLines = 1,
                                softWrap = false
                            )
                            Text(
                                text = "${state.completedSteps} done • ${state.remainingSteps} left",
                                style = MaterialTheme.typography.labelSmall,
                                color = CubeGuideColors.TextMuted,
                                maxLines = 1,
                                softWrap = false
                            )
                            Spacer(Modifier.height(4.dp))
                            val progress = if (state.totalSteps > 0) {
                                (state.currentStepIndex.toFloat() / state.totalSteps.toFloat()).coerceIn(0f, 1f)
                            } else 1f
                            LinearProgressIndicator(
                                progress = { progress },
                                color = CubeGuideColors.AccentCyan,
                                trackColor = CubeGuideColors.Surface2,
                                modifier = Modifier
                                    .fillMaxWidth(0.86f)
                                    .height(4.dp)
                                    .clip(RoundedCornerShape(2.dp))
                            )
                        }

                        Row(verticalAlignment = Alignment.CenterVertically) {
                            IconButton(
                                onClick = onOpenOrientationAssistant,
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Outlined.ViewInAr,
                                    contentDescription = "How to hold cube",
                                    tint = if (state.showOrientationAssistant) WholeCubeEmerald else CubeGuideColors.AccentCyan
                                )
                            }
                            IconButton(
                                onClick = {
                                    tracker.reset()
                                    onRecalibrate()
                                },
                                modifier = Modifier.size(40.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Outlined.CenterFocusStrong,
                                    contentDescription = "Recalibrate tracking",
                                    tint = CubeGuideColors.TextPrimary
                                )
                            }
                            TextButton(
                                onClick = onRescan,
                                contentPadding = PaddingValues(horizontal = 6.dp, vertical = 2.dp)
                            ) {
                                Text("Rescan", color = CubeGuideColors.TextSecondary, style = MaterialTheme.typography.labelMedium)
                            }
                        }
                    }

                    // Single-line honest tracking + orientation status bar
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 8.dp, vertical = 2.dp)
                            .clickable(onClick = onOpenOrientationAssistant),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val (dotColor, statusText) = when {
                            state.lastVerifiedNotice != null ->
                                CubeGuideColors.SuccessGreen to state.lastVerifiedNotice
                            !isLiveCameraAvailable ->
                                CubeGuideColors.WarningAmber to "3D Guide Active — Camera Unavailable"
                            !runtimeProfile.enableLiveArOverlay ->
                                WholeCubeEmerald to (runtimeProfile.reducedCapabilityNotice ?: "3D Cube Guidance Active")
                            state.showOrientationAssistant ->
                                WholeCubeEmerald to "Step-by-Step Positioning — ${orientationGuidance.state.badgeLabel}"
                            state.verification.state == VerificationState.WRONG_MOVE ->
                                CubeGuideColors.WarningAmber to "Wrong Turn Detected — Paused for Recovery"
                            state.verification.state == VerificationState.DESYNCHRONIZED ->
                                CubeGuideColors.WarningAmber to "Orientation Uncertain — Tap to Position Cube"
                            activeInstruction.isHiddenBackFace ->
                                CubeGuideColors.WarningAmber to "Back face — follow 3D, tap Next"
                            isTrackingLocked &&
                                state.lastOrientationMatchScore >= 8 &&
                                state.verification.state != VerificationState.DESYNCHRONIZED ->
                                CubeGuideColors.SuccessGreen to "AR Locked • Orientation Matched"
                            isTrackingLocked ->
                                CubeGuideColors.WarningAmber to "AR Locked — Adjust Cube Alignment"
                            else ->
                                CubeGuideColors.AccentCyan to "Manual check active — use 3D guide & tap Next"
                        }
                        Row(
                            verticalAlignment = Alignment.CenterVertically,
                            modifier = Modifier.weight(1f)
                        ) {
                            Box(
                                modifier = Modifier
                                    .size(8.dp)
                                    .clip(CircleShape)
                                    .background(dotColor)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(
                                text = statusText,
                                style = MaterialTheme.typography.labelMedium,
                                color = CubeGuideColors.TextSecondary,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                        Spacer(Modifier.width(8.dp))
                        Text(
                            text = formatDurationCompact(state.elapsedMs),
                            style = MaterialTheme.typography.labelMedium,
                            color = CubeGuideColors.TextMuted,
                            maxLines = 1,
                            softWrap = false
                        )
                    }
                }
            }

            if (thermalState.advisoryMessage != null) {
                Surface(
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.dp, CubeGuideColors.WarningAmber.copy(alpha = 0.6f)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = thermalState.advisoryMessage,
                        style = MaterialTheme.typography.bodySmall,
                        color = CubeGuideColors.WarningAmber,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 6.dp)
                    )
                }
            }

            // Wrong-Move / Desync Recovery Banner (pauses auto-advance, compares Observed vs Expected)
            val verState = state.verification.state
            AnimatedVisibility(
                visible = !state.showOrientationAssistant &&
                    (verState == VerificationState.WRONG_MOVE || verState == VerificationState.DESYNCHRONIZED)
            ) {
                Surface(
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.5.dp, CubeGuideColors.WarningAmber),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 14.dp, vertical = 6.dp)
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Row(verticalAlignment = Alignment.CenterVertically) {
                            Icon(
                                imageVector = Icons.Outlined.WarningAmber,
                                contentDescription = null,
                                tint = CubeGuideColors.WarningAmber,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(8.dp))
                            Text(
                                text = state.verification.userMessage.ifBlank {
                                    if (verState == VerificationState.WRONG_MOVE) {
                                        "Wrong turn detected — solve paused"
                                    } else {
                                        "Cube orientation doesn't match this step"
                                    }
                                },
                                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                                color = CubeGuideColors.TextPrimary
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                        Row(
                            horizontalArrangement = Arrangement.spacedBy(8.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            if (verState == VerificationState.WRONG_MOVE && state.verification.undoCorrectionMove != null) {
                                OutlinedButton(
                                    onClick = onShowUndoArrow,
                                    border = BorderStroke(1.dp, CubeGuideColors.WarningAmber),
                                    shape = RoundedCornerShape(18.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                                ) {
                                    Text(
                                        "Undo (${state.verification.undoCorrectionMove.notation})",
                                        color = CubeGuideColors.WarningAmber,
                                        style = MaterialTheme.typography.labelMedium
                                    )
                                }
                                Button(
                                    onClick = onReplanWrongMove,
                                    enabled = !state.isReplanning,
                                    shape = RoundedCornerShape(18.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = CubeGuideColors.AccentCyan,
                                        contentColor = CubeGuideColors.AccentCyanInk
                                    )
                                ) {
                                    Text(
                                        if (state.isReplanning) "Replanning..." else "Replan Now",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold)
                                    )
                                }
                                if (rotatedObservedWrongCube != null) {
                                    OutlinedButton(
                                        onClick = onToggleObservedWrongCube,
                                        border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                                        shape = RoundedCornerShape(18.dp),
                                        contentPadding = PaddingValues(horizontal = 10.dp, vertical = 6.dp)
                                    ) {
                                        Text(
                                            if (showingObservedWrong) "Expected 3D" else "Observed 3D",
                                            color = CubeGuideColors.TextPrimary,
                                            style = MaterialTheme.typography.labelMedium
                                        )
                                    }
                                }
                            } else {
                                Button(
                                    onClick = onOpenOrientationAssistant,
                                    shape = RoundedCornerShape(18.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = WholeCubeEmerald,
                                        contentColor = CubeGuideColors.AccentCyanInk
                                    )
                                ) {
                                    Text(
                                        "Position Cube",
                                        style = MaterialTheme.typography.labelMedium.copy(fontWeight = FontWeight.SemiBold)
                                    )
                                }
                                OutlinedButton(
                                    onClick = onPrevious,
                                    border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                                    shape = RoundedCornerShape(18.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                                ) {
                                    Text("Step Back", color = CubeGuideColors.TextPrimary, style = MaterialTheme.typography.labelMedium)
                                }
                                OutlinedButton(
                                    onClick = {
                                        tracker.reset()
                                        onRecalibrate()
                                    },
                                    border = BorderStroke(1.dp, CubeGuideColors.AccentCyan),
                                    shape = RoundedCornerShape(18.dp),
                                    contentPadding = PaddingValues(horizontal = 12.dp, vertical = 6.dp)
                                ) {
                                    Text("Resync", color = CubeGuideColors.AccentCyan, style = MaterialTheme.typography.labelMedium)
                                }
                            }
                        }
                    }
                }
            }
            // Minimal single-line camera text ONLY when the cube needs to be turned around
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
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(
                        1.dp,
                        if (activeInstruction.isHiddenBackFace) CubeGuideColors.WarningAmber.copy(alpha = 0.75f)
                        else WholeCubeEmerald.copy(alpha = 0.75f)
                    ),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .align(Alignment.CenterHorizontally)
                        .padding(horizontal = 16.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = turnAroundText,
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = if (activeInstruction.isHiddenBackFace) CubeGuideColors.WarningAmber else WholeCubeEmerald,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                    )
                }
            }
        }

        // =========================================================================
        // LAYER 4: Bottom Beginner Visual Tutor Panel OR Step-by-Step Orientation Sheet
        // (GLTextureView composes cleanly inside rounded containers — even side-by-side!)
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
            BeginnerTutorBottomPanel(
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
                compactDemoCollapsed = compactDemoCollapsed,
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
                onToggleCompactCollapsed = { compactDemoCollapsed = !compactDemoCollapsed },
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
                onRestartSolve = onRestartSolve,
                modifier = Modifier
                    .fillMaxWidth()
                    .align(Alignment.BottomCenter)
            )
        }
    }

    if (showExitConfirm) {
        AlertDialog(
            onDismissRequest = { showExitConfirm = false },
            containerColor = CubeGuideColors.Surface1,
            title = { Text("Leave active solve?", color = CubeGuideColors.TextPrimary) },
            text = {
                Text(
                    "You are on step ${state.currentStepIndex + 1} of ${state.totalSteps}. Leaving now will end this guidance session.",
                    color = CubeGuideColors.TextSecondary
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        showExitConfirm = false
                        onExit()
                    },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = CubeGuideColors.DestructiveFill,
                        contentColor = CubeGuideColors.TextPrimary
                    )
                ) {
                    Text("Leave")
                }
            },
            dismissButton = {
                TextButton(onClick = { showExitConfirm = false }) {
                    Text("Stay", color = CubeGuideColors.AccentCyan)
                }
            }
        )
    }
}

@Composable
private fun BeginnerTutorBottomPanel(
    state: ArSolvingUiState,
    instruction: UnifiedMoveInstruction,
    tutorCube: com.cubeguide.app.model.CubeState,
    tutorMove: com.cubeguide.app.model.CubeMove?,
    showingObservedWrong: Boolean,
    isLiveCameraAvailable: Boolean,
    isCompactScreen: Boolean,
    isTrackingLocked: Boolean,
    showColorblindGlyphs: Boolean,
    animationSpeed: AnimationSpeed,
    demoPaused: Boolean,
    demoExpanded: Boolean,
    compactDemoCollapsed: Boolean,
    replayNonce: Int,
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>?,
    onReplay: () -> Unit,
    onCycleSpeed: () -> Unit,
    onToggleDemoPaused: () -> Unit,
    onToggleDemoExpanded: () -> Unit,
    onToggleCompactCollapsed: () -> Unit,
    onResetView: () -> Unit,
    onOpenOrientationAssistant: () -> Unit,
    onPrevious: () -> Unit,
    onTogglePause: () -> Unit,
    onNext: () -> Unit,
    onRestartSolve: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        color = CubeGuideColors.HudScrim,
        border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp)
        ) {
            // Action Category + Explicit Direction Badge Row (never rely on arrow shape alone!)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                val accent = if (state.showWrongMoveCorrectionArrow) {
                    CubeGuideColors.WarningAmber
                } else {
                    CubeGuideColors.AccentCyan
                }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = accent.copy(alpha = 0.16f),
                    border = BorderStroke(1.dp, accent.copy(alpha = 0.55f))
                ) {
                    Text(
                        text = instruction.actionCategoryLabel,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = accent,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = CubeGuideColors.Surface2,
                    border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive.copy(alpha = 0.65f))
                ) {
                    Text(
                        text = "${instruction.directionBadge.glyph} ${instruction.directionBadge.label}",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = CubeGuideColors.TextPrimary,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                Spacer(Modifier.weight(1f))
                if (isCompactScreen && isLiveCameraAvailable) {
                    Surface(
                        shape = RoundedCornerShape(8.dp),
                        color = CubeGuideColors.Surface2,
                        modifier = Modifier.clickable(onClick = onToggleCompactCollapsed)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 7.dp, vertical = 3.dp),
                            verticalAlignment = Alignment.CenterVertically
                        ) {
                            Icon(
                                imageVector = if (compactDemoCollapsed) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                                contentDescription = if (compactDemoCollapsed) "Show 3D guide" else "Hide 3D guide",
                                tint = CubeGuideColors.AccentCyan,
                                modifier = Modifier.size(14.dp)
                            )
                            Spacer(Modifier.width(2.dp))
                            Text(
                                text = if (compactDemoCollapsed) "3D Guide" else "Compact",
                                style = MaterialTheme.typography.labelSmall,
                                color = CubeGuideColors.AccentCyan
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(6.dp))

            // Level 1: Primary Plain-Language Action + Level 3: Small Secondary Notation Badge
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics {
                        liveRegion = LiveRegionMode.Polite
                        contentDescription = "Step ${instruction.stepNumber} of ${instruction.totalSteps}: ${instruction.primaryInstruction}, ${instruction.directionBadge.label}"
                    },
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Column(modifier = Modifier.weight(1f)) {
                    Text(
                        text = instruction.primaryInstruction,
                        style = MaterialTheme.typography.titleLarge.copy(
                            fontWeight = FontWeight.SemiBold,
                            lineHeight = 25.sp
                        ),
                        color = if (state.showWrongMoveCorrectionArrow) {
                            CubeGuideColors.WarningAmber
                        } else {
                            CubeGuideColors.TextPrimary
                        },
                        maxLines = 2,
                        overflow = TextOverflow.Ellipsis
                    )
                    Spacer(Modifier.height(3.dp))
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        if (instruction.targetCenterColor != null) {
                            ColorSwatchDot(instruction.targetCenterColor)
                        }
                        Text(
                            text = instruction.touchAndDirectionDetail,
                            style = MaterialTheme.typography.bodySmall,
                            color = CubeGuideColors.TextSecondary,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }

                // Level 3: Supplementary compact notation badge with mini direction glyph (never primary!)
                if (instruction.supplementaryNotation.isNotEmpty()) {
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = CubeGuideColors.Surface2,
                            border = BorderStroke(
                                1.dp,
                                if (state.showWrongMoveCorrectionArrow) {
                                    CubeGuideColors.WarningAmber.copy(alpha = 0.7f)
                                } else {
                                    CubeGuideColors.BorderInteractive
                                }
                            )
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Text(
                                    text = instruction.supplementaryNotation,
                                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                                    color = if (state.showWrongMoveCorrectionArrow) {
                                        CubeGuideColors.WarningAmber
                                    } else {
                                        CubeGuideColors.AccentCyan
                                    }
                                )
                                Text(
                                    text = instruction.directionBadge.glyph,
                                    style = MaterialTheme.typography.labelMedium,
                                    color = CubeGuideColors.TextSecondary
                                )
                            }
                        }
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            // Holding orientation quick reference bar (tappable to open Step-by-Step Orientation Assistant)
            val observedOri = state.lastObservedOrientation
            val isGripAligned = observedOri == null || observedOri.id == state.verification.activeOrientation.id
            val isStepAligned = isTrackingLocked &&
                isGripAligned &&
                !instruction.isHiddenBackFace &&
                state.lastOrientationMatchScore >= 8 &&
                state.verification.state != VerificationState.DESYNCHRONIZED &&
                state.verification.state != VerificationState.WRONG_MOVE
            val badgeLabel = when {
                instruction.isHiddenBackFace -> "Tap Next"
                !isGripAligned && isTrackingLocked -> "Rotated"
                isStepAligned -> "Matched"
                state.verification.state == VerificationState.DESYNCHRONIZED -> "Check grip"
                isTrackingLocked -> "Checking..."
                else -> "Position guide"
            }
            val badgeColor = when {
                instruction.isHiddenBackFace -> CubeGuideColors.WarningAmber
                !isGripAligned && isTrackingLocked -> WholeCubeEmerald
                isStepAligned -> CubeGuideColors.SuccessGreen
                state.verification.state == VerificationState.DESYNCHRONIZED -> CubeGuideColors.WarningAmber
                isTrackingLocked -> CubeGuideColors.AccentCyan
                else -> WholeCubeEmerald
            }
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(
                    1.dp,
                    when {
                        instruction.isHiddenBackFace -> CubeGuideColors.WarningAmber.copy(alpha = 0.50f)
                        isStepAligned -> CubeGuideColors.SuccessGreen.copy(alpha = 0.40f)
                        state.verification.state == VerificationState.DESYNCHRONIZED -> CubeGuideColors.WarningAmber.copy(alpha = 0.45f)
                        else -> CubeGuideColors.BorderSubtle
                    }
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .clickable(onClick = onOpenOrientationAssistant)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Row(
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(6.dp),
                        modifier = Modifier.weight(1f)
                    ) {
                        ColorSwatchDot(instruction.expectedFrontColor)
                        Text(
                            text = "Front: ${instruction.expectedFrontColor.displayName}",
                            style = MaterialTheme.typography.labelMedium,
                            color = CubeGuideColors.TextPrimary,
                            maxLines = 1
                        )
                        Text("•", color = CubeGuideColors.TextMuted)
                        ColorSwatchDot(instruction.expectedTopColor)
                        Text(
                            text = "Top: ${instruction.expectedTopColor.displayName}",
                            style = MaterialTheme.typography.labelMedium,
                            color = CubeGuideColors.TextPrimary,
                            maxLines = 1
                        )
                    }
                    Text(
                        text = badgeLabel,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = badgeColor
                    )
                }
            }

            Spacer(Modifier.height(if (isCompactScreen) 6.dp else 10.dp))

            // Dedicated Persistent Interactive 3D Instruction Cube (GLTextureView — crisp rounded clipping!)
            if (isLiveCameraAvailable && (!isCompactScreen || !compactDemoCollapsed)) {
                val borderColor = when {
                    showingObservedWrong -> CubeGuideColors.WarningAmber
                    instruction.isHiddenBackFace -> CubeGuideColors.WarningAmber.copy(alpha = 0.75f)
                    else -> CubeGuideColors.AccentCyan.copy(alpha = 0.60f)
                }

                if (demoExpanded) {
                    // Expanded full-width 3D demonstration stage for close inspection
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(if (isCompactScreen) 184.dp else 230.dp)
                            .clip(RoundedCornerShape(18.dp))
                            .background(CubeGuideColors.Surface1)
                            .border(1.4.dp, borderColor, RoundedCornerShape(18.dp))
                    ) {
                        InteractiveCube3D(
                            cubeState = tutorCube,
                            animatedMove = tutorMove,
                            highlightTargetFace = tutorMove?.face,
                            isCorrectionMove = state.showWrongMoveCorrectionArrow,
                            animationSpeed = animationSpeed,
                            oneShotDemo = false,
                            replayNonce = replayNonce,
                            animationPaused = demoPaused,
                            showColorblindGlyphs = showColorblindGlyphs,
                            interactive = true,
                            targetViewportFill = 0.54f,
                            viewAnglesTrigger = viewAnglesTrigger,
                            backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                            modifier = Modifier.fillMaxSize()
                        )

                        Surface(
                            color = CubeGuideColors.BgBase.copy(alpha = 0.84f),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(8.dp)
                        ) {
                            Text(
                                text = when {
                                    showingObservedWrong -> "Observed Cube"
                                    instruction.isHiddenBackFace -> "Back View (${instruction.targetCenterColor?.displayName ?: "Back"})"
                                    demoPaused -> "3D Demo • Paused"
                                    else -> "3D Demo • ${animationSpeed.label}"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = if (showingObservedWrong || instruction.isHiddenBackFace) CubeGuideColors.WarningAmber else CubeGuideColors.TextSecondary,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                            )
                        }

                        Surface(
                            color = CubeGuideColors.BgBase.copy(alpha = 0.86f),
                            shape = RoundedCornerShape(10.dp),
                            border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                            modifier = Modifier
                                .align(Alignment.TopEnd)
                                .padding(8.dp)
                                .clickable(onClick = onToggleDemoExpanded)
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.spacedBy(4.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Outlined.CloseFullscreen,
                                    contentDescription = "Collapse 3D demo",
                                    tint = CubeGuideColors.AccentCyan,
                                    modifier = Modifier.size(14.dp)
                                )
                                Text("Compact", style = MaterialTheme.typography.labelSmall, color = CubeGuideColors.TextPrimary)
                            }
                        }
                    }

                    Spacer(Modifier.height(8.dp))

                    // Full 3D Controls Strip in Expanded Mode
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(6.dp)
                    ) {
                        TutorControlChip(
                            icon = Icons.Outlined.Replay,
                            label = "Replay",
                            active = false,
                            onClick = onReplay,
                            modifier = Modifier.weight(1f)
                        )
                        TutorControlChip(
                            icon = Icons.Outlined.Speed,
                            label = animationSpeed.label,
                            active = animationSpeed != AnimationSpeed.NORMAL,
                            onClick = onCycleSpeed,
                            modifier = Modifier.weight(1.1f)
                        )
                        TutorControlChip(
                            icon = if (demoPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                            label = if (demoPaused) "Play" else "Pause",
                            active = demoPaused,
                            onClick = onToggleDemoPaused,
                            modifier = Modifier.weight(1f)
                        )
                        TutorControlChip(
                            icon = Icons.Outlined.RestartAlt,
                            label = "Reset",
                            active = false,
                            onClick = onResetView,
                            modifier = Modifier.weight(0.9f)
                        )
                    }
                } else {
                    val cubeBoxW = if (isCompactScreen) 124.dp else 152.dp
                    val cubeBoxH = if (isCompactScreen) 114.dp else 140.dp
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(if (isCompactScreen) 8.dp else 12.dp),
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Box(
                            modifier = Modifier
                                .width(cubeBoxW)
                                .height(cubeBoxH)
                                .clip(RoundedCornerShape(16.dp))
                                .background(CubeGuideColors.Surface1)
                                .border(1.3.dp, borderColor, RoundedCornerShape(16.dp))
                        ) {
                            InteractiveCube3D(
                                cubeState = tutorCube,
                                animatedMove = tutorMove,
                                highlightTargetFace = tutorMove?.face,
                                isCorrectionMove = state.showWrongMoveCorrectionArrow,
                                animationSpeed = animationSpeed,
                                oneShotDemo = false,
                                replayNonce = replayNonce,
                                animationPaused = demoPaused,
                                showColorblindGlyphs = showColorblindGlyphs,
                                interactive = true,
                                targetViewportFill = 0.50f,
                                viewAnglesTrigger = viewAnglesTrigger,
                                backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                                modifier = Modifier.fillMaxSize()
                            )

                            Surface(
                                color = CubeGuideColors.BgBase.copy(alpha = 0.82f),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(6.dp)
                            ) {
                                Text(
                                    text = when {
                                        showingObservedWrong -> "Observed"
                                        instruction.isHiddenBackFace -> "Back (${instruction.targetCenterColor?.displayName ?: "B"})"
                                        demoPaused -> "Paused"
                                        animationSpeed != AnimationSpeed.NORMAL -> "3D • ${animationSpeed.shortBadge}"
                                        else -> "3D Demo"
                                    },
                                    style = MaterialTheme.typography.labelSmall,
                                    color = if (showingObservedWrong || instruction.isHiddenBackFace) CubeGuideColors.WarningAmber else CubeGuideColors.TextSecondary,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }

                            // Expand button directly on top-right corner of 3D cube
                            Surface(
                                color = CubeGuideColors.BgBase.copy(alpha = 0.82f),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier
                                    .align(Alignment.TopEnd)
                                    .padding(6.dp)
                                    .clickable(onClick = onToggleDemoExpanded)
                                    .semantics { contentDescription = "Expand 3D demonstration" }
                            ) {
                                Icon(
                                    imageVector = Icons.Outlined.OpenInFull,
                                    contentDescription = null,
                                    tint = CubeGuideColors.AccentCyan,
                                    modifier = Modifier.padding(5.dp).size(14.dp)
                                )
                            }
                        }

                        // Beginner 3D Demonstration Controls (all 6 interactive controls!)
                        Column(
                            modifier = Modifier.weight(1f),
                            verticalArrangement = Arrangement.spacedBy(6.dp)
                        ) {
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                TutorControlChip(
                                    icon = Icons.Outlined.Replay,
                                    label = "Replay",
                                    active = false,
                                    onClick = onReplay,
                                    modifier = Modifier.weight(1f)
                                )
                                TutorControlChip(
                                    icon = Icons.Outlined.Speed,
                                    label = animationSpeed.label,
                                    active = animationSpeed != AnimationSpeed.NORMAL,
                                    onClick = onCycleSpeed,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                TutorControlChip(
                                    icon = if (demoPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                                    label = if (demoPaused) "Play 3D" else "Pause 3D",
                                    active = demoPaused,
                                    onClick = onToggleDemoPaused,
                                    modifier = Modifier.weight(1f)
                                )
                                TutorControlChip(
                                    icon = Icons.Outlined.RestartAlt,
                                    label = "Reset",
                                    active = false,
                                    onClick = onResetView,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                            Row(
                                modifier = Modifier.fillMaxWidth(),
                                horizontalArrangement = Arrangement.spacedBy(6.dp)
                            ) {
                                TutorControlChip(
                                    icon = Icons.Outlined.OpenInFull,
                                    label = "Expand",
                                    active = false,
                                    onClick = onToggleDemoExpanded,
                                    modifier = Modifier.weight(1f)
                                )
                                TutorControlChip(
                                    icon = Icons.Outlined.ViewInAr,
                                    label = "Position",
                                    active = false,
                                    accentColor = WholeCubeEmerald,
                                    onClick = onOpenOrientationAssistant,
                                    modifier = Modifier.weight(1f)
                                )
                            }
                        }
                    }
                }
            } else if (!isLiveCameraAvailable) {
                // Camera-less 3D stage controls row
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    TutorControlChip(
                        icon = Icons.Outlined.Replay,
                        label = "Replay",
                        active = false,
                        onClick = onReplay,
                        modifier = Modifier.weight(1f)
                    )
                    TutorControlChip(
                        icon = Icons.Outlined.Speed,
                        label = animationSpeed.label,
                        active = animationSpeed != AnimationSpeed.NORMAL,
                        onClick = onCycleSpeed,
                        modifier = Modifier.weight(1f)
                    )
                    TutorControlChip(
                        icon = if (demoPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                        label = if (demoPaused) "Play" else "Pause",
                        active = demoPaused,
                        onClick = onToggleDemoPaused,
                        modifier = Modifier.weight(1f)
                    )
                    TutorControlChip(
                        icon = Icons.Outlined.RestartAlt,
                        label = "Reset",
                        active = false,
                        onClick = onResetView,
                        modifier = Modifier.weight(0.9f)
                    )
                }
            }

            // Pause Action Row (safe access to Restart Solve)
            AnimatedVisibility(visible = state.isPaused) {
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(top = 8.dp),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    OutlinedButton(
                        onClick = onRestartSolve,
                        shape = RoundedCornerShape(18.dp),
                        border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                        modifier = Modifier.weight(1f).height(40.dp)
                    ) {
                        Icon(
                            Icons.Outlined.Refresh,
                            contentDescription = null,
                            tint = CubeGuideColors.TextPrimary,
                            modifier = Modifier.size(16.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Restart Solve", color = CubeGuideColors.TextPrimary, style = MaterialTheme.typography.labelLarge)
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            // Thumb-Zone Transport Bar: Previous | Replay | Pause | Next/Finish
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(26.dp),
                    color = CubeGuideColors.Surface2,
                    border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                    modifier = Modifier
                        .weight(0.9f)
                        .height(52.dp)
                        .clickable(enabled = state.currentStepIndex > 0, onClick = onPrevious)
                        .semantics { contentDescription = "Previous move" }
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Outlined.SkipPrevious,
                            contentDescription = null,
                            tint = if (state.currentStepIndex > 0) CubeGuideColors.TextPrimary else CubeGuideColors.TextMuted,
                            modifier = Modifier.size(24.dp)
                        )
                    }
                }

                Surface(
                    shape = RoundedCornerShape(26.dp),
                    color = CubeGuideColors.Surface2,
                    border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                    modifier = Modifier
                        .weight(0.9f)
                        .height(52.dp)
                        .clickable(onClick = onReplay)
                        .semantics { contentDescription = "Replay animation" }
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = Icons.Outlined.Replay,
                            contentDescription = null,
                            tint = CubeGuideColors.TextPrimary,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                }

                Surface(
                    shape = RoundedCornerShape(26.dp),
                    color = if (state.isPaused) CubeGuideColors.WarningAmber.copy(alpha = 0.2f) else CubeGuideColors.Surface2,
                    border = BorderStroke(
                        1.dp,
                        if (state.isPaused) CubeGuideColors.WarningAmber else CubeGuideColors.BorderSubtle
                    ),
                    modifier = Modifier
                        .weight(0.9f)
                        .height(52.dp)
                        .clickable(onClick = onTogglePause)
                        .semantics { contentDescription = if (state.isPaused) "Resume guidance" else "Pause guidance" }
                ) {
                    Box(contentAlignment = Alignment.Center) {
                        Icon(
                            imageVector = if (state.isPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                            contentDescription = null,
                            tint = if (state.isPaused) CubeGuideColors.WarningAmber else CubeGuideColors.TextPrimary,
                            modifier = Modifier.size(24.dp)
                        )
                    }
                }

                Button(
                    onClick = onNext,
                    shape = RoundedCornerShape(26.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = CubeGuideColors.AccentCyan,
                        contentColor = CubeGuideColors.AccentCyanInk
                    ),
                    modifier = Modifier
                        .weight(1.7f)
                        .height(52.dp)
                        .semantics {
                            contentDescription = if (state.currentStepIndex + 1 >= state.totalSteps) "Complete solve" else "Next move"
                        }
                ) {
                    Text(
                        text = if (state.currentStepIndex + 1 >= state.totalSteps) "Finish" else "Next",
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                    )
                    Spacer(Modifier.width(4.dp))
                    Icon(
                        imageVector = Icons.Outlined.SkipNext,
                        contentDescription = null,
                        modifier = Modifier.size(20.dp)
                    )
                }
            }
        }
    }
}

@Composable
private fun OrientationAssistantPanel(
    guidance: OrientationGuidanceSnapshot,
    currentCube: com.cubeguide.app.model.CubeState,
    targetCube: com.cubeguide.app.model.CubeState,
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
    val activeStep = guidance.activeStep
    val stateColor = when (guidance.state) {
        OrientationGuidanceState.TARGET_ORIENTATION_REACHED,
        OrientationGuidanceState.ROTATION_CONFIRMED -> CubeGuideColors.SuccessGreen
        OrientationGuidanceState.WRONG_ORIENTATION,
        OrientationGuidanceState.TRACKING_LOST -> CubeGuideColors.WarningAmber
        else -> WholeCubeEmerald
    }

    Surface(
        color = CubeGuideColors.HudScrim,
        border = BorderStroke(1.5.dp, WholeCubeEmerald.copy(alpha = 0.78f)),
        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier
                .navigationBarsPadding()
                .padding(horizontal = 16.dp, vertical = 12.dp)
        ) {
            // Top badge row: ROTATE ENTIRE CUBE + explicit Orientation State + Step Counter
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = WholeCubeEmerald.copy(alpha = 0.18f),
                    border = BorderStroke(1.dp, WholeCubeEmerald.copy(alpha = 0.70f))
                ) {
                    Text(
                        text = "⟳ ROTATE ENTIRE CUBE",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = WholeCubeEmerald,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                    )
                }
                Surface(
                    shape = RoundedCornerShape(8.dp),
                    color = stateColor.copy(alpha = 0.16f),
                    border = BorderStroke(1.dp, stateColor.copy(alpha = 0.60f))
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
                        text = "Turn ${guidance.currentStepNumber} of ${guidance.totalPlannedSteps}",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = CubeGuideColors.TextSecondary
                    )
                }
                IconButton(
                    onClick = onDismiss,
                    modifier = Modifier.size(28.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Close,
                        contentDescription = "Close position guide",
                        tint = CubeGuideColors.TextSecondary,
                        modifier = Modifier.size(18.dp)
                    )
                }
            }

            Spacer(Modifier.height(6.dp))

            // Explicit Single-Rotation Instruction (strictly ONE 90° rotation at a time!)
            Text(
                text = activeStep?.shortTitle ?: guidance.holdingTargetReferenceLine,
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                color = CubeGuideColors.TextPrimary
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = if (activeStep != null) {
                    "Turn the whole cube 90° as one piece — do not twist any single layer."
                } else {
                    guidance.statusMessage.ifBlank {
                        "Match the front-facing Target cube below without twisting any layer."
                    }
                },
                style = MaterialTheme.typography.bodySmall,
                color = if (guidance.state == OrientationGuidanceState.WRONG_ORIENTATION) {
                    CubeGuideColors.WarningAmber
                } else {
                    WholeCubeEmerald
                }
            )

            Spacer(Modifier.height(8.dp))

            // Highlighted Front & Top Center Color Anchors (actual scanned cube colors!)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp)
            ) {
                OrientationAnchorChip(
                    roleLabel = "Facing You (Front)",
                    color = guidance.targetFrontColor,
                    accentColor = CubeGuideColors.AccentCyan,
                    modifier = Modifier.weight(1f)
                )
                OrientationAnchorChip(
                    roleLabel = "On Top (Up)",
                    color = guidance.targetTopColor,
                    accentColor = WholeCubeEmerald,
                    modifier = Modifier.weight(1f)
                )
            }

            // Before-and-After 3D Visualization: CURRENT (Next Single 90° Action) + TARGET (Direct Front-Facing)
            if (isLiveCameraAvailable) {
                Spacer(Modifier.height(if (isCompactScreen) 8.dp else 10.dp))
                val boxHeight = if (isCompactScreen) 136.dp else 166.dp
                if (activeStep != null) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        // Left: CURRENT ORIENTATION animating strictly ONE 90° rotation and stopping
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(boxHeight)
                                .clip(RoundedCornerShape(16.dp))
                                .background(CubeGuideColors.Surface1)
                                .border(1.3.dp, WholeCubeEmerald.copy(alpha = 0.72f), RoundedCornerShape(16.dp))
                        ) {
                            InteractiveCube3D(
                                cubeState = currentCube,
                                animatedMove = null,
                                animatedWholeCubeRotation = activeStep,
                                highlightTargetFace = null,
                                highlightFrontAndTopCenters = false,
                                animationSpeed = animationSpeed,
                                oneShotDemo = false,
                                replayNonce = replayNonce,
                                animationPaused = false,
                                showColorblindGlyphs = showColorblindGlyphs,
                                interactive = true,
                                targetViewportFill = 0.48f,
                                viewAnglesTrigger = viewAnglesTrigger,
                                backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                                onDemoAnimationComplete = onDemoComplete,
                                modifier = Modifier.fillMaxSize()
                            )
                            Surface(
                                color = CubeGuideColors.BgBase.copy(alpha = 0.85f),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(6.dp)
                            ) {
                                Text(
                                    text = "CURRENT • NEXT 90°",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                    color = WholeCubeEmerald,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }
                        }

                        // Right: TARGET ORIENTATION facing user directly (yaw=0°, pitch=18°, completely stable!)
                        Box(
                            modifier = Modifier
                                .weight(1f)
                                .height(boxHeight)
                                .clip(RoundedCornerShape(16.dp))
                                .background(CubeGuideColors.Surface1)
                                .border(1.3.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.70f), RoundedCornerShape(16.dp))
                        ) {
                            InteractiveCube3D(
                                cubeState = targetCube,
                                animatedMove = null,
                                animatedWholeCubeRotation = null,
                                highlightTargetFace = null,
                                highlightFrontAndTopCenters = true,
                                showColorblindGlyphs = showColorblindGlyphs,
                                interactive = false,
                                targetViewportFill = 0.54f,
                                viewAnglesTrigger = 1 to (
                                    UnifiedMoveInstruction.FRONT_FACING_YAW_DEG to
                                        UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG
                                ),
                                backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                                modifier = Modifier.fillMaxSize()
                            )
                            Surface(
                                color = CubeGuideColors.BgBase.copy(alpha = 0.85f),
                                shape = RoundedCornerShape(8.dp),
                                modifier = Modifier
                                    .align(Alignment.TopStart)
                                    .padding(6.dp)
                            ) {
                                Text(
                                    text = "TARGET (FACE YOU)",
                                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                    color = CubeGuideColors.AccentCyan,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }
                        }
                    }
                } else {
                    // Single large direct front-facing TARGET ORIENTATION reference cube
                    Box(
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(if (isCompactScreen) 144.dp else 184.dp)
                            .clip(RoundedCornerShape(18.dp))
                            .background(CubeGuideColors.Surface1)
                            .border(1.3.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.65f), RoundedCornerShape(18.dp))
                    ) {
                        InteractiveCube3D(
                            cubeState = targetCube,
                            animatedMove = null,
                            animatedWholeCubeRotation = null,
                            highlightTargetFace = null,
                            highlightFrontAndTopCenters = true,
                            showColorblindGlyphs = showColorblindGlyphs,
                            interactive = true,
                            targetViewportFill = 0.54f,
                            viewAnglesTrigger = 1 to (
                                UnifiedMoveInstruction.FRONT_FACING_YAW_DEG to
                                    UnifiedMoveInstruction.FRONT_FACING_PITCH_DEG
                            ),
                            backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                            modifier = Modifier.fillMaxSize()
                        )
                        Surface(
                            color = CubeGuideColors.BgBase.copy(alpha = 0.86f),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(8.dp)
                        ) {
                            Text(
                                text = "TARGET ORIENTATION — FACING YOU",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                                color = CubeGuideColors.AccentCyan,
                                modifier = Modifier.padding(horizontal = 8.dp, vertical = 3.dp)
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
                if (activeStep != null) {
                    TutorControlChip(
                        icon = Icons.Outlined.Replay,
                        label = "Replay",
                        active = false,
                        accentColor = WholeCubeEmerald,
                        onClick = onReplay,
                        modifier = Modifier.weight(0.75f)
                    )
                    TutorControlChip(
                        icon = Icons.Outlined.Speed,
                        label = animationSpeed.label,
                        active = animationSpeed != AnimationSpeed.NORMAL,
                        accentColor = WholeCubeEmerald,
                        onClick = onCycleSpeed,
                        modifier = Modifier.weight(0.85f)
                    )
                }
                Button(
                    onClick = onConfirmStep,
                    shape = RoundedCornerShape(24.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = WholeCubeEmerald,
                        contentColor = CubeGuideColors.AccentCyanInk
                    ),
                    modifier = Modifier
                        .weight(1.55f)
                        .height(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.CheckCircle,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = when {
                            guidance.isReached -> "Continue Solving"
                            activeStep != null -> "I Did This 90° Turn"
                            else -> "I'm Holding It"
                        },
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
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
    Surface(
        shape = RoundedCornerShape(12.dp),
        color = CubeGuideColors.Surface1,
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
                    .clip(RoundedCornerShape(5.dp))
                    .background(Color(color.argbHex))
                    .border(1.dp, Color.White.copy(alpha = 0.6f), RoundedCornerShape(5.dp))
            )
            Column {
                Text(
                    text = roleLabel,
                    style = MaterialTheme.typography.labelSmall,
                    color = CubeGuideColors.TextSecondary,
                    maxLines = 1
                )
                Text(
                    text = "${color.displayName} center",
                    style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = CubeGuideColors.TextPrimary,
                    maxLines = 1
                )
            }
        }
    }
}

@Composable
private fun TutorControlChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    active: Boolean,
    onClick: () -> Unit,
    modifier: Modifier = Modifier,
    accentColor: Color = CubeGuideColors.AccentCyan
) {
    Surface(
        shape = RoundedCornerShape(14.dp),
        color = if (active) accentColor.copy(alpha = 0.18f) else CubeGuideColors.Surface2,
        border = BorderStroke(
            1.dp,
            if (active) accentColor else CubeGuideColors.BorderSubtle
        ),
        modifier = modifier
            .height(40.dp)
            .clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 8.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.Center
        ) {
            Icon(
                imageVector = icon,
                contentDescription = null,
                tint = if (active) accentColor else CubeGuideColors.TextPrimary,
                modifier = Modifier.size(16.dp)
            )
            Spacer(Modifier.width(5.dp))
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = if (active) accentColor else CubeGuideColors.TextPrimary,
                maxLines = 1,
                overflow = TextOverflow.Ellipsis
            )
        }
    }
}

@Composable
private fun ColorSwatchDot(color: CubeColor) {
    Box(
        modifier = Modifier
            .size(11.dp)
            .clip(CircleShape)
            .background(Color(color.argbHex))
            .border(0.7.dp, Color.White.copy(alpha = 0.55f), CircleShape)
    )
}
