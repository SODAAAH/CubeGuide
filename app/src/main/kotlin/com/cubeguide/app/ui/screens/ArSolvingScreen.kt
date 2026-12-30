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
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.UnifiedMoveInstruction
import com.cubeguide.app.render.ArArrowOverlayView
import com.cubeguide.app.render.CurvedArrowOverlayRenderer
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.ArSolvingUiState
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.camera.Camera2InteropHelper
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
    onExit: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current
    val hasCameraPermission = remember(context) {
        ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
    }

    val arOverlayRenderer = remember { CurvedArrowOverlayRenderer() }
    val tracker = remember { ArCubeTracker() }
    val cvExecutor = remember { Executors.newSingleThreadExecutor() }
    var cameraIntrinsics by remember { mutableStateOf<CameraIntrinsics?>(null) }
    var cameraUnavailable by remember { mutableStateOf(false) }
    var showExitConfirm by remember { mutableStateOf(false) }

    // Interactive 3D instruction cube controls
    var slowMotion by remember { mutableStateOf(false) }
    var replayNonce by remember { mutableIntStateOf(0) }
    var viewAnglesTrigger by remember { mutableStateOf<Pair<Int, Pair<Float, Float>>?>(null) }
    var viewResetCounter by remember { mutableIntStateOf(0) }

    val latestState by rememberUpdatedState(state)
    val latestThermal by rememberUpdatedState(thermalState)
    val latestProfile by rememberUpdatedState(colorProfile)

    DisposableEffect(Unit) {
        onDispose {
            tracker.release()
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

    // Automatically orient the 3D instruction cube to the clearest viewing angle for each move
    LaunchedEffect(
        state.currentStepIndex,
        activeInstruction.viewMove,
        state.showOrientationAssistant
    ) {
        viewResetCounter += 1
        val targetAngles = if (state.showOrientationAssistant) {
            orientationInstruction.optimal3DYawDeg to orientationInstruction.optimal3DPitchDeg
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
                        try {
                            val provider = providerFuture.get()
                            val aspectSelector = ResolutionSelector.Builder()
                                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                                .build()
                            val preview = Preview.Builder()
                                .setResolutionSelector(aspectSelector)
                                .build()
                                .also { it.surfaceProvider = previewView.surfaceProvider }

                            val analysisSelector = ResolutionSelector.Builder()
                                .setAspectRatioStrategy(AspectRatioStrategy.RATIO_16_9_FALLBACK_AUTO_STRATEGY)
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        Size(960, 540),
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                    )
                                )
                                .build()
                            val analysis = ImageAnalysis.Builder()
                                .setResolutionSelector(analysisSelector)
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                                .build()

                            analysis.setAnalyzer(cvExecutor) { imageProxy ->
                                try {
                                    val st = latestState
                                    if (!st.isPaused || st.showOrientationAssistant) {
                                        val intervalMs = when {
                                            st.trackingStatus == TrackingStatus.LOCKED_6DOF ->
                                                latestThermal.tier.cvIntervalMs
                                            else ->
                                                latestThermal.tier.cvIntervalMs.coerceAtLeast(66L)
                                        }
                                        val pose = tracker.processFrame(
                                            image = imageProxy,
                                            rawIntrinsics = cameraIntrinsics,
                                            expectedState = st.currentCanonicalState,
                                            colorProfile = latestProfile,
                                            targetMove = st.currentCanonicalMove,
                                            targetIntervalMs = intervalMs
                                        )
                                        if (pose != null) {
                                            arOverlayRenderer.updateTrackedPose(
                                                mvMat = pose.glModelViewMatrix,
                                                projMat = pose.glProjectionMatrix,
                                                locked = pose.status == TrackingStatus.LOCKED_6DOF
                                            )
                                            ContextCompat.getMainExecutor(ctx).execute {
                                                onTrackedPose(pose)
                                            }
                                        }
                                    }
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
                            cameraIntrinsics = Camera2InteropHelper.inspectCamera(cam, 960, 540).intrinsics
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
            // LAYER 2B: Transparent OpenGL ES 3.0 AR Target-Face Highlight + 3D Arrow
            // =========================================================================
            ArArrowOverlayView(
                renderer = arOverlayRenderer,
                currentViewMove = if (state.showOrientationAssistant) null else activeInstruction.viewMove,
                currentWholeCubeRotation = if (state.showOrientationAssistant) {
                    orientationInstruction.wholeCubeRotation
                } else {
                    null
                },
                isCorrectionMove = state.showWrongMoveCorrectionArrow,
                isPaused = state.isPaused && !state.showOrientationAssistant,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            // Honest full-stage 3D synchronized stage when camera hardware/permission is absent
            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = 104.dp, bottom = 240.dp),
                contentAlignment = Alignment.Center
            ) {
                InteractiveCube3D(
                    cubeState = displayedTutorCube,
                    animatedMove = if (state.showOrientationAssistant) null else displayedTutorMove,
                    animatedWholeCubeRotation = if (state.showOrientationAssistant) {
                        orientationInstruction.wholeCubeRotation
                    } else {
                        null
                    },
                    highlightTargetFace = if (state.showOrientationAssistant) null else displayedTutorMove?.face,
                    highlightFrontAndTopCenters = state.showOrientationAssistant,
                    isCorrectionMove = state.showWrongMoveCorrectionArrow,
                    slowMotion = slowMotion,
                    replayNonce = replayNonce,
                    animationPaused = state.isPaused && !state.showOrientationAssistant,
                    showColorblindGlyphs = preferences.colorblindSymbols,
                    viewAnglesTrigger = viewAnglesTrigger,
                    targetViewportFill = 0.58f,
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
                            Text(
                                text = "Step ${state.currentStepIndex + 1} of ${state.totalSteps}",
                                style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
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
                            !isLiveCameraAvailable ->
                                CubeGuideColors.WarningAmber to "3D Guide Active — Camera Unavailable"
                            state.showOrientationAssistant ->
                                WholeCubeEmerald to "Positioning Cube — Point Cube at Camera"
                            state.verification.state == VerificationState.WRONG_MOVE ->
                                CubeGuideColors.WarningAmber to "Wrong Turn Detected — Paused for Recovery"
                            state.verification.state == VerificationState.DESYNCHRONIZED ->
                                CubeGuideColors.WarningAmber to "Orientation Uncertain — Tap to Position Cube"
                            activeInstruction.isHiddenBackFace ->
                                CubeGuideColors.WarningAmber to "Back Face Turn — Follow 3D Guide & Tap Next"
                            isTrackingLocked ->
                                CubeGuideColors.SuccessGreen to "AR Locked • Orientation Matched"
                            else ->
                                CubeGuideColors.AccentCyan to "Show cube for AR • 3D guide ready"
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
        }

        // =========================================================================
        // LAYER 4: Bottom Beginner Visual Tutor Panel OR Dedicated Orientation Sheet
        // (Only one zOrderOnTop 3D GLSurfaceView is mounted at a time)
        // =========================================================================
        if (state.showOrientationAssistant) {
            OrientationAssistantPanel(
                instruction = orientationInstruction,
                referenceCube = rotatedExpectedCube,
                showColorblindGlyphs = preferences.colorblindSymbols,
                isLiveCameraAvailable = isLiveCameraAvailable,
                slowMotion = slowMotion,
                replayNonce = replayNonce,
                viewAnglesTrigger = viewAnglesTrigger,
                onReplay = { replayNonce += 1 },
                onToggleSlow = { slowMotion = !slowMotion },
                onConfirmHeld = onConfirmOrientationHeld,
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
                isTrackingLocked = isTrackingLocked,
                showColorblindGlyphs = preferences.colorblindSymbols,
                slowMotion = slowMotion,
                replayNonce = replayNonce,
                viewAnglesTrigger = viewAnglesTrigger,
                onReplay = { replayNonce += 1 },
                onToggleSlow = { slowMotion = !slowMotion },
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
    isTrackingLocked: Boolean,
    showColorblindGlyphs: Boolean,
    slowMotion: Boolean,
    replayNonce: Int,
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>?,
    onReplay: () -> Unit,
    onToggleSlow: () -> Unit,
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
            // Level 1: Primary Plain-Language Action + Level 3: Small Secondary Notation Badge
            Row(
                modifier = Modifier
                    .fillMaxWidth()
                    .semantics {
                        liveRegion = LiveRegionMode.Polite
                        contentDescription = "Step ${instruction.stepNumber} of ${instruction.totalSteps}: ${instruction.primaryInstruction}"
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

                // Level 3: Supplementary compact notation badge (never primary!)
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
                            Text(
                                text = instruction.supplementaryNotation,
                                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                                color = if (state.showWrongMoveCorrectionArrow) {
                                    CubeGuideColors.WarningAmber
                                } else {
                                    CubeGuideColors.AccentCyan
                                },
                                modifier = Modifier.padding(horizontal = 11.dp, vertical = 6.dp)
                            )
                        }
                        if (instruction.isHalfTurn) {
                            Spacer(Modifier.height(3.dp))
                            Text(
                                text = "180°",
                                style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = CubeGuideColors.AccentCyan
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(8.dp))

            // Holding orientation quick reference bar (tappable to open Orientation Assistant)
            Surface(
                shape = RoundedCornerShape(12.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(
                    1.dp,
                    if (isTrackingLocked) CubeGuideColors.SuccessGreen.copy(alpha = 0.35f)
                    else CubeGuideColors.BorderSubtle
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
                        text = if (isTrackingLocked) "Matched" else "Hold guide",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Medium),
                        color = if (isTrackingLocked) CubeGuideColors.SuccessGreen else WholeCubeEmerald
                    )
                }
            }

            Spacer(Modifier.height(10.dp))

            // Dedicated Persistent Interactive 3D Instruction Cube + Beginner Controls
            if (isLiveCameraAvailable) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Box(
                        modifier = Modifier
                            .width(146.dp)
                            .height(132.dp)
                            .clip(RoundedCornerShape(16.dp))
                            .background(CubeGuideColors.Surface1)
                            .border(
                                1.2.dp,
                                when {
                                    showingObservedWrong -> CubeGuideColors.WarningAmber
                                    instruction.isHiddenBackFace -> CubeGuideColors.WarningAmber.copy(alpha = 0.7f)
                                    else -> CubeGuideColors.AccentCyan.copy(alpha = 0.55f)
                                },
                                RoundedCornerShape(16.dp)
                            )
                    ) {
                        InteractiveCube3D(
                            cubeState = tutorCube,
                            animatedMove = tutorMove,
                            highlightTargetFace = tutorMove?.face,
                            isCorrectionMove = state.showWrongMoveCorrectionArrow,
                            slowMotion = slowMotion,
                            replayNonce = replayNonce,
                            animationPaused = state.isPaused,
                            showColorblindGlyphs = showColorblindGlyphs,
                            interactive = true,
                            targetViewportFill = 0.72f,
                            zOrderOnTop = true,
                            viewAnglesTrigger = viewAnglesTrigger,
                            backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                            modifier = Modifier.fillMaxSize()
                        )

                        // Subtle state tag inside top corner of 3D tutor box
                        Surface(
                            color = CubeGuideColors.BgBase.copy(alpha = 0.78f),
                            shape = RoundedCornerShape(8.dp),
                            modifier = Modifier
                                .align(Alignment.TopStart)
                                .padding(6.dp)
                        ) {
                            Text(
                                text = when {
                                    showingObservedWrong -> "Observed"
                                    slowMotion -> "3D • 0.45×"
                                    else -> "3D Demo"
                                },
                                style = MaterialTheme.typography.labelSmall,
                                color = if (showingObservedWrong) CubeGuideColors.WarningAmber else CubeGuideColors.TextSecondary,
                                modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                            )
                        }
                    }

                    // Beginner 3D Demonstration Controls
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(7.dp)
                    ) {
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(7.dp)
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
                                label = if (slowMotion) "Slow On" else "Slow",
                                active = slowMotion,
                                onClick = onToggleSlow,
                                modifier = Modifier.weight(1f)
                            )
                        }
                        Row(
                            modifier = Modifier.fillMaxWidth(),
                            horizontalArrangement = Arrangement.spacedBy(7.dp)
                        ) {
                            TutorControlChip(
                                icon = Icons.Outlined.RestartAlt,
                                label = "Reset",
                                active = false,
                                onClick = onResetView,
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
                        Text(
                            text = "Drag 3D cube to rotate",
                            style = MaterialTheme.typography.labelSmall,
                            color = CubeGuideColors.TextMuted,
                            maxLines = 1,
                            overflow = TextOverflow.Ellipsis
                        )
                    }
                }
            } else {
                // Camera-less 3D stage controls row
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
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
                        label = if (slowMotion) "Slow On" else "Slow",
                        active = slowMotion,
                        onClick = onToggleSlow,
                        modifier = Modifier.weight(1f)
                    )
                    TutorControlChip(
                        icon = Icons.Outlined.RestartAlt,
                        label = "Reset View",
                        active = false,
                        onClick = onResetView,
                        modifier = Modifier.weight(1f)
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
    instruction: UnifiedMoveInstruction,
    referenceCube: com.cubeguide.app.model.CubeState,
    showColorblindGlyphs: Boolean,
    isLiveCameraAvailable: Boolean,
    slowMotion: Boolean,
    replayNonce: Int,
    viewAnglesTrigger: Pair<Int, Pair<Float, Float>>?,
    onReplay: () -> Unit,
    onToggleSlow: () -> Unit,
    onConfirmHeld: () -> Unit,
    modifier: Modifier = Modifier
) {
    Surface(
        color = CubeGuideColors.HudScrim,
        border = BorderStroke(1.5.dp, WholeCubeEmerald.copy(alpha = 0.75f)),
        shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier
                .navigationBarsPadding()
                .padding(horizontal = 18.dp, vertical = 14.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Text(
                    text = "Let's position your cube.",
                    style = MaterialTheme.typography.titleLarge.copy(fontWeight = FontWeight.SemiBold),
                    color = CubeGuideColors.TextPrimary
                )
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = WholeCubeEmerald.copy(alpha = 0.16f),
                    border = BorderStroke(1.dp, WholeCubeEmerald.copy(alpha = 0.55f))
                ) {
                    Text(
                        text = "Whole Cube",
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.SemiBold),
                        color = WholeCubeEmerald,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }

            Spacer(Modifier.height(6.dp))

            Text(
                text = instruction.holdingReferenceLine,
                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                color = CubeGuideColors.TextPrimary
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = "Rotate the entire cube in your hands — do not twist any single layer.",
                style = MaterialTheme.typography.bodySmall,
                color = WholeCubeEmerald
            )

            Spacer(Modifier.height(10.dp))

            // Highlighted Front & Top Center Color Anchors (actual scanned cube colors!)
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                OrientationAnchorChip(
                    roleLabel = "Facing You (Front)",
                    color = instruction.expectedFrontColor,
                    accentColor = CubeGuideColors.AccentCyan,
                    modifier = Modifier.weight(1f)
                )
                OrientationAnchorChip(
                    roleLabel = "On Top (Up)",
                    color = instruction.expectedTopColor,
                    accentColor = WholeCubeEmerald,
                    modifier = Modifier.weight(1f)
                )
            }

            if (isLiveCameraAvailable) {
                Spacer(Modifier.height(12.dp))
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(196.dp)
                        .clip(RoundedCornerShape(18.dp))
                        .background(CubeGuideColors.Surface1)
                        .border(1.dp, WholeCubeEmerald.copy(alpha = 0.45f), RoundedCornerShape(18.dp))
                ) {
                    InteractiveCube3D(
                        cubeState = referenceCube,
                        animatedMove = null,
                        animatedWholeCubeRotation = instruction.wholeCubeRotation,
                        highlightTargetFace = null,
                        highlightFrontAndTopCenters = true,
                        slowMotion = slowMotion,
                        replayNonce = replayNonce,
                        animationPaused = false,
                        showColorblindGlyphs = showColorblindGlyphs,
                        interactive = true,
                        targetViewportFill = 0.66f,
                        zOrderOnTop = true,
                        viewAnglesTrigger = viewAnglesTrigger,
                        backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }

            Spacer(Modifier.height(12.dp))

            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(8.dp),
                verticalAlignment = Alignment.CenterVertically
            ) {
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
                    label = if (slowMotion) "Slow On" else "Slow",
                    active = slowMotion,
                    accentColor = WholeCubeEmerald,
                    onClick = onToggleSlow,
                    modifier = Modifier.weight(0.75f)
                )
                Button(
                    onClick = onConfirmHeld,
                    shape = RoundedCornerShape(24.dp),
                    colors = ButtonDefaults.buttonColors(
                        containerColor = WholeCubeEmerald,
                        contentColor = CubeGuideColors.AccentCyanInk
                    ),
                    modifier = Modifier
                        .weight(1.5f)
                        .height(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.CheckCircle,
                        contentDescription = null,
                        modifier = Modifier.size(18.dp)
                    )
                    Spacer(Modifier.width(6.dp))
                    Text(
                        text = "I'm Holding It",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold)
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
