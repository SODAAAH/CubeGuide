package com.cubeguide.app.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.util.Size
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.animation.core.animateDpAsState
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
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
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material.icons.outlined.SkipNext
import androidx.compose.material.icons.outlined.SkipPrevious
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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberUpdatedState
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.data.UserPreferences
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
    onReplanWrongMove: () -> Unit,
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

    val latestState by rememberUpdatedState(state)
    val latestThermal by rememberUpdatedState(thermalState)
    val latestProfile by rememberUpdatedState(colorProfile)

    DisposableEffect(Unit) {
        onDispose {
            tracker.release()
            cvExecutor.shutdown()
        }
    }

    val viewMove = state.displayedViewMove
    val rotatedDisplayCube = remember(state.currentCanonicalState, state.verification.activeOrientation) {
        state.verification.activeOrientation.applyToState(state.currentCanonicalState)
    }
    val targetCenterColor = remember(rotatedDisplayCube, viewMove) {
        viewMove?.let { rotatedDisplayCube.centerColor(it.face) }
    }

    val isTrackingLocked = state.trackingStatus == TrackingStatus.LOCKED_6DOF && !cameraUnavailable
    val showExpandedFallback = !isTrackingLocked || state.verification.isHiddenBackFace || !hasCameraPermission
    val miniCubeSize by animateDpAsState(
        targetValue = if (showExpandedFallback) 118.dp else 72.dp,
        label = "miniCubeSize"
    )

    LaunchedEffect(isTrackingLocked, state.isPaused) {
        if (!isTrackingLocked) {
            arOverlayRenderer.trackingLocked = false
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
    ) {
        // Layer 1: Full-bleed live CameraX viewfinder (unobstructed ~70% stage)
        if (hasCameraPermission && !cameraUnavailable) {
            AndroidView(
                modifier = Modifier.fillMaxSize(),
                factory = { ctx ->
                    val previewView = PreviewView(ctx).apply {
                        implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                        scaleType = PreviewView.ScaleType.FILL_CENTER
                    }
                    val providerFuture = ProcessCameraProvider.getInstance(ctx)
                    providerFuture.addListener({
                        try {
                            val provider = providerFuture.get()
                            val preview = Preview.Builder().build().also {
                                it.surfaceProvider = previewView.surfaceProvider
                            }
                            val resSelector = ResolutionSelector.Builder()
                                .setResolutionStrategy(
                                    ResolutionStrategy(
                                        Size(640, 480),
                                        ResolutionStrategy.FALLBACK_RULE_CLOSEST_HIGHER_THEN_LOWER
                                    )
                                )
                                .build()
                            val analysis = ImageAnalysis.Builder()
                                .setResolutionSelector(resSelector)
                                .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                                .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                                .build()

                            analysis.setAnalyzer(cvExecutor) { imageProxy ->
                                try {
                                    val st = latestState
                                    if (!st.isPaused) {
                                        val intervalMs = when {
                                            st.trackingStatus == TrackingStatus.LOCKED_6DOF ->
                                                latestThermal.tier.cvIntervalMs
                                            else ->
                                                latestThermal.tier.cvIntervalMs.coerceAtLeast(66L) // ~15 Hz searching
                                        }
                                        val pose = tracker.processFrame(
                                            image = imageProxy,
                                            rawIntrinsics = cameraIntrinsics,
                                            expectedState = st.currentCanonicalState,
                                            colorProfile = latestProfile,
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
                            cameraIntrinsics = Camera2InteropHelper.inspectCamera(cam, 640, 480).intrinsics
                        } catch (_: Throwable) {
                            cameraUnavailable = true
                        }
                    }, ContextCompat.getMainExecutor(ctx))
                    previewView
                }
            )

            // Layer 2: Transparent OpenGL ES 3.0 Depth-Occluded 3D Curved Arrow Overlay
            ArArrowOverlayView(
                renderer = arOverlayRenderer,
                currentViewMove = viewMove,
                isCorrectionMove = state.showWrongMoveCorrectionArrow,
                isPaused = state.isPaused,
                modifier = Modifier.fillMaxSize()
            )
        } else {
            // Honest full-stage 3D synchronized fallback when camera permission/hardware absent
            InteractiveCube3D(
                cubeState = rotatedDisplayCube,
                animatedMove = viewMove,
                animationPaused = state.isPaused,
                showColorblindGlyphs = preferences.colorblindSymbols,
                modifier = Modifier
                    .fillMaxSize()
                    .padding(top = 90.dp, bottom = 220.dp)
            )
        }

        // Layer 3: Top Translucent Scrim Header + Progress + Status + Recovery Banners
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
                            modifier = Modifier.size(44.dp)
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
                                text = "Move ${state.currentStepIndex + 1} of ${state.totalSteps}",
                                style = MaterialTheme.typography.labelLarge,
                                color = CubeGuideColors.TextPrimary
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
                                    .fillMaxWidth(0.78f)
                                    .height(4.dp)
                                    .clip(RoundedCornerShape(2.dp))
                            )
                        }

                        Row {
                            IconButton(
                                onClick = {
                                    tracker.reset()
                                    onRecalibrate()
                                },
                                modifier = Modifier.size(44.dp)
                            ) {
                                Icon(
                                    imageVector = Icons.Outlined.CenterFocusStrong,
                                    contentDescription = "Recalibrate tracking",
                                    tint = CubeGuideColors.TextPrimary
                                )
                            }
                            TextButton(onClick = onRescan) {
                                Text("Rescan", color = CubeGuideColors.TextSecondary)
                            }
                        }
                    }

                    // Compact Honest Tracking Status & Thermal Status Strip
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(horizontal = 8.dp, vertical = 2.dp),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        val (dotColor, statusText) = when {
                            cameraUnavailable || !hasCameraPermission ->
                                CubeGuideColors.WarningAmber to "3D Fallback Mode (No Camera)"
                            state.verification.isHiddenBackFace ->
                                CubeGuideColors.WarningAmber to "Back Face — Tap Next After Turning"
                            isTrackingLocked ->
                                CubeGuideColors.SuccessGreen to "6-DoF AR Tracking Locked"
                            else ->
                                CubeGuideColors.TextSecondary to "3D Fallback — Center Cube for AR"
                        }
                        Row(verticalAlignment = Alignment.CenterVertically) {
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
                                color = CubeGuideColors.TextSecondary
                            )
                        }
                        Text(
                            text = "${state.remainingSteps} left • ${formatDurationCompact(state.elapsedMs)}",
                            style = MaterialTheme.typography.labelMedium,
                            color = CubeGuideColors.TextMuted
                        )
                    }
                }
            }

            // Thermal advisory banner (only when device actually heats up)
            if (thermalState.advisoryMessage != null) {
                Surface(
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.dp, CubeGuideColors.WarningAmber.copy(alpha = 0.6f)),
                    shape = RoundedCornerShape(14.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 6.dp)
                ) {
                    Text(
                        text = thermalState.advisoryMessage,
                        style = MaterialTheme.typography.bodyMedium,
                        color = CubeGuideColors.WarningAmber,
                        modifier = Modifier.padding(horizontal = 12.dp, vertical = 8.dp)
                    )
                }
            }

            // Non-blocking Wrong-Move / Desync Recovery Banner
            val verState = state.verification.state
            AnimatedVisibility(visible = verState == VerificationState.WRONG_MOVE || verState == VerificationState.DESYNCHRONIZED) {
                Surface(
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.5.dp, CubeGuideColors.WarningAmber),
                    shape = RoundedCornerShape(16.dp),
                    modifier = Modifier
                        .fillMaxWidth()
                        .padding(horizontal = 16.dp, vertical = 8.dp)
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
                                    if (verState == VerificationState.WRONG_MOVE) "Wrong turn detected" else "Cube state desynchronized"
                                },
                                style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                                color = CubeGuideColors.TextPrimary
                            )
                        }
                        Spacer(Modifier.height(8.dp))
                        Row(horizontalArrangement = Arrangement.spacedBy(8.dp)) {
                            if (verState == VerificationState.WRONG_MOVE && state.verification.undoCorrectionMove != null) {
                                OutlinedButton(
                                    onClick = onShowUndoArrow,
                                    border = BorderStroke(1.dp, CubeGuideColors.WarningAmber),
                                    shape = RoundedCornerShape(18.dp)
                                ) {
                                    Text(
                                        "Undo (${state.verification.undoCorrectionMove.notation})",
                                        color = CubeGuideColors.WarningAmber
                                    )
                                }
                                Button(
                                    onClick = onReplanWrongMove,
                                    enabled = !state.isReplanning,
                                    shape = RoundedCornerShape(18.dp),
                                    colors = ButtonDefaults.buttonColors(
                                        containerColor = CubeGuideColors.AccentCyan,
                                        contentColor = CubeGuideColors.AccentCyanInk
                                    )
                                ) {
                                    Text(if (state.isReplanning) "Replanning..." else "Replan Now")
                                }
                            } else {
                                OutlinedButton(
                                    onClick = onPrevious,
                                    border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                                    shape = RoundedCornerShape(18.dp)
                                ) {
                                    Text("Step Back", color = CubeGuideColors.TextPrimary)
                                }
                                OutlinedButton(
                                    onClick = {
                                        tracker.reset()
                                        onRecalibrate()
                                    },
                                    border = BorderStroke(1.dp, CubeGuideColors.AccentCyan),
                                    shape = RoundedCornerShape(18.dp)
                                ) {
                                    Text("Quick Resync", color = CubeGuideColors.AccentCyan)
                                }
                            }
                        }
                    }
                }
            }
        }

        // Layer 4: Bottom Frosted Instruction & Thumb-Zone Transport HUD
        Surface(
            color = CubeGuideColors.HudScrim,
            border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
            shape = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp),
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
        ) {
            Column(
                modifier = Modifier
                    .navigationBarsPadding()
                    .padding(horizontal = 18.dp, vertical = 14.dp)
            ) {
                // Hero Notation + Plain-Language Instruction + Synchronized 3D Mini-Cube
                Row(
                    modifier = Modifier
                        .fillMaxWidth()
                        .semantics {
                            liveRegion = LiveRegionMode.Polite
                            contentDescription = viewMove?.let {
                                "Move ${state.currentStepIndex + 1} of ${state.totalSteps}: ${it.notation}, ${it.plainLanguageInstruction()}"
                            } ?: ""
                        },
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    // 48sp Bold Tabular Monospace Move Glyph
                    Column(horizontalAlignment = Alignment.CenterHorizontally) {
                        Text(
                            text = viewMove?.notation ?: "✓",
                            style = MaterialTheme.typography.displayLarge,
                            color = if (state.showWrongMoveCorrectionArrow) {
                                CubeGuideColors.WarningAmber
                            } else {
                                CubeGuideColors.TextPrimary
                            }
                        )
                        if (viewMove?.isHalfTurn == true) {
                            Surface(
                                shape = RoundedCornerShape(8.dp),
                                color = CubeGuideColors.AccentCyan.copy(alpha = 0.22f)
                            ) {
                                Text(
                                    text = "2×",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = CubeGuideColors.AccentCyan,
                                    modifier = Modifier.padding(horizontal = 6.dp, vertical = 2.dp)
                                )
                            }
                        }
                    }

                    // Plain-language instruction + physical center color anchor
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = if (state.showWrongMoveCorrectionArrow && viewMove != null) {
                                "Undo: ${viewMove.plainLanguageInstruction()}"
                            } else {
                                viewMove?.plainLanguageInstruction() ?: "Complete"
                            },
                            style = MaterialTheme.typography.titleLarge,
                            color = CubeGuideColors.TextPrimary,
                            maxLines = 2,
                            overflow = TextOverflow.Ellipsis
                        )
                        Spacer(Modifier.height(4.dp))
                        if (targetCenterColor != null) {
                            Row(verticalAlignment = Alignment.CenterVertically) {
                                Box(
                                    modifier = Modifier
                                        .size(10.dp)
                                        .clip(CircleShape)
                                        .background(Color(targetCenterColor.argbHex))
                                        .border(0.5.dp, Color.White.copy(alpha = 0.5f), CircleShape)
                                )
                                Spacer(Modifier.width(6.dp))
                                Text(
                                    text = "${targetCenterColor.displayName} center",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = CubeGuideColors.TextSecondary
                                )
                            }
                        }
                        if (state.verification.userMessage.isNotBlank() &&
                            state.verification.state != VerificationState.WRONG_MOVE
                        ) {
                            Spacer(Modifier.height(2.dp))
                            Text(
                                text = state.verification.userMessage,
                                style = MaterialTheme.typography.labelMedium,
                                color = CubeGuideColors.AccentCyan,
                                maxLines = 1,
                                overflow = TextOverflow.Ellipsis
                            )
                        }
                    }

                    // Synchronized 3D Mini-Cube (always shows live animated move; expands on fallback/Back face)
                    if (hasCameraPermission && !cameraUnavailable) {
                        Box(
                            modifier = Modifier
                                .size(miniCubeSize)
                                .clip(RoundedCornerShape(14.dp))
                                .background(CubeGuideColors.Surface1)
                                .border(
                                    1.dp,
                                    if (showExpandedFallback) CubeGuideColors.AccentCyan else CubeGuideColors.BorderSubtle,
                                    RoundedCornerShape(14.dp)
                                )
                        ) {
                            InteractiveCube3D(
                                cubeState = rotatedDisplayCube,
                                animatedMove = viewMove,
                                animationPaused = state.isPaused,
                                showColorblindGlyphs = preferences.colorblindSymbols,
                                interactive = true,
                                targetViewportFill = 0.72f,
                                backgroundColor = floatArrayOf(0.075f, 0.094f, 0.133f, 1.0f),
                                modifier = Modifier.fillMaxSize()
                            )
                        }
                    }
                }

                // Pause Overlay Action Row (keeps Restart safely out of accidental taps)
                AnimatedVisibility(visible = state.isPaused) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .padding(top = 10.dp),
                        horizontalArrangement = Arrangement.spacedBy(10.dp)
                    ) {
                        OutlinedButton(
                            onClick = onRestartSolve,
                            shape = RoundedCornerShape(18.dp),
                            border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                            modifier = Modifier.weight(1f).height(44.dp)
                        ) {
                            Icon(Icons.Outlined.Refresh, contentDescription = null, tint = CubeGuideColors.TextPrimary, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(6.dp))
                            Text("Restart Solve", color = CubeGuideColors.TextPrimary)
                        }
                    }
                }

                Spacer(Modifier.height(14.dp))

                // Thumb-Zone Transport Controls: Previous (56dp), Pause/Resume (56dp), Next (1.5x widened Cyan)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Surface(
                        shape = RoundedCornerShape(28.dp),
                        color = CubeGuideColors.Surface2,
                        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                        modifier = Modifier
                            .weight(1f)
                            .height(56.dp)
                            .clickable(enabled = state.currentStepIndex > 0, onClick = onPrevious)
                            .semantics { contentDescription = "Previous move" }
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = Icons.Outlined.SkipPrevious,
                                contentDescription = null,
                                tint = if (state.currentStepIndex > 0) CubeGuideColors.TextPrimary else CubeGuideColors.TextMuted,
                                modifier = Modifier.size(26.dp)
                            )
                        }
                    }

                    Surface(
                        shape = RoundedCornerShape(28.dp),
                        color = if (state.isPaused) CubeGuideColors.WarningAmber.copy(alpha = 0.2f) else CubeGuideColors.Surface2,
                        border = BorderStroke(
                            1.dp,
                            if (state.isPaused) CubeGuideColors.WarningAmber else CubeGuideColors.BorderSubtle
                        ),
                        modifier = Modifier
                            .weight(1f)
                            .height(56.dp)
                            .clickable(onClick = onTogglePause)
                            .semantics { contentDescription = if (state.isPaused) "Resume guidance" else "Pause guidance" }
                    ) {
                        Box(contentAlignment = Alignment.Center) {
                            Icon(
                                imageVector = if (state.isPaused) Icons.Outlined.PlayArrow else Icons.Outlined.Pause,
                                contentDescription = null,
                                tint = if (state.isPaused) CubeGuideColors.WarningAmber else CubeGuideColors.TextPrimary,
                                modifier = Modifier.size(26.dp)
                            )
                        }
                    }

                    Button(
                        onClick = onNext,
                        shape = RoundedCornerShape(28.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = CubeGuideColors.AccentCyan,
                            contentColor = CubeGuideColors.AccentCyanInk
                        ),
                        modifier = Modifier
                            .weight(1.6f)
                            .height(56.dp)
                            .semantics {
                                contentDescription = if (state.currentStepIndex + 1 >= state.totalSteps) "Complete solve" else "Next move"
                            }
                    ) {
                        Text(
                            text = if (state.currentStepIndex + 1 >= state.totalSteps) "Finish" else "Next",
                            style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                        )
                        Spacer(Modifier.width(6.dp))
                        Icon(
                            imageVector = Icons.Outlined.SkipNext,
                            contentDescription = null,
                            modifier = Modifier.size(22.dp)
                        )
                    }
                }
            }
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
