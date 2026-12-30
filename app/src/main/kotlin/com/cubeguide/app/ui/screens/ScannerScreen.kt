package com.cubeguide.app.ui.screens

import android.Manifest
import android.content.pm.PackageManager
import android.util.Size
import androidx.activity.compose.rememberLauncherForActivityResult
import androidx.activity.result.contract.ActivityResultContracts
import androidx.camera.core.Camera
import androidx.camera.core.CameraSelector
import androidx.camera.core.ImageAnalysis
import androidx.camera.core.Preview
import androidx.camera.core.resolutionselector.AspectRatioStrategy
import androidx.camera.core.resolutionselector.ResolutionSelector
import androidx.camera.core.resolutionselector.ResolutionStrategy
import androidx.camera.lifecycle.ProcessCameraProvider
import androidx.camera.view.PreviewView
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.aspectRatio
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
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.FlashOff
import androidx.compose.material.icons.outlined.FlashOn
import androidx.compose.material.icons.outlined.Refresh
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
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
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.layout.positionInRoot
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.ScannerUiState
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.camera.Camera2InteropHelper
import com.cubeguide.app.vision.camera.NormalizedRect
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.ManualCaptureDecision
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScannerState
import java.util.concurrent.Executors

@Composable
fun ScannerScreen(
    state: ScannerUiState,
    thermalState: ThermalStateSnapshot,
    showColorblindGlyphs: Boolean,
    onHardwareInfo: (String) -> Unit,
    onAeAwbLocked: (Boolean) -> Unit,
    onFrameFeedback: (ScanFrameFeedback) -> Unit,
    onToggleTorch: () -> Unit,
    onRescanFace: () -> Unit,
    onManualCaptureAccepted: (FaceLabObservation) -> Unit,
    onManualCaptureRejected: (String) -> Unit,
    onOpenManualSetup: () -> Unit,
    onClose: () -> Unit
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasPermission = granted
    }

    LaunchedEffect(Unit) {
        if (!hasPermission) {
            permissionLauncher.launch(Manifest.permission.CAMERA)
        }
    }

    if (!hasPermission) {
        CameraPermissionGate(
            onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
            onManualFallback = onOpenManualSetup,
            onClose = onClose
        )
        return
    }

    val analyzer = remember { CubeFaceAnalyzer(autoHoldMs = 460L) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var cameraError by remember { mutableStateOf<String?>(null) }
    var previewWidthPx by remember { mutableIntStateOf(0) }
    var previewHeightPx by remember { mutableIntStateOf(0) }
    var previewOriginX by remember { mutableStateOf(0f) }
    var previewOriginY by remember { mutableStateOf(0f) }

    val latestThermal by rememberUpdatedState(thermalState)

    // Require genuine face transition whenever advancing after a captured face
    LaunchedEffect(state.activeFace, state.capturedCount, state.singleRescanFace) {
        val requireTransition = state.capturedCount > 0 && state.singleRescanFace == null
        analyzer.setTargetFace(state.activeFace, requireTransitionFromPrevious = requireTransition)
    }

    // Lock hardware AE & AWB once Face 1 is captured so chromatic drift never skews Faces 2-6
    LaunchedEffect(state.capturedCount, boundCamera) {
        val cam = boundCamera ?: return@LaunchedEffect
        if (state.capturedCount >= 1 && !state.aeAwbLocked) {
            val locked = Camera2InteropHelper.setExposureWhiteBalanceLock(cam, true)
            onAeAwbLocked(locked)
        } else if (state.capturedCount == 0 && state.aeAwbLocked) {
            Camera2InteropHelper.setExposureWhiteBalanceLock(cam, false)
            onAeAwbLocked(false)
        }
    }

    LaunchedEffect(state.torchEnabled, boundCamera) {
        val cam = boundCamera ?: return@LaunchedEffect
        if (cam.cameraInfo.hasFlashUnit()) {
            cam.cameraControl.enableTorch(state.torchEnabled)
        }
    }

    DisposableEffect(Unit) {
        onDispose {
            try {
                boundCamera?.cameraControl?.enableTorch(false)
            } catch (_: Throwable) {
            }
            analyzer.release()
            analysisExecutor.shutdown()
        }
    }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
    ) {
        // Full-bleed CameraX preview (16:9 matching portrait smartphone sensor + explicit 1.0x zoom)
        AndroidView(
            modifier = Modifier
                .fillMaxSize()
                .onGloballyPositioned { coords ->
                    previewWidthPx = coords.size.width
                    previewHeightPx = coords.size.height
                    val pos = coords.positionInRoot()
                    previewOriginX = pos.x
                    previewOriginY = pos.y
                },
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    try {
                        val provider = cameraProviderFuture.get()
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
                        val imageAnalysis = ImageAnalysis.Builder()
                            .setResolutionSelector(analysisSelector)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                            .build()

                        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
                            try {
                                val interval = latestThermal.tier.cvIntervalMs.coerceAtLeast(45L)
                                val fb = analyzer.analyzeFrame(imageProxy, minIntervalMs = interval)
                                if (fb != null) {
                                    ContextCompat.getMainExecutor(ctx).execute {
                                        onFrameFeedback(fb)
                                    }
                                }
                            } finally {
                                imageProxy.close()
                            }
                        }

                        provider.unbindAll()
                        val camera = provider.bindToLifecycle(
                            lifecycleOwner,
                            CameraSelector.DEFAULT_BACK_CAMERA,
                            preview,
                            imageAnalysis
                        )
                        // Enforce main 1x optical framing with zero unintended digital zoom
                        try {
                            camera.cameraControl.setZoomRatio(1.0f)
                        } catch (_: Throwable) {
                        }
                        boundCamera = camera
                        val hw = Camera2InteropHelper.inspectCamera(camera, 960, 540)
                        onHardwareInfo(hw.hardwareLevelName)
                    } catch (t: Throwable) {
                        cameraError = t.message ?: "Unable to open rear camera"
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            }
        )

        // Centered 3x3 Alignment Reticle Overlay (58% width for comfortable 12-15 cm working distance)
        val scanState = state.liveFeedback?.scannerState ?: ScannerState.SEARCHING_FOR_CUBE
        val bracketColor = when (scanState) {
            ScannerState.CAPTURED, ScannerState.READY_TO_CAPTURE -> CubeGuideColors.SuccessGreen
            ScannerState.CUBE_DETECTED, ScannerState.ANALYZING_COLORS, ScannerState.WAITING_FOR_NEXT_FACE ->
                CubeGuideColors.AccentCyan
            ScannerState.ALIGNING, ScannerState.LOW_CONFIDENCE -> CubeGuideColors.WarningAmber
            ScannerState.SEARCHING_FOR_CUBE -> CubeGuideColors.BorderInteractive
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(bottom = 136.dp),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                // Status & Guidance Micro-Pill above reticle
                val feedback = state.liveFeedback
                val bannerText = state.manualCaptureError
                    ?: feedback?.hintMessage
                    ?: "Position your Rubik's Cube inside the frame."
                val pillColor = when {
                    state.manualCaptureError != null -> CubeGuideColors.WarningAmber
                    scanState == ScannerState.CAPTURED || scanState == ScannerState.READY_TO_CAPTURE ->
                        CubeGuideColors.SuccessGreen
                    scanState == ScannerState.ALIGNING || scanState == ScannerState.LOW_CONFIDENCE ->
                        CubeGuideColors.WarningAmber
                    scanState == ScannerState.CUBE_DETECTED || scanState == ScannerState.ANALYZING_COLORS ->
                        CubeGuideColors.AccentCyan
                    else -> CubeGuideColors.TextPrimary
                }
                Surface(
                    shape = RoundedCornerShape(18.dp),
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim)
                ) {
                    Text(
                        text = bannerText,
                        style = MaterialTheme.typography.bodyMedium,
                        color = pillColor,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                    )
                }
                Spacer(Modifier.height(14.dp))

                // 3x3 Reticle measured in root coords and synced directly to CubeFaceAnalyzer!
                Box(
                    modifier = Modifier
                        .fillMaxWidth(0.58f)
                        .aspectRatio(1f)
                        .onGloballyPositioned { coords ->
                            if (previewWidthPx > 0 && previewHeightPx > 0) {
                                val pos = coords.positionInRoot()
                                val left = ((pos.x - previewOriginX) / previewWidthPx).coerceIn(0f, 1f)
                                val top = ((pos.y - previewOriginY) / previewHeightPx).coerceIn(0f, 1f)
                                val right = ((pos.x - previewOriginX + coords.size.width) / previewWidthPx).coerceIn(left, 1f)
                                val bottom = ((pos.y - previewOriginY + coords.size.height) / previewHeightPx).coerceIn(top, 1f)
                                analyzer.updatePreviewGeometry(
                                    width = previewWidthPx,
                                    height = previewHeightPx,
                                    normGuide = NormalizedRect(left, top, right, bottom)
                                )
                            }
                        }
                ) {
                    ScannerReticleCanvas(
                        bracketColor = bracketColor,
                        holdProgress = state.liveFeedback?.holdProgress ?: 0f,
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }
        }

        // Top Translucent Scrim Bar (Close, Progress Pill + State Label, Torch)
        Surface(
            color = CubeGuideColors.HudScrim,
            border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
            shape = RoundedCornerShape(bottomStart = 20.dp, bottomEnd = 20.dp),
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter)
        ) {
            Row(
                modifier = Modifier
                    .statusBarsPadding()
                    .padding(horizontal = 12.dp, vertical = 8.dp),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                IconButton(onClick = onClose, modifier = Modifier.size(48.dp)) {
                    Icon(
                        imageVector = Icons.Outlined.Close,
                        contentDescription = "Close scanner",
                        tint = CubeGuideColors.TextPrimary
                    )
                }

                Column(horizontalAlignment = Alignment.CenterHorizontally) {
                    Text(
                        text = if (state.singleRescanFace != null) {
                            "Rescan ${state.activeFace.displayName} Face"
                        } else {
                            "${state.capturedCount} of 6 Faces"
                        },
                        style = MaterialTheme.typography.labelLarge,
                        color = CubeGuideColors.TextPrimary
                    )
                    Text(
                        text = scannerStateLabel(scanState) + if (state.aeAwbLocked) " • AE/AWB Locked" else "",
                        style = MaterialTheme.typography.labelMedium,
                        color = bracketColor
                    )
                }

                IconButton(onClick = onToggleTorch, modifier = Modifier.size(48.dp)) {
                    Icon(
                        imageVector = if (state.torchEnabled) Icons.Outlined.FlashOn else Icons.Outlined.FlashOff,
                        contentDescription = if (state.torchEnabled) "Turn off flashlight" else "Turn on flashlight",
                        tint = if (state.torchEnabled) CubeGuideColors.AccentCyan else CubeGuideColors.TextPrimary
                    )
                }
            }
        }

        // Camera Error Banner if hardware unavailable
        if (cameraError != null) {
            Surface(
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.ErrorRed),
                shape = RoundedCornerShape(16.dp),
                modifier = Modifier
                    .align(Alignment.Center)
                    .padding(24.dp)
            ) {
                Column(
                    modifier = Modifier.padding(18.dp),
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Text(
                        text = "Camera unavailable",
                        style = MaterialTheme.typography.titleMedium,
                        color = CubeGuideColors.ErrorRed
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = cameraError ?: "",
                        style = MaterialTheme.typography.bodyMedium,
                        color = CubeGuideColors.TextSecondary,
                        textAlign = TextAlign.Center
                    )
                    Spacer(Modifier.height(12.dp))
                    Button(
                        onClick = onOpenManualSetup,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = CubeGuideColors.AccentCyan,
                            contentColor = CubeGuideColors.AccentCyanInk
                        )
                    ) {
                        Text("Enter Cube Manually")
                    }
                }
            }
        }

        // Bottom Frosted Thumb-Zone Scan Guide Sheet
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
                    .padding(horizontal = 20.dp, vertical = 14.dp)
            ) {
                // 6-Face Progress Strip (F R B L U D)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween
                ) {
                    Face.SCAN_ORDER.forEach { face ->
                        val captured = state.capturedFaces.containsKey(face)
                        val active = face == state.activeFace
                        val bg = when {
                            captured -> CubeGuideColors.SuccessGreen
                            active -> CubeGuideColors.AccentCyan
                            else -> CubeGuideColors.Surface2
                        }
                        val ink = if (captured || active) CubeGuideColors.AccentCyanInk else CubeGuideColors.TextMuted
                        Box(
                            modifier = Modifier
                                .size(36.dp)
                                .clip(CircleShape)
                                .background(bg),
                            contentAlignment = Alignment.Center
                        ) {
                            Text(
                                text = face.code.toString(),
                                style = MaterialTheme.typography.labelLarge,
                                color = ink
                            )
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Live 3x3 Preview Swatch (explicit '?' for UNKNOWN) + Plain-Language Rotation Cue
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    LiveMiniGrid3x3(
                        colors = state.liveFeedback?.provisionalColors ?: List(9) { null },
                        showGlyphs = showColorblindGlyphs,
                        modifier = Modifier.size(64.dp)
                    )
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "${state.activeFace.displayName} Face (${state.activeFace.code})",
                            style = MaterialTheme.typography.titleMedium,
                            color = CubeGuideColors.TextPrimary
                        )
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = scanTurnInstruction(state.activeFace, state.capturedCount),
                            style = MaterialTheme.typography.bodyMedium,
                            color = CubeGuideColors.TextSecondary
                        )
                        Spacer(Modifier.height(6.dp))
                        LinearProgressIndicator(
                            progress = { state.liveFeedback?.holdProgress ?: 0f },
                            color = if (scanState == ScannerState.CAPTURED || scanState == ScannerState.READY_TO_CAPTURE) {
                                CubeGuideColors.SuccessGreen
                            } else {
                                CubeGuideColors.AccentCyan
                            },
                            trackColor = CubeGuideColors.Surface2,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(4.dp)
                                .clip(RoundedCornerShape(2.dp))
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Action Row: Rescan + Validated Manual Capture
                val canCapture = state.liveFeedback?.canManualCapture == true
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    OutlinedButton(
                        onClick = {
                            analyzer.resetHold()
                            onRescanFace()
                        },
                        shape = RoundedCornerShape(24.dp),
                        border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Refresh,
                            contentDescription = null,
                            tint = CubeGuideColors.TextPrimary,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Rescan", color = CubeGuideColors.TextPrimary)
                    }

                    Button(
                        onClick = {
                            when (val decision = analyzer.validateManualCapture(state.liveFeedback)) {
                                is ManualCaptureDecision.Accepted -> onManualCaptureAccepted(decision.observation)
                                is ManualCaptureDecision.Rejected -> onManualCaptureRejected(decision.reason)
                            }
                        },
                        shape = RoundedCornerShape(24.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (canCapture) CubeGuideColors.AccentCyan else CubeGuideColors.Surface2,
                            contentColor = if (canCapture) CubeGuideColors.AccentCyanInk else CubeGuideColors.TextSecondary
                        ),
                        modifier = Modifier
                            .weight(1.3f)
                            .height(48.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.CameraAlt,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Capture Now")
                    }
                }
            }
        }
    }
}

@Composable
private fun ScannerReticleCanvas(
    bracketColor: Color,
    holdProgress: Float,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height
        val cornerLen = w * 0.16f
        val stroke = 3.5.dp.toPx()

        // Inner 3x3 hairline grid
        val gridColor = Color.White.copy(alpha = 0.28f)
        for (i in 1..2) {
            val x = w * i / 3f
            val y = h * i / 3f
            drawLine(gridColor, Offset(x, 0f), Offset(x, h), strokeWidth = 1.dp.toPx())
            drawLine(gridColor, Offset(0f, y), Offset(w, y), strokeWidth = 1.dp.toPx())
        }

        // Four outer corner alignment brackets
        fun bracket(x: Float, y: Float, dx: Float, dy: Float) {
            drawLine(bracketColor, Offset(x, y), Offset(x + dx, y), strokeWidth = stroke, cap = StrokeCap.Round)
            drawLine(bracketColor, Offset(x, y), Offset(x, y + dy), strokeWidth = stroke, cap = StrokeCap.Round)
        }
        bracket(0f, 0f, cornerLen, cornerLen)
        bracket(w, 0f, -cornerLen, cornerLen)
        bracket(w, h, -cornerLen, -cornerLen)
        bracket(0f, h, cornerLen, -cornerLen)

        if (holdProgress > 0.05f) {
            drawLine(
                color = CubeGuideColors.SuccessGreen,
                start = Offset(0f, h + 8.dp.toPx()),
                end = Offset(w * holdProgress, h + 8.dp.toPx()),
                strokeWidth = 3.dp.toPx(),
                cap = StrokeCap.Round
            )
        }
    }
}

@Composable
private fun LiveMiniGrid3x3(
    colors: List<CubeColor?>,
    showGlyphs: Boolean,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier
            .clip(RoundedCornerShape(10.dp))
            .background(CubeGuideColors.BgBase)
            .border(1.dp, CubeGuideColors.BorderSubtle, RoundedCornerShape(10.dp))
            .padding(4.dp),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        for (r in 0..2) {
            Row(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                for (c in 0..2) {
                    val tile = colors.getOrNull(r * 3 + c)
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxSize()
                            .clip(RoundedCornerShape(3.dp))
                            .background(if (tile != null) Color(tile.argbHex) else CubeGuideColors.Surface2),
                        contentAlignment = Alignment.Center
                    ) {
                        if (tile == null) {
                            Text(
                                text = "?",
                                style = MaterialTheme.typography.labelMedium,
                                color = CubeGuideColors.TextMuted
                            )
                        } else if (showGlyphs) {
                            Text(
                                text = tile.colorblindGlyph,
                                style = MaterialTheme.typography.labelMedium,
                                color = if (tile.glyphDarkInk) CubeGuideColors.BgBase else Color.White
                            )
                        }
                    }
                }
            }
        }
    }
}

@Composable
private fun CameraPermissionGate(
    onRequestPermission: () -> Unit,
    onManualFallback: () -> Unit,
    onClose: () -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(24.dp),
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Icon(
            imageVector = Icons.Outlined.CameraAlt,
            contentDescription = null,
            tint = CubeGuideColors.AccentCyan,
            modifier = Modifier.size(48.dp)
        )
        Spacer(Modifier.height(16.dp))
        Text(
            text = "Camera Access Needed",
            style = MaterialTheme.typography.headlineMedium,
            color = CubeGuideColors.TextPrimary
        )
        Spacer(Modifier.height(8.dp))
        Text(
            text = "CubeGuide scans your Rubik's Cube and renders live AR arrows completely offline on your device. No camera frames ever leave your phone.",
            style = MaterialTheme.typography.bodyLarge,
            color = CubeGuideColors.TextSecondary,
            textAlign = TextAlign.Center
        )
        Spacer(Modifier.height(24.dp))
        Button(
            onClick = onRequestPermission,
            shape = RoundedCornerShape(28.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = CubeGuideColors.AccentCyan,
                contentColor = CubeGuideColors.AccentCyanInk
            ),
            modifier = Modifier.fillMaxWidth().height(56.dp)
        ) {
            Text("Allow Camera")
        }
        Spacer(Modifier.height(12.dp))
        OutlinedButton(
            onClick = onManualFallback,
            shape = RoundedCornerShape(28.dp),
            border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive),
            modifier = Modifier.fillMaxWidth().height(48.dp)
        ) {
            Text("Enter Cube Manually", color = CubeGuideColors.TextPrimary)
        }
        Spacer(Modifier.height(8.dp))
        OutlinedButton(
            onClick = onClose,
            shape = RoundedCornerShape(28.dp),
            border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
            modifier = Modifier.fillMaxWidth().height(44.dp)
        ) {
            Text("Back", color = CubeGuideColors.TextSecondary)
        }
    }
}

private fun scannerStateLabel(state: ScannerState): String = when (state) {
    ScannerState.SEARCHING_FOR_CUBE -> "Searching"
    ScannerState.CUBE_DETECTED -> "Cube Detected"
    ScannerState.ALIGNING -> "Align Cube"
    ScannerState.ANALYZING_COLORS -> "Analyzing"
    ScannerState.LOW_CONFIDENCE -> "Low Confidence"
    ScannerState.READY_TO_CAPTURE -> "Ready"
    ScannerState.CAPTURED -> "Captured"
    ScannerState.WAITING_FOR_NEXT_FACE -> "Next Face"
}

private fun scanTurnInstruction(face: Face, capturedCount: Int): String = when (face) {
    Face.F -> if (capturedCount == 0) "Hold the Front face flat inside the guide" else "Show the Front face"
    Face.R -> "Rotate cube left 90° to show the Right face"
    Face.B -> "Rotate cube left 90° again to show the Back face"
    Face.L -> "Rotate cube left 90° again to show the Left face"
    Face.U -> "Return to Front, then tilt top toward camera (Up face)"
    Face.D -> "Return to Front, then tilt bottom toward camera (Down face)"
}
