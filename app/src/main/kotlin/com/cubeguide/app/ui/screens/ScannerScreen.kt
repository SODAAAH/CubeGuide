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
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.font.FontWeight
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
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScanGateStatus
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
    onManualCapture: () -> Unit,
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

    val analyzer = remember { CubeFaceAnalyzer(autoHoldMs = 340L) }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var cameraError by remember { mutableStateOf<String?>(null) }

    LaunchedEffect(state.activeFace) {
        analyzer.setTargetFace(state.activeFace)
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
        // Full-bleed CameraX preview
        AndroidView(
            modifier = Modifier.fillMaxSize(),
            factory = { ctx ->
                val previewView = PreviewView(ctx).apply {
                    implementationMode = PreviewView.ImplementationMode.PERFORMANCE
                    scaleType = PreviewView.ScaleType.FILL_CENTER
                }
                val cameraProviderFuture = ProcessCameraProvider.getInstance(ctx)
                cameraProviderFuture.addListener({
                    try {
                        val provider = cameraProviderFuture.get()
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
                        val imageAnalysis = ImageAnalysis.Builder()
                            .setResolutionSelector(resSelector)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                            .build()

                        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
                            try {
                                val interval = thermalState.tier.cvIntervalMs.coerceAtLeast(45L)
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
                        boundCamera = camera
                        val hw = Camera2InteropHelper.inspectCamera(camera, 640, 480)
                        onHardwareInfo(hw.hardwareLevelName)
                    } catch (t: Throwable) {
                        cameraError = t.message ?: "Unable to open rear camera"
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            }
        )

        // Centered 3x3 Alignment Reticle Overlay
        val gate = state.liveFeedback?.gateStatus ?: ScanGateStatus.SEARCHING
        val bracketColor = when (gate) {
            ScanGateStatus.LOCKED -> CubeGuideColors.SuccessGreen
            ScanGateStatus.HOLD_STEADY -> CubeGuideColors.AccentCyan
            ScanGateStatus.GLARE_DETECTED, ScanGateStatus.BLURRY -> CubeGuideColors.WarningAmber
            ScanGateStatus.SEARCHING -> CubeGuideColors.BorderInteractive
        }

        Box(
            modifier = Modifier
                .fillMaxSize()
                .padding(bottom = 120.dp),
            contentAlignment = Alignment.Center
        ) {
            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                // Floating Glare/Blur Micro-Pill above reticle
                val feedback = state.liveFeedback
                if (feedback != null) {
                    val pillColor = when (feedback.gateStatus) {
                        ScanGateStatus.GLARE_DETECTED, ScanGateStatus.BLURRY -> CubeGuideColors.WarningAmber
                        ScanGateStatus.LOCKED -> CubeGuideColors.SuccessGreen
                        else -> CubeGuideColors.TextPrimary
                    }
                    Surface(
                        shape = RoundedCornerShape(18.dp),
                        color = CubeGuideColors.HudScrim,
                        border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim)
                    ) {
                        Text(
                            text = feedback.hintMessage,
                            style = MaterialTheme.typography.bodyMedium,
                            color = pillColor,
                            modifier = Modifier.padding(horizontal = 14.dp, vertical = 7.dp)
                        )
                    }
                    Spacer(Modifier.height(14.dp))
                }

                // 3x3 Reticle (62% width)
                Box(
                    modifier = Modifier
                        .fillMaxWidth(0.66f)
                        .aspectRatio(1f)
                ) {
                    ScannerReticleCanvas(
                        bracketColor = bracketColor,
                        holdProgress = state.liveFeedback?.holdProgress ?: 0f,
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }
        }

        // Top Translucent Scrim Bar (Close, Progress Pill, Torch)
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
                    if (state.aeAwbLocked) {
                        Text(
                            text = "AE/AWB Locked",
                            style = MaterialTheme.typography.labelMedium,
                            color = CubeGuideColors.SuccessGreen
                        )
                    }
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

        // Camera Error Banner if hardware unavailable (e.g. emulator without back camera)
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

                // Live 3x3 Preview Swatch + Plain-Language Rotation Cue
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    LiveMiniGrid3x3(
                        colors = state.liveFeedback?.provisionalColors ?: List(9) { CubeColor.WHITE },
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
                            color = if (gate == ScanGateStatus.LOCKED) CubeGuideColors.SuccessGreen else CubeGuideColors.AccentCyan,
                            trackColor = CubeGuideColors.Surface2,
                            modifier = Modifier
                                .fillMaxWidth()
                                .height(4.dp)
                                .clip(RoundedCornerShape(2.dp))
                        )
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Action Row: Rescan + Manual Capture fallback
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
                        onClick = onManualCapture,
                        enabled = state.liveFeedback != null,
                        shape = RoundedCornerShape(24.dp),
                        colors = ButtonDefaults.buttonColors(
                            containerColor = CubeGuideColors.AccentCyan,
                            contentColor = CubeGuideColors.AccentCyanInk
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
    colors: List<CubeColor>,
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
                    val tile = colors.getOrElse(r * 3 + c) { CubeColor.WHITE }
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxSize()
                            .clip(RoundedCornerShape(3.dp))
                            .background(Color(tile.argbHex)),
                        contentAlignment = Alignment.Center
                    ) {
                        if (showGlyphs) {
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

private fun scanTurnInstruction(face: Face, capturedCount: Int): String = when (face) {
    Face.F -> if (capturedCount == 0) "Hold the Front face flat inside the guide" else "Show the Front face"
    Face.R -> "Rotate cube left 90° to show the Right face"
    Face.B -> "Rotate cube left 90° again to show the Back face"
    Face.L -> "Rotate cube left 90° again to show the Left face"
    Face.U -> "Return to Front, then tilt top toward camera (Up face)"
    Face.D -> "Return to Front, then tilt bottom toward camera (Down face)"
}
