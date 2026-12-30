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
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.system.ThermalTier
import com.cubeguide.app.ui.ScannerUiState
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.camera.Camera2InteropHelper
import com.cubeguide.app.vision.camera.NormPoint
import com.cubeguide.app.vision.color.FaceLabObservation
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.CubeScanPipeline
import com.cubeguide.app.vision.tracking.ManualCaptureDecision
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScannerState
import java.util.concurrent.Executors
import kotlin.math.hypot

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
        // Full-bleed main 1x CameraX preview (zero fixed-box cropping; viewport size synced for FILL_CENTER mapping)
        AndroidView(
            modifier = Modifier
                .fillMaxSize()
                .onGloballyPositioned { coords ->
                    analyzer.updatePreviewViewport(coords.size.width, coords.size.height)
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
                                val tier = latestThermal.tier
                                val interval = tier.cvIntervalMs.coerceAtLeast(45L)
                                val maxCandidates = when (tier) {
                                    ThermalTier.COOL -> 6
                                    ThermalTier.WARM -> 5
                                    ThermalTier.HOT -> 4
                                    ThermalTier.CRITICAL -> 3
                                }
                                val fb = analyzer.analyzeFrame(
                                    image = imageProxy,
                                    minIntervalMs = interval,
                                    maxCandidates = maxCandidates
                                )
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

        val feedback = state.liveFeedback
        val scanState = feedback?.scannerState ?: ScannerState.SEARCHING_FOR_CUBE
        val accentColor = when (scanState) {
            ScannerState.CAPTURED, ScannerState.READY_TO_CAPTURE -> CubeGuideColors.SuccessGreen
            ScannerState.CUBE_DETECTED, ScannerState.ANALYZING_COLORS, ScannerState.WAITING_FOR_NEXT_FACE ->
                CubeGuideColors.AccentCyan
            ScannerState.ALIGNING, ScannerState.LOW_CONFIDENCE -> CubeGuideColors.WarningAmber
            ScannerState.SEARCHING_FOR_CUBE -> CubeGuideColors.BorderInteractive
        }

        // Full-Screen Dynamic Cube-Following Polygon & Perspective 3x3 Grid Overlay
        // (Zero fixed reticle box: adapts directly to the detected physical cube anywhere in view!)
        DynamicCubeTrackingOverlay(
            trackedQuadNorm = if (feedback?.quadDetected == true) feedback.trackedQuadPreviewNorm else null,
            accentColor = accentColor,
            holdProgress = feedback?.holdProgress ?: 0f,
            modifier = Modifier.fillMaxSize()
        )

        // Top Translucent Scrim Bar + Floating Status Pill (leaves entire camera center unobstructed)
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Surface(
                color = CubeGuideColors.HudScrim,
                border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
                shape = RoundedCornerShape(bottomStart = 20.dp, bottomEnd = 20.dp),
                modifier = Modifier.fillMaxWidth()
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
                            text = scannerStateLabel(scanState) + if (state.aeAwbLocked) " • Exposure Locked" else "",
                            style = MaterialTheme.typography.labelMedium,
                            color = accentColor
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

            Spacer(Modifier.height(12.dp))

            // Dynamic Plain-Language Status Pill
            val bannerText = state.manualCaptureError
                ?: feedback?.hintMessage
                ?: CubeScanPipeline.MSG_SEARCHING
            val pillColor = when {
                state.manualCaptureError != null -> CubeGuideColors.WarningAmber
                scanState == ScannerState.CAPTURED || scanState == ScannerState.READY_TO_CAPTURE ->
                    CubeGuideColors.SuccessGreen
                scanState == ScannerState.ALIGNING || scanState == ScannerState.LOW_CONFIDENCE ->
                    CubeGuideColors.WarningAmber
                scanState == ScannerState.CUBE_DETECTED ||
                    scanState == ScannerState.ANALYZING_COLORS ||
                    scanState == ScannerState.WAITING_FOR_NEXT_FACE ->
                    CubeGuideColors.AccentCyan
                else -> CubeGuideColors.TextPrimary
            }
            Surface(
                shape = RoundedCornerShape(20.dp),
                color = CubeGuideColors.HudScrim,
                border = BorderStroke(1.dp, CubeGuideColors.HudScrimRim),
                modifier = Modifier.padding(horizontal = 20.dp)
            ) {
                Text(
                    text = bannerText,
                    style = MaterialTheme.typography.bodyMedium,
                    color = pillColor,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 8.dp)
                )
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

        // Bottom Frosted Thumb-Zone Scan Sheet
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

                // Live Rectified 3x3 Preview Swatch + Natural Rotation Cue
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    LiveMiniGrid3x3(
                        colors = feedback?.provisionalColors ?: List(9) { null },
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
                            progress = { feedback?.holdProgress ?: 0f },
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

                // Action Row: Rescan + Validated Manual Capture Fallback
                val canCapture = feedback?.canManualCapture == true
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(12.dp)
                ) {
                    OutlinedButton(
                        onClick = {
                            if (state.singleRescanFace != null) {
                                analyzer.removeCapturedFace(state.singleRescanFace)
                            } else if (state.capturedCount <= 1) {
                                analyzer.resetHold()
                            } else {
                                val targetStep = if (state.capturedFaces.containsKey(state.activeFace)) {
                                    state.stepIndex
                                } else {
                                    (state.stepIndex - 1).coerceAtLeast(0)
                                }
                                analyzer.removeCapturedFace(Face.SCAN_ORDER[targetStep])
                            }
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
                            when (val decision = analyzer.validateManualCapture(feedback)) {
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

/**
 * Dynamic full-screen tracking overlay that surrounds the physically detected Rubik's Cube face
 * wherever it appears in the camera frame — adapting to position, scale, rotation, and perspective
 * tilt without any fixed center box.
 */
@Composable
private fun DynamicCubeTrackingOverlay(
    trackedQuadNorm: List<NormPoint>?,
    accentColor: Color,
    holdProgress: Float,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height

        if (trackedQuadNorm == null || trackedQuadNorm.size != 4) {
            // Subtle open-viewport ambient corner marks (wide, unobtrusive — NOT a mandatory box)
            val padX = w * 0.11f
            val topY = h * 0.20f
            val botY = h * 0.68f
            val tick = 18.dp.toPx()
            val ambient = Color.White.copy(alpha = 0.22f)
            val stroke = 2.dp.toPx()

            fun cornerTick(x: Float, y: Float, dx: Float, dy: Float) {
                drawLine(ambient, Offset(x, y), Offset(x + dx, y), strokeWidth = stroke, cap = StrokeCap.Round)
                drawLine(ambient, Offset(x, y), Offset(x, y + dy), strokeWidth = stroke, cap = StrokeCap.Round)
            }
            cornerTick(padX, topY, tick, tick)
            cornerTick(w - padX, topY, -tick, tick)
            cornerTick(w - padX, botY, -tick, -tick)
            cornerTick(padX, botY, tick, -tick)
            return@Canvas
        }

        val pts = trackedQuadNorm.map { Offset(it.x * w, it.y * h) }
        val pt2ds = pts.map { Pt2D(it.x.toDouble(), it.y.toDouble()) }

        // 1. Subtle translucent highlight inside the tracked cube face
        val quadPath = Path().apply {
            moveTo(pts[0].x, pts[0].y)
            lineTo(pts[1].x, pts[1].y)
            lineTo(pts[2].x, pts[2].y)
            lineTo(pts[3].x, pts[3].y)
            close()
        }
        drawPath(path = quadPath, color = accentColor.copy(alpha = 0.08f))

        // 2. Perspective-accurate 3x3 internal sticker grid projected through the tracked homography
        val gridLines = ProjectiveTransform.perspectiveGridLines(pt2ds)
        val gridColor = Color.White.copy(alpha = 0.42f)
        val gridStroke = 1.2.dp.toPx()
        for ((a, b) in gridLines) {
            drawLine(
                color = gridColor,
                start = Offset(a.x.toFloat(), a.y.toFloat()),
                end = Offset(b.x.toFloat(), b.y.toFloat()),
                strokeWidth = gridStroke
            )
        }

        // 3. Clean outer perimeter outline hugging the physical cube
        drawPath(
            path = quadPath,
            color = accentColor.copy(alpha = 0.85f),
            style = Stroke(width = 2.4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
        )

        // 4. Perspective-aligned luminous corner brackets along each detected cube corner
        val bracketStroke = 4.dp.toPx()
        for (i in 0 until 4) {
            val prev = pts[(i + 3) % 4]
            val curr = pts[i]
            val next = pts[(i + 1) % 4]
            val dPrev = Offset(prev.x - curr.x, prev.y - curr.y)
            val dNext = Offset(next.x - curr.x, next.y - curr.y)
            val lenPrev = hypot(dPrev.x.toDouble(), dPrev.y.toDouble()).toFloat().coerceAtLeast(1f)
            val lenNext = hypot(dNext.x.toDouble(), dNext.y.toDouble()).toFloat().coerceAtLeast(1f)
            val armPrev = (lenPrev * 0.22f).coerceIn(10.dp.toPx(), 28.dp.toPx())
            val armNext = (lenNext * 0.22f).coerceIn(10.dp.toPx(), 28.dp.toPx())

            drawLine(
                color = accentColor,
                start = curr,
                end = Offset(curr.x + dPrev.x / lenPrev * armPrev, curr.y + dPrev.y / lenPrev * armPrev),
                strokeWidth = bracketStroke,
                cap = StrokeCap.Round
            )
            drawLine(
                color = accentColor,
                start = curr,
                end = Offset(curr.x + dNext.x / lenNext * armNext, curr.y + dNext.y / lenNext * armNext),
                strokeWidth = bracketStroke,
                cap = StrokeCap.Round
            )
        }

        // 5. Perimeter progress trace directly around the detected cube edges while stabilizing
        val clampedProg = holdProgress.coerceIn(0f, 1f)
        if (clampedProg > 0.04f) {
            val edgeLengths = FloatArray(4) { i ->
                val a = pts[i]; val b = pts[(i + 1) % 4]
                hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()).toFloat()
            }
            val totalPerimeter = edgeLengths.sum().coerceAtLeast(1f)
            var remaining = totalPerimeter * clampedProg
            val progStroke = 4.2.dp.toPx()

            for (i in 0 until 4) {
                if (remaining <= 0f) break
                val a = pts[i]
                val b = pts[(i + 1) % 4]
                val segLen = edgeLengths[i].coerceAtLeast(1f)
                val frac = (remaining / segLen).coerceIn(0f, 1f)
                val endPt = Offset(a.x + (b.x - a.x) * frac, a.y + (b.y - a.y) * frac)
                drawLine(
                    color = CubeGuideColors.SuccessGreen,
                    start = a,
                    end = endPt,
                    strokeWidth = progStroke,
                    cap = StrokeCap.Round
                )
                remaining -= segLen
            }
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
    ScannerState.ALIGNING -> "Adjust Angle"
    ScannerState.ANALYZING_COLORS -> "Recognizing"
    ScannerState.LOW_CONFIDENCE -> "Low Confidence"
    ScannerState.READY_TO_CAPTURE -> "Recognized"
    ScannerState.CAPTURED -> "Captured"
    ScannerState.WAITING_FOR_NEXT_FACE -> "Next Face"
}

private fun scanTurnInstruction(face: Face, capturedCount: Int): String = when (face) {
    Face.F -> if (capturedCount == 0) "Hold your cube anywhere in view — detection is automatic" else "Show the Front face anywhere in view"
    Face.R -> "Rotate cube left 90° to show the Right face"
    Face.B -> "Rotate cube left 90° again to show the Back face"
    Face.L -> "Rotate cube left 90° again to show the Left face"
    Face.U -> "Return to Front, then tilt top toward camera (Up face)"
    Face.D -> "Return to Front, then tilt bottom toward camera (Down face)"
}
