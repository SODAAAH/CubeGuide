package com.cubeguide.app.ui.screens

import android.Manifest
import android.content.Intent
import android.content.pm.PackageManager
import android.net.Uri
import android.provider.Settings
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
import androidx.compose.foundation.Image
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.rememberScrollState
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
import androidx.compose.material.icons.outlined.Check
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
import androidx.compose.ui.graphics.ImageBitmap
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.StrokeCap
import androidx.compose.ui.graphics.StrokeJoin
import androidx.compose.ui.graphics.asImageBitmap
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.layout.ContentScale
import androidx.compose.ui.layout.onGloballyPositioned
import androidx.compose.ui.platform.LocalContext
import androidx.compose.ui.text.style.TextAlign
import androidx.compose.ui.unit.dp
import androidx.compose.ui.viewinterop.AndroidView
import androidx.core.content.ContextCompat
import androidx.lifecycle.compose.LocalLifecycleOwner
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.Face
import com.cubeguide.app.simulator.VirtualCubeCameraFrameSource
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.system.ThermalTier
import com.cubeguide.app.ui.ScannerUiState
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.camera.Camera2InteropHelper
import com.cubeguide.app.vision.camera.CameraHardwareProfile
import com.cubeguide.app.vision.tracking.CubeFaceAnalyzer
import com.cubeguide.app.vision.tracking.CubeScanPipeline
import com.cubeguide.app.vision.tracking.FaceOverlayStatus
import com.cubeguide.app.vision.tracking.ManualCaptureDecision
import com.cubeguide.app.vision.tracking.ObservedFaceAdjacency
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.Pt2D
import com.cubeguide.app.vision.tracking.RegisteredFaceRecord
import com.cubeguide.app.vision.tracking.ScanFrameFeedback
import com.cubeguide.app.vision.tracking.ScannerState
import com.cubeguide.app.vision.tracking.TrackedFaceOverlay
import kotlinx.coroutines.Dispatchers
import kotlinx.coroutines.delay
import kotlinx.coroutines.withContext
import org.opencv.core.CvType
import org.opencv.core.Mat
import java.util.concurrent.Executors
import kotlin.math.hypot

@Composable
fun ScannerScreen(
    state: ScannerUiState,
    thermalState: ThermalStateSnapshot,
    runtimeProfile: AdaptiveRuntimeProfile,
    showColorblindGlyphs: Boolean,
    onCameraInspected: (CameraHardwareProfile) -> Unit,
    onHardwareInfo: (String) -> Unit,
    onAeAwbLocked: (Boolean) -> Unit,
    onFrameFeedback: (ScanFrameFeedback, List<ObservedFaceAdjacency>) -> Unit,
    onToggleTorch: () -> Unit,
    onSelectSlotToRescan: (Int) -> Unit,
    onCancelSlotRescan: () -> Unit,
    onUndoLastFace: () -> Unit,
    onResetAllFaces: () -> Unit,
    onManualRecordCaptured: (RegisteredFaceRecord, List<ObservedFaceAdjacency>) -> Unit,
    onManualCaptureRejected: (String) -> Unit,
    onOpenManualSetup: () -> Unit,
    onClose: () -> Unit,
    virtualCameraSource: VirtualCubeCameraFrameSource? = null,
    onVirtualCameraFaceSelected: (Face, Boolean) -> Unit = { _, _ -> },
    onSwitchToPhysicalCamera: () -> Unit = {}
) {
    val context = LocalContext.current
    val lifecycleOwner = LocalLifecycleOwner.current

    var hasPermission by remember {
        mutableStateOf(
            ContextCompat.checkSelfPermission(context, Manifest.permission.CAMERA) == PackageManager.PERMISSION_GRANTED
        )
    }
    var permissionRequestedOnce by remember { mutableStateOf(false) }
    val permissionLauncher = rememberLauncherForActivityResult(
        ActivityResultContracts.RequestPermission()
    ) { granted ->
        hasPermission = granted
        permissionRequestedOnce = true
    }

    if (!hasPermission && virtualCameraSource == null) {
        CameraPermissionGate(
            permissionPreviouslyDenied = permissionRequestedOnce,
            onRequestPermission = { permissionLauncher.launch(Manifest.permission.CAMERA) },
            onOpenAppSettings = {
                try {
                    val intent = Intent(
                        Settings.ACTION_APPLICATION_DETAILS_SETTINGS,
                        Uri.fromParts("package", context.packageName, null)
                    ).addFlags(Intent.FLAG_ACTIVITY_NEW_TASK)
                    context.startActivity(intent)
                } catch (_: Throwable) {
                }
            },
            onManualFallback = onOpenManualSetup,
            onClose = onClose
        )
        return
    }

    val sharedNeural = remember(context) {
        (context.applicationContext as? com.cubeguide.app.CubeGuideApplication)?.sharedNeuralDetector
    }
    val sharedCubeBbox = remember(context) {
        (context.applicationContext as? com.cubeguide.app.CubeGuideApplication)?.sharedCubeBboxDetector
    }
    val analyzer = remember(sharedNeural, sharedCubeBbox) {
        CubeFaceAnalyzer(
            autoHoldMs = 440L,
            orderIndependentMode = true,
            neuralDetector = sharedNeural,
            cubeBboxDetector = sharedCubeBbox
        )
    }
    val analysisExecutor = remember { Executors.newSingleThreadExecutor() }
    var boundCamera by remember { mutableStateOf<Camera?>(null) }
    var boundImageAnalysis by remember { mutableStateOf<ImageAnalysis?>(null) }
    var isDisposed by remember { mutableStateOf(false) }
    var cameraError by remember { mutableStateOf<String?>(null) }

    val latestThermal by rememberUpdatedState(thermalState)
    val latestProfile by rememberUpdatedState(runtimeProfile)
    val latestReconstructing by rememberUpdatedState(state.isReconstructing)

    // Restore previously captured faces when returning from VerificationScreen for single-face rescan
    LaunchedEffect(Unit) {
        if (state.registeredFaces.isNotEmpty() || state.rescanningSlotId != null) {
            analyzer.restoreRegistry(state.registeredFaces.values, state.rescanningSlotId)
        }
    }

    // Keep analyzer's targeted single-face rescan slot synchronized with UI selection
    LaunchedEffect(state.rescanningSlotId) {
        val target = state.rescanningSlotId
        if (target != null) {
            analyzer.beginSingleFaceRescan(target)
        } else {
            analyzer.cancelSingleFaceRescan()
        }
    }

    // Lock hardware AE & AWB once the first unique face is captured so lighting stays consistent across all 6 faces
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
            isDisposed = true
            analyzer.markClosing()
            try {
                boundImageAnalysis?.clearAnalyzer()
            } catch (_: Throwable) {
            }
            try {
                boundCamera?.cameraControl?.enableTorch(false)
            } catch (_: Throwable) {
            }
            try {
                analysisExecutor.execute { analyzer.release() }
            } catch (_: Throwable) {
                analyzer.release()
            }
            analysisExecutor.shutdown()
        }
    }

    var virtualTiltOblique by remember { mutableStateOf(false) }
    var virtualAutoCycle by remember { mutableStateOf(false) }
    var virtualSelectedFace by remember { mutableStateOf(Face.F) }

    Box(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
    ) {
        // Live Camera Feed: EITHER Virtual-Camera RGB frame source (pixel-only, zero GT injection)
        // OR real physical CameraX PreviewView + ImageAnalysis.
        if (virtualCameraSource != null) {
            var virtualBitmap by remember { mutableStateOf<ImageBitmap?>(null) }

            LaunchedEffect(virtualCameraSource, virtualAutoCycle, virtualTiltOblique) {
                withContext(Dispatchers.Default) {
                    OpenCvInitializer.ensureInitialized()
                    val order = listOf(Face.F, Face.R, Face.B, Face.L, Face.U, Face.D)
                    var faceIdx = 0
                    var tick = 0L
                    while (!isDisposed) {
                        if (virtualAutoCycle && tick % 12L == 0L) {
                            val nextFace = order[faceIdx % order.size]
                            faceIdx++
                            virtualSelectedFace = nextFace
                            onVirtualCameraFaceSelected(nextFace, virtualTiltOblique)
                        }
                        if (!latestReconstructing) {
                            val nowMs = System.currentTimeMillis()
                            val packet = virtualCameraSource.nextFrame(nowMs)
                            val p = packet.patch
                            val argb = IntArray(p.width * p.height)
                            var pi = 0
                            for (i in argb.indices) {
                                val r = p.rgb[pi++].toInt() and 0xFF
                                val g = p.rgb[pi++].toInt() and 0xFF
                                val b = p.rgb[pi++].toInt() and 0xFF
                                argb[i] = (0xFF shl 24) or (r shl 16) or (g shl 8) or b
                            }
                            val bmp = android.graphics.Bitmap.createBitmap(
                                argb,
                                p.width,
                                p.height,
                                android.graphics.Bitmap.Config.ARGB_8888
                            )
                            val mat = Mat(p.height, p.width, CvType.CV_8UC3)
                            val fb: ScanFrameFeedback?
                            val adj: List<ObservedFaceAdjacency>
                            try {
                                mat.put(0, 0, p.rgb)
                                fb = analyzer.analyzeRgbMat(
                                    rgb = mat,
                                    nowMs = nowMs,
                                    maxCandidates = latestProfile.scannerMaxCandidates,
                                    enableMultiScaleHalfPass = latestProfile.enableMultiScaleHalfPass,
                                    runtimeProfile = latestProfile
                                )
                                adj = analyzer.observedAdjacencies()
                            } finally {
                                mat.release()
                            }
                            withContext(Dispatchers.Main) {
                                if (!isDisposed) {
                                    virtualBitmap = bmp.asImageBitmap()
                                    if (fb != null) onFrameFeedback(fb, adj)
                                }
                            }
                        }
                        tick++
                        delay(80L)
                    }
                }
            }

            Box(
                modifier = Modifier
                    .fillMaxSize()
                    .onGloballyPositioned { coords ->
                        analyzer.updatePreviewViewport(coords.size.width, coords.size.height)
                    }
            ) {
                virtualBitmap?.let { bmp ->
                    Image(
                        bitmap = bmp,
                        contentDescription = "Virtual Camera Feed",
                        contentScale = ContentScale.Crop,
                        modifier = Modifier.fillMaxSize()
                    )
                }
            }
        } else {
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
                    if (isDisposed) return@addListener
                    try {
                        val provider = cameraProviderFuture.get()
                        val targetW = latestProfile.scannerAnalysisWidth
                        val targetH = latestProfile.scannerAnalysisHeight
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
                        val imageAnalysis = ImageAnalysis.Builder()
                            .setResolutionSelector(analysisSelector)
                            .setBackpressureStrategy(ImageAnalysis.STRATEGY_KEEP_ONLY_LATEST)
                            .setOutputImageFormat(ImageAnalysis.OUTPUT_IMAGE_FORMAT_YUV_420_888)
                            .build()
                        boundImageAnalysis = imageAnalysis

                        imageAnalysis.setAnalyzer(analysisExecutor) { imageProxy ->
                            try {
                                if (isDisposed || latestReconstructing) return@setAnalyzer
                                val prof = latestProfile
                                val tier = latestThermal.tier
                                val interval = maxOf(prof.scannerMinIntervalMs, tier.cvIntervalMs)
                                val maxCandidates = minOf(
                                    prof.scannerMaxCandidates,
                                    when (tier) {
                                        ThermalTier.COOL -> 6
                                        ThermalTier.WARM -> 5
                                        ThermalTier.HOT -> 4
                                        ThermalTier.CRITICAL -> 3
                                    }
                                )
                                val fb = analyzer.analyzeFrame(
                                    image = imageProxy,
                                    minIntervalMs = interval,
                                    maxCandidates = maxCandidates,
                                    enableMultiScaleHalfPass = prof.enableMultiScaleHalfPass,
                                    runtimeProfile = prof
                                )
                                if (fb != null && !isDisposed) {
                                    val adj = analyzer.observedAdjacencies()
                                    ContextCompat.getMainExecutor(ctx).execute {
                                        if (!isDisposed) {
                                            onFrameFeedback(fb, adj)
                                        }
                                    }
                                }
                            } catch (t: Throwable) {
                                android.util.Log.w("CubeGuideScan", "Frame analysis interrupted", t)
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
                        try {
                            camera.cameraControl.setZoomRatio(1.0f)
                        } catch (_: Throwable) {
                        }
                        boundCamera = camera
                        val hw = Camera2InteropHelper.inspectCamera(camera, targetW, targetH)
                        onCameraInspected(hw)
                        onHardwareInfo(hw.hardwareLevelName)
                    } catch (t: Throwable) {
                        cameraError = t.message ?: "Unable to open rear camera"
                    }
                }, ContextCompat.getMainExecutor(ctx))
                previewView
            }
        )
        }

        val feedback = state.liveFeedback
        val scanState = if (state.isReconstructing) {
            ScannerState.ALL_CAPTURED
        } else {
            feedback?.scannerState ?: ScannerState.SEARCHING_FOR_CUBE
        }
        val accentColor = when (scanState) {
            ScannerState.CAPTURED, ScannerState.READY_TO_CAPTURE, ScannerState.ALL_CAPTURED ->
                CubeGuideColors.SuccessGreen
            ScannerState.CUBE_DETECTED, ScannerState.ANALYZING_COLORS, ScannerState.WAITING_FOR_NEXT_FACE ->
                CubeGuideColors.AccentCyan
            ScannerState.ALREADY_SCANNED -> CubeGuideColors.TextSecondary
            ScannerState.ALIGNING, ScannerState.LOW_CONFIDENCE -> CubeGuideColors.WarningAmber
            ScannerState.SEARCHING_FOR_CUBE -> CubeGuideColors.BorderInteractive
        }

        // Full-Screen Dynamic Multi-Face Overlay (supports 1, 2, or 3 visible faces simultaneously)
        DynamicMultiFaceOverlay(
            trackedFaces = feedback?.trackedFaces ?: emptyList(),
            modifier = Modifier.fillMaxSize()
        )

        // Top Translucent Scrim Bar + Floating Contextual Status Pill
        Column(
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.TopCenter),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Surface(
                color = CubeGuideColors.HudScrim,
                shape = com.cubeguide.app.ui.theme.CubeGuideCustomShapes.TopBarDock,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier
                        .statusBarsPadding()
                        .padding(horizontal = 10.dp, vertical = 6.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        IconButton(onClick = onClose, modifier = Modifier.size(48.dp)) {
                            Icon(
                                imageVector = Icons.Outlined.Close,
                                contentDescription = "Close scanner",
                                tint = MaterialTheme.colorScheme.onSurface
                            )
                        }

                        Column(
                            horizontalAlignment = Alignment.CenterHorizontally,
                            modifier = Modifier.weight(1f).padding(horizontal = 6.dp)
                        ) {
                            val headerText = if (state.rescanningSlotId != null) {
                                val rec = state.registeredFaces[state.rescanningSlotId]
                                val colorName = rec?.displayColor?.displayName ?: "Selected"
                                "Rescanning $colorName face"
                            } else {
                                "${state.capturedCount} of 6 faces scanned"
                            }
                            Text(
                                text = headerText,
                                style = MaterialTheme.typography.titleSmall,
                                color = MaterialTheme.colorScheme.onSurface,
                                maxLines = 1
                            )
                            Text(
                                text = scannerStateLabel(scanState, state.isReconstructing) +
                                    if (state.aeAwbLocked) " • Exposure locked" else "",
                                style = MaterialTheme.typography.labelSmall,
                                color = accentColor,
                                maxLines = 1
                            )
                            Spacer(Modifier.height(5.dp))
                            LinearProgressIndicator(
                                progress = { (state.capturedCount / 6f).coerceIn(0f, 1f) },
                                color = if (state.capturedCount >= 6) CubeGuideColors.SuccessGreen else MaterialTheme.colorScheme.primary,
                                trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                                modifier = Modifier
                                    .fillMaxWidth(0.75f)
                                    .height(4.dp)
                                    .clip(MaterialTheme.shapes.extraSmall)
                            )
                        }

                        IconButton(onClick = onToggleTorch, modifier = Modifier.size(48.dp)) {
                            Icon(
                                imageVector = if (state.torchEnabled) Icons.Outlined.FlashOn else Icons.Outlined.FlashOff,
                                contentDescription = if (state.torchEnabled) "Turn off flashlight" else "Turn on flashlight",
                                tint = if (state.torchEnabled) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.onSurface
                            )
                        }
                    }
                }
            }

            Spacer(Modifier.height(12.dp))

            val bannerText = when {
                state.isReconstructing -> "Checking complete cube state..."
                state.manualCaptureError != null -> state.manualCaptureError
                state.rescanningSlotId != null -> {
                    val rec = state.registeredFaces[state.rescanningSlotId]
                    val name = rec?.displayColor?.displayName ?: "selected"
                    feedback?.hintMessage?.takeIf { scanState != ScannerState.SEARCHING_FOR_CUBE }
                        ?: "Show the $name face to replace it."
                }
                else -> feedback?.hintMessage ?: CubeScanPipeline.MSG_SEARCHING_SHORT
            }
            val pillColor = when {
                state.isReconstructing || scanState == ScannerState.ALL_CAPTURED ||
                    scanState == ScannerState.CAPTURED || scanState == ScannerState.READY_TO_CAPTURE ->
                    CubeGuideColors.SuccessGreen
                state.manualCaptureError != null || scanState == ScannerState.ALIGNING ||
                    scanState == ScannerState.LOW_CONFIDENCE ->
                    CubeGuideColors.WarningAmber
                scanState == ScannerState.ALREADY_SCANNED -> CubeGuideColors.TextSecondary
                scanState == ScannerState.CUBE_DETECTED || scanState == ScannerState.ANALYZING_COLORS ->
                    CubeGuideColors.AccentCyan
                else -> CubeGuideColors.TextPrimary
            }
            Surface(
                shape = MaterialTheme.shapes.small,
                color = CubeGuideColors.HudScrim,
                modifier = Modifier.padding(horizontal = 20.dp)
            ) {
                Text(
                    text = bannerText,
                    style = MaterialTheme.typography.bodySmall,
                    color = pillColor,
                    textAlign = TextAlign.Center,
                    modifier = Modifier.padding(horizontal = 14.dp, vertical = 8.dp)
                )
            }
        }

        // Camera Error Banner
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

        // Bottom Material 3 Tonal Unique-Face Progress Dock
        Surface(
            color = MaterialTheme.colorScheme.surfaceContainer,
            shape = com.cubeguide.app.ui.theme.CubeGuideCustomShapes.BottomDock,
            modifier = Modifier
                .fillMaxWidth()
                .align(Alignment.BottomCenter)
        ) {
            Column(
                modifier = Modifier
                    .navigationBarsPadding()
                    .padding(horizontal = 20.dp, vertical = 14.dp)
            ) {
                // 6 Unique-Face Identity Indicators (order-independent; tap any scanned circle to rescan that face!)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    for (slotId in 0 until 6) {
                        val rec = state.registeredFaces[slotId]
                        val isRescanning = state.rescanningSlotId == slotId
                        val isCurrentlyMatched = feedback?.matchedExistingSlotId == slotId
                        val fillColor = when {
                            rec != null -> Color(rec.displayColor?.argbHex ?: rec.displayArgb)
                            else -> CubeGuideColors.Surface2
                        }
                        val borderColor = when {
                            isRescanning -> CubeGuideColors.WarningAmber
                            isCurrentlyMatched -> CubeGuideColors.AccentCyan
                            rec != null -> CubeGuideColors.SuccessGreen
                            else -> CubeGuideColors.BorderInteractive
                        }
                        val borderWidth = if (isRescanning || isCurrentlyMatched) 2.5.dp else 1.5.dp
                        val inkColor = if (rec?.displayColor?.glyphDarkInk == true ||
                            (rec != null && rec.normalizedCenterLab.l > 68.0)
                        ) {
                            CubeGuideColors.BgBase
                        } else {
                            Color.White
                        }

                        Box(
                            modifier = Modifier
                                .size(40.dp)
                                .clip(CircleShape)
                                .background(fillColor)
                                .border(borderWidth, borderColor, CircleShape)
                                .clickable(enabled = rec != null) {
                                    onSelectSlotToRescan(slotId)
                                },
                            contentAlignment = Alignment.Center
                        ) {
                            if (rec != null) {
                                if (showColorblindGlyphs && rec.displayColor != null) {
                                    Text(
                                        text = rec.displayColor.colorblindGlyph,
                                        style = MaterialTheme.typography.labelLarge,
                                        color = inkColor
                                    )
                                } else {
                                    Icon(
                                        imageVector = if (isRescanning) Icons.Outlined.Refresh else Icons.Outlined.Check,
                                        contentDescription = "Rescan ${rec.displayColor?.displayName ?: "face"}",
                                        tint = inkColor,
                                        modifier = Modifier.size(18.dp)
                                    )
                                }
                            } else {
                                Box(
                                    modifier = Modifier
                                        .size(6.dp)
                                        .clip(CircleShape)
                                        .background(CubeGuideColors.TextMuted.copy(alpha = 0.5f))
                                )
                            }
                        }
                    }
                }

                Spacer(Modifier.height(12.dp))

                // Live 3x3 Preview Swatch + Order-Free Guidance Subtitle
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
                        val title = when {
                            state.isReconstructing -> "Building 3D Cube"
                            state.rescanningSlotId != null -> "Rescanning Selected Face"
                            state.capturedCount == 0 -> "Show Any Side"
                            state.capturedCount < 6 -> "${6 - state.capturedCount} Side${if (6 - state.capturedCount == 1) "" else "s"} Left"
                            else -> "All 6 Faces Scanned"
                        }
                        val subtitle = when {
                            state.isReconstructing -> "Reconstructing orientation and validating state"
                            state.rescanningSlotId != null -> "Show the face to replace, or tap Cancel below"
                            state.capturedCount == 0 -> "Rotate freely in any order — CubeGuide identifies every side automatically"
                            else -> "Rotate freely to show unscanned sides, or tap any colored circle to rescan it"
                        }
                        Text(
                            text = title,
                            style = MaterialTheme.typography.titleMedium,
                            color = CubeGuideColors.TextPrimary
                        )
                        Spacer(Modifier.height(2.dp))
                        Text(
                            text = subtitle,
                            style = MaterialTheme.typography.bodySmall,
                            color = CubeGuideColors.TextSecondary
                        )
                        Spacer(Modifier.height(6.dp))
                        LinearProgressIndicator(
                            progress = {
                                if (state.isReconstructing) 1f else (feedback?.holdProgress ?: 0f)
                            },
                            color = if (scanState == ScannerState.CAPTURED ||
                                scanState == ScannerState.READY_TO_CAPTURE ||
                                state.isReconstructing
                            ) {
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

                // Action Row: Undo/Cancel/Reset + Validated Manual Capture Fallback
                val canCapture = feedback?.canManualCapture == true && !state.isReconstructing
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    OutlinedButton(
                        onClick = {
                            if (state.rescanningSlotId != null) {
                                analyzer.cancelSingleFaceRescan()
                                onCancelSlotRescan()
                            } else if (state.capturedCount > 0) {
                                analyzer.removeLastRegisteredFace()
                                onUndoLastFace()
                            } else {
                                analyzer.resetHold()
                                onResetAllFaces()
                            }
                        },
                        shape = MaterialTheme.shapes.small,
                        border = BorderStroke(1.dp, MaterialTheme.colorScheme.outlineVariant),
                        modifier = Modifier
                            .weight(1f)
                            .height(48.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.Refresh,
                            contentDescription = null,
                            tint = MaterialTheme.colorScheme.onSurface,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text(
                            text = when {
                                state.rescanningSlotId != null -> "Cancel"
                                state.capturedCount > 0 -> "Undo Last"
                                else -> "Reset"
                            },
                            color = MaterialTheme.colorScheme.onSurface
                        )
                    }

                    Button(
                        onClick = {
                            when (val decision = analyzer.validateManualCapture(feedback)) {
                                is ManualCaptureDecision.AcceptedRecord ->
                                    onManualRecordCaptured(decision.record, analyzer.observedAdjacencies())
                                is ManualCaptureDecision.Accepted ->
                                    onManualCaptureRejected("Use automatic capture")
                                is ManualCaptureDecision.Rejected ->
                                    onManualCaptureRejected(decision.reason)
                            }
                        },
                        shape = MaterialTheme.shapes.medium,
                        colors = ButtonDefaults.buttonColors(
                            containerColor = if (canCapture) MaterialTheme.colorScheme.primary else MaterialTheme.colorScheme.surfaceContainerHighest,
                            contentColor = if (canCapture) MaterialTheme.colorScheme.onPrimary else MaterialTheme.colorScheme.onSurfaceVariant
                        ),
                        modifier = Modifier
                            .weight(1.25f)
                            .height(48.dp)
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.CameraAlt,
                            contentDescription = null,
                            modifier = Modifier.size(18.dp)
                        )
                        Spacer(Modifier.width(6.dp))
                        Text("Capture")
                    }
                }
            }
        }

        // Top-level Virtual Camera controls overlay (rendered above DynamicMultiFaceOverlay & HUD scrims)
        if (virtualCameraSource != null) {
            Column(
                modifier = Modifier
                    .align(Alignment.TopCenter)
                    .statusBarsPadding()
                    .padding(top = 86.dp, start = 12.dp, end = 12.dp),
                horizontalAlignment = Alignment.CenterHorizontally,
                verticalArrangement = Arrangement.spacedBy(6.dp)
            ) {
                Surface(
                    shape = RoundedCornerShape(12.dp),
                    color = CubeGuideColors.HudScrim,
                    border = BorderStroke(1.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.65f))
                ) {
                    Row(
                        modifier = Modifier.padding(horizontal = 10.dp, vertical = 4.dp),
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        Text(
                            text = "VIRTUAL CAMERA MODE",
                            style = MaterialTheme.typography.labelSmall,
                            color = CubeGuideColors.AccentCyan
                        )
                        Text(
                            text = "Use Real Camera",
                            style = MaterialTheme.typography.labelSmall,
                            color = CubeGuideColors.TextSecondary,
                            modifier = Modifier.clickable { onSwitchToPhysicalCamera() }
                        )
                    }
                }
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = if (virtualAutoCycle) CubeGuideColors.AccentCyan else CubeGuideColors.HudScrim,
                        border = BorderStroke(1.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.5f)),
                        modifier = Modifier.clickable { virtualAutoCycle = !virtualAutoCycle }
                    ) {
                        Text(
                            text = if (virtualAutoCycle) "Auto: ON" else "Auto-Scan 6",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (virtualAutoCycle) CubeGuideColors.AccentCyanInk else CubeGuideColors.TextPrimary,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp)
                        )
                    }
                    Surface(
                        shape = RoundedCornerShape(10.dp),
                        color = if (virtualTiltOblique) CubeGuideColors.WarningAmber else CubeGuideColors.HudScrim,
                        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                        modifier = Modifier.clickable {
                            virtualTiltOblique = !virtualTiltOblique
                            onVirtualCameraFaceSelected(virtualSelectedFace, virtualTiltOblique)
                        }
                    ) {
                        Text(
                            text = "Tilt",
                            style = MaterialTheme.typography.labelSmall,
                            color = if (virtualTiltOblique) CubeGuideColors.BgBase else CubeGuideColors.TextPrimary,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 6.dp)
                        )
                    }
                    listOf(Face.F, Face.R, Face.B, Face.L, Face.U, Face.D).forEach { f ->
                        Surface(
                            shape = RoundedCornerShape(10.dp),
                            color = if (virtualSelectedFace == f) CubeGuideColors.AccentCyan.copy(alpha = 0.25f) else CubeGuideColors.HudScrim,
                            border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                            modifier = Modifier.clickable {
                                virtualAutoCycle = false
                                virtualSelectedFace = f
                                onVirtualCameraFaceSelected(f, virtualTiltOblique)
                            }
                        ) {
                            Text(
                                text = f.name,
                                style = MaterialTheme.typography.labelSmall,
                                color = CubeGuideColors.TextPrimary,
                                modifier = Modifier.padding(horizontal = 9.dp, vertical = 6.dp)
                            )
                        }
                    }
                }
            }
        }
    }
}

/**
 * Dynamic full-screen tracking overlay supporting 1, 2, or 3 simultaneously visible cube faces.
 * Adapts to any position, rotation, scale, and perspective trapezoid without any fixed box.
 */
@Composable
private fun DynamicMultiFaceOverlay(
    trackedFaces: List<TrackedFaceOverlay>,
    modifier: Modifier = Modifier
) {
    Canvas(modifier = modifier) {
        val w = size.width
        val h = size.height

        val validFaces = trackedFaces.filter { it.cornersPreviewNorm?.size == 4 }
        if (validFaces.isEmpty()) {
            // Subtle open-viewport ambient corner marks while searching
            val padX = w * 0.11f
            val topY = h * 0.20f
            val botY = h * 0.68f
            val tick = 18.dp.toPx()
            val ambient = Color.White.copy(alpha = 0.20f)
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

        for (face in validFaces) {
            val norm = face.cornersPreviewNorm ?: continue
            val pts = norm.map { Offset(it.x * w, it.y * h) }
            val pt2ds = pts.map { Pt2D(it.x.toDouble(), it.y.toDouble()) }

            val faceColor = when (face.status) {
                FaceOverlayStatus.CAPTURED, FaceOverlayStatus.READY -> CubeGuideColors.SuccessGreen
                FaceOverlayStatus.DETECTED, FaceOverlayStatus.ANALYZING -> CubeGuideColors.AccentCyan
                FaceOverlayStatus.ALREADY_SCANNED -> Color(0xFF94A3B8)
                FaceOverlayStatus.LOW_CONFIDENCE -> CubeGuideColors.WarningAmber
            }
            val fillAlpha = if (face.status == FaceOverlayStatus.ALREADY_SCANNED) 0.05f else 0.09f

            val quadPath = Path().apply {
                moveTo(pts[0].x, pts[0].y)
                lineTo(pts[1].x, pts[1].y)
                lineTo(pts[2].x, pts[2].y)
                lineTo(pts[3].x, pts[3].y)
                close()
            }
            drawPath(path = quadPath, color = faceColor.copy(alpha = fillAlpha))

            // Perspective-accurate 3x3 internal sticker grid
            val gridLines = ProjectiveTransform.perspectiveGridLines(pt2ds)
            val gridAlpha = if (face.status == FaceOverlayStatus.ALREADY_SCANNED) 0.22f else 0.42f
            val gridStroke = 1.2.dp.toPx()
            for ((a, b) in gridLines) {
                drawLine(
                    color = Color.White.copy(alpha = gridAlpha),
                    start = Offset(a.x.toFloat(), a.y.toFloat()),
                    end = Offset(b.x.toFloat(), b.y.toFloat()),
                    strokeWidth = gridStroke
                )
            }

            // Outer perimeter
            val edgeAlpha = if (face.status == FaceOverlayStatus.ALREADY_SCANNED) 0.55f else 0.88f
            drawPath(
                path = quadPath,
                color = faceColor.copy(alpha = edgeAlpha),
                style = Stroke(width = 2.4.dp.toPx(), cap = StrokeCap.Round, join = StrokeJoin.Round)
            )

            // Corner brackets
            val bracketStroke = if (face.status == FaceOverlayStatus.ALREADY_SCANNED) 2.8.dp.toPx() else 4.dp.toPx()
            for (i in 0 until 4) {
                val prev = pts[(i + 3) % 4]
                val curr = pts[i]
                val next = pts[(i + 1) % 4]
                val dPrev = Offset(prev.x - curr.x, prev.y - curr.y)
                val dNext = Offset(next.x - curr.x, next.y - curr.y)
                val lenPrev = hypot(dPrev.x.toDouble(), dPrev.y.toDouble()).toFloat().coerceAtLeast(1f)
                val lenNext = hypot(dNext.x.toDouble(), dNext.y.toDouble()).toFloat().coerceAtLeast(1f)
                val armPrev = (lenPrev * 0.22f).coerceIn(10.dp.toPx(), 26.dp.toPx())
                val armNext = (lenNext * 0.22f).coerceIn(10.dp.toPx(), 26.dp.toPx())

                drawLine(
                    color = faceColor,
                    start = curr,
                    end = Offset(curr.x + dPrev.x / lenPrev * armPrev, curr.y + dPrev.y / lenPrev * armPrev),
                    strokeWidth = bracketStroke,
                    cap = StrokeCap.Round
                )
                drawLine(
                    color = faceColor,
                    start = curr,
                    end = Offset(curr.x + dNext.x / lenNext * armNext, curr.y + dNext.y / lenNext * armNext),
                    strokeWidth = bracketStroke,
                    cap = StrokeCap.Round
                )
            }

            // Perimeter hold-progress trace for actively capturing new faces
            val prog = face.holdProgress.coerceIn(0f, 1f)
            if (face.status != FaceOverlayStatus.ALREADY_SCANNED && prog > 0.04f) {
                val edgeLengths = FloatArray(4) { i ->
                    val a = pts[i]; val b = pts[(i + 1) % 4]
                    hypot((b.x - a.x).toDouble(), (b.y - a.y).toDouble()).toFloat()
                }
                val totalPerimeter = edgeLengths.sum().coerceAtLeast(1f)
                var remaining = totalPerimeter * prog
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
    permissionPreviouslyDenied: Boolean,
    onRequestPermission: () -> Unit,
    onOpenAppSettings: () -> Unit,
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
        Surface(
            shape = RoundedCornerShape(24.dp),
            color = CubeGuideColors.Surface1,
            border = BorderStroke(1.2.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.45f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(horizontal = 22.dp, vertical = 28.dp),
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Box(
                    modifier = Modifier
                        .size(72.dp)
                        .clip(CircleShape)
                        .background(CubeGuideColors.AccentCyan.copy(alpha = 0.16f))
                        .border(1.5.dp, CubeGuideColors.AccentCyan, CircleShape),
                    contentAlignment = Alignment.Center
                ) {
                    Icon(
                        imageVector = Icons.Outlined.CameraAlt,
                        contentDescription = null,
                        tint = CubeGuideColors.AccentCyan,
                        modifier = Modifier.size(36.dp)
                    )
                }
                Spacer(Modifier.height(18.dp))
                Text(
                    text = "Camera Access Needed",
                    style = MaterialTheme.typography.headlineMedium,
                    color = CubeGuideColors.TextPrimary,
                    textAlign = TextAlign.Center
                )
                Spacer(Modifier.height(10.dp))
                Text(
                    text = "CubeGuide scans your Rubik's Cube and draws live solving arrows completely offline on your phone. No photos or videos ever leave your device.",
                    style = MaterialTheme.typography.bodyLarge,
                    color = CubeGuideColors.TextPrimary.copy(alpha = 0.86f),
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
                    Text(
                        text = "Allow Camera",
                        style = MaterialTheme.typography.titleMedium
                    )
                }
                if (permissionPreviouslyDenied) {
                    Spacer(Modifier.height(10.dp))
                    OutlinedButton(
                        onClick = onOpenAppSettings,
                        shape = RoundedCornerShape(28.dp),
                        border = BorderStroke(1.2.dp, CubeGuideColors.AccentCyan),
                        modifier = Modifier.fillMaxWidth().height(48.dp)
                    ) {
                        Text("Open App Settings", color = CubeGuideColors.AccentCyan)
                    }
                }
                Spacer(Modifier.height(12.dp))
                OutlinedButton(
                    onClick = onManualFallback,
                    shape = RoundedCornerShape(28.dp),
                    border = BorderStroke(1.2.dp, CubeGuideColors.BorderInteractive),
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
    }
}

private fun scannerStateLabel(state: ScannerState, isReconstructing: Boolean): String {
    if (isReconstructing) return "Checking Cube"
    return when (state) {
        ScannerState.SEARCHING_FOR_CUBE -> "Searching"
        ScannerState.CUBE_DETECTED -> "Cube Detected"
        ScannerState.ALIGNING -> "Adjust Angle"
        ScannerState.ANALYZING_COLORS -> "Recognizing"
        ScannerState.LOW_CONFIDENCE -> "Low Confidence"
        ScannerState.READY_TO_CAPTURE -> "Capturing"
        ScannerState.CAPTURED -> "Captured"
        ScannerState.WAITING_FOR_NEXT_FACE -> "Next Face"
        ScannerState.ALREADY_SCANNED -> "Already Scanned"
        ScannerState.ALL_CAPTURED -> "All 6 Captured"
    }
}
