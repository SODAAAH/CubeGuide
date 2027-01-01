package com.cubeguide.app.ui.screens

import android.os.Build
import androidx.compose.animation.AnimatedVisibility
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.horizontalScroll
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
import androidx.compose.foundation.lazy.LazyColumn
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Info
import androidx.compose.material.icons.outlined.PrivacyTip
import androidx.compose.material.icons.outlined.Replay
import androidx.compose.material.icons.outlined.Speed
import androidx.compose.material3.AlertDialog
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Scaffold
import androidx.compose.material3.SnackbarDuration
import androidx.compose.material3.SnackbarHost
import androidx.compose.material3.SnackbarHostState
import androidx.compose.material3.SnackbarResult
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.rememberCoroutineScope
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.cubeguide.app.BuildConfig
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.WholeCubeAxis
import com.cubeguide.app.model.WholeCubeRotationStep
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.components.TonalSectionCard
import com.cubeguide.app.ui.theme.CubeGuideTheme
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import kotlinx.coroutines.launch
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

private enum class HistoryFilter(val label: String) {
    ALL("All"),
    FAST("Fast Practical"),
    FEWEST("Fewest Moves")
}

@Composable
fun HistoryScreen(
    records: List<SolveHistoryRecord>,
    onBack: () -> Unit,
    onDeleteRecord: (Long) -> Unit,
    onClearAll: () -> Unit,
    onStartScanning: () -> Unit = {},
    onRestoreRecord: (SolveHistoryRecord) -> Unit = {}
) {
    val cs = MaterialTheme.colorScheme
    val dateFmt = remember { SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()) }
    var showClearAllConfirm by remember { mutableStateOf(false) }
    var selectedFilter by remember { mutableStateOf(HistoryFilter.ALL) }
    val snackbarHostState = remember { SnackbarHostState() }
    val scope = rememberCoroutineScope()

    val filtered = remember(records, selectedFilter) {
        when (selectedFilter) {
            HistoryFilter.ALL -> records
            HistoryFilter.FAST -> records.filter { it.mode == SolveMode.FAST_PRACTICAL }
            HistoryFilter.FEWEST -> records.filter { it.mode == SolveMode.FEWEST_MOVES }
        }
    }

    Scaffold(
        containerColor = cs.background,
        snackbarHost = { SnackbarHost(hostState = snackbarHostState) }
    ) { innerPadding ->
        Column(
            modifier = Modifier
                .fillMaxSize()
                .background(cs.background)
                .padding(innerPadding)
                .statusBarsPadding()
                .padding(horizontal = 20.dp, vertical = 10.dp)
        ) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                        Icon(
                            imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                            contentDescription = "Back",
                            tint = cs.onSurface
                        )
                    }
                    Text(
                        text = "History",
                        style = MaterialTheme.typography.headlineMedium,
                        color = cs.onSurface
                    )
                }
                if (records.isNotEmpty()) {
                    TextButton(onClick = { showClearAllConfirm = true }) {
                        Text("Clear All", color = cs.error)
                    }
                }
            }

            if (records.isNotEmpty()) {
                Spacer(Modifier.height(8.dp))
                Row(
                    modifier = Modifier.horizontalScroll(rememberScrollState()),
                    horizontalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    HistoryFilter.entries.forEach { f ->
                        FilterChip(
                            selected = selectedFilter == f,
                            onClick = { selectedFilter = f },
                            label = { Text(f.label, style = MaterialTheme.typography.labelMedium) },
                            colors = FilterChipDefaults.filterChipColors(
                                selectedContainerColor = cs.primaryContainer,
                                selectedLabelColor = cs.onPrimaryContainer
                            )
                        )
                    }
                }
            }

            Spacer(Modifier.height(10.dp))

            if (filtered.isEmpty()) {
                Column(
                    modifier = Modifier.fillMaxSize(),
                    verticalArrangement = Arrangement.Center,
                    horizontalAlignment = Alignment.CenterHorizontally
                ) {
                    Box(
                        modifier = Modifier
                            .size(64.dp)
                            .clip(CircleShape)
                            .background(cs.surfaceContainer),
                        contentAlignment = Alignment.Center
                    ) {
                        Icon(
                            imageVector = Icons.Outlined.History,
                            contentDescription = null,
                            tint = cs.onSurfaceVariant,
                            modifier = Modifier.size(30.dp)
                        )
                    }
                    Spacer(Modifier.height(14.dp))
                    Text(
                        text = if (records.isEmpty()) "No solves recorded yet" else "No matching solves",
                        style = MaterialTheme.typography.titleLarge,
                        color = cs.onSurface
                    )
                    Spacer(Modifier.height(6.dp))
                    Text(
                        text = if (records.isEmpty()) {
                            "Completed solves are saved offline on your device."
                        } else {
                            "Try another filter to see your saved solves."
                        },
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant
                    )
                    if (records.isEmpty()) {
                        Spacer(Modifier.height(18.dp))
                        FilledTonalButton(
                            onClick = onStartScanning,
                            shape = MaterialTheme.shapes.small,
                            colors = ButtonDefaults.filledTonalButtonColors(
                                containerColor = cs.primaryContainer,
                                contentColor = cs.onPrimaryContainer
                            )
                        ) {
                            Icon(Icons.Outlined.CameraAlt, contentDescription = null, modifier = Modifier.size(18.dp))
                            Spacer(Modifier.width(8.dp))
                            Text("Scan my cube")
                        }
                    }
                }
            } else {
                LazyColumn(
                    verticalArrangement = Arrangement.spacedBy(10.dp),
                    modifier = Modifier.fillMaxSize()
                ) {
                    items(filtered, key = { it.id }) { rec ->
                        var expanded by remember(rec.id) { mutableStateOf(false) }
                        Surface(
                            shape = MaterialTheme.shapes.medium,
                            color = cs.surfaceContainerLow,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable { expanded = !expanded }
                        ) {
                            Column(modifier = Modifier.padding(14.dp)) {
                                Row(
                                    modifier = Modifier.fillMaxWidth(),
                                    horizontalArrangement = Arrangement.SpaceBetween,
                                    verticalAlignment = Alignment.CenterVertically
                                ) {
                                    Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                        Text(
                                            text = "${rec.moveCount} HTM moves • ${formatDurationCompact(rec.userElapsedMs)}",
                                            style = MaterialTheme.typography.titleMedium,
                                            color = cs.onSurface
                                        )
                                        Text(
                                            text = "${dateFmt.format(Date(rec.timestampMs))} • ${rec.optimality.badgeLabel}",
                                            style = MaterialTheme.typography.labelSmall,
                                            color = cs.onSurfaceVariant,
                                            maxLines = 1,
                                            overflow = TextOverflow.Ellipsis
                                        )
                                    }
                                    IconButton(
                                        onClick = {
                                            val deleted = rec
                                            onDeleteRecord(rec.id)
                                            scope.launch {
                                                snackbarHostState.currentSnackbarData?.dismiss()
                                                val res = snackbarHostState.showSnackbar(
                                                    message = "Solve record deleted",
                                                    actionLabel = "Undo",
                                                    duration = SnackbarDuration.Short
                                                )
                                                if (res == SnackbarResult.ActionPerformed) {
                                                    onRestoreRecord(deleted)
                                                }
                                            }
                                        }
                                    ) {
                                        Icon(
                                            imageVector = Icons.Outlined.DeleteOutline,
                                            contentDescription = "Delete solve record",
                                            tint = cs.onSurfaceVariant
                                        )
                                    }
                                }
                                AnimatedVisibility(visible = expanded) {
                                    Column(modifier = Modifier.padding(top = 8.dp), verticalArrangement = Arrangement.spacedBy(4.dp)) {
                                        Text(
                                            text = rec.movesNotation.ifBlank { "Already solved (0 moves)" },
                                            style = MaterialTheme.typography.labelLarge,
                                            color = cs.primary
                                        )
                                        Text(
                                            text = "Solver compute: ${rec.solveComputeMs} ms (${rec.mode.title})",
                                            style = MaterialTheme.typography.bodySmall,
                                            color = cs.onSurfaceVariant
                                        )
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    if (showClearAllConfirm) {
        AlertDialog(
            onDismissRequest = { showClearAllConfirm = false },
            containerColor = cs.surfaceContainerHigh,
            title = { Text("Clear all solve history?", color = cs.onSurface) },
            text = {
                Text(
                    "This permanently removes all ${records.size} saved solve records from this device.",
                    color = cs.onSurfaceVariant
                )
            },
            confirmButton = {
                Button(
                    onClick = {
                        showClearAllConfirm = false
                        onClearAll()
                    },
                    colors = ButtonDefaults.buttonColors(
                        containerColor = cs.errorContainer,
                        contentColor = cs.onErrorContainer
                    )
                ) {
                    Text("Clear All")
                }
            },
            dismissButton = {
                TextButton(onClick = { showClearAllConfirm = false }) {
                    Text("Cancel", color = cs.onSurfaceVariant)
                }
            }
        )
    }
}

@Composable
fun SettingsScreen(
    preferences: UserPreferences,
    thermalState: ThermalStateSnapshot,
    runtimeProfile: AdaptiveRuntimeProfile,
    onBack: () -> Unit,
    onSelectMode: (SolveMode) -> Unit,
    onSetHaptics: (Boolean) -> Unit,
    onSetAutoAdvance: (Boolean) -> Unit,
    onSetColorblind: (Boolean) -> Unit,
    onSetVoice: (Boolean) -> Unit,
    onSetDirectCamera: (Boolean) -> Unit
) {
    val cs = MaterialTheme.colorScheme
    val settingsScroll = rememberScrollState()
    var diagnosticsExpanded by remember { mutableStateOf(false) }
    var showPrivacyDialog by remember { mutableStateOf(false) }
    var showLicensesDialog by remember { mutableStateOf(false) }

    androidx.compose.runtime.LaunchedEffect(diagnosticsExpanded) {
        if (diagnosticsExpanded) {
            kotlinx.coroutines.delay(180L)
            settingsScroll.animateScrollTo(settingsScroll.maxValue)
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .statusBarsPadding()
            .padding(horizontal = 20.dp, vertical = 10.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back",
                    tint = cs.onSurface
                )
            }
            Text(
                text = "Settings",
                style = MaterialTheme.typography.headlineMedium,
                color = cs.onSurface
            )
        }

        Spacer(Modifier.height(10.dp))

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(settingsScroll),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // 1. Solve
            TonalSectionCard(title = "Solve") {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    SolveMode.entries.forEach { mode ->
                        val active = preferences.preferredMode == mode
                        Surface(
                            shape = MaterialTheme.shapes.small,
                            color = if (active) cs.primaryContainer else cs.surfaceContainerHigh,
                            border = if (active) BorderStroke(1.5.dp, cs.primary) else null,
                            modifier = Modifier
                                .weight(1f)
                                .clickable { onSelectMode(mode) }
                        ) {
                            Text(
                                text = if (mode == SolveMode.FAST_PRACTICAL) "Fast Practical" else "Fewest Moves",
                                style = MaterialTheme.typography.labelLarge,
                                color = if (active) cs.onPrimaryContainer else cs.onSurfaceVariant,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            )
                        }
                    }
                }
            }

            // 2. Guidance
            TonalSectionCard(title = "Guidance") {
                SettingsToggleRow(
                    title = "Automatic Move Verification",
                    subtitle = "Advance automatically after settled visual confirmation",
                    checked = preferences.autoAdvanceVerification,
                    onCheckedChange = onSetAutoAdvance
                )
                SettingsToggleRow(
                    title = "Direct-to-Camera Launch",
                    subtitle = "Open directly into the cube scanner on startup",
                    checked = preferences.directToCameraLaunch,
                    onCheckedChange = onSetDirectCamera
                )
            }

            // 3. Audio and haptics
            TonalSectionCard(title = "Audio and haptics") {
                SettingsToggleRow(
                    title = "Haptic Feedback",
                    subtitle = "Tactile click on scan lock, step advance, and wrong-move alerts",
                    checked = preferences.hapticsEnabled,
                    onCheckedChange = onSetHaptics
                )
                SettingsToggleRow(
                    title = "Voice Coaching (Offline TTS)",
                    subtitle = "Read each move aloud in plain language",
                    checked = preferences.voiceCoachingEnabled,
                    onCheckedChange = onSetVoice
                )
            }

            // 4. Accessibility
            TonalSectionCard(title = "Accessibility") {
                SettingsToggleRow(
                    title = "Colorblind Symbol Overlay",
                    subtitle = "Stamp high-contrast shapes onto cube stickers",
                    checked = preferences.colorblindSymbols,
                    onCheckedChange = onSetColorblind
                )
            }

            // 5. Appearance
            TonalSectionCard(title = "Appearance") {
                DiagnosticRow("Theme", "Material 3 Dark (locked for AR contrast)")
                DiagnosticRow("Dynamic Color", "Disabled to preserve cyan guidance clarity")
            }

            // 6. Performance & Diagnostics (collapsed by default!)
            Surface(
                shape = MaterialTheme.shapes.medium,
                color = cs.surfaceContainerLow,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(16.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { diagnosticsExpanded = !diagnosticsExpanded },
                        verticalAlignment = Alignment.CenterVertically,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f)) {
                            Text(
                                text = "Performance & Diagnostics",
                                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                color = cs.primary
                            )
                            Text(
                                text = "${runtimeProfile.effectiveTier.label} • ${thermalState.tier.label}",
                                style = MaterialTheme.typography.labelSmall,
                                color = cs.onSurfaceVariant
                            )
                        }
                        Icon(
                            imageVector = if (diagnosticsExpanded) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                            contentDescription = "Toggle diagnostics",
                            tint = cs.onSurfaceVariant
                        )
                    }
                    AnimatedVisibility(visible = diagnosticsExpanded) {
                        val caps = runtimeProfile.capabilities
                        Column(
                            modifier = Modifier.padding(top = 12.dp),
                            verticalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            DiagnosticRow("App Version", "${BuildConfig.VERSION_NAME} (Offline-Only)")
                            DiagnosticRow("Device", "${Build.MANUFACTURER} ${Build.MODEL} (API ${caps.apiLevel}, ${caps.primaryAbi})")
                            DiagnosticRow("Hardware", "${caps.cpuCoreCount} cores • ${caps.totalRamMb} MB RAM")
                            DiagnosticRow("Graphics Path", "${runtimeProfile.graphicsPath.label} (GL ES ${caps.glEsVersionString})")
                            DiagnosticRow(
                                "Camera & AR",
                                "${runtimeProfile.scannerAnalysisWidth}×${runtimeProfile.scannerAnalysisHeight} • " +
                                    if (runtimeProfile.enableLiveArOverlay) "AR Active" else "3D Fallback"
                            )
                            DiagnosticRow("Rust min2phase JNI", if (NativeSolverBridge.isAvailable()) "Loaded (MIT, ${runtimeProfile.fewestMovesThreads}T)" else "Unavailable")
                            DiagnosticRow("OpenCV 4.12 Engine", if (OpenCvInitializer.isAvailable()) "Loaded (Apache-2.0)" else "Standby")
                            DiagnosticRow("Memory Pressure", runtimeProfile.memoryPressure.label)
                            DiagnosticRow("Privacy", "100% offline • Zero INTERNET permission")
                        }
                    }
                }
            }

            // 7. About & Licenses
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                OutlinedButton(
                    onClick = { showPrivacyDialog = true },
                    shape = MaterialTheme.shapes.small,
                    border = BorderStroke(1.dp, cs.outlineVariant),
                    modifier = Modifier.weight(1f).height(46.dp)
                ) {
                    Icon(Icons.Outlined.PrivacyTip, contentDescription = null, tint = cs.primary, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Privacy", color = cs.onSurface, style = MaterialTheme.typography.labelMedium)
                }
                OutlinedButton(
                    onClick = { showLicensesDialog = true },
                    shape = MaterialTheme.shapes.small,
                    border = BorderStroke(1.dp, cs.outlineVariant),
                    modifier = Modifier.weight(1f).height(46.dp)
                ) {
                    Icon(Icons.Outlined.Info, contentDescription = null, tint = cs.primary, modifier = Modifier.size(16.dp))
                    Spacer(Modifier.width(6.dp))
                    Text("Licenses", color = cs.onSurface, style = MaterialTheme.typography.labelMedium)
                }
            }
            Spacer(Modifier.height(10.dp))
        }
    }

    if (showPrivacyDialog) {
        AlertDialog(
            onDismissRequest = { showPrivacyDialog = false },
            containerColor = cs.surfaceContainerHigh,
            title = { Text("Privacy & Offline Policy", color = cs.onSurface) },
            text = {
                Text(
                    "CubeGuide operates 100% offline and declares zero network permissions. Camera frames are analyzed transiently in device RAM for Rubik's Cube recognition and never stored or transmitted. Solve history and preferences remain solely on your device and can be deleted at any time.",
                    color = cs.onSurfaceVariant
                )
            },
            confirmButton = {
                TextButton(onClick = { showPrivacyDialog = false }) {
                    Text("Close", color = cs.primary)
                }
            }
        )
    }

    if (showLicensesDialog) {
        AlertDialog(
            onDismissRequest = { showLicensesDialog = false },
            containerColor = cs.surfaceContainerHigh,
            title = { Text("Open-Source Licenses", color = cs.onSurface) },
            text = {
                Text(
                    "• min2phase_rust (adapted) — MIT License\n" +
                        "• jni / lazy_static / rand (Rust) — MIT / Apache-2.0\n" +
                        "• OpenCV Android 4.12.0 — Apache-2.0\n" +
                        "• ONNX Runtime Android 1.32.0 — MIT\n" +
                        "• 10FX/cubevision detector weights — Apache-2.0\n" +
                        "• AndroidX CameraX, Compose BOM 2025.05.01, Core, Lifecycle, DataStore — Apache-2.0\n" +
                        "• Kotlinx Coroutines & Serialization — Apache-2.0",
                    color = cs.onSurfaceVariant
                )
            },
            confirmButton = {
                TextButton(onClick = { showLicensesDialog = false }) {
                    Text("Close", color = cs.primary)
                }
            }
        )
    }
}

private enum class CubeLesson(
    val chipLabel: String,
    val title: String,
    val summary: String,
    val detail: String,
    val demoMove: CubeMove? = null,
    val demoWholeCube: WholeCubeRotationStep? = null,
    val highlightFace: Face? = null
) {
    NOTATION(
        chipLabel = "Notation",
        title = "The Six Cube Faces",
        summary = "R (Right), L (Left), U (Up), D (Down), F (Front), B (Back).",
        detail = "Every letter names one outer layer relative to the face currently pointing at you.",
        demoMove = null,
        highlightFace = Face.F
    ),
    QUARTER_TURN(
        chipLabel = "Quarter",
        title = "Plain Letter = 90° Clockwise",
        summary = "A single letter like R turns the right layer 90° clockwise.",
        detail = "Always imagine looking straight at the face you are turning.",
        demoMove = CubeMove(Face.R, 1),
        highlightFace = Face.R
    ),
    INVERSE_TURN(
        chipLabel = "Inverse",
        title = "Apostrophe (') = Counterclockwise",
        summary = "R' (R prime) turns the right face 90° counterclockwise.",
        detail = "Think of it as pulling back the opposite way of a plain letter move.",
        demoMove = CubeMove(Face.R, 3),
        highlightFace = Face.R
    ),
    HALF_TURN(
        chipLabel = "Half-Turn",
        title = "Number 2 = 180° Half-Turn",
        summary = "R2 rotates the face halfway around — two quarter turns.",
        detail = "Clockwise and counterclockwise end in the exact same position.",
        demoMove = CubeMove(Face.R, 2),
        highlightFace = Face.R
    ),
    WHOLE_CUBE(
        chipLabel = "Whole Cube",
        title = "Rotate Entire Cube",
        summary = "Teal orbital arrows turn all 27 pieces together without twisting any layer.",
        detail = "Use this when CubeGuide asks you to face a different center color toward the camera.",
        demoWholeCube = WholeCubeRotationStep(
            axis = WholeCubeAxis.Y,
            quarterTurns = 1,
            targetFrontColor = CubeColor.RED,
            targetTopColor = CubeColor.WHITE,
            shortTitle = "Rotate entire cube left",
            holdInstruction = "Keep every layer fixed while turning your hands."
        )
    ),
    SCANNING(
        chipLabel = "Scanning",
        title = "Order-Independent Scanning",
        summary = "Show any of the 6 sides anywhere in frame under bright, even lighting.",
        detail = "CubeGuide identifies each face by its center color, skips duplicates automatically, and avoids glare.",
        demoMove = null,
        highlightFace = Face.U
    ),
    AR_ARROWS(
        chipLabel = "AR Arrows",
        title = "Reading the Live AR Arrow",
        summary = "Cyan arrows turn one layer. Teal arrows rotate the entire cube.",
        detail = "180° half-turns show a double arrowhead and a 180° badge. Hidden back faces prompt you to follow the 3D cube.",
        demoMove = CubeMove(Face.U, 1),
        highlightFace = Face.U
    ),
    RECOVERY(
        chipLabel = "Recovery",
        title = "Wrong-Move Recovery",
        summary = "Made an accidental turn? Follow the amber Undo arrow or tap Replan Now.",
        detail = "You never need to rescan all 6 faces to get back on track.",
        demoMove = CubeMove(Face.F, 3),
        highlightFace = Face.F
    )
}

@Composable
fun LearnScreen(onBack: () -> Unit) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val chipScroll = rememberScrollState()
    var selectedLesson by remember { mutableStateOf(CubeLesson.QUARTER_TURN) }
    var replayNonce by remember { mutableIntStateOf(0) }
    var speed by remember { mutableStateOf(AnimationSpeed.SLOW) }

    androidx.compose.runtime.LaunchedEffect(selectedLesson) {
        val idx = CubeLesson.entries.indexOf(selectedLesson)
        if (idx >= 3) {
            chipScroll.animateScrollTo((idx * 180).coerceAtMost(chipScroll.maxValue))
        }
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 10.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back",
                    tint = cs.onSurface
                )
            }
            Text(
                text = "Cube Guide",
                style = MaterialTheme.typography.headlineMedium,
                color = cs.onSurface
            )
        }

        Spacer(Modifier.height(10.dp))

        // Interactive Lesson Selector Chips
        Row(
            modifier = Modifier.horizontalScroll(chipScroll),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            CubeLesson.entries.forEach { lesson ->
                FilterChip(
                    selected = selectedLesson == lesson,
                    onClick = {
                        selectedLesson = lesson
                        replayNonce += 1
                    },
                    label = { Text(lesson.chipLabel, style = MaterialTheme.typography.labelMedium) },
                    colors = FilterChipDefaults.filterChipColors(
                        selectedContainerColor = if (lesson == CubeLesson.WHOLE_CUBE) ext.wholeCubeTealContainer else cs.primaryContainer,
                        selectedLabelColor = if (lesson == CubeLesson.WHOLE_CUBE) ext.onWholeCubeTealContainer else cs.onPrimaryContainer
                    )
                )
            }
        }

        Spacer(Modifier.height(12.dp))

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Live Interactive 3D Lesson Cube
            Surface(
                shape = MaterialTheme.shapes.large,
                color = cs.surfaceContainerLowest,
                border = BorderStroke(
                    1.dp,
                    if (selectedLesson == CubeLesson.WHOLE_CUBE) ext.wholeCubeTeal.copy(alpha = 0.6f)
                    else cs.outlineVariant.copy(alpha = 0.55f)
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(256.dp)
            ) {
                Box(modifier = Modifier.fillMaxSize()) {
                    InteractiveCube3D(
                        cubeState = CubeState.SOLVED,
                        animatedMove = selectedLesson.demoMove,
                        animatedWholeCubeRotation = selectedLesson.demoWholeCube,
                        highlightTargetFace = selectedLesson.highlightFace,
                        isCorrectionMove = selectedLesson == CubeLesson.RECOVERY,
                        animationSpeed = speed,
                        oneShotDemo = false,
                        replayNonce = replayNonce,
                        interactive = true,
                        targetViewportFill = 0.54f,
                        backgroundColor = ext.stageBackgroundGl,
                        modifier = Modifier.fillMaxSize()
                    )
                    Surface(
                        shape = MaterialTheme.shapes.extraSmall,
                        color = if (selectedLesson == CubeLesson.WHOLE_CUBE) ext.wholeCubeTealContainer else cs.surfaceContainer.copy(alpha = 0.9f),
                        modifier = Modifier.align(Alignment.TopStart).padding(10.dp)
                    ) {
                        Text(
                            text = if (selectedLesson == CubeLesson.WHOLE_CUBE) "ROTATE ENTIRE CUBE"
                            else if (selectedLesson.demoMove != null) selectedLesson.demoMove!!.notation
                            else selectedLesson.chipLabel,
                            style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                            color = if (selectedLesson == CubeLesson.WHOLE_CUBE) ext.onWholeCubeTealContainer else cs.primary,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                }
            }

            if (selectedLesson.demoMove != null || selectedLesson.demoWholeCube != null) {
                Row(horizontalArrangement = Arrangement.spacedBy(10.dp)) {
                    FilledTonalButton(
                        onClick = { replayNonce += 1 },
                        shape = MaterialTheme.shapes.small,
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Outlined.Replay, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Replay")
                    }
                    OutlinedButton(
                        onClick = { speed = speed.next() },
                        shape = MaterialTheme.shapes.small,
                        border = BorderStroke(1.dp, cs.outlineVariant),
                        modifier = Modifier.weight(1f)
                    ) {
                        Icon(Icons.Outlined.Speed, contentDescription = null, modifier = Modifier.size(16.dp))
                        Spacer(Modifier.width(6.dp))
                        Text("Speed: ${speed.label}")
                    }
                }
            }

            // Concise Active Lesson Explanation
            TonalSectionCard(title = selectedLesson.title) {
                Text(
                    text = selectedLesson.summary,
                    style = MaterialTheme.typography.bodyLarge,
                    color = cs.onSurface
                )
                Text(
                    text = selectedLesson.detail,
                    style = MaterialTheme.typography.bodyMedium,
                    color = cs.onSurfaceVariant
                )
            }

            // Quick Reference Summary
            TonalSectionCard(title = "Quick Reference") {
                GuideItem("Plain letter (R)", "90° clockwise looking straight at that face.")
                GuideItem("Prime (R')", "90° counterclockwise looking straight at that face.")
                GuideItem("Double (R2)", "180° half-turn — either direction gives the same result.")
                GuideItem("Teal whole-cube arrow", "Rotate the entire cube in your hands without twisting a layer.")
            }
            Spacer(Modifier.height(8.dp))
        }
    }
}

@Composable
private fun SettingsToggleRow(
    title: String,
    subtitle: String,
    checked: Boolean,
    onCheckedChange: (Boolean) -> Unit
) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge, color = cs.onSurface)
            Text(subtitle, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = cs.onPrimary,
                checkedTrackColor = cs.primary
            )
        )
    }
}

@Composable
private fun DiagnosticRow(label: String, value: String) {
    val cs = MaterialTheme.colorScheme
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(label, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
        Spacer(Modifier.width(12.dp))
        Text(value, style = MaterialTheme.typography.bodySmall.copy(fontWeight = FontWeight.Medium), color = cs.onSurface)
    }
}

@Composable
private fun GuideItem(heading: String, body: String) {
    val cs = MaterialTheme.colorScheme
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(heading, style = MaterialTheme.typography.labelLarge, color = cs.onSurface)
        Text(body, style = MaterialTheme.typography.bodySmall, color = cs.onSurfaceVariant)
    }
}
