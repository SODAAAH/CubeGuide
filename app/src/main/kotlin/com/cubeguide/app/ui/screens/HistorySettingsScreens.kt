package com.cubeguide.app.ui.screens

import android.os.Build
import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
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
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.DeleteOutline
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.cubeguide.app.BuildConfig
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.solver.NativeSolverBridge
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.theme.CubeGuideColors
import com.cubeguide.app.vision.tracking.OpenCvInitializer
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HistoryScreen(
    records: List<SolveHistoryRecord>,
    onBack: () -> Unit,
    onDeleteRecord: (Long) -> Unit,
    onClearAll: () -> Unit
) {
    val dateFmt = remember { SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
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
                        tint = CubeGuideColors.TextPrimary
                    )
                }
                Text(
                    text = "Solve History",
                    style = MaterialTheme.typography.headlineMedium,
                    color = CubeGuideColors.TextPrimary
                )
            }
            if (records.isNotEmpty()) {
                TextButton(onClick = onClearAll) {
                    Text("Clear All", color = CubeGuideColors.ErrorRed)
                }
            }
        }

        Spacer(Modifier.height(12.dp))

        if (records.isEmpty()) {
            Column(
                modifier = Modifier.fillMaxSize(),
                verticalArrangement = Arrangement.Center,
                horizontalAlignment = Alignment.CenterHorizontally
            ) {
                Text(
                    text = "No solves recorded yet",
                    style = MaterialTheme.typography.titleLarge,
                    color = CubeGuideColors.TextPrimary
                )
                Spacer(Modifier.height(6.dp))
                Text(
                    text = "Completed solves are saved locally on your device.",
                    style = MaterialTheme.typography.bodyMedium,
                    color = CubeGuideColors.TextSecondary
                )
            }
        } else {
            LazyColumn(
                verticalArrangement = Arrangement.spacedBy(10.dp),
                modifier = Modifier.fillMaxSize()
            ) {
                items(records, key = { it.id }) { rec ->
                    var expanded by remember(rec.id) { mutableStateOf(false) }
                    Surface(
                        shape = RoundedCornerShape(16.dp),
                        color = CubeGuideColors.Surface1,
                        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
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
                                Column {
                                    Text(
                                        text = "${rec.moveCount} HTM moves  •  ${formatDurationCompact(rec.userElapsedMs)}",
                                        style = MaterialTheme.typography.titleMedium,
                                        color = CubeGuideColors.TextPrimary
                                    )
                                    Text(
                                        text = "${dateFmt.format(Date(rec.timestampMs))}  •  ${rec.optimality.badgeLabel}",
                                        style = MaterialTheme.typography.labelMedium,
                                        color = CubeGuideColors.TextMuted
                                    )
                                }
                                IconButton(onClick = { onDeleteRecord(rec.id) }) {
                                    Icon(
                                        imageVector = Icons.Outlined.DeleteOutline,
                                        contentDescription = "Delete solve record",
                                        tint = CubeGuideColors.TextMuted
                                    )
                                }
                            }
                            if (expanded) {
                                Spacer(Modifier.height(8.dp))
                                Text(
                                    text = rec.movesNotation.ifBlank { "Already solved (0 moves)" },
                                    style = MaterialTheme.typography.labelLarge,
                                    color = CubeGuideColors.AccentCyan
                                )
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = "Solver compute: ${rec.solveComputeMs} ms (${rec.mode.title})",
                                    style = MaterialTheme.typography.bodyMedium,
                                    color = CubeGuideColors.TextSecondary
                                )
                            }
                        }
                    }
                }
            }
        }
    }
}

@Composable
fun SettingsScreen(
    preferences: UserPreferences,
    thermalState: ThermalStateSnapshot,
    onBack: () -> Unit,
    onSelectMode: (SolveMode) -> Unit,
    onSetHaptics: (Boolean) -> Unit,
    onSetAutoAdvance: (Boolean) -> Unit,
    onSetColorblind: (Boolean) -> Unit,
    onSetVoice: (Boolean) -> Unit,
    onSetDirectCamera: (Boolean) -> Unit
) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back",
                    tint = CubeGuideColors.TextPrimary
                )
            }
            Text(
                text = "Settings",
                style = MaterialTheme.typography.headlineMedium,
                color = CubeGuideColors.TextPrimary
            )
        }

        Spacer(Modifier.height(12.dp))

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            // Preferred Solving Mode
            SettingsSectionCard(title = "Preferred Solving Mode") {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    SolveMode.entries.forEach { mode ->
                        val active = preferences.preferredMode == mode
                        Surface(
                            shape = RoundedCornerShape(12.dp),
                            color = if (active) CubeGuideColors.AccentCyan.copy(alpha = 0.18f) else CubeGuideColors.Surface2,
                            border = BorderStroke(
                                width = if (active) 1.5.dp else 1.dp,
                                color = if (active) CubeGuideColors.AccentCyan else CubeGuideColors.BorderSubtle
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .clickable { onSelectMode(mode) }
                        ) {
                            Text(
                                text = if (mode == SolveMode.FAST_PRACTICAL) "Fast Practical" else "Fewest Moves",
                                style = MaterialTheme.typography.labelLarge,
                                color = if (active) CubeGuideColors.AccentCyan else CubeGuideColors.TextSecondary,
                                modifier = Modifier.padding(horizontal = 12.dp, vertical = 12.dp)
                            )
                        }
                    }
                }
            }

            SettingsSectionCard(title = "Guidance & Feedback") {
                SettingsToggleRow(
                    title = "Automatic Move Verification",
                    subtitle = "Advance automatically after settled visual confirmation",
                    checked = preferences.autoAdvanceVerification,
                    onCheckedChange = onSetAutoAdvance
                )
                SettingsToggleRow(
                    title = "Haptic Feedback",
                    subtitle = "Tactile click on scan lock, step advance, and wrong-move alerts",
                    checked = preferences.hapticsEnabled,
                    onCheckedChange = onSetHaptics
                )
                SettingsToggleRow(
                    title = "Direct-to-Camera Launch",
                    subtitle = "Open directly into the cube scanner on startup",
                    checked = preferences.directToCameraLaunch,
                    onCheckedChange = onSetDirectCamera
                )
            }

            SettingsSectionCard(title = "Accessibility") {
                SettingsToggleRow(
                    title = "Colorblind Symbol Overlay",
                    subtitle = "Stamp high-contrast shapes (● ○ ▲ ◆ ■ ✕) onto cube stickers",
                    checked = preferences.colorblindSymbols,
                    onCheckedChange = onSetColorblind
                )
                SettingsToggleRow(
                    title = "Voice Coaching (Offline TTS)",
                    subtitle = "Read each move aloud in plain language",
                    checked = preferences.voiceCoachingEnabled,
                    onCheckedChange = onSetVoice
                )
            }

            SettingsSectionCard(title = "Runtime & Hardware Diagnostics") {
                DiagnosticRow("App Version", "${BuildConfig.VERSION_NAME} (Offline-Only)")
                DiagnosticRow("Device", "${Build.MANUFACTURER} ${Build.MODEL} (API ${Build.VERSION.SDK_INT})")
                DiagnosticRow("Rust min2phase JNI", if (NativeSolverBridge.isAvailable()) "Loaded (MIT)" else "Unavailable")
                DiagnosticRow("OpenCV 4.12 Engine", if (OpenCvInitializer.isAvailable()) "Loaded (Apache-2.0)" else "Standby")
                DiagnosticRow(
                    "Thermal Status",
                    "${thermalState.tier.label} (CV ${1000L / thermalState.tier.cvIntervalMs} Hz, ${thermalState.tier.solverThreads}T)"
                )
                DiagnosticRow("Privacy", "100% offline • No network permission")
                DiagnosticRow("Open-Source Licenses", "min2phase_rust (MIT), OpenCV (Apache-2.0), CameraX & Jetpack (Apache-2.0)")
            }
        }
    }
}

@Composable
fun LearnScreen(onBack: () -> Unit) {
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
    ) {
        Row(verticalAlignment = Alignment.CenterVertically) {
            IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back",
                    tint = CubeGuideColors.TextPrimary
                )
            }
            Text(
                text = "Cube Guide",
                style = MaterialTheme.typography.headlineMedium,
                color = CubeGuideColors.TextPrimary
            )
        }

        Spacer(Modifier.height(12.dp))

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SettingsSectionCard(title = "How CubeGuide Notation Works") {
                GuideItem("R, L, U, D, F, B", "Right, Left, Up (top), Down (bottom), Front, and Back faces.")
                GuideItem("Plain Letter (e.g. R)", "Turn that face 90° clockwise as if looking directly at it.")
                GuideItem("Apostrophe (e.g. R')", "Turn that face 90° counterclockwise (also called prime).")
                GuideItem("Number 2 (e.g. R2)", "Turn that face halfway around (180° — either direction gives the exact same result!).")
            }

            SettingsSectionCard(title = "Best Scanning Practices") {
                GuideItem("Bright, even lighting", "Avoid harsh overhead lamps that cast bright white glare spots on glossy tiles.")
                GuideItem("Scan faces in any order", "Show any side of the cube anywhere in the camera view — CubeGuide recognizes each face by its center color, skips duplicates automatically, and reconstructs the 3D orientation.")
                GuideItem("Quick sticker fixes", "If warm room lighting makes red and orange look similar, tap the amber-highlighted tile on the 3D verification cube before solving.")
            }

            SettingsSectionCard(title = "Live AR Guidance & Recovery") {
                GuideItem("Rotating the whole cube", "You can turn the entire cube in your hands anytime — CubeGuide re-anchors the move to the physical center color.")
                GuideItem("Back-face (B) moves", "Because the rear face is hidden from the camera, CubeGuide clearly expands the 3D mini-cube and waits for your tap on Next.")
                GuideItem("Accidental wrong turn", "No need to rescan all 6 faces: follow the amber Undo arrow or tap Replan Now for an instant recovery path.")
            }
        }
    }
}

@Composable
private fun SettingsSectionCard(
    title: String,
    content: @Composable () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = CubeGuideColors.Surface1,
        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
        modifier = Modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            verticalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            Text(
                text = title,
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold),
                color = CubeGuideColors.AccentCyan
            )
            content()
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
    Row(
        modifier = Modifier.fillMaxWidth(),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Column(modifier = Modifier.weight(1f).padding(end = 12.dp)) {
            Text(title, style = MaterialTheme.typography.bodyLarge, color = CubeGuideColors.TextPrimary)
            Text(subtitle, style = MaterialTheme.typography.bodyMedium, color = CubeGuideColors.TextMuted)
        }
        Switch(
            checked = checked,
            onCheckedChange = onCheckedChange,
            colors = SwitchDefaults.colors(
                checkedThumbColor = CubeGuideColors.AccentCyanInk,
                checkedTrackColor = CubeGuideColors.AccentCyan
            )
        )
    }
}

@Composable
private fun DiagnosticRow(label: String, value: String) {
    Row(
        modifier = Modifier.fillMaxWidth(),
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Text(label, style = MaterialTheme.typography.bodyMedium, color = CubeGuideColors.TextMuted)
        Spacer(Modifier.width(12.dp))
        Text(value, style = MaterialTheme.typography.bodyMedium, color = CubeGuideColors.TextPrimary)
    }
}

@Composable
private fun GuideItem(heading: String, body: String) {
    Column(verticalArrangement = Arrangement.spacedBy(2.dp)) {
        Text(heading, style = MaterialTheme.typography.labelLarge, color = CubeGuideColors.TextPrimary)
        Text(body, style = MaterialTheme.typography.bodyMedium, color = CubeGuideColors.TextSecondary)
    }
}
