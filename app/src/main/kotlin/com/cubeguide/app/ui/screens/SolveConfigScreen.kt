package com.cubeguide.app.ui.screens

import androidx.compose.animation.AnimatedVisibility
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
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.outlined.Bolt
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.Tune
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Switch
import androidx.compose.material3.SwitchDefaults
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.solver.SolveMode
import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.system.ThermalStateSnapshot
import com.cubeguide.app.ui.SolveConfigUiState
import com.cubeguide.app.ui.theme.CubeGuideColors

@Composable
fun SolveConfigScreen(
    state: SolveConfigUiState,
    preferences: UserPreferences,
    thermalState: ThermalStateSnapshot,
    runtimeProfile: AdaptiveRuntimeProfile,
    onBack: () -> Unit,
    onSelectMode: (SolveMode) -> Unit,
    onToggleAutoAdvance: (Boolean) -> Unit,
    onToggleVoice: (Boolean) -> Unit,
    onSolveCube: () -> Unit,
    onCancelSolve: () -> Unit
) {
    var advancedExpanded by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
    ) {
        // Header
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically
        ) {
            IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                    contentDescription = "Back to verification",
                    tint = CubeGuideColors.TextPrimary
                )
            }
            Text(
                text = "Choose Solve Mode",
                style = MaterialTheme.typography.headlineMedium,
                color = CubeGuideColors.TextPrimary
            )
        }

        Spacer(Modifier.height(16.dp))

        Column(
            modifier = Modifier
                .weight(1f)
                .verticalScroll(rememberScrollState()),
            verticalArrangement = Arrangement.spacedBy(14.dp)
        ) {
            SolveModeCard(
                title = "Fast Practical Solve",
                badge = "Default • Fast Practical",
                headlineMetric = "Instant  •  ~19–20 moves  •  <0.3 s",
                description = "Calculates a clean, short solution almost immediately so you can start turning right away.",
                selected = state.selectedMode == SolveMode.FAST_PRACTICAL,
                enabled = !state.isSolving,
                icon = Icons.Outlined.Bolt,
                onClick = { onSelectMode(SolveMode.FAST_PRACTICAL) }
            )

            SolveModeCard(
                title = "Fewest Moves",
                badge = "Shortest Found — Near-Optimal",
                headlineMetric = "Refined  •  ~18–19 moves  •  up to ${"%.1f".format(runtimeProfile.fewestMovesBudgetMs / 1000.0)} s (${runtimeProfile.fewestMovesThreads}T)",
                description = "Searches across parallel orientations to trim extra turns and displays improving length live. Labeled Near-Optimal unless mathematically proven.",
                selected = state.selectedMode == SolveMode.FEWEST_MOVES,
                enabled = !state.isSolving,
                icon = Icons.Outlined.Tune,
                onClick = { onSelectMode(SolveMode.FEWEST_MOVES) }
            )

            // Collapsed Advanced Options Accordion (keeps beginner UI clean)
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(modifier = Modifier.padding(14.dp)) {
                    Row(
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable { advancedExpanded = !advancedExpanded },
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = "Advanced Options",
                            style = MaterialTheme.typography.titleMedium,
                            color = CubeGuideColors.TextSecondary
                        )
                        Icon(
                            imageVector = if (advancedExpanded) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                            contentDescription = "Toggle advanced options",
                            tint = CubeGuideColors.TextMuted
                        )
                    }

                    AnimatedVisibility(visible = advancedExpanded) {
                        Column(
                            modifier = Modifier.padding(top = 12.dp),
                            verticalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            AdvancedToggleRow(
                                title = "Auto-advance verified turns",
                                subtitle = "Automatically move to next step when camera confirms your turn",
                                checked = preferences.autoAdvanceVerification,
                                onCheckedChange = onToggleAutoAdvance
                            )
                            AdvancedToggleRow(
                                title = "Voice step announcements",
                                subtitle = "Speak each move aloud using offline device speech",
                                checked = preferences.voiceCoachingEnabled,
                                onCheckedChange = onToggleVoice
                            )
                            Surface(
                                shape = RoundedCornerShape(10.dp),
                                color = CubeGuideColors.Surface2,
                                modifier = Modifier.fillMaxWidth()
                            ) {
                                Column(modifier = Modifier.padding(10.dp)) {
                                    Text(
                                        text = "Metric: Half-Turn Metric (HTM)",
                                        style = MaterialTheme.typography.labelLarge,
                                        color = CubeGuideColors.TextPrimary
                                    )
                                    Text(
                                        text = "90° and 180° turns each count as 1 move. Thermal tier: ${thermalState.tier.label} (${thermalState.tier.solverThreads} threads max).",
                                        style = MaterialTheme.typography.bodyMedium,
                                        color = CubeGuideColors.TextMuted
                                    )
                                }
                            }
                        }
                    }
                }
            }

            if (state.errorMessage != null) {
                Surface(
                    shape = RoundedCornerShape(14.dp),
                    color = CubeGuideColors.Surface1,
                    border = BorderStroke(1.dp, CubeGuideColors.ErrorRed),
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = state.errorMessage,
                        style = MaterialTheme.typography.bodyMedium,
                        color = CubeGuideColors.ErrorRed,
                        modifier = Modifier.padding(12.dp)
                    )
                }
            }
        }

        Spacer(Modifier.height(14.dp))

        // Live Solving Progress / Primary Solve Cube CTA
        if (state.isSolving) {
            Surface(
                shape = RoundedCornerShape(18.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.AccentCyan),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 16.dp, vertical = 18.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(14.dp)
                ) {
                    CircularProgressIndicator(
                        color = MaterialTheme.colorScheme.primary,
                        trackColor = MaterialTheme.colorScheme.surfaceContainerHighest,
                        strokeWidth = 3.dp,
                        modifier = Modifier.size(28.dp)
                    )
                    Column(
                        modifier = Modifier.weight(1f),
                        verticalArrangement = Arrangement.spacedBy(4.dp)
                    ) {
                        val prog = state.liveProgress
                        Text(
                            text = if (prog != null) {
                                "Best found: ${prog.bestLengthSoFar} moves — refining..."
                            } else {
                                "Calculating shortest path..."
                            },
                            style = MaterialTheme.typography.titleMedium,
                            color = CubeGuideColors.TextPrimary
                        )
                        if (prog != null) {
                            Text(
                                text = "${"%.1f".format(prog.elapsedMs / 1000.0)}s • ${"%,d".format(prog.probes)} states",
                                style = MaterialTheme.typography.labelMedium,
                                color = MaterialTheme.colorScheme.primary,
                                maxLines = 1
                            )
                        }
                    }
                    OutlinedButton(
                        onClick = onCancelSolve,
                        border = BorderStroke(1.dp, CubeGuideColors.BorderInteractive)
                    ) {
                        Text("Cancel", color = CubeGuideColors.TextPrimary)
                    }
                }
            }
        } else {
            Button(
                onClick = onSolveCube,
                shape = MaterialTheme.shapes.medium,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.primary,
                    contentColor = MaterialTheme.colorScheme.onPrimary
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(54.dp)
            ) {
                Text(
                    text = "Solve Cube",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                )
            }
        }
    }
}

@Composable
private fun SolveModeCard(
    title: String,
    badge: String,
    headlineMetric: String,
    description: String,
    selected: Boolean,
    enabled: Boolean,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    onClick: () -> Unit
) {
    val cs = MaterialTheme.colorScheme
    Surface(
        shape = MaterialTheme.shapes.large,
        color = if (selected) cs.primaryContainer else cs.surfaceContainerLow,
        border = if (selected) BorderStroke(1.5.dp, cs.primary) else null,
        modifier = Modifier
            .fillMaxWidth()
            .clickable(enabled = enabled, onClick = onClick)
    ) {
        Column(modifier = Modifier.padding(16.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                horizontalArrangement = Arrangement.SpaceBetween,
                verticalAlignment = Alignment.CenterVertically
            ) {
                Row(verticalAlignment = Alignment.CenterVertically) {
                    Icon(
                        imageVector = icon,
                        contentDescription = null,
                        tint = if (selected) cs.primary else cs.onSurfaceVariant,
                        modifier = Modifier.size(20.dp)
                    )
                    Spacer(Modifier.width(8.dp))
                    Text(
                        text = title,
                        style = MaterialTheme.typography.titleLarge,
                        color = if (selected) cs.onPrimaryContainer else cs.onSurface
                    )
                }
            }
            Spacer(Modifier.height(6.dp))
            Text(
                text = badge,
                style = MaterialTheme.typography.labelMedium,
                color = if (selected) cs.primary else cs.onSurfaceVariant
            )
            Spacer(Modifier.height(6.dp))
            Text(
                text = headlineMetric,
                style = MaterialTheme.typography.labelLarge,
                color = if (selected) cs.onPrimaryContainer else cs.onSurface
            )
            Spacer(Modifier.height(4.dp))
            Text(
                text = description,
                style = MaterialTheme.typography.bodyMedium,
                color = if (selected) cs.onPrimaryContainer.copy(alpha = 0.88f) else cs.onSurfaceVariant
            )
        }
    }
}

@Composable
private fun AdvancedToggleRow(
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
