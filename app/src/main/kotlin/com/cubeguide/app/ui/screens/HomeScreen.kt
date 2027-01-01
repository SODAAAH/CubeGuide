package com.cubeguide.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.rememberScrollState
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.HelpOutline
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.School
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.FilledTonalButton
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.ui.ArSolvingUiState
import com.cubeguide.app.ui.components.CubeGuideBrandMark
import com.cubeguide.app.ui.theme.CubeGuideTheme
import java.text.SimpleDateFormat
import java.util.Date
import java.util.Locale

@Composable
fun HomeScreen(
    preferences: UserPreferences,
    recentSolves: List<SolveHistoryRecord>,
    onStartScanning: () -> Unit,
    onOpenSimulator: () -> Unit = {},
    onManualInput: () -> Unit,
    onOpenHistory: () -> Unit,
    onOpenSettings: () -> Unit,
    onOpenLearn: () -> Unit,
    onDismissTip: () -> Unit,
    activeSolve: ArSolvingUiState? = null,
    onResumeSolve: () -> Unit = {},
    onDiscardActiveSolve: () -> Unit = {}
) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val config = LocalConfiguration.current
    val isCompact = config.screenHeightDp < 700 || config.screenWidthDp < 370
    val heroCube = remember {
        CubeState.SOLVED.applyMoves("R U2 F' D L2 B R' U' F2 D'")
    }
    val dateFmt = remember { SimpleDateFormat("MMM d, HH:mm", Locale.getDefault()) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .statusBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 20.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(14.dp)
    ) {
        // Compact Material 3 Header: Brand Mark + Help + Settings
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            CubeGuideBrandMark(compact = false)
            Row(horizontalArrangement = Arrangement.spacedBy(2.dp)) {
                IconButton(
                    onClick = onOpenLearn,
                    modifier = Modifier.size(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Outlined.HelpOutline,
                        contentDescription = "Cube guide & notation",
                        tint = cs.onSurfaceVariant
                    )
                }
                IconButton(
                    onClick = onOpenSettings,
                    modifier = Modifier.size(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Settings,
                        contentDescription = "Settings",
                        tint = cs.onSurfaceVariant
                    )
                }
            }
        }

        // Hero Card: Properly Lit 3D Cube + Crisp Value Copy
        Surface(
            shape = MaterialTheme.shapes.large,
            color = cs.surfaceContainerLowest,
            border = BorderStroke(1.dp, cs.outlineVariant.copy(alpha = 0.45f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.fillMaxWidth()) {
                Box(
                    modifier = Modifier
                        .fillMaxWidth()
                        .height(if (isCompact) 188.dp else 238.dp),
                    contentAlignment = Alignment.Center
                ) {
                    InteractiveCube3D(
                        cubeState = heroCube,
                        modifier = Modifier.fillMaxSize(),
                        showColorblindGlyphs = preferences.colorblindSymbols,
                        ambientAutoSpin = true,
                        interactive = true,
                        targetViewportFill = 0.56f,
                        backgroundColor = ext.stageBackgroundGl
                    )
                    Surface(
                        shape = MaterialTheme.shapes.extraSmall,
                        color = cs.surfaceContainer.copy(alpha = 0.85f),
                        modifier = Modifier
                            .align(Alignment.BottomEnd)
                            .padding(10.dp)
                    ) {
                        Text(
                            text = "Drag to inspect",
                            style = MaterialTheme.typography.labelSmall,
                            color = cs.onSurfaceVariant,
                            modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                        )
                    }
                }
                Column(
                    modifier = Modifier
                        .fillMaxWidth()
                        .background(cs.surfaceContainerLow)
                        .padding(horizontal = 18.dp, vertical = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(4.dp)
                ) {
                    Text(
                        text = "Your cube. Your next move.",
                        style = if (isCompact) MaterialTheme.typography.headlineSmall else MaterialTheme.typography.headlineMedium,
                        color = cs.onSurface
                    )
                    Text(
                        text = "Scan, learn, and solve with confidence.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = cs.onSurfaceVariant
                    )
                }
            }
        }

        // Primary & Secondary Actions
        Column(verticalArrangement = Arrangement.spacedBy(10.dp)) {
            Button(
                onClick = onStartScanning,
                shape = MaterialTheme.shapes.medium,
                colors = ButtonDefaults.buttonColors(
                    containerColor = cs.primary,
                    contentColor = cs.onPrimary
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(54.dp)
                    .semantics { contentDescription = "Start Scanning Rubik's Cube" }
            ) {
                Icon(
                    imageVector = Icons.Rounded.CameraAlt,
                    contentDescription = null,
                    modifier = Modifier.size(20.dp)
                )
                Spacer(Modifier.width(10.dp))
                Text(
                    text = "Scan my cube",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                )
            }

            FilledTonalButton(
                onClick = onOpenSimulator,
                shape = MaterialTheme.shapes.small,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = cs.surfaceContainerHigh,
                    contentColor = cs.onSurface
                ),
                modifier = Modifier
                    .fillMaxWidth()
                    .height(48.dp)
                    .semantics { contentDescription = "Open 3D Cube Simulator" }
            ) {
                Icon(
                    imageVector = Icons.Outlined.ViewInAr,
                    contentDescription = null,
                    tint = cs.primary,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "Practice in 3D",
                    style = MaterialTheme.typography.labelLarge
                )
            }
        }

        // Conditional Resume Card — shown ONLY when a genuine unfinished solve exists
        if (activeSolve != null && activeSolve.hasUnfinishedSolve) {
            val progress = if (activeSolve.totalSteps > 0) {
                (activeSolve.currentStepIndex.toFloat() / activeSolve.totalSteps.toFloat()).coerceIn(0f, 1f)
            } else 0f
            Surface(
                shape = MaterialTheme.shapes.medium,
                color = cs.primaryContainer,
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(start = 14.dp, end = 12.dp, top = 12.dp, bottom = 14.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        verticalAlignment = Alignment.Top,
                        horizontalArrangement = Arrangement.SpaceBetween
                    ) {
                        Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                            Text(
                                text = "Continue your solve",
                                style = MaterialTheme.typography.titleMedium,
                                color = cs.onPrimaryContainer
                            )
                            Text(
                                text = "Step ${activeSolve.currentStepIndex + 1} of ${activeSolve.totalSteps} • ${activeSolve.remainingSteps} left",
                                style = MaterialTheme.typography.labelMedium,
                                color = cs.onPrimaryContainer.copy(alpha = 0.85f)
                            )
                        }
                        IconButton(
                            onClick = onDiscardActiveSolve,
                            modifier = Modifier.size(32.dp)
                        ) {
                            Icon(
                                imageVector = Icons.Outlined.Close,
                                contentDescription = "Discard unfinished solve",
                                tint = cs.onPrimaryContainer.copy(alpha = 0.78f),
                                modifier = Modifier.size(18.dp)
                            )
                        }
                    }
                    LinearProgressIndicator(
                        progress = { progress },
                        color = cs.primary,
                        trackColor = cs.onPrimaryContainer.copy(alpha = 0.2f),
                        drawStopIndicator = {},
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(4.dp)
                            .clip(MaterialTheme.shapes.extraSmall)
                    )
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.End
                    ) {
                        Button(
                            onClick = onResumeSolve,
                            shape = MaterialTheme.shapes.small,
                            colors = ButtonDefaults.buttonColors(
                                containerColor = cs.primary,
                                contentColor = cs.onPrimary
                            ),
                            modifier = Modifier.height(40.dp)
                        ) {
                            Icon(Icons.Outlined.PlayArrow, contentDescription = null, modifier = Modifier.size(16.dp))
                            Spacer(Modifier.width(4.dp))
                            Text("Resume", style = MaterialTheme.typography.labelLarge)
                        }
                    }
                }
            }
        }

        // Dismissible first-time lighting guidance tip
        if (!preferences.lightingTipDismissed) {
            Surface(
                shape = MaterialTheme.shapes.small,
                color = cs.surfaceContainer,
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(start = 14.dp, top = 8.dp, bottom = 8.dp, end = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Scan all 6 faces under bright, even lighting — zero notation knowledge required.",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = onDismissTip, modifier = Modifier.size(40.dp)) {
                        Icon(
                            imageVector = Icons.Outlined.Close,
                            contentDescription = "Dismiss tip",
                            tint = cs.onSurfaceVariant,
                            modifier = Modifier.size(16.dp)
                        )
                    }
                }
            }
        }

        // Recent Activity Section (real records only — no fake stats or charts)
        Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
            Row(
                modifier = Modifier.fillMaxWidth(),
                verticalAlignment = Alignment.CenterVertically,
                horizontalArrangement = Arrangement.SpaceBetween
            ) {
                Text(
                    text = "Recent activity",
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = cs.onSurface
                )
                if (recentSolves.isNotEmpty()) {
                    TextButton(onClick = onOpenHistory) {
                        Text("View all", style = MaterialTheme.typography.labelMedium, color = cs.primary)
                    }
                }
            }

            if (recentSolves.isEmpty()) {
                Surface(
                    shape = MaterialTheme.shapes.medium,
                    color = cs.surfaceContainerLow,
                    modifier = Modifier.fillMaxWidth()
                ) {
                    Text(
                        text = "No completed solves yet. Scan a cube or practice in 3D to record your first solve offline.",
                        style = MaterialTheme.typography.bodySmall,
                        color = cs.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp)
                    )
                }
            } else {
                Column(verticalArrangement = Arrangement.spacedBy(8.dp)) {
                    recentSolves.take(3).forEach { rec ->
                        Surface(
                            shape = MaterialTheme.shapes.medium,
                            color = cs.surfaceContainerLow,
                            modifier = Modifier
                                .fillMaxWidth()
                                .clickable(onClick = onOpenHistory)
                                .semantics(mergeDescendants = true) {}
                        ) {
                            Row(
                                modifier = Modifier.padding(horizontal = 14.dp, vertical = 12.dp),
                                verticalAlignment = Alignment.CenterVertically,
                                horizontalArrangement = Arrangement.SpaceBetween
                            ) {
                                Column(modifier = Modifier.weight(1f), verticalArrangement = Arrangement.spacedBy(2.dp)) {
                                    Text(
                                        text = "${rec.moveCount} moves • ${formatDurationCompact(rec.userElapsedMs)}",
                                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                                        color = cs.onSurface,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                    Text(
                                        text = "${dateFmt.format(Date(rec.timestampMs))} • ${rec.mode.title}",
                                        style = MaterialTheme.typography.labelSmall,
                                        color = cs.onSurfaceVariant,
                                        maxLines = 1,
                                        overflow = TextOverflow.Ellipsis
                                    )
                                }
                                Surface(
                                    shape = MaterialTheme.shapes.extraSmall,
                                    color = cs.surfaceContainerHigh
                                ) {
                                    val shortBadge = when (rec.optimality) {
                                        com.cubeguide.app.solver.OptimalityStatus.PROVEN_OPTIMAL -> "Optimal"
                                        com.cubeguide.app.solver.OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL -> "Near-Optimal"
                                        com.cubeguide.app.solver.OptimalityStatus.FAST_PRACTICAL -> "Practical"
                                    }
                                    Text(
                                        text = shortBadge,
                                        style = MaterialTheme.typography.labelSmall,
                                        color = cs.primary,
                                        maxLines = 1,
                                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                                    )
                                }
                            }
                        }
                    }
                }
            }
        }

        // Compact Learn + Manual Entry Row
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            OutlinedButton(
                onClick = onOpenLearn,
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(1.dp, cs.outlineVariant),
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp)
            ) {
                Icon(
                    imageVector = Icons.Outlined.School,
                    contentDescription = null,
                    tint = cs.primary,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "Learn notation",
                    style = MaterialTheme.typography.labelMedium,
                    color = cs.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
            OutlinedButton(
                onClick = onManualInput,
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(1.dp, cs.outlineVariant),
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp)
            ) {
                Icon(
                    imageVector = Icons.Outlined.Edit,
                    contentDescription = null,
                    tint = cs.onSurfaceVariant,
                    modifier = Modifier.size(16.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "Manual entry",
                    style = MaterialTheme.typography.labelMedium,
                    color = cs.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
            }
        }

        Spacer(Modifier.height(6.dp))
    }
}

fun formatDurationCompact(ms: Long): String {
    val totalSec = (ms / 1000L).coerceAtLeast(0L)
    val min = totalSec / 60L
    val sec = totalSec % 60L
    return if (min > 0) "${min}m ${sec}s" else "${sec}s"
}
