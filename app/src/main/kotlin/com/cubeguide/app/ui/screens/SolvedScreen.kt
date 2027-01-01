package com.cubeguide.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ExperimentalLayoutApi
import androidx.compose.foundation.layout.FlowRow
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
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.foundation.verticalScroll
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.automirrored.outlined.ListAlt
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.ExperimentalMaterial3Api
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.ModalBottomSheet
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.solver.OptimalityStatus
import com.cubeguide.app.ui.SolvedSummaryUiState
import com.cubeguide.app.ui.theme.CubeGuideColors

@OptIn(ExperimentalMaterial3Api::class, ExperimentalLayoutApi::class)
@Composable
fun SolvedScreen(
    summary: SolvedSummaryUiState,
    showColorblindGlyphs: Boolean,
    onScanAnother: () -> Unit,
    onDoneHome: () -> Unit
) {
    var showReviewSheet by remember { mutableStateOf(false) }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
    ) {
        // Minimal Top Done/Close Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                Icon(
                    imageVector = Icons.Outlined.CheckCircle,
                    contentDescription = null,
                    tint = CubeGuideColors.SuccessGreen,
                    modifier = Modifier.size(22.dp)
                )
                Spacer(Modifier.width(8.dp))
                Text(
                    text = "Cube Solved",
                    style = MaterialTheme.typography.headlineMedium,
                    color = CubeGuideColors.TextPrimary
                )
            }
            IconButton(onClick = onDoneHome, modifier = Modifier.size(44.dp)) {
                Icon(
                    imageVector = Icons.Outlined.Close,
                    contentDescription = "Return home",
                    tint = CubeGuideColors.TextSecondary
                )
            }
        }

        // Restrained Solved 3D Cube Stage with Subtle Success Ring
        val cs = MaterialTheme.colorScheme
        val ext = com.cubeguide.app.ui.theme.CubeGuideTheme.extendedColors
        Surface(
            shape = MaterialTheme.shapes.large,
            color = cs.surfaceContainerLowest,
            border = BorderStroke(1.dp, ext.success.copy(alpha = 0.35f)),
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
        ) {
            Box(contentAlignment = Alignment.Center, modifier = Modifier.fillMaxSize()) {
                Box(
                    modifier = Modifier
                        .size(216.dp)
                        .clip(CircleShape)
                        .border(1.5.dp, ext.success.copy(alpha = 0.28f), CircleShape)
                )
                InteractiveCube3D(
                    cubeState = CubeState.SOLVED,
                    showColorblindGlyphs = showColorblindGlyphs,
                    ambientAutoSpin = true,
                    emeraldCelebrationHalo = true,
                    interactive = true,
                    targetViewportFill = 0.56f,
                    backgroundColor = ext.stageBackgroundGl,
                    modifier = Modifier.fillMaxSize()
                )
            }
        }

        Spacer(Modifier.height(12.dp))

        // Solution Quality Honesty Badge
        val badgeColor = when (summary.optimality) {
            OptimalityStatus.PROVEN_OPTIMAL -> CubeGuideColors.SuccessGreen
            OptimalityStatus.SHORTEST_FOUND_NEAR_OPTIMAL -> CubeGuideColors.AccentCyan
            OptimalityStatus.FAST_PRACTICAL -> CubeGuideColors.TextSecondary
        }
        Surface(
            shape = RoundedCornerShape(16.dp),
            color = CubeGuideColors.Surface1,
            border = BorderStroke(1.dp, badgeColor.copy(alpha = 0.55f)),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(modifier = Modifier.padding(14.dp)) {
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.SpaceBetween,
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = summary.optimality.badgeLabel,
                        style = MaterialTheme.typography.labelLarge,
                        color = badgeColor
                    )
                    Text(
                        text = "Solved in ${summary.solveComputeMs} ms",
                        style = MaterialTheme.typography.labelMedium,
                        color = CubeGuideColors.TextMuted
                    )
                }
                Spacer(Modifier.height(4.dp))
                Text(
                    text = summary.optimality.detail,
                    style = MaterialTheme.typography.bodyMedium,
                    color = CubeGuideColors.TextSecondary
                )
            }
        }

        Spacer(Modifier.height(12.dp))

        // Clean 2-Column Metrics Summary Row
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            SolvedMetricCard(
                value = "${summary.finalMoves.size}",
                label = "HTM Moves",
                modifier = Modifier.weight(1f)
            )
            SolvedMetricCard(
                value = formatDurationCompact(summary.userElapsedMs),
                label = "Elapsed Time",
                modifier = Modifier.weight(1f)
            )
        }

        Spacer(Modifier.height(16.dp))

        // Primary CTA + Tonal Review Solution + Return Home
        Button(
            onClick = onScanAnother,
            shape = MaterialTheme.shapes.medium,
            colors = ButtonDefaults.buttonColors(
                containerColor = cs.primary,
                contentColor = cs.onPrimary
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(54.dp)
        ) {
            Icon(Icons.Outlined.CameraAlt, contentDescription = null, modifier = Modifier.size(20.dp))
            Spacer(Modifier.width(8.dp))
            Text(
                text = "Solve Another Cube",
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
            )
        }

        Spacer(Modifier.height(8.dp))

        androidx.compose.material3.FilledTonalButton(
            onClick = { showReviewSheet = true },
            shape = MaterialTheme.shapes.small,
            colors = ButtonDefaults.filledTonalButtonColors(
                containerColor = cs.surfaceContainerHigh,
                contentColor = cs.onSurface
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp)
        ) {
            Icon(Icons.AutoMirrored.Outlined.ListAlt, contentDescription = null, modifier = Modifier.size(18.dp))
            Spacer(Modifier.width(8.dp))
            Text("Review Solution")
        }

        androidx.compose.material3.TextButton(
            onClick = onDoneHome,
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
        ) {
            Text("Return Home", color = cs.onSurfaceVariant)
        }
    }

    if (showReviewSheet) {
        ModalBottomSheet(
            onDismissRequest = { showReviewSheet = false },
            containerColor = CubeGuideColors.Surface1
        ) {
            Column(
                modifier = Modifier
                    .fillMaxWidth()
                    .verticalScroll(rememberScrollState())
                    .padding(horizontal = 20.dp, vertical = 12.dp)
            ) {
                Text(
                    text = "Solution Sequence (${summary.finalMoves.size} HTM moves)",
                    style = MaterialTheme.typography.headlineMedium,
                    color = CubeGuideColors.TextPrimary
                )
                Spacer(Modifier.height(12.dp))
                if (summary.finalMoves.isEmpty()) {
                    Text(
                        text = "Your cube was already solved (0 moves).",
                        style = MaterialTheme.typography.bodyLarge,
                        color = CubeGuideColors.TextSecondary
                    )
                } else {
                    FlowRow(
                        horizontalArrangement = Arrangement.spacedBy(8.dp),
                        verticalArrangement = Arrangement.spacedBy(8.dp)
                    ) {
                        summary.finalMoves.forEachIndexed { idx, move ->
                            Surface(
                                shape = RoundedCornerShape(10.dp),
                                color = CubeGuideColors.Surface2,
                                border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle)
                            ) {
                                Text(
                                    text = "${idx + 1}. ${move.notation}",
                                    style = MaterialTheme.typography.labelLarge,
                                    color = CubeGuideColors.TextPrimary,
                                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp)
                                )
                            }
                        }
                    }
                    Spacer(Modifier.height(16.dp))
                    summary.finalMoves.forEachIndexed { idx, move ->
                        Row(
                            modifier = Modifier
                                .fillMaxWidth()
                                .padding(vertical = 4.dp),
                            horizontalArrangement = Arrangement.spacedBy(12.dp)
                        ) {
                            Text(
                                text = "${idx + 1}. ${move.notation}",
                                style = MaterialTheme.typography.labelLarge,
                                color = CubeGuideColors.AccentCyan,
                                modifier = Modifier.width(56.dp)
                            )
                            Text(
                                text = move.plainLanguageInstruction(),
                                style = MaterialTheme.typography.bodyMedium,
                                color = CubeGuideColors.TextSecondary
                            )
                        }
                    }
                }
                Spacer(Modifier.height(28.dp))
            }
        }
    }
}

@Composable
private fun SolvedMetricCard(
    value: String,
    label: String,
    modifier: Modifier = Modifier
) {
    Surface(
        shape = RoundedCornerShape(16.dp),
        color = CubeGuideColors.Surface1,
        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
        modifier = modifier
    ) {
        Column(
            modifier = Modifier.padding(14.dp),
            horizontalAlignment = Alignment.CenterHorizontally
        ) {
            Text(
                text = value,
                style = MaterialTheme.typography.headlineMedium.copy(fontWeight = FontWeight.Bold),
                color = CubeGuideColors.TextPrimary
            )
            Spacer(Modifier.height(2.dp))
            Text(
                text = label,
                style = MaterialTheme.typography.labelMedium,
                color = CubeGuideColors.TextMuted
            )
        }
    }
}
