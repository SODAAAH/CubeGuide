package com.cubeguide.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.horizontalScroll
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.PaddingValues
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
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.Redo
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.AutoFixHigh
import androidx.compose.material.icons.outlined.BugReport
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.Pause
import androidx.compose.material.icons.outlined.PlayArrow
import androidx.compose.material.icons.outlined.Replay
import androidx.compose.material.icons.outlined.RestartAlt
import androidx.compose.material.icons.outlined.Shuffle
import androidx.compose.material.icons.outlined.SkipNext
import androidx.compose.material.icons.outlined.SkipPrevious
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.CircularProgressIndicator
import androidx.compose.material3.FilterChip
import androidx.compose.material3.FilterChipDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.LinearProgressIndicator
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.LaunchedEffect
import androidx.compose.runtime.getValue
import androidx.compose.runtime.mutableIntStateOf
import androidx.compose.runtime.mutableStateOf
import androidx.compose.runtime.remember
import androidx.compose.runtime.setValue
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.cubeguide.app.model.AnimationSpeed
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeMove
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.simulator.CubeSimulatorSnapshot
import com.cubeguide.app.simulator.QaCampaignSummary
import com.cubeguide.app.ui.theme.CubeGuideColors
import kotlinx.coroutines.delay

data class SimulatorUiState(
    val engineSnapshot: CubeSimulatorSnapshot = CubeSimulatorSnapshot(),
    val isSolving: Boolean = false,
    val isAutoPlaying: Boolean = false,
    val isReplaying: Boolean = false,
    val animationSpeed: AnimationSpeed = AnimationSpeed.NORMAL,
    val solveLatencyMs: Long? = null,
    val showQaDiagnostics: Boolean = false,
    val isRunningQa: Boolean = false,
    val qaSummary: QaCampaignSummary? = null,
    val aiStatusSummary: String = "Checking AI detectors..."
)

@Composable
fun SimulatorScreen(
    state: SimulatorUiState,
    showColorblindGlyphs: Boolean,
    onBack: () -> Unit,
    onApplyMove: (CubeMove) -> Unit,
    onScramble: () -> Unit,
    onUndo: () -> Unit,
    onRedo: () -> Unit,
    onResetSolved: () -> Unit,
    onReplayFromStart: () -> Unit,
    onSolve: () -> Unit,
    onGuidedNext: () -> Unit,
    onGuidedPrev: () -> Unit,
    onToggleAutoPlay: () -> Unit,
    onCycleSpeed: () -> Unit,
    onToggleQaDiagnostics: () -> Unit,
    onRunVirtualQa: () -> Unit,
    onTestInvalidState: () -> Unit,
    onOpenVirtualCameraScanner: () -> Unit = {}
) {
    val snap = state.engineSnapshot
    var selectedQuarterTurns by remember { mutableIntStateOf(1) } // 1 = CW, 3 = Prime, 2 = Double

    // Guided solution auto-playback ticker (strictly advances through verified simulator steps)
    LaunchedEffect(state.isAutoPlaying, snap.guidedStepIndex, state.animationSpeed) {
        if (state.isAutoPlaying && snap.hasGuidedSolution && !snap.guidedComplete) {
            val delayMs = when (state.animationSpeed) {
                AnimationSpeed.NORMAL -> 850L
                AnimationSpeed.SLOW -> 1350L
                AnimationSpeed.VERY_SLOW -> 1900L
            }
            delay(delayMs)
            onGuidedNext()
        }
    }

    val activeInstr = snap.currentGuidedInstruction
    val displayMoveFor3D = activeInstr?.viewMove ?: snap.lastAnimatedMove

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .verticalScroll(rememberScrollState())
            .padding(horizontal = 16.dp, vertical = 10.dp),
        verticalArrangement = Arrangement.spacedBy(10.dp)
    ) {
        // Header bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                IconButton(onClick = onBack, modifier = Modifier.size(44.dp)) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                        contentDescription = "Back to Home",
                        tint = CubeGuideColors.TextPrimary
                    )
                }
                Column {
                    Text(
                        text = "3D Cube Simulator",
                        style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.Bold),
                        color = CubeGuideColors.TextPrimary
                    )
                    Text(
                        text = "Seed #${snap.scrambleSeed} • ${snap.moveHistory.size} moves",
                        style = MaterialTheme.typography.labelSmall,
                        color = CubeGuideColors.TextMuted
                    )
                }
            }

            Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                val (badgeText, badgeBg, badgeFg) = when {
                    !snap.isValid -> Triple("INVALID", CubeGuideColors.ErrorRed.copy(alpha = 0.20f), CubeGuideColors.ErrorRed)
                    snap.isSolved -> Triple("SOLVED", CubeGuideColors.SuccessGreen.copy(alpha = 0.20f), CubeGuideColors.SuccessGreen)
                    else -> Triple("SCRAMBLED", CubeGuideColors.AccentCyan.copy(alpha = 0.16f), CubeGuideColors.AccentCyan)
                }
                Surface(
                    shape = RoundedCornerShape(10.dp),
                    color = badgeBg,
                    border = BorderStroke(1.dp, badgeFg.copy(alpha = 0.45f))
                ) {
                    Text(
                        text = badgeText,
                        style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                        color = badgeFg,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
                IconButton(
                    onClick = onToggleQaDiagnostics,
                    modifier = Modifier
                        .size(40.dp)
                        .semantics { contentDescription = "Toggle Virtual Camera QA Diagnostics" }
                ) {
                    Icon(
                        imageVector = Icons.Outlined.BugReport,
                        contentDescription = "Virtual QA Diagnostics",
                        tint = if (state.showQaDiagnostics) CubeGuideColors.AccentCyan else CubeGuideColors.TextSecondary
                    )
                }
            }
        }

        // Interactive 3D OpenGL ES Cube Viewport
        Surface(
            shape = MaterialTheme.shapes.large,
            color = MaterialTheme.colorScheme.surfaceContainerLowest,
            border = BorderStroke(
                width = 1.dp,
                color = if (snap.isSolved) CubeGuideColors.SuccessGreen.copy(alpha = 0.55f) else MaterialTheme.colorScheme.outlineVariant.copy(alpha = 0.5f)
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(272.dp)
        ) {
            Box(modifier = Modifier.fillMaxSize()) {
                InteractiveCube3D(
                    cubeState = snap.currentState,
                    modifier = Modifier.fillMaxSize(),
                    showColorblindGlyphs = showColorblindGlyphs,
                    animatedMove = displayMoveFor3D,
                    highlightTargetFace = activeInstr?.viewMove?.face,
                    animationSpeed = state.animationSpeed,
                    oneShotDemo = true,
                    replayNonce = snap.animationNonce,
                    emeraldCelebrationHalo = snap.isSolved,
                    interactive = true,
                    targetViewportFill = 0.55f,
                    backgroundColor = com.cubeguide.app.ui.theme.CubeGuideTheme.extendedColors.stageBackgroundGl
                )
                Surface(
                    shape = MaterialTheme.shapes.extraSmall,
                    color = MaterialTheme.colorScheme.surfaceContainer.copy(alpha = 0.85f),
                    modifier = Modifier
                        .align(Alignment.BottomEnd)
                        .padding(10.dp)
                ) {
                    Text(
                        text = "Drag to orbit",
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        modifier = Modifier.padding(horizontal = 8.dp, vertical = 4.dp)
                    )
                }
            }
        }

        // Invalid-State Banner (when invalid state is loaded or tested)
        val valRes = snap.validationResult
        if (valRes is ValidationResult.Invalid) {
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = CubeGuideColors.ErrorRed.copy(alpha = 0.14f),
                border = BorderStroke(1.dp, CubeGuideColors.ErrorRed.copy(alpha = 0.5f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(12.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(10.dp)
                ) {
                    Icon(Icons.Outlined.WarningAmber, contentDescription = null, tint = CubeGuideColors.ErrorRed)
                    Column(modifier = Modifier.weight(1f)) {
                        Text(
                            text = "Invalid Cube State: ${valRes.headline}",
                            style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.Bold),
                            color = CubeGuideColors.ErrorRed
                        )
                        Text(
                            text = valRes.explanation,
                            style = MaterialTheme.typography.bodySmall,
                            color = CubeGuideColors.TextSecondary
                        )
                    }
                    TextButton(onClick = onResetSolved) {
                        Text("Reset", color = CubeGuideColors.AccentCyan)
                    }
                }
            }
        }

        // Error Banner
        snap.lastError?.let { err ->
            Text(
                text = err,
                style = MaterialTheme.typography.bodySmall,
                color = CubeGuideColors.WarningAmber,
                modifier = Modifier.padding(horizontal = 4.dp)
            )
        }

        // Guided Solution Playback Card (when real Rust min2phase solution is loaded)
        if (snap.hasGuidedSolution) {
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.45f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        Text(
                            text = if (snap.guidedComplete) {
                                "Solved! Verified ${snap.verifiedStepsCount}/${snap.guidedSolution.size} moves"
                            } else {
                                "Step ${snap.guidedStepIndex + 1} of ${snap.guidedSolution.size} • ${activeInstr?.supplementaryNotation ?: ""}"
                            },
                            style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Bold),
                            color = if (snap.guidedComplete) CubeGuideColors.SuccessGreen else CubeGuideColors.AccentCyan
                        )
                        state.solveLatencyMs?.let { ms ->
                            Text(
                                text = "Rust min2phase • ${ms}ms",
                                style = MaterialTheme.typography.labelSmall,
                                color = CubeGuideColors.TextMuted
                            )
                        }
                    }

                    LinearProgressIndicator(
                        progress = {
                            if (snap.guidedSolution.isEmpty()) 1f
                            else snap.guidedStepIndex.toFloat() / snap.guidedSolution.size.toFloat()
                        },
                        modifier = Modifier
                            .fillMaxWidth()
                            .height(6.dp)
                            .clip(RoundedCornerShape(3.dp)),
                        color = if (snap.guidedComplete) CubeGuideColors.SuccessGreen else CubeGuideColors.AccentCyan,
                        trackColor = CubeGuideColors.BgBase
                    )

                    if (activeInstr != null) {
                        Text(
                            text = "${activeInstr.directionBadge.glyph} ${activeInstr.primaryInstruction}",
                            style = MaterialTheme.typography.bodyMedium.copy(fontWeight = FontWeight.Medium),
                            color = CubeGuideColors.TextPrimary
                        )
                    } else if (snap.guidedComplete) {
                        Row(verticalAlignment = Alignment.CenterVertically, horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                            Icon(Icons.Outlined.CheckCircle, contentDescription = null, tint = CubeGuideColors.SuccessGreen, modifier = Modifier.size(18.dp))
                            Text(
                                text = "Every guided move independently verified to solved state.",
                                style = MaterialTheme.typography.bodySmall,
                                color = CubeGuideColors.SuccessGreen
                            )
                        }
                    }

                    Row(
                        modifier = Modifier.fillMaxWidth(),
                        horizontalArrangement = Arrangement.SpaceBetween,
                        verticalAlignment = Alignment.CenterVertically
                    ) {
                        IconButton(onClick = onGuidedPrev, enabled = snap.guidedStepIndex > 0) {
                            Icon(Icons.Outlined.SkipPrevious, contentDescription = "Previous step", tint = CubeGuideColors.TextPrimary)
                        }
                        Button(
                            onClick = onToggleAutoPlay,
                            enabled = !snap.guidedComplete,
                            shape = RoundedCornerShape(14.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = CubeGuideColors.AccentCyan,
                                contentColor = CubeGuideColors.AccentCyanInk
                            ),
                            contentPadding = PaddingValues(horizontal = 16.dp, vertical = 6.dp)
                        ) {
                            Icon(
                                imageVector = if (state.isAutoPlaying) Icons.Outlined.Pause else Icons.Outlined.PlayArrow,
                                contentDescription = null,
                                modifier = Modifier.size(18.dp)
                            )
                            Spacer(Modifier.width(6.dp))
                            Text(if (state.isAutoPlaying) "Pause" else "Play Guide")
                        }
                        IconButton(onClick = onGuidedNext, enabled = !snap.guidedComplete) {
                            Icon(Icons.Outlined.SkipNext, contentDescription = "Next step", tint = CubeGuideColors.TextPrimary)
                        }
                        TextButton(onClick = onCycleSpeed) {
                            Text(state.animationSpeed.shortBadge, color = CubeGuideColors.TextSecondary)
                        }
                    }
                }
            }
        }

        // Primary Simulator Actions: Scramble (Tonal) + Solve (Primary)
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            androidx.compose.material3.FilledTonalButton(
                onClick = onScramble,
                shape = MaterialTheme.shapes.small,
                colors = ButtonDefaults.filledTonalButtonColors(
                    containerColor = MaterialTheme.colorScheme.surfaceContainerHigh,
                    contentColor = MaterialTheme.colorScheme.onSurface
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp)
                    .semantics { contentDescription = "Scramble Virtual Cube" }
            ) {
                Icon(Icons.Outlined.Shuffle, contentDescription = null, modifier = Modifier.size(18.dp))
                Spacer(Modifier.width(6.dp))
                Text("Scramble")
            }

            Button(
                onClick = onSolve,
                enabled = !state.isSolving && snap.isValid && !snap.isSolved,
                shape = MaterialTheme.shapes.medium,
                colors = ButtonDefaults.buttonColors(
                    containerColor = MaterialTheme.colorScheme.primary,
                    contentColor = MaterialTheme.colorScheme.onPrimary
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(48.dp)
                    .semantics { contentDescription = "Solve Virtual Cube" }
            ) {
                if (state.isSolving) {
                    CircularProgressIndicator(modifier = Modifier.size(18.dp), strokeWidth = 2.dp, color = MaterialTheme.colorScheme.onPrimary)
                } else {
                    Icon(Icons.Outlined.AutoFixHigh, contentDescription = null, modifier = Modifier.size(18.dp))
                }
                Spacer(Modifier.width(6.dp))
                Text(if (state.isSolving) "Solving..." else "Solve Cube", fontWeight = FontWeight.SemiBold)
            }
        }

        // History Transport Controls: Undo, Redo, Replay, Reset
        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.spacedBy(8.dp)
        ) {
            SimulatorMiniAction("Undo", Icons.AutoMirrored.Outlined.Undo, snap.canUndo, Modifier.weight(1f), onUndo)
            SimulatorMiniAction("Redo", Icons.AutoMirrored.Outlined.Redo, snap.canRedo, Modifier.weight(1f), onRedo)
            SimulatorMiniAction("Replay", Icons.Outlined.Replay, snap.moveHistory.isNotEmpty() || snap.hasGuidedSolution, Modifier.weight(1f), onReplayFromStart)
            SimulatorMiniAction("Reset", Icons.Outlined.RestartAlt, true, Modifier.weight(1f), onResetSolved)
        }

        // Standard Notation Move Controls (U, D, L, R, F, B + CW / Prime / Double)
        Surface(
            shape = RoundedCornerShape(16.dp),
            color = CubeGuideColors.Surface1,
            border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
            modifier = Modifier.fillMaxWidth()
        ) {
            Column(
                modifier = Modifier.padding(12.dp),
                verticalArrangement = Arrangement.spacedBy(10.dp)
            ) {
                Column(
                    modifier = Modifier.fillMaxWidth(),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "Face Turns (Standard Notation)",
                        style = MaterialTheme.typography.labelLarge.copy(fontWeight = FontWeight.SemiBold),
                        color = MaterialTheme.colorScheme.onSurface
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(6.dp)) {
                        listOf(1 to "90° CW", 3 to "Prime '", 2 to "Double 2").forEach { (q, lbl) ->
                            FilterChip(
                                selected = selectedQuarterTurns == q,
                                onClick = { selectedQuarterTurns = q },
                                label = { Text(lbl, style = MaterialTheme.typography.labelSmall, maxLines = 1) },
                                colors = FilterChipDefaults.filterChipColors(
                                    selectedContainerColor = MaterialTheme.colorScheme.primaryContainer,
                                    selectedLabelColor = MaterialTheme.colorScheme.onPrimaryContainer
                                )
                            )
                        }
                    }
                }

                val faces = listOf(Face.U, Face.D, Face.L, Face.R, Face.F, Face.B)
                Row(
                    modifier = Modifier.fillMaxWidth(),
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    faces.forEach { face ->
                        val move = CubeMove(face, selectedQuarterTurns)
                        val dotColor = faceAccentColor(snap.currentState.centerColor(face))
                        OutlinedButton(
                            onClick = { onApplyMove(move) },
                            shape = RoundedCornerShape(12.dp),
                            border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                            contentPadding = PaddingValues(vertical = 10.dp, horizontal = 4.dp),
                            modifier = Modifier
                                .weight(1f)
                                .semantics { contentDescription = "Turn ${move.notation}" }
                        ) {
                            Column(horizontalAlignment = Alignment.CenterHorizontally) {
                                Box(
                                    modifier = Modifier
                                        .size(8.dp)
                                        .clip(CircleShape)
                                        .background(dotColor)
                                )
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = move.notation,
                                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Bold),
                                    color = CubeGuideColors.TextPrimary
                                )
                            }
                        }
                    }
                }

                // Move history strip
                if (snap.moveHistory.isNotEmpty() || snap.scrambleMoves.isNotEmpty()) {
                    val seqText = if (snap.moveHistory.isNotEmpty()) {
                        "History: " + CubeMove.formatSequence(snap.moveHistory.takeLast(24))
                    } else {
                        "Scramble: " + CubeMove.formatSequence(snap.scrambleMoves)
                    }
                    Text(
                        text = seqText,
                        style = MaterialTheme.typography.labelSmall,
                        color = CubeGuideColors.TextMuted,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis,
                        modifier = Modifier.horizontalScroll(rememberScrollState())
                    )
                }
            }
        }

        // Collapsible Virtual Camera & AI QA Diagnostics Panel
        if (state.showQaDiagnostics) {
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.35f)),
                modifier = Modifier.fillMaxWidth()
            ) {
                Column(
                    modifier = Modifier.padding(12.dp),
                    verticalArrangement = Arrangement.spacedBy(8.dp)
                ) {
                    Text(
                        text = "AI Vision & Automated Virtual Camera QA",
                        style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.Bold),
                        color = CubeGuideColors.AccentCyan
                    )
                    Text(
                        text = state.aiStatusSummary,
                        style = MaterialTheme.typography.bodySmall,
                        color = CubeGuideColors.TextSecondary
                    )
                    Row(horizontalArrangement = Arrangement.spacedBy(8.dp), modifier = Modifier.fillMaxWidth()) {
                        Button(
                            onClick = onOpenVirtualCameraScanner,
                            enabled = snap.isValid,
                            shape = RoundedCornerShape(12.dp),
                            colors = ButtonDefaults.buttonColors(
                                containerColor = CubeGuideColors.AccentCyan,
                                contentColor = CubeGuideColors.AccentCyanInk
                            ),
                            modifier = Modifier
                                .weight(1f)
                                .semantics { contentDescription = "Scan Virtual Cube in Real Scanner" }
                        ) {
                            Text("Scan in Real Scanner", maxLines = 1)
                        }
                        OutlinedButton(
                            onClick = onTestInvalidState,
                            shape = RoundedCornerShape(12.dp),
                            border = BorderStroke(1.dp, CubeGuideColors.WarningAmber.copy(alpha = 0.5f))
                        ) {
                            Text("Test Invalid", color = CubeGuideColors.WarningAmber)
                        }
                    }

                    OutlinedButton(
                        onClick = onRunVirtualQa,
                        enabled = !state.isRunningQa,
                        shape = RoundedCornerShape(12.dp),
                        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                        modifier = Modifier.fillMaxWidth()
                    ) {
                        if (state.isRunningQa) {
                            CircularProgressIndicator(modifier = Modifier.size(16.dp), strokeWidth = 2.dp, color = CubeGuideColors.AccentCyan)
                            Spacer(Modifier.width(6.dp))
                            Text("Running E2E QA...", color = CubeGuideColors.TextPrimary)
                        } else {
                            Text("Run Virtual Camera E2E QA", color = CubeGuideColors.TextPrimary)
                        }
                    }

                    state.qaSummary?.let { qa ->
                        val det = qa.detectionMetrics
                        Text(
                            text = "E2E Workflows: ${qa.successfulWorkflows}/${qa.totalWorkflows} passed | " +
                                "Detection: ${det.positiveFramesDetected}/${det.positiveFramesTested} | " +
                                "Hard-Neg FP: ${det.hardNegativeFalseCaptures}/${det.hardNegativeFramesTested} | " +
                                "Invalid Rejected: ${qa.invalidStatesRejected}/${qa.invalidStatesTested} | " +
                                "Avg Latency: ${"%.0f".format(qa.meanWorkflowLatencyMs)} ms",
                            style = MaterialTheme.typography.bodySmall,
                            color = if (qa.failedWorkflows == 0) CubeGuideColors.SuccessGreen else CubeGuideColors.WarningAmber
                        )
                    }
                }
            }
        }
    }
}

@Composable
private fun SimulatorMiniAction(
    label: String,
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    enabled: Boolean,
    modifier: Modifier = Modifier,
    onClick: () -> Unit
) {
    OutlinedButton(
        onClick = onClick,
        enabled = enabled,
        shape = RoundedCornerShape(12.dp),
        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
        contentPadding = PaddingValues(horizontal = 4.dp, vertical = 8.dp),
        modifier = modifier
    ) {
        Icon(icon, contentDescription = null, modifier = Modifier.size(15.dp))
        Spacer(Modifier.width(4.dp))
        Text(label, fontSize = 11.sp, maxLines = 1)
    }
}

private fun faceAccentColor(color: CubeColor): Color = when (color) {
    CubeColor.WHITE -> Color(0xFFF3F4F6)
    CubeColor.YELLOW -> Color(0xFFFACC15)
    CubeColor.RED -> Color(0xFFEF4444)
    CubeColor.ORANGE -> Color(0xFFF97316)
    CubeColor.GREEN -> Color(0xFF22C55E)
    CubeColor.BLUE -> Color(0xFF3B82F6)
}
