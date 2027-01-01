package com.cubeguide.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.clickable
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
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.automirrored.outlined.Undo
import androidx.compose.material.icons.outlined.CameraAlt
import androidx.compose.material.icons.outlined.CheckCircle
import androidx.compose.material.icons.outlined.ExpandLess
import androidx.compose.material.icons.outlined.ExpandMore
import androidx.compose.material.icons.outlined.GridOn
import androidx.compose.material.icons.outlined.Restore
import androidx.compose.material.icons.outlined.Shuffle
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material.icons.outlined.WarningAmber
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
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
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.model.Face
import com.cubeguide.app.model.ValidationResult
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.ui.VerificationUiState
import com.cubeguide.app.ui.theme.CubeGuideColors

@Composable
fun VerificationScreen(
    state: VerificationUiState,
    showColorblindGlyphs: Boolean,
    onBack: () -> Unit,
    onSelectSticker: (Int) -> Unit,
    onPaintSelected: (CubeColor) -> Unit,
    onUndo: () -> Unit,
    onResetToOriginal: () -> Unit,
    onToggle2DNet: () -> Unit,
    onFocusSuspect: () -> Unit,
    onRescanFace: (Face) -> Unit,
    onPracticeScramble: () -> Unit,
    onContinue: () -> Unit
) {
    val isValid = state.validationResult is ValidationResult.Valid
    val selectedFace = state.selectedStickerIndex?.let { Face.fromIndex(it / 9) } ?: Face.F

    val cs = MaterialTheme.colorScheme
    val ext = com.cubeguide.app.ui.theme.CubeGuideTheme.extendedColors
    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(cs.background)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 10.dp)
    ) {
        // Header: Back, Title, Live Validation Pill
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
                    text = "Verify Cube",
                    style = MaterialTheme.typography.headlineMedium,
                    color = CubeGuideColors.TextPrimary
                )
            }

            // Tapping invalid pill automatically orbits 3D model to lowest-confidence suspect tile
            val pillBg = when {
                !isValid -> cs.errorContainer
                state.lowConfidenceIndices.isNotEmpty() -> ext.warningContainer
                else -> ext.successContainer
            }
            val pillColor = when {
                !isValid -> cs.onErrorContainer
                state.lowConfidenceIndices.isNotEmpty() -> ext.onWarningContainer
                else -> ext.onSuccessContainer
            }
            val pillText = when (val vr = state.validationResult) {
                is ValidationResult.Valid -> if (state.lowConfidenceIndices.isNotEmpty()) {
                    "Check ${state.lowConfidenceIndices.size}"
                } else {
                    "Valid • Ready"
                }
                is ValidationResult.Invalid -> vr.headline
            }
            Surface(
                shape = MaterialTheme.shapes.extraSmall,
                color = pillBg,
                modifier = Modifier.clickable(onClick = onFocusSuspect)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(6.dp)
                ) {
                    Icon(
                        imageVector = if (isValid) Icons.Outlined.CheckCircle else Icons.Outlined.WarningAmber,
                        contentDescription = null,
                        tint = pillColor,
                        modifier = Modifier.size(16.dp)
                    )
                    Text(
                        text = pillText,
                        style = MaterialTheme.typography.labelMedium,
                        color = pillColor
                    )
                }
            }
        }

        // Diagnostic explanation banner when invalid or low-confidence tiles exist
        when (val vr = state.validationResult) {
            is ValidationResult.Invalid -> {
                var showTechnical by remember(vr.code, vr.technicalDetails) { mutableStateOf(false) }
                Spacer(Modifier.height(8.dp))
                Surface(
                    shape = MaterialTheme.shapes.medium,
                    color = cs.errorContainer,
                    modifier = Modifier
                        .fillMaxWidth()
                        .clickable(onClick = onFocusSuspect)
                ) {
                    Column(modifier = Modifier.padding(12.dp)) {
                        Text(
                            text = vr.explanation,
                            style = MaterialTheme.typography.bodyMedium,
                            color = cs.onErrorContainer
                        )
                        if (vr.technicalDetails.isNotBlank()) {
                            Spacer(Modifier.height(6.dp))
                            Row(
                                verticalAlignment = Alignment.CenterVertically,
                                modifier = Modifier.clickable { showTechnical = !showTechnical }
                            ) {
                                Text(
                                    text = if (showTechnical) "Hide technical details" else "Technical details",
                                    style = MaterialTheme.typography.labelMedium,
                                    color = cs.onErrorContainer.copy(alpha = 0.85f)
                                )
                                Spacer(Modifier.width(4.dp))
                                Icon(
                                    imageVector = if (showTechnical) Icons.Outlined.ExpandLess else Icons.Outlined.ExpandMore,
                                    contentDescription = null,
                                    tint = cs.onErrorContainer.copy(alpha = 0.85f),
                                    modifier = Modifier.size(16.dp)
                                )
                            }
                            if (showTechnical) {
                                Spacer(Modifier.height(4.dp))
                                Text(
                                    text = vr.technicalDetails,
                                    style = MaterialTheme.typography.labelSmall,
                                    color = cs.onErrorContainer.copy(alpha = 0.9f)
                                )
                            }
                        }
                    }
                }
            }
            is ValidationResult.Valid -> {
                if (state.lowConfidenceIndices.isNotEmpty()) {
                    Spacer(Modifier.height(8.dp))
                    Surface(
                        shape = RoundedCornerShape(14.dp),
                        color = CubeGuideColors.Surface1,
                        border = BorderStroke(1.dp, CubeGuideColors.WarningAmber.copy(alpha = 0.7f)),
                        modifier = Modifier
                            .fillMaxWidth()
                            .clickable(onClick = onFocusSuspect)
                    ) {
                        Text(
                            text = "Amber-ringed stickers had narrow color margin. Tap any sticker to inspect or correct.",
                            style = MaterialTheme.typography.bodyMedium,
                            color = CubeGuideColors.TextSecondary,
                            modifier = Modifier.padding(12.dp)
                        )
                    }
                }
            }
        }

        Spacer(Modifier.height(10.dp))

        // Main Interactive 3D Cube / 2D Flat Net Stage
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth()
                .clip(MaterialTheme.shapes.large)
                .background(cs.surfaceContainerLowest)
                .border(1.dp, cs.outlineVariant.copy(alpha = 0.5f), MaterialTheme.shapes.large)
        ) {
            if (state.show2DNet) {
                CubeFlatNet2D(
                    state = state.editedState,
                    selectedIndex = state.selectedStickerIndex,
                    lowConfidence = state.lowConfidenceIndices,
                    showGlyphs = showColorblindGlyphs,
                    onSelect = onSelectSticker,
                    modifier = Modifier
                        .fillMaxSize()
                        .padding(14.dp)
                )
            } else {
                InteractiveCube3D(
                    cubeState = state.editedState,
                    lowConfidenceIndices = state.lowConfidenceIndices,
                    selectedStickerIndex = state.selectedStickerIndex,
                    showColorblindGlyphs = showColorblindGlyphs,
                    focusStickerTrigger = state.focusStickerTrigger,
                    backgroundColor = ext.stageBackgroundGl,
                    onStickerTapped = onSelectSticker,
                    modifier = Modifier.fillMaxSize()
                )
            }

            // Corner 3D <-> 2D toggle pill
            Surface(
                shape = RoundedCornerShape(16.dp),
                color = CubeGuideColors.HudScrim,
                border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                modifier = Modifier
                    .align(Alignment.TopEnd)
                    .padding(10.dp)
                    .clickable(onClick = onToggle2DNet)
            ) {
                Row(
                    modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
                    verticalAlignment = Alignment.CenterVertically,
                    horizontalArrangement = Arrangement.spacedBy(5.dp)
                ) {
                    Icon(
                        imageVector = if (state.show2DNet) Icons.Outlined.ViewInAr else Icons.Outlined.GridOn,
                        contentDescription = null,
                        tint = CubeGuideColors.AccentCyan,
                        modifier = Modifier.size(16.dp)
                    )
                    Text(
                        text = if (state.show2DNet) "3D View" else "2D Net",
                        style = MaterialTheme.typography.labelMedium,
                        color = CubeGuideColors.TextPrimary
                    )
                }
            }

            // Undo / Reset / Practice Scramble quick toolbar at bottom of viewport
            Row(
                modifier = Modifier
                    .align(Alignment.BottomStart)
                    .padding(8.dp),
                horizontalArrangement = Arrangement.spacedBy(4.dp)
            ) {
                if (state.undoStack.isNotEmpty()) {
                    SmallViewportChip(
                        icon = Icons.AutoMirrored.Outlined.Undo,
                        label = "Undo",
                        onClick = onUndo
                    )
                    SmallViewportChip(
                        icon = Icons.Outlined.Restore,
                        label = "Reset",
                        onClick = onResetToOriginal
                    )
                }
                if (!state.fromCameraScan) {
                    SmallViewportChip(
                        icon = Icons.Outlined.Shuffle,
                        label = "Random Scramble",
                        onClick = onPracticeScramble
                    )
                }
            }
        }

        Spacer(Modifier.height(14.dp))

        // Color Palette Dock (6 Circular 48dp Swatches with optional colorblind glyphs)
        Text(
            text = if (state.selectedStickerIndex != null) {
                "Tap a color to paint ${selectedFace.displayName} sticker #${(state.selectedStickerIndex % 9) + 1}"
            } else {
                "Tap any sticker on the cube to correct its color"
            },
            style = MaterialTheme.typography.bodyMedium,
            color = CubeGuideColors.TextSecondary
        )

        Spacer(Modifier.height(10.dp))

        Row(
            modifier = Modifier.fillMaxWidth(),
            horizontalArrangement = Arrangement.SpaceBetween,
            verticalAlignment = Alignment.CenterVertically
        ) {
            CubeColor.ALL.forEach { color ->
                val isSelectedBrush = state.selectedBrushColor == color
                Column(
                    horizontalAlignment = Alignment.CenterHorizontally,
                    verticalArrangement = Arrangement.spacedBy(3.dp),
                    modifier = Modifier
                        .clickable { onPaintSelected(color) }
                        .semantics { contentDescription = "Paint ${color.displayName}" }
                ) {
                    Box(
                        modifier = Modifier
                            .size(44.dp)
                            .clip(CircleShape)
                            .background(Color(color.argbHex))
                            .border(
                                width = if (isSelectedBrush) 3.dp else 1.dp,
                                color = if (isSelectedBrush) cs.primary else cs.outlineVariant,
                                shape = CircleShape
                            ),
                        contentAlignment = Alignment.Center
                    ) {
                        if (showColorblindGlyphs) {
                            Text(
                                text = color.colorblindGlyph,
                                style = MaterialTheme.typography.titleMedium,
                                color = if (color.glyphDarkInk) cs.surfaceContainerLowest else Color.White
                            )
                        }
                    }
                    Text(
                        text = color.displayName,
                        style = MaterialTheme.typography.labelSmall,
                        color = if (isSelectedBrush) cs.primary else cs.onSurfaceVariant,
                        maxLines = 1
                    )
                }
            }
        }

        Spacer(Modifier.height(12.dp))

        // Bottom Controls: Rescan Face + Continue CTA (Strictly disabled unless valid)
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            OutlinedButton(
                onClick = { onRescanFace(selectedFace) },
                shape = MaterialTheme.shapes.small,
                border = BorderStroke(1.dp, cs.outlineVariant),
                modifier = Modifier.height(52.dp)
            ) {
                Icon(
                    imageVector = Icons.Outlined.CameraAlt,
                    contentDescription = null,
                    tint = cs.onSurface,
                    modifier = Modifier.size(18.dp)
                )
                Spacer(Modifier.width(6.dp))
                Text(
                    text = "Rescan ${selectedFace.code}",
                    color = cs.onSurface
                )
            }

            Button(
                onClick = onContinue,
                enabled = isValid,
                shape = MaterialTheme.shapes.medium,
                colors = ButtonDefaults.buttonColors(
                    containerColor = cs.primary,
                    contentColor = cs.onPrimary,
                    disabledContainerColor = cs.surfaceContainerHighest,
                    disabledContentColor = cs.onSurfaceVariant
                ),
                modifier = Modifier
                    .weight(1f)
                    .height(54.dp)
            ) {
                Text(
                    text = if (isValid) "Continue" else "Fix Cube to Continue",
                    style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
                )
            }
        }
    }
}

@Composable
private fun SmallViewportChip(
    icon: androidx.compose.ui.graphics.vector.ImageVector,
    label: String,
    onClick: () -> Unit
) {
    Surface(
        shape = RoundedCornerShape(14.dp),
        color = CubeGuideColors.HudScrim,
        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
        modifier = Modifier.clickable(onClick = onClick)
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 10.dp, vertical = 6.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp)
        ) {
            Icon(icon, contentDescription = null, tint = CubeGuideColors.TextSecondary, modifier = Modifier.size(15.dp))
            Text(label, style = MaterialTheme.typography.labelMedium, color = CubeGuideColors.TextPrimary)
        }
    }
}

@Composable
private fun CubeFlatNet2D(
    state: CubeState,
    selectedIndex: Int?,
    lowConfidence: Set<Int>,
    showGlyphs: Boolean,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier
) {
    // Classic unfolded cross layout:
    //       [U]
    // [L] [F] [R] [B]
    //       [D]
    Column(
        modifier = modifier,
        verticalArrangement = Arrangement.Center,
        horizontalAlignment = Alignment.CenterHorizontally
    ) {
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Spacer(Modifier.weight(1f))
            FaceNetGrid(Face.U, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
            Spacer(Modifier.weight(1f))
            Spacer(Modifier.weight(1f))
        }
        Spacer(Modifier.height(6.dp))
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            FaceNetGrid(Face.L, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
            FaceNetGrid(Face.F, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
            FaceNetGrid(Face.R, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
            FaceNetGrid(Face.B, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
        }
        Spacer(Modifier.height(6.dp))
        Row(modifier = Modifier.fillMaxWidth(), horizontalArrangement = Arrangement.spacedBy(6.dp)) {
            Spacer(Modifier.weight(1f))
            FaceNetGrid(Face.D, state, selectedIndex, lowConfidence, showGlyphs, onSelect, Modifier.weight(1f))
            Spacer(Modifier.weight(1f))
            Spacer(Modifier.weight(1f))
        }
    }
}

@Composable
private fun FaceNetGrid(
    face: Face,
    state: CubeState,
    selectedIndex: Int?,
    lowConfidence: Set<Int>,
    showGlyphs: Boolean,
    onSelect: (Int) -> Unit,
    modifier: Modifier = Modifier
) {
    Column(
        modifier = modifier.aspectRatio(1f),
        verticalArrangement = Arrangement.spacedBy(2.dp)
    ) {
        for (r in 0..2) {
            Row(
                modifier = Modifier.weight(1f).fillMaxWidth(),
                horizontalArrangement = Arrangement.spacedBy(2.dp)
            ) {
                for (c in 0..2) {
                    val idx = face.offset + r * 3 + c
                    val color = state[idx]
                    val isSel = selectedIndex == idx
                    val isLow = idx in lowConfidence
                    val borderCol = when {
                        isSel -> CubeGuideColors.AccentCyan
                        isLow -> CubeGuideColors.WarningAmber
                        else -> CubeGuideColors.BgBase
                    }
                    Box(
                        modifier = Modifier
                            .weight(1f)
                            .fillMaxSize()
                            .clip(RoundedCornerShape(4.dp))
                            .background(Color(color.argbHex))
                            .border(
                                width = when {
                                    isSel -> 2.5.dp
                                    isLow -> 2.5.dp
                                    else -> 0.75.dp
                                },
                                color = borderCol,
                                shape = RoundedCornerShape(4.dp)
                            )
                            .clickable { onSelect(idx) },
                        contentAlignment = Alignment.Center
                    ) {
                        if (isLow && !isSel) {
                            Box(
                                modifier = Modifier
                                    .fillMaxSize()
                                    .padding(2.dp)
                                    .border(1.5.dp, CubeGuideColors.BgBase, RoundedCornerShape(3.dp))
                            )
                        }
                        if (showGlyphs) {
                            Text(
                                text = color.colorblindGlyph,
                                style = MaterialTheme.typography.labelMedium,
                                color = if (color.glyphDarkInk) CubeGuideColors.BgBase else Color.White
                            )
                        }
                    }
                }
            }
        }
    }
}
