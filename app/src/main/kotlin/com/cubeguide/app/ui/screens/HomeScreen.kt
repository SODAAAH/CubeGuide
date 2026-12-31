package com.cubeguide.app.ui.screens

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.clickable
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
import androidx.compose.foundation.lazy.LazyRow
import androidx.compose.foundation.lazy.items
import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.outlined.Close
import androidx.compose.material.icons.outlined.Edit
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.School
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material.icons.rounded.CameraAlt
import androidx.compose.material3.Button
import androidx.compose.material3.ButtonDefaults
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.OutlinedButton
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.material3.TextButton
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.cubeguide.app.data.SolveHistoryRecord
import com.cubeguide.app.data.UserPreferences
import com.cubeguide.app.model.CubeState
import com.cubeguide.app.render.InteractiveCube3D
import com.cubeguide.app.ui.theme.CubeGuideColors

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
    onDismissTip: () -> Unit
) {
    // Attractive deterministic display scramble on the Home centerpiece cube
    val heroCube = remember {
        CubeState.SOLVED.applyMoves("R U2 F' D L2 B R' U' F2 D'")
    }

    Column(
        modifier = Modifier
            .fillMaxSize()
            .background(CubeGuideColors.BgBase)
            .statusBarsPadding()
            .navigationBarsPadding()
            .padding(horizontal = 20.dp, vertical = 12.dp)
    ) {
        // Top Utility Bar
        Row(
            modifier = Modifier.fillMaxWidth(),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.SpaceBetween
        ) {
            Row(verticalAlignment = Alignment.CenterVertically) {
                CubeGuideEmblem(modifier = Modifier.size(28.dp))
                Spacer(Modifier.width(10.dp))
                Text(
                    text = "CUBEGUIDE",
                    style = MaterialTheme.typography.titleMedium.copy(
                        letterSpacing = 2.0.sp,
                        fontWeight = FontWeight.Bold
                    ),
                    color = CubeGuideColors.TextPrimary
                )
            }
            Row(horizontalArrangement = Arrangement.spacedBy(4.dp)) {
                IconButton(
                    onClick = onOpenLearn,
                    modifier = Modifier.size(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.School,
                        contentDescription = "Cube guide & notation",
                        tint = CubeGuideColors.TextSecondary
                    )
                }
                IconButton(
                    onClick = onOpenHistory,
                    modifier = Modifier.size(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.History,
                        contentDescription = "Solve history",
                        tint = CubeGuideColors.TextSecondary
                    )
                }
                IconButton(
                    onClick = onOpenSettings,
                    modifier = Modifier.size(48.dp)
                ) {
                    Icon(
                        imageVector = Icons.Outlined.Settings,
                        contentDescription = "Settings",
                        tint = CubeGuideColors.TextSecondary
                    )
                }
            }
        }

        // Dismissible first-time lighting guidance card
        if (!preferences.lightingTipDismissed) {
            Spacer(Modifier.height(10.dp))
            Surface(
                shape = RoundedCornerShape(14.dp),
                color = CubeGuideColors.Surface1,
                border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                modifier = Modifier.fillMaxWidth()
            ) {
                Row(
                    modifier = Modifier.padding(start = 14.dp, top = 10.dp, bottom = 10.dp, end = 6.dp),
                    verticalAlignment = Alignment.CenterVertically
                ) {
                    Text(
                        text = "Scan all 6 faces under bright, even lighting — zero notation knowledge required.",
                        style = MaterialTheme.typography.bodyMedium,
                        color = CubeGuideColors.TextSecondary,
                        modifier = Modifier.weight(1f)
                    )
                    IconButton(onClick = onDismissTip, modifier = Modifier.size(36.dp)) {
                        Icon(
                            imageVector = Icons.Outlined.Close,
                            contentDescription = "Dismiss tip",
                            tint = CubeGuideColors.TextMuted,
                            modifier = Modifier.size(18.dp)
                        )
                    }
                }
            }
        }

        // Centerpiece Interactive 3D Cube Stage (~56-60% height)
        Box(
            modifier = Modifier
                .weight(1f)
                .fillMaxWidth(),
            contentAlignment = Alignment.Center
        ) {
            InteractiveCube3D(
                cubeState = heroCube,
                modifier = Modifier.fillMaxSize(),
                showColorblindGlyphs = preferences.colorblindSymbols,
                ambientAutoSpin = true,
                interactive = true
            )
            Text(
                text = "Drag to inspect",
                style = MaterialTheme.typography.labelMedium,
                color = CubeGuideColors.TextMuted,
                modifier = Modifier
                    .align(Alignment.BottomCenter)
                    .padding(bottom = 8.dp)
            )
        }

        // Recent Solves Compact Strip (Thumb-Zone Above CTA)
        if (recentSolves.isNotEmpty()) {
            LazyRow(
                horizontalArrangement = Arrangement.spacedBy(10.dp),
                contentPadding = PaddingValues(vertical = 8.dp),
                modifier = Modifier.fillMaxWidth()
            ) {
                items(recentSolves.take(4), key = { it.id }) { rec ->
                    Surface(
                        shape = RoundedCornerShape(12.dp),
                        color = CubeGuideColors.Surface1,
                        border = BorderStroke(1.dp, CubeGuideColors.BorderSubtle),
                        modifier = Modifier.clickable(onClick = onOpenHistory)
                    ) {
                        Row(
                            modifier = Modifier.padding(horizontal = 12.dp, vertical = 9.dp),
                            verticalAlignment = Alignment.CenterVertically,
                            horizontalArrangement = Arrangement.spacedBy(8.dp)
                        ) {
                            Text(
                                text = "${rec.moveCount} moves",
                                style = MaterialTheme.typography.labelLarge,
                                color = CubeGuideColors.TextPrimary
                            )
                            Text(
                                text = formatDurationCompact(rec.userElapsedMs),
                                style = MaterialTheme.typography.labelMedium,
                                color = CubeGuideColors.AccentCyan
                            )
                        }
                    }
                }
            }
            Spacer(Modifier.height(6.dp))
        }

        // Primary Thumb-Zone CTA Pill (56dp height, #38BDF8 fill, #06131D ink)
        Button(
            onClick = onStartScanning,
            shape = RoundedCornerShape(28.dp),
            colors = ButtonDefaults.buttonColors(
                containerColor = CubeGuideColors.AccentCyan,
                contentColor = CubeGuideColors.AccentCyanInk
            ),
            modifier = Modifier
                .fillMaxWidth()
                .height(56.dp)
                .semantics { contentDescription = "Start Scanning Rubik's Cube" }
        ) {
            Icon(
                imageVector = Icons.Rounded.CameraAlt,
                contentDescription = null,
                modifier = Modifier.size(20.dp)
            )
            Spacer(Modifier.width(10.dp))
            Text(
                text = "Start Scanning",
                style = MaterialTheme.typography.titleMedium.copy(fontWeight = FontWeight.SemiBold)
            )
        }

        Spacer(Modifier.height(8.dp))

        // Interactive 3D Rubik's Cube Simulator button
        OutlinedButton(
            onClick = onOpenSimulator,
            shape = RoundedCornerShape(24.dp),
            border = BorderStroke(1.dp, CubeGuideColors.AccentCyan.copy(alpha = 0.45f)),
            modifier = Modifier
                .fillMaxWidth()
                .height(48.dp)
                .semantics { contentDescription = "Open 3D Cube Simulator" }
        ) {
            Icon(
                imageVector = Icons.Outlined.ViewInAr,
                contentDescription = null,
                tint = CubeGuideColors.AccentCyan,
                modifier = Modifier.size(18.dp)
            )
            Spacer(Modifier.width(8.dp))
            Text(
                text = "3D Cube Simulator",
                style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                color = CubeGuideColors.TextPrimary
            )
        }

        Spacer(Modifier.height(4.dp))

        // Secondary quiet action for manual cube entry (dark rooms / no physical cube)
        TextButton(
            onClick = onManualInput,
            modifier = Modifier
                .fillMaxWidth()
                .height(44.dp)
        ) {
            Icon(
                imageVector = Icons.Outlined.Edit,
                contentDescription = null,
                tint = CubeGuideColors.TextSecondary,
                modifier = Modifier.size(16.dp)
            )
            Spacer(Modifier.width(6.dp))
            Text(
                text = "Enter cube manually",
                style = MaterialTheme.typography.bodyMedium,
                color = CubeGuideColors.TextSecondary
            )
        }
    }
}

@Composable
private fun CubeGuideEmblem(modifier: Modifier = Modifier) {
    Canvas(modifier = modifier) {
        val cx = size.width * 0.5f
        val cy = size.height * 0.5f
        val s = minOf(size.width, size.height) * 0.44f
        // True 30-degree isometric basis vectors
        val ux = s * 0.8660254f
        val uy = -s * 0.5f
        val vx = -ux
        val vy = uy
        val wx = 0f
        val wy = s

        fun iso(a: Float, b: Float, c: Float): Offset =
            Offset(cx + a * ux + b * vx + c * wx, cy + a * uy + b * vy + c * wy)

        fun drawTile(p0: Offset, p1: Offset, p2: Offset, p3: Offset, color: androidx.compose.ui.graphics.Color) {
            val tile = Path().apply {
                moveTo(p0.x, p0.y)
                lineTo(p1.x, p1.y)
                lineTo(p2.x, p2.y)
                lineTo(p3.x, p3.y)
                close()
            }
            drawPath(tile, color = color)
        }

        // Dark outer body hexagon
        val body = Path().apply {
            val verts = listOf(iso(1f, 1f, 0f), iso(1f, 0f, 0f), iso(1f, 0f, 1f), iso(0f, 0f, 1f), iso(0f, 1f, 1f), iso(0f, 1f, 0f))
            verts.forEachIndexed { idx, p ->
                val ex = cx + (p.x - cx) * 1.07f
                val ey = cy + (p.y - cy) * 1.07f
                if (idx == 0) moveTo(ex, ey) else lineTo(ex, ey)
            }
            close()
        }
        drawPath(body, color = CubeGuideColors.Surface1)
        drawPath(body, color = CubeGuideColors.BorderSubtle, style = Stroke(width = 1.dp.toPx()))

        val step = 1f / 3f
        val gap = 0.055f

        // 3x3 Top face (9 tiles)
        for (i in 0..2) {
            for (j in 0..2) {
                val a0 = i * step + gap; val a1 = (i + 1) * step - gap
                val b0 = j * step + gap; val b1 = (j + 1) * step - gap
                val col = when {
                    i == 1 && j == 0 -> CubeGuideColors.AccentCyan
                    i == 2 && j == 1 -> CubeGuideColors.SuccessGreen
                    else -> CubeGuideColors.TextPrimary
                }
                drawTile(iso(a0, b0, 0f), iso(a1, b0, 0f), iso(a1, b1, 0f), iso(a0, b1, 0f), col)
            }
        }
        // 3x3 Left face (9 tiles)
        for (i in 0..2) {
            for (j in 0..2) {
                val b0 = i * step + gap; val b1 = (i + 1) * step - gap
                val c0 = j * step + gap; val c1 = (j + 1) * step - gap
                val col = if (i == 0 && j == 0) CubeGuideColors.SuccessGreen else CubeGuideColors.AccentCyan
                drawTile(iso(0f, b0, c0), iso(0f, b1, c0), iso(0f, b1, c1), iso(0f, b0, c1), col)
            }
        }
        // 3x3 Right face (9 tiles)
        for (i in 0..2) {
            for (j in 0..2) {
                val a0 = i * step + gap; val a1 = (i + 1) * step - gap
                val c0 = j * step + gap; val c1 = (j + 1) * step - gap
                val col = if (i == 0 && j == 1) CubeGuideColors.WarningAmber else CubeGuideColors.ErrorRed
                drawTile(iso(a0, 0f, c0), iso(a1, 0f, c0), iso(a1, 0f, c1), iso(a0, 0f, c1), col)
            }
        }
    }
}

fun formatDurationCompact(ms: Long): String {
    val totalSec = (ms / 1000L).coerceAtLeast(0L)
    val min = totalSec / 60L
    val sec = totalSec % 60L
    return if (min > 0) "${min}m ${sec}s" else "${sec}s"
}
