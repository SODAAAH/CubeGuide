package com.cubeguide.app.ui.components

import androidx.compose.foundation.BorderStroke
import androidx.compose.foundation.Canvas
import androidx.compose.foundation.background
import androidx.compose.foundation.border
import androidx.compose.foundation.layout.Arrangement
import androidx.compose.foundation.layout.Box
import androidx.compose.foundation.layout.Column
import androidx.compose.foundation.layout.ColumnScope
import androidx.compose.foundation.layout.Row
import androidx.compose.foundation.layout.RowScope
import androidx.compose.foundation.layout.Spacer
import androidx.compose.foundation.layout.fillMaxHeight
import androidx.compose.foundation.layout.fillMaxSize
import androidx.compose.foundation.layout.fillMaxWidth
import androidx.compose.foundation.layout.height
import androidx.compose.foundation.layout.navigationBarsPadding
import androidx.compose.foundation.layout.padding
import androidx.compose.foundation.layout.size
import androidx.compose.foundation.layout.statusBarsPadding
import androidx.compose.foundation.layout.width
import androidx.compose.foundation.layout.widthIn
import androidx.compose.foundation.shape.CircleShape
import androidx.compose.material.icons.Icons
import androidx.compose.material.icons.automirrored.outlined.ArrowBack
import androidx.compose.material.icons.filled.History
import androidx.compose.material.icons.filled.Home
import androidx.compose.material.icons.filled.Settings
import androidx.compose.material.icons.filled.ViewInAr
import androidx.compose.material.icons.outlined.History
import androidx.compose.material.icons.outlined.Home
import androidx.compose.material.icons.outlined.Settings
import androidx.compose.material.icons.outlined.ViewInAr
import androidx.compose.material3.Icon
import androidx.compose.material3.IconButton
import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.NavigationBar
import androidx.compose.material3.NavigationBarItem
import androidx.compose.material3.NavigationBarItemDefaults
import androidx.compose.material3.NavigationRail
import androidx.compose.material3.NavigationRailItem
import androidx.compose.material3.NavigationRailItemDefaults
import androidx.compose.material3.Surface
import androidx.compose.material3.Text
import androidx.compose.runtime.Composable
import androidx.compose.ui.Alignment
import androidx.compose.ui.Modifier
import androidx.compose.ui.draw.clip
import androidx.compose.ui.geometry.Offset
import androidx.compose.ui.graphics.Color
import androidx.compose.ui.graphics.Path
import androidx.compose.ui.graphics.drawscope.Stroke
import androidx.compose.ui.graphics.vector.ImageVector
import androidx.compose.ui.platform.LocalConfiguration
import androidx.compose.ui.semantics.LiveRegionMode
import androidx.compose.ui.semantics.contentDescription
import androidx.compose.ui.semantics.liveRegion
import androidx.compose.ui.semantics.semantics
import androidx.compose.ui.text.font.FontWeight
import androidx.compose.ui.text.style.TextOverflow
import androidx.compose.ui.unit.Dp
import androidx.compose.ui.unit.dp
import androidx.compose.ui.unit.sp
import com.cubeguide.app.model.CubeColor
import com.cubeguide.app.ui.AppScreen
import com.cubeguide.app.ui.theme.CubeGuideCustomShapes
import com.cubeguide.app.ui.theme.CubeGuideTextStyles
import com.cubeguide.app.ui.theme.CubeGuideTheme

/**
 * The four primary destinations in CubeGuide's persistent adaptive navigation.
 * Scanning, Verification, Solve Config, Live AR, Solved, and Learn remain full-screen.
 */
enum class PrimaryDestination(
    val screen: AppScreen,
    val label: String,
    val icon: ImageVector,
    val selectedIcon: ImageVector
) {
    HOME(AppScreen.HOME, "Home", Icons.Outlined.Home, Icons.Filled.Home),
    PRACTICE(AppScreen.SIMULATOR, "Practice", Icons.Outlined.ViewInAr, Icons.Filled.ViewInAr),
    HISTORY(AppScreen.HISTORY, "History", Icons.Outlined.History, Icons.Filled.History),
    SETTINGS(AppScreen.SETTINGS, "Settings", Icons.Outlined.Settings, Icons.Filled.Settings);

    companion object {
        fun fromScreen(screen: AppScreen): PrimaryDestination? =
            entries.firstOrNull { it.screen == screen }
    }
}

/**
 * Adaptive Material 3 navigation container:
 *  - Compact width (<600dp): bottom NavigationBar
 *  - Medium/Expanded width (>=600dp): side NavigationRail
 */
@Composable
fun CubeGuideAdaptiveNavScaffold(
    currentDestination: PrimaryDestination,
    onSelectDestination: (PrimaryDestination) -> Unit,
    modifier: Modifier = Modifier,
    content: @Composable () -> Unit
) {
    val screenWidthDp = LocalConfiguration.current.screenWidthDp
    val useRail = screenWidthDp >= 600
    val colorScheme = MaterialTheme.colorScheme

    if (useRail) {
        Row(
            modifier = modifier
                .fillMaxSize()
                .background(colorScheme.background)
        ) {
            NavigationRail(
                containerColor = colorScheme.surfaceContainerLow,
                contentColor = colorScheme.onSurface,
                modifier = Modifier
                    .fillMaxHeight()
                    .statusBarsPadding()
                    .navigationBarsPadding()
            ) {
                Spacer(Modifier.height(12.dp))
                CubeGuideCubeEmblem(modifier = Modifier.size(28.dp))
                Spacer(Modifier.height(20.dp))
                PrimaryDestination.entries.forEach { dest ->
                    val selected = dest == currentDestination
                    NavigationRailItem(
                        selected = selected,
                        onClick = { onSelectDestination(dest) },
                        icon = {
                            Icon(
                                imageVector = if (selected) dest.selectedIcon else dest.icon,
                                contentDescription = dest.label
                            )
                        },
                        label = {
                            Text(
                                text = dest.label,
                                style = MaterialTheme.typography.labelSmall,
                                maxLines = 1
                            )
                        },
                        colors = NavigationRailItemDefaults.colors(
                            selectedIconColor = colorScheme.onPrimaryContainer,
                            selectedTextColor = colorScheme.primary,
                            indicatorColor = colorScheme.primaryContainer,
                            unselectedIconColor = colorScheme.onSurfaceVariant,
                            unselectedTextColor = colorScheme.onSurfaceVariant
                        )
                    )
                }
            }
            Box(modifier = Modifier.weight(1f).fillMaxHeight()) {
                content()
            }
        }
    } else {
        Column(
            modifier = modifier
                .fillMaxSize()
                .background(colorScheme.background)
        ) {
            Box(modifier = Modifier.weight(1f).fillMaxWidth()) {
                content()
            }
            NavigationBar(
                containerColor = colorScheme.surfaceContainerLow,
                contentColor = colorScheme.onSurface,
                tonalElevation = 0.dp
            ) {
                PrimaryDestination.entries.forEach { dest ->
                    val selected = dest == currentDestination
                    NavigationBarItem(
                        selected = selected,
                        onClick = { onSelectDestination(dest) },
                        icon = {
                            Icon(
                                imageVector = if (selected) dest.selectedIcon else dest.icon,
                                contentDescription = null
                            )
                        },
                        label = {
                            Text(
                                text = dest.label,
                                style = MaterialTheme.typography.labelSmall,
                                maxLines = 1,
                                softWrap = false
                            )
                        },
                        colors = NavigationBarItemDefaults.colors(
                            selectedIconColor = colorScheme.onPrimaryContainer,
                            selectedTextColor = colorScheme.primary,
                            indicatorColor = colorScheme.primaryContainer,
                            unselectedIconColor = colorScheme.onSurfaceVariant,
                            unselectedTextColor = colorScheme.onSurfaceVariant
                        )
                    )
                }
            }
        }
    }
}

/**
 * Crisp isometric 3×3×3 Rubik's Cube emblem matching CubeGuide's physical identity.
 */
@Composable
fun CubeGuideCubeEmblem(modifier: Modifier = Modifier) {
    val bg = MaterialTheme.colorScheme.surfaceContainer
    val strokeColor = MaterialTheme.colorScheme.outlineVariant
    val primary = MaterialTheme.colorScheme.primary
    val white = Color(0xFFEFF3F6)
    val green = Color(0xFF4FD18B)
    val amber = Color(0xFFFFB74D)
    val red = Color(0xFFF06060)

    Canvas(modifier = modifier) {
        val cx = size.width * 0.5f
        val cy = size.height * 0.5f
        val s = minOf(size.width, size.height) * 0.44f
        val ux = s * 0.8660254f
        val uy = -s * 0.5f
        val vx = -ux
        val vy = uy
        val wy = s

        fun iso(a: Float, b: Float, c: Float): Offset =
            Offset(cx + a * ux + b * vx, cy + a * uy + b * vy + c * wy)

        fun drawTile(p0: Offset, p1: Offset, p2: Offset, p3: Offset, color: Color) {
            val tile = Path().apply {
                moveTo(p0.x, p0.y)
                lineTo(p1.x, p1.y)
                lineTo(p2.x, p2.y)
                lineTo(p3.x, p3.y)
                close()
            }
            drawPath(tile, color = color)
        }

        val body = Path().apply {
            val verts = listOf(
                iso(1f, 1f, 0f),
                iso(1f, 0f, 0f),
                iso(1f, 0f, 1f),
                iso(0f, 0f, 1f),
                iso(0f, 1f, 1f),
                iso(0f, 1f, 0f)
            )
            verts.forEachIndexed { idx, p ->
                val ex = cx + (p.x - cx) * 1.07f
                val ey = cy + (p.y - cy) * 1.07f
                if (idx == 0) moveTo(ex, ey) else lineTo(ex, ey)
            }
            close()
        }
        drawPath(body, color = bg)
        drawPath(body, color = strokeColor, style = Stroke(width = 1.dp.toPx()))

        val step = 1f / 3f
        val gap = 0.055f

        for (i in 0..2) {
            for (j in 0..2) {
                val a0 = i * step + gap; val a1 = (i + 1) * step - gap
                val b0 = j * step + gap; val b1 = (j + 1) * step - gap
                val col = when {
                    i == 1 && j == 0 -> primary
                    i == 2 && j == 1 -> green
                    else -> white
                }
                drawTile(iso(a0, b0, 0f), iso(a1, b0, 0f), iso(a1, b1, 0f), iso(a0, b1, 0f), col)
            }
        }
        for (i in 0..2) {
            for (j in 0..2) {
                val b0 = i * step + gap; val b1 = (i + 1) * step - gap
                val c0 = j * step + gap; val c1 = (j + 1) * step - gap
                val col = if (i == 0 && j == 0) green else primary
                drawTile(iso(0f, b0, c0), iso(0f, b1, c0), iso(0f, b1, c1), iso(0f, b0, c1), col)
            }
        }
        for (i in 0..2) {
            for (j in 0..2) {
                val a0 = i * step + gap; val a1 = (i + 1) * step - gap
                val c0 = j * step + gap; val c1 = (j + 1) * step - gap
                val col = if (i == 0 && j == 1) amber else red
                drawTile(iso(a0, 0f, c0), iso(a1, 0f, c0), iso(a1, 0f, c1), iso(a0, 0f, c1), col)
            }
        }
    }
}

@Composable
fun CubeGuideBrandMark(
    compact: Boolean = false,
    modifier: Modifier = Modifier
) {
    Row(
        modifier = modifier.semantics(mergeDescendants = true) {
            contentDescription = "CubeGuide"
        },
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.spacedBy(if (compact) 7.dp else 10.dp)
    ) {
        CubeGuideCubeEmblem(modifier = Modifier.size(if (compact) 22.dp else 28.dp))
        Text(
            text = "CubeGuide",
            style = if (compact) {
                MaterialTheme.typography.titleSmall.copy(
                    fontWeight = FontWeight.Bold,
                    letterSpacing = 0.2.sp
                )
            } else {
                MaterialTheme.typography.titleLarge.copy(
                    fontWeight = FontWeight.Bold,
                    letterSpacing = (-0.2).sp
                )
            },
            color = MaterialTheme.colorScheme.onSurface,
            maxLines = 1,
            softWrap = false
        )
    }
}

@Composable
fun CubeGuideTopBar(
    title: String,
    subtitle: String? = null,
    onBack: (() -> Unit)? = null,
    backContentDescription: String = "Back",
    trailingContent: @Composable RowScope.() -> Unit = {}
) {
    Row(
        modifier = Modifier
            .fillMaxWidth()
            .statusBarsPadding()
            .padding(horizontal = 12.dp, vertical = 8.dp),
        verticalAlignment = Alignment.CenterVertically,
        horizontalArrangement = Arrangement.SpaceBetween
    ) {
        Row(
            verticalAlignment = Alignment.CenterVertically,
            modifier = Modifier.weight(1f)
        ) {
            if (onBack != null) {
                IconButton(onClick = onBack, modifier = Modifier.size(48.dp)) {
                    Icon(
                        imageVector = Icons.AutoMirrored.Outlined.ArrowBack,
                        contentDescription = backContentDescription,
                        tint = MaterialTheme.colorScheme.onSurface
                    )
                }
            } else {
                Spacer(Modifier.width(8.dp))
            }
            Column(modifier = Modifier.weight(1f)) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.headlineSmall,
                    color = MaterialTheme.colorScheme.onSurface,
                    maxLines = 1,
                    overflow = TextOverflow.Ellipsis
                )
                if (!subtitle.isNullOrBlank()) {
                    Text(
                        text = subtitle,
                        style = MaterialTheme.typography.labelSmall,
                        color = MaterialTheme.colorScheme.onSurfaceVariant,
                        maxLines = 1,
                        overflow = TextOverflow.Ellipsis
                    )
                }
            }
        }
        Row(
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(4.dp),
            content = trailingContent
        )
    }
}

@Composable
fun TonalSectionCard(
    title: String? = null,
    modifier: Modifier = Modifier,
    containerColor: Color = MaterialTheme.colorScheme.surfaceContainerLow,
    content: @Composable ColumnScope.() -> Unit
) {
    Surface(
        shape = MaterialTheme.shapes.medium,
        color = containerColor,
        modifier = modifier.fillMaxWidth()
    ) {
        Column(
            modifier = Modifier.padding(16.dp),
            verticalArrangement = Arrangement.spacedBy(12.dp)
        ) {
            if (!title.isNullOrBlank()) {
                Text(
                    text = title,
                    style = MaterialTheme.typography.titleSmall.copy(fontWeight = FontWeight.SemiBold),
                    color = MaterialTheme.colorScheme.primary
                )
            }
            content()
        }
    }
}

enum class BannerTone { INFO, SUCCESS, WARNING, ERROR }

@Composable
fun StatusBanner(
    text: String,
    tone: BannerTone = BannerTone.INFO,
    icon: ImageVector? = null,
    modifier: Modifier = Modifier,
    trailing: (@Composable () -> Unit)? = null
) {
    val ext = CubeGuideTheme.extendedColors
    val cs = MaterialTheme.colorScheme
    val (bg, fg) = when (tone) {
        BannerTone.INFO -> cs.primaryContainer to cs.onPrimaryContainer
        BannerTone.SUCCESS -> ext.successContainer to ext.onSuccessContainer
        BannerTone.WARNING -> ext.warningContainer to ext.onWarningContainer
        BannerTone.ERROR -> cs.errorContainer to cs.onErrorContainer
    }
    Surface(
        shape = MaterialTheme.shapes.small,
        color = bg,
        modifier = modifier
            .fillMaxWidth()
            .semantics { liveRegion = LiveRegionMode.Polite }
    ) {
        Row(
            modifier = Modifier.padding(horizontal = 12.dp, vertical = 10.dp),
            verticalAlignment = Alignment.CenterVertically,
            horizontalArrangement = Arrangement.spacedBy(10.dp)
        ) {
            if (icon != null) {
                Icon(
                    imageVector = icon,
                    contentDescription = null,
                    tint = fg,
                    modifier = Modifier.size(18.dp)
                )
            }
            Text(
                text = text,
                style = MaterialTheme.typography.bodySmall,
                color = fg,
                modifier = Modifier.weight(1f)
            )
            trailing?.invoke()
        }
    }
}

@Composable
fun CubeColorDot(
    color: CubeColor,
    size: Dp = 10.dp,
    modifier: Modifier = Modifier
) {
    Box(
        modifier = modifier
            .size(size)
            .clip(CircleShape)
            .background(Color(color.argbHex))
            .border(0.75.dp, MaterialTheme.colorScheme.outlineVariant, CircleShape)
    )
}

@Composable
fun MoveNotationBadge(
    notation: String,
    directionGlyph: String? = null,
    isWarning: Boolean = false,
    isCompact: Boolean = false,
    modifier: Modifier = Modifier
) {
    val cs = MaterialTheme.colorScheme
    val ext = CubeGuideTheme.extendedColors
    val bg = if (isWarning) ext.warningContainer else cs.surfaceContainerHighest
    val fg = if (isWarning) ext.warning else cs.primary
    val borderColor = if (isWarning) ext.warning.copy(alpha = 0.55f) else cs.outlineVariant.copy(alpha = 0.7f)

    Surface(
        shape = CubeGuideCustomShapes.MoveNotationBadge,
        color = bg,
        border = BorderStroke(1.dp, borderColor),
        modifier = modifier.widthIn(min = if (isCompact) 48.dp else 64.dp)
    ) {
        Column(
            modifier = Modifier.padding(horizontal = if (isCompact) 8.dp else 12.dp, vertical = if (isCompact) 6.dp else 8.dp),
            horizontalAlignment = Alignment.CenterHorizontally,
            verticalArrangement = Arrangement.Center
        ) {
            Text(
                text = notation,
                style = if (isCompact) CubeGuideTextStyles.moveNotationMedium else CubeGuideTextStyles.moveNotationLarge,
                color = fg,
                maxLines = 1,
                softWrap = false
            )
            if (!directionGlyph.isNullOrBlank()) {
                Text(
                    text = directionGlyph,
                    style = MaterialTheme.typography.labelSmall.copy(fontWeight = FontWeight.Bold),
                    color = if (isWarning) ext.onWarningContainer else cs.onSurfaceVariant,
                    maxLines = 1,
                    softWrap = false
                )
            }
        }
    }
}
