package com.cubeguide.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Composable

private val CubeGuideDarkScheme = darkColorScheme(
    primary = CubeGuideColors.AccentCyan,
    onPrimary = CubeGuideColors.AccentCyanInk,
    secondary = CubeGuideColors.Surface2,
    onSecondary = CubeGuideColors.TextPrimary,
    tertiary = CubeGuideColors.SuccessGreen,
    onTertiary = CubeGuideColors.AccentCyanInk,
    background = CubeGuideColors.BgBase,
    onBackground = CubeGuideColors.TextPrimary,
    surface = CubeGuideColors.Surface1,
    onSurface = CubeGuideColors.TextPrimary,
    surfaceVariant = CubeGuideColors.Surface2,
    onSurfaceVariant = CubeGuideColors.TextSecondary,
    outline = CubeGuideColors.BorderInteractive,
    outlineVariant = CubeGuideColors.BorderSubtle,
    error = CubeGuideColors.ErrorRed,
    onError = CubeGuideColors.TextPrimary
)

@Composable
fun CubeGuideTheme(content: @Composable () -> Unit) {
    MaterialTheme(
        colorScheme = CubeGuideDarkScheme,
        typography = CubeGuideTypography,
        content = content
    )
}
