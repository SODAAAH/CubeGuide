package com.cubeguide.app.ui.theme

import androidx.compose.material3.MaterialTheme
import androidx.compose.runtime.Composable
import androidx.compose.runtime.CompositionLocalProvider
import androidx.compose.runtime.staticCompositionLocalOf

val LocalCubeGuideExtendedColors = staticCompositionLocalOf { CubeGuideDarkExtendedColors }

object CubeGuideTheme {
    val extendedColors: CubeGuideExtendedColors
        @Composable get() = LocalCubeGuideExtendedColors.current
}

/**
 * CubeGuide's cohesive Material 3 Expressive Dark Theme.
 * Wallpaper dynamic color is intentionally disabled so the brand cyan AR guidance arrow
 * maintains high contrast and consistent identity across every Android device.
 */
@Composable
fun CubeGuideTheme(content: @Composable () -> Unit) {
    CompositionLocalProvider(
        LocalCubeGuideExtendedColors provides CubeGuideDarkExtendedColors
    ) {
        MaterialTheme(
            colorScheme = CubeGuideDarkColorScheme,
            typography = CubeGuideTypography,
            shapes = CubeGuideShapes,
            content = content
        )
    }
}
