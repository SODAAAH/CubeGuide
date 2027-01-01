package com.cubeguide.app.ui.theme

import androidx.compose.material3.ColorScheme
import androidx.compose.material3.darkColorScheme
import androidx.compose.runtime.Immutable
import androidx.compose.ui.graphics.Color

/**
 * CubeGuide Material 3 Expressive Dark Color System (WCAG 2.2 AA/AAA audited).
 *
 * Brand identity reserves primary cyan strictly for active guidance, progress,
 * and AR direction cues while charcoal tonal surface containers establish hierarchy
 * without heavy borders or glassmorphic blur.
 */
val CubeGuideDarkColorScheme: ColorScheme = darkColorScheme(
    primary = Color(0xFF82D7F4),
    onPrimary = Color(0xFF003544),
    primaryContainer = Color(0xFF004D61),
    onPrimaryContainer = Color(0xFFBCEBFC),
    inversePrimary = Color(0xFF006780),

    secondary = Color(0xFFB9C9D2),
    onSecondary = Color(0xFF23323A),
    secondaryContainer = Color(0xFF3A4952),
    onSecondaryContainer = Color(0xFFD5E5EE),

    tertiary = Color(0xFFFFC477),
    onTertiary = Color(0xFF462A00),
    tertiaryContainer = Color(0xFF633F00),
    onTertiaryContainer = Color(0xFFFFDDAA),

    background = Color(0xFF101318),
    onBackground = Color(0xFFE2E6EB),

    surface = Color(0xFF141A20),
    onSurface = Color(0xFFE2E6EB),
    surfaceVariant = Color(0xFF272F38),
    onSurfaceVariant = Color(0xFFBFC7D0),

    surfaceDim = Color(0xFF101318),
    surfaceBright = Color(0xFF37414C),
    surfaceContainerLowest = Color(0xFF0B1015),
    surfaceContainerLow = Color(0xFF191F26),
    surfaceContainer = Color(0xFF1E252D),
    surfaceContainerHigh = Color(0xFF272F38),
    surfaceContainerHighest = Color(0xFF323B45),

    inverseSurface = Color(0xFFE2E6EB),
    inverseOnSurface = Color(0xFF141A20),

    outline = Color(0xFF89939E),
    outlineVariant = Color(0xFF414A54),

    error = Color(0xFFFFB4AB),
    onError = Color(0xFF690005),
    errorContainer = Color(0xFF93000A),
    onErrorContainer = Color(0xFFFFDAD6)
)

@Immutable
data class CubeGuideExtendedColors(
    val arCyan: Color,
    val wholeCubeTeal: Color,
    val onWholeCubeTeal: Color,
    val wholeCubeTealContainer: Color,
    val onWholeCubeTealContainer: Color,
    val success: Color,
    val onSuccess: Color,
    val successContainer: Color,
    val onSuccessContainer: Color,
    val warning: Color,
    val onWarning: Color,
    val warningContainer: Color,
    val onWarningContainer: Color,
    val mutedText: Color,
    val cameraHudSurface: Color,
    val cameraInstructionSurface: Color,
    val cameraScrimRim: Color,
    val stageBackgroundGl: FloatArray
) {
    override fun equals(other: Any?): Boolean {
        if (this === other) return true
        if (other !is CubeGuideExtendedColors) return false
        return arCyan == other.arCyan &&
            wholeCubeTeal == other.wholeCubeTeal &&
            success == other.success &&
            warning == other.warning &&
            cameraHudSurface == other.cameraHudSurface &&
            cameraInstructionSurface == other.cameraInstructionSurface
    }

    override fun hashCode(): Int {
        var result = arCyan.hashCode()
        result = 31 * result + wholeCubeTeal.hashCode()
        result = 31 * result + success.hashCode()
        result = 31 * result + warning.hashCode()
        return result
    }
}

val CubeGuideDarkExtendedColors = CubeGuideExtendedColors(
    arCyan = Color(0xFF4EE3FF),
    wholeCubeTeal = Color(0xFF2DD4BF),
    onWholeCubeTeal = Color(0xFF003730),
    wholeCubeTealContainer = Color(0xFF0D4A43),
    onWholeCubeTealContainer = Color(0xFFA6F4E7),
    success = Color(0xFF66DF98),
    onSuccess = Color(0xFF00391C),
    successContainer = Color(0xFF0C4E2C),
    onSuccessContainer = Color(0xFFB9F6CE),
    warning = Color(0xFFFFC477),
    onWarning = Color(0xFF462A00),
    warningContainer = Color(0xFF5A3900),
    onWarningContainer = Color(0xFFFFE0B2),
    mutedText = Color(0xFF9AA5B1),
    cameraHudSurface = Color(0xED141A20),          // 93% opaque tonal charcoal
    cameraInstructionSurface = Color(0xF5212932),  // 96% opaque elevated dark surface
    cameraScrimRim = Color(0x28E2E6EB),            // subtle 16% hairline separator
    stageBackgroundGl = floatArrayOf(0.043f, 0.063f, 0.082f, 1.0f) // #0B1015
)

/**
 * Compatibility facade mapped directly onto the Material 3 Dark palette so any existing
 * non-UI code or unmigrated reference stays coherent with the redesigned theme.
 */
object CubeGuideColors {
    val BgBase: Color = CubeGuideDarkColorScheme.background
    val Surface1: Color = CubeGuideDarkColorScheme.surfaceContainerLow
    val Surface2: Color = CubeGuideDarkColorScheme.surfaceContainerHigh
    val BorderSubtle: Color = CubeGuideDarkColorScheme.outlineVariant
    val BorderInteractive: Color = CubeGuideDarkColorScheme.outline

    val TextPrimary: Color = CubeGuideDarkColorScheme.onSurface
    val TextSecondary: Color = CubeGuideDarkColorScheme.onSurfaceVariant
    val TextMuted: Color = CubeGuideDarkExtendedColors.mutedText

    val AccentCyan: Color = CubeGuideDarkColorScheme.primary
    val AccentCyanInk: Color = CubeGuideDarkColorScheme.onPrimary

    val SuccessGreen: Color = CubeGuideDarkExtendedColors.success
    val WarningAmber: Color = CubeGuideDarkExtendedColors.warning
    val ErrorRed: Color = CubeGuideDarkColorScheme.error
    val DestructiveFill: Color = CubeGuideDarkColorScheme.errorContainer

    val HudScrim: Color = CubeGuideDarkExtendedColors.cameraHudSurface
    val HudScrimRim: Color = CubeGuideDarkExtendedColors.cameraScrimRim
}
