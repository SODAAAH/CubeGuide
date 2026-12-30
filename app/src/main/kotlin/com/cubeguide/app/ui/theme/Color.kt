package com.cubeguide.app.ui.theme

import androidx.compose.ui.graphics.Color

/**
 * CubeGuide Obsidian & Electric Cyan design system tokens (WCAG 2.2 AA/AAA audited).
 */
object CubeGuideColors {
    val BgBase = Color(0xFF0A0D12)
    val Surface1 = Color(0xFF131822)
    val Surface2 = Color(0xFF1C2331)
    val BorderSubtle = Color(0xFF2A3446)
    val BorderInteractive = Color(0xFF64748B)

    val TextPrimary = Color(0xFFF5F7FA)
    val TextSecondary = Color(0xFFA7B4C7)
    val TextMuted = Color(0xFF7C8BA1)

    val AccentCyan = Color(0xFF38BDF8)
    val AccentCyanInk = Color(0xFF06131D)

    val SuccessGreen = Color(0xFF22C55E)
    val WarningAmber = Color(0xFFF59E0B)
    val ErrorRed = Color(0xFFF43F5E)
    val DestructiveFill = Color(0xFFC81E3A)

    // High-opacity scrim (>= 91%) prevents bright white walls from bleeding through bottom sheets
    val HudScrim = Color(0xE80A0D12)       // rgba(10, 13, 18, 0.91)
    val HudScrimRim = Color(0x24FFFFFF)    // 14% white hairline rim
}
