package com.cubeguide.app.ui.theme

import android.provider.Settings
import androidx.compose.animation.core.AnimationSpec
import androidx.compose.animation.core.Spring
import androidx.compose.animation.core.snap
import androidx.compose.animation.core.spring
import androidx.compose.runtime.Composable
import androidx.compose.runtime.remember
import androidx.compose.ui.platform.LocalContext

/**
 * Material 3 Expressive spring motion specs with automatic reduced-motion fallback.
 *
 * Spatial springs handle movement, layout, and scale (slight natural bounce).
 * Effects springs handle color and opacity (critically damped, never overshoots alpha > 1).
 */
object CubeGuideMotion {
    fun <T> spatialSpring(reducedMotion: Boolean): AnimationSpec<T> =
        if (reducedMotion) snap()
        else spring(dampingRatio = 0.82f, stiffness = 480f)

    fun <T> fastSpatialSpring(reducedMotion: Boolean): AnimationSpec<T> =
        if (reducedMotion) snap()
        else spring(dampingRatio = 0.85f, stiffness = 700f)

    fun <T> effectsSpring(reducedMotion: Boolean): AnimationSpec<T> =
        if (reducedMotion) snap()
        else spring(dampingRatio = Spring.DampingRatioNoBouncy, stiffness = 650f)
}

@Composable
fun rememberReducedMotionEnabled(): Boolean {
    val context = LocalContext.current
    return remember(context) {
        try {
            val scale = Settings.Global.getFloat(
                context.contentResolver,
                Settings.Global.ANIMATOR_DURATION_SCALE,
                1.0f
            )
            scale == 0f
        } catch (_: Throwable) {
            false
        }
    }
}
