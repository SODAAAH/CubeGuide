package com.cubeguide.app.ui.theme

import androidx.compose.foundation.shape.RoundedCornerShape
import androidx.compose.material3.Shapes
import androidx.compose.ui.unit.dp

/**
 * Deliberate Material 3 shape hierarchy for CubeGuide.
 * Distinct radii express hierarchy instead of applying uniform pills everywhere:
 *  - extraSmall (8.dp): compact status badges, 2D net tiles, move chips
 *  - small (12.dp): secondary actions, thumbnails, filter chips
 *  - medium (16.dp): primary actions, tonal list items, dialogs
 *  - large (20.dp): AR instruction surface, 3D cube viewport stages
 *  - extraLarge (28.dp): modal bottom sheets
 */
val CubeGuideShapes = Shapes(
    extraSmall = RoundedCornerShape(8.dp),
    small = RoundedCornerShape(12.dp),
    medium = RoundedCornerShape(16.dp),
    large = RoundedCornerShape(20.dp),
    extraLarge = RoundedCornerShape(28.dp)
)

object CubeGuideCustomShapes {
    val MoveNotationBadge = RoundedCornerShape(14.dp)
    val BottomDock = RoundedCornerShape(topStart = 24.dp, topEnd = 24.dp)
    val TopBarDock = RoundedCornerShape(bottomStart = 18.dp, bottomEnd = 18.dp)
    val StickerTile = RoundedCornerShape(6.dp)
}
