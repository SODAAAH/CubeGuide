package com.cubeguide.app.model

/**
 * The six standard faces of a 3x3x3 Rubik's Cube in Kociemba/min2phase facelet order:
 * U (0..8), R (9..17), F (18..26), D (27..35), L (36..44), B (45..53).
 */
enum class Face(
    val index: Int,
    val code: Char,
    val displayName: String,
    val plainName: String,
    val offset: Int,
    val centerIndex: Int
) {
    U(0, 'U', "Up", "top", 0, 4),
    R(1, 'R', "Right", "right", 9, 13),
    F(2, 'F', "Front", "front", 18, 22),
    D(3, 'D', "Down", "bottom", 27, 31),
    L(4, 'L', "Left", "left", 36, 40),
    B(5, 'B', "Back", "back", 45, 49);

    fun opposite(): Face = when (this) {
        U -> D
        D -> U
        R -> L
        L -> R
        F -> B
        B -> F
    }

    companion object {
        val ALL = entries
        val SCAN_ORDER = listOf(F, R, B, L, U, D)

        fun fromCode(ch: Char): Face? = when (ch.uppercaseChar()) {
            'U' -> U
            'R' -> R
            'F' -> F
            'D' -> D
            'L' -> L
            'B' -> B
            else -> null
        }

        fun fromIndex(index: Int): Face = entries[index.coerceIn(0, 5)]
    }
}

/**
 * Standard Western color scheme mapped to canonical face indices, including
 * WCAG 2.2 audited colorblind-accessible geometric glyphs and high-contrast glyph inks.
 */
enum class CubeColor(
    val canonicalFace: Face,
    val displayName: String,
    val argbHex: Long,
    val rgbFloat: FloatArray,
    val colorblindGlyph: String,
    val glyphDarkInk: Boolean
) {
    WHITE(Face.U, "White", 0xFFF8FAFC, floatArrayOf(0.973f, 0.980f, 0.988f), "\u25CF", true),   // ●
    RED(Face.R, "Red", 0xFFDC2626, floatArrayOf(0.863f, 0.149f, 0.149f), "\u25B2", false),       // ▲
    GREEN(Face.F, "Green", 0xFF16A34A, floatArrayOf(0.125f, 0.655f, 0.318f), "\u25A0", false),   // ■
    YELLOW(Face.D, "Yellow", 0xFFFACC15, floatArrayOf(0.980f, 0.800f, 0.082f), "\u25CB", true),  // ○
    ORANGE(Face.L, "Orange", 0xFFF97316, floatArrayOf(0.976f, 0.451f, 0.086f), "\u25C6", true),  // ◆
    BLUE(Face.B, "Blue", 0xFF2563EB, floatArrayOf(0.145f, 0.388f, 0.922f), "\u2715", false);     // ✕

    companion object {
        val ALL = entries

        fun fromFace(face: Face): CubeColor = when (face) {
            Face.U -> WHITE
            Face.R -> RED
            Face.F -> GREEN
            Face.D -> YELLOW
            Face.L -> ORANGE
            Face.B -> BLUE
        }

        fun fromChar(ch: Char): CubeColor? = Face.fromCode(ch)?.let(::fromFace)
    }
}
