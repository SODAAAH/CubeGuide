package com.cubeguide.app.vision.color

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.atan2
import kotlin.math.cbrt
import kotlin.math.cos
import kotlin.math.exp
import kotlin.math.hypot
import kotlin.math.pow
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Perceptual CIELAB color (D65 reference white: Xn=0.95047, Yn=1.0, Zn=1.08883).
 */
data class CieLab(
    val l: Double,
    val a: Double,
    val b: Double
) {
    val chroma: Double get() = hypot(a, b)

    operator fun plus(other: CieLab): CieLab = CieLab(l + other.l, a + other.a, b + other.b)
    operator fun minus(other: CieLab): CieLab = CieLab(l - other.l, a - other.a, b - other.b)
    operator fun times(scale: Double): CieLab = CieLab(l * scale, a * scale, b * scale)

    companion object {
        private const val XN = 0.95047
        private const val YN = 1.00000
        private const val ZN = 1.08883

        private const val EPSILON = 216.0 / 24389.0 // (6/29)^3
        private const val KAPPA = 24389.0 / 27.0

        fun fromRgb(r: Int, g: Int, b: Int): CieLab {
            val rl = srgbToLinear(r.coerceIn(0, 255) / 255.0)
            val gl = srgbToLinear(g.coerceIn(0, 255) / 255.0)
            val bl = srgbToLinear(b.coerceIn(0, 255) / 255.0)

            val x = (rl * 0.4124564 + gl * 0.3575761 + bl * 0.1804375) / XN
            val y = (rl * 0.2126729 + gl * 0.7151522 + bl * 0.0721750) / YN
            val z = (rl * 0.0193339 + gl * 0.1191920 + bl * 0.9503041) / ZN

            val fx = labF(x)
            val fy = labF(y)
            val fz = labF(z)

            return CieLab(
                l = (116.0 * fy - 16.0).coerceIn(0.0, 100.0),
                a = 500.0 * (fx - fy),
                b = 200.0 * (fy - fz)
            )
        }

        private fun srgbToLinear(c: Double): Double =
            if (c <= 0.04045) c / 12.92 else ((c + 0.055) / 1.055).pow(2.4)

        private fun labF(t: Double): Double =
            if (t > EPSILON) cbrt(t) else (KAPPA * t + 16.0) / 116.0

        /**
         * Exact CIEDE2000 (ΔE00) color-difference formula per Sharma, Wu, and Dalal (2005),
         * "The CIEDE2000 Color-Difference Formula: Implementation Notes, Supplementary Test Data,
         * and Mathematical Observations", Color Research & Application 30(1):21-30.
         */
        fun deltaE2000(
            c1: CieLab,
            c2: CieLab,
            kL: Double = 1.0,
            kC: Double = 1.0,
            kH: Double = 1.0
        ): Double {
            val l1 = c1.l; val a1 = c1.a; val b1 = c1.b
            val l2 = c2.l; val a2 = c2.a; val b2 = c2.b

            val c1Star = hypot(a1, b1)
            val c2Star = hypot(a2, b2)
            val cBar = 0.5 * (c1Star + c2Star)
            val cBar7 = cBar.pow(7.0)
            val pow25_7 = 6103515625.0 // 25^7
            val g = 0.5 * (1.0 - sqrt(cBar7 / (cBar7 + pow25_7)))

            val a1Prime = (1.0 + g) * a1
            val a2Prime = (1.0 + g) * a2
            val c1Prime = hypot(a1Prime, b1)
            val c2Prime = hypot(a2Prime, b2)

            val h1Prime = hueAngleDeg(b1, a1Prime)
            val h2Prime = hueAngleDeg(b2, a2Prime)

            val deltaLPrime = l2 - l1
            val deltaCPrime = c2Prime - c1Prime

            val deltaSmallHPrime = when {
                c1Prime * c2Prime == 0.0 -> 0.0
                abs(h2Prime - h1Prime) <= 180.0 -> h2Prime - h1Prime
                h2Prime - h1Prime > 180.0 -> (h2Prime - h1Prime) - 360.0
                else -> (h2Prime - h1Prime) + 360.0
            }

            val deltaBigHPrime = 2.0 * sqrt(c1Prime * c2Prime) * sin(degToRad(deltaSmallHPrime / 2.0))

            val lBarPrime = 0.5 * (l1 + l2)
            val cBarPrime = 0.5 * (c1Prime + c2Prime)

            val hBarPrime = when {
                c1Prime * c2Prime == 0.0 -> h1Prime + h2Prime
                abs(h1Prime - h2Prime) <= 180.0 -> 0.5 * (h1Prime + h2Prime)
                (h1Prime + h2Prime) < 360.0 -> 0.5 * (h1Prime + h2Prime + 360.0)
                else -> 0.5 * (h1Prime + h2Prime - 360.0)
            }

            val t = 1.0 -
                0.17 * cos(degToRad(hBarPrime - 30.0)) +
                0.24 * cos(degToRad(2.0 * hBarPrime)) +
                0.32 * cos(degToRad(3.0 * hBarPrime + 6.0)) -
                0.20 * cos(degToRad(4.0 * hBarPrime - 63.0))

            val deltaTheta = 30.0 * exp(-((hBarPrime - 275.0) / 25.0).pow(2.0))
            val cBarPrime7 = cBarPrime.pow(7.0)
            val rC = 2.0 * sqrt(cBarPrime7 / (cBarPrime7 + pow25_7))

            val lMinus50Sq = (lBarPrime - 50.0).pow(2.0)
            val sL = 1.0 + (0.015 * lMinus50Sq) / sqrt(20.0 + lMinus50Sq)
            val sC = 1.0 + 0.045 * cBarPrime
            val sH = 1.0 + 0.015 * cBarPrime * t
            val rT = -sin(degToRad(2.0 * deltaTheta)) * rC

            val termL = deltaLPrime / (kL * sL)
            val termC = deltaCPrime / (kC * sC)
            val termH = deltaBigHPrime / (kH * sH)

            return sqrt(termL * termL + termC * termC + termH * termH + rT * termC * termH)
        }

        private fun hueAngleDeg(b: Double, aPrime: Double): Double {
            if (b == 0.0 && aPrime == 0.0) return 0.0
            val deg = atan2(b, aPrime) * (180.0 / PI)
            return if (deg >= 0.0) deg else deg + 360.0
        }

        private fun degToRad(deg: Double): Double = deg * (PI / 180.0)
    }
}
