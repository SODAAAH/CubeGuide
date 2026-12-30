package com.cubeguide.app.vision.tracking

import kotlin.math.PI
import kotlin.math.abs
import kotlin.math.acos
import kotlin.math.sin
import kotlin.math.sqrt

/**
 * Casiez, Roussel, and Vogel (CHI 2012) 1€ (One Euro) speed-adaptive low-pass filter.
 * Eliminates micro-tremor during steady holds (low cutoff f_c_min) while keeping lag
 * below perceptual thresholds during rapid turns (cutoff rises with velocity * beta).
 */
class OneEuroScalarFilter(
    private val minCutoffHz: Double = 1.0,
    private val beta: Double = 0.05,
    private val dCutoffHz: Double = 1.0
) {
    private var prevX: Double = 0.0
    private var prevDx: Double = 0.0
    private var prevTimeSec: Double = Double.NaN

    fun reset() {
        prevTimeSec = Double.NaN
        prevDx = 0.0
    }

    fun filter(x: Double, timestampSec: Double): Double {
        if (prevTimeSec.isNaN()) {
            prevX = x
            prevDx = 0.0
            prevTimeSec = timestampSec
            return x
        }
        val dt = (timestampSec - prevTimeSec).coerceIn(1e-4, 0.25)
        prevTimeSec = timestampSec

        val rawDx = (x - prevX) / dt
        val alphaD = alpha(dCutoffHz, dt)
        val edx = alphaD * rawDx + (1.0 - alphaD) * prevDx
        prevDx = edx

        val cutoff = minCutoffHz + beta * abs(edx)
        val alphaX = alpha(cutoff, dt)
        val filtered = alphaX * x + (1.0 - alphaX) * prevX
        prevX = filtered
        return filtered
    }

    companion object {
        internal fun alpha(cutoffHz: Double, dtSec: Double): Double {
            val tau = 1.0 / (2.0 * PI * cutoffHz.coerceAtLeast(1e-3))
            return 1.0 / (1.0 + tau / dtSec)
        }
    }
}

/**
 * Unit quaternion [w, x, y, z] utilities for SLERP-based 6-DoF orientation filtering
 * and IPPE planar-flip rejection.
 */
data class Quat(val w: Double, val x: Double, val y: Double, val z: Double) {
    fun normalized(): Quat {
        val n = sqrt(w * w + x * x + y * y + z * z)
        return if (n < 1e-9) IDENTITY else Quat(w / n, x / n, y / n, z / n)
    }

    fun dot(o: Quat): Double = w * o.w + x * o.x + y * o.y + z * o.z

    fun angularDistanceRad(o: Quat): Double {
        val d = abs(this.normalized().dot(o.normalized())).coerceIn(0.0, 1.0)
        return 2.0 * acos(d)
    }

    fun toRotationMatrix3x3(): DoubleArray {
        val q = normalized()
        val xx = q.x * q.x; val yy = q.y * q.y; val zz = q.z * q.z
        val xy = q.x * q.y; val xz = q.x * q.z; val yz = q.y * q.z
        val wx = q.w * q.x; val wy = q.w * q.y; val wz = q.w * q.z
        return doubleArrayOf(
            1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz),       2.0 * (xz + wy),
            2.0 * (xy + wz),       1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx),
            2.0 * (xz - wy),       2.0 * (yz + wx),       1.0 - 2.0 * (xx + yy)
        )
    }

    companion object {
        val IDENTITY = Quat(1.0, 0.0, 0.0, 0.0)

        fun fromRotationMatrix3x3(r: DoubleArray): Quat {
            val m00 = r[0]; val m01 = r[1]; val m02 = r[2]
            val m10 = r[3]; val m11 = r[4]; val m12 = r[5]
            val m20 = r[6]; val m21 = r[7]; val m22 = r[8]
            val trace = m00 + m11 + m22
            return when {
                trace > 0.0 -> {
                    val s = sqrt(trace + 1.0) * 2.0
                    Quat(0.25 * s, (m21 - m12) / s, (m02 - m20) / s, (m10 - m01) / s)
                }
                m00 > m11 && m00 > m22 -> {
                    val s = sqrt(1.0 + m00 - m11 - m22) * 2.0
                    Quat((m21 - m12) / s, 0.25 * s, (m01 + m10) / s, (m02 + m20) / s)
                }
                m11 > m22 -> {
                    val s = sqrt(1.0 + m11 - m00 - m22) * 2.0
                    Quat((m02 - m20) / s, (m01 + m10) / s, 0.25 * s, (m12 + m21) / s)
                }
                else -> {
                    val s = sqrt(1.0 + m22 - m00 - m11) * 2.0
                    Quat((m10 - m01) / s, (m02 + m20) / s, (m12 + m21) / s, 0.25 * s)
                }
            }.normalized()
        }

        fun slerp(a: Quat, b: Quat, t: Double): Quat {
            val qa = a.normalized()
            var qb = b.normalized()
            var dot = qa.dot(qb)
            if (dot < 0.0) {
                qb = Quat(-qb.w, -qb.x, -qb.y, -qb.z)
                dot = -dot
            }
            val tc = t.coerceIn(0.0, 1.0)
            if (dot > 0.9995) {
                return Quat(
                    qa.w + tc * (qb.w - qa.w),
                    qa.x + tc * (qb.x - qa.x),
                    qa.y + tc * (qb.y - qa.y),
                    qa.z + tc * (qb.z - qa.z)
                ).normalized()
            }
            val theta0 = acos(dot.coerceIn(-1.0, 1.0))
            val sinTheta0 = sin(theta0)
            val s0 = sin((1.0 - tc) * theta0) / sinTheta0
            val s1 = sin(tc * theta0) / sinTheta0
            return Quat(
                s0 * qa.w + s1 * qb.w,
                s0 * qa.x + s1 * qb.x,
                s0 * qa.y + s1 * qb.y,
                s0 * qa.z + s1 * qb.z
            ).normalized()
        }
    }
}

/**
 * 6-DoF rigid pose 1€ Filter combining scalar 1€ filters on (tx, ty, tz) with
 * angular-velocity-adaptive SLERP filtering on the orientation quaternion.
 */
class OneEuroPoseFilter(
    private val minCutoffHz: Double = 1.0,
    private val betaPos: Double = 0.05,
    private val betaRot: Double = 0.08,
    private val dCutoffHz: Double = 1.0
) {
    private val fx = OneEuroScalarFilter(minCutoffHz, betaPos, dCutoffHz)
    private val fy = OneEuroScalarFilter(minCutoffHz, betaPos, dCutoffHz)
    private val fz = OneEuroScalarFilter(minCutoffHz, betaPos, dCutoffHz)

    private var prevQuat: Quat? = null
    private var prevAngVel: Double = 0.0
    private var prevTimeSec: Double = Double.NaN

    val lastQuaternion: Quat? get() = prevQuat

    fun reset() {
        fx.reset(); fy.reset(); fz.reset()
        prevQuat = null
        prevAngVel = 0.0
        prevTimeSec = Double.NaN
    }

    fun filter(
        tx: Double, ty: Double, tz: Double,
        rot: Quat,
        timestampSec: Double
    ): Pair<DoubleArray, Quat> {
        val outT = doubleArrayOf(
            fx.filter(tx, timestampSec),
            fy.filter(ty, timestampSec),
            fz.filter(tz, timestampSec)
        )

        val qIn = rot.normalized()
        val lastQ = prevQuat
        if (lastQ == null || prevTimeSec.isNaN()) {
            prevQuat = qIn
            prevAngVel = 0.0
            prevTimeSec = timestampSec
            return outT to qIn
        }

        val dt = (timestampSec - prevTimeSec).coerceIn(1e-4, 0.25)
        prevTimeSec = timestampSec

        val angVelRaw = lastQ.angularDistanceRad(qIn) / dt
        val alphaD = OneEuroScalarFilter.alpha(dCutoffHz, dt)
        val filteredVel = alphaD * angVelRaw + (1.0 - alphaD) * prevAngVel
        prevAngVel = filteredVel

        val cutoff = minCutoffHz + betaRot * filteredVel
        val alphaQ = OneEuroScalarFilter.alpha(cutoff, dt)
        val qOut = Quat.slerp(lastQ, qIn, alphaQ)
        prevQuat = qOut
        return outT to qOut
    }
}
