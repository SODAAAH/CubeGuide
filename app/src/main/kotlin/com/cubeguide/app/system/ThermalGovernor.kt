package com.cubeguide.app.system

import android.content.Context
import android.os.Build
import android.os.PowerManager
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow

enum class ThermalTier(
    val label: String,
    val cvIntervalMs: Long,
    val solverThreads: Int,
    val isThrottled: Boolean
) {
    COOL("Optimal", cvIntervalMs = 33L, solverThreads = 4, isThrottled = false),       // ~30 Hz CV, 4x A78 cores
    WARM("Warm", cvIntervalMs = 50L, solverThreads = 3, isThrottled = false),          // ~20 Hz CV, 3 threads
    HOT("Throttled", cvIntervalMs = 66L, solverThreads = 2, isThrottled = true),       // ~15 Hz CV, 2 threads
    CRITICAL("Cool-Down", cvIntervalMs = 100L, solverThreads = 1, isThrottled = true)  // ~10 Hz CV, 1 thread
}

data class ThermalStateSnapshot(
    val tier: ThermalTier = ThermalTier.COOL,
    val headroom: Float? = null,
    val statusCode: Int = 0,
    val advisoryMessage: String? = null
)

/**
 * Standard Android PowerManager / ADPF Thermal Governor for Snapdragon 7s Gen 2 (POCO X6 5G).
 *
 * Strictly obeys Google's ADPF API specification:
 * - Polls `getThermalHeadroom(10)` no faster than once every 11 seconds (faster calls return NaN).
 * - Never touches privileged thermal sysfs, root controls, or CPU frequency overrides.
 * - Automatically steps down CV frame analysis frequency and Fewest Moves worker threads when warm/hot.
 */
class ThermalGovernor(context: Context) {
    private val powerManager = context.applicationContext.getSystemService(Context.POWER_SERVICE) as? PowerManager
    private var lastHeadroomPollMs: Long = 0L

    private val _thermalState = MutableStateFlow(ThermalStateSnapshot())
    val thermalState: StateFlow<ThermalStateSnapshot> = _thermalState.asStateFlow()

    fun refreshIfDue(nowMs: Long = System.currentTimeMillis()): ThermalStateSnapshot {
        val pm = powerManager ?: return _thermalState.value

        val statusCode = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
            pm.currentThermalStatus
        } else {
            0
        }

        var headroom = _thermalState.value.headroom
        if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.R && (nowMs - lastHeadroomPollMs) >= MIN_HEADROOM_POLL_MS) {
            lastHeadroomPollMs = nowMs
            val raw = try {
                pm.getThermalHeadroom(10)
            } catch (_: Throwable) {
                Float.NaN
            }
            if (!raw.isNaN() && raw > 0f) {
                headroom = raw
            }
        }

        val tier = resolveTier(statusCode, headroom)
        val advisory = when (tier) {
            ThermalTier.HOT -> "Device is warm — reducing camera tracking rate to stay cool"
            ThermalTier.CRITICAL -> "Device thermal limit near — using low-power guidance mode"
            else -> null
        }

        val snap = ThermalStateSnapshot(
            tier = tier,
            headroom = headroom,
            statusCode = statusCode,
            advisoryMessage = advisory
        )
        _thermalState.value = snap
        return snap
    }

    companion object {
        private const val MIN_HEADROOM_POLL_MS = 11_000L

        internal fun resolveTier(statusCode: Int, headroom: Float?): ThermalTier {
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q) {
                if (statusCode >= PowerManager.THERMAL_STATUS_SEVERE) return ThermalTier.CRITICAL
                if (statusCode >= PowerManager.THERMAL_STATUS_MODERATE) return ThermalTier.HOT
            }
            if (headroom != null) {
                if (headroom >= 0.95f) return ThermalTier.CRITICAL
                if (headroom >= 0.85f) return ThermalTier.HOT
                if (headroom >= 0.72f) return ThermalTier.WARM
            }
            if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.Q && statusCode >= PowerManager.THERMAL_STATUS_LIGHT) {
                return ThermalTier.WARM
            }
            return ThermalTier.COOL
        }
    }
}
