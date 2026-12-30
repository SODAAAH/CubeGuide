package com.cubeguide.app.system

import android.app.ActivityManager
import android.content.ComponentCallbacks2
import android.content.Context
import android.content.pm.PackageManager
import android.hardware.display.DisplayManager
import android.os.Build
import android.view.Display
import com.cubeguide.app.vision.camera.CameraHardwareProfile
import kotlinx.coroutines.flow.MutableStateFlow
import kotlinx.coroutines.flow.StateFlow
import kotlinx.coroutines.flow.asStateFlow
import kotlin.math.max
import kotlin.math.min

enum class PerformanceTier(val label: String) {
    LOW("Compatibility Mode"),
    MID("Balanced"),
    HIGH("Enhanced")
}

enum class GraphicsPath(val label: String) {
    BASELINE_GLES2("OpenGL ES 2.0 Baseline"),
    ENHANCED_GLES3("OpenGL ES 3.0 Enhanced")
}

enum class MemoryPressureLevel(val label: String) {
    NORMAL("Normal"),
    MODERATE("Moderate"),
    CRITICAL("Low Memory")
}

/**
 * Pure measured hardware & OS capability snapshot — zero device-brand or model-name heuristics.
 */
data class DeviceCapabilitiesSnapshot(
    val apiLevel: Int,
    val supportedAbis: List<String>,
    val is64BitCapable: Boolean,
    val cpuCoreCount: Int,
    val totalRamMb: Long,
    val memoryClassMb: Int,
    val isLowRamDevice: Boolean,
    val glEsVersionHex: Int,
    val displayRefreshRateHz: Float,
    val smallestScreenWidthDp: Int,
    val hasRearCamera: Boolean,
    val hasAutoFocus: Boolean,
    val cameraHardwareLevel: String = "PENDING",
    val isLegacyCamera: Boolean = false,
    val supportedYuvResolutionCount: Int = 0,
    val gpuRenderer: String? = null,
    val supportsShaderDerivatives: Boolean = false
) {
    val supportsGles3: Boolean
        get() = glEsVersionHex >= 0x00030000

    val glEsVersionString: String
        get() {
            val major = (glEsVersionHex shr 16) and 0xFFFF
            val minor = glEsVersionHex and 0xFFFF
            return "$major.$minor"
        }

    val primaryAbi: String
        get() = supportedAbis.firstOrNull() ?: "unknown"
}

/**
 * Runtime-adaptive configuration derived solely from measured capabilities, thermal headroom,
 * and memory pressure. High-end devices (like POCO X6 5G) get full Enhanced performance;
 * older/low-RAM devices step down smoothly while keeping every core feature operational.
 */
data class AdaptiveRuntimeProfile(
    val capabilities: DeviceCapabilitiesSnapshot,
    val baseTier: PerformanceTier,
    val effectiveTier: PerformanceTier,
    val graphicsPath: GraphicsPath,
    val thermalTier: ThermalTier,
    val memoryPressure: MemoryPressureLevel,
    val scannerAnalysisWidth: Int,
    val scannerAnalysisHeight: Int,
    val arAnalysisWidth: Int,
    val arAnalysisHeight: Int,
    val scannerMinIntervalMs: Long,
    val arMinIntervalMs: Long,
    val scannerMaxCandidates: Int,
    val enableMultiScaleHalfPass: Boolean,
    val enableLiveArOverlay: Boolean,
    val fastSolverThreads: Int,
    val fewestMovesThreads: Int,
    val fewestMovesBudgetMs: Long,
    val targetRenderFps: Int,          // 0 = native display VSync (60/120 Hz)
    val useCompactGlyphAtlas: Boolean, // 64px cells vs 128px cells (4x lower texture RAM)
    val deferOpenCvWarmup: Boolean,
    val reducedCapabilityNotice: String?,
    // Hybrid On-Device AI (MobileNetV3-Small INT8 LiteRT) adaptive scheduling parameters
    val allowNeuralInference: Boolean = false,
    val neuralInputSize: Int = 320,
    val neuralRedetectIntervalFrames: Int = 10,
    val neuralThreads: Int = 2
)

/**
 * Centralized capability detector & dynamic performance governor.
 *
 * Inspects real Android OS APIs (ActivityManager, PackageManager, DisplayManager, Camera2,
 * OpenGL ES version, Runtime processors, ThermalGovernor, and onTrimMemory signals) with
 * zero hardcoded brand/model lists.
 */
class DeviceCapabilityManager(context: Context) {
    private val appContext = context.applicationContext
    private val activityManager = appContext.getSystemService(Context.ACTIVITY_SERVICE) as? ActivityManager

    private var currentCapabilities: DeviceCapabilitiesSnapshot = probeInitialCapabilities()
    private var currentThermal: ThermalTier = ThermalTier.COOL
    private var currentMemoryPressure: MemoryPressureLevel = MemoryPressureLevel.NORMAL

    private val _profile = MutableStateFlow(
        computeProfile(currentCapabilities, currentThermal, currentMemoryPressure)
    )
    val profile: StateFlow<AdaptiveRuntimeProfile> = _profile.asStateFlow()

    val currentProfile: AdaptiveRuntimeProfile
        get() = _profile.value

    fun updateThermalTier(tier: ThermalTier) {
        if (tier == currentThermal) return
        currentThermal = tier
        publishUpdatedProfile()
    }

    fun updateCameraProfile(cameraProfile: CameraHardwareProfile) {
        val updated = currentCapabilities.copy(
            cameraHardwareLevel = cameraProfile.hardwareLevelName,
            isLegacyCamera = cameraProfile.isLegacyCamera,
            hasAutoFocus = cameraProfile.hasAutoFocus || currentCapabilities.hasAutoFocus,
            supportedYuvResolutionCount = cameraProfile.supportedYuvSizes.size
        )
        if (updated == currentCapabilities) return
        currentCapabilities = updated
        publishUpdatedProfile()
    }

    fun updateGpuMetadata(rendererName: String?, extensions: String?) {
        val derivatives = extensions?.contains("GL_OES_standard_derivatives") == true ||
            currentCapabilities.supportsGles3
        val updated = currentCapabilities.copy(
            gpuRenderer = rendererName?.take(80),
            supportsShaderDerivatives = derivatives
        )
        if (updated == currentCapabilities) return
        currentCapabilities = updated
        publishUpdatedProfile()
    }

    /**
     * Dynamically responds to Android `ComponentCallbacks2.onTrimMemory` / `onLowMemory`
     * signals by stepping down resolution, tracking frequency, and solver thread count.
     */
    @Suppress("DEPRECATION")
    fun onMemoryTrim(level: Int) {
        val next = when {
            level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_CRITICAL ||
                level == ComponentCallbacks2.TRIM_MEMORY_COMPLETE -> MemoryPressureLevel.CRITICAL
            level >= ComponentCallbacks2.TRIM_MEMORY_RUNNING_LOW ||
                level >= ComponentCallbacks2.TRIM_MEMORY_MODERATE -> MemoryPressureLevel.MODERATE
            else -> checkLiveMemoryPressure()
        }
        if (next != currentMemoryPressure) {
            currentMemoryPressure = next
            publishUpdatedProfile()
        }
    }

    fun refreshMemoryPressure() {
        val live = checkLiveMemoryPressure()
        if (live != currentMemoryPressure) {
            currentMemoryPressure = live
            publishUpdatedProfile()
        }
    }

    private fun checkLiveMemoryPressure(): MemoryPressureLevel {
        val am = activityManager ?: return MemoryPressureLevel.NORMAL
        return try {
            val memInfo = ActivityManager.MemoryInfo()
            am.getMemoryInfo(memInfo)
            val availMb = memInfo.availMem / (1024L * 1024L)
            when {
                memInfo.lowMemory || availMb < 180L -> MemoryPressureLevel.CRITICAL
                availMb < 360L -> MemoryPressureLevel.MODERATE
                else -> MemoryPressureLevel.NORMAL
            }
        } catch (_: Throwable) {
            MemoryPressureLevel.NORMAL
        }
    }

    private fun publishUpdatedProfile() {
        _profile.value = computeProfile(currentCapabilities, currentThermal, currentMemoryPressure)
    }

    private fun probeInitialCapabilities(): DeviceCapabilitiesSnapshot {
        val abis = try {
            Build.SUPPORTED_ABIS?.toList().orEmpty()
        } catch (_: Throwable) {
            emptyList()
        }
        val is64Bit = try {
            Build.SUPPORTED_64_BIT_ABIS?.isNotEmpty() == true
        } catch (_: Throwable) {
            false
        }
        val cores = Runtime.getRuntime().availableProcessors().coerceAtLeast(1)

        var totalRamMb = 2048L
        var memClassMb = 128
        var lowRam = false
        var glEsHex = 0x00020000
        try {
            activityManager?.let { am ->
                val memInfo = ActivityManager.MemoryInfo()
                am.getMemoryInfo(memInfo)
                if (memInfo.totalMem > 0L) {
                    totalRamMb = memInfo.totalMem / (1024L * 1024L)
                }
                memClassMb = am.memoryClass.coerceAtLeast(16)
                lowRam = am.isLowRamDevice
                val cfg = am.deviceConfigurationInfo
                if (cfg != null && cfg.reqGlEsVersion > 0) {
                    glEsHex = cfg.reqGlEsVersion
                }
            }
        } catch (_: Throwable) {
        }

        val refreshHz = probeDisplayRefreshRateHz()
        val cfg = appContext.resources.configuration
        val smallestWidthDp = cfg.smallestScreenWidthDp.coerceAtLeast(320)

        val pm = appContext.packageManager
        val hasRearCam = pm.hasSystemFeature(PackageManager.FEATURE_CAMERA_ANY) ||
            pm.hasSystemFeature(PackageManager.FEATURE_CAMERA)
        val hasAf = pm.hasSystemFeature(PackageManager.FEATURE_CAMERA_AUTOFOCUS)

        return DeviceCapabilitiesSnapshot(
            apiLevel = Build.VERSION.SDK_INT,
            supportedAbis = abis,
            is64BitCapable = is64Bit,
            cpuCoreCount = cores,
            totalRamMb = totalRamMb,
            memoryClassMb = memClassMb,
            isLowRamDevice = lowRam,
            glEsVersionHex = glEsHex,
            displayRefreshRateHz = refreshHz,
            smallestScreenWidthDp = smallestWidthDp,
            hasRearCamera = hasRearCam,
            hasAutoFocus = hasAf
        )
    }

    private fun probeDisplayRefreshRateHz(): Float {
        return try {
            val dm = appContext.getSystemService(Context.DISPLAY_SERVICE) as? DisplayManager
            val display = dm?.getDisplay(Display.DEFAULT_DISPLAY)
            val hz = display?.refreshRate ?: 60f
            if (hz in 24f..240f) hz else 60f
        } catch (_: Throwable) {
            60f
        }
    }

    companion object {
        /**
         * Pure, deterministic capability classifier + runtime adaptive profile resolver.
         * Independently unit-testable across simulated 1 GB – 8 GB, API 21 – 36, GLES 2.0 – 3.2,
         * 32-bit ARMv7 & 64-bit ARM64 hardware profiles.
         */
        fun computeProfile(
            caps: DeviceCapabilitiesSnapshot,
            thermalTier: ThermalTier = ThermalTier.COOL,
            memoryPressure: MemoryPressureLevel = MemoryPressureLevel.NORMAL
        ): AdaptiveRuntimeProfile {
            val baseTier = classifyBaseTier(caps)
            val effectiveTier = applyDynamicPressure(baseTier, thermalTier, memoryPressure)

            // Use OpenGL ES 3.0 enhanced path whenever GPU supports GLES 3.0+ and device is not in LOW tier
            val graphicsPath = if (caps.supportsGles3 && effectiveTier != PerformanceTier.LOW) {
                GraphicsPath.ENHANCED_GLES3
            } else {
                GraphicsPath.BASELINE_GLES2
            }

            // Adaptive analysis resolutions (never below 480x360 so 3x3 sticker recognition stays accurate!)
            val (scanW, scanH) = when (effectiveTier) {
                PerformanceTier.HIGH -> 960 to 540
                PerformanceTier.MID -> 640 to 480
                PerformanceTier.LOW -> 480 to 360
            }
            val (arW, arH) = when (effectiveTier) {
                PerformanceTier.HIGH -> 960 to 540
                PerformanceTier.MID -> 640 to 480
                PerformanceTier.LOW -> 480 to 360
            }

            val baseScanMs = when (effectiveTier) {
                PerformanceTier.HIGH -> 45L
                PerformanceTier.MID -> 75L
                PerformanceTier.LOW -> 120L
            }
            val baseArMs = when (effectiveTier) {
                PerformanceTier.HIGH -> 33L
                PerformanceTier.MID -> 66L
                PerformanceTier.LOW -> 110L
            }
            val scanIntervalMs = max(baseScanMs, thermalTier.cvIntervalMs)
            val arIntervalMs = max(baseArMs, thermalTier.cvIntervalMs)

            val maxCandidates = when (effectiveTier) {
                PerformanceTier.HIGH -> 6
                PerformanceTier.MID -> 4
                PerformanceTier.LOW -> 3
            }

            // Multi-scale 0.5x OpenCV pass is helpful on 960x540 HIGH frames; redundant on 480x360/640x480
            val multiScaleHalf = effectiveTier == PerformanceTier.HIGH && thermalTier == ThermalTier.COOL

            // Live 6-DoF AR overlay requires non-LEGACY camera & non-critical memory;
            // on LOW-tier or LEGACY camera devices, gracefully use synchronized 3D cube guidance instead!
            val arOverlayEnabled = caps.hasRearCamera &&
                !caps.isLegacyCamera &&
                effectiveTier != PerformanceTier.LOW &&
                memoryPressure != MemoryPressureLevel.CRITICAL

            // Solver thread budget respects actual core count, effective tier, and thermal ceiling
            val tierMaxThreads = when (effectiveTier) {
                PerformanceTier.HIGH -> min(4, max(2, caps.cpuCoreCount / 2))
                PerformanceTier.MID -> min(2, max(1, caps.cpuCoreCount / 2))
                PerformanceTier.LOW -> 1
            }
            val fewestThreads = min(tierMaxThreads, thermalTier.solverThreads).coerceAtLeast(1)
            val fewestBudgetMs = when (effectiveTier) {
                PerformanceTier.HIGH -> 3500L
                PerformanceTier.MID -> 3000L
                PerformanceTier.LOW -> 2200L
            }

            // Frame pacing: 0 = full display VSync (60/120 Hz on POCO X6 5G), 30 fps cap on LOW tier
            val renderFps = when (effectiveTier) {
                PerformanceTier.HIGH -> 0
                PerformanceTier.MID -> 60
                PerformanceTier.LOW -> 30
            }

            val compactAtlas = effectiveTier == PerformanceTier.LOW || graphicsPath == GraphicsPath.BASELINE_GLES2
            val deferOpenCv = caps.isLowRamDevice || caps.totalRamMb < 2600L || memoryPressure != MemoryPressureLevel.NORMAL

            val notice = buildReducedCapabilityNotice(
                caps = caps,
                effectiveTier = effectiveTier,
                graphicsPath = graphicsPath,
                arOverlayEnabled = arOverlayEnabled,
                memoryPressure = memoryPressure
            )

            val allowNeural = caps.apiLevel >= 24 &&
                effectiveTier != PerformanceTier.LOW &&
                memoryPressure != MemoryPressureLevel.CRITICAL
            val neuralInput = when (effectiveTier) {
                PerformanceTier.HIGH -> 320
                PerformanceTier.MID -> 256
                PerformanceTier.LOW -> 224
            }
            val neuralIntervalFrames = when {
                effectiveTier == PerformanceTier.HIGH && thermalTier == ThermalTier.COOL -> 6
                effectiveTier == PerformanceTier.HIGH -> 9
                effectiveTier == PerformanceTier.MID -> 10
                else -> 14
            }
            val neuralThreads = when (effectiveTier) {
                PerformanceTier.HIGH -> min(4, max(2, caps.cpuCoreCount / 2))
                PerformanceTier.MID -> 2
                PerformanceTier.LOW -> 1
            }

            return AdaptiveRuntimeProfile(
                capabilities = caps,
                baseTier = baseTier,
                effectiveTier = effectiveTier,
                graphicsPath = graphicsPath,
                thermalTier = thermalTier,
                memoryPressure = memoryPressure,
                scannerAnalysisWidth = scanW,
                scannerAnalysisHeight = scanH,
                arAnalysisWidth = arW,
                arAnalysisHeight = arH,
                scannerMinIntervalMs = scanIntervalMs,
                arMinIntervalMs = arIntervalMs,
                scannerMaxCandidates = maxCandidates,
                enableMultiScaleHalfPass = multiScaleHalf,
                enableLiveArOverlay = arOverlayEnabled,
                fastSolverThreads = 1,
                fewestMovesThreads = fewestThreads,
                fewestMovesBudgetMs = fewestBudgetMs,
                targetRenderFps = renderFps,
                useCompactGlyphAtlas = compactAtlas,
                deferOpenCvWarmup = deferOpenCv,
                reducedCapabilityNotice = notice,
                allowNeuralInference = allowNeural,
                neuralInputSize = neuralInput,
                neuralRedetectIntervalFrames = neuralIntervalFrames,
                neuralThreads = neuralThreads
            )
        }

        internal fun classifyBaseTier(caps: DeviceCapabilitiesSnapshot): PerformanceTier {
            // Hard floor signals for LOW compatibility tier
            if (caps.isLowRamDevice ||
                caps.totalRamMb < 2500L ||
                caps.memoryClassMb < 128 ||
                !caps.supportsGles3 ||
                caps.cpuCoreCount <= 2 ||
                caps.apiLevel < 24
            ) {
                return PerformanceTier.LOW
            }
            // Enhanced HIGH tier requires 64-bit, >= 5.5 GB RAM, >= 6 cores, GLES 3.0+, API 28+, non-LEGACY camera
            if (caps.is64BitCapable &&
                caps.totalRamMb >= 5500L &&
                caps.memoryClassMb >= 192 &&
                caps.cpuCoreCount >= 6 &&
                caps.supportsGles3 &&
                caps.apiLevel >= 28 &&
                !caps.isLegacyCamera
            ) {
                return PerformanceTier.HIGH
            }
            return PerformanceTier.MID
        }

        private fun applyDynamicPressure(
            base: PerformanceTier,
            thermal: ThermalTier,
            memory: MemoryPressureLevel
        ): PerformanceTier {
            if (thermal == ThermalTier.CRITICAL || memory == MemoryPressureLevel.CRITICAL) {
                return PerformanceTier.LOW
            }
            if (thermal == ThermalTier.HOT || memory == MemoryPressureLevel.MODERATE) {
                return when (base) {
                    PerformanceTier.HIGH -> PerformanceTier.MID
                    PerformanceTier.MID -> PerformanceTier.LOW
                    PerformanceTier.LOW -> PerformanceTier.LOW
                }
            }
            return base
        }

        private fun buildReducedCapabilityNotice(
            caps: DeviceCapabilitiesSnapshot,
            effectiveTier: PerformanceTier,
            graphicsPath: GraphicsPath,
            arOverlayEnabled: Boolean,
            memoryPressure: MemoryPressureLevel
        ): String? = when {
            memoryPressure == MemoryPressureLevel.CRITICAL ->
                "Low memory mode active — using lighter 3D cube guidance"
            !caps.supportsGles3 ->
                "OpenGL ES 2.0 compatibility mode — using synchronized 3D guidance"
            caps.isLegacyCamera && !arOverlayEnabled ->
                "Using synchronized 3D cube guidance for this camera hardware"
            effectiveTier == PerformanceTier.LOW && !arOverlayEnabled ->
                "Compatibility mode active — live 3D demo cube replaces AR arrow overlay"
            graphicsPath == GraphicsPath.BASELINE_GLES2 ->
                "Running in lightweight OpenGL ES 2.0 mode"
            else -> null
        }
    }
}
