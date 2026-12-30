package com.cubeguide.app.vision.camera

import android.annotation.SuppressLint
import android.graphics.ImageFormat
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
import android.os.Build
import android.util.Size
import androidx.annotation.OptIn
import androidx.camera.camera2.interop.Camera2CameraControl
import androidx.camera.camera2.interop.Camera2CameraInfo
import androidx.camera.camera2.interop.CaptureRequestOptions
import androidx.camera.camera2.interop.ExperimentalCamera2Interop
import androidx.camera.core.Camera
import com.cubeguide.app.vision.tracking.CameraIntrinsics
import kotlin.math.max

data class CameraHardwareProfile(
    val hardwareLevelName: String,
    val isLegacyCamera: Boolean,
    val supportsAeAwbLock: Boolean,
    val hasFlashUnit: Boolean,
    val hasAutoFocus: Boolean,
    val minFocusDistanceDiopters: Float,
    val supportedYuvSizes: List<Size>,
    val intrinsics: CameraIntrinsics?
)

/**
 * CameraX Camera2 interop utilities across Android 5.0 (API 21) through Android 16 (API 36):
 * - Queries INFO_SUPPORTED_HARDWARE_LEVEL to gracefully skip AE/AWB locks on LEGACY cameras.
 * - Guards API 23/24/28 CameraCharacteristics keys safely for older OEM devices.
 * - Inspects autofocus modes, minimum focus distance, and supported YUV_420_888 resolutions.
 * - Reads real LENS_INTRINSIC_CALIBRATION (API 28+) with physical focal-length fallback (API 21+).
 */
object Camera2InteropHelper {

    @OptIn(ExperimentalCamera2Interop::class)
    fun inspectCamera(camera: Camera, analysisWidth: Int, analysisHeight: Int): CameraHardwareProfile {
        return try {
            val info = Camera2CameraInfo.from(camera.cameraInfo)
            val hwLevel = info.getCameraCharacteristic(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                ?: CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY
            val levelName = when {
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.N &&
                    hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
                hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
                hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
                Build.VERSION.SDK_INT >= Build.VERSION_CODES.P &&
                    hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
                else -> "LEGACY"
            }
            val isLegacy = hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY

            val supportsLocks = if (isLegacy) {
                false
            } else if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.M) {
                val aeLockAvailable = info.getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) ?: false
                val awbLockAvailable = info.getCameraCharacteristic(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) ?: false
                aeLockAvailable || awbLockAvailable
            } else {
                // On API 21-22 non-LEGACY devices, attempt lock opportunistically with try/catch
                true
            }

            val afModes = info.getCameraCharacteristic(CameraCharacteristics.CONTROL_AF_AVAILABLE_MODES)
            val minFocusDist = info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_MINIMUM_FOCUS_DISTANCE) ?: 0f
            val hasAutoFocus = (afModes != null && afModes.any {
                it == CameraCharacteristics.CONTROL_AF_MODE_CONTINUOUS_PICTURE ||
                    it == CameraCharacteristics.CONTROL_AF_MODE_CONTINUOUS_VIDEO ||
                    it == CameraCharacteristics.CONTROL_AF_MODE_AUTO
            }) && minFocusDist > 0f

            val yuvSizes = try {
                val map = info.getCameraCharacteristic(CameraCharacteristics.SCALER_STREAM_CONFIGURATION_MAP)
                map?.getOutputSizes(ImageFormat.YUV_420_888)?.toList().orEmpty()
            } catch (_: Throwable) {
                emptyList()
            }

            val intrinsics = extractIntrinsics(info, analysisWidth, analysisHeight)
            CameraHardwareProfile(
                hardwareLevelName = levelName,
                isLegacyCamera = isLegacy,
                supportsAeAwbLock = supportsLocks,
                hasFlashUnit = camera.cameraInfo.hasFlashUnit(),
                hasAutoFocus = hasAutoFocus,
                minFocusDistanceDiopters = minFocusDist,
                supportedYuvSizes = yuvSizes,
                intrinsics = intrinsics
            )
        } catch (_: Throwable) {
            CameraHardwareProfile(
                hardwareLevelName = "UNKNOWN",
                isLegacyCamera = true,
                supportsAeAwbLock = false,
                hasFlashUnit = try { camera.cameraInfo.hasFlashUnit() } catch (_: Throwable) { false },
                hasAutoFocus = false,
                minFocusDistanceDiopters = 0f,
                supportedYuvSizes = emptyList(),
                intrinsics = CameraIntrinsics.defaultFor(analysisWidth, analysisHeight)
            )
        }
    }

    @OptIn(ExperimentalCamera2Interop::class)
    fun setExposureWhiteBalanceLock(camera: Camera, locked: Boolean): Boolean {
        return try {
            val info = Camera2CameraInfo.from(camera.cameraInfo)
            val hwLevel = info.getCameraCharacteristic(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                ?: CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY
            if (hwLevel == CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY) {
                return false
            }
            val control = Camera2CameraControl.from(camera.cameraControl)
            val options = CaptureRequestOptions.Builder()
                .setCaptureRequestOption(CaptureRequest.CONTROL_AE_LOCK, locked)
                .setCaptureRequestOption(CaptureRequest.CONTROL_AWB_LOCK, locked)
                .build()
            control.setCaptureRequestOptions(options)
            true
        } catch (_: Throwable) {
            false
        }
    }

    @SuppressLint("RestrictedApi")
    @OptIn(ExperimentalCamera2Interop::class)
    private fun extractIntrinsics(
        info: Camera2CameraInfo,
        targetW: Int,
        targetH: Int
    ): CameraIntrinsics {
        val activeArray = info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_ACTIVE_ARRAY_SIZE)
        val sensorW = activeArray?.width() ?: targetW
        val sensorH = activeArray?.height() ?: targetH

        // 1. Prefer calibrated LENS_INTRINSIC_CALIBRATION [fx, fy, cx, cy, s] (API 28+)
        val cal = if (Build.VERSION.SDK_INT >= Build.VERSION_CODES.P) {
            info.getCameraCharacteristic(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
        } else {
            null
        }
        if (cal != null && cal.size >= 4 && cal[0] > 10f && cal[1] > 10f) {
            val raw = CameraIntrinsics(
                fx = cal[0].toDouble(),
                fy = cal[1].toDouble(),
                cx = cal[2].toDouble(),
                cy = cal[3].toDouble(),
                width = sensorW,
                height = sensorH
            )
            return raw.scaledTo(targetW, targetH)
        }

        // 2. Fallback to physical focal length and sensor dimensions
        val focalLengths = info.getCameraCharacteristic(CameraCharacteristics.LENS_INFO_AVAILABLE_FOCAL_LENGTHS)
        val physSize = info.getCameraCharacteristic(CameraCharacteristics.SENSOR_INFO_PHYSICAL_SIZE)
        if (focalLengths != null && focalLengths.isNotEmpty() && physSize != null &&
            physSize.width > 0.1f && physSize.height > 0.1f
        ) {
            val focalMm = focalLengths[0].toDouble()
            val fx = focalMm * targetW / physSize.width.toDouble()
            val fy = focalMm * targetH / physSize.height.toDouble()
            val f = max(fx, fy)
            return CameraIntrinsics(f, f, targetW * 0.5, targetH * 0.5, targetW, targetH)
        }

        return CameraIntrinsics.defaultFor(targetW, targetH)
    }
}
