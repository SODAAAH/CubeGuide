package com.cubeguide.app.vision.camera

import android.annotation.SuppressLint
import android.hardware.camera2.CameraCharacteristics
import android.hardware.camera2.CaptureRequest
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
    val supportsAeAwbLock: Boolean,
    val hasFlashUnit: Boolean,
    val intrinsics: CameraIntrinsics?
)

/**
 * CameraX Camera2 interop utilities for POCO X6 5G and broad Android OEM compatibility:
 * - Queries INFO_SUPPORTED_HARDWARE_LEVEL to gracefully skip AE/AWB locks on LEGACY cameras.
 * - Locks hardware AE and AWB after Face 1 converges so chromatic drift never corrupts Faces 2-6.
 * - Reads real LENS_INTRINSIC_CALIBRATION (or focal length + sensor size fallback) for OpenCV solvePnP.
 */
object Camera2InteropHelper {

    @OptIn(ExperimentalCamera2Interop::class)
    fun inspectCamera(camera: Camera, analysisWidth: Int, analysisHeight: Int): CameraHardwareProfile {
        return try {
            val info = Camera2CameraInfo.from(camera.cameraInfo)
            val hwLevel = info.getCameraCharacteristic(CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL)
                ?: CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY
            val levelName = when (hwLevel) {
                CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_3 -> "LEVEL_3"
                CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_FULL -> "FULL"
                CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LIMITED -> "LIMITED"
                CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_EXTERNAL -> "EXTERNAL"
                else -> "LEGACY"
            }

            val aeLockAvailable = info.getCameraCharacteristic(CameraCharacteristics.CONTROL_AE_LOCK_AVAILABLE) ?: false
            val awbLockAvailable = info.getCameraCharacteristic(CameraCharacteristics.CONTROL_AWB_LOCK_AVAILABLE) ?: false
            val supportsLocks = hwLevel != CameraCharacteristics.INFO_SUPPORTED_HARDWARE_LEVEL_LEGACY &&
                (aeLockAvailable || awbLockAvailable)

            val intrinsics = extractIntrinsics(info, analysisWidth, analysisHeight)
            CameraHardwareProfile(
                hardwareLevelName = levelName,
                supportsAeAwbLock = supportsLocks,
                hasFlashUnit = camera.cameraInfo.hasFlashUnit(),
                intrinsics = intrinsics
            )
        } catch (_: Throwable) {
            CameraHardwareProfile(
                hardwareLevelName = "UNKNOWN",
                supportsAeAwbLock = false,
                hasFlashUnit = camera.cameraInfo.hasFlashUnit(),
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

        // 1. Prefer calibrated LENS_INTRINSIC_CALIBRATION [fx, fy, cx, cy, s]
        val cal = info.getCameraCharacteristic(CameraCharacteristics.LENS_INTRINSIC_CALIBRATION)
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
