package com.cubeguide.app.vision.camera

import com.cubeguide.app.vision.tracking.PatchRgb

/**
 * Origin of a frame entering CubeGuide's vision and scan state machine.
 * Distinguishes physical smartphone camera frames from virtual simulator test frames
 * while enforcing that BOTH pass through the exact same recognition pipeline.
 */
enum class FrameSourceKind {
    PHYSICAL_CAMERA,
    SIMULATOR_VIRTUAL_CAMERA
}

/**
 * Raw pixel frame packet delivered by any [ScanFrameSource].
 * Deliberately contains ONLY image pixels and capture timestamp — NEVER ground-truth
 * cube states, hidden sticker colors, or face corners.
 */
data class RgbFramePacket(
    val patch: PatchRgb,
    val timestampMs: Long,
    val sourceKind: FrameSourceKind
)

/**
 * Injectable frame source abstraction allowing CubeGuide's real scanning and AR
 * tracking pipelines to consume pixels identically from either:
 *  - the physical device camera (CameraX + CameraYuvConverter), or
 *  - the interactive Rubik's Cube simulator's virtual camera renderer.
 */
interface ScanFrameSource {
    val sourceKind: FrameSourceKind
    fun nextFrame(nowMs: Long): RgbFramePacket?
    fun close() {}
}

/**
 * Simple queue-backed adapter for physical camera frames converted to upright [PatchRgb]
 * (used when feeding physical frames into a unified [ScanFrameSource] consumer).
 */
class PhysicalCameraFrameSource(
    private val frameSupplier: () -> PatchRgb?
) : ScanFrameSource {
    override val sourceKind: FrameSourceKind = FrameSourceKind.PHYSICAL_CAMERA

    override fun nextFrame(nowMs: Long): RgbFramePacket? {
        val patch = frameSupplier() ?: return null
        return RgbFramePacket(
            patch = patch,
            timestampMs = nowMs,
            sourceKind = FrameSourceKind.PHYSICAL_CAMERA
        )
    }
}
