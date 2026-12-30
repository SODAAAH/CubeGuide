package com.cubeguide.app.vision.hybrid

import com.cubeguide.app.system.AdaptiveRuntimeProfile
import com.cubeguide.app.vision.camera.PixelRect
import com.cubeguide.app.vision.tracking.FullFrameCubeLocator
import com.cubeguide.app.vision.tracking.PatchRgb
import com.cubeguide.app.vision.tracking.ProjectiveTransform
import com.cubeguide.app.vision.tracking.RawQuadCandidate

data class HybridCandidateReport(
    val candidates: List<RawQuadCandidate>,
    val actionTaken: HybridFrameAction,
    val activeBackend: NeuralRuntimeBackend,
    val neuralCandidatesCount: Int,
    val classicalCandidatesCount: Int
)

/**
 * Hybrid On-Device AI + Computer Vision Candidate Discovery Engine.
 *
 * Implements the 5-stage Hybrid Architecture cleanly:
 *  - Stage A: Pluggable INT8 MobileNetV3-Small face + 4-corner keypoint detector via LiteRT
 *             (runs ONLY on periodic redetection frames or tracking loss — never every frame!).
 *  - Stage B: Deterministic OpenCV + multi-cue geometric candidate discovery & deduplication
 *             (always available offline as a dependable fallback on API 21–36 / ARMv7 / ARM64).
 *  - Stage C/D/E: Feeds verified quads directly into CubeScanPipeline (perspective rectification,
 *             3x3 grid check, CIELAB/CIEDE2000 + illumination compensation + temporal median,
 *             7-component confidence gating, and global 54-sticker reconstruction + validation).
 */
class HybridCubeRecognitionEngine(
    private val neuralDetector: NeuralFaceKeypointDetector,
    private val classicalLocator: FullFrameCubeLocator = FullFrameCubeLocator(),
    private val scheduler: HybridRedetectionScheduler = HybridRedetectionScheduler()
) {
    fun reset() {
        scheduler.reset()
    }

    fun discoverCandidates(
        frame: PatchRgb,
        searchRect: PixelRect,
        profile: AdaptiveRuntimeProfile,
        nowMs: Long,
        opticalFlowTrack: OpticalFlowTrackResult? = null,
        sceneChangedSignificantly: Boolean = false
    ): HybridCandidateReport {
        val action = scheduler.decide(
            hasActiveFlowTrack = opticalFlowTrack != null,
            flowConfidence = opticalFlowTrack?.confidence ?: 0f,
            sceneChangedSignificantly = sceneChangedSignificantly,
            profile = profile,
            nowMs = nowMs
        )

        if (action == HybridFrameAction.TRACK_WITH_OPTICAL_FLOW && opticalFlowTrack != null) {
            return HybridCandidateReport(
                candidates = listOf(
                    RawQuadCandidate(
                        corners = opticalFlowTrack.corners,
                        priorScore = opticalFlowTrack.confidence.toDouble(),
                        source = "optical_flow_lk"
                    )
                ),
                actionTaken = action,
                activeBackend = neuralDetector.status.backend,
                neuralCandidatesCount = 0,
                classicalCandidatesCount = 0
            )
        }

        val merged = ArrayList<RawQuadCandidate>(profile.scannerMaxCandidates + 4)
        var neuralCount = 0

        // Stage A: Neural MobileNetV3-Small face + 4-corner detector (ONLY when loaded & permitted by hardware tier)
        if (profile.allowNeuralInference && neuralDetector.status.isModelLoaded) {
            val neuralFaces = neuralDetector.detect(frame, maxFaces = 3)
            for (nf in neuralFaces) {
                merged.add(
                    RawQuadCandidate(
                        corners = nf.cornersPx,
                        priorScore = (nf.faceConfidence * nf.landmarkConfidence * (1f - nf.occlusionScore)).toDouble(),
                        source = "litert_mbv3_keypoints"
                    )
                )
                neuralCount++
            }
        }

        // Stage B fallback / cross-verification: Classical multi-cue locator guarantees offline reliability
        var classicalCount = 0
        if (merged.size < profile.scannerMaxCandidates) {
            val classical = classicalLocator.findCandidates(
                frame = frame,
                searchRect = searchRect,
                maxCandidates = profile.scannerMaxCandidates
            )
            for (c in classical) {
                val duplicate = merged.any { existing ->
                    ProjectiveTransform.quadBoundsOverlapRatio(existing.corners, c.corners) > 0.65
                }
                if (!duplicate) {
                    merged.add(c)
                    classicalCount++
                }
            }
        }

        merged.sortByDescending { it.priorScore }
        return HybridCandidateReport(
            candidates = merged.take(profile.scannerMaxCandidates),
            actionTaken = HybridFrameAction.RUN_FULL_REDETECTION,
            activeBackend = if (neuralCount > 0) neuralDetector.status.backend else NeuralRuntimeBackend.CLASSICAL_FALLBACK,
            neuralCandidatesCount = neuralCount,
            classicalCandidatesCount = classicalCount
        )
    }

    fun release() {
        neuralDetector.release()
    }
}
