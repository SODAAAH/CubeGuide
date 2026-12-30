# CubeGuide Model I/O Contract (`v1.3.0` / Phase 2 LiteRT)

This document pins the exact runtime interface between the Python/Colab MobileNetV3-Small trainer (`ml/train_mobilenetv3_cube_keypoints.py`, `ml/export_litert.py`) and the existing Android inference wrapper (`app/src/main/kotlin/com/cubeguide/app/vision/hybrid/NeuralFaceKeypointDetector.kt`).

## 1. Asset Path & Packaging
- **Android asset path**: `app/src/main/assets/models/cubeguide_mbv3_small_320_int8.tflite`
- **Compression rule**: `app/build.gradle.kts` sets `androidResources { noCompress += "tflite" }` so `context.assets.openFd(...)` can memory-map the model directly without decompression overhead.
- **Size ceiling**: Strictly `< 10.0 MB` (target `<= 3.5 MB` INT8).
- **Current status**: No `.tflite` file is bundled yet. `LiteRtMobileNetV3FaceDetector` cleanly stays on `CLASSICAL_FALLBACK` (`Classical Multi-Cue OpenCV`) until evaluated, physically verified weights are copied in via `ml/scripts/integrate_trained_model.py`.

## 2. Input Tensor Contract
| Property | Exact Requirement |
| :--- | :--- |
| **Shape** | `[1, S, S, 3]` where `S = 320` (runtime dynamically validates `S in 160..512`) |
| **Data Type** | `UINT8` (raw RGB pixel bytes `[0..255]`, quantized inside the model graph via `Rescaling(1/127.5, -1.0)` so Android feeds bytes directly with zero float conversion) |
| **Color Order** | **RGB** (matches `PatchRgb` produced by `CameraYuvConverter`) |
| **Resize Policy** | Stretch-resize (`sx = floor(x * srcW / S)`, `sy = floor(y * srcH / S)`) via `MobileNetV3KeypointDecoder.fillResizedRgbBuffer(...)` |
| **Buffer Allocation** | Reusable direct `ByteBuffer` sized exactly `S * S * 3` bytes (zero per-frame heap allocation) |

## 3. Output Tensor Contract (Android Inference Graph)
During Colab training, the multi-task model supervises **3 heads** (`face_keypoint_slots`, `cube_bbox`, and optional auxiliary `sticker_logits`). At export time, `extract_android_inference_model(...)` exports a **single-output** inference graph directly matching Android:

| Property | Exact Requirement |
| :--- | :--- |
| **Tensor Name** | `face_keypoint_slots` |
| **Shape** | `[1, 4, 11]` (`slots in 1..8`, fixed stride `11`) |
| **Data Type** | `FLOAT32` (dequantized output values in `[0.0, 1.0]`) |
| **Slot Layout** | `[face_prob, occlusion_score, landmark_conf, x0, y0, x1, y1, x2, y2, x3, y3]` |
| **Corner Ordering** | 4 clockwise normalized `(x, y)` coordinates in `[0.0, 1.0]` relative to full analysis frame (`[TL, TR, BR, BL]`) |
| **Occlusion Semantics** | `0.0` = fully visible, `1.0` = fully occluded |

## 4. Android Post-Processing (`MobileNetV3KeypointDecoder.decode`)
1. Drop non-finite slots, `face_prob < 0.55`, `occlusion_score > 0.45`, or `landmark_conf < 0.35`.
2. Scale normalized corners by `(frameWidth, frameHeight)`.
3. Enforce clockwise ordering (`ProjectiveTransform.orderQuadClockwise`), strict convexity (`isStrictlyConvexQuad`), and minimum average side length `>= 32.0 px`.
4. Greedy quad-IoU NMS (`nmsIouThreshold = 0.45`) sorted by `face_prob * landmark_conf`, capped to `maxFaces` (3 in scanner/tracker).
5. Pass surviving quads into Stage B deterministic OpenCV perspective rectification, 3×3 grid validation, CIELAB/CIEDE2000 sticker recognition, and Pyramidal Lucas-Kanade optical flow tracking.

## 5. Runtime Contract Verification & Compatibility Guards
- On initialization, `LiteRtMobileNetV3FaceDetector` reflects `getInputTensor(0).shape()` and `getOutputTensor(0).shape()` and validates both via `MobileNetV3KeypointDecoder.validateTensorContract(inShape, outShape)`.
  - Automatically resizes `inputBuffer` if a valid `256×256` model is supplied instead of `320×320`.
  - Rejects incompatible models (wrong rank, channels, or stride) and falls back cleanly to Classical OpenCV.
- **API 21–23 & `armeabi-v7a` Preservation**: `LiteRtMobileNetV3FaceDetector` guards LiteRT behind `Build.VERSION.SDK_INT >= 24` and reflection, keeping universal `minSdk = 21` and `armeabi-v7a` builds functional.
- **Phase F Dependency Note (After Real Training Passes)**: When ready to activate neural execution on device, link `com.google.ai.edge.litert:litert` (or `org.tensorflow:tensorflow-lite` + GPU delegate) with a `minSdk` compatibility check or API-24+ split/override while verifying `16 KB` ELF `PT_LOAD` alignment with `llvm-readobj -l`.
