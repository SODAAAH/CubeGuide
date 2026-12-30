# CubeGuide Hybrid AI + CV Dataset & Model Evaluation Protocol

> **Strict Honesty Status**: As of **CubeGuide v1.3.0**, **no** trained physical-cube MobileNetV3-Small LiteRT weights are bundled in the APK/AAB yet, because a permissively licensed multi-brand 4-corner Rubik's Cube keypoint dataset does not currently exist in public repositories or this workspace. CubeGuide v1.3 ships the complete **Stage A–E Hybrid Architecture** (`LiteRtMobileNetV3FaceDetector` + `OpticalFlowCornerTracker` + `HybridRedetectionScheduler` + deterministic OpenCV rectification + CIELAB/CIEDE2000 + `CubeStateReconstructor`) operating on its **verified Classical Multi-Cue OpenCV + Pyramidal Lucas-Kanade Optical Flow** backend until physical dataset training proves measurable superiority over classical CV on real hardware.

---

## 1. Pre-Trained Model & Public Dataset Verification

An audit of public repositories (Roboflow Universe, Kaggle, Hugging Face `litert-community`, GitHub) confirmed:
1. Existing public Rubik's Cube datasets are either **whole-cube bounding boxes** (generic YOLO/SSD boxes that do NOT distinguish individual cube faces or predict exact 4-corner perspective landmarks) or **pre-cropped single-sticker RGB patches**.
2. No permissively licensed (MIT / Apache-2.0 / CC-BY-4.0) pre-trained **MobileNetV3-Small INT8 LiteRT** model exists for simultaneous multi-face Rubik's Cube detection + 4-corner landmark + occlusion prediction.
3. Furthermore, Google's official `com.google.ai.edge.litert:litert:1.4.0+` AAR mandates **`minSdk = 24`** (and focuses prebuilt binaries primarily on `arm64-v8a`), whereas CubeGuide maintains universal **`minSdk = 21`** and **`armeabi-v7a` + `arm64-v8a`** compatibility. Accordingly, `LiteRtMobileNetV3FaceDetector` isolates LiteRT behind an API 24+ runtime bridge with zero crash risk on Android 5.0–6.0 and automatic CPU XNNPACK + Classical OpenCV fallbacks.

---

## 2. Target Hybrid Model Specification (Stage A)

| Attribute | Target Specification |
| :--- | :--- |
| **Backbone** | **MobileNetV3-Small** (`alpha = 0.75` primary candidate; benchmarked against `alpha = 0.50` and Nano-DWConv) |
| **Input Tensor** | `320×320×3` UINT8 RGB (adapted to `256×256` on MID tier; disabled on LOW / API < 24) |
| **Output Tensor** | `[1, 4, 11]` float32: per visible face slot `[faceProb, occlusionScore, landmarkConf, x0, y0, x1, y1, x2, y2, x3, y3]` |
| **Quantization** | Full-Integer **INT8** (representative dataset calibration across all lighting & finish categories) |
| **Size Budget** | **≤ 3.5 MB** expected (`< 10 MB` hard cap enforced in `ml/train_mobilenetv3_cube_keypoints.py`) |
| **Runtime & Delegates** | LiteRT (`org.tensorflow.lite.Interpreter` / `com.google.ai.edge.litert`) GPU delegate preferred with automatic **CPU XNNPACK** fallback |
| **Inference Cadence** | **Periodic only** (`HybridRedetectionScheduler`: every 6 frames on POCO X6 5G HIGH, every 10 frames on MID, or immediately on optical-flow drop / scene change — **never every frame**) |
| **Downstream Pipeline** | Stage B OpenCV `warpPerspective` + 3×3 grid check → Stage C CIELAB/CIEDE2000 + `IlluminationCompensator` + `TemporalColorStabilizer` → Stage D Lucas-Kanade `OpticalFlowCornerTracker` → Stage E `CubeStateReconstructor` + 5-gate `CubeValidator` |

---

## 3. Dataset Specification & Anti-Leakage Split Rules

### Required Physical Diversity (Target: ≥ 6,000 labeled frames + ≥ 1,500 hard-negative frames)
- **Physical Cube Brands & Finishes** (≥ 10 distinct cubes):
  - Traditional black-body matte stickered (Rubik's Brand, Moyu MeiLong stickered).
  - Glossy stickered & UV-coated cubes (GAN UV, QiYi glossy).
  - Stickerless speedcubes (RS3M, Tornado V3, GAN stickerless, pastel/neon shades).
  - Nonstandard valid color schemes (Japanese layout: White opposite Blue).
- **Lighting Conditions**: Daylight (5500K), warm indoor (2700K), cool office LED (7500K), dim low light (< 30 lux), direct lamp glare, and strong half-face shadows.
- **Geometry & Motion**: Center, all 4 screen edges, near/medium/far distances (10–45 cm), arbitrary 0°–360° rotations, steep perspective trapezoids (up to 45°), 2–3 simultaneously visible faces, finger/hand partial occlusions, and motion blur.
- **Hard Negatives** (zero faces labeled): Blank white/dark walls, wooden desks, mechanical keyboards, colorful posters/screens, tiled floors, patterned fabrics, and colored toys.

### Annotation Schema (`dataset/manifest.jsonl`)
Each line stores:
```json
{
  "image_path": "sessions/s042/frame_0018.jpg",
  "physical_cube_id": "cube_rs3m_stickerless_01",
  "cube_brand": "MoYu_RS3M",
  "cube_finish": "stickerless",
  "camera_device_id": "poco_x6_5g_garnet",
  "capture_session_id": "session_2026_12_31_warm_desk_04",
  "lighting_tag": "warm_2700k",
  "background_tag": "keyboard",
  "faces": [
    {
      "corners_norm": [[0.24, 0.31], [0.51, 0.34], [0.50, 0.57], [0.23, 0.54]],
      "occlusion_score": 0.05,
      "center_color": "green",
      "stickers_9": ["red","white","blue","orange","green","yellow","blue","red","white"]
    }
  ]
}
```

### Anti-Leakage Splitting (Enforced in `ml/train_mobilenetv3_cube_keypoints.py`)
- Group strictly by `(physical_cube_id, camera_device_id, capture_session_id)` into **72% train / 14% val / 14% test**.
- Hold out **at least 2 unseen physical cube models** and **at least 2 unseen Android camera devices** (including 1 low-end ARMv7 / entry-level phone) exclusively in the **test** partition so validation never leaks correlated consecutive video frames.

---

## 4. Promotion Gate: When Neural Detection Earns Inclusion

A candidate MobileNetV3-Small INT8 model is retained ONLY if it beats the verified Classical OpenCV baseline on the held-out physical test set across ALL gates:

| Metric | Acceptance Requirement |
| :--- | :--- |
| **Exact Complete 54-Sticker Cube Reconstruction (Primary Metric)** | Strictly higher than Classical OpenCV on held-out physical multi-brand test set (≥ 95% valid exact reconstructions) |
| **Face Detection Precision / Recall** | Precision ≥ 99.0%, Recall ≥ 95.0% |
| **4-Corner Landmark NME** | Median Normalized Mean Error ≤ 2.5% of face diagonal |
| **Hard-Negative False-Positive Rate** | **0.0%** false captures on walls, desks, keyboards, posters |
| **Exact 9-Sticker Face Recognition Accuracy** | ≥ 96% exact 9/9 face match |
| **POCO X6 5G Latency & Thermal** | ≤ 15 ms per periodic inference pass, ≤ +15 MB PSS, no thermal throttling increase over 5 min continuous scan |
| **Entry-Level Android Latency & RAM** | ≤ 45 ms on CPU XNNPACK (or clean automatic disablement on LOW/API<24 tier with zero accuracy regression) |
