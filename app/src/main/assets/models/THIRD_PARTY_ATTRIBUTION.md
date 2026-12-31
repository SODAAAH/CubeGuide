# Third-Party Bundled Model Attribution

## `cubeguide_mbv3_small_320_fp32.onnx`

- **Project:** CubeGuide First-Party Trained Model (`cubeguide_mbv3_small_320_exp4_headcal`)
- **Architecture:** MobileNetV3-Small (`alpha=0.75`, `320×320`, `include_preprocessing=false`, single internal `[-1,1]` normalization layer) -> `[1, 4, 11]` 4-face corner/confidence/occlusion slot contract
- **Source Checkpoint:** `ml/checkpoints_exp4_headcal/best_model.keras` (SHA-256 `d76a9c60ec5ca0eb840fbfc312dbf512ded0b8659b77b75e39388b3f2d990737`), warm-started from `ml/checkpoints_exp3_expanded_v2/best_model.keras` ← `ml/checkpoints_exp2_sdr_corner_overlay_v1/best_model.keras` ← `ml/checkpoints_exp2_cpu/best_model.keras`
- **Training Data Provenance:** Trained on `ml/data/unified_manifest_expanded_v2.jsonl` (`22,283` leak-free records spanning 8 usable raw datasets + expanded multi-orientation 3D PBR renders & hard negatives, plus 98 derived `hf_seandavidreed` corner candidates — strictly 0 project-test contamination). See `ml/dataset_license_report.md` and `ml/data/expanded_dataset_inventory.json`.
- **Format & Parity:** Pure FP32 ONNX (`opset 13`), max abs diff vs Keras FP32 = `3.0e-7`
- **File Size:** `4,228,559` bytes (`4.03 MB`)
- **SHA-256:** `4531ae8ba754779a76f8f4a3e64c49b939dae201c3d8e9fdb10dc6e6012d069e`
- **Role in CubeGuide:** Bundled Stage-A neural 4-corner face detector running offline via ONNX Runtime CPU (API 24+ bridge) inside `CubeFaceAnalyzer` and `ArCubeTracker`, with seamless Classical Multi-Cue OpenCV + CIELAB/CIEDE2000 + Pyramidal LK fallback.

## `cube-detector.fp32.onnx`

- **Upstream Project:** `10FX/cubevision` (`v0.5.0`, `cubevision-models-v7.zip`)
- **Upstream URL:** https://github.com/10FX/cubevision/releases/tag/v0.5.0
- **Architecture:** SSDLite320 with MobileNetV3-Large backbone (`torchvision` COCO pretrained, BSD-3-Clause), fine-tuned on synthetic Blender renders for single-class whole-cube detection
- **License:** **Apache License 2.0** (full text in [`cube-detector.LICENSE.txt`](cube-detector.LICENSE.txt))
- **File Size:** `8,969,888` bytes
- **SHA-256:** `952cbfd803a3104a93c65d6bda193f68d2fc228216cdca82a7539a8923888c3e`
- **Role in CubeGuide:** Optional Stage-0 whole-cube ROI guide during periodic redetection frames in both scanning and live AR solving; feeds CubeGuide's existing OpenCV 4-corner quad extractor, 3×3 grid validation, CIELAB/CIEDE2000 color classifier, and Pyramidal LK optical-flow tracker. Falls back seamlessly to classical full-frame OpenCV whenever unavailable or on miss.

## Runtime Dependency: ONNX Runtime Android

- **Artifact:** `com.microsoft.onnxruntime:onnxruntime-android:1.32.0`
- **Upstream URL:** https://github.com/microsoft/onnxruntime
- **License:** **MIT License** (Copyright (c) Microsoft Corporation)
