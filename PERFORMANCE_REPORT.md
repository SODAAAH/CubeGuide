# CubeGuide — Performance & Resource Audit Report

This report documents **Phase 10**: measured latency, memory, initialization time, APK/AAB footprint, and Hybrid ONNX+OpenCV vs Classical OpenCV fallback comparisons across native Rust, host Python/ORT, Kotlin JVM, and Android 16 Emulator (`x86_64`).

> **Critical Hardware Disclaimer:** Measurements in this report were collected on the development host (Intel Core i7-7700, 16 GB RAM, Windows) and an x86_64 Android 16 Emulator (`sdk_gphone64_x86_64`, WHPX + SwiftShader). **Do not assume host or emulator latencies equal physical POCO X6 5G (Snapdragon 7s Gen 2 / ARM64 / Adreno 710) performance or thermal behavior.** Prior physical POCO X6 5G spot telemetry (from interactive `CubeGuideAr` logs) is cited strictly separately where noted.

---

## 1. Component Latency Summary

| Component | Environment | Sample Size | Mean (ms) | Median P50 (ms) | P95 (ms) | Max / P99 (ms) |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: |
| **ONNX Init (`cube-detector.fp32.onnx`)** | Host i7-7700 (ORT 1.32.0 CPU 2T) | 1 load | 212.84 | — | — | — |
| **ONNX Init (`cube-detector.fp32.onnx`)** | Android 16 Emulator (x86_64 ORT 1.32.0 2T) | final run | **148.32** | — | — | — |
| **ONNX Inference FP32 (with zoom, `360×640`)** | Host i7-7700 (ORT CPU 2T, `sim_qa`) | 1,800 | 23.17 | 20.50 | 43.69 | 81.51 (P99) |
| **ONNX Distant Recovery (idle 2-stage, `distant_small_cube`)** | Host i7-7700 (ORT CPU 2T) | 130 | 47.51 | — | 81.38 | — |
| **ONNX Inference FP32 (Real Android Runtime)** | Android 16 Emulator (`360×640`, 2T) | 180 | **33.04** | — | **39.18** | — |
| **MobileNetV3-Small FP32 (`cubeguide_mbv3_small_320_fp32.onnx`)** | Android 16 Emulator (`320×320`, 2T) | 463 / 149 | **17.77–40.69** (last) | — | — | — |
| **ONNX Inference FP32 (Prior POCO X6 Spot Check)** | Physical POCO X6 5G (ARM64, 2T, prior log) | live log | ~40–55 | — | — | — |
| **Full Vision Frame (Hybrid ONNX + MBv3 + OpenCV + Lattice)** | Android 16 Emulator (`360×640`) | 30 sessions | **111.23** | — | **245.26** | — |
| **Full Vision Frame (Classical OpenCV + Lattice Fallback)** | Android 16 Emulator (`360×640`) | 10 sessions | **79.96** | — | **149.48** | — |
| **AR Tracking Frame (LK + IPPE PnP + ONNX + MBv3)** | Android 16 Emulator (`360×640`, 8 seqs) | 320 frames | **57.1–141.7** | — | **90.6–269.4** | — |
| **Pure-Kotlin Fallback Vision (Hybrid ROI + Lattice)** | Host JVM (`360×640`) | 1,300 | 13.59 | — | 23.52 | — |
| **Pure-Kotlin Fallback Vision (Classical)** | Host JVM (`360×640`) | 200 | 9.14 | — | 15.49 | — |
| **Rust `min2phase` Table Warmup** | Host i7-7700 (`--release`) | 1 init | **32.0** | — | — | — |
| **Rust `min2phase` `FastPractical` Solve** | Host i7-7700 (`--release`, 1T) | 1,200 | **9.70** | **4.45** | **22.20** | 130.95 (P99) / 864.09 (Superflip) |
| **Rust `min2phase` `FewestMoves` Solve** | Host i7-7700 (`--release`, 2T, 400 ms) | 30 | 401.66 | — | 402.94 | — |
| **Rust JNI `FastPractical` Solve (Android 16)** | Android 16 Emulator (`x86_64` JNI) | 5 E2E cubes | **1.13** | — | **1.21** | — |
| **Signed Release APK Cold Launch (`app-universal-release.apk`)** | Android 16 Emulator (`x86_64`) | 1 cold boot | **2,207** | — | — | — |

---

## 2. Hybrid (ONNX + OpenCV) vs Classical OpenCV Fallback Comparison

Measured head-to-head on **Android 16 Emulator (`emulator-5554`, `360×640`)**:

| Metric | Classical OpenCV + Lattice Fallback (`cubeBboxDetector = null`) | Hybrid ONNX + MBv3 + OpenCV + Lattice | Delta / Trade-off |
| :--- | ---: | ---: | :--- |
| **Full Frame Mean Latency** | `79.96 ms` | **`111.23 ms`** | `+31.27 ms` (includes Stage-0 ONNX + cooldown-gated MBv3 + tight-ROI fallback) |
| **Full Frame P95 Latency** | `149.48 ms` | `245.26 ms` | Cold redetect frames when ONNX + MBv3 both refresh |
| **Preserved `e2e_500` All-6 Solved** | `1 / 10` (`10.0%`) | **`5 / 30` (`16.7%`, `144 / 180` faces = `80.0%`)** | Higher capture rate on tilted/cluttered scenes |
| **Hard-Negative Auto-Capture FPR** | `0 / 40` (`0.0%`) | **`0 / 40` (`0.0%`)** | Equal zero-FP safety on Android |
| **API Level Support** | API 21+ (Universal) | API 24+ (auto-falls back to Classical on API 21–23) | Zero compatibility regression |
| **Model Storage Overhead** | `0 B` | **`+12.59 MB`** (`8.55 MB` Stage-0 + `4.03 MB` MBv3, uncompressed) | Both verified `STORED` (`compress_type = 0`) |

---

## 3. Memory & Android Packaging Footprint

### Runtime Memory (Measured)
- **Android 16 Emulator JVM Heap (post-ONNX + MBv3 + OpenCV + Rust JNI + 30 sessions):** **`18.94 MB`** (`android_e2e_results.json`, baseline `14.47 MB`) — lightweight managed heap footprint, well below low-RAM device limits.
- **Native heap (ORT + OpenCV + Rust pruning tables):** Pruning tables are ~3 MB static; ONNX FP32 Stage-0 (`8.55 MB`) + MobileNetV3-Small (`4.03 MB`) are loaded via ONNX Runtime; OpenCV scratch `Mat` buffers are reused (`warpedPatch`, `blurredPatch`, `fullFrameRgbScratch`) and deterministically released on teardown (verified by 20-cycle concurrent teardown stress test in `NativeSolverInstrumentedTest`).

### Signed Release & Preserved Artifact Sizes

| Artifact | Size (Bytes) | Size (MB) | Scope / Notes |
| :--- | ---: | ---: | :--- |
| **`app/build/outputs/apk/release/app-arm64-v8a-release.apk`** *(final signed Release)* | **`39,212,194`** | **`37.40 MB`** | **`arm64-v8a`** (POCO X6 5G / modern Android); OpenCV 4.12 + ORT 1.32.0 + Rust JNI + both uncompressed `.onnx` models |
| **`app/build/outputs/apk/release/app-armeabi-v7a-release.apk`** *(final signed Release)* | **`36,271,122`** | **`34.59 MB`** | **`armeabi-v7a`** (32-bit low-end Android); OpenCV 4.12 + ORT 1.32.0 + Rust JNI + both uncompressed `.onnx` models |
| **`app/build/outputs/apk/release/app-universal-release.apk`** *(final signed Release)* | **`134,234,889`** | **`128.02 MB`** | All 4 ABIs (`arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`); cold-launch verified on Android 16 emulator |
| Preserved v1.3.0 `arm64-v8a` Release APK *(pre-ONNX)* | `12,096,937` | `11.54 MB` | Preserved untouched (`main` / v1.3.0) |
| Preserved v1.3.0 `armeabi-v7a` Release APK *(pre-ONNX)* | `10,437,818` | `9.95 MB` | Preserved untouched (`main` / v1.3.0) |
| Preserved v1.3.0 Universal Release APK *(pre-ONNX)* | `61,929,435` | `59.06 MB` | Preserved untouched (`main` / v1.3.0) |
| Preserved v1.3.0 Release AAB *(pre-ONNX)* | `64,560,460` | `61.57 MB` | Preserved untouched (`main` / v1.3.0) |

> **Packaging Note:** Bundling ONNX Runtime + `cube-detector.fp32.onnx` (`8.55 MB` + per-ABI `libonnxruntime.so`) will increase single-ABI release APK size by roughly `~15–18 MB` when a future release build is cut; ABI splits (`-PenableAbiSplits=true`) and Google Play App Bundle ABI delivery remain essential so end-users never download all 4 ABIs.

---

## 4. Optimization Recommendations (Prioritized)

1. **Maintain ONNX `220 ms` redetection cooldown + Pyramidal LK optical flow (`10–18 ms` per tracked frame)** — confirmed in emulator logs to cut frame latency by ~4× between full redetections.
2. **Keep `cube-detector.fp32.onnx` over `fp16.onnx` for CPU inference** — empirically proven `7.2%–7.6%` faster on CPU with identical or higher Recall@0.50 (`94.39%` real, `90.33%` sim).
3. **Avoid running Stage-0 ONNX on every frame during `AR_SOLVING`** — `ArCubeTracker` already restricts ONNX to acquiring/lost states (`prevQuadBounds == null`), keeping locked AR frames at `38–53 ms` on emulator (`~40–70 ms` prior POCO X6 spot telemetry).
4. **Before releasing on POCO X6 5G:** Run an on-device thermal & sustained-FPS soak test (`>= 5 min` continuous scan + AR solve) to validate Snapdragon 7s Gen 2 sustained latency and battery draw under real CameraX YUV frames.
