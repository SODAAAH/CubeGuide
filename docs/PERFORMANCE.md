# Performance & Adaptive Hardware

CubeGuide originally targeted the **POCO X6 5G (`garnet`, Snapdragon 7s Gen 2, Adreno 710, 8 GB RAM, Android 16)** and expanded in `v1.3.0` to scale automatically across Android 5.0–16 devices via `DeviceCapabilityManager` and `ThermalGovernor`.

## Measured Baselines (Strictly Separated)

| Environment | Metric | Measured Result |
| :--- | :--- | :--- |
| **Rust host (`--release`, 100 cubes)** | Solve latency / length | P95 `30 ms`, mean `19.41 HTM` (`<= 21 HTM`) |
| **Android 16 Emulator (`x86_64`, `1220×2712`)** | Rust `min2phase` (15 cubes) | avg `21.1 ms`, P95 `52 ms` |
| **Android 16 Emulator (`x86_64`)** | OpenCV 4.12 `540×960` detect | avg `43.2 ms` |
| **Android 16 Emulator (`x86_64`)** | OpenCV LK optical flow | `8.95 ms`, confidence `0.9998`, FB error `0.00048 px` |
| **Physical POCO X6 5G (`v1.1.0` prior session)** | Rust ARM64 Fast Practical | avg `19.7 ms`, P95 `25 ms` |
| **Physical POCO X6 5G (`v1.1.0` prior session)** | Live 6/6 scan / AR Solving | `19.7–30.2 ms/frame` (`93.6 MB` PSS) / `22.8–35.2 ms/frame` (`98.5 MB` PSS), cold launch `468 ms` |

> **Honest Note:** `v1.3.0` physical POCO X6 5G re-validation and physical low-end ARMv7 testing are pending — see [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md) and [COMPATIBILITY_REPORT.md](../COMPATIBILITY_REPORT.md).

## Adaptive Resource Hygiene
- **OpenCV lazy warmup**: Low-RAM devices defer OpenCV native loading until the camera screen opens.
- **Latest-frame backpressure**: CameraX uses `STRATEGY_KEEP_ONLY_LATEST` and reuses RGB/scratch buffers to minimize GC spikes.
- **Thermal step-down**: `ThermalGovernor` reduces analysis cadence and solver threads under sustained load.
- **Memory trim**: `CubeGuideApplication.onTrimMemory` / `onLowMemory` notify `DeviceCapabilityManager`.
- **Per-ABI APK sizing**: `arm64-v8a` `11.54 MB`, `armeabi-v7a` `9.95 MB`, `universal` `59.06 MB`, Google Play AAB `61.57 MB`.
