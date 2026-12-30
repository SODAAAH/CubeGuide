# POCO X6 5G (`garnet`) Optimization Notes

CubeGuide is engineered and tuned specifically for the **POCO X6 5G**:

- **SoC**: Qualcomm Snapdragon 7s Gen 2 (SM7435-AB) — 4× Cortex-A78 @ 2.4 GHz + 4× Cortex-A55 @ 1.95 GHz
- **GPU**: Adreno 710
- **RAM**: 8 GB LPDDR4X (application designed conservatively for ≤300 MB peak RSS to coexist safely with Android 16 `lmkd` and background apps)
- **Display**: 120 Hz AMOLED
- **ABI / OS**: `arm64-v8a`, Android 16 (`compileSdk = 36`, `targetSdk = 36`), unrooted LunarisAOSP

## Hardware-Specific Engineering Choices

1. **Native ARM64 Solver (`arm64-v8a/libcubeguide_solver.so`)**:
   - Compiled with Rust `opt-level = 3`, `lto = "thin"`, `codegen-units = 1`, `panic = "abort"`, and stripped symbols (~506 KB binary).
   - Runtime memory for `min2phase` coordinate and pruning tables is ~1.5 MB shared immutably across worker threads; per-thread `IdaContext` is ~2 KB.
   - Tables warm up asynchronously on app startup (`Dispatchers.Default`) so the first solve hits warm cache immediately.
   - **Fewest Moves** caps parallel search at **4 threads** (matching the 4× Cortex-A78 performance cluster) instead of saturating all 8 cores (which creates contention on the slower A55 cores and accelerates thermal ramp).

2. **ADPF Thermal Governance Without Root or Privileged APIs**:
   - `ThermalGovernor` uses strictly public Android APIs: `PowerManager.getThermalHeadroom(10)` (API 30+, polled no faster than once every 11 seconds per Google's ADPF specification so it never returns `NaN`) and `PowerManager.currentThermalStatus` (API 29+).
   - Never touches thermal sysfs, CPU governors, or system settings.
   - Automatic throttling ladder:
     - **Cool (`headroom < 0.72`)**: 30 Hz locked CV tracking, 4 threads Fewest Moves
     - **Warm (`0.72 ≤ headroom < 0.85`)**: 20 Hz CV tracking, 3 threads Fewest Moves
     - **Hot (`headroom ≥ 0.85` or `THERMAL_STATUS_MODERATE`)**: 15 Hz CV tracking, 2 threads Fewest Moves + subtle advisory
     - **Critical (`THERMAL_STATUS_SEVERE+`)**: 10 Hz CV tracking, 1 thread Fewest Moves

3. **CameraX & Qualcomm YUV Pipeline Efficiency**:
   - `ImageAnalysis` runs at **640×480** (never 4K) with `STRATEGY_KEEP_ONLY_LATEST` so slow CV frames never stall the smooth 60/120 Hz camera preview.
   - `CameraYuvConverter` reuses scratch buffers and respects Qualcomm semi-planar `YUV_420_888` `rowStride` and `pixelStride` values directly without allocating temporary `Bitmap`s per frame.
   - Camera2 `CONTROL_AE_LOCK` and `CONTROL_AWB_LOCK` engage automatically after Face 1 stabilizes (gated behind `INFO_SUPPORTED_HARDWARE_LEVEL != LEGACY`) to eliminate chromatic drift across faces.
   - Searching cadence steps down to ~15 Hz when no cube is locked and halts completely when paused or backgrounded.

4. **Adreno 710 OpenGL ES 3.0 Rendering**:
   - Custom lightweight OpenGL ES 3.0 shaders (`Cube3DRenderer` + `CurvedArrowOverlayRenderer`) run natively on Adreno 710 with minimal draw calls, <8 MB GPU memory, and obsidian `#0A0D12` AMOLED-friendly power savings.
   - All `GLSurfaceView` instances pause automatically on `Lifecycle.Event.ON_PAUSE` and release camera/OpenCV native mats on screen exit.
