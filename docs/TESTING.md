# Testing & Verification

CubeGuide separates automated unit tests, emulator checks, and physical-device camera/AR validation. Never treat an emulator screenshot or synthetic benchmark as proof of physical-camera performance.

## Test Layers

| Layer | Command | Environment | What It Verifies |
| :--- | :--- | :--- | :--- |
| **Rust Solver** | `cargo test --manifest-path rust/cubeguide_solver/Cargo.toml --release` | Host CPU (CI & local) | Move math, 100-cube replay verification, HTM bounds, cancel/timeout safety |
| **Kotlin JVM** | `./gradlew testDebugUnitTest --no-daemon` | Host JVM (CI & local) | 12 suites: orientation BFS (`24×24`), CIEDE2000/Hungarian, 5-gate scanner, 22-scenario synthetic CV benchmark, hybrid decoder, compatibility matrix |
| **Python ML** | `python -m pytest ml/tests/test_ml_pipeline.py -v` | Host Python (CI & local) | Supervision masks, anti-leakage clustering, 5-slice evaluator, balanced sampling, Colab notebook AST & config parity |
| **Android Instrumented** | `./gradlew connectedDebugAndroidTest --no-daemon` | Emulator / Physical phone | Native `.so` loading, OpenCV 4.12 LK optical flow, EGL GLES 2.0/3.0 shader links, Compose E2E flow |
| **Visual QA** | `UiAuditScreenshotTest` | Emulator (`1220×2712`) | Rendered PNG captures across Home, Scanner, Verification, Solve Config, AR Solving, Orientation, Solved, History, Settings |
| **Physical Hardware** | Manual handheld test | POCO X6 5G (`arm64-v8a`) | Real Camera2 AE/AWB, focus distance, stickerless glare, live 6-DoF AR arrow lock, thermal/RAM load |

For exact latest counts, checksums, and physical vs emulator boundaries, see [TEST_RESULTS.md](../TEST_RESULTS.md) and [RECOGNITION_QUALITY_REPORT.md](../RECOGNITION_QUALITY_REPORT.md).
