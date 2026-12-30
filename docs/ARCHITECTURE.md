# Architecture Overview

CubeGuide separates mathematical solving, color science, computer vision, 3D/AR rendering, and Compose UI so each layer is independently testable and replaceable. For the deep blueprint comparison and original POCO X6 5G design rationale, see root [ARCHITECTURE.md](../ARCHITECTURE.md).

```mermaid
flowchart TB
    UI["Jetpack Compose UI (Material 3)<br/>Home • Scanner • Verification • SolveConfig • AR Solving • Solved • History • Settings"]
    VM["AppViewModel & StateFlows<br/>DeviceCapabilityManager • ThermalGovernor • SolveHistoryDatabase • DataStore"]
    Solver["Rust Native Solver (libcubeguide_solver.so)<br/>MIT min2phase • 4 ABIs • Atomic cancel • Replay verify"]
    Vision["CameraX + OpenCV 4.12 + Hybrid Engine<br/>FullFrameCubeLocator • LK Optical Flow • CIEDE2000 + Hungarian • IPPE_SQUARE"]
    Render["Dual OpenGL ES 2.0 / 3.0 Renderer<br/>Cube3DRenderer • CurvedArrowOverlayRenderer • GLTextureView"]
    Neural["Optional Stage A LiteRT Bridge<br/>API 24+ reflection • No weights bundled in v1.3.0"]

    UI --> VM
    VM --> Solver
    VM --> Vision
    VM --> Render
    Vision -. "optional (inactive)" .-> Neural
```

## Key Source Modules (`app/src/main/kotlin/com/cubeguide/app/`)

| Package | Responsibility |
| :--- | :--- |
| `ui/screens/` | 7 screens (`Home`, `Scanner`, `Verification`, `SolveConfig`, `ArSolving`, `Solved`, `HistorySettings`) |
| `model/` | `CubeColor`, `CubeOrientation`, `CubeValidator`, `MoveGuidanceModel`, `OrientationGuidanceMachine` |
| `solver/` | JNI bridge to `rust/cubeguide_solver` (`Fast Practical` and `Fewest Moves` HTM) |
| `vision/camera/` | Camera2 AE/AWB lock, intrinsics mapping, `PreviewToAnalysisMapper` (`FILL_CENTER`) |
| `vision/color/` | Clean-room `CieLab` (CIEDE2000), `HungarianSolver`, `GlobalColorResolver` |
| `vision/tracking/` | `CubeFaceAnalyzer`, `CubeScanPipeline`, `FaceIdentityRegistry`, `CubeStateReconstructor`, `ArCubeTracker`, `MoveVerificationMachine`, `OneEuroFilter`, `RecognitionConfidenceModel`, `OpenCvInitializer` |
| `vision/hybrid/` | `HybridCubeRecognitionEngine`, `OpticalFlowCornerTracker`, `NeuralFaceKeypointDetector` *(scaffold — classical fallback active)* |
| `render/` | `Cube3DRenderer`, `CurvedArrowOverlayRenderer`, `Cube3DComposable`, `GLTextureView` (GLES 2.0/3.0) |
| `system/` | `DeviceCapabilityManager`, `ThermalGovernor`, `FeedbackController` (haptics/TTS) |
| `data/` | Offline SQLite `SolveHistoryDatabase`, DataStore `UserPreferencesRepository` |

## Honest Note on OpenCV Fallback & ML Weights
- **Live camera analysis requires OpenCV (`OpenCvInitializer.ensureInitialized()`)**: `CubeFaceAnalyzer.kt:153` and `ArCubeTracker.kt:222` return early if OpenCV fails to load. `FullFrameCubeLocator` supplies pure-Kotlin clustering/hull helpers and enables JVM CV unit tests.
- **MobileNetV3-Small is NOT bundled in `v1.3.0`**: `app/src/main/assets/models/` does not exist and no LiteRT AAR is linked in `app/build.gradle.kts`.
