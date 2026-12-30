# Third-Party Dependency & License Inventory

Every production dependency in CubeGuide v1.0 uses a verified permissive license (**MIT**, **Apache-2.0**, or **BSD**). All GPL-3.0 / AGPL-3.0 projects evaluated in the research blueprint (`Cube Explorer`, `nxopt`, `vcube`, `rob-twophase`, `RubiksCube-TwophaseSolver`, `RubiksCube-OptimalSolver`, `Ultralytics YOLO`) were deliberately excluded.

| Dependency | Version | Layer | License | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| **cs0x7f/min2phase_rust** | 0.2.4 (adapted) | Rust Native (`libcubeguide_solver.so`) | **MIT** | Two-phase Kociemba IDA* 3×3×3 Rubik's Cube solver engine |
| **jni** (Rust crate) | 0.21.1 | Rust Native (Android only) | **MIT / Apache-2.0** | Safe JNI bindings and progress callbacks between Kotlin and Rust |
| **lazy_static** (Rust crate) | 1.5.x | Rust Native | **MIT / Apache-2.0** | One-time static initialization of min2phase coordinate/pruning tables |
| **rand** (Rust crate) | 0.8.x | Rust Native | **MIT / Apache-2.0** | Random cube/scramble generation for solver test suite |
| **OpenCV Android (`org.opencv:opencv`)** | 4.12.0 | Android Native / Java | **Apache-2.0** | Perspective warp, Laplacian blur check, quad detection, `SOLVEPNP_IPPE_SQUARE`, `SOLVEPNP_SQPNP` |
| **AndroidX CameraX** (`camera-core`, `camera-camera2`, `camera-lifecycle`, `camera-view`) | 1.5.1 | Android Platform | **Apache-2.0** | Camera preview, `STRATEGY_KEEP_ONLY_LATEST` analysis, Camera2 AE/AWB lock & intrinsics |
| **Jetpack Compose BOM & Material 3** | 2026.03.01 | Android UI | **Apache-2.0** | Declarative UI, Material 3, accessibility semantics |
| **AndroidX DataStore Preferences** | 1.1.7 | Android Persistence | **Apache-2.0** | Reactive offline user preference storage |
| **AndroidX Core KTX / Lifecycle / Activity Compose** | 1.16.0 / 2.9.1 / 1.10.1 | Android Platform | **Apache-2.0** | Edge-to-edge UI, ViewModel, lifecycle-aware rendering |
| **Kotlinx Coroutines & Serialization** | 1.10.2 / 1.8.1 | Kotlin Core | **Apache-2.0** | Bounded asynchronous concurrency and model serialization |
| **JUnit 4** (Test only) | 4.13.2 | Test Suite | **EPL-1.0** | Automated JVM unit testing |

## Algorithm & Academic References (Clean-Room Implementations)

- **CIEDE2000 Color Difference**: Implemented clean-room in `CieLab.kt` per Sharma, Wu, and Dalal (2005), *Color Research & Application* 30(1):21–30, unit-tested against published Table 1 test vectors.
- **Hungarian Balanced Assignment**: Implemented clean-room in `HungarianSolver.kt` and `GlobalColorResolver.kt` (Kuhn-Munkres / Jonker-Volgenant $O(n^3)$ assignment).
- **1€ (One Euro) Adaptive Filter**: Implemented clean-room in `OneEuroFilter.kt` per Casiez, Roussel, and Vogel (CHI 2012), extended with angular-velocity-adaptive quaternion SLERP.
- **Future H48 Research Reference**: `ArhanChaudhary/egg-solver` and `sebastianotronto/nissy-core` were researched for future v1.5+ architecture readiness only; zero code or tables from either repository are bundled in v1.0 due to RAM limits and unverified/mixed GPL provenance.
