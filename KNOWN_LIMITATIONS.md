# Known Limitations & Honest Engineering Scope

1. **No Physical POCO X6 5G Device Testing Performed Yet**:
   - No physical device was connected over ADB during development, and the host's pre-existing AVD (`baonplan_x86_64_api34`) had a missing `system-images/android-34/google_apis/x86_64` directory.
   - Consequently, real-device camera lighting tests, physical stickered/stickerless optical accuracy measurements, on-device ARM64 solver P95 latency, Adreno 710 FPS/RSS profiling, and 20-minute thermal soak tests have **not** yet been run on the POCO X6 5G hardware. All acceptance targets in `POCO_X6_5G_OPTIMIZATION.md` remain design targets until measured on the physical device.

2. **Classical OpenCV Geometric Tracking vs. Custom Fine-Tuned Neural Corner Detector**:
   - Unlike the blueprint's multi-week Phase 2 neural pipeline (which requires curating and annotating 3,000–5,000 labeled images of stickered/stickerless cube corners to fine-tune YOLOX-Nano/MobileNetV3), v1.0 uses classical OpenCV multi-cue quadrilateral detection (`Canny` + morphology + contour polygon approximation + perspective warp) with an aligned 3×3 reticle fallback during scanning.
   - **Real-world impact**: Traditional black-bordered stickered cubes and high-contrast backgrounds lock cleanly for 6-DoF `SOLVEPNP_IPPE_SQUARE` tracking. On flush stickerless speedcubes against matching bright/cluttered backgrounds or during heavy finger occlusion, 6-DoF quad lock may drop intermittently; when that happens, CubeGuide deliberately hides the AR arrow (never drawing a ghost overlay) and expands the synchronized interactive 3D mini-cube fallback with full manual `Previous / Pause / Next` controls.

3. **Unobservable Back-Face (`B`) Turns**:
   - Turning the back face (`B`, `B'`, `B2`) does not change any sticker on the front face observed by a single rear smartphone camera. CubeGuide detects Back-face moves in the user's current held orientation, avoids deadlocking auto-advance, expands the 3D mini-cube animation, and prompts the user to tilt slightly or tap `Next`.

4. **Fewest Moves Optimality Honesty**:
   - v1.0 Fewest Moves uses multi-threaded iterative two-phase deepening (`min2phase`) capped at 3.5 seconds and ~1.5–4 MB RAM. Because two-phase search does not exhaustively prove global minimality for general random scrambles, non-trivial Fewest Moves results are strictly labeled **Shortest Found — Near-Optimal** (only trivial 0–1 move cubes receive **Proven Optimal**). An opt-in RAM-gated clean-room Rust H48 IDA* prover is planned for v1.5+ behind the existing `CubeSolver` trait boundary.

5. **OpenCV Packaging Footprint**:
   - The official Apache-2.0 Maven Central `org.opencv:opencv:4.12.0` AAR bundles all standard OpenCV modules (`libopencv_java4.so` is 22.9 MB for `arm64-v8a`), accounting for ~83% of the 27.72 MB Release APK. Building a stripped custom OpenCV (`core`, `imgproc`, `calib3d` only) from source would reduce the Release APK below 8 MB in a future optimization pass.
