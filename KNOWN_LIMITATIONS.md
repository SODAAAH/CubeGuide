# Known Limitations & Honest Engineering Scope

1. **Real-World Re-Validation Pending on Physical POCO X6 5G**:
   - Both bugs reported from the user's POCO X6 5G video (oversized portrait 3D cube clipping and false-positive auto-capture on a computer monitor) have been root-caused, fixed, and verified with 30 JVM unit tests (including pixel-level synthetic frame tests) and 8 Rust solver tests.
   - Because no POCO X6 5G is attached via ADB to this host (and the host AVD lacks its `android-34` system image), on-device re-verification of the updated APK under varied real-world lighting, stickerless vs. stickered cubes, and 12–15 cm working distance still needs to be confirmed on the physical phone.

2. **Classical OpenCV Quad Detection vs. Fine-Tuned Neural Corner Detector**:
   - Gate 1 now combines luminance Canny + per-channel RGB chroma Canny with strict convexity, corner-margin, angle, and alignment checks, and **never** falls back to sampling an empty reticle.
   - On matte/glossy stickerless speedcubes whose outer border blends heavily into a same-colored background (e.g., white cube edge on a white desk), classical outer-quad contour extraction may require holding the cube over a contrasting background so all 4 outer corners are clearly visible.

3. **Unobservable Back-Face (`B`) Turns**:
   - Turning the back face (`B`, `B'`, `B2`) does not alter front-face stickers visible to a single rear camera. CubeGuide detects Back-face moves, expands the synchronized 3D mini-cube, and prompts manual `Next` confirmation.

4. **Fewest Moves Optimality Honesty**:
   - v1.0 Fewest Moves uses multi-threaded iterative two-phase deepening (`min2phase`) capped at 3.5 seconds and is strictly labeled **Shortest Found — Near-Optimal** (only trivial 0–1 move states receive **Proven Optimal**). An opt-in RAM-gated clean-room Rust H48 IDA* prover is planned for v1.5+.

5. **OpenCV Packaging Footprint**:
   - The official Apache-2.0 Maven Central `org.opencv:opencv:4.12.0` AAR accounts for 22.9 MB (`arm64-v8a`) of the 27.74 MB Release APK.
