# Known Limitations & Honest Engineering Scope

1. **Post-Tuning Release APK On-Device Re-Check**:
   - Full-frame live camera validation, ARM64 solver/OpenCV benchmarks (`4/4` instrumented tests, `163.8 MB` PSS, `25 ms` P95 solve), and real stickerless cube scanning in front of a keyboard and monitor were verified directly on the physical POCO X6 5G (`23122PCD1G`, Android 16).
   - Three live-camera refinements discovered during that session (cached candidate evaluation + predicted-quad live verification, scale-aware sharpness floor, and chroma-aware dark-tile check) passed all 40 JVM unit tests and were packaged into the updated Release APK (`d2d77002...`), but the phone disconnected before the final tuned Release APK could be pushed over ADB — reconnect the phone to install and confirm the faster, flicker-free live tracking on-device.

2. **Classical Multi-Cue + Sticker-Cluster Detection vs. Trained Neural Corner Detector**:
   - Full-frame detection combines multi-scale OpenCV `RETR_LIST` luminance/RGB/HSV-saturation Canny + adaptive threshold contours with a 3×3 sticker-cluster lattice finder and pure-Kotlin fallback, removing the fixed-box reticle requirement.
   - Under extreme low light, severe multi-tile specular glare, heavy motion blur, or >50° grazing tilts, classical extraction stays conservative rather than emitting false positives, falling back to validated manual capture + 3D verification.

3. **Unobservable Back-Face (`B`) Turns**:
   - Turning the back face (`B`, `B'`, `B2`) does not alter front-face stickers visible to a single rear camera. CubeGuide detects Back-face moves, expands the synchronized 3D mini-cube, and prompts manual `Next` confirmation.

4. **Fewest Moves Optimality Honesty**:
   - v1.0 Fewest Moves uses multi-threaded iterative two-phase deepening (`min2phase`) capped at 3.5 seconds and is strictly labeled **Shortest Found — Near-Optimal** (only trivial 0–1 move states receive **Proven Optimal**). An opt-in RAM-gated clean-room Rust H48 IDA* prover is planned for v1.5+.

5. **OpenCV Packaging Footprint**:
   - The official Apache-2.0 Maven Central `org.opencv:opencv:4.12.0` AAR accounts for ~22.9 MB (`arm64-v8a`) of the 27.79 MB Release APK.
