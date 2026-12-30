# Known Limitations & Honest Engineering Scope

1. **Live Physical-Cube 6-DoF AR Lock Confirmation After `IPPE_SQUARE` `Z = 0` Fix**:
   - Real-device testing on the POCO X6 5G verified 9/9 live front-face sticker matching at `22.8–35.2 ms/frame`, `z = 0.16 m`, and `98.5 MB` PSS, and directly caught the `SOLVEPNP_IPPE_SQUARE` `Z = +h` plane bug that caused `18–26 px` reprojection rejections.
   - The `Z = 0` plane + cube-center offset fix and HUD layout polish are mathematically verified by unit tests (`MoveGuidanceAndArSyncTest`), compiled into the final v2-signed Release APK, passed 4/4 `connectedDebugAndroidTest` on the POCO X6 5G, and installed on the phone; final visual confirmation of the live AR curved arrow floating over a physical cube in-hand awaits pointing a scanned cube at the newly installed build.

2. **Simultaneous Multi-Face Perspective Limits**:
   - Multi-face capture requires each simultaneously visible face to independently pass all 4 vision gates (perspective interior angles 48°–132°, crisp 3×3 grid, confident colors, sharpness/glare) plus geometric cube coherence. When holding the cube at a steep 3-face corner angle, foreshortened side faces often fail Gate 1/2 intentionally so reliable single-face capture is never compromised by a distorted side read.

3. **Symmetric / Nonstandard Solved Cube Tie-Breaking**:
   - On any scrambled cube (including nonstandard color arrangements like Japanese scheme), corner/edge piece uniqueness uniquely determines the 3D spatial layout and every face's in-plane rotation in `< 1 ms`. On a completely solved cube (9 identical stickers per face), multiple chiral spatial layouts are mathematically valid; `CubeStateReconstructor` prioritizes camera-observed multi-face adjacencies first and falls back to standard Western chirality only as a tie-breaker on symmetric states.

4. **Unobservable Back-Face (`B`) Turns**:
   - Turning the back face (`B`, `B'`, `B2`) does not alter front-face stickers visible to a single rear camera. CubeGuide detects Back-face moves, expands the synchronized 3D mini-cube, and prompts manual `Next` confirmation.

5. **Fewest Moves Optimality & OpenCV Footprint**:
   - v1.0 Fewest Moves uses multi-threaded iterative two-phase deepening (`min2phase`) capped at 3.5 seconds and is strictly labeled **Shortest Found — Near-Optimal** (only trivial 0–1 move states receive **Proven Optimal**). The official Apache-2.0 Maven Central `org.opencv:opencv:4.12.0` AAR accounts for ~22.9 MB (`arm64-v8a`) of the 27.82 MB Release APK.
