# Frequently Asked Questions

**Do I need to know Rubik's Cube notation (`R'`, `U2`, `F`)?**  
No. Every step leads with a plain-language instruction (*"Turn the right face counterclockwise"*) plus a bold 3D demo cube showing the exact turn. Notation is shown small as an optional helper.

**Does CubeGuide need internet access?**  
No. It declares zero `INTERNET` permission and runs scanning, solving, 3D/AR guidance, and solve history completely offline.

**Does it work with stickerless speedcubes or non-standard color schemes?**  
Yes. Faces are identified by adaptive CIELAB center-color signatures rather than hardcoded RGB values or fixed Western face order, so stickerless cubes and valid nonstandard layouts (like Japanese schemes) are supported.

**Why won't my blank wall or desk auto-capture?**  
By design. Five validation gates (geometry, 3×3 grid, color confidence, image quality, and temporal stability) reject non-cube objects to prevent false captures.

**What if I don't want to use the camera or my lighting is poor?**  
Use **Manual Setup** to enter your cube colors directly on the interactive 3D cube, or tap individual stickers in Verification to correct uncertain reads.

**Is the AI (MobileNetV3-Small) model active in `v1.3.0`?**  
No. `v1.3.0` ships the inference architecture scaffold (`NeuralFaceKeypointDetector` + `OpticalFlowCornerTracker`), while **Classical Multi-Cue OpenCV + Pyramidal Lucas-Kanade Optical Flow** handles live detection and tracking. No trained `.tflite` weights are bundled yet.

**Why did CubeGuide ask me to rotate the entire cube?**  
When the next move is clearer from another angle or tracking needs a known orientation, CubeGuide walks you through strictly one 90° whole-cube rotation at a time (`ROTATE ENTIRE CUBE` arrow) toward a front-facing target cube using your actual center colors.

**Is `Fewest Moves` guaranteed to find the shortest possible solution?**  
No. It runs multi-threaded iterative `min2phase` search up to 3.5 seconds and labels results **Shortest Found — Near-Optimal**. Only trivial 0–1 move states are labeled **Proven Optimal**.
