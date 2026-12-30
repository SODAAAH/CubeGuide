# Camera Scanner Guide

CubeGuide uses **full-frame, order-independent 6-face scanning** — hold any side of your 3×3 cube anywhere inside the visible camera view in any order. No fixed center box and no mandatory scan sequence.

## How Detection Works (5-Gate Pipeline)
1. **Cube presence (`FullFrameCubeLocator` + OpenCV 4.12)**: Searches the full visible viewport using luminance Canny, saturation edges, adaptive thresholding, nested `RETR_LIST` contours, and 3×3 sticker-cluster lattice grouping.
2. **Sticker-grid structure**: Checks for 9 coherent sticker regions with consistent perspective geometry and internal boundary evidence after 8-DoF homography rectification (`300×300`).
3. **Color confidence (`CieLab` + `GlobalColorResolver`)**: Uses illuminant-adapted CIELAB, Sharma-Wu-Dalal (2005) **CIEDE2000**, and Hungarian balanced assignment; rejects out-of-distribution/ambiguous colors instead of forcing a guess.
4. **Image quality**: Rejects motion blur (Laplacian variance), excessive glare, extreme exposure, and high intra-cell variation.
5. **Stability & duplicate protection (`FaceIdentityRegistry`)**: Tracks each face by center-color signature + rotation-invariant 9-tile pattern (`0°/90°/180°/270°`), skips already-scanned faces with `"Already scanned"`, and supports simultaneous multi-face detection (up to 3 faces) when geometry is crisp.

## Reconstructing the Full 54-Sticker State
Once 6 unique faces are captured, `CubeStateReconstructor` runs pruned backtracking across `5! × 4^5` spatial/rotational layouts constrained by shared edges, corner chirality, and 5-gate cubology legality (`CubeValidator`). It supports both standard Western and nonstandard valid schemes (such as Japanese layouts).

## Tips for Best Results
- Hold the cube steady about **12–20 cm** from the main 1× camera (minimum focus on POCO X6 5G is `10.0 cm`).
- Avoid overhead point-light glare reflecting directly off glossy stickers.
- Tap any scanned face indicator chip to rescan that one side without losing the other five.
- No camera or bad lighting? Use **Manual Setup** and tap stickers directly on the 3D cube.
