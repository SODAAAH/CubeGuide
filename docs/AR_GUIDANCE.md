# AR & 3D Solving Guidance

CubeGuide treats the live camera AR overlay, the interactive 3D demo cube, plain-language instructions, and TTS voice prompts as **one synchronized state** driven by `MoveGuidanceModel.kt`.

## One Action at a Time
- **Whole-cube rotations (`OrientationGuidanceMachine`)**: Computes the shortest BFS sequence of strictly **90°** whole-cube rotations across all `24 × 24 = 576` orientation pairs. Displays side-by-side **CURRENT • NEXT 90°** and front-facing **TARGET (FACE YOU)** 3D cubes using your actual scanned center colors and a wider **Emerald-Teal `ROTATE ENTIRE CUBE`** arrow.
- **Single face turns**: Each solving step highlights one target layer, plays one turn with bold dark-outlined cyan arrows (single chevron for `90°`, double chevron for `180°`), and stops on the resulting state.
- **Playback controls**: **Replay**, 3-level speed (**Normal**, **Slow `0.45×`**, **Very Slow `0.25×`**), **Pause 3D**, **Reset**, **Expand / Compact**, and drag-to-orbit inspection.

## Dual Rendering Paths (OpenGL ES 2.0 & 3.0)
- **OpenGL ES 2.0 baseline (`GLTextureView` + GLSL ES 1.00)**: Full 3D cube, sticker colors, rotation animations, directional arrows, low memory usage.
- **OpenGL ES 3.0+ enhanced path**: Depth-occluded AR curved ribbon arrows, Blinn-Phong + Fresnel rim lighting, colorblind glyph atlas textures.
- Selected automatically at runtime based on GPU capability (`uses-gl-es: 0x00020000`).

## Tracking & Mistake Recovery
- `ArCubeTracker` maps Camera2 intrinsics to `PreviewView` (`FILL_CENTER`) and runs `SOLVEPNP_IPPE_SQUARE` on the `Z = 0` front-face plane before shifting to cube center, smoothed by a `OneEuroFilter` + quaternion SLERP.
- Between redetections, `OpticalFlowCornerTracker` tracks corners with OpenCV Pyramidal Lucas-Kanade (`calcOpticalFlowPyrLK`).
- When tracking is uncertain, **AR arrows hide cleanly** so CubeGuide never shows a misleading overlay; the synchronized 3D demo stays active.
- When an observable wrong move occurs, `MoveVerificationMachine` pauses automatically, lets you compare **Observed vs Expected 3D**, and offers an **Amber Undo** arrow or instant `min2phase` replanning.
- Known single-camera limits (back-face `B` turns and strictly face-on `F` vs `Z` ambiguity) are documented honestly in [KNOWN_LIMITATIONS.md](../KNOWN_LIMITATIONS.md).
