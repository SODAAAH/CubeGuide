# CubeGuide — Complete Material 3 Expressive Dark UI/UX Redesign Report

## 1. Scope & Summary

Implemented a cohesive native Android **Material 3 Expressive — Dark Theme** redesign across CubeGuide on branch `feat/pretrained-model-eval` (`HEAD = f20bde0`), preserving all existing scanning, ONNX, OpenCV, CIELAB/CIEDE2000, optical flow, AR tracking, Rust `min2phase`, legality validation, move verification, 3D simulator, and virtual-camera QA engines without upgrading `androidxComposeBom = "2025.05.01"` (stable Material 3 `1.3.2`).

> **Reference Image Honesty Note:** No external screenshot attachment was included in the redesign prompt turn; visual layout and hierarchy were faithfully implemented from Sections 0.2 and 11 of the prompt specification.

---

## 2. Signed Release APKs (`v1.5.0`, `versionCode = 6` — Verified)

All three release APKs were built with existing local signing (`keystore.properties` never exposed or modified), verified via `apksigner verify --print-certs`, and checked via Python `zipfile` to confirm both bundled `.onnx` models are stored uncompressed (`compress_type = 0`).

- **Certificate DN:** `CN=CubeGuide, OU=Engineering, O=CubeGuide, L=Local, ST=NA, C=US`
- **Certificate SHA-256:** `8e226b4d483fef5f36c8a42bd9330a995fc64ca77ec62981dda77fc728b08e4d`
- **Bundled uncompressed `.onnx` assets:** `assets/models/cube-detector.fp32.onnx` (`8,969,888 B`), `assets/models/cubeguide_mbv3_small_320_fp32.onnx` (`4,228,559 B`)

| Variant | Path | Build Type | Byte Size | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| `arm64-v8a` | `app/build/outputs/apk/release/app-arm64-v8a-release.apk` | Signed Release (`1.5.0`) | `39,243,395 B` (`37.43 MB`) | `8f7c71e8a7662488e321e98fa2d8fb38bf1d6e7e989b0d571b075bde401ae732` |
| `armeabi-v7a` | `app/build/outputs/apk/release/app-armeabi-v7a-release.apk` | Signed Release (`1.5.0`) | `36,302,322 B` (`34.62 MB`) | `e4e268ac562d8a560ada1107d819a6d77e625ec7511fa26f5c24ee4af5282bed` |
| `universal` | `app/build/outputs/apk/release/app-universal-release.apk` | Signed Release (`1.5.0`) | `134,266,085 B` (`128.05 MB`) | `42917ec3aaab679f2be5b45fd6a6dddfa35dd24e59baeac446d2f3478df004b0` |

- **Cold-Launch Sanity Check (`emulator-5554`, `app-universal-release.apk` pre-version-bump build):** `Status: ok`, `LaunchState: COLD`, `TotalTime: 2,721 ms`, `0` `AndroidRuntime:E` crashes/ANRs. Emulator shut down cleanly. (Version bump only changed `versionCode = 6` / `versionName = "1.5.0"`.)

---

## 3. Material 3 Dark Design System

Implemented under `app/src/main/kotlin/com/cubeguide/app/ui/theme/` and `app/src/main/kotlin/com/cubeguide/app/ui/components/`:

- **`Color.kt`**: Full `darkColorScheme` with charcoal tonal containers (`#0B1015` lowest → `#101318` background → `#141A20` surface → `#191F26` low → `#1E252D` default → `#272F38` high → `#323B45` highest), cyan brand primary (`#82D7F4` / onPrimary `#003544` / primaryContainer `#004D61`), restrained amber tertiary (`#FFC477`), and `CubeGuideExtendedColors` (`arCyan #4EE3FF`, `wholeCubeTeal #2DD4BF`, `success #66DF98`, `warning #FFC477`, opaque camera HUD surfaces — zero blur/glassmorphism).
- **`Shape.kt`**: Varied hierarchy (`8.dp` badges/chips, `12.dp` secondary buttons, `16.dp` primary CTAs/cards, `20.dp` AR card & 3D stages, `28.dp` sheets, custom `MoveNotationBadge`, `BottomDock`, `TopBarDock`, `StickerTile`).
- **`Type.kt`**: Full M3 typography scale using offline native Android sans-serif + tabular numerals (`tnum`) on step counters, timers, metrics, and move notation (`moveNotationLarge`, `moveNotationMedium`, `stepCounter`, `metricValue`).
- **`Motion.kt`**: Reduced-motion aware M3 springs (`spatialSpring`, `fastSpatialSpring`, critically damped `effectsSpring`) respecting `Settings.Global.ANIMATOR_DURATION_SCALE == 0f`.
- **`Theme.kt`**: Central `MaterialTheme` + `CubeGuideTheme.extendedColors`; wallpaper dynamic color disabled to keep cyan AR guidance consistent across devices.
- **`CubeGuideComponents.kt`**: `CubeGuideCubeEmblem`, `CubeGuideBrandMark`, `CubeGuideTopBar`, `CubeGuideAdaptiveNavScaffold` (4-tab `NavigationBar` on compact `<600dp`, `NavigationRail` on `>=600dp`), `TonalSectionCard`, `StatusBanner`, `CubeColorDot`, `MoveNotationBadge`.

### Verified WCAG Contrast Highlights
- `onBackground / background` (`#E2E6EB` on `#101318`): **14.85:1** (AAA)
- `onSurface / surface` (`#E2E6EB` on `#141A20`): **13.98:1** (AAA)
- `onSurfaceVariant / surfaceContainerHighest` (`#BFC7D0` on `#323B45`): **6.66:1** (AA)
- `onPrimary / primary` (`#003544` on `#82D7F4`): **8.15:1** (AAA)
- `onPrimaryContainer / primaryContainer` (`#BCEBFC` on `#004D61`): **7.35:1** (AAA)
- `onSurface / cameraInstructionSurface` (`#E2E6EB` on `#212932`): **11.73:1** (AAA)
- `arCyan / cameraInstructionSurface` (`#4EE3FF` on `#212932`): **9.63:1** (AAA)
- Outlined AR arrow (`#4EE3FF` cyan / `#2DD4BF` teal with pure `#000000` outline) across all 6 sticker colors + dark/bright rooms: **>= 4.154:1** (exceeds WCAG 1.4.11 `3.0:1` & existing `4.0:1` suite floor).

---

## 4. Implemented Screens & Navigation

- **Adaptive 4-Destination Navigation:** **Home**, **Practice** (`SimulatorScreen`), **History**, **Settings** via M3 `NavigationBar` (`<600dp`) / `NavigationRail` (`>=600dp`). Hidden on Scanner, Verification, Solve Config, Live AR Solving, Solved, and Learn.
- **Home (`HomeScreen.kt`)**: Compact header (`CubeGuideBrandMark`, Help, Settings), lit interactive 3D hero cube, `"Your cube. Your next move."`, `"Scan my cube"`, `"Practice in 3D"`, genuine conditional `"Continue your solve"` card (`activeSolve.hasUnfinishedSolve`), real recent activity list with concise badges (`Practical`, `Near-Optimal`, `Optimal`), `"Learn notation"`, and `"Manual entry"`.
- **Scanner (`ScannerScreen.kt`)**: Preserves full-frame CV, order-independent 6-face workflow, and `VIRTUAL CAMERA MODE`; M3 tonal top bar with 6-face progress bar and bottom dock.
- **Verification (`VerificationScreen.kt`)**: 3D cube + 2D flat net toggle, plain-language tonal validation banner with expandable technical details, accessible 6-color swatches with names and colorblind glyphs.
- **Solve Config (`SolveConfigScreen.kt`)**: Tonal `primaryContainer` cards for Fast Practical vs Fewest Moves (labeled Near-Optimal unless proven), expandable Advanced Options, live spinner progress (`"1.4s • 42,000 states"`).
- **Live AR Solving (`ArSolvingScreen.kt` + `CurvedArrowOverlayRenderer.kt`)**:
  - Compact top header (`CubeGuide` mark | `STEP X OF Y` + linear progress | options sheet icon).
  - Dominant unobstructed live camera feed (optional test-only `debugCameraBackdrop` + `debugTrackedPose` for honest labeled fixture QA).
  - Pose-locked cyan curved AR arrow (`#4EE3FF` + pure `#000000` outline, 36 GLES3 / 20 GLES2 segments), distinct CW / CCW / 180° double-head + projected `180°` badge, suppressed on hidden Back face (`Face.B`), distinct teal whole-cube orbital arrow (`#2DD4BF`).
  - Elevated 3-column bottom instruction card (`MoveNotationBadge` | plain-English action + concise direction/color + tappable grip anchor | live synchronized `InteractiveCube3D` mini preview that expands inline).
  - Three distinct controls (`Previous` outlined, `Pause`/`Resume` tonal, `Next`/`Finish` primary) + compact bottom verification status row.
  - Redesigned teal `OrientationAssistantPanel` (`ROTATE ENTIRE CUBE`) with dual Current/Target cubes and `Save & Exit` / `Discard` / `Stay` dialog.
- **Simulator (`SimulatorScreen.kt`)**: Prominent 3D viewport, tonal `Scramble` + primary `Solve Cube`, clean face-turn modifier row, guided playback panel, preserved virtual-camera QA diagnostics.
- **Solved (`SolvedScreen.kt`)**: Restrained success card, honest optimality badge, tabular HTM moves & elapsed time, `"Solve Another Cube"`, `"Review Solution"` modal bottom sheet, `"Return Home"`.
- **History (`HistoryScreen.kt`)**: Filter chips (`All`, `Fast Practical`, `Fewest Moves`), real activity rows with expandable solutions, snackbar Undo delete, Clear All confirmation dialog, empty state CTA.
- **Settings (`SettingsScreen.kt`)**: 7 required groups (`Solve`, `Guidance`, `Audio and haptics`, `Accessibility`, `Appearance`, collapsed-by-default `Performance & Diagnostics` with auto-scroll, `Privacy` / `Licenses` dialogs).
- **Learn (`LearnScreen.kt`)**: Interactive 3D cube lesson stage with Replay/Speed controls across all 8 topics (`Notation`, `Quarter`, `Inverse`, `Half-Turn`, `Whole Cube`, `Scanning`, `AR Arrows`, `Recovery`).

---

## 5. Skill Inventory Table

| Skill | Source | Status | Actually Invoked | Purpose |
| :--- | :--- | :--- | :--- | :--- |
| `frontend-design` | Pre-installed global | Already installed | Read & applied | Intentional visual hierarchy & anti-template craft |
| `android-cli` | Pre-installed plugin | Already installed | Read & invoked | `android skills add` CLI installation workflow |
| `jetpack-compose-performance` | Official `android/skills` | Installed this task | Read & applied | Compose state/phase/layout efficiency hygiene |
| `testing-setup` | Official `android/skills` | Installed this task | Installed | Android testing strategy guidance |
| `camerax` | Official `android/skills` | Installed this task | Read & applied | CameraX preview/lifecycle & coordinate preservation |
| `adaptive` | Official `android/skills` | Installed this task | Read & applied | `NavigationBar` vs `NavigationRail` width breakpoints |
| `compose-audit`, `compose-animations`, `compose-effects`, `compose-architecture`, `compose-quality`, `compose-previews-tooling` | `santimattius/performance-compose-skills` | Installed this task | Read `compose-quality`, `compose-animations` | Semantics, `mergeDescendants`, `liveRegion`, touch targets |
| `anti-slop-ui` | `Surajmaurya1/anti-slop-ui` | Installed this task | Read & applied | Visual-only discipline, contrast verification, anti-slop review |
| `mobile-design` | `RubenGlez/mobile-design` | Installed this task | Read & applied | Mobile thumb reach, states, adaptive constraints |
| `mobile-design-android` | `ivan-magda/mobile-design-skills` | Portable copy installed | Read & applied | M3 Expressive dark tonal surfaces, springs, shape contrast |
| `android-compose-design` | `NI3singh/android-compose-design-skill` | Portable copy installed | Read & applied | Custom M3 theming, typography hierarchy, avoiding stock defaults |
| `anti-slop-guardian` | `ALVZ93/anti-slop` | Portable copy installed | Read & applied | Guardrail discipline & honesty floors |
| `impeccable` | `pbakaus/impeccable` | Checked CLI (`--help`), skipped install | Not invoked | Requires interactive/account harness setup; skipped to keep workflow non-interactive |
| `ui-ux-pro-max` | `nextlevelbuilder/ui-ux-pro-max-skill` | Not installed | Not invoked | Deferred after sufficient M3/Compose/anti-slop skills installed |

---

## 6. Verification Results

- **Rust Solver (`cargo test --release --manifest-path rust/cubeguide_solver/Cargo.toml`):** **8/8 PASSED** (`2.86s`). Note: unoptimized `--debug` mode timed out on `superflip` (1/8 failed due to debug speed, not logic).
- **Kotlin JVM (`:app:testDebugUnitTest`):** **125/125 PASSED** (`0` failures, `0` errors, `0` skipped — confirmed from `app/build/test-results/testDebugUnitTest/TEST-*.xml`), including new `DesignSystemAndArGuidanceTest` verifying all **18 moves × 24 orientations = 432 combinations** + arrow contrast across all 6 sticker colors.
- **Android 16 Emulator Instrumented (`-s emulator-5554`, physical POCO X6 UNTOUCHED):**
  - `NativeSolverInstrumentedTest`: **6/6 PASSED** (`2.36s`)
  - `CubeGuideEndToEndUiTest`: **1/1 PASSED** (`13.55s`)
  - `SimulatorAndBundledAiInstrumentedTest`: **4/4 PASSED** (2 AI/OpenCV/Rust tests + 2 UI tests in `19.99s` after `performScrollTo()` updates)
  - `CategorizedAndroidAcceptanceTest`: **1/1 PASSED** (`85.64s`)
  - `SimulationAndroidE2ETest`: **5/5 PASSED** (`180.07s`)
  - `RedesignGalleryScreenshotTest`: **1/1** complete gallery (`42` PNGs in `artifacts/redesign-v1.5/after/`)
- **Independent Visual & Anti-Slop QA (delegated to read-only `research` subagent per Rule 3):**
  - Round 1: Identified duplicate CW frame, blank mini/dual GL viewports on rapid swap, overlapping 180° double arrowheads, contradictory wrong-move fixture, Simulator replay sequence error, truncated labels, options sheet bottom clearance, diagnostics/learn auto-scroll, progress bar stop dot, and faint 2D net amber ring.
  - Round 2 (after fixes): **PASS WITH MINOR NOTES** — 18/21 fixed and visually verified on fresh captures (CW cyan arrow, dual orientation cubes, expanded 3D fallback, wrong-move `U'` consistency, Simulator playback clean with zero errors, diagnostics & learn auto-scroll, Home/Dialog/Loading layouts).
  - Compact `360dp @ 1.3×` spot-check refresh (fresh `8:32` captures): `verification_valid_3d.png` & `settings_main.png` PASS; `home_unfinished_solve.png` zero overlap; minor truncation & test-label notes documented honestly below.

---

## 7. Screenshot Gallery Paths

- **Before (preserved baseline):** `artifacts/redesign-v1.5/before/` (copied from `artifacts/ui-audit/screenshots/`)
- **After (42 fresh screenshots):** `artifacts/redesign-v1.5/after/`
  - `home/` (`home_empty.png`, `home_history.png`, `home_unfinished_solve.png`)
  - `ar-solving/` (`ar_cw_locked_fixture.png`, `ar_ccw_locked_fixture.png`, `ar_180_half_turn_fixture.png`, `ar_back_face_guidance.png`, `ar_whole_cube_orientation.png`, `ar_tracking_lost_fallback.png`, `ar_tracking_uncertain.png`, `ar_wrong_move_recovery.png`, `ar_paused.png`, `ar_final_move.png`, `ar_3d_expanded_fallback.png`, `ar_options_sheet.png`)
  - `scanner/`, `verification/`, `solve-config/`, `solved/`, `simulator/`, `history/`, `settings/`, `learn/`, `dialogs/`, `compact_360dp_font130/`

---

## 8. Honest Limitations & Remaining Minor Notes

1. **Emulator-Only Testing:** Physical POCO X6 5G (`adb-16f876e8-...`) was **NOT touched or installed on** during this redesign campaign.
2. **Synthetic Camera Fixtures:** AR and Scanner screenshots use labeled synthetic frames/fixtures rather than live physical camera video.
3. **No Attached Reference Image:** Prompt #72 did not include an image attachment in this turn; Section 0.2 and Section 11 text specifications were followed.
4. **Minor Visual Polish Follow-Ups (non-blocking):**
   - `180°` double arrowhead on the cyan arc still reads slightly compact/blocky at oblique angles compared to the sharp CW `D` and amber `U'` heads.
   - `ar_paused.png` mini GL tile did not flush a frame in the automated capture pass.
   - On extreme `360dp` width at `1.3×` font scale (`compact_360dp_font130/`), `"Previous"` clips slightly (`"Previo"`) and `"Top White"` truncates; two compact test-only banner strings still say `CW (R)` / `180° (U2)` while showing `D` / `U`.
   - `ar_final_move.png` shows M3's default tiny `gapSize` stop stub at the right end of `LinearProgressIndicator`.
   - `verification_2d_net.png` outer highlight renders bright white rather than warm amber.
5. **Git Preservation:** Branch `feat/pretrained-model-eval` (`HEAD = f20bde0`). **No commit, push, tag, release, reset, `git clean`, or `main` modification was performed.** Existing release artifacts and baselines were preserved (`sim_qa/results/*_baseline.json`, `ml/checkpoints_*`, `app/src/main/assets/models/*.onnx`).
