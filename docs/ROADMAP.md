# Roadmap

This roadmap separates completed verified milestones from planned or blocked work.

## Completed (Local `v1.3.0` — Pending Release Approval)
- Full-frame, order-independent 6-face scanner with 5-gate anti-false-positive protection (`v1.0.0` / `v1.1.0`)
- Native Rust `min2phase` solver across 4 Android ABIs (`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`)
- Lowered `minSdk` to API 21 (Android 5.0) with dual OpenGL ES 2.0 / 3.0 rendering paths and `DeviceCapabilityManager`
- Step-by-step single-90° `OrientationGuidanceMachine` and high-contrast volumetric 3D/AR arrows
- OpenCV Pyramidal Lucas-Kanade optical flow (`calcOpticalFlowPyrLK`) shared across scanning and solving
- 16 KB ELF page-size compliance for Google Play AAB
- Phase 2 ML dataset remediation (`NO-GO` → `CONDITIONAL GO` for synthetic-bootstrapped Colab GPU training)

## Immediate Next Milestones
- [x] Added root Apache-2.0 `LICENSE` and `NOTICE` (preserving third-party MIT notices)
- [ ] Publish verified `v1.3.0` GitHub release (pending physical POCO X6 5G validation + CI green + approval)
- [ ] Physical **POCO X6 5G** handheld re-validation of `v1.3.0` LK optical flow, illumination compensation, and step-by-step orientation verification
- [ ] Physical testing on older Android 5–13 / 32-bit `armeabi-v7a` / OpenGL ES 2.0 hardware

## Phase 2 ML & Recognition Roadmap
- [ ] Run resumable Google Colab T4 GPU synthetic-bootstrapped training ([ml/COLAB_SETUP_GUIDE.md](../ml/COLAB_SETUP_GUIDE.md))
- [ ] Collect & annotate **real-world** multi-brand 4-corner face quads (`>= 200–500` held-out test photos) and real hard negatives (`>= 300`) so landmark accuracy and FP rate are physically verified rather than synthetic-only
- [ ] Link LiteRT AAR (preserving API 21–23 reflection fallback + 16 KB ELF alignment) **only if** the INT8 model outperforms Classical OpenCV on held-out physical cubes

## Longer-Term Exploration
- [ ] Adaptive large-screen / foldable layout (`sw >= 600dp`) for Android 16
- [x] Removed hardcoded fallback signing literals in `app/build.gradle.kts` (`SEC-01`; local `keystore.properties` created and gitignored)
- [ ] Evaluate stripped custom OpenCV C++ build to reduce universal APK / AAB native footprint
- [ ] Optional RAM-gated proven-optimal solver exploration (`H48`)
