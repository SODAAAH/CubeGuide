# CubeGuide Google Play Release Readiness Report (`v1.3.0`, `versionCode = 4`)

> **Honest Overall Verdict**: **Technically Play-Ready for Closed Testing Track — 3 Play Console / Physical-Device Actions Required Before Open Production Rollout.**
> All automated build, signing, `targetSdk 36`, 16 KB page-size alignment, `aapt2` badging, R8 minification, offline privacy, and permissive license checks **PASS**. Three real-world items remain before submitting to Google Play Production: (1) hosting a public HTTPS Privacy Policy URL for Play Console Store Listing (mandatory because `CAMERA` is declared, even though the app is 100% offline), (2) enrolling a production Play App Signing upload key in Google Play Console (not the local dev keystore), and (3) re-verifying `v1.3.0` on physical devices (POCO X6 5G + representative entry-level / 32-bit device) plus deciding on large-screen/tablet orientation support.

---

## 1. Google Play Technical & Policy Checklist

| # | Requirement | Status | Verified Evidence |
| :---: | :--- | :---: | :--- |
| 1 | **Target API Level (`targetSdk 36` / Android 16)** | **PASS** | `aapt2 dump badging`: `compileSdkVersion='36'`, `targetSdkVersion='36'`, `minSdkVersion='21'` |
| 2 | **64-bit & 32-bit ABI Compliance (`arm64-v8a` + `armeabi-v7a`)** | **PASS** | AAB includes `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64`; every ABI verified with `libcubeguide_solver.so` + `libopencv_java4.so` + `libc++_shared.so` |
| 3 | **16 KB ELF Page-Size Alignment (Android 15+ Play Mandate)** | **PASS** | `llvm-readobj -l`: **14/14** 64-bit `.so` libraries across `arm64-v8a` & `x86_64` (`libcubeguide_solver.so`, `libopencv_java4.so`, `libc++_shared.so`, `libandroidx.graphics.path.so`, `libdatastore_shared_counter.so`, `libimage_processing_util_jni.so`, `libsurface_util_jni.so`) have `Alignment: 16384` on all `PT_LOAD` segments; `zipalign -c -P 16 -v 4` **Verification successful** on all Release APKs |
| 4 | **Android App Bundle (`.aab`) with Play Splits** | **PASS** | `app/build/outputs/bundle/release/app-release.aab` (**61.57 MB**), `abi`/`density`/`language` splits enabled, `jarsigner -verify` exit 0 |
| 5 | **Release Minification, Resource Shrinking & Lint Vital** | **PASS** | `isMinifyEnabled = true`, `isShrinkResources = true`, ProGuard JNI/OpenCV/Kotlinx Serialization rules verified; `:app:lintVitalRelease` passed cleanly |
| 6 | **Release Signing (`v1` + `v2`)** | **PASS (Local) / ACTION FOR PLAY** | All Release APKs verified with `apksigner verify --verbose` (`v1=true`, `v2=true`). Local keystore (`cubeguide-release.jks`) is gitignored; **generate & enroll a dedicated Upload Key under Google Play App Signing** before Console upload |
| 7 | **Minimal Permissions & Offline Privacy** | **PASS** | `aapt2 dump badging`: **ONLY** `android.permission.CAMERA` and `android.permission.VIBRATE` (plus internal `DYNAMIC_RECEIVER_NOT_EXPORTED_PERMISSION`). **Zero `INTERNET`**, zero location, zero storage, zero ad ID, zero analytics SDKs |
| 8 | **Data Extraction & Cloud Backup Rules** | **PASS** | `res/xml/data_extraction_rules.xml` & `res/xml/backup_rules.xml` replace template TODOs: local SQLite solve history excluded from cloud backup; DataStore preferences allowed on device-to-device transfer |
| 9 | **Privacy Policy & Data Safety Form** | **IN-APP PASS / CONSOLE ACTION** | Offline Privacy Policy dialog ships inside `SettingsScreen`. **Play Console Action**: publish a matching static HTTPS Privacy Policy page (e.g., GitHub Pages or repo URL) in Play Console because `CAMERA` permission triggers Google Play's privacy policy URL requirement |
| 10 | **Versioning (`versionCode` & `versionName`)** | **PASS** | `versionCode = 4`, `versionName = "1.3.0"`, monotonic increment over `v1.2.0` (`versionCode = 3`) |
| 11 | **Open-Source License Compliance** | **PASS** | 100% permissive production stack (**MIT** / **Apache-2.0**); zero GPL/AGPL code bundled; in-app Open-Source Licenses dialog in `SettingsScreen` + [`THIRD_PARTY_LICENSES.md`](THIRD_PARTY_LICENSES.md) |
| 12 | **Accessibility & Crash Hygiene** | **PASS** | Colorblind sticker glyphs (`● ○ ▲ ◆ ■ ✕`), offline TTS voice coaching, WCAG-verified high-contrast outlined 3D arrows (`>= 4.2:1` vs all 6 sticker colors), `contentDescription` semantics, zero `TODO`/`FIXME`, zero `android:debuggable`/`largeHeap`/`usesCleartextTraffic`, safe EGL teardown (`GLTextureView` without `eglTerminate`) |
| 13 | **Android 16 Large-Screen / Orientation Policy** | **ADVISORY** | `AndroidManifest.xml` currently declares `android:screenOrientation="portrait"` on `MainActivity`. On Android 16 (`targetSdk 36`) large screens (`sw >= 600dp`), the system may override portrait locks; validate foldable/tablet layouts or remove the portrait restriction if targeting tablets in Play Console |

---

## 2. Google Play Data Safety Declaration Reference

Because CubeGuide declares **zero `INTERNET` permission** and bundles **zero third-party analytics, ads, or crash-reporting SDKs**, the Play Console Data Safety questionnaire maps cleanly to:

- **Does your app collect or share any of the required user data types?** → **No**
- **Camera frames**: Processed transiently in on-device RAM for real-time Rubik's Cube color/pose recognition; never written to disk, never uploaded, never shared.
- **Solve history & preferences**: Stored exclusively in private on-device app storage (excluded from cloud backup via `data_extraction_rules.xml`), deletable by the user at any time via `History → Clear All` or individual item delete.

---

## 3. Verified `v1.3.0` (`versionCode = 4`) Release Artifacts

| Artifact | Path | Size | ABIs | Verification | SHA-256 |
| :--- | :--- | :---: | :--- | :--- | :--- |
| **Google Play AAB** | `app/build/outputs/bundle/release/app-release.aab` | **61.57 MB** (`64,560,460 B`) | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | `jarsigner -verify` PASS, Play splits enabled | `2ed2ad61077747068e82ad6e9127c7a81a3bd7ad93ff8906f6f63f5ea7d81f80` |
| **ARM64 Release APK** | `app/build/outputs/apk/release/app-arm64-v8a-release.apk` | **11.54 MB** (`12,096,390 B`) | `arm64-v8a` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS | `55e367350616a59a627124b250c4e3fecb028e06bc750946ab97f1c14a7fd6de` |
| **ARMv7 Release APK** | `app/build/outputs/apk/release/app-armeabi-v7a-release.apk` | **9.95 MB** (`10,437,260 B`) | `armeabi-v7a` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS | `3993ae7596c4615b1b73dd685a5bbc89ac5cde77ad88d0eb25e58a02116efcbe` |
| **Universal Release APK** | `app/build/outputs/apk/release/app-universal-release.apk` | **59.06 MB** (`61,928,886 B`) | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | `apksigner` v1+v2 PASS, `zipalign -c -P 16` PASS | `9f17c5f3306982db848f697268f673fdab28a63487a4b9a65ddb9faab4a396f4` |
| **Multi-ABI Debug APK** | `app/build/outputs/apk/debug/app-debug.apk` | **82.38 MB** (`86,383,115 B`) | `arm64-v8a`, `armeabi-v7a`, `x86`, `x86_64` | Debug signed, all 4 ABIs | `8ed1ba6b3e898681a3bcd635bbafb5890614c6227de4d3b8774fa1425221bdb3` |

---

## 4. Open Blockers & Unverified Items Before Public Play Production Launch

### Must Complete in Google Play Console Before Production Publish
1. **Public HTTPS Privacy Policy URL**: Host a public static privacy policy document matching the in-app Privacy Policy dialog and enter its URL in Play Console.
2. **Play App Signing & Production Upload Key**: Enroll CubeGuide in Google Play App Signing using a securely archived production upload keystore (do not reuse the local developer test keystore).
3. **Play Store Listing Assets & Content Rating**: Prepare Feature Graphic (`1024×500`), Hi-Res App Icon (`512×512`), 4–8 real phone screenshots (portrait `1220×2712` captures from a physical device), and complete the IARC Content Rating questionnaire.

### Unverified Physical Hardware Tests (Honest Gaps)
1. **Physical POCO X6 5G Re-Test on `v1.3.0`**: The physical phone was disconnected during `v1.3.0` build/verification. Reconnect and run a full handheld scan → step-by-step orientation confirmation → live AR solving + wrong-move recovery test on `app-arm64-v8a-release.apk`.
2. **Physical Legacy / Entry-Level Hardware**: Physical Android 5.0–13 (`API 21–33`), 32-bit `armeabi-v7a`, OpenGL ES 2.0-only, and 1–2 GB RAM phones have not been physically tested yet (verified via cross-compilation, ELF/ABI audit, and simulated `DeviceCapabilityManager` unit tests only).
3. **Foldable / Tablet Large-Screen Verification**: Not yet tested on physical tablets (`sw >= 600dp`); consider opting into full portrait+landscape support if enabling tablet distribution on Play.
