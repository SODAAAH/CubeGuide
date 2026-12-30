# CubeGuide — Complete Repository & Security Audit (`REPOSITORY_AUDIT.md`)

**Audit Date (UTC):** `2026-12-30`  
**Local Path:** `C:\Users\jahnm\Downloads\cube`  
**Remote Repository:** `https://github.com/SODAAAH/CubeGuide` (public, owned by `SODAAAH`)  
**Audit Mode:** Strict read-only inspection prior to repository revamp (zero source files modified during Phase 0/1).

---

## Phase 0 — Environment & Tooling Audit

### Verified Installed Agent Skills (Actual Session Registry)
Relevant skills verified installed and available for this revamp:
- `verification-before-completion` *(evidence before completion claims)*
- `systematic-debugging` *(root-cause verification)*
- `test-driven-development` *(regression test discipline)*
- `frontend-design` *(visual hierarchy & presentation polish)*
- `writing-guidelines` *(technical prose clarity)*
- `humanizer` *(natural non-AI-sounding documentation prose)*
- `web-design-guidelines` *(accessibility & layout review)*
- `using-superpowers`, `writing-plans`, `requesting-code-review`, `finishing-a-development-branch`
- `android-cli`, `android-device-hub`, `compose-preview`
- `reverse-engineer-anything`, `gdrive` *(unconnected)*, `context-mode`

### Verified Local Tooling
| Tool | Status | Path / Version |
| :--- | :---: | :--- |
| `git` | Available | `D:\Git\cmd\git.exe` |
| `gh` (GitHub CLI) | Available & authenticated | `C:\Program Files\GitHub CLI\gh.exe` (`SODAAAH`; scopes: `gist`, `read:org`, `repo`, `workflow`) |
| `java` (PATH) | Java 8 default | `C:\Program Files (x86)\Common Files\Oracle\Java\java8path\java.exe` — **Gradle requires JDK 17+**, installed at `C:\Program Files\Eclipse Adoptium\jdk-25.0.4.101-hotspot` (`JAVA_HOME` must point there when building!) |
| `rustc` / `cargo` | Available | `C:\Users\jahnm\.cargo\bin\`; targets: `aarch64-linux-android`, `armv7-linux-androideabi`, `i686-linux-android`, `x86_64-linux-android`, `x86_64-pc-windows-msvc` |
| `adb` | Present in SDK (not on PATH) | `C:\Users\jahnm\AppData\Local\Android\Sdk\platform-tools\adb.exe` (`0` physical devices attached; AVDs: `cubeguide_poco_x6_api36`, `baonplan_x86_64_api34`) |
| `node` | Available | `D:\node.exe` |
| `python` | Available | `Python 3.14.4` (`numpy 2.5.4`, `PIL 12.3.0`, `pytest 9.2.0`; **no** `tensorflow`, `keras`, `cv2`, or CUDA GPU) |
| Image generator | Subagent available | `image-generator` (decorative branding only — never used for fake app screenshots) |

---

## 1. Current Local Repository State
- **Branch / HEAD:** `main` @ `e5cbb05` (`Release v1.1.0: order-independent scanning, beginner 3D/AR tutor, and orientation assistant`) — matches `origin/main` (`0` unpushed commits, `0` unpulled commits).
- **Local tags:** `v1.0.0` (`dc85922`), `v1.1.0` (`e5cbb05`).
- **Uncommitted working tree:** **38 modified tracked files (`+3,570 / -1,162` lines)** plus **untracked `v1.2.0`/`v1.3.0` application, test, UI audit, and Phase 2 ML files**.
- **Actual local app version (`app/build.gradle.kts:26-29`):**
  - `applicationId = "com.cubeguide.app"`
  - `versionCode = 4`, `versionName = "1.3.0"`
  - `minSdk = 21` (Android 5.0), `compileSdk = 36`, `targetSdk = 36`
  - **4 verified Rust ABIs** in `app/src/main/jniLibs/`: `arm64-v8a` (`518,808 B`), `armeabi-v7a` (`371,232 B`), `x86` (`578,556 B`), `x86_64` (`571,056 B`).
  - Stack: Kotlin `2.3.20`, AGP `9.0.1`, Gradle `9.1.0`, Compose BOM `2025.05.01`, CameraX `1.4.2`, OpenCV `4.12.0`, DataStore `1.1.7`, Coroutines `1.10.2`, Serialization `1.8.1`, Rust `min2phase` (`edition 2021`, `MIT`).
- **Existing local ignored sensitive/large assets:**
  - `cubeguide-release.jks` (`2,750 B`, gitignored via `*.jks`, **never** committed in Git history — verified clean).
  - `local.properties` (`330 B`, gitignored).
  - `ml/raw_downloads/` (`6,075.21 MB`, gitignored), `ml/data/` (`68.06 MB`, gitignored).
  - `app/build/outputs/` (`app-arm64-v8a-release.apk` `11.54 MB`, `app-armeabi-v7a-release.apk` `9.95 MB`, `app-universal-release.apk` `59.06 MB`, `app-release.aab` `61.57 MB`, `app-debug.apk` `82.38 MB`).
- **Existing real screenshot captures:**
  - `artifacts/ui-audit/` (`61` PNGs, includes `v1.0.0`/`v1.1.0` physical POCO X6 5G screenshots + contact sheets)
  - `artifacts/v1.3-visual-verify/cubeguide_audit/` (`74` PNGs, full `v1.3.0` Android 16 emulator captures including Home, Scanner, Verification, Solve Config, AR Solving, Orientation Assistant, Solved, History, Settings, Learn, Dialogs). Total `artifacts/` = `58.44 MB`.

---

## 2. Current GitHub State (`SODAAAH/CubeGuide`)
- **Visibility:** Public | **Default branch:** `main` (`e5cbb05`, `v1.1.0`)
- **Description:** `"Offline Android app that scans your 3x3 Rubik's Cube with the camera and guides you through every turn with 3D demos and AR arrows."`
- **Repository Topics:** `null` *(none set!)*
- **Homepage URL:** `""` | **Discussions:** disabled | **Issues:** enabled | **Wiki:** enabled
- **Detected License:** `Other` (`NOASSERTION`) — GitHub misclassified `THIRD_PARTY_LICENSES.md` because **no root `LICENSE` file exists**.
- **Top-level remote contents:** `.gitignore`, `ARCHITECTURE.md`, `KNOWN_LIMITATIONS.md`, `POCO_X6_5G_OPTIMIZATION.md`, `README.md`, `TEST_RESULTS.md`, `THIRD_PARTY_LICENSES.md`, `app/`, `build.gradle.kts`, `gradle.properties`, `gradle/`, `gradlew`, `gradlew.bat`, `rust/`, `scripts/`, `settings.gradle.kts`.
- **Published GitHub Releases:**
  - `v1.0.0` (`2026-12-30T13:28:16Z`) — `CubeGuide-v1.0.0-arm64-release.apk` (`29,135,460 B`, `minSdk 28`, SHA-256 `d2d77002d659028dade91da475f4dcf38a31c789e735ebbc88fd2cc0551ef0e0`)
  - `v1.1.0` (`2026-12-30T15:13:15Z`, Latest) — `CubeGuide-v1.1.0-arm64-release.apk` (`29,201,000 B`, `minSdk 28`, `versionCode=2`, SHA-256 `03e6376edd125868a78fc6683ccd95233d205ce4d52a299af1a6e4e95bb93d0b`)

---

## 3. Local-Only vs GitHub-Only Changes
- **GitHub-only changes:** None (`origin/main` == local `HEAD` `e5cbb05`).
- **Conflicting files:** None at Git commit level (local working tree is strictly ahead of `origin/main` on uncommitted changes).
- **Local-only modified tracked files (38):** `.gitignore`, `KNOWN_LIMITATIONS.md`, `README.md`, `TEST_RESULTS.md`, `THIRD_PARTY_LICENSES.md`, `app/build.gradle.kts`, `app/src/androidTest/.../NativeSolverInstrumentedTest.kt`, `app/src/main/AndroidManifest.xml`, `app/src/main/jniLibs/{arm64-v8a,x86_64}/libcubeguide_solver.so`, 24 Kotlin source files (renderer, GLES 2.0/3.0, UI screens, AR tracker, scanner, Camera2, color resolver, orientation), `backup_rules.xml`, `data_extraction_rules.xml`, `OrderIndependentScannerTest.kt`, `gradle/libs.versions.toml`, `scripts/build-rust-android.ps1`.
- **Local-only untracked files/directories:**
  - Root docs: `COMPATIBILITY_REPORT.md`, `PLAY_RELEASE_READINESS.md`, `RECOGNITION_QUALITY_REPORT.md`
  - Android: `armeabi-v7a/` & `x86/` `.so` libs, `OrientationGuidanceMachine.kt`, `GLTextureView.kt`, `DeviceCapabilityManager.kt`, `vision/hybrid/` (`HybridCubeRecognitionEngine.kt`, `NeuralFaceKeypointDetector.kt`, `OpticalFlowCornerTracker.kt`), `RecognitionConfidenceModel.kt`, `UiAuditScreenshotTest.kt`, 4 new JVM unit test files.
  - `artifacts/` (`58.44 MB` real UI audit screenshots — keep curated subset under `screenshots/`, do not push all `58 MB` raw dumps!).
  - `ml/` (Phase 2 ML research pipeline, scripts, tests, Colab notebook, remediation reports, `dataset_manifest.csv` `6.66 MB`, `ml/artifacts/` `23.94 MB`, ignored `raw_downloads/` `6.08 GB` & `data/` `68.06 MB`).

---

## 4. Missing Documentation & Community Infrastructure
| Item | Status | Classification |
| :--- | :--- | :---: |
| Root `LICENSE` file | **Missing** (GitHub shows `Other / NOASSERTION`; requires explicit user license choice — do NOT choose unilaterally!) | **HIGH** *(REQUIRES APPROVAL)* |
| `CHANGELOG.md` | **Missing** (must reconstruct cleanly from Git history + `v1.0.0`/`v1.1.0` releases + local `v1.3.0` state) | **MEDIUM** |
| `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md` | **Missing** (no private email invented in `SECURITY.md` — direct to GitHub private vulnerability reporting / Security tab) | **HIGH** |
| `.github/ISSUE_TEMPLATE/*.yml`, `.github/PULL_REQUEST_TEMPLATE.md`, `.github/dependabot.yml` | **Missing** | **MEDIUM** |
| `.github/workflows/` (Android CI, Rust CI, ML Python unit test CI, Docs/Markdown validation, Release prep check) | **Missing** | **HIGH** |
| Organized `docs/` index & topic guides (`ARCHITECTURE`, `INSTALLATION`, `DEVELOPMENT`, `TESTING`, `SCANNER`, `SOLVER`, `AR_GUIDANCE`, `PERFORMANCE`, `PRIVACY`, `FAQ`, `ROADMAP`) | **Missing** (currently flat root files; preserve root files or keep thin redirects so existing external links never break!) | **MEDIUM** |
| `screenshots/` curated gallery + project banner & social preview | **Missing** (real captures exist in `artifacts/v1.3-visual-verify/cubeguide_audit/` and `artifacts/ui-audit/`) | **MEDIUM** |
| GitHub repo topics (`android`, `kotlin`, `rust`, `rubiks-cube`, `cube-solver`, `computer-vision`, `opencv`, `jetpack-compose`, `augmented-reality`, `offline-first`) | **Missing** (`repositoryTopics: null` — remote setting requires approval) | **LOW** *(REQUIRES APPROVAL)* |

---

## 5. Verified Source & Security Findings

| ID | Risk | File & Location | Current Behavior | Expected / Recommended Fix |
| :--- | :---: | :--- | :--- | :--- |
| **SEC-01** | **HIGH** | `app/build.gradle.kts:34-54` | Hardcoded fallback release signing literals existed previously (including historical public commit `871c539`). | **FIXED at `HEAD`**: reads `keystore.properties` (gitignored) or `RELEASE_*` env vars only; zero fallback literals remain. *(For Google Play production, consider rotating to a fresh upload key since `871c539` remains in historical `origin/main`.)* |
| **DOC-01** | **MEDIUM** | `app/src/main/kotlin/com/cubeguide/app/vision/tracking/CubeFaceAnalyzer.kt:39` vs `:152-153` | KDoc claims `"Falls back cleanly to pure-Kotlin FullFrameCubeLocator if OpenCV native libs fail to initialize"`, **but line 153 returns `null` immediately** (`if (!openCvReady || isClosing) return null`). `ArCubeTracker.kt:222` likewise returns early. | **Verified code-vs-doc mismatch.** Update KDoc & docs honestly to say OpenCV is required for live camera frame analysis (while `FullFrameCubeLocator` handles cluster/contour helpers and pure-JVM unit tests); optionally implement real non-OpenCV frame path separately if requested. |
| **SEC-02** | **LOW** | `app/src/main/AndroidManifest.xml:5-29` | Declares only `CAMERA` + `VIBRATE` (zero `INTERNET`), `uses-gl-es: 0x00020000`, `allowBackup="true"` with `backup_rules.xml` & `data_extraction_rules.xml` excluding `database/`. | Strong offline privacy posture. Note `android:screenOrientation="portrait"` triggers an Android 16 large-screen advisory (`sw >= 600dp`). |
| **SEC-03** | **LOW** | `git ls-files` / `ml/` | Zero `.jks`, `.keystore`, `keystore.properties`, `local.properties`, or `.env` files tracked in Git. `ml/raw_downloads/` (`6.08 GB`) and `ml/data/` (`68 MB`) properly gitignored. | Ensure `ml/artifacts/` (`23.94 MB` contact sheets/backups) and `artifacts/` (`58.44 MB`) are also properly ignored or kept out of Git except curated `screenshots/`! |
| **VER-01** | **LOW** | `app/src/main/kotlin/com/cubeguide/app/vision/hybrid/NeuralFaceKeypointDetector.kt` | Complete reflection-based LiteRT API 24+ bridge (`LiteRtMobileNetV3FaceDetector`), **zero** LiteRT AAR in `app/build.gradle.kts`, **zero** `.tflite` file in `app/src/main/assets/models/`. | Confirmed: runtime stays on `CLASSICAL_FALLBACK` (`Classical Multi-Cue OpenCV`). Docs must explicitly disclose that MobileNetV3-Small is **not** trained or active in `v1.3.0`. |
| **VER-02** | **LOW** | `app/build.gradle.kts:26` vs `README.md` / prompt | Prompt states API 28 / `v1.1.0` (matches GitHub release `v1.1.0`). Local code is already **`v1.3.0` (`versionCode=4`, `minSdk=21`, 4 ABIs)**. | Reconcile all docs & release metadata clearly to `v1.3.0` while preserving `v1.0.0` & `v1.1.0` historical records. |

---

## 6. Build, Testing & ML Integration Status
- **Build & tests (prior verified workspace outputs in `TEST_RESULTS.md`; to be freshly re-run in Phase 7):**
  - Rust: `8/8` (`cargo test --release`), 4 Android `.so` ABIs built.
  - Kotlin JVM: `82/82` (`./gradlew testDebugUnitTest`).
  - Android 16 Emulator: `7/7` instrumented + `4/4` Visual QA.
  - Physical POCO X6 5G: `v1.1.0` validated; **`v1.3.0` physical re-validation pending** (no device currently connected via `adb`).
- **ML subsystem (`ml/`):**
  - Phase 2 dataset remediation completed (`CONDITIONAL GO` for synthetic-bootstrapped Colab GPU training only).
  - `19,485` retained unique images (`2,379` real ITW, `9,997` studio cutout, `5,609` synthetic PBR, `1,200` procedural cubes, `300` procedural hard negs; `0` real 4-corner labels, `0` real hard negs).
  - `13/13` Python ML unit tests passing locally (`pytest`); live TensorFlow checkpoint/export/eval smoke tests **pending in Google Colab T4 GPU**.
  - **Zero** trained `.tflite` weights exist yet; `app/src/main/assets/models/` does not exist.
  - **Git hygiene:** Keep `ml/raw_downloads/`, `ml/data/`, `ml/artifacts/backup_pre_remediation/`, `ml/dataset_manifest.csv` (`6.66 MB`), and `ml/checkpoints/` excluded from Git; commit only clean ML scripts, configs, notebook, tests, and docs (pending push approval).

---

## 7. Prioritized Execution Plan (Safe Local Phases → Approval Checkpoints)

| Phase | Action | Risk | Approval Needed? |
| :---: | :--- | :---: | :---: |
| **2** | Create `docs/` hierarchy + `CHANGELOG.md`, `CONTRIBUTING.md`, `CODE_OF_CONDUCT.md`, `SECURITY.md`, `.github/` templates & `dependabot.yml` (preserving existing root `.md` files!) | **LOW** | No (safe local) |
| **3** | Curate real `v1.3.0` screenshots into `screenshots/`, generate cohesive CubeGuide SVG banner + social preview logo, revamp `README.md` with working badges/links/mermaid architecture | **LOW** | No (safe local) |
| **4** | Add practical `.github/workflows/` (`android-ci.yml`, `rust-ci.yml`, `ml-ci.yml`, `docs-check.yml`, `release-draft.yml` manual-only, zero exposed secrets) | **MEDIUM** | No (local YAML) |
| **5** | Fix verified KDoc mismatch (`CubeFaceAnalyzer.kt:39`) + fix `app/build.gradle.kts` signing fallback safely (env/props only; no credentials rotated) — *report before changing signing behavior if any local build relies on fallback* | **MEDIUM** | Flagged cleanly |
| **6** | Update `.gitignore` to keep `ml/artifacts/` & raw `artifacts/` dumps out of Git, polish `ml/README.md` honesty wording | **LOW** | No (safe local) |
| **7** | Run fresh Rust tests, Kotlin JVM unit tests, Python ML tests, link check, secret scan, verify release APKs (`apksigner`, `zipalign`, SHA-256) | **LOW** | No (safe local) |
| **8** | Create dedicated branch `chore/repository-professional-revamp` with logical commits (never touch `main` or force-push) | **MEDIUM** | **YES before push** |
| **9** | Add root `LICENSE` (recommend **MIT** or **Apache-2.0**), update GitHub repo topics, push branch, and publish **`v1.3.0`** GitHub Release | **HIGH** | **YES — explicit approval required** |
