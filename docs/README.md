# CubeGuide Documentation

Start here to navigate CubeGuide's user guides, architecture specs, engineering audits, and Phase 2 ML documentation.

## User Guides
- [Installation & Verification](INSTALLATION.md) — Choosing the right APK, checksum verification, and Android 5.0–16 requirements
- [Camera Scanner Guide](SCANNER.md) — Order-independent scanning, lighting tips, and anti-false-positive gates
- [AR & 3D Solving Guidance](AR_GUIDANCE.md) — One-step-at-a-time whole-cube rotations, face turns, and mistake recovery
- [Privacy & Offline Architecture](PRIVACY.md) — Permissions, backup exclusions, and zero-telemetry design
- [FAQ](FAQ.md) — Common beginner, camera, and compatibility questions

## Architecture & Engineering
- [System Architecture](ARCHITECTURE.md) — Module layout and key design choices (mirrors root [ARCHITECTURE.md](../ARCHITECTURE.md))
- [Solver Engine](SOLVER.md) — Rust `min2phase` integration, HTM modes, double replay verification, and optimality labeling
- [Performance & Adaptive Hardware](PERFORMANCE.md) — POCO X6 5G baseline, low-end tiering, thermal governor, and memory hygiene
- [Development Guide](DEVELOPMENT.md) — Local setup, Rust cross-compilation, and building from source
- [Testing & Verification](TESTING.md) — Automated suites vs emulator vs physical device testing boundaries
- [Roadmap](ROADMAP.md) — Completed milestones, Phase 2 ML status, and planned work

## Detailed Workspace Reports & Audits
- [Repository Audit](../REPOSITORY_AUDIT.md) — Local vs GitHub reconciliation, security findings, and tooling audit
- [Test Results](../TEST_RESULTS.md) — Exact `v1.3.0` test counts, emulator QA, and APK checksums
- [Compatibility Report](../COMPATIBILITY_REPORT.md) — API 21–36, 4-ABI, GLES 2.0/3.0 matrix
- [Recognition Quality Report](../RECOGNITION_QUALITY_REPORT.md) — 22-scenario CV benchmark and hybrid architecture status
- [Play Release Readiness](../PLAY_RELEASE_READINESS.md) — 16 KB ELF page-size audit and Google Play checklist
- [Known Limitations](../KNOWN_LIMITATIONS.md) — Honest physical-hardware and geometry limits
- [Third-Party Licenses](../THIRD_PARTY_LICENSES.md) — Permissive dependency inventory (`MIT` / `Apache-2.0`)
- [ML Pipeline Guide](../ml/README.md) — Phase 2 MobileNetV3-Small research, remediation audit, and Colab setup
