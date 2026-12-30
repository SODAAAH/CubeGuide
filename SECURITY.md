# Security Policy

CubeGuide is an offline-first Android app with **zero `INTERNET` permission**. Even so, native code (Rust + JNI + OpenCV), camera handling, local SQLite storage, release signing, and ML export scripts all deserve careful security review.

## Supported Versions

| Version | Supported | Notes |
| :--- | :---: | :--- |
| `1.3.x` | Pending release | Local audited build (`minSdk 21`, 4 ABIs) |
| `1.1.x` | Security fixes only | Current published GitHub release (`minSdk 28`, `arm64-v8a`) |
| `1.0.x` | No | Historical release — upgrade recommended |

## Reporting a Vulnerability

**Do not open a public GitHub issue for security vulnerabilities.**

Use GitHub's private reporting channel instead:
1. Open the repository **Security** tab at `https://github.com/SODAAAH/CubeGuide/security`.
2. Select **Report a vulnerability** (if Private Vulnerability Reporting is enabled on the repository).
3. If the button is not yet enabled, open a brief public issue saying *"Security contact request — no details posted"* asking `@SODAAAH` to enable private reporting or provide a direct channel.

## What to Include

- Affected version / commit SHA and ABI (`arm64-v8a`, `armeabi-v7a`, `x86_64`, `x86`).
- Affected component (Kotlin UI, JNI/Rust solver, OpenCV analyzer, build/signing script, or `ml/` pipeline).
- Minimal reproduction steps or proof of concept.
- Potential impact (crash/memory corruption, malicious model/APK supply chain, data exposure, etc.).

## Disclosure Expectations

- Expect an initial acknowledgment as soon as the maintainer reviews the report.
- Please allow reasonable time to reproduce, fix, verify with tests, and publish a patched release before public disclosure.
- Never upload signing keys, personal photos, or API secrets in bug reports or pull requests.

## Security Notes for Contributors

- Release keystores (`*.jks`, `*.keystore`), `keystore.properties`, and API tokens (e.g., `ROBOFLOW_API_KEY`) must stay strictly out of Git.
- Verify downloaded release APKs against the published **SHA-256** checksum on the GitHub Releases page before installing.
- See [REPOSITORY_AUDIT.md](REPOSITORY_AUDIT.md) for current security findings (`SEC-01` fallback literals removed at `HEAD`; historical commit `871c539` disclosure retained).
