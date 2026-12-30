# Installation Guide

## Which File Should I Download?

Download builds from the [GitHub Releases](https://github.com/SODAAAH/CubeGuide/releases) page.

| File | Target Devices | Notes |
| :--- | :--- | :--- |
| `app-arm64-v8a-release.apk` *(v1.3.0 candidate)* | Modern 64-bit Android phones (most phones since ~2017, including POCO X6 5G) | Smallest download (~11.5 MB) |
| `app-armeabi-v7a-release.apk` *(v1.3.0 candidate)* | Older 32-bit ARM Android phones | ~10.0 MB |
| `app-universal-release.apk` *(v1.3.0 candidate)* | Any ABI if unsure | ~59.1 MB (all 4 ABIs) |
| `CubeGuide-v1.1.0-arm64-release.apk` *(current public Latest)* | Android 9+ (`minSdk 28`), `arm64-v8a` | Historical published release (`27.85 MB`) |

## Requirements (`v1.3.0`)
- **Android version:** Android 5.0 (API 21) through Android 16 (API 36)
- **Graphics:** OpenGL ES 2.0+ (OpenGL ES 3.0+ enhanced shaders enabled automatically when supported)
- **Camera:** Rear camera for scanning and AR overlay *(optional — manual 3D setup works without a camera)*
- **Internet:** Not required (zero `INTERNET` permission)

## Installing on Android
1. Download the APK matching your phone's architecture.
2. *(Optional, recommended)* Verify the SHA-256 checksum matches the release notes:
   - **Windows PowerShell:** `Get-FileHash .\app-arm64-v8a-release.apk -Algorithm SHA256`
   - **macOS/Linux:** `sha256sum app-arm64-v8a-release.apk`
3. Open the downloaded `.apk` and allow **Install unknown apps** for your browser or file manager if prompted.
4. Launch **CubeGuide**, grant **Camera** permission when ready to scan, and tap **Start Scanning**.
