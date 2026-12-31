# Installation Guide

## Which File Should I Download?

Download the latest signed **`v1.4.0`** APK from the [GitHub Releases](https://github.com/SODAAAH/CubeGuide/releases/latest) page:

| File | Best For | Size |
| :--- | :--- | :---: |
| **`app-arm64-v8a-release.apk`** *(Recommended)* | Most modern 64-bit Android phones (2017+) | `37.37 MB` |
| `app-armeabi-v7a-release.apk` | Older 32-bit ARM Android phones | `34.57 MB` |
| `app-universal-release.apk` | Any Android phone, tablet, or emulator if unsure | `127.99 MB` |

## Requirements
- **Android version:** Android 5.0 (`API 21`) through Android 16 (`API 36`)
- **Graphics:** OpenGL ES 2.0+ (OpenGL ES 3.0+ enhanced shaders turn on automatically when supported)
- **Camera:** Rear camera for live cube scanning *(optional — both the **3D Cube Simulator** and manual input work without a camera)*
- **Internet:** Not required (100% offline, zero `INTERNET` permission)

## How to Install on Android
1. Download the APK that matches your phone (choose `app-arm64-v8a-release.apk` for almost all modern phones).
2. *(Optional)* Verify the SHA-256 checksum against the [release notes](https://github.com/SODAAAH/CubeGuide/releases/latest):
   - **Windows PowerShell:** `Get-FileHash .\app-arm64-v8a-release.apk -Algorithm SHA256`
   - **macOS / Linux:** `sha256sum app-arm64-v8a-release.apk`
3. Tap the downloaded `.apk` file and allow **Install unknown apps** for your browser or file manager if Android asks.
4. Open **CubeGuide** — tap **Start Scanning** to solve a real cube, or tap **3D Cube Simulator** to practice right away.
