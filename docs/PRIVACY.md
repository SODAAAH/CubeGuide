# Privacy & Offline Architecture

CubeGuide is designed to work **100% offline** with no server backend.

## Permissions (`app/src/main/AndroidManifest.xml`)
- **`android.permission.CAMERA`** *(runtime permission)*: Used solely to preview the cube, detect sticker geometry/colors, and track cube pose during solving. Frames are processed transiently in memory and **never** saved to storage or transmitted.
- **`android.permission.VIBRATE`**: Optional haptic cues on scan capture and move transitions.
- **Zero `INTERNET` permission**: CubeGuide cannot make network requests, send analytics, show ads, or upload camera images.

## Local Storage & Backups
- **Solve history (`SolveHistoryDatabase`)**: Stored locally in SQLite on your device. Excluded from cloud Auto Backup in both `app/src/main/res/xml/backup_rules.xml` and `data_extraction_rules.xml` (`<exclude domain="database" path="." />`). You can clear history anytime from the History screen (with confirmation and Undo).
- **Preferences (`UserPreferencesRepository`)**: Stored locally via AndroidX DataStore (`datastore/`). Allowed on direct device-to-device transfer only.

## Accounts, Ads & Tracking
- Zero user accounts.
- Zero advertising SDKs.
- Zero crash/analytics telemetry SDKs.
- Zero cloud AI calls — even the planned Phase 2 MobileNetV3-Small model is designed strictly for offline on-device LiteRT inference.
