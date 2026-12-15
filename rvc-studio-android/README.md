# RVC Studio for Android

Standalone Android Compose application project, isolated under this folder so the existing PocketPal LiteRT project remains untouched.

## Build
GitHub Actions workflow: `.github/workflows/build-rvc-studio-apk.yml`. It builds a debug APK using JDK 17, Android API 35 and Gradle 8.9. Download artifact `rvc-studio-debug-apk` from the Actions run.

## Implemented in alpha
- 12 navigable UI pages.
- Local import and private storage for audio and RVC .pth/.index files.
- Model listing/deletion, song selection, pitch control.
- Local backend health check and JSON request bridge for convert/separate.
- Batch input queue, output-library view, diagnostics and settings.

## Not yet implemented
- A working Android/Termux RVC inference backend.
- UVR/Demucs integration.
- RVC training pipeline.
- Built-in model downloader and batch worker.
- Dimensity 9400 acceleration.

The UI reports unavailable functions honestly. The APK does not currently bundle an RVC engine, and a successful APK build does not mean voice conversion is operational.

Default backend URL: `http://127.0.0.1:7860`. API contract is in `backend/API-CONTRACT.md`.
