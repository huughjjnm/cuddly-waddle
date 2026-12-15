# RVC Studio for Android

Android Compose front end plus a Termux-hosted local backend. Project is isolated under this folder so the existing PocketPal LiteRT app remains untouched.

## Current implementation
- 12 navigable Compose pages.
- Local import of audio and RVC model files.
- A .pth file and same-stem optional .index are displayed and managed as one voice model.
- APK uploads imported audio, model and training files to the Termux backend.
- Python standard-library HTTP server with local task queue and task polling.
- Official RVC offline inference CLI integration when a compatible RVC Python runtime is configured.
- Demucs task integration, FFmpeg audio format conversion, batch conversion queue.
- Output listing and download from the backend.
- Model-pair deletion is synchronized between APK and backend.

## Runtime requirements and limits
- Termux backend setup: see backend/README-TERMUX.md.
- RVC inference requires the official RVC project and a Python environment with its dependencies. Android/Termux ARM64 PyTorch compatibility has not yet been validated on the target device.
- Demucs requires its Python package and a compatible PyTorch runtime.
- The training page uploads a dataset and submits the CPU-first official RVC v1/40k training adapter. It requires pretrained G/D weights, HuBERT assets, FAISS, and a compatible Python/PyTorch environment; Android/Termux ARM64 execution remains unverified.
- Hardware acceleration for the tablet is not yet implemented or verified.

## Build
The APK workflow is manual-only while source implementation continues. It can be run from GitHub Actions using workflow_dispatch when an APK build is explicitly requested.

Backend API contract: backend/API-CONTRACT.md.
