# Local backend API contract

The Termux service binds to 127.0.0.1:7860 by default and stores its files under ~/RVCStudio (configurable with RVC_STUDIO_HOME). Android must upload file bytes; Android app-private absolute paths are not readable by Termux.

## Read
- GET /health — API status and engine capability flags
- GET /models — .pth models with optional same-stem .index pairing
- GET /catalog?q={query} — search Hugging Face model repositories
- POST /download-model JSON: {"repo_id":"author/repository","files":["voice.pth","voice.index"]} — download model files into the backend library
- GET /outputs — output file listing
- GET /tasks and GET /tasks/{id} — task queue/status/result
- GET /download/{relative-output-path} — download an output
- GET /model-files/{filename} — download a model file

## Upload
- PUT /files/input/{filename} — raw audio bytes
- PUT /files/models/{filename} — raw .pth or optional .index bytes
- PUT /files/datasets/{dataset}/{filename} — raw training audio bytes

## Tasks
- POST /convert JSON: {"input":"song.wav","model":"voice","pitch":0,"f0_method":"rmvpe","index_rate":0.75,"resample_sr":0,"rms_mix_rate":1.0,"protect":0.33}
- POST /separate JSON: {"input":"song.wav","model":"htdemucs"}
- POST /train JSON: {"dataset":"voice_dataset","name":"voice","epochs":200}
- POST /tools JSON: {"input":"song.wav","format":"wav","start":0,"duration":30,"gain":0}
- POST /batch JSON: {"model":"voice","pitch":0,"items":[{"input":"a.wav"},{"input":"b.wav"}]}

Task endpoints return HTTP 202 and a task ID. Poll GET /tasks/{id}. Completed task results contain output paths. Model deletion uses DELETE /models/{model-stem} and removes both the .pth and same-stem .index.

## Engine integration
Inference can use the official RVC project's infer/cli.py when RVC_PROJECT_ROOT points to a compatible installation and RVC_PYTHON selects its Python runtime. Otherwise RVC_INFER_COMMAND can point to an adapter accepting --input, --model, --pitch, --output and optional --index.

Training has a CPU-first adapter (rvc_train_adapter.py) for the official RVC v1/40k pipeline. It runs dataset slicing, PM F0 extraction, HuBERT features, model training, and FAISS index generation. It requires the official RVC project, its pretrained G/D weights, HuBERT assets, and compatible Python dependencies. The generated .pth and optional .index are copied back into the shared backend model directory.

Separation invokes Demucs through python -m demucs by default. Audio format conversion uses FFmpeg. Training is exposed as a task API but requires a compatible RVC_TRAIN_COMMAND adapter; the current app does not claim that training is operational until this runtime is supplied and validated.

The backend API/task layer is standard-library Python. PyTorch/RVC, Demucs and FFmpeg are external runtimes and must be installed separately. Android's current app stores a private local copy and uploads selected files to Termux when the backend is reachable.
