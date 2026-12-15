# RVC Studio Termux backend

Install and start in Termux:

~~~sh
pkg update
pkg install python ffmpeg -y
mkdir -p ~/RVCStudio/{models,input,outputs,datasets}
cp server.py ~/RVCStudio/server.py
python ~/RVCStudio/server.py
~~~

Binds to 127.0.0.1:7860. Data is stored in ~/RVCStudio.

## API
- GET /health, /models, /outputs, /tasks, /tasks/{id}
- PUT /files/input/{filename} (raw bytes)
- PUT /files/models/{filename} (raw .pth or optional same-stem .index bytes)
- PUT /files/datasets/{filename} (raw bytes)
- POST /convert: {"input":"song.wav","model":"voice","pitch":0}
- POST /separate: {"input":"song.wav","model":"htdemucs"}
- POST /train: {"dataset":"dataset-folder","name":"voice","epochs":200}
- POST /tools: {"input":"song.wav","format":"wav","start":0,"duration":30,"gain":0}
- POST /batch: {"model":"voice","pitch":0,"items":[{"input":"a.wav"}]}

Task requests return a task ID; poll GET /tasks/{id}.

## Neural engine status
This service implements the local API, upload/storage, task queue, model pairing, Demucs invocation and FFmpeg operations. RVC neural inference and training need a compatible ARM64 runtime. Configure:
- RVC_INFER_COMMAND: executable accepting --input PATH --model PATH --pitch N --output PATH and optional --index PATH.
- RVC_TRAIN_COMMAND: executable accepting --dataset DIR --name NAME --epochs N.
- DEMUCS_COMMAND: defaults to python -m demucs.
- FFMPEG_COMMAND: defaults to ffmpeg.

The service uses argument arrays, not a shell. Do not configure an untrusted command. /health reports whether inference/training commands are configured; it does not claim that a model engine is present just because the API is online.

APK integration requirement: Android app-private paths are not visible to Termux. The APK must PUT the imported file bytes to /files/{input|models|datasets}/{filename}, then send the returned basename in task JSON.
