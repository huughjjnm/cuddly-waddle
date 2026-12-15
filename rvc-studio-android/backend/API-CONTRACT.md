# Local backend API contract

Bind the local service to 127.0.0.1 only.

- GET /health
- GET /models
- POST /convert JSON: {"input":"/path/audio.wav","model":"voice.pth","pitch":0}
- POST /separate JSON: {"input":"/path/audio.wav"}
- GET /tasks/{id}

The APK alpha currently calls /health, /convert and /separate. It does not yet include a concrete RVC server or task polling. The backend must validate all paths and model names, provide task IDs and return clear errors.

RVC inference is not a standard Android service. A compatible ARM64 Python/PyTorch runtime, dependencies, codecs and models must be validated on the target tablet before claiming offline conversion works.
