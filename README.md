Voice Authentication Model
A lightweight, ONNX‑based speaker verification system that extracts speaker embeddings from audio files and compares them using cosine similarity.
This project supports .wav, .mp3, and .m4a (via pydub + ffmpeg) and runs fully offline.

🚀 Features

✔️ ONNX Runtime inference (fast CPU inference)
✔️ Robust audio loading
✔️ Automatic resampling → 16 kHz
✔️ .m4a support via pydub + FFmpeg
✔️ Embedding extraction + cosine similarity scoring
✔️ Easy threshold‑based authentication
✔️ Clean project structure and environment variables


📁 Project Structure
voice_authentication_model/
│
├── models/
│   └── speaker_embedding.onnx
│
├── audio/
│   ├── enroll_user.wav
│   └── test_user.wav
│
├── scripts/
│   ├── test_voice_auth.py
│   └── audio_authenticator.py
│
├── tools/
│   └── ffmpeg/     # optional, if included locally
│
├── .env
├── pyproject.toml
└── README.md


⚙️ Installation
1. Create & activate virtual environment
Windows (PowerShell)
PowerShellpython -m venv .venv.\.venv\Scripts\Activate.ps1Show more lines
Git Bash (POSIX venv)
Shellsource .venv/bin/activateShow more lines
Or simply call the Python binary directly:
Shell./.venv/bin/python --versionShow more lines

2. Install dependencies
Shellpip install -e .Show more lines
Your pyproject.toml handles all dependency installation.

🔧 Environment Variables (.env)
Your script reads file paths + threshold from .env:
MODEL_PATH=models/speaker_embedding.onnx
ENROLL_AUDIO=audio/enroll_user.wav
VERIFY_AUDIO=audio/test_user.wav
THRESHOLD=0.75

All paths are relative to the project root.

🔊 Audio Format Support
✔ .wav — Preferred
✔ .mp3 — Handled through librosa
✔ .m4a — Supported via pydub + FFmpeg
If using .m4a, ensure FFmpeg is installed:
Windows (PowerShell)
PowerShellwinget install Gyan.FFmpegShow more lines
Or download manually from:
https://www.gyan.dev/ffmpeg/builds/

▶️ Run the Voice Authentication Test
From the project root:
Shell./.venv/bin/python scripts/test_voice_auth.py``Show more lines
or (Windows):
PowerShell.\.venv\Scripts\python.exe scripts/test_voice_auth.pyShow more lines

🧠 How It Works

Enrollment audio → generate embedding
Verification audio → generate embedding
Cosine similarity computed between both embeddings
If score ≥ threshold → Authenticated

Example output:
=== Voice Authentication Test ===

Model:      models/speaker_embedding.onnx
Enroll:     audio/enroll_user.wav
Verify:     audio/test_user.wav

Loading enrollment audio…
Loading verification audio…

Computing similarity…
Cosine Similarity: 0.8421

AUTHENTICATED (≥ 0.75)


🛑 Troubleshooting
❌ FileNotFoundError: ONNX model file not found
Check:

.env uses a relative path (not absolute)
File exists under models/

❌ Could not read .m4a
Install FFmpeg:
Shellffmpeg -versionShow more lines
❌ Librosa/pydub import errors
Reinstall dependencies:
Shellpip install -e .``Show more lines
❌ Pylance: Import “xxx” could not be resolved
Ensure VS Code interpreter points to your .venv:
Ctrl + Shift + P → Python: Select Interpreter

Choose:
<project>/.venv/bin/python   (Git Bash)
<project>/.venv/Scripts/python.exe  (Windows)


🙌 Acknowledgements

ONNX Runtime
Librosa
Pydub
NumPy
FFmpeg