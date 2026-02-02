import os
import sys
import time
from pathlib import Path

import numpy as np
import librosa
from dotenv import load_dotenv
from pydub import AudioSegment

FFMPEG_DIR = Path(__file__).resolve().parents[1] / "tools" / "ffmpeg"

load_dotenv()

ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / os.getenv("MODEL_PATH")
ENROLL_AUDIO = ROOT / os.getenv("ENROLL_AUDIO")
VERIFY_AUDIO = ROOT / os.getenv("VERIFY_AUDIO")
THRESHOLD = float(os.getenv("THRESHOLD", 0.75))

# Ensure project root is importable
sys.path.insert(0, str(ROOT))

from audio_authenticator import AudioAuthenticator


def read_m4a_as_float32(path: Path, target_sr: int = 16000) -> np.ndarray:
    audio = AudioSegment.from_file(path, format="m4a")

    # Force mono + target sample rate
    audio = audio.set_channels(1).set_frame_rate(target_sr)

    # Convert to numpy
    samples = np.array(audio.get_array_of_samples(), dtype=np.float32)

    # Normalize to [-1, 1]
    max_val = np.iinfo(audio.array_type).max
    samples /= max_val

    return samples


def load_audio(path: Path):
    """Load audio, convert to mono, resample to 16k."""
    if not path.exists():
        raise FileNotFoundError(f"Audio file not found: {path}")
    
    
    if path.suffix.lower() == ".m4a":
        return read_m4a_as_float32(path)
    
    # Fallback for wav/mp3/etc
    audio, sr = librosa.load(path, sr=None, mono=False)

    if audio.ndim > 1:
        audio = librosa.to_mono(audio)

    if sr != 16000:
        audio = librosa.resample(audio, orig_sr=sr, target_sr=16000)

    return audio.astype(np.float32)


def main():
    print("\n=== Voice Authentication Test ===\n")

    print(f"Model:      {MODEL_PATH}")
    print(f"Enroll:     {ENROLL_AUDIO}")
    print(f"Verify:     {VERIFY_AUDIO}\n")

    authenticator = AudioAuthenticator(MODEL_PATH)

    start = time.time()

    print("Loading enrollment audio…")
    enroll_audio = load_audio(ENROLL_AUDIO)
    enroll_emb = authenticator.get_embedding(enroll_audio)

    print("Loading verification audio…")
    verify_audio = load_audio(VERIFY_AUDIO)
    verify_emb = authenticator.get_embedding(verify_audio)

    print("\nComputing similarity…")
    score = authenticator.cosine_similarity(enroll_emb, verify_emb)
    print(f"Cosine Similarity: {score:.4f}")

    duration = time.time() - start
    print(f"Authentication completed in {duration:.3f}s")

    if score >= THRESHOLD:
        print(f"\n AUTHENTICATED (≥ {THRESHOLD})")
    else:
        print(f"\n NOT AUTHENTICATED (< {THRESHOLD})")

    print("\n================================\n")


if __name__ == "__main__":
    main()
