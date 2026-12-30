"""Speech-to-text with Groq Whisper (free plan). Text-to-speech with a Piper voice on your computer."""
import io, os, tarfile, urllib.request, wave
from functools import lru_cache
from pathlib import Path
import numpy as np
import sherpa_onnx
from groq import Groq

MODELS = Path(__file__).parent / "models"
VOICE = MODELS / "vits-piper-en_US-amy-low"
VOICE_URL = ("https://github.com/k2-fsa/sherpa-onnx/releases/download/tts-models/"
             "vits-piper-en_US-amy-low.tar.bz2")

def speech_to_text(audio: bytes) -> tuple[str, bool]:
    """Returns (text, is_clear). Unclear audio is not guessed at."""
    client = Groq(max_retries=3, timeout=20)          # retries with backoff on 429 and server errors
    result = client.audio.transcriptions.create(
        file=("speech.wav", audio), model=os.getenv("GROQ_STT_MODEL", "whisper-large-v3-turbo"),
        language="en", temperature=0, response_format="verbose_json")
    text = result.text.strip()
    segments = getattr(result, "segments", None) or []
    unclear = any(s["no_speech_prob"] > 0.6 or s["avg_logprob"] < -1.0 for s in segments)
    return text, bool(text) and not unclear

@lru_cache
def load_voice():
    if not VOICE.exists():                            # first run only, about 60 MB
        MODELS.mkdir(exist_ok=True)
        archive, _ = urllib.request.urlretrieve(VOICE_URL)
        with tarfile.open(archive, "r:bz2") as tar:
            tar.extractall(MODELS, filter="data")
    return sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(model=sherpa_onnx.OfflineTtsModelConfig(
        vits=sherpa_onnx.OfflineTtsVitsModelConfig(model=str(VOICE / "en_US-amy-low.onnx"),
            tokens=str(VOICE / "tokens.txt"), data_dir=str(VOICE / "espeak-ng-data")))))

def text_to_speech(text: str) -> bytes:
    """Returns WAV bytes."""
    audio = load_voice().generate(text)
    pcm = (np.clip(np.asarray(audio.samples), -1, 1) * 32767).astype(np.int16)
    out = io.BytesIO()
    with wave.open(out, "wb") as w:
        w.setnchannels(1); w.setsampwidth(2); w.setframerate(audio.sample_rate)
        w.writeframes(pcm.tobytes())
    return out.getvalue()
