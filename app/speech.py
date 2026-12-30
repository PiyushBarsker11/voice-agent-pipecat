"""Local streaming STT (Zipformer) and TTS (Piper VITS) via sherpa-onnx, CPU only."""
from pathlib import Path
import os
import numpy as np
import sherpa_onnx

MODELS = Path(os.getenv("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
STT_DIR = MODELS / "sherpa-onnx-streaming-zipformer-en-2023-06-26"
TTS_DIR = MODELS / "vits-piper-en_US-amy-low"

class Speech:
    def __init__(self, silence=None):
        silence = silence or float(os.getenv("ENDPOINT_SILENCE", "0.6"))
        d = STT_DIR
        self.stt = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(d / "tokens.txt"),
            encoder=str(d / "encoder-epoch-99-avg-1-chunk-16-left-128.int8.onnx"),
            decoder=str(d / "decoder-epoch-99-avg-1-chunk-16-left-128.onnx"),
            joiner=str(d / "joiner-epoch-99-avg-1-chunk-16-left-128.int8.onnx"),
            num_threads=1, sample_rate=16000, feature_dim=80,
            enable_endpoint_detection=True, rule1_min_trailing_silence=2.4,
            rule2_min_trailing_silence=silence, rule3_min_utterance_length=20)
        t = TTS_DIR
        self.tts = sherpa_onnx.OfflineTts(sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=str(t / "en_US-amy-low.onnx"), tokens=str(t / "tokens.txt"),
                    data_dir=str(t / "espeak-ng-data")),
                num_threads=1)))

    def stream(self):
        return self.stt.create_stream()

    def feed(self, stream, pcm16: bytes):
        """Feed one audio frame. Returns (partial_text, is_end_of_utterance)."""
        samples = np.frombuffer(pcm16, dtype=np.int16).astype(np.float32) / 32768
        stream.accept_waveform(16000, samples)
        while self.stt.is_ready(stream):
            self.stt.decode_stream(stream)
        text = self.stt.get_result(stream).strip().lower()
        end = self.stt.is_endpoint(stream)
        if end:
            self.stt.reset(stream)
        return text, end

    def synth(self, sentence: str):
        audio = self.tts.generate(sentence, speed=1.0)
        pcm = (np.clip(np.asarray(audio.samples), -1, 1) * 32767).astype(np.int16)
        return pcm.tobytes(), audio.sample_rate
