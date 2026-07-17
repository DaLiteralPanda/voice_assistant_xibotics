"""
Speech-to-Text using faster-whisper.

Why faster-whisper over openai-whisper:
- Uses CTranslate2 backend -> ~4x faster on CPU, lower memory
- Supports int8 quantization, critical for a 2GB VRAM / CPU-bound machine
- Same accuracy as original Whisper (it's a reimplementation, not a different model)
"""

import time
import numpy as np
from faster_whisper import WhisperModel
import config

WHISPER_SAMPLE_RATE = 16000


def prepare_audio(audio_np, sample_rate):
    """
    Ensures audio is mono float32 at 16kHz, which is what Whisper (and its
    internal Silero VAD) requires. Handles two common issues:
    - Stereo/multi-channel input (e.g. from a stereo mic) -> average to mono
    - Non-16kHz sample rate (e.g. 44100/48000 from typical recordings) -> resample
    """
    audio_np = np.asarray(audio_np, dtype=np.float32)

    # Collapse to mono if multi-channel. soundfile gives shape (samples, channels).
    if audio_np.ndim > 1:
        audio_np = audio_np.mean(axis=1)

    if sample_rate != WHISPER_SAMPLE_RATE:
        # Lightweight resample without extra deps (scipy is already a dependency).
        from scipy.signal import resample
        num_samples = int(len(audio_np) * WHISPER_SAMPLE_RATE / sample_rate)
        audio_np = resample(audio_np, num_samples).astype(np.float32)

    return audio_np


class Transcriber:
    def __init__(self):
        print(f"[STT] Loading Whisper model '{config.WHISPER_MODEL_SIZE}' "
              f"on {config.WHISPER_DEVICE} ({config.WHISPER_COMPUTE_TYPE})...")
        t0 = time.time()
        self.model = WhisperModel(
            config.WHISPER_MODEL_SIZE,
            device=config.WHISPER_DEVICE,
            compute_type=config.WHISPER_COMPUTE_TYPE,
        )
        print(f"[STT] Model loaded in {time.time() - t0:.2f}s")

    def transcribe(self, audio_np, sample_rate=16000):
        """
        audio_np: numpy array, any shape/sample rate — will be normalized
        to mono float32 at 16kHz before transcription.
        Returns: (text, latency_seconds)
        """
        audio_np = prepare_audio(audio_np, sample_rate)

        t0 = time.time()
        segments, info = self.model.transcribe(
            audio_np,
            language="en",
            beam_size=1,          # beam_size=1 (greedy) is much faster; accuracy hit is small for short utterances
            vad_filter=True,      # let whisper's internal VAD strip silence too
            condition_on_previous_text=False,  # avoids drift/hallucination on short clips, and is faster
        )
        text = " ".join(seg.text.strip() for seg in segments)
        latency = time.time() - t0
        return text.strip(), latency


if __name__ == "__main__":
    # Quick standalone test: transcribe a wav file
    import sys
    import soundfile as sf

    if len(sys.argv) < 2:
        print("Usage: python stt.py <path_to_wav>")
        sys.exit(1)

    audio, sr = sf.read(sys.argv[1])
    print(f"[STT] Loaded wav: shape={audio.shape}, sample_rate={sr}")
    transcriber = Transcriber()
    text, latency = transcriber.transcribe(audio, sr)
    print(f"Transcript: {text}")
    print(f"Latency: {latency:.2f}s")