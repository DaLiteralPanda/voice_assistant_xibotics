"""
Text-to-Speech using Piper.

Why Piper:
- Fully offline, CPU-only, very fast (real-time factor << 1 even on modest CPUs)
- Natural-sounding voices, small model files (~60MB)
- No GPU needed at all, so it doesn't compete with anything for your 2GB VRAM

Sentence-chunk streaming strategy:
We don't wait for the LLM's full response. As soon as a sentence boundary
arrives from the LLM stream, we synthesize + play THAT sentence while the
LLM keeps generating the next one. This is the main trick that gets us
under the 2-second perceived-latency target.
"""

import re
import subprocess
import sounddevice as sd
import numpy as np
import wave
import io
import config

SENTENCE_END_RE = re.compile(r'(?<=[.!?])\s+')


class SentenceBuffer:
    """Accumulates streamed text and yields complete sentences."""
    def __init__(self):
        self.buffer = ""

    def add(self, chunk):
        self.buffer += chunk
        sentences = SENTENCE_END_RE.split(self.buffer)
        if len(sentences) > 1:
            complete = sentences[:-1]
            self.buffer = sentences[-1]
            return complete
        return []

    def flush(self):
        remaining = self.buffer.strip()
        self.buffer = ""
        return [remaining] if remaining else []


class Speaker:
    def __init__(self):
        self.model_path = config.PIPER_VOICE_MODEL
        self.config_path = config.PIPER_VOICE_CONFIG

    def synthesize(self, text):
        """
        Runs piper as a subprocess, returns raw PCM audio bytes.
        Using the CLI binary is simpler and more reliable than the python
        bindings across different piper-tts versions.
        """
        if not text.strip():
            return None
        cmd = [
            "piper",
            "--model", self.model_path,
            "--config", self.config_path,
            "--output-raw",
        ]
        result = subprocess.run(
            cmd, input=text.encode("utf-8"),
            stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        if result.returncode != 0:
            print(f"[TTS] Piper error: {result.stderr.decode()}")
            return None
        return result.stdout  # raw 16-bit PCM, 22050Hz mono (piper default)

    def speak(self, text, sample_rate=22050):
        audio_bytes = self.synthesize(text)
        if audio_bytes is None:
            return
        audio_np = np.frombuffer(audio_bytes, dtype=np.int16)
        sd.play(audio_np, samplerate=sample_rate, blocking=True)


if __name__ == "__main__":
    speaker = Speaker()
    print("Speaking test sentence...")
    speaker.speak("Hello! This is a test of the Piper text to speech system.")
