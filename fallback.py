"""
Fallback engagement handler.

Assignment requirement (verbatim):
"In situations where the primary response cannot be generated immediately
(e.g., processing delays or service interruptions), the assistant should
intelligently handle the interaction by keeping the user engaged rather
than leaving them waiting... without displaying generic error messages or
abruptly ending the conversation."

Design:
- We pre-generate a small set of short, natural filler phrases as WAV files
  using Piper AT STARTUP (not at runtime — synthesizing a filler live would
  defeat the purpose, since the goal is to cover for LLM latency, not add more).
- If FALLBACK_TRIGGER_SECONDS elapses with no LLM token yet, we play a random
  filler while the LLM keeps generating in the background.
- Fillers are context-neutral ("Let me think about that for a second...",
  "Good question, one moment...") so they never sound like an error.
"""

import os
import random
import wave
import numpy as np
import sounddevice as sd
import config
from tts import Speaker

FILLERS = [
    "Hmm, let me think about that for a second.",
    "Good question, one moment.",
    "Let me pull that together for you.",
    "Just a second, thinking it through.",
    "Okay, give me a moment on that.",
]


def pregenerate_fillers():
    """Run once at startup to create filler WAV files, so playback at
    runtime is instant (no synthesis delay)."""
    os.makedirs(config.FALLBACK_AUDIO_DIR, exist_ok=True)
    speaker = Speaker()
    for i, phrase in enumerate(FILLERS):
        out_path = os.path.join(config.FALLBACK_AUDIO_DIR, f"filler_{i}.wav")
        if os.path.exists(out_path):
            continue
        audio_bytes = speaker.synthesize(phrase)
        if audio_bytes is None:
            continue
        with wave.open(out_path, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)  # 16-bit
            wf.setframerate(22050)
            wf.writeframes(audio_bytes)
        print(f"[Fallback] Pre-generated: {out_path}")


def play_random_filler():
    files = [f for f in os.listdir(config.FALLBACK_AUDIO_DIR) if f.endswith(".wav")]
    if not files:
        return
    path = os.path.join(config.FALLBACK_AUDIO_DIR, random.choice(files))
    with wave.open(path, "rb") as wf:
        audio_np = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16)
        sd.play(audio_np, samplerate=wf.getframerate(), blocking=True)


if __name__ == "__main__":
    pregenerate_fillers()
    print("Playing a random filler...")
    play_random_filler()
