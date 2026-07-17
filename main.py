"""
Main loop: mic -> VAD -> Whisper -> LLM (streamed) -> Piper (streamed) -> speaker

Run: python main.py
Press Ctrl+C to exit.
"""

import time
import threading
import numpy as np
import sounddevice as sd
import collections

import config
from stt import Transcriber
from llm import LLMClient
from tts import Speaker, SentenceBuffer
from fallback import play_random_filler, pregenerate_fillers
import os

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)


def frame_is_speech(frame_int16, threshold=None):
    """
    Simple energy-based VAD: RMS of the frame vs a threshold. Replaces
    webrtcvad, which has no prebuilt wheels for newer Python versions and
    requires a C compiler to build from source.

    Less robust than WebRTC's VAD in noisy environments, but reliable for a
    single-speaker, near-mic conversational assistant, has zero extra
    dependencies, and is fully transparent/tunable — easier to explain and
    defend than a black-box library.
    """
    if threshold is None:
        threshold = config.VAD_RMS_THRESHOLD
    rms = np.sqrt(np.mean(frame_int16.astype(np.float32) ** 2))
    return rms > threshold


def record_until_silence():
    """
    Records from mic until sustained silence follows detected speech.
    Returns a float32 numpy array (mono, 16kHz) ready for Whisper.
    """
    print("\n[Listening...]")
    ring_buffer = collections.deque(maxlen=int(config.SILENCE_TIMEOUT_MS / FRAME_MS))
    voiced_frames = []
    triggered = False

    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                         blocksize=FRAME_SIZE) as stream:
        while True:
            frame, _ = stream.read(FRAME_SIZE)
            is_speech = frame_is_speech(frame)

            if not triggered:
                ring_buffer.append((frame, is_speech))
                num_voiced = len([f for f, s in ring_buffer if s])
                if num_voiced > 0.5 * ring_buffer.maxlen:
                    triggered = True
                    voiced_frames.extend([f for f, s in ring_buffer])
                    ring_buffer.clear()
            else:
                voiced_frames.append(frame)
                ring_buffer.append((frame, is_speech))
                num_unvoiced = len([f for f, s in ring_buffer if not s])
                if num_unvoiced > 0.9 * ring_buffer.maxlen:
                    break

    audio = np.concatenate(voiced_frames).flatten().astype(np.float32) / 32768.0
    return audio


def handle_turn(transcriber, llm_client, speaker):
    audio = record_until_silence()

    if len(audio) < SAMPLE_RATE * 0.3:  # too short, probably noise
        return

    text, stt_latency = transcriber.transcribe(audio, SAMPLE_RATE)
    if not text:
        return
    print(f"[You said]: {text}  ({stt_latency:.2f}s)")

    turn_start = time.time()
    filler_played = threading.Event()
    first_chunk_received = threading.Event()

    def filler_watchdog():
        """If no LLM chunk arrives within the trigger window, play a filler."""
        time.sleep(config.FALLBACK_TRIGGER_SECONDS)
        if not first_chunk_received.is_set():
            print("[Fallback] LLM slow — playing filler to keep user engaged.")
            play_random_filler()
            filler_played.set()

    watchdog_thread = threading.Thread(target=filler_watchdog, daemon=True)
    watchdog_thread.start()

    sentence_buffer = SentenceBuffer()
    full_reply = ""
    print("[Assistant]: ", end="", flush=True)

    for chunk, total_latency, ttft in llm_client.stream_response(text):
        if chunk == "__DONE__":
            for sentence in sentence_buffer.flush():
                speaker.speak(sentence)
            break

        if not first_chunk_received.is_set():
            first_chunk_received.set()

        print(chunk, end="", flush=True)
        full_reply += chunk
        for sentence in sentence_buffer.add(chunk):
            speaker.speak(sentence)

    total_turn_latency = time.time() - turn_start
    print(f"\n[Turn latency: {total_turn_latency:.2f}s | "
          f"Target: {config.TARGET_TOTAL_LATENCY_SECONDS}s]")


def main():
    print("=== Voice Assistant Starting ===")
    print("Pre-generating fallback filler audio (one-time)...")
    pregenerate_fillers()

    print("Loading models...")
    transcriber = Transcriber()
    llm_client = LLMClient()
    speaker = Speaker()

    print("\nReady! Speak into your microphone. Press Ctrl+C to quit.\n")

    try:
        while True:
            handle_turn(transcriber, llm_client, speaker)
    except KeyboardInterrupt:
        print("\n\nShutting down. Goodbye!")


if __name__ == "__main__":
    main()
