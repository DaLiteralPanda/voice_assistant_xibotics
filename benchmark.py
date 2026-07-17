"""
Benchmark each stage independently so you know WHERE your latency is going.
This is also your evidence for the "defend it technically" requirement —
run this, save the output, and you can explain exact numbers in an interview.

Usage: python benchmark.py <path_to_test.wav>
"""

import sys
import time
import soundfile as sf
from stt import Transcriber
from llm import LLMClient
from tts import Speaker

def main():
    if len(sys.argv) < 2:
        print("Usage: python benchmark.py <path_to_test_wav>")
        print("(Record a short 3-5s wav of yourself asking a question first)")
        sys.exit(1)

    wav_path = sys.argv[1]
    audio, sr = sf.read(wav_path)

    print("=" * 50)
    print("STAGE 1: STT (Whisper)")
    print("=" * 50)
    transcriber = Transcriber()
    text, stt_latency = transcriber.transcribe(audio, sr)
    print(f"Transcript: {text}")
    print(f"STT latency: {stt_latency:.3f}s\n")

    print("=" * 50)
    print("STAGE 2: LLM (Groq / local fallback)")
    print("=" * 50)
    llm_client = LLMClient()
    t0 = time.time()
    full_reply = ""
    ttft = None
    for chunk, total, first_token in llm_client.stream_response(text):
        if chunk == "__DONE__":
            llm_total = total
            ttft = first_token
            break
        full_reply += chunk
    print(f"Reply: {full_reply}")
    print(f"LLM time-to-first-token: {ttft:.3f}s")
    print(f"LLM total generation time: {llm_total:.3f}s\n")

    print("=" * 50)
    print("STAGE 3: TTS (Piper)")
    print("=" * 50)
    speaker = Speaker()
    t0 = time.time()
    audio_bytes = speaker.synthesize(full_reply)
    tts_latency = time.time() - t0
    print(f"TTS synthesis latency: {tts_latency:.3f}s\n")

    print("=" * 50)
    print("SUMMARY (naive, non-streamed, worst-case)")
    print("=" * 50)
    naive_total = stt_latency + llm_total + tts_latency
    print(f"STT:  {stt_latency:.3f}s")
    print(f"LLM:  {llm_total:.3f}s")
    print(f"TTS:  {tts_latency:.3f}s")
    print(f"TOTAL (sequential): {naive_total:.3f}s")
    print()
    print("NOTE: In main.py, we stream sentence-by-sentence, so PERCEIVED")
    print("latency (time until user hears the FIRST word) is closer to:")
    print(f"  STT + LLM time-to-first-token + TTS(first sentence)")
    print(f"  ~= {stt_latency:.3f}s + {ttft:.3f}s + (first sentence TTS, usually <0.3s)")


if __name__ == "__main__":
    main()
