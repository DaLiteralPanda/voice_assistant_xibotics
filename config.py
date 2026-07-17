"""
Central config for the voice assistant.
Tune these values based on your machine's actual performance —
run benchmark.py first and adjust.
"""

# --- STT (Whisper) ---
WHISPER_MODEL_SIZE = "base.en"   # tiny.en is faster but less accurate; base.en is the sweet spot on CPU
WHISPER_DEVICE = "cpu"
WHISPER_COMPUTE_TYPE = "int8"    # int8 quantization = big speedup on CPU with small accuracy loss

# --- VAD (Voice Activity Detection, to know when user stopped talking) ---
# Simple energy-based (RMS) VAD — tune VAD_RMS_THRESHOLD to your mic/room.
# Print some RMS values from a quiet room and while speaking to calibrate;
# a typical starting point is 300-800 for a 16-bit PCM signal.
VAD_RMS_THRESHOLD = 3000
SILENCE_TIMEOUT_MS = 700         # how long to wait after silence before considering speech "done"

# --- LLM ---
# Primary: Groq (free tier, extremely fast inference, meets "online if offline infeasible")
LLM_PROVIDER = "groq"
GROQ_MODEL = "llama-3.1-8b-instant"   # fast + good enough for conversation
GROQ_API_KEY_ENV = "GROQ_API_KEY"      # set this in .env

# Fallback: local llama.cpp (fully offline, use if no internet / no API key)
# Qwen3-0.6B: small, fast, CPU-friendly, genuine GGUF support in llama.cpp
LOCAL_LLM_MODEL_PATH = "models/qwen3-0.6b-q8_0.gguf"
LOCAL_LLM_CTX = 2048

SYSTEM_PROMPT = (
    "You are a helpful, concise voice assistant. Keep replies SHORT — "
    "1-2 sentences, since this is spoken aloud. No markdown, no bullet points, "
    "no special characters. Speak naturally, like a real conversation."
)

# Qwen3 supports a "thinking mode" (<think>...</think> reasoning before the
# answer) that adds latency and isn't useful for short spoken replies.
# /no_think is a Qwen3-specific control token to disable it — only relevant
# to the local fallback model, so it's appended separately rather than
# baked into SYSTEM_PROMPT (which is also sent to Groq's Llama model, where
# /no_think means nothing and would just be confusing noise in the prompt).
LOCAL_LLM_SYSTEM_SUFFIX = " /no_think"

MAX_RESPONSE_TOKENS = 80   # keep short for latency + natural speech

# --- TTS (Piper) ---
PIPER_VOICE_MODEL = "models/en_US-lessac-medium.onnx"
PIPER_VOICE_CONFIG = "models/en_US-lessac-medium.onnx.json"

# --- Fallback / engagement audio (pre-generated, played if LLM is slow) ---
FALLBACK_AUDIO_DIR = "assets/fallback"
FALLBACK_TRIGGER_SECONDS = 1.2   # if no LLM response by this point, play filler

# --- Latency targets ---
TARGET_TOTAL_LATENCY_SECONDS = 2.0