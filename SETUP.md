# Setup Guide — Run this on your Kubuntu machine

## 1. System dependencies

```bash
sudo apt update
sudo apt install -y python3-venv python3-pip portaudio19-dev ffmpeg
```

`portaudio19-dev` is required for `sounddevice` to talk to your mic/speakers.

## 2. Python environment

```bash
cd voice_assistant
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

## 3. Install Piper (TTS)

Piper ships as a standalone binary — easiest path:

```bash
mkdir -p models
cd models

# Download piper binary (Linux x86_64)
wget https://github.com/rhasspy/piper/releases/download/2023.11.14-2/piper_linux_x86_64.tar.gz
tar -xzf piper_linux_x86_64.tar.gz
sudo ln -s $(pwd)/piper/piper /usr/local/bin/piper   # make it available as `piper` command

# Download a voice model (lessac medium = good quality/speed balance)
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/medium/en_US-lessac-medium.onnx.json

cd ..
```

Test it:
```bash
echo "Hello, this is a test." | piper --model models/en_US-lessac-medium.onnx --output_file test.wav
```

### Getting better voice quality out of Piper

Piper ships multiple quality tiers per voice: `x_low`, `low`, `medium`, `high`.
`medium` (used above) is a good speed/quality balance for real-time use.
If you want noticeably better voice quality and your CPU can keep up, swap
to the `high` tier of the same voice:

```bash
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/en_US-lessac-high.onnx
wget https://huggingface.co/rhasspy/piper-voices/resolve/main/en/en_US/lessac/high/en_US-lessac-high.onnx.json
```

Then update `PIPER_VOICE_MODEL`/`PIPER_VOICE_CONFIG` in `config.py`. Run
`benchmark.py` afterward — if TTS synthesis latency creeps too close to
your 2s budget, drop back to `medium`. There are also other voices (not
just `lessac`) at https://rhasspy.github.io/piper-samples/ worth sampling
for tone/accent preference.

(We're intentionally not using Qwen3-TTS here: it's a GPU-oriented voice
cloning model with no stable CPU/llama.cpp-style runtime yet — the
community C++ port is still experimental. Not worth the risk on a 1-2 day
deadline. Piper's `high` tier is the realistic ceiling for fast, reliable,
local CPU TTS right now.)

## 4. Get a free Groq API key

1. Go to https://console.groq.com
2. Sign up (free), create an API key
3. Create a `.env` file in the project root:
```
GROQ_API_KEY=your_key_here
```

Groq's free tier is generous and fast enough for this use case — this is your
"online" path since local inference on 2GB VRAM won't hit sub-2s reliably.

## 5. (Optional but recommended) Local LLM fallback

For true offline capability, download a small quantized model.

**Using Qwen3-0.6B** (smaller/faster than the Llama alternative, real GGUF
support, well-suited to CPU-only inference):

```bash
pip install llama-cpp-python --break-system-packages
mkdir -p models && cd models
wget https://huggingface.co/Qwen/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf -O qwen3-0.6b-q8_0.gguf
cd ..
```

Then update `config.py`:
```python
LOCAL_LLM_MODEL_PATH = "models/qwen3-0.6b-q8_0.gguf"
```

Note: Qwen3 models support a "thinking mode" that wraps reasoning in
`<think>...</think>` tags before the actual answer — this adds latency and
isn't useful for short spoken replies. Our `SYSTEM_PROMPT` in `config.py`
already asks for short replies; if you see `<think>` tags in output, add
`/no_think` to the end of the system prompt to disable it (Qwen3-specific
control token).

This is a ~500MB model (Q4_K_M) that runs on CPU alone. It will be SLOWER
than Groq (expect 2-6s for a full reply on your hardware) — that's honest
and expected. This is exactly why the fallback filler system exists: to
bridge that gap gracefully instead of leaving dead air.

## 6. Test each component individually

```bash
# Test STT — record yourself with any tool, save as test.wav, then:
python stt.py test.wav

# Test LLM
python llm.py

# Test TTS
python tts.py

# Test fallback fillers
python fallback.py

# Full benchmark (does all 3 stages + reports latency breakdown)
python benchmark.py test.wav
```

## 6.5 Calibrate the VAD threshold (important — do this before step 7)

We use a simple energy-based (RMS) voice detector instead of `webrtcvad`,
since `webrtcvad` has no prebuilt wheels for newer Python versions. It needs
a threshold tuned to your mic and room noise:

```python
# quick_calibrate.py — run this, stay silent for 2s, then speak normally
import sounddevice as sd
import numpy as np

def rms(frame):
    return np.sqrt(np.mean(frame.astype(np.float32) ** 2))

with sd.InputStream(samplerate=16000, channels=1, dtype='int16', blocksize=480) as stream:
    print("Stay quiet for 2 seconds...")
    for _ in range(66):
        frame, _ = stream.read(480)
        print(f"silence RMS: {rms(frame):.0f}")
    print("\nNow speak normally...")
    for _ in range(66):
        frame, _ = stream.read(480)
        print(f"speech RMS: {rms(frame):.0f}")
```

Set `VAD_RMS_THRESHOLD` in `config.py` to roughly halfway between your
typical silence RMS and typical speech RMS.

## 7. Run the full assistant

```bash
python main.py
```

Speak into your mic, wait for the assistant to respond. Ctrl+C to quit.

## Tuning if latency is too high

- Drop `WHISPER_MODEL_SIZE` in `config.py` from `base.en` to `tiny.en` (faster, less accurate)
- Lower `MAX_RESPONSE_TOKENS` (shorter replies = faster generation + TTS)
- Confirm you're actually using Groq, not falling back to local — check console
  output at startup for "[LLM] Groq client ready."
