"""
LLM response generation with streaming.

Design decision: Groq as primary provider.
- The assignment explicitly allows "online if offline not feasible."
- On 2GB VRAM, a locally-hosted model fast enough for sub-2s conversational
  latency is not realistic (even a 1B model in Q4 struggles for consistent
  <1s time-to-first-token on CPU-only inference).
- Groq's LPU inference is extremely fast (often <300ms time-to-first-token),
  which is what makes the 2-second end-to-end target achievable at all.
- We stream tokens so TTS can start speaking before the full reply is generated.

Local fallback (llama.cpp via llama-cpp-python) is included and used
automatically if there's no internet or no API key, so the offline
requirement is still satisfied in principle, just at higher latency.
"""

import os
import time
from dotenv import load_dotenv
import config

load_dotenv()


class LLMClient:
    def __init__(self):
        self.groq_client = None
        self.local_llm = None
        self._init_groq()

    def _init_groq(self):
        api_key = os.getenv(config.GROQ_API_KEY_ENV)
        if not api_key:
            print("[LLM] No GROQ_API_KEY found in .env — will use local fallback only.")
            return
        try:
            from groq import Groq
            self.groq_client = Groq(api_key=api_key)
            print("[LLM] Groq client ready.")
        except Exception as e:
            print(f"[LLM] Groq init failed: {e}")

    def _init_local(self):
        """Lazy-load local model only if needed (saves startup time/memory)."""
        if self.local_llm is not None:
            return
        try:
            from llama_cpp import Llama
            print("[LLM] Loading local fallback model (llama.cpp)...")
            self.local_llm = Llama(
                model_path=config.LOCAL_LLM_MODEL_PATH,
                n_ctx=config.LOCAL_LLM_CTX,
                n_threads=os.cpu_count(),
                verbose=False,
            )
            print("[LLM] Local model loaded.")
        except Exception as e:
            print(f"[LLM] Local model load failed: {e}")
            self.local_llm = False  # mark as unavailable

    def stream_response(self, user_text, history=None):
        """
        Yields text chunks as they arrive. Also yields a final
        ('__DONE__', total_latency, time_to_first_token) tuple at the end.

        Tries Groq first; falls back to local model on any failure.
        """
        base_messages = []
        if history:
            base_messages.extend(history)
        base_messages.append({"role": "user", "content": user_text})

        if self.groq_client:
            try:
                groq_messages = [{"role": "system", "content": config.SYSTEM_PROMPT}] + base_messages
                yield from self._stream_groq(groq_messages)
                return
            except Exception as e:
                print(f"[LLM] Groq call failed ({e}), falling back to local model.")

        self._init_local()
        if self.local_llm:
            local_system = config.SYSTEM_PROMPT + config.LOCAL_LLM_SYSTEM_SUFFIX
            local_messages = [{"role": "system", "content": local_system}] + base_messages
            yield from self._stream_local(local_messages)
        else:
            yield ("Sorry, I'm having trouble thinking right now.", None, None)
            yield ("__DONE__", None, None)

    def _stream_groq(self, messages):
        t0 = time.time()
        first_token_time = None
        stream = self.groq_client.chat.completions.create(
            model=config.GROQ_MODEL,
            messages=messages,
            max_tokens=config.MAX_RESPONSE_TOKENS,
            stream=True,
        )
        for chunk in stream:
            delta = chunk.choices[0].delta.content
            if delta:
                if first_token_time is None:
                    first_token_time = time.time() - t0
                yield (delta, None, None)
        total_latency = time.time() - t0
        yield ("__DONE__", total_latency, first_token_time)

    def _stream_local(self, messages):
        t0 = time.time()
        first_token_time = None
        stream = self.local_llm.create_chat_completion(
            messages=messages,
            max_tokens=config.MAX_RESPONSE_TOKENS,
            stream=True,
        )
        for chunk in stream:
            delta = chunk["choices"][0]["delta"].get("content")
            if delta:
                if first_token_time is None:
                    first_token_time = time.time() - t0
                yield (delta, None, None)
        total_latency = time.time() - t0
        yield ("__DONE__", total_latency, first_token_time)


if __name__ == "__main__":
    client = LLMClient()
    print("Streaming response test:\n")
    for chunk, total, ttft in client.stream_response("What's a good way to learn DSA?"):
        if chunk == "__DONE__":
            print(f"\n\n[Total latency: {total:.2f}s, Time-to-first-token: {ttft:.2f}s]")
        else:
            print(chunk, end="", flush=True)
