"""
Quick mic calibration for VAD_RMS_THRESHOLD.

Records a silence sample and a speech sample, discards the initial
mic-stream warm-up transient (DC-offset pop / AGC settling — the first
few hundred ms after opening a stream are not representative of real
background noise), then prints percentile stats and a recommended
threshold to put in config.py.

Run this in the actual room/mic setup you'll demo in — noise floors
vary a lot by environment.
"""

import time
import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16000
FRAME_MS = 30
FRAME_SIZE = int(SAMPLE_RATE * FRAME_MS / 1000)

WARM_UP_SECONDS = 0.4          # discard this much audio right after stream open
SILENCE_RECORD_SECONDS = 2.0
SPEECH_RECORD_SECONDS = 2.0


def record_rms_values(duration_sec, label):
    n_frames = int(duration_sec * 1000 / FRAME_MS)
    warm_up_frames = int(WARM_UP_SECONDS * 1000 / FRAME_MS)

    rms_values = []
    with sd.InputStream(samplerate=SAMPLE_RATE, channels=1, dtype='int16',
                         blocksize=FRAME_SIZE) as stream:
        for i in range(n_frames + warm_up_frames):
            frame, _ = stream.read(FRAME_SIZE)
            rms = float(np.sqrt(np.mean(frame.astype(np.float64) ** 2)))
            if i < warm_up_frames:
                continue  # discard startup transient, don't print or use it
            rms_values.append(rms)
            print(f"{label} RMS: {rms:.0f}")

    return rms_values


def main():
    print("Stay quiet for 2 seconds...")
    time.sleep(0.3)
    silence_rms = record_rms_values(SILENCE_RECORD_SECONDS, "silence")

    print("\nNow speak normally...")
    time.sleep(0.3)
    speech_rms = record_rms_values(SPEECH_RECORD_SECONDS, "speech")

    silence_arr = np.array(silence_rms)
    speech_arr = np.array(speech_rms)

    silence_p50 = np.percentile(silence_arr, 50)
    silence_p95 = np.percentile(silence_arr, 95)
    speech_p25 = np.percentile(speech_arr, 25)
    speech_p50 = np.percentile(speech_arr, 50)

    print("\n--- Summary ---")
    print(f"Silence: median={silence_p50:.0f}, 95th pct={silence_p95:.0f}, "
          f"max={silence_arr.max():.0f}")
    print(f"Speech:  25th pct={speech_p25:.0f}, median={speech_p50:.0f}, "
          f"max={speech_arr.max():.0f}")

    if speech_p25 <= silence_p95:
        print("\nWarning: quiet speech overlaps your noise floor (25th pct "
              "speech RMS <= 95th pct silence RMS). A single fixed RMS "
              "threshold will have edge cases — consider frame hysteresis "
              "(require N consecutive frames above threshold) or leaning on "
              "faster-whisper's built-in Silero VAD instead of raw RMS for "
              "final endpointing.")

    # Recommended threshold: comfortably above the silence floor, but below
    # typical speech energy. Halfway (in log-ish terms) between the two,
    # weighted toward the noise floor since false triggers are more annoying
    # than slightly late detection.
    recommended = int(silence_p95 * 1.8)
    recommended = min(recommended, int(speech_p25 * 0.8)) if speech_p25 > silence_p95 else recommended

    print(f"\nRecommended VAD_RMS_THRESHOLD: {recommended}")
    print("Update this in config.py, then re-test with real conversation "
          "(quiet rooms and loud mics can shift these numbers a lot).")


if __name__ == "__main__":
    main()