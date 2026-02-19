"""
=============================================================
  generate_alarm.py
  Generates a simple beep-alarm WAV file programmatically.
  Run once during setup if you don't have an alarm.wav.

  Usage:
    python generate_alarm.py
=============================================================
"""

import struct
import math
import os
import wave


def generate_beep_wav(
    filename: str,
    frequency: float = 880.0,    # Hz — A5 note (urgent tone)
    duration_ms: int  = 1200,    # milliseconds
    sample_rate: int  = 44100,
    volume: float     = 0.7,
):
    """
    Write a beep-alarm WAV file with two alternating tones.
    """
    n_samples = int(sample_rate * duration_ms / 1000)

    # Generate alternating high/low tones for urgency
    samples = []
    freq2 = frequency * 1.25   # Second tone (slightly higher)
    beep_len = sample_rate // 5  # 200ms per beep

    for i in range(n_samples):
        # Alternate between two frequencies
        freq = frequency if (i // beep_len) % 2 == 0 else freq2
        sample = volume * math.sin(2 * math.pi * freq * i / sample_rate)
        # Fade in/out to avoid clicks
        fade = min(i, n_samples - i, 200) / 200.0
        sample *= fade
        samples.append(int(sample * 32767))

    os.makedirs(os.path.dirname(filename), exist_ok=True)

    with wave.open(filename, "w") as wf:
        wf.setnchannels(1)        # Mono
        wf.setsampwidth(2)        # 16-bit
        wf.setframerate(sample_rate)
        wf.writeframes(struct.pack(f"<{n_samples}h", *samples))

    print(f"✅ Alarm WAV generated: {filename}")


if __name__ == "__main__":
    out = os.path.join(os.path.dirname(__file__), "static", "sounds", "alarm.wav")
    generate_beep_wav(out)
