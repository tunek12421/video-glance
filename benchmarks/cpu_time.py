"""CPU time of the two heavy parts, per minute of audio, so that numbers can be compared across machines.

    python benchmarks/cpu_time.py     (needs the samples, torch and the sound weights)

Wall time depends on what else the machine is doing; process CPU time (summed over threads) moves much less.
"""
import time
from pathlib import Path

import numpy as np

from video_glance import media, sounds, speech

S = Path(__file__).resolve().parent / "samples"
x = media.load_audio(S / "librivox-munsell-02.mp3", 30, 60, sounds.HZ)
sounds.load()
w0, c0 = time.time(), time.process_time()
sounds.probabilities(x)
print(f"music detection, 60 s of audio: wall {time.time() - w0:.1f} s, CPU {time.process_time() - c0:.1f} s")
for name in ("tiny", "small"):
    m, _ = speech.load_model(name, "cpu")
    a = media.load_audio(S / "librivox-munsell-02.mp3", 30, 60)
    w0, c0 = time.time(), time.process_time()
    segments, _ = m.transcribe(np.ascontiguousarray(a), language="en", word_timestamps=True, vad_filter=True, beam_size=5)
    n = sum(len(s.words or []) for s in segments)
    print(f"Whisper {name} (CPU, int8), 60 s of speech: wall {time.time() - w0:.1f} s, CPU {time.process_time() - c0:.1f} s, {n} words")
