"""Reproducible measurements for the README. Nothing here uses private material.

    python benchmarks/run.py cuts      # synthetic videos with known cuts (ffmpeg lavfi sources), plus dissolves
    python benchmarks/run.py music     # public-domain speech and music, mixed at several levels (needs the samples and torch)

Fetch the public-domain samples first: python benchmarks/fetch_samples.py
Results are printed as Markdown tables.
"""
from __future__ import annotations

import random
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "tests"))
import synth  # noqa: E402

from video_glance import cuts, media  # noqa: E402

TOLERANCE = 0.2   # a found cut counts if it is within 0.2 s of a real one


def random_video(path: Path, rng: random.Random, n_shots: int):
    """A video of `n_shots` shots, each from a different kind of source than its neighbour; returns the cut times."""
    kinds = ["testsrc2", "gradients", "pan", "red", "blue", "green", "smptebars", "rgbtestsrc"]
    sources, times, t, last, names = [], [], 0.0, None, []
    for k in range(n_shots):
        kind = rng.choice([c for c in kinds if c != last])
        last = kind
        names.append(kind)
        seconds = round(rng.uniform(0.8, 4.0), 2)
        if kind in ("red", "blue", "green"):
            sources.append(synth.solid(kind, seconds))
        elif kind in ("smptebars", "rgbtestsrc"):
            sources.append(f"{kind}=s={synth.SIZE}:r=25:d={seconds}")
        else:
            sources.append(synth.textured(kind, seconds))
        if k:
            times.append(t)
        t += seconds
    synth.concat_video(path, sources)
    return times, t, names


def cuts_benchmark(n_videos: int = 20, seed: int = 7):
    rng = random.Random(seed)
    found_total = real_total = missed = invented = 0
    errors = []
    with tempfile.TemporaryDirectory(dir=HERE / "out") as tmp:
        tmp = Path(tmp)
        for k in range(n_videos):
            v = tmp / f"v{k}.mp4"
            truth, duration, kinds = random_video(v, rng, rng.randint(3, 8))
            d, _ = cuts.analyze(v, 0.0, media.probe(v)["duration"], tmp, use_gpu=False)
            got = [c["i"] / cuts.FPS for c in cuts.detect(d)]
            real_total += len(truth)
            found_total += len(got)
            matched = set()
            for g in got:
                best = min(range(len(truth)), key=lambda i: abs(truth[i] - g), default=None)
                if best is not None and abs(truth[best] - g) <= TOLERANCE and best not in matched:
                    matched.add(best)
                    errors.append(abs(truth[best] - g))
                else:
                    invented += 1
            missed += len(truth) - len(matched)
            for i in range(len(truth)):
                if i not in matched:
                    print(f"missed: video {k}, cut {truth[i]:.2f} s, {kinds[i]} -> {kinds[i + 1]}", file=sys.stderr)
        print("\n### Synthetic hard cuts\n")
        print("| Videos | Real cuts | Found | Missed | Invented | Mean timing error |")
        print("|---|---|---|---|---|---|")
        print(f"| {n_videos} | {real_total} | {real_total - missed} | {missed} | {invented} | {np.mean(errors):.3f} s |")

        print("\n### No cuts in these (a long pan, a smooth gradient, a counter-and-sweeps pattern)\n")
        print("| Video | Length | Cuts found |")
        print("|---|---|---|")
        for name, src in (("pan, 150 px/s", synth.textured("pan", 10)), ("gradients", synth.textured("gradients", 10)),
                          ("testsrc2", synth.textured("testsrc2", 10))):
            v = synth.single(tmp / "single.mp4", src)
            d, _ = cuts.analyze(v, 0.0, 10.0, tmp, use_gpu=False)
            (tmp / "single.mp4").rename(tmp / f"{name.split(',')[0]}.mp4")
            for f in tmp.glob("features-*.npz"):
                f.unlink()
            print(f"| {name} | 10 s | {len(cuts.detect(d))} |")

        print("\n### Dissolves between two different shots (3 s each, dissolve centred on 3 s)\n")
        print("| Dissolve length | Cuts found | Where |")
        print("|---|---|---|")
        for length in (0.1, 0.2, 0.4, 0.8, 1.5):
            v = tmp / f"xfade-{length}.mp4"
            synth.run(["-f", "lavfi", "-i", synth.textured("testsrc2", 4), "-f", "lavfi", "-i", synth.textured("gradients", 4),
                       "-filter_complex", f"[0:v][1:v]xfade=transition=fade:duration={length}:offset={3 - length / 2}[v]", "-map", "[v]",
                       "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)])
            dur = media.probe(v)["duration"]
            d, _ = cuts.analyze(v, 0.0, dur, tmp, use_gpu=False)
            found = [round(c["i"] / cuts.FPS, 2) for c in cuts.detect(d)]
            print(f"| {length} s | {len(found)} | {', '.join(map(str, found)) or '-'} |")


def music_benchmark():
    from video_glance import sounds
    samples = HERE / "samples"
    speech_file = samples / "librivox-munsell-02.mp3"
    tracks = ["musopen-morning.ogg", "musopen-mountain-king.ogg", "army-band-auld-lang-syne.mp3"]
    if not speech_file.exists():
        raise SystemExit("run benchmarks/fetch_samples.py first")
    seconds = 55
    speech = media.load_audio(speech_file, 30, seconds, sounds.HZ)[: seconds * sounds.HZ]
    rms = lambda x: float(np.sqrt((x ** 2).mean()))  # noqa: E731
    speech_p = sounds.by_group(sounds.probabilities(speech))["music"]
    thr = sounds.RELIABLE["music"]
    rows = {"speech only (false alarms)": [float((speech_p >= thr).mean())]}
    levels = [None, -6, -12, -18, -24, -30]
    per_track = {t: {} for t in tracks}
    for t in tracks:
        music = media.load_audio(samples / t, 0, None, sounds.HZ)
        reps = int(np.ceil(seconds * sounds.HZ / len(music)))
        music = np.tile(music, reps)[: seconds * sounds.HZ]
        for lv in levels:
            if lv is None:
                mix = music
            else:
                mix = speech + music * (rms(speech) / rms(music)) * 10 ** (lv / 20)
            p = sounds.by_group(sounds.probabilities(mix.astype(np.float32)))["music"]
            per_track[t][lv] = float((p >= thr).mean())
    print("\n### Music detection: public-domain speech with public-domain music underneath\n")
    print(f"{seconds} s of read speech; each music track looped over it at the stated level relative to the voice (RMS). "
          f"Share of seconds flagged as music (threshold {thr}). Music is present in every second.\n")
    print("| Music level vs. voice | " + " | ".join(t.rsplit(".", 1)[0] for t in tracks) + " | mean |")
    print("|---|" + "---|" * (len(tracks) + 1))
    for lv in levels:
        vals = [per_track[t][lv] for t in tracks]
        print(f"| {'music alone' if lv is None else f'{lv} dB'} | " + " | ".join(f"{v:.0%}" for v in vals) + f" | {np.mean(vals):.0%} |")
    print(f"\nSpeech alone (no music): {rows['speech only (false alarms)'][0]:.0%} of seconds flagged.")
    # Controls: a tone and white noise
    rng = np.random.default_rng(0)
    for name, x in (("440 Hz tone", 0.2 * np.sin(2 * np.pi * 440 * np.arange(seconds * sounds.HZ) / sounds.HZ)),
                    ("white noise", rng.normal(0, 0.05, seconds * sounds.HZ))):
        p = sounds.by_group(sounds.probabilities(x.astype(np.float32)))["music"]
        print(f"{name}: {(p >= thr).mean():.0%} of seconds flagged.")


if __name__ == "__main__":
    (HERE / "out").mkdir(exist_ok=True)
    which = sys.argv[1] if len(sys.argv) > 1 else ""
    t0 = time.time()
    if which == "cuts":
        cuts_benchmark()
    elif which == "music":
        music_benchmark()
    else:
        raise SystemExit(__doc__)
    print(f"\n(took {time.time() - t0:.0f} s)", file=sys.stderr)
