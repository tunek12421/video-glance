"""What sounds, second by second, with a local audio-event model: EfficientAT mn10_as (AudioSet, 527 classes).

Each second [s, s+1) is judged with its own 3 s window, centred on it and padded with silence up to the 10 s the model
was trained on (with short windows and no padding the model returns garbage). The AudioSet classes are folded into a
few groups (the maximum of their classes). Only the groups listed in RELIABLE are shown in the timeline; the others are
computed and kept in the JSON but not reported, because they were not accurate enough to trust (see the README).

Weights: the published `mn10_as_mAP_471.pt` from the EfficientAT releases (about 20 MB, MIT-licensed repository). They are
not part of this package: they are downloaded once into the cache directory and checked against a SHA-256.
    VIDEO_GLANCE_SOUND_WEIGHTS=<file.pt>   use this file instead
    VIDEO_GLANCE_HOME=<dir>                cache directory (default ~/.cache/video-glance)
    VIDEO_GLANCE_OFFLINE=1                 never download anything

Try it:  python -m video_glance.sounds <audio or video file>
"""
from __future__ import annotations

import hashlib
import os
import sys
import urllib.request
from pathlib import Path

import numpy as np

from .media import load_audio, log, threads

VERSION = 1
HZ = 32000
WINDOW = 3.0             # seconds of sound each judgement sees
INPUT = 10.0             # length the model was trained on: the rest is silence
MODEL = "EfficientAT mn10_as (AudioSet, local)"
WEIGHTS_FILE = "mn10_as_mAP_471.pt"
WEIGHTS_URL = "https://github.com/fschmid56/EfficientAT/releases/download/v0.0.1/" + WEIGHTS_FILE
WEIGHTS_SHA256 = "0bd7dc2443af498c289a2e739f02ebb515d6aa3fd3ab9db539c86123ae368a4e"

# group -> AudioSet class indices (order of class_labels_indices.csv)
GROUPS = {
    "speech": [0, 1, 2, 3, 4, 5],                    # Speech, Male/Female/Child speech, Conversation, Narration
    "music": [137, 138, 267, 216, 270, 268, 140, 153, 162, 239],   # Music, Musical instrument, Background music, ...
    "laughter": [16, 17, 18, 20, 21, 19],            # Laughter, Baby laughter, Giggle, Belly laugh, Chuckle, Snicker
    "applause": [67, 63, 66],                        # Applause, Clapping, Cheering
    "vehicle": [300, 306, 307, 316, 321, 326, 314, 327],   # Vehicle, Car, Truck, Bus, Motorcycle, Traffic noise, ...
    "engine": [343, 352, 351, 353, 348, 344, 349],   # Engine, Idling, Engine starting, Accelerating, ...
    "frying": [367, 490],                            # Frying (food), Sizzle
    "thump": [460, 466, 359, 358, 468, 469],         # Thump, Bang, Knock, Slam, Whack, Smash
    "whoosh": [459],                                 # Whoosh, swoosh, swish
    "tinkle": [380, 495, 442],                       # Coin (dropping), Jingle tinkle, Chink clink
    "noise": [513, 520, 521, 515, 496, 516, 514],    # Noise, White/Pink noise, Static, Hum, ...
    "wind": [283, 285],                              # Wind, Wind noise (microphone)
    "tv_radio": [524, 525],                          # Television, Radio
    "crowd": [68, 69, 70],                           # Chatter, Crowd, Hubbub
    "horn": [308],                                   # Vehicle horn
    "dishes": [364, 365],                            # Dishes pots and pans, Cutlery
}
# Reliable group -> threshold (score 0-1). Only music has been checked; see the README for how.
RELIABLE = {"music": 0.3}
NOTES = {"music": "under speech it is only heard if it sits within about 12 dB of the voice: not seeing it does not prove it is not playing"}

_model = None


class SoundsUnavailable(RuntimeError):
    """Sound events cannot be computed (no torch, no weights, offline). The rest of the timeline still works."""


def cache_dir() -> Path:
    home = os.environ.get("VIDEO_GLANCE_HOME")
    return Path(home) if home else Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "video-glance"


def weights_path() -> Path:
    env = os.environ.get("VIDEO_GLANCE_SOUND_WEIGHTS")
    return Path(env) if env else cache_dir() / "models" / WEIGHTS_FILE


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def ensure_weights() -> Path:
    """The weights file, downloading it first if needed (and allowed). Raises SoundsUnavailable."""
    path = weights_path()
    if path.exists():
        return path
    if os.environ.get("VIDEO_GLANCE_SOUND_WEIGHTS"):
        raise SoundsUnavailable(f"VIDEO_GLANCE_SOUND_WEIGHTS points to {path}, which does not exist")
    if os.environ.get("VIDEO_GLANCE_OFFLINE"):
        raise SoundsUnavailable(f"sound weights missing ({path}) and VIDEO_GLANCE_OFFLINE is set; run `video-glance --fetch-models` once")
    log(f"downloading the sound model (20 MB, once) from {WEIGHTS_URL}")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    try:
        with urllib.request.urlopen(WEIGHTS_URL, timeout=60) as r, open(tmp, "wb") as out:
            while block := r.read(1 << 20):
                out.write(block)
        if _sha256(tmp) != WEIGHTS_SHA256:
            raise SoundsUnavailable("the downloaded weights do not match the expected SHA-256; refusing to use them")
        tmp.replace(path)
    except OSError as e:
        raise SoundsUnavailable(f"could not download the sound weights ({e}); download {WEIGHTS_URL} to {path}") from e
    finally:
        tmp.unlink(missing_ok=True)
    return path


def _mel():
    """EfficientAT's spectrogram (pre-emphasis, STFT 1024/320/800, 128 Kaldi-style mel bands from 0 to 15 kHz, log),
    without torchaudio."""
    import torch
    import torch.nn as nn

    def bank(n_mels=128, n_fft=1024, sr=HZ, fmin=0.0, fmax=15000.0):
        mel = lambda f: 1127.0 * np.log(1.0 + np.asarray(f) / 700.0)  # noqa: E731
        lo, hi = mel(fmin), mel(fmax)
        delta = (hi - lo) / (n_mels + 1)
        b = np.arange(n_mels)[:, None]
        left, centre, right = lo + b * delta, lo + (b + 1) * delta, lo + (b + 2) * delta
        m = mel(sr / n_fft * np.arange(n_fft // 2))[None, :]
        banks = np.maximum(0, np.minimum((m - left) / (centre - left), (right - m) / (right - centre)))
        return torch.tensor(np.pad(banks, ((0, 0), (0, 1))), dtype=torch.float32)

    class Mel(nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("window", torch.hann_window(800, periodic=False))
            self.register_buffer("pre", torch.as_tensor([[[-.97, 1]]]))
            self.register_buffer("bank", bank())

        def forward(self, x):
            x = nn.functional.conv1d(x.unsqueeze(1), self.pre).squeeze(1)
            s = torch.stft(x, 1024, hop_length=320, win_length=800, center=True, normalized=False, window=self.window,
                           return_complex=True)
            return ((torch.matmul(self.bank, s.abs() ** 2) + 1e-5).log() + 4.5) / 5.0

    return Mel()


def load():
    global _model
    if _model is None:
        try:
            import torch
        except ImportError as e:
            raise SoundsUnavailable("torch is not installed: pip install 'video-glance[sounds]'") from e
        from ._efficientat.model import get_model
        torch.set_num_threads(threads())
        path = ensure_weights()
        net = get_model(width_mult=1.0, pretrained_name=None, strides=(2, 2, 2, 2), head_type="mlp")
        net.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        _model = (net.eval(), _mel().eval())
    return _model


def probabilities(x: np.ndarray, batch: int = 16) -> np.ndarray:
    """[n_seconds, 527]: every second judged with its 3 s window centred on it (padded with silence to 10 s)."""
    import torch
    net, mel = load()
    n = int(np.ceil(len(x) / HZ))
    m, pad = int(WINDOW * HZ), int((WINDOW - 1) / 2 * HZ)
    xp = np.concatenate([np.zeros(pad, np.float32), np.asarray(x, np.float32), np.zeros(m, np.float32)])
    out = []
    with torch.no_grad():
        for s0 in range(0, n, batch):
            w = np.zeros((min(batch, n - s0), int(INPUT * HZ)), np.float32)
            for j in range(len(w)):
                w[j, :m] = xp[(s0 + j) * HZ:(s0 + j) * HZ + m]
            out.append(torch.sigmoid(net(mel(torch.from_numpy(w)).unsqueeze(1))[0]).numpy())
    return np.concatenate(out) if out else np.zeros((0, 527), np.float32)


def by_group(p: np.ndarray) -> dict:
    return {g: p[:, idx].max(1) if len(p) else np.zeros(0) for g, idx in GROUPS.items()}


def events(g: dict, start: float, reliable: dict | None = None) -> list[dict]:
    """Runs (a single second of gap is forgiven) in which a reliable group passes its threshold: [{what, start, end, confidence}]."""
    reliable = RELIABLE if reliable is None else reliable
    out = []
    for name, threshold in reliable.items():
        on = g[name] >= threshold
        s = 0
        while s < len(on):
            if not on[s]:
                s += 1
                continue
            e = s
            while e + 1 < len(on) and (on[e + 1] or (e + 2 < len(on) and on[e + 2])):
                e += 1
            out.append({"what": name, "start": round(start + s, 1), "end": round(start + e + 1, 1),
                        "confidence": round(float(g[name][s:e + 1].max()), 2)})
            s = e + 1
    return sorted(out, key=lambda e: (e["start"], e["what"]))


def listen(video, start: float, end: float, shots: list[dict], cache: Path | None = None) -> dict:
    """What sounds in [start, end) of the video. Returns {model, reliable, unreliable, notes, events,
    per_shot: {n: [(group, confidence)]}, seconds: {group: [score per second]}} (`seconds` has every group, reliable
    or not)."""
    if cache is not None and Path(cache).exists():
        p = np.load(cache)["p"].astype(np.float32)
    else:
        p = probabilities(load_audio(video, start, None if end is None else end - start, HZ))
        if cache is not None:
            np.savez_compressed(cache, p=p.astype(np.float16))
    g = by_group(p)
    per_shot = {}
    for sh in shots:
        s0, s1 = int(max(0, sh["start"] - start)), int(max(sh["start"] - start + 1, np.ceil(sh["end"] - start)))
        found = [(name, float(g[name][s0:s1].max())) for name, u in RELIABLE.items()
                 if len(g[name][s0:s1]) and g[name][s0:s1].max() >= u]
        per_shot[sh["n"]] = sorted(found, key=lambda t: -t[1])
    return {"model": MODEL, "reliable": list(RELIABLE), "unreliable": [q for q in GROUPS if q not in RELIABLE and q != "speech"],   # speech is Whisper's job
            "notes": NOTES, "events": events(g, start), "per_shot": per_shot,
            "seconds": {q: [round(float(v), 2) for v in g[q]] for q in GROUPS}}


def fetch_models() -> None:
    """Download the sound weights now (so that later runs can be offline)."""
    print(f"sound weights: {ensure_weights()}")


if __name__ == "__main__":
    try:
        r = listen(sys.argv[1], 0.0, None, [])
    except SoundsUnavailable as e:
        raise SystemExit(f"sounds: {e}")
    for ev in r["events"]:
        print(f"{ev['start']:6.1f}-{ev['end']:<6.1f} {ev['what']} ({ev['confidence']:.2f})")
