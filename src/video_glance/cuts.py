"""Shot detection: where the picture changes in a way that a moving camera or a moving subject does not explain.

Every frame is reduced to 80x80, converted to HSV and compared with the previous one (hue, saturation and value
differences averaged, 0-1). A cut is a frame whose change is the largest within +-3 frames, passes MIN_CHANGE and is
`threshold` times the median change of the surrounding +-12 frames (so a pan or someone walking through the frame does
not cut). A small jump (below CLEAR_JUMP) must also stand out against what comes after it: otherwise it is a camera that
starts to move. Two jumps closer than MERGE_WITHIN seconds count as one transition (tiles, wipes). The last 3 frames
never cut (cameras leave an odd frame when they stop).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

from .media import GlanceError, fingerprint, iter_raw_frames

FPS = 25                  # analysis grid: cuts land on multiples of 0.04 s
SIDE = 80                 # analysis frame: 80x80 (the aspect ratio does not matter for comparing)
THRESHOLD = 3.0           # a cut jumps THRESHOLD times above the typical change around it
MIN_CHANGE = 0.06         # and also passes this absolute change (0-1)
MERGE_WITHIN = 0.3        # two jumps closer than this (seconds) are one transition
CLEAR_JUMP = 0.15         # above this, the jump is a cut even if the picture moves a lot afterwards
REPEATED = 0.035          # distance below which a filler frame is nearly identical to the previous one of its shot


def hsv(frames: np.ndarray) -> np.ndarray:
    """[..., 3] uint8/float RGB (0-255) -> [..., 3] float32 HSV (0-1)."""
    x = frames.astype(np.float32) / 255.0
    r, g, b = x[..., 0], x[..., 1], x[..., 2]
    mx, mn = x.max(-1), x.min(-1)
    d = np.maximum(mx - mn, 1e-6)
    h = np.where(mx == r, ((g - b) / d) % 6, np.where(mx == g, (b - r) / d + 2, (r - g) / d + 4)) / 6.0
    h = np.where(mx - mn < 1e-6, 0, h)
    s = np.where(mx > 0, (mx - mn) / np.maximum(mx, 1e-6), 0)
    return np.stack([h, s, mx], -1)


def distance(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Change between HSV frames (0-1): mean of the hue (circular), saturation and value differences."""
    dh = np.abs(a[..., 0] - b[..., 0])
    dh = np.minimum(dh, 1 - dh)
    return (dh.mean((-1, -2)) + np.abs(a[..., 1] - b[..., 1]).mean((-1, -2)) + np.abs(a[..., 2] - b[..., 2]).mean((-1, -2))) / 3


def analyze(video, start: float, end: float, cache: Path, use_gpu: bool = True):
    """Every frame of the span at FPS: the change of each one against the previous (80x80, HSV) and the 40x40 RGB frame,
    to compare filler frames and shot starts. Cached, compressed (about 2.5 KB per frame)."""
    f = cache / f"features-{fingerprint(video, start, end, FPS, SIDE)}.npz"
    if f.exists():
        z = np.load(f)
        return z["d"], z["mini"]
    frame_bytes = SIDE * SIDE * 3
    d_parts, mini_parts, previous = [], [], None
    for chunk in iter_raw_frames(video, start, end - start, f"fps={FPS},scale={SIDE}:{SIDE}:flags=area,format=rgb24", frame_bytes,
                                 use_gpu=use_gpu):
        fr = chunk.reshape(-1, SIDE, SIDE, 3)
        x = hsv(fr)
        d = np.zeros(len(fr), np.float32)
        if previous is not None:
            d[0] = distance(x[0], previous)
        d[1:] = distance(x[1:], x[:-1])
        previous = x[-1]
        d_parts.append(d)
        mini_parts.append(fr.reshape(len(fr), SIDE // 2, 2, SIDE // 2, 2, 3).mean((2, 4)).round().astype(np.uint8))
    if not d_parts:
        raise GlanceError(f"no frames could be decoded from {video} between {start:g} and {end:g} s")
    d, mini = np.concatenate(d_parts), np.concatenate(mini_parts)
    np.savez_compressed(f, d=d, mini=mini)
    return d, mini


def detect(d: np.ndarray, threshold: float = THRESHOLD, min_change: float = MIN_CHANGE, neighbourhood: int = 12) -> list[dict]:
    """Frame indices where a new shot starts (never 0) and how strong the jump is: [{i, end, strength}]. `d` is the change
    of each frame against the previous one (`analyze`). `end` is the last jump of a transition that starts at `i`."""
    n = len(d)
    found = []
    for i in range(1, n - 3):
        if d[i] < min_change or d[i] < d[max(1, i - 3):i + 4].max():
            continue
        lo, hi = max(1, i - neighbourhood), min(n, i + neighbourhood + 1)
        before, after = d[lo:max(lo, i - 1)], d[min(hi, i + 2):hi]
        around = np.concatenate([before, after])
        base = float(np.median(around)) if len(around) else 0.0
        if d[i] < threshold * max(base, 0.01):
            continue
        # A small jump followed by a lot of change is a camera that starts to move, not a cut: it has to stand out
        # against what comes after as well.
        if d[i] < CLEAR_JUMP and len(after) and d[i] < threshold * max(float(np.median(after)), 0.01):
            continue
        found.append((i, float(d[i])))
    merged: list[dict] = []
    for i, strength in found:
        if merged and (i - merged[-1]["end"]) / FPS < MERGE_WITHIN:
            merged[-1]["end"] = i
            merged[-1]["strength"] = max(merged[-1]["strength"], strength)
        else:
            merged.append({"i": i, "end": i, "strength": strength})
    return merged


def shots_from(cuts: list[dict], n_frames: int, start: float) -> list[dict]:
    """List of shots {n, i0, i1, start, end, transition} in seconds of the video (`transition`: its length, 0 for a cut)."""
    edges = [0] + [c["i"] for c in cuts] + [n_frames]
    transition = {c["i"]: round((c["end"] - c["i"]) / FPS, 2) for c in cuts}
    return [{"n": k + 1, "i0": i0, "i1": i1, "start": round(start + i0 / FPS, 2), "end": round(start + i1 / FPS, 2),
             "transition": transition.get(i0, 0)} for k, (i0, i1) in enumerate(zip(edges[:-1], edges[1:])) if i1 > i0]


def mark_lookalikes(shots: list[dict], x: np.ndarray) -> None:
    """Flag (`lookalike`) a shot whose first frames resemble the last frames of the previous one: probably a jump cut."""
    for prev, shot in zip(shots, shots[1:]):
        i_prev, i_new = max(prev["i0"], shot["i0"] - 2), min(shot["i1"] - 1, shot["i0"] + 2)
        shot["lookalike"] = bool(distance(x[i_new], x[i_prev]) < 2 * REPEATED)
    if shots:
        shots[0]["lookalike"] = False
