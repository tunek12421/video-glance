"""The text timeline: what a model reads instead of watching and listening."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

LEVEL_STEP = 0.1           # seconds per level measurement (media.level_db)
SILENCE_DB = -50.0         # below this, a block counts as silence
SILENCE_MIN = 0.5          # seconds of silence worth a warning

FOOTER = ("Not visible here: motion inside a shot (only still frames are sampled), tone of voice, or whether a cut "
          "'feels' right. Say so; do not assume.")


def _t(seconds: float) -> str:
    return f"{seconds:.1f}"


def _level(db: float) -> str:
    return "silence" if db < SILENCE_DB else f"{db:.0f} dB"


def _said(words: list[dict], a: float, b: float) -> str:
    """The words whose midpoint falls in [a, b)."""
    return " ".join(w["t"] for w in words if a <= (w["start"] + w["end"]) / 2 < b).strip()


def warnings(level: np.ndarray, true_peak, start: float) -> list[str]:
    """Silences of 0.5 s or more (below -50 dBFS) and a true peak above 0 dBTP. Nothing that has not been measured."""
    out = []
    quiet = level < SILENCE_DB
    i = 0
    while i < len(quiet):
        if quiet[i]:
            j = i
            while j < len(quiet) and quiet[j]:
                j += 1
            if (j - i) * LEVEL_STEP >= SILENCE_MIN - 1e-9:
                out.append(f"silence {_t(start + i * LEVEL_STEP)}-{_t(start + j * LEVEL_STEP)} s (below {SILENCE_DB:.0f} dBFS)")
            i = j
        else:
            i += 1
    if true_peak is not None and true_peak > 0:
        out.append(f"true peak of {true_peak:+.1f} dBTP: above 0, it can distort on playback (EBU R 128 asks for -1 dBTP at most)")
    return out


def compose(video, info: dict, start: float, end: float, shots: list[dict], chosen: list[dict], sheets: list[tuple[Path, int, int]],
            words: list[dict] | None, speech_source: str | None, sounds: dict | None, loud: tuple | None, detail: str,
            notes: list[str] | None = None) -> str:
    """`loud` is (level per 0.1 s in dBFS, integrated LUFS, true peak dBTP) or None when there is no audio. `notes` are
    extra header lines (why a part is missing)."""
    level, lufs, peak = loud if loud is not None else (None, None, None)
    L = [f"GLANCE {Path(video).name} · {_t(start)}-{_t(end)} s · {info['width']}x{info['height']} · detail {detail}",
         f"{len(shots)} shots ({len(shots) - 1} cuts) · {len(chosen)} frames on {len(sheets)} sheet(s); "
         f"one frame every 2 s would be {math.ceil((end - start) / 2)}"]
    for f, a, b in sheets:
        L.append(f"  {f}  (#{a}-#{b})")
    if sounds is not None:
        L.append(f"sounds: {sounds['model']}; only the reliable ones ({', '.join(sounds['reliable'])}), with confidence 0-1. "
                 f"Not shown (not accurate enough to trust): {', '.join(sounds['unreliable'])}")
        for name, note in sounds.get("notes", {}).items():
            L.append(f"  {name}: {note}")
    if loud is not None:
        L.append(f"loudness: {lufs if lufs is not None else float('nan'):.1f} LUFS integrated · true peak "
                 f"{peak if peak is not None else float('nan'):+.1f} dBTP · per shot, typical level in dBFS")
    L.append(f"speech: {speech_source}" if words is not None else "speech: not transcribed")
    L.extend(notes or [])
    L.append("")
    if sounds is not None:
        L.append("SOUNDS")
        if not sounds["events"]:
            L.append("  nothing of the reliable kinds")
        for ev in sounds["events"]:
            L.append(f"  {_t(ev['start']):>6}-{_t(ev['end']):<6} {ev['what']} ({ev['confidence']:.2f})")
        L.append("")
    L.append("SHOTS")
    frames_of: dict[int, list[str]] = {}
    for k, c in enumerate(chosen):
        frames_of.setdefault(c["shot"], []).append(f"#{k + 1}")
    for s in shots:
        dur = s["end"] - s["start"]
        head = f"S{s['n']:<3d}{_t(s['start']):>6}-{_t(s['end']):<6} {dur:4.1f} s  frames {', '.join(frames_of.get(s['n'], ['-']))}"
        if s["n"] > 1:
            head += "  <- " + ("transition" if s["transition"] else "cut")
            if s["transition"]:
                head += f" {s['transition']:.2f} s"
            if s.get("lookalike"):
                head += " · looks like the previous shot (a jump cut in the same framing?)"
        if dur < 1.0:
            head += " · shot under 1 s"
        L.append(head)
        if words is not None:
            said = _said(words, s["start"], s["end"])
            L.append(f"      says: «{said}»" if said else "      says: -")
        if sounds is not None:
            found = [f"{name} {c:.2f}" for name, c in sounds["per_shot"].get(s["n"], [])]
            L.append(f"      sounds: {', '.join(found) if found else '-'}")
        if level is not None:
            i0 = int((s["start"] - start) / LEVEL_STEP)
            i1 = max(i0 + 1, int((s["end"] - start) / LEVEL_STEP))
            part = level[i0:i1]
            if len(part):
                L.append(f"      level: {_level(float(np.median(part)))}")
    if level is not None:
        found = warnings(level, peak, start)
        L += ["", "SOUND WARNINGS"]
        L.extend(f"  {x}" for x in found) if found else L.append("  none")
    elif not info["has_audio"]:
        L += ["", "SOUND WARNINGS", "  the file has no audio track"]
    L += ["", FOOTER]
    return "\n".join(L)
