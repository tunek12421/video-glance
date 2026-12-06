"""Which frames to show (one per shot, plus fillers in long shots), extracting them and laying them out on contact sheets."""
from __future__ import annotations

import math
import os
import subprocess
from pathlib import Path

import numpy as np

from .cuts import FPS, REPEATED, distance
from .media import GlanceError

SHEET_SIDE = 1560        # longest side of a sheet in pixels: models downscale larger images
DETAIL = {
    "low": {"filler": 8.0, "last": False, "width": 192},
    "normal": {"filler": 4.0, "last": False, "width": 256},
    "high": {"filler": 2.0, "last": True, "width": 360},
}


def choose(shots: list[dict], x: np.ndarray, detail: str) -> list[dict]:
    """Which frames to show: [{i, shot, first}] in order. Always one per shot (0.3 s after its start, past the
    transition); filler frames every few seconds in long shots, only if they differ from the last one kept in the same
    shot. `x`: the 40x40 frames in HSV."""
    cfg = DETAIL[detail]
    out = []
    margin = int(0.3 * FPS)
    for s in shots:
        i0, i1 = s["i0"], s["i1"]
        length = i1 - i0
        first = i0 + min(margin + int(s["transition"] * FPS), length // 2)
        candidates = [first]
        step = int(cfg["filler"] * FPS)
        k = first + step
        while k < i1 - margin:
            candidates.append(k)
            k += step
        if cfg["last"] and length / FPS > 1.0:
            candidates.append(i1 - 2)
        kept = None
        for j, i in enumerate(candidates):
            if j and kept is not None and distance(x[i], x[kept]) < REPEATED:
                continue
            out.append({"i": i, "shot": s["n"], "first": j == 0})
            kept = i
    return out


def extract(video, start: float, end: float, chosen: list[dict], width: int, dest: Path, use_gpu: bool = True) -> list[Path]:
    """The chosen frames at `width` px, in a single pass (renders carry a key frame every ~10 s: seeking one by one decodes
    the same footage many times). Same grid as `cuts.analyze`. Returns the file paths."""
    dest.mkdir(parents=True, exist_ok=True)
    paths = [dest / f"f{c['i']:06d}-{width}.jpg" for c in chosen]
    missing = sorted({c["i"] for c, p in zip(chosen, paths) if not p.exists()})
    if missing:
        tmp = dest / f".tmp-{os.getpid()}"
        tmp.mkdir(exist_ok=True)
        expr = "+".join(f"eq(n\\,{i})" for i in missing)
        args = ["-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video), "-an", "-vf",
                f"fps={FPS},select='{expr}',scale={width}:-2:flags=lanczos", "-q:v", "3", str(tmp / "s%05d.jpg")]
        # newer ffmpeg: -fps_mode passthrough; older: -vsync 0. Try the GPU decoder first, then the CPU.
        variants = [(g, sync) for g in ([True, False] if use_gpu else [False]) for sync in (["-fps_mode", "passthrough"], ["-vsync", "0"])]
        error = b""
        for gpu, sync in variants:
            cmd = ["ffmpeg", "-nostdin", "-v", "error", "-y"] + (["-hwaccel", "cuda"] if gpu else []) + sync + args
            r = subprocess.run(cmd, capture_output=True)
            if r.returncode == 0:
                break
            error = r.stderr
        else:
            raise GlanceError(f"ffmpeg could not extract frames from {video}: {error.decode(errors='replace')[-300:]}")
        for i, s in zip(missing, sorted(tmp.glob("s*.jpg"))):
            s.replace(dest / f"f{i:06d}-{width}.jpg")
        for s in tmp.glob("*"):
            s.unlink()
        tmp.rmdir()
    return [p for p in paths if p.exists()]


def _font(size: int):
    from PIL import ImageFont
    try:
        return ImageFont.load_default(size=size)       # Pillow >= 10.1: scalable built-in font
    except TypeError:
        return ImageFont.load_default()


def sheets(paths: list[Path], chosen: list[dict], start: float, dest: Path, width: int) -> list[tuple[Path, int, int]]:
    """Lay the frames out on sheets of at most SHEET_SIDE px per side, each labelled `#n  time  Sk`; the first frame of
    each shot has a green bar on its left edge. Returns [(path, first #, last #)]."""
    from PIL import Image, ImageDraw
    if not paths:
        return []
    w, h = Image.open(paths[0]).size
    cols = max(1, min(len(paths), SHEET_SIDE // w))
    rows = max(1, SHEET_SIDE // h)
    per_sheet = cols * rows
    font = _font(max(14, width // 11))
    out = []
    for k in range(0, len(paths), per_sheet):
        group = list(range(k, min(k + per_sheet, len(paths))))
        nc = min(cols, len(group))
        nr = math.ceil(len(group) / cols)
        sheet = Image.new("RGB", (nc * w, nr * h), "black")
        draw = ImageDraw.Draw(sheet)
        for j, g in enumerate(group):
            x0, y0 = (j % cols) * w, (j // cols) * h
            sheet.paste(Image.open(paths[g]).convert("RGB").resize((w, h)), (x0, y0))
            c = chosen[g]
            label = f"#{g + 1}  {start + c['i'] / FPS:.1f}s  S{c['shot']}"
            box = draw.textbbox((x0 + 6, y0 + 4), label, font=font)
            draw.rectangle((box[0] - 4, box[1] - 3, box[2] + 4, box[3] + 3), fill=(0, 0, 0))
            draw.text((x0 + 6, y0 + 4), label, font=font, fill=(255, 230, 0))
            if c["first"]:
                draw.rectangle((x0, y0, x0 + 5, y0 + h - 1), fill=(60, 220, 90))
            draw.rectangle((x0, y0, x0 + w - 1, y0 + h - 1), outline=(40, 40, 40))
        f = dest / f"sheet-{k // per_sheet + 1}.jpg"
        sheet.save(f, quality=85)
        out.append((f, group[0] + 1, group[-1] + 1))
    return out
