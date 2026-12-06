"""Synthetic test videos made with ffmpeg's lavfi sources: no real footage, nothing to download."""
from __future__ import annotations

import subprocess
from pathlib import Path

SIZE = "320x240"


def run(args: list[str]) -> None:
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-nostdin"] + args, check=True, timeout=120)


def solid(color: str, seconds: float) -> str:
    return f"color=c={color}:s={SIZE}:d={seconds}:r=25"


def textured(kind: str, seconds: float) -> str:
    """A moving picture: testsrc2 (counters and sweeps), gradients (smooth animation) or pan (a camera moving sideways at
    150 px/s over a wide test pattern: lots of change from frame to frame, but no cut)."""
    if kind == "pan":
        return f"testsrc=s=1920x240:r=25:d={seconds},crop=320:240:x='t*150':y=0"
    extra = ":seed=7" if kind == "gradients" else ""      # a fixed seed: the colours are random otherwise
    return f"{kind}=s={SIZE}:r=25:d={seconds}{extra}"


def concat_video(path: Path, sources: list[str], audio: str | None = None, seconds: float | None = None) -> Path:
    """Hard cuts between the lavfi `sources` (in order), plus an optional lavfi audio source."""
    args = []
    for s in sources:
        args += ["-f", "lavfi", "-i", s]
    n = len(sources)
    chain = "".join(f"[{i}:v]" for i in range(n)) + f"concat=n={n}:v=1:a=0[v]"
    maps = ["-map", "[v]"]
    if audio:
        args += ["-f", "lavfi", "-i", audio]
        maps += ["-map", f"{n}:a"]
    args += ["-filter_complex", chain] + maps + ["-c:v", "libx264", "-pix_fmt", "yuv420p", "-g", "50"]
    if audio:
        args += ["-c:a", "aac", "-b:a", "128k", "-shortest"]
    if seconds:
        args += ["-t", str(seconds)]
    run(args + [str(path)])
    return path


def single(path: Path, source: str, audio: str | None = None) -> Path:
    return concat_video(path, [source], audio)


def tone(freq: float = 440, seconds: float = 10, volume: float = 0.5) -> str:
    return f"sine=f={freq}:d={seconds}:r=44100,volume={volume}"


def noise(seconds: float = 10, amplitude: float = 0.05) -> str:
    return f"anoisesrc=d={seconds}:c=white:a={amplitude}:r=44100"


def silence(seconds: float) -> str:
    return f"anullsrc=r=44100:cl=mono:d={seconds}"


def audio_sequence(path: Path, parts: list[str]) -> Path:
    """One audio stream made of several lavfi audio sources one after another (to be muxed with a video)."""
    args = []
    for p in parts:
        args += ["-f", "lavfi", "-i", p]
    n = len(parts)
    chain = "".join(f"[{i}:a]" for i in range(n)) + f"concat=n={n}:v=0:a=1[a]"
    run(args + ["-filter_complex", chain, "-map", "[a]", "-c:a", "pcm_s16le", str(path)])
    return path


def with_audio(path: Path, video: Path, audio: Path) -> Path:
    run(["-i", str(video), "-i", str(audio), "-map", "0:v", "-map", "1:a", "-c:v", "copy", "-c:a", "aac", "-b:a", "128k",
         "-shortest", str(path)])
    return path
