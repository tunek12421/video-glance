"""Thin wrappers around ffmpeg and ffprobe: probing, raw frame decoding, audio loading, loudness, cache keys."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

SPEECH_HZ = 16000
CACHE_VERSION = 1


class GlanceError(RuntimeError):
    """A problem the user can act on (missing file, no ffmpeg, no video stream). The CLI prints it without a traceback."""


def log(message: str) -> None:
    print("   " + message, file=sys.stderr, flush=True)


def require_ffmpeg() -> None:
    missing = [t for t in ("ffmpeg", "ffprobe") if shutil.which(t) is None]
    if missing:
        raise GlanceError(f"{' and '.join(missing)} not found on PATH: install ffmpeg (https://ffmpeg.org/download.html)")


def threads() -> int:
    """CPU threads for ffmpeg, Whisper and torch: VIDEO_GLANCE_THREADS, else at most 4."""
    env = os.environ.get("VIDEO_GLANCE_THREADS")
    return max(1, int(env)) if env else max(1, min(4, os.cpu_count() or 1))


def probe(video) -> dict:
    """Duration, displayed size (rotation applied), frame rate and whether there is an audio track."""
    require_ffmpeg()
    r = subprocess.run(["ffprobe", "-v", "error", "-print_format", "json", "-show_streams", "-show_format", str(video)],
                       capture_output=True, text=True)
    if r.returncode != 0:
        raise GlanceError(f"ffprobe could not read {video}: {r.stderr.strip()[-300:]}")
    s = json.loads(r.stdout)
    v = next((x for x in s["streams"] if x["codec_type"] == "video" and x.get("disposition", {}).get("attached_pic") != 1), None)
    if v is None:
        raise GlanceError(f"{video} has no video stream")
    w, h = int(v["width"]), int(v["height"])
    rot = 0
    for d in v.get("side_data_list") or []:
        rot = int(d.get("rotation", rot) or rot)
    rot = int((v.get("tags") or {}).get("rotate", rot) or rot)
    if abs(rot) % 180 == 90:
        w, h = h, w
    num, _, den = (v.get("avg_frame_rate") or "25/1").partition("/")
    fps = float(num) / float(den or 1) if float(den or 1) else 25.0
    duration = s["format"].get("duration") or v.get("duration")
    if duration is None:
        raise GlanceError(f"cannot tell how long {video} is")
    return {"duration": float(duration), "width": w, "height": h, "fps": round(fps, 3),
            "has_audio": any(x["codec_type"] == "audio" for x in s["streams"])}


def fingerprint(video, start: float, end: float, *extra) -> str:
    """Short cache key: file (path, size, modification time), the span asked for and anything else that changes the result."""
    st = Path(video).stat()
    base = f"{Path(video).resolve()}|{st.st_size}|{int(st.st_mtime)}|{start:.2f}|{end:.2f}|{CACHE_VERSION}|" + "|".join(map(str, extra))
    return hashlib.sha1(base.encode()).hexdigest()[:10]


def work_dir(out_root, video) -> Path:
    """<out_root>/<video name>/: where caches and results of one video live."""
    name = "".join(c if c.isalnum() or c in "._-" else "_" for c in Path(video).stem)
    d = Path(out_root) / name
    d.mkdir(parents=True, exist_ok=True)
    return d


def iter_raw_frames(video, start: float, duration: float, vf: str, frame_bytes: int, chunk_frames: int = 400, use_gpu: bool = True):
    """Decode a span through the ffmpeg filter `vf` (ending in rawvideo pixels) and yield chunks of up to `chunk_frames`
    frames as flat uint8 arrays. Streams, so a long clip never sits whole in memory. With `use_gpu` it tries NVDEC first
    and silently falls back to the CPU if ffmpeg cannot use it."""
    for gpu in ([True, False] if use_gpu else [False]):
        cmd = ["ffmpeg", "-nostdin", "-v", "error"] + (["-hwaccel", "cuda"] if gpu else []) + [
            "-threads", str(threads()), "-ss", f"{start:.3f}", "-t", f"{duration:.3f}", "-i", str(video), "-an",
            "-vf", vf, "-f", "rawvideo", "-"]
        with tempfile.TemporaryFile() as err:
            p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err)
            produced = False
            try:
                while True:
                    buf = p.stdout.read(frame_bytes * chunk_frames)
                    if not buf:
                        break
                    # a short read before the end of the stream: keep reading until a whole number of frames
                    while len(buf) % frame_bytes:
                        more = p.stdout.read(frame_bytes - len(buf) % frame_bytes)
                        if not more:
                            break
                        buf += more
                    buf = buf[: len(buf) // frame_bytes * frame_bytes]
                    if buf:
                        produced = True
                        yield np.frombuffer(buf, np.uint8)
            finally:
                p.stdout.close()
                code = p.wait()
            if code == 0 or produced:
                if code != 0:
                    err.seek(0)
                    raise GlanceError(f"ffmpeg failed while reading {video}: {err.read().decode(errors='replace')[-300:]}")
                return
            if not gpu:
                err.seek(0)
                raise GlanceError(f"ffmpeg could not read {video}: {err.read().decode(errors='replace')[-300:]}")


def load_audio(video, start: float | None = None, duration: float | None = None, hz: int = SPEECH_HZ) -> np.ndarray:
    """Mono float32 audio at `hz`."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    if duration is not None:
        cmd += ["-t", f"{duration:.3f}"]
    cmd += ["-i", str(video), "-vn", "-ac", "1", "-ar", str(hz), "-f", "f32le", "-"]
    r = subprocess.run(cmd, capture_output=True)
    if r.returncode != 0:
        raise GlanceError(f"ffmpeg could not read the audio of {video}: {r.stderr.decode(errors='replace')[-300:]}")
    return np.frombuffer(r.stdout, dtype=np.float32)


def level_db(x: np.ndarray, hz: int = SPEECH_HZ, step: float = 0.1) -> np.ndarray:
    """RMS level in dBFS every `step` seconds."""
    n = int(hz * step)
    m = len(x) // n
    b = x[: m * n].reshape(m, n)
    return 20 * np.log10(np.sqrt((b ** 2).mean(1)) + 1e-9)


def loudness(video, start: float, end: float):
    """(integrated LUFS, true peak in dBTP) of the span, from ffmpeg's ebur128 filter. Either can be None."""
    r = subprocess.run(["ffmpeg", "-nostdin", "-v", "info", "-ss", f"{start:.3f}", "-t", f"{end - start:.3f}", "-i", str(video),
                        "-vn", "-af", "ebur128=peak=true", "-f", "null", "-"], capture_output=True, text=True)
    lufs = peak = None
    for line in r.stderr.splitlines()[::-1]:
        s = line.strip()
        try:
            if s.startswith("I:") and lufs is None:
                lufs = float(s.split()[1])
            if s.startswith("Peak:") and peak is None:
                peak = float(s.split()[1])
        except (IndexError, ValueError):
            pass
    return lufs, peak
