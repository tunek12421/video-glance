"""Put it all together: shots, frames, sheets, speech, sounds, loudness -> a text timeline plus files on disk."""
from __future__ import annotations

import json
import time
from pathlib import Path

from . import cuts, frames, media, sounds as sounds_module, speech, timeline
from .media import GlanceError, log

OUT_DEFAULT = "video-glance-out"


def glance(video, start: float | None = None, end: float | None = None, detail: str = "normal", threshold: float = cuts.THRESHOLD,
           with_speech: bool = True, with_sounds: bool = True, out=OUT_DEFAULT, language: str | None = None,
           whisper_model: str = "small", device: str = "auto", quiet: bool = False):
    """Look at a video (or a span of it). Returns (text, result directory, data). Writes, under
    <out>/<video name>/<start>-<end>-<detail>/: timeline.txt, sheet-1.jpg... and glance.json; caches go in <out>/<video name>/."""
    t0 = time.time()
    say = (lambda m: None) if quiet else log
    if detail not in frames.DETAIL:
        raise GlanceError(f"detail must be one of {', '.join(frames.DETAIL)}")
    if not Path(video).is_file():
        raise GlanceError(f"no such file: {video}")
    info = media.probe(video)
    start = max(0.0, start or 0.0)
    end = min(info["duration"], end if end is not None else info["duration"])
    if end - start < 0.2:
        raise GlanceError(f"the span {start:g}-{end:g} s is too short (the video lasts {info['duration']:.1f} s)")
    cache = media.work_dir(out, video)
    dest = cache / (f"{start:.1f}-{end:.1f}-{detail}" + ("" if threshold == cuts.THRESHOLD else f"-t{threshold:g}"))
    dest.mkdir(parents=True, exist_ok=True)
    use_gpu = device != "cpu"

    say("[1/5] cuts")
    d, mini = cuts.analyze(video, start, end, cache, use_gpu)
    x = cuts.hsv(mini)
    found = cuts.detect(d, threshold)
    shots = cuts.shots_from(found, len(d), start)
    cuts.mark_lookalikes(shots, x)

    say("[2/5] frames")
    width = frames.DETAIL[detail]["width"]
    chosen = frames.choose(shots, x, detail)
    paths = frames.extract(video, start, end, chosen, width, cache / f"frames-{media.fingerprint(video, start, end)}", use_gpu)
    if len(paths) < len(chosen):                    # a frame at the very end that ffmpeg did not deliver
        have = {p.name for p in paths}
        chosen = [c for c in chosen if f"f{c['i']:06d}-{width}.jpg" in have]
    for old in dest.glob("sheet-*.jpg"):
        old.unlink()
    sheet_list = frames.sheets(paths, chosen, start, dest, width)
    t_image = time.time() - t0

    words = speech_source = sounds = loud = None
    t_speech = t_sounds = 0.0
    notes: list[str] = []
    if info["has_audio"]:
        level = media.level_db(media.load_audio(video, start, end - start))
        loud = (level,) + media.loudness(video, start, end)
        if with_speech:
            say("[3/5] speech")
            t1 = time.time()
            try:
                words, speech_source = speech.transcribe(video, start, end, cache, language, whisper_model, device)
            except ImportError:
                notes.append("speech: not available (faster-whisper is not installed)")
            t_speech = time.time() - t1
        if with_sounds:
            say("[4/5] sounds")
            t1 = time.time()
            try:
                sounds = sounds_module.listen(video, start, end, shots, cache / f"sounds-{media.fingerprint(video, start, end, sounds_module.VERSION)}.npz")
            except sounds_module.SoundsUnavailable as e:    # no torch / no weights / offline: the rest still works
                notes.append(f"sounds: not available ({e})")
            t_sounds = time.time() - t1
    elif with_speech or with_sounds:
        notes.append("audio: the file has no audio track")
    say("[5/5] timeline")
    text = timeline.compose(video, info, start, end, shots, chosen, sheet_list, words, speech_source, sounds, loud, detail, notes)
    (dest / "timeline.txt").write_text(text + "\n", encoding="utf-8")
    data = {"video": str(video), "start": start, "end": end, "detail": detail, "threshold": threshold, "info": info,
            "shots": [{k: v for k, v in s.items() if k not in ("i0", "i1")} for s in shots],
            "frames": [{"n": k + 1, "t": round(start + c["i"] / cuts.FPS, 2), "shot": c["shot"], "file": str(p)}
                       for k, (c, p) in enumerate(zip(chosen, paths))],
            "sheets": [str(f) for f, _, _ in sheet_list], "speech": words, "sounds": sounds,
            "seconds": {"image": round(t_image, 1), "speech": round(t_speech, 1), "sounds": round(t_sounds, 1),
                           "total": round(time.time() - t0, 1)}}
    (dest / "glance.json").write_text(json.dumps(data, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    return text, dest, data
