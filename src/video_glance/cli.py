"""Command line: video-glance <video> [--from S] [--to S] [--detail low|normal|high] ..."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import __version__
from .cuts import THRESHOLD
from .frames import DETAIL
from .media import GlanceError
from .sounds import SoundsUnavailable, fetch_models


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="video-glance",
        description="Look at a video without uploading it: one frame per shot on contact sheets, plus a text timeline of "
                    "cuts, speech, music and loudness. Everything runs on this machine.")
    ap.add_argument("video", nargs="?", help="video file (anything ffmpeg can read)")
    ap.add_argument("--from", dest="start", type=float, metavar="S", help="start of the span to look at, in seconds")
    ap.add_argument("--to", dest="end", type=float, metavar="S", help="end of the span, in seconds")
    ap.add_argument("--detail", choices=list(DETAIL), default="normal",
                    help="low: one frame per shot plus one every 8 s in long shots; normal: every 4 s; "
                         "high: every 2 s, the last frame of each shot, larger frames")
    ap.add_argument("--threshold", type=float, default=THRESHOLD,
                    help=f"how far above its surroundings a jump must be to count as a cut (default {THRESHOLD:g}; "
                         "lower finds more cuts)")
    ap.add_argument("--no-speech", action="store_true", help="skip the Whisper transcription")
    ap.add_argument("--no-sounds", action="store_true", help="skip music detection")
    ap.add_argument("--language", metavar="CODE", help="spoken language, e.g. en, es (default: detect it)")
    ap.add_argument("--whisper-model", default="small", metavar="NAME", help="faster-whisper model: tiny, base, small (default), medium...")
    ap.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto",
                    help="auto uses an NVIDIA GPU for Whisper and decoding if there is one with free memory (default)")
    ap.add_argument("--out", default="video-glance-out", metavar="DIR", help="where to write results and caches (default: ./video-glance-out)")
    ap.add_argument("--quiet", action="store_true", help="no progress messages on stderr")
    ap.add_argument("--fetch-models", action="store_true", help="download the sound model now (20 MB) and exit")
    ap.add_argument("--version", action="version", version=f"video-glance {__version__}")
    return ap


def main(argv=None) -> int:
    ap = build_parser()
    o = ap.parse_args(argv)
    try:
        if o.fetch_models:
            fetch_models()
            return 0
        if not o.video:
            ap.error("a video file is required")
        from .glance import glance
        text, dest, data = glance(o.video, o.start, o.end, o.detail, o.threshold, not o.no_speech, not o.no_sounds, o.out,
                                  o.language, o.whisper_model, o.device, o.quiet)
    except (GlanceError, SoundsUnavailable) as e:
        print(f"video-glance: {e}", file=sys.stderr)
        return 1
    print(text)
    print(f"\n(in {data['seconds']['total']:.0f} s · {Path(dest) / 'timeline.txt'})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
