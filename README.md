# video-glance

Let a language model **look at a video without uploading it**. `video-glance` turns a video (or a span of one) into

- **contact sheets** with one frame per shot, no repeats, each labelled with its number, second and shot, and
- a **text timeline** with the cuts, what is said (Whisper), whether music is playing, the loudness of each shot, and warnings about silences and clipping.

Models that cannot watch video or listen to audio can read the timeline, and open a sheet only when they need to see something. It is meant for checking edits (a render before delivery, two versions of a cut, a source clip you are about to use), and it is built as a skill for [Claude Code](https://claude.com/claude-code) (`skills/video-glance/SKILL.md`), though it is an ordinary command line tool.

Everything runs on your machine: ffmpeg, faster-whisper, a small audio-event model. Your video and audio are never sent anywhere. The only network traffic is a one-time download of model weights (see [Privacy](#privacy)).

![Contact sheet of a public-domain NASA video](docs/example-sheet.jpg)

*One of the two sheets for a 112 s video (45 shots, 51 frames; a frame every 2 s would be 56). Green bar: first frame of a shot. Video: "NASA Minute, Sept 19, 2025", public domain.*

## What it prints

```
$ video-glance nasa-minute.webm
GLANCE nasa-minute-2025-09-19.webm · 0.0-111.6 s · 1080x1080 · detail normal
45 shots (44 cuts) · 51 frames on 2 sheet(s); one frame every 2 s would be 56
  video-glance-out/nasa-minute-2025-09-19/0.0-111.6-normal/sheet-1.jpg  (#1-#36)
  video-glance-out/nasa-minute-2025-09-19/0.0-111.6-normal/sheet-2.jpg  (#37-#51)
sounds: EfficientAT mn10_as (AudioSet, local); only the reliable ones (music), with confidence 0-1. Not shown (...): laughter, applause, ...
  music: under speech it is only heard if it sits within about 12 dB of the voice: not seeing it does not prove it is not playing
loudness: -20.9 LUFS integrated · true peak -5.2 dBTP · per shot, typical level in dBFS
speech: Whisper small (CPU)

SOUNDS
     0.0-107.0  music (0.93)

SHOTS
S1     0.0-7.9     7.9 s  frames #1, #2
      says: «New cargo deliveries at the space station to training for future moon landings. It's been a busy week for NASA. ...»
      sounds: music 0.90
      level: -22 dB
S2     7.9-13.7    5.8 s  frames #3, #4  <- cut
      says: «week's progress mission, NASA followed up with the launch of the first Northrop Grumman Cygnus XL cargo vehicle»
...
S41   86.4-87.2    0.8 s  frames #44  <- cut · looks like the previous shot (a jump cut in the same framing?) · shot under 1 s
...
SOUND WARNINGS
  silence 106.8-108.7 s (below -50 dBFS)
  silence 109.1-110.8 s (below -50 dBFS)

Not visible here: motion inside a shot (only still frames are sampled), tone of voice, or whether a cut 'feels' right. Say so; do not assume.
```

It also writes `timeline.txt`, the sheets and `glance.json` (shots, frames, words with timestamps, per-second music scores) under `video-glance-out/<video name>/<from>-<to>-<detail>/`. Results and intermediate data are cached per file and span, so asking again is quick.

## What it cannot see

Say this to whoever (or whatever) reads the timeline:

- **Motion inside a shot.** Only still frames are sampled. A fast pan, someone crossing the frame, a one-instant blur or a half-finished gesture between two frames do not show up.
- **Tone of voice and delivery.** Whisper gives words, not whether they sound tired, hesitant or cheerful. It also makes mistakes with names, noise and overlapping voices.
- **Whether something "feels" right:** rhythm, emotion, whether a cut works.
- **Slow dissolves and fades.** A cut is a jump in the picture. Dissolves of 0.8 s or more are not reported as cuts (see the measurements).
- **Most sounds.** Only music is reported. Laughter, vehicles, engines, bangs and the like are computed by the sound model but not shown, because they were not accurate enough in the author's own earlier tests to trust. Music under speech is only found if it is within roughly 12 dB of the voice.

## Install

You need Python 3.10+ and **ffmpeg** (with `ffprobe`) on your `PATH`.

```bash
git clone <this repository> && cd video-glance
pip install -e .                    # cuts, frames, loudness, speech (faster-whisper)
pip install -e ".[sounds]"          # + music detection (torch)
```

`torch` is big: on Linux, `pip install torch --index-url https://download.pytorch.org/whl/cpu` first gives you the small CPU build, and it is all the music detection needs. Without torch, `video-glance` runs and says that sounds are not available.

**GPU (optional).** Whisper runs on an NVIDIA GPU if there is one with about 1.5 GB free (`--device auto`, the default; `--device cpu` never touches it). The CUDA 12 / cuDNN 9 libraries come from `pip install -e ".[gpu]"`. Frame decoding also tries NVDEC and falls back to the CPU. The music model always runs on the CPU.

```bash
video-glance clip.mp4                                  # the whole video
video-glance clip.mp4 --from 28 --to 43                # only a span (long files: always do this)
video-glance clip.mp4 --detail high                    # a frame every 2 s plus each shot's last frame, larger frames
video-glance clip.mp4 --no-speech --no-sounds          # cuts, frames and loudness only
video-glance clip.mp4 --language es --whisper-model medium
video-glance --fetch-models                            # download the music weights now (20 MB)
```

| Option | |
|---|---|
| `--from S`, `--to S` | span to look at, in seconds (timestamps stay in video time) |
| `--detail low\|normal\|high` | one frame per shot plus fillers in long shots every 8 s / 4 s / 2 s; `high` adds the last frame of each shot and uses larger frames |
| `--threshold N` | how far above its surroundings a jump must be to count as a cut (default 3; lower finds more) |
| `--no-speech`, `--no-sounds` | skip Whisper / music detection |
| `--language CODE`, `--whisper-model NAME` | Whisper language (default: detect) and size (`tiny`, `base`, `small` default, `medium`, ...) |
| `--device auto\|cpu\|cuda` | where Whisper and frame decoding run |
| `--out DIR` | where results and caches go (default `./video-glance-out`) |
| `--quiet` | no progress messages |

From Python:

```python
from video_glance import glance
text, out_dir, data = glance("clip.mp4", start=0, end=60, detail="normal")
```

### As a Claude Code skill

Copy `skills/video-glance/` into `.claude/skills/` of your project (or `~/.claude/skills/` for every project). The skill tells the model when to use the tool, how to read the timeline, and what it must admit it cannot check.

## How it works

- **Cuts.** Every frame is reduced to 80x80, converted to HSV at 25 fps and compared with the previous one. A cut is a frame whose change is the largest within +-3 frames, above 0.06, and 3 times the median change of the surrounding +-12 frames, so a pan or a person walking through the frame does not cut. A small jump must also stand out against what follows it (a camera that starts moving is not a cut). Two jumps closer than 0.3 s are one transition. The last 3 frames never cut.
- **Frames.** One per shot (about 0.3 s in, past any transition) and, in long shots, a filler every few seconds only if it differs from the last frame kept in that shot. A shot that resembles the previous one is flagged as a possible jump cut.
- **Speech.** [faster-whisper](https://github.com/SYSTRAN/faster-whisper), `small` by default, with word timestamps, voice-activity filtering and the words assigned to the shot containing their midpoint.
- **Music.** [EfficientAT](https://github.com/fschmid56/EfficientAT) `mn10_as` (AudioSet) on the CPU. Each second is judged with a 3 s window centred on it, padded with silence to the 10 s the model was trained on (shorter unpadded windows make it return garbage). Only music (score >= 0.3) is shown.
- **Loudness.** RMS per 0.1 s (typical level per shot), integrated LUFS and true peak from ffmpeg's `ebur128`. Warnings: silence of 0.5 s or more below -50 dBFS, and a true peak above 0 dBTP.

## Measurements

Measured on a Linux laptop (8 threads, 7 GB of RAM, GTX 1650), Python 3.12, ffmpeg 6.1, torch 2.15 CPU. The machine was busy with other jobs during all the timings (load average 6-12), so read them as "this is the order of magnitude", not as benchmarks. The scripts are in `benchmarks/`; nothing uses private material.

**Cuts, synthetic videos** (`python benchmarks/run.py cuts`; ffmpeg test patterns, solid colours and a panning camera, joined with hard cuts; a found cut counts if it is within 0.2 s of the real one). These check that the logic works. They are easy, so they say little about real footage.

| Videos | Real cuts | Found | Missed | Invented | Mean timing error |
|---|---|---|---|---|---|
| 20 | 80 | 79 | 1 | 0 | 0.044 s |

The missed cut joins a pan that happens to end on a blue area to a solid blue shot. Three 10 s videos with no cut (a pan at 150 px/s, a smooth gradient, a counter-and-sweeps pattern): 0 cuts found in each. Dissolves between two different pictures: 0.1 and 0.2 s found (as one cut near its centre), 0.4 s found in some encodes of the same video and not others, 0.8 s and 1.5 s not found.

**Real public-domain videos** (`python benchmarks/fetch_samples.py`, then `video-glance <file>`; sources and licenses below). I did not label their cuts by hand, so I do not claim precision or recall on real footage; I looked at the sheets and the shots are distinct pictures.

| Video | Length | Shots | Frames (a frame every 2 s) | Notes |
|---|---|---|---|---|
| Moon transit of the sun (one take, no sound) | 8 s | 1 | 1 (4) | no cut invented |
| NASA Minute, 19 Sept 2025 (edited, narration and music) | 112 s | 45 | 51 (56) | music found 0-107 s; two silences at the end; several shots under 1 s |
| NASA HRP One-Year Mission, physical performance (interview and b-roll) | 92 s | 19 | 29 (46) | music found throughout; true peak +0.2 dBTP warning |

**Music under speech** (`python benchmarks/run.py music`): 55 s of read public-domain speech with a public-domain music track looped underneath at a stated level relative to the voice (RMS over the whole span), three tracks. Share of seconds flagged as music, where music is present in every second:

| Music vs. voice | Morning (Grieg, orchestra) | In the Hall of the Mountain King (orchestra) | Auld Lang Syne (brass band) | mean |
|---|---|---|---|---|
| music alone | 100% | 98% | 100% | 99% |
| -6 dB | 100% | 89% | 100% | 96% |
| -12 dB | 100% | 78% | 100% | 93% |
| -18 dB | 100% | 42% | 100% | 81% |
| -24 dB | 96% | 13% | 98% | 69% |
| -30 dB | 84% | 0% | 95% | 59% |

False alarms on the same span: speech alone 0%, a 440 Hz tone 0%, white noise 0%. The spread between tracks is large (one track is quiet for long stretches, so its average level is a poor guide to what is audible), and an earlier test with a different voice and different music (not published) found less: about 70% at -12 dB and 40% at -18 dB. Treat the table as indicative: not seeing "music" under a voice does not prove there is none.

**Speed** (CPU, 4 threads, a busy machine): music detection about 5 s per minute of audio; Whisper `tiny` about 8 s and `small` about 46 s per minute of speech; the cuts-and-frames part took 12 s for the 92 s 640x360 video and 61 s for the 112 s 1080x1080 one (VP9 decoded on the CPU). Whole runs of the 92 s video: 87 s and 180 s on two runs under different load, 31 s with Whisper `small` on the GTX 1650 (without music detection); asking again for the same file and span: about 5 s. Peak memory about 1.1 GB.

**Tests.** `python -m unittest discover -s tests` (30 tests, about 70 s): cut logic on synthetic change curves, frame choice, silences and true peak, end-to-end runs on ffmpeg-generated videos (cuts, a tone, noise, a silence in the middle, a clipped tone), the CLI, and, when the models and samples are present, music detection and the fallback when the weights are missing. A speech test runs with `VIDEO_GLANCE_TEST_WHISPER=1`.

## Privacy

- Your video and audio are processed locally and never leave the machine.
- Two one-time downloads happen on first use, and nothing is sent in them: the music weights (20 MB, from the EfficientAT GitHub release, SHA-256 checked, into `~/.cache/video-glance`, or `$VIDEO_GLANCE_HOME`) and the Whisper model (`small` is 486 MB, from the Hugging Face Hub, by faster-whisper). Set `VIDEO_GLANCE_OFFLINE=1` to forbid downloads of the music weights, and `HF_HUB_OFFLINE=1` for Whisper. `--no-speech --no-sounds` needs neither.
- Output goes in `./video-glance-out` by default. It contains frames of your video, so keep it out of version control.

## Licenses

video-glance is **MIT** (`LICENSE`). Everything it includes, calls or downloads, and what to check before using it commercially, is in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md). In short:

- **Included code:** EfficientAT (MIT), itself adapted from torchvision's MobileNetV3 (BSD-3-Clause) with a helper from the TensorFlow models repository (Apache-2.0); notices kept.
- **Dependencies** (installed by pip, not included): numpy (BSD-3-Clause), Pillow (MIT-CMU), faster-whisper (MIT) and its dependencies (MIT, BSD-3-Clause, Apache-2.0), torch (BSD-3-Clause). The optional `gpu` extra pulls NVIDIA's cuBLAS and cuDNN, which have NVIDIA's own license. ffmpeg is a separate program you install (LGPL or GPL, depending on the build).
- **Weights, downloaded and not redistributed here:** Whisper `small` for CTranslate2 (MIT). EfficientAT `mn10_as`: the repository is MIT but the release publishes the weights without a separate license, and they were initialised from an ImageNet model and trained on AudioSet, whose data have their own terms (AudioSet annotations CC BY 4.0, ontology CC BY-SA 4.0, the audio belongs to its YouTube uploaders; ImageNet's terms of access are for non-commercial research and education). Nothing prevents publishing this repository, because the weights are not in it. If you use the music detection **commercially**, check that provenance yourself, or run with `--no-sounds`.
- **Test material** (not in the repository, fetched by `benchmarks/fetch_samples.py` from Wikimedia Commons, where each page states the license): NASA videos "NASA Minute Sept 19, 2025", "Moon transit of sun large" and "NASA HRP One-Year Mission: Physical Performance" (public domain); "A Color Notation" read for LibriVox (CC0); Musopen recordings "Morning" and "In the Hall of the Mountain King" (public domain); "Auld Lang Syne" by the US Army Band (public domain, US government work). The example sheet in `docs/` is a frame grid from the first NASA video.

## Related projects

Others let a coding agent watch a video, and some also run locally. As of their READMEs in December 2026: [claude-real-video](https://github.com/HUANGCHIHHUNGLeo/claude-real-video) (scene-change frames, deduplication and a transcript, locally, MIT), [claude-popcorn](https://github.com/haithamelmengad/claude-popcorn) (an MCP server with scene-change frames and local Whisper), and [claude-video](https://github.com/bradautomates/claude-video) (`/watch`: frames and a transcript; captions first, with optional local or hosted transcription). video-glance does not claim to be the only local one. It differs in what it reports besides frames and words: a timeline per shot with cuts, jump-cut and very-short-shot flags, music, per-shot loudness, integrated loudness, true peak and silence warnings, aimed at checking an edit, and in saying plainly what it cannot see.
