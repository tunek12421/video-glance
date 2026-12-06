---
name: video-glance
description: Look at a video (a render, a source clip, a span of either) with `video-glance`, which gives one frame per shot on contact sheets plus a text timeline of cuts, what is said, music and loudness, all computed locally. Use it before delivering a render, to compare two versions of an edit, or to scout footage. It cannot judge motion inside a shot, tone of voice or whether something "feels" right.
---

# Looking at a video with `video-glance`

You cannot watch video or listen to audio. `video-glance` gives you the closest thing without uploading anything: one frame for each shot, with no repeats, and what happens in each shot as text.

```
video-glance <video> [--from S] [--to S] [--detail low|normal|high]
```

It prints the timeline and the paths of the contact sheets (`sheet-1.jpg`, ...), and writes `timeline.txt`, the sheets and `glance.json` under `./video-glance-out/<video name>/<from>-<to>-<detail>/`. **Read the text first and open a sheet only when you need to look at something.** Each cell of a sheet shows `#n`, the second and the shot (`S3`); the first frame of every shot has a green bar on its left edge. The first run on a 90 s video takes from half a minute (Whisper on a GPU) to a few minutes (CPU only); asking again for the same file and span takes a few seconds (cached).

- `--detail low`: one frame per shot, and one every 8 s in long shots. For a quick pass.
- `--detail normal` (default): one every 4 s in long shots.
- `--detail high`: one every 2 s plus the last frame of each shot, larger frames. For a short span you have to inspect closely.
- Long files (a 10 minute interview): ask only for the span you need with `--from` and `--to`.
- `--no-speech` and `--no-sounds` skip the transcription and the music detection when you only need the cuts.

## When to use it

1. **Before delivering a render.** Run it on the output and compare with the edit plan: the number of shots and where the cuts fall should match the takes and overlays you placed. An extra cut is usually an effect (zoom, wipe, closing card); a shot under 1 s that the plan does not have is a bug. Also check that music plays where it should, that there are no unplanned silences, and the true peak.
2. **To compare two versions.** Run it on both and compare the timelines shot by shot: which cuts moved, which shot changed (open those two frames), which sentence landed in a different shot, where the loudness changed.
3. **To scout footage for an edit.** `video-glance <clip> --from <s> --to <s>` on every span you intend to use: is there a cut or an abrupt movement inside it, is there background music (often a radio) that will clash with the music you add, what exactly is said.

## Reading the timeline

- **SHOTS**: each shot with its seconds, duration, frames (`#n`) and whether it starts with a cut or a transition. "looks like the previous shot" warns of a possible jump cut in the same framing. "shot under 1 s" warns of a shot that is barely visible.
- **says**: the words Whisper heard in that shot. Transcription errors happen, especially with names, noise and overlapping voices.
- **SOUNDS / sounds**: only what proved reliable: **music**, with its confidence 0-1. Under speech, music is only detected if it sits within about 12 dB of the voice, so no "music" in a shot with speech does **not** prove there is none. In a raw clip, "music" is often a radio or a shop speaker.
- **level**: the typical level of each shot in dBFS, and at the top the integrated LUFS and the true peak.
- **SOUND WARNINGS**: silences of half a second or more, and a true peak above 0 dBTP.

## What it cannot see, and what to say about it

- **Motion inside a shot**: you only get still frames. A sudden pan, someone crossing the frame, a one-instant blur or a half-finished gesture between two frames do not show up.
- **Tone of voice and delivery**: Whisper gives words, not whether they sound tired, hesitant or cheerful.
- **Whether something "feels" right**: rhythm, emotion, whether a cut works.
- **Laughter, street noise, engines, bangs and whooshes**: the sound model computes them, but they were not accurate enough to show. Not seeing them does not mean they are absent.

When a conclusion of yours depends on something in this list, say so: "I cannot check this with video-glance; someone has to watch second X." Do not guess.
