"""Tests that need the models (music weights, Whisper) and the public-domain samples. They skip themselves when those are
not there: `python benchmarks/fetch_samples.py` gets the samples, `video-glance --fetch-models` the sound weights, and
`VIDEO_GLANCE_TEST_WHISPER=1` allows downloading the Whisper `tiny` model for the speech test."""
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402
from video_glance import glance, media, sounds  # noqa: E402

SAMPLES = Path(__file__).resolve().parent.parent / "benchmarks" / "samples"


def have_torch() -> bool:
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


needs_sounds = unittest.skipUnless(have_torch() and sounds.weights_path().exists(), "no torch or no sound weights (video-glance --fetch-models)")
needs_samples = unittest.skipUnless((SAMPLES / "musopen-morning.ogg").exists(), "no samples (python benchmarks/fetch_samples.py)")


@needs_sounds
class Music(unittest.TestCase):
    def share(self, x):
        return float((sounds.by_group(sounds.probabilities(x.astype(np.float32)))["music"] >= sounds.RELIABLE["music"]).mean())

    def test_a_tone_and_noise_are_not_music(self):
        t = np.arange(8 * sounds.HZ) / sounds.HZ
        self.assertEqual(self.share(0.2 * np.sin(2 * np.pi * 440 * t)), 0.0)
        self.assertEqual(self.share(np.random.default_rng(0).normal(0, 0.05, len(t))), 0.0)

    @needs_samples
    def test_music_is_music_and_read_speech_is_not(self):
        self.assertGreater(self.share(media.load_audio(SAMPLES / "musopen-morning.ogg", 20, 10, sounds.HZ)), 0.8)
        self.assertEqual(self.share(media.load_audio(SAMPLES / "librivox-munsell-02.mp3", 30, 20, sounds.HZ)), 0.0)

    @needs_samples
    def test_music_twelve_decibels_under_a_voice_is_still_heard(self):
        speech = media.load_audio(SAMPLES / "librivox-munsell-02.mp3", 30, 20, sounds.HZ)
        music = media.load_audio(SAMPLES / "army-band-auld-lang-syne.mp3", 5, 20, sounds.HZ)
        n = min(len(speech), len(music))
        speech, music = speech[:n], music[:n]
        rms = lambda x: float(np.sqrt((x ** 2).mean()))  # noqa: E731
        self.assertGreater(self.share(speech + music * (rms(speech) / rms(music)) * 10 ** (-12 / 20)), 0.6)

    def test_the_timeline_lists_the_music(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            video = synth.single(tmp / "v.mp4", synth.textured("testsrc2", 6), "anoisesrc=d=6:c=white:a=0.05:r=44100")
            text, _, data = glance(video, with_speech=False, out=tmp / "out", quiet=True)
            self.assertIn("SOUNDS", text)
            self.assertIn("nothing of the reliable kinds", text)
            self.assertEqual(set(data["sounds"]["seconds"]), set(sounds.GROUPS))


class Degrades(unittest.TestCase):
    def test_without_weights_and_offline_the_rest_still_works(self):
        saved = {k: os.environ.get(k) for k in ("VIDEO_GLANCE_HOME", "VIDEO_GLANCE_OFFLINE", "VIDEO_GLANCE_SOUND_WEIGHTS")}
        loaded, sounds._model = sounds._model, None          # another test may already have loaded the model
        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp = Path(tmp)
                os.environ["VIDEO_GLANCE_HOME"], os.environ["VIDEO_GLANCE_OFFLINE"] = str(tmp / "home"), "1"
                os.environ.pop("VIDEO_GLANCE_SOUND_WEIGHTS", None)
                video = synth.single(tmp / "v.mp4", synth.textured("testsrc2", 3), synth.tone(440, 3))
                text, _, data = glance(video, with_speech=False, with_sounds=True, out=tmp / "out", quiet=True)
                self.assertIn("sounds: not available", text)
                self.assertIsNone(data["sounds"])
                self.assertIn("SHOTS", text)
        finally:
            sounds._model = loaded
            for k, v in saved.items():
                os.environ.pop(k, None) if v is None else os.environ.__setitem__(k, v)


@unittest.skipUnless(os.environ.get("VIDEO_GLANCE_TEST_WHISPER") and (SAMPLES / "librivox-munsell-02.mp3").exists(),
                     "set VIDEO_GLANCE_TEST_WHISPER=1 and fetch the samples to run the speech test")
class Speech(unittest.TestCase):
    def test_read_speech_comes_back_with_timestamps_inside_the_span(self):
        from video_glance import speech
        with tempfile.TemporaryDirectory() as tmp:
            words, source = speech.transcribe(SAMPLES / "librivox-munsell-02.mp3", 30.0, 50.0, Path(tmp), "en", "tiny", "cpu")
        self.assertGreater(len(words), 30)
        self.assertTrue(all(30.0 <= w["start"] <= w["end"] <= 50.5 for w in words))
        self.assertEqual([w["start"] for w in words], sorted(w["start"] for w in words))
        self.assertIn("CPU", source)


if __name__ == "__main__":
    unittest.main()
