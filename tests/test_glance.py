"""End to end on synthetic videos built with ffmpeg (cuts, a tone, noise, silence). Speech and sounds are off here: they
need models; see test_models.py."""
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import synth  # noqa: E402
from video_glance import glance, media


class Cuts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def look(self, video, **kw):
        return glance(video, with_speech=False, with_sounds=False, out=self.dir / "out", quiet=True, **kw)

    def test_three_colours_are_three_shots(self):
        v = synth.concat_video(self.dir / "colours.mp4", [synth.solid("red", 2), synth.solid("blue", 1), synth.solid("green", 3)],
                               synth.tone(440, 6))
        text, dest, data = self.look(v)
        self.assertEqual([(s["start"], s["end"]) for s in data["shots"]], [(0.0, 2.0), (2.0, 3.0), (3.0, 6.0)])
        self.assertEqual(len(data["frames"]), 3)
        self.assertTrue(all(Path(s).exists() for s in data["sheets"]))
        self.assertIn("3 shots (2 cuts)", text)
        self.assertTrue((dest / "timeline.txt").exists() and (dest / "glance.json").exists())
        self.assertEqual(json.loads((dest / "glance.json").read_text())["shots"], data["shots"])

    def test_textured_shots_cut_where_they_were_joined_and_nowhere_else(self):
        sources = [synth.textured("testsrc2", 3), synth.textured("gradients", 3), synth.textured("pan", 3),
                   synth.textured("testsrc2", 2)]
        v = synth.concat_video(self.dir / "textured.mp4", sources)
        _, _, data = self.look(v)
        self.assertEqual([s["start"] for s in data["shots"]], [0.0, 3.0, 6.0, 9.0])

    def test_one_long_moving_shot_has_no_cuts(self):
        v = synth.single(self.dir / "pan.mp4", synth.textured("pan", 8))
        _, _, data = self.look(v)
        self.assertEqual(len(data["shots"]), 1)

    def test_a_span_is_analysed_in_video_time(self):
        v = synth.concat_video(self.dir / "span.mp4", [synth.solid("red", 3), synth.solid("blue", 3), synth.solid("green", 3)])
        _, _, data = self.look(v, start=2.0, end=7.0)
        self.assertEqual([(s["start"], s["end"]) for s in data["shots"]], [(2.0, 3.0), (3.0, 6.0), (6.0, 7.0)])
        self.assertAlmostEqual(data["frames"][0]["t"], 2.3, delta=0.05)    # the first frame sits about 0.3 s into the shot

    def test_the_second_run_uses_the_cache(self):
        v = synth.concat_video(self.dir / "cache.mp4", [synth.solid("red", 2), synth.solid("blue", 2)])
        _, _, first = self.look(v)
        _, _, second = self.look(v)
        self.assertEqual(first["shots"], second["shots"])
        self.assertLess(second["seconds"]["total"], max(first["seconds"]["total"], 0.5))

    def test_a_video_without_audio_says_so(self):
        v = synth.concat_video(self.dir / "mute.mp4", [synth.solid("red", 2), synth.solid("blue", 2)])
        text, _, data = self.look(v)
        self.assertIn("no audio track", text)
        self.assertIsNone(data["speech"])


class Audio(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        cls.dir = Path(cls.tmp.name)

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def test_a_silence_in_the_middle_is_reported_with_its_times(self):
        soundtrack = synth.audio_sequence(self.dir / "s.wav", [synth.tone(440, 3), synth.silence(1.5), synth.tone(440, 3)])
        video = synth.concat_video(self.dir / "v.mp4", [synth.textured("testsrc2", 7.5)])
        v = synth.with_audio(self.dir / "silence.mp4", video, soundtrack)
        text, _, _ = glance(v, with_speech=False, with_sounds=False, out=self.dir / "out", quiet=True)
        warning = [line for line in text.splitlines() if line.strip().startswith("silence")]
        self.assertEqual(len(warning), 1, text)
        a, b = (float(t) for t in warning[0].split()[1].rstrip("s").split("-"))
        self.assertAlmostEqual(a, 3.0, delta=0.3)
        self.assertAlmostEqual(b, 4.5, delta=0.3)

    def test_loudness_follows_the_gain(self):
        levels = {}
        for name, volume in (("quiet", 0.05), ("loud", 0.5)):
            v = synth.single(self.dir / f"{name}.mp4", synth.textured("testsrc2", 4), synth.tone(440, 4, volume))
            levels[name], _ = media.loudness(v, 0, 4)
        self.assertAlmostEqual(levels["loud"] - levels["quiet"], 20.0, delta=1.0)    # a factor of 10 in amplitude is 20 dB

    def test_a_clipped_tone_has_a_true_peak_near_zero(self):
        v = synth.single(self.dir / "hot.mp4", synth.textured("testsrc2", 3), synth.tone(1000, 3, 12.0))   # volume 1 is -18 dBFS: 12 is clipped
        _, peak = media.loudness(v, 0, 3)
        self.assertGreater(peak, 0.0)                              # AAC overshoots a clipped tone: above 0 dBTP

    def test_the_cli_prints_the_timeline(self):
        v = synth.concat_video(self.dir / "cli.mp4", [synth.solid("red", 2), synth.solid("blue", 2)], synth.noise(4))
        r = subprocess.run([sys.executable, "-m", "video_glance", str(v), "--no-speech", "--no-sounds", "--quiet", "--out",
                            str(self.dir / "cli-out")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("2 shots (1 cuts)", r.stdout)
        self.assertIn("SHOTS", r.stdout)

    def test_a_missing_file_is_a_clean_error(self):
        r = subprocess.run([sys.executable, "-m", "video_glance", str(self.dir / "nope.mp4")], capture_output=True, text=True)
        self.assertEqual(r.returncode, 1)
        self.assertIn("no such file", r.stderr)
        self.assertNotIn("Traceback", r.stderr)


if __name__ == "__main__":
    unittest.main()
