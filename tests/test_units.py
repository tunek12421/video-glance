"""Pure logic, no video files: cut detection on synthetic change curves, frame choice, silences and sound events."""
import unittest

import numpy as np

from video_glance import cuts, frames, sounds, timeline


def motion(n, seed=0, level=0.02):
    """Frame-to-frame change of a shot with a bit of movement."""
    return np.abs(np.random.default_rng(seed).normal(level, level / 3, n)).astype(np.float32)


class CutDetection(unittest.TestCase):
    def test_hard_cut_and_transition(self):
        d = motion(300)
        d[50] = 0.2
        d[120] = 0.25
        d[200], d[204] = 0.2, 0.18                 # tiles: two jumps 0.16 s apart, one transition
        found = cuts.detect(d)
        self.assertEqual([c["i"] for c in found], [50, 120, 200])
        self.assertAlmostEqual(cuts.shots_from(found, 300, 0.0)[3]["transition"], 0.16)

    def test_a_pan_does_not_cut(self):
        d = motion(300)
        d[100:160] = motion(60, 1, 0.09)           # the camera moves fast for 2.4 s: a lot of change, but steady
        self.assertEqual(cuts.detect(d), [])

    def test_a_camera_that_starts_moving_does_not_cut_but_a_cut_in_motion_does(self):
        d = motion(300, 0, 0.015)
        d[100:] = motion(200, 1, 0.07)             # still, then suddenly moving: a 0.1 jump and then plenty of change
        d[100] = 0.1
        self.assertEqual(cuts.detect(d), [])
        d[200] = 0.25                              # a real cut inside the moving part
        self.assertEqual([c["i"] for c in cuts.detect(d)], [200])

    def test_the_odd_last_frame_does_not_cut(self):
        d = motion(200)
        d[198] = 0.3                               # the camera leaves a different frame when it stops
        self.assertEqual(cuts.detect(d), [])

    def test_a_short_shot_is_kept(self):
        d = motion(200)
        d[80], d[105] = 0.2, 0.2                   # a shot of 1 s
        shots = cuts.shots_from(cuts.detect(d), 200, 10.0)
        self.assertEqual([(s["start"], s["end"]) for s in shots], [(10.0, 13.2), (13.2, 14.2), (14.2, 18.0)])

    def test_threshold_changes_what_counts(self):
        d = motion(300)
        d[100] = 0.1                               # 5x the typical change, above the minimum
        self.assertEqual([c["i"] for c in cuts.detect(d, threshold=3.0)], [100])
        self.assertEqual(cuts.detect(d, threshold=8.0), [])

    def test_hsv_distance_is_zero_for_equal_frames_and_large_for_a_colour_swap(self):
        red = np.zeros((4, 4, 3), np.uint8)
        red[..., 0] = 255
        blue = np.zeros((4, 4, 3), np.uint8)
        blue[..., 2] = 255
        a, b = cuts.hsv(red), cuts.hsv(blue)
        self.assertEqual(float(cuts.distance(a, a)), 0.0)
        self.assertGreater(float(cuts.distance(a, b)), cuts.MIN_CHANGE)   # red to blue: the hue moves a third of the circle


class FrameChoice(unittest.TestCase):
    def test_one_frame_per_shot_and_fillers_without_repeats(self):
        n = 400                                    # 16 s: a still shot of 8 s and another that changes halfway
        x = np.zeros((n, 4, 4, 3), np.float32)
        x[200:300, ..., 2] = 0.5
        x[300:, ..., 2] = 1.0
        shots = cuts.shots_from([{"i": 200, "end": 200}], n, 0.0)
        chosen = frames.choose(shots, x, "normal")
        self.assertEqual([(c["shot"], c["first"]) for c in chosen], [(1, True), (2, True), (2, False)])
        self.assertGreaterEqual(chosen[2]["i"], 300)    # the filler that is left is the one after the change

    def test_high_detail_adds_the_last_frame(self):
        x = np.zeros((200, 4, 4, 3), np.float32)
        x[150:190, ..., 2] = 0.5                   # the picture changes twice inside the only shot
        x[190:, ..., 2] = 1.0
        shots = cuts.shots_from([], 200, 0.0)
        low = frames.choose(shots, x, "low")
        high = frames.choose(shots, x, "high")
        self.assertEqual(len(low), 1)
        self.assertGreater(len(high), len(low))
        self.assertEqual(high[-1]["i"], 198)


class Loudness(unittest.TestCase):
    def test_silence_of_half_a_second(self):
        level = np.full(50, -20.0)
        level[10:16] = -60                         # 0.6 s: warned
        level[30:33] = -60                         # 0.3 s: not
        self.assertEqual(timeline.warnings(level, -1.5, 100.0), ["silence 101.0-101.6 s (below -50 dBFS)"])

    def test_true_peak(self):
        self.assertIn("true peak of +0.8 dBTP", timeline.warnings(np.full(10, -20.0), 0.8, 0.0)[0])
        self.assertEqual(timeline.warnings(np.full(10, -20.0), -1.0, 0.0), [])


class SoundEvents(unittest.TestCase):
    def test_events_join_across_a_one_second_gap(self):
        g = {"music": np.array([0.9, 0.9, 0.1, 0.9, 0.1, 0.1, 0.8])}
        ev = sounds.events(g, 5.0)
        self.assertEqual([(e["start"], e["end"]) for e in ev], [(5.0, 9.0), (11.0, 12.0)])

    def test_every_group_index_exists_in_audioset(self):
        for name, idx in sounds.GROUPS.items():
            self.assertTrue(all(0 <= i < 527 for i in idx), name)
        self.assertTrue(set(sounds.RELIABLE) <= set(sounds.GROUPS))


if __name__ == "__main__":
    unittest.main()
