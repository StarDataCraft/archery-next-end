import unittest

import numpy as np

from src.evidence import compare_spread, entry_points, find_outlier, group_axis
from tests.helpers import as_points, group

RUNS = 600


class ChanceTests(unittest.TestCase):
    """False alarms on groups that differ only by luck must stay rare."""

    def setUp(self):
        self.rng = np.random.default_rng(7)

    def _rate(self, check):
        return sum(bool(check()) for _ in range(RUNS)) / RUNS

    def test_round_groups_rarely_look_directional(self):
        for ends in (1, 4):
            with self.subTest(ends=ends):
                rate = self._rate(lambda n=ends: group_axis([group(self.rng) for _ in range(n)])["axis"])
                self.assertLess(rate, 0.14)

    def test_ordinary_groups_rarely_have_an_outlier(self):
        self.assertLess(self._rate(lambda: find_outlier(group(self.rng))), 0.10)

    def test_unchanged_skill_is_rarely_called_progress(self):
        def verdict():
            before = [group(self.rng) for _ in range(5)]
            return compare_spread([group(self.rng)], before)["verdict"] != "unclear"

        self.assertLess(self._rate(verdict), 0.17)


class DetectionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(11)

    def test_a_real_axis_shows_once_ends_are_pooled(self):
        hits = sum(
            group_axis([group(self.rng, sx=40, sy=20) for _ in range(5)])["axis"] == "horizontal" for _ in range(200)
        )
        self.assertGreater(hits / 200, 0.85)

    def test_moving_the_sight_between_ends_is_not_spread(self):
        ends = [group(self.rng, centre=(x, 450.0)) for x in (300, 400, 500, 600)]
        self.assertLess(group_axis(ends)["ratio"], 2.0)

    def test_a_flyer_is_found(self):
        points = as_points([(446, 448), (451, 452), (454, 447), (448, 455), (452, 450), (610, 530)])
        self.assertEqual(find_outlier(points)["index"], 5)

    def test_real_improvement_is_recognised(self):
        before = [group(self.rng, sx=60, sy=60) for _ in range(5)]
        after = [group(self.rng, sx=25, sy=25) for _ in range(3)]
        result = compare_spread(after, before)
        self.assertEqual(result["verdict"], "improving")
        self.assertLess(result["change"], -0.3)

    def test_too_little_data(self):
        self.assertEqual(compare_spread([[]], [])["verdict"], "none")
        self.assertIsNone(group_axis([as_points([(1, 1)])])["axis"])
        self.assertIsNone(find_outlier(as_points([(0, 0), (0, 0), (900, 900)])))
        identical = as_points([(450, 450)] * 6)
        self.assertIsNone(find_outlier(identical))
        self.assertIsNone(group_axis([identical])["axis"])

    def test_points_of_version_one_logs(self):
        entry = {"scoring": {"details": [{"pt": {"x": 1.0, "y": 2.0}}, "bad"]}}
        self.assertEqual(entry_points(entry), [{"x": 1.0, "y": 2.0}])
        self.assertEqual(entry_points(None), [])


if __name__ == "__main__":
    unittest.main()
