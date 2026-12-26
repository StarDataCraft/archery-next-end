import unittest

from src.scoring import score_end, score_point
from src.target_face import CANON_OUTER, get_face

FACE = get_face("80cm_10ring")


def at(fraction):
    return 450.0 + CANON_OUTER * fraction, 450.0


class ScoringTests(unittest.TestCase):
    def test_ring_centres(self):
        for score in range(1, 11):
            x, y = at((10.5 - score) / 10.0)
            self.assertEqual(score_point(x, y, FACE)["score"], score)

    def test_nine_near_the_eight_line_stays_nine(self):
        # The first version promoted any gold-coloured hit near a line to 10.
        self.assertEqual(score_point(*at(0.195), FACE)["score"], 9)

    def test_shaft_touching_the_line_scores_the_higher_ring(self):
        mm = 1 / 400  # the 80 cm face has a 400 mm radius
        outside_by_2_mm = at(0.2 + 2 * mm)
        self.assertEqual(score_point(*outside_by_2_mm, FACE, shaft_mm=5.5)["score"], 9)
        self.assertEqual(score_point(*outside_by_2_mm, FACE, shaft_mm=3.2)["score"], 8)

    def test_shaft_matters_more_on_a_small_face(self):
        x, y = at(0.21)
        self.assertEqual(score_point(x, y, get_face("122cm_10ring"))["score"], 8)
        self.assertEqual(score_point(x, y, get_face("40cm_10ring"))["score"], 9)

    def test_inner_ten_and_misses(self):
        result = score_end([(450, 450), at(0.08), at(1.05)], FACE, misses=1)
        self.assertEqual(result["labels"], ["X", "10", "M", "M"])
        self.assertEqual((result["total"], result["x_count"], result["avg"]), (20, 1, 5.0))

    def test_six_ring_face_has_no_four(self):
        x, y = at(0.65)
        self.assertEqual(score_point(x, y, FACE)["score"], 4)
        self.assertEqual(score_point(x, y, get_face("80cm_6ring"))["label"], "M")

    def test_line_calls_are_flagged(self):
        shaft = 5.5 / 2 / 400
        self.assertEqual(score_end([at(0.2 + shaft), at(0.25)], FACE)["close_calls"], [0])


if __name__ == "__main__":
    unittest.main()
