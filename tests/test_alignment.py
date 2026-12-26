import unittest
from pathlib import Path

import cv2
import numpy as np

from src.alignment import refine_alignment
from src.photo import analyze_photo, decode_photo
from src.scoring import score_end
from src.target_face import get_face
from tests.helpers import render_face

FIXTURE = Path(__file__).parent / "fixtures" / "worn_target_five_arrows.jpg"
IDENTITY = np.array([[1.0, 0, 0], [0, 1.0, 0]])


class AlignmentTests(unittest.TestCase):
    def _view(self, corners):
        """Photograph a clean face so that its corners land on ``corners``."""
        square = np.float32([[0, 0], [900, 0], [900, 900], [0, 900]])
        camera = cv2.getPerspectiveTransform(square, np.float32(corners))
        return camera, cv2.warpPerspective(render_face(), camera, (900, 900), borderValue=(90, 120, 140))

    def test_perspective_is_recovered_to_a_fraction_of_a_ring(self):
        truth = np.float32([[450, 450], [610, 380], [300, 620], [450, 200], [700, 650]]).reshape(-1, 1, 2)
        views = {
            "shifted": [[25, 10], [925, 10], [925, 910], [25, 910]],
            "from the left": [[30, 20], [870, 90], [870, 820], [30, 890]],
            "from below": [[80, 50], [820, 50], [890, 880], [10, 880]],
            "smaller": [[50, 50], [850, 50], [850, 850], [50, 850]],
        }
        for name, corners in views.items():
            with self.subTest(name):
                camera, photo = self._view(corners)
                seen = cv2.perspectiveTransform(truth, camera).reshape(-1, 2)
                result = refine_alignment(photo, IDENTITY)
                self.assertTrue(result.refined, result.debug)
                error = np.linalg.norm(np.array(result.map_points(seen)) - truth.reshape(-1, 2), axis=1)
                self.assertLess(float(error.max()), 6.0)  # one ring is 40.5

    def test_real_photo_boundaries_line_up(self):
        photo = analyze_photo(decode_photo(str(FIXTURE)), arrows=6)
        debug = photo.debug["alignment"]
        self.assertTrue(debug["refined"])
        self.assertLess(debug["error_after"], 0.01)
        self.assertLess(debug["error_after"], debug["error_before"] / 3)
        self.assertNotIn("alignment_uncertain", photo.quality["flags"])

    def test_real_photo_scores_match_the_printed_rings(self):
        # Read off the photo by eye: two in the red 8, two in gold (one touching
        # its outer line), one on the blue/black line, which counts as 5.
        photo = analyze_photo(decode_photo(str(FIXTURE)), arrows=6)
        scoring = score_end([(p["x"], p["y"]) for p in photo.points], get_face("80cm_10ring"))
        self.assertEqual(sorted(scoring["scores"], reverse=True), [9, 9, 8, 8, 5])

    def test_photo_without_a_target_keeps_the_rough_alignment(self):
        result = refine_alignment(np.full((900, 900, 3), 128, dtype=np.uint8), IDENTITY)
        self.assertFalse(result.refined)
        self.assertIsNone(result.error)
        self.assertEqual(result.map_points([(10.0, 20.0)]), [(10.0, 20.0)])
        self.assertEqual(result.map_points([]), [])


if __name__ == "__main__":
    unittest.main()
