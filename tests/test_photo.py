"""Accuracy on real photos that were not used to train the detector.

``arrow_tips.json`` holds the hand-marked entry points in photo pixels. Sources
and licences are listed in ``docs/detector.md``.
"""
import io
import json
import unittest
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from src.arrows import find_arrows
from src.locate import find_faces
from src.photo import PhotoError, analyze_photo, clean_points, decode_photo
from src.scoring import score_end
from src.target_face import get_face
from tests.helpers import render_face

FIXTURES = Path(__file__).parent / "fixtures"
TIPS = json.loads((FIXTURES / "arrow_tips.json").read_text())


def compare(photo, tips):
    """Hits, extra marks and errors in 1-ring radii."""
    face = find_faces(cv2.cvtColor(photo, cv2.COLOR_RGB2BGR))[0]
    truth = cv2.perspectiveTransform(np.array(tips, float).reshape(-1, 1, 2), face.to_unit).reshape(-1, 2)
    found = np.array([arrow[:2] for arrow in find_arrows(photo, face)]).reshape(-1, 2)
    errors, left = [], list(range(len(found)))
    for tip in truth:
        distances = [float(np.hypot(*(found[index] - tip))) for index in left]
        if distances and min(distances) < 0.05:
            errors.append(min(distances))
            left.pop(int(np.argmin(distances)))
    return len(errors), len(left), errors


class FaceTests(unittest.TestCase):
    def test_perspective_is_recovered_to_a_fraction_of_a_ring(self):
        truth = np.float32([[450, 450], [610, 380], [300, 620], [450, 200], [700, 650]]).reshape(-1, 1, 2)
        views = {
            "shifted": [[25, 10], [925, 10], [925, 910], [25, 910]],
            "from the left": [[30, 20], [870, 90], [870, 820], [30, 890]],
            "from below": [[80, 50], [820, 50], [890, 880], [10, 880]],
            "small": [[250, 250], [650, 250], [650, 650], [250, 650]],
        }
        square = np.float32([[0, 0], [900, 0], [900, 900], [0, 900]])
        for name, corners in views.items():
            with self.subTest(name):
                camera = cv2.getPerspectiveTransform(square, np.float32(corners))
                photo = cv2.warpPerspective(render_face(background=(240, 240, 240)), camera, (900, 900),
                                            borderValue=(90, 120, 140))
                face = find_faces(photo)[0]
                seen = cv2.perspectiveTransform(truth, camera)
                back = cv2.perspectiveTransform(seen.astype(float), face.to_unit).reshape(-1, 2) * 405 + 450
                self.assertLess(float(np.linalg.norm(back - truth.reshape(-1, 2), axis=1).max()), 7.0)

    def test_picture_without_a_target(self):
        rng = np.random.default_rng(0)
        for photo in (np.full((600, 800, 3), 128, np.uint8), rng.integers(0, 255, (400, 400, 3), np.uint8)):
            result = analyze_photo(photo)
            self.assertFalse(result.face_found)
            self.assertEqual(result.points, [])
            self.assertTrue(result.data_url.startswith("data:image/jpeg;base64,"))


class ArrowTests(unittest.TestCase):
    def test_empty_target_has_no_arrows(self):
        self.assertEqual(analyze_photo(render_face(background=(240, 240, 240))[:, :, ::-1].copy()).points, [])

    def test_unseen_photos(self):
        arrows = hits = extra = 0
        errors = []
        for name, entry in TIPS.items():
            found, wrong, distance = compare(decode_photo(str(FIXTURES / name)), entry["tips"])
            arrows, hits, extra = arrows + len(entry["tips"]), hits + found, extra + wrong
            errors += distance
        self.assertGreaterEqual(hits / arrows, 0.85)
        self.assertLessEqual(extra, 3)
        self.assertLess(float(np.median(errors)), 0.01)  # 4 mm on an 80 cm face

    def test_bad_light_and_compression(self):
        name = "outdoor_shade.jpg"
        photo = decode_photo(str(FIXTURES / name))
        buffer = io.BytesIO()
        Image.fromarray(photo).save(buffer, "JPEG", quality=30)
        versions = {
            "dark": (photo * 0.45).astype(np.uint8),
            "warm": np.clip(photo * [1.15, 1.0, 0.75], 0, 255).astype(np.uint8),
            "compressed": decode_photo(io.BytesIO(buffer.getvalue())),
        }
        for label, version in versions.items():
            with self.subTest(label):
                hits, extra, _ = compare(np.ascontiguousarray(version), TIPS[name]["tips"])
                self.assertGreaterEqual(hits, len(TIPS[name]["tips"]) - 2)
                self.assertLessEqual(extra, 2)

    def test_sample_photo_scores(self):
        result = analyze_photo(decode_photo(str(FIXTURES / "worn_target_five_arrows.jpg")), arrows_shot=5)
        self.assertTrue(result.face_found)
        scoring = score_end([(p["x"], p["y"]) for p in result.points], get_face("80cm_10ring"))
        self.assertEqual(sorted(scoring["scores"], reverse=True), [9, 9, 8, 8, 5])
        self.assertEqual(result.unsure, [])

    def test_doubtful_marks_only_fill_up_the_number_shot(self):
        photo = decode_photo(str(FIXTURES / "worn_target_five_arrows.jpg"))
        self.assertEqual(len(analyze_photo(photo, arrows_shot=3).points), 5)  # sure marks always count
        six = analyze_photo(photo, arrows_shot=6)
        self.assertEqual((len(six.points), len(six.unsure)), (6, 1))


class InputTests(unittest.TestCase):
    def test_unreadable_files(self):
        for data in (b"", b"not an image", b"\xff\xd8\xff"):
            with self.subTest(data=data), self.assertRaises(PhotoError):
                decode_photo(io.BytesIO(data))

    def test_large_photo_is_reduced(self):
        buffer = io.BytesIO()
        Image.new("RGB", (5000, 3000)).save(buffer, "JPEG")
        buffer.seek(0)
        self.assertLessEqual(max(decode_photo(buffer).shape), 2400)

    def test_points_from_the_browser_are_checked(self):
        points = [[10, 20], [float("nan"), 3], [-1, 5], [901, 5], "x", None, {"x": 1}, {"x": 1, "y": 2}]
        self.assertEqual(clean_points(points), [{"x": 10.0, "y": 20.0}, {"x": 1.0, "y": 2.0}])
        self.assertEqual(clean_points("nope"), [])


if __name__ == "__main__":
    unittest.main()
