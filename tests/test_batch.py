"""Saving many photos at once: what may pass without a look, and random use."""
import base64
import random
import unittest
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from src.sessions import split_sessions
from src.state import blank_end
from src.storage import clean_log, clean_reviews, without_ends
from src.ui import batch as batch_page
from tests.helpers import as_points, render_face
from tests.test_sessions import make_end

ROOT = Path(__file__).resolve().parents[1]
PHOTO = "data:image/jpeg;base64," + base64.b64encode(cv2.imencode(".jpg", render_face())[1].tobytes()).decode()


def photo(index, points, **more):
    return {**blank_end(), "id": f"{index:012x}", "token": f"t{index}", "photo": PHOTO, "face_found": True,
            "points": points, "found": len(points), "ts": f"2026-12-20T10:{index:02d}:00+09:00", "source": "batch", **more}


def spots(seed, arrows=6, size=60):
    return as_points(np.random.default_rng(seed).normal(450, size, (arrows, 2)))


class SameEndTests(unittest.TestCase):
    def test_a_second_photo_is_noticed(self):
        rng = np.random.default_rng(2)
        for size in (20, 60, 110):
            points = spots(1, size=size)
            again = [{"x": p["x"] + rng.normal(0, 2), "y": p["y"] + rng.normal(0, 2)} for p in reversed(points)]
            self.assertTrue(batch_page._same_end(points, again))

    def test_tight_ends_are_not_taken_for_one(self):
        wrong = sum(batch_page._same_end(spots(i, 3, 10), spots(i + 1000, 3, 10)) for i in range(500))
        self.assertLess(wrong, 15)
        first, later = photo(1, spots(1)), photo(20, spots(1))
        self.assertFalse(batch_page._repeats(later, first))  # 19 minutes later
        self.assertTrue(batch_page._repeats({**later, "dated": False}, first))

    def test_photos_with_one_time_keep_their_order(self):
        ends = []
        for index in range(70):
            end = photo(0, spots(index), id=str(index), ts="2026-12-20T10:59:30+09:00")
            batch_page._keep_order(ends, end)
            ends.append(end)
        times = [end["ts"] for end in ends]
        self.assertEqual(times, sorted(set(times)))


class DeleteTests(unittest.TestCase):
    def test_a_summary_stays_until_its_session_is_gone(self):
        rng = np.random.default_rng(3)
        log = clean_log([make_end(rng, index) for index in range(3)])
        self.assertEqual(len(log), 3)
        ids = [entry["id"] for entry in split_sessions(log)[0].ends]
        reviews = clean_reviews([
            {"id": name, "ts": log[0]["ts"], "about": "", "title": "t", "summary": "s", "cue": "c", "plan": ["p"],
             "check": "c", "pages": "1", **more} for name, more in (("of", {"session": ids[0]}), ("all", {}))
        ])
        self.assertEqual(len(reviews), 2)
        rest, kept = without_ends(log, reviews, [ids[0]], ids)
        self.assertEqual(([e["id"] for e in rest], [r.get("session") for r in kept]), (ids[1:], [ids[1], None]))
        self.assertEqual(clean_reviews(kept), kept)
        rest, kept = without_ends(log, reviews, ids, ids)
        self.assertEqual((rest, [r["id"] for r in kept]), ([], ["all"]))


class OverviewTests(unittest.TestCase):
    def _app(self, ends, language="zh", **batch):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.session_state["settings"]["language"] = language
        app.session_state["batch"] = {"ends": ends, "arrows": 6, "left": 0, "turn": "x", "failed": 0, "notice": "", **batch}
        app.run()
        self.assertFalse(app.exception)
        return app

    @staticmethod
    def _labels(app):
        return [button.label for button in app.button]

    def test_more_arrows_than_set_are_never_saved_unseen(self):
        app = self._app([photo(1, spots(1)), photo(2, spots(2, 7))])
        self.assertIn(TEXT["batch_save"]["zh"].format(count=1), self._labels(app))

    def test_a_wrong_number_of_arrows_is_pointed_out(self):
        for language in ("ja", "en", "zh"):
            app = self._app([photo(i, spots(i, 5)) for i in range(4)], language)
            self.assertIn(TEXT["batch_arrows"][language].format(times=4, count=5, arrows=6), [item.value for item in app.info])

    def test_photos_without_a_date_can_get_their_day(self):
        import datetime
        app = self._app([photo(1, spots(1), dated=False), photo(2, spots(2), dated=False), photo(3, spots(3))])
        self.assertEqual(app.warning[0].value, TEXT["batch_undated"]["zh"].format(count=2))
        app.date_input[0].set_value(datetime.date(2026, 12, 13)).run()
        self.assertFalse(app.exception)
        self.assertEqual([end["ts"][:16] for end in app.session_state["batch"]["ends"]],
                         ["2026-12-13T10:01", "2026-12-13T10:02", "2026-12-20T10:03"])

    def test_a_page_open_during_an_update_goes_on(self):
        old = photo(1, spots(1))
        for name in ("called", "dated"):
            del old[name]
        app = self._app([old])
        app.session_state["settings"]["event"] = {"kind": "match", "name": "", "day": "2026-01-01"}
        del app.session_state["end"]["called"]
        app.run()
        self.assertFalse(app.exception)

    def test_random_use_never_breaks_or_loses_an_end(self):
        """Presses whatever is on the page, in any order."""
        for seed in range(6):
            pick = random.Random(seed)
            app = self._app([photo(i, spots(i, pick.choice((6, 6, 5, 7))), dated=pick.random() < 0.7,
                                   unsure=[1] if pick.random() < 0.3 else []) for i in range(6)], pick.choice(("ja", "en", "zh")))
            for _ in range(45):
                state = app.session_state
                actions = [button for button in app.button if not button.disabled]
                batch = state["batch"]
                choice = pick.random()
                deleted = False
                before = {entry["id"] for entry in state["log"]}
                if choice < 0.2 and batch and batch["ends"]:
                    state["end"] = pick.choice(batch["ends"])
                    app.run()
                elif choice < 0.3 and app.toggle:
                    pick.choice(list(app.toggle)).set_value(True).run()
                elif choice < 0.45:
                    state["history_view"] = pick.choice(("trends", "ends", "backup"))
                    if state["log"]:
                        state["open_session" if pick.random() < 0.5 else "open_end"] = (
                            [state["log"][0]["id"]] if pick.random() < 0.5 else state["log"][-1]["id"])
                        if not isinstance(state["open_session"] if "open_session" in state else [], list):
                            state["open_session"] = None
                        if "open_end" in state and isinstance(state["open_end"], list):
                            state["open_end"] = None
                    app.run()
                elif actions:
                    button = pick.choice(actions)
                    deleted = button.label in {*TEXT["delete_yes"].values()}
                    button.click().run()
                self.assertFalse(app.exception, seed)
                state = app.session_state
                now = {entry["id"] for entry in state["log"]}
                self.assertTrue(deleted or before <= now, seed)
                waiting = {end["id"] for end in state["batch"]["ends"]} if state["batch"] else set()
                self.assertFalse(waiting & now, seed)
                self.assertEqual(clean_log(state["log"]), state["log"])


if __name__ == "__main__":
    unittest.main()
