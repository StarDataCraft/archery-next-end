"""Runs the real app without a browser, starting from a confirmed end."""
import base64
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from src.state import blank_end
from src.storage import clean_log, clean_reviews
from tests.helpers import as_points, render_face
from tests.test_insights import make_history

APP = str(Path(__file__).parent.parent / "app.py")
POINTS = as_points([(520, 380), (531, 372), (517, 391), (540, 384), (528, 396), (524, 369)])


def make_full_history():
    log = make_history(np.random.default_rng(2), 5, 6, shift=(-50, 0), cue="string_vertical")
    for index, entry in enumerate(log):
        entry["scoring"]["scores"] = [8, 8, 7, 7, 6, 6]
        entry["distance_m"] = 18 if index < 3 else 30
        entry["note"] = "肩膀 *有点* 高"
    return log


class AppTests(unittest.TestCase):
    def _app(self, language="zh", points=()):
        app = AppTest.from_file(APP, default_timeout=30).run()
        app.session_state["settings"]["language"] = language
        app.session_state["end"]["source"] = "manual"
        app.session_state["end"]["points"] = list(points)
        app.run()
        self.assertFalse(app.exception)
        return app

    def _button(self, app, key, language="zh"):
        return next(button for button in app.button if button.label == TEXT[key][language])

    def test_recording_two_ends_in_every_language(self):
        for language in ("ja", "en", "zh"):
            with self.subTest(language):
                app = self._app(language, POINTS)
                self._button(app, "save_end", language).click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state["log"]), 1)
                self.assertTrue(app.session_state["end"]["confirmed"])
                self._button(app, "next_end", language).click().run()
                app.session_state["end"]["points"] = list(POINTS)
                app.run()
                self._button(app, "save_end", language).click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state["log"]), 2)

    def test_editing_after_saving_does_not_add_a_second_end(self):
        app = self._app(points=POINTS)
        self._button(app, "save_end").click().run()
        self._button(app, "edit_end").click().run()
        self._button(app, "save_end").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(len(app.session_state["log"]), 1)

    def test_a_note_belongs_to_one_end(self):
        app = self._app(points=POINTS)
        next(item for item in app.text_input if "教练" in item.label).set_value("手往外弹").run()
        self._button(app, "save_end").click().run()
        self.assertEqual(app.session_state["log"][0]["note"], "手往外弹")
        self._button(app, "next_end").click().run()
        app.session_state["end"]["points"] = list(POINTS)
        app.run()
        self.assertEqual([item.value for item in app.text_input if "教练" in item.label], [""])

    def test_an_incomplete_end_needs_an_explicit_miss(self):
        app = self._app(points=POINTS[:4])
        self.assertTrue(self._button(app, "save_end").disabled)
        app.toggle[0].set_value(True).run()
        self.assertFalse(self._button(app, "save_end").disabled)
        self._button(app, "save_end").click().run()
        self.assertEqual(app.session_state["log"][0]["scoring"]["misses"], 2)

    def test_an_end_that_missed_entirely_is_still_recorded(self):
        app = self._app()
        app.toggle[0].set_value(True).run()
        self._button(app, "save_end").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["log"][0]["scoring"]["total"], 0)

    def test_history_pages_open_in_every_language(self):
        for language in ("ja", "en", "zh"):
            app = self._app(language)
            log = clean_log(make_full_history())
            app.session_state["log"] = log
            app.session_state["reviews"] = clean_reviews([{
                "id": "r", "ts": log[-1]["ts"], "summary": "s", "title": "t", "cue": "c", "check": "k", "plan": ["a", "b"],
            }])
            app.session_state["end"]["source"] = "batch"
            app.run()
            self.assertFalse(app.exception)
            for view in ("trends", "ends", "backup"):
                with self.subTest(language=language, view=view):
                    app.session_state["history_view"] = view
                    app.run()
                    self.assertFalse(app.exception)
            app.session_state["history_view"] = "ends"
            app.session_state["open_end"] = log[3]["id"]
            app.run()
            self.assertFalse(app.exception)
            self._button(app, "delete_yes", language).click().run()
            self.assertEqual(len(app.session_state["log"]), len(log) - 1)

    def _batch(self, language="zh"):
        """Three photos already read: two clear ones, one with an arrow missing."""
        app = self._app(language)
        picture = "data:image/jpeg;base64," + base64.b64encode(
            cv2.imencode(".jpg", render_face())[1].tobytes()).decode()
        ends = []
        for index, points in enumerate((POINTS, as_points(np.random.default_rng(1).normal(450, 60, (6, 2))), POINTS[:5])):
            ends.append({**blank_end(), "id": f"photo{index}", "token": f"t{index}", "photo": picture, "face_found": True,
                         "points": points, "found": len(points), "ts": f"2026-12-20T10:0{index}:00+09:00"})
        app.session_state["end"]["source"] = "photo"
        app.session_state["batch"] = {"ends": ends, "arrows": 6, "left": 0, "turn": "x", "failed": 0, "notice": ""}
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_a_batch_is_saved_and_shown_as_one_session(self):
        for language in ("ja", "en", "zh"):
            with self.subTest(language):
                app = self._batch(language)
                app.session_state["settings"]["event"] = {
                    "kind": "match", "name": "Open *1*", "day": datetime.now().astimezone().date().isoformat()}
                app.run()
                next(b for b in app.button if b.label == TEXT["batch_save"][language].format(count=2)).click().run()
                self.assertFalse(app.exception)
                self.assertEqual([entry["id"] for entry in app.session_state["log"]], ["photo0", "photo1"])
                self.assertEqual({entry["event"] for entry in app.session_state["log"]}, {"Open *1*"})
                # The doubtful one is opened, completed and saved; then the whole session is shown.
                app.session_state["end"] = app.session_state["batch"]["ends"][0]
                app.run()
                self.assertTrue(self._button(app, "save_checked", language).disabled)
                app.toggle[0].set_value(True).run()
                self._button(app, "save_checked", language).click().run()
                self.assertFalse(app.exception)
                self.assertEqual(len(app.session_state["log"]), 3)
                self.assertIn(TEXT["practice_title"][language], [item.value for item in app.subheader])
                self._button(app, "batch_next", language).click().run()
                self.assertFalse(app.session_state["batch_saved"])

    def test_discarding_a_batch_saves_nothing(self):
        app = self._batch()
        self._button(app, "batch_discard_yes").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["log"], [])
        self.assertEqual(sorted(app.session_state["skipped"]), ["t0", "t1", "t2"])

    def test_a_session_opens_and_gets_a_name(self):
        for language in ("ja", "en", "zh"):
            app = self._app(language)
            log = clean_log(make_full_history())
            app.session_state["log"] = log
            app.session_state["history_view"] = "ends"
            app.session_state["open_session"] = [log[-1]["id"]]
            app.run()
            self.assertFalse(app.exception)
            next(item for item in app.text_input if item.label == TEXT["event_name"][language] and "name_history" in (item.key or "")
                 ).set_value("Cup [x](y)")
            self._button(app, "session_edit_save", language).click().run()
            self.assertFalse(app.exception)
            self.assertEqual(app.session_state["log"][-1]["event"], "Cup [x](y)")
            self.assertIn(TEXT["practice_title"][language], [item.value for item in app.subheader])

    def test_pain_on_the_latest_day_stops_practice_advice(self):
        app = self._app()
        log = clean_log(make_full_history())
        log[-1]["self_report"] = "fatigue_or_pain"
        app.session_state["log"] = log
        app.run()
        self.assertIn(TEXT["pain_pause"]["zh"], [item.value for item in app.error])
        self.assertNotIn(TEXT["practice_title"]["zh"], [item.value for item in app.subheader])

    def test_many_ends_without_a_backup_are_pointed_out(self):
        app = self._app()
        app.session_state["log"] = clean_log(make_full_history())
        app.run()
        self.assertTrue(any("备份" in item.value for item in app.warning))
        app.session_state["last_backup"] = {"count": 30}
        app.run()
        self.assertFalse(app.warning)

    def test_settings_change_and_stay(self):
        app = self._app()
        app.number_input(key="w_distance_m").set_value(18).run()
        app.radio(key="w_bow").set_value("barebow").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["settings"]["distance_m"], 18)
        self.assertEqual(app.session_state["settings"]["bow"], "barebow")


if __name__ == "__main__":
    unittest.main()
