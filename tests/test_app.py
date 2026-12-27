"""Runs the real app without a browser, starting from a confirmed end."""
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from src.storage import clean_log, clean_reviews
from tests.helpers import as_points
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
