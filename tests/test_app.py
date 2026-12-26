"""Runs the real app without a browser, starting from a confirmed end."""
import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from tests.helpers import as_points

APP = str(Path(__file__).parent.parent / "app.py")
POINTS = as_points([(520, 380), (531, 372), (517, 391), (540, 384), (528, 396), (524, 369)])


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

    def test_an_incomplete_end_needs_an_explicit_miss(self):
        app = self._app(points=POINTS[:4])
        self.assertTrue(self._button(app, "save_end").disabled)
        app.toggle(key="w_rest_missed").set_value(True).run()
        self.assertFalse(self._button(app, "save_end").disabled)
        self._button(app, "save_end").click().run()
        self.assertEqual(app.session_state["log"][0]["scoring"]["misses"], 2)

    def test_an_end_that_missed_entirely_is_still_recorded(self):
        app = self._app()
        app.toggle(key="w_rest_missed").set_value(True).run()
        self._button(app, "save_end").click().run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["log"][0]["scoring"]["total"], 0)

    def test_settings_change_and_stay(self):
        app = self._app()
        app.number_input(key="w_distance_m").set_value(18).run()
        app.radio(key="w_bow").set_value("barebow").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.session_state["settings"]["distance_m"], 18)
        self.assertEqual(app.session_state["settings"]["bow"], "barebow")


if __name__ == "__main__":
    unittest.main()
