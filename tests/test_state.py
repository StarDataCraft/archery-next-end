import json
import unittest
from unittest.mock import patch

from src import state


class SessionStateTests(unittest.TestCase):
    def _session(self, initial=None):
        session = dict(initial or {})
        patcher = patch.object(state.st, "session_state", session)
        patcher.start()
        self.addCleanup(patcher.stop)
        state.init_state()
        return session

    def test_mutable_defaults_are_not_shared_between_sessions(self):
        first = self._session()
        first["log"].append({"score": 42})
        first["settings"]["focus"].append("grip")
        second = self._session()
        self.assertEqual(second["log"], [])
        self.assertEqual(second["settings"]["focus"], [])

    def test_nothing_is_written_before_the_browser_was_read(self):
        session = self._session()
        self.assertIsNone(state.store_text())
        state.hydrate(None)
        self.assertEqual(json.loads(state.store_text())["log"], session["log"])

    def test_saved_settings_survive_a_reload(self):
        self._session()
        state.hydrate(json.dumps({"settings": {"language": "zh", "distance_m": 18, "bow": "barebow"}, "log": []}))
        saved = state.store_text()
        second = self._session()
        state.hydrate(saved)
        self.assertEqual(second["settings"]["language"], "zh")
        self.assertEqual(second["settings"]["distance_m"], 18)
        self.assertEqual(second["settings"]["bow"], "barebow")

    def test_damaged_storage_falls_back_to_defaults(self):
        for text in ("{", "[]", "3", json.dumps({"settings": 5, "log": 7})):
            with self.subTest(text=text):
                session = self._session()
                state.hydrate(text)
                self.assertEqual(session["log"], [])
        broken = {"language": "xx", "distance_m": 9999, "arrows": True, "bow": [], "focus": ["grip", 3], "evil": 1}
        cleaned = state.clean_settings(broken)
        self.assertEqual(cleaned, {**state.DEFAULT_SETTINGS, "focus": ["grip"]})

    def test_language_follows_the_browser(self):
        self.assertEqual(state.guess_language("zh-CN"), "zh")
        self.assertEqual(state.guess_language("fr-FR"), "en")
        self.assertEqual(state.guess_language(None), "ja")


if __name__ == "__main__":
    unittest.main()
