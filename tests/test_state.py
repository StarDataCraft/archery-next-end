import json
import unittest
from unittest.mock import patch

from src import state
from tests.test_storage import V1_ENTRY, entry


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

    def _found(self, text=None, **other):
        return {"ok": True, "text": text, "log": [], "reviews": [], "draft": None, "backup": None, "migrated": True, **other}

    def test_nothing_is_written_before_the_browser_was_read(self):
        self._session()
        self.assertEqual(set(state.store_data()), {"key", "ask"})
        state.hydrate(self._found())
        data = state.store_data()
        self.assertIsNone(data["ask"])
        self.assertEqual((data["log"], data["deleted"], data["draft"]), ([], [], None))

    def test_saved_settings_survive_a_reload(self):
        self._session()
        text = json.dumps({"settings": {"language": "zh", "distance_m": 18, "bow": "barebow"}})
        state.hydrate(self._found(text))
        saved = state.store_data()["settings"]
        second = self._session()
        state.hydrate(self._found(saved))
        self.assertEqual(second["settings"]["language"], "zh")
        self.assertEqual(second["settings"]["distance_m"], 18)
        self.assertEqual(second["settings"]["bow"], "barebow")

    def test_only_changes_are_sent_to_the_browser(self):
        session = self._session()
        old, new = entry("old"), entry("new")
        state.hydrate(self._found(log=[old]))
        self.assertEqual(state.store_data()["log"], [])
        session["log"] = [*session["log"], new]
        self.assertEqual([item["id"] for item in state.store_data()["log"]], ["new"])
        session["log"] = [new]
        self.assertEqual(state.store_data()["deleted"], ["old"])

    def test_history_of_earlier_versions_moves_over_once(self):
        text = json.dumps({"settings": {}, "log": [V1_ENTRY]})
        session = self._session()
        state.hydrate(self._found(text, migrated=False))
        self.assertEqual(len(session["log"]), 1)
        self.assertEqual(len(state.store_data()["log"]), 1)  # to be written to the database
        session = self._session()
        state.hydrate(self._found(text, migrated=True))
        self.assertEqual(session["log"], [])

    def test_unfinished_end_comes_back(self):
        session = self._session()
        state.hydrate(self._found())
        session["end"].update(source="manual", points=[{"x": 400.0, "y": 420.0}], archer_note="肩膀", self_report="anchor_unclear")
        draft = json.loads(json.dumps(state.store_data()["draft"]))
        second = self._session()
        state.hydrate(self._found(draft=draft))
        for name in ("source", "points", "archer_note", "self_report", "id"):
            self.assertEqual(second["end"][name], session["end"][name])
        session["end"]["confirmed"] = True
        with patch.object(state.st, "session_state", session):
            self.assertIsNone(state.store_data()["draft"])

    def test_damaged_draft_is_harmless(self):
        end = state.blank_end()
        state.resume(end, {"points": [["x"]], "transform": [1], "ts": "soon", "self_report": "evil", "archer_note": None})
        self.assertEqual((end["points"], end["transform"], end["ts"], end["self_report"], end["archer_note"]),
                         ([], [0.0, 0.0, 1.0], None, "none", ""))

    def test_damaged_storage_falls_back_to_defaults(self):
        for text in ("{", "[]", "3", json.dumps({"settings": 5, "log": 7})):
            with self.subTest(text=text):
                session = self._session()
                state.hydrate(self._found(text, log=[3, {}], reviews="x", draft=4, migrated=False))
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
