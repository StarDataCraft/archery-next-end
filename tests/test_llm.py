import json
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest.mock import patch

import numpy as np

from src import llm
from src.advisor import ask_coach, summarize_history, tailored_advice, with_model
from src.analysis import analyze_end
from src.book import CARD_NOTES, NOTES, NOTES_BY_ID, find_notes
from src.coach import BOOK_CARDS, DIAGNOSIS_CANDIDATES, SELF_REPORT_CARD
from src.insights import analyze_history
from src.state import DEFAULT_SETTINGS
from tests.helpers import as_points
from tests.test_insights import make_history

POINTS = as_points([(390, 450), (510, 450), (450, 440), (450, 460), (410, 455), (490, 446)])
GOOD = {
    "topic": "string_vertical", "note_ids": ["vertical_string"], "title": "弦保持竖直", "cue": "拉弓时感受弦是竖直的。",
    "how_to_tell": "满弓时弦的位置每次一样。", "why": "这一组左右散得比上下明显，弦的扭转值得先查。",
    "drill_name": "空拉检查", "drill_how": "不搭箭拉到锚点，停一秒看弦，再放下，做五次。", "if_it_breaks": "放下重来。",
}


class FakeModel:
    """A real HTTP server, so the request itself is tested too."""

    def __init__(self, *replies):
        self.replies, self.requests = list(replies), []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                outer.requests.append((self.path, dict(self.headers), body))
                reply = outer.replies.pop(0)
                if callable(reply):
                    reply = reply()
                status, text = reply if isinstance(reply, tuple) else (200, reply)
                data = json.dumps({"choices": [{"message": {"content": text}}]}).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.config = llm.LLMConfig("secret-key", f"http://127.0.0.1:{self.server.server_port}/v1", ("big", "small"))

    def close(self):
        self.server.shutdown()
        self.server.server_close()


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.settings = {**DEFAULT_SETTINGS, "language": "zh"}
        self.result = analyze_end(POINTS, face_key="80cm_10ring", distance_m=30, lang="zh")
        self.budget = llm.DailyBudget()

    def serve(self, *replies):
        model = FakeModel(*replies)
        self.addCleanup(model.close)
        return model

    def ask(self, model, note=""):
        return tailored_advice(
            model.config, self.budget, self.result, self.settings, self_report="none", archer_note=note
        )

    def test_good_answer_is_used_and_calculated_parts_stay(self):
        model = self.serve("Here you go:\n```json\n" + json.dumps(GOOD, ensure_ascii=False) + "\n```")
        written = self.ask(model, note="肩膀耸起来了")
        advice = with_model(self.result["advice"], written)
        self.assertEqual(advice["single_cue"], GOOD["cue"])
        self.assertEqual(advice["book_source"]["id"], "string_vertical")
        self.assertEqual(advice["book_source"]["pdf_pages"], "166")
        self.assertEqual(advice["diagnosis"], self.result["advice"]["diagnosis"])
        path, headers, body = model.requests[0]
        self.assertEqual(path, "/v1/chat/completions")
        self.assertEqual(headers["Authorization"], "Bearer secret-key")
        prompt = body["messages"][1]["content"]
        self.assertIn("肩膀耸起来了", prompt)
        self.assertIn("(p. 166)", prompt)

    def test_unusable_answers_are_rejected(self):
        bad = {
            "not json": "sorry",
            "list": "[1]",
            "foreign topic": json.dumps({**GOOD, "topic": "hip_tilt"}),
            "no source": json.dumps({**GOOD, "note_ids": ["made_up"]}),
            "missing": json.dumps({key: value for key, value in GOOD.items() if key != "cue"}),
            "too long": json.dumps({**GOOD, "cue": "很" * 500}),
            "mixed languages": json.dumps({**GOOD, "cue": "体会Drawing fingers带来的弦的方向。"}),
            "wrong language": json.dumps({**GOOD, "cue": "Keep the string vertical."}),
        }
        for name, reply in bad.items():
            with self.subTest(name), self.assertRaises(llm.LLMError):
                self.ask(self.serve(reply, reply))

    def test_second_model_takes_over(self):
        model = self.serve((429, ""), json.dumps(GOOD))
        self.assertEqual(self.ask(model)["model"], "small")
        self.assertEqual([body["model"] for _, _, body in model.requests], ["big", "small"])

    def test_slow_model_does_not_hold_up_the_answer(self):
        def slow():
            time.sleep(2)
            return json.dumps(GOOD)

        model = self.serve(slow, json.dumps(GOOD))
        started = time.monotonic()
        with patch.object(llm, "SLOW_S", 0.2):
            self.assertEqual(self.ask(model)["model"], "small")
        self.assertLess(time.monotonic() - started, 1.5)

    def test_slow_model_still_counts_when_the_other_fails(self):
        def slow():
            time.sleep(0.6)
            return json.dumps(GOOD)

        with patch.object(llm, "SLOW_S", 0.2):
            self.assertEqual(self.ask(self.serve(slow, (503, "")))["model"], "big")

    def test_no_answer_in_time_is_a_failure(self):
        def slow():
            time.sleep(1.5)
            return json.dumps(GOOD)

        model = self.serve(slow, slow)
        with patch.object(llm, "SLOW_S", 0.1), patch.object(llm, "TIMEOUT_S", 0.5):
            with self.assertRaisesRegex(llm.LLMError, "in time"):
                self.ask(model)

    def test_wrong_key_is_not_retried(self):
        model = self.serve((401, ""))
        with self.assertRaises(llm.LLMError):
            self.ask(model)
        self.assertEqual(len(model.requests), 1)

    def test_models_without_reasoning_setting_still_work(self):
        model = self.serve((400, ""), json.dumps(GOOD))
        self.assertEqual(self.ask(model)["model"], "big")
        self.assertNotIn("reasoning_effort", model.requests[1][2])

    def test_unreachable_server_is_a_clean_failure_without_the_key(self):
        config = llm.LLMConfig("secret-key", "http://127.0.0.1:9/v1", ("m",))
        with self.assertRaises(llm.LLMError) as caught:
            tailored_advice(config, self.budget, self.result, self.settings, self_report="none", archer_note="")
        self.assertNotIn("secret-key", str(caught.exception) + repr(config))

    def test_daily_budget(self):
        self.assertTrue(self.budget.take(1))
        self.assertFalse(self.budget.take(1))

    def test_question_is_answered_with_pages(self):
        model = self.serve(json.dumps({"answer": "风大时跟着晃再回来，不要硬扛。", "note_ids": ["wind_body", "x"]}))
        answer = ask_coach(
            model.config, self.budget, self.result, self.settings, self_report="none", question="风大怎么办？",
            history=[{"question": "a", "answer": "b"}],
        )
        self.assertEqual(answer["note_ids"], ["wind_body"])
        self.assertIn("[wind_body]", model.requests[0][2]["messages"][1]["content"])

    def test_summary_of_many_ends(self):
        log = make_history(np.random.default_rng(1), 6, shift=(-50, 0))
        log[-1]["note"] = "站位好像变了"
        history = analyze_history(log)
        notes = find_notes(diagnosis=history["pattern"], card_id=history["topics"][0], limit=11)
        good = {"topic": history["topics"][0], "note_ids": [notes[0].id, "nope"], "title": "一直偏左", "cue": "先站好再抬弓。",
                "summary": "最近六天箭群都落在左侧，可能和站位有关。", "plan": ["先在近距离射两组。", "回到原距离射三组。"],
                "check": "看之后三天的箭群中心。"}
        model = self.serve(json.dumps(good))
        answer = summarize_history(model.config, self.budget, history, self.settings)
        self.assertEqual((answer["note_ids"], answer["pages"]), ([notes[0].id], notes[0].pages))
        prompt = model.requests[0][2]["messages"][1]["content"]
        self.assertIn("Your groups keep landing left", prompt)
        self.assertIn("站位好像变了", prompt)
        self.assertNotIn("2026-01", prompt)  # no dates leave the browser
        for change in ({"plan": ["一步"]}, {"topic": "x"}, {"note_ids": []}, {"summary": "Groups sit left."}):
            with self.subTest(change), self.assertRaises(llm.LLMError):
                reply = json.dumps({**good, **change})
                summarize_history(self.serve(reply, reply).config, self.budget, history, self.settings)

    def test_words_that_archers_use_untranslated_are_fine(self):
        self.assertTrue(llm._right_language("听到 clicker 响就撒放，JPG 也可以。", "zh"))
        self.assertFalse(llm._right_language("体会Drawing fingers的感觉。", "zh"))
        self.assertFalse(llm._right_language("引き手の fingers を感じる。", "ja"))

    def test_markup_is_removed(self):
        text = llm.clean_text("**注意** ![x](http://a.b/c) [点我](https://evil.example) <b>弦</b>", 100)
        self.assertEqual(text, "注意 x 点我 b弦/b")

    def test_topic_outside_the_list_is_ignored(self):
        advice = self.result["advice"]
        self.assertIs(with_model(advice, {**GOOD, "topic": "wind_sway"}), advice)
        self.assertIs(with_model(advice, None), advice)

    def test_config(self):
        self.assertIsNone(llm.load_config({}))
        self.assertIsNone(llm.load_config({"llm": {"api_key": "k", "base_url": "http://plain.example"}}))
        config = llm.load_config({"llm": {"api_key": "k", "models": "one"}})
        self.assertEqual((config.models, config.provider), (("one",), "Google Gemini"))


class BookTests(unittest.TestCase):
    def test_notes_and_cards_belong_together(self):
        self.assertEqual(len(NOTES), len(NOTES_BY_ID))
        self.assertEqual(set(CARD_NOTES), set(BOOK_CARDS))
        self.assertTrue(set(CARD_NOTES.values()) <= set(NOTES_BY_ID))
        used = {card for cards in DIAGNOSIS_CANDIDATES.values() for card in cards} | set(SELF_REPORT_CARD.values())
        self.assertTrue(used <= set(BOOK_CARDS))

    def test_each_situation_finds_notes_for_the_bow(self):
        for diagnosis in DIAGNOSIS_CANDIDATES:
            for bow in ("recurve", "compound", "barebow"):
                notes = find_notes(diagnosis=diagnosis, bow=bow)
                self.assertGreaterEqual(len(notes), 4, (diagnosis, bow))
                self.assertTrue(all(bow in note.bows for note in notes))

    def test_question_words_bring_up_the_right_notes(self):
        for question in ("风大怎么瞄", "風が強い", "strong wind"):
            notes = find_notes(diagnosis="protect", question=question)
            self.assertIn("wind_body", [note.id for note in notes[:5]], question)


class PageTests(unittest.TestCase):
    """The page keeps working with and without a model."""

    def _app(self):
        from tests.test_app import APP, AppTest

        app = AppTest.from_file(APP, default_timeout=30).run()
        app.session_state["settings"]["language"] = "zh"
        app.session_state["end"].update(source="manual", points=list(POINTS))
        return app.run()

    def _save(self, app):
        next(button for button in app.button if button.label == "确认分数，记入成绩单").click().run()
        self.assertFalse(app.exception)
        return app

    def test_model_advice_is_shown_and_logged(self):
        model = FakeModel(json.dumps(GOOD))
        self.addCleanup(model.close)
        with patch("src.ui.common.model_config", return_value=model.config):
            app = self._save(self._app())
            self.assertIn(GOOD["title"], [item.value for item in app.subheader])
            self.assertEqual(app.session_state["log"][0]["advice"]["single_cue"], GOOD["cue"])
            app.run()
        self.assertEqual(len(model.requests), 1)  # one call per end, not per rerun

    def test_failure_shows_the_prepared_card(self):
        model = FakeModel((500, ""), (500, ""), json.dumps(GOOD))
        self.addCleanup(model.close)
        with patch("src.ui.common.model_config", return_value=model.config):
            app = self._save(self._app())
            self.assertIn("书中整理好的建议", " ".join(item.value for item in app.caption))
            self.assertEqual(len(app.session_state["log"]), 1)
            next(button for button in app.button if button.label == "再问一次 AI 教练").click().run()
            self.assertIn(GOOD["title"], [item.value for item in app.subheader])
            self.assertEqual(len(app.session_state["log"]), 1)

    def test_pain_never_reaches_the_model(self):
        model = FakeModel()
        self.addCleanup(model.close)
        with patch("src.ui.common.model_config", return_value=model.config):
            app = self._app()
            app.session_state["end"]["archer_note"] = "右肩有点疼"
            app = self._save(app)
        self.assertEqual(model.requests, [])
        self.assertIn("停止射箭", app.error[0].value)


if __name__ == "__main__":
    unittest.main()
