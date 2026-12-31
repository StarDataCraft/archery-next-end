"""Scoring in the situations an archer meets. Expected results are worked out by hand."""
import unittest
import xml.dom.minidom
from datetime import datetime, timedelta
from pathlib import Path

from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from src.rounds import ROUNDS, best_before, card_of, duel, next_stage, split_cards, tally
from src.scoring import called, clean_labels, label_score, score_end, score_point
from src.sessions import analyze_session, split_sessions
from src.storage import call_scores, change_end, clean_log, export_log_csv, rename_session
from src.target_face import TARGET_FACES, get_face

ROOT = Path(__file__).resolve().parents[1]
START = datetime.fromisoformat("2026-12-20T09:00:00+09:00")


def end(index, labels, distance=70, face="122cm_10ring", minutes=0, **more):
    if isinstance(labels, str):
        labels = labels.split()
    scores = [label_score(label) for label in labels]
    stamp = (START + timedelta(minutes=5 * index + minutes)).isoformat()
    return {"id": f"e{index}", "ts": stamp, "distance_m": distance, "target_face": face, "bow": "recurve", "points": [],
            "scoring": {"scores": scores, "labels": labels}, **more}


def ends(count, labels="10 9 9 8 8 7", start=0, **more):
    return clean_log([end(start + i, labels, **more) for i in range(count)])


def at(cm, face):
    """A point ``cm`` to the right of the middle."""
    return 450 + cm / face.cm_per_px, 450


class RuleTests(unittest.TestCase):
    def test_short_distance_ten_of_compound_and_recurve(self):
        for key, inner in (("40cm_10ring", 1.0), ("40cm_spots", 1.0), ("60cm_10ring", 1.5)):
            face = get_face(key)
            inside, outside = at(inner + 0.2, face), at(inner + 0.4, face)  # the shaft reaches 0.275 cm further in
            for bow, expected in (("recurve", ("10", "10")), ("barebow", ("10", "10")), ("compound", ("10", "9"))):
                with self.subTest(face=key, bow=bow):
                    self.assertEqual(tuple(score_point(*p, face, 5.5, bow)["label"] for p in (inside, outside)), expected)

    def test_x_is_ten_and_written_on_the_large_faces_only(self):
        for key, face in TARGET_FACES.items():
            result = score_end([(450, 450)], face, bow="compound")
            self.assertEqual((result["total"], result["labels"]), (10, ["X" if face.diameter_cm >= 80 else "10"]))

    def test_three_spot_face_has_no_five(self):
        face = get_face("40cm_spots")
        self.assertEqual(score_point(*at(9.9, face), face)["label"], "6")
        self.assertEqual(score_point(*at(11, face), face)["label"], "M")

    def test_called_scores_count(self):
        # Four marks, one arrow bounced off and was given an 8, one missed.
        result = called(["X", "10", "9", "7", "8", "M"], 4)
        self.assertEqual((result["total"], result["misses"], result["x_count"]), (44, 1, 1))
        self.assertIsNone(clean_labels(["11"]))
        self.assertIsNone(clean_labels([]))
        self.assertIsNone(clean_labels([["X"]]))

    def test_a_saved_end_can_be_called_differently(self):
        points = [{"x": 450.0, "y": 450.0}, {"x": 520.0, "y": 450.0}]
        entry = end(1, "X 9 M")
        entry["points"] = points
        log = call_scores(clean_log([entry]), "e1", ["10", "9", "8"], START)
        self.assertEqual((log[0]["scoring"]["total"], log[0]["scoring"]["misses"], log[0]["points"]), (27, 0, points))
        self.assertEqual(clean_log(log), log)
        session = split_sessions(log)[0]
        lost = analyze_session(session, log)["lost"]
        self.assertEqual((lost["lost"], lost["unplaced"]), (3, 2))


class RoundTests(unittest.TestCase):
    def test_planned_arrows(self):
        self.assertEqual({key: sum(stage.arrows for stage in stages) for key, stages in ROUNDS.items()}, {
            "70m": 72, "60m": 72, "50m_80": 72, "50m_122": 72, "50_30": 72, "1440_90": 144, "1440_70": 144,
            "18m": 60, "25m": 60, "match": 0})

    def test_seventy_two_arrows(self):
        log = ends(11, round="70m")
        card = split_cards(log)[0]
        self.assertEqual((card.total, card.arrows, card.complete), (561, 66, False))  # 11 ends of 51
        log += ends(2, start=11, round="70m")
        first, second = split_cards(log)
        self.assertEqual((first.total, first.complete, len(second.ends), second.number), (612, True, 1, 2))
        self.assertEqual(tally(first.ends)["tens"], 12)

    def test_two_distances_have_one_total(self):
        log = ends(6, "9 9 9 9 9 9", distance=50, face="80cm_10ring", round="50_30")
        self.assertEqual(next_stage(log[:5], "50_30", 50), None)
        self.assertEqual(next_stage(log, "50_30", 50).distance_m, 30)
        log += ends(6, "10 10 10 10 10 10", start=6, distance=30, face="80cm_10ring", round="50_30")
        card, = split_cards(log)
        self.assertEqual((card.total, card.complete, [len(part) for _, part in card.parts]), (684, True, [6, 6]))
        self.assertIsNone(next_stage(log, "50_30", 30))

    def test_a_day_without_a_round_is_one_card(self):
        log = ends(3, distance=30) + ends(2, start=3, distance=50)
        card, = split_cards(log)
        self.assertEqual((card.planned, card.complete, len(card.parts)), (0, False, 2))

    def test_personal_best(self):
        old = ends(12, "9 9 9 9 9 9", round="70m")
        new = clean_log([end(i + 20, "10 9 9 9 9 9", minutes=60 * 24 * 7, round="70m") for i in range(12)])
        cards = split_cards(old + new)
        self.assertEqual((best_before(cards, cards[0]), best_before(cards, cards[1])), (None, 648))

    def test_rename_keeps_or_changes_the_round(self):
        log = ends(2, round="70m")
        self.assertEqual(rename_session(log, ["e0"], "match", "Cup", START)[0]["round"], "70m")
        changed = rename_session(log, ["e0"], "match", "Cup", START, "")
        self.assertNotIn("round", changed[0])
        self.assertEqual(changed[1], log[1])
        self.assertEqual(clean_log([end(0, "9", round="nonsense")])[0].get("round"), None)


class MatchTests(unittest.TestCase):
    def _match(self, mine, theirs, bow="recurve", **last):
        raw = [end(i, labels, round="match", bow=bow, **({} if opp is None else {"opp": opp}))
               for i, (labels, opp) in enumerate(zip(mine, theirs))]
        raw[-1].update(last)
        return clean_log(raw)

    def test_sets(self):
        # 28-27 won, 27-27 tied, 29-28 won, 26-29 lost, 28-27 won: 2+1+2+0+2 = 7 to 3
        log = self._match(["10 9 9", "9 9 9", "10 10 9", "9 9 8", "10 9 9"], [27, 27, 28, 29, 27])
        state = duel(log, "recurve")
        self.assertEqual((state["score"], state["winner"], state["over"]), ((7, 3), "win", True))
        self.assertEqual([row["points"] for row in state["rows"]], [(2, 0), (1, 1), (2, 0), (0, 2), (2, 0)])

    def test_a_match_stops_at_six_and_the_next_one_begins(self):
        log = self._match(["10 10 10"] * 3 + ["9 9 9"], [27, 27, 27, 28])
        first, second = split_cards(log)
        self.assertEqual((duel(first.ends, "recurve")["score"], duel(second.ends, "recurve")["score"]), ((6, 0), (0, 2)))

    def test_shoot_off(self):
        tied = self._match(["9 9 9"] * 5, [27] * 5)
        state = duel(tied, "recurve")
        self.assertEqual((state["score"], state["shoot_off"], state["winner"]), ((5, 5), True, None))
        state = duel(self._match(["9 9 9"] * 5, [27] * 5, so="loss"), "recurve")
        self.assertEqual((state["score"], state["winner"]), ((5, 6), "loss"))

    def test_compound_adds_up(self):
        state = duel(self._match(["10 10 9"] * 5, [30, 28, 29, 29, 28], bow="compound"), "compound")
        self.assertEqual((state["score"], state["winner"], state["rows"][1]["score"]), ((145, 144), "win", (58, 58)))
        tied = self._match(["10 10 9"] * 5, [29] * 5, bow="compound", so="win")
        state = duel(tied, "compound")
        self.assertEqual((state["score"], state["shoot_off"], state["winner"]), ((145, 145), True, "win"))
        self.assertFalse(duel(tied[:4], "compound")["over"])

    def test_without_the_opponent_nothing_is_decided(self):
        state = duel(self._match(["10 10 10"] * 4, [27, None, 27, 27]), "recurve")
        self.assertEqual((state["missing"], state["winner"], state["over"]), (True, None, False))

    def test_opponent_is_stored_and_exported(self):
        log = change_end(self._match(["9 9 9"], [None]), "e0", START, opp=26)
        self.assertEqual(clean_log(log), log)
        self.assertTrue(export_log_csv(log).splitlines()[1].endswith("match,26"))
        self.assertNotIn("opp", change_end(log, "e0", START, opp=None)[0])


class PageTests(unittest.TestCase):
    def _app(self, log, language, **state):
        app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        app.session_state["settings"]["language"] = language
        app.session_state["log"] = log
        app.session_state["history_view"] = "ends"
        for name, value in state.items():
            app.session_state[name] = value
        app.run()
        self.assertFalse(app.exception)
        return app

    def test_every_card_can_be_shown(self):
        from src.ui import card as page
        faces = {"50m_80": "80cm_6ring", "18m": "40cm_spots", "25m": "60cm_10ring"}
        for language in ("ja", "en", "zh"):
            for key, stages in ROUNDS.items():
                log = []
                for stage in stages or (None,):
                    distance, count = (stage.distance_m, 3) if stage else (70, 5)
                    log += ends(count, "10 9 M", start=len(log), distance=distance, face=faces.get(key, "122cm_10ring"),
                                round=key, event="<b>&\"春\"季公开赛 with a very long name indeed" if key == "70m" else "")
                app = self._app(log, language, open_session=["e0"])
                self.assertTrue(app.subheader)
                import streamlit as st
                st.session_state["settings"] = {"language": language}
                document = xml.dom.minidom.parseString(page.card_svg(split_cards(log)[0]))
                total = str(sum(e["scoring"]["total"] for e in log))
                self.assertIn(total, " ".join(node.firstChild.data for node in document.getElementsByTagName("text")))

    def test_only_scores_through_a_whole_round(self):
        """Two distances, twelve ends typed in one after the other."""
        app = self._app([], "zh")
        today = datetime.now().astimezone().date().isoformat()
        app.session_state["settings"].update(event={"kind": "match", "name": "", "round": "50_30", "day": today},
                                             distance_m=50, target_face="80cm_10ring", arrows=6)
        app.session_state["end"]["source"] = "score"
        app.run()
        for number in range(12):
            settings = app.session_state["settings"]
            self.assertEqual(settings["distance_m"], 50 if number < 6 else 30, number)
            save = next(button for button in app.button if button.label == TEXT["save_end"]["zh"])
            self.assertTrue(save.disabled)
            app.session_state["end"]["called"] = ["10", "9", "9", "8", "8", "M"]
            app.run()
            next(button for button in app.button if button.label == TEXT["save_end"]["zh"]).click().run()
            self.assertFalse(app.exception)
            next(button for button in app.button if button.label == TEXT["next_end"]["zh"]).click().run()
            self.assertFalse(app.exception)
        card, = split_cards(app.session_state["log"])
        self.assertEqual((card.total, card.complete), (12 * 44, True))
        self.assertTrue(all(entry["called"] and not entry["points"] for entry in card.ends))

    def test_one_end_is_on_the_card_at_once_and_only_once(self):
        for language in ("ja", "en", "zh"):
            for labels in (["10", "9", "8"], ["X", "10", "9", "9", "8", "M"]):
                app = self._app([], language)
                app.session_state["settings"]["arrows"] = len(labels)
                app.session_state["end"].update(source="score", called=labels)
                app.run()
                total = sum(map(label_score, labels))
                self.assertIn(TEXT["save_preview"][language].format(number=1, total=total, running=total),
                              [item.value for item in app.markdown])
                save = next(button for button in app.button if button.label == TEXT["save_end"][language])
                save.click().run()
                self.assertFalse(app.exception)
                self.assertIn(TEXT["card_added"][language].format(number=1), [item.value for item in app.markdown])
                # Corrected and confirmed again: still one end on the card.
                next(button for button in app.button if button.label == TEXT["edit_scores"][language]).click().run()
                app.session_state["end"]["called"] = ["9"] * len(labels)
                app.run()
                next(button for button in app.button if button.label == TEXT["save_end"][language]).click().run()
                card, = split_cards(app.session_state["log"])
                self.assertEqual((len(card.ends), card.total), (1, 9 * len(labels)))

    def test_a_round_in_ends_of_three(self):
        import streamlit as st

        from src.ui import card as page
        st.session_state["settings"] = {"language": "en"}
        card, = split_cards(ends(5, "10 9 9", round="70m"))
        full, board = page.card_svg(card), page.card_svg(card, short=True, new="e4")
        self.assertEqual(full.count("<rect") - 1, 24 * 3)  # 72 boxes and the background
        self.assertEqual(board.count("<rect") - 2, 9)  # the latest three ends, the background and the mark
        self.assertIn(">140<", board)

    def test_match_page_takes_the_opponent(self):
        log = clean_log([end(i, "10 9 9", round="match", kind="match") for i in range(3)])
        for language in ("ja", "en", "zh"):
            app = self._app(log, language, open_session=["e0"])
            for index in range(3):
                app.number_input(key=f"w_opp_history_e{index}").set_value(27).run()
                self.assertFalse(app.exception)
            self.assertEqual(duel(card_of(app.session_state["log"], "e0").ends, "recurve")["winner"], "win")
            self.assertIn(f"**{TEXT['duel_win'][language]}**", [item.value for item in app.markdown])


if __name__ == "__main__":
    unittest.main()
