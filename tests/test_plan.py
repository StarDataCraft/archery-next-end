"""All photos of a competition at once: distances, then matches."""
import json
import unittest
from datetime import datetime, timedelta

from streamlit.testing.v1 import AppTest

from src.i18n import TEXT
from src.plan import arrows_seen, clean_batch, cut, propose, spans
from src.rounds import duel, split_cards
from src.scoring import score_end
from src.state import DEFAULT_SETTINGS, clean_settings
from src.storage import add_scores, clean_log, restage
from src.target_face import get_face
from tests.test_batch import ROOT, OverviewTests, photo, spots
from tests.test_rounds import START, end

BEGIN = datetime.fromisoformat("2026-12-20T09:00:00+09:00")


def shots(counts, gap=5, breaks=30):
    """Photos of runs of ends; ``counts`` has (ends, arrows in each)."""
    ends, minute = [], 0
    for run, (count, arrows) in enumerate(counts):
        minute += breaks if run else 0
        for _ in range(count):
            index = len(ends) + 1
            points = spots(index, arrows)
            ends.append(photo(index, points, ts=(BEGIN + timedelta(minutes=minute)).isoformat(), auto=points,
                              read={"points": points, "scores": [0.9] * arrows, "arrows": 6}))
            minute += gap
    return ends


class PlanTests(unittest.TestCase):
    def _propose(self, ends, round_key, shot=None, **settings):
        return [(part["round"], part["distance_m"], part["arrows"], part["count"])
                for part in propose(ends, round_key, {**DEFAULT_SETTINGS, **settings}, shot or {}, "M")]

    def test_two_distances(self):
        self.assertEqual(self._propose(shots([(6, 6), (6, 6)]), "50_30", distance_m=50),
                         [("50_30", 50, 6, 6), ("50_30", 30, 6, 6)])

    def test_short_distance_in_ends_of_three(self):
        self.assertEqual(self._propose(shots([(6, 6), (12, 3)]), "50_30"), [("50_30", 50, 6, 6), ("50_30", 30, 3, 12)])
        self.assertEqual(self._propose(shots([(6, 6), (6, 6), (12, 3), (12, 3)]), "1440_70"),
                         [("1440_70", 70, 6, 6), ("1440_70", 60, 6, 6), ("1440_70", 50, 3, 12), ("1440_70", 30, 3, 12)])

    def test_matches_after_the_round_are_split_at_breaks(self):
        ends = shots([(12, 6), (3, 3), (5, 3)])
        settings = {"distance_m": 70, "target_face": "122cm_10ring"}
        self.assertEqual(self._propose(ends, "70m", **settings), [("70m", 70, 6, 12), ("match", 70, 3, 3), ("match", 70, 3, 5)])
        self.assertEqual([part["name"] for part in propose(ends, "70m", {**DEFAULT_SETTINGS, **settings}, {}, "M")], [None, "M 1", "M 2"])

    def test_one_kind_needs_no_plan(self):
        self.assertEqual(self._propose(shots([(12, 6)]), "70m", distance_m=70), [])
        self.assertEqual(self._propose(shots([(12, 6)]), ""), [])
        self.assertEqual(self._propose(shots([(4, 3)]), "match"), [])

    def test_what_is_on_the_card_already_counts(self):
        self.assertEqual(self._propose(shots([(6, 6)]), "50_30", {50: 36}), [("50_30", 30, 6, 6)])
        self.assertEqual(self._propose(shots([(8, 6)]), "50_30", {50: 24}), [("50_30", 50, 6, 2), ("50_30", 30, 6, 6)])

    def test_missing_photos_leave_the_last_part_short(self):
        self.assertEqual(self._propose(shots([(9, 6)]), "50_30"), [("50_30", 50, 6, 6), ("50_30", 30, 6, 3)])

    def test_places(self):
        plan = [{"count": 6}, {"count": 9}, {"count": 1}]
        self.assertEqual([list(span) for span in spans(plan, 8)], [list(range(6)), [6, 7], []])
        self.assertEqual([len(span) for span in spans(plan, 20)], [6, 9, 5])

    def test_cut(self):
        points = [{"x": i, "y": i} for i in range(5)]
        read = {"points": points, "scores": [0.9, 0.3, 0.8, 0.5, 0.95], "arrows": 6}
        self.assertEqual(cut(read, 6), (points, [1, 3]))
        self.assertEqual(cut(read, 4), ([points[i] for i in (0, 2, 3, 4)], [2]))
        self.assertEqual(cut(read, 3), ([points[i] for i in (0, 2, 4)], []))

    def test_votes(self):
        self.assertEqual(arrows_seen(shots([(3, 3)])), 3)
        self.assertEqual(arrows_seen(shots([(3, 4)])), 6)  # two of six not recognised
        self.assertIsNone(arrows_seen(shots([(1, 3)])))
        self.assertIsNone(arrows_seen(shots([(2, 3), (2, 6)])))


class StorageTests(unittest.TestCase):
    def test_restage_scores_again(self):
        points = spots(3, 6, 90)
        scoring = score_end([(p["x"], p["y"]) for p in points], get_face("122cm_10ring"), misses=1)
        entry = clean_log([{**end(0, scoring["labels"]), "points": points}])[0]
        own = {"distance_m": 30, "target_face": "80cm_10ring", "round": "50_30", "event": "Cup", "kind": "match"}
        moved = restage(entry, own, 5.5, START)
        again = score_end([(p["x"], p["y"]) for p in points], get_face("80cm_10ring"), misses=1)
        self.assertEqual((moved["scoring"]["total"], moved["scoring"]["misses"], moved["event"]), (again["total"], 1, "Cup"))
        self.assertEqual(clean_log([moved])[0], moved)
        self.assertIs(restage(moved, own, 5.5, START), moved)

    def test_an_end_without_a_photo_goes_where_it_belongs(self):
        log = clean_log([{**end(i, "9 9 9"), "ts": (START + timedelta(seconds=i)).isoformat()} for i in range(4)])  # no dates: a second apart
        for near, before, expected in ((1, False, 2), (3, False, 4), (0, True, 0)):
            longer = add_scores(log, log[near], before, ["10", "10", "M"], START)
            self.assertEqual([entry["scoring"]["total"] for entry in longer].index(20), expected)
            self.assertEqual(len({entry["ts"] for entry in longer}), 5)
            self.assertEqual(clean_log(longer), longer)
            self.assertEqual(split_cards(longer)[0].total, 4 * 27 + 20)


class WholeDayTests(OverviewTests):
    """Runs the tests of the overview again as well."""

    def _day(self, ends, language="zh", round_key="50_30"):
        app = self._app(ends, language)
        today = datetime.now().astimezone().date().isoformat()
        app.session_state["settings"]["event"] = {"kind": "match", "name": "Cup", "round": round_key, "day": today}
        app.run()
        self.assertFalse(app.exception)
        return app

    def _save(self, app, count, language="zh"):
        next(b for b in app.button if b.label == TEXT["batch_save"][language].format(count=count)).click().run()
        self.assertFalse(app.exception)

    def test_two_distances_and_two_matches_in_one_go(self):
        for language in ("ja", "en", "zh"):
            app = self._day(shots([(6, 6), (6, 6), (3, 3), (4, 3)]), language)
            self._save(app, 19, language)
            cards = split_cards(app.session_state["log"])
            self.assertEqual([(card.round, card.name, len(card.ends), card.complete) for card in cards], [
                ("50_30", "Cup", 12, True), ("match", f"Cup {TEXT['match_name'][language]} 1", 3, False),
                ("match", f"Cup {TEXT['match_name'][language]} 2", 4, False)])
            self.assertEqual([entry["distance_m"] for entry in cards[0].ends], [50] * 6 + [30] * 6)
            self.assertTrue(all(entry["arrows_per_end"] == 3 for card in cards[1:] for entry in card.ends))
            self.assertEqual(cards[0].total, sum(entry["scoring"]["total"] for entry in app.session_state["log"][:12]))
            self.assertTrue(duel(cards[1].ends, "recurve")["missing"])

    def test_moving_the_border_also_moves_saved_ends(self):
        ends = shots([(5, 6), (6, 6)])  # one photo of the first distance is missing
        ends[8]["unsure"] = [0]
        ends[8]["read"]["scores"][0] = 0.4
        app = self._day(ends)
        self._save(app, 10)
        self.assertEqual([entry["distance_m"] for entry in app.session_state["log"]], [50] * 6 + [30] * 4)
        app.number_input(key="w_part_0_count").set_value(5).run()
        self.assertFalse(app.exception)
        self.assertEqual([entry["distance_m"] for entry in app.session_state["log"]], [50] * 5 + [30] * 5)
        self.assertEqual(app.session_state["batch"]["ends"][0]["seg"]["distance_m"], 30)

    def test_a_second_photo_does_not_shift_the_border(self):
        ends = shots([(6, 6), (6, 6)])
        copy = photo(50, ends[2]["points"], ts=(datetime.fromisoformat(ends[2]["ts"]) + timedelta(seconds=20)).isoformat(),
                     auto=ends[2]["points"], read=ends[2]["read"])
        app = self._day(ends[:3] + [copy] + ends[3:])
        self._save(app, 12)
        self.assertEqual([entry["distance_m"] for entry in app.session_state["log"]], [50] * 6 + [30] * 6)
        self.assertEqual([item["id"] for item in app.session_state["batch"]["ends"]], [copy["id"]])
        app.session_state["end"] = app.session_state["batch"]["ends"][0]
        app.run()
        self.assertIn(TEXT["doubt_same_help"]["zh"], app.warning[0].value)

    def test_a_refresh_in_the_middle_changes_nothing(self):
        ends = shots([(6, 6), (6, 6), (3, 3), (4, 3)])
        for index in (2, 8, 13):
            ends[index]["unsure"] = [0]
            ends[index]["read"]["scores"][0] = 0.4
        app = self._day(ends)
        app.text_input(key="w_part_2_name").set_value("Semi").run()
        self._save(app, 16)
        settings = clean_settings(json.loads(json.dumps(dict(app.session_state["settings"]))))
        self.assertEqual(len(settings["batch"]["ids"]), 19)
        # The page starts again: only the log and the settings came back, and the photos not saved yet.
        again = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
        rest = [{**end, "seg": None} for end in ends if end["unsure"]]
        again.session_state["settings"], again.session_state["log"] = settings, clean_log(app.session_state["log"])
        again.session_state["batch"] = {"ends": rest, "arrows": 6, "left": 0, "turn": "x", "failed": 0, "notice": ""}
        again.run()
        self.assertFalse(again.exception)
        self.assertEqual([(end["place"], end["seg"]["distance_m"], end["seg"]["name"]) for end in again.session_state["batch"]["ends"]],
                         [(3, 50, None), (9, 30, None), (14, 30, "Semi")])
        for item in again.session_state["batch"]["ends"]:
            item["unsure"] = []
            item["read"]["scores"][0] = 0.9
        again.run()
        self._save(again, 3)
        self.assertEqual([(card.name, len(card.ends)) for card in split_cards(again.session_state["log"])],
                         [("Cup", 12), ("Semi", 3), (f"Cup {TEXT['match_name']['zh']} 2", 4)])
        self.assertEqual(again.session_state["settings"]["batch"], {})

    def test_what_the_browser_kept_is_checked(self):
        good = {"round": "", "distance_m": 30, "target_face": "80cm_10ring", "arrows": 6, "count": 2, "name": None}
        self.assertEqual(clean_batch({"ids": ["a"], "plan": [good]}), {"ids": ["a"], "plan": [good]})
        for bad in (None, [], {"ids": []}, {"ids": [1]}, {"ids": ["a"], "plan": [{**good, "arrows": 99}]},
                    {"ids": ["a"], "plan": [{**good, "round": "x"}]}, {"ids": ["a"], "plan": [None]}, {"ids": ["a"], "plan": [{**good, "count": True}]}):
            self.assertEqual(clean_batch(bad), {})

    def test_the_archer_can_split_by_hand(self):
        app = self._app(shots([(4, 6), (4, 6)]))
        next(b for b in app.button if b.label == TEXT["part_split"]["zh"]).click().run()
        self.assertFalse(app.exception)
        self.assertEqual([part["count"] for part in app.session_state["batch"]["plan"]], [4, 4])
        app.number_input(key="w_part_1_distance_m").set_value(18).run()
        self.assertFalse(app.exception)
        self._save(app, 8)
        self.assertEqual([entry["distance_m"] for entry in app.session_state["log"]], [30] * 4 + [18] * 4)

    def test_three_arrows_can_be_set_for_all(self):
        app = self._app(shots([(4, 3)]))
        next(b for b in app.button if b.label == TEXT["batch_arrows_set"]["zh"].format(count=3)).click().run()
        self.assertFalse(app.exception)
        self._save(app, 4)
        self.assertTrue(all(entry["arrows_per_end"] == 3 for entry in app.session_state["log"]))

    def test_corrected_marks_survive_a_change_of_the_plan(self):
        ends = shots([(6, 6), (6, 6)])
        mine = spots(77, 6)
        ends[7]["points"] = mine
        app = self._day(ends)
        app.number_input(key="w_part_1_arrows").set_value(3).run()
        self.assertFalse(app.exception)
        self.assertEqual(next(e for e in app.session_state["batch"]["ends"] if e["id"] == ends[7]["id"])["points"], mine)


if __name__ == "__main__":
    unittest.main()
