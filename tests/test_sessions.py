import unittest
from datetime import datetime, timedelta

import numpy as np

from src.advisor import LOST
from src.i18n import TEXT
from src.insights import describe
from src.rounds import sheet, tally
from src.scoring import score_end
from src.sessions import _f_tail, analyze_session, lost_points, split_sessions
from src.storage import clean_log, rename_session
from src.target_face import DEFAULT_FACE, get_face

START = datetime.fromisoformat("2026-01-04T10:00:00+09:00")
FACE = get_face(DEFAULT_FACE)


def make_end(rng, index, day=0, centre=(0.0, 0.0), sigma=60.0, arrows=6, misses=0, **more):
    xy = rng.normal(size=(arrows, 2)) * sigma + 450 + np.asarray(centre)
    scoring = score_end([tuple(p) for p in xy], FACE, misses=misses)
    return {
        "id": f"{day}-{index}", "ts": (START + timedelta(days=day, minutes=10 * index)).isoformat(), "distance_m": 30,
        "target_face": FACE.key, "bow": "recurve", "arrows_per_end": arrows + misses, "scoring": scoring, "metrics": {},
        "points": [{"x": float(x), "y": float(y)} for x, y in xy], "self_report": "none", "advice": {}, **more,
    }


def make_session(rng, ends=12, **more):
    return clean_log([make_end(rng, index, **more) for index in range(ends)])


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(4)

    def test_a_match_and_the_practice_of_the_same_day_are_apart(self):
        log = make_session(self.rng, 3) + clean_log([
            make_end(self.rng, index, kind="match", event="秋季 *公开赛*") for index in range(3, 6)
        ])
        practice, match = split_sessions(log)
        self.assertEqual((practice.kind, practice.name, len(practice.ends)), ("practice", "", 3))
        self.assertEqual((match.kind, match.name, len(match.ends)), ("match", "秋季 *公开赛*", 3))

    def test_ends_from_before_sessions_existed_stay_unchanged(self):
        entry = make_session(self.rng, 1)[0]
        self.assertNotIn("kind", entry)
        self.assertNotIn("event", entry)
        self.assertEqual(split_sessions([entry])[0].kind, "practice")

    def test_renaming_moves_only_the_chosen_ends(self):
        log = make_session(self.rng, 4)
        renamed = rename_session(log, [log[0]["id"], log[1]["id"]], "match", "  Club \n open ", START)
        self.assertEqual([item.name for item in split_sessions(renamed)], ["Club open", ""])
        self.assertEqual(clean_log(renamed), renamed)
        self.assertEqual(rename_session(renamed, [e["id"] for e in log], "practice", "", START)[2], log[2] | {"updated": START.isoformat()})

    def test_the_score_sheet_adds_up(self):
        session = split_sessions(make_session(self.rng, 5, misses=1))[0]
        rows = sheet(session.ends)
        self.assertEqual(rows[-1]["running"], session.total)
        self.assertEqual(sum(row["total"] for row in rows), session.total)
        self.assertEqual(tally(session.ends)["misses"], 5)
        self.assertTrue(all(row["labels"][-1] == "M" for row in rows))

    def test_lost_points_add_up_and_name_the_cause(self):
        for more in ({}, {"centre": (90, 0)}, {"sigma": 150}, {"misses": 1}, {"sigma": 5}, {"arrows": 3}):
            with self.subTest(more):
                session = split_sessions(make_session(self.rng, 10, **more))[0]
                lost = lost_points(session.ends, analyze_session(session, session.ends)["findings"]["bias"])
                parts = {name: value for name, value in lost.items() if name != "lost"}
                self.assertEqual(sum(parts.values()), lost["lost"])
                self.assertEqual(lost["lost"], 10 * session.arrows - session.total)
                self.assertGreaterEqual(min(parts.values()), 0)
        session = split_sessions(make_session(self.rng, 10, centre=(120, 0), sigma=30))[0]
        lost = analyze_session(session, session.ends)["lost"]
        self.assertGreater(lost["centre"], lost["spread"])

    def test_the_coach_knows_every_cause(self):
        session = split_sessions(make_session(self.rng, 6))[0]
        for name in analyze_session(session, session.ends)["lost"]:
            self.assertIn(name, LOST)
            self.assertTrue(name == "lost" or f"lost_{name}" in TEXT and f"lost_hint_{name}" in TEXT)

    def test_an_end_without_positions_is_still_counted(self):
        log = make_session(self.rng, 6)
        log[2]["points"] = []
        session = split_sessions(log)[0]
        lost = analyze_session(session, log)["lost"]
        self.assertEqual(lost["lost"], sum(value for name, value in lost.items() if name != "lost"))

    def test_one_end_can_be_opened(self):
        log = make_session(self.rng, 1)
        findings = analyze_session(split_sessions(log)[0], log)["findings"]
        self.assertEqual(findings["course"].state, "too_few")
        self.assertEqual(findings["centres"].state, "too_few")

    def test_changes_during_the_session(self):
        fading = clean_log([make_end(self.rng, i, sigma=25 + 12 * i) for i in range(12)])
        self.assertEqual(self._findings(fading)["course"].state, "worse")
        drifting = clean_log([make_end(self.rng, i, centre=(-90 + 16 * i, 0), sigma=40) for i in range(12)])
        found = self._findings(drifting)["centres"]
        self.assertEqual(found.state, "drift")
        self.assertGreater(found.values["moved"]["x"], 5)
        jumping = clean_log([make_end(self.rng, i, centre=self.rng.normal(size=2) * 60, sigma=40) for i in range(12)])
        self.assertEqual(self._findings(jumping)["centres"].state, "jumps")

    def test_a_steady_session_rarely_shows_something(self):
        alarms = {"course": 0, "centres": 0}
        for _ in range(200):
            findings = self._findings(make_session(self.rng, 12))
            for name in alarms:
                alarms[name] += findings[name].found
        self.assertLess(max(alarms.values()), 24)

    def test_the_usual_range_comes_from_earlier_practices_only(self):
        log = sum((make_session(self.rng, 6, day=7 * week) for week in range(6)), [])
        bad = clean_log([make_end(self.rng, i, day=50, sigma=140, kind="match", event="Open") for i in range(6)])
        result = analyze_session(split_sessions(bad)[0], log + bad)
        self.assertEqual(result["usual"].state, "below")
        self.assertEqual(result["usual"].values["sessions"], 6)
        self.assertEqual(result["gap"].state, "too_few")
        first = split_sessions(log)[0]
        self.assertEqual(analyze_session(first, log + bad)["usual"].state, "too_few")

    def test_every_finding_has_words(self):
        log = sum((make_session(self.rng, 6, day=week, **({"kind": "match"} if week % 2 else {})) for week in range(10)), [])
        for lang in ("ja", "en", "zh"):
            for session in split_sessions(log):
                result = analyze_session(session, log)
                for finding in (*result["findings"].values(), result["usual"], result["gap"]):
                    if finding.found or finding.key in {"usual", "gap"}:
                        self.assertNotIn("{", "".join(describe(finding, lang)))

    def test_f_distribution(self):
        # Upper 5 % points from tables: F(2, 10) = 4.10, F(10, 20) = 2.35.
        self.assertAlmostEqual(_f_tail(4.103, 1, 5), 0.05, places=3)
        self.assertAlmostEqual(_f_tail(2.348, 5, 10), 0.05, places=3)

    @staticmethod
    def _findings(log):
        return analyze_session(split_sessions(log)[0], log)["findings"]


if __name__ == "__main__":
    unittest.main()
