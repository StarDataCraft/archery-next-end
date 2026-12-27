"""Tendencies over many ends: found when they are there, and rarely otherwise."""
import unittest

import numpy as np

from src.i18n import TEXT
from src.insights import analyze_history, by_conditions, cue_effects, describe, feelings, group_days, split_days
from src.scoring import score_end
from src.target_face import get_face

FACE = get_face("80cm_10ring")


def make_history(rng, days, ends=6, *, spread=45.0, wide=1.0, shift=(0, 0), fade=0.0, gain=0.0, stray=0.0, cue=None):
    """Realistic ends: every day and every end has a centre and size of its own."""
    log = []
    for day in range(days):
        centre = np.array([450.0, 450.0]) + shift + rng.normal(0, 15, 2)
        size = spread * np.exp(rng.normal(0, 0.12)) * (1 - gain * day / max(1, days - 1))
        for end in range(ends):
            here = centre + rng.normal(0, 8, 2)
            xy = here + rng.normal(0, 1, (6, 2)) * size * (1 + fade * end / max(1, ends - 1)) * [wide, 1.0]
            if rng.random() < stray:
                xy[0] = here + np.array([size * 5, 0])
            scoring = score_end([tuple(point) for point in xy], FACE, shaft_mm=5.5, misses=0)
            stamp = f"2026-{1 + day // 28:02d}-{1 + day % 28:02d}T10:{end:02d}:00"
            log.append({
                "id": f"{day}-{end}", "ts": stamp, "saved": stamp, "distance_m": 30, "target_face": FACE.key,
                "bow": "recurve", "arrows_per_end": 6, "points": [{"x": x, "y": y} for x, y in xy],
                "scoring": {"avg": scoring["avg"], "total": scoring["total"]}, "self_report": "none", "note": "",
                "advice": {"title": "", "book_source": {"id": cue}},
            })
    return log


def share(states, runs=40, **options):
    rng = np.random.default_rng(3)
    hits = 0
    for _ in range(runs):
        findings = analyze_history(make_history(rng, **options))["findings"]
        hits += any(findings[key].state in wanted for key, wanted in states.items())
    return hits / runs


class TendencyTests(unittest.TestCase):
    def test_real_tendencies_are_usually_found(self):
        self.assertGreater(share({"bias": {"found"}}, days=6, shift=(-40, 0)), 0.8)
        self.assertGreater(share({"shape": {"horizontal"}}, days=5, wide=1.5), 0.8)
        self.assertGreater(share({"within_day": {"fades"}}, days=5, fade=0.9), 0.8)
        self.assertGreater(share({"fliers": {"found"}}, days=5, stray=0.4), 0.8)
        self.assertGreater(share({"progress": {"better"}}, days=12, gain=0.5), 0.7)

    def test_chance_is_rarely_called_a_tendency(self):
        everything = {
            "bias": {"found"}, "shape": {"horizontal", "vertical"}, "within_day": {"fades", "warms_up"},
            "fliers": {"found"}, "progress": {"better", "worse"},
        }
        for days in (4, 12):
            with self.subTest(days=days):
                self.assertLess(share(everything, runs=80, days=days), 0.25)

    def test_two_days_are_not_a_trend(self):
        rng = np.random.default_rng(0)
        for days in (1, 2, 5):
            result = analyze_history(make_history(rng, days, gain=0.6, shift=(-80, 0)))
            self.assertEqual(result["findings"]["progress"].state, "too_few")
            self.assertEqual(result["findings"]["bias"].state, "found" if days > 2 else "day_only")

    def test_very_short_histories(self):
        rng = np.random.default_rng(0)
        for days, ends in ((1, 1), (1, 2), (2, 1), (3, 1)):
            result = analyze_history(make_history(rng, days, ends))
            self.assertEqual(result["ends"], days * ends)
            self.assertTrue(result["topics"])
        scoreless = make_history(rng, 3, 2)
        for entry in scoreless:
            entry["points"] = []
        self.assertTrue(all(not finding.found for finding in analyze_history(scoreless)["findings"].values()))

    def test_every_finding_reads_well_in_every_language(self):
        rng = np.random.default_rng(1)
        seen = set()
        for options in ({"days": 1, "shift": (60, -50)}, {"days": 6, "shift": (-60, 60)}, {"days": 5, "wide": 1.8},
                        {"days": 5, "fade": 1.5}, {"days": 5, "fade": -0.6}, {"days": 6, "stray": 0.7},
                        {"days": 12, "gain": 0.6}, {"days": 12, "gain": -1.0}):
            for finding in analyze_history(make_history(rng, **options))["findings"].values():
                self.assertIn(f"ins_{finding.key}_name", TEXT)
                if finding.found:
                    seen.add((finding.key, finding.state))
                    for lang in ("ja", "en", "zh"):
                        self.assertNotIn("{", "".join(describe(finding, lang)))
        self.assertGreaterEqual(len(seen), 8)
        title, detail = describe(analyze_history(make_history(rng, 6, shift=(-60, 60)))["findings"]["bias"], "zh")
        self.assertEqual(title, "箭群总是偏左下")

    def test_recent_days_and_the_days_before(self):
        days = group_days(make_history(np.random.default_rng(0), 20, 2))
        recent, earlier = split_days(days, 5)
        self.assertEqual((len(recent), len(earlier)), (5, 10))
        self.assertLess(earlier[-1].date, recent[0].date)
        self.assertEqual([len(part) for part in split_days(days[:4], 5)], [2, 2])
        self.assertEqual([len(part) for part in split_days(days[:1], 5)], [1, 0])

    def test_effect_of_a_cue(self):
        rng = np.random.default_rng(5)
        plain, helped = make_history(rng, 4, spread=60), make_history(rng, 4, spread=25, cue="string_vertical")
        for entry in helped:
            entry["ts"] = entry["saved"] = entry["ts"].replace("2026-01", "2026-02")
        rows = cue_effects([*plain, *helped])
        self.assertEqual((rows[0]["cue"], rows[0]["verdict"]), ("string_vertical", "improving"))
        self.assertEqual(cue_effects(plain), [])

    def test_counts(self):
        log = make_history(np.random.default_rng(0), 2, 3)
        for entry in log[:2]:
            entry["self_report"] = "bow_hand_tense"
        log[2]["self_report"] = "anchor_unclear"
        self.assertEqual(feelings(log), [("bow_hand_tense", 2)])
        log[5]["distance_m"] = 18
        self.assertEqual([row["ends"] for row in by_conditions(log)], [1, 5])


if __name__ == "__main__":
    unittest.main()
