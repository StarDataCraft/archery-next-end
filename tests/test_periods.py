import unittest
from datetime import date

import numpy as np

from src import periods
from src.insights import analyze_period, describe, summary
from tests.test_insights import make_history


class PeriodTests(unittest.TestCase):
    def test_starts(self):
        day = date(2027, 1, 1)  # a Friday: the week began in the old year
        self.assertEqual([periods.start_of(day, unit).isoformat() for unit in periods.UNITS],
                         ["2027-01-01", "2026-12-28", "2027-01-01", "2027-01-01"])

    def test_every_end_is_in_one_period(self):
        log = make_history(np.random.default_rng(0), 40, 2)
        for unit, count in (("day", 40), ("week", 7), ("month", 2), ("year", 1)):
            parts = periods.split(log, unit)
            self.assertEqual((len(parts), sum(len(ends) for _, ends in parts)), (count, 80), unit)
            self.assertEqual([start for start, _ in parts], sorted(start for start, _ in parts))

    def test_names(self):
        day = date(2026, 12, 27)
        self.assertEqual(periods.name(day, "day", "zh"), "2026-12-27（周日）")
        self.assertEqual(periods.name(day, "day", "ja"), "2026-12-27（日）")
        self.assertEqual(periods.name(day, "month", "en"), "Dec 2026")
        self.assertEqual(periods.name(date(2026, 12, 28), "week", "zh"), "2026-12-28 – 01-03")
        self.assertEqual([periods.short(day, unit) for unit in periods.UNITS], ["12-27", "12-27", "2026-12", "2026"])

    def test_numbers(self):
        log = make_history(np.random.default_rng(0), 2, 2)
        for entry, scores in zip(log, ([10, 9, 8], [10, 10, 10], [7, 7, 7], [9, 0, 0])):
            entry.update(arrows_per_end=3, scoring={"scores": scores, "total": sum(scores), "avg": sum(scores) / 3})
        numbers = summary(log)
        self.assertEqual((numbers["days"], numbers["ends"], numbers["arrows"]), (2, 4, 12))
        self.assertEqual((numbers["best"], numbers["best_of"], numbers["gold"]), (30, 30, 0.5))
        self.assertEqual(summary([])["ends"], 0)

    def test_a_period_is_compared_with_the_one_before(self):
        rng = np.random.default_rng(1)
        log, before = make_history(rng, 6, 6, spread=25), make_history(rng, 6, 6, spread=60)
        result = analyze_period(log, before)
        self.assertEqual((result["days"], result["findings"]["progress"].state), (6, "better"))
        self.assertIn("上一段", describe(result["findings"]["progress"], "zh")[1])
        self.assertEqual(analyze_period(log[:6], [])["findings"]["progress"].state, "too_few")


if __name__ == "__main__":
    unittest.main()
