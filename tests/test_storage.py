import csv
import io
import json
import unittest
from datetime import datetime, timedelta, timezone

from src.analysis import analyze_end
from src.storage import clean_log, export_log_csv, export_log_json, make_log_entry, merge_logs, parse_log, upsert
from tests.helpers import as_points

POINTS = as_points([(430, 440), (447, 425), (461, 448), (440, 468), (472, 465), (455, 470)])
NOW = datetime(2026, 12, 26, 18, 0, tzinfo=timezone(timedelta(hours=9)))

V1_ENTRY = {
    "ts": "2026-08-17T12:00:00",
    "distance_m": 30,
    "arrows_per_end": 3,
    "handedness": "right",
    "target_face": "80cm_10ring",
    "metrics": {"spread": 40.5, "sx": 1.0},
    "scoring": {
        "scores": [9, 8, 0],
        "total": 17,
        "avg": 5.67,
        "details": [{"i": i, "pt": {"x": 450.0 + 30 * i, "y": 460.0}} for i in range(3)],
    },
    "advice": {"title": "旧建议", "diagnosis": {"key": "horizontal"}, "book_source": {"id": "string_vertical"}},
}


def entry(entry_id="a", now=NOW):
    return make_log_entry(
        entry_id=entry_id, now=now, distance_m=30, handedness="right", target_face="80cm_10ring", bow="recurve",
        points=POINTS, result=analyze_end(POINTS, face_key="80cm_10ring", distance_m=30, lang="zh"),
    )


class StorageTests(unittest.TestCase):
    def test_export_and_import_round_trip(self):
        log = [entry()]
        self.assertEqual(parse_log(export_log_json(log)), log)

    def test_version_one_log_can_be_imported_once(self):
        first = parse_log(json.dumps([V1_ENTRY]))
        self.assertEqual(first[0]["scoring"]["labels"], ["9", "8", "M"])
        self.assertEqual(len(first[0]["points"]), 3)
        self.assertAlmostEqual(first[0]["metrics"]["spread_cm"], 4.0, places=2)
        log, added = merge_logs([entry()], first)
        self.assertEqual((len(log), added), (2, 1))
        self.assertEqual(log[0]["ts"], "2026-08-17T12:00:00")  # oldest first
        self.assertEqual(merge_logs(log, parse_log(json.dumps([V1_ENTRY])))[1], 0)

    def test_bad_entries_are_dropped_not_trusted(self):
        bad = [
            None, 3, {}, {"scoring": 1},
            {**V1_ENTRY, "scoring": {"scores": ["<b>", 2]}},
            {**V1_ENTRY, "scoring": {"scores": [11]}},
            {**V1_ENTRY, "scoring": {"scores": [9] * 99}},
            {**V1_ENTRY, "distance_m": float("nan")},
            {**V1_ENTRY, "ts": "yesterday"},
        ]
        self.assertEqual(clean_log(bad), [])
        odd = {**V1_ENTRY, "scoring": {"scores": [9], "labels": ["<script>"], "details": 5}, "points": 4,
               "advice": [], "metrics": [], "target_face": ["x"]}
        cleaned = clean_log([odd])
        self.assertEqual(cleaned[0]["scoring"]["labels"], ["9"])
        self.assertEqual(cleaned[0]["points"], [])

    def test_unusable_files_raise(self):
        for data in (b"", b"\xff\xfe", b"[]", b"{}", b"nope"):
            with self.subTest(data=data), self.assertRaises(ValueError):
                parse_log(data)

    def test_editing_a_saved_end_replaces_it(self):
        log = upsert([], entry("a"))
        log = upsert(log, entry("b"))
        log = upsert(log, entry("a", now=NOW + timedelta(hours=1)))
        self.assertEqual([item["id"] for item in log], ["a", "b"])
        self.assertEqual(log[0]["ts"], NOW.isoformat(timespec="seconds"))

    def test_csv_has_one_row_per_end(self):
        rows = list(csv.DictReader(io.StringIO(export_log_csv([entry(), *clean_log([V1_ENTRY])]))))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["scores"], "9 8 M")


if __name__ == "__main__":
    unittest.main()
