import csv
import io
import json
import unittest
from datetime import datetime, timedelta, timezone

from src.analysis import analyze_end
from src.storage import clean_log, clean_reviews, export_log_csv, make_log_entry, merge_logs, seen_cues, upsert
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


def entry(entry_id="a", now=NOW, **extra):
    return make_log_entry(
        entry_id=entry_id, now=now, distance_m=30, handedness="right", target_face="80cm_10ring", bow="recurve",
        points=POINTS, result=analyze_end(POINTS, face_key="80cm_10ring", distance_m=30, lang="zh"), **extra,
    )


class StorageTests(unittest.TestCase):
    def test_a_stored_end_comes_back_unchanged(self):
        log = [entry(
            note="第三箭肩膀耸起来", view=(3.5, -2.0, 1.02), self_report="bow_hand_tense",
            questions=[{"question": "风大怎么办？", "answer": "跟着晃。", "note_ids": ["wind_body"], "model": "x"}],
        )]
        stored = json.loads(json.dumps(log))
        self.assertEqual(clean_log(stored), log)
        self.assertEqual(log[0]["questions"][0]["answer"], "跟着晃。")
        self.assertTrue(log[0]["advice"]["drill"]["how"])

    def test_version_one_log_can_be_imported_once(self):
        first = clean_log([V1_ENTRY])
        self.assertEqual(first[0]["scoring"]["labels"], ["9", "8", "M"])
        self.assertEqual(len(first[0]["points"]), 3)
        self.assertAlmostEqual(first[0]["metrics"]["spread_cm"], 4.0, places=2)
        log, added = merge_logs([entry()], first)
        self.assertEqual((len(log), added), (2, 1))
        self.assertEqual(log[0]["ts"], "2026-08-17T12:00:00")  # oldest first
        self.assertEqual(merge_logs(log, clean_log([V1_ENTRY]))[1], 0)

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

    def test_other_files_have_no_ends(self):
        for data in (None, [], {}, "nope", {"log": 3}):
            with self.subTest(data=data):
                self.assertEqual(clean_log(data), [])

    def test_ends_are_sorted_by_the_time_they_were_shot(self):
        log = upsert([entry("today")], entry("older", now=NOW - timedelta(days=3)))
        self.assertEqual([item["id"] for item in log], ["older", "today"])

    def test_a_cue_read_after_the_next_end_is_not_judged(self):
        late = NOW + timedelta(hours=5)
        log = [entry("a", saved=late), entry("b", now=NOW + timedelta(minutes=10))]
        self.assertIsNone(seen_cues(log)[0]["advice"]["book_source"]["id"])
        self.assertIsNotNone(log[0]["advice"]["book_source"]["id"])  # the log itself is untouched
        self.assertIsNotNone(seen_cues(log)[1]["advice"]["book_source"]["id"])
        self.assertIsNone(seen_cues(log[:1], until=(NOW + timedelta(hours=1)).isoformat())[0]["advice"]["book_source"]["id"])

    def test_reviews_are_checked(self):
        good = {"id": "r1", "ts": NOW.isoformat(), "summary": "偏左", "plan": ["一", 3, "二"], "extra": 1}
        cleaned = clean_reviews([good, {"id": "r2"}, 5, {**good, "ts": "x"}])
        self.assertEqual([item["id"] for item in cleaned], ["r1"])
        self.assertEqual(cleaned[0]["plan"], ["一", "二"])
        self.assertEqual(clean_reviews(cleaned), cleaned)

    def test_editing_a_saved_end_replaces_it(self):
        log = upsert([], entry("a"))
        log = upsert(log, entry("b"))
        log = upsert(log, entry("a", note="again"))
        self.assertEqual(len(log), 2)
        self.assertEqual({item["id"]: item["note"] for item in log}, {"a": "again", "b": ""})

    def test_csv_has_one_row_per_end(self):
        rows = list(csv.DictReader(io.StringIO(export_log_csv([entry(), *clean_log([V1_ENTRY])]))))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[1]["scores"], "9 8 M")

    def test_csv_text_cannot_become_a_formula(self):
        rows = list(csv.DictReader(io.StringIO(export_log_csv([entry(note="=1+1")]))))
        self.assertEqual(rows[0]["note"], "'=1+1")


if __name__ == "__main__":
    unittest.main()
