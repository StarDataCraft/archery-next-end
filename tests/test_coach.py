import unittest
from datetime import datetime

from src.analysis import analyze_end, sight_correction
from src.coach import CoachConfig, CoachRAG
from src.storage import make_log_entry
from tests.helpers import as_points

BASE = {
    "title": "base",
    "single_cue": "base cue",
    "pass_fail": "base pass",
    "fallback": "base fallback",
    "drill": {"name": "base drill", "how": "base", "duration_s": 30},
}


def metrics(*, spread, sx, sy, dx=0.0, dy=0.0):
    mag = (dx * dx + dy * dy) ** 0.5
    return {
        "spread": spread,
        "spread_ratio": spread / 405.0,
        "sx": sx,
        "sy": sy,
        "slope_deg": 0.0,
        "offset": {"dx": dx, "dy": dy, "mag": mag},
        "offset_ratio": mag / 405.0,
    }


def advice_for(
    metrics_value,
    shape,
    avg=7.5,
    log=None,
    bow="recurve",
    mode="book",
    quality=None,
    handedness="right",
    self_report="none",
    session_context=None,
):
    coach = CoachRAG(CoachConfig(mode=mode))
    return coach.enhance_advice(
        base_advice=BASE,
        metrics=metrics_value,
        shape=shape,
        handedness=handedness,
        lang="zh",
        scoring={"avg": avg, "total": avg * 6},
        user_profile={"bow": bow, "goals": "", "recurring_issues": "", "constraints": ""},
        log=log or [],
        quality=quality,
        self_report=self_report,
        session_context=session_context,
    )


class BookCoachTests(unittest.TestCase):
    def test_distinct_group_patterns_produce_distinct_book_advice(self):
        horizontal = advice_for(metrics(spread=42, sx=40, sy=9), "horizontal")
        vertical = advice_for(metrics(spread=42, sx=9, sy=40), "vertical")
        loose = advice_for(metrics(spread=80, sx=55, sy=52), "round", avg=5.0)
        offset = advice_for(metrics(spread=16, sx=12, sy=11, dx=85, dy=-35), "round", avg=8.5)
        strong = advice_for(metrics(spread=15, sx=11, sy=10), "round", avg=9.5)

        ids = {
            horizontal["book_source"]["id"],
            vertical["book_source"]["id"],
            loose["book_source"]["id"],
            offset["book_source"]["id"],
            strong["book_source"]["id"],
        }

        self.assertEqual(horizontal["diagnosis"]["key"], "horizontal")
        self.assertEqual(vertical["diagnosis"]["key"], "vertical")
        self.assertEqual(loose["diagnosis"]["key"], "loose")
        self.assertEqual(offset["diagnosis"]["key"], "tight_offset")
        self.assertEqual(strong["diagnosis"]["key"], "protect")
        self.assertEqual(len(ids), 5)
        self.assertNotEqual(horizontal["single_cue"], vertical["single_cue"])

    def test_tight_offset_for_barebow_does_not_suggest_moving_a_sight(self):
        result = advice_for(metrics(spread=14, sx=10, sy=9, dx=80), "round", bow="barebow")

        self.assertEqual(result["diagnosis"]["key"], "tight_offset")
        self.assertEqual(result["book_source"]["id"], "anchor_balance")
        self.assertNotIn("瞄具", result["single_cue"])

    def test_low_image_quality_marks_the_diagnosis_as_a_hypothesis(self):
        result = advice_for(
            metrics(spread=42, sx=40, sy=9),
            "horizontal",
            quality={"score": 0.3, "flags": ["weak_circle"]},
        )

        self.assertEqual(result["diagnosis"]["confidence"], "low")
        self.assertIn("待验证假设", result["diagnosis"]["evidence"])

    def test_legacy_rag_mode_uses_the_reliable_book_engine(self):
        result = advice_for(metrics(spread=42, sx=40, sy=9), "horizontal", mode="rag")

        self.assertEqual(result["rag"]["engine"], "reviewed_book_cards")
        self.assertIn("pdf_pages", result["book_source"])

    def test_handedness_is_reflected_in_the_coaching_context(self):
        result = advice_for(metrics(spread=42, sx=40, sy=9), "horizontal", handedness="left")

        self.assertIn("右手持弓，左手拉弦", result["diagnosis"]["handedness_context"])

    def test_single_escaped_arrow_does_not_trigger_a_whole_group_rebuild(self):
        value = metrics(spread=31, sx=35, sy=18)
        value.update({
            "n": 6,
            "anisotropy": 1.94,
            "outlier": {
                "present": True,
                "index": 5,
                "distance": 150.0,
                "core_spread": 8.0,
                "improvement_ratio": 0.74,
            },
        })

        result = advice_for(value, "horizontal")

        self.assertEqual(result["diagnosis"]["key"], "single_outlier")
        self.assertEqual(result["book_source"]["id"], "feel_then_check")
        self.assertIn("6 号箭", result["diagnosis"]["evidence"])
        self.assertIn("不要因为一支异常箭", result["feedback"]["do_not_change"])

    def test_coaching_uses_the_detected_five_arrow_end_size(self):
        value = metrics(spread=31, sx=35, sy=18)
        value.update({
            "n": 5,
            "anisotropy": 1.94,
            "outlier": {
                "present": True,
                "index": 4,
                "distance": 150.0,
                "core_spread": 8.0,
                "improvement_ratio": 0.74,
            },
        })

        result = advice_for(value, "horizontal")

        self.assertIn("4/5", result["feedback"]["success_criterion"])
        self.assertIn("5箭", result["drill"]["name"])
        self.assertNotIn("6箭", result["drill"]["name"])

    def test_feedback_exposes_uncertainty_and_a_measurable_next_end_test(self):
        result = advice_for(metrics(spread=42, sx=40, sy=9), "horizontal")

        self.assertEqual(result["diagnosis"]["confidence"], "medium")
        self.assertEqual(len(result["feedback"]["alternative_hypotheses"]), 3)
        self.assertIn("15%", result["feedback"]["success_criterion"])
        self.assertIn("0.5", result["feedback"]["success_criterion"])

    def test_archer_observation_selects_a_matching_book_experiment(self):
        result = advice_for(
            metrics(spread=42, sx=40, sy=9),
            "horizontal",
            self_report="anchor_unclear",
        )

        self.assertEqual(result["book_source"]["id"], "anchor_balance")
        self.assertEqual(result["feedback"]["selected_by"], "self_report")
        self.assertEqual(result["diagnosis"]["self_report_label"], "锚点不清楚")

    def test_history_comparison_ignores_a_different_distance(self):
        previous_metrics = metrics(spread=60, sx=55, sy=12)
        previous = advice_for(previous_metrics, "horizontal")
        log = [{
            "distance_m": 18,
            "target_face": "40cm_10ring",
            "metrics": previous_metrics,
            "advice": previous,
        }]

        result = advice_for(
            metrics(spread=42, sx=40, sy=9),
            "horizontal",
            log=log,
            session_context={"distance_m": 30, "target_face": "80cm_10ring"},
        )

        self.assertEqual(result["diagnosis"]["trend_key"], "first")
        self.assertFalse(result["rag"]["history_used"])

    def test_repeated_pattern_in_the_same_conditions_raises_confidence(self):
        current = metrics(spread=42, sx=40, sy=9)
        previous = advice_for(current, "horizontal")
        log = [{
            "distance_m": 30,
            "target_face": "80cm_10ring",
            "metrics": current,
            "advice": previous,
        }]

        result = advice_for(
            current,
            "horizontal",
            log=log,
            session_context={"distance_m": 30, "target_face": "80cm_10ring"},
        )

        self.assertEqual(result["diagnosis"]["confidence"], "high")



def cross(sx, sy):
    """Six arrows with exactly this spread in each axis."""
    return as_points([(450 - sx, 450), (450 + sx, 450), (450, 450 - sy), (450, 450 + sy),
                      (450 - sx * 0.7, 450 + sy * 0.7), (450 + sx * 0.7, 450 - sy * 0.7)])


class CueTestingTests(unittest.TestCase):
    """One cue is held for three ends, then judged against the ends before."""

    def shoot(self, log, points, **options):
        result = analyze_end(points, face_key="80cm_10ring", distance_m=30, lang="zh", log=log, **options)
        log.append(make_log_entry(
            entry_id=str(len(log)), now=datetime(2026, 1, 1), distance_m=30, handedness="right",
            target_face="80cm_10ring", bow="recurve", points=points, result=result,
        ))
        return result["advice"]

    def test_a_cue_is_kept_for_three_ends_then_replaced(self):
        log = []
        cues = [self.shoot(log, cross(60, 12))["book_source"]["id"] for _ in range(5)]
        self.assertEqual(cues[0], "string_vertical")
        self.assertEqual(cues[:3], [cues[0]] * 3)
        self.assertEqual(cues[3], "diary_experiment")
        self.assertEqual(cues[4], "diary_experiment")

    def test_a_cue_that_works_is_marked_and_kept(self):
        log = []
        first = self.shoot(log, cross(90, 18))
        self.shoot(log, cross(30, 6))
        self.shoot(log, cross(30, 6))
        advice = self.shoot(log, cross(30, 6))
        self.assertEqual(advice["feedback"]["previous_experiment"]["status"], "improving")
        self.assertEqual(advice["book_source"]["id"], first["book_source"]["id"])

    def test_a_small_change_is_not_called_progress(self):
        log = []
        self.shoot(log, cross(50, 10))
        advice = self.shoot(log, cross(42, 9))
        self.assertEqual(advice["feedback"]["previous_experiment"]["status"], "unclear")
        self.assertEqual(advice["diagnosis"]["trend_key"], "steady")

    def test_what_the_archer_felt_overrides_a_running_test(self):
        log = []
        self.shoot(log, cross(60, 12))
        advice = self.shoot(log, cross(60, 12), self_report="anchor_unclear")
        self.assertEqual(advice["book_source"]["id"], "anchor_balance")

    def test_compound_archers_get_no_finger_release_advice(self):
        advice = self.shoot([], cross(60, 12), profile={"bow": "compound"})
        self.assertEqual(advice["diagnosis"]["key"], "horizontal")
        self.assertEqual(advice["book_source"]["id"], "bow_hand_relaxed")

    def test_pain_gets_a_warning_before_any_drill(self):
        advice = self.shoot([], cross(60, 12), self_report="fatigue_or_pain")
        self.assertIn("停止射箭", advice["feedback"]["caution"])

    def test_chosen_focus_moves_that_card_up(self):
        advice = self.shoot([], cross(60, 12), profile={"focus": ["grip"]})
        self.assertEqual(advice["book_source"]["id"], "bow_hand_relaxed")

    def test_rules_mode_recognises_a_loose_group(self):
        result = analyze_end(cross(110, 110), face_key="80cm_10ring", distance_m=30, coach_mode="rules")
        self.assertEqual(result["advice"]["tag"], "subtract_tension")


class SightTests(unittest.TestCase):
    def test_pin_travel_follows_similar_triangles(self):
        # 40.5 px right and up on an 80 cm face is 4 cm; at 30 m with the pin
        # 90 cm from the eye that is 40 mm * 0.9 / 30 = 1.2 mm.
        move = sight_correction({"offset": {"dx": 40.5, "dy": -40.5}}, "80cm_10ring", 30, 90)
        self.assertAlmostEqual(move["dx_cm"], 4.0)
        self.assertAlmostEqual(move["pin_x_mm"], 1.2)
        self.assertAlmostEqual(move["pin_y_mm"], 1.2)

    def test_only_a_tight_displaced_group_gets_a_sight_change(self):
        shifted = [{"x": p["x"] + 70, "y": p["y"]} for p in cross(15, 15)]
        options = {"face_key": "80cm_10ring", "distance_m": 30}
        self.assertIsNotNone(analyze_end(shifted, **options)["sight"])
        self.assertIsNone(analyze_end(shifted, **options, profile={"bow": "barebow"})["sight"])
        self.assertIsNone(analyze_end(cross(15, 15), **options)["sight"])


if __name__ == "__main__":
    unittest.main()
