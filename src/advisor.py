"""Connects the measured end, the book notes and the language model."""
from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .analysis import sight_correction
from .book import BOOK_TITLE, NOTES_BY_ID, Note, find_notes
from .coach import BOOK_CARDS, SELF_REPORT_LABELS
from .insights import describe
from .llm import DailyBudget, LLMConfig, answer_question, write_advice, write_summary
from .target_face import get_face

TESTS = {
    "progress": "getting better or worse than before",
    "bias": "groups landing on the same side",
    "shape": "wider in one direction",
    "fliers": "repeated single stray arrows",
    "within_day": "change between the first and second half of a day",
    "course": "scores or group size changing during the session",
    "centres": "the group moving during the session",
}


def _facts(result: Dict[str, Any], settings: Dict[str, Any], self_report: str) -> Dict[str, Any]:
    """Only what the model needs. No name, photo, time or place."""
    metrics, scoring, advice = result["metrics"], result["scoring"], result["advice"]
    diagnosis, feedback = advice["diagnosis"], advice["feedback"]
    face = get_face(settings["target_face"])
    offset = sight_correction(metrics, face.key, settings["distance_m"], settings["sight_cm"])
    facts: Dict[str, Any] = {
        "bow": settings["bow"],
        "bow_hand": "right" if settings["handedness"] == "left" else "left",
        "distance_m": settings["distance_m"],
        "face_diameter_cm": face.diameter_cm,
        "arrow_values": scoring["labels"],
        "misses": scoring["misses"],
        "group_mean_radius_cm": round(metrics["spread_cm"], 1),
        "group_centre_cm": {"right": round(offset["dx_cm"], 1), "up": round(offset["dy_cm"], 1)},
        "pattern": diagnosis["key"],
        "pattern_explained": diagnosis["evidence"],
        "certainty": diagnosis["confidence"],
        "compared_with_recent_ends": diagnosis["trend"],
        "other_possible_causes": feedback["alternative_hypotheses"],
        "goal_for_next_end": feedback["success_criterion"],
    }
    if self_report != "none":
        facts["archer_felt"] = SELF_REPORT_LABELS[self_report]["en"]
    if settings["focus"]:
        facts["archer_is_working_on"] = settings["focus"]
    tested = feedback.get("previous_experiment") or {}
    if tested:
        facts["last_cue"] = {"title": tested["title"], "result": tested["detail"]}
    if advice.get("keep_testing"):
        facts["keep_same_cue"] = "The current cue has not been tested for long enough. Stay with it."
    if result.get("history"):
        facts["over_recent_days"] = _tendencies(result["history"])
    if result.get("sight"):
        facts["sight_pin_move_mm"] = {
            "right": round(result["sight"]["pin_x_mm"], 1), "up": round(result["sight"]["pin_y_mm"], 1)
        }
    return facts


# Where points were lost, in words for the model.
LOST = {
    "lost": "all", "misses": "arrows that missed the target", "fliers": "single stray arrows",
    "centre": "the whole group sitting off centre", "spread": "size of the groups",
    "unplaced": "arrows scored without a recorded position",
}


def _tendencies(history: Dict[str, Any]) -> Dict[str, Any]:
    """The findings in English, with what was looked for but not found."""
    findings = history["findings"].values()
    return {
        "found": [" ".join(describe(finding, "en")) for finding in findings if finding.found],
        "not_seen": [TESTS[finding.key] for finding in findings if finding.state == "unclear"],
        "too_little_data": [TESTS[finding.key] for finding in findings if finding.state == "too_few"],
    }


def _notes(
    result: Dict[str, Any], settings: Dict[str, Any], self_report: str, question: str, limit: int = 9
) -> List[Note]:
    advice = result["advice"]
    return find_notes(
        diagnosis=advice["diagnosis"]["key"],
        self_report=self_report,
        focus=settings["focus"],
        bow=settings["bow"],
        question=question,
        card_id=advice["tag"],
        limit=limit,
    )


def pages(note_ids: Sequence[str]) -> str:
    return ", ".join(dict.fromkeys(NOTES_BY_ID[item].pages for item in note_ids if item in NOTES_BY_ID))


def tailored_advice(
    config: LLMConfig,
    budget: DailyBudget,
    result: Dict[str, Any],
    settings: Dict[str, Any],
    *,
    self_report: str,
    archer_note: str,
) -> Dict[str, Any]:
    """Raises ``LLMError`` when the prepared advice should be shown instead."""
    return write_advice(
        config,
        budget,
        facts=_facts(result, settings, self_report),
        topics=result["advice"]["topics"],
        notes=_notes(result, settings, self_report, archer_note),
        lang=settings["language"],
        archer_note=archer_note,
    )


def with_model(advice: Dict[str, Any], written: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """The prepared advice with the model's wording laid over it.

    Diagnosis, goal and warnings always stay the calculated ones, and the topic
    is stored under its card id so that later ends can judge the cue.
    """
    if not written or written["topic"] not in (advice.get("topics") or {}):
        return advice
    card = BOOK_CARDS[written["topic"]]
    return {
        **advice,
        "title": written["title"],
        "cue": written["cue"],
        "single_cue": written["cue"],
        "pass_fail": written["how_to_tell"],
        "why": written["why"],
        "drill": {"name": written["drill_name"], "how": written["drill_how"], "duration_s": card["duration_s"]},
        "fallback": written["if_it_breaks"],
        "tag": written["topic"],
        "book_source": {"id": written["topic"], "title": BOOK_TITLE, "pdf_pages": pages(written["note_ids"])},
        "written_by_model": True,
    }


def ask_coach(
    config: LLMConfig,
    budget: DailyBudget,
    result: Dict[str, Any],
    settings: Dict[str, Any],
    *,
    self_report: str,
    question: str,
    history: Sequence[Dict[str, str]],
) -> Dict[str, Any]:
    advice = result["advice"]
    return answer_question(
        config,
        budget,
        question=question,
        facts=_facts(result, settings, self_report),
        advice={"title": advice["title"], "cue": advice["single_cue"], "why": advice["why"]},
        notes=_notes(result, settings, self_report, question, limit=12),
        history=history,
        lang=settings["language"],
    )


def summarize_history(
    config: LLMConfig, budget: DailyBudget, history: Dict[str, Any], settings: Dict[str, Any]
) -> Dict[str, Any]:
    """A written summary of the recent days. Raises ``LLMError`` when there is none."""
    entries = history["entries"]
    last = entries[-1]
    distance, face, bow = last["distance_m"], get_face(last["target_face"]), last.get("bow") or "recurve"
    by_day: Dict[str, List[float]] = {}
    for entry in entries:
        by_day.setdefault(entry["ts"][:10], []).append(entry["scoring"]["avg"])
    facts = {
        "bow": bow,
        "distance_m": distance,
        "face_diameter_cm": face.diameter_cm,
        "days": history["days"],
        "ends": history["ends"],
        "average_per_arrow_by_day": [round(sum(values) / len(values), 2) for values in by_day.values()],
        **_tendencies(history),
        "cues_tried": [
            {"cue": BOOK_CARDS[row["cue"]]["title"]["en"], "ends": row["ends"], "result": row["verdict"]}
            for row in history["cues"]
        ],
        "archer_felt": {SELF_REPORT_LABELS[key]["en"]: count for key, count in history["feelings"] if key in SELF_REPORT_LABELS},
    }
    session = history.get("session")
    if session:
        facts.pop("average_per_arrow_by_day")
        facts["session"] = {
            "kind": "competition" if session.kind == "match" else "practice",
            "score": session.total, "best_possible": 10 * session.arrows, "arrows": session.arrows,
            "total_of_each_end": [entry["scoring"]["total"] for entry in session.ends],
            "points_lost": {LOST[name]: value for name, value in history["lost"].items()},
            "against_usual_practice": " ".join(describe(history["usual"], "en")),
        }
        if session.kind == "match":
            facts["session"]["competitions_against_practice"] = " ".join(describe(history["gap"], "en"))
    written = [entry["note"] for entry in entries if entry.get("note")][-8:]
    lang = settings["language"]
    topics = {card: BOOK_CARDS[card]["title"].get(lang) or BOOK_CARDS[card]["title"]["en"] for card in history["topics"]}
    notes = find_notes(
        diagnosis=history["pattern"],
        self_report=history["feelings"][0][0] if history["feelings"] else "none",
        focus=settings["focus"],
        bow=bow,
        question=" ".join([*written, "focus" if session and session.kind == "match" else ""]),
        card_id=history["topics"][0],
        limit=11,
    )
    answer = write_summary(
        config, budget, facts=facts, topics=topics, notes=notes, lang=lang, archer_notes=written,
        scope=facts["session"]["kind"] if session else "",
    )
    return {**answer, "pages": pages(answer["note_ids"])}
