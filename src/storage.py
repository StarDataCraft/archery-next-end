"""Training log: entry format, validation of imported files, exports."""
from __future__ import annotations

import csv
import io
import math
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

from .evidence import entry_points
from .rounds import ROUNDS
from .scoring import called as called_scoring
from .scoring import label_score, score_end
from .target_face import CANON_SIZE, DEFAULT_FACE, get_face

SCHEMA = 3
MAX_ARROWS = 12
MAX_QUESTIONS = 8  # kept per end
MAX_REVIEWS = 40


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def make_log_entry(
    *,
    entry_id: str,
    now: datetime,
    distance_m: int,
    handedness: str,
    target_face: str,
    bow: str,
    points: List[Dict[str, float]],
    result: Dict[str, Any],
    self_report: str = "none",
    note: str = "",
    questions: Iterable[Dict[str, Any]] = (),
    view: Iterable[float] = (0.0, 0.0, 1.0),
    saved: Optional[datetime] = None,
    updated: Optional[datetime] = None,
    kind: str = "practice",
    event: str = "",
    round_key: str = "",
    called: bool = False,
) -> Dict[str, Any]:
    """Everything the archer may want to read again; the photo stays in the browser."""
    scoring, metrics = result["scoring"], result["metrics"]
    advice = result.get("advice") or {}
    diagnosis = advice.get("diagnosis") or {}
    return {
        "v": SCHEMA,
        "id": entry_id,
        "ts": now.isoformat(timespec="seconds"),
        "saved": (saved or now).isoformat(timespec="seconds"),
        "updated": (updated or saved or now).isoformat(timespec="seconds"),
        "distance_m": int(distance_m),
        "target_face": target_face,
        "bow": bow,
        **_session(kind, event),
        **_match({"round": round_key, "called": called}),
        "handedness": handedness,
        "arrows_per_end": len(scoring["scores"]),
        "points": [{"x": round(p["x"], 1), "y": round(p["y"], 1)} for p in points],
        "scoring": {k: scoring[k] for k in ("scores", "labels", "total", "avg", "x_count", "misses")},
        "metrics": {
            "spread_cm": round(metrics["spread_cm"], 2),
            "offset_x_cm": round(metrics["offset"]["dx"] * get_face(target_face).cm_per_px, 2),
            "offset_y_cm": round(-metrics["offset"]["dy"] * get_face(target_face).cm_per_px, 2),
        },
        "self_report": self_report,
        "note": note,
        "questions": [_question(item) for item in list(questions)[-MAX_QUESTIONS:]],
        "view": [round(float(value), 4) for value in view],
        "advice": {
            "title": advice.get("title", ""),
            "single_cue": advice.get("single_cue", ""),
            "pass_fail": advice.get("pass_fail", ""),
            "why": advice.get("why", ""),
            "drill": {name: (advice.get("drill") or {}).get(name, "") for name in ("name", "how")},
            "pages": (advice.get("book_source") or {}).get("pdf_pages", ""),
            "diagnosis": {"key": diagnosis.get("key")},
            "book_source": {"id": (advice.get("book_source") or {}).get("id")},
        },
    }


def _words(value: Any, limit: int = 300) -> str:
    return value[:limit] if isinstance(value, str) else ""


def _session(kind: Any, event: Any) -> Dict[str, str]:
    """Only what differs from a practice without a name, so that older ends stay as they are."""
    name = " ".join(_words(event, 60).split())
    return {**({"kind": "match"} if kind == "match" else {}), **({"event": name} if name else {})}


def _match(raw: Dict[str, Any]) -> Dict[str, Any]:
    """Round, called scores and the opponent; again only what is there."""
    opponent = _number(raw.get("opp"), 0, 10 * MAX_ARROWS)
    return {
        **({"round": raw["round"]} if raw.get("round") in ROUNDS else {}),
        **({"called": True} if raw.get("called") is True else {}),
        **({"opp": int(opponent)} if opponent is not None else {}),
        **({"so": raw["so"]} if raw.get("so") in ("win", "loss") else {}),
    }


def _stamp(value: Any) -> Optional[str]:
    try:
        return datetime.fromisoformat(str(value)).isoformat(timespec="seconds")
    except ValueError:
        return None


def _question(raw: Dict[str, Any]) -> Dict[str, Any]:
    notes = raw.get("note_ids")
    return {
        "question": _words(raw.get("question")),
        "answer": _words(raw.get("answer"), 2400),
        "note_ids": [_words(item, 40) for item in notes[:3]] if isinstance(notes, list) else [],
    }


def _number(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and low <= number <= high else None


def _clean_entry(raw: Any) -> Optional[Dict[str, Any]]:
    """Rebuild one entry from untrusted JSON, or reject it.

    Accepts both this format and the ``log.json`` of the first version.
    """
    if not isinstance(raw, dict):
        return None
    scoring = raw.get("scoring")
    if not isinstance(scoring, dict) or not isinstance(scoring.get("scores"), list):
        return None
    scores = [_number(value, 0, 10) for value in scoring["scores"]]
    if not 1 <= len(scores) <= MAX_ARROWS or None in scores:
        return None
    scores = [int(value) for value in scores]
    distance = _number(raw.get("distance_m"), 1, 200)
    try:
        stamp = datetime.fromisoformat(str(raw.get("ts")))
    except ValueError:
        return None
    if distance is None:
        return None
    saved = _stamp(raw.get("saved")) or stamp.isoformat(timespec="seconds")

    face_key = raw.get("target_face")
    face = get_face(face_key if isinstance(face_key, str) else DEFAULT_FACE)
    try:
        found = entry_points(raw)
    except (TypeError, AttributeError):
        found = []
    points = []
    for point in found[:MAX_ARROWS]:
        x = _number(point.get("x"), 0, CANON_SIZE) if isinstance(point, dict) else None
        y = _number(point.get("y"), 0, CANON_SIZE) if isinstance(point, dict) else None
        if x is not None and y is not None:
            points.append({"x": round(x, 1), "y": round(y, 1)})

    labels = scoring.get("labels")
    if not (isinstance(labels, list) and len(labels) == len(scores) and all(
        label in {"X", "M"} | {str(n) for n in range(1, 11)} for label in labels
    )):
        labels = ["M" if score == 0 else str(score) for score in scores]

    old = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    spread_cm = _number(old.get("spread_cm"), 0, 200)
    if spread_cm is None:
        spread_px = _number(old.get("spread"), 0, CANON_SIZE)
        spread_cm = None if spread_px is None else round(spread_px * face.cm_per_px, 2)

    advice = raw.get("advice") if isinstance(raw.get("advice"), dict) else {}
    diagnosis = advice.get("diagnosis") if isinstance(advice.get("diagnosis"), dict) else {}
    source = advice.get("book_source") if isinstance(advice.get("book_source"), dict) else {}
    drill = advice.get("drill") if isinstance(advice.get("drill"), dict) else {}
    questions = raw.get("questions") if isinstance(raw.get("questions"), list) else []
    view = [_number(value, -5000, 5000) for value in raw["view"]] if isinstance(raw.get("view"), list) else []
    if len(view) != 3 or None in view or view[2] <= 0:
        view = [0.0, 0.0, 1.0]

    # Version 1 entries have no id; derive a stable one so that importing the
    # same file twice does not duplicate the history.
    entry_id = _words(raw.get("id"), 40) or uuid.uuid5(
        uuid.NAMESPACE_OID, f"{raw.get('ts')}|{distance}|{scores}|{points}"
    ).hex[:12]
    return {
        "v": SCHEMA,
        "id": entry_id,
        "ts": stamp.isoformat(timespec="seconds"),
        "saved": saved,
        "updated": _stamp(raw.get("updated")) or saved,
        "distance_m": int(distance),
        "target_face": face.key,
        **({"bow": raw["bow"]} if raw.get("bow") in ("recurve", "compound", "barebow") else {}),
        **_session(raw.get("kind"), raw.get("event")),
        **_match(raw),
        "handedness": "left" if raw.get("handedness") == "left" else "right",
        "arrows_per_end": len(scores),
        "points": points,
        "scoring": {
            "scores": scores,
            "labels": labels,
            "total": sum(scores),
            "avg": sum(scores) / len(scores),
            "x_count": labels.count("X"),
            "misses": scores[len(points):].count(0),
        },
        "metrics": {
            "spread_cm": spread_cm,
            "offset_x_cm": _number(old.get("offset_x_cm"), -200, 200),
            "offset_y_cm": _number(old.get("offset_y_cm"), -200, 200),
        },
        "self_report": _words(raw.get("self_report"), 40) or "none",
        "note": _words(raw.get("note")),
        "questions": [_question(item) for item in questions[-MAX_QUESTIONS:] if isinstance(item, dict)],
        "view": view,
        "advice": {
            "title": _words(advice.get("title")),
            "single_cue": _words(advice.get("single_cue"), 600),
            "pass_fail": _words(advice.get("pass_fail"), 900),
            "why": _words(advice.get("why"), 1500),
            "drill": {name: _words(drill.get(name), 1500) for name in ("name", "how")},
            "pages": _words(advice.get("pages"), 80),
            "diagnosis": {"key": _words(diagnosis.get("key"), 40) or None},
            "book_source": {"id": _words(source.get("id"), 40) or None},
        },
    }


def clean_log(raw: Any) -> List[Dict[str, Any]]:
    entries = raw.get("log") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    return [entry for entry in map(_clean_entry, entries) if entry]


def _sort_key(entry: Dict[str, Any]) -> float:
    # Version 1 wrote naive server time; read it as local time.
    return _moment(entry["ts"])


def _moment(text: str) -> float:
    return datetime.fromisoformat(text).timestamp()


def seen_cues(log: List[Dict[str, Any]], until: Optional[str] = None) -> List[Dict[str, Any]]:
    """The log without cues the archer had not read before the next end.

    Photos are often recorded in one go at home. The advice saved with such an
    end cannot have changed the end after it, so it must not be judged by it.
    ``until`` is the time of the end that follows the log.
    """
    result = []
    for index, entry in enumerate(log):
        following = log[index + 1]["ts"] if index + 1 < len(log) else until
        if following and entry.get("saved") and _moment(entry["saved"]) > _moment(following):
            entry = {**entry, "advice": {**entry["advice"], "book_source": {"id": None}}}
        result.append(entry)
    return result


def merge_logs(current: Iterable[Dict[str, Any]], added: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Merge by id in time order; returns the log and how many ends were new."""
    merged = {entry["id"]: entry for entry in current}
    before = len(merged)
    for entry in added:
        merged.setdefault(entry["id"], entry)
    return sorted(merged.values(), key=_sort_key), len(merged) - before


def change_end(log: List[Dict[str, Any]], entry_id: str, now: datetime, **fields: Any) -> List[Dict[str, Any]]:
    """Set fields of one end; ``None`` removes one."""
    changed = []
    for entry in log:
        if entry["id"] == entry_id:
            entry = {key: value for key, value in {**entry, **fields}.items() if value is not None}
            entry["updated"] = now.isoformat(timespec="seconds")
        changed.append(entry)
    return changed


def restage(entry: Dict[str, Any], own: Dict[str, Any], shaft_mm: float, now: datetime) -> Dict[str, Any]:
    """The same end at another distance or face, or on another card.

    The marks stay where they are on the face. Only arrows touching a line can
    change their value, because the shaft is wider on a smaller face.
    """
    if all(entry.get(name, "practice" if name == "kind" else "") == own[name] for name in ("distance_m", "target_face", "round", "event", "kind")):
        return entry
    before, after = get_face(entry["target_face"]), get_face(own["target_face"])
    moved = {**{key: value for key, value in entry.items() if key not in ("kind", "event", "round")},
             "distance_m": own["distance_m"], "target_face": own["target_face"], "updated": now.isoformat(timespec="seconds"),
             **_session(own["kind"], own["event"]), **_match({"round": own["round"]})}
    if before.key != after.key:
        moved["metrics"] = {name: value and round(value * after.cm_per_px / before.cm_per_px, 2)
                            for name, value in entry["metrics"].items()}
        if entry["points"] and not entry.get("called"):
            scoring = score_end([(p["x"], p["y"]) for p in entry["points"]], after, shaft_mm=shaft_mm,
                                misses=entry["scoring"]["misses"], bow=entry["bow"])
            moved["scoring"] = {name: scoring[name] for name in entry["scoring"]}
    return moved


def add_scores(log: List[Dict[str, Any]], near: Dict[str, Any], before: bool, labels: Sequence[str], now: datetime) -> List[Dict[str, Any]]:
    """An end without a photo, right after (or ``before``) one that is there."""
    second = timedelta(seconds=1)
    stamp = datetime.fromisoformat(near["ts"]) + (-second if before else second)
    # Photos without a time lie one second apart: the ones after it make room.
    log, taken = list(log), stamp
    for index, item in enumerate(log):
        if item["id"] != near["id"] and not before and datetime.fromisoformat(item["ts"]) == taken:
            taken += second
            log[index] = {**item, "ts": taken.isoformat(timespec="seconds"), "updated": now.isoformat(timespec="seconds")}
    entry = {
        **{name: near[name] for name in ("distance_m", "target_face", "bow", "kind", "event", "round", "handedness") if name in near},
        "id": new_id(), "ts": stamp.isoformat(), "saved": now.isoformat(), "updated": now.isoformat(), "points": [],
        "called": True, "scoring": {"labels": list(labels), "scores": [label_score(label) for label in labels]},
    }
    return upsert(log, clean_log([entry])[0])


def call_scores(log: List[Dict[str, Any]], entry_id: str, labels: Sequence[str], now: datetime) -> List[Dict[str, Any]]:
    """Replace the calculated scores of a saved end by the ones that were called."""
    entry = next((item for item in log if item["id"] == entry_id), None)
    if not entry or not labels:
        return log
    scoring = called_scoring(labels, len(entry["points"]))
    scoring.pop("close_calls")
    return change_end(log, entry_id, now, scoring=scoring, arrows_per_end=len(labels), called=True)


def rename_session(
    log: List[Dict[str, Any]], ids: Iterable[str], kind: str, event: str, now: datetime, round_key: Optional[str] = None
) -> List[Dict[str, Any]]:
    """Give these ends another kind, name and, unless ``None``, round."""
    chosen = set(ids)
    drop = ("kind", "event") if round_key is None else ("kind", "event", "round")
    return [
        {**{key: value for key, value in entry.items() if key not in drop}, **_session(kind, event), **_match({"round": round_key}),
         "updated": now.isoformat(timespec="seconds")} if entry["id"] in chosen else entry
        for entry in log
    ]


def without_ends(
    log: List[Dict[str, Any]], reviews: List[Dict[str, Any]], ids: Iterable[str], session: Sequence[str]
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Delete ends of one session, given by all its ids.

    A summary hangs on one end of its session. It moves to another end that
    stays, and goes when the whole session goes.
    """
    gone = set(ids)
    rest = [item for item in session if item not in gone]
    kept = []
    for review in reviews:
        if review.get("session") in gone:
            if not rest:
                continue
            review = {**review, "session": rest[0]}
        kept.append(review)
    return [entry for entry in log if entry["id"] not in gone], kept


def upsert(log: List[Dict[str, Any]], entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Save an end in time order, replacing the earlier version when it was edited."""
    return sorted([*(item for item in log if item["id"] != entry["id"]), entry], key=_sort_key)


def clean_reviews(raw: Any) -> List[Dict[str, Any]]:
    """Summaries of several ends, rebuilt from browser storage or a backup."""
    reviews = []
    for item in raw if isinstance(raw, list) else []:
        if not isinstance(item, dict) or not _words(item.get("id"), 40) or not _words(item.get("summary")):
            continue
        try:
            stamp = datetime.fromisoformat(str(item.get("ts")))
        except ValueError:
            continue
        plan = item.get("plan") if isinstance(item.get("plan"), list) else []
        reviews.append({
            "id": _words(item["id"], 40),
            "ts": stamp.isoformat(timespec="seconds"),
            "about": _words(item.get("about")),
            "topic": _words(item.get("topic"), 40),
            # The first end of the session it is about; missing when it covers a longer time.
            **({"session": _words(item["session"], 40)} if _words(item.get("session")) else {}),
            **{name: _words(item.get(name), 2400) for name in ("title", "summary", "cue", "check")},
            "plan": [_words(step, 900) for step in plan[:4] if _words(step)],
            "pages": _words(item.get("pages"), 80),
        })
    return sorted(reviews, key=_sort_key)[-MAX_REVIEWS:]


def _plain(text: Any) -> str:
    """Spreadsheets run cells that start like a formula."""
    value = _words(text, 600)
    return f"'{value}" if value[:1] in {"=", "+", "-", "@"} else value


def export_log_csv(log: List[Dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["time", "distance_m", "target_face", "bow", "arrows", "scores", "total", "average", "x_count",
         "spread_cm", "offset_x_cm", "offset_y_cm", "diagnosis", "feeling", "note", "advice", "kind", "event", "round", "opponent"]
    )
    for entry in log:
        scoring, metrics = entry["scoring"], entry["metrics"]
        writer.writerow(
            [entry["ts"], entry["distance_m"], entry["target_face"], entry.get("bow", ""), entry["arrows_per_end"],
             " ".join(scoring["labels"]), scoring["total"], round(scoring["avg"], 2), scoring["x_count"],
             metrics.get("spread_cm"), metrics.get("offset_x_cm"), metrics.get("offset_y_cm"),
             entry["advice"]["diagnosis"]["key"] or "", entry["self_report"], _plain(entry.get("note")),
             _plain(entry["advice"]["single_cue"]), entry.get("kind", "practice"), _plain(entry.get("event")),
             entry.get("round", ""), entry.get("opp", "")]
        )
    return buffer.getvalue()
