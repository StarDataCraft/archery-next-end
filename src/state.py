# src/state.py
"""Session state. The browser keeps the settings, history and unfinished end."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Optional, Sequence
from zoneinfo import ZoneInfo

import streamlit as st

from .analysis import DEFAULT_SIGHT_CM
from .coach import FOCUS_CARDS
from .photo import clean_points
from .plan import clean_batch
from .rounds import ROUNDS, Stage
from .scoring import DEFAULT_SHAFT_MM, clean_labels
from .storage import clean_log, clean_reviews, merge_logs, new_id
from .target_face import DEFAULT_FACE, TARGET_FACES

STORE_KEY = "archery-next-end"
DRAFT_FIELDS = ("id", "source", "ts", "points", "transform", "rest_missed", "self_report", "archer_note", "called")
LANGUAGES = {"ja": "日本語", "en": "English", "zh": "中文"}
BOWS = ("recurve", "compound", "barebow")
SELF_REPORTS = (
    "none", "bow_hand_tense", "anchor_unclear", "release_forced", "aim_too_long",
    "bow_arm_dropped", "fatigue_or_pain", "wind_or_equipment",
)

DEFAULT_SETTINGS: Dict[str, Any] = {
    "language": "ja",
    "handedness": "right",
    "bow": "recurve",
    "distance_m": 30,
    "arrows": 6,
    "target_face": DEFAULT_FACE,
    "shaft_mm": DEFAULT_SHAFT_MM,
    "sight_cm": DEFAULT_SIGHT_CM,
    "coach_mode": "ai",  # falls back to "book" when no model is configured
    "focus": [],
    # What is being recorded. ``day`` is when it was chosen: a match does not go on next week.
    # Photos chosen together that are not all saved yet, so that a refresh does not mix up their parts.
    "batch": {},
    "event": {"kind": "practice", "name": "", "round": "", "day": ""},
}
_CHOICES = {
    "language": LANGUAGES,
    "handedness": ("right", "left"),
    "bow": BOWS,
    "target_face": TARGET_FACES,
    "coach_mode": ("ai", "book", "rules"),
}
NUMBER_LIMITS = {"distance_m": (3, 90), "arrows": (3, 12), "shaft_mm": (3.0, 9.5), "sight_cm": (50, 120)}


def blank_end() -> Dict[str, Any]:
    return {
        "id": new_id(),
        "rev": new_id(),  # changes whenever the editor must reload its points
        "source": "photo",
        "ts": None,  # when it was shot: from the photo, or the moment of saving
        "dated": True,  # the photo says when it was taken
        "token": None,  # the photo's place in the browser's queue
        "saved": None,  # when it was saved first
        "notice": "",
        "left": 0,  # photos waiting after this one
        "left_tokens": [],
        "photo": None,
        "error": None,
        "face_found": False,
        "found": 0,  # points suggested from the photo
        "unsure": [],
        "quality": None,
        "debug": {},
        "read": None,  # all marks of the photo with their scores, to cut to another number of arrows
        "auto": None,  # the points as they came from the photo
        "seg": None,  # its own conditions, when several photos are not all of one kind
        "points": [],
        "called": None,  # the scores as called at the target, when they are not the calculated ones
        "transform": [0.0, 0.0, 1.0],
        "rest_missed": False,
        "self_report": "none",
        "archer_note": "",
        "confirmed": False,
        "ai": None,  # last answer of the language model for this end
        "questions": [],
    }


def clean_settings(raw: Any) -> Dict[str, Any]:
    """Accept only known settings with valid values from browser storage."""
    settings = deepcopy(DEFAULT_SETTINGS)
    for key, value in raw.items() if isinstance(raw, dict) else ():
        if key in _CHOICES:
            if isinstance(value, str) and value in _CHOICES[key]:
                settings[key] = value
        elif key in NUMBER_LIMITS:
            low, high = NUMBER_LIMITS[key]
            if isinstance(value, (int, float)) and not isinstance(value, bool) and low <= value <= high:
                settings[key] = type(DEFAULT_SETTINGS[key])(value)
        elif key == "focus" and isinstance(value, list):
            settings[key] = [item for item in value if isinstance(item, str) and item in FOCUS_CARDS]
        elif key == "batch":
            settings[key] = clean_batch(value)
        elif key == "event" and isinstance(value, dict):
            settings[key] = {
                "kind": "match" if value.get("kind") == "match" else "practice",
                **{name: value[name][:60] if isinstance(value.get(name), str) else "" for name in ("name", "day")},
                "round": value.get("round") if value.get("round") in ROUNDS else "",
            }
    return settings


def current_event() -> Dict[str, str]:
    """Kind and name for the ends recorded now."""
    event = {**DEFAULT_SETTINGS["event"], **st.session_state["settings"]["event"]}
    return event if event["day"] == local_now().date().isoformat() else deepcopy(DEFAULT_SETTINGS["event"])


def conditions_for(end: Dict[str, Any]) -> Dict[str, Any]:
    """The settings, with the conditions of this end where it has its own."""
    chosen, own = st.session_state["settings"], end.get("seg")
    return {**chosen, **{name: own[name] for name in ("distance_m", "target_face", "arrows")}} if own else chosen


def event_for(end: Dict[str, Any]) -> Dict[str, str]:
    event, own = current_event(), end.get("seg")
    if not own:
        return event
    return {**event, "round": own["round"], "name": event["name"] if own["name"] is None else own["name"],
            "kind": "match" if own["round"] == "match" else event["kind"]}


def set_event(kind: str, name: str, round_key: str = "") -> None:
    st.session_state["settings"]["event"] = {
        "kind": kind, "name": " ".join(name.split())[:60], "round": round_key, "day": local_now().date().isoformat()
    }


def use_stage(stage: Stage) -> None:
    """Distance, face and arrows of one part of a round."""
    st.session_state["settings"].update(distance_m=stage.distance_m, target_face=stage.face, arrows=stage.per_end)


def guess_language(locale: Optional[str]) -> str:
    prefix = (locale or "").lower()[:2]
    if prefix in LANGUAGES:
        return prefix
    return "en" if prefix else DEFAULT_SETTINGS["language"]


def init_state() -> None:
    state = st.session_state
    if "settings" not in state:
        state["settings"] = {
            **deepcopy(DEFAULT_SETTINGS),
            "language": guess_language(getattr(st.context, "locale", None)),
        }
    # ``stored_*`` is what the browser had when it was read; the difference to
    # the current lists is what it still has to write.
    for name, value in {
        "log": [], "reviews": [], "stored_log": {}, "stored_reviews": {}, "skipped": [], "draft": None,
        "batch": None, "batch_saved": [], "last_backup": None, "hydrated": False, "ask_token": new_id(), "photo_outbox": {}, "thumbs": {},
        # The account; see sync.py. ``owner`` is whose ends this browser holds.
        "account": None, "login": "", "owner": None, "waiting_login": False, "account_notice": None,
        "cloud_known": {"log": {}, "reviews": {}}, "cloud_photos": set(), "cloud_settings": None,
        "cloud_problem": None, "cloud_retry": 0.0, "photos_missing": set(), "wipe": None, "new_recovery": None,
    }.items():
        if name not in state:
            state[name] = value
    if "end" not in state:
        state["end"] = blank_end()
    # A page that was open during an update still has the ends of the version before.
    for end in (state["end"], *(state["batch"]["ends"] if state["batch"] else ())):
        if "called" not in end:
            for name, value in blank_end().items():
                end.setdefault(name, value)


def start_new_end() -> None:
    source = st.session_state["end"]["source"]
    st.session_state["end"] = {**blank_end(), "source": source}


def _changes(kind: str) -> tuple[list[Dict[str, Any]], list[str]]:
    current, stored = st.session_state[kind], st.session_state[f"stored_{kind}"]
    ids = {item["id"] for item in current}
    gone = st.session_state.setdefault(f"seen_{kind}", set())
    gone |= set(stored) | ids
    return [item for item in current if stored.get(item["id"]) != item], sorted(gone - ids)


def _draft() -> Optional[Dict[str, Any]]:
    """The part of an unfinished end that a refresh would lose."""
    end = st.session_state["end"]
    if end["confirmed"] or not (end["photo"] or end["points"] or end["called"]):
        return None
    return {name: end[name] for name in DRAFT_FIELDS}


def store_data(send_photos: Sequence[str] = ()) -> Dict[str, Any]:
    """What the browser has to keep. It is asked for its old data first."""
    state = st.session_state
    if not state["hydrated"]:
        return {"key": STORE_KEY, "ask": state["ask_token"]}
    log, deleted = _changes("log")
    reviews, deleted_reviews = _changes("reviews")
    return {
        "key": STORE_KEY,
        "ask": None,
        "settings": json.dumps({"settings": state["settings"]}, ensure_ascii=False, separators=(",", ":")),
        "log": log,
        "deleted": deleted,
        "reviews": reviews,
        "deleted_reviews": deleted_reviews,
        "skipped": state["skipped"],
        "draft": _draft(),
        "login": state["login"],
        "owner": state["owner"],
        "wipe": state["wipe"],
        "send_photos": list(send_photos),
    }


def hydrate(found: Dict[str, Any]) -> None:
    """Load what this browser saved earlier, keeping ends added meanwhile."""
    state = st.session_state
    state["hydrated"] = True
    try:
        old = json.loads(found.get("text") or "{}")
    except (TypeError, json.JSONDecodeError):
        old = {}
    old = old if isinstance(old, dict) else {}
    if isinstance(old.get("settings"), dict):
        state["settings"] = clean_settings(old["settings"])
    stored = found.get("log") if isinstance(found.get("log"), list) else []
    state["stored_log"] = {item["id"]: item for item in stored if isinstance(item, dict) and item.get("id")}
    log = clean_log(stored)
    if not found.get("migrated"):
        # Earlier versions kept the whole history next to the settings.
        log, _ = merge_logs(log, clean_log(old.get("log")))
    state["log"], _ = merge_logs(log, state["log"])
    kept = found.get("reviews") if isinstance(found.get("reviews"), list) else []
    state["stored_reviews"] = {item["id"]: item for item in kept if isinstance(item, dict) and item.get("id")}
    state["reviews"] = clean_reviews(kept)
    state["login"] = str(found.get("login") or "")[:200]
    state["owner"] = found["owner"] if isinstance(found.get("owner"), str) else None
    state["last_backup"] = found.get("backup") if isinstance(found.get("backup"), dict) else None
    draft = found.get("draft") if isinstance(found.get("draft"), dict) else None
    if draft and draft.get("source") in ("manual", "score") and not state["end"]["points"]:
        state["end"].update(source=draft["source"])
        resume(state["end"], draft)
    else:
        state["draft"] = draft


def resume(end: Dict[str, Any], draft: Dict[str, Any]) -> None:
    """Put back what was already entered for this end."""
    points = clean_points(draft.get("points"))
    moved = draft.get("transform")
    if isinstance(moved, list) and len(moved) == 3 and all(isinstance(value, (int, float)) for value in moved):
        end["transform"] = [float(value) for value in moved]
    if isinstance(draft.get("ts"), str) and parse_time(draft["ts"]):
        end["ts"] = draft["ts"]
    end.update(
        id=str(draft.get("id") or end["id"])[:40],
        points=points,
        called=clean_labels(draft.get("called")),
        rest_missed=draft.get("rest_missed") is True,
        self_report=draft["self_report"] if draft.get("self_report") in SELF_REPORTS else "none",
        archer_note=str(draft.get("archer_note") or "")[:300],
    )


def parse_time(text: Any) -> Optional[datetime]:
    """A stored time with the archer's time zone, or ``None``."""
    try:
        stamp = datetime.fromisoformat(str(text))
    except ValueError:
        return None
    return stamp if stamp.tzinfo else stamp.replace(tzinfo=local_now().tzinfo)


def local_now() -> datetime:
    """The archer's clock; the server usually runs on UTC."""
    try:
        return datetime.now(ZoneInfo(st.context.timezone))
    except Exception:  # no browser context, or an unknown zone name
        return datetime.now(timezone.utc).astimezone()
