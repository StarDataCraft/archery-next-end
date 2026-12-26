# src/state.py
"""Session state. ``settings`` and ``log`` are mirrored to the browser."""
from __future__ import annotations

import json
from copy import deepcopy
from datetime import datetime, timezone
from typing import Any, Dict, Optional
from zoneinfo import ZoneInfo

import streamlit as st

from .analysis import DEFAULT_SIGHT_CM
from .coach import FOCUS_CARDS
from .scoring import DEFAULT_SHAFT_MM
from .storage import clean_log, merge_logs, new_id
from .target_face import DEFAULT_FACE, TARGET_FACES

STORE_KEY = "archery-next-end"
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
        "source": "upload",
        "photo_key": None,
        "photo": None,
        "error": None,
        "face_found": False,
        "found": 0,  # points suggested from the photo
        "unsure": [],
        "quality": None,
        "debug": {},
        "points": [],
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
    return settings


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
    if "log" not in state:
        state["log"] = []
    if "end" not in state:
        state["end"] = blank_end()
    if "hydrated" not in state:
        state["hydrated"] = False


def start_new_end() -> None:
    source = st.session_state["end"]["source"]
    st.session_state["end"] = {**blank_end(), "source": source}


def store_text() -> Optional[str]:
    """What to write to the browser; nothing until its old data was read."""
    if not st.session_state["hydrated"]:
        return None
    return json.dumps(
        {"settings": st.session_state["settings"], "log": st.session_state["log"]},
        ensure_ascii=False,
        separators=(",", ":"),
    )


def hydrate(text: Optional[str]) -> None:
    """Load what this browser saved earlier, keeping ends added meanwhile."""
    st.session_state["hydrated"] = True
    if not text:
        return
    try:
        raw = json.loads(text)
    except (TypeError, json.JSONDecodeError):
        return
    if not isinstance(raw, dict):
        return
    if isinstance(raw.get("settings"), dict):
        st.session_state["settings"] = clean_settings(raw["settings"])
    st.session_state["log"], _ = merge_logs(clean_log(raw.get("log")), st.session_state["log"])


def local_now() -> datetime:
    """The archer's clock; the server usually runs on UTC."""
    try:
        return datetime.now(ZoneInfo(st.context.timezone))
    except Exception:  # no browser context, or an unknown zone name
        return datetime.now(timezone.utc).astimezone()
