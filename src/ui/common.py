from __future__ import annotations

import re
from typing import Any, Callable, Dict, Iterable, Sequence

import streamlit as st

from .. import cloud as cloud_storage
from .. import llm
from ..components import keypad
from ..i18n import t
from ..scoring import X_FACE_CM, clean_labels
from ..target_face import RING_FILL, get_face

ENDS_BEFORE_BACKUP = 20
MAX_MODEL_CALLS = 30  # per visit, so that one visitor cannot use up the free quota
FONT = "font-variant-numeric:tabular-nums;font-family:inherit"


def settings() -> Dict[str, Any]:
    return st.session_state["settings"]


def tr(key: str, **values: Any) -> str:
    return t(key, settings()["language"], **values)


def _copy_to_settings(key: str) -> None:
    value = st.session_state[f"w_{key}"]
    if value is not None:  # a segmented control can be tapped off
        settings()[key] = value


def bound(widget: Callable[..., Any], key: str, label: str, **options: Any) -> Any:
    """Render a widget that edits ``settings[key]``.

    Streamlit forgets a widget's value when the widget is not on screen, so the
    settings dictionary is the source of truth and the widget only mirrors it.
    """
    st.session_state[f"w_{key}"] = settings()[key]
    return widget(label, key=f"w_{key}", on_change=_copy_to_settings, args=(key,), **options)


def keys_for(face_key: str) -> list[str]:
    """The values that can be shot on this face, from high to low."""
    face = get_face(face_key)
    return ["X"] * (face.diameter_cm >= X_FACE_CM) + [str(score) for score in range(10, face.min_score - 1, -1)] + ["M"]


def score_pad(*, key: str, rev: str, labels: Sequence[str], slots: int, face_key: str, fixed: bool) -> list[str] | None:
    """Scores typed by hand; ``None`` until something was tapped."""
    return clean_labels(keypad(
        key=key, rev=rev, labels=list(labels), slots=slots, values=keys_for(face_key), fixed=fixed,
        fill={str(score): colour for score, colour in RING_FILL.items()},
        text={"arrow": tr("pad_arrow"), "back": tr("pad_back")},
    ))


def names(options: Iterable[Any], name: Callable[[Any], str]) -> Callable[[Any], str]:
    """A ``format_func`` with the labels already looked up in this language."""
    return {option: name(option) for option in options}.__getitem__


@st.cache_resource
def _budget() -> llm.DailyBudget:
    return llm.DailyBudget()


def model_coach() -> tuple[llm.LLMConfig, llm.DailyBudget] | None:
    """The language model, when the owner configured one and it is switched on."""
    config = model_config()
    return (config, _budget()) if config and settings()["coach_mode"] == "ai" else None


@st.cache_resource(on_release=lambda storage: storage.close())
def _cloud(config: cloud_storage.CloudConfig) -> cloud_storage.Cloud:
    return cloud_storage.Cloud(config)


def cloud() -> cloud_storage.Cloud | None:
    """Accounts and permanent storage, when the owner connected a database."""
    try:
        config = cloud_storage.load_config({"database": dict(st.secrets.get("database") or {})})
    except Exception:  # no secrets file, or a malformed one
        return None
    return _cloud(config) if config else None


def may_call_model() -> bool:
    used = st.session_state.get("model_calls", 0)
    st.session_state["model_calls"] = used + 1
    return used < MAX_MODEL_CALLS


def model_config() -> llm.LLMConfig | None:
    try:
        return llm.load_config({"llm": dict(st.secrets.get("llm") or {})})
    except Exception:  # no secrets file, or a malformed one: run without a model
        return None


def plain(text: str) -> str:
    """The archer's own words inside markdown, shown exactly as typed."""
    return re.sub(r"([\\`*_{}\[\]()#+\-.!|<>~$:])", r"\\\1", text)


def face_name(key: str) -> str:
    return tr(get_face(key).label_key)


def _cell(label: str) -> str:
    score = 10 if label == "X" else 0 if label == "M" else int(label)
    fill = RING_FILL.get(score, "#EEF2F4")
    ink = "#16242D" if score in (0, 1, 2, 9, 10) else "#FFFFFF"
    return (
        f'<td style="background:{fill};color:{ink};border:1px solid #16242D;height:46px;'
        f'text-align:center;font-weight:700;font-size:21px;padding:0">{label}</td>'
    )


def scorecard(labels: Sequence[str], slots: int, total: int, average: float) -> None:
    """The end as on a paper score sheet, each box in its ring colour.

    ``labels`` come from ``scoring`` or a validated log, never from free text.
    """
    cells = "".join(_cell(label) for label in labels)
    empty = "".join(
        '<td style="border:1px dashed #8FA0AA;height:46px;padding:0"></td>'
        for _ in range(max(0, slots - len(labels)))
    )
    count = max(slots, len(labels), 1)
    numbers = "".join(
        f'<td style="text-align:center;font-size:13px;color:#52646F;padding:2px 0 0;border:0">{i + 1}</td>'
        for i in range(count)
    )
    st.html(
        f'<div style="max-width:640px;margin:0 auto;{FONT}">'
        f'<table style="width:100%;table-layout:fixed;border-collapse:collapse"><tr>{cells}{empty}</tr>'
        f"<tr>{numbers}</tr></table>"
        f'<p style="margin:6px 0 0;font-size:17px">{tr("total")} <b style="font-size:26px">{total}</b>'
        f'<span style="margin-left:18px">{tr("average")} <b>{average:.2f}</b></span></p></div>'
    )


def offset_text(dx_cm: float, dy_cm: float) -> str:
    """Group position in words. Positive x is right, positive y is up."""
    parts = []
    if abs(dx_cm) >= 0.5:
        parts.append(f"{tr('dir_right' if dx_cm > 0 else 'dir_left')} {abs(dx_cm):.1f} cm")
    if abs(dy_cm) >= 0.5:
        parts.append(f"{tr('dir_up' if dy_cm > 0 else 'dir_down')} {abs(dy_cm):.1f} cm")
    joiner = ", " if settings()["language"] == "en" else "、"
    return joiner.join(parts) or tr("on_centre")


def pin_move(sight: Dict[str, float]) -> str:
    """How far to move the sight pin, in words."""
    parts = []
    if abs(sight["pin_x_mm"]) >= 0.2:
        parts.append(f"{tr('dir_right' if sight['pin_x_mm'] > 0 else 'dir_left')} {abs(sight['pin_x_mm']):.1f} mm")
    if abs(sight["pin_y_mm"]) >= 0.2:
        parts.append(f"{tr('move_up' if sight['pin_y_mm'] > 0 else 'move_down')} {abs(sight['pin_y_mm']):.1f} mm")
    return (", " if settings()["language"] == "en" else "、").join(parts)


def backup_reminder() -> None:
    """Browsers may delete stored data, so many new ends call for a backup."""
    if st.session_state["account"]:
        return
    if cloud():
        if st.session_state["log"]:
            st.info(tr("account_hint"), icon=":material/cloud_upload:")
        return
    log, last = st.session_state["log"], st.session_state["last_backup"] or {}
    known = last.get("count")
    fresh = len(log) - (known if isinstance(known, int) else 0)
    if fresh >= ENDS_BEFORE_BACKUP:
        st.warning(tr("backup_due", count=fresh), icon=":material/save:")
