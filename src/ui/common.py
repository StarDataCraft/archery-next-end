from __future__ import annotations

from typing import Any, Callable, Dict, Iterable, Sequence

import streamlit as st

from .. import llm
from ..i18n import t
from ..target_face import RING_FILL, get_face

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


def model_config() -> llm.LLMConfig | None:
    try:
        return llm.load_config({"llm": dict(st.secrets.get("llm") or {})})
    except Exception:  # no secrets file, or a malformed one: run without a model
        return None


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
