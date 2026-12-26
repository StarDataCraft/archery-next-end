"""Browser components, written as plain HTML/CSS/JS with no build step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

_HERE = Path(__file__).parent


def _read(name: str) -> str:
    return (_HERE / name).read_text(encoding="utf-8")


_editor = st.components.v2.component(
    "next_end_target_editor",
    html=_read("editor.html"),
    css=_read("editor.css"),
    js=_read("editor.js"),
)
_store = st.components.v2.component(
    "next_end_browser_store", html='<span hidden></span>', js=_read("store.js")
)


def _ignore() -> None:
    """Registering a callback is what makes Streamlit expose the value."""


def target_editor(
    *,
    rev: str,
    points: List[Dict[str, float]],
    transform: List[float],
    photo: Optional[str],
    min_score: int,
    max_points: int,
    labels: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    """Return the edited value for ``rev``, or ``None`` before the first edit.

    ``points`` is only the starting position. The browser owns the points until
    ``rev`` changes, so a slow rerun can never overwrite a newer edit.
    """
    result = _editor(
        key="target_editor",
        data={
            "rev": rev,
            "points": [[p["x"], p["y"]] for p in points],
            "tf": transform,
            "photo": photo,
            "min_score": min_score,
            "max": max_points,
            "labels": labels,
        },
        default={"value": None},
        on_value_change=_ignore,
    )
    value = result.value
    return value if value and value.get("rev") == rev else None


def browser_store(*, key: str, text: Optional[str]) -> Any:
    """Read ``key`` once from localStorage; write ``text`` whenever it changes."""
    return _store(
        key="browser_store",
        data={"key": key, "text": text},
        default={"loaded": None, "failed": False},
        on_loaded_change=_ignore,
        on_failed_change=_ignore,
        height=1,
    )
