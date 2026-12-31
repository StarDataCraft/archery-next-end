"""Browser components, written as plain HTML/CSS/JS with no build step."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

import streamlit as st

_HERE = Path(__file__).parent


def _read(name: str) -> str:
    return (_HERE / name).read_text(encoding="utf-8")


_DB = _read("db.js")  # shared by every component that touches the browser's database
_editor = st.components.v2.component(
    "next_end_target_editor",
    html=_read("editor.html"),
    css=_read("editor.css"),
    js=_DB + _read("editor.js"),
)
_store = st.components.v2.component("next_end_store", html="<span hidden></span>", js=_DB + _read("store.js"))
_picker = st.components.v2.component(
    "next_end_picker", html=_read("picker.html"), css=_read("picker.css"), js=_DB + _read("picker.js")
)
_ends = st.components.v2.component(
    "next_end_list", html='<div class="ends"></div>', css=_read("ends.css"), js=_DB + _read("ends.js")
)
_card = st.components.v2.component(
    "next_end_card", html='<div class="card"><div class="sheet"></div><button type="button"></button><div class="note"></div></div>',
    css=_read("card.css"), js=_read("card.js")
)
_keypad = st.components.v2.component(
    "next_end_keypad", html='<div class="pad"></div>', css=_read("keypad.css"), js=_read("keypad.js")
)
_batch = st.components.v2.component(
    "next_end_batch", html='<div class="batch"></div>', css=_read("batch.css"), js=_DB + _read("batch.js")
)
_photo = st.components.v2.component(
    "next_end_photo",
    html='<div class="shot"><svg viewBox="25 25 850 850" role="img"></svg><button type="button" hidden></button></div>',
    css=_read("photo.css"),
    js=_DB + _read("photo.js"),
)
_backup = st.components.v2.component(
    "next_end_backup",
    html='<div class="backup"><button type="button"></button>'
         '<label><input type="file" accept=".json,application/json"><span></span></label><p role="status"></p></div>',
    css=_read("backup.css"),
    js=_DB + _read("backup.js"),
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
    save_as: Optional[str] = None,
) -> None:
    """The edited value is in ``st.session_state["target_editor"]["value"]``.

    ``points`` is only the starting position. The browser owns the points until
    ``rev`` changes, so a slow rerun can never overwrite a newer edit.
    """
    _editor(
        key="target_editor",
        data={
            "rev": rev,
            "points": [[p["x"], p["y"]] for p in points],
            "tf": transform,
            "photo": photo,
            "save_as": save_as,
            "min_score": min_score,
            "max": max_points,
            "labels": labels,
        },
        default={"value": None},
        on_value_change=_ignore,
    )


def browser_store(data: Dict[str, Any]) -> Any:
    """Read this browser's history when ``data["ask"]`` is set, else keep it up to date."""
    return _store(
        key="browser_store",
        data=data,
        default={"failed": False},
        on_loaded_change=_ignore,
        on_failed_change=_ignore,
        on_photos_change=_ignore,
        height=1,
    )


def photo_waiting() -> bool:
    """Has the browser handed over a photo for this run?"""
    value = st.session_state.get("photo_picker")
    return bool(value and value.get("photo"))


def photo_picker(
    *, turn: str, skipped: List[str], several: bool, expecting: bool, labels: Dict[str, str]
) -> Optional[Dict[str, Any]]:
    """The next photo to check, once for each ``turn``.

    While ``expecting`` more photos it answers ``{"none": True}`` when there are none.
    """
    return _picker(
        key="photo_picker", data={"turn": turn, "skipped": skipped, "several": several, "expecting": expecting, "labels": labels},
        on_photo_change=_ignore,
    ).photo


def ends_list(*, days: List[Dict[str, Any]], picked: Optional[str]) -> Optional[Dict[str, Any]]:
    return _ends(
        key="ends_list", data={"days": days, "picked": picked}, default={"picked": None}, on_picked_change=_ignore
    ).picked


def batch_grid(groups: List[Dict[str, Any]]) -> Optional[str]:
    """The id of the photo that was tapped. Also keeps the photos in the browser's database."""
    return _batch(key="batch_grid", data={"groups": groups}, on_picked_change=_ignore).picked


def score_card(*, place: str, svg: str, name: str, labels: Dict[str, str]) -> None:
    """The drawn score card with a button that saves or shares it as a picture."""
    _card(key=f"score_card_{place}", data={"svg": svg, "name": name, "labels": labels})


def keypad(
    *, key: str, rev: str, labels: List[str], slots: int, values: List[str], fixed: bool, fill: Dict[str, str],
    text: Dict[str, str],
) -> Optional[List[str]]:
    """Scores typed by hand, or ``None`` while nothing was tapped for this ``rev``.

    ``fixed`` allows changing the values but not taking arrows away.
    """
    value = _keypad(
        key=key, data={"rev": rev, "labels": labels, "slots": slots, "values": values, "fixed": fixed, "fill": fill, "text": text},
        default={"value": None}, on_value_change=_ignore,
    ).value
    return value.get("labels") if isinstance(value, dict) and value.get("rev") == rev else None


def end_photo(
    *, end_id: str, points: List[Dict[str, float]], view: List[float], rings: str, labels: Dict[str, str],
    photo: Optional[str] = None,
) -> None:
    """``photo`` is shown when this browser has no copy of its own."""
    _photo(
        key="end_photo",
        data={"id": end_id, "points": [[p["x"], p["y"]] for p in points], "view": view, "rings": rings, "labels": labels,
              "photo": photo},
    )


def backup_buttons(*, key: str, count: int, labels: Dict[str, str], only_restore: bool = False) -> Any:
    return _backup(
        key="backup", data={"key": key, "count": count, "labels": labels, "only_restore": only_restore},
        on_saved_change=_ignore, on_restored_change=_ignore,
    )
