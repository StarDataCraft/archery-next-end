"""Several photos at once: a whole practice or match.

Every photo is read first. Then all of them are shown together with their
marks. Those without any doubt are saved with one tap, the others are opened
one by one.
"""
from __future__ import annotations

import base64
import logging
from typing import Any, Dict, List

import streamlit as st

from ..components import batch_grid
from ..evidence import entry_points
from ..photo import PhotoError, history_copies
from ..scoring import score_end
from ..sessions import split_sessions
from ..state import blank_end, start_new_end
from ..storage import new_id
from ..target_face import get_face
from . import end as end_page
from . import session
from .common import settings, tr

logger = logging.getLogger(__name__)
MAX_AT_ONCE = 40  # photos held in memory; the rest waits in the browser
SAME_MARK = 14.0  # canonical units; two photos of one end agree better than this


def _same_end(a: List[Dict[str, float]], b: List[Dict[str, float]]) -> bool:
    """Two photos of the same arrows, for example taken twice to be safe."""
    if len(a) != len(b) or len(a) < 3:
        return False
    rest = [(p["x"], p["y"]) for p in b]
    for point in a:
        near = min(rest, key=lambda q: (q[0] - point["x"]) ** 2 + (q[1] - point["y"]) ** 2)
        if (near[0] - point["x"]) ** 2 + (near[1] - point["y"]) ** 2 > SAME_MARK**2:
            return False
        rest.remove(near)
    return True


def doubts(end: Dict[str, Any], others: List[List[Dict[str, float]]]) -> List[str]:
    """Why this photo should be looked at before it is saved."""
    if not end["face_found"]:
        return [tr("doubt_face")]
    found = []
    missing = end_page.slots_of(end) - len(end["points"])
    if missing > 0 and not end["rest_missed"]:
        found.append(tr("doubt_missing", count=missing))
    if end["unsure"]:
        found.append(tr("doubt_unsure"))
    flags = (end["quality"] or {}).get("flags", [])
    if "image_blur" in flags or "alignment_uncertain" in flags:
        found.append(tr("doubt_image"))
    if any(_same_end(end["points"], points) for points in others):
        found.append(tr("doubt_same"))
    return found


def _split(batch: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[tuple[Dict[str, Any], List[str]]]]:
    clear, open_ = [], []
    dates = {end["ts"][:10] for end in batch["ends"]}
    seen = [entry_points(entry) for entry in st.session_state["log"] if entry["ts"][:10] in dates]
    for end in batch["ends"]:
        why = doubts(end, seen)
        seen.append(end["points"])
        if why:
            open_.append((end, why))
        else:
            clear.append(end)
    return clear, open_


def _score(end: Dict[str, Any]) -> Dict[str, Any]:
    return score_end([(p["x"], p["y"]) for p in end["points"]], get_face(settings()["target_face"]),
                     shaft_mm=settings()["shaft_mm"], misses=end_page.misses_of(end))


def _small(end: Dict[str, Any]) -> str:
    if not end.get("small"):
        data = base64.b64decode(end["photo"].partition(",")[2])
        try:
            data = history_copies(data)[0]
        except PhotoError:
            logger.warning("Photo could not be made smaller")
        end["small"] = "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")
    return end["small"]


def _card(end: Dict[str, Any], why: List[str]) -> Dict[str, Any]:
    result = _score(end)
    return {
        "id": end["id"], "photo": _small(end), "view": end["transform"], "scores": " ".join(result["labels"]) or "–",
        "points": [[p["x"], p["y"]] for p in end["points"]], "total": str(result["total"]), "unsure": list(end["unsure"]),
        "note": (" " if settings()["language"] == "en" else "").join(why),
    }


# ---- callbacks


def _save_clear() -> None:
    clear, _ = _split(st.session_state["batch"])
    for end in clear:
        end_page.save_batch_end(end)


def _discard() -> None:
    state = st.session_state
    state["skipped"].extend(end["token"] for end in state["batch"]["ends"])
    state["batch"] = None
    start_new_end()


def _finish() -> None:
    st.session_state["batch_saved"] = []
    start_new_end()


# ---- pages


def _read(batch: Dict[str, Any]) -> None:
    """Take the next photo from the browser. Each one is a short run of its own."""
    state = st.session_state
    done = len(batch["ends"]) + batch["failed"]
    st.progress(done / max(1, done + batch["left"]), text=tr("batch_reading", done=done, total=done + batch["left"]))
    st.caption(tr("batch_reading_help"))
    sent = end_page.picker(batch["turn"], [*state["skipped"], *(end["token"] for end in batch["ends"])], True)
    if not sent:
        return
    end = {**blank_end(), "source": "batch"}
    end_page.load_photo(end, sent)
    batch.update(left=end["left"], turn=new_id())
    if end["error"]:
        batch["failed"] += 1
        state["skipped"].append(end["token"])
    elif end["token"] and all(item["id"] != end["id"] for item in batch["ends"]):
        batch["ends"].append(end)
    st.rerun()


def _overview(batch: Dict[str, Any]) -> None:
    clear, doubtful = _split(batch)
    batch["doubtful"] = [end["id"] for end, _ in doubtful]
    end_page.conditions_menu()
    dates = sorted({end["ts"][:10] for end in batch["ends"]})
    if len(dates) > 1:
        st.info(tr("batch_dates", count=len(dates), dates=", ".join(dates)))
    if batch["failed"]:
        st.warning(tr("batch_failed", count=batch["failed"]))
    if batch["notice"]:
        st.caption(batch["notice"])
    st.markdown(tr("batch_help"))
    if clear:
        scores = [_score(end) for end in clear]
        st.button(tr("batch_save", count=len(clear)), type="primary", width="stretch", on_click=_save_clear)
        st.caption(tr("batch_sum", total=sum(s["total"] for s in scores), best=10 * sum(len(s["scores"]) for s in scores)))
    groups = []
    if doubtful:
        groups.append({"title": tr("batch_doubtful", count=len(doubtful)), "cards": [_card(e, why) for e, why in doubtful]})
    if clear:
        groups.append({"title": tr("batch_clear", count=len(clear)), "cards": [_card(end, []) for end in clear]})
    picked = batch_grid(groups)
    if picked:
        chosen = next((end for end in batch["ends"] if end["id"] == picked), None)
        if chosen:
            chosen["source"] = "batch"
            st.session_state["end"] = chosen
            st.rerun()
    with st.popover(tr("batch_discard"), type="tertiary"):
        st.markdown(tr("batch_discard_sure", count=len(batch["ends"])))
        st.button(tr("batch_discard_yes"), on_click=_discard)


def _saved() -> None:
    """What was just saved, as one session."""
    ids = set(st.session_state["batch_saved"])
    touched = [item for item in split_sessions(st.session_state["log"]) if ids & {entry["id"] for entry in item.ends}]
    if not touched:
        _finish()
        st.rerun()
    st.success(tr("batch_saved", count=len(ids)))
    chosen = touched[-1]
    if len(touched) > 1:
        titles = {item.id: session.title(item) for item in touched}
        picked = st.selectbox(tr("open_session"), list(titles)[::-1], format_func=titles.__getitem__)
        chosen = next(item for item in touched if item.id == picked)
    st.button(tr("batch_next"), type="primary", width="stretch", on_click=_finish)
    session.report(chosen, "batch")


def render() -> None:
    state, batch = st.session_state, st.session_state["batch"]
    if state["end"]["confirmed"] or end_page.in_batch(state["end"]):
        end_page.render()
        return
    if batch and batch["arrows"] != settings()["arrows"] and batch["ends"]:
        # The reading depends on the number of arrows: do it again for what is not saved yet.
        batch.update(arrows=settings()["arrows"], left=batch["left"] + len(batch["ends"]), ends=[], turn=new_id())
    if batch and batch["left"] and len(batch["ends"]) < MAX_AT_ONCE:
        _read(batch)
    elif batch and batch["ends"]:
        _overview(batch)
    elif batch or state["batch_saved"]:
        state["batch"] = None
        if state["batch_saved"]:
            _saved()
        else:
            end_page.render()
    else:
        end_page.render()
