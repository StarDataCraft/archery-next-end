"""Pieces that the tendencies and the page of one session have in common."""
from __future__ import annotations

import logging
from typing import Any, Dict, List

import streamlit as st

from ..advisor import summarize_history
from ..analysis import sight_correction
from ..coach import BOOK_CARDS
from ..insights import conditions, describe, group_days
from ..llm import LLMError
from ..sessions import Session
from ..state import local_now, parse_time
from ..storage import clean_reviews, new_id
from ..target_face import get_face
from .common import face_name, may_call_model, model_coach, pin_move, settings, tr

logger = logging.getLogger(__name__)


def conditions_name(key: tuple[int, str, str]) -> str:
    text = tr("history_face", distance=key[0], face=face_name(key[1]))
    bows = {conditions(entry)[2] for entry in st.session_state["log"]}
    if len(bows) > 1:
        text += (", " if settings()["language"] == "en" else "、") + tr(f"bow_{key[2]}")
    return text


def time_of(entry: Dict[str, Any]) -> str:
    return parse_time(entry["ts"]).strftime("%Y-%m-%d %H:%M")


def found(history: Dict[str, Any]) -> None:
    lang = settings()["language"]
    findings = list(history["findings"].values())
    for finding in findings:
        if finding.found:
            title, detail = describe(finding, lang)
            st.markdown(f"**{title}**  \n{detail}")
            if finding.key == "bias" and finding.state == "found":
                _sight(finding.values["found"], history["entries"][-1])
    if not any(finding.found for finding in findings):
        st.markdown(tr("ins_nothing"))
    joiner = ", " if lang == "en" else "、"
    for state, text in (("unclear", "ins_not_seen"), ("too_few", "ins_too_few")):
        rest = [tr(f"ins_{finding.key}_name") for finding in findings if finding.state == state]
        if rest:
            st.caption(tr(text, names=joiner.join(rest)))
    progress = history["findings"].get("progress")
    if progress and progress.state == "too_few":
        st.caption(tr("ins_progress_need"))


def _sight(found: Dict[str, float], entry: Dict[str, Any]) -> None:
    distance, face_key, bow = conditions(entry)
    if bow == "barebow":
        return
    px = get_face(face_key).cm_per_px
    offset = {"offset": {"dx": found.get("x", 0.0) / px, "dy": -found.get("y", 0.0) / px}}
    move = pin_move(sight_correction(offset, face_key, distance, settings()["sight_cm"]))
    if move:
        st.markdown(tr("ins_sight", move=move, sight_cm=settings()["sight_cm"]))


def practice(history: Dict[str, Any]) -> None:
    """One card from the book that fits the tendencies."""
    lang = settings()["language"]
    card = BOOK_CARDS[history["topics"][0]]

    def text(name: str) -> str:
        return card[name].get(lang) or card[name]["en"]

    st.subheader(tr("practice_title"), anchor=False)
    with st.container(border=True):
        st.markdown(f"**{text('title')}**  \n{text('cue')}")
        st.markdown(f"{text('drill_name')}  \n{text('drill_how')}")
        st.caption(f"{tr('coach_source')}: {tr('coach_pdf_pages')} {card['pages']}")


def in_pain(entries: List[Dict[str, Any]]) -> bool:
    """Pain on the latest day: no drills until that is sorted out."""
    return any(entry.get("self_report") == "fatigue_or_pain" for entry in group_days(entries)[-1].ends)


def _write_review(history: Dict[str, Any], about: str, session_id: str) -> None:
    model = model_coach()
    with st.spinner(tr("ai_thinking")):
        try:
            if not may_call_model():
                raise LLMError("visit limit reached")
            answer = summarize_history(*model, history, settings())
            review = {"id": new_id(), "ts": local_now().isoformat(timespec="seconds"), "about": about,
                      **({"session": session_id} if session_id else {}), **answer}
            st.session_state["reviews"] = clean_reviews([*st.session_state["reviews"], review])
        except LLMError as exc:
            logger.warning("Summary not written: %s", exc)
            st.error(tr("review_failed"))
            return
    st.rerun()


def _delete_review(review_id: str) -> None:
    st.session_state["reviews"] = [item for item in st.session_state["reviews"] if item["id"] != review_id]


def _review(review: Dict[str, Any], place: str) -> None:
    st.caption(f"{time_of(review)}  \n{review['about']}")
    st.markdown(f"#### {review['title']}")
    st.markdown(review["summary"])
    st.markdown(f"**{tr('review_cue')}**  \n{review['cue']}")
    st.markdown(f"**{tr('review_plan')}**\n\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(review["plan"], 1)))
    st.markdown(f"**{tr('review_check')}**  \n{review['check']}")
    if review["pages"]:
        st.caption(f"{tr('coach_pdf_pages')}: {review['pages']}")
    st.button(tr("review_delete"), key=f"del_{place}_{review['id']}", type="tertiary", on_click=_delete_review,
              args=(review["id"],))


def reviews(history: Dict[str, Any], about: str, place: str = "trends", session: Session | None = None) -> None:
    """Written summaries: of one session, or of the recent time.

    ``place`` keeps the buttons apart, because every tab is on the page at once.
    """
    ids = {entry["id"] for entry in session.ends} if session else set()
    written = [item for item in st.session_state["reviews"] if (item.get("session") in ids if session else not item.get("session"))]
    model = model_coach()
    if not model and not written:
        return
    st.subheader(tr("session_review_title" if session else "review_title"), anchor=False)
    if model and st.button(
        tr("session_review_write" if session else "review_write"), icon=":material/edit_note:", width="stretch",
        key=f"write_{place}",
    ):
        _write_review(history, about, session.id if session else "")
    if model:
        st.caption(tr("review_note", provider=model[0].provider))
    if written:
        with st.container(border=True):
            _review(written[-1], place)
    if len(written) > 1:
        with st.expander(tr("review_older", count=len(written) - 1)):
            for item in reversed(written[:-1]):
                _review(item, place)
                st.divider()
