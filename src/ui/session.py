"""The page of one practice or match."""
from __future__ import annotations

import html
from typing import Any, Dict

import altair as alt
import pandas as pd
import streamlit as st

from ..analysis import sight_correction
from ..evidence import entry_points
from ..insights import describe
from ..rounds import ROUNDS, Card
from ..sessions import KINDS, Session, analyze_session, split_sessions
from ..state import local_now
from ..storage import add_scores, rename_session, without_ends
from ..target_face import face_svg, get_face
from . import card as card_page
from .common import FONT, names, pin_move, plain, score_pad, settings, tr
from .parts import conditions_name, found, in_pain, practice, reviews

LINE = "#0B6A9E"
PARTS = ("spread", "centre", "fliers", "misses", "unplaced")


def title(card: Card) -> str:
    """Date and what was shot. Plain text."""
    return f"{card.date}  {card_page.title(card)}"


def _rename(ids: list[str], key: str) -> None:
    state = st.session_state
    kind = state.get(f"kind_{key}") or "practice"
    state["log"] = rename_session(state["log"], ids, kind, state.get(f"name_{key}") or "", local_now(),
                                  state.get(f"round_{key}") or "")


def _delete(ids: list[str]) -> None:
    state = st.session_state
    state["log"], state["reviews"] = without_ends(state["log"], state["reviews"], ids, ids)
    state["open_session"] = None


def _add_scores(near: Dict[str, Any], before: bool, labels: list[str]) -> None:
    st.session_state["log"] = add_scores(st.session_state["log"], near, before, labels, local_now())


def _add_end(card: Card, place: str) -> None:
    """An end that nobody photographed still belongs on the card."""
    with st.popover(tr("add_end"), icon=":material/add:"):
        st.caption(tr("add_end_help"))
        options = [(entry, False) for entry in card.ends]
        options.insert(0, (card.ends[0], True))
        labels = [tr("add_end_first"), *(tr("add_end_after", number=number, scores=" ".join(entry["scoring"]["labels"]),
                                            distance=entry["distance_m"]) for number, entry in enumerate(card.ends, 1))]
        # The number of ends in the key: after adding one, the choice starts at the end again.
        where = st.selectbox(tr("add_end_where"), range(len(options)), index=len(options) - 1, format_func=labels.__getitem__,
                             key=f"add_where_{place}_{card.id}_{len(card.ends)}")
        near, before = options[where]
        slots = near["arrows_per_end"]
        typed = score_pad(key=f"add_pad_{place}", rev=f"{card.id}_{len(card.ends)}_{where}", labels=(), slots=slots,
                          face_key=near["target_face"], fixed=False)
        st.button(tr("save_end"), key=f"add_save_{place}", type="primary", on_click=_add_scores, args=(near, before, typed or []),
                  disabled=len(typed or ()) != slots, width="stretch")


def _delete_button(card: Card, place: str) -> None:
    ids = [entry["id"] for entry in card.ends]
    with st.popover(tr("session_delete"), type="tertiary"):
        st.markdown(tr("session_delete_sure", count=len(ids)))
        st.button(tr("delete_yes"), key=f"delete_{place}", on_click=_delete, args=(ids,))


def edit(ids: list[str], kind: str, name: str, round_key: str, place: str) -> None:
    """Change what these ends were part of."""
    # With the current values in the key, the fields never show what was typed before another change.
    key = f"{place}_{ids[0]}_{kind}_{name}_{round_key}"
    with st.popover(tr("session_edit"), icon=":material/edit:"):
        with st.form(f"rename_{key}", border=False):
            st.segmented_control(tr("kind"), KINDS, default=kind, key=f"kind_{key}", width="stretch",
                                 format_func=names(KINDS, lambda key: tr(f"kind_{key}")))
            st.text_input(tr("event_name"), value=name, key=f"name_{key}", max_chars=60,
                          placeholder=tr("event_name_example"))
            options = ("", *ROUNDS)
            st.selectbox(tr("round"), options, index=options.index(round_key), key=f"round_{key}",
                         format_func=names(options, lambda item: tr(f"round_{item}") if item else tr("round_free")))
            st.form_submit_button(tr("session_edit_save"), on_click=_rename, args=(ids, key), width="stretch")


def _lost(history: Dict[str, Any]) -> None:
    """Bars for what kept the score from being perfect."""
    lost = history["lost"]
    st.subheader(tr("lost_title", count=lost["lost"]), anchor=False)
    if not lost["lost"]:
        return
    parts = sorted(((name, lost[name]) for name in PARTS if lost[name]), key=lambda item: -item[1])
    most = parts[0][1]
    rows = "".join(
        f'<div style="margin:0 0 12px"><div style="display:flex;justify-content:space-between;gap:12px;font-size:16px">'
        f'<span>{html.escape(label)}</span><b>{value}</b></div>'
        f'<div style="height:10px;margin-top:4px;width:{max(2, 100 * value / most):.0f}%;background:{LINE};border-radius:0 4px 4px 0"></div></div>'
        for label, value in ((tr(f"lost_{name}"), value) for name, value in parts)
    )
    st.html(f'<div style="max-width:640px;{FONT}">{rows}</div>')
    st.markdown(tr(f"lost_hint_{parts[0][0]}"))
    if history["findings"]["bias"].found:
        _sight(history)
    else:
        st.caption(tr("lost_no_centre"))


def _sight(history: Dict[str, Any]) -> None:
    """How far the sight was off in this session; the next one has to confirm it."""
    session, values = history["session"], history["findings"]["bias"].values["found"]
    _, distance, face_key, bow = session.key[:4]
    if bow == "barebow":
        return
    px = get_face(face_key).cm_per_px
    offset = {"offset": {"dx": values.get("x", 0.0) / px, "dy": -values.get("y", 0.0) / px}}
    move = pin_move(sight_correction(offset, face_key, distance, settings()["sight_cm"]))
    if move:
        st.markdown(tr("session_sight", move=move, sight_cm=settings()["sight_cm"]))


def _course(session: Session, place: str) -> None:
    """Average of each end from the first to the last."""
    if len(session.ends) < 3:
        return
    st.markdown(f"**{tr('chart_course')}**")
    data = pd.DataFrame([
        {"end": index, "average": entry["scoring"]["avg"], "total": entry["scoring"]["total"],
         "scores": " ".join(entry["scoring"]["labels"])}
        for index, entry in enumerate(session.ends, 1)
    ])
    base = alt.Chart(data).encode(
        x=alt.X("end:O", title=tr("chart_end_axis"), axis=alt.Axis(labelAngle=0, labelOverlap=True, grid=False)),
        y=alt.Y("average:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4, format=".1f")),
        tooltip=[alt.Tooltip("scores:N", title=tr("col_scores")), alt.Tooltip("total:Q", title=tr("total")),
                 alt.Tooltip("average:Q", title=tr("average"), format=".2f")],
    )
    line = base.mark_line(color=LINE, strokeWidth=2, point=alt.OverlayMarkDef(size=80, color=LINE))
    mean = alt.Chart(pd.DataFrame([{"average": session.average}])).mark_rule(color="#52646F", strokeDash=[4, 4]).encode(y="average:Q")
    st.altair_chart((mean + line).properties(height=200), width="stretch", key=f"course_{session.id}_{place}")
    st.caption(tr("chart_course_note", average=f"{session.average:.2f}"))


def _analysis(session: Session, place: str, about: str) -> None:
    """What the ends of one distance show."""
    lang = settings()["language"]
    history = analyze_session(session, st.session_state["log"], settings()["shaft_mm"])
    compared = [history["usual"], *([history["gap"]] if session.kind == "match" else [])]
    for finding in compared:
        if finding.state != "too_few":
            headline, detail = describe(finding, lang)
            st.markdown(f"**{headline}**  \n{detail}")
    points = [(p["x"], p["y"]) for entry in session.ends for p in entry_points(entry)]
    if points:
        _lost(history)
        st.subheader(tr("session_found_title"), anchor=False)
        found(history)
        if any(finding.found for finding in history["findings"].values()):
            st.caption(tr("session_found_note"))
    else:
        st.info(tr("session_only_scores"))
    for finding in compared:
        if finding.state == "too_few":
            headline, detail = describe(finding, lang)
            st.caption(f"{headline}  \n{detail}")
    _course(session, place)
    if len(points) > 1:
        st.markdown(f"**{tr('all_arrows_session')}**")
        centre = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
        st.image(face_svg(get_face(session.key[2]), [], faint=points, group_centre=centre), width="stretch")
    if in_pain(session.ends):
        st.error(tr("pain_pause"))
    elif points:
        practice(history)
        reviews(history, about, f"session_{place}", session)


def report(card: Card, place: str) -> None:
    """The score card first, then what it shows. ``place`` keeps the widgets of two tabs apart."""
    st.subheader(plain(title(card)), anchor=False)
    if card.round == "match":
        card_page.match(card, place)
    line = card_page.progress(card, card.round) if card.planned else ""
    if line:
        st.markdown(line)
    card_page.show(card, place)
    card_page.standing(card)
    ids = [entry["id"] for entry in card.ends]
    edit(ids, card.kind, card.name, card.round, place)

    if not card.complete:
        _add_end(card, place)
    sessions = split_sessions(card.ends)
    chosen = sessions[0]
    if len(sessions) > 1:
        labels = {item.id: conditions_name(item.key[1:4]) for item in sessions}
        picked = st.segmented_control(tr("analysis_of"), list(labels), default=chosen.id, format_func=labels.__getitem__,
                                      key=f"part_{place}_{card.id}")
        chosen = next((item for item in sessions if item.id == picked), chosen)
    _analysis(chosen, place, f"{plain(title(card))}  \n{conditions_name(chosen.key[1:4])}")
    _delete_button(card, place)
