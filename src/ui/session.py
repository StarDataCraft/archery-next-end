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
from ..sessions import KINDS, Session, analyze_session, counts, score_sheet
from ..state import local_now
from ..storage import rename_session, without_ends
from ..target_face import RING_FILL, face_svg, get_face
from .common import FONT, names, pin_move, plain, settings, tr
from .parts import conditions_name, found, in_pain, practice, reviews

LINE = "#0B6A9E"
PARTS = ("spread", "centre", "fliers", "misses")


def title(session: Session) -> str:
    """Date with the name, or with the kind when there is no name. Plain text."""
    return f"{session.date}  {session.name or tr(f'kind_{session.kind}')}"


def _rename(ids: list[str], key: str) -> None:
    state = st.session_state
    kind = state.get(f"kind_{key}") or "practice"
    state["log"] = rename_session(state["log"], ids, kind, state.get(f"name_{key}") or "", local_now())


def _delete(ids: list[str]) -> None:
    state = st.session_state
    state["log"], state["reviews"] = without_ends(state["log"], state["reviews"], ids, ids)
    state["open_session"] = None


def _delete_button(session: Session, place: str) -> None:
    ids = [entry["id"] for entry in session.ends]
    with st.popover(tr("session_delete"), type="tertiary"):
        st.markdown(tr("session_delete_sure", count=len(ids)))
        st.button(tr("delete_yes"), key=f"delete_{place}", on_click=_delete, args=(ids,))


def edit(ids: list[str], kind: str, name: str, place: str) -> None:
    """Change what these ends were part of."""
    # With the current values in the key, the fields never show what was typed before another change.
    key = f"{place}_{ids[0]}_{kind}_{name}"
    with st.popover(tr("session_edit"), icon=":material/edit:"):
        with st.form(f"rename_{key}", border=False):
            st.segmented_control(tr("kind"), KINDS, default=kind, key=f"kind_{key}", width="stretch",
                                 format_func=names(KINDS, lambda key: tr(f"kind_{key}")))
            st.text_input(tr("event_name"), value=name, key=f"name_{key}", max_chars=60,
                          placeholder=tr("event_name_example"))
            st.form_submit_button(tr("session_edit_save"), on_click=_rename, args=(ids, key), width="stretch")


def _sheet(session: Session) -> None:
    """The score sheet as it is kept on paper."""
    rows = score_sheet(session)
    slots = max(len(row["labels"]) for row in rows)
    small = slots > 6
    cell = f"height:{28 if small else 34}px;padding:0;text-align:center;border:1px solid #16242D;font-size:{12 if small else 16}px;font-weight:700"
    side = "text-align:right;padding:0 2px 0 4px;border:0;border-bottom:1px solid #D5DCE0;font-size:" + ("13px" if small else "15px")
    head = "".join(f'<th scope="col" style="{side};font-weight:400;color:#52646F">{html.escape(text)}</th>'
                   for text in (tr("sheet_sum"), tr("sheet_running")))
    lines = []
    for row in rows:
        cells = []
        for label in row["labels"]:
            score = 10 if label == "X" else 0 if label == "M" else int(label)
            ink = "#16242D" if score in (0, 1, 2, 9, 10) else "#FFFFFF"
            cells.append(f'<td style="{cell};background:{RING_FILL.get(score, "#EEF2F4")};color:{ink}">{label}</td>')
        cells.append('<td style="border:0"></td>' * (slots - len(row["labels"])))
        lines.append(
            f'<tr><th scope="row" style="{side};text-align:left;padding-left:0;font-weight:400;color:#52646F">{row["number"]}</th>'
            f'{"".join(cells)}<td style="{side}">{row["total"]}</td><td style="{side};font-weight:700">{row["running"]}</td></tr>'
        )
    widths = f'<col style="width:26px">{"<col>" * slots}<col style="width:40px"><col style="width:48px">'
    st.html(
        f'<table style="width:100%;max-width:640px;table-layout:fixed;border-collapse:collapse;{FONT}"><colgroup>{widths}</colgroup>'
        f'<tr><th style="border:0"></th><th colspan="{slots}" style="border:0"></th>{head}</tr>{"".join(lines)}</table>'
    )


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


def report(session: Session, place: str) -> None:
    """``place`` keeps the widgets apart when two tabs show the same session."""
    lang = settings()["language"]
    history = analyze_session(session, st.session_state["log"], settings()["shaft_mm"])
    st.subheader(plain(title(session)), anchor=False)
    about = conditions_name(session.key[1:4])
    st.caption(about)
    with st.container(horizontal=True):
        st.metric(tr("total"), f"{session.total} / {10 * session.arrows}")
        st.metric(tr("arrow_average"), f"{session.average:.2f}")
        number = counts(session)
        st.metric(tr("tens_and_x"), f"{number['tens']} / {number['x']}")
    compared = [history["usual"], *([history["gap"]] if session.kind == "match" else [])]
    for finding in compared:
        if finding.state != "too_few":
            headline, detail = describe(finding, lang)
            st.markdown(f"**{headline}**  \n{detail}")
    edit([entry["id"] for entry in session.ends], session.kind, session.name, place)

    st.subheader(tr("sheet_title"), anchor=False)
    _sheet(session)
    _lost(history)

    st.subheader(tr("session_found_title"), anchor=False)
    found(history)
    if any(finding.found for finding in history["findings"].values()):
        st.caption(tr("session_found_note"))
    for finding in compared:
        if finding.state == "too_few":
            headline, detail = describe(finding, lang)
            st.caption(f"{headline}  \n{detail}")
    _course(session, place)
    points = [(p["x"], p["y"]) for entry in session.ends for p in entry_points(entry)]
    if len(points) > 1:
        st.markdown(f"**{tr('all_arrows_session')}**")
        centre = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
        st.image(face_svg(get_face(session.key[2]), [], faint=points, group_centre=centre), width="stretch")

    if in_pain(session.ends):
        st.error(tr("pain_pause"))
    else:
        practice(history)
        reviews(history, f"{plain(title(session))}  \n{about}", f"session_{place}", session)
    _delete_button(session, place)
