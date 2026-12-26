"""Saved ends: progress, arrow map, backup and import."""
from __future__ import annotations

from datetime import datetime
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from ..evidence import entry_points
from ..storage import MAX_IMPORT_BYTES, export_log_csv, export_log_json, merge_logs, parse_log
from ..target_face import face_svg, get_face
from .common import face_name, names, tr

MAP_ENDS = 12
LINE = "#0B6A9E"


def _conditions(entry: Dict[str, Any]) -> tuple[int, str]:
    return entry["distance_m"], entry["target_face"]


def _conditions_name(key: tuple[int, str] | None) -> str:
    if key is None:
        return tr("history_all")
    return tr("history_face", distance=key[0], face=face_name(key[1]))


def _time(entry: Dict[str, Any]) -> str:
    return datetime.fromisoformat(entry["ts"]).strftime("%Y-%m-%d %H:%M")


def _trend(frame: pd.DataFrame, field: str, title: str, *, zero: bool, fmt: str) -> None:
    data = frame.dropna(subset=[field])
    if len(data) < 2:
        return
    st.markdown(f"**{title}**")
    x = alt.X("end:Q", title=tr("chart_end_axis"), axis=alt.Axis(tickMinStep=1, format="d", grid=False),
              scale=alt.Scale(nice=False, padding=12))
    y = alt.Y(f"{field}:Q", title=None, scale=alt.Scale(zero=zero), axis=alt.Axis(tickCount=4, format=fmt))
    hover = alt.selection_point(on="pointerover", nearest=True, fields=["end"], empty=False)
    base = alt.Chart(data).encode(x=x, y=y)
    points = base.mark_circle(color=LINE, opacity=1, stroke="#FFFFFF", strokeWidth=2).encode(
        size=alt.condition(hover, alt.value(170), alt.value(80)),
        tooltip=[
            alt.Tooltip("time:N", title=tr("col_time")),
            alt.Tooltip(f"{field}:Q", title=title, format=".2f"),
            alt.Tooltip("scores:N", title=tr("col_scores")),
        ],
    ).add_params(hover)
    st.altair_chart((base.mark_line(color=LINE, strokeWidth=2) + points).properties(height=190), width="stretch")


def _delete() -> None:
    target = st.session_state.get("w_delete")
    st.session_state["log"] = [entry for entry in st.session_state["log"] if entry["id"] != target]


def _import() -> None:
    file = st.session_state.get("w_import")
    if file is None:
        return
    try:
        if file.size > MAX_IMPORT_BYTES:
            raise ValueError("file too large")
        added = parse_log(file.getvalue())
    except ValueError:
        st.session_state["import_message"] = ("error", tr("import_failed"))
        return
    st.session_state["log"], count = merge_logs(st.session_state["log"], added)
    st.session_state["import_message"] = (
        ("success", tr("import_done", count=count)) if count else ("info", tr("import_same"))
    )


def _progress(log: List[Dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(_conditions(entry) for entry in reversed(log)))
    chosen = None
    if len(keys) > 1:
        chosen = st.selectbox(
            tr("history_filter"), options=[*keys, None], format_func=names([*keys, None], _conditions_name)
        )
    else:
        chosen = keys[0]
    entries = [entry for entry in log if chosen is None or _conditions(entry) == chosen]
    arrows = sum(entry["arrows_per_end"] for entry in entries)
    total = sum(entry["scoring"]["total"] for entry in entries)
    with st.container(horizontal=True):
        st.metric(tr("ends"), len(entries))
        st.metric(tr("arrows_shot"), arrows)
        st.metric(tr("arrow_average"), f"{total / max(1, arrows):.2f}")

    frame = pd.DataFrame(
        {
            "end": index + 1,
            "time": _time(entry),
            "conditions": _conditions_name(_conditions(entry)),
            "scores": " ".join(entry["scoring"]["labels"]),
            "total": entry["scoring"]["total"],
            "average": entry["scoring"]["avg"],
            "spread": entry["metrics"].get("spread_cm"),
            "cue": entry["advice"]["title"],
        }
        for index, entry in enumerate(entries)
    )
    frame["spread"] = pd.to_numeric(frame["spread"])
    _trend(frame, "average", tr("chart_average"), zero=False, fmt=".1f")
    _trend(frame, "spread", tr("chart_spread"), zero=True, fmt="~g")

    if chosen is not None:
        recent = [entry for entry in entries if entry_points(entry)][-MAP_ENDS:]
        points = [(p["x"], p["y"]) for entry in recent for p in entry_points(entry)]
        if len(points) > 1:
            st.markdown(f"**{tr('all_arrows', count=len(recent))}**")
            centre = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
            st.image(face_svg(get_face(chosen[1]), [], faint=points, group_centre=centre), width="stretch")
            st.caption(tr("all_arrows_note"))

    columns = ["time", "scores", "total", "average", "spread", "cue"]
    if chosen is None:
        columns.insert(1, "conditions")
    st.dataframe(
        frame.iloc[::-1][columns],
        hide_index=True,
        width="stretch",
        column_config={
            "time": tr("col_time"),
            "conditions": tr("col_conditions"),
            "scores": tr("col_scores"),
            "total": tr("total"),
            "average": st.column_config.NumberColumn(tr("average"), format="%.2f"),
            "spread": st.column_config.NumberColumn(tr("col_spread"), format="%.1f"),
            "cue": tr("col_cue"),
        },
    )
    with st.expander(tr("delete_end")):
        by_id = {entry["id"]: entry for entry in reversed(entries)}
        st.selectbox(
            tr("delete_end"),
            options=list(by_id),
            format_func=names(
                by_id, lambda key: f"{_time(by_id[key])}  {' '.join(by_id[key]['scoring']['labels'])}"
            ),
            key="w_delete",
            label_visibility="collapsed",
        )
        st.button(tr("delete_button"), on_click=_delete)


def render() -> None:
    log = st.session_state["log"]
    if log:
        _progress(log)
        st.download_button(
            tr("download_json"), export_log_json(log), "log.json", "application/json",
            width="stretch", on_click="ignore",
        )
        st.download_button(
            # The BOM lets Excel recognise UTF-8.
            tr("download_csv"), ("\ufeff" + export_log_csv(log)).encode("utf-8"), "log.csv", "text/csv",
            width="stretch", on_click="ignore",
        )
    else:
        st.info(tr("history_empty"))
    st.file_uploader(tr("import_log"), type=["json"], key="w_import", on_change=_import)
    message = st.session_state.pop("import_message", None)
    if message:
        getattr(st, message[0])(message[1])
    st.caption(tr("privacy"))
