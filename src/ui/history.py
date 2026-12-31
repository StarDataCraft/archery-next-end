"""Saved ends: recent tendencies, every end with its photo, and the backup."""
from __future__ import annotations

import base64
import json
import logging
from functools import partial
from typing import Any, Dict, List

import altair as alt
import pandas as pd
import streamlit as st

from .. import periods
from ..advisor import pages
from ..cloud import Cloud, CloudError
from ..coach import BOOK_CARDS
from ..components import backup_buttons, end_photo, ends_list
from ..evidence import entry_points
from ..insights import analyze_history, analyze_period, by_conditions, conditions, describe, group_days, summary
from ..rounds import changed, split_cards
from ..scoring import clean_labels
from ..sessions import match_gap, split_sessions
from ..state import STORE_KEY, clean_settings, local_now, parse_time
from ..storage import call_scores, clean_log, clean_reviews, export_log_csv, merge_logs, without_ends
from ..target_face import face_svg, get_face, rings_svg
from . import common, session
from .common import backup_reminder, names, score_pad, scorecard, settings, tr
from .parts import conditions_name, found, in_pain, practice, reviews, time_of

logger = logging.getLogger(__name__)
VIEWS = ("trends", "ends", "backup")
ENDS_SHOWN = 30
MAX_PERIODS = 12
LINE = "#0B6A9E"


def _cue_title(card: str) -> str:
    title = BOOK_CARDS[card]["title"]
    return title.get(settings()["language"]) or title["en"]


# ---- tendencies


def _chart(entries: List[Dict[str, Any]]) -> None:
    """Average per arrow over time: each end, and the mean of each day."""
    days = group_days(entries)
    by_day = len(days) > 1
    rows = [
        {
            "x": day.date[5:] if by_day else str(index + 1),
            "average": entry["scoring"]["avg"],
            "time": time_of(entry),
            "scores": " ".join(entry["scoring"]["labels"]),
        }
        for day in days for index, entry in enumerate(day.ends)
    ]
    if len(rows) < 2:
        return
    st.markdown(f"**{tr('chart_average')}**")
    order = list(dict.fromkeys(row["x"] for row in rows))
    x = alt.X("x:O", sort=order, title=None if by_day else tr("chart_end_axis"),
              axis=alt.Axis(labelAngle=0, labelOverlap=True, grid=False))
    y = alt.Y("average:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4, format=".2f"))
    ends = alt.Chart(pd.DataFrame(rows)).mark_circle(color=LINE, size=70, opacity=0.35 if by_day else 1).encode(
        x=x, y=y,
        tooltip=[alt.Tooltip("time:N", title=tr("col_time")), alt.Tooltip("scores:N", title=tr("col_scores")),
                 alt.Tooltip("average:Q", title=tr("average"), format=".2f")],
    )
    line = alt.Chart(pd.DataFrame(rows)).mark_line(
        color=LINE, strokeWidth=2, point=alt.OverlayMarkDef(size=80, color=LINE) if by_day else False
    ).encode(x=x, y=alt.Y("mean(average):Q", title=None, scale=alt.Scale(zero=False)))
    st.altair_chart((ends + line).properties(height=200), width="stretch")
    if by_day:
        st.caption(tr("chart_note"))


def _trends(log: List[Dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(conditions(entry) for entry in reversed(log)))
    chosen = keys[0]
    if len(keys) > 1:
        chosen = st.selectbox(tr("history_filter"), options=keys, format_func=names(keys, conditions_name))
    else:
        st.caption(conditions_name(chosen))
    entries = [entry for entry in log if conditions(entry) == chosen]
    units = ("recent", *periods.UNITS)
    unit = st.segmented_control(
        tr("period"), units, default="recent", format_func=names(units, lambda key: tr(f"unit_{key}")), key="history_unit",
        label_visibility="collapsed", width="stretch",
    ) or "recent"
    if unit == "recent":
        history, before, latest = analyze_history(entries), [], True
        label = history["from"] if history["from"] == history["to"] else f"{history['from']} – {history['to']}"
        before_label = ""
    else:
        lang = settings()["language"]
        parts = periods.split(entries, unit)
        starts = [start for start, _ in reversed(parts)]
        labels = {start: periods.name(start, unit, lang) for start in starts}
        start = st.selectbox(tr("period"), starts, format_func=labels.__getitem__, key=f"period_{unit}",
                             label_visibility="collapsed")
        index = len(parts) - 1 - starts.index(start)
        before = parts[index - 1][1] if index else []
        history, latest = analyze_period(parts[index][1], before), index == len(parts) - 1
        label, before_label = labels[start], labels[parts[index - 1][0]] if index else ""
    used = history["entries"]
    _numbers(used, before, label, before_label)

    st.subheader(tr("trends_title" if unit == "recent" else "trends_title_period"), anchor=False)
    found(history)
    if latest and in_pain(used):
        st.error(tr("pain_pause"))
    else:
        if latest:
            practice(history)
        reviews(history, f"{conditions_name(chosen)}  \n{label}")

    st.subheader(tr("charts_title"), anchor=False)
    if unit in {"week", "month", "year"}:
        _by_period(parts, unit, start)
    _chart(entries if unit == "recent" else used)
    points = [(p["x"], p["y"]) for entry in used for p in entry_points(entry)]
    if len(points) > 1:
        st.markdown(f"**{tr('all_arrows', count=len(used))}**")
        centre = (sum(p[0] for p in points) / len(points), sum(p[1] for p in points) / len(points))
        st.image(face_svg(get_face(chosen[1]), [], faint=points, group_centre=centre), width="stretch")
        st.caption(tr("all_arrows_note"))
    _gap(entries)
    _cues(history)
    if len(keys) > 1:
        _compare(log)


def _numbers(used: List[Dict[str, Any]], before: List[Dict[str, Any]], label: str, before_label: str) -> None:
    """Results of the period, next to those of the one before."""
    now, then = summary(used), summary(before) if before else None
    with st.container(horizontal=True):
        st.metric(
            tr("arrow_average"), f"{now['average']:.2f}", delta_color="off",
            delta=f"{now['average'] - then['average']:+.2f}" if then else None,
        )
        st.metric(tr("ends"), now["ends"], delta=now["ends"] - then["ends"] if then else None, delta_color="off")
        st.metric(tr("arrows_shot"), now["arrows"], delta=now["arrows"] - then["arrows"] if then else None, delta_color="off")
    lines = [label, tr("period_line", days=now["days"], best=now["best"], best_of=now["best_of"],
                       gold=f"{now['gold'] * 100:.0f}")]
    if now["radius_cm"] is not None:
        lines.append(tr("period_radius", size=f"{now['radius_cm']:.1f}"))
    if then:
        text = tr("period_before", name=before_label)
        if then["radius_cm"] is not None:
            text += tr("period_before_radius", size=f"{then['radius_cm']:.1f}")
        lines.append(text)
    st.caption("  \n".join(lines))


def _by_period(parts: List[Any], unit: str, chosen: Any) -> None:
    """Score and amount of practice of the latest periods; the chosen one stands out."""
    shown = parts[-MAX_PERIODS:]
    if len(shown) < 2:
        return
    rows = []
    for start, entries in shown:
        numbers = summary(entries)
        rows.append({"x": periods.short(start, unit), "average": numbers["average"], "arrows": numbers["arrows"],
                     "ends": numbers["ends"], "chosen": start == chosen})
    data = pd.DataFrame(rows)
    x = alt.X("x:O", sort=[row["x"] for row in rows], title=None, axis=alt.Axis(labelAngle=0, labelOverlap=True, grid=False))
    tooltip = [alt.Tooltip("x:O", title=tr("period")), alt.Tooltip("average:Q", title=tr("average"), format=".2f"),
               alt.Tooltip("ends:Q", title=tr("ends")), alt.Tooltip("arrows:Q", title=tr("arrows_shot"))]
    base = alt.Chart(data).encode(x=x, tooltip=tooltip)
    y = alt.Y("average:Q", title=None, scale=alt.Scale(zero=False), axis=alt.Axis(tickCount=4, format=".2f"))
    line = base.mark_line(color=LINE, strokeWidth=2).encode(y=y)
    dots = base.mark_circle(color=LINE, opacity=1, stroke="#FFFFFF", strokeWidth=2).encode(
        y=y, size=alt.condition("datum.chosen", alt.value(220), alt.value(80))
    )
    st.markdown(f"**{tr('chart_periods_' + unit)}**")
    st.altair_chart((line + dots).properties(height=190), width="stretch")
    st.markdown(f"**{tr('chart_amount')}**")
    bars = base.mark_bar(color=LINE, cornerRadiusTopLeft=4, cornerRadiusTopRight=4, size=min(36, 220 // len(rows))).encode(
        y=alt.Y("arrows:Q", title=None, axis=alt.Axis(tickCount=3, format="d")),
        opacity=alt.condition("datum.chosen", alt.value(1), alt.value(0.45)),
    )
    st.altair_chart(bars.properties(height=140), width="stretch")


def _gap(entries: List[Dict[str, Any]]) -> None:
    """Matches next to practices, once there is at least one match."""
    gap = match_gap(split_sessions(entries))
    if not gap.values["matches"]:
        return
    title, detail = describe(gap, settings()["language"])
    st.markdown(f"**{title}**  \n{detail}")


def _cues(history: Dict[str, Any]) -> None:
    if not history["cues"]:
        return
    st.markdown(f"**{tr('cues_title')}**\n\n" + "\n".join(
        "- " + tr("cue_line", cue=_cue_title(row["cue"]), ends=row["ends"], change=f"{row['change'] * 100:+.0f}%",
                  verdict=tr(f"cue_{row['verdict']}"))
        for row in history["cues"]
    ))
    st.caption(tr("cues_note"))


def _compare(log: List[Dict[str, Any]]) -> None:
    rows = [row for row in by_conditions(log) if row["radius_cm"] is not None]
    if len(rows) < 2:
        return
    st.markdown(f"**{tr('compare_title')}**\n\n" + "\n".join(
        "- " + tr("compare_line", conditions=conditions_name(row["conditions"]), ends=row["ends"],
                  average=f"{row['average']:.2f}", spread=f"{row['radius_cm']:.1f}", per_10m=f"{row['radius_per_10m']:.1f}")
        for row in rows
    ))
    st.caption(tr("compare_note"))


# ---- single ends


def _delete(entry_id: str) -> None:
    state = st.session_state
    ids = next(([e["id"] for e in item.ends] for item in split_sessions(state["log"])
                if any(e["id"] == entry_id for e in item.ends)), [entry_id])
    state["log"], state["reviews"] = without_ends(state["log"], state["reviews"], [entry_id], ids)
    state["open_end"] = None


def _close() -> None:
    st.session_state["open_end"] = None


def _call(entry_id: str) -> None:
    state = st.session_state
    labels = clean_labels(((state.get("saved_pad") or {}).get("value") or {}).get("labels"))
    if labels:
        state["log"] = call_scores(state["log"], entry_id, labels, local_now())
    state[f"w_fix_{entry_id}"] = False


def _correct(entry: Dict[str, Any]) -> None:
    """Change the scores of a saved end to what was written on the official card."""
    if st.toggle(tr("correct"), key=f"w_fix_{entry['id']}", help=tr("correct_help")):
        labels = entry["scoring"]["labels"]
        typed = score_pad(key="saved_pad", rev=f"{entry['id']}_{entry['updated']}", labels=labels, slots=len(labels),
                          face_key=entry["target_face"], fixed=True)
        st.button(tr("correct_save"), on_click=_call, args=(entry["id"],), disabled=typed is None or typed == labels)


def _detail(entry: Dict[str, Any]) -> None:
    st.button(tr("back_to_list"), icon=":material/arrow_back:", on_click=_close)
    st.subheader(time_of(entry), anchor=False)
    st.caption(conditions_name(conditions(entry)))
    scoring, advice = entry["scoring"], entry["advice"]
    scorecard(scoring["labels"], len(scoring["labels"]), scoring["total"], scoring["avg"])
    if changed(entry):
        st.caption(tr("end_called"))
    _correct(entry)
    points = entry_points(entry)
    if points:
        end_photo(
            end_id=entry["id"], points=points, view=entry.get("view") or [0.0, 0.0, 1.0],
            rings=rings_svg(get_face(entry["target_face"])),
            labels={"photo": tr("ed_photo"), "face": tr("ed_face"), "aria": tr("photo_aria")},
            photo=_account_photo(entry["id"]),
        )
    if entry["metrics"].get("spread_cm"):
        st.caption(f"{tr('group_size')} {entry['metrics']['spread_cm']:.1f} cm")
    if entry["self_report"] != "none" or entry.get("note"):
        st.markdown(f"**{tr('felt_title')}**")
        if entry["self_report"] != "none":
            st.markdown(tr(f"self_{entry['self_report']}"))
        if entry.get("note"):
            st.text(entry["note"])
    if advice["single_cue"]:
        st.markdown(f"**{tr('advice_title')}**")
        with st.container(border=True):
            st.markdown(f"**{advice['title']}**  \n{advice['single_cue']}")
            for name in ("pass_fail", "why"):
                if advice.get(name):
                    st.markdown(advice[name])
            drill = advice.get("drill") or {}
            if drill.get("how"):
                st.markdown(f"{drill['name']}  \n{drill['how']}")
            if advice.get("pages"):
                st.caption(f"{tr('coach_pdf_pages')}: {advice['pages']}")
    if entry.get("questions"):
        st.markdown(f"**{tr('ask_title')}**")
        for item in entry["questions"]:
            st.text(item["question"])
            st.markdown(item["answer"])
            if item["note_ids"]:
                st.caption(f"{tr('coach_pdf_pages')}: {pages(item['note_ids'])}")
    session.edit([entry["id"]], entry.get("kind", "practice"), entry.get("event", ""), entry.get("round", ""), "end")
    st.caption(tr("end_edit_help"))
    with st.popover(tr("delete_button"), type="tertiary"):
        st.markdown(tr("delete_sure"))
        st.button(tr("delete_yes"), on_click=_delete, args=(entry["id"],))


def _jpeg(data: bytes) -> str:
    return "data:image/jpeg;base64," + base64.b64encode(data).decode("ascii")


def _account_photo(entry_id: str) -> str | None:
    """The photo from the account, for a device that has never seen it."""
    state, cloud = st.session_state, common.cloud()
    if not cloud or not state["account"] or entry_id not in state["cloud_photos"]:
        return None
    kept = state.get("opened_photo")
    if not kept or kept[0] != entry_id:
        try:
            data = cloud.photo(state["account"]["id"], entry_id)
        except CloudError:
            return None
        kept = state["opened_photo"] = (entry_id, _jpeg(data) if data else None)
    return kept[1]


def _load_thumbs(entries: List[Dict[str, Any]]) -> None:
    state, cloud = st.session_state, common.cloud()
    if not cloud or not state["account"]:
        return
    missing = [e["id"] for e in entries if e["id"] in state["cloud_photos"] and e["id"] not in state["thumbs"]]
    try:
        for entry_id, data in cloud.thumbs(state["account"]["id"], missing).items():
            state["thumbs"][entry_id] = _jpeg(data)
    except CloudError:
        logger.warning("Thumbnails not loaded")


def _thumbnail(entry: Dict[str, Any]) -> str:
    """The photo from the account, or the printed face until the browser finds its own copy."""
    if entry["id"] in st.session_state["thumbs"]:
        return st.session_state["thumbs"][entry["id"]]
    dots = [(p["x"], p["y"]) for p in entry_points(entry)]
    svg = face_svg(get_face(entry["target_face"]), dots, numbered=False)
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode("utf-8")).decode("ascii")


def _sessions(log: List[Dict[str, Any]]) -> None:
    """Every session with its ends. The heading opens the session, a row opens one end."""
    state = st.session_state
    opened = next((entry for entry in log if entry["id"] == state.get("open_end")), None)
    if opened:
        _detail(opened)
        return
    everything = split_cards(log)
    # Any end of the session finds it again, also after it got a new name or lost its first end.
    chosen = next((item for item in everything if set(state.get("open_session") or ()) & {e["id"] for e in item.ends}), None)
    if chosen:
        st.button(tr("back_to_list"), icon=":material/arrow_back:", on_click=_close_session)
        session.report(chosen, "history")
        return
    limit = state.setdefault("ends_shown", ENDS_SHOWN)
    shown, count = [], 0
    for item in reversed(everything):
        if count >= limit:
            break
        shown.append(item)
        count += len(item.ends)
    several = len({conditions(entry) for entry in log}) > 1
    _load_thumbs([entry for item in shown for entry in item.ends])
    joiner = "; " if settings()["language"] == "en" else "；"
    groups = []
    for item in shown:
        rows = []
        for entry in reversed(item.ends):
            more = [time_of(entry)[11:], entry.get("note") or entry["advice"]["title"]]
            rows.append({
                "id": entry["id"], "scores": " ".join(entry["scoring"]["labels"]), "total": str(entry["scoring"]["total"]),
                "more": "  ".join(filter(None, more)), "face": _thumbnail(entry),
            })
        groups.append({
            "id": item.id, "title": session.title(item), "ends": rows, "open": tr("open_session"),
            "about": joiner.join(conditions_name(key) for key in dict.fromkeys(map(conditions, item.ends))) if several else "",
            "summary": tr("session_line", total=item.total, best=10 * item.arrows, ends=len(item.ends), average=f"{item.average:.2f}"),
        })
    picked = ends_list(days=groups, picked=None)
    if picked and picked.get("at") != state.get("picked_at"):  # each tap opens something once
        state["picked_at"] = picked.get("at")
        if picked.get("session"):
            state["open_session"] = [e["id"] for item in shown if item.id == picked["session"] for e in item.ends]
        else:
            state["open_end"] = picked.get("id")
        st.rerun()
    if len(log) > count and st.button(tr("show_more"), width="stretch"):
        state["ends_shown"] = limit + ENDS_SHOWN
        st.rerun()


def _close_session() -> None:
    st.session_state["open_session"] = None


# ---- backup


def _restore(found: Dict[str, Any]) -> None:
    state = st.session_state
    added = clean_log(found.get("log"))
    if not added:
        state["import_message"] = ("error", tr("import_failed"))
        return
    if not state["log"] and isinstance(found.get("settings"), dict):
        state["settings"] = clean_settings(found["settings"])
    if not state["log"]:
        state["last_backup"] = {"count": len(added)}  # what was just restored is in that file
    # Restoring is a new decision, also for ends that were deleted on another device.
    now = local_now().isoformat(timespec="seconds")
    state["log"], count = merge_logs(state["log"], [{**entry, "updated": now} for entry in added])
    state["photos_missing"] = set()
    known = {review["id"] for review in state["reviews"]}
    news = [review for review in clean_reviews(found.get("reviews")) if review["id"] not in known]
    state["reviews"] = clean_reviews([*state["reviews"], *news])
    state["import_message"] = ("success", tr("import_done", count=count)) if count else ("info", tr("import_same"))


def _full_backup(cloud: Cloud, account: str, content: Dict[str, Any]) -> bytes:
    """Everything in the account in one file, photos included. Runs when it is asked for."""
    photos = {item_id: _jpeg(image) for item_id, image in cloud.all_photos(account)}
    return json.dumps({"app": "next-end", "v": 3, **content, "photos": photos}, ensure_ascii=False).encode("utf-8")


def _backup(log: List[Dict[str, Any]]) -> None:
    signed_in = bool(st.session_state["account"])
    if signed_in:
        st.markdown(f"**{tr('where_title')}**  \n{tr('where_account', name=st.session_state['account']['name'])}")
        content = {name: st.session_state[name] for name in ("settings", "log", "reviews")}
        st.download_button(
            tr("download_all"), partial(_full_backup, common.cloud(), st.session_state["account"]["id"], content), f"archery-backup-{local_now():%Y-%m-%d}.json", "application/json",
            width="stretch", on_click="ignore", icon=":material/download:",
        )
    last = parse_time((st.session_state["last_backup"] or {}).get("at"))
    if last and not signed_in:
        st.caption(tr("last_backup", time=last.astimezone(local_now().tzinfo).strftime("%Y-%m-%d %H:%M")))
    label_names = ("backup", "restore", "working", "done", "failed", "unreadable")
    result = backup_buttons(
        key=STORE_KEY, count=len(log), only_restore=signed_in, labels={name: tr(f"bk_{name}") for name in label_names}
    )
    if result.saved:
        st.session_state["last_backup"] = result.saved
        st.rerun()
    if result.restored:
        _restore(result.restored)
        st.rerun()
    if log:
        st.download_button(
            # The BOM lets Excel recognise UTF-8.
            tr("download_csv"), ("\ufeff" + export_log_csv(log)).encode("utf-8"), "archery-ends.csv", "text/csv",
            width="stretch", on_click="ignore",
        )
    if signed_in:
        return
    st.markdown(f"**{tr('where_title')}**  \n{tr('privacy')}")
    if common.cloud():
        st.markdown(tr("where_no_account"))
    st.markdown(tr("where_iphone"))
    st.markdown(tr("where_move"))


def render() -> None:
    log = st.session_state["log"]
    message = st.session_state.pop("import_message", None)
    if message:
        getattr(st, message[0])(message[1])
    if not log:
        st.info(tr("history_empty"))
        _backup(log)
        return
    backup_reminder()
    view = st.segmented_control(
        tr("tab_history"), VIEWS, default=VIEWS[0], format_func=names(VIEWS, lambda key: tr(f"view_{key}")),
        key="history_view", label_visibility="collapsed", width="stretch",
    ) or VIEWS[0]
    {"trends": _trends, "ends": _sessions, "backup": _backup}[view](log)
