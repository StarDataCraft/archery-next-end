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
from ..advisor import pages, summarize_history
from ..analysis import sight_correction
from ..cloud import Cloud, CloudError
from ..coach import BOOK_CARDS
from ..components import backup_buttons, end_photo, ends_list
from ..evidence import entry_points
from ..insights import analyze_history, analyze_period, by_conditions, conditions, describe, group_days, summary
from ..llm import LLMError
from ..state import STORE_KEY, clean_settings, local_now, parse_time
from ..storage import clean_log, clean_reviews, export_log_csv, merge_logs, new_id
from ..target_face import face_svg, get_face, rings_svg
from . import common
from .common import backup_reminder, face_name, may_call_model, model_coach, names, pin_move, scorecard, settings, tr

logger = logging.getLogger(__name__)
VIEWS = ("trends", "ends", "backup")
ENDS_SHOWN = 30
MAX_PERIODS = 12
LINE = "#0B6A9E"


def _conditions_name(key: tuple[int, str, str]) -> str:
    text = tr("history_face", distance=key[0], face=face_name(key[1]))
    bows = {conditions(entry)[2] for entry in st.session_state["log"]}
    if len(bows) > 1:
        text += (", " if settings()["language"] == "en" else "、") + tr(f"bow_{key[2]}")
    return text


def _time(entry: Dict[str, Any]) -> str:
    return parse_time(entry["ts"]).strftime("%Y-%m-%d %H:%M")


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
            "time": _time(entry),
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


def _found(history: Dict[str, Any]) -> None:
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
    if history["findings"]["progress"].state == "too_few":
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


def _practice(history: Dict[str, Any]) -> None:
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


def _in_pain(entries: List[Dict[str, Any]]) -> bool:
    """Pain on the latest day: no drills until that is sorted out."""
    return any(entry.get("self_report") == "fatigue_or_pain" for entry in group_days(entries)[-1].ends)


def _write_review(history: Dict[str, Any], about: str) -> None:
    model = model_coach()
    with st.spinner(tr("ai_thinking")):
        try:
            if not may_call_model():
                raise LLMError("visit limit reached")
            answer = summarize_history(*model, history, settings())
            review = {"id": new_id(), "ts": local_now().isoformat(timespec="seconds"), "about": about, **answer}
            st.session_state["reviews"] = clean_reviews([*st.session_state["reviews"], review])
        except LLMError as exc:
            logger.warning("Summary not written: %s", exc)
            st.error(tr("review_failed"))
            return
    st.rerun()


def _delete_review(review_id: str) -> None:
    st.session_state["reviews"] = [item for item in st.session_state["reviews"] if item["id"] != review_id]


def _review(review: Dict[str, Any]) -> None:
    st.caption(f"{_time(review)}  \n{review['about']}")
    st.markdown(f"#### {review['title']}")
    st.markdown(review["summary"])
    st.markdown(f"**{tr('review_cue')}**  \n{review['cue']}")
    st.markdown(f"**{tr('review_plan')}**\n\n" + "\n".join(f"{i}. {step}" for i, step in enumerate(review["plan"], 1)))
    st.markdown(f"**{tr('review_check')}**  \n{review['check']}")
    if review["pages"]:
        st.caption(f"{tr('coach_pdf_pages')}: {review['pages']}")
    st.button(tr("review_delete"), key=f"del_{review['id']}", type="tertiary", on_click=_delete_review,
              args=(review["id"],))


def _reviews(history: Dict[str, Any], about: str) -> None:
    reviews, model = st.session_state["reviews"], model_coach()
    if not model and not reviews:
        return
    st.subheader(tr("review_title"), anchor=False)
    if model and st.button(tr("review_write"), icon=":material/edit_note:", width="stretch"):
        _write_review(history, about)
    if model:
        st.caption(tr("review_note", provider=model[0].provider))
    if reviews:
        with st.container(border=True):
            _review(reviews[-1])
    if len(reviews) > 1:
        with st.expander(tr("review_older", count=len(reviews) - 1)):
            for item in reversed(reviews[:-1]):
                _review(item)
                st.divider()


def _trends(log: List[Dict[str, Any]]) -> None:
    keys = list(dict.fromkeys(conditions(entry) for entry in reversed(log)))
    chosen = keys[0]
    if len(keys) > 1:
        chosen = st.selectbox(tr("history_filter"), options=keys, format_func=names(keys, _conditions_name))
    else:
        st.caption(_conditions_name(chosen))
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
    _found(history)
    if latest and _in_pain(used):
        st.error(tr("pain_pause"))
    else:
        if latest:
            _practice(history)
        _reviews(history, f"{_conditions_name(chosen)}  \n{label}")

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
        "- " + tr("compare_line", conditions=_conditions_name(row["conditions"]), ends=row["ends"],
                  average=f"{row['average']:.2f}", spread=f"{row['radius_cm']:.1f}", per_10m=f"{row['radius_per_10m']:.1f}")
        for row in rows
    ))
    st.caption(tr("compare_note"))


# ---- single ends


def _delete(entry_id: str) -> None:
    st.session_state["log"] = [entry for entry in st.session_state["log"] if entry["id"] != entry_id]
    st.session_state["open_end"] = None


def _close() -> None:
    st.session_state["open_end"] = None


def _detail(entry: Dict[str, Any]) -> None:
    st.button(tr("back_to_list"), icon=":material/arrow_back:", on_click=_close)
    st.subheader(_time(entry), anchor=False)
    st.caption(_conditions_name(conditions(entry)))
    scoring, advice = entry["scoring"], entry["advice"]
    scorecard(scoring["labels"], len(scoring["labels"]), scoring["total"], scoring["avg"])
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


def _ends(log: List[Dict[str, Any]]) -> None:
    opened = next((entry for entry in log if entry["id"] == st.session_state.get("open_end")), None)
    if opened:
        _detail(opened)
        return
    shown = st.session_state.setdefault("ends_shown", ENDS_SHOWN)
    several = len({conditions(entry) for entry in log}) > 1
    days = []
    _load_thumbs(log[-shown:])
    for day in reversed(group_days(log[-shown:])):
        arrows = sum(entry["arrows_per_end"] for entry in day.ends)
        average = sum(entry["scoring"]["total"] for entry in day.ends) / max(1, arrows)
        rows = []
        for entry in reversed(day.ends):
            more = [_time(entry)[11:]]
            if several:
                more.append(_conditions_name(conditions(entry)))
            more.append(entry.get("note") or entry["advice"]["title"])
            rows.append({
                "id": entry["id"], "scores": " ".join(entry["scoring"]["labels"]), "total": str(entry["scoring"]["total"]),
                "more": "  ".join(filter(None, more)), "face": _thumbnail(entry),
            })
        days.append({
            "title": day.date, "ends": rows, "summary": tr("day_summary", ends=len(day.ends), average=f"{average:.2f}")
        })
    picked = ends_list(days=days, picked=None)
    if picked and picked.get("at") != st.session_state.get("picked_at"):  # each tap opens an end once
        st.session_state.update(picked_at=picked.get("at"), open_end=picked.get("id"))
        st.rerun()
    if len(log) > shown and st.button(tr("show_more"), width="stretch"):
        st.session_state["ends_shown"] = shown + ENDS_SHOWN
        st.rerun()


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
    {"trends": _trends, "ends": _ends, "backup": _backup}[view](log)
