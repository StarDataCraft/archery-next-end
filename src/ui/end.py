"""Record one end: photo or manual, confirm the points, read the advice."""
from __future__ import annotations

import base64
import binascii
import io
import logging
import re
from typing import Any, Dict

import streamlit as st

from ..advisor import ask_coach, pages, tailored_advice, with_model
from ..analysis import analyze_end
from ..components import photo_picker, target_editor
from ..insights import MIN_ENDS, analyze_history, conditions
from ..llm import MAX_QUESTION, LLMError
from ..photo import MAX_ARROWS, PhotoError, analyze_photo, clean_points, decode_photo
from ..scoring import score_end
from ..state import NUMBER_LIMITS, SELF_REPORTS, local_now, parse_time, resume, start_new_end
from ..storage import make_log_entry, new_id, seen_cues, upsert
from ..sync import keep_photo
from ..target_face import TARGET_FACES, face_svg, get_face
from .common import (
    backup_reminder,
    bound,
    face_name,
    may_call_model,
    model_coach,
    names,
    offset_text,
    pin_move,
    scorecard,
    settings,
    tr,
)

logger = logging.getLogger(__name__)
SOURCES = ("photo", "manual")
PAIN_WORDS = ("疼", "痛", "pain", "hurt", "ache")


def _end() -> Dict[str, Any]:
    return st.session_state["end"]


def _slots(end: Dict[str, Any]) -> int:
    return max(int(settings()["arrows"]), len(end["points"]))


def _misses(end: Dict[str, Any]) -> int:
    return _slots(end) - len(end["points"]) if end["rest_missed"] else 0


def _time(end: Dict[str, Any]) -> Any:
    return parse_time(end["ts"]) or local_now()


def _before(end: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Ends shot before this one; an edited end is not compared with itself."""
    now = _time(end)
    log = [entry for entry in st.session_state["log"] if entry["id"] != end["id"] and parse_time(entry["ts"]) <= now]
    return seen_cues(log, now.isoformat())


def _calculated(end: Dict[str, Any]) -> Dict[str, Any]:
    chosen = settings()
    log = _before(end)
    result = analyze_end(
        end["points"],
        face_key=chosen["target_face"],
        distance_m=chosen["distance_m"],
        lang=chosen["language"],
        misses=_misses(end),
        shaft_mm=chosen["shaft_mm"],
        sight_cm=chosen["sight_cm"],
        handedness=chosen["handedness"],
        profile={"bow": chosen["bow"], "focus": chosen["focus"]},
        coach_mode=chosen["coach_mode"],
        self_report=_report(end),
        quality=end["quality"],
        log=log,
    )
    same = [e for e in log if conditions(e) == (chosen["distance_m"], chosen["target_face"], chosen["bow"])]
    result["history"] = analyze_history(same) if len(same) >= MIN_ENDS else None
    return result


def _report(end: Dict[str, Any]) -> str:
    """Pain written in the note counts like pain chosen from the list."""
    if any(word in end["archer_note"].lower() for word in PAIN_WORDS):
        return "fatigue_or_pain"
    return end["self_report"]


def _answer_key(end: Dict[str, Any]) -> list[Any]:
    chosen = settings()
    return [end["rev"], end["ts"], end["self_report"], end["archer_note"], end["rest_missed"], list(chosen["focus"]),
            *(chosen[key] for key in ("language", "bow", "handedness", "target_face", "distance_m", "coach_mode",
                                      "shaft_mm", "sight_cm"))]


def _result(end: Dict[str, Any]) -> Dict[str, Any]:
    result = _calculated(end)
    answer = end["ai"]
    if result["advice"] and answer and answer["key"] == _answer_key(end):
        result["advice"] = with_model(result["advice"], answer["written"])
    return result


def _log_end(end: Dict[str, Any], result: Dict[str, Any]) -> None:
    chosen = settings()
    entry = make_log_entry(
        entry_id=end["id"],
        now=_time(end),
        distance_m=chosen["distance_m"],
        handedness=chosen["handedness"],
        target_face=chosen["target_face"],
        bow=chosen["bow"],
        points=end["points"],
        result=result,
        self_report=end["self_report"],
        note=end["archer_note"].strip(),
        questions=end["questions"],
        view=end["transform"],
        saved=parse_time(end["saved"]),
        updated=local_now(),
    )
    st.session_state["log"] = upsert(st.session_state["log"], entry)


def _consult_model(end: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Ask once per version of the end, then show and store the answer."""
    model = model_coach()
    key = _answer_key(end)
    # Pain gets the fixed warning and the gentle card, never a generated drill.
    if not model or _report(end) == "fatigue_or_pain" or (end["ai"] and end["ai"]["key"] == key):
        return
    written = None
    with st.spinner(tr("ai_thinking")):
        try:
            if not may_call_model():
                raise LLMError("visit limit reached")
            written = tailored_advice(
                *model, result, settings(), self_report=end["self_report"], archer_note=end["archer_note"]
            )
            # Keep it at once: a rerun may interrupt the script at the next Streamlit call.
            end["ai"] = {"key": key, "written": written}
            _log_end(end, _result(end))
        except LLMError as exc:
            logger.warning("Model advice unavailable: %s", exc)
            end["ai"] = {"key": key, "written": None}
    st.rerun()


# ---- callbacks: they run before the script, so the browser copy stays current


def _save() -> None:
    end = _end()
    now = local_now().isoformat(timespec="seconds")
    end.update(confirmed=True, ts=end["ts"] or now, saved=end["saved"] or now)
    _log_end(end, _result(end))
    keep_photo(end["id"], end["photo"])


def _save_and_next() -> None:
    _save()
    start_new_end()


def _skip() -> None:
    """Leave this photo out; the browser drops it from its queue."""
    if _end()["token"]:
        st.session_state["skipped"].append(_end()["token"])
    start_new_end()


def _skip_all() -> None:
    st.session_state["skipped"].extend(_end()["left_tokens"])
    _skip()


def _set_time() -> None:
    chosen = st.session_state[f"w_time_{_end()['id']}"]
    if chosen:
        _end()["ts"] = chosen.replace(tzinfo=local_now().tzinfo).isoformat(timespec="seconds")


def _retry_model() -> None:
    _end()["ai"] = None


def _edit() -> None:
    end = _end()
    end["confirmed"] = False
    end["rev"] = new_id()


def _set_source() -> None:
    source = st.session_state["w_source"]
    if source and source != _end()["source"]:
        _end()["source"] = source
        start_new_end()


def _field(widget: Any, name: str, label: str, **options: Any) -> None:
    """A widget for ``end[name]``.

    Its key contains the end's id. With a shared key the browser would bring
    back what was typed for the end before.
    """
    end = _end()
    key = f"w_{name}_{end['id']}"

    def copy() -> None:
        value = st.session_state[key]
        end[name] = value[:MAX_QUESTION] if isinstance(value, str) else value

    st.session_state[key] = end[name]
    widget(label, key=key, on_change=copy, **options)


# ---- recording


def _conditions() -> None:
    chosen = settings()
    label = tr(
        "conditions",
        distance=chosen["distance_m"],
        face=face_name(chosen["target_face"]),
        arrows=chosen["arrows"],
    )
    with st.popover(label, icon=":material/tune:", width="stretch"):
        bound(st.selectbox, "target_face", tr("target_face"), options=list(TARGET_FACES),
              format_func=names(TARGET_FACES, face_name))
        low, high = NUMBER_LIMITS["distance_m"]
        bound(st.number_input, "distance_m", tr("distance"), min_value=low, max_value=high, step=1)
        low, high = NUMBER_LIMITS["arrows"]
        bound(st.number_input, "arrows", tr("arrows"), min_value=low, max_value=high, step=1)


def _load_photo(end: Dict[str, Any], sent: Dict[str, Any]) -> None:
    """Take over one photo from the browser's queue."""
    if not re.fullmatch(r"[0-9a-f]{12}", str(sent.get("id"))):
        return
    now = local_now()
    taken = parse_time(sent.get("taken"))
    waiting = [str(token) for token in sent.get("tokens") or []]
    end.update(
        id=sent["id"], rev=new_id(), token=str(sent.get("token")), left=len(waiting), left_tokens=waiting,
        notice=str(sent.get("message") or ""), error=None,
        ts=(taken if taken and taken <= now else now).isoformat(timespec="seconds"),
    )
    try:
        with st.spinner(tr("processing_photo")):
            data = base64.b64decode(str(sent.get("data")).partition(",")[2], validate=True)
            photo = analyze_photo(decode_photo(io.BytesIO(data)), int(settings()["arrows"]))
    except PhotoError as exc:
        end["error"] = exc.args[0]
        return
    except binascii.Error:
        end["error"] = "invalid_image"
        return
    except Exception:
        logger.exception("Target photo analysis failed")
        end["error"] = "cv_error"
        return
    end.update(
        photo=photo.data_url, points=photo.points, found=len(photo.points),
        face_found=photo.face_found, unsure=photo.unsure, quality=photo.quality, debug=photo.debug,
    )
    draft = st.session_state["draft"]
    if draft and draft.get("id") == end["id"]:  # a refresh interrupted this one
        st.session_state["draft"] = None
        resume(end, draft)


def _photo_message(end: Dict[str, Any]) -> None:
    flags = (end["quality"] or {}).get("flags", [])
    if not end["face_found"]:
        st.warning(tr("face_not_found"))
        return
    if end["found"]:
        message = tr("found_shafts", count=end["found"])
        if end["unsure"]:
            message += tr("found_unsure", arrows=", ".join(str(index + 1) for index in end["unsure"]))
        missing = int(settings()["arrows"]) - end["found"]
        if missing > 0:
            message += tr("found_short", count=missing)
        st.info(message)
    else:
        st.info(tr("found_none"))
    if "image_blur" in flags:
        st.warning(tr("warn_blur"))
    if "alignment_uncertain" in flags:
        st.warning(tr("warn_alignment"))


def _editor(end: Dict[str, Any]) -> None:
    chosen = settings()
    names = ("photo", "face", "zoom", "full", "undo", "remove", "align", "done", "smaller", "bigger",
             "tap_hint", "align_hint", "full_hint", "aria")
    if end.get("start_rev") != end["rev"]:
        # Freeze the starting points: resending edits would only cost traffic.
        end.update(start_rev=end["rev"], start=(list(end["points"]), list(end["transform"])))
    points, transform = end["start"]
    target_editor(
        rev=end["rev"],
        points=points,
        transform=transform,
        photo=end["photo"],
        min_score=get_face(chosen["target_face"]).min_score,
        # More arrows may be in the photo than the usual number.
        max_points=min(MAX_ARROWS, max(int(chosen["arrows"]), end["found"], len(points))),
        labels={name: tr(f"ed_{name}") for name in names},
        save_as=end["id"],
    )
    take_edits()


def take_edits() -> None:
    """Copy the marks from the editor.

    Called before the page is drawn as well, so that the browser's copy of the
    unfinished end includes the last change.
    """
    end = _end()
    value = (st.session_state.get("target_editor") or {}).get("value")
    if end["confirmed"] or not value or value.get("rev") != end["rev"]:
        return
    end["points"] = clean_points(value.get("points"))
    moved = value.get("tf")
    if isinstance(moved, list) and len(moved) == 3 and all(isinstance(v, (int, float)) for v in moved):
        end["transform"] = moved


def _choose_source(end: Dict[str, Any]) -> None:
    st.session_state["w_source"] = end["source"]
    st.segmented_control(
        tr("input_mode"),
        options=SOURCES,
        format_func=names(SOURCES, lambda key: tr(f"mode_{key}")),
        key="w_source",
        on_change=_set_source,
        label_visibility="collapsed",
        width="stretch",
    )
    if end["source"] == "manual":
        return
    if end["error"]:
        st.error(tr(end["error"]))
        if end["error"] == "cv_error":
            st.caption(tr("cv_error_hint"))
        _skip_buttons(end)
        return
    names_ = ("help", "choose", "camera", "preparing", "analyzing", "repeated", "unreadable", "full", "failed")
    sent = photo_picker(
        turn=end["id"], skipped=st.session_state["skipped"], labels={name: tr(f"pick_{name}") for name in names_}
    )
    if sent:
        _load_photo(end, sent)
        st.rerun()  # the picker makes room for the target


def _skip_buttons(end: Dict[str, Any]) -> None:
    if not end["left"]:
        st.button(tr("other_photo"), width="stretch", on_click=_skip)
        return
    st.button(tr("skip_photo"), width="stretch", on_click=_skip)
    st.button(tr("skip_all", count=end["left"] + 1), width="stretch", type="tertiary", on_click=_skip_all)


def _shot_at(end: Dict[str, Any]) -> None:
    when = _time(end)
    with st.popover(tr("shot_at", time=when.strftime("%Y-%m-%d %H:%M")), icon=":material/schedule:", width="stretch"):
        key = f"w_time_{end['id']}"
        st.session_state[key] = when.replace(tzinfo=None, second=0)
        st.datetime_input(tr("shot_at_label"), key=key, on_change=_set_time, max_value=local_now().replace(
            tzinfo=None, second=0, microsecond=0), help=tr("shot_at_help"))


def _record(end: Dict[str, Any]) -> None:
    chosen = settings()
    _conditions()
    if end["photo"] is None:
        _choose_source(end)
    if end["source"] != "manual":
        if end["photo"] is None:
            return
        if end["left"]:
            st.caption(tr("photos_left", count=end["left"]))
        if end["notice"]:
            st.caption(end["notice"])
        _photo_message(end)
    _editor(end)

    face = get_face(chosen["target_face"])
    slots, misses = _slots(end), _misses(end)
    missing = slots - len(end["points"])
    scoring = score_end([(p["x"], p["y"]) for p in end["points"]], face, shaft_mm=chosen["shaft_mm"], misses=misses)
    scorecard(scoring["labels"], slots, scoring["total"], scoring["avg"])
    if scoring["close_calls"]:
        st.caption(tr("close_calls", arrows=", ".join(str(i + 1) for i in scoring["close_calls"])))
    if missing:
        if not end["rest_missed"]:
            st.caption(tr("still_missing", count=missing))
        _field(st.toggle, "rest_missed", tr("rest_missed", count=missing))

    _field(
        st.selectbox, "self_report", tr("end_self_report"), options=SELF_REPORTS,
        format_func=names(SELF_REPORTS, lambda key: tr(f"self_{key}")), help=tr("end_self_report_help"),
    )
    model = model_coach()
    _field(
        st.text_input, "archer_note", tr("archer_note"), max_chars=MAX_QUESTION, placeholder=tr("archer_note_example")
    )
    if model:
        st.caption(tr("ai_privacy", provider=model[0].provider))
    if end["photo"]:
        _shot_at(end)
    blocked = missing > 0 and not end["rest_missed"]
    if end["left"]:
        st.button(tr("save_next"), type="primary", width="stretch", on_click=_save_and_next, disabled=blocked)
    st.button(
        tr("save_end"), type="secondary" if end["left"] else "primary", width="stretch", on_click=_save, disabled=blocked
    )
    if end["photo"]:
        _skip_buttons(end)
    if end["debug"]:
        with st.expander(tr("debug")):
            st.write({"quality": end["quality"], **end["debug"]})


# ---- result


def _advice(result: Dict[str, Any]) -> None:
    advice = result["advice"]
    diagnosis = advice.get("diagnosis") or {}
    feedback = advice.get("feedback") or {}
    tested = feedback.get("previous_experiment") or {}

    if feedback.get("caution"):
        st.error(feedback["caution"])
    if model_coach() and not advice.get("written_by_model") and not feedback.get("caution"):
        st.caption(tr("ai_unavailable"))
        st.button(tr("ai_retry"), icon=":material/refresh:", on_click=_retry_model)
    st.subheader(advice["title"], anchor=False)
    with st.container(border=True):
        st.markdown(f"#### {advice['single_cue']}")
        st.markdown(advice["pass_fail"])
    if diagnosis:
        st.markdown(f"**{tr('coach_evidence')}**  \n{diagnosis['evidence']}")
    move = pin_move(result["sight"]) if result["sight"] else ""
    if move:
        st.markdown(
            f"**{tr('sight_title')}**  \n{tr('sight_body', move=move, sight_cm=settings()['sight_cm'])}"
        )
    if tested:
        st.markdown(f"**{tr('coach_previous_test')}**  \n{tested['title']}：{tested['verdict']}。{tested['detail']}"
                    if settings()["language"] != "en" else
                    f"**{tr('coach_previous_test')}**  \n{tested['title']}: {tested['verdict']}. {tested['detail']}")
    if feedback.get("success_criterion"):
        st.markdown(f"**{tr('coach_success')}**  \n{feedback['success_criterion']}")
    drill = advice.get("drill") or {}
    if drill:
        how = drill["how"].replace("\n", "  \n")
        st.markdown(f"**{tr('coach_drill')}**  \n{drill['name']}  \n{how}")
    st.markdown(f"**{tr('coach_fallback')}**  \n{advice['fallback']}")

    with st.expander(tr("coach_reasoning")):
        st.markdown(f"**{tr('coach_why')}**  \n{advice['why']}")
        if diagnosis:
            st.markdown(
                f"**{tr('coach_confidence')}**  \n{diagnosis['confidence_label']}  \n{diagnosis['confidence_reason']}"
            )
            st.markdown(f"**{tr('coach_trend')}**  \n{diagnosis['trend']}")
            causes = "\n".join(f"- {item}" for item in feedback["alternative_hypotheses"])
            st.markdown(f"**{tr('coach_alternatives')}**\n\n{causes}")
            st.markdown(f"**{tr('coach_do_not_change')}**  \n{feedback['do_not_change']}")
            st.caption(diagnosis["handedness_context"])
        source = advice.get("book_source") or {}
        if source:
            lines = [source["title"], source.get("chapter"), f"{tr('coach_pdf_pages')}: {source['pdf_pages']}"]
            st.markdown(f"**{tr('coach_source')}**  \n" + "  \n".join(line for line in lines if line))
            if source.get("summary"):
                st.caption(source["summary"])


def _questions(end: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Follow-up questions about this end."""
    model = model_coach()
    if not model:
        return
    st.subheader(tr("ask_title"), anchor=False)
    for item in end["questions"]:
        st.markdown(f"**{tr('ask_you')}**")
        st.text(item["question"])  # plain text: the archer's words are never rendered as markdown
        st.markdown(item["answer"])
        if item["note_ids"]:
            st.caption(f"{tr('coach_pdf_pages')}: {pages(item['note_ids'])}")
    with st.form("ask", clear_on_submit=True, border=False):
        question = st.text_input(tr("ask_label"), max_chars=MAX_QUESTION, placeholder=tr("ask_example"))
        sent = st.form_submit_button(tr("ask_send"), width="stretch")
    if sent and question.strip():
        with st.spinner(tr("ai_thinking")):
            try:
                if not may_call_model():
                    raise LLMError("visit limit reached")
                answer = ask_coach(
                    *model, result, settings(), self_report=_report(end), question=question,
                    history=end["questions"],
                )
                end["questions"].append({"question": question.strip(), **answer})
                _log_end(end, result)
            except LLMError as exc:
                logger.warning("Question not answered: %s", exc)
                st.error(tr("ask_failed"))
                return
        st.rerun()


def _review(end: Dict[str, Any]) -> None:
    chosen = settings()
    result = _result(end)
    scoring, metrics = result["scoring"], result["metrics"]
    face = get_face(chosen["target_face"])
    scorecard(scoring["labels"], len(scoring["labels"]), scoring["total"], scoring["avg"])

    if result["advice"]:
        _consult_model(end, result)
        _advice(result)
    else:
        st.info(tr("few_hits"))

    if end["points"]:
        centre = metrics["centroid"]
        st.image(
            face_svg(
                face,
                [(p["x"], p["y"]) for p in end["points"]],
                highlight=metrics["outlier"]["index"],
                group_centre=(centre["x"], centre["y"]) if len(end["points"]) > 1 else None,
            ),
            width="stretch",
        )
        offset = metrics["offset"]
        st.caption(
            f"{tr('group_size')} {metrics['spread_cm']:.1f} cm  \n"
            f"{tr('group_offset')} {offset_text(offset['dx'] * face.cm_per_px, -offset['dy'] * face.cm_per_px)}"
        )
    if result["advice"]:
        _questions(end, result)
    backup_reminder()
    st.button(tr("next_photo", count=end["left"]) if end["left"] else tr("next_end"), type="primary", width="stretch", on_click=start_new_end)
    st.button(tr("edit_end"), width="stretch", on_click=_edit)


def render() -> None:
    end = _end()
    if end["confirmed"]:
        _review(end)
    else:
        _record(end)
