"""Record one end: photo or manual, confirm the points, read the advice."""
from __future__ import annotations

import io
import logging
from typing import Any, Dict

import streamlit as st

from ..advisor import ask_coach, pages, tailored_advice, with_model
from ..analysis import analyze_end
from ..components import target_editor
from ..llm import MAX_QUESTION, LLMError
from ..photo import MAX_ARROWS, PhotoError, analyze_photo, clean_points, decode_photo, photo_key
from ..scoring import score_end
from ..state import NUMBER_LIMITS, SELF_REPORTS, local_now, start_new_end
from ..storage import make_log_entry, new_id, upsert
from ..target_face import TARGET_FACES, face_svg, get_face
from .common import bound, face_name, model_coach, names, offset_text, scorecard, settings, tr

logger = logging.getLogger(__name__)
SOURCES = ("upload", "camera", "manual")
MAX_MODEL_CALLS = 30  # per visit, so that one visitor cannot use up the free quota
PAIN_WORDS = ("疼", "痛", "pain", "hurt", "ache")


def _end() -> Dict[str, Any]:
    return st.session_state["end"]


def _slots(end: Dict[str, Any]) -> int:
    return max(int(settings()["arrows"]), len(end["points"]))


def _misses(end: Dict[str, Any]) -> int:
    return _slots(end) - len(end["points"]) if end["rest_missed"] else 0


def _calculated(end: Dict[str, Any]) -> Dict[str, Any]:
    chosen = settings()
    return analyze_end(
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
        # An edited end must not be compared with its own earlier version.
        log=[entry for entry in st.session_state["log"] if entry["id"] != end["id"]],
    )


def _report(end: Dict[str, Any]) -> str:
    """Pain written in the note counts like pain chosen from the list."""
    if any(word in end["archer_note"].lower() for word in PAIN_WORDS):
        return "fatigue_or_pain"
    return end["self_report"]


def _answer_key(end: Dict[str, Any]) -> list[Any]:
    chosen = settings()
    return [end["rev"], end["self_report"], end["archer_note"], end["rest_missed"], list(chosen["focus"]),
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
        now=local_now(),
        distance_m=chosen["distance_m"],
        handedness=chosen["handedness"],
        target_face=chosen["target_face"],
        bow=chosen["bow"],
        points=end["points"],
        result=result,
        self_report=end["self_report"],
    )
    st.session_state["log"] = upsert(st.session_state["log"], entry)


def _may_call_model() -> bool:
    used = st.session_state.get("model_calls", 0)
    st.session_state["model_calls"] = used + 1
    return used < MAX_MODEL_CALLS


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
            if not _may_call_model():
                raise LLMError("visit limit reached")
            written = tailored_advice(
                *model, result, settings(), self_report=end["self_report"], archer_note=end["archer_note"]
            )
        except LLMError as exc:
            logger.warning("Model advice unavailable: %s", exc)
    end["ai"] = {"key": key, "written": written}
    if written:
        _log_end(end, _result(end))
    st.rerun()


# ---- callbacks: they run before the script, so the browser copy stays current


def _save() -> None:
    end = _end()
    end["confirmed"] = True
    _log_end(end, _result(end))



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


def _set_missed() -> None:
    _end()["rest_missed"] = st.session_state["w_rest_missed"]


def _set_note() -> None:
    _end()["archer_note"] = st.session_state["w_archer_note"][:MAX_QUESTION]


def _set_report() -> None:
    _end()["self_report"] = st.session_state["w_self_report"]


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


def _load_photo(end: Dict[str, Any], file: Any) -> None:
    data = file.getvalue()
    key = photo_key(data)
    if key == end["photo_key"]:
        return
    fresh = {
        "photo_key": key, "rev": new_id(), "photo": None, "points": [], "error": None, "unsure": [],
        "face_found": False, "quality": None, "found": 0, "debug": {}, "transform": [0.0, 0.0, 1.0], "rest_missed": False,
    }
    try:
        with st.spinner(tr("processing_photo")):
            photo = analyze_photo(decode_photo(io.BytesIO(data)), int(settings()["arrows"]))
    except PhotoError as exc:
        fresh["error"] = exc.args[0]
    except Exception:
        logger.exception("Target photo analysis failed")
        fresh["error"] = "cv_error"
    else:
        fresh.update(
            photo=photo.data_url, points=photo.points, found=len(photo.points),
            face_found=photo.face_found, unsure=photo.unsure, quality=photo.quality, debug=photo.debug,
        )
        if len(photo.points) > settings()["arrows"]:
            settings()["arrows"] = len(photo.points)
    end.update(fresh)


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
    value = target_editor(
        rev=end["rev"],
        points=points,
        transform=transform,
        photo=end["photo"],
        min_score=get_face(chosen["target_face"]).min_score,
        max_points=min(MAX_ARROWS, int(chosen["arrows"])),
        labels={name: tr(f"ed_{name}") for name in names},
    )
    if value:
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
    if end["source"] == "upload":
        file = st.file_uploader(tr("upload_help"), type=["jpg", "jpeg", "png", "webp"], key=f"file_{end['id']}")
    else:
        file = st.camera_input(tr("camera"), key=f"camera_{end['id']}")
    if file is not None:
        _load_photo(end, file)
        if end["photo"] is not None:
            st.rerun()  # the picker makes room for the target
    if end["error"]:
        st.error(tr(end["error"]))
        if end["error"] == "cv_error":
            st.caption(tr("cv_error_hint"))


def _record(end: Dict[str, Any]) -> None:
    chosen = settings()
    _conditions()
    if end["photo"] is None:
        _choose_source(end)
    if end["source"] != "manual":
        if end["photo"] is None:
            return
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
        st.session_state["w_rest_missed"] = end["rest_missed"]
        st.toggle(tr("rest_missed", count=missing), key="w_rest_missed", on_change=_set_missed)

    st.session_state["w_self_report"] = end["self_report"]
    st.selectbox(
        tr("end_self_report"),
        options=SELF_REPORTS,
        format_func=names(SELF_REPORTS, lambda key: tr(f"self_{key}")),
        key="w_self_report",
        on_change=_set_report,
        help=tr("end_self_report_help"),
    )
    model = model_coach()
    if model:
        st.session_state["w_archer_note"] = end["archer_note"]
        st.text_input(
            tr("archer_note"), key="w_archer_note", on_change=_set_note, max_chars=MAX_QUESTION,
            placeholder=tr("archer_note_example"),
        )
        st.caption(tr("ai_privacy", provider=model[0].provider))
    st.button(
        tr("save_end"), type="primary", width="stretch", on_click=_save, disabled=missing > 0 and not end["rest_missed"]
    )
    if end["photo"]:
        st.button(tr("other_photo"), width="stretch", on_click=start_new_end)
    if end["debug"]:
        with st.expander(tr("debug")):
            st.write({"quality": end["quality"], **end["debug"]})


# ---- result


def _pin_move(sight: Dict[str, float]) -> str:
    parts = []
    if abs(sight["pin_x_mm"]) >= 0.2:
        parts.append(f"{tr('dir_right' if sight['pin_x_mm'] > 0 else 'dir_left')} {abs(sight['pin_x_mm']):.1f} mm")
    if abs(sight["pin_y_mm"]) >= 0.2:
        parts.append(f"{tr('move_up' if sight['pin_y_mm'] > 0 else 'move_down')} {abs(sight['pin_y_mm']):.1f} mm")
    return (", " if settings()["language"] == "en" else "、").join(parts)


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
    move = _pin_move(result["sight"]) if result["sight"] else ""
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
                if not _may_call_model():
                    raise LLMError("visit limit reached")
                answer = ask_coach(
                    *model, result, settings(), self_report=_report(end), question=question,
                    history=end["questions"],
                )
            except LLMError as exc:
                logger.warning("Question not answered: %s", exc)
                st.error(tr("ask_failed"))
                return
        end["questions"].append({"question": question.strip(), **answer})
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
    st.button(tr("next_end"), type="primary", width="stretch", on_click=start_new_end)
    st.button(tr("edit_end"), width="stretch", on_click=_edit)


def render() -> None:
    end = _end()
    if end["confirmed"]:
        _review(end)
    else:
        _record(end)
