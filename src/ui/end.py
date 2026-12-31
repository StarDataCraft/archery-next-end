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
from ..components import photo_picker, photo_waiting, target_editor
from ..insights import MIN_ENDS, analyze_history, conditions
from ..llm import MAX_QUESTION, LLMError
from ..photo import MAX_ARROWS, PhotoError, analyze_photo, clean_points, decode_photo
from ..plan import READ_ARROWS
from ..rounds import MATCH_ARROWS, ROUNDS, Card, card_of, duel, next_stage, split_cards
from ..scoring import called, score_end
from ..sessions import KINDS
from ..state import (
    NUMBER_LIMITS,
    SELF_REPORTS,
    blank_end,
    conditions_for,
    current_event,
    event_for,
    local_now,
    parse_time,
    resume,
    set_event,
    start_new_end,
    use_stage,
)
from ..storage import make_log_entry, new_id, seen_cues, upsert
from ..sync import keep_photo
from ..target_face import TARGET_FACES, face_svg, get_face
from . import card as card_page
from .common import (
    backup_reminder,
    bound,
    face_name,
    may_call_model,
    model_coach,
    names,
    offset_text,
    pin_move,
    plain,
    score_pad,
    scorecard,
    settings,
    tr,
)

logger = logging.getLogger(__name__)
SOURCES = ("photo", "batch", "manual", "score")  # one end, a whole session, marks without a photo, only scores
PAIN_WORDS = ("疼", "痛", "pain", "hurt", "ache")


def _end() -> Dict[str, Any]:
    return st.session_state["end"]


def slots_of(end: Dict[str, Any]) -> int:
    return max(int(conditions_for(end)["arrows"]), len(end["points"]), len(end["called"] or ()))


def misses_of(end: Dict[str, Any]) -> int:
    return slots_of(end) - len(end["points"]) if end["rest_missed"] else 0


def score_of(end: Dict[str, Any]) -> Dict[str, Any]:
    """What this end counts: as called at the target, else as calculated from the marks."""
    if end["called"]:
        return called(end["called"], len(end["points"]))
    chosen = conditions_for(end)
    return score_end([(p["x"], p["y"]) for p in end["points"]], get_face(chosen["target_face"]),
                     shaft_mm=chosen["shaft_mm"], misses=misses_of(end), bow=chosen["bow"])


def _time(end: Dict[str, Any]) -> Any:
    return parse_time(end["ts"]) or local_now()


def _before(end: Dict[str, Any]) -> list[Dict[str, Any]]:
    """Ends shot before this one; an edited end is not compared with itself."""
    now = _time(end)
    log = [entry for entry in st.session_state["log"] if entry["id"] != end["id"] and parse_time(entry["ts"]) <= now]
    return seen_cues(log, now.isoformat())


def _calculated(end: Dict[str, Any]) -> Dict[str, Any]:
    chosen = conditions_for(end)
    log = _before(end)
    result = analyze_end(
        end["points"],
        face_key=chosen["target_face"],
        distance_m=chosen["distance_m"],
        lang=chosen["language"],
        misses=misses_of(end),
        shaft_mm=chosen["shaft_mm"],
        sight_cm=chosen["sight_cm"],
        handedness=chosen["handedness"],
        profile={"bow": chosen["bow"], "focus": chosen["focus"]},
        coach_mode=chosen["coach_mode"],
        self_report=_report(end),
        quality=end["quality"],
        log=log,
        scoring=score_of(end),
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
    chosen = conditions_for(end)
    return [end["rev"], end["ts"], end["self_report"], end["archer_note"], end["rest_missed"], end["called"], list(chosen["focus"]),
            *(chosen[key] for key in ("language", "bow", "handedness", "target_face", "distance_m", "coach_mode",
                                      "shaft_mm", "sight_cm"))]


def _result(end: Dict[str, Any]) -> Dict[str, Any]:
    result = _calculated(end)
    answer = end["ai"]
    if result["advice"] and answer and answer["key"] == _answer_key(end):
        result["advice"] = with_model(result["advice"], answer["written"])
    return result


def _log_end(end: Dict[str, Any], result: Dict[str, Any]) -> None:
    chosen, event = conditions_for(end), event_for(end)
    known = next((entry for entry in st.session_state["log"] if entry["id"] == end["id"]), None)
    if known:  # it stays in its session, which may have been renamed meanwhile
        event = {"kind": known.get("kind", "practice"), "name": known.get("event", ""), "round": known.get("round", "")}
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
        kind=event["kind"],
        event=event["name"],
        round_key=event["round"],
        called=bool(end["called"]),
    )
    entry.update({name: known[name] for name in ("opp", "so") if known and name in known})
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


def save_batch_end(end: Dict[str, Any]) -> None:
    """Save one of several photos and take it off the overview."""
    now = local_now().isoformat(timespec="seconds")
    end.update(confirmed=True, ts=end["ts"] or now, saved=end["saved"] or now)
    _log_end(end, _result(end))
    keep_photo(end["id"], end["photo"])
    state = st.session_state
    state["batch"]["ends"] = [item for item in state["batch"]["ends"] if item["id"] != end["id"]]
    state["batch_saved"].append(end["id"])


def _open_next() -> None:
    """On to the next photo with a doubt; back to the overview after the last."""
    rest = still_open()
    start_new_end()
    if rest:
        st.session_state["end"] = rest[0]


def still_open() -> list[Dict[str, Any]]:
    """Photos with a doubt that follow this one."""
    batch, current = st.session_state["batch"], _end()["id"]
    return [item for item in batch["ends"] if item["id"] in batch.get("doubtful", ()) and item["id"] != current]


def _save_checked() -> None:
    save_batch_end(_end())
    _open_next()


def _drop() -> None:
    """Leave this photo of several out."""
    end, batch = _end(), st.session_state["batch"]
    st.session_state["skipped"].append(end["token"])
    batch["ends"] = [item for item in batch["ends"] if item["id"] != end["id"]]
    _open_next()


def in_batch(end: Dict[str, Any]) -> bool:
    batch = st.session_state["batch"]
    return bool(batch) and any(item is end for item in batch["ends"])


def _skip() -> None:
    """Leave this photo out; the browser drops it from its queue."""
    if _end()["token"]:
        st.session_state["skipped"].append(_end()["token"])
    start_new_end()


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


def _set_event() -> None:
    state = st.session_state
    before, round_key = current_event()["round"], state.get("w_event_round") or ""
    set_event(state.get("w_event_kind") or "practice", state.get("w_event_name") or "", round_key)
    if round_key == before:
        return
    if round_key == "match":
        settings()["arrows"] = MATCH_ARROWS
    elif round_key:
        card = card_today()
        stages = ROUNDS[round_key]
        use_stage((next_stage(card.ends, round_key, stages[0].distance_m) if card else None) or stages[0])


def _set_stage() -> None:
    chosen = st.session_state["w_stage"]
    for stage in ROUNDS.get(current_event()["round"], ()):
        if stage.distance_m == chosen:
            use_stage(stage)


def card_today() -> Card | None:
    """The card that the next end goes on, if it has begun."""
    event = current_event()
    key = (local_now().date().isoformat(), event["kind"], event["name"], event["round"], settings()["bow"])
    cards = [card for card in split_cards(st.session_state["log"]) if card.key == key]
    if not cards or cards[-1].complete or (event["round"] == "match" and duel(cards[-1].ends, cards[-1].bow)["over"]):
        return None
    return cards[-1]


def go_on(card: Card | None) -> bool:
    """Change to the next distance of the round when this one is complete."""
    stage = next_stage(card.ends, card.round, settings()["distance_m"]) if card else None
    if stage:
        use_stage(stage)
        st.toast(tr("stage_changed", distance=stage.distance_m))
    return stage is not None


def event_fields() -> None:
    """Practice or match, and what it is called."""
    event = current_event()
    st.session_state["w_event_kind"] = event["kind"]
    st.segmented_control(tr("kind"), KINDS, key="w_event_kind", on_change=_set_event, width="stretch",
                         format_func=names(KINDS, lambda key: tr(f"kind_{key}")))
    st.session_state["w_event_name"] = event["name"]
    st.text_input(tr("event_name"), key="w_event_name", on_change=_set_event, max_chars=60,
                  placeholder=tr("event_name_example"))
    options = ("", *ROUNDS)
    st.session_state["w_event_round"] = event["round"]
    st.selectbox(tr("round"), options, key="w_event_round", on_change=_set_event,
                 format_func=names(options, lambda key: tr(f"round_{key}") if key else tr("round_free")), help=tr("round_help"))
    stages = ROUNDS.get(event["round"], ())
    if len(stages) > 1:
        distances = [stage.distance_m for stage in stages]
        st.session_state["w_stage"] = settings()["distance_m"] if settings()["distance_m"] in distances else None
        st.segmented_control(tr("stage"), distances, key="w_stage", on_change=_set_stage, width="stretch",
                             format_func=names(distances, lambda metres: f"{metres} m"))


def conditions_menu(with_event: bool = True) -> None:
    chosen, event = settings(), current_event()
    label = tr(
        "conditions",
        distance=chosen["distance_m"],
        face=face_name(chosen["target_face"]),
        arrows=chosen["arrows"],
    )
    if with_event and (event["kind"] == "match" or event["name"] or event["round"]):
        name = event["name"] or (tr(f"round_{event['round']}") if event["round"] else tr("kind_match"))
        label = f"{plain(name)}  \n{label}"
    with st.popover(label, icon=":material/tune:", width="stretch"):
        if with_event:
            event_fields()
        bound(st.selectbox, "target_face", tr("target_face"), options=list(TARGET_FACES),
              format_func=names(TARGET_FACES, face_name))
        low, high = NUMBER_LIMITS["distance_m"]
        bound(st.number_input, "distance_m", tr("distance"), min_value=low, max_value=high, step=1)
        low, high = NUMBER_LIMITS["arrows"]
        bound(st.number_input, "arrows", tr("arrows"), min_value=low, max_value=high, step=1)


def load_photo(end: Dict[str, Any], sent: Dict[str, Any]) -> None:
    """Take over one photo from the browser's queue."""
    if not re.fullmatch(r"[0-9a-f]{12}", str(sent.get("id"))):
        return
    now = local_now()
    taken = parse_time(sent.get("taken"))
    waiting = [str(token) for token in sent.get("tokens") or []]
    end.update(
        id=sent["id"], rev=new_id(), token=str(sent.get("token")), left=len(waiting), left_tokens=waiting,
        dated=sent.get("dated") is not False,
        notice=str(sent.get("message") or ""), error=None,
        ts=(taken if taken and taken <= now else now).isoformat(timespec="seconds"),
    )
    arrows = int(settings()["arrows"])
    if end["source"] == "batch":  # which ends had three arrows is only known when all are there
        arrows = max(arrows, READ_ARROWS, (st.session_state["batch"] or {}).get("arrows", 0))
    try:
        with st.spinner(tr("processing_photo")):
            data = base64.b64decode(str(sent.get("data")).partition(",")[2], validate=True)
            photo = analyze_photo(decode_photo(io.BytesIO(data)), arrows)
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
    draft = st.session_state["draft"]
    end.update(
        photo=photo.data_url, points=photo.points, found=len(photo.points),
        face_found=photo.face_found, unsure=photo.unsure, quality=photo.quality, debug=photo.debug,
        read={"points": photo.points, "scores": photo.scores, "arrows": arrows}, auto=photo.points,
    )
    if draft and draft.get("id") == end["id"]:  # a refresh interrupted this one
        resume(end, draft)
        st.session_state["draft"] = None


def _photo_message(end: Dict[str, Any]) -> None:
    flags = (end["quality"] or {}).get("flags", [])
    if not end["face_found"]:
        st.warning(tr("face_not_found"))
        return
    if end["found"]:
        message = tr("found_shafts", count=end["found"])
        if end["unsure"]:
            message += tr("found_unsure", arrows=", ".join(str(index + 1) for index in end["unsure"]))
        missing = int(conditions_for(end)["arrows"]) - end["found"]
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
    chosen = conditions_for(end)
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
        labels={**{name: tr(f"ed_{name}") for name in names},
                **({"full_hint": tr("ed_full_batch")} if in_batch(end) else {})},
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
    points = clean_points(value.get("points"))
    if len(points) != len(end["points"]):
        end["called"] = None  # the called scores belonged to other arrows
    end["points"] = points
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
    if end["source"] in ("manual", "score"):
        return
    if settings()["target_face"] == "40cm_spots":
        st.info(tr("spots_no_photo"))
        return
    if end["error"]:
        st.error(tr(end["error"]))
        if end["error"] == "cv_error":
            st.caption(tr("cv_error_hint"))
        _skip_buttons(end)
        return
    whole = end["source"] == "batch"
    if whole:
        event_fields()
    sent = picker(end["id"], st.session_state["skipped"], whole)
    if not sent:
        return
    # After a refresh the photos know that they belong together. The others are
    # read first, then all are shown side by side.
    if not (whole or sent.get("many") is True or sent.get("tokens")):
        load_photo(end, sent)
        st.rerun()  # the picker makes room for the target
    # Any tap on the page can end this run at the next Streamlit call. So nothing
    # is kept before the batch is complete; then the browser simply sends it again.
    first = {**blank_end(), "source": "batch"}
    load_photo(first, sent)
    if not first["token"]:
        return
    failed = bool(first["error"])
    if failed:
        st.session_state["skipped"].append(first["token"])
    batch = {"ends": [] if failed else [first], "arrows": first["read"]["arrows"] if first["read"] else READ_ARROWS,
             "left": first["left"], "turn": new_id(), "failed": int(failed), "notice": first["notice"]}
    st.session_state.update(batch_saved=[], end={**blank_end(), "source": "batch"}, batch=batch)
    st.rerun()


def picker(turn: str, skipped: list[str], several: bool, expecting: bool = False) -> Any:
    names_ = ("help", "choose", "camera", "preparing", "analyzing", "repeated", "unreadable", "full", "failed")
    labels = {name: tr(f"pick_{name}") for name in names_}
    if several:
        labels.update(help=tr("pick_help_batch"), choose=tr("pick_choose_batch"))
    # A photo handed over in the moment of another rerun gets lost, and both sides
    # would wait for ever. So every run without one asks again; what arrives twice
    # is recognised by its id.
    state = st.session_state
    if not photo_waiting():
        state["picker_run"] = state.get("picker_run", 0) + 1
    return photo_picker(turn=f"{turn}.{state.get('picker_run', 0)}", skipped=skipped, several=several, expecting=expecting, labels=labels)


def _skip_buttons(end: Dict[str, Any]) -> None:
    if in_batch(end):
        st.button(tr("skip_photo"), width="stretch", type="tertiary", on_click=_drop)
        return
    st.button(tr("other_photo"), width="stretch", on_click=_skip)


def _shot_at(end: Dict[str, Any]) -> None:
    when = _time(end)
    with st.popover(tr("shot_at", time=when.strftime("%Y-%m-%d %H:%M")), icon=":material/schedule:", width="stretch"):
        key = f"w_time_{end['id']}"
        latest = local_now().replace(tzinfo=None, second=0, microsecond=0)
        st.session_state[key] = min(when.replace(tzinfo=None, second=0, microsecond=0), latest)
        st.datetime_input(tr("shot_at_label"), key=key, on_change=_set_time, max_value=latest, help=tr("shot_at_help"))


def _record(end: Dict[str, Any]) -> None:
    chosen, several = conditions_for(end), in_batch(end)
    if several:
        st.button(tr("back_to_batch"), icon=":material/arrow_back:", on_click=start_new_end)
        waiting = len(still_open())
        if waiting:
            st.caption(tr("photos_left", count=waiting))
        why = dict(st.session_state["batch"].get("doubtful") or {}).get(end["id"], ())
        if tr("doubt_same") in why:
            st.warning(f"{tr('doubt_same')}  \n{tr('doubt_same_help')}")
    else:
        conditions_menu(end["source"] != "batch")  # for several photos it is on the overview
    if end["photo"] is None:
        _choose_source(end)
    if end["photo"] is None and end["source"] != "batch":
        _progress()
    if end["source"] not in ("manual", "score"):
        if end["photo"] is None:
            if end["source"] == "photo":
                _board_now()
            return
        if end["notice"] and not several:
            st.caption(end["notice"])
        _photo_message(end)
    only_score = end["source"] == "score"
    if only_score:
        typed = score_pad(key="score_pad", rev=end["rev"], labels=end["called"] or (), slots=int(chosen["arrows"]),
                          face_key=chosen["target_face"], fixed=False)
        end["called"] = typed if typed is not None else end["called"]
    else:
        _editor(end)

    slots = slots_of(end)
    missing = slots - (len(end["called"]) if end["called"] else len(end["points"]))
    scoring = score_of(end)
    if only_score:  # the boxes are on the pad already
        st.markdown(tr("score_sum", total=scoring["total"]))
    else:
        scorecard(scoring["labels"], slots, scoring["total"], scoring["avg"])
    if scoring["close_calls"]:
        st.caption(tr("close_calls", arrows=", ".join(str(i + 1) for i in scoring["close_calls"])))
    if missing and not only_score:
        if not end["rest_missed"]:
            st.caption(tr("still_missing", count=missing))
        _field(st.toggle, "rest_missed", tr("rest_missed", count=missing))
    if not only_score:
        _correct(end, scoring["labels"], slots)
        # These are for the advice, which scores alone do not get.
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
    if not several and not blocked:
        _preview(end, scoring)
    label = "save_end" if not several else "save_checked_next" if waiting else "save_checked"
    st.button(tr(label), type="primary", width="stretch", disabled=blocked, on_click=_save_checked if several else _save)
    if end["photo"]:
        _skip_buttons(end)
    elif not several:
        _board_now()
    if end["debug"]:
        with st.expander(tr("debug")):
            st.write({"quality": end["quality"], **end["debug"]})


def _correct(end: Dict[str, Any], labels: list[str], slots: int) -> None:
    """The value called at the target counts, also when the photo says something else."""
    key = f"w_correct_{end['id']}"

    def switched() -> None:
        if not st.session_state[key]:
            end["called"] = None

    st.session_state.setdefault(key, bool(end["called"]))
    if not st.toggle(tr("correct"), key=key, on_change=switched, help=tr("correct_help")):
        return
    # Arrows without a mark start as misses; one that bounced off gets its value here.
    start = [*labels, *["M"] * (slots - len(labels))]
    typed = score_pad(key="correct_pad", rev=f"{end['rev']}_{len(end['points'])}_{slots}", labels=start, slots=slots,
                      face_key=conditions_for(end)["target_face"], fixed=True)
    if typed is not None and typed != end["called"] and len(typed) == slots:
        end["called"] = typed
        st.rerun()


def _progress() -> None:
    card = card_today()
    if go_on(card):
        st.rerun()  # the conditions above have changed
    line = card_page.progress(card, current_event()["round"])
    if line:
        st.markdown(line)
    options = (3, 6)
    st.session_state["w_per_end"] = settings()["arrows"] if settings()["arrows"] in options else None
    st.segmented_control(tr("per_end"), options, key="w_per_end", on_change=_set_per_end, label_visibility="collapsed",
                         format_func=names(options, lambda count: tr("per_end_count", count=count)))


def _set_per_end() -> None:
    chosen = st.session_state["w_per_end"]
    if chosen:  # tapping the chosen one again takes nothing away
        settings()["arrows"] = chosen


def _board_now() -> None:
    """The card that the next end goes on, below what is being recorded."""
    card = card_today()
    if card:
        card_page.board(card, "record", card.ends[-1]["id"])


def _preview(end: Dict[str, Any], scoring: Dict[str, Any]) -> None:
    """What confirming does to the score."""
    chosen, event = settings(), current_event()
    log = st.session_state["log"]
    known = next((entry for entry in log if entry["id"] == end["id"]), None)
    entry = known or {"id": end["id"], "ts": _time(end).isoformat(), "distance_m": int(chosen["distance_m"]), "bow": chosen["bow"],
                      "target_face": chosen["target_face"], "kind": event["kind"], "event": event["name"], "round": event["round"]}
    entry = {**entry, "scoring": scoring, "arrows_per_end": len(scoring["scores"]), "points": end["points"]}
    card = card_of(sorted([*(item for item in log if item["id"] != end["id"]), entry], key=lambda item: parse_time(item["ts"])),
                   end["id"])
    st.markdown(tr("save_preview", number=[item["id"] for item in card.ends].index(end["id"]) + 1,
                   total=scoring["total"], running=card.total))


def _so_far(end: Dict[str, Any]) -> None:
    """The card with this end on it."""
    card = card_of(st.session_state["log"], end["id"])
    if not card:
        return
    st.markdown(tr("card_added", number=[entry["id"] for entry in card.ends].index(end["id"]) + 1))
    if card.round == "match":
        card_page.match(card, "review")
    line = card_page.progress(card, card.round) if card.planned else ""
    if line:
        st.markdown(line)
    if card.complete:
        card_page.show(card, "review", end["id"])
        card_page.standing(card)
    else:
        card_page.board(card, "review", end["id"])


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
    _so_far(end)
    # Before the advice, which can take some seconds: in a match the next end does not wait.
    st.button(tr("next_end"), type="primary", width="stretch", on_click=start_new_end)

    if result["advice"]:
        _consult_model(end, result)
        _advice(result)
    else:
        st.info(tr("score_only" if end["source"] == "score" else "few_hits"))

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
    if result["advice"]:
        st.button(tr("next_end"), key="next_below", type="primary", width="stretch", on_click=start_new_end)
    st.button(tr("edit_scores" if end["source"] == "score" else "edit_end"), width="stretch", on_click=_edit)


def render() -> None:
    end = _end()
    if end["confirmed"]:
        _review(end)
    else:
        _record(end)
