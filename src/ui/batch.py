"""Several photos at once: a whole practice or match.

Every photo is read first. Then all of them are shown together with their
marks. Those without any doubt are saved with one tap, the others are opened
one by one.
"""
from __future__ import annotations

import base64
import logging
import math
from collections import Counter
from datetime import datetime, timedelta
from typing import Any, Dict, List

import streamlit as st

from ..components import batch_grid
from ..evidence import entry_points
from ..photo import PhotoError, history_copies
from ..plan import READ_ARROWS, arrows_seen, cut, propose, segment, spans
from ..rounds import MATCH_ARROWS, ROUNDS, card_of, duel, split_cards
from ..state import (
    NUMBER_LIMITS,
    blank_end,
    conditions_for,
    current_event,
    event_for,
    local_now,
    parse_time,
    start_new_end,
)
from ..storage import new_id, restage
from ..target_face import TARGET_FACES
from . import card as card_page
from . import end as end_page
from . import session
from .common import face_name, names, plain, settings, tr

logger = logging.getLogger(__name__)
MAX_AT_ONCE = 60  # photos held in memory; the rest waits in the browser
SAME_MARK = 14.0  # canonical units; the marks of two photos of one end agree better than this
SAME_MINUTES = 10  # nobody photographs the same end again after that


def _same_end(a: List[Dict[str, float]], b: List[Dict[str, float]]) -> bool:
    """Two photos of the same arrows, for example taken twice to be safe.

    Two tight ends lie close together as well, so the marks have to agree much
    better than the arrows of one end do.
    """
    if len(a) != len(b) or len(a) < 3:
        return False
    x, y = (sum(p[axis] for p in a) / len(a) for axis in "xy")
    size = math.sqrt(sum((p["x"] - x) ** 2 + (p["y"] - y) ** 2 for p in a) / len(a))
    rest, apart = [(p["x"], p["y"]) for p in b], 0.0
    for point in a:
        near = min(rest, key=lambda q: (q[0] - point["x"]) ** 2 + (q[1] - point["y"]) ** 2)
        apart += (near[0] - point["x"]) ** 2 + (near[1] - point["y"]) ** 2
        rest.remove(near)
    return math.sqrt(apart / len(a)) <= min(SAME_MARK, max(3.0, size / 2))


def _repeats(end: Dict[str, Any], other: Dict[str, Any]) -> bool:
    if end["dated"] and other.get("dated", True):
        gap = parse_time(end["ts"]) - parse_time(other["ts"])
        if abs(gap.total_seconds()) > SAME_MINUTES * 60:
            return False
    return _same_end(end["points"], other["points"])


def doubts(end: Dict[str, Any], others: List[Dict[str, Any]]) -> List[str]:
    """Why this photo should be looked at before it is saved.

    ``others`` are the photos and saved ends (``ts``, ``points``) before it.
    """
    if not end["face_found"]:
        return [tr("doubt_face")]
    found, arrows = [], int(conditions_for(end)["arrows"])
    missing = arrows - len(end["points"])
    if missing > 0 and not end["rest_missed"]:
        found.append(tr("doubt_missing", count=missing))
    if missing < 0:  # arrows of another end, or a mark that is none
        found.append(tr("doubt_extra", count=-missing))
    read = end.get("read")
    # Marks that were cut off, because fewer arrows were expected, may still be arrows.
    if end["unsure"] or (missing == 0 and read and end["points"] == end["auto"] and len(read["points"]) > len(end["points"])):
        found.append(tr("doubt_unsure"))
    flags = (end["quality"] or {}).get("flags", [])
    if "image_blur" in flags or "alignment_uncertain" in flags:
        found.append(tr("doubt_image"))
    if any(_repeats(end, other) for other in others):
        found.append(tr("doubt_same"))
    return found


def _split(batch: Dict[str, Any]) -> tuple[List[Dict[str, Any]], List[tuple[Dict[str, Any], List[str]]]]:
    clear, open_ = [], []
    dates = {end["ts"][:10] for end in batch["ends"]}
    seen = [{"ts": entry["ts"], "points": entry_points(entry)} for entry in st.session_state["log"] if entry["ts"][:10] in dates]
    for end in batch["ends"]:
        why = doubts(end, seen)
        seen.append(end)
        if why:
            open_.append((end, why))
        else:
            clear.append(end)
    return clear, open_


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
    result, own = end_page.score_of(end), end.get("seg")
    label = str(end.get("place", ""))
    if own:
        label += "  " + (tr("match_name") if own["round"] == "match" else f'{own["distance_m"]} m')
    return {
        "id": end["id"], "label": label, "photo": _small(end), "view": end["transform"], "scores": " ".join(result["labels"]) or "–",
        "points": [[p["x"], p["y"]] for p in end["points"]], "total": str(result["total"]), "unsure": list(end["unsure"]),
        "note": (" " if settings()["language"] == "en" else "").join(why),
    }


# ---- callbacks


def _items(batch: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Saved and unsaved ends of these photos in the order in which they were shot."""
    saved = set(st.session_state["batch_saved"])
    return sorted([*(entry for entry in st.session_state["log"] if entry["id"] in saved), *batch["ends"]],
                  key=lambda item: parse_time(item["ts"]))


def _fresh(end: Dict[str, Any]) -> bool:
    """Marks as they came from the photo; once touched they are the archer's."""
    return bool(end.get("read")) and end["points"] == end["auto"]


def _assign(batch: Dict[str, Any]) -> None:
    """Give every photo its place and its part of the plan."""
    state, plan = st.session_state, batch.get("plan") or []
    seen: List[Dict[str, Any]] = []
    places: List[int] = []
    items = _items(batch)
    for item in items:
        marks = {"ts": item["ts"], "points": entry_points(item), "dated": item.get("dated", True)}
        again = next((index for index, other in enumerate(seen) if _repeats(marks, other)), None)
        # A second photo of one end is not another end.
        places.append(places[again] if again is not None else len(set(places)))
        seen.append(marks)
    batch["total"] = len(set(places))
    ranges = spans(plan, batch["total"])
    log = {entry["id"]: entry for entry in state["log"]}
    for item, place in zip(items, places):
        own = next((part for part, span in zip(plan, ranges) if place in span), None)
        if item["id"] in log:
            if own:
                event = event_for({"seg": own})
                log[item["id"]] = restage(item, {**own, "event": event["name"], "kind": event["kind"]}, settings()["shaft_mm"], local_now())
            continue
        item.update(seg=own, place=place + 1)
        if _fresh(item):
            points, unsure = cut(item["read"], int(conditions_for(item)["arrows"]))
            if points != item["points"]:
                item.update(points=points, auto=points, unsure=unsure, found=len(points), rev=new_id())
    settings()["batch"] = {"ids": [item["id"] for item in items],
                           "plan": [{**part, "count": len(span)} for part, span in zip(plan, ranges)]}
    if any(log[entry["id"]] is not entry for entry in state["log"]):
        state["log"] = [log[entry["id"]] for entry in state["log"]]


def _shot_before(batch: Dict[str, Any]) -> Dict[int, int]:
    """Arrows by distance that the card of this round has from before these photos."""
    event, saved = current_event(), set(st.session_state["batch_saved"])
    dates = {end["ts"][:10] for end in batch["ends"]}
    cards = [card for card in split_cards(entry for entry in st.session_state["log"] if entry["id"] not in saved)
             if card.date in dates and card.key[1:] == (event["kind"], event["name"], event["round"], settings()["bow"])]
    if not cards or cards[-1].complete:
        return {}
    shot = Counter()
    for entry in cards[-1].ends:
        shot[entry["distance_m"]] += entry["arrows_per_end"]
    return dict(shot)


def _plan(batch: Dict[str, Any]) -> None:
    """Propose the parts once, and again when another round is chosen."""
    round_key = current_event()["round"]
    if "plan_for" not in batch:
        _take_up(batch, round_key)
    if batch.get("plan_for") != round_key:
        name = " ".join(filter(None, (current_event()["name"], tr("match_name"))))
        ends = sorted(batch["ends"], key=lambda end: parse_time(end["ts"]))
        ends = [end for index, end in enumerate(ends) if not any(_repeats(end, other) for other in ends[:index])]
        batch.update(plan_for=round_key, plan=propose(ends, round_key, settings(), _shot_before(batch), name))
    _assign(batch)


def _take_up(batch: Dict[str, Any], round_key: str) -> None:
    """Go on after a refresh: the same photos keep the parts they had."""
    state, kept = st.session_state, settings()["batch"]
    ids = set(kept.get("ids", ()))
    if not ids or not all(end["id"] in ids for end in batch["ends"]):
        return
    batch.update(plan_for=round_key, plan=[dict(part) for part in kept["plan"]])
    done = [entry["id"] for entry in state["log"] if entry["id"] in ids]
    state["batch_saved"] = list(dict.fromkeys([*state["batch_saved"], *done]))


def _change(index: int, field: str, key: str) -> None:
    """One control of a part was used."""
    value, plan = st.session_state[key], st.session_state["batch"]["plan"]
    if value is None or index >= len(plan):
        return
    part = plan[index]
    if field == "what":
        round_key, _, distance = value.partition("|")
        part["round"] = round_key
        stage = next((item for item in ROUNDS.get(round_key, ()) if str(item.distance_m) == distance), None)
        if stage:
            part.update(distance_m=stage.distance_m, target_face=stage.face, arrows=stage.per_end)
        elif round_key == "match":
            part["arrows"] = MATCH_ARROWS
    elif field == "name":
        part["name"] = " ".join(value.split()) or None
    else:
        part[field] = value


def _count(index: int, key: str) -> None:
    """A part gets shorter or longer; the next one starts earlier or later."""
    plan, sizes = st.session_state["batch"]["plan"], st.session_state["batch"]["sizes"]
    for part, size in zip(plan, sizes):
        part["count"] = size
    change = st.session_state[key] - sizes[index]
    plan[index]["count"] += change
    plan[index + 1]["count"] = max(0, plan[index + 1]["count"] - change)


def _add_part() -> None:
    batch, chosen, event = st.session_state["batch"], settings(), current_event()
    total = batch["total"]
    if not batch["plan"]:
        first = segment(event["round"], chosen["distance_m"], chosen["target_face"], chosen["arrows"], total)
        batch["plan"] = [first]
        batch["sizes"] = [total]
    for part, size in zip(batch["plan"], batch["sizes"]):
        part["count"] = size
    last = batch["plan"][-1]
    move = max(1, last["count"] // 2)
    last["count"] -= move
    batch["plan"].append({**last, "count": move})


def _remove_part(index: int) -> None:
    plan = st.session_state["batch"]["plan"]
    gone = plan.pop(index)
    if index:
        plan[index - 1]["count"] += gone["count"]


def _set_arrows(index: int | None, arrows: int) -> None:
    if index is None:
        settings()["arrows"] = arrows
    else:
        st.session_state["batch"]["plan"][index]["arrows"] = arrows


def _save_clear() -> None:
    clear, _ = _split(st.session_state["batch"])
    for end in clear:
        end_page.save_batch_end(end)


def _discard() -> None:
    state = st.session_state
    state["skipped"].extend(end["token"] for end in state["batch"]["ends"])
    state["batch"] = None
    settings()["batch"] = {}
    start_new_end()


def _finish() -> None:
    state = st.session_state
    end_page.go_on(card_of(state["log"], state["batch_saved"][-1]) if state["batch_saved"] else None)
    state["batch_saved"] = []
    start_new_end()


# ---- pages


def _read(batch: Dict[str, Any]) -> None:
    """Take the next photo from the browser. Each one is a short run of its own."""
    state = st.session_state
    done = len(batch["ends"]) + batch["failed"]
    st.progress(done / max(1, done + batch["left"]), text=tr("batch_reading", done=done, total=done + batch["left"]))
    st.caption(tr("batch_reading_help"))
    sent = end_page.picker(batch["turn"], [*state["skipped"], *(end["token"] for end in batch["ends"])], True, True)
    if not sent:
        return
    if sent.get("none"):  # the browser has no more, whatever was counted before
        batch["left"] = 0
        st.rerun()
    if any(item["id"] == sent.get("id") for item in batch["ends"]):  # it came twice
        batch["turn"] = new_id()
        st.rerun()
    # A tap elsewhere on the page can stop this run in the middle. The new turn
    # makes the browser hand over the same photo again; without it both would wait.
    batch["turn"] = new_id()
    end = {**blank_end(), "source": "batch"}
    end_page.load_photo(end, sent)
    batch.update(left=end["left"], turn=new_id())
    if end["error"]:
        batch["failed"] += 1
        state["skipped"].append(end["token"])
    elif end["token"] and all(item["id"] != end["id"] for item in batch["ends"]):
        _keep_order(batch["ends"], end)
        batch["ends"].append(end)
    st.rerun()


def _keep_order(ends: List[Dict[str, Any]], end: Dict[str, Any]) -> None:
    """Photos without a date often share one time; a second apart they stay in the order given."""
    if ends:
        before = parse_time(ends[-1]["ts"])
        if parse_time(end["ts"]) <= before:
            end["ts"] = (before + timedelta(seconds=1)).isoformat(timespec="seconds")


def _set_day() -> None:
    """Move the photos that do not know their date to the chosen day."""
    day = st.session_state["w_batch_day"]
    for end in st.session_state["batch"]["ends"] if day else ():
        if not end["dated"]:
            end["ts"] = datetime.combine(day, parse_time(end["ts"]).timetz()).isoformat(timespec="seconds")


def _hints(batch: Dict[str, Any]) -> None:
    """What may be wrong with all photos together."""
    undated = [end for end in batch["ends"] if not end["dated"]]
    if undated:
        st.warning(tr("batch_undated", count=len(undated)))
        today = local_now().date()
        st.session_state["w_batch_day"] = min(parse_time(undated[0]["ts"]).date(), today)
        st.date_input(tr("batch_day"), key="w_batch_day", max_value=today, on_change=_set_day)
    for index, part in enumerate(batch["plan"] or [None]):
        ends = [end for end in batch["ends"] if end.get("seg") is part]
        _arrows_hint(ends, index if part else None, int((part or settings())["arrows"]))


def _arrows_hint(ends: List[Dict[str, Any]], index: int | None, arrows: int) -> None:
    """Most photos of one part show another number of arrows than expected."""
    counted = Counter(len(end["points"]) for end in ends if end["face_found"] and end["points"])
    usual, times = counted.most_common(1)[0] if counted else (arrows, 0)
    better = arrows_seen(ends)
    if better and better != arrows and arrows in (3, 6):
        usual, times = better, max(times, 2)
    elif usual == arrows or times < 3 or 2 * times < len(ends):
        return
    st.info(tr("batch_arrows", times=times, count=usual, arrows=arrows))
    st.button(tr("batch_arrows_set", count=usual), key=f"arrows_{index}", on_click=_set_arrows, args=(index, usual))


def _what(part: Dict[str, Any]) -> str:
    return tr("round_match") if part["round"] == "match" else tr(f"round_{part['round']}") if part["round"] else tr("round_free")


def _parts(batch: Dict[str, Any]) -> None:
    """The parts of the day, each with its photos; everything can be changed."""
    total = batch["total"]
    ranges = spans(batch["plan"], total)
    batch["sizes"] = [len(span) for span in ranges]
    if not batch["plan"]:
        if total > 1:
            st.button(tr("part_split"), type="tertiary", icon=":material/call_split:", on_click=_add_part)
        return
    st.markdown(f"**{tr('parts_title')}**  \n{tr('parts_help')}")
    options = ["|", *(f"{key}|{stage.distance_m}" for key, stages in ROUNDS.items() for stage in stages), "match|"]

    def option_name(option: str) -> str:
        key, _, distance = option.partition("|")
        text = tr(f"round_{key}") if key else tr("round_free")
        return f"{text}  {distance} m" if len(ROUNDS.get(key, ())) > 1 else text

    for index, (part, span) in enumerate(zip(batch["plan"], ranges)):
        rounds = "" if part["round"] in ("", "match") else part["distance_m"]
        title = plain(part["name"] or _what(part))
        span_text = (
            tr("part_empty") if not span else tr("part_one", number=span.stop) if len(span) == 1 else
            tr("part_span", first=span.start + 1, last=span.stop))
        about = tr("conditions", distance=part["distance_m"], face=face_name(part["target_face"]), arrows=part["arrows"])
        with st.popover(f"**{span_text}**  {title}  \n{about}", width="stretch"):
            def widget(kind: Any, field: str, label: str, value: Any, **more: Any) -> None:
                key = f"w_part_{index}_{field}"
                st.session_state[key] = value
                kind(label, key=key, on_change=_change, args=(index, field, key), **more)

            if index < len(ranges) - 1:
                key = f"w_part_{index}_count"
                st.session_state[key] = len(span)
                st.number_input(tr("part_count"), key=key, min_value=0, max_value=len(span) + len(ranges[index + 1]), step=1,
                                on_change=_count, args=(index, key))
            widget(st.selectbox, "what", tr("round"), f"{part['round']}|{rounds}", options=options,
                   format_func=names(options, option_name))
            widget(st.text_input, "name", tr("event_name"), part["name"] or "", max_chars=60, placeholder=current_event()["name"])
            widget(st.number_input, "distance_m", tr("distance"), part["distance_m"], min_value=NUMBER_LIMITS["distance_m"][0],
                   max_value=NUMBER_LIMITS["distance_m"][1], step=1)
            widget(st.selectbox, "target_face", tr("target_face"), part["target_face"], options=list(TARGET_FACES),
                   format_func=names(list(TARGET_FACES), face_name))
            widget(st.number_input, "arrows", tr("per_end"), part["arrows"], min_value=NUMBER_LIMITS["arrows"][0],
                   max_value=NUMBER_LIMITS["arrows"][1], step=1)
            if len(ranges) > 1:
                st.button(tr("part_remove"), key=f"part_remove_{index}", type="tertiary", on_click=_remove_part, args=(index,))
    if total > len(batch["plan"]):
        st.button(tr("part_add"), type="tertiary", icon=":material/call_split:", on_click=_add_part)


def _overview(batch: Dict[str, Any]) -> None:
    clear, doubtful = _split(batch)
    batch["doubtful"] = {end["id"]: why for end, why in doubtful}
    if batch["plan"]:
        with st.popover(plain(current_event()["name"]) or tr(f"kind_{current_event()['kind']}"),
                        icon=":material/tune:", width="stretch"):
            end_page.event_fields()
    else:
        end_page.conditions_menu()
    dates = sorted({end["ts"][:10] for end in batch["ends"]})
    if len(dates) > 1:
        st.info(tr("batch_dates", count=len(dates), dates=", ".join(dates)))
    if batch["failed"]:
        st.warning(tr("batch_failed", count=batch["failed"]))
    if batch["notice"]:
        st.caption(batch["notice"])
    _parts(batch)
    _hints(batch)
    st.markdown(tr("batch_help"))
    if clear:
        scores = [end_page.score_of(end) for end in clear]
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
    touched = [item for item in split_cards(st.session_state["log"]) if ids & {entry["id"] for entry in item.ends}]
    if not touched:
        _finish()
        st.rerun()
    st.success(tr("batch_saved", count=len(ids)))
    chosen = touched[-1]
    if len(touched) > 1:
        for item in touched:
            result = f"{item.total} / {10 * max(item.planned, item.arrows)}"
            if item.round == "match":
                state = duel(item.ends, item.bow)
                result = "–".join(map(str, state["score"])) + "  " + tr(
                    f"duel_{state['winner']}" if state["winner"] else "duel_fill" if state["missing"] else "duel_unfinished")
            st.markdown(f"{plain(card_page.long_title(item))}  \n**{result}**")
        titles = {item.id: card_page.long_title(item) for item in touched}
        picked = st.selectbox(tr("open_session"), list(titles)[::-1], format_func=titles.__getitem__)
        chosen = next(item for item in touched if item.id == picked)
    st.button(tr("batch_next"), type="primary", width="stretch", on_click=_finish)
    session.report(chosen, "batch")


def render() -> None:
    state, batch = st.session_state, st.session_state["batch"]
    if batch:  # a page that was open during an update
        batch.setdefault("plan", [])
    if state["end"]["confirmed"] or end_page.in_batch(state["end"]):
        end_page.render()
        return
    needed = max([int(settings()["arrows"]), *(int(part["arrows"]) for part in (batch or {}).get("plan") or ())])
    if batch and batch["ends"] and needed > max(READ_ARROWS, batch["arrows"]):
        # More arrows than the photos were read for: do it again for what is not saved yet.
        batch.update(arrows=needed, left=batch["left"] + len(batch["ends"]), ends=[], turn=new_id())
    if batch and batch["left"] and len(batch["ends"]) < MAX_AT_ONCE:
        _read(batch)
        return
    if batch and batch["ends"]:
        _plan(batch)
    if batch and batch["ends"]:
        _overview(batch)
    elif batch or state["batch_saved"]:
        state["batch"] = None
        settings()["batch"] = {}
        if state["batch_saved"]:
            _saved()
        else:
            end_page.render()
    else:
        end_page.render()
