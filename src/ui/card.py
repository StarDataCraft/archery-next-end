"""The score card: the whole day on one sheet, also as a picture to keep or send."""
from __future__ import annotations

import html
import re
from typing import Any, Dict, List

import streamlit as st

from ..components import score_card
from ..rounds import ROUNDS, SETS, SHORT_M, Card, best_before, changed, duel, sheet, split_cards, tally
from ..state import local_now
from ..storage import change_end
from ..target_face import RING_FILL
from .common import face_name, names, tr

WIDTH = 720
EDGE = 28
INK, SOFT, LINE = "#16242D", "#52646F", "#D5DCE0"
NEW = "#0B6A9E"
LATEST = 3  # ends on the short board while shooting
SANS = "-apple-system,'Hiragino Sans','PingFang SC','Noto Sans CJK SC','Noto Sans CJK JP','Yu Gothic',Roboto,sans-serif"


def title(card: Card) -> str:
    """What was shot: its name, else the round, else practice or match. Plain text."""
    text = card.name or (tr(f"round_{card.round}") if card.round else tr(f"kind_{card.kind}"))
    return f"{text} ({card.number})" if card.number > 1 else text


def long_title(card: Card) -> str:
    """Also the round, where several cards have the same name."""
    text = title(card)
    if card.name and card.round and card.round != "match":
        text += "  " + tr(f"round_{card.round}")
    return f"{card.date}  {text}"


# ---- drawing


def _wide(text: str) -> float:
    """Rough width in ems: enough to keep a long name off the total."""
    return sum(1.0 if ord(char) > 0x2E7F else 0.56 for char in text)


def _fit(text: str, size: int, width: float) -> str:
    if _wide(text) * size <= width:
        return text
    while text and _wide(text + "…") * size > width:
        text = text[:-1]
    return text + "…"


def _text(x: float, y: float, text: Any, size: int, *, bold: bool = False, colour: str = INK, anchor: str = "start") -> str:
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" font-weight="{700 if bold else 400}" fill="{colour}" '
            f'text-anchor="{anchor}">{html.escape(str(text))}</text>')


def _line(y: float, colour: str = LINE, width: float = 1) -> str:
    return f'<line x1="{EDGE}" x2="{WIDTH - EDGE}" y1="{y:.1f}" y2="{y:.1f}" stroke="{colour}" stroke-width="{width}"/>'


def _box(x: float, y: float, width: float, height: float, label: str | None) -> str:
    """One arrow; ``None`` is an arrow still to be shot."""
    if label is None:
        return f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" fill="none" stroke="{LINE}"/>'
    score = 10 if label == "X" else 0 if label == "M" else int(label)
    ink = INK if score in (0, 1, 2, 9, 10) else "#FFFFFF"
    return (f'<rect x="{x:.1f}" y="{y:.1f}" width="{width:.1f}" height="{height}" fill="{RING_FILL.get(score, "#EEF2F4")}" '
            f'stroke="{INK}"/>' + _text(x + width / 2, y + height * 0.7, label, 24 if width > 34 else 17, bold=True, colour=ink,
                                        anchor="middle"))


def _part(
    ends: List[Dict[str, Any]], planned: int, per_end: int, start: int, block: int, y: float, versus: Dict[str, Any] | None,
    short: bool, new: str,
) -> tuple[List[str], float]:
    """The rows of one distance; of the latest ends only when ``short``. ``new`` marks one of them."""
    rows = sheet(ends, start)
    slots = max([per_end, *(len(row["labels"]) for row in rows)])
    right = WIDTH - EDGE
    left, box = EDGE + 40, min(92.0, (right - 178 - EDGE - 40) / slots)
    height, out = 42, []
    heads = (tr("card_both"), tr("card_sets" if versus["sets"] else "sheet_running")) if versus else (
        tr("sheet_sum"), tr("sheet_running"))
    out.append(_text(right - 92, y + 16, heads[0], 18, colour=SOFT, anchor="end"))
    out.append(_text(right, y + 16, heads[1], 18, colour=SOFT, anchor="end"))
    sides = {row["id"]: row for row in versus["rows"]} if versus else {}
    y += 26
    shot = marked = sum_ = 0
    several = max(planned, sum(len(row["labels"]) for row in rows)) > block
    for row in rows:
        if short and row["number"] <= len(rows) - LATEST:
            shot += len(row["labels"])
            continue
        if row["id"] == new:
            out.append(f'<rect x="{EDGE - 14}" y="{y + 4:.1f}" width="6" height="{height - 8}" rx="3" fill="{NEW}"/>')
        out.append(_text(EDGE, y + 29, f'{row["number"]}{"*" if row["called"] else ""}', 20, colour=SOFT))
        labels = row["labels"] + ([None] * (per_end - len(row["labels"])) if planned else [])
        out += [_box(left + index * box, y, box, height, label) for index, label in enumerate(labels)]
        side = sides.get(row["id"])
        both = f'{row["total"]}–{"?" if side["opp"] is None else side["opp"]}' if side else row["total"]
        after = "–".join(map(str, side["score"])) if side else row["running"]
        out.append(_text(right - 92, y + 30, both, 24, anchor="end"))
        out.append(_text(right, y + 30, after, 24, bold=True, anchor="end"))
        y += height
        shot, sum_ = shot + len(row["labels"]), sum_ + row["total"]
        if several and not short and shot // block > marked:  # the subtotal of a half, as on paper
            marked = shot // block
            out.append(_text(left, y + 25, tr("card_half", first=(marked - 1) * block + 1, last=shot), 19, colour=SOFT))
            out.append(_text(right - 92, y + 26, sum_, 22, bold=True, anchor="end"))
            out.append(_line(y + 36, INK))
            y, sum_ = y + 46, 0
    left_over = 0 if short else max(0, -(-(planned - shot) // per_end))
    for number in range(len(rows) + 1, len(rows) + 1 + left_over):
        out.append(_text(EDGE, y + 29, number, 20, colour=LINE))
        out += [_box(left + index * box, y, box, height, None) for index in range(per_end)]
        y += height
    return out, y


def card_svg(card: Card, short: bool = False, new: str = "") -> str:
    """Drawn as one picture, so that what is sent looks like what is on the page.

    ``short`` is the board while shooting: the total and the latest ends.
    """
    out: List[str] = []
    most = 10 * max(card.planned, card.arrows)
    versus = duel(card.ends, card.bow) if card.round == "match" else None
    total, below = str(card.total), f"/ {most}"
    if versus:
        total = "–".join(map(str, versus["score"]))
        below = tr(f"duel_{versus['winner']}") if versus["winner"] else tr("card_points", total=card.total)
    room = WIDTH - 2 * EDGE - 210
    out.append(_text(EDGE, 58, _fit(title(card), 32, room), 32, bold=True))
    about = [card.date]
    if card.name and card.round:
        about.append(tr(f"round_{card.round}"))
    out.append(_text(EDGE, 90, _fit("  ".join(about), 20, room), 20, colour=SOFT))
    bow = tr(f"bow_{card.bow}")
    out.append(_text(EDGE, 118, _fit(bow, 20, room), 20, colour=SOFT))
    out.append(_text(WIDTH - EDGE, 76, total, 62, bold=True, anchor="end"))
    out.append(_text(WIDTH - EDGE, 112, below, 24, colour=SOFT, anchor="end"))
    y = 140.0
    out.append(_line(y, INK, 2))
    y += 12
    running = 0
    for stage, ends in card.parts:
        distance = stage.distance_m if stage else ends[0]["distance_m"]
        face = ends[0]["target_face"] if ends else stage.face
        subtotal = sum(entry["scoring"]["total"] for entry in ends)
        planned = stage.arrows if stage else 0
        shot = sum(entry["arrows_per_end"] for entry in ends)
        if short and card.ends[-1] not in ends:
            running += subtotal
            continue
        y += 24
        out.append(_text(EDGE, y, tr("history_face", distance=distance, face=face_name(face)), 22, bold=True))
        if len(card.parts) > 1:
            out.append(_text(WIDTH - EDGE, y, f"{subtotal} / {10 * max(planned, shot)}", 22, bold=True, anchor="end"))
        y += 14
        # Six arrows may also be shot as two ends of three, whatever the round suggests.
        per_end = max((entry["arrows_per_end"] for entry in ends), default=stage.per_end if stage else 0)
        drawn, y = _part(ends, planned, per_end, running, 30 if distance <= SHORT_M else 36, y, versus, short, new)
        out += drawn
        running += subtotal
        y += 14
    if not short:
        out.append(_line(y, INK, 2))
        y = _foot(card, out, y)
    height = round(y + 10)
    label = f"{title(card)}, {card.date}, {card.total} / {most}. " + " ".join(
        f'{row["number"]}: {" ".join(row["labels"])} = {row["total"]}.' for row in sheet(card.ends))
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {WIDTH} {height}" width="{WIDTH}" height="{height}" role="img" '
            f'aria-label="{html.escape(label, quote=True)}" font-family="{SANS}" style="font-variant-numeric:tabular-nums">'
            f'<rect width="{WIDTH}" height="{height}" fill="#FFFFFF"/>{"".join(out)}</svg>')


def _foot(card: Card, out: List[str], y: float) -> float:
    """Tens, X or nines, misses and the average below the rows."""
    number = tally(card.ends)
    short = all(entry["distance_m"] <= SHORT_M for entry in card.ends)
    foot = [(tr("card_tens_short" if short else "card_tens"), number["tens"]), (tr("card_nines"), number["nines"]) if short else (tr("card_x"), number["x"]),
            (tr("card_misses"), number["misses"]), (tr("arrow_average"), f"{card.average:.2f}")]
    step = (WIDTH - 2 * EDGE) / len(foot)
    for index, (label, value) in enumerate(foot):
        out.append(_text(EDGE + index * step, y + 32, label, 18, colour=SOFT))
        out.append(_text(EDGE + index * step, y + 64, value, 28, bold=True))
    y += 84
    if any(map(changed, card.ends)):
        out.append(_text(EDGE, y + 12, _fit(tr("card_called"), 17, WIDTH - 2 * EDGE), 17, colour=SOFT))
        y += 26
    return y


# ---- on the page


def show(card: Card, place: str, new: str = "") -> None:
    name = re.sub(r"[^\w\-]+", "_", f"{card.date}_{title(card)}").strip("_")
    score_card(place=place, svg=card_svg(card, new=new), name=name, labels={"save": tr("card_save"), "failed": tr("card_failed")})


def board(card: Card, place: str, new: str = "") -> None:
    """The score while shooting: the latest ends, and the whole card one tap away."""
    if len(card.ends) <= LATEST and not card.planned:
        show(card, place, new)
        return
    score_card(place=f"{place}_board", svg=card_svg(card, short=True, new=new), name="", labels={"save": "", "failed": ""})
    with st.expander(tr("card_title")):
        show(card, place, new)


def progress(card: Card | None, round_key: str) -> str:
    """One line on how far the round is and where it is heading."""
    if not card:
        planned = sum(stage.arrows for stage in ROUNDS.get(round_key, ()))
        return tr("card_start", planned=planned) if planned else ""
    if card.round == "match":
        return ""
    if not card.planned:
        return tr("card_so_far", ends=len(card.ends), arrows=card.arrows, total=card.total, average=f"{card.average:.2f}")
    if card.complete:
        return tr("card_done", total=card.total, best=10 * card.planned)
    return tr("card_progress", arrows=card.arrows, planned=card.planned, total=card.total,
              expected=round(card.average * card.planned))


def standing(card: Card) -> None:
    """A complete round next to the best one before it."""
    if not card.complete:
        return
    best = best_before(split_cards(st.session_state["log"]), card)
    if best is None:
        st.markdown(tr("card_first"))
    elif card.total > best:
        st.markdown(f"**{tr('card_record')}**  \n{tr('card_record_more', more=card.total - best, best=best)}")
    else:
        st.markdown(tr("card_no_record", best=best))


# ---- one against one


def _set_opponent(entry_id: str, key: str) -> None:
    st.session_state["log"] = change_end(st.session_state["log"], entry_id, local_now(), opp=st.session_state[key])


def _set_shoot_off(entry_id: str, key: str) -> None:
    st.session_state["log"] = change_end(st.session_state["log"], entry_id, local_now(), so=st.session_state[key])


def match(card: Card, place: str) -> None:
    """Both sides end by end, with the opponent's totals to fill in."""
    state = duel(card.ends, card.bow)
    mine, theirs = state["score"]
    st.subheader(tr("duel_title", mine=mine, theirs=theirs), anchor=False)
    if state["winner"]:
        result = tr(f"duel_{state['winner']}")
        st.markdown(f"**{result}**")
    elif state["missing"]:
        st.caption(tr("duel_missing"))
    elif not state["shoot_off"]:
        st.caption(tr("duel_open_sets" if state["sets"] else "duel_open_total", left=SETS - len(state["rows"])))
    for row in state["rows"]:
        points = row["points"]
        line = tr("duel_row", number=row["number"], me=row["me"])
        if points and state["sets"]:
            line += "  " + tr("duel_points", mine=points[0], theirs=points[1])
        elif points:
            line += "  " + tr("duel_total", mine=row["score"][0], theirs=row["score"][1])
        key = f"w_opp_{place}_{row['id']}"
        st.session_state[key] = row["opp"]
        st.number_input(line, key=key, min_value=0, max_value=60, step=1, placeholder=tr("duel_opponent"),
                        on_change=_set_opponent, args=(row["id"], key))
    if state["shoot_off"]:
        last = state["rows"][-1]["id"]
        key = f"w_so_{place}_{last}"
        st.session_state[key] = state["winner"]
        st.segmented_control(tr("duel_shoot_off"), ("win", "loss"), key=key, on_change=_set_shoot_off, args=(last, key),
                             format_func=names(("win", "loss"), lambda value: tr(f"duel_{value}")), width="stretch")
        st.caption(tr("duel_shoot_off_help"))
