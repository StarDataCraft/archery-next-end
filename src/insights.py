"""What many saved ends show together: tendencies, not single ends.

An end is a small sample and ends shot on one day resemble each other. So the
unit of comparison is a day of practice as soon as there are enough days, and
a tendency is only reported when chance would rarely produce it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .coach import BOOK_CARDS, DIAGNOSIS_CANDIDATES, _entry_source_id, _suits_bow
from .evidence import OUTLIER_ALPHA, _core, entry_points, find_outlier, group_axis
from .i18n import t
from .storage import seen_cues
from .target_face import get_face

Z_95 = 1.96
MIN_ENDS = 3  # fewer ends say nothing about a tendency
MIN_DAYS = 3  # from here on, days are compared instead of ends
TWO_TESTS = 1.15  # wider margin when one finding rests on two tests
MIN_BIAS = 0.03  # of the target radius; smaller offsets do not matter
RECENT_DAYS = 5

# Two-sided 95 % points of Student's t.
_T95 = {1: 12.71, 2: 4.30, 3: 3.18, 4: 2.78, 5: 2.57, 6: 2.45, 7: 2.36, 8: 2.31, 9: 2.26, 10: 2.23,
        12: 2.18, 15: 2.13, 20: 2.09, 30: 2.04, 60: 2.00}


def _t95(dof: float) -> float:
    fitting = [value for limit, value in _T95.items() if limit <= max(1.0, dof)]
    return min(fitting)


@dataclass
class Day:
    """All ends shot on one date under the same conditions."""

    date: str
    ends: List[Dict[str, Any]] = field(default_factory=list)


@dataclass
class Finding:
    """``key`` names the question, ``state`` the answer, ``values`` the numbers."""

    key: str
    state: str
    values: Dict[str, Any] = field(default_factory=dict)

    @property
    def found(self) -> bool:
        return self.state not in {"unclear", "too_few"}


def conditions(entry: Dict[str, Any]) -> Tuple[int, str, str]:
    """Only ends shot under the same conditions are compared."""
    return entry["distance_m"], entry["target_face"], entry.get("bow") or "recurve"


def group_days(entries: Iterable[Dict[str, Any]]) -> List[Day]:
    days: Dict[str, Day] = {}
    for entry in entries:
        date = entry["ts"][:10]
        days.setdefault(date, Day(date)).ends.append(entry)
    return [days[date] for date in sorted(days)]


def split_days(days: Sequence[Day], recent: int) -> Tuple[List[Day], List[Day]]:
    """The latest days, and the days before to compare them with."""
    if len(days) > recent:
        start = len(days) - recent
        return list(days[start:]), list(days[max(0, start - 2 * recent):start])
    newer = len(days) // 2
    return (list(days[-newer:]), list(days[:-newer])) if newer else (list(days), [])


def _ends(days: Iterable[Day]) -> List[Dict[str, Any]]:
    return [entry for day in days for entry in day.ends]


def _by_unit(days: Sequence[Day], measure: Any, by_day: bool) -> np.ndarray:
    """One value per end, or one mean per day. ``None`` measurements drop out."""
    rows = []
    for day in days:
        values = [value for value in map(measure, day.ends) if value is not None]
        if values:
            rows.extend([float(np.mean(values, axis=0))] if by_day else values)
    return np.asarray(rows, dtype=float)


def _differs(after: np.ndarray, before: np.ndarray) -> Optional[Tuple[float, float]]:
    """Difference of the means and the margin that chance stays within (Welch)."""
    if len(after) < 2 or len(before) < 2:
        return None
    a, b = float(after.var(ddof=1)) / len(after), float(before.var(ddof=1)) / len(before)
    if a + b <= 1e-12:
        return None
    dof = (a + b) ** 2 / (a**2 / (len(after) - 1) + b**2 / (len(before) - 1))
    return float(after.mean() - before.mean()), _t95(dof) * math.sqrt(a + b)


def _off_zero(values: np.ndarray) -> Optional[Tuple[float, float]]:
    if len(values) < 3:
        return None
    return float(values.mean()), _t95(len(values) - 1) * float(values.std(ddof=1)) / math.sqrt(len(values))


def _average(entry: Dict[str, Any]) -> float:
    return float(entry["scoring"]["avg"])


def _radius(entry: Dict[str, Any]) -> Optional[float]:
    """Mean distance from the group centre, in cm."""
    xy = np.array([(p["x"], p["y"]) for p in entry_points(entry)], dtype=float).reshape(-1, 2)
    if len(xy) < 3:
        return None
    radius = float(np.linalg.norm(xy - xy.mean(axis=0), axis=1).mean())
    return max(radius, 1.0) * get_face(entry["target_face"]).cm_per_px


def _log_radius(entry: Dict[str, Any]) -> Optional[float]:
    radius = _radius(entry)
    return None if radius is None else math.log(radius)


def _centre(axis: int) -> Any:
    """Group centre in cm from the middle; right and up are positive."""

    def measure(entry: Dict[str, Any]) -> Optional[float]:
        core = _core(entry_points(entry))  # one stray arrow must not move the centre
        if len(core) < 3:
            return None
        mean = float(core[:, axis].mean()) - 450.0
        return mean * get_face(entry["target_face"]).cm_per_px * (1 if axis == 0 else -1)

    return measure


def _progress(recent: Sequence[Day], earlier: Sequence[Day]) -> Finding:
    """Latest days against the days before, with days as the unit.

    Ends of one day share the weather, the sight and the archer's form. Two
    unchanged days often look different, so three on each side are the minimum.
    """
    if not recent or not earlier:
        return Finding("progress", "too_few")
    values = {
        "days": len(recent), "days_before": len(earlier),
        "average": float(np.mean([_average(e) for e in _ends(recent)])),
        "average_before": float(np.mean([_average(e) for e in _ends(earlier)])),
    }
    if min(len(recent), len(earlier)) < MIN_DAYS:
        return Finding("progress", "too_few", values)
    size = _differs(_by_unit(recent, _log_radius, True), _by_unit(earlier, _log_radius, True))
    score = _differs(_by_unit(recent, _average, True), _by_unit(earlier, _average, True))
    if size:
        values.update(size_change=math.exp(size[0]) - 1, size_needed=1 - math.exp(-TWO_TESTS * size[1]))
    better = (score and score[0] >= TWO_TESTS * score[1]) or (size and size[0] <= -TWO_TESTS * size[1])
    worse = (score and -score[0] >= TWO_TESTS * score[1]) or (size and size[0] >= TWO_TESTS * size[1])
    if bool(better) == bool(worse):
        return Finding("progress", "unclear", values)
    return Finding("progress", "better" if better else "worse", values)


def _bias(days: Sequence[Day]) -> Finding:
    """Do group centres keep landing on the same side?

    ``day_only`` is a real offset on one or two days, which the sight or the
    wind of that day explains as well as the archer does.
    """
    ends = _ends(days)
    by_day = len(days) >= MIN_DAYS
    radius_cm = get_face(ends[-1]["target_face"]).diameter_cm / 2 if ends else 1.0
    found: Dict[str, float] = {}
    values: Dict[str, Any] = {"ends": len(ends), "days": len(days)}
    for axis, name in enumerate(("x", "y")):
        test = _off_zero(_by_unit(days, _centre(axis), by_day))
        if test is None:
            return Finding("bias", "too_few")
        mean, margin = test
        values[f"{name}_cm"] = mean
        if abs(mean) >= max(TWO_TESTS * margin, MIN_BIAS * radius_cm):
            found[name] = mean
    values["found"] = found
    if not found:
        return Finding("bias", "unclear", values)
    # The group on the same side as the overall centre, counted end by end.
    main = max(found, key=lambda name: abs(found[name]))
    sides = [c for c in map(_centre("xy".index(main)), ends) if c is not None]
    values["share"] = (sum(c * found[main] > 0 for c in sides), len(sides))
    return Finding("bias", "found" if by_day else "day_only", values)


def _shape(ends: Sequence[Dict[str, Any]]) -> Finding:
    axis = group_axis([entry_points(entry) for entry in ends], z=Z_95)
    if axis["critical"] is None or axis["ends"] < MIN_ENDS:
        return Finding("shape", "too_few")
    values = {"ratio": axis["ratio"], "critical": axis["critical"], "ends": axis["ends"]}
    return Finding("shape", axis["axis"] or "unclear", values)


def _fliers(ends: Sequence[Dict[str, Any]]) -> Finding:
    """Single arrows far from the rest, and whether they go one way."""
    tested, strays = 0, []
    for entry in ends:
        points = entry_points(entry)
        if len(points) < 5:
            continue
        tested += 1
        outlier = find_outlier(points)
        if outlier:
            xy = np.array([(p["x"], p["y"]) for p in points], dtype=float)
            index = int(outlier["index"])
            away = xy[index] - np.delete(xy, index, axis=0).mean(axis=0)
            strays.append(away / max(float(np.linalg.norm(away)), 1e-9))
    if tested < MIN_ENDS:
        return Finding("fliers", "too_few")
    count = len(strays)
    # An unchanged group is flagged with probability OUTLIER_ALPHA at most.
    chance = sum(
        math.comb(tested, k) * OUTLIER_ALPHA**k * (1 - OUTLIER_ALPHA) ** (tested - k) for k in range(count, tested + 1)
    )
    values: Dict[str, Any] = {"count": count, "ends": tested, "side": None}
    if count < 2 or chance >= 0.05:
        return Finding("fliers", "unclear", values)
    mean = np.mean(strays, axis=0)
    if count >= 3 and math.exp(-count * float(mean @ mean)) < 0.05:  # Rayleigh test
        values["side"] = (float(mean[0]), -float(mean[1]))
    return Finding("fliers", "found", values)


def _within_day(days: Sequence[Day]) -> Finding:
    """First against second half of a day: tiring, or slow to warm up."""
    long_days = [day for day in days if len(day.ends) >= 4]
    if not long_days:
        return Finding("within_day", "too_few")
    halves = [
        ([_average(e) for e in day.ends[: len(day.ends) // 2]], [_average(e) for e in day.ends[-(len(day.ends) // 2):]])
        for day in long_days
    ]
    if len(halves) >= MIN_DAYS:
        test = _off_zero(np.array([np.mean(late) - np.mean(early) for early, late in halves]))
    else:
        # Remove each day's level, so that only the change inside the day is left.
        level = [np.mean(early + late) for early, late in halves]
        early = np.array([v - m for (values, _), m in zip(halves, level) for v in values])
        late = np.array([v - m for (_, values), m in zip(halves, level) for v in values])
        test = _differs(late, early)
    if test is None:
        return Finding("within_day", "too_few")
    change, margin = test
    values = {"change": change, "days": len(long_days)}
    if abs(change) < max(margin, 0.2):
        return Finding("within_day", "unclear", values)
    return Finding("within_day", "fades" if change < 0 else "warms_up", values)


def cue_effects(entries: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Group size in the ends shot right after each piece of advice.

    The advice saved with one end is tried in the next one on the same day.
    """
    tried: Dict[str, List[float]] = {}
    everything = []
    for day in group_days(entries):
        for before, after in zip(day.ends, day.ends[1:]):
            size, cue = _log_radius(after), _entry_source_id(before)
            if size is None:
                continue
            everything.append((cue, size))
            if cue:
                tried.setdefault(cue, []).append(size)
    rows = []
    for cue, sizes in tried.items():
        others = np.array([size for other, size in everything if other != cue])
        if len(sizes) < MIN_ENDS or len(others) < MIN_ENDS:
            continue
        test = _differs(np.array(sizes), others)
        if test is None:
            continue
        change, margin = test
        verdict = "improving" if change <= -margin else "worse" if change >= margin else "unclear"
        rows.append({"cue": cue, "ends": len(sizes), "change": math.exp(change) - 1, "verdict": verdict})
    return sorted(rows, key=lambda row: row["change"])


def feelings(entries: Iterable[Dict[str, Any]]) -> List[Tuple[str, int]]:
    """What the archer reported more than once, most frequent first."""
    counts: Dict[str, int] = {}
    for entry in entries:
        report = entry.get("self_report") or "none"
        if report != "none":
            counts[report] = counts.get(report, 0) + 1
    return sorted(((key, count) for key, count in counts.items() if count > 1), key=lambda item: -item[1])


def by_conditions(entries: Iterable[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Average and group size for each distance, face and bow."""
    groups: Dict[Tuple[int, str, str], List[Dict[str, Any]]] = {}
    for entry in entries:
        groups.setdefault(conditions(entry), []).append(entry)
    rows = []
    for key, ends in sorted(groups.items()):
        sizes = [radius for radius in map(_radius, ends) if radius is not None]
        arrows = sum(entry["arrows_per_end"] for entry in ends)
        rows.append({
            "conditions": key,
            "ends": len(ends),
            "average": sum(entry["scoring"]["total"] for entry in ends) / max(1, arrows),
            "radius_cm": float(np.mean(sizes)) if sizes else None,
            # Size at the same distance, so that short and long ranges compare.
            "radius_per_10m": float(np.mean(sizes)) * 10 / key[0] if sizes else None,
        })
    return rows


def summary(entries: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Plain numbers of any set of ends."""
    scores = [score for entry in entries for score in entry["scoring"]["scores"]]
    sizes = [radius for radius in map(_radius, entries) if radius is not None]
    full = max((entry["arrows_per_end"] for entry in entries), default=0)
    best = max((entry for entry in entries if entry["arrows_per_end"] == full), key=lambda e: e["scoring"]["total"], default=None)
    return {
        "days": len({entry["ts"][:10] for entry in entries}),
        "ends": len(entries),
        "arrows": len(scores),
        "average": sum(scores) / max(1, len(scores)),
        "gold": sum(score >= 9 for score in scores) / max(1, len(scores)),
        "radius_cm": float(np.mean(sizes)) if sizes else None,
        "best": best["scoring"]["total"] if best else None,
        "best_of": full * 10,
    }


def _pattern(findings: Dict[str, Finding], ends: Sequence[Dict[str, Any]]) -> str:
    """The diagnosis whose book cards fit the tendencies best."""
    if findings["shape"].found:
        return findings["shape"].state
    if findings["fliers"].found:
        return "single_outlier"
    sizes = [radius for radius in map(_radius, ends) if radius is not None]
    if not sizes:
        return "reference"
    ratio = float(np.mean(sizes)) / (get_face(ends[-1]["target_face"]).diameter_cm / 2)
    if findings["bias"].found and ratio < 0.135:
        return "tight_offset"
    if ratio >= 0.135:
        return "loose"
    return "protect" if ratio <= 0.085 else "reference"


def analyze_history(entries: Sequence[Dict[str, Any]], recent_days: int = RECENT_DAYS) -> Dict[str, Any]:
    """Everything the history page and the coach need, for one set of conditions."""
    days = group_days(entries)
    recent, earlier = split_days(days, recent_days)
    # With few days, the tendencies use all of them; only progress needs a split.
    return _analyze(recent if len(days) > recent_days else days, recent, earlier, entries)


def analyze_period(entries: Sequence[Dict[str, Any]], before: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """The same for one week, month or year, compared with the one before."""
    days = group_days(entries)
    result = _analyze(days, days, group_days(before), entries)
    result["findings"]["progress"].values["period"] = True
    return result


def _analyze(
    window: List[Day], recent: List[Day], earlier: List[Day], entries: Sequence[Dict[str, Any]]
) -> Dict[str, Any]:
    ends = _ends(window)
    findings = {
        finding.key: finding
        for finding in (_progress(recent, earlier), _bias(window), _shape(ends), _fliers(ends), _within_day(window))
    }
    effects = cue_effects(seen_cues(list(entries)))
    bow = conditions(entries[-1])[2] if entries else "recurve"
    pattern = _pattern(findings, ends) if ends else "reference"
    cards = [card for card in DIAGNOSIS_CANDIDATES[pattern] if _suits_bow(card, bow)]
    verdicts = {row["cue"]: row["verdict"] for row in effects}
    # Stay with what has worked, and do not repeat what has not.
    cards.sort(key=lambda card: {"improving": 0, "worse": 2}.get(verdicts.get(card, ""), 1))
    return {
        "days": len(window),
        "ends": len(ends),
        "arrows": sum(entry["arrows_per_end"] for entry in ends),
        "from": window[0].date if window else None,
        "to": window[-1].date if window else None,
        "entries": ends,
        "findings": findings,
        "cues": effects,
        "feelings": feelings(ends),
        "pattern": pattern,
        "topics": [card for card in cards if card in BOOK_CARDS],
    }


def side_text(right: float, up: float, lang: str, least: float = 0.0) -> str:
    """A direction in words; components up to ``least`` are left out."""
    words = []
    if abs(right) > least:
        words.append(t("dir_right" if right > 0 else "dir_left", lang))
    if abs(up) > least:
        words.append(t("dir_up" if up > 0 else "dir_down", lang))
    return (" and " if lang == "en" else "").join(words)


def describe(finding: Finding, lang: str) -> Tuple[str, str]:
    """Headline and evidence of a tendency that was found."""
    v, key = finding.values, f"ins_{finding.key}_{finding.state}"
    if finding.key == "progress":
        detail = t("ins_progress_detail_period" if v.get("period") else "ins_progress_detail", lang, days=v["days"], average=f"{v['average']:.2f}",
                   days_before=v["days_before"], average_before=f"{v['average_before']:.2f}")
        change = v.get("size_change")
        if change is not None:
            detail += t("ins_size_smaller" if change < 0 else "ins_size_larger", lang, percent=f"{abs(change) * 100:.0f}")
        return t(key, lang), detail
    if finding.key == "bias":
        right, up = v["found"].get("x", 0.0), v["found"].get("y", 0.0)
        size = f"{math.hypot(right, up):.1f}"
        same, total = v["share"]
        return (t(key, lang, side=side_text(right, up, lang)),
                t(f"{key}_detail", lang, size=size, same=same, total=total, days=v["days"]))
    if finding.key == "course":
        detail = t("ins_course_detail", lang, ends=v["ends"], first=f"{v['first']:.2f}", last=f"{v['last']:.2f}")
        change = v.get("size_change")
        if change is not None:
            detail += t("ins_course_smaller" if change < 0 else "ins_course_larger", lang, percent=f"{abs(change) * 100:.0f}")
        return t(key, lang), detail
    if finding.key == "centres":
        if finding.state == "jumps":
            return t(key, lang), t(f"{key}_detail", lang, size=f"{v['apart_cm']:.1f}")
        right, up = v["moved"].get("x", 0.0), v["moved"].get("y", 0.0)
        return (t(key, lang, side=side_text(right, up, lang)),
                t(f"{key}_detail", lang, size=f"{math.hypot(right, up):.1f}"))
    if finding.key == "usual":
        if finding.state == "too_few":
            return t(key, lang), t(f"{key}_detail", lang, sessions=v["sessions"])
        return t(key, lang), t("ins_usual_detail", lang, sessions=v["sessions"], mean=f"{v['mean']:.2f}",
                               low=f"{v['low']:.2f}", high=f"{v['high']:.2f}")
    if finding.key == "gap":
        if finding.state == "too_few":
            return t(key, lang), t(f"{key}_detail", lang, matches=v["matches"], practices=v["practices"])
        return t(key, lang), t("ins_gap_detail", lang, matches=v["matches"], match=f"{v['match']:.2f}",
                               practices=v["practices"], practice=f"{v['practice']:.2f}")
    if finding.key == "shape":
        return t(key, lang), t(f"{key}_detail", lang, ratio=f"{v['ratio']:.2f}", chance=f"{v['critical']:.2f}")
    if finding.key == "fliers":
        detail = t("ins_fliers_detail", lang, count=v["count"], ends=v["ends"])
        if v["side"]:
            detail += t("ins_fliers_side", lang, side=side_text(*v["side"], lang, least=0.35))
        return t(key, lang), detail
    return t(key, lang), t(f"{key}_detail", lang, change=f"{abs(v['change']):.2f}", days=v["days"])
