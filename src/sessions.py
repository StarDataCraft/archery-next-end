"""One practice or one match: its score sheet, and where its points went.

Ends shot on one date under the same conditions, of the same kind and with the
same name belong together. Nothing extra is stored: each end carries the kind
and the name, so renaming a session is changing its ends.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

from .evidence import _core, entry_points, find_outlier
from .insights import (
    MIN_BIAS,
    TWO_TESTS,
    Finding,
    _average,
    _centre,
    _differs,
    _log_radius,
    _t95,
    analyze_period,
    conditions,
)
from .scoring import DEFAULT_SHAFT_MM, score_point
from .target_face import get_face

KINDS = ("practice", "match")
MIN_TREND_ENDS = 6  # fewer ends cannot show a change during the session
MIN_CENTRE_ENDS = 4
MIN_USUAL = 4  # earlier practices needed to say what is usual
MAX_USUAL = 10
MIN_USUAL_ENDS = 3  # a practice of one or two ends says little about the level
CENTRE_ALPHA = 0.01
DRIFT = 1.4  # wider margin: two axes, looked at after every session


@dataclass
class Session:
    key: Tuple[Any, ...]
    ends: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        """The first end's id: it survives renaming."""
        return self.ends[0]["id"]

    @property
    def date(self) -> str:
        return self.key[0]

    @property
    def kind(self) -> str:
        return self.key[4]

    @property
    def name(self) -> str:
        return self.key[5]

    @property
    def total(self) -> int:
        return sum(entry["scoring"]["total"] for entry in self.ends)

    @property
    def arrows(self) -> int:
        return sum(entry["arrows_per_end"] for entry in self.ends)

    @property
    def average(self) -> float:
        return self.total / max(1, self.arrows)


def session_key(entry: Dict[str, Any]) -> Tuple[Any, ...]:
    return (entry["ts"][:10], *conditions(entry), entry.get("kind") or "practice", entry.get("event") or "")


def split_sessions(entries: Iterable[Dict[str, Any]]) -> List[Session]:
    """Sessions in the order in which they began; ``entries`` are in time order."""
    found: Dict[Tuple[Any, ...], Session] = {}
    for entry in entries:
        key = session_key(entry)
        found.setdefault(key, Session(key)).ends.append(entry)
    return list(found.values())


def score_sheet(session: Session) -> List[Dict[str, Any]]:
    """One row per end as on paper: arrows from high to low, sum, running sum."""
    rows, running = [], 0
    rank = {"X": 11, "M": 0}
    for number, entry in enumerate(session.ends, 1):
        running += entry["scoring"]["total"]
        labels = sorted(entry["scoring"]["labels"], key=lambda label: -(rank[label] if label in rank else int(label)))
        rows.append({"id": entry["id"], "number": number, "labels": labels, "total": entry["scoring"]["total"], "running": running})
    return rows


def counts(session: Session) -> Dict[str, int]:
    labels = [label for entry in session.ends for label in entry["scoring"]["labels"]]
    return {"tens": sum(label in {"X", "10"} for label in labels), "x": labels.count("X"), "misses": labels.count("M")}


# ---- what happened during the session


def _slope(values: Sequence[Optional[float]]) -> Optional[Tuple[float, float]]:
    """Change from the first to the last end on a straight line, with its margin."""
    rows = [(index, value) for index, value in enumerate(values) if value is not None]
    if len(rows) < MIN_TREND_ENDS:
        return None
    x, y = np.asarray(rows, dtype=float).T
    x = (x - x.mean()) / max(1, len(values) - 1)
    spread = float(x @ x)
    slope = float(x @ y) / spread
    rest = y - y.mean() - slope * x
    return slope, _t95(len(rows) - 2) * math.sqrt(float(rest @ rest) / (len(rows) - 2) / spread)


def _course(ends: Sequence[Dict[str, Any]]) -> Finding:
    """Did scores or group size change from the first end to the last?"""
    score = _slope([_average(entry) for entry in ends])
    if score is None:
        return Finding("course", "too_few")
    size = _slope([_log_radius(entry) for entry in ends])
    half = len(ends) // 2
    values = {
        "first": float(np.mean([_average(entry) for entry in ends[:half]])),
        "last": float(np.mean([_average(entry) for entry in ends[-half:]])),
        "ends": half, "size_change": math.exp(size[0]) - 1 if size else None,
    }
    worse = -score[0] >= TWO_TESTS * score[1] > 0 or (size and size[0] >= TWO_TESTS * size[1] > 0)
    better = score[0] >= TWO_TESTS * score[1] > 0 or (size and -size[0] >= TWO_TESTS * size[1] > 0)
    if bool(better) == bool(worse):
        return Finding("course", "unclear", values)
    return Finding("course", "better" if better else "worse", values)


def _f_tail(value: float, a: int, b: int) -> float:
    """P(F > value) for F(2a, 2b); with even degrees of freedom a finite sum."""
    x = a * value / (a * value + b)
    if x >= 1:
        return 0.0
    n = a + b - 1
    log = [math.lgamma(n + 1) - math.lgamma(j + 1) - math.lgamma(n - j + 1) + (j * math.log(x) if j else 0.0)
           + (n - j) * math.log1p(-x) for j in range(a)] if x > 0 else [0.0]
    return min(1.0, sum(map(math.exp, log)))


def _centres(ends: Sequence[Dict[str, Any]]) -> Finding:
    """Did the group itself move, slowly (drift) or from end to end (jumps)?

    Six arrows never have their centre in the same place twice. ``jumps``
    needs centres that lie further apart than the size of the groups explains.
    """
    groups = [core for core in (_core(entry_points(entry)) for entry in ends) if len(core) >= 3]
    if len(groups) < MIN_CENTRE_ENDS:
        return Finding("centres", "too_few")
    face = get_face(ends[-1]["target_face"])
    px, least = face.cm_per_px, MIN_BIAS * face.diameter_cm / 2
    moved = {}
    for axis, name in enumerate("xy"):
        slope = _slope([_centre(axis)(entry) for entry in ends])
        if slope and abs(slope[0]) >= max(DRIFT * slope[1], 2 * least):
            moved[name] = slope[0]
    if moved:
        return Finding("centres", "drift", {"moved": moved})
    sizes = np.array([len(group) for group in groups])
    total = np.concatenate(groups).mean(axis=0)
    between = sum(len(group) * float(((group.mean(axis=0) - total) ** 2).sum()) for group in groups) / (2 * (len(groups) - 1))
    dof = int(sizes.sum()) - len(groups)
    within = sum(float(((group - group.mean(axis=0)) ** 2).sum()) for group in groups) / (2 * dof)
    apart = math.sqrt(max(0.0, between - within) / float(sizes.mean())) * px
    values = {"apart_cm": apart}
    if within <= 1e-9 or apart < least or _f_tail(between / within, len(groups) - 1, dof) > CENTRE_ALPHA:
        return Finding("centres", "unclear", values)
    return Finding("centres", "jumps", values)


# ---- where the points went


def lost_points(ends: Sequence[Dict[str, Any]], bias: Finding, shaft_mm: float = DEFAULT_SHAFT_MM) -> Dict[str, int]:
    """Splits the points missing to a perfect score; the parts add up exactly.

    misses   10 for each arrow off the target
    fliers   what single stray arrows cost against the rest of their end
    centre   what the same groups would have gained around the middle; only
             counted when the offset is more than chance
    spread   everything else: the size of the groups
    """
    face = get_face(ends[-1]["target_face"])
    lost = sum(10 * entry["arrows_per_end"] - entry["scoring"]["total"] for entry in ends)
    misses = fliers = centre = 0.0
    found = bias.values.get("found", {}) if bias.found else {}
    dx, dy = found.get("x", 0.0) / face.cm_per_px, -found.get("y", 0.0) / face.cm_per_px
    for entry in ends:
        points = entry_points(entry)
        misses += 10 * min(entry["scoring"]["misses"], entry["arrows_per_end"])
        if not points:
            continue
        scores = [score_point(p["x"], p["y"], face, shaft_mm)["score"] for p in points]
        outlier = find_outlier(points)
        stray = int(outlier["index"]) if outlier else None
        if stray is not None:
            rest = [score for index, score in enumerate(scores) if index != stray]
            fliers += max(0.0, sum(rest) / len(rest) - scores[stray])
        if found:
            centre += sum(score_point(p["x"] - dx, p["y"] - dy, face, shaft_mm)["score"] - scores[index]
                          for index, p in enumerate(points) if index != stray)
    parts = {"misses": int(min(misses, lost))}
    for name, value in (("fliers", fliers), ("centre", centre)):
        parts[name] = max(0, min(round(value), lost - sum(parts.values())))
    parts["spread"] = lost - sum(parts.values())
    return {"lost": lost, **parts}


# ---- against other sessions


def _level(sessions: Iterable[Session]) -> np.ndarray:
    return np.array([session.average for session in sessions if len(session.ends) >= MIN_USUAL_ENDS], dtype=float)


def _usual(session: Session, before: Sequence[Session]) -> Finding:
    """Is this score outside the range in which practices usually fall?"""
    level = _level(item for item in before if item.kind == "practice")[-MAX_USUAL:]
    if len(level) < MIN_USUAL or len(session.ends) < MIN_USUAL_ENDS:
        return Finding("usual", "too_few", {"sessions": len(level)})
    mean, margin = float(level.mean()), _t95(len(level) - 1) * float(level.std(ddof=1)) * math.sqrt(1 + 1 / len(level))
    values = {"sessions": len(level), "mean": mean, "low": max(0.0, mean - margin), "high": min(10.0, mean + margin), "average": session.average}
    if abs(session.average - mean) <= max(margin, 0.05):
        return Finding("usual", "unclear", values)
    return Finding("usual", "above" if session.average > mean else "below", values)


def match_gap(sessions: Sequence[Session]) -> Finding:
    """Matches against practices under the same conditions."""
    match, practice = (_level(item for item in sessions if item.kind == kind)[-MAX_USUAL:] for kind in ("match", "practice"))
    values = {"matches": len(match), "practices": len(practice)}
    if min(len(match), len(practice)) < 3:
        return Finding("gap", "too_few", values)
    values.update(match=float(match.mean()), practice=float(practice.mean()))
    test = _differs(match, practice)
    if test is None or abs(test[0]) < test[1]:
        return Finding("gap", "unclear", values)
    return Finding("gap", "higher" if test[0] > 0 else "lower", values)


def analyze_session(session: Session, log: Sequence[Dict[str, Any]], shaft_mm: float = DEFAULT_SHAFT_MM) -> Dict[str, Any]:
    """Everything one session shows; ``log`` is the whole history."""
    same = [item for item in split_sessions(log) if item.key[1:4] == session.key[1:4]]
    before = [item for item in same if item.date < session.date]
    history = analyze_period(session.ends, [])
    findings = {"course": _course(session.ends), "centres": _centres(session.ends),
                **{name: history["findings"][name] for name in ("bias", "shape", "fliers")}}
    history["findings"] = findings
    return {
        **history,
        "session": session,
        "lost": lost_points(session.ends, findings["bias"], shaft_mm),
        "usual": _usual(session, before),
        "gap": match_gap([item for item in same if item.date <= session.date]),
    }
