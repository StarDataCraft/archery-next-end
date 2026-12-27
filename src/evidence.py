"""How much a handful of arrows can really tell you.

Six arrows are a small sample. A perfectly round, unchanged group routinely
looks "horizontal" or "20 % tighter" by chance, so every pattern the coach
reports has to clear a test that knows how many arrows it is based on.
"""
from __future__ import annotations

import math
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

Z_90 = 1.645  # two-sided 10 % level
OUTLIER_ALPHA = 0.05
MAX_POOLED_ENDS = 6


def _array(points: Any) -> np.ndarray:
    rows = []
    for point in points or []:
        try:
            x, y = (point["x"], point["y"]) if isinstance(point, dict) else point
            x, y = float(x), float(y)
        except (TypeError, ValueError, KeyError):
            continue
        if math.isfinite(x) and math.isfinite(y):
            rows.append((x, y))
    return np.asarray(rows, dtype=float).reshape(-1, 2)


def find_outlier(points: Any) -> Optional[Dict[str, float]]:
    """Return the one arrow that does not belong to the rest, if there is one.

    Deleted-residual test for a circular normal group. With the candidate left
    out, its squared distance follows a scaled F(2, 2(n-2)) distribution, which
    has a closed-form tail. The p-value is multiplied by n because the farthest
    arrow was picked after looking at all of them.
    """
    xy = _array(points)
    n = len(xy)
    if n < 5:
        return None
    best: Optional[Dict[str, float]] = None
    for index in range(n):
        core = np.delete(xy, index, axis=0)
        centre = core.mean(axis=0)
        dof = 2 * (n - 2)
        # 2 px of standard deviation is a floor for marking error in tiny groups.
        variance = max(float(((core - centre) ** 2).sum()) / dof, 4.0)
        distance = float(np.linalg.norm(xy[index] - centre))
        f_value = distance**2 / (2.0 * variance * (1.0 + 1.0 / (n - 1)))
        p_value = min(1.0, n * (1.0 + 2.0 * f_value / dof) ** (-dof / 2.0))
        if best is None or p_value < best["p_value"]:
            best = {"index": index, "distance": distance, "p_value": p_value}
    return best if best and best["p_value"] < OUTLIER_ALPHA else None


def _core(points: Any) -> np.ndarray:
    xy = _array(points)
    outlier = find_outlier(points)
    return np.delete(xy, int(outlier["index"]), axis=0) if outlier else xy


def group_axis(ends: Sequence[Any], z: float = Z_90) -> Dict[str, Any]:
    """Test whether groups are wider in one axis, pooling several ends.

    Each end keeps its own centre, so a sight change between ends does not
    inflate the spread. ``critical`` is the ratio that pure chance exceeds
    about once in ten tries (with the default ``z``); it falls as more arrows
    are pooled.
    """
    sum_x = sum_y = 0.0
    dof = used = 0
    for points in ends:
        core = _core(points)
        if len(core) < 2:
            continue
        deviation = core - core.mean(axis=0)
        sum_x += float((deviation[:, 0] ** 2).sum())
        sum_y += float((deviation[:, 1] ** 2).sum())
        dof += len(core) - 1
        used += 1
    result = {"axis": None, "suspected": None, "ratio": 1.0, "critical": None, "ends": used}
    if dof < 2 or max(sum_x, sum_y) <= 1e-9:
        return result
    ratio = math.sqrt(max(sum_x, sum_y) / max(min(sum_x, sum_y), 1e-9))
    critical = math.exp(z / math.sqrt(dof - 1))
    leaning = "horizontal" if sum_x > sum_y else "vertical"
    result.update(ratio=float(min(ratio, 99.0)), critical=float(critical))
    if ratio >= critical and ratio >= 1.25:
        result["axis"] = leaning
    elif ratio >= 1.4:
        result["suspected"] = leaning
    return result


def _pooled_sigma(ends: Iterable[Any]) -> tuple[float, int]:
    total = 0.0
    dof = 0
    for points in ends:
        xy = _array(points)
        if len(xy) < 2:
            continue
        total += float(((xy - xy.mean(axis=0)) ** 2).sum())
        dof += 2 * (len(xy) - 1)
    return (math.sqrt(total / dof), dof) if dof else (0.0, 0)


def compare_spread(after: Sequence[Any], before: Sequence[Any]) -> Dict[str, Any]:
    """Compare group size between two sets of ends.

    ``verdict`` is "none" without a baseline, otherwise "improving", "worse" or
    "unclear" when the difference is within what chance alone produces.
    """
    now, dof_now = _pooled_sigma(after)
    base, dof_base = _pooled_sigma(before)
    if not dof_now or not dof_base or now <= 1e-9 or base <= 1e-9:
        return {"verdict": "none", "change": 0.0, "needed": None}
    log_ratio = math.log(now / base)
    margin = Z_90 * math.sqrt(1.0 / (2 * dof_now) + 1.0 / (2 * dof_base))
    verdict = "unclear"
    if log_ratio <= -margin:
        verdict = "improving"
    elif log_ratio >= margin:
        verdict = "worse"
    return {
        "verdict": verdict,
        "change": math.exp(log_ratio) - 1.0,
        "needed": 1.0 - math.exp(-margin),
    }


def entry_points(entry: Any) -> List[Any]:
    """Points of a saved end, including logs written by the first version."""
    if not isinstance(entry, dict):
        return []
    if entry.get("points"):
        return list(entry["points"])
    details = (entry.get("scoring") or {}).get("details") or []
    return [d["pt"] for d in details if isinstance(d, dict) and isinstance(d.get("pt"), dict)]
