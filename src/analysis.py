"""One end, from confirmed points to score, metrics and advice. No UI code."""
from __future__ import annotations

from typing import Any, Dict, List, Optional

from .coach import CoachConfig, CoachRAG, _comparable_log
from .evidence import MAX_POOLED_ENDS, entry_points, group_axis
from .metrics import compute_metrics
from .rules import next_end_advice
from .scoring import DEFAULT_SHAFT_MM, score_end
from .target_face import CANON_CENTER, CANON_OUTER, get_face

MIN_HITS_FOR_COACHING = 3
DEFAULT_SIGHT_CM = 85


def sight_correction(metrics: Dict[str, Any], face_key: str, distance_m: float, sight_cm: float) -> Dict[str, float]:
    """Offset of the group in cm, and the matching sight-pin travel in mm.

    Positive x is right and positive y is up. The pin follows the arrows, and
    by similar triangles travels offset * (eye-to-pin / distance).
    """
    face = get_face(face_key)
    dx_cm = metrics["offset"]["dx"] * face.cm_per_px
    dy_cm = -metrics["offset"]["dy"] * face.cm_per_px
    scale = 10.0 * float(sight_cm) / (100.0 * max(1.0, float(distance_m)))
    return {"dx_cm": dx_cm, "dy_cm": dy_cm, "pin_x_mm": dx_cm * scale, "pin_y_mm": dy_cm * scale}


def analyze_end(
    points: List[Dict[str, float]],
    *,
    face_key: str,
    distance_m: float,
    lang: str = "en",
    misses: int = 0,
    shaft_mm: float = DEFAULT_SHAFT_MM,
    sight_cm: float = DEFAULT_SIGHT_CM,
    handedness: str = "right",
    profile: Optional[Dict[str, Any]] = None,
    coach_mode: str = "book",
    self_report: str = "none",
    quality: Optional[Dict[str, Any]] = None,
    log: Optional[List[Dict[str, Any]]] = None,
    scoring: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    face = get_face(face_key)
    profile = profile or {}
    xy = [(float(p["x"]), float(p["y"])) for p in points]
    metrics = compute_metrics(points, center=CANON_CENTER, outer_radius_px=CANON_OUTER)
    metrics["spread_cm"] = metrics["spread"] * face.cm_per_px

    bow = str(profile.get("bow", "recurve"))
    scoring = scoring or score_end(xy, face, shaft_mm=shaft_mm, misses=misses, bow=bow)
    context = {"distance_m": distance_m, "target_face": face.key, "bow": bow}
    recent = _comparable_log(log or [], context)[-(MAX_POOLED_ENDS - 1):]
    metrics["axis"] = group_axis([points] + [entry_points(entry) for entry in recent])
    shape = metrics["axis"]["axis"] or "round"
    result = {"scoring": scoring, "metrics": metrics, "shape": shape, "advice": None, "sight": None}
    if len(points) < MIN_HITS_FOR_COACHING:
        return result

    base = next_end_advice(metrics, shape, handedness, lang=lang, quality=quality)
    advice = CoachRAG(CoachConfig(mode="rules" if coach_mode == "rules" else "book")).enhance_advice(
        base_advice=base,
        metrics=metrics,
        shape=shape,
        handedness=handedness,
        lang=lang,
        scoring=scoring,
        user_profile=profile,
        log=log or [],
        quality=quality,
        self_report=self_report,
        session_context=context,
        points=points,
    )
    result["advice"] = advice
    if (advice.get("diagnosis") or {}).get("key") == "tight_offset" and bow != "barebow":
        result["sight"] = sight_correction(metrics, face.key, distance_m, sight_cm)
    return result
