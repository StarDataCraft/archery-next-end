"""Ring scoring on the canonical face.

An arrow scores the higher ring when its shaft touches the dividing line, so
the shaft radius is subtracted from the distance before the ring is looked up.
Colour never changes a score: the archer confirms each point against the photo,
and the score must match what is marked.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .target_face import CANON_CENTER, CANON_OUTER, TargetFace

DEFAULT_SHAFT_MM = 5.5
LABELS = ("X", *(str(score) for score in range(10, 0, -1)), "M")
X_RING = 0.05  # inner-10 radius as a fraction of the 1-ring radius
X_FACE_CM = 80.0  # an X is written down on the 80 and 122 cm faces only
CLOSE_CALL_PX = 2.5  # realistic marking error on the 900 px canonical face


def inner_ten(bow: str, face: TargetFace) -> bool:
    """On the short-distance faces only the inner ten counts ten for compounds."""
    return bow == "compound" and face.diameter_cm < X_FACE_CM


def score_point(
    x: float, y: float, face: TargetFace, shaft_mm: float = DEFAULT_SHAFT_MM, bow: str = "recurve"
) -> Dict[str, Any]:
    distance = math.hypot(float(x) - CANON_CENTER[0], float(y) - CANON_CENTER[1])
    shaft_radius = max(0.0, float(shaft_mm)) / 20.0 / face.cm_per_px
    edge = max(0.0, distance - shaft_radius)
    ring = max(1, math.ceil(edge / CANON_OUTER * 10.0 - 1e-9))
    score = 11 - ring
    if score < face.min_score:
        score = 0
    # Only lines that change the value matter: every printed ring edge.
    lines = [CANON_OUTER * (11 - s) / 10.0 for s in range(face.min_score, 11)]
    is_x = edge <= CANON_OUTER * X_RING
    if inner_ten(bow, face):
        lines.append(CANON_OUTER * X_RING)
        if score == 10 and not is_x:
            score = 9
    close_call = min(abs(edge - line) for line in lines) <= CLOSE_CALL_PX
    is_x = is_x and face.diameter_cm >= X_FACE_CM
    return {
        "score": int(score),
        "label": "X" if is_x else ("M" if score == 0 else str(score)),
        "x": bool(is_x),
        "close_call": bool(close_call),
        "distance_cm": distance * face.cm_per_px,
    }


def score_end(
    points: Sequence[Tuple[float, float]],
    face: TargetFace,
    *,
    shaft_mm: float = DEFAULT_SHAFT_MM,
    misses: int = 0,
    bow: str = "recurve",
) -> Dict[str, Any]:
    arrows: List[Dict[str, Any]] = [score_point(x, y, face, shaft_mm, bow) for x, y in points]
    misses = max(0, int(misses))
    scores = [arrow["score"] for arrow in arrows] + [0] * misses
    labels = [arrow["label"] for arrow in arrows] + ["M"] * misses
    total = int(sum(scores))
    return {
        "scores": scores,
        "labels": labels,
        "total": total,
        "avg": float(total / len(scores)) if scores else 0.0,
        "x_count": sum(arrow["x"] for arrow in arrows),
        "misses": misses,
        "close_calls": [i for i, arrow in enumerate(arrows) if arrow["close_call"]],
    }


def label_score(label: str) -> int:
    return 10 if label == "X" else 0 if label == "M" else int(label)


def called(labels: Sequence[str], placed: int) -> Dict[str, Any]:
    """The end as it was called at the target; that is what counts.

    The first ``placed`` arrows have a mark on the face. Of the others, one
    with a value bounced off or passed through, and only an ``M`` is a miss.
    """
    scores = [label_score(label) for label in labels]
    return {
        "scores": scores,
        "labels": list(labels),
        "total": sum(scores),
        "avg": sum(scores) / len(scores) if scores else 0.0,
        "x_count": list(labels).count("X"),
        "misses": list(labels[placed:]).count("M"),
        "close_calls": [],
    }


def clean_labels(raw: Any) -> Optional[List[str]]:
    """Called scores from the browser, or ``None`` when they are not usable."""
    if not isinstance(raw, list) or not 1 <= len(raw) <= 12:
        return None
    return [str(label) for label in raw] if all(label in LABELS for label in raw) else None
