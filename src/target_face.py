"""Target-face geometry: the single source of truth for real-world sizes.

All hit points live on a 900 x 900 canonical face whose 1-ring outer edge sits
at ``CANON_OUTER`` pixels from the centre.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Iterable, Optional, Sequence, Tuple

CANON_SIZE = 900
CANON_CENTER = (CANON_SIZE / 2.0, CANON_SIZE / 2.0)
CANON_OUTER = CANON_SIZE * 0.45  # 405 px


@dataclass(frozen=True)
class TargetFace:
    key: str
    label_key: str
    diameter_cm: float  # diameter of the (possibly unprinted) 1-ring
    min_score: int = 1  # lowest printed ring; anything outside it is a miss

    @property
    def cm_per_px(self) -> float:
        return self.diameter_cm / (2.0 * CANON_OUTER)


TARGET_FACES: Dict[str, TargetFace] = {
    face.key: face
    for face in (
        TargetFace("80cm_10ring", "target_80_10", 80.0),
        TargetFace("80cm_6ring", "target_80_6", 80.0, min_score=5),
        TargetFace("40cm_10ring", "target_40_10", 40.0),
        TargetFace("40cm_spots", "target_40_spots", 40.0, min_score=6),  # three small faces, one arrow each
        TargetFace("60cm_10ring", "target_60_10", 60.0),
        TargetFace("122cm_10ring", "target_122_10", 122.0),
    )
}
DEFAULT_FACE = "80cm_10ring"

RING_FILL = {
    1: "#FFFFFF", 2: "#FFFFFF",
    3: "#23282B", 4: "#23282B",
    5: "#2C9BD6", 6: "#2C9BD6",
    7: "#E5352D", 8: "#E5352D",
    9: "#FFD520", 10: "#FFD520",
}


def get_face(key: Optional[str]) -> TargetFace:
    return TARGET_FACES.get(key or "", TARGET_FACES[DEFAULT_FACE])


def rings_svg(face: TargetFace) -> str:
    """Printed rings, centred on the canonical face."""
    cx, cy = CANON_CENTER
    parts = []
    for score in range(face.min_score, 11):
        radius = CANON_OUTER * (11 - score) / 10.0
        line = "#C9CED1" if score in (3, 4) else "#23282B"
        parts.append(
            f'<circle cx="{cx}" cy="{cy}" r="{radius:.1f}" fill="{RING_FILL[score]}" '
            f'stroke="{line}" stroke-width="1.6"/>'
        )
    parts.append(
        f'<circle cx="{cx}" cy="{cy}" r="{CANON_OUTER * 0.05:.1f}" fill="none" '
        'stroke="#23282B" stroke-width="1.2"/>'
    )
    return "".join(parts)


def face_svg(
    face: TargetFace,
    points: Sequence[Tuple[float, float]],
    *,
    numbered: bool = True,
    highlight: Optional[int] = None,
    group_centre: Optional[Tuple[float, float]] = None,
    faint: Iterable[Tuple[float, float]] = (),
) -> str:
    """Static picture of a face with arrows, for results and history."""
    dots = [
        f'<circle cx="{x:.1f}" cy="{y:.1f}" r="7" fill="#111827" fill-opacity=".45" '
        'stroke="#FFFFFF" stroke-width="1.5"/>'
        for x, y in faint
    ]
    for index, (x, y) in enumerate(points):
        ring = "#FF7A00" if index == highlight else "#FFFFFF"
        dots.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="15" fill="#111827" '
            f'stroke="{ring}" stroke-width="4"/>'
        )
        if numbered:
            dots.append(
                f'<text x="{x:.1f}" y="{y + 6.5:.1f}" text-anchor="middle" fill="#FFFFFF" '
                f'font-family="sans-serif" font-weight="700" font-size="19">{index + 1}</text>'
            )
    if group_centre is not None:
        x, y = group_centre
        dots.append(
            f'<path d="M{x - 22:.1f} {y:.1f}H{x + 22:.1f}M{x:.1f} {y - 22:.1f}V{y + 22:.1f}" '
            'stroke="#FFFFFF" stroke-width="8"/>'
            f'<path d="M{x - 22:.1f} {y:.1f}H{x + 22:.1f}M{x:.1f} {y - 22:.1f}V{y + 22:.1f}" '
            'stroke="#7A1FA2" stroke-width="4"/>'
        )
    return (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="30 30 840 840" width="840" height="840">'
        '<rect x="30" y="30" width="840" height="840" fill="#E6EAED"/>'
        f"{rings_svg(face)}{''.join(dots)}</svg>"
    )
