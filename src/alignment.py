"""Fine alignment of a roughly rectified target photo.

The first pass fits one ellipse to the red zone. Pink fletchings, a curled
sheet or an oblique camera pull that ellipse off centre, and every score
inherits the error. This pass measures all four printed colour boundaries
(gold/red, red/blue, blue/black, black/white) around the target and fits one
perspective transform that makes them concentric with the right radii.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .target_face import CANON_OUTER, CANON_SIZE

RAYS = 180
STEPS = 61
BOUNDARIES = (0.2, 0.4, 0.6, 0.8)  # fractions of the 1-ring radius
MIN_PURITY = 0.82  # share of a ray segment that must show the expected colours
MIN_POINTS = 45


@dataclass
class Alignment:
    to_canon: np.ndarray  # 3 x 3, rectified photo -> canonical face
    error: Optional[float]  # median boundary error / 1-ring radius, None if unmeasured
    refined: bool
    debug: Dict[str, object]

    def map_points(self, points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
        if len(points) == 0:
            return []
        source = np.asarray(points, dtype=np.float64).reshape(-1, 1, 2)
        return [tuple(map(float, p)) for p in cv2.perspectiveTransform(source, self.to_canon).reshape(-1, 2)]

    def warp(self, image: np.ndarray, border: Tuple[int, int, int]) -> np.ndarray:
        return cv2.warpPerspective(
            image, self.to_canon, (CANON_SIZE, CANON_SIZE), flags=cv2.INTER_LINEAR, borderValue=border
        )


def _colour_classes(bgr: np.ndarray) -> np.ndarray:
    """0 other, 1 gold, 2 red, 3 blue, 4 black, 5 white."""
    hue, sat, val = cv2.split(cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2HSV))
    classes = np.zeros(hue.shape, dtype=np.uint8)
    coloured = (sat > 85) & (val > 60)
    classes[coloured & (hue >= 17) & (hue <= 42)] = 1
    classes[coloured & ((hue <= 12) | (hue >= 172))] = 2
    classes[(sat > 60) & (val > 60) & (hue >= 85) & (hue <= 130)] = 3
    classes[(classes == 0) & (val < 105) & (sat < 110)] = 4
    classes[(classes == 0) & (val > 135) & (sat < 75)] = 5
    return classes


def _boundary_points(classes: np.ndarray, to_unit: np.ndarray, window: float) -> Tuple[np.ndarray, np.ndarray]:
    """Find where the printed colour changes along rays from the centre.

    Every split position is scored by how many samples have the inner colour
    before it and the outer colour after it, so holes and shafts crossing a ray
    only cost a few samples instead of moving the edge.
    """
    from_unit = np.linalg.inv(to_unit)
    angles = np.arange(RAYS) * (2.0 * np.pi / RAYS)
    height, width = classes.shape
    found, radii = [], []
    for ring, radius in enumerate(BOUNDARIES, start=1):
        steps = np.linspace(radius - min(window, radius * 0.7), radius + window, STEPS)
        unit = np.stack([np.cos(angles)[:, None] * steps, np.sin(angles)[:, None] * steps], axis=-1)
        image = cv2.perspectiveTransform(unit.reshape(-1, 1, 2), from_unit).reshape(RAYS, STEPS, 2)
        column = np.round(image[..., 0]).astype(int)
        row = np.round(image[..., 1]).astype(int)
        inside = (column >= 0) & (column < width) & (row >= 0) & (row < height)
        labels = np.zeros((RAYS, STEPS), dtype=np.uint8)
        labels[inside] = classes[row[inside], column[inside]]
        inner = np.cumsum(labels == ring, axis=1)
        outer = np.cumsum((labels == ring + 1)[:, ::-1], axis=1)[:, ::-1]
        purity = (inner[:, :-1] + outer[:, 1:]) / STEPS
        split = np.argmax(purity, axis=1)
        margin = STEPS // 10  # both colours must really be present
        rows = np.arange(RAYS)
        good = (
            inside.all(axis=1)
            & (purity[rows, split] >= MIN_PURITY)
            & (split >= margin)
            & (split < STEPS - 1 - margin)
        )
        edge = (image[rows, split] + image[rows, split + 1]) / 2.0
        found.append(edge[good])
        radii.append(np.full(int(good.sum()), radius))
    return np.concatenate(found), np.concatenate(radii)


def _residuals(params: np.ndarray, points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    matrix = np.append(params, 1.0).reshape(3, 3)
    mapped = np.c_[points, np.ones(len(points))] @ matrix.T
    depth = np.where(np.abs(mapped[:, 2]) < 1e-6, 1e-6, mapped[:, 2])
    return np.hypot(mapped[:, 0] / depth, mapped[:, 1] / depth) - radii


def _fit(start: np.ndarray, points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    """Robust Levenberg-Marquardt on normalised coordinates."""
    middle, scale = points.mean(axis=0), max(float(points.std()), 1e-6)
    normalise = np.array([[scale, 0, middle[0]], [0, scale, middle[1]], [0, 0, 1.0]])
    matrix = start @ normalise
    params = (matrix / matrix[2, 2]).ravel()[:8]
    local = (points - middle) / scale
    damping = 1e-3

    def weighted(residual: np.ndarray) -> Tuple[np.ndarray, float]:
        spread = max(1.4826 * float(np.median(np.abs(residual))), 0.002)
        ratio = residual / (2.5 * spread)
        return 1.0 / (1.0 + ratio**2), spread

    for _ in range(40):
        residual = _residuals(params, local, radii)
        weight, spread = weighted(residual)
        jacobian = np.empty((len(residual), 8))
        for index in range(8):
            shifted = params.copy()
            shifted[index] += 1e-6
            jacobian[:, index] = (_residuals(shifted, local, radii) - residual) / 1e-6
        normal = jacobian.T @ (weight[:, None] * jacobian)
        gradient = jacobian.T @ (weight * residual)
        # Rotation about the centre is unobservable; the damping pins it.
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-6), -gradient)
        after = _residuals(params + step, local, radii)
        if float((weight * after**2).sum()) < float((weight * residual**2).sum()):
            params, damping = params + step, max(damping / 3.0, 1e-7)
            if float(np.abs(step).max()) < 1e-7:
                break
        else:
            damping *= 5.0
            if damping > 1e6:
                break
    result = np.append(params, 1.0).reshape(3, 3) @ np.linalg.inv(normalise)
    return result / result[2, 2]


def _keep_upright(to_unit: np.ndarray) -> np.ndarray:
    """Remove rotation so that up in the photo stays up on the face."""
    from_unit = np.linalg.inv(to_unit)
    centre = from_unit @ [0.0, 0.0, 1.0]
    centre = centre[:2] / centre[2]
    probe = np.array([[centre - [0, 5.0], centre + [0, 5.0]]], dtype=np.float64).reshape(-1, 1, 2)
    top, bottom = cv2.perspectiveTransform(probe, to_unit).reshape(-1, 2)
    direction = bottom - top
    angle = np.arctan2(direction[0], direction[1])
    cos, sin = np.cos(angle), np.sin(angle)
    return np.array([[cos, -sin, 0], [sin, cos, 0], [0, 0, 1.0]]) @ to_unit


def _plausible(to_unit: np.ndarray, start: np.ndarray) -> bool:
    """Reject a fit that folds the image or jumps to something else."""
    from_new, from_old = np.linalg.inv(to_unit), np.linalg.inv(start)
    angles = np.arange(16) * np.pi / 8.0
    circle = np.stack([np.cos(angles), np.sin(angles)], axis=-1).reshape(-1, 1, 2) * 0.8
    points = np.vstack([circle, np.zeros((1, 1, 2))])
    if np.any((np.c_[points.reshape(-1, 2), np.ones(17)] @ from_new.T)[:, 2] * from_new[2, 2] <= 0):
        return False
    new = cv2.perspectiveTransform(points, from_new).reshape(-1, 2)
    old = cv2.perspectiveTransform(points, from_old).reshape(-1, 2)
    size = float(np.linalg.norm(old[:-1] - old[-1], axis=1).mean())
    return bool(np.linalg.norm(new - old, axis=1).max() < size * 0.6)


def refine_alignment(rect_bgr: np.ndarray, rough: np.ndarray) -> Alignment:
    """Refine ``rough``, the 2 x 3 map from the rectified photo to the face."""
    to_canon = np.vstack([np.asarray(rough, dtype=np.float64), [0.0, 0.0, 1.0]])
    half = CANON_SIZE / 2.0
    unit_from_canon = np.array(
        [[1 / CANON_OUTER, 0, -half / CANON_OUTER], [0, 1 / CANON_OUTER, -half / CANON_OUTER], [0, 0, 1.0]]
    )
    start = unit_from_canon @ to_canon
    debug: Dict[str, object] = {"refined": False}
    classes = _colour_classes(rect_bgr)

    current, points, radii = start, np.empty((0, 2)), np.empty(0)
    for window in (0.16, 0.13, 0.10, 0.08, 0.08):
        points, radii = _boundary_points(classes, current, window)
        counts = [int((radii == ring).sum()) for ring in BOUNDARIES]
        debug["boundary_points"] = counts
        # Two well-covered rings are the least that fixes centre and scale.
        if len(points) < MIN_POINTS or sum(count >= RAYS * 0.12 for count in counts) < 2:
            debug["reason"] = "too_few_boundaries"
            return Alignment(to_canon, None, False, debug)
        current = _fit(current, points, radii)
        if not np.isfinite(current).all() or not _plausible(current, start):
            debug["reason"] = "implausible_fit"
            return Alignment(to_canon, None, False, debug)

    before = float(np.median(np.abs(_residuals(start.ravel()[:8] / start[2, 2], points, radii))))
    after = float(np.median(np.abs(_residuals(current.ravel()[:8], points, radii))))
    debug.update(error_before=before, error_after=after)
    if after > before:
        debug["reason"] = "no_improvement"
        return Alignment(to_canon, before, False, debug)
    debug["refined"] = True
    refined = np.linalg.inv(unit_from_canon) @ _keep_upright(current)
    return Alignment(refined / refined[2, 2], after, True, debug)
