"""Fit concentric rings to the printed colour boundaries of a face.

All four boundaries (gold/red, red/blue, blue/black, black/white) are measured
along rays and one perspective transform is fitted that makes them concentric
with the right radii. ``locate`` decides where to start.
"""
from __future__ import annotations

from typing import Tuple

import cv2
import numpy as np

RAYS = 180
STEPS = 61
BOUNDARIES = (0.2, 0.4, 0.6, 0.8)  # fractions of the 1-ring radius
MIN_PURITY = 0.82  # share of a ray segment that must show the expected colours


def colour_classes(bgr: np.ndarray) -> np.ndarray:
    """0 other, 1 gold, 2 red, 3 blue, 4 black, 5 white."""
    hue, sat, val = cv2.split(cv2.cvtColor(cv2.medianBlur(bgr, 5), cv2.COLOR_BGR2HSV))
    classes = np.zeros(hue.shape, dtype=np.uint8)
    coloured = (sat > 85) & (val > 60)
    classes[coloured & (hue >= 17) & (hue <= 42)] = 1
    # Shade and dusk turn the printed red towards crimson.
    classes[(sat > 70) & (val > 50) & ((hue <= 14) | (hue >= 150))] = 2
    # In blue light the black rings pick up a tint, but stay dark and dull.
    bright = float(np.percentile(val, 90))
    dull = (sat < 130) & (val < 0.5 * bright)
    classes[(sat > 60) & (val > 60) & (hue >= 85) & (hue <= 130) & ~dull] = 3
    classes[(classes == 0) & (val < 105) & (sat < 130)] = 4
    classes[(classes == 0) & (val > max(110.0, 0.55 * bright)) & (sat < 80)] = 5
    return classes


def boundary_points(
    classes: np.ndarray, to_unit: np.ndarray, window: float, limit: float = 1.0
) -> Tuple[np.ndarray, np.ndarray]:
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
        if radius > limit:
            break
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


def residuals(params: np.ndarray, points: np.ndarray, radii: np.ndarray) -> np.ndarray:
    matrix = np.append(params, 1.0).reshape(3, 3)
    mapped = np.c_[points, np.ones(len(points))] @ matrix.T
    depth = np.where(np.abs(mapped[:, 2]) < 1e-6, 1e-6, mapped[:, 2])
    return np.hypot(mapped[:, 0] / depth, mapped[:, 1] / depth) - radii


def fit_rings(start: np.ndarray, points: np.ndarray, radii: np.ndarray, affine: bool = False) -> np.ndarray:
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
        residual = residuals(params, local, radii)
        weight, spread = weighted(residual)
        jacobian = np.empty((len(residual), 8))
        for index in range(8):
            shifted = params.copy()
            shifted[index] += 1e-6
            jacobian[:, index] = (residuals(shifted, local, radii) - residual) / 1e-6
        normal = jacobian.T @ (weight[:, None] * jacobian)
        gradient = jacobian.T @ (weight * residual)
        if affine:
            # Few rings cannot separate perspective from an off-centre view.
            normal[6:, :] = normal[:, 6:] = 0.0
            normal[6, 6] = normal[7, 7] = 1.0
            gradient[6:] = 0.0
        # Rotation about the centre is unobservable; the damping pins it.
        step = np.linalg.solve(normal + damping * np.diag(np.diag(normal) + 1e-6), -gradient)
        after = residuals(params + step, local, radii)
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


def keep_upright(to_unit: np.ndarray) -> np.ndarray:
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
