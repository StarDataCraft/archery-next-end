"""Find the target face in a photo.

A single colour is not enough: straw is gold-ish, boards are red-ish, and there
may be several faces side by side. A face is accepted only where gold, red,
blue and black follow each other outwards from one centre.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional, Tuple

import cv2
import numpy as np

from .alignment import BOUNDARIES, RAYS, boundary_points, colour_classes, fit_rings, keep_upright, residuals

WORK_SIZE = 1100  # px, enough for a face filling a quarter of the frame
VIEW_SIZE = 900
VIEW_OUTER = 405.0


@dataclass
class Face:
    to_unit: np.ndarray  # 3 x 3, photo pixels -> face with 1-ring radius 1
    coverage: List[float]  # share of rays that show each colour boundary
    error: float  # median boundary error, in 1-ring radii
    radius_px: float  # 1-ring radius in the photo

    @property
    def score(self) -> float:
        return float(sum(self.coverage))


def _gold_starts(classes: np.ndarray) -> List[np.ndarray]:
    """Ellipses around gold blobs, as starting maps to the unit face."""
    height, width = classes.shape
    starts = []
    for kernel in (5, 13, 25):
        gold = (classes == 1).astype(np.uint8)
        shape = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel, kernel))
        gold = cv2.morphologyEx(gold, cv2.MORPH_CLOSE, shape)
        gold = cv2.morphologyEx(gold, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        contours, _ = cv2.findContours(gold, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
        for contour in sorted(contours, key=cv2.contourArea, reverse=True)[:25]:
            area = cv2.contourArea(contour)
            if area < 0.0004 * height * width or len(contour) < 20:
                continue
            hull = cv2.convexHull(contour)
            if area < 0.45 * cv2.contourArea(hull):
                continue
            # Fit only where gold really meets red. The frame edge, holes and
            # shafts also end the blob but say nothing about the circle.
            dense = cv2.approxPolyDP(contour, 0.0, True) if len(contour) < 60 else contour
            edge = dense[:, 0, :].astype(np.float64)
            middle = edge.mean(axis=0)
            away = edge - middle
            length = np.maximum(np.linalg.norm(away, axis=1, keepdims=True), 1.0)
            probe = np.round(edge + away / length * max(4.0, 0.05 * float(np.median(length)))).astype(int)
            inside = (probe[:, 0] >= 0) & (probe[:, 0] < width) & (probe[:, 1] >= 0) & (probe[:, 1] < height)
            red = np.zeros(len(edge), dtype=bool)
            red[inside] = classes[probe[inside, 1], probe[inside, 0]] == 2
            if red.sum() < 20 or red.mean() < 0.2:
                continue
            arc = edge[red]
            shapes = [cv2.convexHull(arc.astype(np.float32).reshape(-1, 1, 2)), hull]
            starts.extend(filter(None.__ne__, (_ellipse_start(shape) for shape in shapes)))
    return starts


def _ellipse_start(outline: np.ndarray) -> Optional[np.ndarray]:
    if len(outline) < 6:
        return None
    (cx, cy), axes, angle = cv2.fitEllipse(outline)
    axes = (max(float(axes[0]), 1.0), max(float(axes[1]), 1.0))
    if max(axes) / min(axes) > 2.6:
        return None
    theta = np.deg2rad(angle)
    turn = np.array([[np.cos(theta), np.sin(theta)], [-np.sin(theta), np.cos(theta)]])
    linear = turn.T @ np.diag([0.4 / axes[0], 0.4 / axes[1]]) @ turn
    start = np.eye(3)
    start[:2, :2] = linear
    start[:2, 2] = -linear @ [cx, cy]
    return start


def _grow(classes: np.ndarray, start: np.ndarray) -> Optional[Tuple[np.ndarray, List[float], float]]:
    """Fit outwards: gold edge first, then add rings as they come into reach."""
    current = start
    for limit, window in ((0.2, 0.08), (0.4, 0.13), (0.4, 0.10), (0.6, 0.10), (0.8, 0.10), (0.8, 0.08), (0.8, 0.07)):
        points, radii = boundary_points(classes, current, window, limit)
        if len(points) < 30 or (limit > 0.2 and len(np.unique(radii)) < 2):
            return None
        current = fit_rings(current, points, radii, affine=limit < 0.8)
        if not np.isfinite(current).all() or abs(np.linalg.det(current)) < 1e-12:
            return None
    points, radii = boundary_points(classes, current, 0.07, 0.8)
    if len(points) < 30:
        return None
    coverage = [float((radii == ring).sum()) / RAYS for ring in BOUNDARIES]
    error = float(np.median(np.abs(residuals(current.ravel()[:8], points, radii))))
    return current, coverage, error


def _balanced(image_bgr: np.ndarray) -> np.ndarray:
    """Remove a colour cast by scaling the brightest part of each channel."""
    bright = np.percentile(image_bgr.reshape(-1, 3)[::7], 95, axis=0)
    return np.clip(image_bgr * (float(bright.max()) / np.maximum(bright, 1.0)), 0, 255).astype(np.uint8)


def find_faces(image_bgr: np.ndarray) -> List[Face]:
    """All target faces in the photo, best first."""
    return _find_faces(image_bgr) or _find_faces(_balanced(image_bgr))


def _find_faces(image_bgr: np.ndarray) -> List[Face]:
    height, width = image_bgr.shape[:2]
    scale = min(1.0, WORK_SIZE / max(height, width))
    small = cv2.resize(image_bgr, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image_bgr
    shrink = np.diag([small.shape[1] / width, small.shape[0] / height, 1.0])
    classes = colour_classes(small)
    faces: List[Face] = []
    for start in _gold_starts(classes):
        grown = _grow(classes, start)
        if grown is None:
            continue
        matrix, coverage, error = grown
        if sum(share >= 0.12 for share in coverage) < 2 or error > 0.02:
            continue
        to_unit = matrix @ shrink
        to_unit = keep_upright(to_unit / to_unit[2, 2])
        inverse = np.linalg.inv(to_unit)
        rim = np.array([[0.0, 0.0], [0.5, 0.0], [-0.5, 0.0], [0.0, 0.5], [0.0, -0.5]]).reshape(-1, 1, 2)
        seen = cv2.perspectiveTransform(rim, inverse).reshape(-1, 2)
        radius = float(np.linalg.norm(seen[1:] - seen[0], axis=1).mean()) * 2.0
        if not np.isfinite(radius) or radius < 40 or radius > 6 * max(height, width):
            continue
        faces.append(Face(to_unit, coverage, error, radius))

    middle = np.array([width / 2.0, height / 2.0])

    def rank(face: Face) -> float:
        inverse = np.linalg.inv(face.to_unit)
        centre = inverse[:2, 2] / inverse[2, 2]
        off_centre = float(np.linalg.norm(centre - middle)) / max(height, width)
        size = min(1.0, face.radius_px / (0.4 * min(height, width)))
        return face.score + size - off_centre

    unique: List[Face] = []
    for face in sorted(faces, key=rank, reverse=True):
        centre = np.linalg.inv(face.to_unit)[:, 2]
        centre = centre[:2] / centre[2]
        mapped = [cv2.perspectiveTransform(centre.reshape(1, 1, 2), other.to_unit).ravel() for other in unique]
        if all(np.linalg.norm(point) > 0.6 for point in mapped):
            unique.append(face)
    return unique


def view_matrix(face: Face, size: int = VIEW_SIZE, outer: float = VIEW_OUTER) -> np.ndarray:
    """Photo pixels -> straight-on view of the face."""
    return np.array([[outer, 0, size / 2.0], [0, outer, size / 2.0], [0, 0, 1.0]]) @ face.to_unit
