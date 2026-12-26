"""Find where arrows enter the face, with a small neural network.

The network looks at the straight-on view from ``locate`` and marks the point
where a shaft meets the paper, which old holes and fletchings do not trigger.
It runs on the CPU through OpenCV. ``docs/detector.md`` describes the training
data and the accuracy on photos it has never seen.
"""
from __future__ import annotations

import threading
from functools import lru_cache
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from .locate import VIEW_SIZE, Face, view_matrix

MODEL = Path(__file__).with_name("arrow_tips.onnx")
INPUT = 896
STRIDE = 4
THRESHOLD = 0.3
SURE = 0.7  # every mark above this was a real arrow in the test; below it the archer is asked to look twice
MIN_GAP = 7.0  # input pixels between two different arrows
BACKGROUND = (128, 128, 128)
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)
_lock = threading.Lock()  # a loaded network keeps state between calls


@lru_cache(maxsize=1)
def _network() -> cv2.dnn.Net:
    return cv2.dnn.readNetFromONNX(str(MODEL))


def working_view(shape: Tuple[int, int], face: Face) -> np.ndarray:
    """Photo pixels -> network input, zoomed to the part of the face in the photo."""
    height, width = shape
    straight = view_matrix(face)
    steps = np.linspace(0, VIEW_SIZE, 61)
    grid = np.stack(np.meshgrid(steps, steps), -1).reshape(-1, 1, 2)
    photo = cv2.perspectiveTransform(grid, np.linalg.inv(straight)).reshape(-1, 2)
    seen = (photo[:, 0] >= 0) & (photo[:, 0] < width) & (photo[:, 1] >= 0) & (photo[:, 1] < height)
    if not seen.any():
        return straight
    visible = grid.reshape(-1, 2)[seen]
    low = np.maximum(visible.min(axis=0) - 8, 0)
    high = np.minimum(visible.max(axis=0) + 8, VIEW_SIZE)
    zoom = min(2.5, VIEW_SIZE / float(max(high - low))) * INPUT / VIEW_SIZE
    return np.array([[zoom, 0, -low[0] * zoom], [0, zoom, -low[1] * zoom], [0, 0, 1.0]]) @ straight


def _forward(view_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    blob = ((view_rgb.astype(np.float32) / 255.0 - MEAN) / STD).transpose(2, 0, 1)[None]
    with _lock:
        network = _network()
        network.setInput(np.ascontiguousarray(blob))
        heat, offset = network.forward(["heat", "offset"])
    return heat[0, 0].copy(), offset[0].copy()


def _run(view_rgb: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Average of the view and its mirror image; removes most false alarms."""
    heat, offset = _forward(view_rgb)
    mirror_heat, mirror_offset = _forward(view_rgb[:, ::-1])
    mirror_offset = mirror_offset[:, :, ::-1] * np.array([-1.0, 1.0], np.float32)[:, None, None]
    return (heat + mirror_heat[:, ::-1]) / 2.0, (offset + mirror_offset) / 2.0


def _peaks(heat: np.ndarray, offset: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    top = heat >= cv2.dilate(heat, np.ones((3, 3), np.uint8))
    rows, columns = np.nonzero(top & (heat > THRESHOLD))
    scores = heat[rows, columns]
    points = np.c_[columns + 0.5 + offset[0, rows, columns], rows + 0.5 + offset[1, rows, columns]] * STRIDE
    kept: List[int] = []
    for index in np.argsort(-scores):
        if all(np.hypot(*(points[index] - points[other])) > MIN_GAP for other in kept):
            kept.append(int(index))
    return points[kept].reshape(-1, 2), scores[kept]


def find_arrows(photo_rgb: np.ndarray, face: Face) -> List[Tuple[float, float, float]]:
    """``(x, y, score)`` per arrow on the unit face, surest first."""
    matrix = working_view(photo_rgb.shape[:2], face)
    view = cv2.warpPerspective(
        photo_rgb, matrix, (INPUT, INPUT), flags=cv2.INTER_AREA, borderValue=BACKGROUND
    )
    points, scores = _peaks(*_run(view))
    if not len(points):
        return []
    unit = cv2.perspectiveTransform(points.reshape(-1, 1, 2), face.to_unit @ np.linalg.inv(matrix)).reshape(-1, 2)
    return [(float(x), float(y), float(s)) for (x, y), s in zip(unit, scores) if np.hypot(x, y) <= 1.03]
