"""Turn an uploaded photo into an aligned target and suggested hit points."""
from __future__ import annotations

import base64
import io
from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .arrows import SURE, find_arrows
from .locate import VIEW_SIZE, Face, find_faces, view_matrix
from .target_face import CANON_OUTER, CANON_SIZE

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DIMENSION = 2400
MAX_ARROWS = 12
HISTORY_SIZE, THUMB_SIZE = 720, 160
MIN_SHARPNESS = 25.0  # variance of the Laplacian on the straight-on view
MIN_COVERAGE = 0.35  # share of the ring boundaries that must be seen
BORDER = (60, 60, 60)


class PhotoError(ValueError):
    """The file is not a usable photo; ``args[0]`` is a translation key."""


@dataclass
class PhotoAnalysis:
    data_url: str  # aligned photo on the canonical face
    points: List[Dict[str, float]]
    face_found: bool
    unsure: List[int] = field(default_factory=list)  # indexes of points to double-check
    quality: Dict[str, Any] = field(default_factory=dict)
    debug: Dict[str, Any] = field(default_factory=dict)
    scores: List[float] = field(default_factory=list)  # one for each point


def decode_photo(file) -> np.ndarray:
    """Decode, orient and bound an image before OpenCV sees it."""
    if getattr(file, "size", 0) > MAX_UPLOAD_BYTES:
        raise PhotoError("image_too_large")
    try:
        image = Image.open(file)
        # Lets the JPEG decoder skip detail that would be thrown away anyway.
        image.draft("RGB", (MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION))
        image = ImageOps.exif_transpose(image).convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError, SyntaxError, Image.DecompressionBombError) as exc:
        raise PhotoError("invalid_image") from exc
    if max(image.size) > MAX_IMAGE_DIMENSION:
        image.thumbnail((MAX_IMAGE_DIMENSION, MAX_IMAGE_DIMENSION), Image.Resampling.LANCZOS)
    return np.asarray(image, dtype=np.uint8).copy()


def clean_points(points: Any, limit: int = MAX_ARROWS) -> List[Dict[str, float]]:
    """Keep finite points on the canonical face; the browser sends these."""
    cleaned: List[Dict[str, float]] = []
    for point in points if isinstance(points, (list, tuple)) else []:
        try:
            x, y = (point["x"], point["y"]) if isinstance(point, dict) else point
            x, y = float(x), float(y)
        except (TypeError, ValueError, KeyError):
            continue
        if np.isfinite(x) and np.isfinite(y) and 0 <= x <= CANON_SIZE and 0 <= y <= CANON_SIZE:
            cleaned.append({"x": x, "y": y})
    return cleaned[:limit]


def _data_url(image_rgb: np.ndarray) -> str:
    ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(image_rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise PhotoError("invalid_image")
    return "data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii")


def history_copies(data: bytes) -> Tuple[bytes, bytes]:
    """Small photo and thumbnail for the history, encoded anew from any image."""
    image = decode_photo(io.BytesIO(data))
    copies = []
    for size, quality in ((HISTORY_SIZE, 80), (THUMB_SIZE, 70)):
        scale = min(1.0, size / max(image.shape[:2]))
        small = cv2.resize(
            image, (max(1, round(image.shape[1] * scale)), max(1, round(image.shape[0] * scale))),
            interpolation=cv2.INTER_AREA,
        )
        ok, buffer = cv2.imencode(".jpg", cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
        if not ok:
            raise PhotoError("invalid_image")
        copies.append(buffer.tobytes())
    return copies[0], copies[1]


def _straight_view(img_rgb: np.ndarray, face: Face) -> np.ndarray:
    return cv2.warpPerspective(
        img_rgb, view_matrix(face), (VIEW_SIZE, VIEW_SIZE), flags=cv2.INTER_AREA, borderValue=BORDER
    )


def _whole_photo(img_rgb: np.ndarray) -> np.ndarray:
    """The photo as it is, for alignment by hand."""
    height, width = img_rgb.shape[:2]
    scale = CANON_SIZE / max(height, width)
    small = cv2.resize(img_rgb, (max(1, round(width * scale)), max(1, round(height * scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((CANON_SIZE, CANON_SIZE, 3), BORDER, dtype=np.uint8)
    top, left = (CANON_SIZE - small.shape[0]) // 2, (CANON_SIZE - small.shape[1]) // 2
    canvas[top:top + small.shape[0], left:left + small.shape[1]] = small
    return canvas


def analyze_photo(img_rgb: np.ndarray, arrows_shot: int = MAX_ARROWS) -> PhotoAnalysis:
    faces = find_faces(cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR))
    if not faces:
        return PhotoAnalysis(
            _data_url(_whole_photo(img_rgb)), [], False, quality={"score": 0.4, "flags": ["face_not_found"]}
        )

    face = faces[0]
    view = _straight_view(img_rgb, face)
    found = find_arrows(img_rgb, face)[:MAX_ARROWS]
    # Doubtful marks only fill up the number that was shot; sure ones all count.
    arrows = [arrow for index, arrow in enumerate(found) if arrow[2] >= SURE or index < arrows_shot]
    # Number the arrows from top to bottom, so the labels are easy to follow.
    arrows.sort(key=lambda arrow: (arrow[1], arrow[0]))
    half, scale = CANON_SIZE / 2.0, CANON_OUTER
    points = [
        {"x": min(max(half + x * scale, 0.0), CANON_SIZE), "y": min(max(half + y * scale, 0.0), CANON_SIZE)}
        for x, y, _ in arrows
    ]

    flags: List[str] = []
    visible = np.any(view != np.array(BORDER, dtype=np.uint8), axis=2)
    laplacian = cv2.Laplacian(cv2.cvtColor(view, cv2.COLOR_RGB2GRAY), cv2.CV_64F)
    inside = cv2.erode(visible.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    sharpness = float(laplacian[inside].var()) if inside.any() else 0.0
    if sharpness < MIN_SHARPNESS:
        flags.append("image_blur")
    if sum(face.coverage) / len(face.coverage) < MIN_COVERAGE:
        flags.append("alignment_uncertain")
    return PhotoAnalysis(
        data_url=_data_url(view),
        points=points,
        face_found=True,
        unsure=[index for index, (_, _, score) in enumerate(arrows) if score < SURE],
        scores=[float(score) for _, _, score in arrows],
        quality={"score": 0.9 - 0.25 * len(flags), "flags": flags},
        debug={
            "faces_in_photo": len(faces),
            "ring_boundaries_seen": [round(share, 2) for share in face.coverage],
            "ring_fit_error": round(face.error, 4),
            "sharpness": round(sharpness, 1),
            "arrow_scores": [round(score, 2) for _, _, score in arrows],
        },
    )
