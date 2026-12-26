"""Turn an uploaded photo into an aligned target and suggested hit points."""
from __future__ import annotations

import base64
import hashlib
from dataclasses import dataclass, field
from typing import Any, Dict, List

import cv2
import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from .alignment import refine_alignment
from .cv_target import propose_hit_points, rectify_target
from .target_face import CANON_SIZE

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
MAX_IMAGE_DIMENSION = 2400
MAX_ARROWS = 12
MAX_ALIGNMENT_ERROR = 0.015  # of the 1-ring radius; a ring is 0.1 wide


class PhotoError(ValueError):
    """The file is not a usable photo; ``args[0]`` is a translation key."""


@dataclass
class PhotoAnalysis:
    data_url: str  # aligned photo on the canonical face
    points: List[Dict[str, float]]
    mode: str  # visible_shafts | radial_anomalies | blur_rejected | exposure_rejected
    quality: Dict[str, Any]
    debug: Dict[str, Any] = field(default_factory=dict)


def photo_key(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()[:20]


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


def analyze_photo(img_rgb: np.ndarray, arrows: int) -> PhotoAnalysis:
    rectified = rectify_target(img_rgb, out_size=CANON_SIZE)
    detection: Dict[str, Any] = {}
    found = propose_hit_points(
        rectified.rect_bgr,
        rectified.center_final,
        rectified.arrow_present,
        max_points=MAX_ARROWS,
        outer_radius=rectified.outer_radius,
        diagnostics=detection,
        quality_flags=rectified.quality_flags,
    )
    mode = str(detection.get("mode", "radial_anomalies"))
    alignment = refine_alignment(rectified.rect_bgr, rectified.M_rect_to_canon)
    points = clean_points(alignment.map_points(found))
    if mode != "visible_shafts":
        # Old holes look like arrows, so never suggest more than were shot.
        points = points[:arrows]

    score, flags = float(rectified.quality_score), list(rectified.quality_flags)
    if not alignment.refined or alignment.error > MAX_ALIGNMENT_ERROR:
        # Scores depend on the rings lining up, so the archer has to check.
        flags.append("alignment_uncertain")
        score = min(score, 0.5)

    aligned = alignment.warp(rectified.rect_bgr, border=(30, 30, 30))
    ok, buffer = cv2.imencode(".jpg", aligned, [cv2.IMWRITE_JPEG_QUALITY, 84])
    if not ok:
        raise PhotoError("invalid_image")
    return PhotoAnalysis(
        data_url="data:image/jpeg;base64," + base64.b64encode(buffer.tobytes()).decode("ascii"),
        points=points,
        mode=mode,
        quality={"score": score, "flags": flags},
        debug={**rectified.debug, "hit_detection": detection, "alignment": alignment.debug},
    )
