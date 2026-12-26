# src/metrics.py
from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from .evidence import find_outlier


def _empty() -> Dict[str, Any]:
    return {
        "n": 0,
        "centroid": {"x": 0.0, "y": 0.0},
        "spread": 0.0,
        "sx": 0.0,
        "sy": 0.0,
        "slope_deg": 0.0,
        "offset": {"dx": 0.0, "dy": 0.0, "mag": 0.0},
        "spread_ratio": None,
        "offset_ratio": None,
        "anisotropy": 1.0,
        "outlier": {
            "present": False,
            "index": None,
            "distance": 0.0,
            "core_spread": 0.0,
            "improvement_ratio": 0.0,
        },
    }


def _mean_radius(xy: np.ndarray) -> float:
    return float(np.linalg.norm(xy - xy.mean(axis=0), axis=1).mean())


def compute_metrics(
    points: List[dict],
    center: Optional[Tuple[float, float]] = None,
    outer_radius_px: Optional[float] = None,
) -> Dict[str, Any]:
    """Grouping metrics in canonical pixels.

    ``center`` adds the offset from the target centre, ``outer_radius_px`` adds
    ratios that do not depend on the drawing size.
    """
    if not points:
        return _empty()

    xy = np.array([[p["x"], p["y"]] for p in points], dtype=float)
    cx, cy = xy.mean(axis=0)
    spread = _mean_radius(xy)
    sx, sy = (float(value) for value in xy.std(axis=0))

    found = find_outlier(points)
    core_spread = _mean_radius(np.delete(xy, int(found["index"]), axis=0)) if found else spread
    outlier = {
        "present": found is not None,
        "index": int(found["index"]) if found else None,
        "distance": float(found["distance"]) if found else 0.0,
        "core_spread": core_spread,
        "improvement_ratio": (spread - core_spread) / spread if found and spread > 1e-6 else 0.0,
    }

    # ``eigh`` always returns real eigenvectors for a symmetric matrix; the
    # generic ``eig`` returned complex values on some NumPy/LAPACK builds.
    # Screen y points down, so flip it, and fold the axis into 0-180 degrees.
    slope_deg = 0.0
    if len(points) >= 2:
        values, vectors = np.linalg.eigh(np.cov(xy.T, ddof=0))
        main = vectors[:, int(np.argmax(values))]
        slope_deg = float(np.degrees(np.arctan2(-main[1], main[0])) % 180.0)

    dx = dy = magnitude = 0.0
    if center is not None:
        dx, dy = float(cx - center[0]), float(cy - center[1])
        magnitude = float(np.hypot(dx, dy))

    has_radius = outer_radius_px is not None and outer_radius_px > 1e-6
    return {
        "n": len(points),
        "centroid": {"x": float(cx), "y": float(cy)},
        "spread": spread,
        "sx": sx,
        "sy": sy,
        "slope_deg": slope_deg,
        "offset": {"dx": dx, "dy": dy, "mag": magnitude},
        "spread_ratio": spread / float(outer_radius_px) if has_radius else None,
        "offset_ratio": magnitude / float(outer_radius_px) if has_radius else None,
        "anisotropy": float(max(sx, sy) / max(min(sx, sy), 1e-6)),
        "outlier": outlier,
    }
