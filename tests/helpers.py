import cv2
import numpy as np

COLOURS_BGR = {1: (255, 255, 255), 3: (0, 0, 0), 5: (255, 0, 0), 7: (0, 0, 255), 9: (0, 215, 255)}


def render_face(size=900, center=(450.0, 450.0), outer=405.0, background=(0, 0, 0)):
    """Raster of a clean 10-ring face for the vision tests."""
    image = np.full((size, size, 3), background, dtype=np.uint8)
    middle = (int(center[0]), int(center[1]))
    for score in range(1, 11):
        radius = int(round(outer * (11 - score) / 10))
        cv2.circle(image, middle, radius, COLOURS_BGR[score - (score - 1) % 2], -1)
    for ring in range(1, 11):
        cv2.circle(image, middle, int(round(outer * ring / 10)), (0, 0, 0), 2)
    cv2.circle(image, middle, 3, (0, 0, 0), -1)
    return image


def as_points(rows):
    return [{"x": float(x), "y": float(y)} for x, y in rows]


def group(rng, n=6, sx=20.0, sy=20.0, centre=(450.0, 450.0)):
    return as_points(np.c_[rng.normal(centre[0], sx, n), rng.normal(centre[1], sy, n)])
