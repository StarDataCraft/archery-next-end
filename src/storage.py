"""Training log: entry format, validation of imported files, exports."""
from __future__ import annotations

import csv
import io
import json
import math
import uuid
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .evidence import entry_points
from .target_face import CANON_SIZE, DEFAULT_FACE, get_face

SCHEMA = 2
MAX_IMPORT_BYTES = 10 * 1024 * 1024
MAX_ARROWS = 12


def new_id() -> str:
    return uuid.uuid4().hex[:12]


def make_log_entry(
    *,
    entry_id: str,
    now: datetime,
    distance_m: int,
    handedness: str,
    target_face: str,
    bow: str,
    points: List[Dict[str, float]],
    result: Dict[str, Any],
    self_report: str = "none",
) -> Dict[str, Any]:
    """Keep what later ends need; everything else can be recomputed."""
    scoring, metrics = result["scoring"], result["metrics"]
    advice = result.get("advice") or {}
    diagnosis = advice.get("diagnosis") or {}
    return {
        "v": SCHEMA,
        "id": entry_id,
        "ts": now.isoformat(timespec="seconds"),
        "distance_m": int(distance_m),
        "target_face": target_face,
        "bow": bow,
        "handedness": handedness,
        "arrows_per_end": len(scoring["scores"]),
        "points": [{"x": round(p["x"], 1), "y": round(p["y"], 1)} for p in points],
        "scoring": {k: scoring[k] for k in ("scores", "labels", "total", "avg", "x_count", "misses")},
        "metrics": {
            "spread_cm": round(metrics["spread_cm"], 2),
            "offset_x_cm": round(metrics["offset"]["dx"] * get_face(target_face).cm_per_px, 2),
            "offset_y_cm": round(-metrics["offset"]["dy"] * get_face(target_face).cm_per_px, 2),
        },
        "self_report": self_report,
        "advice": {
            "title": advice.get("title", ""),
            "single_cue": advice.get("single_cue", ""),
            "diagnosis": {"key": diagnosis.get("key")},
            "book_source": {"id": (advice.get("book_source") or {}).get("id")},
        },
    }


def _number(value: Any, low: float, high: float) -> Optional[float]:
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) and low <= number <= high else None


def _clean_entry(raw: Any) -> Optional[Dict[str, Any]]:
    """Rebuild one entry from untrusted JSON, or reject it.

    Accepts both this format and the ``log.json`` of the first version.
    """
    if not isinstance(raw, dict):
        return None
    scoring = raw.get("scoring")
    if not isinstance(scoring, dict) or not isinstance(scoring.get("scores"), list):
        return None
    scores = [_number(value, 0, 10) for value in scoring["scores"]]
    if not 1 <= len(scores) <= MAX_ARROWS or None in scores:
        return None
    scores = [int(value) for value in scores]
    distance = _number(raw.get("distance_m"), 1, 200)
    try:
        stamp = datetime.fromisoformat(str(raw.get("ts")))
    except ValueError:
        return None
    if distance is None:
        return None

    face_key = raw.get("target_face")
    face = get_face(face_key if isinstance(face_key, str) else DEFAULT_FACE)
    try:
        found = entry_points(raw)
    except (TypeError, AttributeError):
        found = []
    points = []
    for point in found[:MAX_ARROWS]:
        x = _number(point.get("x"), 0, CANON_SIZE) if isinstance(point, dict) else None
        y = _number(point.get("y"), 0, CANON_SIZE) if isinstance(point, dict) else None
        if x is not None and y is not None:
            points.append({"x": round(x, 1), "y": round(y, 1)})

    labels = scoring.get("labels")
    if not (isinstance(labels, list) and len(labels) == len(scores) and all(
        label in {"X", "M"} | {str(n) for n in range(1, 11)} for label in labels
    )):
        labels = ["M" if score == 0 else str(score) for score in scores]

    old = raw.get("metrics") if isinstance(raw.get("metrics"), dict) else {}
    spread_cm = _number(old.get("spread_cm"), 0, 200)
    if spread_cm is None:
        spread_px = _number(old.get("spread"), 0, CANON_SIZE)
        spread_cm = None if spread_px is None else round(spread_px * face.cm_per_px, 2)

    advice = raw.get("advice") if isinstance(raw.get("advice"), dict) else {}
    diagnosis = advice.get("diagnosis") if isinstance(advice.get("diagnosis"), dict) else {}
    source = advice.get("book_source") if isinstance(advice.get("book_source"), dict) else {}

    def text(value: Any, limit: int = 300) -> str:
        return value[:limit] if isinstance(value, str) else ""

    # Version 1 entries have no id; derive a stable one so that importing the
    # same file twice does not duplicate the history.
    entry_id = text(raw.get("id"), 40) or uuid.uuid5(
        uuid.NAMESPACE_OID, f"{raw.get('ts')}|{distance}|{scores}|{points}"
    ).hex[:12]
    return {
        "v": SCHEMA,
        "id": entry_id,
        "ts": stamp.isoformat(timespec="seconds"),
        "distance_m": int(distance),
        "target_face": face.key,
        **({"bow": raw["bow"]} if raw.get("bow") in ("recurve", "compound", "barebow") else {}),
        "handedness": "left" if raw.get("handedness") == "left" else "right",
        "arrows_per_end": len(scores),
        "points": points,
        "scoring": {
            "scores": scores,
            "labels": labels,
            "total": sum(scores),
            "avg": sum(scores) / len(scores),
            "x_count": labels.count("X"),
            "misses": max(0, len(scores) - len(points)) if points else scores.count(0),
        },
        "metrics": {
            "spread_cm": spread_cm,
            "offset_x_cm": _number(old.get("offset_x_cm"), -200, 200),
            "offset_y_cm": _number(old.get("offset_y_cm"), -200, 200),
        },
        "self_report": text(raw.get("self_report"), 40) or "none",
        "advice": {
            "title": text(advice.get("title")),
            "single_cue": text(advice.get("single_cue")),
            "diagnosis": {"key": text(diagnosis.get("key"), 40) or None},
            "book_source": {"id": text(source.get("id"), 40) or None},
        },
    }


def clean_log(raw: Any) -> List[Dict[str, Any]]:
    entries = raw.get("log") if isinstance(raw, dict) else raw
    if not isinstance(entries, list):
        return []
    return [entry for entry in map(_clean_entry, entries) if entry]


def parse_log(data: bytes | str) -> List[Dict[str, Any]]:
    """Read an exported file. Raises ``ValueError`` when nothing is usable."""
    if len(data) > MAX_IMPORT_BYTES:
        raise ValueError("file too large")
    try:
        raw = json.loads(data)
    except (json.JSONDecodeError, UnicodeDecodeError, RecursionError) as exc:
        raise ValueError("not JSON") from exc
    entries = clean_log(raw)
    if not entries:
        raise ValueError("no ends in file")
    return entries


def _sort_key(entry: Dict[str, Any]) -> float:
    # Version 1 wrote naive server time; read it as local time.
    return datetime.fromisoformat(entry["ts"]).timestamp()


def merge_logs(current: Iterable[Dict[str, Any]], added: Iterable[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """Merge by id in time order; returns the log and how many ends were new."""
    merged = {entry["id"]: entry for entry in current}
    before = len(merged)
    for entry in added:
        merged.setdefault(entry["id"], entry)
    return sorted(merged.values(), key=_sort_key), len(merged) - before


def upsert(log: List[Dict[str, Any]], entry: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Save an end, replacing the earlier version when it was edited."""
    for index, existing in enumerate(log):
        if existing["id"] == entry["id"]:
            return [*log[:index], {**entry, "ts": existing["ts"]}, *log[index + 1:]]
    return [*log, entry]


def export_log_json(log: List[Dict[str, Any]]) -> str:
    return json.dumps(log, ensure_ascii=False, indent=2)


def export_log_csv(log: List[Dict[str, Any]]) -> str:
    buffer = io.StringIO()
    writer = csv.writer(buffer)
    writer.writerow(
        ["time", "distance_m", "target_face", "bow", "arrows", "scores", "total", "average", "x_count",
         "spread_cm", "offset_x_cm", "offset_y_cm", "diagnosis"]
    )
    for entry in log:
        scoring, metrics = entry["scoring"], entry["metrics"]
        writer.writerow(
            [entry["ts"], entry["distance_m"], entry["target_face"], entry.get("bow", ""), entry["arrows_per_end"],
             " ".join(scoring["labels"]), scoring["total"], round(scoring["avg"], 2), scoring["x_count"],
             metrics.get("spread_cm"), metrics.get("offset_x_cm"), metrics.get("offset_y_cm"),
             entry["advice"]["diagnosis"]["key"] or ""]
        )
    return buffer.getvalue()
