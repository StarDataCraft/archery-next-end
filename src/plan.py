"""What the photos of a whole day were: the parts of a round, then matches.

Photos arrive in the order in which they were shot. A plan is a list of
segments, each with its round, distance, face and arrows, and the number of
ends it takes from that order. The last one takes the rest.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime
from typing import Any, Dict, List, Optional, Sequence

from .arrows import SURE
from .rounds import MATCH_ARROWS, ROUNDS
from .target_face import TARGET_FACES

READ_ARROWS = 6  # read for this many at least; fewer are a cut through the same marks
BREAK_S = 600  # between two matches passes more time than between two ends
MOST = 0.6

Segment = Dict[str, Any]  # round, distance_m, target_face, arrows, name (None: that of the day), count


def segment(round_key: str, distance_m: int, face: str, arrows: int, count: int, name: Optional[str] = None) -> Segment:
    return {"round": round_key, "distance_m": distance_m, "target_face": face, "arrows": arrows, "count": count, "name": name}


def cut(read: Dict[str, Any], arrows: int) -> tuple[List[Dict[str, float]], List[int]]:
    """The marks for an end of ``arrows``, and which are doubtful.

    The same rule as in the reading itself: sure marks always count, doubtful
    ones only fill up the number that was shot.
    """
    scores = read["scores"]
    best = set(sorted(range(len(scores)), key=lambda index: -scores[index])[:arrows])
    kept = [index for index, score in enumerate(scores) if score >= SURE or index in best]
    return [read["points"][index] for index in kept], [place for place, index in enumerate(kept) if scores[index] < SURE]


def arrows_seen(ends: Sequence[Dict[str, Any]]) -> Optional[int]:
    """Three or six arrows an end, if most of these photos agree."""
    votes = Counter(3 if len(end["read"]["points"]) <= 3 else 6 for end in ends
                    if end.get("read") and end["face_found"] and end["read"]["points"])
    if sum(votes.values()) < 2:
        return None
    arrows, count = votes.most_common(1)[0]
    return arrows if count >= MOST * sum(votes.values()) else None


def propose(ends: Sequence[Dict[str, Any]], round_key: str, settings: Dict[str, Any], shot: Dict[int, int], match_name: str) -> List[Segment]:
    """Split the photos, in time order, along the round.

    ``shot`` are the arrows by distance that are on the card already. Empty
    when one description fits all photos: then the settings of the page count.
    """
    stages = ROUNDS.get(round_key, ())
    if not stages or not ends:
        return []
    plan: List[Segment] = []
    at = 0
    for stage in stages:
        need = stage.arrows - shot.get(stage.distance_m, 0)
        if need <= 0:
            continue
        usual = int(settings["arrows"]) if settings["distance_m"] == stage.distance_m else stage.per_end
        arrows = usual if len(stages) == 1 else arrows_seen(ends[at:at + -(-need // READ_ARROWS)]) or usual
        face = settings["target_face"] if settings["distance_m"] == stage.distance_m else stage.face
        count = min(-(-need // arrows), len(ends) - at)
        if count > 0:
            plan.append(segment(round_key, stage.distance_m, face, arrows, count))
            at += count
    rest = ends[at:]
    if rest:
        last = plan[-1] if plan else segment(round_key, stages[-1].distance_m, stages[-1].face, stages[-1].per_end, 0)
        if arrows_seen(rest) == 3 or last["arrows"] == 3:
            groups = _by_breaks(rest)
            plan += [segment("match", last["distance_m"], last["target_face"], MATCH_ARROWS, len(group),
                             f"{match_name} {number}" if len(groups) > 1 else None) for number, group in enumerate(groups, 1)]
        else:
            plan.append(segment("", last["distance_m"], last["target_face"], last["arrows"], len(rest)))
    return plan if len(stages) > 1 or len(plan) > 1 else []


def _by_breaks(ends: Sequence[Dict[str, Any]]) -> List[List[Dict[str, Any]]]:
    groups = [[ends[0]]]
    for before, end in zip(ends, ends[1:]):
        gap = (datetime.fromisoformat(end["ts"]) - datetime.fromisoformat(before["ts"])).total_seconds()
        if end["dated"] and before["dated"] and gap >= BREAK_S:
            groups.append([])
        groups[-1].append(end)
    return groups


def clean_batch(raw: Any) -> Dict[str, Any]:
    """The photos of an unfinished upload and their parts, as kept by the browser."""
    ids = raw.get("ids") if isinstance(raw, dict) else None
    if not isinstance(ids, list) or not 0 < len(ids) <= 100 or not all(isinstance(item, str) and len(item) <= 40 for item in ids):
        return {}
    plan = []
    for part in raw["plan"] if isinstance(raw.get("plan"), list) else []:
        numbers = isinstance(part, dict) and all(type(part.get(name)) is int for name in ("distance_m", "arrows", "count"))
        if not numbers or not (3 <= part["distance_m"] <= 90 and 3 <= part["arrows"] <= 12 and 0 <= part["count"] <= 100):
            return {}
        name = part.get("name")
        if part.get("round") not in ("", *ROUNDS) or part.get("target_face") not in TARGET_FACES:
            return {}
        plan.append(segment(part["round"], part["distance_m"], part["target_face"], part["arrows"], part["count"],
                            name[:60] if isinstance(name, str) else None))
    return {"ids": ids, "plan": plan}


def spans(plan: Sequence[Segment], total: int) -> List[range]:
    """The places of each segment; the last one takes what is left."""
    found, at = [], 0
    for index, item in enumerate(plan):
        size = total - at if index == len(plan) - 1 else min(max(0, int(item["count"])), total - at)
        found.append(range(at, at + size))
        at += size
    return found
