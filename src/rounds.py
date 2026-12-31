"""Rounds as they are shot in competition, and the score card of a day.

A card holds the ends of one date, bow, kind, name and round. A round with
several distances has one stage for each. When a round or a match is complete,
the next end begins a new card, so that two rounds on one day stay apart.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

SHORT_M = 25  # up to here ties are broken by tens and nines, beyond by X and tens
SETS = 5  # a match has five ends of three arrows
SET_POINTS = 6
MATCH_ARROWS = 3


@dataclass(frozen=True)
class Stage:
    distance_m: int
    face: str
    arrows: int
    per_end: int


ROUNDS: Dict[str, Tuple[Stage, ...]] = {
    "70m": (Stage(70, "122cm_10ring", 72, 6),),
    "60m": (Stage(60, "122cm_10ring", 72, 6),),
    "50m_80": (Stage(50, "80cm_6ring", 72, 6),),
    "50m_122": (Stage(50, "122cm_10ring", 72, 6),),
    "50_30": (Stage(50, "80cm_10ring", 36, 6), Stage(30, "80cm_10ring", 36, 6)),
    "1440_90": (Stage(90, "122cm_10ring", 36, 6), Stage(70, "122cm_10ring", 36, 6),
                Stage(50, "80cm_10ring", 36, 6), Stage(30, "80cm_10ring", 36, 6)),
    "1440_70": (Stage(70, "122cm_10ring", 36, 6), Stage(60, "122cm_10ring", 36, 6),
                Stage(50, "80cm_10ring", 36, 6), Stage(30, "80cm_10ring", 36, 6)),
    "18m": (Stage(18, "40cm_10ring", 60, 3),),
    "25m": (Stage(25, "60cm_10ring", 60, 3),),
    "match": (),  # one against one, at any distance
}


@dataclass
class Card:
    key: Tuple[Any, ...]  # date, kind, name, round, bow
    number: int = 1  # the how manieth on that day
    ends: List[Dict[str, Any]] = field(default_factory=list)

    @property
    def id(self) -> str:
        return self.ends[0]["id"]

    @property
    def date(self) -> str:
        return self.key[0]

    @property
    def kind(self) -> str:
        return self.key[1]

    @property
    def name(self) -> str:
        return self.key[2]

    @property
    def round(self) -> str:
        return self.key[3]

    @property
    def bow(self) -> str:
        return self.key[4]

    @property
    def total(self) -> int:
        return sum(entry["scoring"]["total"] for entry in self.ends)

    @property
    def arrows(self) -> int:
        return sum(entry["arrows_per_end"] for entry in self.ends)

    @property
    def average(self) -> float:
        return self.total / max(1, self.arrows)

    @property
    def planned(self) -> int:
        """Arrows of the whole round; 0 when it has no fixed number."""
        return sum(stage.arrows for stage in ROUNDS.get(self.round, ()))

    @property
    def complete(self) -> bool:
        stages = ROUNDS.get(self.round, ())
        return bool(stages) and all(_shot(self.ends, stage) >= stage.arrows for stage in stages)

    @property
    def parts(self) -> List[Tuple[Optional[Stage], List[Dict[str, Any]]]]:
        """The ends by distance, in the order of the round."""
        planned = ROUNDS.get(self.round, ())
        parts: List[Tuple[Optional[Stage], List[Dict[str, Any]]]] = [
            (stage, [entry for entry in self.ends if entry["distance_m"] == stage.distance_m]) for stage in planned
        ]
        others: Dict[Tuple[int, str], List[Dict[str, Any]]] = {}
        for entry in self.ends:
            if entry["distance_m"] not in {stage.distance_m for stage in planned}:
                others.setdefault((entry["distance_m"], entry["target_face"]), []).append(entry)
        return parts + [(None, ends) for ends in others.values()]


def _shot(ends: Iterable[Dict[str, Any]], stage: Stage) -> int:
    return sum(entry["arrows_per_end"] for entry in ends if entry["distance_m"] == stage.distance_m)


def _fits(card: Card, entry: Dict[str, Any]) -> bool:
    """Is there still room for this end on the card?"""
    if card.round == "match":
        return not duel(card.ends, card.bow)["over"]
    stage = next((item for item in ROUNDS.get(card.round, ()) if item.distance_m == entry["distance_m"]), None)
    return stage is None or _shot(card.ends, stage) < stage.arrows


def split_cards(entries: Iterable[Dict[str, Any]]) -> List[Card]:
    """Cards in the order in which they began; ``entries`` are in time order."""
    cards: List[Card] = []
    by_key: Dict[Tuple[Any, ...], List[Card]] = {}
    for entry in entries:
        key = (entry["ts"][:10], entry.get("kind") or "practice", entry.get("event") or "", entry.get("round") or "",
               entry.get("bow") or "recurve")
        same = by_key.setdefault(key, [])
        # A match is one after the other; the distances of a round may be shot in any order.
        candidates = same[-1:] if key[3] == "match" else same
        card = next((item for item in candidates if _fits(item, entry)), None)
        if card is None:
            card = Card(key, len(same) + 1)
            same.append(card)
            cards.append(card)
        card.ends.append(entry)
    return cards


def card_of(entries: Iterable[Dict[str, Any]], entry_id: str) -> Optional[Card]:
    return next((card for card in split_cards(entries) if any(entry["id"] == entry_id for entry in card.ends)), None)


def tally(ends: Iterable[Dict[str, Any]]) -> Dict[str, int]:
    labels = [label for entry in ends for label in entry["scoring"]["labels"]]
    return {"tens": sum(label in {"X", "10"} for label in labels), "x": labels.count("X"), "nines": labels.count("9"),
            "misses": labels.count("M"), "arrows": len(labels)}


def changed(entry: Dict[str, Any]) -> bool:
    """Scores that replaced calculated ones; ends with nothing but scores never had any."""
    return bool(entry.get("called") and entry["points"])


def sheet(ends: Sequence[Dict[str, Any]], start: int = 0) -> List[Dict[str, Any]]:
    """One row per end as on paper: arrows from high to low, sum, running sum."""
    rows, running = [], start
    rank = {"X": 11, "M": 0}
    for number, entry in enumerate(ends, 1):
        running += entry["scoring"]["total"]
        labels = sorted(entry["scoring"]["labels"], key=lambda label: -(rank[label] if label in rank else int(label)))
        rows.append({"id": entry["id"], "number": number, "labels": labels, "total": entry["scoring"]["total"],
                     "running": running, "called": changed(entry)})
    return rows


def duel(ends: Sequence[Dict[str, Any]], bow: str) -> Dict[str, Any]:
    """The match so far.

    Recurve and barebow win a set with the higher end: two points, one each
    for a tie, and six win the match. Compounds add up five ends. A tie after
    five ends goes to a shoot-off, whose winner is kept with the last end.
    """
    sets = bow != "compound"
    mine = theirs = 0
    rows = []
    missing = False
    for number, entry in enumerate(ends[:SETS], 1):
        me, other = entry["scoring"]["total"], entry.get("opp")
        points = None
        if other is None:
            missing = True
        elif sets:
            points = (2, 0) if me > other else (0, 2) if me < other else (1, 1)
            mine, theirs = mine + points[0], theirs + points[1]
        else:
            points = (me, other)
            mine, theirs = mine + me, theirs + other
        rows.append({"id": entry["id"], "number": number, "me": me, "opp": other, "points": points, "score": (mine, theirs)})
        if sets and not missing and max(mine, theirs) >= SET_POINTS:
            break
    full = len(rows) >= SETS
    decided = not missing and (max(mine, theirs) >= SET_POINTS if sets else full and mine != theirs)
    shoot_off = full and not missing and mine == theirs
    winner = None
    if decided:
        winner = "win" if mine > theirs else "loss"
    elif shoot_off:
        winner = ends[SETS - 1].get("so")
        if winner and sets:
            mine, theirs = (mine + 1, theirs) if winner == "win" else (mine, theirs + 1)
    return {"sets": sets, "rows": rows, "score": (mine, theirs), "missing": missing, "shoot_off": shoot_off,
            "winner": winner, "over": decided or full}


def next_stage(ends: Iterable[Dict[str, Any]], round_key: str, distance_m: int) -> Optional[Stage]:
    """The distance to go on with once this one is complete."""
    stages, ends = ROUNDS.get(round_key, ()), list(ends)
    current = next((stage for stage in stages if stage.distance_m == distance_m), None)
    if current is None or _shot(ends, current) < current.arrows:
        return None
    return next((stage for stage in stages if _shot(ends, stage) < stage.arrows), None)


def best_before(cards: Sequence[Card], card: Card) -> Optional[int]:
    """The best earlier result of the same round with the same bow."""
    totals = [item.total for item in cards if item.complete and item.key[3:] == card.key[3:] and item.ends[0]["ts"] < card.ends[0]["ts"]]
    return max(totals, default=None)
