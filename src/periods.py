"""Days, weeks, months and years of the training history."""
from __future__ import annotations

from datetime import date, timedelta
from typing import Any, Dict, Iterable, List, Tuple

UNITS = ("day", "week", "month", "year")
_WEEKDAYS = {"zh": "一二三四五六日", "ja": "月火水木金土日"}
_MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")
_DAYS = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")


def start_of(day: date, unit: str) -> date:
    """First day of the period that ``day`` belongs to. Weeks start on Monday."""
    if unit == "week":
        return day - timedelta(days=day.weekday())
    if unit == "month":
        return day.replace(day=1)
    if unit == "year":
        return day.replace(month=1, day=1)
    return day


def split(entries: Iterable[Dict[str, Any]], unit: str) -> List[Tuple[date, List[Dict[str, Any]]]]:
    """Ends by period, oldest first. Periods without ends are left out."""
    found: Dict[date, List[Dict[str, Any]]] = {}
    for entry in entries:
        found.setdefault(start_of(date.fromisoformat(entry["ts"][:10]), unit), []).append(entry)
    return sorted(found.items())


def name(start: date, unit: str, lang: str) -> str:
    """Full name of a period, for choosing it."""
    if unit == "year":
        return str(start.year) if lang == "en" else f"{start.year}年"
    if unit == "month":
        return f"{_MONTHS[start.month - 1]} {start.year}" if lang == "en" else f"{start.year}年{start.month}月"
    if unit == "week":
        end = start + timedelta(days=6)
        return f"{start:%Y-%m-%d} – {end:%m-%d}"
    if lang == "en":
        return f"{_DAYS[start.weekday()]}, {start:%Y-%m-%d}"
    weekday = _WEEKDAYS[lang][start.weekday()]
    return f"{start:%Y-%m-%d}（{'周' if lang == 'zh' else ''}{weekday}）"


def short(start: date, unit: str) -> str:
    """Axis label."""
    return start.strftime({"year": "%Y", "month": "%Y-%m"}.get(unit, "%m-%d"))
