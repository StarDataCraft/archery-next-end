from pathlib import Path


def newest_file() -> int:
    """Time of the last change to the code."""
    return max(path.stat().st_mtime_ns for path in Path(__file__).parent.rglob("*") if "__pycache__" not in path.parts)


LOADED = newest_file()
