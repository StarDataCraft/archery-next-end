from pathlib import Path


def newest_file() -> int:
    """Time of the last change to the code. Folders change when Python caches its files."""
    files = (path for path in Path(__file__).parent.rglob("*") if path.is_file() and "__pycache__" not in path.parts)
    return max(path.stat().st_mtime_ns for path in files)


LOADED = newest_file()
