"""Shared utilities for the spatial pipeline (Part 3).

Provides path helpers, logging setup, and input validation used across
spatial modules. All path keys use POSIX-style forward slashes for
cross-platform manifest compatibility (see T-003).
"""

from __future__ import annotations

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

__all__ = ["ensure_parent", "posix_key", "safe_stem", "setup_logging"]


def setup_logging(level: int = logging.INFO) -> None:
    """Configure root logging for the spatial pipeline."""
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
        datefmt="%Y-%m-%dT%H:%M:%S",
        force=True,
    )


def posix_key(path: Path, base: Path) -> str:
    """Return a POSIX-style relative path string from ``base``.

    Uses ``.as_posix()`` so manifest keys never contain Windows backslashes.
    """
    rel = path.relative_to(base).as_posix()
    return "" if rel == "." else rel


def ensure_parent(path: Path) -> None:
    """Create parent directories for ``path`` if they do not exist."""
    path.parent.mkdir(parents=True, exist_ok=True)


def safe_stem(path: Path) -> str:
    """Return the file stem without any suffixes (e.g. ``frame.001.jpg`` -> ``frame``)."""
    return path.name.split(".", 1)[0] if "." in path.name else path.name
