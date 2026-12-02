"""Safe extraction of an uploaded scan zip: no absolute paths, no `..`, no links, bounded size."""

from __future__ import annotations

import stat
import zipfile
from pathlib import Path, PurePosixPath

MAX_ENTRIES = 20_000
MAX_UNPACKED = 4 << 30
_CHUNK = 1 << 20


class ArchiveError(ValueError):
    """The archive is damaged or unsafe; nothing in it may be used."""


def _check_name(name: str) -> str:
    p = PurePosixPath(name)
    bad = "\\" in name or ":" in name or "\0" in name or p.is_absolute() or ".." in p.parts
    if bad or not p.parts:
        raise ArchiveError(f"unsafe name {name[:60]!r}")
    return p.as_posix()


def extract(archive: Path, dest: Path) -> None:
    """Extract into `dest` (created). Raises ArchiveError when anything is wrong."""
    try:
        with zipfile.ZipFile(archive) as z:
            infos = [i for i in z.infolist() if not i.is_dir()]
            if len(infos) > MAX_ENTRIES:
                raise ArchiveError("too many files")
            if sum(i.file_size for i in infos) > MAX_UNPACKED:
                raise ArchiveError("too large")
            seen: set[str] = set()
            for i in infos:
                name = _check_name(i.filename)
                if stat.S_ISLNK(i.external_attr >> 16):
                    raise ArchiveError("contains a link")
                if name.lower() in seen:
                    raise ArchiveError("duplicate name")
                seen.add(name.lower())
                target = dest / name
                target.parent.mkdir(parents=True, exist_ok=True)
                left = i.file_size
                with z.open(i) as src, target.open("wb") as out:
                    while chunk := src.read(_CHUNK):
                        left -= len(chunk)
                        if left < 0:  # header lied about the size
                            raise ArchiveError("entry larger than declared")
                        out.write(chunk)
    except (zipfile.BadZipFile, OSError, EOFError, NotImplementedError, RuntimeError) as e:
        raise ArchiveError(str(e) or type(e).__name__) from e


__all__ = ["ArchiveError", "extract"]
