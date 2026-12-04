"""Reader for a frame set (docs/FRAMES.md): frames the phone picked from a video. Everything in
frames.json is untrusted; only listed files inside frames/ are read, each checked against its
size and sha256. Messages of FramesError are shown to the user as they are."""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

from PIL import Image

FORMAT = "roomscan.frames"
VERSION = 1
MANIFEST = "frames.json"
MIN_FRAMES, MAX_FRAMES = 20, 400
MAX_SIDE = 4096
ID_RE = re.compile(r"(?!\.+$)[A-Za-z0-9_.-]{1,128}")
FILE_RE = re.compile(r"frames/[A-Za-z0-9_.-]{1,64}\.jpe?g")


class FramesError(ValueError):
    """The frame set cannot be used; the message says what to do."""


@dataclass(frozen=True)
class FrameSet:
    root: Path
    id: str
    name: str
    width: int
    height: int
    files: tuple[str, ...]  # bundle-relative, video order
    t_ms: tuple[int, ...]
    focal_px: float | None  # a hint only
    doc: dict


def is_frame_set(archive: Path) -> bool:
    """True when the uploaded zip is a frame set (frames.json at its root)."""
    try:
        with zipfile.ZipFile(archive) as z:
            return MANIFEST in z.namelist()
    except (zipfile.BadZipFile, OSError):
        return False


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while chunk := f.read(1 << 20):
            h.update(chunk)
    return h.hexdigest()


def _int(doc: dict, key: str, lo: int, hi: int) -> int:
    v = doc.get(key)
    if not isinstance(v, int) or isinstance(v, bool) or not lo <= v <= hi:
        raise FramesError(f"frames.json has an invalid {key}. Send the video again.")
    return v


def load(root: Path, *, verify: bool = True) -> FrameSet:
    try:
        doc = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    except FileNotFoundError as e:
        raise FramesError("The upload has no frames.json.") from e
    except (ValueError, UnicodeDecodeError) as e:
        raise FramesError("frames.json is damaged. Send the video again.") from e
    if not isinstance(doc, dict) or doc.get("format") != FORMAT:
        raise FramesError("This is not a frame set from the app.")
    if doc.get("version") != VERSION:
        raise FramesError(
            f"Frame set version {doc.get('version')!r} is not supported (this server reads "
            f"{VERSION}). Update the app or the server."
        )
    fid = str(doc.get("id", ""))
    if not ID_RE.fullmatch(fid):
        raise FramesError("The frame set has an invalid id.")
    width, height = _int(doc, "width", 64, MAX_SIDE), _int(doc, "height", 64, MAX_SIDE)
    frames = doc.get("frames")
    if not isinstance(frames, list):
        raise FramesError("frames.json lists no frames.")
    if not MIN_FRAMES <= len(frames) <= MAX_FRAMES:
        raise FramesError(
            f"The video gave {len(frames)} frames; a model needs {MIN_FRAMES} to {MAX_FRAMES}. "
            "Record a longer video, moving slowly around the subject."
        )
    files, times, seen = [], [], set()
    base = root.resolve()
    for f in frames:
        if not isinstance(f, dict):
            raise FramesError("frames.json has a damaged frame entry.")
        rel = str(f.get("file", ""))
        t = f.get("t_ms")
        if not FILE_RE.fullmatch(rel) or ".." in PurePosixPath(rel).parts or rel in seen:
            raise FramesError("frames.json lists a file it may not.")
        if not isinstance(t, int) or isinstance(t, bool) or (times and t <= times[-1]):
            raise FramesError("The frame times are not in order. Send the video again.")
        p = (root / rel).resolve()
        if not p.is_relative_to(base) or not p.is_file():
            raise FramesError(f"{rel} is missing. Send the video again.")
        if verify:
            if _sha256(p) != str(f.get("sha256", "")).lower():
                raise FramesError(f"{rel} was damaged on the way. Send the video again.")
            try:
                with Image.open(p) as im:
                    if im.format != "JPEG" or im.size != (width, height):
                        raise FramesError(f"{rel} is not a {width}x{height} JPEG.")
            except OSError as e:
                raise FramesError(f"{rel} is not a readable picture.") from e
        seen.add(rel)
        files.append(rel)
        times.append(t)
    cam = doc.get("camera") if isinstance(doc.get("camera"), dict) else {}
    focal = cam.get("focal_px")
    ok_focal = isinstance(focal, int | float) and 0.2 * width < focal < 10 * width
    return FrameSet(
        root=root,
        id=fid,
        name=str(doc.get("name", ""))[:120],
        width=width,
        height=height,
        files=tuple(files),
        t_ms=tuple(times),
        focal_px=float(focal) if ok_focal else None,
        doc=doc,
    )


__all__ = [
    "MANIFEST",
    "MAX_FRAMES",
    "MIN_FRAMES",
    "FrameSet",
    "FramesError",
    "is_frame_set",
    "load",
]
