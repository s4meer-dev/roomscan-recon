"""Frames from the scan video (CaptureKit ADR 0040): `video/video.mp4` (H.264, sensor orientation,
same size and intrinsics as the keyframes) and `video/frames.json` (capture time t_ns of every
encoded frame, in order). Each decoded frame is paired with the recorded pose at its capture time,
then frames are picked by camera motion (sharpest in a short window), so a slow walk gives many
frames and standing still gives few."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

log = logging.getLogger(__name__)

VIDEO = "video/video.mp4"
INDEX = "video/frames.json"
OUT_DIR = "video_frames"
MIN_MOVE_M = 0.04  # pick a new frame after this much camera travel ...
MIN_TURN_DEG = 3.0  # ... or this much turning (measured: 58 vs 39 frames, +17 % points)
MIN_GAP_NS = 150_000_000  # never two frames closer than this in time
WINDOW = 5  # frames (1/3 s at 15 fps) to look ahead for the sharpest one
MAX_FRAMES = 180  # keeps processing to a few minutes on a laptop GPU
MATCH_NS = 25_000_000  # a decoded frame belongs to the listed time within this
JPEG_QUALITY = 95


@dataclass(frozen=True)
class VideoFrame:
    index: int  # position in frames.json
    t_ns: int
    T_world_camera: np.ndarray
    sharpness: float


def present(listed: set[str]) -> bool:
    return VIDEO in listed and INDEX in listed


def read_index(root: Path) -> list[int]:
    """Capture times from frames.json; raises ValueError when it is not a usable list."""
    doc = json.loads((root / INDEX).read_text(encoding="utf-8"))
    t = doc.get("t_ns")
    if not isinstance(t, list) or not t or not all(isinstance(x, int) for x in t):
        raise ValueError("frames.json has no t_ns list")
    if any(b <= a for a, b in zip(t, t[1:], strict=False)):
        raise ValueError("frames.json times are not increasing")
    return t


def sharpness(gray: np.ndarray) -> float:
    return float(cv2.Laplacian(gray, cv2.CV_32F).var())


def _rot_deg(a: np.ndarray, b: np.ndarray) -> float:
    c = (np.trace(a[:3, :3].T @ b[:3, :3]) - 1) / 2
    return float(np.degrees(np.arccos(np.clip(c, -1.0, 1.0))))


def select(frames: list[VideoFrame], max_frames: int = MAX_FRAMES) -> list[VideoFrame]:
    """Motion-driven picks: after MIN_MOVE_M or MIN_TURN_DEG since the last pick, the sharpest
    of the next WINDOW frames. Evenly thinned to max_frames."""
    picked: list[VideoFrame] = []
    i = 0
    while i < len(frames):
        f = frames[i]
        if picked:
            last = picked[-1]
            moved = float(np.linalg.norm(f.T_world_camera[:3, 3] - last.T_world_camera[:3, 3]))
            turned = _rot_deg(last.T_world_camera, f.T_world_camera)
            if (moved < MIN_MOVE_M and turned < MIN_TURN_DEG) or f.t_ns - last.t_ns < MIN_GAP_NS:
                i += 1
                continue
        best = max(range(i, min(i + WINDOW, len(frames))), key=lambda k: frames[k].sharpness)
        picked.append(frames[best])
        i = best + 1
    if len(picked) > max_frames:
        keep = np.linspace(0, len(picked) - 1, max_frames).round().astype(int)
        picked = [picked[k] for k in sorted(set(keep.tolist()))]
    return picked


def _matched(root: Path, times: list[int], counts: dict):
    """Yields (index into times, BGR image) for every decoded frame with a capture time. A frame's
    presentation time is its capture time minus the first one (that is how the phone wrote it);
    without usable times, decode order is used."""
    cap = cv2.VideoCapture(str(root / VIDEO))
    if not cap.isOpened():
        raise ValueError("the video cannot be decoded")
    arr = np.asarray(times, dtype=np.int64)
    n = 0
    try:
        while True:
            ok, img = cap.read()
            if not ok:
                break
            pts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
            if n == 0 or pts_ms > 0:
                want = times[0] + int(round(pts_ms * 1e6))
                j = int(np.argmin(np.abs(arr - want)))
                matched = abs(int(arr[j]) - want) <= MATCH_NS
            else:
                j, matched = n, n < len(times)
            n += 1
            if matched:
                yield j, img
            else:
                counts["unmatched"] = counts.get("unmatched", 0) + 1
    finally:
        cap.release()
        counts["decoded"] = n


def decode(root: Path, times: list[int], pose_at: Callable[[int], np.ndarray | None]):
    """Pass 1: every decoded frame with a trustworthy pose, as VideoFrame (no pixels kept), and
    notes for the scan report."""
    counts: dict = {}
    frames, no_pose = [], 0
    for j, img in _matched(root, times, counts):
        T = pose_at(times[j])
        if T is None:
            no_pose += 1
            continue
        small = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), None, fx=0.5, fy=0.5)
        frames.append(VideoFrame(j, times[j], T, sharpness(small)))
    notes = []
    if no_pose:
        notes.append(f"{no_pose} video frames without a reliable position")
    if counts.get("unmatched"):
        notes.append(f"{counts['unmatched']} video frames without a capture time")
    log.info("video: %d decoded, %d with a pose", counts.get("decoded", 0), len(frames))
    return frames, notes


def write_frames(root: Path, times: list[int], picked: list[VideoFrame]) -> list[str]:
    """Pass 2: JPEGs of the picked frames under root/video_frames; bundle-relative paths in the
    order of `picked`."""
    (root / OUT_DIR).mkdir(exist_ok=True)
    want = {f.index for f in picked}
    for j, img in _matched(root, times, {}):
        if j in want:
            rel = f"{OUT_DIR}/{j:06d}.jpg"
            if not cv2.imwrite(str(root / rel), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY]):
                raise OSError(f"cannot write {rel}")
            want.discard(j)
    if want:
        raise OSError(f"{len(want)} picked video frames could not be decoded again")
    return [f"{OUT_DIR}/{f.index:06d}.jpg" for f in picked]


__all__ = ["MAX_FRAMES", "VideoFrame", "decode", "present", "read_index", "select", "write_frames"]
