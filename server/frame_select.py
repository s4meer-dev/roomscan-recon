"""Which frames of a video make a good 3D model: the reference implementation of the phone's
selector (CaptureKit `dev.capturekit.video.FrameSelector` + `ImageMotion`, same constants and
rules; keep them in step). Used by `scripts/video_to_frames.py` and the tests; the server itself
receives frames the phone already picked (docs/FRAMES.md).

Rule: candidates are sampled at CANDIDATE_FPS. A new keyframe is due when the view has moved
on far enough from the last keyframe (estimated image overlap below the target, or the best
2D alignment still leaves a large difference: rotation, zoom, new objects) or MAX_GAP_S passed.
The sharpest of the last few candidates is taken, so motion blur is avoided without losing
coverage. The overlap target is then tuned so the count lands in [MIN_FRAMES, MAX_FRAMES]:
enough views for SfM, few enough for a laptop."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

CANDIDATE_FPS = 6.0
MAX_CANDIDATES = 720  # longer videos are sampled more sparsely
THUMB_LONG = 128  # motion is measured on thumbnails with this long side
SHARP_LONG = 480  # sharpness is measured at this long side
SEARCH = 0.35  # largest shift searched, as a fraction of the thumbnail side
TARGET_OVERLAP = 0.85
MIN_OVERLAP, MAX_OVERLAP = 0.55, 0.92
RESIDUAL_TRIGGER = 0.08  # mean abs difference (0..1 intensity) after the best shift
LOOK_BACK = 3  # candidates considered when picking the sharpest
BLUR_REL = 0.35  # below this share of the median sharpness a frame counts as blurry
MIN_GAP_MS, MAX_GAP_MS = 250, 1000
MIN_FRAMES, MAX_FRAMES = 30, 200
OUT_LONG = 1600  # long side of the frames sent to the server


@dataclass(frozen=True)
class Candidate:
    index: int  # position in the candidate list
    t_ms: int
    sharpness: float
    thumb: np.ndarray  # float32 gray in 0..1, THUMB_LONG long side


@dataclass(frozen=True)
class Selection:
    picked: list[int]  # candidate indices, increasing
    overlap: float  # the overlap target that was used
    blurry: int  # candidates rejected as blurry


def sharpness(gray: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian (gray 0..255)."""
    g = gray.astype(np.float32)
    lap = g[1:-1, :-2] + g[1:-1, 2:] + g[:-2, 1:-1] + g[2:, 1:-1] - 4 * g[1:-1, 1:-1]
    return float(lap.var())


def _downsample(a: np.ndarray) -> np.ndarray:
    h, w = a.shape[0] // 2 * 2, a.shape[1] // 2 * 2
    a = a[:h, :w]
    return (a[0::2, 0::2] + a[1::2, 0::2] + a[0::2, 1::2] + a[1::2, 1::2]) * 0.25


def _mad(a: np.ndarray, b: np.ndarray, dx: int, dy: int) -> float:
    """Mean abs difference between a(x, y) and b(x - dx, y - dy) over their overlap; inf when
    the overlap is under a fifth of the image."""
    h, w = a.shape
    x0, x1 = max(0, dx), min(w, w + dx)
    y0, y1 = max(0, dy), min(h, h + dy)
    if (x1 - x0) * (y1 - y0) < 0.2 * w * h:
        return float("inf")
    return float(np.abs(a[y0:y1, x0:x1] - b[y0 - dy : y1 - dy, x0 - dx : x1 - dx]).mean())


def _search(a: np.ndarray, b: np.ndarray, cx: int, cy: int, r: int) -> tuple[int, int, float]:
    best = (cx, cy, _mad(a, b, cx, cy))
    for dy in range(cy - r, cy + r + 1):
        for dx in range(cx - r, cx + r + 1):
            m = _mad(a, b, dx, dy)
            if m < best[2]:
                best = (dx, dy, m)
    return best


def shift(a: np.ndarray, b: np.ndarray, search: float = SEARCH) -> tuple[int, int, float]:
    """Best shift (dx, dy, residual): a(x, y) matches b(x - dx, y - dy). Coarse to fine: quarter
    size over +-search of the side, then +-2 px at half and at full size."""
    ha, hb = _downsample(a), _downsample(b)
    qa, qb = _downsample(ha), _downsample(hb)
    r = max(1, int(search * max(qa.shape) + 0.5))
    cx, cy, _ = _search(qa, qb, 0, 0, r)
    cx, cy, _ = _search(ha, hb, cx * 2, cy * 2, 2)
    return _search(a, b, cx * 2, cy * 2, 2)


def motion(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    """(overlap 0..1, residual) of thumbnail b against a ([shift])."""
    h, w = a.shape
    if b.shape != a.shape:
        return 0.0, 1.0
    dx, dy, res = shift(a, b)
    if not np.isfinite(res):
        return 0.0, 1.0
    overlap = max(0.0, 1 - abs(dx) / w) * max(0.0, 1 - abs(dy) / h)
    return overlap, res


def _sharpest(cands: list[Candidate], idx: list[int], floor: float) -> int:
    sharp = [i for i in idx if cands[i].sharpness >= floor]
    return max(sharp or idx, key=lambda i: cands[i].sharpness)


def _select(cands: list[Candidate], target: float, floor: float, memo: dict) -> list[int]:
    def mo(k: int, i: int) -> tuple[float, float]:  # the same pair recurs across target passes
        if (k, i) not in memo:
            memo[k, i] = motion(cands[k].thumb, cands[i].thumb)
        return memo[k, i]

    n = len(cands)
    if n == 0:
        return []
    picked = [_sharpest(cands, list(range(min(LOOK_BACK, n))), floor)]
    i = picked[0] + 1
    while i < n:
        k, c = cands[picked[-1]], cands[i]
        gap = c.t_ms - k.t_ms
        if gap < MIN_GAP_MS:
            i += 1
            continue
        overlap, res = mo(picked[-1], i)
        if overlap >= target and res <= RESIDUAL_TRIGGER and gap < MAX_GAP_MS:
            i += 1
            continue
        # Due: the sharpest of the last few candidates, never one closer than MIN_GAP_MS to
        # the previous keyframe.
        back = [
            j
            for j in range(max(picked[-1] + 1, i - LOOK_BACK + 1), i + 1)
            if cands[j].t_ms - k.t_ms >= MIN_GAP_MS
        ]
        j = _sharpest(cands, back, floor)
        picked.append(j)
        i = j + 1
    last = picked[-1]
    if n - 1 > last:  # the end of the video may be new ground
        overlap, res = mo(last, n - 1)
        if overlap < 0.95 or res > RESIDUAL_TRIGGER / 2:
            picked.append(_sharpest(cands, list(range(max(last + 1, n - LOOK_BACK), n)), floor))
    return picked


def _thin(picked: list[int], n: int) -> list[int]:
    keep = np.linspace(0, len(picked) - 1, n).round().astype(int)
    return [picked[k] for k in sorted(set(keep.tolist()))]


def _fill(cands: list[Candidate], picked: list[int], n: int, floor: float) -> list[int]:
    """Adds the sharpest candidate inside the largest gap until n frames (or none left)."""
    out = sorted(picked)
    if out and out[0] > 0:
        out.insert(0, _sharpest(cands, list(range(out[0])), floor))
    while len(out) < min(n, len(cands)):
        size, k = max(((out[k + 1] - out[k], k) for k in range(len(out) - 1)), default=(0, 0))
        if size < 2:
            break
        out.insert(k + 1, _sharpest(cands, list(range(out[k] + 1, out[k + 1])), floor))
    return out


def select(cands: list[Candidate]) -> Selection:
    """Keyframes for the model, MIN_FRAMES..MAX_FRAMES of them when the video allows it."""
    floor = BLUR_REL * float(np.median([c.sharpness for c in cands])) if cands else 0.0
    blurry = sum(c.sharpness < floor for c in cands)
    target = TARGET_OVERLAP
    memo: dict = {}
    picked = _select(cands, target, floor, memo)
    while len(picked) > MAX_FRAMES and target > MIN_OVERLAP + 1e-9:
        target = round(target - 0.05, 2)
        picked = _select(cands, target, floor, memo)
    while len(picked) < MIN_FRAMES and target < MAX_OVERLAP - 1e-9:
        target = round(target + 0.04, 2)
        picked = _select(cands, target, floor, memo)
    if len(picked) > MAX_FRAMES:
        picked = _thin(picked, MAX_FRAMES)
    if len(picked) < MIN_FRAMES:
        picked = _fill(cands, picked, MIN_FRAMES, floor)
    return Selection(picked, target, blurry)


def candidate_times_ms(duration_ms: int) -> list[int]:
    """Sample times: CANDIDATE_FPS, sparser for long videos (at most MAX_CANDIDATES)."""
    if duration_ms <= 0:
        return []
    step = max(1000.0 / CANDIDATE_FPS, duration_ms / MAX_CANDIDATES)
    return [int(round(t)) for t in np.arange(0.0, duration_ms, step)]


def thumbnail(gray: np.ndarray) -> np.ndarray:
    """Gray 0..255 at any size -> float32 0..1 with THUMB_LONG long side (area average)."""
    import cv2

    h, w = gray.shape
    s = THUMB_LONG / max(h, w)
    size = (max(8, round(w * s)), max(8, round(h * s)))
    return cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0


__all__ = [
    "MAX_FRAMES",
    "MIN_FRAMES",
    "OUT_LONG",
    "SHARP_LONG",
    "Candidate",
    "Selection",
    "candidate_times_ms",
    "motion",
    "select",
    "shift",
    "sharpness",
    "thumbnail",
]
