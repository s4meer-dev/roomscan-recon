"""Make a frame set (docs/FRAMES.md) from a video exactly like the phone does, for tests and for
trying the server without a phone:

    python scripts/video_to_frames.py clip.mp4 out_dir [--zip out.zip] [--name "My chair"]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import zipfile
from datetime import UTC, datetime
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from server import frame_select as fs  # noqa: E402

JPEG_QUALITY = 92
ROTATE = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}


def _gray_at(gray, long_side: int):
    h, w = gray.shape
    s = long_side / max(h, w)
    return gray if s >= 1 else cv2.resize(gray, (round(w * s), round(h * s)), cv2.INTER_AREA)


def _decode(path: Path, times_ms: list[int], rotate: int = 0):
    """(t_ms, BGR) for every wanted time (the decoded frame closest to it), one pass in order,
    turned clockwise by `rotate` degrees (what a phone does with the video's rotation tag)."""
    for t, img in _decode_raw(path, times_ms):
        yield t, cv2.rotate(img, ROTATE[rotate]) if rotate else img


def _decode_raw(path: Path, times_ms: list[int]):
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise SystemExit(f"cannot open {path}")
    want = iter(times_ms)
    nxt = next(want, None)
    prev = None
    try:
        while nxt is not None:
            ok, img = cap.read()
            if not ok:
                if prev is not None:
                    yield nxt, prev[1]
                break
            t = cap.get(cv2.CAP_PROP_POS_MSEC)
            while nxt is not None and t + 1e-6 >= nxt:
                use = img if prev is None or abs(t - nxt) <= abs(prev[0] - nxt) else prev[1]
                yield nxt, use
                nxt = next(want, None)
            prev = (t, img)
    finally:
        cap.release()


def make_frame_set(
    video: Path, out: Path, name: str, kind: str = "gallery", rotate: int = 0
) -> dict:
    t0 = time.perf_counter()
    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
    vw, vh = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()
    duration = int(1000 * n / fps) if fps > 0 else 0
    cands = []
    for i, (t, img) in enumerate(_decode(video, fs.candidate_times_ms(duration), rotate)):
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        cands.append(fs.Candidate(i, t, fs.sharpness(_gray_at(g, fs.SHARP_LONG)), fs.thumbnail(g)))
    sel = fs.select(cands)
    (out / "frames").mkdir(parents=True, exist_ok=True)
    frames, size = [], (0, 0)
    for k, (t, img) in enumerate(_decode(video, [cands[i].t_ms for i in sel.picked], rotate)):
        h, w = img.shape[:2]
        s = fs.OUT_LONG / max(h, w)
        if s < 1:
            img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        size = (img.shape[1], img.shape[0])
        rel = f"frames/{k:06d}.jpg"
        cv2.imwrite(str(out / rel), img, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
        frames.append(
            {
                "file": rel,
                "t_ms": t,
                "sharpness": round(cands[sel.picked[k]].sharpness, 2),
                "sha256": hashlib.sha256((out / rel).read_bytes()).hexdigest(),
            }
        )
    doc = {
        "format": "roomscan.frames",
        "version": 1,
        "id": f"vid_{datetime.now(UTC):%Y%m%d_%H%M%S}",
        "name": name,
        "created": datetime.now(UTC).isoformat(timespec="seconds"),
        "device": {"model": "laptop", "os": sys.platform, "app_version": "video_to_frames"},
        "source": {
            "kind": kind,
            "duration_ms": duration,
            "width": vw,
            "height": vh,
            "rotation_deg": rotate,
            "fps": round(fps, 3),
        },
        "selection": {
            "method": "overlap-sharpness-1",
            "candidates": len(cands),
            "picked": len(frames),
            "blurry": sel.blurry,
            "overlap_target": sel.overlap,
            "extract_ms": int((time.perf_counter() - t0) * 1000),
        },
        "camera": {"focal_px": None, "source": "none"},
        "width": size[0],
        "height": size[1],
        "frames": frames,
    }
    (out / "frames.json").write_text(json.dumps(doc, indent=1), encoding="utf-8")
    return doc


def zip_frame_set(folder: Path, out: Path) -> Path:
    doc = json.loads((folder / "frames.json").read_text(encoding="utf-8"))
    with zipfile.ZipFile(out, "w", zipfile.ZIP_STORED) as z:
        z.write(folder / "frames.json", "frames.json")
        for f in doc["frames"]:
            z.write(folder / f["file"], f["file"])
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("out", type=Path)
    ap.add_argument("--zip", type=Path, help="also write the upload archive here")
    ap.add_argument("--name", default="Video")
    ap.add_argument(
        "--rotate",
        type=int,
        choices=[0, 90, 180, 270],
        default=0,
        help="turn frames clockwise (videos without a rotation tag)",
    )
    a = ap.parse_args(argv)
    doc = make_frame_set(a.video, a.out, a.name, rotate=a.rotate)
    s = doc["selection"]
    print(
        f"{s['picked']} frames from {s['candidates']} candidates "
        f"({s['blurry']} blurry, overlap target {s['overlap_target']}, {s['extract_ms']} ms)"
    )
    if a.zip:
        zip_frame_set(a.out, a.zip)
        print(f"archive: {a.zip}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
