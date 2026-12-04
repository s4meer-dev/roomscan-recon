"""Scans on disk and the single worker that processes them.

<home>/scans/<id>/scan.json   the record (state, name, sizes); written atomically
<home>/scans/<id>/upload.zip  what the phone sent
<home>/scans/<id>/out/        products the app downloads (server.products)
<home>/uploads/<uid>/         resumable uploads in flight (info.json + data)

States: queued -> processing -> done | failed. A restart queues interrupted scans again.
Kinds: "scan" (CaptureKit room scan) or "video" (frame set picked on the phone, docs/FRAMES.md)."""

from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import queue
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

log = logging.getLogger("roomscan.store")

SCAN_ID_RE = re.compile(r"(?!\.+$)[A-Za-z0-9_.-]{1,128}")
UPLOAD_ID_RE = re.compile(r"[0-9a-f]{32}")
JOB_TIMEOUT_S = 2 * 3600
# Processing shares the laptop with its owner: half the logical CPUs at most (the GPU does the
# heavy depth work), and a below-normal priority so the desktop stays responsive.
JOB_THREADS = max(2, (os.cpu_count() or 4) // 2)
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMEXPR_MAX_THREADS")
STALE_UPLOAD_S = 7 * 24 * 3600
MAX_OPEN_UPLOADS = 40
PRODUCTS = {
    "cloud.bin": "application/octet-stream",
    "mesh.bin": "application/octet-stream",
    "room.glb": "model/gltf-binary",
    "topdown.png": "image/png",
    "plan.svg": "image/svg+xml",
    "plan.dxf": "application/dxf",
    "summary.json": "application/json",
    "model.ply": "application/octet-stream",
    "cameras.json": "application/json",
    "preview.png": "image/png",
}
# Where a job's input pictures are, per kind (first existing folder wins).
INPUT_FRAMES = {"video": ("frames/frames",), "scan": ("bundle/video_frames", "bundle/keyframes")}
THUMB_SIZES = (160, 360, 960)
MAX_PICTURE_SIDE = 8192
# Upload kinds: a capture (scan or frame set, processed) or the original video of an existing job
# (kept beside it for the dashboard and downloads, never processed).
ATTACHMENTS = {"source_video": "source.mp4"}
MAX_LOG_CHUNK = 64 << 10
REPO = Path(__file__).resolve().parents[1]


class StoreError(ValueError):
    """Bad request against the store; `status` is the HTTP status to answer with."""

    def __init__(self, status: int, message: str):
        super().__init__(message)
        self.status = status


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def write_json(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, indent=1), encoding="utf-8")
    for attempt in range(6):  # Windows: antivirus or a reader can hold the target briefly
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 5:
                raise
            time.sleep(0.03 * (attempt + 1))


def read_json(path: Path) -> dict | None:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return doc if isinstance(doc, dict) else None


def job_env(base: dict[str, str]) -> dict[str, str]:
    """Environment of a processing job: UTF-8 logs and a capped number of CPU threads."""
    n = str(JOB_THREADS)
    return {
        **base,
        "PYTHONUTF8": "1",
        "PYTHONUNBUFFERED": "1",
        "ROOMSCAN_JOB_THREADS": n,
        **dict.fromkeys(THREAD_ENV, n),
    }


def _kill_tree(proc: subprocess.Popen) -> None:
    if sys.platform == "win32":
        subprocess.run(
            ["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False
        )
    else:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    proc.wait(timeout=30)


class Store:
    def __init__(self, home: Path, *, job_cmd: list[str] | None = None):
        self.home = home
        self.scans_dir, self.uploads_dir = home / "scans", home / "uploads"
        for d in (self.scans_dir, self.uploads_dir):
            d.mkdir(parents=True, exist_ok=True)
        self._job_cmd = job_cmd or [sys.executable, "-m", "server.job"]
        self._lock = threading.RLock()
        self._scans: dict[str, dict] = {}
        self._queue: queue.Queue[str | None] = queue.Queue()
        self._running: tuple[str, subprocess.Popen] | None = None
        self._worker = threading.Thread(target=self._work, name="roomscan-worker", daemon=True)
        self._load()

    # --- lifecycle -------------------------------------------------------------------------
    def start(self) -> None:
        self._worker.start()

    def stop(self) -> None:
        self._queue.put(None)
        with self._lock:
            running = self._running
        if running:
            _kill_tree(running[1])
        self._worker.join(timeout=10)

    def _load(self) -> None:
        pending = []
        for f in sorted(self.scans_dir.glob("*/scan.json")):
            doc = read_json(f)
            if not doc or not SCAN_ID_RE.fullmatch(str(doc.get("id", ""))):
                log.warning("ignoring unreadable %s", f)
                continue
            if doc["state"] in ("queued", "processing"):
                doc["state"] = "queued"
                pending.append(doc)
            self._scans[doc["id"]] = doc
        for doc in sorted(pending, key=lambda d: d["updated"]):
            self._queue.put(doc["id"])
        self._drop_stale_uploads()

    # --- scans -----------------------------------------------------------------------------
    def scan_dir(self, sid: str) -> Path:
        if not SCAN_ID_RE.fullmatch(sid):
            raise StoreError(400, "invalid scan id")
        return self.scans_dir / sid

    def _public(self, doc: dict) -> dict:
        out = copy.deepcopy(doc)
        out.setdefault("kind", "scan")
        d = self.scan_dir(doc["id"])
        p = {} if doc["state"] == "queued" else (read_json(d / "progress.json") or {})
        out["stages"] = p.get("stages", [])
        for key, name in (("video_size", "source.mp4"), ("input_size", "upload.zip")):
            f = d / name
            out[key] = f.stat().st_size if f.is_file() else None
        if doc["state"] == "processing":
            out["progress"], out["label"] = p.get("progress", 0.0), p.get("label", "Starting")
        elif doc["state"] == "queued":
            out["progress"], out["label"] = 0.0, "Waiting to start"
        if doc["state"] == "done":
            out["progress"], out["label"] = 1.0, "Done"
            out["summary"] = read_json(d / "out" / "summary.json")
            out["files"] = {
                n: (d / "out" / n).stat().st_size for n in PRODUCTS if (d / "out" / n).is_file()
            }
        return out

    def list(self) -> list[dict]:
        with self._lock:
            docs = sorted(self._scans.values(), key=lambda d: d["created"], reverse=True)
            return [self._public(d) for d in docs]

    def get(self, sid: str) -> dict:
        self.scan_dir(sid)
        with self._lock:
            doc = self._scans.get(sid)
            if doc is None:
                raise StoreError(404, "no such scan")
            return self._public(doc)

    def product(self, sid: str, name: str) -> Path:
        if name not in PRODUCTS:
            raise StoreError(404, "no such file")
        p = self.scan_dir(sid) / "out" / name
        if self.get(sid)["state"] != "done" or not p.is_file():
            raise StoreError(404, f"{name} is not available")
        return p

    # --- what the dashboard shows of a job ---------------------------------------------------
    def frames(self, sid: str) -> list[str]:
        """File names of the job's input pictures (empty until it was unpacked)."""
        kind = self.get(sid)["kind"]
        d = self.scan_dir(sid)
        for rel in INPUT_FRAMES.get(kind, ()):
            files = sorted(f.name for f in (d / rel).glob("*.jpg"))
            if files:
                return files
        return []

    def thumbnail(self, sid: str, index: int, size: int) -> Path:
        """A JPEG of input picture `index`, at most `size` px long (cached in thumbs/). The header
        is checked before decoding: an upload may hold pictures nothing has verified yet."""
        import cv2
        from PIL import Image

        if size not in THUMB_SIZES:
            raise StoreError(400, f"size must be one of {THUMB_SIZES}")
        names = self.frames(sid)
        if not 0 <= index < len(names):
            raise StoreError(404, "no such frame")
        d = self.scan_dir(sid)
        kind = self.get(sid)["kind"]
        src = next(
            (
                d / rel / names[index]
                for rel in INPUT_FRAMES[kind]
                if (d / rel / names[index]).is_file()
            ),
            None,
        )
        if src is None:
            raise StoreError(404, "no such frame")
        out = d / "thumbs" / f"{size}_{index:06d}.jpg"
        if not out.is_file():
            try:
                with Image.open(src) as im:
                    w, h = im.size
            except OSError:
                raise StoreError(404, "the picture cannot be read") from None
            if max(w, h) > MAX_PICTURE_SIDE:
                raise StoreError(422, "the picture is too large to show")
            img = cv2.imread(str(src))
            if img is None:
                raise StoreError(404, "the picture cannot be read")
            h, w = img.shape[:2]
            s = min(1.0, size / max(h, w))
            if s < 1:
                img = cv2.resize(img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
            out.parent.mkdir(exist_ok=True)
            tmp = out.with_name(f"{out.stem}.{uuid.uuid4().hex[:8]}.tmp.jpg")
            cv2.imwrite(str(tmp), img, [cv2.IMWRITE_JPEG_QUALITY, 82])
            os.replace(tmp, out)
        return out

    def log_text(self, sid: str, offset: int) -> dict:
        """Up to MAX_LOG_CHUNK bytes of job.log from `offset` (negative: from the end)."""
        f = self.scan_dir(sid) / "job.log"
        self.get(sid)
        size = f.stat().st_size if f.is_file() else 0
        reset = offset > size  # the job ran again: job.log was started anew, read from the top
        start = max(0, size + offset) if offset < 0 else (0 if reset else offset)
        if size - start > MAX_LOG_CHUNK:
            start = size - MAX_LOG_CHUNK
        data = b""
        if size > start:
            with f.open("rb") as fh:
                fh.seek(start)
                data = fh.read(size - start)
        text = data.decode("utf-8", "replace")
        return {"offset": start + len(data), "size": size, "reset": reset, "text": text}

    def _attach(self, d: Path, info: dict, digest: str) -> dict:
        """An attachment (the job's original video): checked, then kept in the job's folder."""
        sid = info["scan_id"]
        if digest != info["sha256"]:
            shutil.rmtree(d, ignore_errors=True)
            raise StoreError(460, "the upload was damaged; send it again")
        name = ATTACHMENTS[info["kind"]]
        with self._lock:
            if sid not in self._scans:
                shutil.rmtree(d, ignore_errors=True)
                raise StoreError(422, "the job was deleted")
            os.replace(d / "data", self.scan_dir(sid) / name)
            write_json(d / "info.json", info | {"complete": True})
            self._update(sid, video_sha256=info["sha256"])
            return self.get(sid)

    def attachment(self, sid: str, what: str) -> Path:
        """The job's original video ("video") or what the phone sent ("input")."""
        d = self.scan_dir(sid)
        self.get(sid)
        p = d / ("source.mp4" if what == "video" else "upload.zip")
        if not p.is_file():
            raise StoreError(404, "not on this computer")
        return p

    def queue_length(self) -> int:
        with self._lock:
            return sum(d["state"] == "queued" for d in self._scans.values())

    def _update(self, sid: str, **fields) -> None:
        with self._lock:
            doc = self._scans.get(sid)
            if doc is None:  # deleted meanwhile
                return
            doc.update(fields, updated=_now())
            write_json(self.scan_dir(sid) / "scan.json", doc)

    def retry(self, sid: str) -> dict:
        with self._lock:
            doc = self.get(sid)
            if doc["state"] in ("queued", "processing"):
                return doc
            self._update(sid, state="queued", error=None)
            self._queue.put(sid)
            return self.get(sid)

    def delete(self, sid: str) -> None:
        d = self.scan_dir(sid)
        with self._lock:
            if self._scans.pop(sid, None) is None:
                raise StoreError(404, "no such scan")
            running = self._running
        if running and running[0] == sid:
            _kill_tree(running[1])
        for _ in range(5):  # Windows releases the killed job's files a moment later
            shutil.rmtree(d, ignore_errors=True)
            if not d.exists():
                return
            time.sleep(0.2)
        log.warning("some files of %s could not be deleted", sid)

    def _drop_stale_uploads(self) -> None:
        cutoff = time.time() - STALE_UPLOAD_S
        for d in self.uploads_dir.iterdir():
            newest = max((f.stat().st_mtime for f in d.glob("*")), default=d.stat().st_mtime)
            if newest < cutoff:
                shutil.rmtree(d, ignore_errors=True)

    def _reserved(self) -> tuple[int, int]:
        """(open uploads, bytes they still have to receive)."""
        count = missing = 0
        for d in self.uploads_dir.iterdir():
            info = read_json(d / "info.json")
            if info and not info.get("complete"):
                count += 1
                missing += max(0, info["length"] - (d / "data").stat().st_size)
        return count, missing

    # --- resumable uploads -----------------------------------------------------------------
    def create_upload(self, length: int, meta: dict[str, str]) -> str:
        sid, digest = meta.get("bundle_id", ""), meta.get("sha256", "").lower()
        kind = meta.get("kind", "") or "capture"
        self.scan_dir(sid)
        if not re.fullmatch(r"[0-9a-f]{64}", digest):
            raise StoreError(400, "sha256 metadata is required")
        if kind != "capture" and kind not in ATTACHMENTS:
            raise StoreError(400, "unknown upload kind")
        if kind in ATTACHMENTS:
            with self._lock:
                if sid not in self._scans:
                    raise StoreError(422, "the video belongs to a job this computer does not have")
        self._drop_stale_uploads()
        count, missing = self._reserved()
        if count >= MAX_OPEN_UPLOADS:
            raise StoreError(429, "too many unfinished uploads")
        if length * 4 + missing > shutil.disk_usage(self.home).free:
            raise StoreError(507, "not enough disk space on the computer")
        uid = uuid.uuid4().hex
        d = self.uploads_dir / uid
        d.mkdir()
        (d / "data").touch()
        info = {
            "length": length,
            "scan_id": sid,
            "sha256": digest,
            "name": meta.get("name", "")[:120],
            "device": meta.get("device", "")[:120],
            "kind": kind,
        }
        write_json(d / "info.json", info)
        if length == 0:
            raise StoreError(400, "empty upload")
        return uid

    def _upload(self, uid: str) -> tuple[Path, dict]:
        if not UPLOAD_ID_RE.fullmatch(uid):
            raise StoreError(404, "no such upload")
        d = self.uploads_dir / uid
        info = read_json(d / "info.json")
        if info is None:
            raise StoreError(404, "no such upload")
        return d, info

    def upload_state(self, uid: str) -> tuple[int, int]:
        """(offset, length)."""
        d, info = self._upload(uid)
        if info.get("complete"):
            return info["length"], info["length"]
        return (d / "data").stat().st_size, info["length"]

    def upload_path(self, uid: str) -> Path:
        d, info = self._upload(uid)
        if info.get("complete"):
            raise StoreError(409, "this upload is already complete")
        return d / "data"

    def complete_upload(self, uid: str) -> dict:
        """All bytes are here: check them and queue the scan. Idempotent."""
        d, info = self._upload(uid)
        sid = info["scan_id"]
        if info.get("complete"):
            return self.get(sid)
        data = d / "data"
        h = hashlib.sha256()
        with data.open("rb") as f:
            while chunk := f.read(1 << 20):
                h.update(chunk)
        from server.frameset import is_frame_set

        if info.get("kind", "capture") in ATTACHMENTS:
            return self._attach(d, info, h.hexdigest())

        if h.hexdigest() != info["sha256"]:
            shutil.rmtree(d, ignore_errors=True)
            raise StoreError(460, "the upload was damaged; send it again")  # tus checksum mismatch
        with self._lock:
            old = self._scans.get(sid)
            if old and old["state"] in ("queued", "processing"):
                raise StoreError(409, "this scan is being processed")
            if not (old and old["state"] == "done" and old["sha256"] == info["sha256"]):
                sd = self.scan_dir(sid)
                sd.mkdir(parents=True, exist_ok=True)
                os.replace(data, sd / "upload.zip")
                self._scans[sid] = {
                    "id": sid,
                    "kind": "video" if is_frame_set(sd / "upload.zip") else "scan",
                    "name": info["name"],
                    "device": info["device"],
                    "size": info["length"],
                    "sha256": info["sha256"],
                    "created": _now(),
                    "state": "queued",
                    "error": None,
                }
                self._update(sid)
                self._queue.put(sid)
            data.unlink(missing_ok=True)
            write_json(d / "info.json", info | {"complete": True})
            return self.get(sid)

    # --- worker ----------------------------------------------------------------------------
    def _work(self) -> None:
        while (sid := self._queue.get()) is not None:
            try:
                self._process(sid)
            except Exception:  # noqa: BLE001 - one bad scan must not stop the queue
                log.exception("scan %s crashed the worker", sid)
                self._update(sid, state="failed", error="Processing could not start. Try again.")

    def _process(self, sid: str) -> None:
        with self._lock:
            doc = self._scans.get(sid)
            if doc is None or doc["state"] != "queued":
                return
            d = self.scan_dir(sid)
            (d / "progress.json").unlink(missing_ok=True)
            shutil.rmtree(d / "thumbs", ignore_errors=True)
            self._update(sid, state="processing", error=None, started=_now())
        with (d / "job.log").open("wb") as out:
            proc = subprocess.Popen(  # noqa: S603 - fixed argv, never a shell
                [*self._job_cmd, str(d)],
                cwd=REPO,
                stdin=subprocess.DEVNULL,
                stdout=out,
                stderr=subprocess.STDOUT,
                env=job_env(os.environ),
                start_new_session=sys.platform != "win32",
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)
                | getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0),
            )
            with self._lock:
                self._running = (sid, proc)
            try:
                code = proc.wait(timeout=JOB_TIMEOUT_S)
                error = None if code == 0 else self._job_error(d)
            except subprocess.TimeoutExpired:
                _kill_tree(proc)
                error = "Processing took too long and was stopped."
            finally:
                with self._lock:
                    self._running = None
        state = "done" if error is None else "failed"
        log.info("scan %s: %s%s", sid, state, f" ({error})" if error else "")
        self._update(sid, state=state, error=error, finished=_now())

    @staticmethod
    def _job_error(d: Path) -> str:
        p = read_json(d / "progress.json") or {}
        return p.get("error") or "Processing stopped unexpectedly. Try again."


__all__ = ["PRODUCTS", "Store", "StoreError", "read_json", "write_json"]
