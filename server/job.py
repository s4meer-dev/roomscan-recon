"""One scan end to end, as its own process (`python -m server.job <scan dir>`): a crash or a
stuck GPU never takes the server down. Progress goes to progress.json (written atomically); the
exit code says whether it worked.

Scan folder: upload.zip -> bundle/ (CaptureKit) -> scanbundle/ (v0.1) -> run/ -> out/"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import time
import traceback
from dataclasses import dataclass
from pathlib import Path

from server.archive import ArchiveError, extract
from server.capturekit import CaptureKitError

log = logging.getLogger("roomscan.job")

MIN_REGISTERED = 0.9  # SfM must keep this share of the photos, else device poses are kept
MAX_PRIOR_P95_M = 0.30  # and must agree with the phone's trajectory this well
VOXEL_M = 0.02
DEPTH_TRUNC_M = 5.0
FULL_RES_MAX_WIDTH = 800  # wider photos are halved for depth fusion
MIN_POINTS = 1000
# Walls fused from phone photos are a few centimetres thick, unlike the sensor-depth clouds the
# PlaneParams defaults were measured on. Chosen on the ICL-NUIM living room (docs/SERVER.md).
MONO_PLANES = {
    "voxel": 0.05,
    "dist_thresh": 0.10,
    "normal_thresh_deg": 40.0,
    "merge_angle_deg": 12.0,
    "merge_offset_m": 0.25,
    "horiz_tol_deg": 18.0,
    "footprint_cell_m": 0.05,
    "footprint_close_m": 0.60,
    "footprint_simplify_m": 0.30,
    "footprint_blob_m": 0.60,
    "snap_dist_m": 0.60,
    "snap_angle_deg": 30.0,
}


@dataclass(frozen=True)
class Stage:
    key: str
    label: str
    end: float  # overall fraction done when the stage ends


UNPACK = Stage("unpack", "Checking the scan", 0.05)
CONVERT = Stage("convert", "Preparing photos", 0.10)
POSES = Stage("poses", "Refining camera positions", 0.45)
DEPTH = Stage("depth", "Building 3D geometry", 0.80)
ROOM = Stage("room", "Finding walls and floor", 0.88)
PRODUCTS = Stage("products", "Making the 3D model", 1.0)


class UserError(RuntimeError):
    """A failure the user can act on; the message is shown in the app as is."""


class Progress:
    """Writes progress.json; `stage()` marks one pipeline stage."""

    def __init__(self, path: Path):
        self.path, self.done = path, 0.0

    def write(self, **doc) -> None:
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(doc), encoding="utf-8")
        for attempt in range(5):  # Windows: a reader may hold the file for a moment
            try:
                os.replace(tmp, self.path)
                return
            except PermissionError:
                time.sleep(0.02 * (attempt + 1))

    def start(self, stage: Stage) -> None:
        log.info("stage %s", stage.key)
        self.write(stage=stage.key, label=stage.label, progress=round(self.done, 3))

    def finish(self, stage: Stage) -> None:
        self.done = stage.end


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def _threads() -> int:
    """CPU threads this job may use (set by the server, see store.JOB_THREADS); -1 = all."""
    try:
        return max(1, int(os.environ["ROOMSCAN_JOB_THREADS"]))
    except (KeyError, ValueError):
        return -1


def _limit_load() -> None:
    """Keeps the laptop responsive: lower priority on POSIX (Windows gets it from the server)
    and the same thread cap for OpenCV and torch's CPU ops."""
    if hasattr(os, "nice"):
        try:
            os.nice(10)
        except OSError:
            pass
    n = _threads()
    if n > 0:
        import cv2
        import torch

        cv2.setNumThreads(n)
        torch.set_num_threads(n)


def _poses(ws: Path, run: Path) -> dict:
    """Refined poses when SfM is complete and agrees with the phone; else the phone's own."""
    from spatial.sfm.device_poses import use_device_poses
    from spatial.sfm.refine import refine

    try:
        r = refine(ws, run, num_threads=_threads())
    except Exception as e:  # noqa: BLE001 - any SfM failure has the same, recorded, fallback
        log.warning("refine failed", exc_info=True)
        return use_device_poses(ws, run, reason=f"refine failed: {type(e).__name__}")
    if r.get("status") == "failed":
        return use_device_poses(ws, run, reason="refine produced no model")
    if r["reg_ratio"] < MIN_REGISTERED:
        return use_device_poses(ws, run, reason=f"refine registered {r['reg_ratio']:.0%}")
    if (p95 := r.get("prior_residual_p95_m", 0.0)) > MAX_PRIOR_P95_M:
        return use_device_poses(ws, run, reason=f"refine disagrees with the phone by {p95:.2f} m")
    return r


def _unpack(scan: Path, bundle: Path):
    from server import capturekit

    try:
        extract(scan / "upload.zip", bundle)
    except ArchiveError as e:
        raise UserError(f"The scan file is damaged ({e}). Send it again.") from e
    return capturekit.load(bundle)


def _convert(ck, scan: Path, run_dir: Path) -> Path:
    from server import convert
    from spatial.io.ingest import ingest
    from spatial.phase3 import AR_POINTS_FILE

    sb = convert.convert(ck, scan / "scanbundle")
    ws = ingest("scanbundle", sb, run_dir, prior="device")
    points = scan / convert.AR_POINTS_FILE
    if points.exists():
        shutil.copy2(points, ws / AR_POINTS_FILE)
    return ws


def _depth(ws: Path, run_dir: Path, device: str) -> None:
    from formats.models import Priors
    from spatial.depth.consistency import ConsistencyParams
    from spatial.fusion.tsdf import TSDFParams
    from spatial.phase3 import Phase3Config, run_phase3

    pri = Priors.model_validate_json((ws / "priors.json").read_text())
    cfg = Phase3Config(
        depth_source="mono",
        joint=True,
        device=device,
        cons_p=ConsistencyParams(k_neighbours=8, min_views=2, rel_thresh=0.06),
        downscale=1 if pri.width <= FULL_RES_MAX_WIDTH else 2,
        tsdf_p=TSDFParams(voxel=VOXEL_M, depth_trunc=DEPTH_TRUNC_M),
    )
    metrics = run_phase3(ws, run_dir / "phase3", cfg)
    if metrics["n_points"] < MIN_POINTS:
        raise UserError(
            "Not enough 3D detail could be recovered. Scan again with more light, moving "
            "sideways instead of only turning on the spot."
        )


def _room(ws: Path, run_dir: Path) -> Path:
    from spatial.room.planes import PlaneParams
    from spatial.room.run import run_room
    from spatial.spatial_map import write_spatial_map

    alignment = json.loads((ws / "alignment.json").read_text())
    cloud = run_dir / "phase3" / "fusion" / "cloud.ply"
    run_room(cloud, run_dir / "phase5", PlaneParams(**MONO_PLANES), "metric_priors", alignment)
    return write_spatial_map(
        ws, run_dir / "phase2", run_dir / "phase3", run_dir / "phase5", run_dir / "spatial_map"
    )


def run(scan: Path, progress: Progress) -> dict:
    from server import products

    bundle, run_dir, out = scan / "bundle", scan / "run", scan / "out"
    for stale in (bundle, scan / "scanbundle", run_dir, out):
        shutil.rmtree(stale, ignore_errors=True)
    device = _device()

    progress.start(UNPACK)
    ck = _unpack(scan, bundle)
    progress.finish(UNPACK)

    progress.start(CONVERT)
    ws = _convert(ck, scan, run_dir)
    progress.finish(CONVERT)

    progress.start(POSES)
    poses = _poses(ws, run_dir)
    progress.finish(POSES)

    progress.start(DEPTH)
    _depth(ws, run_dir, device)
    progress.finish(DEPTH)

    progress.start(ROOM)
    spatial_map = _room(ws, run_dir)
    progress.finish(ROOM)

    progress.start(PRODUCTS)
    summary = products.build(spatial_map, out) | {
        "pose_method": poses.get("method", "sfm"),
        "device": device,
        "photos_skipped": len(ck.skipped),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    progress.finish(PRODUCTS)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path)
    scan = ap.parse_args(argv).scan
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    progress = Progress(scan / "progress.json")
    _limit_load()
    try:
        run(scan, progress)
    except (UserError, CaptureKitError) as e:
        log.error("%s", e)
        progress.write(stage="failed", error=str(e), progress=progress.done)
        return 2
    except Exception as e:  # noqa: BLE001 - last resort: say something useful, keep the trace
        traceback.print_exc()
        msg = f"Processing stopped unexpectedly ({type(e).__name__}). Try again."
        progress.write(stage="failed", error=msg, progress=progress.done)
        return 1
    progress.write(stage="done", label="Done", progress=1.0)
    return 0


if __name__ == "__main__":
    sys.exit(main())
