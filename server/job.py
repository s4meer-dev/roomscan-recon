"""One scan end to end, as its own process (`python -m server.job <scan dir>`): a crash or a
stuck GPU never takes the server down. Progress goes to progress.json (written atomically); the
exit code says whether it worked.

Two kinds of upload: a CaptureKit room scan (device poses, metric, floor plan) and a frame set
picked from any video on the phone (docs/FRAMES.md; server.frames_job).

Scan folder: upload.zip -> bundle/ (CaptureKit) -> scanbundle/ (v0.1) -> run/ -> out/"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shutil
import sys
import traceback
from pathlib import Path

from server import frames_job, frameset
from server.archive import ArchiveError, extract
from server.capturekit import CaptureKitError
from server.progress import Progress, Stage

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


UNPACK = Stage("unpack", "Checking the scan", 0.05)
CONVERT = Stage("convert", "Preparing photos", 0.10)
POSES = Stage("poses", "Refining camera positions", 0.45)
DEPTH = Stage("depth", "Building 3D geometry", 0.80)
ROOM = Stage("room", "Finding walls and floor", 0.88)
PRODUCTS = Stage("products", "Making the 3D model", 1.0)
PLAN = [UNPACK, CONVERT, POSES, DEPTH, ROOM, PRODUCTS]


class UserError(RuntimeError):
    """A failure the user can act on; the message is shown in the app as is."""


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


def _depth(ws: Path, run_dir: Path, device: str) -> dict:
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
    return metrics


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
    progress.metric(photos=len(ck.keyframes), source=ck.source, skipped=len(ck.skipped))
    progress.finish(UNPACK)

    progress.start(CONVERT)
    ws = _convert(ck, scan, run_dir)
    progress.finish(CONVERT)

    progress.start(POSES)
    poses = _poses(ws, run_dir)
    progress.metric(
        method=poses.get("method", "sfm"),
        registered=poses.get("registered"),
        frames=poses.get("n_frames"),
        reprojection_px=round(poses["mean_reproj_px"], 3) if "mean_reproj_px" in poses else None,
    )
    progress.finish(POSES)

    progress.start(DEPTH)
    m = _depth(ws, run_dir, device)
    progress.metric(frames_fused=m.get("n_frames"), points=m.get("n_points"), device=device)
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
    summary["kind"], summary["metric"] = "scan", True
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    progress.metric(points=summary["points"], triangles=summary["triangles"])
    progress.finish(PRODUCTS)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("scan", type=Path)
    scan = ap.parse_args(argv).scan
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(message)s")
    video = frameset.is_frame_set(scan / "upload.zip")
    progress = Progress(scan / "progress.json", frames_job.PLAN if video else PLAN)
    progress.write(stage="starting", label="Starting", progress=0.0)
    _limit_load()
    try:
        summary = frames_job.run(scan, progress) if video else run(scan, progress)
    except (UserError, frames_job.UserError, CaptureKitError) as e:
        log.error("%s", e)
        progress.fail(str(e))
        return 2
    except Exception as e:  # noqa: BLE001 - last resort: say something useful, keep the trace
        traceback.print_exc()
        progress.fail(f"Processing stopped unexpectedly ({type(e).__name__}). Try again.")
        return 1
    log.info("done: %d points, %d triangles", summary["points"], summary["triangles"])
    progress.complete()
    return 0


if __name__ == "__main__":
    sys.exit(main())
