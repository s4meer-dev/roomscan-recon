"""A frame set (docs/FRAMES.md) -> 3D model, with no device poses.

1. COLMAP (pycolmap) self-calibrates: SIFT, sequential or exhaustive matching, incremental
   mapping that refines focal length and radial distortion (a gallery video has no known lens).
2. The model is put in a viewer-friendly frame: gravity is unknown, so "up" is the cameras'
   average up direction (people hold phones upright), and the scale is set so the median
   scene depth is SCENE_DEPTH units. The result is NOT metric; summary.json says so.
3. Images are undistorted and written as a spatial workspace, so the same mono-depth + joint
   alignment + consistency + TSDF code as room scans (spatial.phase3) builds the dense model.

Scan folder: upload.zip -> frames/ (+ frames.json) -> run/ (colmap, workspace, phase3) -> out/"""

from __future__ import annotations

import json
import logging
import os
import shutil
from pathlib import Path

import numpy as np

from server import frameset
from server.archive import ArchiveError, extract
from server.progress import Progress, Stage

log = logging.getLogger("roomscan.frames")

UNPACK = Stage("unpack", "Checking the frames", 0.03)
FEATURES = Stage("features", "Finding features", 0.15)
MATCHING = Stage("matching", "Matching frames", 0.30)
SPARSE = Stage("sparse", "Solving camera positions", 0.50)
UNDISTORT = Stage("undistort", "Removing lens distortion", 0.54)
DEPTH = Stage("depth", "Estimating depth and fusing", 0.90)
EXPORT = Stage("export", "Making the 3D model", 1.0)
PLAN = [UNPACK, FEATURES, MATCHING, SPARSE, UNDISTORT, DEPTH, EXPORT]

MAX_IMAGE_SIZE = 1600  # SIFT runs at this long side at most
EXHAUSTIVE_MAX = 80  # up to this many frames every pair is matched; more: sequential (quadratic)
SEQ_OVERLAP = 12
MIN_REGISTERED = 0.5  # share of frames SfM must place, else the video is refused
MIN_REGISTERED_ABS = 12
SCENE_DEPTH = 2.0  # median camera-to-surface distance after normalisation (model units)
VOXEL = 0.015  # TSDF voxel in model units (0.75 % of the median depth)
DEPTH_TRUNC = 7.0
FULL_RES_MAX_WIDTH = 900
MIN_POINTS = 1500
# A video's frames are consecutive: a camera far from its neighbours in time was placed wrongly
# (SfM ambiguity, e.g. turning on the spot). Far = JUMP_STEPS x the typical step AND
# JUMP_DEPTH x the median scene depth from the median of its +-JUMP_WINDOW neighbours.
JUMP_WINDOW, JUMP_STEPS, JUMP_DEPTH = 3, 12.0, 0.15


class UserError(RuntimeError):
    """A failure the user can act on; the message is shown as is."""


def _threads() -> int:
    try:
        return max(1, int(os.environ["ROOMSCAN_JOB_THREADS"]))
    except (KeyError, ValueError):
        return -1


def _T_world_cam(img) -> np.ndarray:
    T = np.eye(4)
    T[:3, :] = img.cam_from_world().inverse().matrix()
    return T


# --- 1. unpack ---------------------------------------------------------------------------------
def unpack(scan: Path, dest: Path) -> frameset.FrameSet:
    try:
        extract(scan / "upload.zip", dest)
    except ArchiveError as e:
        raise UserError(f"The upload is damaged ({e}). Send the video again.") from e
    try:
        return frameset.load(dest)
    except frameset.FramesError as e:
        shutil.rmtree(dest, ignore_errors=True)  # nothing unverified stays around to be shown
        raise UserError(str(e)) from e


# --- 2.-4. structure from motion ---------------------------------------------------------------
def _colmap_images(fs: frameset.FrameSet, dst: Path) -> list[str]:
    """Frames under neutral names 000000.jpg..., hard-linked when possible."""
    dst.mkdir(parents=True, exist_ok=True)
    names = []
    for k, rel in enumerate(fs.files):
        name = f"{k:06d}.jpg"
        try:
            os.link(fs.root / rel, dst / name)
        except OSError:
            shutil.copy2(fs.root / rel, dst / name)
        names.append(name)
    return names


def features(fs: frameset.FrameSet, work: Path, progress: Progress) -> tuple[Path, Path, list[str]]:
    import pycolmap

    images, db = work / "images", work / "database.db"
    names = _colmap_images(fs, images)
    f = fs.focal_px or 1.2 * max(fs.width, fs.height)  # COLMAP's own default guess
    reader = pycolmap.ImageReaderOptions()
    reader.camera_model = "SIMPLE_RADIAL"
    reader.camera_params = f"{f},{fs.width / 2},{fs.height / 2},0"
    ext = pycolmap.FeatureExtractionOptions()
    ext.max_image_size = MAX_IMAGE_SIZE
    ext.num_threads = _threads()
    pycolmap.set_random_seed(0)
    pycolmap.extract_features(
        db,
        images,
        image_names=names,
        camera_mode=pycolmap.CameraMode.SINGLE,
        reader_options=reader,
        extraction_options=ext,
    )
    d = pycolmap.Database.open(db)
    try:
        progress.metric(
            frames=len(names),
            keypoints_per_frame=round(d.num_keypoints() / max(1, d.num_images())),
            focal_guess_px=round(f, 1),
            focal_source="phone" if fs.focal_px else "default",
        )
    finally:
        d.close()
    return images, db, names


def matching(db: Path, n: int, progress: Progress) -> None:
    import pycolmap

    if n <= EXHAUSTIVE_MAX:
        mode = "exhaustive"
        pycolmap.match_exhaustive(db)
    else:
        mode = "sequential"
        seq = pycolmap.SequentialPairingOptions()
        seq.overlap, seq.quadratic_overlap = SEQ_OVERLAP, True
        pycolmap.match_sequential(db, pairing_options=seq)
    d = pycolmap.Database.open(db)
    try:
        progress.metric(
            mode=mode,
            pairs_matched=d.num_matched_image_pairs(),
            pairs_verified=d.num_verified_image_pairs(),
        )
    finally:
        d.close()


def sparse(db: Path, images: Path, out: Path, n: int, progress: Progress):
    import pycolmap

    opts = pycolmap.IncrementalPipelineOptions()
    opts.ba_refine_focal_length = True
    opts.ba_refine_principal_point = False
    opts.ba_refine_extra_params = True
    opts.multiple_models = True
    opts.random_seed = 0
    opts.num_threads = _threads()
    pycolmap.set_random_seed(0)
    placed = [0]

    def next_image():
        placed[0] += 1
        progress.within(min(placed[0] / n, 0.99), f"{min(placed[0] + 1, n)} of {n} frames placed")

    out.mkdir(parents=True, exist_ok=True)
    models = pycolmap.incremental_mapping(
        db,
        images,
        out,
        options=opts,
        initial_image_pair_callback=next_image,
        next_image_callback=next_image,
    )
    if not models:
        raise UserError(
            "The camera path could not be worked out. Move slower, keep more of the subject in "
            "view between steps, and avoid plain walls or shiny surfaces."
        )
    model = max(models.values(), key=lambda r: r.num_reg_images())
    dropped = drop_jumps(model)
    reg = model.num_reg_images()
    cam = next(iter(model.cameras.values()))
    progress.metric(
        registered=reg,
        dropped_jumps=len(dropped),
        frames=n,
        points=model.num_points3D(),
        reprojection_px=round(float(model.compute_mean_reprojection_error()), 3),
        track_length=round(float(model.compute_mean_track_length()), 2),
        focal_px=round(float(cam.params[0]), 1),
        radial_k1=round(float(cam.params[3]), 4),
        models=len(models),
    )
    if reg < max(MIN_REGISTERED_ABS, MIN_REGISTERED * n):
        raise UserError(
            f"Only {reg} of {n} frames could be placed in 3D. Record again more slowly, with "
            "steady light, keeping the subject in view the whole time."
        )
    return model


def _median_depth(model) -> float:
    """Median depth of the observed 3D points over all placed cameras (model units)."""
    pts = {pid: p.xyz for pid, p in model.points3D.items()}
    depths = []
    for img in model.images.values():
        if not img.has_pose:
            continue
        T_cw = np.linalg.inv(_T_world_cam(img))
        X = np.array([pts[p.point3D_id] for p in img.points2D if p.has_point3D()]).reshape(-1, 3)
        if len(X):
            depths.append((X @ T_cw[:3, :3].T + T_cw[:3, 3])[:, 2])
    z = np.concatenate(depths) if depths else np.zeros(0)
    z = z[z > 0]
    return float(np.median(z)) if len(z) else 1.0


def jump_outliers(centres: np.ndarray, depth: float) -> list[int]:
    """Indices (video order) of cameras far from the median of their neighbours in time."""
    n = len(centres)
    if n < 2 * JUMP_WINDOW + 1:
        return []
    step = float(np.median(np.linalg.norm(np.diff(centres, axis=0), axis=1)))
    limit = max(JUMP_STEPS * step, JUMP_DEPTH * depth)
    out = []
    for i in range(n):
        nb = [j for j in range(max(0, i - JUMP_WINDOW), min(n, i + JUMP_WINDOW + 1)) if j != i]
        if np.linalg.norm(centres[i] - np.median(centres[nb], axis=0)) > limit:
            out.append(i)
    return out


def drop_jumps(model) -> list[str]:
    """Deregisters cameras that jump away from the video path; returns their image names."""
    imgs = sorted((i for i in model.images.values() if i.has_pose), key=lambda i: i.name)
    centres = np.array([_T_world_cam(i)[:3, 3] for i in imgs])
    bad = [imgs[k] for k in jump_outliers(centres, _median_depth(model))]
    for img in bad:
        log.warning("dropping %s: it jumps away from the camera path", img.name)
        model.deregister_frame(img.frame_id)
    return [i.name for i in bad]


def normalise(model) -> dict:
    """Up = the cameras' mean up direction -> +Z; median scene depth -> SCENE_DEPTH; cameras
    centred at the origin. Returns what was done (written to alignment.json)."""
    import pycolmap

    Ts = [_T_world_cam(i) for i in model.images.values() if i.has_pose]
    up = -np.mean([T[:3, 1] for T in Ts], axis=0)  # OpenCV camera y points down
    norm = float(np.linalg.norm(up))
    up = up / norm if norm > 1e-6 else np.array([0.0, 0.0, 1.0])
    from spatial.geometry import rotation_aligning

    R = rotation_aligning(up, np.array([0.0, 0.0, 1.0]))
    s = SCENE_DEPTH / _median_depth(model)
    centre = np.median([T[:3, 3] for T in Ts], axis=0)
    t = -s * (R @ centre)
    model.transform(pycolmap.Sim3d(s, pycolmap.Rotation3d(R), t.reshape(3, 1)))
    return {
        "metric": False,
        "gravity_aligned": False,
        "up_from": "mean camera up",
        "camera_up_agreement": round(norm, 3),  # 1 = all cameras held the same way up
        "scale_from": f"median scene depth = {SCENE_DEPTH} units",
        "scale_factor": s,
        "note": "frame set: pose-free SfM, arbitrary scale",
    }


# --- 5. undistorted workspace ------------------------------------------------------------------
def workspace(model, images: Path, work: Path, ws: Path, fs: frameset.FrameSet, align: dict):
    """Undistort and write the spatial workspace phase3 reads: images/, sparse/0, priors.json,
    poses_refined.json, alignment.json."""
    import pycolmap

    from formats.models import FramePrior, Intrinsics, Priors

    raw = work / "sparse_norm"
    shutil.rmtree(raw, ignore_errors=True)
    raw.mkdir(parents=True)
    model.write(raw)
    und = work / "undistorted"
    shutil.rmtree(und, ignore_errors=True)
    pycolmap.undistort_images(und, raw, images)
    shutil.rmtree(ws, ignore_errors=True)
    (ws / "sparse").mkdir(parents=True)
    shutil.move(str(und / "images"), str(ws / "images"))
    shutil.move(str(und / "sparse"), str(ws / "sparse" / "0"))
    rec = pycolmap.Reconstruction(ws / "sparse" / "0")
    cam = next(iter(rec.cameras.values()))
    fx, fy, cx, cy = (
        (float(v) for v in cam.params[:4])
        if cam.model.name == "PINHOLE"
        else (
            float(cam.params[0]),
            float(cam.params[0]),
            float(cam.params[1]),
            float(cam.params[2]),
        )
    )
    frames, poses = [], {}
    for img in sorted(rec.images.values(), key=lambda i: i.name):
        if not img.has_pose:
            continue
        fid = Path(img.name).stem
        k = int(fid)
        T = _T_world_cam(img)
        poses[fid] = T.tolist()
        frames.append(
            FramePrior(id=fid, timestamp_ns=fs.t_ms[k] * 1_000_000, image=f"images/{img.name}")
        )
    pri = Priors(
        width=int(cam.width),
        height=int(cam.height),
        intrinsics=Intrinsics(fx=fx, fy=fy, cx=cx, cy=cy),
        frames=frames,
        pose_source="none",
        gravity_world=None,
        gravity_source="none",
        depth_source="none",
    )
    (ws / "priors.json").write_text(pri.model_dump_json(indent=1), encoding="utf-8")
    (ws / "poses_refined.json").write_text(json.dumps(poses), encoding="utf-8")
    (ws / "alignment.json").write_text(json.dumps(align, indent=1), encoding="utf-8")
    return pri


# --- 6. dense ----------------------------------------------------------------------------------
def dense(ws: Path, out: Path, width: int, device: str, progress: Progress) -> dict:
    from spatial.depth.consistency import ConsistencyParams
    from spatial.depth.masks import MaskParams
    from spatial.fusion.tsdf import TSDFParams
    from spatial.phase3 import Phase3Config, run_phase3

    cfg = Phase3Config(
        depth_source="mono",
        joint=True,
        device=device,
        upright=False,  # frames are already upright
        cons_p=ConsistencyParams(k_neighbours=8, min_views=2, rel_thresh=0.06),
        mask_p=MaskParams(min_m=0.05, max_m=4 * SCENE_DEPTH + 2),
        downscale=1 if width <= FULL_RES_MAX_WIDTH else 2,
        tsdf_p=TSDFParams(voxel=VOXEL, depth_trunc=DEPTH_TRUNC),
    )
    m = run_phase3(ws, out, cfg)
    t = m.get("timings", {})
    progress.metric(
        frames_fused=m.get("n_frames"),
        points=m.get("n_points"),
        mesh_vertices=m.get("n_mesh_vertices"),
        kept_after_consistency=round(m["consistency_kept_fraction"], 3)
        if m.get("consistency_kept_fraction") is not None
        else None,
        depth_ms_per_frame=round(t["mono_inference_ms_per_frame"], 1)
        if t.get("mono_inference_ms_per_frame")
        else None,
        device=device,
    )
    return m


def _device() -> str:
    try:
        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"
    except ImportError:
        return "cpu"


def run(scan: Path, progress: Progress) -> dict:
    from server import model_products

    frames_dir, run_dir, out = scan / "frames", scan / "run", scan / "out"
    for stale in (frames_dir, run_dir, out):
        shutil.rmtree(stale, ignore_errors=True)
    work, ws = run_dir / "colmap", run_dir / "workspace"
    device = _device()

    progress.start(UNPACK)
    fs = unpack(scan, frames_dir)
    sel = fs.doc.get("selection") if isinstance(fs.doc.get("selection"), dict) else {}
    progress.metric(
        frames=len(fs.files),
        size=f"{fs.width}x{fs.height}",
        picked_on_phone_from=sel.get("candidates"),
    )
    progress.finish(UNPACK)

    progress.start(FEATURES)
    images, db, names = features(fs, work, progress)
    progress.finish(FEATURES)

    progress.start(MATCHING)
    matching(db, len(names), progress)
    progress.finish(MATCHING)

    progress.start(SPARSE)
    model = sparse(db, images, work / "sparse", len(names), progress)
    align = normalise(model)
    progress.finish(SPARSE)

    progress.start(UNDISTORT)
    pri = workspace(model, images, work, ws, fs, align)
    progress.metric(width=pri.width, height=pri.height, focal_px=round(pri.intrinsics.fx, 1))
    progress.finish(UNDISTORT)

    progress.start(DEPTH)
    warnings: list[str] = []
    reason = None
    try:
        m = dense(ws, run_dir / "phase3", pri.width, device, progress)
        dense_ok = m.get("n_points", 0) >= MIN_POINTS
    except Exception as e:  # noqa: BLE001 - the sparse model is still a real result
        log.warning("dense reconstruction failed", exc_info=True)
        dense_ok, reason = False, f"{type(e).__name__}: {e}"[:200]
    if not dense_ok:
        oom = reason is not None and ("out of memory" in reason.lower() or "MemoryError" in reason)
        warnings.append(
            "Only a sparse point cloud could be built: the computer ran out of memory."
            if oom
            else "Only a sparse point cloud could be built: film with more light and texture."
        )
        progress.metric(error=reason or "too few points after depth fusion")
        progress.finish(DEPTH, state="failed")
    else:
        progress.finish(DEPTH)

    progress.start(EXPORT)
    try:
        summary = model_products.build(
            ws, run_dir / "phase3" if dense_ok else None, out, fs, align, device, warnings
        )
    except model_products.EmptyModel as e:
        raise UserError(
            "No 3D points could be recovered from this video. Film a textured subject in good "
            "light while moving around it."
        ) from e
    progress.metric(
        points=summary["points"], triangles=summary["triangles"], files=len(list(out.iterdir()))
    )
    progress.finish(EXPORT)
    return summary


__all__ = ["PLAN", "UserError", "normalise", "run"]
