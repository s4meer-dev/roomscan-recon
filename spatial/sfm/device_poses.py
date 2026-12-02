"""Phase 2 fallback: keep the device poses and only triangulate structure with them.

Used when SfM cannot register (nearly) all frames: a phone VIO trajectory is good to a few
centimetres, so a complete room on device poses beats a partial room on refined ones. Writes the
same files as `refine` (sparse/0, poses_refined.json, alignment.json, meta.json), and says so:
alignment.json has method = device_poses."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import numpy as np
import pycolmap

from formats.models import Priors
from spatial.geometry import rotation_aligning
from spatial.stage import record_stage


def _known_pose_model(db_path: Path, poses: dict[str, np.ndarray]) -> pycolmap.Reconstruction:
    """Reconstruction holding the database's cameras and images at the given T_world_camera."""
    rec = pycolmap.Reconstruction()
    db = pycolmap.Database.open(db_path)
    try:
        for cam in db.read_all_cameras():
            rec.add_camera_with_trivial_rig(cam)
        for img in db.read_all_images():
            T = poses.get(img.name)
            if T is None:
                continue
            image = pycolmap.Image(
                name=img.name,
                keypoints=np.asarray(db.read_keypoints(img.image_id))[:, :2],
                camera_id=img.camera_id,
                image_id=img.image_id,
            )
            T_cw = np.linalg.inv(T)
            rec.add_image_with_trivial_frame(image, pycolmap.Rigid3d(T_cw[:3, :4]))
    finally:
        db.close()
    return rec


def use_device_poses(ws: Path, run: Path, *, reason: str, seed: int = 0) -> dict:
    """Needs the feature database `refine` left in run/phase2/colmap (matches are reused)."""
    pri = Priors.model_validate_json((ws / "priors.json").read_text())
    if pri.pose_source == "none" or pri.gravity_world is None:
        raise ValueError("device poses need a pose prior and gravity")
    with record_stage("phase2_device_poses", run / "phase2", params={"reason": reason}) as rec:
        Rg = rotation_aligning(np.asarray(pri.gravity_world), np.array([0, 0, -1.0]))
        G = np.eye(4)
        G[:3, :3] = Rg
        poses = {
            Path(f.image).name: G @ np.asarray(f.T_world_camera)
            for f in pri.frames
            if f.T_world_camera is not None
        }
        db_path = run / "phase2" / "colmap" / "database.db"
        model = _known_pose_model(db_path, poses)
        out = ws / "sparse" / "0"
        if out.exists():
            shutil.rmtree(out)
        out.mkdir(parents=True)
        pycolmap.set_random_seed(seed)
        model = pycolmap.triangulate_points(model, db_path, ws / "images", out)
        model.write(out)
        by_stem = {Path(n).stem: T.tolist() for n, T in poses.items()}
        align = {
            "method": "device_poses",
            "reason": reason,
            "has_priors": True,
            "pose_source": pri.pose_source,
            "registered": len(by_stem),
            "n_frames": len(pri.frames),
            "unregistered": sorted(f.id for f in pri.frames if f.id not in by_stem),
            "metric": True,
            "gravity_aligned": True,
            "R_world_prior": Rg.tolist(),
        }
        (ws / "poses_refined.json").write_text(json.dumps(by_stem))
        (ws / "alignment.json").write_text(json.dumps(align, indent=1))
        n_pts = model.num_points3D()
        rec.metrics |= {
            "registered": len(by_stem),
            "n_frames": len(pri.frames),
            "reg_ratio": len(by_stem) / len(pri.frames),
            "n_points3D": n_pts,
            "mean_reproj_px": float(model.compute_mean_reprojection_error()) if n_pts else None,
        }
        rec.notes.append(f"device poses kept: {reason}")
        for p in [ws / "poses_refined.json", ws / "alignment.json"]:
            rec.add_output(p)
        return align | rec.metrics


__all__ = ["use_device_poses"]
