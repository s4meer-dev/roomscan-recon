"""Products of a frame-set job (server.frames_job). Same viewer formats as room scans
(server.products: cloud.bin, mesh.bin, room.glb), plus:

  model.ply     the dense (or, as fallback, sparse) coloured point cloud, viewer frame
  cameras.json  every placed frame: position, rotation (camera->viewer, OpenCV axes), focal
  preview.png   a rendered view of the model for the app and dashboard cards
  summary.json  what the app shows; `metric: false` because a video gives no real scale

Viewer frame: Y-up, the model's lowest 1 % at y = 0, centred in x and z, model units."""

from __future__ import annotations

import json
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d

from server import products
from server.frameset import FrameSet

PREVIEW_SIZE = (720, 540)


class EmptyModel(ValueError):
    """Neither the dense nor the sparse reconstruction has a point."""


_Z_UP_TO_Y_UP = products._Z_UP_TO_Y_UP


def _origin(pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, lo[2]]), hi - lo


def _sparse_cloud(ws: Path) -> o3d.geometry.PointCloud:
    import pycolmap

    rec = pycolmap.Reconstruction(ws / "sparse" / "0")
    pts = [p for p in rec.points3D.values() if p.track.length() >= 3]
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.array([p.xyz for p in pts]).reshape(-1, 3))
    pcd.colors = o3d.utility.Vector3dVector(np.array([p.color for p in pts]).reshape(-1, 3) / 255)
    return pcd


def cameras(ws: Path, origin: np.ndarray, fs: FrameSet) -> dict:
    pri = json.loads((ws / "priors.json").read_text(encoding="utf-8"))
    poses = json.loads((ws / "poses_refined.json").read_text(encoding="utf-8"))
    out = []
    for fid in sorted(poses):
        T = np.asarray(poses[fid])
        R = _Z_UP_TO_Y_UP @ T[:3, :3]
        p = _Z_UP_TO_Y_UP @ (T[:3, 3] - origin)
        k = int(fid)
        out.append(
            {
                "id": fid,
                "file": fs.files[k],
                "t_ms": fs.t_ms[k],
                "position": np.round(p, 4).tolist(),
                "rotation": np.round(R, 5).tolist(),
            }
        )
    intr = pri["intrinsics"]
    return {
        "width": pri["width"],
        "height": pri["height"],
        "fx": intr["fx"],
        "fy": intr["fy"],
        "cameras": out,
    }


def render_preview(pts: np.ndarray, rgb: np.ndarray, cams: list[dict], path: Path) -> None:
    """Points (viewer frame) drawn far to near from above and outside the camera path."""
    if len(pts) < 50:
        return
    W, H = PREVIEW_SIZE
    centre = np.percentile(pts, 50, axis=0)
    radius = float(np.percentile(np.linalg.norm(pts - centre, axis=1), 95)) or 1.0
    mean_cam = np.mean([c["position"] for c in cams], axis=0) if cams else centre
    d = mean_cam - centre
    d[1] = 0
    if np.linalg.norm(d) < 0.25 * radius:  # cameras inside the scene (a room): a fixed corner
        d = np.array([1.0, 0.0, 1.0])
    d = d / np.linalg.norm(d)
    eye_dir = d * np.cos(np.radians(35)) + np.array([0.0, np.sin(np.radians(35)), 0.0])
    eye = centre + eye_dir * radius * 2.6
    fwd = (centre - eye) / np.linalg.norm(centre - eye)
    right = np.cross(fwd, [0.0, 1.0, 0.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, fwd)
    rel = pts - eye
    x, y, z = rel @ right, rel @ up, rel @ fwd
    f = 0.9 * W
    ok = z > 1e-3
    u = (W / 2 + f * x[ok] / z[ok]).astype(int)
    v = (H / 2 - f * y[ok] / z[ok]).astype(int)
    c, z = rgb[ok], z[ok]
    inside = (u >= 1) & (u < W - 1) & (v >= 1) & (v < H - 1)
    u, v, c, z = u[inside], v[inside], c[inside], z[inside]
    order = np.argsort(-z)
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (24, 22, 20)
    for du, dv in ((0, 0), (1, 0), (0, 1), (1, 1)):
        img[v[order] + dv, u[order] + du] = c[order][:, ::-1]
    cv2.imwrite(str(path), img)


def build(
    ws: Path,
    phase3: Path | None,
    out: Path,
    fs: FrameSet,
    align: dict,
    device: str,
    warnings: list[str],
) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    if phase3 is not None:
        pcd = o3d.io.read_point_cloud(str(phase3 / "fusion" / "cloud.ply"))
        mesh = products.clean_mesh(
            o3d.io.read_triangle_mesh(str(phase3 / "fusion" / "tsdf_mesh.ply"))
        )
    else:
        pcd, mesh = _sparse_cloud(ws), o3d.geometry.TriangleMesh()
    pts = np.asarray(pcd.points)
    if len(pts) == 0:
        raise EmptyModel("the model has no points")
    origin, extent = _origin(pts)
    n_points = products.write_cloud(pcd, origin, out / "cloud.bin")
    n_tris = 0
    if len(mesh.triangles):
        n_tris = products.write_mesh(mesh, origin, out / "mesh.bin")
        products.write_glb(mesh, origin, out / "room.glb")
    view = o3d.geometry.PointCloud()
    vp = (pts - origin) @ _Z_UP_TO_Y_UP.T
    view.points = o3d.utility.Vector3dVector(vp)
    view.colors = pcd.colors
    o3d.io.write_point_cloud(str(out / "model.ply"), view, write_ascii=False, compressed=False)
    cams = cameras(ws, origin, fs)
    (out / "cameras.json").write_text(json.dumps(cams), encoding="utf-8")
    rgb = (np.clip(np.asarray(pcd.colors), 0, 1) * 255).astype(np.uint8)
    if len(rgb) != len(vp):
        rgb = np.full((len(vp), 3), 190, np.uint8)
    render_preview(vp, rgb, cams["cameras"], out / "preview.png")
    summary = {
        "kind": "video",
        "metric": False,
        "dense": phase3 is not None,
        "floor_area_m2": None,
        "ceiling_height_m": None,
        "wall_count": 0,
        "perimeter_m": None,
        "volume_m3": None,
        "extent_m": None,
        "extent_units": [round(float(x), 3) for x in extent[[0, 2, 1]]],
        "photos_used": len(cams["cameras"]),
        "photos_total": len(fs.files),
        "points": n_points,
        "triangles": n_tris,
        "scale_confidence": None,
        "camera_up_agreement": align.get("camera_up_agreement"),
        "device": device,
        "warnings": warnings,
        "plan": {"outline": [], "edges_m": [], "source": None},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


__all__ = ["EmptyModel", "build", "cameras", "render_preview"]
