"""Phone-sized results from a finished SpatialMap. Everything here is a view of the pipeline's
own outputs: nothing is invented, and a product that cannot be made is left out.

Binary files are little-endian, Y-up metres, floor at y = 0, centred on the room in x and z:
  cloud.bin  b"RSPC" u32 version, u32 n, then n x (f32 x, y, z, u8 r, g, b, a)
  mesh.bin   b"RSMH" u32 version, u32 nv, u32 nt, nv x (f32 x, y, z, f32 nx, ny, nz, u8 rgba),
             then nt x 3 x u32
"""

from __future__ import annotations

import json
import struct
from pathlib import Path

import cv2
import numpy as np
import open3d as o3d
import trimesh

from export.floorplan import measurements, write_dxf, write_svg
from export.geometry import edge_lengths
from formats.spatial_map import SpatialMap, load_spatial_map

FORMAT_VERSION = 1
MAX_POINTS = 220_000
MAX_TRIANGLES = 160_000
TOPDOWN_PX_PER_M = 120
TOPDOWN_MAX_PX = 1400
_Z_UP_TO_Y_UP = np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]])


def _viewer_frame(sm: SpatialMap, pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Origin (Z-up world) that the viewer files are centred on, and the room's extent."""
    lo, hi = np.percentile(pts, 1, axis=0), np.percentile(pts, 99, axis=0)
    floor = sm.room.floor_z if sm.room.floor_z is not None else float(lo[2])
    return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, floor]), hi - lo


def _to_viewer(pts: np.ndarray, origin: np.ndarray) -> np.ndarray:
    return ((pts - origin) @ _Z_UP_TO_Y_UP.T).astype("<f4")


def _rgba(colors: np.ndarray, n: int) -> np.ndarray:
    out = np.full((n, 4), 255, np.uint8)
    out[:, :3] = (np.clip(colors, 0, 1) * 255).round() if len(colors) == n else 190
    return out


def write_cloud(pcd: o3d.geometry.PointCloud, origin: np.ndarray, path: Path) -> int:
    n = len(pcd.points)
    if n > MAX_POINTS:
        idx = np.random.default_rng(0).choice(n, MAX_POINTS, replace=False)
        pcd = pcd.select_by_index(np.sort(idx).tolist())
        n = len(pcd.points)
    rec = np.zeros(n, dtype=[("p", "<f4", 3), ("c", "u1", 4)])
    rec["p"] = _to_viewer(np.asarray(pcd.points), origin)
    rec["c"] = _rgba(np.asarray(pcd.colors), n)
    path.write_bytes(b"RSPC" + struct.pack("<II", FORMAT_VERSION, n) + rec.tobytes())
    return n


def clean_mesh(mesh: o3d.geometry.TriangleMesh) -> o3d.geometry.TriangleMesh:
    """Drop floating fragments, then decimate to what a phone GPU draws smoothly."""
    if len(mesh.triangles) == 0:
        return mesh
    labels, counts, _ = mesh.cluster_connected_triangles()
    labels, counts = np.asarray(labels), np.asarray(counts)
    mesh.remove_triangles_by_mask(counts[labels] < max(50, 0.002 * len(labels)))
    mesh.remove_unreferenced_vertices()
    if len(mesh.triangles) > MAX_TRIANGLES:
        mesh = mesh.simplify_quadric_decimation(MAX_TRIANGLES)
    mesh.remove_degenerate_triangles()
    mesh.remove_unreferenced_vertices()
    mesh.compute_vertex_normals()
    return mesh


def write_mesh(mesh: o3d.geometry.TriangleMesh, origin: np.ndarray, path: Path) -> int:
    nv, nt = len(mesh.vertices), len(mesh.triangles)
    rec = np.zeros(nv, dtype=[("p", "<f4", 3), ("n", "<f4", 3), ("c", "u1", 4)])
    rec["p"] = _to_viewer(np.asarray(mesh.vertices), origin)
    rec["n"] = (np.asarray(mesh.vertex_normals) @ _Z_UP_TO_Y_UP.T).astype("<f4")
    rec["c"] = _rgba(np.asarray(mesh.vertex_colors), nv)
    head = b"RSMH" + struct.pack("<III", FORMAT_VERSION, nv, nt)
    path.write_bytes(head + rec.tobytes() + np.asarray(mesh.triangles, "<u4").tobytes())
    return nt


def write_glb(mesh: o3d.geometry.TriangleMesh, origin: np.ndarray, path: Path) -> None:
    nv = len(mesh.vertices)
    tm = trimesh.Trimesh(
        vertices=_to_viewer(np.asarray(mesh.vertices), origin),
        faces=np.asarray(mesh.triangles),
        vertex_colors=_rgba(np.asarray(mesh.vertex_colors), nv),
        process=False,
    )
    path.write_bytes(tm.export(file_type="glb"))


def write_topdown(pcd: o3d.geometry.PointCloud, sm: SpatialMap, path: Path) -> None:
    """Coloured plan view: the highest point per pixel, with the ceiling removed."""
    P, C = np.asarray(pcd.points), np.asarray(pcd.colors)
    z0 = sm.room.floor_z if sm.room.floor_z is not None else float(np.percentile(P[:, 2], 2))
    top = sm.room.ceiling_z if sm.room.ceiling_z is not None else z0 + 2.4
    keep = (P[:, 2] > z0 - 0.2) & (P[:, 2] < min(top - 0.35, z0 + 2.0))
    P, C = P[keep], C[keep]
    if len(P) < 100:
        return
    lo, hi = np.percentile(P[:, :2], 0.5, axis=0) - 0.2, np.percentile(P[:, :2], 99.5, axis=0) + 0.2
    scale = min(TOPDOWN_PX_PER_M, TOPDOWN_MAX_PX / float((hi - lo).max()))
    w, h = (np.ceil((hi - lo) * scale).astype(int) + 1).tolist()
    xy = ((P[:, :2] - lo) * scale).astype(int)
    ok = (xy >= 0).all(1) & (xy[:, 0] < w) & (xy[:, 1] < h)
    xy, C, z = xy[ok], C[ok], P[ok, 2]
    order = np.argsort(z)
    img = np.zeros((h, w, 4), np.uint8)
    img[h - 1 - xy[order, 1], xy[order, 0]] = np.c_[
        (C[order][:, ::-1] * 255).astype(np.uint8), np.full(len(order), 255, np.uint8)
    ]
    grown = cv2.dilate(img, np.ones((3, 3), np.uint8))
    cv2.imwrite(str(path), np.where(img[..., 3:] > 0, img, grown))


def plan(sm: SpatialMap) -> dict:
    """Floor plan for the app: outline and wall lengths. Empty outline when none was found."""
    poly = np.asarray(sm.room.floor_polygon, float).reshape(-1, 2)
    if len(poly) < 3:
        return {"outline": [], "edges_m": [], "source": sm.room.floor_polygon_source}
    return {
        "outline": (poly - poly.min(0)).round(3).tolist(),
        "edges_m": [round(x, 3) for x in edge_lengths(poly)],
        "source": sm.room.floor_polygon_source,
    }


def build(spatial_map: Path, out: Path) -> dict:
    """Write every product to `out`; returns the summary shown in the app."""
    out.mkdir(parents=True, exist_ok=True)
    sm = load_spatial_map(spatial_map, verify_hashes=False)  # written by this very job
    pcd = o3d.io.read_point_cloud(str(spatial_map / "fused_cloud.ply"))
    if len(pcd.points) == 0:
        raise ValueError("the fused point cloud is empty")
    origin, extent = _viewer_frame(sm, np.asarray(pcd.points))
    n_points = write_cloud(pcd, origin, out / "cloud.bin")
    mesh = clean_mesh(o3d.io.read_triangle_mesh(str(spatial_map / "tsdf_mesh.ply")))
    n_tris = 0
    if len(mesh.triangles):
        n_tris = write_mesh(mesh, origin, out / "mesh.bin")
        write_glb(mesh, origin, out / "room.glb")
    write_topdown(pcd, sm, out / "topdown.png")

    room, q = sm.room, sm.quality
    floor_plan = plan(sm)
    summary = {
        "floor_area_m2": room.floor_area_m2,
        "ceiling_height_m": room.ceiling_height_m,
        "wall_count": len(room.wall_ids),
        "perimeter_m": None,
        "volume_m3": None,
        "extent_m": [round(float(x), 3) for x in extent],
        "photos_used": q.registered,
        "photos_total": q.n_frames,
        "points": n_points,
        "triangles": n_tris,
        "scale_confidence": room.scale_confidence,
        "warnings": q.warnings,
        "plan": floor_plan,
    }
    if floor_plan["outline"]:
        m = measurements(sm)
        summary["perimeter_m"], summary["volume_m3"] = m["perimeter_m"], m["volume_m3"]
        write_svg(sm, out / "plan.svg")
        write_dxf(sm, out / "plan.dxf")
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    return summary


__all__ = ["build", "clean_mesh", "plan", "write_cloud", "write_mesh"]
