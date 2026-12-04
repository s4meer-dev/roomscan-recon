"""Phase 3 light tests: measured behaviour of alignment, masks, consistency, fusion parity."""

from dataclasses import replace

import numpy as np
import pytest

from spatial.depth.align import AlignParams, apply_alignment, fit_scale, smooth_scales
from spatial.depth.consistency import (
    ConsistencyParams,
    consistency_mask,
    consistency_masks_torch,
    select_neighbours,
)
from spatial.depth.masks import MaskParams, build_mask


@pytest.mark.light
@pytest.mark.parametrize("kind", ["metric", "inverse_relative"])
def test_alignment_recovers_scale_with_20pct_outliers(kind):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.5, 5.0, 500)  # metric sparse depths
    s_true, t_true = 1.37, 0.08
    if kind == "metric":
        p = z / s_true
    else:  # 1/z = s*p + t
        p = (1 / z - t_true) / s_true
    p = p * rng.normal(1, 0.005, len(p))  # 0.5 % prediction noise
    out = rng.random(len(z)) < 0.20  # 20 % gross outliers
    z_obs = z.copy()
    z_obs[out] *= rng.uniform(1.5, 3.0, out.sum())
    r = fit_scale(z_obs, p, kind, AlignParams())
    assert r["status"] == "ok"
    assert abs(r["scale"] - s_true) / s_true < 0.01
    d = apply_alignment(p, kind, r["scale"], r["shift"])
    assert np.median(np.abs(d[~out] - z[~out]) / z[~out]) < 0.01


@pytest.mark.light
def test_alignment_rejects_frames_with_too_few_points():
    r = fit_scale(np.array([1.0, 2.0]), np.array([0.5, 1.0]), "metric", AlignParams())
    assert r["status"] == "rejected_few_points"


S_TRUE, T_TRUE = 1.37, 0.08
GOLDEN_RANSAC = {
    "metric": {
        "scale": 1.3702025154700532,
        "shift": 0.0,
        "inliers": 386,
        "n_points": 500,
        "residual_m": 0.0071738907015459485,
        "status": "ok",
    },
    "inverse_relative": {
        "scale": 1.370369498626998,
        "shift": 0.07998497721684573,
        "inliers": 386,
        "n_points": 500,
        "residual_m": 0.005426986373969767,
        "status": "ok",
    },
}


def _align_data(kind, outliers):
    rng = np.random.default_rng(0)
    z = rng.uniform(0.5, 5.0, 500)
    p = z / S_TRUE if kind == "metric" else (1 / z - T_TRUE) / S_TRUE
    p = p * rng.normal(1, 0.005, len(p))
    out = rng.random(len(z)) < 0.20
    z_obs = z.copy()
    if outliers:
        z_obs[out] *= rng.uniform(1.5, 3.0, out.sum())
    return z_obs, p


@pytest.mark.light
@pytest.mark.parametrize("kind", ["metric", "inverse_relative"])
def test_alignment_default_is_ransac_and_unchanged(kind):
    z, p = _align_data(kind, True)
    a = fit_scale(z, p, kind, AlignParams())
    b = fit_scale(z, p, kind, AlignParams(method="ransac"))
    assert a == b  # the default IS ransac: identical on the same machine
    # Golden values were recorded on one machine; other BLAS/CPU builds differ in the last bits.
    gold = GOLDEN_RANSAC[kind]
    assert a.keys() == gold.keys()
    for k, v in gold.items():
        assert a[k] == (pytest.approx(v, rel=1e-9) if isinstance(v, float) else v), k


@pytest.mark.light
@pytest.mark.parametrize("kind", ["metric", "inverse_relative"])
def test_lstsq_recovers_scale_on_clean_noisy_data(kind):
    z, p = _align_data(kind, False)
    r = fit_scale(z, p, kind, AlignParams(method="lstsq"))
    assert r["status"] == "ok"
    assert abs(r["scale"] - S_TRUE) / S_TRUE < 0.01


@pytest.mark.light
@pytest.mark.parametrize("kind", ["metric", "inverse_relative"])
def test_lstsq_is_worse_than_ransac_with_outliers(kind):
    z, p = _align_data(kind, True)
    err = {}
    for m in ("ransac", "lstsq"):
        r = fit_scale(z, p, kind, AlignParams(method=m))
        err[m] = abs(r["scale"] - S_TRUE) / S_TRUE if r["scale"] is not None else np.inf
    assert err["lstsq"] > err["ransac"]


@pytest.mark.light
def test_lstsq_rejects_few_points_and_degenerate_inputs():
    prm = AlignParams(method="lstsq")
    r = fit_scale(np.array([1.0, 2.0]), np.array([0.5, 1.0]), "metric", prm)
    assert r["status"] == "rejected_few_points"
    z = np.full(50, 2.0)
    p = np.full(50, 0.5)  # constant p: rank-deficient inverse fit
    r = fit_scale(z, p, "inverse_relative", prm)
    assert r["status"] == "rejected_few_points" and r["scale"] is None


@pytest.mark.light
def test_align_method_is_validated():
    with pytest.raises(ValueError):
        AlignParams(method="x")
    with pytest.raises(ValueError):
        replace(AlignParams(), method="x")


@pytest.mark.light
def test_phase3_hash_keeps_default_and_separates_lstsq():
    import importlib.util
    from pathlib import Path

    from spatial.phase3 import Phase3Config

    # Load by path: a third-party `benchmarks` package in site-packages can shadow ours.
    path = Path(__file__).resolve().parents[1] / "benchmarks" / "phase3.py"
    try:
        spec = importlib.util.spec_from_file_location("_bench_phase3_hash", path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    except Exception as e:  # heavy benchmark imports unavailable
        pytest.skip(f"benchmarks/phase3.py not importable: {e}")
    RUNS, _hash = mod.RUNS, mod._hash
    assert _hash(vars(Phase3Config())) == "8df38508911251f8"
    assert _hash(vars(RUNS["R5"])) == "4a646f7a229c24aa"
    cfg = Phase3Config()
    lst = replace(cfg, align_p=replace(cfg.align_p, method="lstsq"))
    assert _hash(vars(lst)) != _hash(vars(cfg))


@pytest.mark.light
def test_temporal_smoothing_removes_scale_spike():
    s = [1.0, 1.01, 0.99, 1.6, 1.0, 1.02, None, 0.98]
    sm = smooth_scales(s, 5)
    assert abs(sm[3] - 1.0) < 0.03 and sm[6] is None


def _wall_scene(n=6, W=96, H=72, f=80.0):
    """Cameras translating sideways in front of a wall at z=2 (camera z forward)."""
    K = np.array([[f, 0, W / 2 - 0.5], [0, f, H / 2 - 0.5], [0, 0, 1]])
    T = []
    for k in range(n):
        M = np.eye(4)
        M[0, 3] = 0.05 * k
        T.append(M)
    depths = [np.full((H, W), 2.0, np.float32) for _ in T]
    return K, T, depths


@pytest.mark.light
def test_consistency_removes_injected_inconsistent_depth():
    K, T, depths = _wall_scene()
    bad = np.zeros_like(depths[2], bool)
    bad[20:40, 30:60] = True
    depths[2][bad] = 2.4  # 20 % wrong in one frame only
    valid = [d > 0 for d in depths]
    p = ConsistencyParams(k_neighbours=4, min_views=2, rel_thresh=0.03, min_baseline_m=0.01)
    neigh = select_neighbours(T, p)
    m, _ = consistency_mask(2, depths, valid, T, K, neigh[2], p)
    assert not m[bad].any()  # every injected pixel removed
    good_checked = ~bad
    good_checked[:, -12:] = False  # right border: may leave all neighbours
    assert m[good_checked].mean() > 0.95


@pytest.mark.light
@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_consistency_on_torch_matches_numpy(device):
    torch = pytest.importorskip("torch")
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("no CUDA GPU")
    K, T, depths = _wall_scene()
    depths[2][20:40, 30:60] = 2.4
    rng = np.random.default_rng(0)
    depths[4] = depths[4] * rng.uniform(0.95, 1.05, depths[4].shape).astype(np.float32)
    valid = [d > 0 for d in depths]
    p = ConsistencyParams(k_neighbours=4, min_views=2, rel_thresh=0.03, min_baseline_m=0.01)
    neigh = select_neighbours(T, p)
    got = consistency_masks_torch(depths, valid, T, K, neigh, p, device)
    for i in range(len(depths)):
        want, wst = consistency_mask(i, depths, valid, T, K, neigh[i], p)
        m, st = got[i]
        assert (m != want).mean() < 1e-3, i  # equal up to last-bit rounding of a pixel index
        assert abs(st["kept"] - wst["kept"]) <= max(2, wst["input"] // 1000), (i, st, wst)


@pytest.mark.light
def test_edge_mask_removes_flying_pixels_only_at_discontinuity():
    K = np.array([[80.0, 0, 47.5], [0, 80.0, 35.5], [0, 0, 1]])
    d = np.full((72, 96), 3.0, np.float32)
    d[:, :48] = 1.5  # step edge at column 48
    m, stats = build_mask(d, K, MaskParams(edge_dilate=1))
    assert not m[:, 46:50].any()  # band around the step removed
    assert m[:, :44].all() and m[:, 52:].all()  # flat regions kept
    assert stats["edge"] > 0


@pytest.mark.light
@pytest.mark.parametrize("tilt_deg", [30, 60, 80])
def test_grazing_mask_matches_analytic_incidence(tilt_deg):
    """Plane z = 2 + tan(a)·X: per-pixel incidence angle is analytic; the mask must equal
    (angle < 75 deg) except within 1 deg of the threshold."""
    K = np.array([[80.0, 0, 47.5], [0, 80.0, 35.5], [0, 0, 1]])
    H, W = 72, 96
    u, v = np.meshgrid(np.arange(W), np.arange(H))
    x, y = (u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1]
    a = np.radians(tilt_deg)
    d = (2.0 / (1 - np.tan(a) * x)).astype(np.float32)
    ok = (d > 0) & (d < 50)
    d[~ok] = 0
    m, _ = build_mask(d, K, MaskParams(max_m=50, edge_rel=1.0))
    n = np.array([-np.sin(a), 0, np.cos(a)])  # plane normal
    ray = np.stack([x, y, np.ones_like(x)], -1)
    ray /= np.linalg.norm(ray, axis=-1, keepdims=True)
    ang = np.degrees(np.arccos(np.abs(ray @ n)))
    sure = ok & (np.abs(ang - 75) > 1)
    sure[[0, -1], :] = sure[:, [0, -1]] = False  # image border (one-sided diffs)
    assert (m[sure] == (ang[sure] < 75)).mean() > 0.999


@pytest.mark.light
def test_tsdf_backends_agree_on_cpu():
    """legacy ScalableTSDF vs tensor VoxelBlockGrid (CPU:0) on a ray-cast sphere."""
    import open3d as o3d

    from spatial.fusion.tsdf import TSDF, TSDFParams

    centre = np.array([0.0, 0.0, 2.0])
    mesh = o3d.geometry.TriangleMesh.create_sphere(0.5, 96).translate(centre)
    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.t.geometry.TriangleMesh.from_legacy(mesh))
    W, H, f = 160, 120, 128.0
    K = np.array([[f, 0, W / 2], [0, f, H / 2], [0, 0, 1]])
    vols = {b: TSDF(TSDFParams(voxel=0.01, backend=b)) for b in ("legacy", "tensor")}
    for ang in np.linspace(-np.pi, np.pi, 8, endpoint=False):
        c = centre + 2.0 * np.array([np.sin(ang), 0.0, -np.cos(ang)])
        z = (centre - c) / 2.0
        x = np.cross([0, -1, 0], z)
        x /= np.linalg.norm(x)
        T = np.eye(4)
        T[:3, :3] = np.c_[x, np.cross(z, x), z]
        T[:3, 3] = c
        T_cw = np.linalg.inv(T)
        rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
            o3d.core.Tensor(K), o3d.core.Tensor(T_cw), W, H
        )
        t = scene.cast_rays(rays)["t_hit"].numpy()
        d = np.where(np.isfinite(t), t * (rays.numpy()[..., 3:] @ T_cw[:3, :3].T)[..., 2], 0)
        rgb = np.full((H, W, 3), 128, np.uint8)
        for v in vols.values():
            v.integrate(d.astype(np.float32), rgb, K, T)
    radii = {}
    for b, v in vols.items():
        pcd, _ = v.extract()
        r = np.linalg.norm(np.asarray(pcd.points) - centre, axis=1)
        assert len(r) > 1000, b
        radii[b] = (r.mean(), r.std())
    for b, (m, s) in radii.items():
        assert abs(m - 0.5) < 0.005 and s < 0.005, (b, m, s)


def _cam(roll_deg: float) -> np.ndarray:
    """Level camera looking along world -Z (Y-up world), rolled about its optical axis."""
    r = np.radians(roll_deg)
    flip = np.diag([1.0, -1.0, -1.0])  # OpenCV camera: y down, z forward
    roll = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    T = np.eye(4)
    T[:3, :3] = flip @ roll
    return T


@pytest.mark.light
@pytest.mark.parametrize("roll,want", [(0, 0), (90, -1), (-90, 1), (180, 2), (20, 0), (80, -1)])
def test_upright_turn_follows_how_the_phone_was_held(roll, want):
    from spatial.depth.sources import upright_turn

    T = _cam(roll)
    k = upright_turn(T, [0.0, -1.0, 0.0])
    assert k == want
    # A point above what the camera looks at must land in the top half once the photo is turned.
    W, H, f = 64, 48, 40.0
    above = np.array([0.0, 0.5, -2.0])  # world: 2 m ahead, 0.5 m up
    Xc = T[:3, :3].T @ (above - T[:3, 3])
    u, v = f * Xc[0] / Xc[2] + W / 2, f * Xc[1] / Xc[2] + H / 2
    img = np.zeros((H, W))
    img[int(v), int(u)] = 1
    turned = np.rot90(img, k)
    row = np.argwhere(turned == 1)[0][0]
    assert row < turned.shape[0] / 2


@pytest.mark.light
def test_upright_turn_is_off_without_gravity_or_pose():
    from spatial.depth.sources import upright_turn

    assert upright_turn(None, [0, -1.0, 0]) == 0
    assert upright_turn(np.eye(4), None) == 0
