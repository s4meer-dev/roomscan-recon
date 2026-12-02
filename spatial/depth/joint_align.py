"""Joint multi-view alignment of monocular depth.

Per-frame scale fits (align.py) leave neighbouring frames 5-15 % apart, so fused walls come out
doubled. Here every frame gets a smooth log-scale field (a coarse grid, bilinear in between) and
all fields are solved together:

  sparse     field_i(u) = log z - log d_i(u)               metric anchor (SfM + device points)
  pairwise   log z_i->j + field_i(u) = log d_j(v) + field_j(v)   frames agree where they overlap
  smooth     neighbouring grid nodes are alike; the field stays near its frame's start value

Robust (Cauchy) reweighted least squares; correspondences are re-projected every round, with the
current fields applied. Deterministic for a seed. Metric scale comes only from the sparse terms
and the model's own scale prior, so a scan without sparse points keeps the model's scale."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.sparse import csr_matrix, vstack
from scipy.sparse.linalg import spsolve


@dataclass
class JointParams:
    grid: tuple[int, int] = (6, 8)  # rows, cols of the log-scale field
    rounds: int = 5
    k_neighbours: int = 14
    samples_per_pair: int = 350
    max_angle_deg: float = 70.0
    min_baseline_m: float = 0.03
    cauchy: float = 0.06  # residual (log depth) where a pair starts to lose weight
    max_pair_residual: float = 0.35  # beyond this it is occlusion, not scale
    w_sparse: float = 3.0
    w_smooth: float = 5.0
    w_prior: float = 0.6
    min_points: int = 8  # sparse points that give a frame its own start scale
    seed: int = 0


def _grid_weights(u: np.ndarray, v: np.ndarray, size: tuple[int, int], grid: tuple[int, int]):
    """Bilinear node indices [n, 4] and weights [n, 4] for pixel positions."""
    rows, cols = grid
    gx = np.clip(u / (size[0] - 1), 0, 1) * (cols - 1)
    gy = np.clip(v / (size[1] - 1), 0, 1) * (rows - 1)
    x0, y0 = np.minimum(gx.astype(int), cols - 2), np.minimum(gy.astype(int), rows - 2)
    tx, ty = gx - x0, gy - y0
    idx = np.stack(
        [y0 * cols + x0, y0 * cols + x0 + 1, (y0 + 1) * cols + x0, (y0 + 1) * cols + x0 + 1], 1
    )
    w = np.stack([(1 - tx) * (1 - ty), tx * (1 - ty), (1 - tx) * ty, tx * ty], 1)
    return idx, w


def _sample(img: np.ndarray, u: np.ndarray, v: np.ndarray) -> np.ndarray:
    return cv2.remap(
        img, u.astype(np.float32)[:, None], v.astype(np.float32)[:, None], cv2.INTER_LINEAR
    )[:, 0]


def field_images(
    nodes: list[np.ndarray], size: tuple[int, int], grid: tuple[int, int]
) -> list[np.ndarray]:
    """Full-resolution log-scale fields [H, W], one per frame."""
    w, h = size
    v, u = np.mgrid[0:h, 0:w]
    idx, wt = _grid_weights(u.ravel().astype(float), v.ravel().astype(float), size, grid)
    wt = wt.astype(np.float32)
    return [(n.astype(np.float32)[idx] * wt).sum(1).reshape(h, w) for n in nodes]


def _neighbours(T_wc: list[np.ndarray], p: JointParams) -> list[list[int]]:
    C = np.array([T[:3, 3] for T in T_wc])
    Z = np.array([T[:3, 2] for T in T_wc])
    out = []
    for i in range(len(T_wc)):
        d = np.linalg.norm(C - C[i], axis=1)
        ang = np.degrees(np.arccos(np.clip(Z @ Z[i], -1, 1)))
        score = d + ang / 60.0  # a metre costs as much as a 60 degree turn
        cand = [
            int(j)
            for j in np.argsort(score, kind="stable")
            if j != i and ang[j] < p.max_angle_deg and d[j] >= p.min_baseline_m
        ]
        out.append(cand[: p.k_neighbours])
    return out


class _Rows:
    """Triplet builder for the weighted least-squares system."""

    def __init__(self, n_unknowns: int):
        self.n = n_unknowns
        self.blocks: list[csr_matrix] = []
        self.rhs: list[np.ndarray] = []

    def add(self, cols: np.ndarray, vals: np.ndarray, rhs: np.ndarray, weight: np.ndarray) -> None:
        m, k = cols.shape
        r = np.repeat(np.arange(m), k)
        data = (vals * weight[:, None]).ravel()
        self.blocks.append(csr_matrix((data, (r, cols.ravel())), shape=(m, self.n)))
        self.rhs.append(rhs * weight)

    def solve(self) -> np.ndarray:
        # The priors make the normal matrix positive definite, so a direct solve is safe.
        A = vstack(self.blocks).tocsr()
        return spsolve((A.T @ A).tocsc(), A.T @ np.concatenate(self.rhs))


class _Problem:
    """Fixed data of one joint alignment; `pair_rows` / `sparse_rows` / `prior_rows` add terms."""

    def __init__(self, depths, poses, K, sparse, p: JointParams):
        self.p, self.K, self.poses, self.n = p, K, poses, len(depths)
        self.h, self.w = depths[0].shape
        self.size, self.g = (self.w, self.h), p.grid[0] * p.grid[1]
        self.logd = [
            np.where(d > 0, np.log(np.maximum(d, 1e-3)), np.nan).astype(np.float32) for d in depths
        ]
        self.inv = [np.linalg.inv(T) for T in poses]
        self.neigh = _neighbours(poses, p)
        self.sparse = [self._sparse(i, uv, z) for i, (uv, z) in enumerate(sparse)]
        med = np.array(
            [np.median(s[2]) if len(s[2]) >= p.min_points else np.nan for s in self.sparse]
        )
        self.without_points = int(np.isnan(med).sum())
        overall = float(np.nanmedian(med)) if np.isfinite(med).any() else 0.0
        self.base = np.repeat(np.where(np.isfinite(med), med, overall), self.g)
        rng = np.random.default_rng(p.seed)
        self.picks = []
        for ld in self.logd:
            ok = np.flatnonzero(np.isfinite(ld).ravel())
            self.picks.append(rng.choice(ok, min(2 * p.samples_per_pair, len(ok)), replace=False))

    def _sparse(self, i: int, uv: np.ndarray, z: np.ndarray):
        if len(uv) == 0:
            return np.zeros((0, 4), int), np.zeros((0, 4)), np.zeros(0)
        d = _sample(self.logd[i], uv[:, 0], uv[:, 1])
        ok = np.isfinite(d) & (z > 0.1)
        idx, wt = _grid_weights(uv[ok, 0], uv[ok, 1], self.size, self.p.grid)
        return idx + i * self.g, wt, np.log(z[ok]) - d[ok]

    def pair_rows(self, x: np.ndarray, rows: _Rows) -> list[np.ndarray]:
        residuals = []
        for i in range(self.n):
            if len(self.picks[i]) == 0:
                continue
            vi, ui = np.divmod(self.picks[i], self.w)
            idx_i, wt_i = _grid_weights(ui.astype(float), vi.astype(float), self.size, self.p.grid)
            field = (x[idx_i + i * self.g] * wt_i).sum(1)
            zi = np.exp(self.logd[i].ravel()[self.picks[i]] + field)
            K = self.K
            ray = np.stack(
                [(ui - K[0, 2]) / K[0, 0], (vi - K[1, 2]) / K[1, 1], np.ones(len(ui))], 1
            )
            Xw = (ray * zi[:, None]) @ self.poses[i][:3, :3].T + self.poses[i][:3, 3]
            for j in self.neigh[i]:
                r = self._pair(i, j, Xw, idx_i, wt_i, x, rows)
                if r is not None:
                    residuals.append(np.abs(r))
        return residuals

    def _pair(self, i, j, Xw, idx_i, wt_i, x, rows) -> np.ndarray | None:
        p, K, g = self.p, self.K, self.g
        Y = Xw @ self.inv[j][:3, :3].T + self.inv[j][:3, 3]
        z = np.maximum(Y[:, 2], 1e-6)
        uj = Y[:, 0] / z * K[0, 0] + K[0, 2]
        vj = Y[:, 1] / z * K[1, 1] + K[1, 2]
        ok = (Y[:, 2] > 0.15) & (uj >= 0) & (uj <= self.w - 1) & (vj >= 0) & (vj <= self.h - 1)
        sel = np.flatnonzero(ok)[: p.samples_per_pair]
        if len(sel) < 20:
            return None
        idx_j, wt_j = _grid_weights(uj[sel], vj[sel], self.size, p.grid)
        field_j = (x[idx_j + j * g] * wt_j).sum(1)
        # r > 0: frame i is too deep compared with frame j
        r = np.log(z[sel]) - _sample(self.logd[j], uj[sel], vj[sel]) - field_j
        good = np.isfinite(r) & (np.abs(r) < p.max_pair_residual)
        if good.sum() < 12:
            return None
        r, s = r[good], sel[good]
        # d log z_ij / d field_i: only the part of z_ij that scales with frame i's depth
        z_centre = self.inv[j][2, :3] @ self.poses[i][:3, 3] + self.inv[j][2, 3]
        jac = ((z[s] - z_centre) / z[s])[:, None]
        ci, wi = idx_i[s] + i * g, wt_i[s] * jac
        cj, wj = idx_j[good] + j * g, wt_j[good]
        now = (x[ci] * wi).sum(1) - (x[cj] * wj).sum(1)
        weight = 1.0 / np.sqrt(1 + (r / p.cauchy) ** 2)
        rows.add(np.c_[ci, cj], np.c_[wi, -wj], now - r, weight)
        return r

    def sparse_rows(self, x: np.ndarray, rows: _Rows) -> None:
        for idx, wt, target in self.sparse:
            if len(target) == 0:
                continue
            r = (x[idx] * wt).sum(1) - target
            rows.add(idx, wt, target, self.p.w_sparse / np.sqrt(1 + (r / self.p.cauchy) ** 2))

    def prior_rows(self, rows: _Rows) -> None:
        node = np.arange(self.g).reshape(self.p.grid)
        a = np.r_[node[:, :-1].ravel(), node[:-1, :].ravel()]
        b = np.r_[node[:, 1:].ravel(), node[1:, :].ravel()]
        off = (np.arange(self.n) * self.g)[:, None]
        pairs = np.c_[(off + a).ravel(), (off + b).ravel()]
        m, total = len(pairs), self.n * self.g
        rows.add(pairs, np.tile([1.0, -1.0], (m, 1)), np.zeros(m), np.full(m, self.p.w_smooth))
        eye = np.arange(total)[:, None]
        rows.add(eye, np.ones((total, 1)), self.base, np.full(total, self.p.w_prior))


def joint_align(
    depths: list[np.ndarray],
    poses: list[np.ndarray],
    K: np.ndarray,
    sparse: list[tuple[np.ndarray, np.ndarray]],
    p: JointParams | None = None,
) -> tuple[list[np.ndarray], dict]:
    """`depths`: model depth per frame (metres, 0 = invalid); `sparse`: (uv [N,2], z [N]) per
    frame in the same pixel grid. Returns per-frame grid nodes (log scale) and statistics."""
    p = p or JointParams()
    prob = _Problem(depths, poses, K, sparse, p)
    x, history = prob.base.copy(), []
    for _ in range(p.rounds):
        rows = _Rows(prob.n * prob.g)
        residuals = prob.pair_rows(x, rows)
        prob.sparse_rows(x, rows)
        prob.prior_rows(rows)
        x = rows.solve()
        history.append(float(np.median(np.concatenate(residuals))) if residuals else None)
    return [x[i * prob.g : (i + 1) * prob.g] for i in range(prob.n)], {
        "pair_residual_median": history,
        "frames_without_points": prob.without_points,
        "log_scale_range": [float(x.min()), float(x.max())],
    }


__all__ = ["JointParams", "field_images", "joint_align"]
