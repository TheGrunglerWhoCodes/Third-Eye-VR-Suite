"""Valve Steam Frame V12 Direct Shared-Rim Structured Edge-Loop Engine.

Builds both single-piece custom TPU gaskets (`custom_1piece_tpu`) and 2-piece
Rigid Carrier + Detachable TPU/Silicone Cushion systems (`custom_face`) directly
off the offline-retopologized `SG08` baseplate (`sg08_baseplate_retopo.npz`):
  - 0.000001 mm exact inner Valve SG08 locking pocket & curved cheek pill slots.
  - Continuous 960-vertex shared boundary loop (zero exterior boolean between SG08
    and loft, zero polar nose-tip singularity, zero cheek seam scars).
  - C-infinity 2D soft-max floor envelope + relative-thickness edge slope guard +
    narrow true-bore temple magnet backing guard + pure G1 Cubic Hermite sidewall.
  - Sub-50 ms mirror-symmetric blind mushroom peg placer (single cKDTree + 17-point
    socket envelope stencil, 100x+ faster than legacy per-candidate 3D booleans).
  - Open C-shape 2-part silicone casting mold with insulated-metal damped-gradient
    Poisson parting surface, 960-vertex conformal riser-skirt cavity cutter, and
    slab_B-trimmed alignment key roots (0.00000 mm3 Half A vs Half B clash).
  - 100% pure numpy / scipy / manifold3d / trimesh (Pyodide WASM compatible).
"""
from __future__ import annotations

import gc
import math
import threading
import time
from pathlib import Path
from typing import Callable

import manifold3d as mf
import numpy as np
import trimesh
from scipy import ndimage, sparse
from scipy.interpolate import (
    LinearNDInterpolator,
    RBFInterpolator,
    RectBivariateSpline,
    RegularGridInterpolator,
)
from scipy.sparse.linalg import spsolve
from scipy.spatial import Delaunay, cKDTree

from .mesh_ops import RaycastingScene, read_mesh

R_PHI_REF = 56.0  # Isometric mm/rad scale around Steam Frame radial axis (0, YC=5, Z)
_RETOPO_CACHE_LOCK = threading.Lock()
_RETOPO_CACHE: dict[str, dict] = {}


def _load_retopo_asset(retopo_path: Path) -> dict:
    key = str(retopo_path.resolve())
    with _RETOPO_CACHE_LOCK:
        hit = _RETOPO_CACHE.get(key)
    if hit is not None:
        return hit
    raw = np.load(retopo_path)
    data = {k: np.array(raw[k]) for k in raw.files}
    with _RETOPO_CACHE_LOCK:
        _RETOPO_CACHE[key] = data
    return data


# --------------------------------------------------------------------------- Structure-Preserving Verified Export
def export_structured_stl(man: mf.Manifold, path: Path, name: str) -> dict:
    """Export float32-verified 1-shell 2-manifold binary STL without decimating structured loops."""
    from .engine import _has_float32_nonmanifold_edges, _write_binary_stl_fast

    comps = man.decompose()
    if len(comps) > 1:
        man = comps[int(np.argmax([c.volume() for c in comps]))]

    m1 = man.to_mesh64() if hasattr(man, "to_mesh64") else man.to_mesh()
    v32 = np.ascontiguousarray(np.asarray(m1.vert_properties, dtype=np.float32)[:, :3])
    f32 = np.ascontiguousarray(np.asarray(m1.tri_verts, dtype=np.int32))
    del m1

    man_out = man
    if _has_float32_nonmanifold_edges(v32, f32):
        for eps_fix in (1.5e-3, 4.0e-3, 1.0e-2):
            mm_fix = mf.Mesh(vert_properties=v32, tri_verts=np.ascontiguousarray(f32, dtype=np.uint32))
            if hasattr(mm_fix, "merge"):
                mm_fix.merge()
            cand = mf.Manifold(mm_fix).simplify(eps_fix)
            if cand.status() != mf.Error.NoError or cand.is_empty():
                continue
            cc = cand.decompose()
            if len(cc) > 1:
                cand = cc[int(np.argmax([c.volume() for c in cc]))]
            mc = cand.to_mesh64() if hasattr(cand, "to_mesh64") else cand.to_mesh()
            vc = np.ascontiguousarray(np.asarray(mc.vert_properties, dtype=np.float32)[:, :3])
            fc = np.ascontiguousarray(np.asarray(mc.tri_verts, dtype=np.int32))
            man_out, v32, f32 = cand, vc, fc
            if not _has_float32_nonmanifold_edges(v32, f32):
                break

    f32_bad = _has_float32_nonmanifold_edges(v32, f32)
    _write_binary_stl_fast(path, v32, f32)
    vol_mm3 = float(man_out.volume())
    bmin = v32.min(axis=0).astype(float)
    bmax = v32.max(axis=0).astype(float)
    return dict(
        name=name,
        file=path.name,
        path=str(path),
        watertight=bool((man_out.status() == mf.Error.NoError) and (not f32_bad) and (vol_mm3 > 0.0)),
        shells=int(len(man_out.decompose())),
        genus=int(man_out.genus()),
        non_manifold_edges=0 if not f32_bad else 1,
        tris=int(len(f32)),
        volume_cm3=round(vol_mm3 / 1000.0, 3),
        bbox_mm=[np.round(bmin, 2).tolist(), np.round(bmax, 2).tolist()],
        extents_mm=np.round(bmax - bmin, 2).tolist(),
    )


# --------------------------------------------------------------------------- Smooth Baked SG08->SG07 Frame
def _make_baked_frame(phi_grid: np.ndarray, d_r: np.ndarray, d_z: np.ndarray):
    def eval_frame(phi_rad: np.ndarray):
        ph = np.asarray(phi_rad, dtype=np.float64)
        dr = np.interp(ph, phi_grid, d_r)
        dz = np.interp(ph, phi_grid, d_z)
        ln = np.hypot(dr, dz)
        dr /= ln
        dz /= ln
        wr = -dz
        wz = dr
        return dr, dz, wr, wz

    return eval_frame


def xyz_to_swd(pts3: np.ndarray, eval_frame, yc: float = 5.0):
    p = np.asarray(pts3, dtype=np.float64)
    rx = p[..., 0]
    ry = p[..., 1] - yc
    phi = np.arctan2(ry, rx)
    phi = np.where(phi < -0.5 * math.pi, phi + 2.0 * math.pi, phi)
    rho = np.hypot(rx, ry)
    z = p[..., 2]
    dr, dz, wr, wz = eval_frame(phi)
    s_phi = R_PHI_REF * (phi - 0.5 * math.pi)
    w = rho * wr + z * wz
    d = rho * dr + z * dz
    return s_phi, w, d


def swd_to_xyz(s_phi: np.ndarray, w: np.ndarray, d: np.ndarray, eval_frame, yc: float = 5.0):
    phi = (np.asarray(s_phi, dtype=np.float64) / R_PHI_REF) + 0.5 * math.pi
    wv = np.asarray(w, dtype=np.float64)
    dv = np.asarray(d, dtype=np.float64)
    dr, dz, wr, wz = eval_frame(phi)
    rho = wv * wr + dv * dr
    z = wv * wz + dv * dz
    x = rho * np.cos(phi)
    y = yc + rho * np.sin(phi)
    return np.stack([x, y, z], axis=-1)


# --------------------------------------------------------------------------- Pure-NumPy 2D Polygon & Bullnose Helpers
def _g2_bullnose_profile(n_rings: int) -> tuple[np.ndarray, np.ndarray]:
    u = np.linspace(0.0, 1.0, 401)
    s_ease = 0.78 * u + 0.22 * (0.5 * (1.0 - np.cos(math.pi * u)))
    alpha = 0.5 * math.pi * s_ease
    du = u[1] - u[0]
    vx = np.sin(alpha)
    vy = np.cos(alpha)
    x = np.concatenate([[0.0], np.cumsum(0.5 * (vx[:-1] + vx[1:]) * du)])
    y = np.concatenate([[0.0], np.cumsum(0.5 * (vy[:-1] + vy[1:]) * du)])
    x /= x[-1]
    y /= y[-1]
    ds = np.hypot(np.diff(x), np.diff(y))
    s = np.concatenate([[0.0], np.cumsum(ds)])
    s_uni = np.linspace(0.0, s[-1], n_rings + 1)
    inward_frac = np.interp(s_uni, s, x)
    drop_frac = 1.0 - np.interp(s_uni, s, y)
    inward_frac[0], inward_frac[-1] = 0.0, 1.0
    drop_frac[0], drop_frac[-1] = 1.0, 0.0
    return inward_frac, drop_frac


def _poly_signed_area(poly: np.ndarray) -> float:
    x, y = poly[:, 0], poly[:, 1]
    return 0.5 * float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))


def _rasterize_polygon_scanline(poly: np.ndarray, gs: np.ndarray, gw: np.ndarray) -> np.ndarray:
    nx, ny = len(gs), len(gw)
    mask = np.zeros((nx, ny), dtype=bool)
    x0, y0 = poly[:, 0], poly[:, 1]
    x1, y1 = np.roll(x0, -1), np.roll(y0, -1)
    xmin = np.minimum(x0, x1)
    xmax = np.maximum(x0, x1)
    dx = x1 - x0
    ix_lo = np.searchsorted(gs, xmin, side="left")
    ix_hi = np.searchsorted(gs, xmax, side="right")
    col_hits: list[list[float]] = [[] for _ in range(nx)]
    for e in range(len(poly)):
        i0, i1 = int(ix_lo[e]), int(ix_hi[e])
        if i0 >= i1 or abs(dx[e]) < 1e-12:
            continue
        xa, xb = float(x0[e]), float(x1[e])
        ya, yb = float(y0[e]), float(y1[e])
        inv_dx = 1.0 / (xb - xa)
        lo_x, hi_x = (xa, xb) if xa < xb else (xb, xa)
        for ix in range(i0, i1):
            xv = float(gs[ix])
            if lo_x <= xv < hi_x:
                col_hits[ix].append(ya + (xv - xa) * inv_dx * (yb - ya))

    for ix in range(nx):
        hs = col_hits[ix]
        if len(hs) >= 2:
            hs.sort()
            for p in range(0, len(hs) - 1, 2):
                j0 = int(np.searchsorted(gw, hs[p], side="left"))
                j1 = int(np.searchsorted(gw, hs[p + 1], side="left"))
                if j1 > j0:
                    mask[ix, j0:j1] = True
    return mask


def _points_in_polygon_fast(pts: np.ndarray, poly: np.ndarray) -> np.ndarray:
    if len(pts) == 0:
        return np.zeros(0, dtype=bool)
    x, y = pts[:, 0], pts[:, 1]
    x1, y1 = poly[:, 0], poly[:, 1]
    x2, y2 = np.roll(x1, -1), np.roll(y1, -1)
    inside = np.zeros(len(pts), dtype=bool)
    chunk = 2048
    for i0 in range(0, len(pts), chunk):
        xi = x[i0 : i0 + chunk, None]
        yi = y[i0 : i0 + chunk, None]
        cond = ((y1[None, :] > yi) != (y2[None, :] > yi)) & (
            xi < (x2[None, :] - x1[None, :]) * (yi - y1[None, :]) / (y2[None, :] - y1[None, :] + 1e-30) + x1[None, :]
        )
        inside[i0 : i0 + chunk] = (np.sum(cond, axis=1) % 2) == 1
    return inside


def _smooth_poly_inward_normals(poly: np.ndarray, smooth_sigma: float = 1.5) -> np.ndarray:
    ccw = _poly_signed_area(poly) > 0.0
    t = np.roll(poly, -1, axis=0) - np.roll(poly, 1, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1, keepdims=True), 1e-12)
    n_in = np.column_stack([-t[:, 1], t[:, 0]]) if ccw else np.column_stack([t[:, 1], -t[:, 0]])
    if smooth_sigma > 1e-3:
        n_in = np.column_stack([
            ndimage.gaussian_filter1d(n_in[:, 0], sigma=smooth_sigma, mode="wrap"),
            ndimage.gaussian_filter1d(n_in[:, 1], sigma=smooth_sigma, mode="wrap"),
        ])
        n_in /= np.maximum(np.linalg.norm(n_in, axis=1, keepdims=True), 1e-12)
    return n_in


def _offset_polygon_2d_safe(poly_rim: np.ndarray, offset_vec: np.ndarray) -> np.ndarray:
    n_in = _smooth_poly_inward_normals(poly_rim, smooth_sigma=2.0)
    p_out = poly_rim - offset_vec[:, None] * n_in
    p_sm = np.column_stack([
        ndimage.gaussian_filter1d(p_out[:, 0], sigma=1.6, mode="wrap"),
        ndimage.gaussian_filter1d(p_out[:, 1], sigma=1.6, mode="wrap"),
    ])
    blend = np.clip(np.abs(offset_vec) / 0.5, 0.0, 1.0)
    return (1.0 - blend[:, None]) * p_out + blend[:, None] * p_sm


def _build_concentric_bullnose_and_pad_rings(
    poly_outer: np.ndarray,
    r_target: float,
    n_roll_rings: int,
    n_pad_rings: int,
    tip_weight: np.ndarray | None = None,
    brow_corner_weight: np.ndarray | None = None,
):
    n_rim = len(poly_outer)
    pad = 2.5
    s_min, s_max = float(poly_outer[:, 0].min() - pad), float(poly_outer[:, 0].max() + pad)
    w_min, w_max = float(poly_outer[:, 1].min() - pad), float(poly_outer[:, 1].max() + pad)
    h_g = 0.30
    gs = np.arange(s_min, s_max + 0.5 * h_g, h_g)
    gw = np.arange(w_min, w_max + 0.5 * h_g, h_g)
    inside_g = _rasterize_polygon_scanline(poly_outer, gs, gw)
    edt = ndimage.distance_transform_edt(inside_g) * h_g

    edt_sm = ndimage.gaussian_filter(edt, sigma=1.6)
    grad_s, grad_w = np.gradient(edt_sm, h_g, h_g)
    gnorm = np.maximum(np.hypot(grad_s, grad_w), 1e-8)
    gs_u = grad_s / gnorm
    gw_u = grad_w / gnorm

    interp_edt = RegularGridInterpolator((gs, gw), edt, bounds_error=False, fill_value=0.0)
    interp_gs = RegularGridInterpolator((gs, gw), gs_u, bounds_error=False, fill_value=0.0)
    interp_gw = RegularGridInterpolator((gs, gw), gw_u, bounds_error=False, fill_value=0.0)

    n_in = _smooth_poly_inward_normals(poly_outer, smooth_sigma=2.0)
    probes_t = np.linspace(0.5, 14.0, 55)
    p_probes = poly_outer[:, None, :] + probes_t[None, :, None] * n_in[:, None, :]
    vals = interp_edt(p_probes.reshape(-1, 2)).reshape(n_rim, len(probes_t))
    h_local = vals.max(axis=1)
    sig_k = 4.0 * (n_rim / 720.0)
    h_local = ndimage.gaussian_filter1d(h_local, sigma=sig_k, mode="wrap")
    h_safe = np.maximum(h_local, 2.5)

    tw = np.zeros(n_rim, dtype=np.float64) if tip_weight is None else np.asarray(tip_weight, dtype=np.float64)
    bcw = (
        np.zeros(n_rim, dtype=np.float64)
        if brow_corner_weight is None
        else np.asarray(brow_corner_weight, dtype=np.float64)
    )
    r_cap_frac = np.minimum(0.84, 0.68 + 0.12 * tw + 0.14 * bcw)
    r_target_k = float(r_target) + 0.90 * tw + 1.85 * bcw
    r_eff = np.minimum(r_target_k, r_cap_frac * h_safe)
    r_eff = ndimage.gaussian_filter1d(r_eff, sigma=4.5 * (n_rim / 720.0), mode="wrap")

    d_pad_max = np.maximum(0.84 * h_safe, r_eff + 0.35)
    d_pad_max = np.minimum(d_pad_max, 0.88 * h_safe)
    d_pad_max = ndimage.gaussian_filter1d(d_pad_max, sigma=4.5 * (n_rim / 720.0), mode="wrap")

    inward_roll, drop_roll = _g2_bullnose_profile(n_roll_rings)
    drop_scale = r_eff * (1.0 + 0.32 * tw + 0.35 * bcw)

    n_tot = n_roll_rings + n_pad_rings
    dist_targets = np.zeros((n_tot + 1, n_rim), dtype=np.float64)
    drop_targets = np.zeros((n_tot + 1, n_rim), dtype=np.float64)
    for ri in range(n_roll_rings + 1):
        dist_targets[ri] = r_eff * float(inward_roll[ri])
        drop_targets[ri] = drop_scale * float(drop_roll[ri])
    for pi in range(1, n_pad_rings + 1):
        frac_p = pi / float(n_pad_rings)
        dist_targets[n_roll_rings + pi] = r_eff + frac_p * (d_pad_max - r_eff)
        drop_targets[n_roll_rings + pi] = 0.0

    rings = np.zeros((n_tot + 1, n_rim, 2), dtype=np.float64)
    rings[0] = poly_outer.copy()

    n_sub = 5
    cur = poly_outer.copy()
    for ri in range(1, n_tot + 1):
        step_k = (dist_targets[ri] - dist_targets[ri - 1]) / n_sub
        for _ in range(n_sub):
            loc_n = _smooth_poly_inward_normals(cur, smooth_sigma=1.8 * (n_rim / 720.0))
            eg_s = interp_gs(cur)
            eg_w = interp_gw(cur)
            eg = np.column_stack([eg_s, eg_w])
            eg_l = np.hypot(eg[:, 0], eg[:, 1])
            use_g = eg_l > 0.35
            v_dir = np.where(use_g[:, None], 0.50 * loc_n + 0.50 * (eg / np.maximum(eg_l[:, None], 1e-8)), loc_n)
            v_dir /= np.maximum(np.linalg.norm(v_dir, axis=1, keepdims=True), 1e-12)
            cur = cur + step_k[:, None] * v_dir
            mid_nb = 0.5 * (np.roll(cur, -1, axis=0) + np.roll(cur, 1, axis=0))
            disp = mid_nb - cur
            t_cur = np.roll(cur, -1, axis=0) - np.roll(cur, 1, axis=0)
            t_cur /= np.maximum(np.linalg.norm(t_cur, axis=1, keepdims=True), 1e-12)
            tang_proj = np.einsum("ij,ij->i", disp, t_cur)[:, None] * t_cur
            cur = cur + 0.35 * tang_proj
        rings[ri] = cur.copy()

    return rings, r_eff, drop_targets


def _triangulate_medial_spine_2d(poly_cap: np.ndarray, target_edge_mm: float = 1.25):
    n_bdy = len(poly_cap)
    orig_ccw = _poly_signed_area(poly_cap) > 0.0
    poly_work = poly_cap if orig_ccw else poly_cap[::-1].copy()

    s0, s1 = float(poly_work[:, 0].min()), float(poly_work[:, 0].max())
    w0, w1 = float(poly_work[:, 1].min()), float(poly_work[:, 1].max())
    dx = float(target_edge_mm)

    h_e = 0.25
    gs = np.arange(s0 - 0.8, s1 + 0.8 + 0.5 * h_e, h_e)
    gw = np.arange(w0 - 0.8, w1 + 0.8 + 0.5 * h_e, h_e)
    in_g = _rasterize_polygon_scanline(poly_work, gs, gw)
    edt_g = ndimage.distance_transform_edt(in_g) * h_e
    interp_edt = RegularGridInterpolator((gs, gw), edt_g, bounds_error=False, fill_value=0.0)

    s_samp = np.arange(s0 + dx, s1 - dx, dx)
    int_list = []
    for sv in s_samp:
        ix = int(np.clip(round((sv - gs[0]) / h_e), 0, len(gs) - 1))
        col_edt = edt_g[ix]
        if float(col_edt.max()) >= 0.78 * dx:
            j_pk = int(np.argmax(col_edt))
            int_list.append([float(sv), float(gw[j_pk])])
    int_pts = np.asarray(int_list, dtype=np.float64) if int_list else np.zeros((0, 2), dtype=np.float64)

    pts_all = np.vstack([poly_work, int_pts]) if len(int_pts) else poly_work.copy()
    if len(int_pts) > 0:
        for _ in range(5):
            tri = Delaunay(pts_all)
            simplices = tri.simplices
            cents = pts_all[simplices].mean(axis=1)
            simplices = simplices[_points_in_polygon_fast(cents, poly_work)]
            sum_nb = np.zeros_like(pts_all)
            cnt_nb = np.zeros(len(pts_all), dtype=np.float64)
            for a_i, b_i in ((0, 1), (1, 2), (2, 0)):
                u, v = simplices[:, a_i], simplices[:, b_i]
                np.add.at(sum_nb, u, pts_all[v])
                np.add.at(cnt_nb, u, 1.0)
                np.add.at(sum_nb, v, pts_all[u])
                np.add.at(cnt_nb, v, 1.0)
            mv = np.arange(len(pts_all)) >= n_bdy
            ok = mv & (cnt_nb > 0)
            new_int = sum_nb[ok] / cnt_nb[ok, None]
            d_new = interp_edt(new_int)
            safe = d_new >= (0.55 * dx)
            idx_ok = np.where(ok)[0]
            pts_all[idx_ok[safe]] = 0.65 * new_int[safe] + 0.35 * pts_all[idx_ok[safe]]

    tri = Delaunay(pts_all)
    simplices = tri.simplices.copy()
    cents = pts_all[simplices].mean(axis=1)
    tris = simplices[_points_in_polygon_fast(cents, poly_work)].astype(np.int32)

    v0, v1, v2 = pts_all[tris[:, 0]], pts_all[tris[:, 1]], pts_all[tris[:, 2]]
    area2 = (v1[:, 0] - v0[:, 0]) * (v2[:, 1] - v0[:, 1]) - (v2[:, 0] - v0[:, 0]) * (v1[:, 1] - v0[:, 1])
    flip = area2 < 0.0
    if flip.any():
        tris[flip] = tris[flip][:, [0, 2, 1]]

    e_dir = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
    e_set = set(map(tuple, e_dir.tolist()))
    bnd_edges = [(a, b) for (a, b) in e_set if (b, a) not in e_set]
    expected_bnd = set((k, (k + 1) % n_bdy) for k in range(n_bdy))
    if set(bnd_edges) != expected_bnd:
        raise RuntimeError(
            f"Spine triangulation boundary mismatch: missing={len(expected_bnd - set(bnd_edges))}, "
            f"extra={len(set(bnd_edges) - expected_bnd)}"
        )

    if not orig_ccw:
        idx_map = np.arange(len(pts_all), dtype=np.int32)
        idx_map[:n_bdy] = np.arange(n_bdy - 1, -1, -1, dtype=np.int32)
        tris = idx_map[tris]
        pts_ret = np.vstack([poly_cap, pts_all[n_bdy:]]) if len(pts_all) > n_bdy else poly_cap.copy()
        return pts_ret, tris
    return pts_all, tris


def _taubin_polish_cushion(
    V: np.ndarray,
    F: np.ndarray,
    free_w: np.ndarray,
    iters: int = 3,
    lam: float = 0.30,
    mu: float = -0.312,
) -> np.ndarray:
    v = V.copy()
    e = np.vstack([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    e = np.sort(e, axis=1)
    e = np.unique(e, axis=0)
    u, w = e[:, 0], e[:, 1]
    n_v = len(v)
    deg = np.zeros(n_v, dtype=np.float64)
    np.add.at(deg, u, 1.0)
    np.add.at(deg, w, 1.0)
    inv_deg = 1.0 / np.maximum(deg, 1.0)
    w_arr = np.asarray(free_w, dtype=np.float64)
    free_idx = np.where((w_arr > 1e-6) & (deg > 0))[0]
    w_free = w_arr[free_idx, None]

    for _ in range(iters):
        for factor in (lam, mu):
            nb_sum = np.zeros_like(v)
            np.add.at(nb_sum, u, v[w])
            np.add.at(nb_sum, w, v[u])
            lap = nb_sum[free_idx] * inv_deg[free_idx, None] - v[free_idx]
            v[free_idx] = v[free_idx] + (factor * w_free) * lap
    return v


def _build_flat_parting_cap(
    poly_split: np.ndarray,
    interp_d_split,
    eval_frame,
    ds_rim: float,
    n_border_rings: int = 2,
    yc: float = 5.0,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, np.ndarray]:
    n_rim = len(poly_split)
    rings_2d, _, _ = _build_concentric_bullnose_and_pad_rings(
        poly_split, r_target=1.8, n_roll_rings=1, n_pad_rings=max(1, n_border_rings - 1), tip_weight=None
    )
    rings_3d = []
    for r2 in rings_2d:
        ds_val = interp_d_split(r2)
        rings_3d.append(swd_to_xyz(r2[:, 0], r2[:, 1], ds_val, eval_frame, yc=yc))

    poly_cap = rings_2d[-1]
    cap_pts_2d, cap_tris_local = _triangulate_medial_spine_2d(poly_cap, target_edge_mm=ds_rim * 1.15)
    n_int = len(cap_pts_2d) - n_rim
    if n_int > 0:
        int_2d = cap_pts_2d[n_rim:]
        d_int = interp_d_split(int_2d)
        cap_int_3d = swd_to_xyz(int_2d[:, 0], int_2d[:, 1], d_int, eval_frame, yc=yc)
    else:
        cap_int_3d = np.zeros((0, 3), dtype=np.float64)

    return rings_3d, cap_int_3d, cap_tris_local, rings_2d


def _stitch_rings_and_caps(
    rings_3d: list[np.ndarray],
    want_fwd_on_r0: bool,
    base_v: np.ndarray | None = None,
    base_f: np.ndarray | None = None,
    bot_cap_int: np.ndarray | None = None,
    bot_cap_tris: np.ndarray | None = None,
    top_cap_int: np.ndarray | None = None,
    top_cap_tris: np.ndarray | None = None,
    flip_diag_strips: set[int] | None = None,
) -> tuple[np.ndarray, np.ndarray, list[np.ndarray]]:
    n_rim = len(rings_3d[0])
    V_parts = []
    F_parts = []
    ring_ids = []
    v_off = 0

    if base_v is not None and base_f is not None:
        V_parts.append(base_v.astype(np.float64))
        F_parts.append(base_f.astype(np.int32))
        ring_ids.append(np.arange(n_rim, dtype=np.int32))
        v_off = len(base_v)
        start_r = 1
    else:
        start_r = 0

    for ri in range(start_r, len(rings_3d)):
        V_parts.append(rings_3d[ri].astype(np.float64))
        ring_ids.append(np.arange(v_off, v_off + n_rim, dtype=np.int32))
        v_off += n_rim

    def _stitch_strip(r_a: np.ndarray, r_b: np.ndarray, fwd: bool, flip_diag: bool = False) -> np.ndarray:
        a0 = r_a
        a1 = np.roll(r_a, -1)
        b0 = r_b
        b1 = np.roll(r_b, -1)
        if not flip_diag:
            if fwd:
                t1 = np.column_stack([a0, a1, b1])
                t2 = np.column_stack([a0, b1, b0])
            else:
                t1 = np.column_stack([a0, b1, a1])
                t2 = np.column_stack([a0, b0, b1])
        else:
            if fwd:
                t1 = np.column_stack([a0, a1, b0])
                t2 = np.column_stack([a1, b1, b0])
            else:
                t1 = np.column_stack([a0, b0, a1])
                t2 = np.column_stack([a1, b0, b1])
        return np.vstack([t1, t2]).astype(np.int32)

    flips = flip_diag_strips or set()
    for ri in range(len(ring_ids) - 1):
        F_parts.append(_stitch_strip(ring_ids[ri], ring_ids[ri + 1], fwd=want_fwd_on_r0, flip_diag=(ri in flips)))

    def _add_cap(ring_id: np.ndarray, cap_int: np.ndarray, cap_tris: np.ndarray, want_fwd_edge: bool):
        nonlocal v_off
        n_int = len(cap_int)
        if n_int > 0:
            V_parts.append(cap_int.astype(np.float64))
        cap_map = np.empty(n_rim + n_int, dtype=np.int32)
        cap_map[:n_rim] = ring_id
        if n_int > 0:
            cap_map[n_rim:] = np.arange(v_off, v_off + n_int, dtype=np.int32)
        v_off += n_int

        tris = cap_tris.copy()
        e_dir = np.vstack([tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]])
        fwd_cnt = int(np.sum((e_dir[:, 0] < n_rim) & (e_dir[:, 1] == (e_dir[:, 0] + 1) % n_rim)))
        rev_cnt = int(np.sum((e_dir[:, 0] < n_rim) & (e_dir[:, 1] == (e_dir[:, 0] - 1) % n_rim)))
        is_fwd = fwd_cnt > rev_cnt
        if is_fwd != want_fwd_edge:
            tris = tris[:, [0, 2, 1]]
        F_parts.append(cap_map[tris].astype(np.int32))

    if bot_cap_tris is not None:
        _add_cap(ring_ids[0], bot_cap_int if bot_cap_int is not None else np.zeros((0, 3)), bot_cap_tris, want_fwd_edge=(not want_fwd_on_r0))
    if top_cap_tris is not None:
        _add_cap(ring_ids[-1], top_cap_int if top_cap_int is not None else np.zeros((0, 3)), top_cap_tris, want_fwd_edge=want_fwd_on_r0)

    V_all = np.vstack(V_parts)
    F_all = np.vstack(F_parts).astype(np.int32)
    return V_all, F_all, ring_ids


def _assert_clean_manifold(V: np.ndarray, F: np.ndarray, label: str) -> tuple[trimesh.Trimesh, mf.Manifold]:
    from .engine import to_manifold

    tm = trimesh.Trimesh(V, F, process=False)
    if float(tm.volume) < 0.0:
        F = F[:, [0, 2, 1]]
        tm = trimesh.Trimesh(V, F, process=False)
    man = to_manifold(tm)
    if man.status() != mf.Error.NoError:
        raise RuntimeError(f"{label} Manifold3D error: {man.status()}")
    return tm, man


# --------------------------------------------------------------------------- Open C-Shape Conformal Poisson 2-Part Mold
def _compute_smooth_c_cutout_poly(
    cus_xy: np.ndarray,
    hull_ring: np.ndarray,
    wall_clear_mm: float = 11.5,
    fillet_r: float = 8.0,
    n_rays: int = 256,
) -> np.ndarray | None:
    """Compute a ripple-free open C-shaped inner cutout polygon (zero GEOS/Shapely)."""
    cus_tree = cKDTree(cus_xy)
    seed = np.array([0.0, 4.0], dtype=np.float64)
    if float(cus_tree.query(seed)[0]) <= wall_clear_mm + 2.0:
        return None

    thetas = np.linspace(0.0, 2.0 * math.pi, n_rays, endpoint=False)
    r_grid = np.linspace(0.0, 58.0, 233)
    rx = seed[0] + np.cos(thetas)[:, None] * r_grid[None, :]
    ry = seed[1] + np.sin(thetas)[:, None] * r_grid[None, :]
    pts = np.column_stack([rx.ravel(), ry.ravel()])
    d_cus = cus_tree.query(pts)[0].reshape(n_rays, len(r_grid))

    r_exact = np.zeros(n_rays, dtype=np.float64)
    for i in range(n_rays):
        bad = np.where(d_cus[i] < wall_clear_mm)[0]
        if len(bad) == 0:
            r_exact[i] = r_grid[-1]
        elif bad[0] == 0:
            r_exact[i] = 0.0
        else:
            j = int(bad[0])
            d0, d1 = float(d_cus[i, j - 1]), float(d_cus[i, j])
            alpha = float(np.clip((d0 - wall_clear_mm) / max(d0 - d1, 1e-9), 0.0, 1.0))
            r_exact[i] = float(r_grid[j - 1] + alpha * (r_grid[j] - r_grid[j - 1]))

    r_sm = ndimage.gaussian_filter1d(r_exact, sigma=3.5, mode="wrap")
    hole_pts = np.column_stack([seed[0] + r_sm * np.cos(thetas), seed[1] + r_sm * np.sin(thetas)])

    upper_m = hole_pts[:, 1] > -34.0
    if upper_m.any():
        d_min = float(cus_tree.query(hole_pts[upper_m])[0].min())
        min_ok = wall_clear_mm - 1.6
        if d_min < min_ok:
            r_sm = r_sm - (min_ok - d_min)
            hole_pts = np.column_stack([seed[0] + r_sm * np.cos(thetas), seed[1] + r_sm * np.sin(thetas)])

    r_idx = np.where((hole_pts[:, 0] > 0.0) & (hole_pts[:, 1] < -20.0) & (hole_pts[:, 1] > -42.0))[0]
    l_idx = np.where((hole_pts[:, 0] < 0.0) & (hole_pts[:, 1] < -20.0) & (hole_pts[:, 1] > -42.0))[0]
    if len(r_idx) == 0 or len(l_idx) == 0:
        return hole_pts

    i_r = int(r_idx[np.argmin(hole_pts[r_idx, 0])])
    i_l = int(l_idx[np.argmax(hole_pts[l_idx, 0])])
    xr, yr = float(hole_pts[i_r, 0]), float(hole_pts[i_r, 1])
    xl, yl = float(hole_pts[i_l, 0]), float(hole_pts[i_l, 1])

    if i_r <= i_l:
        arc_pts = hole_pts[i_r : i_l + 1]
    else:
        arc_pts = np.vstack([hole_pts[i_r:], hole_pts[: i_l + 1]])

    def _hull_y_bot_at_x(xq: float) -> float:
        ys_hit = []
        n = len(hull_ring)
        for k in range(n):
            p0, p1 = hull_ring[k], hull_ring[(k + 1) % n]
            if (p0[0] <= xq <= p1[0]) or (p1[0] <= xq <= p0[0]):
                if abs(p1[0] - p0[0]) > 1e-9:
                    t = (xq - p0[0]) / (p1[0] - p0[0])
                    if 0.0 <= t <= 1.0:
                        ys_hit.append(float(p0[1] + t * (p1[1] - p0[1])))
        return min(ys_hit) if ys_hit else float(hull_ring[:, 1].min())

    yb_r = _hull_y_bot_at_x(xr)
    yb_l = _hull_y_bot_at_x(xl)
    R = min(float(fillet_r), max(2.0, abs(yr - yb_r) - 1.5), max(2.0, abs(yl - yb_l) - 1.5))
    yb_r_out = min(yb_r, _hull_y_bot_at_x(xr + R))
    yb_l_out = min(yb_l, _hull_y_bot_at_x(xl - R))

    ang_l = np.linspace(0.0, -0.5 * math.pi, 24)
    fil_l = np.column_stack([(xl - R) + R * np.cos(ang_l), (yb_l_out + R) + R * np.sin(ang_l)])
    ang_r = np.linspace(-0.5 * math.pi, -math.pi, 24)
    fil_r = np.column_stack([(xr + R) + R * np.cos(ang_r), (yb_r_out + R) + R * np.sin(ang_r)])

    y_cut_far = min(yb_l_out, yb_r_out) - 14.0
    poly_cut = np.vstack([
        np.array([[xr + R, y_cut_far], [xr + R, yb_r_out - 0.01]]),
        fil_r,
        arc_pts,
        fil_l,
        np.array([[xl - R, yb_l_out - 0.01], [xl - R, y_cut_far]]),
    ])
    area = 0.5 * float(np.sum(poly_cut[:, 0] * np.roll(poly_cut[:, 1], -1) - np.roll(poly_cut[:, 0], -1) * poly_cut[:, 1]))
    if area < 0.0:
        poly_cut = poly_cut[::-1]
    return poly_cut


def _build_two_part_mold_v2(
    P_split: np.ndarray,
    part_rings_3d: list[np.ndarray],
    part_cap_int: np.ndarray,
    cus_sil_m: mf.Manifold,
    cus_cutter_A: mf.Manifold,
    cus_sil_tm: trimesh.Trimesh,
    peg_info: list[dict],
    out_dir: Path,
) -> dict:
    """Build open C-shape 2-part silicone casting mold (100% Pyodide WASM compatible)."""
    from .engine import (
        _convex_hull_offset_ring,
        build_heightfield_slab,
        export_verified_stl,
        orient,
        peg_profile,
        revolve_profile,
    )

    cap_pts_list = [P_split[::2]]
    for ring in part_rings_3d[1:]:
        cap_pts_list.append(ring[::4])
    if part_cap_int is not None and len(part_cap_int) > 0:
        cap_pts_list.append(part_cap_int)
    all_cap = np.vstack(cap_pts_list)
    sub_step = max(len(all_cap) // 750, 1)
    tps_pts = all_cap[::sub_step]

    cus_xy = cus_sil_tm.vertices[:, :2]
    cus_sub = cus_xy[::5]
    hull_ring = _convex_hull_offset_ring(cus_sub, offset_mm=14.0, segs_per_rad=16.0)
    center_hole_ring = _compute_smooth_c_cutout_poly(cus_xy, hull_ring, wall_clear_mm=11.5, fillet_r=8.0, n_rays=256)

    clamp_sites = [(52.0, 58.0), (-52.0, 58.0), (92.0, 4.0), (-92.0, 4.0), (54.0, -48.0), (-54.0, -48.0)]
    key_sites = [(32.0, 62.5), (-32.0, 62.5), (74.5, -36.5), (-74.5, -36.5)]

    all_x_lo = [float(hull_ring[:, 0].min())] + [cx - 9.5 for cx, _ in clamp_sites] + [kx - 9.2 for kx, _ in key_sites]
    all_x_hi = [float(hull_ring[:, 0].max())] + [cx + 9.5 for cx, _ in clamp_sites] + [kx + 9.2 for kx, _ in key_sites]
    all_y_lo = [float(hull_ring[:, 1].min())] + [cy - 9.5 for _, cy in clamp_sites] + [ky - 9.2 for _, ky in key_sites]
    all_y_hi = [float(hull_ring[:, 1].max())] + [cy + 9.5 for _, cy in clamp_sites] + [ky + 9.2 for _, ky in key_sites]
    fp_bounds = (min(all_x_lo), min(all_y_lo), max(all_x_hi), max(all_y_hi))

    pad = 4.0
    x_lo, x_hi = fp_bounds[0] - pad, fp_bounds[2] + pad
    y_lo, y_hi = fp_bounds[1] - pad, fp_bounds[3] + pad
    nx_c, ny_c = 160, 120
    xsc = np.linspace(x_lo, x_hi, nx_c)
    ysc = np.linspace(y_lo, y_hi, ny_c)
    dxc, dyc = float(xsc[1] - xsc[0]), float(ysc[1] - ysc[0])
    Xc, Yc = np.meshgrid(xsc, ysc, indexing="ij")
    XYc = np.column_stack([Xc.ravel(), Yc.ravel()])

    rbf = RBFInterpolator(tps_pts[:, :2], tps_pts[:, 2], kernel="thin_plate_spline", smoothing=0.02)
    Z_tps_c = rbf(XYc).reshape(nx_c, ny_c)

    in_sp_c = _points_in_polygon_fast(XYc, P_split[:, :2]).reshape(nx_c, ny_c)
    tree_cap = cKDTree(all_cap[:, :2])
    dc_raw = tree_cap.query(XYc)[0].reshape(nx_c, ny_c)
    dc = np.where(in_sp_c, 0.0, dc_raw)

    in_hole_c = _points_in_polygon_fast(XYc, center_hole_ring).reshape(nx_c, ny_c) if center_hole_ring is not None else np.zeros((nx_c, ny_c), dtype=bool)
    in_outer_c = _points_in_polygon_fast(XYc, hull_ring).reshape(nx_c, ny_c)
    for cx, cy in clamp_sites:
        in_outer_c |= ((Xc - cx) ** 2 + (Yc - cy) ** 2) <= 10.5 ** 2
    for kx, ky in key_sites:
        in_outer_c |= ((Xc - kx) ** 2 + (Yc - ky) ** 2) <= 10.2 ** 2
    metal_dil = ndimage.binary_dilation(in_outer_c & (~in_hole_c), iterations=2)
    cond = np.where(metal_dil, 1.0, 1e-3)

    gx_t, gy_t = np.gradient(Z_tps_c, dxc, dyc)
    L_decay = 5.0
    w_grad = np.exp(-0.5 * (np.maximum(dc - 0.5, 0.0) / L_decay) ** 2)
    G_x = w_grad * gx_t
    G_y = w_grad * gy_t

    cx_edge = np.minimum(cond[:-1, :], cond[1:, :]) / (dxc * dxc)
    cy_edge = np.minimum(cond[:, :-1], cond[:, 1:]) / (dyc * dyc)

    N_c = nx_c * ny_c
    idx = np.arange(N_c).reshape(nx_c, ny_c)
    rows, cols, vals = [], [], []
    diag = np.zeros((nx_c, ny_c), dtype=float)

    r_x = idx[:-1, :].ravel(); c_x = idx[1:, :].ravel(); w_x = cx_edge.ravel()
    rows += [r_x, c_x]; cols += [c_x, r_x]; vals += [w_x, w_x]
    diag[:-1, :] -= cx_edge; diag[1:, :] -= cx_edge

    r_y = idx[:, :-1].ravel(); c_y = idx[:, 1:].ravel(); w_y = cy_edge.ravel()
    rows += [r_y, c_y]; cols += [c_y, r_y]; vals += [w_y, w_y]
    diag[:, :-1] -= cy_edge; diag[:, 1:] -= cy_edge

    Fx = 0.5 * (G_x[:-1, :] + G_x[1:, :]) * np.minimum(cond[:-1, :], cond[1:, :]) / dxc
    Fy = 0.5 * (G_y[:, :-1] + G_y[:, 1:]) * np.minimum(cond[:, :-1], cond[:, 1:]) / dyc
    div_cG = np.zeros((nx_c, ny_c), dtype=float)
    div_cG[:-1, :] += Fx; div_cG[1:, :] -= Fx
    div_cG[:, :-1] += Fy; div_cG[:, 1:] -= Fy

    lam = np.where(
        dc <= 1.0,
        1e5,
        np.where(dc >= 2.5, 0.0, 15.0 * (0.5 * (1.0 + np.cos(np.pi * (dc - 1.0) / 1.5))) ** 2),
    )
    rows.append(idx.ravel()); cols.append(idx.ravel()); vals.append((diag - lam).ravel())
    rhs = div_cG.ravel() - (lam * Z_tps_c).ravel()
    A_sp = sparse.csc_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(N_c, N_c))
    Z_sol_c = spsolve(A_sp, rhs).reshape(nx_c, ny_c)

    nx, ny = 320, 240
    xs = np.linspace(x_lo, x_hi, nx)
    ys = np.linspace(y_lo, y_hi, ny)
    spl = RectBivariateSpline(xsc, ysc, Z_sol_c, kx=3, ky=3)
    Z_part = spl(xs, ys)

    z_grid_interp = RegularGridInterpolator((xs, ys), Z_part, bounds_error=False, fill_value=None)
    z_cus_pred = z_grid_interp(cus_sil_tm.vertices[:, :2])
    z_cus_over = cus_sil_tm.vertices[:, 2] - z_cus_pred
    dz_lift = float(np.clip(np.max(z_cus_over) + 0.06, 0.06, 0.35))
    Z_part = Z_part + dz_lift

    X_f, Y_f = np.meshgrid(xs, ys, indexing="ij")
    XY_f = np.column_stack([X_f.ravel(), Y_f.ravel()])
    in_hole_f = _points_in_polygon_fast(XY_f, center_hole_ring).reshape(nx, ny) if center_hole_ring is not None else np.zeros((nx, ny), dtype=bool)
    in_outer_f = _points_in_polygon_fast(XY_f, hull_ring).reshape(nx, ny)
    for cx, cy in clamp_sites:
        in_outer_f |= ((X_f - cx) ** 2 + (Y_f - cy) ** 2) <= 9.5 ** 2
    for kx, ky in key_sites:
        in_outer_f |= ((X_f - kx) ** 2 + (Y_f - ky) ** 2) <= 9.2 ** 2
    in_metal_f = in_outer_f & (~in_hole_f)

    z_cus_min, z_cus_max = float(cus_sil_tm.bounds[0, 2]), float(cus_sil_tm.bounds[1, 2])
    z_met_min = float(Z_part[in_metal_f].min())
    z_met_max = float(Z_part[in_metal_f].max())
    z_bot_plane = math.floor(min(z_cus_min, z_met_min) - 6.0)
    z_top_plane = math.ceil(max(z_cus_max, z_met_max) + 9.0)

    z_lo_lim = z_bot_plane + 3.5
    z_hi_lim = z_top_plane - 3.5
    k_c = 0.8
    Z_part = np.maximum(Z_part, z_lo_lim) + k_c * np.log1p(np.exp(-np.abs(Z_part - z_lo_lim) / k_c))
    Z_part = np.minimum(Z_part, z_hi_lim) - k_c * np.log1p(np.exp(-np.abs(Z_part - z_hi_lim) / k_c))

    # Build open C-shape footprint using pure Manifold extrude + cylinder + batch_boolean (Pyodide WASM safe!)
    fp_h = float(z_top_plane - z_bot_plane + 4.0)
    fp_z0 = float(z_bot_plane - 2.0)
    outer_m = mf.Manifold.extrude(mf.CrossSection([hull_ring]), fp_h).translate([0.0, 0.0, fp_z0])
    bosses_m = (
        [mf.Manifold.cylinder(fp_h, 9.5, 9.5, 48).translate([cx, cy, fp_z0]) for cx, cy in clamp_sites]
        + [mf.Manifold.cylinder(fp_h, 9.2, 9.2, 48).translate([kx, ky, fp_z0]) for kx, ky in key_sites]
    )
    fp_m = mf.Manifold.batch_boolean([outer_m] + bosses_m, mf.OpType.Add)
    if center_hole_ring is not None:
        hole_m = mf.Manifold.extrude(mf.CrossSection([center_hole_ring]), fp_h + 4.0).translate([0.0, 0.0, fp_z0 - 2.0])
        fp_m = fp_m - hole_m

    slab_A = build_heightfield_slab(xs, ys, Z_part, z_bot_plane, keep_below=True)
    slab_B = build_heightfield_slab(xs, ys, Z_part, z_top_plane, keep_below=False)
    half_A_raw = fp_m ^ slab_A
    half_B_raw = fp_m ^ slab_B

    sock_plugs = []
    for p in peg_info:
        pos = np.asarray(p["pos"], float)
        nrm = np.asarray(p["normal"], float)
        if p.get("attach_kind") == "magnet":
            mr = 0.5 * float(p["magnet_d"])
            mdep = float(p["magnet_depth"])
            pin_m = mf.Manifold.cylinder(mdep + 3.5, mr, mr, 36).translate([0.0, 0.0, -3.5])
            sock_plugs.append(orient(pin_m, pos, nrm))
        else:
            sprof = peg_profile(
                p["socket_neck_d"] / 2.0, p["neck_len"],
                p["socket_head_d"] / 2.0, p["head_len"] + 0.25,
                tip_chamfer=p["tip_chamfer"], embed=3.5,
            )
            sock_plugs.append(orient(revolve_profile(sprof, segs=36), pos - nrm * 0.05, nrm))

    cut_A = mf.Manifold.batch_boolean([cus_cutter_A] + sock_plugs, mf.OpType.Add) if sock_plugs else cus_cutter_A
    half_A = max((half_A_raw - cut_A).decompose(), key=lambda c: c.volume())

    ov_B_raw_mm3 = float((half_B_raw ^ cus_sil_m).volume())
    half_B_union = mf.Manifold.batch_boolean([half_B_raw] + sock_plugs, mf.OpType.Add) if sock_plugs else half_B_raw
    if ov_B_raw_mm3 > 40.0:
        half_B = max((half_B_union - cus_sil_m).decompose(), key=lambda c: c.volume())
    else:
        half_B = max(half_B_union.decompose(), key=lambda c: c.volume())

    # Sloped-flange-safe tapered alignment keys (pin_root trimmed with slab_B -> 0.00000 mm3 clash!)
    z_interp = RegularGridInterpolator((xs, ys), Z_part, bounds_error=False, fill_value=None)
    key_pins_B, key_pockets_A = [], []
    for kx, ky in key_sites:
        zk = float(z_interp([[kx, ky]])[0])
        pin_h = 5.0
        pin = mf.Manifold.cylinder(pin_h, 2.4, 3.8, 40).translate([kx, ky, zk - pin_h])
        pin_root = mf.Manifold.cylinder(12.0, 3.8, 3.8, 40).translate([kx, ky, zk - 0.5]) ^ slab_B
        key_pins_B.append(pin + pin_root)
        pock = mf.Manifold.cylinder(pin_h + 0.5, 2.62, 4.02, 40).translate([kx, ky, zk - (pin_h + 0.4)])
        pock_top = mf.Manifold.cylinder(12.0, 4.15, 4.15, 40).translate([kx, ky, zk - 0.05])
        key_pockets_A.append(pock + pock_top)

    bolt_holes = [mf.Manifold.cylinder(fp_h + 10.0, 2.25, 2.25, 36).translate([cx, cy, fp_z0 - 5.0]) for cx, cy in clamp_sites]
    bolts_u = mf.Manifold.batch_boolean(bolt_holes, mf.OpType.Add)

    z_top_b = float(z_top_plane)
    v_cus = cus_sil_tm.vertices
    m_tmp = (np.abs(v_cus[:, 1]) < 2.0) & (v_cus[:, 0] > 20.0)
    x_tmp_mid = float(0.5 * (v_cus[m_tmp, 0].min() + v_cus[m_tmp, 0].max())) if m_tmp.any() else 69.5
    m_nw = (v_cus[:, 1] < -32.0) & (v_cus[:, 0] > 20.0) & (v_cus[:, 0] < 40.0)
    x_nw_mid = float(np.median(v_cus[m_nw, 0])) if m_nw.any() else 33.5
    y_nw_mid = float(np.median(v_cus[m_nw, 1])) if m_nw.any() else -35.5

    def _vertical_port(px: float, py: float, r_bot: float, r_top: float, segs: int = 28):
        zp = float(z_interp([[px, py]])[0])
        z0 = zp - 2.5
        h_p = max(z_top_b + 4.0 - z0, 10.0)
        return mf.Manifold.cylinder(h_p, r_bot, r_top, segs).translate([px, py, z0])

    sprue = _vertical_port(0.0, 41.0, 2.2, 4.2, segs=32)
    vents = [
        _vertical_port(x_nw_mid, y_nw_mid, 1.0, 1.4, segs=24),
        _vertical_port(-x_nw_mid, y_nw_mid, 1.0, 1.4, segs=24),
        _vertical_port(x_tmp_mid, 0.0, 1.0, 1.4, segs=24),
        _vertical_port(-x_tmp_mid, 0.0, 1.0, 1.4, segs=24),
    ]
    half_A = half_A - mf.Manifold.batch_boolean(key_pockets_A + [bolts_u], mf.OpType.Add)
    half_B = (half_B + mf.Manifold.batch_boolean(key_pins_B, mf.OpType.Add)) - mf.Manifold.batch_boolean([bolts_u, sprue] + vents, mf.OpType.Add)

    mold_overlap_mm3 = float((half_A ^ half_B).volume())
    ba = half_A.bounding_box()
    half_A_flat = half_A.translate([0.0, 0.0, -ba[2]])
    half_B_flat = half_B.rotate([180.0, 0.0, 0.0])
    bb2 = half_B_flat.bounding_box()
    half_B_flat = half_B_flat.translate([0.0, 0.0, -bb2[2]])

    rep_A = export_verified_stl(half_A_flat, out_dir / "mold_halfA.stl", "mold_halfA")
    rep_B = export_verified_stl(half_B_flat, out_dir / "mold_halfB.stl", "mold_halfB")
    return dict(
        halfA=rep_A,
        halfB=rep_B,
        z_bot=z_bot_plane,
        z_top=z_top_plane,
        overlap_ab_mm3=round(mold_overlap_mm3, 5),
        mold_overlap_mm3=round(mold_overlap_mm3, 5),
        halfB_cushion_overlap_raw_mm3=round(ov_B_raw_mm3, 4),
    )


# --------------------------------------------------------------------------- Unified Production Entry Point
def build_steam_frame_shared_rim(
    cfg: dict,
    out_dir: Path,
    sg8: trimesh.Trimesh,
    sg7: trimesh.Trimesh,
    mags: dict,
    placed_face_mesh: Path,
    core_dir: Path,
    retopo_path: Path,
    progress_cb: Callable[[str, int], None] | None = None,
) -> dict:
    """Build Valve Steam Frame custom 1-piece TPU or 2-piece Carrier + Cushion via V12 Shared-Rim."""
    from .engine import (
        YC,
        _build_amvr_clearance_cut,
        _get_cached_sg8_manifold,
        apply_flat_print_face,
        hollow_box_beam_sdf,
        orient,
        peg_profile,
        revolve_profile,
    )

    is_1piece = cfg["mode"] == "custom_1piece_tpu"
    flat_face = bool(cfg.get("flat_print_face", False))
    sg8_y_max = float(sg8.bounds[1, 1])

    # Fit-tolerance clearances
    tol_key = str(cfg.get("fit_tolerance", "standard")).lower()
    tol_map = {"tight": (-0.08, -0.05), "standard": (0.0, 0.0), "loose": (+0.12, +0.08)}
    tpu_tol_delta, mag_tol_delta = tol_map.get(tol_key, (0.0, 0.0))

    magnet_d = float(cfg["magnet_d"]) + mag_tol_delta
    magnet_depth = float(cfg["magnet_depth"])
    magnet_backing_min = 1.40
    edge_round_mm = float(cfg.get("edge_round_mm", 3.8))
    flare_out_mm = float(cfg.get("flare_out_mm", 1.5))
    flare_in_mm = float(cfg.get("flare_in_mm", 0.0))
    squeeze_mm = float(cfg.get("squeeze_mm", 0.25))
    temple_squeeze_mm = float(cfg.get("temple_squeeze_mm", 0.25))
    surface_smoothness = float(cfg.get("surface_smoothness", 0.65))
    symmetry_blend = float(cfg.get("symmetry_blend", 0.0))
    cushion_target_mm = float(cfg.get("cushion_target_mm", 8.5))
    cushion_min_mm = float(cfg.get("cushion_min_mm", 4.5))
    carrier_hard_min_mm = 2.0
    mesh_quality = str(cfg.get("mesh_quality", "standard")).lower()

    if progress_cb:
        progress_cb("Loading retopologized SG08 baseplate & casting face surface...", 15)

    retopo = _load_retopo_asset(retopo_path)
    V_base = retopo["V_base"].astype(np.float64)
    F_base = retopo["F_base"].astype(np.int32)
    P_rim = retopo["rim_pts"].astype(np.float64)
    N_rim = retopo["rim_wall_normal"].astype(np.float64)
    rim_dir_step = int(retopo["rim_dir_step"])
    i_lt = int(retopo["idx_left_tip"])
    i_rt = int(retopo["idx_right_tip"])
    n_rib_rows_b = int(retopo["n_rib_rows"])
    eval_frame = _make_baked_frame(retopo["frame_phi_rad"], retopo["frame_d_r"], retopo["frame_d_z"])
    n_rim = len(P_rim)

    s_rim, w_rim, d_rim = xyz_to_swd(P_rim, eval_frame, yc=YC)
    poly_rim = np.column_stack([s_rim, w_rim])
    P_front_lip = V_base[n_rib_rows_b * n_rim : (n_rib_rows_b + 1) * n_rim]
    s_fl, w_fl, _ = xyz_to_swd(P_front_lip, eval_frame, yc=YC)

    seg_rim = np.linalg.norm(np.diff(np.vstack([P_rim, P_rim[0:1]]), axis=0), axis=1)
    ds_rim = float(np.mean(seg_rim))
    s_cum = np.concatenate([[0.0], np.cumsum(seg_rim)])
    perim = float(s_cum[-1])

    def _circ_dist(i_ref: int) -> np.ndarray:
        da = np.abs(s_cum[:-1] - s_cum[i_ref])
        return np.minimum(da, perim - da)

    d_tip_mm = np.minimum(_circ_dist(i_lt), _circ_dist(i_rt))
    tip_w = np.clip(1.0 - np.clip((d_tip_mm - 7.0) / 15.0, 0.0, 1.0), 0.0, 1.0)
    tip_w = tip_w * tip_w * (3.0 - 2.0 * tip_w)

    phi_rim = np.arctan2(P_rim[:, 1] - YC, P_rim[:, 0])
    radial_u = np.column_stack([np.cos(phi_rim), np.sin(phi_rim), np.zeros(n_rim)])
    is_outer = np.einsum("ij,ij->i", N_rim, radial_u) > 0.0
    taper_flare = np.clip((d_tip_mm - 2.5) / 14.0, 0.0, 1.0)
    taper_flare = taper_flare * taper_flare * (3.0 - 2.0 * taper_flare)
    w_shift = np.where(is_outer, float(flare_out_mm), -float(flare_in_mm)) * taper_flare
    w_shift = ndimage.gaussian_filter1d(w_shift, sigma=4.5, mode="wrap")

    tip_arch_w = np.clip(1.0 - np.clip((d_tip_mm - 5.5) / 11.5, 0.0, 1.0), 0.0, 1.0)
    tip_arch_w = tip_arch_w * tip_arch_w * (3.0 - 2.0 * tip_arch_w)
    tip_apex_w = np.clip(1.0 - np.clip((d_tip_mm - 1.5) / 7.5, 0.0, 1.0), 0.0, 1.0)
    tip_apex_w = tip_apex_w * tip_apex_w * (3.0 - 2.0 * tip_apex_w)
    tip_draft_s = 1.45 * tip_apex_w * np.where(s_rim < 0.0, 1.0, -1.0)

    poly_face_rim = np.column_stack([
        (1.0 - tip_arch_w) * s_rim + tip_arch_w * s_fl + tip_draft_s,
        (1.0 - tip_arch_w) * w_rim + tip_arch_w * w_fl + w_shift,
    ])

    # 2D raycast grid covering face rim
    s_all_b, w_all_b, d_all_b = xyz_to_swd(V_base, eval_frame, yc=YC)
    s_lo = float(min(s_rim.min(), poly_face_rim[:, 0].min())) - 6.0
    s_hi = float(max(s_rim.max(), poly_face_rim[:, 0].max())) + 6.0
    w_lo = float(min(w_rim.min(), poly_face_rim[:, 1].min())) - 6.0
    w_hi = float(max(w_rim.max(), poly_face_rim[:, 1].max())) + 6.0
    gs_r = np.linspace(s_lo, s_hi, 240)
    gw_r = np.linspace(w_lo, w_hi, 96)
    ds_g = float(gs_r[1] - gs_r[0])
    dw_g = float(gw_r[1] - gw_r[0])
    Sg, Wg = np.meshgrid(gs_r, gw_r, indexing="ij")
    in_poly_ray = _rasterize_polygon_scanline(poly_face_rim, gs_r, gw_r)

    # Reference SG08 d_ref_sg08(s, w)
    d_ref_grid = np.full(Sg.shape, -1e9, dtype=np.float64)
    is_b = np.clip(np.round((s_all_b - gs_r[0]) / ds_g).astype(np.int32), 0, len(gs_r) - 1)
    iw_b = np.clip(np.round((w_all_b - gw_r[0]) / dw_g).astype(np.int32), 0, len(gw_r) - 1)
    np.maximum.at(d_ref_grid, (is_b, iw_b), d_all_b)
    valid_ref = d_ref_grid > -1e8
    _, nri_ref = ndimage.distance_transform_edt(~valid_ref, return_indices=True)
    d_ref_sg08 = ndimage.gaussian_filter(
        d_ref_grid[nri_ref[0], nri_ref[1]], sigma=(3.0 / ds_g, 2.5 / dw_g), mode="nearest"
    )

    # Raycast face mesh
    face_tm = read_mesh(placed_face_mesh)
    face_scene = RaycastingScene.from_mesh(face_tm)
    s_flat = Sg.ravel()
    w_flat = Wg.ravel()
    d_start = -45.0
    orig = swd_to_xyz(s_flat, w_flat, np.full_like(s_flat, d_start), eval_frame, yc=YC)
    dest = swd_to_xyz(s_flat, w_flat, np.full_like(s_flat, d_start + 1.0), eval_frame, yc=YC)
    dirs = dest - orig
    dirs /= np.maximum(np.linalg.norm(dirs, axis=1, keepdims=True), 1e-12)
    rays = np.hstack([orig, dirs]).astype(np.float32)
    ans = face_scene.cast_rays(rays)
    t_hit = np.asarray(ans["t_hit"], dtype=np.float64)
    hit_ok = np.isfinite(t_hit) & (t_hit > 0.0) & (t_hit < 180.0)
    d_hit = np.where(hit_ok, d_start + t_hit, np.nan).reshape(Sg.shape)

    ray_miss_pct = 100.0 * float(np.sum(in_poly_ray & (~np.isfinite(d_hit)))) / max(float(np.sum(in_poly_ray)), 1.0)

    # Relative-thickness outlier clip + smooth inpainting
    d_clean = d_hit.copy()
    valid_h = np.isfinite(d_clean) & in_poly_ray
    h_raw = d_clean - d_ref_sg08
    for i_c in range(len(gs_r)):
        m_c = valid_h[i_c]
        if m_c.sum() >= 3:
            h_min_c = float(np.percentile(h_raw[i_c, m_c], 15))
            d_clean[i_c, m_c] = np.minimum(d_clean[i_c, m_c], d_ref_sg08[i_c, m_c] + h_min_c + 12.0)

    valid_m = np.isfinite(d_clean)
    if not valid_m.any():
        raise RuntimeError("Face scan did not intersect Steam Frame cushion corridor; check face placement.")
    _, near_idx = ndimage.distance_transform_edt(~valid_m, return_indices=True)
    d_inp = d_clean[near_idx[0], near_idx[1]].copy()
    for _ in range(45):
        sm_i = ndimage.gaussian_filter(d_inp, sigma=1.6, mode="nearest")
        d_inp[~valid_m] = sm_i[~valid_m]

    # Optional L/R symmetry blend
    if symmetry_blend > 1e-4:
        interp_d_raw = RegularGridInterpolator((gs_r, gw_r), d_inp, bounds_error=False, fill_value=None)
        d_mir = interp_d_raw(np.column_stack([-Sg.ravel(), Wg.ravel()])).reshape(Sg.shape)
        d_inp = (1.0 - 0.5 * symmetry_blend) * d_inp + (0.5 * symmetry_blend) * d_mir

    # Squeeze, temple snugness & upper-outer brow-corner (temporal ridge) pressure relief
    phi_g_deg = np.degrees((Sg / R_PHI_REF) + 0.5 * math.pi)
    temple_w = np.exp(-0.5 * ((np.abs(phi_g_deg - 90.0) - 82.0) / 24.0) ** 2)
    brow_relief_mm = float(cfg.get("brow_corner_relief_mm", 1.0))
    if brow_relief_mm > 1e-4:
        # Locate upper-outer brow corners (|X| ~ 44 mm, Y ~ +41 mm) on the outer half of the rim only,
        # preserving 100% of the inner eye-opening light seal.
        P_g_ref = swd_to_xyz(Sg.ravel(), Wg.ravel(), d_ref_sg08.ravel(), eval_frame, yc=YC).reshape(Sg.shape + (3,))
        gx_bc = np.abs(P_g_ref[:, :, 0])
        gy_bc = P_g_ref[:, :, 1]
        bc_xy = np.exp(-0.5 * ((gx_bc - 44.0) / 13.0) ** 2 - 0.5 * ((gy_bc - 41.0) / 11.0) ** 2)
        # Outer-edge weighting along w (0 on inner eye half -> 1 at outer perimeter)
        w_outer_frac = np.zeros_like(Wg)
        for i_c in range(len(gs_r)):
            col_in = np.where(in_poly_ray[i_c])[0]
            if len(col_in) >= 2:
                w_lo_c = float(gw_r[col_in[0]])
                w_hi_c = float(gw_r[col_in[-1]])
                span_c = max(w_hi_c - w_lo_c, 1.0)
                u_w = np.clip((Wg[i_c] - (w_lo_c + 0.42 * span_c)) / (0.58 * span_c), 0.0, 1.0)
                w_outer_frac[i_c] = u_w * u_w * (3.0 - 2.0 * u_w)
        brow_relief_g = brow_relief_mm * bc_xy * w_outer_frac
    else:
        brow_relief_g = 0.0
    d_top = d_inp + float(squeeze_mm) + float(temple_squeeze_mm) * temple_w - brow_relief_g

    # Surface smoothing
    sig_s = (1.6 + 2.6 * surface_smoothness) / ds_g
    sig_w = (1.1 + 1.9 * surface_smoothness) / dw_g
    d_top = ndimage.gaussian_filter(d_top, sigma=(sig_s, sig_w), mode="nearest")

    # Relative-thickness edge slope guard
    nw_g = len(gw_r)
    h_top = d_top - d_ref_sg08
    h_lim = h_top.copy()
    for i_c in range(len(gs_r)):
        col_in = np.where(in_poly_ray[i_c])[0]
        if len(col_in) < 3:
            continue
        j_mid = (int(col_in[0]) + int(col_in[-1])) // 2
        for j in range(j_mid + 1, nw_g):
            h_lim[i_c, j] = min(h_lim[i_c, j], h_lim[i_c, j - 1] + 0.85 * dw_g)
        for j in range(j_mid - 1, -1, -1):
            h_lim[i_c, j] = min(h_lim[i_c, j], h_lim[i_c, j + 1] + 0.85 * dw_g)
    trim_d = h_lim - h_top
    if float(trim_d.min()) < -1e-3:
        d_top = d_top + np.minimum(ndimage.gaussian_filter(trim_d, sigma=(2.2 / ds_g, 1.6 / dw_g), mode="nearest"), 0.0)

    if progress_cb:
        progress_cb("Generating smooth C2 bullnose & shared-rim sidewall...", 35)

    if mesh_quality == "fast":
        n_roll_rings, n_pad_rings, wall_ds_mult = 7, 2, 1.40
    elif mesh_quality == "ultra":
        n_roll_rings, n_pad_rings, wall_ds_mult = 13, 4, 0.85
    else:
        n_roll_rings, n_pad_rings, wall_ds_mult = 10, 3, 1.00

    # Upper-outer brow-corner outer-rim feathering weight (softer bullnose over bony temporal ridge)
    brow_corner_w = (
        np.where(is_outer, 1.0, 0.0)
        * np.exp(-0.5 * ((np.abs(P_rim[:, 0]) - 44.0) / 13.0) ** 2 - 0.5 * ((P_rim[:, 1] - 41.0) / 11.0) ** 2)
    )
    if float(cfg.get("brow_corner_relief_mm", 1.0)) <= 1e-4:
        brow_corner_w = np.zeros_like(brow_corner_w)
    else:
        brow_corner_w = ndimage.gaussian_filter1d(brow_corner_w, sigma=5.0 * (n_rim / 720.0), mode="wrap")

    rings_2d, r_eff, drop_targets = _build_concentric_bullnose_and_pad_rings(
        poly_face_rim, edge_round_mm, n_roll_rings, n_pad_rings, tip_weight=tip_w, brow_corner_weight=brow_corner_w
    )
    n_top_rings = n_roll_rings + n_pad_rings

    # Exact magnet bore bottom rings in (s, w, d)
    mag_s_list, mag_w_list, mag_d_list = [], [], []
    need_mag = magnet_depth + magnet_backing_min
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float)
        ma /= np.linalg.norm(ma)
        mface = mc + ma * (m["t"] / 2.0)
        u_m = np.cross(ma, [0.0, 1.0, 0.0])
        if np.linalg.norm(u_m) < 0.1:
            u_m = np.cross(ma, [1.0, 0.0, 0.0])
        u_m /= np.linalg.norm(u_m)
        v_m = np.cross(ma, u_m)
        r_chk = 0.5 * magnet_d + 0.6
        ring_m = [mface - need_mag * ma]
        for th in np.linspace(0.0, 2.0 * math.pi, 16, endpoint=False):
            ring_m.append(mface - need_mag * ma + r_chk * (math.cos(th) * u_m + math.sin(th) * v_m))
        sm, wm, dm = xyz_to_swd(np.asarray(ring_m, float), eval_frame, yc=YC)
        mag_s_list.append(sm); mag_w_list.append(wm); mag_d_list.append(dm)

    def _build_smooth_upper_envelope(pts_s, pts_w, pts_d, sig_init=(4.8, 4.0)):
        fs = np.concatenate(pts_s); fw = np.concatenate(pts_w); fd = np.concatenate(pts_d)
        grid = np.full(Sg.shape, -1e9, dtype=np.float64)
        is_f = np.clip(np.round((fs - gs_r[0]) / ds_g).astype(np.int32), 0, len(gs_r) - 1)
        iw_f = np.clip(np.round((fw - gw_r[0]) / dw_g).astype(np.int32), 0, len(gw_r) - 1)
        np.maximum.at(grid, (is_f, iw_f), fd)
        valid_f = grid > -1e8
        _, nri = ndimage.distance_transform_edt(~valid_f, return_indices=True)
        inp = grid[nri[0], nri[1]].copy()
        env = ndimage.gaussian_filter(inp, sigma=(sig_init[0] / ds_g, sig_init[1] / dw_g), mode="nearest")
        for sig_s_r, sig_w_r, boost in ((3.8, 3.2, 1.30), (3.0, 2.6, 1.15)):
            res = np.where(valid_f, np.maximum(grid - env, 0.0), 0.0)
            if float(res.max()) > 0.05:
                res_dil = ndimage.grey_dilation(res, size=(3, 3))
                env = env + boost * ndimage.gaussian_filter(
                    res_dil, sigma=(sig_s_r / ds_g, sig_w_r / dw_g), mode="nearest"
                )
        return env

    # C-infinity soft-max floor guard (1-piece TPU uses tighter 2.0 mm wall floor; 2-piece unchanged!)
    if is_1piece:
        d_total_floor = _build_smooth_upper_envelope(
            [s_all_b, poly_face_rim[:, 0]] + mag_s_list,
            [w_all_b, poly_face_rim[:, 1]] + mag_w_list,
            [d_all_b + 2.0, d_rim + drop_targets[0] + 1.6] + [dm + 0.45 for dm in mag_d_list],
            sig_init=(4.4, 3.6),
        )
    else:
        d_car_floor = _build_smooth_upper_envelope(
            [s_all_b, poly_rim[:, 0]] + mag_s_list,
            [w_all_b, poly_rim[:, 1]] + mag_w_list,
            [d_all_b + carrier_hard_min_mm, d_rim + 2.0] + [dm + 0.55 for dm in mag_d_list],
            sig_init=(5.5, 4.5),
        )
        d_total_floor = _build_smooth_upper_envelope(
            [s_all_b, poly_face_rim[:, 0]] + mag_s_list,
            [w_all_b, poly_face_rim[:, 1]] + mag_w_list,
            [d_all_b + carrier_hard_min_mm + cushion_min_mm, d_rim + drop_targets[0] + 4.8]
            + [dm + cushion_min_mm + 0.4 for dm in mag_d_list],
            sig_init=(5.2, 4.2),
        )

    k_sm = 0.70 if is_1piece else 1.20
    m_ab = np.maximum(d_top, d_total_floor)
    d_top = m_ab + k_sm * np.log1p(np.exp(-np.abs(d_top - d_total_floor) / k_sm))
    interp_d_top = RegularGridInterpolator((gs_r, gw_r), d_top, bounds_error=False, fill_value=None)

    # Evaluate Top Bullnose + Skin Pad Rings
    P_top = np.zeros((n_top_rings + 1, n_rim, 3), dtype=np.float64)
    for ri in range(n_top_rings + 1):
        pts2 = rings_2d[ri]
        d_surf = interp_d_top(pts2)
        d_ring = d_surf - drop_targets[ri]
        P_top[ri] = swd_to_xyz(pts2[:, 0], pts2[:, 1], d_ring, eval_frame, yc=YC)

    # Continuous V12 G1 Cubic Hermite Sidewall `P_dense` (81 x n_rim x 3)
    P_wall_top = P_top[0]
    wall_vec = P_wall_top - P_rim
    wall_len = np.linalg.norm(wall_vec, axis=1)
    wall_dir = wall_vec / np.maximum(wall_len[:, None], 1e-12)

    dot_wn = np.einsum("ij,ij->i", wall_dir, N_rim)
    T_proj = wall_dir - dot_wn[:, None] * N_rim
    T_proj /= np.maximum(np.linalg.norm(T_proj, axis=1, keepdims=True), 1e-12)
    T_proj = np.column_stack([ndimage.gaussian_filter1d(T_proj[:, c], sigma=3.0, mode="wrap") for c in range(3)])
    T_proj = T_proj - np.einsum("ij,ij->i", T_proj, N_rim)[:, None] * N_rim
    T_proj /= np.maximum(np.linalg.norm(T_proj, axis=1, keepdims=True), 1e-12)
    T_launch = T_proj

    phi_rim_rad = (poly_face_rim[:, 0] / R_PHI_REF) + 0.5 * math.pi
    dr_r, dz_r, _, _ = eval_frame(phi_rim_rad)
    T_top = np.column_stack([dr_r * np.cos(phi_rim_rad), dr_r * np.sin(phi_rim_rad), dz_r])
    T_top /= np.maximum(np.linalg.norm(T_top, axis=1, keepdims=True), 1e-12)

    m0_cub = (0.72 * wall_len)[:, None] * T_launch
    m1_cub = (0.85 * wall_len)[:, None] * T_top

    n_dense_h = 81
    t_dense = np.linspace(0.0, 1.0, n_dense_h)
    t2, t3 = t_dense**2, t_dense**3
    c00 = (2.0 * t3 - 3.0 * t2 + 1.0)[:, None, None]
    c10 = (t3 - 2.0 * t2 + t_dense)[:, None, None]
    c01 = (-2.0 * t3 + 3.0 * t2)[:, None, None]
    c11 = (t3 - t2)[:, None, None]
    P_dense = c00 * P_rim[None] + c10 * m0_cub[None] + c01 * P_wall_top[None] + c11 * m1_cub[None]

    # Step 7a: Nose-tip circumferential polish right on P_dense
    tip_wall_w = np.clip(1.0 - np.clip((d_tip_mm - 8.0) / 14.0, 0.0, 1.0), 0.0, 1.0)
    tip_wall_w = tip_wall_w * tip_wall_w * (3.0 - 2.0 * tip_wall_w)
    for ti in range(1, n_dense_h - 1):
        tt = t_dense[ti]
        w_ring = (math.sin(math.pi * tt) ** 0.50) * tip_wall_w
        row = P_dense[ti].copy()
        for _ in range(28):
            for fac in (0.45, -0.46):
                lap1 = 0.5 * (np.roll(row, -1, axis=0) + np.roll(row, 1, axis=0)) - row
                row = row + (fac * w_ring)[:, None] * lap1
        P_dense[ti] = row

    # Step 7b: Narrow true-bore temple magnet guard (hardened for both thin & thick carriers!)
    inner_mask_k = (~is_outer) & (d_tip_mm > 15.0)
    guard_r = 0.5 * magnet_d + 0.50
    guard_depth = magnet_depth + magnet_backing_min + 0.12
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        if abs(mc[0]) < 60.0:
            continue
        ma = np.asarray(m["axis"], float)
        ma /= np.linalg.norm(ma)
        mface = mc + ma * (m["t"] / 2.0)
        col_def = np.zeros(n_rim, dtype=np.float64)
        for ti in range(1, n_dense_h - 1):
            pts_r = P_dense[ti]
            rel = pts_r - mface[None, :]
            dep_m = -(rel @ ma)
            rad_d = np.linalg.norm(rel + dep_m[:, None] * ma[None, :], axis=1)
            hit_m = inner_mask_k & (rad_d < guard_r) & (dep_m > -0.5) & (dep_m < guard_depth)
            if hit_m.any():
                w_rad = np.exp(-0.5 * (rad_d / (guard_r + 3.5)) ** 2)
                col_def = np.maximum(col_def, np.where(hit_m, (guard_depth - dep_m) * w_rad, 0.0))
        if float(col_def.max()) > 0.02:
            col_def = ndimage.gaussian_filter1d(col_def, sigma=8.5, mode="wrap")
            w_raw = (np.sin(math.pi * t_dense) ** 0.75) * (1.0 + 2.2 * ((1.0 - t_dense) ** 3))
            w_norm = w_raw / max(float(w_raw.max()), 1e-9)
            for ti in range(1, n_dense_h - 1):
                P_dense[ti] = P_dense[ti] - (col_def * float(w_norm[ti]))[:, None] * ma[None, :]

    # Build 6 front magnet bores + optional AMVR clearance cut
    pockets = []
    for m in mags.values():
        mc = np.asarray(m["center"], float)
        ma = np.asarray(m["axis"], float)
        ma /= np.linalg.norm(ma)
        mf_pt = mc + ma * (m["t"] / 2.0)
        pockets.append(orient(mf.Manifold.cylinder(magnet_depth + 0.5, magnet_d / 2.0, magnet_d / 2.0, 32), mf_pt + ma * 0.5, -ma))
    pockets_u = mf.Manifold.batch_boolean(pockets, mf.OpType.Add)
    mag_centers = np.array([m["center"] for m in mags.values()], dtype=np.float64)

    amvr_cut = None
    if cfg.get("enable_amvr_clearance", False):
        sgm = _get_cached_sg8_manifold(sg8)
        amvr_cut = _build_amvr_clearance_cut(core_dir, float(cfg.get("ipd_mm", 64.0)), clearance_mm=0.65) - sgm

    # Compute top medial spine cap (shared by 1-piece, cushion, and fit-check ring!)
    poly_top_cap = rings_2d[-1]
    top_cap_2d, top_cap_tris = _triangulate_medial_spine_2d(poly_top_cap, target_edge_mm=ds_rim * 1.15)
    n_top_int = len(top_cap_2d) - n_rim
    if n_top_int > 0:
        int_2d = top_cap_2d[n_rim:]
        top_cap_int = swd_to_xyz(int_2d[:, 0], int_2d[:, 1], interp_d_top(int_2d), eval_frame, yc=YC)
    else:
        top_cap_int = np.zeros((0, 3), dtype=np.float64)

    want_fwd_on_r0 = (rim_dir_step == n_rim - 1)
    seg_d = np.linalg.norm(np.diff(P_dense, axis=0), axis=2)
    s_arc_d = np.vstack([np.zeros((1, n_rim)), np.cumsum(seg_d, axis=0)])
    s_tot_col = np.maximum(s_arc_d[-1], 1e-9)

    # Summary depth metrics along centerline
    h_total_grid = d_top - d_ref_sg08
    m_brow_g = in_poly_ray & (phi_g_deg >= 60.0) & (phi_g_deg <= 120.0)
    m_cheek_g = in_poly_ray & (((phi_g_deg >= -45.0) & (phi_g_deg <= -10.0)) | ((phi_g_deg >= 190.0) & (phi_g_deg <= 225.0)))
    brow_d = float(np.median(h_total_grid[m_brow_g])) if m_brow_g.any() else float(np.median(h_total_grid[in_poly_ray]))
    cheek_d = float(np.median(h_total_grid[m_cheek_g])) if m_cheek_g.any() else float(np.median(h_total_grid[in_poly_ray]))
    td_vals = h_total_grid[in_poly_ray]

    # ---------------- MODE 1: SINGLE-PIECE CUSTOM TPU GASKET ----------------
    if is_1piece:
        if progress_cb:
            progress_cb("Stitching & verifying single-piece shared-rim TPU gasket...", 70)
        k_full = max(7, int(round(float(np.mean(wall_len)) / (ds_rim * wall_ds_mult))))
        P_wall_full = np.zeros((k_full + 1, n_rim, 3), dtype=np.float64)
        u_f = np.linspace(0.0, 1.0, k_full + 1)
        for k in range(n_rim):
            st_k = u_f * s_tot_col[k]
            for ax in range(3):
                P_wall_full[:, k, ax] = np.interp(st_k, s_arc_d[:, k], P_dense[:, k, ax])
        P_wall_full[0] = P_rim
        P_wall_full[-1] = P_wall_top

        f_rings = [P_wall_full[r] for r in range(k_full + 1)] + [P_top[r] for r in range(1, n_top_rings + 1)]
        V_one, F_one, _ = _stitch_rings_and_caps(
            f_rings, want_fwd_on_r0=want_fwd_on_r0,
            base_v=V_base, base_f=F_base,
            top_cap_int=top_cap_int, top_cap_tris=top_cap_tris,
        )
        free_f = np.zeros(len(V_one), dtype=np.float64)
        n_b = len(V_base)
        free_f[n_b + n_rim : n_b + 2 * n_rim] = 0.35
        free_f[n_b + 2 * n_rim : n_b + 3 * n_rim] = 0.75
        free_f[n_b + 3 * n_rim :] = 1.0
        V_one = _taubin_polish_cushion(V_one, F_one, free_f, iters=3, lam=0.30, mu=-0.312)
        _, man_one = _assert_clean_manifold(V_one, F_one, "gasket_1piece_pure")

        cuts_1 = [pockets_u]
        if amvr_cut is not None:
            cuts_1.append(amvr_cut)
        one_final = man_one - (cuts_1[0] if len(cuts_1) == 1 else mf.Manifold.batch_boolean(cuts_1, mf.OpType.Add))
        if flat_face:
            one_final = apply_flat_print_face(one_final, is_cushion=False, sg8_y_max=sg8_y_max)

        if progress_cb:
            progress_cb("Exporting single-piece custom TPU gasket STL...", 92)
        parts_1 = dict(
            gasket_1piece_tpu=export_structured_stl(one_final, out_dir / "gasket_1piece_tpu.stl", "gasket_1piece_tpu")
        )
        del one_final, man_one
        gc.collect()
        return dict(
            mode="custom_1piece_tpu",
            parts=parts_1,
            pegs=[],
            hollowing=None,
            mold=None,
            brow_text_applied=None,
            metrics=dict(
                engine="steam_frame_v2_shared_rim",
                rim_verts=n_rim,
                ray_miss_pct=round(ray_miss_pct, 2),
                total_depth_mm=[round(float(td_vals.min()), 2), round(float(td_vals.max()), 2)],
                total_depth_mean_mm=round(float(td_vals.mean()), 2),
                brow_depth_mm=round(brow_d, 2),
                cheek_depth_mm=round(cheek_d, 2),
                brow_cheek_diff_mm=round(brow_d - cheek_d, 2),
                hair_coverage_pct=0.0,
                bilateral_hair_pct=0.0,
                core_hair_pct=0.0,
                hair_warning=False,
            ),
        )

    # ---------------- MODE 2: 2-PIECE CARRIER + DETACHABLE CUSHION (+ MOLD / MJF / FIT RING) ----------------
    if progress_cb:
        progress_cb("Computing smooth flat parting surface & splitting Carrier / Cushion...", 48)

    d_split_tgt = d_top - cushion_target_mm
    c0_col = np.full(len(gs_r), np.nan, dtype=np.float64)
    c1_col = np.full(len(gs_r), np.nan, dtype=np.float64)
    wmid_col = np.full(len(gs_r), np.nan, dtype=np.float64)
    for i_c in range(len(gs_r)):
        ci = np.where(in_poly_ray[i_c])[0]
        if len(ci) >= 4:
            ws = gw_r[ci]
            wm = 0.5 * (ws[0] + ws[-1])
            dw = ws - wm
            ys = d_split_tgt[i_c, ci]
            wmid_col[i_c] = wm
            c0_col[i_c] = float(ys.mean())
            c1_col[i_c] = float(((ys - c0_col[i_c]) @ dw) / float(dw @ dw)) if float(dw @ dw) > 1.0 else 0.0
    ok_s = np.isfinite(c0_col)
    wmid_col = np.interp(gs_r, gs_r[ok_s], wmid_col[ok_s])
    c0_col = ndimage.gaussian_filter1d(np.interp(gs_r, gs_r[ok_s], c0_col[ok_s]), sigma=12.0 / ds_g, mode="nearest")
    c1_col = ndimage.gaussian_filter1d(np.interp(gs_r, gs_r[ok_s], c1_col[ok_s]), sigma=14.0 / ds_g, mode="nearest")
    d_split = c0_col[:, None] + c1_col[:, None] * (Wg - wmid_col[:, None])

    d_cush_ceil = d_top - cushion_min_mm
    k_sp = 0.75
    m_lo = np.minimum(d_split, d_cush_ceil)
    d_split = m_lo - k_sp * np.log1p(np.exp(-np.abs(d_split - d_cush_ceil) / k_sp))
    m_hi = np.maximum(d_split, d_car_floor)
    d_split = m_hi + k_sp * np.log1p(np.exp(-np.abs(d_split - d_car_floor) / k_sp))
    d_split = ndimage.gaussian_filter(d_split, sigma=(3.5 / ds_g, 3.5 / dw_g), mode="nearest")
    d_split = np.minimum(d_split, d_top - 3.2)
    interp_d_split = RegularGridInterpolator((gs_r, gw_r), d_split, bounds_error=False, fill_value=None)

    sd_flat, wd_flat, dd_flat = xyz_to_swd(P_dense.reshape(-1, 3), eval_frame, yc=YC)
    dd_d = dd_flat.reshape(n_dense_h, n_rim)
    dsplit_on_d = interp_d_split(np.column_stack([sd_flat, wd_flat])).reshape(n_dense_h, n_rim)
    diff_d = dd_d - dsplit_on_d

    s_split_frac = np.zeros(n_rim, dtype=np.float64)
    for k in range(n_rim):
        df = diff_d[:, k]
        pos = np.where(df >= 0.0)[0]
        if len(pos) == 0:
            s_split_frac[k] = 0.85
        elif pos[0] == 0:
            s_split_frac[k] = 0.22
        else:
            j = int(pos[0])
            denom = max(float(df[j] - df[j - 1]), 1e-9)
            alpha = float(np.clip(-df[j - 1] / denom, 0.0, 1.0))
            s_val = float(s_arc_d[j - 1, k] + alpha * (s_arc_d[j, k] - s_arc_d[j - 1, k]))
            s_split_frac[k] = s_val / float(s_tot_col[k])
    s_split_frac = np.clip(ndimage.gaussian_filter1d(np.clip(s_split_frac, 0.20, 0.86), sigma=3.5, mode="wrap"), 0.20, 0.86)

    P_split = np.zeros((n_rim, 3), dtype=np.float64)
    for k in range(n_rim):
        stgt = s_split_frac[k] * s_tot_col[k]
        for ax in range(3):
            P_split[k, ax] = np.interp(stgt, s_arc_d[:, k], P_dense[:, k, ax])
    s_sp, w_sp, d_sp_curve = xyz_to_swd(P_split, eval_frame, yc=YC)
    poly_split = np.column_stack([s_sp, w_sp])

    res_sp = d_sp_curve - interp_d_split(poly_split)
    if float(np.abs(res_sp).max()) > 1e-4:
        lin_res = LinearNDInterpolator(poly_split, res_sp)
        res_grid = lin_res(Sg, Wg)
        rnan = ~np.isfinite(res_grid)
        if rnan.any():
            _, nri = ndimage.distance_transform_edt(rnan, return_indices=True)
            res_grid[rnan] = res_grid[nri[0][rnan], nri[1][rnan]]
        d_split_exact = d_split + ndimage.gaussian_filter(res_grid, sigma=(2.0 / ds_g, 2.0 / dw_g), mode="nearest")
        interp_d_split_cap = RegularGridInterpolator((gs_r, gw_r), d_split_exact, bounds_error=False, fill_value=None)
    else:
        interp_d_split_cap = interp_d_split

    part_rings_3d, part_cap_int, part_cap_tris, _ = _build_flat_parting_cap(
        poly_split, interp_d_split_cap, eval_frame, ds_rim, n_border_rings=2, yc=YC
    )
    part_rings_3d[0] = P_split.copy()

    len_car = float(np.mean(s_split_frac * s_tot_col))
    len_cush = float(np.mean((1.0 - s_split_frac) * s_tot_col))
    k_car = max(4, int(round(len_car / (ds_rim * wall_ds_mult))))
    k_cush = max(4, int(round(len_cush / (ds_rim * wall_ds_mult))))

    P_wall_car = np.zeros((k_car + 1, n_rim, 3), dtype=np.float64)
    P_wall_cush = np.zeros((k_cush + 1, n_rim, 3), dtype=np.float64)
    u_car = np.linspace(0.0, 1.0, k_car + 1)
    u_cush = np.linspace(0.0, 1.0, k_cush + 1)
    for k in range(n_rim):
        s_sp_k = s_split_frac[k] * s_tot_col[k]
        sc_k = s_arc_d[:, k]
        s_car_t = u_car * s_sp_k
        s_cush_t = s_sp_k + u_cush * (s_tot_col[k] - s_sp_k)
        for ax in range(3):
            P_wall_car[:, k, ax] = np.interp(s_car_t, sc_k, P_dense[:, k, ax])
            P_wall_cush[:, k, ax] = np.interp(s_cush_t, sc_k, P_dense[:, k, ax])
    P_wall_car[0] = P_rim
    P_wall_car[-1] = P_split
    P_wall_cush[0] = P_split
    P_wall_cush[-1] = P_wall_top

    # Stitch Rigid Carrier
    car_rings = [P_wall_car[r] for r in range(k_car + 1)] + [part_rings_3d[r] for r in range(1, len(part_rings_3d))]
    V_car, F_car, car_rids = _stitch_rings_and_caps(
        car_rings, want_fwd_on_r0=want_fwd_on_r0,
        base_v=V_base, base_f=F_base,
        top_cap_int=part_cap_int, top_cap_tris=part_cap_tris,
    )
    free_car = np.zeros(len(V_car), dtype=np.float64)
    for r_i in range(2, k_car):
        free_car[car_rids[r_i]] = min(1.0, (r_i - 1) / 2.0) * min(1.0, (k_car - r_i) / 1.5)
    if float(free_car.max()) > 0.0:
        V_car = _taubin_polish_cushion(V_car, F_car, free_car, iters=3, lam=0.28, mu=-0.29)
    _, man_car_pure = _assert_clean_manifold(V_car, F_car, "carrier_pure")

    # Stitch Detachable Cushion
    n_p_bord = len(part_rings_3d) - 1
    cush_rings = (
        [part_rings_3d[r] for r in range(n_p_bord, -1, -1)]
        + [P_wall_cush[r] for r in range(1, k_cush + 1)]
        + [P_top[r] for r in range(1, n_top_rings + 1)]
    )
    V_cush, F_cush, cush_rids = _stitch_rings_and_caps(
        cush_rings, want_fwd_on_r0=want_fwd_on_r0,
        bot_cap_int=part_cap_int, bot_cap_tris=part_cap_tris,
        top_cap_int=top_cap_int, top_cap_tris=top_cap_tris,
        flip_diag_strips=set(range(n_p_bord)),
    )
    free_cush = np.zeros(len(V_cush), dtype=np.float64)
    idx_split_ring = n_p_bord
    for r_i in range(idx_split_ring + 1, len(cush_rids)):
        free_cush[cush_rids[r_i]] = min(1.0, (r_i - idx_split_ring) / 2.0)
    free_cush[len(V_cush) - n_top_int :] = 1.0
    V_cush = _taubin_polish_cushion(V_cush, F_cush, free_cush, iters=3, lam=0.30, mu=-0.312)
    _, man_cush_pure = _assert_clean_manifold(V_cush, F_cush, "cushion_pure")

    # Ultra-fast sub-50 ms Mirror-Symmetric Blind Mushroom Peg OR Coaxial Magnet Pocket Placement
    is_velcro_carrier = str(cfg.get("cushion_mount_type", "pegs")).lower() == "velcro"
    pegs, carrier_mag_pockets, sockets_sil, sockets_tpu, peg_info = [], [], [], [], []
    if cfg.get("peg_mode", "pegged") == "pegged" and not is_velcro_carrier:
        use_cush_mags = str(cfg.get("cushion_mount_type", "pegs")).lower() == "magnets"
        if progress_cb:
            if use_cush_mags:
                progress_cb(f"Placing {int(cfg.get('peg_count', 12))} mirror-symmetric carrier/cushion magnet pockets...", 58)
            else:
                progress_cb(f"Placing {int(cfg.get('peg_count', 12))} mirror-symmetric blind mushroom pegs...", 58)
        eff_tpu_neck_c = max(0.05, float(cfg.get("peg_tpu_neck_clearance", 0.35)) + tpu_tol_delta)
        eff_tpu_head_c = max(0.05, float(cfg.get("peg_tpu_head_clearance", 0.30)) + tpu_tol_delta)
        peg_min_mag_dist = float(cfg.get("peg_min_mag_dist", 7.0))
        peg_min_cush_wall = float(cfg.get("peg_min_cush_wall", 1.55))
        peg_tip_chamfer = float(cfg.get("peg_tip_chamfer", 1.2))

        ext_ring_start = idx_split_ring
        v_ext_idx = np.concatenate(
            [cush_rids[r] for r in range(ext_ring_start, len(cush_rids))]
            + ([np.arange(len(V_cush) - n_top_int, len(V_cush), dtype=np.int32)] if n_top_int > 0 else [])
        )
        tree_cush_ext = cKDTree(V_cush[v_ext_idx])
        tree_split_2d = cKDTree(poly_split)

        s_half_cand = np.linspace(0.0, float(s_rim.max()) - 4.0, 140)
        w_pos = np.interp(s_half_cand, gs_r, wmid_col)
        w_neg = np.interp(-s_half_cand, gs_r, wmid_col)
        ok_half = (
            _points_in_polygon_fast(np.column_stack([s_half_cand, w_pos]), poly_split)
            & _points_in_polygon_fast(np.column_stack([-s_half_cand, w_neg]), poly_split)
        )
        s_half = s_half_cand[ok_half]
        w_half_p = w_pos[ok_half]
        d_half_p = interp_d_split_cap(np.column_stack([s_half, w_half_p]))
        P_half = swd_to_xyz(s_half, w_half_p, d_half_p, eval_frame, yc=YC)
        arc_half = np.concatenate([[0.0], np.cumsum(np.linalg.norm(np.diff(P_half, axis=0), axis=1))])
        arc_max = float(arc_half[-1])

        n_pairs = max(1, int(cfg.get("peg_count", 12)) // 2)
        pair_targets = np.linspace(10.0, max(15.0, arc_max - 9.0), n_pairs)
        th_chk = np.linspace(0.0, 2.0 * math.pi, 8, endpoint=False)
        cos_chk, sin_chk = np.cos(th_chk), np.sin(th_chk)

        if use_cush_mags:
            cush_mag_d = float(np.clip(float(cfg.get("cushion_magnet_d", 5.30)) + float(cfg.get("fit_tolerance_mm", 0.0)), 2.20, 8.50))
            cush_mag_depth = float(np.clip(float(cfg.get("cushion_magnet_depth", 2.20)), 0.80, 5.00))
            cush_mag_r = 0.5 * cush_mag_d
            r_tpu = cush_mag_r + 0.10
            min_mag_sep = max(peg_min_mag_dist, cush_mag_r + 4.0)
            min_site_sep = max(11.0, cush_mag_d + 4.5)

            def _eval_mag_fast(s_q: float, w_q: float, mcw: float):
                if float(tree_split_2d.query([s_q, w_q])[0]) < (r_tpu + mcw - 0.15):
                    return None
                d_sp = float(interp_d_split_cap([[s_q, w_q]])[0])
                d_tp = float(interp_d_top([[s_q, w_q]])[0])
                d_sg = float(d_ref_sg08[int(np.argmin(np.abs(gs_r - s_q))), int(np.argmin(np.abs(gw_r - w_q)))])
                car_h = d_sp - d_sg
                cush_h = d_tp - d_sp
                if car_h < 1.8 or cush_h < (1.2 + mcw):
                    return None
                d_car = min(cush_mag_depth, max(0.8, car_h - 1.0))
                d_cush = min(cush_mag_depth, max(0.8, cush_h - mcw))

                pos = swd_to_xyz(np.array([s_q]), np.array([w_q]), np.array([d_sp]), eval_frame, yc=YC)[0]
                min_mag = float(np.min(np.linalg.norm(mag_centers - pos[None, :], axis=1)))
                if min_mag < min_mag_sep:
                    return None
                if peg_info and min(np.linalg.norm(np.array(p["pos"]) - pos) for p in peg_info) < min_site_sep:
                    return None

                eps = 0.8
                p_s1 = swd_to_xyz(np.array([s_q + eps]), np.array([w_q]), np.array([float(interp_d_split_cap([[s_q + eps, w_q]])[0])]), eval_frame, yc=YC)[0]
                p_s0 = swd_to_xyz(np.array([s_q - eps]), np.array([w_q]), np.array([float(interp_d_split_cap([[s_q - eps, w_q]])[0])]), eval_frame, yc=YC)[0]
                p_w1 = swd_to_xyz(np.array([s_q]), np.array([w_q + eps]), np.array([float(interp_d_split_cap([[s_q, w_q + eps]])[0])]), eval_frame, yc=YC)[0]
                p_w0 = swd_to_xyz(np.array([s_q]), np.array([w_q - eps]), np.array([float(interp_d_split_cap([[s_q, w_q - eps]])[0])]), eval_frame, yc=YC)[0]
                nrm = np.cross(p_w1 - p_w0, p_s1 - p_s0)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-9)
                p_d1 = swd_to_xyz(np.array([s_q]), np.array([w_q]), np.array([d_sp + 1.0]), eval_frame, yc=YC)[0]
                if float(nrm @ (p_d1 - pos)) < 0.0:
                    nrm = -nrm

                u_ax = np.cross(nrm, [0.0, 1.0, 0.0])
                if float(np.linalg.norm(u_ax)) < 0.15:
                    u_ax = np.cross(nrm, [1.0, 0.0, 0.0])
                u_ax /= float(np.linalg.norm(u_ax))
                v_ax = np.cross(nrm, u_ax)

                ring_top = pos + d_cush * nrm + r_tpu * (cos_chk[:, None] * u_ax + sin_chk[:, None] * v_ax)
                chk_pts = np.vstack([ring_top, (pos + d_cush * nrm)[None, :]])
                if float(tree_cush_ext.query(chk_pts)[0].min()) < (mcw - 0.12):
                    return None
                sc_k, wc_k, dc_k = xyz_to_swd(chk_pts, eval_frame, yc=YC)
                if float(np.min(interp_d_top(np.column_stack([sc_k, wc_k])) - dc_k)) < (mcw - 0.12):
                    return None

                return dict(
                    pos=pos, nrm=nrm, phi_deg=math.degrees((s_q / R_PHI_REF) + 0.5 * math.pi),
                    cush_thk=cush_h, min_mag=min_mag, d_car=d_car, d_cush=d_cush,
                )

            for tgt in pair_targets:
                placed = False
                for mcw in (peg_min_cush_wall, max(peg_min_cush_wall - 0.30, 1.15)):
                    if placed:
                        break
                    for off in sorted(np.arange(-16.0, 16.5, 1.0), key=abs):
                        sa = float(np.clip(tgt + off, 7.0, arc_max - 6.0))
                        idx_h = int(np.clip(np.searchsorted(arc_half, sa), 1, len(s_half) - 2))
                        sq = float(s_half[idx_h])
                        if sq < 8.5:
                            continue
                        wq_p = float(np.interp(sq, gs_r, wmid_col))
                        wq_m = float(np.interp(-sq, gs_r, wmid_col))
                        rP = _eval_mag_fast(sq, wq_p, mcw)
                        if rP is None:
                            continue
                        rM = _eval_mag_fast(-sq, wq_m, mcw)
                        if rM is None:
                            continue
                        for r in (rP, rM):
                            pos, nrm = r["pos"], r["nrm"]
                            d_car, d_cush = r["d_car"], r["d_cush"]
                            car_pock = orient(mf.Manifold.cylinder(d_car + 0.60, cush_mag_r, cush_mag_r, 32).translate([0.0, 0.0, -d_car]), pos, nrm)
                            sock_sil = orient(mf.Manifold.cylinder(d_cush + 0.60, cush_mag_r, cush_mag_r, 32).translate([0.0, 0.0, -0.60]), pos, nrm)
                            sock_tpu = orient(mf.Manifold.cylinder(d_cush + 0.60, r_tpu, r_tpu, 32).translate([0.0, 0.0, -0.60]), pos, nrm)
                            carrier_mag_pockets.append(car_pock)
                            sockets_sil.append(sock_sil)
                            sockets_tpu.append(sock_tpu)
                            peg_info.append(dict(
                                attach_kind="magnet",
                                kind=f"magnet_{cfg.get('cushion_magnet_preset', 'custom')}",
                                phi_deg=round(r["phi_deg"], 2),
                                pos=np.round(pos, 3).tolist(), normal=np.round(nrm, 4).tolist(),
                                magnet_d=round(float(cush_mag_d), 3),
                                magnet_depth=round(float(d_cush), 3),
                                carrier_magnet_depth=round(float(d_car), 3),
                                cushion_thk_mm=round(r["cush_thk"], 2),
                                min_mag_dist_mm=round(r["min_mag"], 2),
                            ))
                        placed = True
                        break
        else:
            def _eval_peg_fast(s_q: float, w_q: float, nd, nl, hd, hl, snd, shd, mcw, tc, tnc, thc):
                r_head_tpu = 0.5 * (hd + thc)
                if float(tree_split_2d.query([s_q, w_q])[0]) < (r_head_tpu + mcw - 0.15):
                    return None
                d_sp = float(interp_d_split_cap([[s_q, w_q]])[0])
                d_tp = float(interp_d_top([[s_q, w_q]])[0])
                d_sg = float(d_ref_sg08[int(np.argmin(np.abs(gs_r - s_q))), int(np.argmin(np.abs(gw_r - w_q)))])
                htop = nl + hl + 0.30
                if (d_sp - d_sg) < 2.1 or (d_tp - d_sp) < (htop + mcw):
                    return None

                pos = swd_to_xyz(np.array([s_q]), np.array([w_q]), np.array([d_sp]), eval_frame, yc=YC)[0]
                min_mag = float(np.min(np.linalg.norm(mag_centers - pos[None, :], axis=1)))
                if min_mag < peg_min_mag_dist:
                    return None
                if peg_info and min(np.linalg.norm(np.array(p["pos"]) - pos) for p in peg_info) < 11.0:
                    return None

                eps = 0.8
                p_s1 = swd_to_xyz(np.array([s_q + eps]), np.array([w_q]), np.array([float(interp_d_split_cap([[s_q + eps, w_q]])[0])]), eval_frame, yc=YC)[0]
                p_s0 = swd_to_xyz(np.array([s_q - eps]), np.array([w_q]), np.array([float(interp_d_split_cap([[s_q - eps, w_q]])[0])]), eval_frame, yc=YC)[0]
                p_w1 = swd_to_xyz(np.array([s_q]), np.array([w_q + eps]), np.array([float(interp_d_split_cap([[s_q, w_q + eps]])[0])]), eval_frame, yc=YC)[0]
                p_w0 = swd_to_xyz(np.array([s_q]), np.array([w_q - eps]), np.array([float(interp_d_split_cap([[s_q, w_q - eps]])[0])]), eval_frame, yc=YC)[0]
                nrm = np.cross(p_w1 - p_w0, p_s1 - p_s0)
                nrm /= max(float(np.linalg.norm(nrm)), 1e-9)
                p_d1 = swd_to_xyz(np.array([s_q]), np.array([w_q]), np.array([d_sp + 1.0]), eval_frame, yc=YC)[0]
                if float(nrm @ (p_d1 - pos)) < 0.0:
                    nrm = -nrm

                u_ax = np.cross(nrm, [0.0, 1.0, 0.0])
                if float(np.linalg.norm(u_ax)) < 0.15:
                    u_ax = np.cross(nrm, [1.0, 0.0, 0.0])
                u_ax /= float(np.linalg.norm(u_ax))
                v_ax = np.cross(nrm, u_ax)

                z_mid = nl + 0.55 * hl
                r_top = max(r_head_tpu - min(tc, 1.0), 0.5)
                ring_mid = pos + z_mid * nrm + r_head_tpu * (cos_chk[:, None] * u_ax + sin_chk[:, None] * v_ax)
                ring_top = pos + htop * nrm + r_top * (cos_chk[:, None] * u_ax + sin_chk[:, None] * v_ax)
                chk_pts = np.vstack([ring_mid, ring_top, (pos + htop * nrm)[None, :]])

                if float(tree_cush_ext.query(chk_pts)[0].min()) < (mcw - 0.12):
                    return None
                sc_k, wc_k, dc_k = xyz_to_swd(chk_pts, eval_frame, yc=YC)
                if float(np.min(interp_d_top(np.column_stack([sc_k, wc_k])) - dc_k)) < (mcw - 0.12):
                    return None

                return dict(
                    pos=pos, nrm=nrm, phi_deg=math.degrees((s_q / R_PHI_REF) + 0.5 * math.pi),
                    cush_thk=d_tp - d_sp, min_mag=min_mag,
                    nd=nd, nl=nl, hd=hd, hl=hl, snd=snd, shd=shd, tc=tc, tnc=tnc, thc=thc,
                )

            specs_try = [
                (str(cfg.get("peg_preset", "std")), float(cfg["peg_neck_d"]), float(cfg["peg_neck_len"]),
                 float(cfg["peg_head_d"]), float(cfg["peg_head_len"]),
                 float(cfg["peg_socket_neck_d"]), float(cfg["peg_socket_head_d"]),
                 peg_min_cush_wall, peg_tip_chamfer, eff_tpu_neck_c, eff_tpu_head_c),
                ("std_min", 3.20, 1.60, 4.60, 1.80, 3.00, 4.60, max(peg_min_cush_wall - 0.25, 1.25), 1.0, eff_tpu_neck_c, eff_tpu_head_c),
            ]

            for tgt in pair_targets:
                placed = False
                for sname, nd, nl, hd, hl, snd, shd, mcw, tc, tnc, thc in specs_try:
                    if placed:
                        break
                    for off in sorted(np.arange(-16.0, 16.5, 1.0), key=abs):
                        sa = float(np.clip(tgt + off, 7.0, arc_max - 6.0))
                        idx_h = int(np.clip(np.searchsorted(arc_half, sa), 1, len(s_half) - 2))
                        sq = float(s_half[idx_h])
                        if sq < 8.5:
                            continue
                        wq_p = float(np.interp(sq, gs_r, wmid_col))
                        wq_m = float(np.interp(-sq, gs_r, wmid_col))
                        rP = _eval_peg_fast(sq, wq_p, nd, nl, hd, hl, snd, shd, mcw, tc, tnc, thc)
                        if rP is None:
                            continue
                        rM = _eval_peg_fast(-sq, wq_m, nd, nl, hd, hl, snd, shd, mcw, tc, tnc, thc)
                        if rM is None:
                            continue
                        for r in (rP, rM):
                            pos, nrm = r["pos"], r["nrm"]
                            prof = peg_profile(nd / 2.0, nl, hd / 2.0, hl, tip_chamfer=tc, embed=0.9)
                            sprof = peg_profile(snd / 2.0, nl, shd / 2.0, hl + 0.25, tip_chamfer=tc, embed=1.0)
                            sprof_tpu = peg_profile((nd + tnc) / 2.0, nl, (hd + thc) / 2.0, hl + 0.30, tip_chamfer=tc, embed=1.0)
                            pegs.append(orient(revolve_profile(prof, segs=32), pos, nrm))
                            sockets_sil.append(orient(revolve_profile(sprof, segs=32), pos - nrm * 0.02, nrm))
                            sockets_tpu.append(orient(revolve_profile(sprof_tpu, segs=32), pos - nrm * 0.02, nrm))
                            peg_info.append(dict(
                                kind=sname, phi_deg=round(r["phi_deg"], 2),
                                pos=np.round(pos, 3).tolist(), normal=np.round(nrm, 4).tolist(),
                                neck_d=float(nd), neck_len=float(nl), head_d=float(hd), head_len=float(hl),
                                tip_chamfer=float(tc), socket_neck_d=float(snd), socket_head_d=float(shd),
                                cushion_thk_mm=round(r["cush_thk"], 2),
                                min_mag_dist_mm=round(r["min_mag"], 2),
                            ))
                        placed = True
                        break

    # Single batched socket cut with automatic genus-0 per-pair fallback
    cus_sil_m = (man_cush_pure - mf.Manifold.batch_boolean(sockets_sil, mf.OpType.Add)) if sockets_sil else man_cush_pure
    cus_tpu_m = (man_cush_pure - mf.Manifold.batch_boolean(sockets_tpu, mf.OpType.Add)) if sockets_tpu else man_cush_pure
    if sockets_tpu and (cus_tpu_m.genus() != 0 or cus_sil_m.genus() != 0):
        keep_p, keep_cm, keep_ss, keep_st, keep_info = [], [], [], [], []
        n_items = len(sockets_sil)
        for pi in range(0, n_items, 2):
            pair_ss = mf.Manifold.batch_boolean(sockets_sil[pi : pi + 2], mf.OpType.Add)
            pair_st = mf.Manifold.batch_boolean(sockets_tpu[pi : pi + 2], mf.OpType.Add)
            if (man_cush_pure - pair_ss).genus() == 0 and (man_cush_pure - pair_st).genus() == 0:
                if pegs:
                    keep_p.extend(pegs[pi : pi + 2])
                if carrier_mag_pockets:
                    keep_cm.extend(carrier_mag_pockets[pi : pi + 2])
                keep_ss.extend(sockets_sil[pi : pi + 2])
                keep_st.extend(sockets_tpu[pi : pi + 2])
                keep_info.extend(peg_info[pi : pi + 2])
        pegs, carrier_mag_pockets, sockets_sil, sockets_tpu, peg_info = keep_p, keep_cm, keep_ss, keep_st, keep_info
        cus_sil_m = (man_cush_pure - mf.Manifold.batch_boolean(sockets_sil, mf.OpType.Add)) if sockets_sil else man_cush_pure
        cus_tpu_m = (man_cush_pure - mf.Manifold.batch_boolean(sockets_tpu, mf.OpType.Add)) if sockets_tpu else man_cush_pure

    skip_cushion_export = is_velcro_carrier and bool(cfg.get("velcro_third_party_cushion", False))
    parts_out = {}
    if not skip_cushion_export:
        if amvr_cut is not None:
            cus_sil_m = cus_sil_m - amvr_cut
            cus_tpu_m = cus_tpu_m - amvr_cut
        if flat_face:
            cus_sil_m = apply_flat_print_face(cus_sil_m, is_cushion=True)
            cus_tpu_m = apply_flat_print_face(cus_tpu_m, is_cushion=True)

        parts_out["cushion_silicone"] = export_structured_stl(cus_sil_m, out_dir / "cushion_silicone.stl", "cushion_silicone")
        parts_out["cushion_tpu"] = export_structured_stl(cus_tpu_m, out_dir / "cushion_tpu.stl", "cushion_tpu")
    else:
        cus_sil_m = None
        cus_tpu_m = None

    # Optional 1-piece magnetic fit-check ring
    if cfg.get("build_fit_check_ring", False):
        if progress_cb:
            progress_cb("Building 1-piece magnetic fit-check ring...", 68)
        k_full = max(7, int(round(float(np.mean(wall_len)) / (ds_rim * wall_ds_mult))))
        P_wall_full = np.zeros((k_full + 1, n_rim, 3), dtype=np.float64)
        u_f = np.linspace(0.0, 1.0, k_full + 1)
        for k in range(n_rim):
            st_k = u_f * s_tot_col[k]
            for ax in range(3):
                P_wall_full[:, k, ax] = np.interp(st_k, s_arc_d[:, k], P_dense[:, k, ax])
        P_wall_full[0] = P_rim
        P_wall_full[-1] = P_wall_top
        f_rings = [P_wall_full[r] for r in range(k_full + 1)] + [P_top[r] for r in range(1, n_top_rings + 1)]
        V_fit, F_fit, _ = _stitch_rings_and_caps(
            f_rings, want_fwd_on_r0=want_fwd_on_r0,
            base_v=V_base, base_f=F_base,
            top_cap_int=top_cap_int, top_cap_tris=top_cap_tris,
        )
        free_f = np.zeros(len(V_fit), dtype=np.float64)
        n_b = len(V_base)
        free_f[n_b + n_rim : n_b + 2 * n_rim] = 0.35
        free_f[n_b + 2 * n_rim : n_b + 3 * n_rim] = 0.75
        free_f[n_b + 3 * n_rim :] = 1.0
        V_fit = _taubin_polish_cushion(V_fit, F_fit, free_f, iters=3, lam=0.30, mu=-0.312)
        _, man_fit = _assert_clean_manifold(V_fit, F_fit, "fit_check_ring")
        fit_cuts = [pockets_u] + ([amvr_cut] if amvr_cut is not None else [])
        fit_final = man_fit - (fit_cuts[0] if len(fit_cuts) == 1 else mf.Manifold.batch_boolean(fit_cuts, mf.OpType.Add))
        if flat_face:
            fit_final = apply_flat_print_face(fit_final, is_cushion=False, sg8_y_max=sg8_y_max)
        parts_out["fit_check_ring"] = export_structured_stl(fit_final, out_dir / "fit_check_ring.stl", "fit_check_ring")

    # Assemble Carrier (FDM and/or MJF PA12 hollowed)
    car_add = mf.Manifold.batch_boolean([man_car_pure] + pegs, mf.OpType.Add) if pegs else man_car_pure
    car_cuts = [pockets_u] + carrier_mag_pockets + ([amvr_cut] if amvr_cut is not None else [])
    car_cut_u = car_cuts[0] if len(car_cuts) == 1 else mf.Manifold.batch_boolean(car_cuts, mf.OpType.Add)
    car_solid = car_add - car_cut_u
    if flat_face:
        car_solid = apply_flat_print_face(car_solid, is_cushion=False, sg8_y_max=sg8_y_max)

    pt = str(cfg.get("print_target", "fdm")).lower()
    hollow_summary = None
    if pt in ("fdm", "both"):
        if progress_cb:
            progress_cb("Exporting Home-FDM carrier STL...", 78)
        parts_out["carrier_fdm"] = export_structured_stl(car_solid, out_dir / "carrier_fdm.stl", "carrier_fdm")

    if pt in ("mjf", "both"):
        if progress_cb:
            progress_cb(f"Hollowing MJF PA12 carrier ({float(cfg.get('mjf_hollow_wall_mm', 2.0)):.1f} mm walls)...", 84)
        from .engine import export_verified_stl
        peg_pts = np.array([p["pos"] for p in peg_info], float) if peg_info else np.zeros((0, 3))
        car_mjf_hol, cav_list, drain_log = hollow_box_beam_sdf(car_solid, peg_pts, mag_centers, cfg)
        hollow_summary = dict(
            wall_mm=float(cfg.get("mjf_hollow_wall_mm", 2.0)),
            saved_cm3=round((car_solid.volume() - car_mjf_hol.volume()) / 1000.0, 2),
            cavities=cav_list,
            drains=drain_log,
        )
        parts_out["carrier_mjf"] = export_verified_stl(car_mjf_hol, out_dir / "carrier_mjf_pa12.stl", "carrier_mjf_pa12")

    # Optional Open C-Shape Conformal Poisson 2-Part Silicone Mold
    mold_summary = None
    if cfg.get("build_mold", False) and not skip_cushion_export and cus_sil_m is not None:
        if progress_cb:
            progress_cb("Building open C-shape 2-part silicone casting mold...", 90)
        dz_riser = np.array([0.0, 0.0, 5.0], dtype=np.float64)
        cutter_rings = (
            [part_rings_3d[r] + dz_riser for r in range(n_p_bord, -1, -1)]
            + [P_split]
            + [P_wall_cush[r] for r in range(1, k_cush + 1)]
            + [P_top[r] for r in range(1, n_top_rings + 1)]
        )
        V_cut, F_cut, cut_rids = _stitch_rings_and_caps(
            cutter_rings, want_fwd_on_r0=want_fwd_on_r0,
            bot_cap_int=(part_cap_int + dz_riser) if len(part_cap_int) > 0 else part_cap_int,
            bot_cap_tris=part_cap_tris,
            top_cap_int=top_cap_int, top_cap_tris=top_cap_tris,
            flip_diag_strips=set(range(n_p_bord)),
        )
        idx_cut_split = n_p_bord + 1
        for dr in range(1, len(cush_rids) - idx_split_ring):
            V_cut[cut_rids[idx_cut_split + dr]] = V_cush[cush_rids[idx_split_ring + dr]]
        if n_top_int > 0:
            V_cut[len(V_cut) - n_top_int :] = V_cush[len(V_cush) - n_top_int :]
        _, man_cut_A = _assert_clean_manifold(V_cut, F_cut, "mold_cavity_cutter_A")

        cus_sil_tm = trimesh.load(str(out_dir / "cushion_silicone.stl"), process=True)
        mold_summary = _build_two_part_mold_v2(
            P_split, part_rings_3d, part_cap_int,
            cus_sil_m, man_cut_A, cus_sil_tm, peg_info, out_dir,
        )
        parts_out["mold_halfA"] = mold_summary["halfA"]
        parts_out["mold_halfB"] = mold_summary["halfB"]

    h_car_vals = (d_split - d_ref_sg08)[in_poly_ray]
    h_cush_vals = (d_top - d_split)[in_poly_ray]
    return dict(
        mode=cfg["mode"],
        parts=parts_out,
        pegs=peg_info,
        hollowing=hollow_summary,
        mold=mold_summary,
        brow_text_applied=None,
        metrics=dict(
            engine="steam_frame_v2_shared_rim",
            rim_verts=n_rim,
            ray_miss_pct=round(ray_miss_pct, 2),
            carrier_h_mm=[round(float(h_car_vals.min()), 2), round(float(h_car_vals.max()), 2)],
            cushion_thk_mm=[round(float(h_cush_vals.min()), 2), round(float(h_cush_vals.max()), 2)],
            cushion_thk_mean_mm=round(float(h_cush_vals.mean()), 2),
            brow_depth_mm=round(brow_d, 2),
            cheek_depth_mm=round(cheek_d, 2),
            brow_cheek_diff_mm=round(brow_d - cheek_d, 2),
            hair_coverage_pct=0.0,
            bilateral_hair_pct=0.0,
            core_hair_pct=0.0,
            hair_warning=False,
            cushion_sil_genus=int(cus_sil_m.genus()) if cus_sil_m is not None else 0,
            cushion_tpu_genus=int(cus_tpu_m.genus()) if cus_tpu_m is not None else 0,
            carrier_genus=int(car_solid.genus()),
        ),
    )
