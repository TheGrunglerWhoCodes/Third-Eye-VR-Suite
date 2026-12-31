"""Multi-Scan Face Fusion, Auto-Landmarking & Headset Placement Engine.

Accepts 1 to N user face scans (.ply, .obj, .stl, .glb/.gltf), automatically detects units
(m / cm / mm), crops the head ROI, aligns scans via robust point-to-plane ICP, averages them
via Screened Poisson (native Open3D) or feathered spherical depth-map fusion (portable / browser
Pyodide with outlier rejection, hole-filling, bilateral filtering & Taubin polish), guesses
initial facial landmarks (Left Pupil, Right Pupil, Nose Tip), and places the fused face cleanly
into Valve Steam Frame headset coordinates.
"""
from __future__ import annotations

import gc
import json
import math
from pathlib import Path
from typing import Callable

import numpy as np
from scipy import ndimage, sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from .headsets import get_headset_profile
from .mesh_ops import (
    HAS_OPEN3D,
    RaycastingScene,
    SimpleMesh,
    decimate_preview_mesh,
    icp_point_to_plane,
    read_mesh,
    read_ply_landmarks,
    select_vertices_and_largest_component,
    taubin_smooth,
    voxel_downsample_pts,
    write_ply,
)

LENS_PLANE_Z = 3.0408   # Eye-facing clearance plane of Valve ETS lens barrels (mm)
OPT_Y = -0.25           # True vertical optical center of Valve SG07 eye opening (-0.08 mm) & ETS__05 lens glass (-0.85 mm)


def _apply_orientation_preset(verts: np.ndarray, preset: str) -> np.ndarray:
    """Apply optional coordinate-frame preset so +Y is up and face looks toward +Z."""
    v = verts.copy()
    if preset == "y_up_z_fwd":
        return v
    if preset == "y_up_z_back":
        v[:, 0] *= -1.0
        v[:, 2] *= -1.0
        return v
    if preset == "z_up_y_neg_fwd":
        return np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
    if preset == "z_up_y_pos_fwd":
        return np.column_stack([-v[:, 0], v[:, 2], v[:, 1]])
    return v


def load_face_scan(path: str | Path, unit_mode: str = "auto",
                   orientation: str = "y_up_z_fwd") -> tuple[SimpleMesh, dict]:
    """Load any .ply/.obj/.stl/.glb face scan into SimpleMesh in millimeters."""
    p = Path(path)
    raw = read_mesh(p)
    verts = raw.vertices
    faces = raw.faces
    colors = raw.vertex_colors

    if verts is None or len(verts) < 100 or len(faces) < 100:
        raise ValueError(f"Scan '{p.name}' does not contain a valid triangle mesh.")

    # Auto-detect units from bounding box diagonal
    diag = float(np.linalg.norm(verts.max(axis=0) - verts.min(axis=0)))
    if unit_mode == "m" or (unit_mode == "auto" and diag < 2.5):
        scale = 1000.0
        detected_unit = "m"
    elif unit_mode == "cm" or (unit_mode == "auto" and diag < 65.0):
        scale = 10.0
        detected_unit = "cm"
    else:
        scale = 1.0
        detected_unit = "mm"

    verts = _apply_orientation_preset(verts * scale, orientation)
    embedded_lm = read_ply_landmarks(p)
    if embedded_lm is not None:
        pts_lm = np.array([embedded_lm["pupil_L"], embedded_lm["pupil_R"], embedded_lm["nose_tip"]], dtype=np.float64)
        pts_lm = _apply_orientation_preset(pts_lm * scale, orientation)
        embedded_lm = {
            "pupil_L": [round(float(x), 3) for x in pts_lm[0]],
            "pupil_R": [round(float(x), 3) for x in pts_lm[1]],
            "nose_tip": [round(float(x), 3) for x in pts_lm[2]],
            "source": str(embedded_lm.get("source", "baked_ply_header")),
        }
    if colors is None or len(colors) != len(verts):
        has_color = False
        colors = np.tile([0.78, 0.72, 0.68], (len(verts), 1))
    else:
        has_color = True
        colors = np.clip(colors, 0.0, 1.0)

    mesh = SimpleMesh(verts, faces, colors)
    mesh.compute_vertex_normals()
    return mesh, dict(
        filename=p.name,
        raw_diag=round(diag, 4),
        detected_unit=detected_unit,
        scale_applied=scale,
        raw_verts=int(len(verts)),
        raw_faces=int(len(faces)),
        has_color=has_color,
        embedded_landmarks=embedded_lm,
    )


def crop_head(mesh: SimpleMesh) -> tuple[SimpleMesh, np.ndarray]:
    """Isolate the head/face cluster and locate an approximate nose tip (+Z forward, +Y up)."""
    v = mesh.vertices
    ytop = float(np.percentile(v[:, 1], 99.5))
    ybot = float(np.percentile(v[:, 1], 0.5))
    span_y = ytop - ybot
    if span_y > 220.0:
        band = (v[:, 1] < ytop - 70.0) & (v[:, 1] > ytop - 175.0)
    else:
        ymid = 0.5 * (ytop + ybot)
        band = (v[:, 1] > ymid - 45.0) & (v[:, 1] < ymid + 45.0)
    if band.sum() < 50:
        band = np.ones(len(v), dtype=bool)
    xc = float(np.median(v[band, 0]))
    band &= np.abs(v[:, 0] - xc) < 48.0
    if band.sum() < 20:
        band = np.abs(v[:, 0] - xc) < 60.0
    zz = np.where(band, v[:, 2], -1e9)
    tip = v[int(np.argmax(zz))].copy()

    ctr = tip + np.array([0.0, 10.0, -70.0])
    d = np.linalg.norm(v - ctr, axis=1)
    # If this is already a clean, isolated head/bust scan (e.g. re-imported webcam/GNM/FLAME export
    # with <= 55k faces and zero distant room clutter), preserve the full mesh intact (ears, temples, eyeballs).
    if len(mesh.faces) <= 55000 and float((d < 260.0).mean()) > 0.96:
        return mesh.copy(), tip

    keep = (d < 140.0) & (v[:, 1] > tip[1] - 85.0)
    if keep.sum() < 200:
        keep = np.ones(len(v), dtype=bool)
    m2 = select_vertices_and_largest_component(mesh, keep)
    return m2, tip


def _rigid_face_roi(pts: np.ndarray, tip: np.ndarray) -> np.ndarray:
    """Rigid upper-face ROI for ICP (forehead, brow, nose bridge, cheekbones; excludes mouth/jaw)."""
    rel = pts - tip
    return (rel[:, 1] > -15.0) & (rel[:, 1] < 95.0) & (np.abs(rel[:, 0]) < 85.0)


def _spherical_fuse(aligned_meshes: list[SimpleMesh],
                    ref_tip: np.ndarray, step_deg: float = 0.35) -> tuple[SimpleMesh, dict]:
    """Feathered spherical depth-map averaging of 1..N aligned scans with outlier rejection."""
    O = ref_tip + np.array([0.0, 28.0, -100.0])
    az = np.deg2rad(np.arange(-112.0, 112.0 + 1e-9, step_deg))
    el = np.deg2rad(np.arange(-68.0, 72.0 + 1e-9, step_deg))
    A, E = np.meshgrid(az, el)
    D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], axis=-1)
    rays = np.concatenate([np.broadcast_to(O, D.shape), D], axis=-1).reshape(-1, 6).astype(np.float32)

    maps, wts, cols = [], [], []
    coverages = []
    for idx_m in range(len(aligned_meshes)):
        m = aligned_meshes[idx_m]
        sc = RaycastingScene.from_mesh(m)
        try:
            ans = sc.cast_rays(rays)
        finally:
            sc.close()
        t = ans["t_hit"].reshape(D.shape[:2])
        tri = ans["primitive_ids"].reshape(D.shape[:2])
        nrm = ans["primitive_normals"].reshape(D.shape)
        del ans

        valid = np.isfinite(t) & (t > 20.0) & (t < 240.0)
        cosang = np.abs(np.einsum("ijk,ijk->ij", nrm, D))
        del nrm
        valid &= cosang > 0.10
        valid = ndimage.binary_opening(valid, iterations=1)
        lab, n_lab = ndimage.label(valid)
        if n_lab > 1:
            sizes = ndimage.sum(valid, lab, range(1, n_lab + 1))
            valid = lab == (1 + int(np.argmax(sizes)))
        del lab
        dist = ndimage.distance_transform_edt(valid)
        w = (np.clip(dist / 6.0, 0.0, 1.0) * np.clip((cosang - 0.08) / 0.30, 0.08, 1.0)).astype(np.float32)
        del dist, cosang
        w[~valid] = 0.0
        maps.append(np.where(valid, t, 0.0).astype(np.float32))
        wts.append(w)

        vc = m.vertex_colors
        F = m.faces
        c = np.full(D.shape, 0.75, dtype=np.float32)
        ok = valid & (tri >= 0) & (tri < len(F))
        if vc is not None and len(vc) > 0:
            c[ok] = vc[F[tri[ok], 0]].astype(np.float32, copy=False)
        cols.append(c)
        coverages.append(round(float(valid.mean() * 100.0), 1))
        # Release each scan mesh & BVH immediately to keep peak WASM RAM low on iOS/mobile!
        aligned_meshes[idx_m] = None
        del m, sc, t, tri, ok
        gc.collect()
    del rays

    M = np.stack(maps, axis=0)
    Wt = np.stack(wts, axis=0)
    del maps, wts

    overlap_stats = dict(method="spherical", scan_count=len(aligned_meshes), coverages_pct=coverages)
    if len(aligned_meshes) >= 2:
        valid_mask = Wt > 0
        n_valid = valid_mask.sum(axis=0)
        multi = n_valid >= 2
        if multi.any():
            M_multi = np.where(valid_mask[:, multi], M[:, multi], np.nan)
            med_multi = np.nanmedian(M_multi, axis=0)
            spread_multi = np.nanmax(np.abs(M_multi - med_multi[None]), axis=0)
            overlap_stats["overlap_median_diff_mm"] = round(float(np.nanmedian(spread_multi)), 3)
            overlap_stats["overlap_p90_diff_mm"] = round(float(np.nanpercentile(spread_multi, 90)), 3)
            if len(aligned_meshes) == 2:
                both = (Wt[0] > 0) & (Wt[1] > 0)
                diff = np.abs(M[0] - M[1])
                sm0 = ndimage.median_filter(np.where(Wt[0] > 0, M[0], M[1]), size=11)
                sm1 = ndimage.median_filter(np.where(Wt[1] > 0, M[1], M[0]), size=11)
                d0 = np.abs(M[0] - sm0)
                d1 = np.abs(M[1] - sm1)
                pen0 = np.where(both & (diff > 1.0) & (d0 > d1), np.exp(-0.5 * ((d0 - d1) / 1.0) ** 2), 1.0)
                pen1 = np.where(both & (diff > 1.0) & (d1 > d0), np.exp(-0.5 * ((d1 - d0) / 1.0) ** 2), 1.0)
                Wt[0] *= pen0
                Wt[1] *= pen1
            else:
                med_r = np.zeros(M.shape[1:], dtype=np.float64)
                med_r[multi] = med_multi
                dev = np.abs(M - med_r[None])
                pen = np.where(valid_mask & multi[None], np.exp(-0.5 * (np.maximum(dev - 0.8, 0.0) / 1.2) ** 2), 1.0)
                Wt *= pen

    wsum = Wt.sum(axis=0).astype(np.float64)
    valid = wsum > 1e-6
    R = np.where(valid, (M * Wt).sum(axis=0, dtype=np.float64) / np.maximum(wsum, 1e-9), 0.0)
    C = np.where(valid[..., None], (np.stack(cols, axis=0) * Wt[..., None]).sum(axis=0, dtype=np.float64) / np.maximum(wsum, 1e-9)[..., None], 0.75)
    del M, Wt, cols
    gc.collect()

    # Automatic interior hole-filling (heals nose sidewalls, mouth/lip gaps & scan dropouts!)
    filled = ndimage.binary_fill_holes(valid)
    holes = filled & (~valid)
    n_hole_cells = int(holes.sum())
    if n_hole_cells > 0:
        _, nearest_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        R_fill = R.copy()
        R_fill[holes] = R[nearest_idx[0][holes], nearest_idx[1][holes]]
        C_fill = C.copy()
        for ch in range(3):
            C_fill[holes, ch] = C[nearest_idx[0][holes], nearest_idx[1][holes], ch]
        for _ in range(90):
            sm_r = ndimage.uniform_filter(R_fill, size=3, mode="nearest")
            R_fill[holes] = sm_r[holes]
        for ch in range(3):
            c_ch = C_fill[..., ch]
            for _ in range(35):
                sm_c = ndimage.uniform_filter(c_ch, size=3, mode="nearest")
                c_ch[holes] = sm_c[holes]
            C_fill[..., ch] = c_ch
        R = R_fill
        C = C_fill
        valid = filled
    overlap_stats["holes_filled_cells"] = n_hole_cells

    # Edge-preserving bilateral depth filter: removes 1-4 mm TrueDepth camera ripples
    R_raw_valid = R.copy()
    R_work = R.copy()
    for sig_s, sig_r in ((3.2, 2.2), (2.2, 1.8)):
        rad = int(math.ceil(2.0 * sig_s))
        num_b = np.zeros_like(R_work)
        den_b = np.zeros_like(R_work)
        R_pad = np.pad(R_work, rad, mode="edge")
        V_pad = np.pad(valid.astype(np.float64), rad, mode="constant", constant_values=0.0)
        H0, W0 = R_work.shape
        for dy in range(-rad, rad + 1):
            for dx in range(-rad, rad + 1):
                w_sp = math.exp(-0.5 * (dx * dx + dy * dy) / (sig_s * sig_s))
                nbr = R_pad[rad + dy:rad + dy + H0, rad + dx:rad + dx + W0]
                v_nbr = V_pad[rad + dy:rad + dy + H0, rad + dx:rad + dx + W0]
                w_rng = np.exp(-0.5 * ((nbr - R_work) / sig_r) ** 2)
                w_tot = w_sp * w_rng * v_nbr
                num_b += w_tot * nbr
                den_b += w_tot
        R_work = np.where(valid & (den_b > 1e-6), num_b / np.maximum(den_b, 1e-9), R_work)

    sig = 0.95
    num = ndimage.gaussian_filter(np.where(valid, R_work, 0.0), sig)
    den = ndimage.gaussian_filter(valid.astype(np.float64), sig)
    Rs = np.where(valid, num / np.maximum(den, 1e-9), 0.0)
    valid &= den > 0.5
    if valid.any():
        overlap_stats["ripple_smooth_rms_mm"] = round(float(np.sqrt(np.mean((Rs[valid] - R_raw_valid[valid]) ** 2))), 3)

    P = O + D * Rs[..., None]
    H_g, W_g = valid.shape
    vid = np.full((H_g, W_g), -1, dtype=np.int32)
    vid[valid] = np.arange(int(valid.sum()), dtype=np.int32)
    verts = P[valid]
    vcols = np.clip(C[valid], 0.0, 1.0)

    a = vid[:-1, :-1]
    b = vid[:-1, 1:]
    c = vid[1:, 1:]
    d_idx = vid[1:, :-1]
    q_ok = (a >= 0) & (b >= 0) & (c >= 0) & (d_idx >= 0)
    jump_ok = (
        (np.abs(Rs[:-1, :-1] - Rs[:-1, 1:]) < 10.0)
        & (np.abs(Rs[:-1, 1:] - Rs[1:, 1:]) < 10.0)
        & (np.abs(Rs[1:, 1:] - Rs[1:, :-1]) < 10.0)
        & (np.abs(Rs[1:, :-1] - Rs[:-1, :-1]) < 10.0)
    )
    ok = q_ok & jump_ok
    t1 = np.stack([a[ok], b[ok], c[ok]], axis=1)
    t2 = np.stack([a[ok], c[ok], d_idx[ok]], axis=1)
    faces = np.vstack([t1, t2]).astype(np.int32)

    fused = SimpleMesh(verts, faces, vcols)
    fused = select_vertices_and_largest_component(fused, np.ones(len(verts), dtype=bool))
    fused = taubin_smooth(fused, n_iter=10, lam=0.50, mu=-0.53)
    return fused, overlap_stats


def _detect_eyeball_subcomponents(fused: SimpleMesh, nose_tip: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Tier 1: Pose-invariant cornea-apex detector for meshes with separate eyeball shells (GNM/FLAME/ICT/rigged heads)."""
    v = fused.vertices
    f = fused.faces
    n_v = len(v)
    if n_v < 200 or len(f) < 200:
        return None
    if fused.vertex_normals is None or len(fused.vertex_normals) != n_v:
        fused.compute_vertex_normals()
    vn = fused.vertex_normals

    fr = np.concatenate([f[:, 0], f[:, 1], f[:, 2]]).astype(np.int32, copy=False)
    fc = np.concatenate([f[:, 1], f[:, 2], f[:, 0]]).astype(np.int32, copy=False)
    adj = sparse.csr_matrix((np.ones(len(fr), dtype=np.int8), (fr, fc)), shape=(n_v, n_v))
    n_cc, lab = connected_components(adj, directed=False)
    if n_cc < 3:
        return None

    sizes = np.bincount(lab)
    main_id = int(np.argmax(sizes))
    cands = []
    for cid in range(n_cc):
        if cid == main_id:
            continue
        sz = int(sizes[cid])
        if sz < 25 or sz > int(n_v * 0.25):
            continue
        mask = lab == cid
        pts = v[mask]
        dims = np.sort(pts.max(axis=0) - pts.min(axis=0))
        if not (8.0 <= dims[1] <= 34.0 and 10.0 <= dims[2] <= 34.0 and dims[2] / max(dims[1], 1e-6) <= 1.65):
            continue
        ctr = pts.mean(axis=0)
        rel = ctr - nose_tip
        if 8.0 <= rel[1] <= 58.0 and 16.0 <= abs(rel[0]) <= 48.0 and -68.0 <= rel[2] <= -6.0:
            cands.append((sz, ctr, pts, vn[mask]))
    if len(cands) < 2:
        return None

    best = None
    best_sc = 1e9
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            na, ca, pa, nrma = cands[i]
            nb, cb, pb, nrmb = cands[j]
            if ca[0] > cb[0]:
                cL, pL_pts, nL_arr, nL = ca, pa, nrma, na
                cR, pR_pts, nR_arr, nR = cb, pb, nrmb, nb
            else:
                cL, pL_pts, nL_arr, nL = cb, pb, nrmb, nb
                cR, pR_pts, nR_arr, nR = ca, pa, nrma, na
            ipd_c = float(np.linalg.norm(cL - cR))
            if not (48.0 <= ipd_c <= 80.0):
                continue
            if cL[0] <= nose_tip[0] + 14.0 or cR[0] >= nose_tip[0] - 14.0:
                continue
            dy = abs(cL[1] - cR[1])
            dz = abs(cL[2] - cR[2])
            size_ratio = abs(nL - nR) / max(nL, nR)
            if dy > 14.0 or dz > 18.0 or size_ratio > 0.35:
                continue
            sc = dy + 0.5 * dz + 25.0 * size_ratio
            if sc < best_sc:
                best_sc = sc
                best = (cL, pL_pts, nL_arr, cR, pR_pts, nR_arr)

    if best is None:
        return None
    cL, pL_pts, nL_arr, cR, pR_pts, nR_arr = best

    # Average outward dome normals of both eyeballs & orthogonalize to inter-eye axis:
    # cancels L/R convergence toe-in while preserving exact optical gaze pitch & SO(3) invariance!
    xax = (cL - cR) / max(float(np.linalg.norm(cL - cR)), 1e-6)
    mid = 0.5 * (cL + cR)
    n_avg = nL_arr.mean(axis=0) + nR_arr.mean(axis=0)
    n_avg = n_avg - xax * float(n_avg @ xax)
    n_len = float(np.linalg.norm(n_avg))
    if n_len > 0.15:
        fwd = n_avg / n_len
        if float((nose_tip - mid) @ fwd) < 0.0:
            fwd = -fwd
    else:
        fwd = np.array([0.0, 0.0, 1.0], dtype=np.float64)

    def _cornea_apex(pts: np.ndarray) -> np.ndarray:
        proj = (pts - pts.mean(axis=0)) @ fwd
        thr = float(np.percentile(proj, 95))
        return pts[proj >= thr].mean(axis=0)

    return _cornea_apex(pL_pts), _cornea_apex(pR_pts)


def _detect_eyelid_aperture_loops(fused: SimpleMesh, nose_tip: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
    """Tier 2: Symmetric eyelid-opening boundary loop detector for open-eye head meshes without eyeballs."""
    v = fused.vertices
    f = fused.faces
    n_v = len(v)
    if n_v < 200 or len(f) < 200 or len(f) > 80000:
        return None
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges = np.vstack([e01, e12, e20])
    keys = edges[:, 0].astype(np.int64) * np.int64(n_v) + edges[:, 1].astype(np.int64)
    uk, cnt = np.unique(keys, return_counts=True)
    b_edges = uk[cnt == 1]
    if len(b_edges) < 16 or len(b_edges) > 4000:
        return None
    u0 = (b_edges // np.int64(n_v)).astype(np.int32)
    u1 = (b_edges % np.int64(n_v)).astype(np.int32)
    rows = np.concatenate([u0, u1])
    cols = np.concatenate([u1, u0])
    adj = sparse.csr_matrix((np.ones(len(rows), dtype=np.int8), (rows, cols)), shape=(n_v, n_v))
    _, labels = connected_components(adj, directed=False)
    b_verts = np.unique(rows)
    b_labs = labels[b_verts]

    cands = []
    for bl in np.unique(b_labs):
        bv = b_verts[b_labs == bl]
        if not (10 <= len(bv) <= 140):
            continue
        pts = v[bv]
        ext = pts.max(axis=0) - pts.min(axis=0)
        # Almond-shaped eyelid aperture: width 14..32 mm, height 4..16 mm
        if not (14.0 <= ext[0] <= 32.0 and 4.0 <= ext[1] <= 16.0 and ext[0] > ext[1] * 1.25):
            continue
        ctr = pts.mean(axis=0)
        rel = ctr - nose_tip
        if 12.0 <= rel[1] <= 46.0 and 20.0 <= abs(rel[0]) <= 42.0 and -60.0 <= rel[2] <= -8.0:
            cands.append((len(bv), ctr, ext))
    if len(cands) < 2:
        return None

    best = None
    best_sc = 1e9
    for i in range(len(cands)):
        for j in range(i + 1, len(cands)):
            na, ca, ea = cands[i]
            nb, cb, eb = cands[j]
            if ca[0] > cb[0]:
                cL, nL, eL, cR, nR, eR = ca, na, ea, cb, nb, eb
            else:
                cL, nL, eL, cR, nR, eR = cb, nb, eb, ca, na, ea
            ipd = float(np.linalg.norm(cL - cR))
            if not (50.0 <= ipd <= 78.0):
                continue
            if cL[0] <= nose_tip[0] + 18.0 or cR[0] >= nose_tip[0] - 18.0:
                continue
            dy = abs(cL[1] - cR[1])
            dz = abs(cL[2] - cR[2])
            sr = abs(nL - nR) / max(nL, nR)
            wr = abs(eL[0] - eR[0]) / max(eL[0], eR[0])
            if dy > 8.0 or dz > 12.0 or sr > 0.35 or wr > 0.30:
                continue
            sc = dy + 0.5 * dz + 15.0 * sr + 15.0 * wr
            if sc < best_sc:
                best_sc = sc
                best = (cL, cR)
    return best


def guess_landmarks(fused: SimpleMesh, approx_tip: np.ndarray) -> dict:
    """3-tier automatic pupil & nose-tip detector (eyeball geometry, eyelid apertures, orbital-cornea + RGB)."""
    v = fused.vertices
    near_t = np.linalg.norm(v - approx_tip, axis=1) < 28.0
    if near_t.sum() > 20:
        sub = v[near_t]
        apex = sub[int(np.argmax(sub[:, 2]))]
        top_cluster = sub[np.linalg.norm(sub - apex, axis=1) < 2.5]
        nose_tip = top_cluster.mean(axis=0) if len(top_cluster) > 0 else apex.copy()
    else:
        nose_tip = approx_tip.copy()

    # Tier 1: Separate eyeball sub-components (GNM / FLAME / ICT / rigged head exports -> ~0.01-0.3 mm IPD)
    eb_pair = _detect_eyeball_subcomponents(fused, nose_tip)
    if eb_pair is not None:
        pL_eb, pR_eb = eb_pair
        return dict(
            nose_tip=[round(float(x), 3) for x in nose_tip],
            pupil_L=[round(float(x), 3) for x in pL_eb],
            pupil_R=[round(float(x), 3) for x in pR_eb],
            source="auto_eyeball_geometry",
        )

    # Tier 2: Symmetric eyelid aperture boundary loops (if eyeballs were removed from an open-eye head mesh)
    lid_pair = _detect_eyelid_aperture_loops(fused, nose_tip)
    if lid_pair is not None:
        pL_lid, pR_lid = lid_pair
        return dict(
            nose_tip=[round(float(x), 3) for x in nose_tip],
            pupil_L=[round(float(x), 3) for x in pL_lid],
            pupil_R=[round(float(x), 3) for x in pR_lid],
            source="auto_eyelid_aperture",
        )

    def _fallback_pupils():
        out = {}
        for key, sgn in (("pupil_L", +1.0), ("pupil_R", -1.0)):
            m = (
                (v[:, 1] > nose_tip[1] + 20.0) & (v[:, 1] < nose_tip[1] + 40.0)
                & (sgn * (v[:, 0] - nose_tip[0]) > 24.0) & (sgn * (v[:, 0] - nose_tip[0]) < 40.0)
                & (v[:, 2] > nose_tip[2] - 42.0)
            )
            if m.sum() >= 10:
                sub = v[m]
                tgt = np.array([nose_tip[0] + sgn * 32.0, nose_tip[1] + 28.0, float(np.median(sub[:, 2]))])
                idx = int(np.argmin(np.hypot(sub[:, 0] - tgt[0], sub[:, 1] - tgt[1])))
                out[key] = sub[idx].tolist()
            else:
                out[key] = [float(nose_tip[0] + sgn * 32.0), float(nose_tip[1] + 28.0), float(nose_tip[2] - 20.0)]
        return out

    # Tier 3: Continuous single-shell surface detector (iPhone TrueDepth, Polycam, Heges, Poisson/spherical fusion)
    # Project upper-face ROI onto a 0.75 mm 2D grid for Orbital-Bowl + Corneal-Dome + RGB iris scoring
    x_min, x_max = nose_tip[0] - 54.0, nose_tip[0] + 54.0
    y_min, y_max = nose_tip[1] + 4.0, nose_tip[1] + 54.0
    step = 0.75
    roi_m = (
        (v[:, 0] >= x_min) & (v[:, 0] <= x_max)
        & (v[:, 1] >= y_min) & (v[:, 1] <= y_max)
        & (v[:, 2] >= nose_tip[2] - 60.0)
    )
    if int(roi_m.sum()) < 200:
        pupils = _fallback_pupils()
        return dict(
            nose_tip=[round(float(x), 3) for x in nose_tip],
            pupil_L=[round(float(x), 3) for x in pupils["pupil_L"]],
            pupil_R=[round(float(x), 3) for x in pupils["pupil_R"]],
            source="auto_fallback",
        )

    vr = v[roi_m]
    nx = int(round((x_max - x_min) / step)) + 1
    ny = int(round((y_max - y_min) / step)) + 1
    ix = np.clip(np.round((vr[:, 0] - x_min) / step).astype(np.int32), 0, nx - 1)
    iy = np.clip(np.round((vr[:, 1] - y_min) / step).astype(np.int32), 0, ny - 1)
    lin = (iy * nx + ix).astype(np.int32)
    n_cells = nx * ny
    cnt = np.bincount(lin, minlength=n_cells).astype(np.float64)
    valid = (cnt > 0).reshape(ny, nx)
    denom = np.maximum(cnt, 1.0)
    Z_grid = (np.bincount(lin, weights=vr[:, 2], minlength=n_cells) / denom).reshape(ny, nx)

    if not valid.all():
        _, nn_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
        Z_fill = Z_grid[nn_idx[0], nn_idx[1]]
    else:
        nn_idx = None
        Z_fill = Z_grid

    xs_1d = x_min + np.arange(nx) * step
    ys_1d = y_min + np.arange(ny) * step
    XX, YY = np.meshgrid(xs_1d, ys_1d)

    # Detilt Z_fill by subtracting a plane fitted to the central face so phone-selfie pitch/yaw
    # never corrupts orbital gradients or forward-face masks.
    plane_m = (
        valid
        & (np.abs(XX - nose_tip[0]) >= 14.0) & (np.abs(XX - nose_tip[0]) <= 46.0)
        & (YY >= nose_tip[1] - 2.0) & (YY <= nose_tip[1] + 50.0)
        & (Z_fill >= nose_tip[2] - 58.0)
    )
    if int(plane_m.sum()) >= 60:
        px = XX[plane_m] - nose_tip[0]
        py = YY[plane_m] - nose_tip[1]
        pz = Z_fill[plane_m]
        A = np.column_stack([px, py, np.ones_like(px)])
        coef, *_ = np.linalg.lstsq(A, pz, rcond=None)
        a_pl = float(np.clip(coef[0], -0.45, 0.45))
        b_pl = float(np.clip(coef[1], -0.55, 0.55))
        Z_dt = Z_fill - (a_pl * (XX - nose_tip[0]) + b_pl * (YY - nose_tip[1]))
    else:
        Z_dt = Z_fill

    # 1. Tilt-invariant 3D Orbital-Bowl + Corneal-Dome geometry score:
    # A human eye is a CONVEX corneal dome (~12 mm radius) seated INSIDE a CONCAVE orbital bowl!
    # The medial tear-duct pit (|x| ~ 20 mm) has positive bowl_n but NEGATIVE dome_n (concave),
    # whereas the protruding brow ridge (y ~ +45 mm) has positive dome_n but NEGATIVE bowl_n.
    # Gating corneal dome prominence by `in_orbit` isolates true eyeball centers cleanly!
    Z_broad = ndimage.gaussian_filter(Z_dt, sigma=(18.0, 12.0))
    Z_med = ndimage.gaussian_filter(Z_dt, sigma=(8.0, 8.0))
    bowl_raw = Z_broad - Z_med

    Z_small = ndimage.gaussian_filter(Z_dt, sigma=2.5)  # ~1.9 mm corneal center
    Z_ring = ndimage.gaussian_filter(Z_dt, sigma=9.5)   # ~7.1 mm orbital groove surround
    dome_raw = Z_small - Z_ring

    Z_mid = ndimage.gaussian_filter(Z_dt, sigma=4.5)
    dZ_dy = ndimage.sobel(Z_mid, axis=0) / (8.0 * step)
    dZ_dx = ndimage.sobel(Z_mid, axis=1) / (8.0 * step)
    grad_mag = np.hypot(dZ_dx, dZ_dy)
    fwd_face = valid & (Z_dt >= nose_tip[2] - 48.0) & (grad_mag < 0.90)

    eye_roi_scale = (
        fwd_face
        & (np.abs(XX - nose_tip[0]) >= 22.0) & (np.abs(XX - nose_tip[0]) <= 40.0)
        & (YY >= nose_tip[1] + 15.0) & (YY <= nose_tip[1] + 40.0)
    )
    scale_m = eye_roi_scale if int(eye_roi_scale.sum()) >= 40 else valid
    bowl_scale = max(float(np.percentile(bowl_raw[scale_m], 95)), 1.0) if scale_m.any() else 2.0
    bowl_n = np.clip(bowl_raw / bowl_scale, -1.0, 1.2)
    dome_scale = max(float(np.percentile(dome_raw[scale_m], 98)), 0.5) if scale_m.any() else 1.5
    dome_n = np.clip(dome_raw / dome_scale, -1.0, 1.5)

    in_orbit = np.clip((bowl_n + 0.15) / 0.55, 0.0, 1.0)

    sgn_x = np.sign(XX - nose_tip[0])
    nose_wall_pen = np.clip((-sgn_x * dZ_dx - 0.22) / 0.35, 0.0, 1.0)
    cliff_pen = np.clip((grad_mag - 0.65) / 0.40, 0.0, 1.0)
    geo_score = (0.35 * bowl_n + 0.85 * dome_n * in_orbit) - 0.55 * nose_wall_pen - 1.2 * cliff_pen

    # 2. RGB color-map pupil/iris + sclera-flank + eye-coolness score (strictly gated inside orbital cavity)
    has_real_color = False
    col_score = np.zeros((ny, nx), dtype=np.float64)
    col_strength = 0.0
    if fused.vertex_colors is not None and len(fused.vertex_colors) == len(v):
        cr = fused.vertex_colors[roi_m]
        if float(np.std(cr)) > 0.025:
            has_real_color = True
            R = (np.bincount(lin, weights=cr[:, 0], minlength=n_cells) / denom).reshape(ny, nx)
            G = (np.bincount(lin, weights=cr[:, 1], minlength=n_cells) / denom).reshape(ny, nx)
            B = (np.bincount(lin, weights=cr[:, 2], minlength=n_cells) / denom).reshape(ny, nx)
            if nn_idx is not None:
                R = R[nn_idx[0], nn_idx[1]]
                G = G[nn_idx[0], nn_idx[1]]
                B = B[nn_idx[0], nn_idx[1]]

            L = 0.299 * R + 0.587 * G + 0.114 * B
            sat = np.maximum(np.maximum(R, G), B) - np.minimum(np.minimum(R, G), B)
            warmth = R - 0.5 * (G + B)

            L_s = ndimage.gaussian_filter(L, sigma=1.6)
            L_bg = ndimage.gaussian_filter(L, sigma=7.5)
            S_s = ndimage.gaussian_filter(sat, sigma=1.8)
            S_bg = ndimage.gaussian_filter(sat, sigma=9.0)
            W_s = ndimage.gaussian_filter(warmth, sigma=1.8)
            W_bg = ndimage.gaussian_filter(warmth, sigma=9.0)

            dog = np.maximum(0.0, L_bg - L_s)

            off_x = int(round(5.25 / step))
            off_x2 = int(round(9.75 / step))
            off_y = int(round(5.25 / step))
            L_l = np.roll(L_s, off_x, axis=1)
            L_r = np.roll(L_s, -off_x, axis=1)
            L_l2 = np.roll(L_s, off_x2, axis=1)
            L_r2 = np.roll(L_s, -off_x2, axis=1)
            L_u = np.roll(L_s, -off_y, axis=0)
            L_d = np.roll(L_s, off_y, axis=0)
            S_l = np.roll(S_s, off_x, axis=1)
            S_r = np.roll(S_s, -off_x, axis=1)

            horiz_contrast = np.maximum(0.0, 0.5 * (L_l + L_r) - L_s)
            both_flanks = np.maximum(0.0, np.minimum(L_l, L_r) - L_s)
            horiz_contrast2 = np.maximum(0.0, 0.5 * (L_l2 + L_r2) - L_s)
            both_flanks2 = np.maximum(0.0, np.minimum(L_l2, L_r2) - L_s)
            h_best = np.maximum(horiz_contrast, horiz_contrast2)
            bf_best = np.maximum(both_flanks, both_flanks2)

            vert_contrast = np.maximum(0.0, 0.5 * (L_u + L_d) - L_s)
            bar_ratio = np.clip((h_best + 0.015) / (h_best + 0.75 * vert_contrast + 0.015), 0.10, 1.0)

            whiteness_flanks = 0.5 * ((L_l - S_l) + (L_r - S_r))
            white_med = float(np.median((L_s - S_s)[valid])) if valid.any() else 0.3
            sclera_bonus = np.maximum(0.0, whiteness_flanks - white_med)

            desat_drop = np.maximum(0.0, S_bg - S_s)
            cool_drop = np.maximum(0.0, W_bg - W_s)
            eye_chroma = (0.55 * desat_drop + 0.65 * cool_drop) * np.clip(0.25 + 0.75 * bar_ratio, 0.0, 1.0)

            raw_col = (
                0.35 * dog * bar_ratio
                + 0.75 * h_best
                + 0.75 * bf_best
                + 0.25 * sclera_bonus
                + 1.25 * eye_chroma
            )
            # Gate strictly to orbital cavity so dark eyebrows & outer cliffs never hijack pupils
            raw_col *= in_orbit * (1.0 - cliff_pen)

            p98 = float(np.percentile(raw_col[scale_m], 98)) if scale_m.any() else 0.0
            c_scale = max(p98, 0.08)
            col_score = np.clip(raw_col / c_scale, 0.0, 1.6)
            col_strength = float(np.clip((p98 - 0.04) / 0.08, 0.0, 1.0))

    prior = np.exp(-(((np.abs(XX - nose_tip[0]) - 31.8) / 8.5) ** 2 + ((YY - (nose_tip[1] + 27.5)) / 8.5) ** 2))

    w_col = 0.75 * col_strength if has_real_color else 0.0
    score_map = 0.75 * geo_score + w_col * col_score + 0.25 * prior
    score_map = ndimage.gaussian_filter(score_map, sigma=1.5)

    def _top_candidates(sgn: float, k_max: int = 80):
        m_side = (
            fwd_face
            & (sgn * (XX - nose_tip[0]) >= 23.5) & (sgn * (XX - nose_tip[0]) <= 40.5)
            & (YY >= nose_tip[1] + 15.0) & (YY <= nose_tip[1] + 39.0)
        )
        if int(m_side.sum()) < 10:
            m_side = (
                valid
                & (sgn * (XX - nose_tip[0]) >= 22.0) & (sgn * (XX - nose_tip[0]) <= 41.0)
                & (YY >= nose_tip[1] + 14.0) & (YY <= nose_tip[1] + 41.0)
            )
        if int(m_side.sum()) < 10:
            return []
        local_max = (score_map == ndimage.maximum_filter(score_map, size=3)) & m_side
        ys_c, xs_c = np.where(local_max)
        if len(xs_c) < 12:
            ys_c, xs_c = np.where(m_side)
        sc = score_map[ys_c, xs_c]
        order = np.argsort(sc)[::-1][:k_max]
        return [(float(xs_1d[xs_c[j]]), float(ys_1d[ys_c[j]]), float(sc[j])) for j in order]

    cands_L = _top_candidates(+1.0)
    cands_R = _top_candidates(-1.0)
    if not cands_L or not cands_R:
        pupils = _fallback_pupils()
        return dict(
            nose_tip=[round(float(x), 3) for x in nose_tip],
            pupil_L=[round(float(x), 3) for x in pupils["pupil_L"]],
            pupil_R=[round(float(x), 3) for x in pupils["pupil_R"]],
            source="auto_fallback",
        )

    best_pair = None
    best_val = -1e9
    for xL, yL, sL in cands_L:
        for xR, yR, sR in cands_R:
            ipd = xL - xR
            dy = abs(yL - yR)
            asym_x = (xL - nose_tip[0]) + (xR - nose_tip[0])
            if ipd < 52.0 or ipd > 76.0 or dy > 6.0 or abs(asym_x) > 10.5:
                continue
            asym_excess = max(0.0, abs(asym_x) - 4.0)
            val = sL + sR - 0.04 * (dy * dy) - 0.02 * (asym_excess * asym_excess)
            if val > best_val:
                best_val = val
                best_pair = ((xL, yL), (xR, yR))

    if best_pair is None:
        best_pair = ((cands_L[0][0], cands_L[0][1]), (cands_R[0][0], cands_R[0][1]))

    def _subgrid_peak_2d(xy: tuple[float, float]) -> tuple[float, float]:
        """3x3 2D quadratic Taylor sub-grid peak refinement on `score_map` (eliminates 0.75 mm grid quantization)."""
        ix0 = int(round((xy[0] - x_min) / step))
        iy0 = int(round((xy[1] - y_min) / step))
        if not (1 <= ix0 <= nx - 2 and 1 <= iy0 <= ny - 2):
            return xy
        f00 = float(score_map[iy0, ix0])
        fx = 0.5 * float(score_map[iy0, ix0 + 1] - score_map[iy0, ix0 - 1])
        fy = 0.5 * float(score_map[iy0 + 1, ix0] - score_map[iy0 - 1, ix0])
        fxx = float(score_map[iy0, ix0 + 1] - 2.0 * f00 + score_map[iy0, ix0 - 1])
        fyy = float(score_map[iy0 + 1, ix0] - 2.0 * f00 + score_map[iy0 - 1, ix0])
        fxy = 0.25 * float(
            score_map[iy0 + 1, ix0 + 1]
            - score_map[iy0 + 1, ix0 - 1]
            - score_map[iy0 - 1, ix0 + 1]
            + score_map[iy0 - 1, ix0 - 1]
        )
        det = fxx * fyy - fxy * fxy
        if fxx < -1e-6 and fyy < -1e-6 and det > 1e-10:
            dx = -(fyy * fx - fxy * fy) / det
            dy = -(-fxy * fx + fxx * fy) / det
            if math.hypot(dx, dy) <= 0.85:
                return (
                    float(xs_1d[ix0] + float(np.clip(dx, -0.65, 0.65)) * step),
                    float(ys_1d[iy0] + float(np.clip(dy, -0.65, 0.65)) * step),
                )
        dx1 = float(np.clip(-fx / fxx, -0.5, 0.5)) if fxx < -1e-6 else 0.0
        dy1 = float(np.clip(-fy / fyy, -0.5, 0.5)) if fyy < -1e-6 else 0.0
        return (float(xs_1d[ix0] + dx1 * step), float(ys_1d[iy0] + dy1 * step))

    def _snap_to_surface(xy):
        d2 = np.hypot(vr[:, 0] - xy[0], vr[:, 1] - xy[1])
        near = d2 < 2.2
        if near.any():
            z_med = float(np.median(vr[near, 2]))
            return [float(xy[0]), float(xy[1]), z_med]
        j = int(np.argmin(d2))
        return vr[j].tolist()

    pL = _snap_to_surface(_subgrid_peak_2d(best_pair[0]))
    pR = _snap_to_surface(_subgrid_peak_2d(best_pair[1]))
    return dict(
        nose_tip=[round(float(x), 3) for x in nose_tip],
        pupil_L=[round(float(x), 3) for x in pL],
        pupil_R=[round(float(x), 3) for x in pR],
        source="auto_corneal_rgb",
    )


auto_detect_landmarks = guess_landmarks


def _poisson_fuse_open3d(aligned_meshes: list[SimpleMesh],
                         ref_tip: np.ndarray, depth: int = 8) -> tuple[SimpleMesh, dict]:
    """True 3D Screened Poisson surface reconstruction (native Open3D only)."""
    import open3d as o3d  # type: ignore

    O = ref_tip + np.array([0.0, 20.0, -90.0])
    pcds_pts, pcds_nrm, pcds_col = [], [], []
    trees = []

    for m in aligned_meshes:
        m.compute_vertex_normals()
        if len(m.vertices) < 55000 and len(m.faces) >= 100:
            # Uniformly oversample triangle interiors on sparse/medium-poly meshes (e.g. GNM/FLAME)
            # so wide temple/ear triangles never drop below Poisson's density threshold!
            om = o3d.geometry.TriangleMesh(
                o3d.utility.Vector3dVector(m.vertices),
                o3d.utility.Vector3iVector(m.faces),
            )
            om.compute_vertex_normals()
            p = om.sample_points_uniformly(number_of_points=65000)
            p_pts = np.asarray(p.points, dtype=np.float64)
            if m.vertex_colors is not None and len(m.vertex_colors) == len(m.vertices):
                _, nn_i = cKDTree(m.vertices).query(p_pts)
                p.colors = o3d.utility.Vector3dVector(m.vertex_colors[nn_i])
        else:
            p = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(m.vertices))
            p.normals = o3d.utility.Vector3dVector(m.vertex_normals)
            if m.vertex_colors is not None:
                p.colors = o3d.utility.Vector3dVector(m.vertex_colors)
        p = p.voxel_down_sample(0.70)
        pts = np.asarray(p.points, dtype=np.float64)
        nrm = np.asarray(p.normals, dtype=np.float64)
        col = np.asarray(p.colors, dtype=np.float64) if p.has_colors() else np.tile([0.78, 0.72, 0.68], (len(pts), 1))
        radial = pts - O[None, :]
        flip = np.einsum("ij,ij->i", nrm, radial) < 0.0
        nrm[flip] *= -1.0
        pcds_pts.append(pts)
        pcds_nrm.append(nrm)
        pcds_col.append(col)
        trees.append(cKDTree(pts))

    overlap_stats = dict(method="poisson_3d", scan_count=len(aligned_meshes), poisson_depth=depth)

    kept_pts, kept_nrm, kept_col = [], [], []
    if len(aligned_meshes) >= 2:
        all_diffs = []
        for i in range(len(aligned_meshes)):
            pts_i = pcds_pts[i]
            d_other = np.full(len(pts_i), np.inf)
            for j in range(len(aligned_meshes)):
                if i == j:
                    continue
                dj, _ = trees[j].query(pts_i)
                d_other = np.minimum(d_other, dj)
            in_ov = d_other < 8.0
            if in_ov.any():
                all_diffs.append(d_other[in_ov])
            keep = (~in_ov) | (d_other <= 2.8)
            kept_pts.append(pts_i[keep])
            kept_nrm.append(pcds_nrm[i][keep])
            kept_col.append(pcds_col[i][keep])
        if all_diffs:
            ad = np.concatenate(all_diffs)
            overlap_stats["overlap_median_diff_mm"] = round(float(np.median(ad)), 3)
            overlap_stats["overlap_p90_diff_mm"] = round(float(np.percentile(ad, 90)), 3)
    else:
        kept_pts, kept_nrm, kept_col = pcds_pts, pcds_nrm, pcds_col

    P_all = np.vstack(kept_pts)
    N_all = np.vstack(kept_nrm)
    C_all = np.vstack(kept_col)

    pcd_comb = o3d.geometry.PointCloud(o3d.utility.Vector3dVector(P_all))
    pcd_comb.normals = o3d.utility.Vector3dVector(N_all)
    pcd_comb.colors = o3d.utility.Vector3dVector(np.clip(C_all, 0.0, 1.0))

    mesh, densities = o3d.geometry.TriangleMesh.create_from_point_cloud_poisson(
        pcd_comb, depth=depth, width=0, scale=1.15, linear_fit=True
    )
    dens = np.asarray(densities)
    verts = np.asarray(mesh.vertices, dtype=np.float64)

    comb_tree = cKDTree(P_all)
    d_to_scan, _ = comb_tree.query(verts)
    d_thresh = float(np.quantile(dens, 0.06))
    remove_mask = (dens < d_thresh) | (d_to_scan > 5.5)
    mesh.remove_vertices_by_mask(remove_mask)

    tc, nt, _ = mesh.cluster_connected_triangles()
    tc, nt = np.asarray(tc), np.asarray(nt)
    if len(nt) > 0:
        mesh.remove_triangles_by_mask(tc != int(np.argmax(nt)))
        mesh.remove_unreferenced_vertices()

    mesh = mesh.filter_smooth_taubin(number_of_iterations=4, lambda_filter=0.45, mu=-0.48)
    v_final = np.asarray(mesh.vertices, dtype=np.float64)
    f_final = np.asarray(mesh.triangles, dtype=np.int32)
    dists_k, idx_k = comb_tree.query(v_final, k=6)
    wts_k = 1.0 / (dists_k + 0.35)
    wts_k /= wts_k.sum(axis=1, keepdims=True)
    vcols = np.clip(np.einsum("ij,ijk->ik", wts_k, C_all[idx_k]), 0.0, 1.0)

    mesh_tree = cKDTree(v_final)
    d_fit, _ = mesh_tree.query(P_all[::4])
    overlap_stats["poisson_fit_median_mm"] = round(float(np.median(d_fit)), 3)
    overlap_stats["poisson_fit_p90_mm"] = round(float(np.percentile(d_fit, 90)), 3)
    out = SimpleMesh(v_final, f_final, vcols)
    out.compute_vertex_normals()
    return out, overlap_stats


def stage_single_scan(raw_path: str | Path, staged_ply_path: str | Path,
                      unit_mode: str = "auto", orientation: str = "y_up_z_fwd",
                      max_faces: int = 120000) -> dict:
    """Load 1 raw scan, normalize units/orientation, crop head, decimate if dense, and write compact binary PLY."""
    m, info = load_face_scan(raw_path, unit_mode=unit_mode, orientation=orientation)
    mc, tip = crop_head(m)
    del m
    if len(mc.faces) > max_faces:
        mc = decimate_preview_mesh(mc, target_tris=max_faces)
    info["cropped_verts"] = int(len(mc.vertices))
    info["staged_faces"] = int(len(mc.faces))
    info["nose_tip_approx"] = np.round(tip, 1).tolist()
    Path(staged_ply_path).parent.mkdir(parents=True, exist_ok=True)
    write_ply(staged_ply_path, mc, landmarks=info.get("embedded_landmarks"))
    del mc
    gc.collect()
    return info


def fuse_face_scans(scan_paths: list[str | Path], out_dir: Path,
                    unit_mode: str = "auto", orientation: str = "y_up_z_fwd",
                    fusion_method: str = "poisson",
                    progress_cb: Callable[[str, int], None] | None = None,
                    pre_staged_infos: list[dict] | None = None,
                    low_mem: bool = False) -> dict:
    """Clean, ICP-align, average (1..N scans), decimate preview, and guess landmarks."""
    out_dir.mkdir(parents=True, exist_ok=True)
    if progress_cb:
        progress_cb("Loading & cropping face scan(s)...", 10)

    meshes, tips, scan_infos = [], [], []
    for idx_sp, sp in enumerate(scan_paths):
        if pre_staged_infos is not None and idx_sp < len(pre_staged_infos):
            info = dict(pre_staged_infos[idx_sp])
            mc = read_mesh(sp)
            if info.get("nose_tip_approx") is not None:
                tip = np.asarray(info["nose_tip_approx"], dtype=np.float64)
            else:
                mc, tip = crop_head(mc)
        else:
            m, info = load_face_scan(sp, unit_mode=unit_mode, orientation=orientation)
            mc, tip = crop_head(m)
            del m
            info["cropped_verts"] = int(len(mc.vertices))
            info["nose_tip_approx"] = np.round(tip, 1).tolist()
        meshes.append(mc)
        tips.append(tip)
        scan_infos.append(info)

    ref_idx = 0
    if len(meshes) > 1:
        roi_counts = [int(_rigid_face_roi(m.vertices, t).sum()) for m, t in zip(meshes, tips)]
        # Prefer calibrated metric scans (with embedded landmarks) as the ICP reference frame
        cal_indices = [
            idx_i for idx_i, inf in enumerate(scan_infos)
            if inf.get("embedded_landmarks") is not None
        ]
        if cal_indices:
            ref_idx = max(cal_indices, key=lambda idx_i: roi_counts[idx_i])
        else:
            ref_idx = int(np.argmax(roi_counts))

    if progress_cb:
        progress_cb(f"Aligning {len(meshes)} scan(s) via point-to-plane ICP...", 35)

    ref_mesh = meshes[ref_idx]
    ref_tip = tips[ref_idx]
    ref_mesh.compute_vertex_normals()
    tgt_pts_all, tgt_nrm_all = voxel_downsample_pts(ref_mesh.vertices, ref_mesh.vertex_normals, 1.0)
    tgt_roi_m = _rigid_face_roi(tgt_pts_all, ref_tip)
    if tgt_roi_m.sum() > 100:
        tgt_pts, tgt_nrms = tgt_pts_all[tgt_roi_m], tgt_nrm_all[tgt_roi_m]
    else:
        tgt_pts, tgt_nrms = tgt_pts_all, tgt_nrm_all

    aligned = []
    icp_reports = []
    aligned_embedded_lms = []
    for i, (m, tip) in enumerate(zip(meshes, tips)):
        emb_i = scan_infos[i].get("embedded_landmarks")
        if i == ref_idx:
            aligned.append(m)
            icp_reports.append(dict(scan=scan_infos[i]["filename"], role="reference", fitness=1.0, rmse_mm=0.0))
            if emb_i:
                aligned_embedded_lms.append(emb_i)
            continue
        m.compute_vertex_normals()
        src_pts_all, src_nrm_all = voxel_downsample_pts(m.vertices, m.vertex_normals, 1.0)
        src_roi_m = _rigid_face_roi(src_pts_all, tip)
        if src_roi_m.sum() > 100:
            src_pts, src_nrms = src_pts_all[src_roi_m], src_nrm_all[src_roi_m]
        else:
            src_pts, src_nrms = src_pts_all, src_nrm_all

        T0 = np.eye(4)
        T0[:3, 3] = ref_tip - tip
        T, fitness, rmse = icp_point_to_plane(src_pts, src_nrms, tgt_pts, tgt_nrms, T0)
        m.transform(T)  # Transform in-place to avoid duplicating full meshes in WASM RAM
        aligned.append(m)
        if emb_i and float(fitness) >= 0.20 and float(rmse) <= 8.0:
            pts_e = np.array([emb_i["pupil_L"], emb_i["pupil_R"], emb_i["nose_tip"]], dtype=np.float64)
            if np.all(np.isfinite(pts_e)):
                pts_t = (T[:3, :3] @ pts_e.T).T + T[:3, 3]
                emb_ipd = float(np.linalg.norm(pts_t[0] - pts_t[1]))
                if 42.0 <= emb_ipd <= 88.0:
                    aligned_embedded_lms.append({
                        "pupil_L": pts_t[0].tolist(),
                        "pupil_R": pts_t[1].tolist(),
                        "nose_tip": pts_t[2].tolist(),
                        "source": str(emb_i.get("source", "baked_ply_header")),
                    })
        icp_reports.append(dict(
            scan=scan_infos[i]["filename"], role="aligned",
            fitness=round(float(fitness), 4),
            rmse_mm=round(float(rmse), 3),
        ))
    meshes.clear()
    del tgt_pts_all, tgt_nrm_all, tgt_pts, tgt_nrms
    gc.collect()

    single_clean_passthrough = (
        len(aligned) == 1
        and len(aligned[0].faces) <= 55000
        and len(aligned[0].faces) >= 1000
    )
    use_poisson = (fusion_method != "spherical") and HAS_OPEN3D
    if single_clean_passthrough:
        if progress_cb:
            progress_cb("Preserving clean single face mesh (zero-loss pass-through)...", 65)
        fused = aligned[0].copy()
        fused.compute_vertex_normals()
        overlap_stats = dict(
            method="single_clean_passthrough",
            scan_count=1,
            verts=int(len(fused.vertices)),
            faces=int(len(fused.faces)),
        )
    elif not use_poisson:
        if progress_cb:
            progress_cb("Averaging scans via spherical depth-map fusion...", 65)
        # 0.58 deg desktop WASM (~1.0 mm), 0.72 deg mobile low-mem (~1.25 mm, ~36% lower RAM)
        s_deg = 0.72 if low_mem else (0.58 if not HAS_OPEN3D else 0.45)
        fused, overlap_stats = _spherical_fuse(aligned, ref_tip, step_deg=s_deg)
    else:
        if progress_cb:
            progress_cb("Reconstructing smooth 3D surface via Screened Poisson...", 65)
        fused, overlap_stats = _poisson_fuse_open3d(aligned, ref_tip, depth=8)
    aligned.clear()
    gc.collect()
    if aligned_embedded_lms:
        def _tukey_mean_3d(pts_seq) -> np.ndarray:
            arr = np.asarray(pts_seq, dtype=np.float64)
            arr = arr[np.all(np.isfinite(arr), axis=1)]
            if len(arr) == 0:
                return np.zeros(3, dtype=np.float64)
            if len(arr) <= 2:
                return np.mean(arr, axis=0)
            med = np.median(arr, axis=0)
            d = np.linalg.norm(arr - med[None, :], axis=1)
            mad = max(float(1.4826 * np.median(d)), 0.35)
            u = d / (4.685 * mad)
            w = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.02)
            return (w[:, None] * arr).sum(axis=0) / max(float(w.sum()), 1e-9)

        # Gate multi-scan embedded IPD scale outliers via MAD before Tukey landmark fusion
        lms_use = aligned_embedded_lms
        if len(aligned_embedded_lms) >= 3:
            emb_ipds = np.array([
                float(np.linalg.norm(np.asarray(e["pupil_L"], dtype=np.float64) - np.asarray(e["pupil_R"], dtype=np.float64)))
                for e in aligned_embedded_lms
            ], dtype=np.float64)
            med_emb_ipd = float(np.median(emb_ipds))
            mad_emb_ipd = max(float(1.4826 * np.median(np.abs(emb_ipds - med_emb_ipd))), 0.45)
            keep_lms = [
                e for e, ipd_e in zip(aligned_embedded_lms, emb_ipds)
                if abs(float(ipd_e) - med_emb_ipd) <= max(2.2, 3.0 * mad_emb_ipd)
            ]
            if len(keep_lms) >= 2:
                lms_use = keep_lms

        pL_avg = _tukey_mean_3d([e["pupil_L"] for e in lms_use])
        pR_avg = _tukey_mean_3d([e["pupil_R"] for e in lms_use])
        nt_avg = _tukey_mean_3d([e["nose_tip"] for e in lms_use])
        src_set = {str(e.get("source", "baked_ply_header")) for e in lms_use}
        lm_source = "hidden_landmark_dot_map" if "hidden_landmark_dot_map" in src_set else "baked_ply_header"
        landmarks = dict(
            nose_tip=[round(float(x), 3) for x in nt_avg],
            pupil_L=[round(float(x), 3) for x in pL_avg],
            pupil_R=[round(float(x), 3) for x in pR_avg],
            source=lm_source,
        )
    else:
        landmarks = guess_landmarks(fused, ref_tip)
    sweet_spot = estimate_optimal_headset_pitch(
        fused,
        landmarks["pupil_L"],
        landmarks["pupil_R"],
        landmarks["nose_tip"],
        eye_relief_mm=16.5,
    )

    fused_path = out_dir / "fused_face_native.ply"
    write_ply(fused_path, fused, landmarks=landmarks)

    if single_clean_passthrough and len(fused.faces) <= (26000 if low_mem else 45000):
        prev = fused.copy()
    else:
        prev = decimate_preview_mesh(fused, target_tris=26000 if low_mem else 45000)
        prev = taubin_smooth(prev, n_iter=4, lam=0.45, mu=-0.48, drop_folded=True)
    prev_path = out_dir / "fused_face_preview.ply"
    write_ply(prev_path, prev, landmarks=landmarks)
    del prev
    gc.collect()

    report = dict(
        scans=scan_infos,
        icp=icp_reports,
        fusion=overlap_stats,
        landmarks_auto=landmarks,
        sweet_spot_auto=sweet_spot,
        fused_mesh=str(fused_path),
        preview_mesh=str(prev_path),
        fused_verts=int(len(fused.vertices)),
        fused_tris=int(len(fused.faces)),
    )
    with open(out_dir / "fusion_report.json", "w") as f:
        json.dump(report, f, indent=2)

    if progress_cb:
        progress_cb("Face fusion complete!", 100)
    return report


# Valve Steam Frame SG08 rear-plate reference contact points (X, Y, Z_back mm)
# sampled directly from SOFT_GOODS__08.stl for fast, zero-I/O brow-vs-cheek sweet-spot pitch solving.
_SG08_BROW_REF = np.array([
    [2.5, 42.84, 16.72], [-2.5, 42.84, 16.72],
    [7.5, 40.85, 16.44], [-7.5, 40.85, 16.44],
    [12.5, 40.61, 15.95], [-12.5, 40.61, 15.95],
    [17.5, 41.92, 14.46], [-17.5, 41.92, 14.46],
    [22.5, 41.09, 13.96], [-22.5, 41.09, 13.96],
    [27.5, 38.56, 12.05], [-27.5, 38.56, 12.05],
    [32.5, 36.66, 11.37], [-32.5, 36.66, 11.37],
    [37.5, 36.69, 10.08], [-37.5, 36.69, 10.08],
], dtype=np.float64)

_SG08_CHEEK_REF = np.array([
    [26.5, -36.60, 13.04], [-26.5, -36.60, 13.04],
    [31.5, -35.31, 12.06], [-31.5, -35.31, 12.06],
    [36.5, -36.04, 6.87],  [-36.5, -36.04, 6.87],
    [41.5, -34.97, 2.29],  [-41.5, -34.97, 2.29],
    [46.5, -33.16, -1.05], [-46.5, -33.16, -1.05],
    [51.5, -31.54, -3.48], [-51.5, -31.54, -3.48],
], dtype=np.float64)


def compute_headset_transform(pupil_L, pupil_R, nose_tip,
                              eye_relief_mm: float = 16.5,
                              face_pitch_deg: float = 0.0,
                              shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                              known_ipd_mm: float | None = None,
                              base_pitch_deg: float = 0.0,
                              headset: str = "steam_frame",
                              nasion=None) -> tuple[np.ndarray, dict]:
    """Compute 4x4 transform placing the fused face into canonical headset coordinates.

    Headset coords: +X wearer's left, +Y up, +Z forward toward visor.
    The anatomical zero frame is built strictly from (pupil_L, pupil_R, nose_tip) so it is
    100% invariant to camera/phone tilt during scanning (no world Y-axis contamination).
    `base_pitch_deg` carries the auto-solved optical sweet-spot pitch (balancing forehead &
    cheekbone contact against the selected headset's mounting geometry), and `face_pitch_deg`
    is the user's fine-tuning offset around that sweet spot (0.0° = auto sweet spot).
    """
    prof = get_headset_profile(headset)
    lens_plane_z = float(prof["lens_plane_z"])
    opt_y = float(prof["opt_y"])

    pL = np.asarray(pupil_L, dtype=np.float64).ravel()
    pR = np.asarray(pupil_R, dtype=np.float64).ravel()
    nose = np.asarray(nose_tip, dtype=np.float64).ravel()
    shift_arr = np.asarray(shift_xyz, dtype=np.float64).ravel()
    if pL.size != 3 or pR.size != 3 or nose.size != 3 or not np.all(np.isfinite([pL, pR, nose])):
        raise ValueError("Non-finite or malformed 3D landmark coordinates (pupil_L, pupil_R, nose_tip).")
    if shift_arr.size != 3 or not (
        np.all(np.isfinite(shift_arr))
        and math.isfinite(float(eye_relief_mm))
        and math.isfinite(float(face_pitch_deg))
        and math.isfinite(float(base_pitch_deg))
    ):
        raise ValueError("Non-finite headset placement parameters.")
    mid = 0.5 * (pL + pR)
    raw_ipd = float(np.linalg.norm(pL - pR))
    scale_factor = 1.0
    if known_ipd_mm is not None and math.isfinite(float(known_ipd_mm)) and float(known_ipd_mm) > 0.0:
        if not (raw_ipd >= 1.0):
            raise ValueError(f"Pupil markers overlap ({raw_ipd:.2f} mm). Click Left & Right Pupil centers first!")
        target_ipd = float(np.clip(float(known_ipd_mm), 48.0, 82.0))
        scale_factor = float(np.clip(target_ipd / raw_ipd, 0.15, 6.0))
        ipd = raw_ipd * scale_factor
    else:
        if not (32.0 <= raw_ipd <= 95.0):
            raise ValueError(
                f"Unusual pupil distance ({raw_ipd:.1f} mm). Verify Left & Right Pupil clicks, "
                "scan units, or enable Android / Photogrammetry IPD Scale Calibration!"
            )
        ipd = raw_ipd

    # SO(3)-invariant anatomical basis from (pupil_L, pupil_R, nose_tip):
    # v_pn = (mid - nose) orthogonalized to xax points upward & backward (~45° behind anatomical +Y).
    # Rotating v_pn forward by 45° around xax lands near true anatomical vertical for ANY phone tilt.
    xax = (pL - pR) / raw_ipd
    v_pn = mid - nose
    v_pn = v_pn - xax * float(v_pn @ xax)
    v_pn_norm = float(np.linalg.norm(v_pn))
    if v_pn_norm < 1e-6:
        yax = np.array([0.0, 1.0, 0.0])
        yax -= xax * float(yax @ xax)
        yax /= max(float(np.linalg.norm(yax)), 1e-6)
    else:
        e_up0 = v_pn / v_pn_norm
        e_fwd0 = np.cross(xax, e_up0)
        e_fwd0 /= max(float(np.linalg.norm(e_fwd0)), 1e-6)
        c45 = math.sqrt(0.5)
        yax = c45 * e_up0 + c45 * e_fwd0
        yax /= float(np.linalg.norm(yax))
    zax = np.cross(xax, yax)
    zax /= float(np.linalg.norm(zax))
    if float((nose - mid) @ zax) < 0.0:
        zax = -zax
        yax = np.cross(zax, xax)

    R0 = np.stack([xax, yax, zax], axis=0)
    RS = scale_factor * R0
    sx, sy, sz = shift_xyz
    target_mid = np.array([float(sx), opt_y + float(sy), lens_plane_z - float(eye_relief_mm) + float(sz)])
    T0 = np.eye(4)
    T0[:3, :3] = RS
    T0[:3, 3] = target_mid - RS @ mid

    total_pitch_deg = float(base_pitch_deg) + float(face_pitch_deg)
    th = math.radians(total_pitch_deg)
    Rp = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(th), -math.sin(th)], [0.0, math.sin(th), math.cos(th)]])
    Tp = np.eye(4)
    Tp[:3, :3] = Rp
    Tp[:3, 3] = target_mid - Rp @ target_mid
    T = Tp @ T0

    pL_h = T[:3, :3] @ pL + T[:3, 3]
    pR_h = T[:3, :3] @ pR + T[:3, 3]
    nose_h = T[:3, :3] @ nose + T[:3, 3]
    # Monocular Left / Right PD anchored to bony nasion (if provided) or headset/cushion optical
    # frame centerline X=0 (NEVER cartilaginous nose_tip, which shifts BSB1 optical plates on deviated tips!).
    midline_x = 0.0
    if nasion is not None:
        nas_arr = np.asarray(nasion, dtype=np.float64).ravel()
        if nas_arr.size == 3 and np.all(np.isfinite(nas_arr)):
            nas_h = T[:3, :3] @ nas_arr + T[:3, 3]
            midline_x = float(nas_h[0])
    pd_left = max(0.0, float(pL_h[0] - midline_x))
    pd_right = max(0.0, float(midline_x - pR_h[0]))
    return T, dict(
        headset=prof["id"],
        raw_ipd_mm=round(raw_ipd, 2),
        ipd_scale_factor=round(scale_factor, 4),
        measured_ipd_mm=round(ipd, 4),
        pd_left_mm=round(pd_left, 4),
        pd_right_mm=round(pd_right, 4),
        eye_relief_mm=round(float(eye_relief_mm), 2),
        base_pitch_deg=round(float(base_pitch_deg), 2),
        face_pitch_deg=round(float(face_pitch_deg), 2),
        total_pitch_deg=round(total_pitch_deg, 2),
        pupil_L_headset=np.round(pL_h, 2).tolist(),
        pupil_R_headset=np.round(pR_h, 2).tolist(),
        nose_tip_headset=np.round(nose_h, 2).tolist(),
        nose_to_lens_plane_mm=round(float(lens_plane_z - nose_h[2]), 4),
    )


def _eval_brow_cheek_depths(vp: np.ndarray, half_ipd: float = 32.0,
                            headset: str = "steam_frame") -> tuple[float, float, float]:
    """Fast vectorized brow depth, cheek depth, and min lens clearance for the active headset."""
    prof = get_headset_profile(headset)
    ss = prof["sweet_spot"]
    opt_y = float(prof["opt_y"])
    brow_ref = ss["brow_ref"]
    cheek_ref = ss["cheek_ref"]
    by0, by1 = ss["brow_y_band"]
    cy0, cy1 = ss["cheek_y_band"]

    m_zone = (np.abs(vp[:, 0]) <= 62.0) & (vp[:, 1] >= min(cy0 - 6.0, -48.0)) & (vp[:, 1] <= max(by1 + 4.0, 56.0))
    vz = vp[m_zone]
    if len(vz) < 40:
        return float("nan"), float("nan"), float("nan")

    def _zone_depth(ref: np.ndarray, y_lo: float, y_hi: float) -> float:
        mz = (vz[:, 1] >= y_lo) & (vz[:, 1] <= y_hi)
        pts = vz[mz]
        if len(pts) < 12:
            return float("nan")
        dx = pts[:, 0:1] - ref[None, :, 0]
        dy = pts[:, 1:2] - ref[None, :, 1]
        in_r = (dx * dx + dy * dy) <= 30.25  # 5.5 mm radius
        depths = []
        z_pts = pts[:, 2]
        for j in range(len(ref)):
            col = in_r[:, j]
            if col.sum() >= 3:
                z_skin = float(np.percentile(z_pts[col], 90))
                depths.append(float(ref[j, 2]) - z_skin)
        return float(np.median(depths)) if len(depths) >= 3 else float("nan")

    d_brow = _zone_depth(brow_ref, by0, by1)
    d_cheek = _zone_depth(cheek_ref, cy0, cy1)

    ax = np.abs(vz[:, 0])
    r_lens = np.hypot(ax - half_ipd, vz[:, 1] - opt_y)
    r_lim = float(ss["lens_radius_mm"])
    m_lens = (r_lens <= r_lim) & (ax >= max(11.5, half_ipd - (r_lim - 1.5)))
    if m_lens.sum() >= 10:
        vl = vz[m_lens]
        z_rim = (
            float(ss["lens_rim_z0"])
            + float(ss["lens_rim_ky"]) * (vl[:, 1] - float(ss["lens_rim_y0"]))
            + float(ss["lens_rim_kx"]) * (np.abs(vl[:, 0]) - float(ss["lens_rim_x0"]))
        )
        min_lens_clear = float(np.percentile(z_rim - vl[:, 2], 1))
    else:
        min_lens_clear = float("nan")
    return d_brow, d_cheek, min_lens_clear


def estimate_optimal_headset_pitch(mesh_or_path,
                                   pupil_L, pupil_R, nose_tip,
                                   eye_relief_mm: float | None = None,
                                   known_ipd_mm: float | None = None,
                                   shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                                   headset: str = "steam_frame") -> dict:
    """Solve the optimal anatomical face-to-headset pitch angle (sweet spot) for a face scan.

    Pivots the face around the optical pupil center so the wearer's eyes stay centered on
    the headset's pancake lens sweet spot while balancing forehead & cheekbone cushion depth.
    """
    prof = get_headset_profile(headset)
    ss = prof["sweet_spot"]
    lens_plane_z = float(prof["lens_plane_z"])
    opt_y = float(prof["opt_y"])
    if eye_relief_mm is None:
        eye_relief_mm = float(prof["default_eye_relief_mm"])

    m = read_mesh(mesh_or_path) if isinstance(mesh_or_path, (str, Path)) else mesh_or_path
    verts = np.asarray(m.vertices, dtype=np.float64)
    if len(verts) == 0:
        return dict(
            headset=prof["id"],
            base_pitch_deg=0.0, brow_depth_mm=15.0, cheek_depth_mm=15.0,
            balance_diff_mm=0.0, min_lens_clear_mm=6.0, recommended_eye_relief_mm=round(float(eye_relief_mm), 1),
            status="fallback",
        )

    T0, info0 = compute_headset_transform(
        pupil_L, pupil_R, nose_tip,
        eye_relief_mm=eye_relief_mm,
        face_pitch_deg=0.0,
        shift_xyz=shift_xyz,
        known_ipd_mm=known_ipd_mm,
        base_pitch_deg=0.0,
        headset=prof["id"],
    )
    half_ipd = 0.5 * float(info0["measured_ipd_mm"])
    v0 = (T0[:3, :3] @ verts.T).T + T0[:3, 3]
    # Keep front facial region; if brow/forehead triangles are coarse, densify brow/cheek triangles
    m_front = (np.abs(v0[:, 0]) <= 64.0) & (v0[:, 1] >= -54.0) & (v0[:, 1] <= 62.0) & (v0[:, 2] >= -55.0)
    vf = v0[m_front]
    by0 = float(ss["brow_y_band"][0])
    n_brow_v = int(((vf[:, 1] >= by0) & (np.abs(vf[:, 0]) <= 46.0)).sum()) if len(vf) > 0 else 0
    if (n_brow_v < 500 or len(vf) < 3500) and len(m.faces) > 0:
        f_arr = np.asarray(m.faces, dtype=np.int32)
        f_front = f_arr[m_front[f_arr].any(axis=1)]
        if len(f_front) > 0:
            tv = v0[f_front]
            mids = np.vstack([
                0.5 * (tv[:, 0] + tv[:, 1]),
                0.5 * (tv[:, 1] + tv[:, 2]),
                0.5 * (tv[:, 2] + tv[:, 0]),
                (tv[:, 0] + tv[:, 1] + tv[:, 2]) / 3.0,
            ])
            mf2 = (np.abs(mids[:, 0]) <= 64.0) & (mids[:, 1] >= -54.0) & (mids[:, 1] <= 62.0) & (mids[:, 2] >= -55.0)
            vf = np.vstack([vf, mids[mf2]]) if mf2.any() else vf
    if len(vf) < 100:
        vf = v0
    if len(vf) > 8000:
        stride = max(1, len(vf) // 8000)
        vf = vf[::stride]

    sx, sy, sz = shift_xyz
    piv = np.array([float(sx), opt_y + float(sy), lens_plane_z - float(eye_relief_mm) + float(sz)], dtype=np.float64)
    dv = vf - piv

    target_diff = float(ss["target_diff_mm"])
    min_guard = float(ss["min_depth_guard_mm"])
    min_rec = float(ss["min_depth_rec_mm"])
    vp = np.empty_like(dv)
    vp[:, 0] = dv[:, 0] + piv[0]

    def _eval_pitch(pitch: float):
        th = math.radians(pitch)
        c, s = math.cos(th), math.sin(th)
        vp[:, 1] = c * dv[:, 1] - s * dv[:, 2] + piv[1]
        vp[:, 2] = s * dv[:, 1] + c * dv[:, 2] + piv[2]
        db, dc, dlc = _eval_brow_cheek_depths(vp, half_ipd=half_ipd, headset=prof["id"])
        if not (np.isfinite(db) and np.isfinite(dc)):
            return None
        loss = abs((db - dc) - target_diff)
        if db < min_guard:
            loss += 8.0 * (min_guard - db)
        if dc < min_guard:
            loss += 8.0 * (min_guard - dc)
        if np.isfinite(dlc) and dlc < 1.25:
            loss += 4.0 * (1.25 - dlc)
        loss += 0.01 * abs(pitch)
        return (loss, pitch, db, dc, dlc)

    best = None
    for pitch in np.linspace(-30.0, 30.0, 31):
        cand = _eval_pitch(float(pitch))
        if cand is not None and (best is None or cand[0] < best[0]):
            best = cand
    if best is not None:
        p_c = best[1]
        for pitch in np.linspace(max(-30.0, p_c - 3.0), min(30.0, p_c + 3.0), 13):
            cand = _eval_pitch(float(pitch))
            if cand is not None and cand[0] < best[0]:
                best = cand

    if best is None:
        return dict(
            headset=prof["id"],
            base_pitch_deg=0.0, brow_depth_mm=15.0, cheek_depth_mm=15.0,
            balance_diff_mm=0.0, min_lens_clear_mm=6.0, recommended_eye_relief_mm=round(float(eye_relief_mm), 1),
            status="fallback",
        )

    _, p_opt, db, dc, dlc = best
    delta_er = 0.0
    min_d = min(db, dc)
    if min_d < min_rec:
        delta_er = max(delta_er, min_rec - min_d)
    elif min_d > (min_rec + 2.0) and (not np.isfinite(dlc) or dlc > 2.5):
        headroom = min_d - (min_rec + 0.5)
        if np.isfinite(dlc):
            headroom = min(headroom, dlc - 1.8)
        delta_er = -max(0.0, headroom)
    if np.isfinite(dlc) and dlc < 1.5:
        delta_er = max(delta_er, 1.5 - dlc)
    rec_er = float(np.clip(
        round((float(eye_relief_mm) + delta_er) * 2.0) / 2.0,
        float(prof["recommended_er_min_mm"]),
        float(prof["recommended_er_max_mm"]),
    ))

    return dict(
        headset=prof["id"],
        base_pitch_deg=round(p_opt, 4),
        brow_depth_mm=round(db, 4),
        cheek_depth_mm=round(dc, 4),
        balance_diff_mm=round(db - dc, 4),
        min_lens_clear_mm=round(dlc, 4) if np.isfinite(dlc) else None,
        recommended_eye_relief_mm=round(rec_er, 1),
        status="ok",
    )


def place_face_in_headset(fused_mesh_path: str | Path, out_path: str | Path,
                          pupil_L, pupil_R, nose_tip,
                          eye_relief_mm: float = 16.5,
                          face_pitch_deg: float = 0.0,
                          shift_xyz: tuple[float, float, float] = (0.0, 0.0, 0.0),
                          known_ipd_mm: float | None = None,
                          base_pitch_deg: float = 0.0,
                          headset: str = "steam_frame") -> dict:
    """Transform fused face mesh into selected headset canonical coordinates and save PLY."""
    T, info = compute_headset_transform(
        pupil_L, pupil_R, nose_tip, eye_relief_mm, face_pitch_deg, shift_xyz,
        known_ipd_mm=known_ipd_mm, base_pitch_deg=base_pitch_deg, headset=headset,
    )
    m = read_mesh(fused_mesh_path)
    m.transform(T)
    pL_h = T[:3, :3] @ np.asarray(pupil_L, dtype=np.float64) + T[:3, 3]
    pR_h = T[:3, :3] @ np.asarray(pupil_R, dtype=np.float64) + T[:3, 3]
    nose_h = T[:3, :3] @ np.asarray(nose_tip, dtype=np.float64) + T[:3, 3]
    write_ply(
        out_path,
        m,
        landmarks={
            "pupil_L": [round(float(x), 3) for x in pL_h],
            "pupil_R": [round(float(x), 3) for x in pR_h],
            "nose_tip": [round(float(x), 3) for x in nose_h],
        },
    )
    info["transform_4x4"] = T.tolist()
    info["placed_mesh"] = str(out_path)
    return info
