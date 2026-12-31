"""Real-Geometry Audit, 3D Collision Conflict Extractor, Cross-Section Renderer & ZIP Packager.

Runs comprehensive manifold3d + Open3D (local) / JS BVH (browser) audits on any build produced by generator/engine.py:
  1. Watertight 1-shell 2-manifold checks on every generated STL (+ genus == 0 check on cushions)
  2. Real 3D boolean collision checks across:
       - Valve optics (ETS__01..06, ETS_skirt__01/02, DISP_COVERS__01/02) at user IPD + 58/64/72 mm sweep
       - AMVR v1 Rx prescription inserts at user IPD + 58/64/72 mm sweep
       - Center proximity sensor (PROX_WINDOW__01)
       - Placed Face Scan vs. Valve Lenses and optional AMVR Rx inserts (if custom_face / custom_1piece_tpu)
       - Unmodified stock interface straight-pull (-Z) & front/rear magnet separation (if stock_spacer)
       - 2-Part Silicone Mold Half A vs. Half B overlap (if build_mold)
       - Optional full 209-part Valve CAD delta check (auto-enabled when full CAD is detected)
  3. Whenever any collision (> 0.01 mm3) or critical face proximity (< 2.0 mm) is found, exports an exact
     3D highlight STL (`conflicts/conflict_<id>.stl`) with centroid, severity, overlap volume/depth, and
     actionable fix hint for the interactive WebGL2 3D Conflict Viewer!
  4. Renders a 3-panel cross-section audit PNG (`cross_sections_audit.png`).
  5. Packages a 1-click ZIP bundle (`steam_frame_interface_bundle.zip`) with all generated STLs, config,
     audit report, cross-section PNG, and build README.
"""
from __future__ import annotations

import gc
import glob
import json
import math
import os
import zipfile
from pathlib import Path
from typing import Callable

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl")

import manifold3d as mf
import numpy as np
import shapely.geometry as shg
import trimesh

from . import REPO_ROOT, resolve_valve_cad
from .headsets import get_headset_profile, is_conformal_headset, normalize_headset_id, resolve_headset_pack
from .engine import (
    _get_cached_sg8_manifold,
    _get_cached_valve_base,
    mirror_x_manifold,
    orient,
    to_manifold,
    to_trimesh_clean,
)
from .mesh_ops import IS_PYODIDE, RaycastingScene, read_mesh

_VALVE_CHASSIS_CACHE: dict[str, list[tuple[str, np.ndarray, str]]] = {}
_VALVE_CHASSIS_MANIFOLD_CACHE: dict[str, mf.Manifold] = {}


def _build_sc(tm: trimesh.Trimesh) -> RaycastingScene:
    return RaycastingScene.from_trimesh(tm)


def _signed_distance_aabb(obstacle_tm: trimesh.Trimesh, fv: np.ndarray, pad_mm: float = 12.0) -> np.ndarray:
    """Exact signed distance for vertices near obstacle AABB (distant vertices safely return +99 mm)."""
    b0 = obstacle_tm.bounds[0] - pad_mm
    b1 = obstacle_tm.bounds[1] + pad_mm
    near = (
        (fv[:, 0] >= b0[0]) & (fv[:, 0] <= b1[0])
        & (fv[:, 1] >= b0[1]) & (fv[:, 1] <= b1[1])
        & (fv[:, 2] >= b0[2]) & (fv[:, 2] <= b1[2])
    )
    out = np.full(len(fv), 99.0, dtype=np.float32)
    if near.any():
        sc = _build_sc(obstacle_tm)
        try:
            out[near] = sc.compute_signed_distance(fv[near])
        finally:
            sc.close()
    return out


def shift_lens_assembly(ipd_mm: float, core_dir: Path):
    """Shift nominal Valve CAD (IPD = 70.86 mm, left lens center X = +35.43) to requested IPD."""
    dx = (0.5 * float(ipd_mm)) - 35.43
    lens = trimesh.load(str(core_dir / "ETS__05.stl"), process=False)
    lens.vertices[:, 0] += dx
    ets1 = trimesh.load(str(core_dir / "ETS__01.stl"), process=False)
    ets1.vertices[:, 0] += dx
    ets2 = trimesh.load(str(core_dir / "ETS__02.stl"), process=False)
    ets2.vertices[:, 0] += dx
    skirt = trimesh.load(str(core_dir / "ETS_skirt__01.stl"), process=False)
    if skirt.bounds.mean(0)[0] < 0:
        skirt = trimesh.load(str(core_dir / "ETS_skirt__02.stl"), process=False)
    skirt.vertices[:, 0] += dx

    # Build conformal tilted AMVR v1 Rx insert following Valve's actual lens rim Z_front(ang)
    # (Valve's lens rim tilts ~9 deg deeper on the brow-nasal side: Z=+3.1 mm lower-outer -> +9.0 mm brow-nasal!)
    cx, cy = 0.5 * float(ipd_mm), -2.23
    v = lens.vertices
    ang = np.arctan2(v[:, 1] - cy, v[:, 0] - cx)
    r = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
    n_ang = 72
    bins = np.linspace(-np.pi, np.pi, n_ang + 1)
    z_front = np.zeros(n_ang)
    r_max = np.zeros(n_ang)
    for i in range(n_ang):
        m = (ang >= bins[i]) & (ang < bins[i + 1]) & (r > 14.0)
        if m.any():
            zf = float(np.percentile(v[m, 2], 2))
            z_front[i] = zf
            near_f = m & (v[:, 2] <= zf + 3.5)
            r_max[i] = float(r[near_f].max()) if near_f.any() else 24.5
        else:
            z_front[i] = 5.0
            r_max[i] = 24.5
    z_front = np.convolve(np.pad(z_front, 2, mode="wrap"), np.ones(5) / 5.0, mode="valid")
    r_max = np.convolve(np.pad(r_max, 2, mode="wrap"), np.ones(5) / 5.0, mode="valid")
    ths = 0.5 * (bins[:-1] + bins[1:])
    prof = [(0.0, 3.5), (3.5, 3.5), (3.5, -0.5), (1.8, -1.2), (1.8, -4.0), (-2.5, -4.0), (-2.5, 3.5)]
    verts, faces = [], []
    n_p = len(prof)
    for k, (ro, dz) in enumerate(prof):
        for i, th in enumerate(ths):
            rr = r_max[i] + ro
            verts.append([cx + rr * math.cos(th), cy + rr * math.sin(th), z_front[i] + dz])
    for k in range(n_p):
        k2 = (k + 1) % n_p
        for i in range(n_ang):
            i2 = (i + 1) % n_ang
            a, b, c, d = k * n_ang + i, k * n_ang + i2, k2 * n_ang + i2, k2 * n_ang + i
            faces.extend([[a, b, c], [a, c, d]])
    amvr = trimesh.Trimesh(np.array(verts), np.array(faces), process=True)
    trimesh.repair.fix_winding(amvr)
    if amvr.volume < 0:
        amvr.invert()
    amvr.fix_normals()
    return lens, amvr, ets1, ets2, skirt


def _export_conflict_manifold(man: mf.Manifold, path: Path) -> tuple[bool, list[float]]:
    tm = to_trimesh_clean(man, simplify_eps=0.0)
    if len(tm.faces) == 0:
        return False, [0.0, 0.0, 0.0]
    path.parent.mkdir(parents=True, exist_ok=True)
    tm.export(str(path))
    center = (0.5 * (tm.bounds[0] + tm.bounds[1])).tolist()
    return True, [round(float(x), 2) for x in center]


def _export_face_patch_conflict(face_tm: trimesh.Trimesh, vert_mask: np.ndarray,
                                path: Path, thickness_mm: float = 0.9) -> tuple[bool, list[float]]:
    """Extrude colliding/near-contact triangles of open face mesh into a visible 3D highlight patch STL."""
    tri_mask = vert_mask[face_tm.faces].any(axis=1)
    if not tri_mask.any():
        return False, [0.0, 0.0, 0.0]
    sub = face_tm.submesh([np.where(tri_mask)[0]], append=True)
    if len(sub.faces) == 0:
        return False, [0.0, 0.0, 0.0]
    v = np.asarray(sub.vertices, dtype=np.float64)
    f = np.asarray(sub.faces, dtype=np.int64)
    n = np.asarray(sub.vertex_normals, dtype=np.float64)
    n_len = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.where(n_len > 1e-6, n / np.maximum(n_len, 1e-6), np.array([0.0, 0.0, 1.0]))
    N = len(v)
    v_top = v + (0.5 * thickness_mm) * n
    v_bot = v - (0.5 * thickness_mm) * n
    # Build two-sided thickened slab (top + reversed bottom + boundary wall skirt)
    verts = np.vstack([v_top, v_bot])
    faces = [f, f[:, [0, 2, 1]] + N]
    edges = np.vstack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    sorted_e = np.sort(edges, axis=1)
    _, inv, cnts = np.unique(sorted_e, axis=0, return_inverse=True, return_counts=True)
    bnd = edges[cnts[inv] == 1]
    if len(bnd):
        b_faces = np.vstack([
            np.column_stack([bnd[:, 0], bnd[:, 1], bnd[:, 1] + N]),
            np.column_stack([bnd[:, 0], bnd[:, 1] + N, bnd[:, 0] + N]),
        ])
        faces.append(b_faces)
    patch = trimesh.Trimesh(verts, np.vstack(faces), process=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    patch.export(str(path))
    center = (0.5 * (patch.bounds[0] + patch.bounds[1])).tolist()
    return True, [round(float(x), 2) for x in center]


def _render_cross_sections(out_dir: Path, primary_tm: trimesh.Trimesh,
                           cushion_tm: trimesh.Trimesh | None,
                           face_tm: trimesh.Trimesh | None,
                           sg8_tm: trimesh.Trimesh | None,
                           lens_L: trimesh.Trimesh,
                           lens_R: trimesh.Trimesh,
                           title_str: str,
                           user_ipd_mm: float = 64.0,
                           pupil_L_hs: list[float] | None = None,
                           pupil_R_hs: list[float] | None = None,
                           plate_label: str = "Valve SG08 Plate",
                           lens_label: str = "Valve Lenses",
                           et_mesh: trimesh.Trimesh | None = None,
                           eye_y_mm: float = 0.0) -> Path:
    """Render clean 3-panel engineering cross-section PNG (Brow X=0, Mid-Eye Y=eye_y, Pupil X=+IPD/2)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.8), dpi=110 if IS_PYODIDE else 150)
    fig.patch.set_facecolor("#0f172a")
    half_ipd = 0.5 * float(user_ipd_mm or 64.0)
    pupil_x = round(float(pupil_L_hs[0]) if pupil_L_hs is not None else half_ipd, 1)
    ey = round(float(eye_y_mm), 1)
    third_slice = (f"Left Pupil Section (X = +{pupil_x:.1f})", [pupil_x, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)")
    slices = [
        ("Center Brow Section (X = 0)", [0.0, 0.0, 0.0], [1.0, 0.0, 0.0], (2, 1), "Z (mm)", "Y (mm)"),
        (f"Horizontal Eye Section (Y = {ey:+.1f})" if abs(ey) > 0.1 else "Horizontal Eye Section (Y = 0)", [0.0, ey, 0.0], [0.0, 1.0, 0.0], (0, 2), "X (mm)", "Z (mm)"),
        third_slice,
    ]
    layers = []
    if sg8_tm is not None:
        layers.append((plate_label, sg8_tm, "#94a3b8", 1.2, "--"))
    layers.append((lens_label, trimesh.util.concatenate([lens_L, lens_R]), "#38bdf8", 1.4, "-"))
    if et_mesh is not None:
        layers.append(("BSB 2e Eye-Tracker", et_mesh, "#ef4444", 1.6, "-"))
    layers.append(("Primary Carrier / Spacer", primary_tm, "#10b981", 2.0, "-"))
    if cushion_tm is not None:
        layers.append(("Cushion", cushion_tm, "#f59e0b", 1.8, "-"))
    if face_tm is not None:
        layers.append(("Fused Face Scan", face_tm, "#fb7185", 1.6, "-"))

    eye_centers: list[np.ndarray] = []
    if face_tm is not None:
        if pupil_L_hs is not None and pupil_R_hs is not None:
            eye_centers = [np.asarray(pupil_L_hs, dtype=np.float64), np.asarray(pupil_R_hs, dtype=np.float64)]
        else:
            # Estimate cornea Z directly from face vertices near (+/-IPD/2, Y=0) if placement JSON is absent
            fv = np.asarray(face_tm.vertices, dtype=np.float64)
            z_est = -12.0
            near_eye = (np.abs(np.abs(fv[:, 0]) - half_ipd) < 8.0) & (np.abs(fv[:, 1]) < 8.0) & (fv[:, 2] > -60.0)
            if near_eye.any():
                z_est = float(np.median(fv[near_eye, 2]))
            eye_centers = [np.array([+half_ipd, 0.0, z_est]), np.array([-half_ipd, 0.0, z_est])]

    def _eye_mask(pts3: np.ndarray) -> np.ndarray:
        if not eye_centers or len(pts3) == 0:
            return np.zeros(len(pts3), dtype=bool)
        mask = np.zeros(len(pts3), dtype=bool)
        for ec in eye_centers:
            dx = (pts3[:, 0] - ec[0]) / 13.5
            dy = (pts3[:, 1] - ec[1]) / 11.0
            dz = (pts3[:, 2] - ec[2]) / 18.0
            mask |= (dx * dx + dy * dy + dz * dz) <= 1.0
        return mask

    eye_color = "#a855f7"
    for panel_idx, (ax, (stitle, orig, norm, (ax0, ax1), xl, yl)) in enumerate(zip(axes, slices)):
        ax.set_facecolor("#1e293b")
        ax.set_title(stitle, color="#f8fafc", fontsize=10.5, fontweight="bold", pad=8)
        ax.set_xlabel(xl, color="#cbd5e1", fontsize=9)
        ax.set_ylabel(yl, color="#cbd5e1", fontsize=9)
        ax.tick_params(colors="#94a3b8", labelsize=8)
        ax.grid(True, color="#334155", linewidth=0.5, alpha=0.6)
        ax.set_aspect("equal", adjustable="datalim")
        eye_labeled = False
        for lname, mesh, col, lw, ls in layers:
            sec = mesh.section(plane_origin=orig, plane_normal=norm)
            if sec is None:
                continue
            first = True
            is_face = (lname == "Fused Face Scan")
            for ent in sec.entities:
                pts = sec.vertices[ent.points]
                ax.plot(pts[:, ax0], pts[:, ax1], color=col, lw=lw, ls=ls, label=lname if first else None)
                first = False
                if is_face and panel_idx in (1, 2) and eye_centers and len(pts) >= 2:
                    # Highlight eye/cornea contour segments in vivid purple so eye-to-lens position pops out
                    em = _eye_mask(pts)
                    if em.any():
                        x_e = np.where(em, pts[:, ax0], np.nan)
                        y_e = np.where(em, pts[:, ax1], np.nan)
                        ax.plot(
                            x_e, y_e, color=eye_color, lw=2.8, solid_capstyle="round", zorder=5,
                            label="Eyes / Pupils" if not eye_labeled else None,
                        )
                        eye_labeled = True
        if eye_centers:
            if panel_idx == 1:
                for ec in eye_centers:
                    ax.plot(
                        ec[ax0], ec[ax1], marker="o", markersize=4.8,
                        color="#c084fc", markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=6,
                        label="Eyes / Pupils" if not eye_labeled else None,
                    )
                    eye_labeled = True
            elif panel_idx == 2:
                ec = eye_centers[0]
                ax.plot(
                    ec[ax0], ec[ax1], marker="o", markersize=4.8,
                    color="#c084fc", markeredgecolor="#ffffff", markeredgewidth=0.7, zorder=6,
                    label="Eyes / Pupils" if not eye_labeled else None,
                )
                eye_labeled = True
        for sp in ax.spines.values():
            sp.set_color("#475569")

    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        fig.legend(handles, labels, loc="lower center", ncol=min(len(labels), 6),
                   facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5, frameon=True)
    fig.suptitle(title_str, color="#f8fafc", fontsize=12, fontweight="bold", y=0.98)
    plt.tight_layout(rect=[0, 0.08, 1, 0.94])
    out_png = out_dir / "cross_sections_audit.png"
    fig.savefig(str(out_png), facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_png


def _mirror_x_tm(tm: trimesh.Trimesh) -> trimesh.Trimesh:
    m2 = tm.copy()
    v = np.array(m2.vertices, dtype=np.float64, copy=True)
    v[:, 0] *= -1.0
    m2.vertices = v
    m2.faces = m2.faces[:, [0, 2, 1]]
    return m2


def _load_declarative_obstacles(
    headset_id: str,
    ipd_mm: float | None = None,
    dx_left_mm: float | None = None,
    dx_right_mm: float | None = None,
) -> dict[str, dict]:
    """Load all 3D collision obstacle meshes declared in `HEADSET_PROFILES[headset_id]['obstacles']`.

    Handles symmetric IPD sliding, monocular OD/OS shifts, L->R mirroring, and chassis shells
    generically for any closed-loop conformal headset (BSB 1/2/2e, Valve Index, Quest 2/3/3S).
    """
    prof = get_headset_profile(headset_id)
    pack_dir = resolve_headset_pack(headset_id)
    nom_ipd = float(prof.get("nominal_ipd_mm", 64.0))
    loaded: dict[str, dict] = {}

    for spec in (prof.get("obstacles") or []):
        oid = str(spec["id"])
        kind = str(spec.get("kind", "optics"))
        slide = bool(spec.get("ipd_slide", False))

        if "asset_L" in spec:
            pL = pack_dir / str(spec["asset_L"])
            if not pL.is_file():
                continue
            mL = trimesh.load(str(pL), force="mesh", process=False)
            if spec.get("asset_R"):
                pR = pack_dir / str(spec["asset_R"])
                mR = trimesh.load(str(pR), force="mesh", process=False) if pR.is_file() else _mirror_x_tm(mL)
            else:
                mR = _mirror_x_tm(mL)

            if slide:
                if dx_left_mm is not None and dx_right_mm is not None and kind == "optics":
                    vL = np.array(mL.vertices, dtype=np.float64, copy=True)
                    vL[:, 0] += float(np.clip(dx_left_mm, -7.5, 4.5))
                    mL.vertices = vL
                    vR = np.array(mR.vertices, dtype=np.float64, copy=True)
                    vR[:, 0] += float(np.clip(dx_right_mm, -4.5, 7.5))
                    mR.vertices = vR
                elif ipd_mm is not None:
                    dx_c = float(np.clip(0.5 * float(ipd_mm) - 0.5 * nom_ipd, -7.5, 4.5))
                    vL = np.array(mL.vertices, dtype=np.float64, copy=True)
                    vL[:, 0] += dx_c
                    mL.vertices = vL
                    if spec.get("mirror_R", True) and not spec.get("asset_R"):
                        mR = _mirror_x_tm(mL)
                    else:
                        vR = np.array(mR.vertices, dtype=np.float64, copy=True)
                        vR[:, 0] -= dx_c
                        mR.vertices = vR

            loaded[oid] = dict(spec=spec, kind=kind, L=mL, R=mR, meshes=[mL, mR])
        elif "asset" in spec:
            p = pack_dir / str(spec["asset"])
            if not p.is_file():
                continue
            m = trimesh.load(str(p), force="mesh", process=False)
            loaded[oid] = dict(spec=spec, kind=kind, mesh=m, meshes=[m])
    return loaded


def _load_bsb_optics(
    headset_id: str,
    ipd_mm: float | None = None,
    dx_left_mm: float | None = None,
    dx_right_mm: float | None = None,
):
    """Load optical & eye-tracker meshes from declarative headset obstacles (+ optional proxy sensor)."""
    obs = _load_declarative_obstacles(
        headset_id, ipd_mm=ipd_mm, dx_left_mm=dx_left_mm, dx_right_mm=dx_right_mm
    )
    opt_e = obs.get("optics")
    opt_L = opt_e["L"] if opt_e else None
    opt_R = opt_e["R"] if opt_e else None
    et_e = obs.get("eye_trackers")
    et_L = et_e["L"] if et_e else None
    et_R = et_e["R"] if et_e else None
    prox_e = obs.get("proximity_sensor")
    if prox_e is not None and prox_e.get("mesh") is not None:
        proxy = prox_e["mesh"]
    else:
        pack_dir = resolve_headset_pack(headset_id)
        proxy_p = pack_dir / "bsb_proxy.stl"
        proxy = trimesh.load(str(proxy_p), force="mesh", process=False) if proxy_p.is_file() else None
    return opt_L, opt_R, et_L, et_R, proxy


def _bsb_nose_shell_clearance(shell_sc: RaycastingScene, fv: np.ndarray) -> tuple[float, np.ndarray]:
    """True +Z raycast gap from nose region of face mesh to BSB hard chassis shell.

    Immune to signed-distance sign flips on non-watertight preview shells.
    Returns (min_gap_mm, full_vertex_gaps_mm) where negative means collision.
    """
    n_v = len(fv)
    full_gaps = np.full(n_v, 99.0, dtype=np.float64)
    nose_m = (np.abs(fv[:, 0]) < 22.0) & (fv[:, 1] > -34.0) & (fv[:, 1] < 6.0) & (fv[:, 2] > -15.0)
    idx_nose = np.where(nose_m)[0]
    if len(idx_nose) == 0:
        return 99.0, full_gaps
    pts = fv[idx_nose]
    rays = np.column_stack([
        pts[:, 0].astype(np.float32),
        pts[:, 1].astype(np.float32),
        np.full(len(pts), -40.0, dtype=np.float32),
        np.zeros(len(pts), dtype=np.float32),
        np.zeros(len(pts), dtype=np.float32),
        np.ones(len(pts), dtype=np.float32),
    ])
    t_hit = np.asarray(shell_sc.cast_rays(rays)["t_hit"], dtype=np.float64)
    # Only count hits on the anterior chassis shell (Z_shell > +10.0 mm)
    hit = np.isfinite(t_hit) & (t_hit > 50.0) & (t_hit < 120.0)
    if not np.any(hit):
        return 99.0, full_gaps
    z_shell = -40.0 + t_hit[hit]
    z_gap = z_shell - pts[hit, 2].astype(np.float64)
    full_gaps[idx_nose[hit]] = z_gap
    return float(z_gap.min()), full_gaps


def _audit_and_package_conformal(out: Path, manifest: dict,
                                 progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Real-geometry audit, conflict extraction, cross-sections & ZIP bundle for any closed-loop conformal headset."""
    conf_dir = out / "conflicts"
    conf_dir.mkdir(parents=True, exist_ok=True)
    cfg = manifest["config"]
    headset_id = normalize_headset_id(cfg.get("headset", "bsb2e"))
    prof = get_headset_profile(headset_id)
    is_2e = bool((prof.get("capabilities") or {}).get("eye_tracking_keepout", False))
    mode = cfg["mode"]
    is_spacer = mode == "stock_spacer"
    user_ipd = float(cfg.get("ipd_mm", 64.0))
    cur_er = float(cfg.get("eye_relief_mm", prof["default_eye_relief_mm"]))
    er_max = float(prof["eye_relief_max_mm"])

    def _round_up_half(v: float) -> float:
        return round(math.ceil(v * 2.0) / 2.0, 1)

    checks: list[dict] = []
    conflicts: list[dict] = []

    def add_check(cid: str, label: str, status: str, detail: str, metric: str = ""):
        checks.append(dict(id=cid, label=label, value=metric, metric=metric, status=status, detail=detail))

    def add_conflict(cid: str, title: str, severity: str, parts: list[str],
                     volume_mm3: float | None, min_clearance_mm: float | None, desc: str, fix_hint: str,
                     man: mf.Manifold | None = None, stl_path: Path | None = None,
                     centroid: list[float] | None = None, autofix: dict | None = None):
        rel_stl = None
        ctr = centroid or [0.0, 0.0, 0.0]
        if man is not None:
            sp = conf_dir / f"conflict_{cid}.stl"
            ok, ctr = _export_conflict_manifold(man, sp)
            if ok:
                rel_stl = f"conflicts/{sp.name}"
        elif stl_path is not None and stl_path.exists():
            rel_stl = f"conflicts/{stl_path.name}"
        conflicts.append(dict(
            id=cid,
            title=title,
            severity=severity,
            parts=parts,
            volume_mm3=round(float(volume_mm3), 3) if volume_mm3 is not None else None,
            min_clearance_mm=round(float(min_clearance_mm), 2) if min_clearance_mm is not None else None,
            min_dist_mm=round(float(min_clearance_mm), 2) if min_clearance_mm is not None else None,
            center=ctr,
            centroid=ctr,
            description=desc,
            fix_hint=fix_hint,
            autofix=autofix,
            stl_file=rel_stl,
            conflict_stl=rel_stl,
        ))

    if progress_cb:
        progress_cb(f"Checking manifold watertightness for {prof['short_name']} STLs...", 15)

    loaded_tm: dict[str, trimesh.Trimesh] = {}
    loaded_man: dict[str, mf.Manifold] = {}
    all_wt = True
    wt_details = []
    for key, pinfo in manifest["parts"].items():
        p = Path(pinfo["path"])
        if not p.exists():
            all_wt = False
            wt_details.append(f"{key}: missing")
            continue
        tm = trimesh.load(str(p), force="mesh", process=False)
        loaded_tm[key] = tm
        loaded_man[key] = to_manifold(tm)
        ok_p = bool(pinfo.get("watertight", False)) and int(pinfo.get("shells", 0)) == 1
        if not ok_p:
            all_wt = False
        wt_details.append(f"{key}: {'OK' if ok_p else 'FAIL'} ({pinfo.get('volume_cm3', 0)} cm³)")

    add_check(
        "watertight_manifold",
        "Watertight 1-Shell 2-Manifold STLs",
        "pass" if all_wt else "fail",
        "; ".join(wt_details),
        f"{len(loaded_tm)}/{len(manifest['parts'])} clean",
    )

    ipd_meta = manifest.get("ipd_plates")
    ipd_dx_L = None
    ipd_dx_R = None
    if ipd_meta and ipd_meta.get("enabled"):
        t_ipd = ipd_meta.get("targets") or {}
        ipd_dx_L = float(ipd_meta.get("optic_shifts_mm", {}).get("L_dx", 0.0))
        ipd_dx_R = float(ipd_meta.get("optic_shifts_mm", {}).get("R_dx", 0.0))
        user_ipd = float(t_ipd.get("physical_ipd_mm", user_ipd))
        warns_ipd = t_ipd.get("warnings") or []
        add_check(
            "bsb1_ipd_plates_travel",
            "BSB 1 IPD Plate Mechanical Travel (26.5-34.5 mm/eye, Digital CAD Only)",
            "warn" if warns_ipd else "pass",
            "; ".join(warns_ipd) if warns_ipd else (
                f"Left (OS) {t_ipd.get('pd_left_os_mm', 32.0):.1f} mm / "
                f"Right (OD) {t_ipd.get('pd_right_od_mm', 32.0):.1f} mm verified digitally against all 87 official BSB 1 STEP parts (physically untested; caliper-check print before teardown)."
            ),
            f"L {t_ipd.get('pd_left_os_mm', 32.0):.1f} / R {t_ipd.get('pd_right_od_mm', 32.0):.1f} mm",
        )
        for wi, wmsg in enumerate(warns_ipd):
            add_conflict(
                f"bsb1_ipd_clamp_{wi}",
                "IPD Clamped to BSB 1 Physical Frame & Boss-Wall Limit",
                "warning",
                ["ipd_plate_L", "ipd_plate_R"],
                None,
                None,
                wmsg,
                "Bigscreen Beyond 1 Frame, Support Plate & outer M2 screw boss wall thickness safely support 26.5-34.5 mm per eye (53.0-69.0 mm physical plate IPD).",
            )

    if mode == "bsb1_ipd_plates":
        # Standalone BSB 1 IPD Plates mode: render horizontal plate+optics assembly section & pack ZIP!
        if progress_cb:
            progress_cb("Rendering BSB 1 IPD plate assembly cross-section & packaging ZIP...", 70)
        opt_L, opt_R, _, _, _ = _load_bsb_optics(headset_id, dx_left_mm=ipd_dx_L, dx_right_mm=ipd_dx_R)
        pL_s = loaded_tm["ipd_plate_L"].copy()
        pL_s.apply_transform(np.asarray(manifest["parts"]["ipd_plate_L"]["preview_transform_4x4"], dtype=np.float64))
        pR_s = loaded_tm["ipd_plate_R"].copy()
        pR_s.apply_transform(np.asarray(manifest["parts"]["ipd_plate_R"]["preview_transform_4x4"], dtype=np.float64))

        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        t_ipd = (ipd_meta or {}).get("targets") or {}
        fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), dpi=130, facecolor="#0f172a")
        for ax, y_sl, sub_t in [
            (axes[0], -2.0, "Horizontal Optic Screw Axis (Y = -2.0 mm)"),
            (axes[1], 6.0, "Upper Clamping Wings & PCB Standoffs (Y = +6.0 mm)"),
        ]:
            ax.set_facecolor("#1e293b")
            for m_obj, col, lbl, lw in [
                (pL_s, "#38bdf8", f"Plate L (OS {t_ipd.get('pd_left_os_mm', 32.0):.1f} mm)", 1.9),
                (pR_s, "#34d399", f"Plate R (OD {t_ipd.get('pd_right_od_mm', 32.0):.1f} mm)", 1.9),
                (opt_L, "#facc15", "Shifted BSB 1 Optics", 1.3),
                (opt_R, "#facc15", None, 1.3),
            ]:
                sec = m_obj.section(plane_origin=[0.0, y_sl, 0.0], plane_normal=[0.0, 1.0, 0.0])
                if sec is None:
                    continue
                first = True
                for ent in sec.entities:
                    pts = sec.vertices[ent.points]
                    ax.plot(pts[:, 0], pts[:, 2], color=col, lw=lw, label=lbl if (first and lbl) else None)
                    first = False
            ax.set_xlim(-62, 62)
            ax.set_ylim(8, 36)
            ax.set_aspect("equal")
            ax.set_title(sub_t, color="#f8fafc", fontsize=10, fontweight="bold")
            ax.set_xlabel("X (-Right OD ... +Left OS, mm)", color="#cbd5e1", fontsize=8.5)
            ax.set_ylabel("Z (+Fwd into BSB 1, mm)", color="#cbd5e1", fontsize=8.5)
            ax.tick_params(colors="#94a3b8", labelsize=8)
            ax.grid(True, color="#334155", alpha=0.45)
        handles, labels = axes[0].get_legend_handles_labels()
        if handles:
            fig.legend(handles, labels, loc="lower center", ncol=3, facecolor="#1e293b", edgecolor="#475569", labelcolor="#f1f5f9", fontsize=8.5)
        fig.suptitle(
            f"Bigscreen Beyond 1 Custom IPD Plates | OD {t_ipd.get('pd_right_od_mm', 32.0):.1f} / OS {t_ipd.get('pd_left_os_mm', 32.0):.1f} mm (Total {user_ipd:.1f} mm)",
            color="#f8fafc", fontsize=11.5, fontweight="bold", y=0.97,
        )
        plt.tight_layout(rect=[0, 0.09, 1, 0.93])
        png_path = out / "cross_sections_audit.png"
        fig.savefig(str(png_path), facecolor=fig.get_facecolor())
        plt.close(fig)

        n_err = sum(1 for c in conflicts if c["severity"] == "error")
        n_warn = sum(1 for c in conflicts if c["severity"] == "warning")
        n_fail = sum(1 for ch in checks if ch["status"] == "fail")
        overall = "fail" if (n_err > 0 or n_fail > 0) else ("warn" if n_warn > 0 else "pass")
        audit_report = dict(
            headset=headset_id,
            headset_name=prof["name"],
            overall_status=overall,
            errors=n_err,
            warnings=n_warn,
            checks=checks,
            conflicts=conflicts,
            cross_sections_png=png_path.name,
            user_ipd_mm=user_ipd,
            ipd_plates=ipd_meta,
        )
        zip_path = out / "steam_frame_interface_bundle.zip"
        with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for key, pinfo in manifest["parts"].items():
                p = Path(pinfo["path"])
                if p.exists():
                    zf.write(str(p), arcname=f"stls/{p.name}")
            readme_ipd = out / (ipd_meta.get("readme_file") or "README_BSB1_IPD_PLATES.txt")
            if readme_ipd.exists():
                zf.write(str(readme_ipd), arcname=readme_ipd.name)
            if (out / "config.json").exists():
                zf.write(str(out / "config.json"), arcname="config.json")
            zf.write(str(png_path), arcname=png_path.name)
            audit_report["zip_bundle"] = zip_path.name
            zf.writestr("audit_report.json", json.dumps(audit_report, indent=2))
        with open(out / "audit_report.json", "w") as f:
            json.dump(audit_report, f, indent=2)
        if progress_cb:
            progress_cb("BSB 1 IPD plates audit & ZIP complete!", 100)
        return audit_report

    primary_key = next(
        (k for k in ("gasket_1piece_tpu", "carrier_fdm", "spacer_fdm") if k in loaded_man),
        next(iter(loaded_man.keys())),
    )
    primary_man = loaded_man[primary_key]
    primary_tm = loaded_tm[primary_key]
    cushion_tm = loaded_tm.get("cushion")
    cushion_man = loaded_man.get("cushion")
    combined_man = (primary_man + cushion_man) if cushion_man is not None else primary_man

    # 2. Declarative Optics collision check (driven by prof["obstacles"])
    if progress_cb:
        progress_cb(f"Checking {prof['short_name']} optics clearance (IPD {user_ipd:.1f} mm)...", 35)
    opt_L, opt_R, et_L, et_R, proxy_tm = _load_bsb_optics(
        headset_id, ipd_mm=user_ipd, dx_left_mm=ipd_dx_L, dx_right_mm=ipd_dx_R
    )
    if opt_L is not None and opt_R is not None:
        opt_all_man = to_manifold(opt_L) + to_manifold(opt_R)
        ov_opt_man = combined_man ^ opt_all_man
        ov_opt_vol = float(ov_opt_man.volume())
        if ov_opt_vol > 0.05:
            add_check("bsb_optics", f"{prof['short_name']} Optics Clearance", "fail",
                      f"Interface overlaps optics by {ov_opt_vol:.2f} mm³ at IPD {user_ipd:.1f} mm.", f"{ov_opt_vol:.2f} mm³")
            add_conflict(
                "bsb_optics_collision", f"{prof['short_name']} Optics Collision", "error",
                [primary_key, "bsb_optics"], ov_opt_vol, None,
                f"Generated interface overlaps the {prof['name']} lens barrel by {ov_opt_vol:.2f} mm³.",
                "Auto-Fix reduces Inner Flare (and adds Eye Relief if needed) for optical tunnel clearance.",
                man=ov_opt_man,
                autofix=dict(label="Auto-Fix Optics Clearance", patch=dict(flare_in_mm=0.0)),
            )
        else:
            add_check("bsb_optics", f"{prof['short_name']} Optics Clearance", "pass",
                      f"0.00 mm³ overlap with {prof['short_name']} lens barrels at IPD {user_ipd:.1f} mm.", "0.00 mm³")

    # 3. Eye-Tracking Camera Pod check (enabled declaratively when prof["capabilities"]["eye_tracking_keepout"] is True)
    et_all_tm = None
    if is_2e and et_L is not None and et_R is not None:
        if progress_cb:
            progress_cb(f"Checking {prof['short_name']} Eye-Tracking camera pod clearance...", 48)
        et_all_tm = trimesh.util.concatenate([et_L, et_R])
        et_all_man = to_manifold(et_L) + to_manifold(et_R)
        ov_et_man = combined_man ^ et_all_man
        ov_et_vol = float(ov_et_man.volume())
        if ov_et_vol > 0.05:
            add_check("bsb2e_et_hardware", f"{prof['short_name']} Eye-Tracking Pod Clearance (Interface)", "fail",
                      f"Interface overlaps eye-tracking pod by {ov_et_vol:.2f} mm³.", f"{ov_et_vol:.2f} mm³")
            add_conflict(
                "bsb2e_et_collision", f"{prof['short_name']} Eye-Tracking Pod Collision", "error",
                [primary_key, "bsb2e_et"], ov_et_vol, None,
                f"Generated gasket overlaps the protruding eye-tracking camera housing by {ov_et_vol:.2f} mm³.",
                "Auto-Fix reduces Inner Flare so the lower-outer eye tunnel stays clear of the ET pods.",
                man=ov_et_man,
                autofix=dict(label="Auto-Fix ET Pod Clearance", patch=dict(flare_in_mm=0.0)),
            )
        else:
            add_check("bsb2e_et_hardware", f"{prof['short_name']} Eye-Tracking Pod Clearance (Interface)", "pass",
                      f"0.00 mm³ overlap with {prof['short_name']} IR eye-tracking camera pods.", "0.00 mm³")

    # 4. Proximity sensor clearance (optional per headset pack)
    if proxy_tm is not None:
        proxy_man = to_manifold(proxy_tm)
        ov_px_man = combined_man ^ proxy_man
        ov_px = float(ov_px_man.volume())
        add_check(
            "bsb_proxy",
            "Center Proximity Sensor Window",
            "pass" if ov_px <= 0.05 else "fail",
            f"Overlap with center proximity window: {ov_px:.2f} mm³.",
            f"{ov_px:.2f} mm³",
        )
        if ov_px > 0.05:
            add_conflict(
                "bsb_proxy_collision", "Proximity Sensor Window Blocked", "error",
                [primary_key, "bsb_proxy"], ov_px, None,
                f"Generated interface overlaps the center proximity sensor window by {ov_px:.2f} mm³.",
                "Auto-Fix reduces Inner Flare and adds Eye Relief to keep the proximity sensor unobstructed.",
                man=ov_px_man,
                autofix=dict(label="Auto-Fix Proximity Clearance", patch=dict(flare_in_mm=0.0, eye_relief_mm=_round_up_half(min(er_max, cur_er + 1.5)))),
            )

    # 5. Placed face scan vs. BSB Lenses (+ BSB 2e Eye-Tracking Pods + Nose Chassis + Brow/Cheek Balance!)
    face_tm = None
    placed_face_path = manifest.get("placed_face_mesh")
    if placed_face_path and Path(placed_face_path).exists():
        if progress_cb:
            progress_cb(f"Checking face scan clearance vs. {prof['short_name']} lenses & ET pods...", 64)
        face_raw = read_mesh(placed_face_path)
        face_tm = trimesh.Trimesh(vertices=face_raw.vertices, faces=face_raw.faces, process=False)
        fv = np.asarray(face_tm.vertices, dtype=np.float32)

        if opt_L is not None and opt_R is not None:
            sd_L = _signed_distance_aabb(opt_L, fv, pad_mm=12.0)
            sd_R = _signed_distance_aabb(opt_R, fv, pad_mm=12.0)
            sd_opt = np.minimum(sd_L, sd_R)
            min_opt_d = float(np.partition(sd_opt, 2)[2]) if len(sd_opt) >= 5 else float(sd_opt.min())
            _snug_k, _snug_s = resolve_snugness_preset(cfg)
            req_lens_warn = float(_snug_s["lens_clear_mm"]) if _snug_s is not None else 1.0

            if min_opt_d < 0.0:
                sp = conf_dir / "conflict_face_lens.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, sd_opt < 0.5, sp)
                need_mm = max(0.5, -min_opt_d + req_lens_warn + 0.15)
                new_er = _round_up_half(min(er_max, cur_er + need_mm))
                add_check("face_vs_optics", f"Face Scan vs. {prof['short_name']} Lenses", "fail",
                          f"Face / eyelashes penetrate lens barrel by {-min_opt_d:.2f} mm!", f"{min_opt_d:+.2f} mm")
                add_conflict(
                    "face_lens_collision", f"Face / Eyelash Collision with {prof['short_name']} Lenses", "error",
                    ["placed_face", "bsb_optics"], None, min_opt_d,
                    f"Your face scan intersects the {prof['name']} lens housing by {-min_opt_d:.2f} mm.",
                    f"Auto-Fix adjusts Pitch/Position first to preserve FOV, or adds up to ~+{need_mm:.1f} mm Eye Relief to clear >= {req_lens_warn:.1f} mm.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
                )
            elif min_opt_d < (req_lens_warn - 0.05):
                sp = conf_dir / "conflict_face_lens_tight.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, sd_opt < (req_lens_warn + 0.2), sp)
                need_mm = max(0.5, (req_lens_warn + 0.15) - min_opt_d)
                new_er = _round_up_half(min(er_max, cur_er + need_mm))
                add_check("face_vs_optics", f"Face Scan vs. {prof['short_name']} Lenses", "warn",
                          f"Very tight clearance to lens barrel ({min_opt_d:.2f} mm; lashes may brush).", f"{min_opt_d:+.2f} mm")
                add_conflict(
                    "face_lens_tight", f"Tight Eyelash Clearance ({min_opt_d:.1f} mm)", "warning",
                    ["placed_face", "bsb_optics"], None, min_opt_d,
                    f"Closest face surface is {min_opt_d:.2f} mm from the {prof['name']} lens housing.",
                    f"Auto-Fix nudges Pitch/Position or adds ~+{need_mm:.1f} mm Eye Relief for comfortable eyelash clearance.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
                )
            else:
                add_check("face_vs_optics", f"Face Scan vs. {prof['short_name']} Lenses", "pass",
                          f"Clean clearance to {prof['short_name']} lens barrels ({min_opt_d:+.2f} mm).", f"{min_opt_d:+.2f} mm")

        # Face vs. BSB 2e Eye-Tracking Pods!
        if is_2e and et_L is not None and et_R is not None:
            sd_et = np.minimum(
                _signed_distance_aabb(et_L, fv, pad_mm=12.0),
                _signed_distance_aabb(et_R, fv, pad_mm=12.0),
            )
            min_et_d = float(sd_et.min())
            if min_et_d < 0.0:
                sp = conf_dir / "conflict_face_et.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, sd_et < 0.5, sp)
                need_et = max(2.0, -min_et_d + 2.0)
                new_er_et = _round_up_half(min(er_max, cur_er + need_et))
                add_check("face_vs_et2e", "Face / Cheek vs. Beyond 2e Eye-Tracking Pods", "fail",
                          f"Cheek / lower lid hits protruding BSB 2e ET pod by {-min_et_d:.2f} mm!", f"{min_et_d:+.2f} mm")
                add_conflict(
                    "face_et2e_collision", "Cheek / Lid Collision with Beyond 2e Eye-Tracker", "error",
                    ["placed_face", "bsb2e_et"], None, min_et_d,
                    f"Beyond 2e IR eye-tracking pods protrude 5 mm ahead of the lenses (Z=+3.12 mm) and collide with your face scan by {-min_et_d:.2f} mm.",
                    f"Auto-Fix solves minimal Pitch/Position + Eye Relief (up to ~+{need_et:.1f} mm) so your cheekbones clear the ET pods.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er_et:.1f} mm)", patch=dict(eye_relief_mm=new_er_et)),
                )
            elif min_et_d < 1.8:
                sp = conf_dir / "conflict_face_et_tight.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, sd_et < 2.0, sp)
                need_et = max(1.0, 2.0 - min_et_d)
                new_er_et = _round_up_half(min(er_max, cur_er + need_et))
                add_check("face_vs_et2e", "Face / Cheek vs. Beyond 2e Eye-Tracking Pods", "warn",
                          f"Close to BSB 2e ET pod ({min_et_d:.2f} mm; may touch during blinking/smiling).", f"{min_et_d:+.2f} mm")
                add_conflict(
                    "face_et2e_tight", f"Tight Beyond 2e Eye-Tracker Clearance ({min_et_d:.1f} mm)", "warning",
                    ["placed_face", "bsb2e_et"], None, min_et_d,
                    f"Lower eyelid/cheek is {min_et_d:.2f} mm from the Beyond 2e eye-tracking camera housing.",
                    f"Auto-Fix nudges Pitch/Position or adds ~+{need_et:.1f} mm Eye Relief for reliable eye tracking.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er_et:.1f} mm)", patch=dict(eye_relief_mm=new_er_et)),
                )
            else:
                add_check("face_vs_et2e", "Face / Cheek vs. Beyond 2e Eye-Tracking Pods", "pass",
                          f"Cheeks & lower eyelids cleanly clear Beyond 2e ET pods ({min_et_d:+.2f} mm).", f"{min_et_d:+.2f} mm")

        # Face / Nose vs. Hard Chassis Nose Bridge (driven by declarative `nose_chassis` obstacle!)
        obs_all = _load_declarative_obstacles(headset_id, ipd_mm=user_ipd)
        nose_obs = obs_all.get("nose_chassis")
        if nose_obs is not None and nose_obs.get("mesh") is not None:
            shell_tm = nose_obs["mesh"]
            shell_sc = _build_sc(shell_tm)
            min_nose_d, nose_gaps = _bsb_nose_shell_clearance(shell_sc, fv)
            if min_nose_d < 0.0:
                sp = conf_dir / "conflict_face_nose_shell.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, nose_gaps < 0.5, sp)
                need_n = max(1.5, -min_nose_d + 2.0)
                new_er_n = _round_up_half(min(er_max, cur_er + need_n))
                add_check("face_vs_nose_bridge", f"Nose Bridge vs. {prof['short_name']} Shell", "fail",
                          f"Nose collides with {prof['short_name']} hard chassis by {-min_nose_d:.2f} mm!", f"{min_nose_d:+.2f} mm")
                add_conflict(
                    "face_nose_collision", f"Nose Collision with {prof['short_name']} Chassis", "error",
                    ["placed_face", "bsb_chassis"], None, min_nose_d,
                    f"Your nose bridge/wings intersect the {prof['name']} plastic shell by {-min_nose_d:.2f} mm.",
                    f"Auto-Fix solves minimal Pitch/Shift/Eye Relief (up to ~+{need_n:.1f} mm) to clear the chassis nose bridge.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er_n:.1f} mm)", patch=dict(eye_relief_mm=new_er_n)),
                )
            elif min_nose_d < 2.0:
                sp = conf_dir / "conflict_face_nose_tight.stl"
                ok_p, ctr = _export_face_patch_conflict(face_tm, nose_gaps < 2.2, sp)
                need_n = max(1.0, 2.2 - min_nose_d)
                new_er_n = _round_up_half(min(er_max, cur_er + need_n))
                add_check("face_vs_nose_bridge", f"Nose Bridge vs. {prof['short_name']} Shell", "warn",
                          f"Nose sits close to {prof['short_name']} nose bridge ({min_nose_d:+.2f} mm).", f"{min_nose_d:+.2f} mm")
                add_conflict(
                    "face_nose_tight", f"Tight Nose Bridge Clearance ({min_nose_d:.1f} mm)", "warning",
                    ["placed_face", "bsb_chassis"], None, min_nose_d,
                    f"Nose sits only {min_nose_d:.2f} mm from the {prof['name']} hard plastic nose bridge.",
                    f"Auto-Fix adjusts Pitch/Position or adds ~+{need_n:.1f} mm Eye Relief for comfortable nose room.",
                    stl_path=sp if ok_p else None, centroid=ctr,
                    autofix=dict(label=f"Auto-Fix (Eye Relief -> {new_er_n:.1f} mm)", patch=dict(eye_relief_mm=new_er_n)),
                )
            else:
                add_check("face_vs_nose_bridge", f"Nose Bridge vs. {prof['short_name']} Shell", "pass",
                          f"Clean clearance between nose and {prof['short_name']} shell ({min_nose_d:+.2f} mm).", f"{min_nose_d:+.2f} mm")

        # Brow vs. Cheek Cushion Balance Check (exact parity with Steam Frame!)
        from .face_fusion import _eval_brow_cheek_depths
        brow_d, cheek_d, _ = _eval_brow_cheek_depths(fv.astype(np.float64), half_ipd=0.5 * user_ipd, headset=headset_id)
        # Active snugness preset (respects intentional Thin / Ultra-Thin max-FOV targets!)
        snug_key, snug_spec = resolve_snugness_preset(cfg)
        req_brow_warn = min(5.0, float(snug_spec["brow_min_mm"])) if snug_spec is not None else 5.0
        if np.isfinite(brow_d) and np.isfinite(cheek_d):
            b_diff = float(brow_d - cheek_d)
            cur_pitch = float(cfg.get("face_pitch_deg", 0.0))
            if brow_d < req_brow_warn:
                pitch_fix = round(max(-12.0, cur_pitch - 4.0), 1)
                er_fix = _round_up_half(min(er_max, cur_er + max(1.0, 6.5 - brow_d)))
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", "warn",
                          f"Forehead cushion thickness is only {brow_d:.1f} mm (cheeks {cheek_d:.1f} mm).", f"Thin brow ({brow_d:.1f} / {cheek_d:.1f} mm)")
                add_conflict(
                    "thin_forehead", f"Thin Forehead Cushion ({brow_d:.1f} mm vs. {cheek_d:.1f} mm Cheek)",
                    "warning", ["Forehead Cushion", f"{prof['short_name']} Frame"], None, brow_d,
                    f"Forehead cushion depth is only {brow_d:.1f} mm while cheeks are {cheek_d:.1f} mm - likely tilted too far forehead-forward.",
                    "Auto-Fix re-balances Face Pitch toward the optical sweet spot (and adds Eye Relief if needed) for even brow/cheek pressure.",
                    autofix=dict(label=f"Auto-Fix (Pitch -> {pitch_fix:+.1f} deg, ER -> {er_fix:.1f} mm)", patch=dict(face_pitch_deg=pitch_fix, eye_relief_mm=er_fix)),
                )
            elif abs(b_diff) > 9.0:
                delta_p = float(np.clip(b_diff * 0.65, -8.0, 8.0))
                pitch_fix = round(float(np.clip(cur_pitch + delta_p, -12.0, 12.0)), 1)
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", "warn",
                          f"Brow depth ({brow_d:.1f} mm) and cheek depth ({cheek_d:.1f} mm) differ by {abs(b_diff):.1f} mm.", f"Uneven ({brow_d:.1f} / {cheek_d:.1f} mm)")
                add_conflict(
                    "brow_cheek_balance", f"Unbalanced Brow vs. Cheek Thickness ({brow_d:.1f} mm / {cheek_d:.1f} mm)",
                    "warning", ["Forehead Cushion", "Cheek Cushion"], None, abs(b_diff),
                    f"Brow depth ({brow_d:.1f} mm) and cheek depth ({cheek_d:.1f} mm) differ by {abs(b_diff):.1f} mm.",
                    "Auto-Fix balances Face Pitch toward the optical sweet spot for even forehead & cheekbone pressure.",
                    autofix=dict(label=f"Auto-Fix (Balance Pitch -> {pitch_fix:+.1f} deg)", patch=dict(face_pitch_deg=pitch_fix)),
                )
            else:
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", "pass",
                          f"Balanced brow ({brow_d:.1f} mm) and cheek ({cheek_d:.1f} mm) cushion depth.", f"Brow {brow_d:.1f} / Cheek {cheek_d:.1f} mm")

    # 6. 2-Part Silicone Mold Half A vs. Half B overlap check
    if "mold_halfA" in loaded_man and "mold_halfB" in loaded_man:
        ov_mold = float((loaded_man["mold_halfA"] ^ loaded_man["mold_halfB"]).volume())
        add_check(
            "mold_clearance",
            "2-Part Silicone Mold Half A vs. Half B",
            "pass" if ov_mold <= 0.05 else "fail",
            f"Mold half parting overlap: {ov_mold:.3f} mm³.",
            f"{ov_mold:.3f} mm³",
        )

    # 7. Render 3-panel engineering cross-sections (with purple eyes + BSB 2e ET pods!)
    if progress_cb:
        progress_cb("Rendering engineering cross-sections & packaging ZIP bundle...", 86)
    gc.collect()
    pupil_L_hs, pupil_R_hs = None, None
    fp_path = out / "face_placement.json"
    if fp_path.exists():
        try:
            fp_data = json.load(open(fp_path))
            pupil_L_hs = fp_data.get("pupil_L_headset")
            pupil_R_hs = fp_data.get("pupil_R_headset")
        except Exception:
            pass
    title_str = f"{prof['name']} Audit - Mode: {mode} | IPD: {user_ipd:.1f} mm | Conflicts: {len(conflicts)}"
    png_path = _render_cross_sections(
        out, primary_tm, cushion_tm, face_tm, None, opt_L, opt_R,
        title_str, user_ipd_mm=user_ipd, pupil_L_hs=pupil_L_hs, pupil_R_hs=pupil_R_hs,
        lens_label=f"{prof['short_name']} Optics",
        et_mesh=et_all_tm,
        eye_y_mm=float(prof["opt_y"]),
    )

    n_err = sum(1 for c in conflicts if c["severity"] == "error")
    n_warn = sum(1 for c in conflicts if c["severity"] == "warning")
    n_fail = sum(1 for ch in checks if ch["status"] == "fail")
    overall = "fail" if (n_err > 0 or n_fail > 0) else ("warn" if n_warn > 0 else "pass")

    audit_report = dict(
        headset=headset_id,
        headset_name=prof["name"],
        overall_status=overall,
        errors=n_err,
        warnings=n_warn,
        checks=checks,
        conflicts=conflicts,
        cross_sections_png=png_path.name,
        user_ipd_mm=user_ipd,
    )

    # 8. Build 1-click ZIP bundle
    auto_orient = bool(cfg.get("auto_orient_slicer", False))
    n_socks = len(((prof.get("conformal_spec") or {}).get("mount_spec") or {}).get("sockets") or [])
    if prof.get("mount_type") == "magnetic":
        mount_line = (
            f"Mount:              {n_socks or 6}x front Ø{cfg.get('magnet_d', 3.25)}x{cfg.get('magnet_depth', 2.20)} mm magnets"
            + (f" + {n_socks or 6}x rear" if is_spacer else "")
        )
    else:
        mount_line = "Mount:              Rigid snap-in clip carrier (print carrier in PETG / ASA / ABS / PA12)"
    readme_lines = [
        f"{prof['name']} - Generated Custom Facial Interface Bundle",
        "=" * 62,
        f"Headset:            {prof['name']}",
        f"Mode:               {mode}",
        f"Fit Tolerance:      {cfg.get('fit_tolerance', 'standard')} ({cfg.get('fit_tolerance_mm', 0.0):+.2f} mm)",
        f"Mesh Quality:       {cfg.get('mesh_quality', 'standard')}",
        mount_line,
        f"Overall Audit:      {overall.upper()} ({n_err} errors, {n_warn} warnings)",
        "",
        "CAD Attribution:",
        f"  {prof.get('cad_credit', 'Reference geometry derived from official/community headset CAD.')}",
        "",
        "Included Files:",
    ]

    def _orient_bsb_slicer(stl_path: Path, part_key: str) -> bytes:
        import io
        tm_o = trimesh.load(str(stl_path), process=False)
        v = np.asarray(tm_o.vertices, dtype=np.float64).copy()
        if part_key not in ("mold_halfA", "mold_halfB") and prof.get("mount_type") != "clip":
            # Place non-clip interfaces on brow flat datum; keep clip carriers flat on rear shoulder
            # so delicate snap hooks always point straight up off the build plate.
            v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
        v[:, 0] -= 0.5 * (v[:, 0].min() + v[:, 0].max())
        v[:, 1] -= 0.5 * (v[:, 1].min() + v[:, 1].max())
        v[:, 2] -= v[:, 2].min()
        tm_o.vertices = v
        buf = io.BytesIO()
        tm_o.export(buf, file_type="stl")
        return buf.getvalue()

    zip_path = out / "steam_frame_interface_bundle.zip"
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key, pinfo in manifest["parts"].items():
            p = Path(pinfo["path"])
            if p.exists():
                if key in ("ipd_plate_L", "ipd_plate_R"):
                    # IPD plates are already pre-oriented flat on Z=0 with embossed markings facing up!
                    zf.write(str(p), arcname=f"stls/{p.name}")
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³, print-bed flat, embossed {pinfo.get('label', '')})")
                elif auto_orient:
                    zf.writestr(f"stls/{p.name}", _orient_bsb_slicer(p, key))
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³, slicer-oriented)")
                else:
                    zf.write(str(p), arcname=f"stls/{p.name}")
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³)")
        if ipd_meta and ipd_meta.get("readme_file"):
            readme_ipd = out / ipd_meta["readme_file"]
            if readme_ipd.exists():
                zf.write(str(readme_ipd), arcname=readme_ipd.name)
                readme_lines.append(f"  - {readme_ipd.name} (BSB 1 IPD plate printing, install & SteamVR lighthouse_console guide)")
        if (out / "config.json").exists():
            zf.write(str(out / "config.json"), arcname="config.json")
        zf.write(str(png_path), arcname=png_path.name)
        if placed_face_path and Path(placed_face_path).exists():
            zf.write(str(placed_face_path), arcname="face_scan.ply")
            readme_lines.append("  - face_scan.ply (your metric 3D face scan in mm; keep or re-upload later without re-scanning)")
        if prof.get("mount_type") == "clip":
            c_mt = str(cfg.get("cushion_mount_type", "magnets")).lower()
            c_md = float(cfg.get("cushion_magnet_d", 5.30))
            c_mdep = float(cfg.get("cushion_magnet_depth", 3.20))
            attach_line = (
                f"  3. Cushion Mount:  Normal-aligned Ø{c_md:.2f}x{c_mdep:.2f} mm N52 disc magnets (check matching polarity before gluing!)"
                if c_mt == "magnets"
                else "  3. Cushion Mount:  Integrated retention pegs (press-fit TPU/silicone cushion onto rigid carrier pegs)."
            )
            readme_lines.extend([
                "",
                f"RECOMMENDED {prof['name'].upper()} SLICING & ASSEMBLY:",
                "  1. Test Ring First: Print *_clip_test_ring.stl (~20 min, flat on bed, no supports) to confirm snap-hook fit.",
                "  2. Rigid Carrier:  Print in PETG, ASA, ABS, or PLA+ with ARACHNE walls, 0.16 mm layer height,",
                "                     3 perimeters, 15% gyroid infill, clips facing UP (+Z) with Tree supports (buildplate only).",
                attach_line,
                "  4. Soft Cushion:   Print in foaming/soft TPU (85A-95A, 2 perimeters, 8-12% gyroid) or cast Shore 00-30/10A",
                "                     skin-safe silicone in the 2-part ASA mold; use Shoe Goo / E6000 in soft magnet pockets.",
            ])
        elif prof.get("family") == "bsb":
            readme_lines.extend([
                "",
                "RECOMMENDED BIGSCREEN BEYOND SLICING & ASSEMBLY:",
                "  1. 1-Piece TPU:    Foaming TPU (e.g. ColorFabb VarioShore TPU at 215-225 C, 5-10% gyroid infill)",
                "                     or soft 85A TPU with 2 perimeters and 8-12% gyroid infill for plush skin comfort.",
                "  2. Magnets:        6x 3x2 mm N52 neodymium magnets (check polarity against your headset before gluing!).",
                "                     Note: the 4 outer magnets mate to headset magnets; the 2 upper inner brow magnets",
                "                     attract to the 2 steel T6 frame screws near the nose bridge.",
                "  3. Adhesive:       Use flexible adhesive (Shoe Goo / E6000) in TPU pockets so magnets never pop out.",
                "  4. Wall Generator: ARACHNE with 0.16 mm or finer layer height + Tree/Organic supports.",
            ])
        else:
            readme_lines.extend([
                "",
                f"RECOMMENDED {prof['name'].upper()} SLICING & ASSEMBLY:",
                "  1. Wall Generator: ARACHNE with 0.16 mm or finer layer height + Tree/Organic supports.",
                "  2. Soft Cushion:   Foaming TPU or soft 85A-95A TPU (2 perimeters, 8-12% gyroid infill).",
                "  3. Magnets:        Verify polarity against your headset before press-fitting/gluing.",
            ])
        zf.writestr("README_BUILD.txt", "\n".join(readme_lines) + "\n")
        audit_report["zip_bundle"] = zip_path.name
        zf.writestr("audit_report.json", json.dumps(audit_report, indent=2))

    with open(out / "audit_report.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    if progress_cb:
        progress_cb(f"{prof['name']} audit & ZIP complete!", 100)
    return audit_report


_audit_and_package_bsb = _audit_and_package_conformal


def audit_and_package(out_dir: str | Path, manifest: dict,
                      valve_cad_override: str | Path | None = None,
                      progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Run full real-geometry audit, export 3D collision conflict STLs, render slices & pack ZIP."""
    out = Path(out_dir)
    cfg = manifest["config"]
    if is_conformal_headset(cfg.get("headset")):
        return _audit_and_package_conformal(out, manifest, progress_cb=progress_cb)
    conf_dir = out / "conflicts"
    conf_dir.mkdir(parents=True, exist_ok=True)
    vc = resolve_valve_cad(valve_cad_override)
    mode = cfg["mode"]
    is_spacer = mode == "stock_spacer"
    is_velcro_spacer = is_spacer and str(cfg.get("spacer_rear_mount", "magnets")).lower() == "velcro"
    is_velcro_carrier = (not is_spacer) and mode == "custom_face" and str(cfg.get("cushion_mount_type", "pegs")).lower() == "velcro"
    dz = float(cfg["spacer_dz_mm"]) if is_spacer else 0.0
    user_ipd = float(cfg.get("ipd_mm", 64.0))

    if progress_cb:
        progress_cb("Running watertight manifold & topology checks...", 15)

    checks = []
    conflicts = []

    def add_check(cid: str, label: str, value: str, status: str, detail: dict | None = None):
        entry = dict(id=cid, label=label, value=value, status=status)  # "pass" | "warn" | "fail"
        if detail:
            entry["detail"] = detail
        checks.append(entry)

    def add_conflict(cid: str, title: str, severity: str, parts: list[str],
                     volume_mm3: float | None, min_clearance_mm: float | None,
                     description: str, fix_hint: str,
                     man: mf.Manifold | None = None,
                     face_patch: tuple[trimesh.Trimesh, np.ndarray] | None = None,
                     autofix: dict | None = None):
        stl_rel = None
        center = [0.0, 0.0, 0.0]
        stl_path = conf_dir / f"conflict_{cid}.stl"
        if man is not None:
            ok, center = _export_conflict_manifold(man, stl_path)
            if ok:
                stl_rel = f"conflicts/{stl_path.name}"
        elif face_patch is not None:
            ok, center = _export_face_patch_conflict(face_patch[0], face_patch[1], stl_path)
            if ok:
                stl_rel = f"conflicts/{stl_path.name}"
        conflicts.append(dict(
            id=cid,
            title=title,
            severity=severity,  # "error" | "warning"
            parts=parts,
            volume_mm3=round(float(volume_mm3), 3) if volume_mm3 is not None else None,
            min_clearance_mm=round(float(min_clearance_mm), 2) if min_clearance_mm is not None else None,
            description=description,
            fix_hint=fix_hint,
            autofix=autofix,
            stl_file=stl_rel,
            center=center,
        ))

    def _round_up_half(v: float) -> float:
        return round(math.ceil(v * 2.0) / 2.0, 1)

    # 1. Load generated meshes & check watertight 1-shell 2-manifold topology
    # Reuse Manifold3D topology verification already recorded by export_verified_stl() to avoid
    # heavy trimesh.load(process=True) + tm.split() + edges_sorted RAM spikes (~100 MB on mobile WASM!).
    loaded_tms: dict[str, trimesh.Trimesh] = {}
    for key, pinfo in manifest["parts"].items():
        p = Path(pinfo["path"])
        if not p.exists():
            continue
        tm = trimesh.load(str(p), process=False)
        loaded_tms[key] = tm
        if "watertight" in pinfo and "shells" in pinfo and "non_manifold_edges" in pinfo:
            sh = int(pinfo["shells"])
            nm = int(pinfo["non_manifold_edges"])
            wt = bool(pinfo["watertight"])
            vol_cm3 = float(pinfo.get("volume_cm3", 0.0))
        else:
            tm_p = trimesh.load(str(p), process=True)
            sh = len(tm_p.split(only_watertight=False, repair=False))
            _, cnts = np.unique(tm_p.edges_sorted, axis=0, return_counts=True)
            nm = int((cnts != 2).sum())
            wt = bool(tm_p.is_watertight)
            vol_cm3 = float(tm_p.volume) / 1000.0
            del tm_p
        ok = bool(wt and sh == 1 and nm == 0)
        add_check(
            f"manifold_{key}", f"Manifold: {p.name}",
            f"{vol_cm3:.2f} cm³ ({sh} shell, {nm} nm-edges)",
            "pass" if ok else "fail",
        )

    primary_key = next((k for k in ("gasket_1piece_tpu", "spacer_fdm", "spacer_mjf", "carrier_fdm", "carrier_mjf") if k in loaded_tms), None)
    assert primary_key is not None, "No primary carrier/spacer/gasket STL found!"
    primary_tm = loaded_tms[primary_key]
    m_primary = to_manifold(primary_tm)
    cushion_tm = loaded_tms.get("cushion_silicone")
    m_cushion = to_manifold(cushion_tm) if cushion_tm is not None else None

    # Reuse cached Valve reference parts (avoids re-loading SG08 & splitting SG07 a second time!)
    _, sg8, sg7, mags = _get_cached_valve_base(valve_cad_override)
    prox_tm = trimesh.load(str(vc["core"] / "PROX_WINDOW__01.stl"), process=False)
    m_prox = to_manifold(prox_tm)

    # Load placed face scan if present
    face_tm = None
    if manifest.get("placed_face_mesh") and Path(manifest["placed_face_mesh"]).exists():
        f_m = read_mesh(manifest["placed_face_mesh"])
        face_tm = trimesh.Trimesh(f_m.vertices, f_m.faces, process=False)

    # Combined generated assembly manifold (for optical/chassis collision checks)
    assy_list = [m_primary]
    if m_cushion is not None:
        assy_list.append(m_cushion)
    m_assy = mf.Manifold.batch_boolean(assy_list, mf.OpType.Add)

    # 2. Valve Optics & AMVR v1 Rx Inserts IPD Check
    # Custom face modes audit at the user's exact IPD; generic/spacer modes sweep 58–72 mm!
    if progress_cb:
        progress_cb("Checking Valve optics & clearance at target IPD...", 35)
    is_custom_mode = mode in ("custom_face", "custom_1piece_tpu")
    check_amvr = bool(cfg.get("enable_amvr_clearance", False))
    ipds_to_check = [round(user_ipd, 1)] if is_custom_mode else sorted(set([round(user_ipd, 1), 58.0, 64.0, 72.0]))
    lens_user_L, amvr_user_L, ets1_user_L, _, _ = shift_lens_assembly(user_ipd, vc["core"])
    lens_user_R = lens_user_L.copy(); lens_user_R.vertices[:, 0] *= -1.0; lens_user_R.faces = lens_user_R.faces[:, [0, 2, 1]]
    ets1_user_R = ets1_user_L.copy(); ets1_user_R.vertices[:, 0] *= -1.0; ets1_user_R.faces = ets1_user_R.faces[:, [0, 2, 1]]
    amvr_user_R = amvr_user_L.copy(); amvr_user_R.vertices[:, 0] *= -1.0; amvr_user_R.faces = amvr_user_R.faces[:, [0, 2, 1]]

    m_sg8_ref = to_manifold(sg8)
    m_assy_delta = m_assy - m_sg8_ref

    worst_bare_ov, worst_bare_ipd, worst_bare_man = 0.0, user_ipd, None
    worst_amvr_ov, worst_amvr_ipd, worst_amvr_man = 0.0, user_ipd, None
    ipd_summary = {}

    for ipd in ipds_to_check:
        l_L, a_L, e1_L, e2_L, sk_L = shift_lens_assembly(ipd, vc["core"])
        opt_parts = []
        for pt in (l_L, e1_L, e2_L, sk_L):
            mp_L = to_manifold(pt)
            opt_parts.extend([mp_L, mirror_x_manifold(mp_L)])
        m_opt = mf.Manifold.batch_boolean(opt_parts, mf.OpType.Add)
        ov_b_m = m_assy_delta ^ m_opt
        ov_b = float(ov_b_m.volume())
        if ov_b > worst_bare_ov:
            worst_bare_ov, worst_bare_ipd, worst_bare_man = ov_b, ipd, ov_b_m

        ov_a = 0.0
        if check_amvr:
            ma_L = to_manifold(a_L)
            m_amvr = ma_L + mirror_x_manifold(ma_L)
            ov_a_m = m_assy_delta ^ m_amvr
            ov_a = float(ov_a_m.volume())
            if ov_a > worst_amvr_ov:
                worst_amvr_ov, worst_amvr_ipd, worst_amvr_man = ov_a, ipd, ov_a_m
        ipd_summary[f"{ipd:.1f}mm"] = dict(bare_clash_mm3=round(ov_b, 3), amvr_clash_mm3=round(ov_a, 3))

    ipd_lbl = f"@ {user_ipd:.1f} mm IPD" if is_custom_mode else "(58–72 mm IPD)"
    add_check(
        "valve_optics_ipd", f"Valve Bare Optics {ipd_lbl}",
        f"max clash = {worst_bare_ov:.3f} mm³",
        "pass" if worst_bare_ov < 0.05 else "fail",
        ipd_summary,
    )
    if worst_bare_ov >= 0.05 and worst_bare_man is not None:
        fix_patch = (
            dict(spacer_dz_mm=_round_up_half(min(16.0, dz + 1.5)))
            if is_spacer
            else dict(flare_in_mm=0.0, eye_relief_mm=_round_up_half(min(25.0, float(cfg["eye_relief_mm"]) + 2.0)))
        )
        add_conflict(
            "valve_optics", f"Interface Clashes with Valve Optics (@ IPD {worst_bare_ipd:.1f} mm)",
            "error", [primary_key, "Valve ETS Optics"], worst_bare_ov, 0.0,
            f"Generated interface overlaps Valve lens barrel/skirt by {worst_bare_ov:.2f} mm³ at IPD {worst_bare_ipd:.1f} mm.",
            "Increase Eye Relief or reduce Inner Flare.",
            man=worst_bare_man,
            autofix=dict(label="Auto-Fix Optics Clearance", patch=fix_patch),
        )

    if check_amvr:
        add_check(
            "amvr_rx_ipd", f"AMVR v1 Rx Inserts {ipd_lbl}",
            f"max clash = {worst_amvr_ov:.3f} mm³",
            "pass" if worst_amvr_ov < 0.05 else "warn",
            ipd_summary,
        )
        if worst_amvr_ov >= 0.05 and worst_amvr_man is not None:
            if is_spacer:
                amvr_patch = dict(spacer_dz_mm=_round_up_half(min(16.0, max(dz + 1.0, 8.5))))
                amvr_lbl = f"Auto-Fix (ΔZ→{amvr_patch['spacer_dz_mm']}mm)"
            else:
                amvr_patch = dict(enable_amvr_clearance=True)
                amvr_lbl = "Auto-Fix (Carve AMVR Rx Relief)"
            add_conflict(
                "amvr_rx_inserts", f"Overlap with AMVR v1 Prescription Inserts (@ IPD {worst_amvr_ipd:.1f} mm)",
                "warning", [primary_key, "AMVR v1 Rx Inserts"], worst_amvr_ov, 0.0,
                f"Interface overlaps AMVR v1 Rx insert rim by {worst_amvr_ov:.2f} mm³ at IPD {worst_amvr_ipd:.1f} mm.",
                "Auto-Fix carves exact +0.65 mm AMVR Rx relief around your lenses.",
                man=worst_amvr_man,
                autofix=dict(label=amvr_lbl, patch=amvr_patch),
            )

    # 3. Proximity Sensor check
    ov_prox_m = m_assy ^ m_prox
    ov_prox = float(ov_prox_m.volume())
    add_check("prox_sensor", "Center Proximity Sensor (PROX_WINDOW)", f"{ov_prox:.3f} mm³", "pass" if ov_prox < 0.05 else "fail")
    if ov_prox >= 0.05:
        add_conflict(
            "prox_window", "Overlap with Center Proximity Sensor",
            "error", [primary_key, "PROX_WINDOW__01"], ov_prox, 0.0,
            f"Inner brow wall intrudes into Valve proximity sensor window by {ov_prox:.2f} mm³.",
            "Reduce Inner Flare or increase Eye Relief so the center brow stays clear of the proximity sensor.",
            man=ov_prox_m,
            autofix=dict(label="Auto-Fix (Inner Flare→0, +2mm Relief)", patch=dict(flare_in_mm=0.0, eye_relief_mm=_round_up_half(min(25.0, float(cfg["eye_relief_mm"]) + 2.0)))),
        )

    # 4. Placed Face Scan vs. Valve Lenses and AMVR Rx Inserts
    if face_tm is not None:
        if progress_cb:
            progress_cb("Checking placed face scan clearances against lenses...", 50)
        fv = np.asarray(face_tm.vertices, dtype=np.float32)

        # Face vs Bare Valve Lenses + Nasal Eye-Tracking Modules (at user IPD)
        # Evaluate each lens barrel & eye-tracking module separately and take np.minimum
        # (never concatenate overlapping shells - avoids winding-number sign artifacts in Open3D/BVH!)
        # Separate actual pancake lenses from curved nasal eye-tracking skirts so users
        # see whether a warning is real lens glass vs. an inner eye-tracker corner!
        sd_glass = np.minimum.reduce([
            _signed_distance_aabb(m_part, fv, pad_mm=12.0)
            for m_part in (lens_user_L, lens_user_R)
        ])
        sd_ets = np.minimum.reduce([
            _signed_distance_aabb(m_part, fv, pad_mm=12.0)
            for m_part in (ets1_user_L, ets1_user_R)
        ])
        sd_lens = np.minimum(sd_glass, sd_ets)
        def _robust_min(arr: np.ndarray) -> float:
            if arr.size >= 5:
                return float(np.partition(arr, 2)[2])
            return float(arr.min())
        min_d_glass = _robust_min(sd_glass)
        min_d_ets = _robust_min(sd_ets)
        min_d_lens = min(min_d_glass, min_d_ets)
        hit_part_lbl = "Valve Lenses" if min_d_glass <= min_d_ets else "Eye-Tracking Pod"
        cur_er = float(cfg["eye_relief_mm"])
        # Active snugness preset (respects intentional Thin / Ultra-Thin max-FOV targets!)
        snug_key, snug_spec = resolve_snugness_preset(cfg)
        req_lens_warn = float(snug_spec["lens_clear_mm"]) if snug_spec is not None else 1.0
        req_brow_warn = float(snug_spec["brow_min_mm"]) if snug_spec is not None else 8.5
        preset_lbl = f" - {snug_spec['label']}" if (snug_spec is not None and snug_key != "standard") else ""

        if min_d_lens < 0.0:
            need_mm = _round_up_half(max(0.5, abs(min_d_lens) + req_lens_warn + 0.15))
            new_er = _round_up_half(min(25.0, cur_er + need_mm))
            add_check("face_vs_lenses", f"Face vs. {hit_part_lbl} (@ IPD {user_ipd:.1f} mm)", f"COLLISION ({min_d_lens:.2f} mm)", "fail")
            add_conflict(
                "face_vs_lenses", f"Face Collides with {hit_part_lbl} ({min_d_lens:.2f} mm)",
                "error", ["Fused Face Scan", hit_part_lbl], None, min_d_lens,
                f"Your face scan penetrates the {hit_part_lbl} by {abs(min_d_lens):.2f} mm at IPD {user_ipd:.1f} mm!",
                f"Auto-Fix will adjust Pitch/Position first to save FOV, or add up to ~+{need_mm:.1f} mm Eye Relief to clear ≥ {req_lens_warn:.1f} mm.",
                face_patch=(face_tm, sd_lens < 0.15),
                autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
            )
        elif min_d_lens < req_lens_warn:
            short_mm = max(0.01, req_lens_warn - min_d_lens)
            need_mm = _round_up_half(max(0.5, req_lens_warn + 0.15 - min_d_lens))
            new_er = _round_up_half(min(25.0, cur_er + need_mm))
            add_check("face_vs_lenses", f"Face vs. {hit_part_lbl} (@ IPD {user_ipd:.1f} mm)", f"Tight ({min_d_lens:.2f} mm{preset_lbl})", "warn")
            add_conflict(
                "face_vs_lenses_tight", f"Close to {hit_part_lbl} ({min_d_lens:.2f} mm)",
                "warning", ["Fused Face Scan", hit_part_lbl], None, min_d_lens,
                f"Closest region on your face is {min_d_lens:.2f} mm from the {hit_part_lbl} (< {req_lens_warn:.1f} mm target margin{preset_lbl}).",
                f"Only {short_mm:.2f} mm shy of {req_lens_warn:.1f} mm - Auto-Fix will nudge Pitch/Position or add ~+{need_mm:.1f} mm Eye Relief while preserving FOV.",
                face_patch=(face_tm, sd_lens < req_lens_warn),
                autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er:.1f} mm)", patch=dict(eye_relief_mm=new_er)),
            )
        else:
            add_check("face_vs_lenses", f"Face vs. Valve Lenses (@ IPD {user_ipd:.1f} mm)", f"{min_d_lens:.2f} mm clear{preset_lbl}", "pass")

        # Brow vs. Cheek Ergonomic Balance & Forehead Cushion Thickness Check
        m_metrics = manifest.get("metrics") or {}
        brow_d = m_metrics.get("brow_depth_mm")
        cheek_d = m_metrics.get("cheek_depth_mm")
        if brow_d is not None and cheek_d is not None:
            brow_d = float(brow_d)
            cheek_d = float(cheek_d)
            b_diff = brow_d - cheek_d
            cur_pitch = float(cfg.get("face_pitch_deg", 0.0))
            if brow_d < req_brow_warn:
                pitch_fix = round(max(-12.0, cur_pitch - 4.0), 1)
                er_fix = _round_up_half(min(25.0, cur_er + max(1.0, (req_brow_warn + 1.5) - brow_d)))
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Thin brow ({brow_d:.1f} / {cheek_d:.1f} mm)", "warn")
                add_conflict(
                    "thin_forehead", f"Thin Forehead Cushion ({brow_d:.1f} mm vs. {cheek_d:.1f} mm Cheek)",
                    "warning", ["Forehead Cushion", "SG08 Mounting Plate"], None, brow_d,
                    f"Forehead cushion thickness is only {brow_d:.1f} mm while cheeks are {cheek_d:.1f} mm - likely tilted too far forehead-forward.",
                    "Auto-Fix will re-balance Face Pitch toward the optical sweet spot (and add Eye Relief if needed) for even brow/cheek pressure.",
                    autofix=dict(label=f"Auto-Fix (Pitch → {pitch_fix:+.1f}°, ER → {er_fix:.1f} mm)", patch=dict(face_pitch_deg=pitch_fix, eye_relief_mm=er_fix)),
                )
            elif abs(b_diff) > 9.0:
                # Positive b_diff = thick brow / thin cheek -> pitch forward (+); negative = thin brow / thick cheek -> pitch back (-)
                delta_p = float(np.clip(b_diff * 0.65, -8.0, 8.0))
                pitch_fix = round(float(np.clip(cur_pitch + delta_p, -12.0, 12.0)), 1)
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Uneven ({brow_d:.1f} / {cheek_d:.1f} mm)", "warn")
                add_conflict(
                    "brow_cheek_balance", f"Unbalanced Brow vs. Cheek Thickness ({brow_d:.1f} mm / {cheek_d:.1f} mm)",
                    "warning", ["Forehead Cushion", "Cheek Cushion"], None, abs(b_diff),
                    f"Brow depth ({brow_d:.1f} mm) and cheek depth ({cheek_d:.1f} mm) differ by {abs(b_diff):.1f} mm.",
                    "Reset Face Pitch toward 0.0° (Auto Sweet Spot) or click Auto-Fix to balance forehead & cheekbone pressure.",
                    autofix=dict(label=f"Auto-Fix (Balance Pitch → {pitch_fix:+.1f}°)", patch=dict(face_pitch_deg=pitch_fix)),
                )
            else:
                add_check("brow_cheek_balance", "Brow vs. Cheek Cushion Balance", f"Brow {brow_d:.1f} / Cheek {cheek_d:.1f} mm", "pass")

        # Heavy Hairline / Temple Hair Warning (advisory - recommends pulling hair back for cleaner rescan)
        if m_metrics.get("hair_coverage_pct") is not None:
            hair_pct = float(m_metrics.get("hair_coverage_pct") or 0.0)
            bilat_pct = float(m_metrics.get("bilateral_hair_pct") or 0.0)
            core_pct = float(m_metrics.get("core_hair_pct") or 0.0)
            if bool(m_metrics.get("hair_warning", False)):
                guard_on = bool(cfg.get("hairline_guard", True))
                detail = (
                    f"Detected hair across ~{hair_pct:.0f}% of the upper brow/temple contact rim"
                    + (f" ({bilat_pct:.0f}% on both sides simultaneously)" if bilat_pct >= 12.0 else "")
                    + (f" and {core_pct:.0f}% of the inner forehead contact band" if core_pct >= 12.0 else "")
                    + "."
                )
                suggestion = (
                    "The Hairline Guard is smoothing over it, but if possible, consider submitting another scan with your hair pulled back (headband or hair tie) for the cleanest forehead & temple fit."
                    if guard_on else
                    "Hairline Guard is currently OFF - turn it ON, or submit another scan with your hair pulled back (headband or hair tie) for the cleanest fit."
                )
                add_check("hair_coverage", "Forehead / Temple Hair Check", f"Heavy hair (~{hair_pct:.0f}%)", "warn")
                add_conflict(
                    "heavy_hair", f"Heavy Hair Detected on Brow / Temples (~{hair_pct:.0f}%)",
                    "warning", ["Face Scan Hairline", "Forehead / Temple Rim"], None, hair_pct,
                    detail, suggestion,
                )
            else:
                add_check("hair_coverage", "Forehead / Temple Hair Check", "Clean" if hair_pct < 6.0 else f"Minor (~{hair_pct:.0f}%, guarded)", "pass")

        # Face vs AMVR Rx Inserts (only audited when AMVR Prescription Inserts checkbox is enabled!)
        if cfg.get("enable_amvr_clearance", False):
            amvr_both = trimesh.util.concatenate([amvr_user_L, amvr_user_R])
            sd_amvr = _signed_distance_aabb(amvr_both, fv, pad_mm=12.0)
            min_d_amvr = float(sd_amvr.min())
            add_check(
                "face_vs_amvr", f"Face vs. AMVR Rx Inserts (@ IPD {user_ipd:.1f} mm)",
                f"{min_d_amvr:.2f} mm" + (" (overlap)" if min_d_amvr < 0 else " clear"),
                "pass" if min_d_amvr >= 1.5 else "warn",
            )
            if min_d_amvr < 0.0:
                need_a = _round_up_half(max(0.5, abs(min_d_amvr) + 1.55))
                new_er_a = _round_up_half(min(25.0, cur_er + need_a))
                add_conflict(
                    "face_vs_amvr", f"Face Intersects AMVR v1 Rx Insert Zone ({min_d_amvr:.2f} mm)",
                    "warning", ["Fused Face Scan", "AMVR v1 Rx Inserts"], None, min_d_amvr,
                    f"Your face overlaps the AMVR prescription lens insert zone by {abs(min_d_amvr):.2f} mm.",
                    f"Auto-Fix solves minimal Pitch/Position + Eye Relief (up to ~+{need_a:.1f} mm) to clear your AMVR v1 Rx inserts.",
                    face_patch=(face_tm, sd_amvr < 0.15),
                    autofix=dict(label=f"Auto-Fix (Eye Relief → {new_er_a:.1f} mm)", patch=dict(eye_relief_mm=new_er_a)),
                )

    # 5. Spacer-specific Straight-Pull Stock Interface & Magnet Separation Audit (or Velcro pad check)
    if is_velcro_spacer:
        add_check(
            "spacer_velcro_face",
            "3rd-Party Velcro Landing Face",
            "Solid flat rear pad face (6x front magnets, 0 rear pockets)",
            "pass",
        )
    elif is_spacer:
        if progress_cb:
            progress_cb("Checking straight-pull stock interface fit & magnet separation...", 74)
        mag_cyls = []
        for m in mags.values():
            mc = np.asarray(m["center"], float)
            ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
            cyl = mf.Manifold.cylinder(m["t"], m["d"] / 2.0, m["d"] / 2.0, 40, center=True)
            mag_cyls.append(orient(cyl, mc, ma))
        stock_assy_0 = to_manifold(sg8) + to_manifold(sg7) + mf.Manifold.batch_boolean(mag_cyls, mf.OpType.Add)
        worst_pull, worst_pull_m = 0.0, None
        for extra_z in (0.0, 1.5, 4.0, 8.0):
            ov_st = m_primary ^ stock_assy_0.translate([0.0, 0.0, -(dz + extra_z)])
            if ov_st.volume() > worst_pull:
                worst_pull, worst_pull_m = float(ov_st.volume()), ov_st
        add_check("spacer_stock_pull", "Stock Interface Straight-Pull (-Z) Fit", f"max clash = {worst_pull:.3f} mm³", "pass" if worst_pull < 0.05 else "fail")
        if worst_pull >= 0.05 and worst_pull_m is not None:
            add_conflict(
                "spacer_stock_pull", "Spacer Obstructs Unmodified Stock Facial Interface",
                "error", [primary_key, "Valve Stock Interface"], worst_pull, 0.0,
                f"Stock facial interface collides during straight -Z insertion by {worst_pull:.2f} mm³.",
                "Increase Spacer Thickness or Receiver Slip Clearance.",
                man=worst_pull_m,
            )

        # Front vs rear magnet overlap check
        mag_cross_ov = 0.0
        mag_cross_mans = []
        tf_m = max(float(cfg["magnet_depth"]) - 0.2, 0.8)
        tr_m = max(float(cfg["rear_magnet_depth"]) - 0.2, 0.8)
        for m in mags.values():
            mc = np.asarray(m["center"], float)
            ma = np.asarray(m["axis"], float); ma /= np.linalg.norm(ma)
            cc = np.asarray(m["chassis_center"], float)
            mface = mc + ma * (m["t"] / 2.0)
            cface_sh = cc - np.array([0.0, 0.0, dz]) - ma * (m["chassis_t"] / 2.0)
            mf_disc = orient(mf.Manifold.cylinder(tf_m, cfg["magnet_d"] / 2.0 - 0.1, cfg["magnet_d"] / 2.0 - 0.1, 40).translate([0, 0, -(tf_m + 0.1)]), mface, ma)
            mr_disc = orient(mf.Manifold.cylinder(tr_m, cfg["rear_magnet_d"] / 2.0 - 0.1, cfg["rear_magnet_d"] / 2.0 - 0.1, 40).translate([0, 0, 0.1]), cface_sh, ma)
            ov_m = mf_disc ^ mr_disc
            if ov_m.volume() > 0.01:
                mag_cross_ov += float(ov_m.volume())
                mag_cross_mans.append(ov_m)
        add_check(
            "spacer_magnet_sep",
            "Front vs. Rear Magnet Pocket Separation",
            "separate pockets" if mag_cross_ov < 0.01 else "through-slot stack",
            "pass" if mag_cross_ov < 0.01 else "warn",
        )
        if mag_cross_ov >= 0.01 and mag_cross_mans:
            new_dz = _round_up_half(max(dz + 1.5, 6.0))
            add_conflict(
                "magnet_pocket_breach", "Through-Slot Magnets (Stackable)",
                "warning", ["Front Magnets", "Rear Magnets"], mag_cross_ov, 0.0,
                "Front and rear magnet pockets merge through this thin spacer - stack magnets through the same slot instead of using separate front and back pockets.",
                "Totally fine if stacking magnets in one slot; or increase Spacer Depth / use slim Ø5×2 mm magnets for separate pockets.",
                man=mf.Manifold.batch_boolean(mag_cross_mans, mf.OpType.Add),
                autofix=dict(label=f"Separate Pockets (ΔZ→{new_dz:.1f}mm, Ø5×2)", patch=dict(spacer_dz_mm=new_dz, magnet_preset="5x2", magnet_d=5.30, magnet_depth=2.20)),
            )

    if is_velcro_carrier:
        is_3p = bool(cfg.get("velcro_third_party_cushion", False))
        add_check(
            "carrier_velcro_face",
            "Face-Contoured Velcro Carrier" if is_3p else "Velcro-Mount 2-Piece Interface",
            (
                f"Smooth rear Velcro face (0 pegs/pockets, {float(cfg.get('cushion_target_mm', 10.0)):.1f} mm 3rd-party pad allowance)"
                if is_3p
                else "Smooth mating Velcro faces on carrier & custom cushion (0 pegs/pockets)"
            ),
            "pass",
        )

    # 8. Optional 2-part Mold check
    if manifest.get("mold"):
        ov_ab = float(manifest["mold"]["overlap_ab_mm3"])
        add_check("mold_half_ab", "2-Part ASA Mold Half A vs. Half B", f"{ov_ab:.4f} mm³", "pass" if ov_ab < 0.05 else "fail")

    # 9. Optional Full 209-Part Valve CAD Delta Check (if full Valve CAD is present!)
    if vc["full_cad_dir"] is not None:
        if progress_cb:
            progress_cb("Running full Valve chassis CAD collision audit...", 82)
        m_sg8_ref = _get_cached_sg8_manifold(sg8)
        m_delta = m_primary - m_sg8_ref
        if m_cushion is not None:
            m_delta = m_delta + m_cushion
        chassis_clashes = []
        chassis_ov_total = 0.0
        cad_key = str(vc["full_cad_dir"])
        part_index = _VALVE_CHASSIS_CACHE.get(cad_key)
        if part_index is None:
            part_index = []
            for sub in ("core", "head_strap"):
                for p_str in sorted(glob.glob(str(vc["full_cad_dir"] / sub / "*.stl"))):
                    fn = os.path.basename(p_str)
                    if (
                        fn in ("SOFT_GOODS__07.stl", "SOFT_GOODS__08.stl")
                        or fn.startswith("MAGNETS__")
                        or fn.startswith("ETS")
                        or fn.startswith("DISP_COVERS")
                        or fn == "PROX_WINDOW__01.stl"
                    ):
                        continue
                    part_tm = trimesh.load(p_str, process=True)
                    part_index.append((fn, np.asarray(part_tm.bounds, dtype=np.float64), p_str))
            _VALVE_CHASSIS_CACHE[cad_key] = part_index

        pb0 = primary_tm.bounds[0] - 5.0
        pb1 = primary_tm.bounds[1] + 5.0
        for fn, bnd, p_str in part_index:
            # Removable soft-silicone Valve nose light blockers (NG__01 / NG__02) flex freely;
            # exclude from rigid chassis collision audit so users can visually judge soft flap overlap.
            if fn in ("NG__01.stl", "NG__02.stl"):
                continue
            # Fast cached AABB reject (zero disk I/O on repeat audits!)
            if (bnd[1] < pb0).any() or (bnd[0] > pb1).any():
                continue
            m_part = _VALVE_CHASSIS_MANIFOLD_CACHE.get(p_str)
            if m_part is None:
                m_part = to_manifold(trimesh.load(p_str, process=True))
                _VALVE_CHASSIS_MANIFOLD_CACHE[p_str] = m_part
            ov_p = m_delta ^ m_part
            vol = float(ov_p.volume())
            if vol > 0.25:
                chassis_ov_total += vol
                chassis_clashes.append((fn, vol, ov_p))
        add_check(
            "full_valve_chassis", "Full Valve Steam Frame Chassis CAD",
            f"{len(chassis_clashes)} clashes ({chassis_ov_total:.2f} mm³)",
            "pass" if len(chassis_clashes) == 0 else "fail",
            dict(clashes=[dict(part=c[0], volume_mm3=round(c[1], 2)) for c in chassis_clashes]),
        )
        if chassis_clashes:
            add_conflict(
                "valve_chassis", f"Valve Chassis Collision ({', '.join(c[0] for c in chassis_clashes[:3])})",
                "error", [primary_key] + [c[0] for c in chassis_clashes[:3]],
                chassis_ov_total, 0.0,
                f"Generated interface collides with Valve chassis parts ({chassis_ov_total:.2f} mm³).",
                "Reduce Outer Flare or adjust brow/temple geometry so the interface stays within Valve's chassis envelope.",
                man=mf.Manifold.batch_boolean([c[2] for c in chassis_clashes], mf.OpType.Add),
            )

    # 10. Render 2D engineering cross-section PNG
    if progress_cb:
        progress_cb("Rendering engineering cross-sections & packaging ZIP bundle...", 90)
    gc.collect()
    title_str = f"Steam Frame Generator Audit - Mode: {mode} | IPD: {user_ipd:.1f} mm | Conflicts: {len(conflicts)}"
    lens_ets_L = trimesh.util.concatenate([lens_user_L, ets1_user_L])
    lens_ets_R = trimesh.util.concatenate([lens_user_R, ets1_user_R])
    pupil_L_hs, pupil_R_hs = None, None
    fp_path = out / "face_placement.json"
    if fp_path.exists():
        try:
            fp_data = json.load(open(fp_path))
            pupil_L_hs = fp_data.get("pupil_L_headset")
            pupil_R_hs = fp_data.get("pupil_R_headset")
        except Exception:
            pass
    png_path = _render_cross_sections(
        out, primary_tm, cushion_tm, face_tm, sg8, lens_ets_L, lens_ets_R,
        title_str, user_ipd_mm=user_ipd, pupil_L_hs=pupil_L_hs, pupil_R_hs=pupil_R_hs,
    )

    # Summary status
    n_err = sum(1 for c in conflicts if c["severity"] == "error")
    n_warn = sum(1 for c in conflicts if c["severity"] == "warning")
    n_fail = sum(1 for ch in checks if ch["status"] == "fail")
    overall = "fail" if (n_err > 0 or n_fail > 0) else ("warn" if n_warn > 0 else "pass")

    audit_report = dict(
        overall_status=overall,
        errors=n_err,
        warnings=n_warn,
        checks=checks,
        conflicts=conflicts,
        cross_sections_png=png_path.name,
        user_ipd_mm=user_ipd,
    )
    with open(out / "audit_report.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    # 11. Build 1-click ZIP bundle with generated STLs + config + report!
    auto_orient = bool(cfg.get("auto_orient_slicer", False))
    flat_face = bool(cfg.get("flat_print_face", False))
    readme_lines = [
        "VR FaceFit Suite - Generated Custom VR Bundle",
        "=" * 62,
        f"Mode:               {mode}",
        f"Print Target:       {cfg['print_target']}",
        f"Fit Tolerance:      {cfg.get('fit_tolerance', 'standard')} ({cfg.get('fit_tolerance_mm', 0.0):+.2f} mm)",
        f"Mesh Quality:       {cfg.get('mesh_quality', 'standard')}",
        f"Flat Print Face:    {'ENABLED (flat top-brow bed landing plane)' if flat_face else 'disabled'}",
        f"STL Orientation:    {'Slicer-Ready (Top-Brow Down on Z=0 bed)' if auto_orient else 'Valve Headset Coordinates'}",
        f"AMVR Rx Clearance:  {'ENABLED (+0.65 mm optical clearance)' if cfg.get('enable_amvr_clearance', False) else 'disabled'}",
        f"Magnets:            6x front Ø{cfg['magnet_d']}x{cfg['magnet_depth']} mm" + (
            " (solid rear Velcro pad face)"
            if is_velcro_spacer
            else (f" + 6x rear Ø{cfg['rear_magnet_d']}x{cfg['rear_magnet_depth']} mm" if is_spacer else "")
        ),
        f"Extra Spacer:       {'ENABLED (ΔZ=' + str(round(float(cfg.get('spacer_dz_mm', 8.0)), 1)) + ' mm, 12x Ø' + str(cfg.get('rear_magnet_d', 5.3)) + 'x' + str(cfg.get('rear_magnet_depth', 2.2)) + ' mm magnets)' if (not is_spacer and cfg.get('build_extra_spacer', False)) else 'disabled'}",
        f"Overall Audit:      {overall.upper()} ({n_err} errors, {n_warn} warnings)",
        "",
        "Included Files:",
    ]

    def _orient_stl_for_slicer_bytes(stl_path: Path, part_key: str) -> bytes:
        import io
        tm_o = trimesh.load(str(stl_path), process=False)
        v = np.asarray(tm_o.vertices, dtype=np.float64).copy()
        if part_key not in ("mold_halfA", "mold_halfB"):
            # Proper right-handed Rx(-90 deg): (x, y, z) -> (x, +z, -y) puts top brow (+Y) flat on Z=0
            v = np.column_stack([v[:, 0], v[:, 2], -v[:, 1]])
        cx = 0.5 * (v[:, 0].min() + v[:, 0].max())
        cy = 0.5 * (v[:, 1].min() + v[:, 1].max())
        zmin = v[:, 2].min()
        v[:, 0] -= cx
        v[:, 1] -= cy
        v[:, 2] -= zmin
        tm_o.vertices = v
        buf = io.BytesIO()
        tm_o.export(buf, file_type="stl")
        return buf.getvalue()

    zip_path = out / "steam_frame_interface_bundle.zip"
    with zipfile.ZipFile(str(zip_path), "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for key, pinfo in manifest["parts"].items():
            p = Path(pinfo["path"])
            if p.exists():
                if auto_orient:
                    zf.writestr(f"stls/{p.name}", _orient_stl_for_slicer_bytes(p, key))
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³, bed-flat Z=0)")
                else:
                    zf.write(str(p), arcname=f"stls/{p.name}")
                    readme_lines.append(f"  - stls/{p.name} ({pinfo['volume_cm3']} cm³)")
        zf.write(str(out / "config.json"), arcname="config.json")
        zf.write(str(out / "audit_report.json"), arcname="audit_report.json")
        zf.write(str(png_path), arcname=png_path.name)
        placed_fp = manifest.get("placed_face_mesh")
        if placed_fp and Path(placed_fp).exists():
            zf.write(str(placed_fp), arcname="face_scan.ply")
            readme_lines.append("  - face_scan.ply (your metric 3D face scan in mm; keep or re-upload later without re-scanning)")

        readme_lines.extend([
            "",
            "RECOMMENDED SLICING & ASSEMBLY SETTINGS:",
            "  1. Wall Generator: MUST use ARACHNE (prevents gaps/delamination in thin contoured walls).",
            "  2. Layer Height:   0.16 mm or finer (e.g. 0.16 mm or 0.12 mm) for smooth facial curves & magnet ceilings.",
            "  3. Supports:       TURNED ON (Tree / Organic supports recommended under magnet overhangs & brow cutouts).",
            "  4. TPU Magnets:    For wearable TPU gaskets, glue magnets with a FLEXIBLE adhesive (e.g. Shoe Goo, E6000,",
            "                     or flexible polyurethane/silicone glue). Rigid superglue works for quick fit-testing,",
            "                     but TPU flex during normal wear will eventually cause rigid glue joints to pop out.",
        ])
        if is_velcro_spacer or is_velcro_carrier:
            readme_lines.extend([
                "  5. 3rd-Party Pad:  Clean the smooth rear carrier face with isopropyl alcohol, apply adhesive hook-side",
                "                     Velcro strips (15-20 mm wide) around the rim, and press your 3rd-party cushion",
                "                     (such as a Quest 3 / AMVR / VRCover pad) firmly into place.",
            ])
        zf.writestr("README_BUILD.txt", "\n".join(readme_lines) + "\n")

    audit_report["zip_bundle"] = zip_path.name
    with open(out / "audit_report.json", "w") as f:
        json.dump(audit_report, f, indent=2)

    if progress_cb:
        progress_cb("Audit & ZIP packaging complete!", 100)
    return audit_report


def _load_headset_solver_obstacles(
    headset_id: str,
    user_ipd: float,
    cfg: dict,
    target_ids: set[str] | None = None,
    valve_cad_override: str | Path | None = None,
) -> list[dict]:
    """Load per-headset 3D obstacle descriptors for the unified Auto-Fix & Tight-Fit solvers.

    Adding a new headset (e.g. Valve Index, Quest 3) only requires adding one obstacle-loading
    branch here plus its profile entry in `headsets.py` - both `solve_verified_autofix` and
    `solve_tight_eye_relief` work automatically with zero duplicated solver logic!
    """
    prof = get_headset_profile(headset_id)
    obstacles: list[dict] = []

    if is_conformal_headset(headset_id):
        decl = _load_declarative_obstacles(headset_id, ipd_mm=user_ipd)
        for oid, entry in decl.items():
            kind = entry["kind"]
            spec = entry["spec"]
            if kind == "optics" and entry.get("meshes"):
                obstacles.append(dict(
                    key="lens_clear_mm",
                    autofix_key="lens_clear_mm",
                    label=f"{prof['short_name']} {spec.get('label', 'Optics')}",
                    kind="signed_dist",
                    parts=[(mp, _build_sc(mp), mp.bounds[0] - 12.0, mp.bounds[1] + 12.0) for mp in entry["meshes"]],
                    req_search_mm=2.15,
                    req_verify_mm=2.05,
                    req_pass_mm=2.00,
                    tight_req_mm=2.15,
                ))
            elif kind == "eye_tracker" and entry.get("meshes"):
                obstacles.append(dict(
                    key="et_clear_mm",
                    autofix_key="et_clear_mm",
                    label=spec.get("label", f"{prof['short_name']} Eye-Tracking Pods"),
                    kind="signed_dist",
                    parts=[(mp, _build_sc(mp), mp.bounds[0] - 12.0, mp.bounds[1] + 12.0) for mp in entry["meshes"]],
                    req_search_mm=1.95,
                    req_verify_mm=1.85,
                    req_pass_mm=1.80,
                    tight_req_mm=1.95,
                ))
            elif kind == "nose_shell" and entry.get("mesh") is not None:
                shell_sc = _build_sc(entry["mesh"])
                obstacles.append(dict(
                    key="nose_clear_mm",
                    autofix_key="nose_clear_mm",
                    label=f"{prof['short_name']} Chassis Nose Bridge",
                    kind="nose_raycast",
                    shell_sc=shell_sc,
                    req_search_mm=2.10,
                    req_verify_mm=2.05,
                    req_pass_mm=2.00,
                    tight_req_mm=2.10,
                ))
            elif entry.get("meshes"):
                obstacles.append(dict(
                    key=f"{oid}_clear_mm",
                    autofix_key=f"{oid}_clear_mm",
                    label=spec.get("label", oid),
                    kind="signed_dist",
                    parts=[(mp, _build_sc(mp), mp.bounds[0] - 12.0, mp.bounds[1] + 12.0) for mp in entry["meshes"]],
                    req_search_mm=float(spec.get("face_min_mm", 1.5)) + 0.5,
                    req_verify_mm=float(spec.get("face_min_mm", 1.5)) + 0.2,
                    req_pass_mm=float(spec.get("face_min_mm", 1.5)),
                    tight_req_mm=float(spec.get("face_min_mm", 1.5)) + 0.5,
                ))
        return obstacles

    # Steam Frame (and default Valve CAD headsets)
    vc = resolve_valve_cad(valve_cad_override)
    l_L, a_L, e1_L, _, _ = shift_lens_assembly(user_ipd, vc["core"])
    l_R = l_L.copy(); l_R.vertices[:, 0] *= -1.0; l_R.faces = l_R.faces[:, [0, 2, 1]]
    e1_R = e1_L.copy(); e1_R.vertices[:, 0] *= -1.0; e1_R.faces = e1_R.faces[:, [0, 2, 1]]
    obstacles.append(dict(
        key="lens_clear_mm",
        autofix_key="face_vs_lenses_mm",
        label="Valve Lenses / Eye-Tracking Pods",
        kind="signed_dist",
        parts=[(mp, _build_sc(mp), mp.bounds[0] - 12.0, mp.bounds[1] + 12.0) for mp in (l_L, l_R, e1_L, e1_R)],
        req_search_mm=2.15,
        req_verify_mm=2.05,
        req_pass_mm=2.00,
        tight_req_mm=2.15,
    ))
    need_amvr = bool(cfg.get("enable_amvr_clearance", False) or (target_ids and "face_vs_amvr" in target_ids))
    if need_amvr:
        a_R = a_L.copy(); a_R.vertices[:, 0] *= -1.0; a_R.faces = a_R.faces[:, [0, 2, 1]]
        obstacles.append(dict(
            key="amvr_clear_mm",
            autofix_key="face_vs_amvr_mm",
            label="AMVR Prescription Insert V1",
            kind="signed_dist",
            parts=[(mp, _build_sc(mp), mp.bounds[0] - 12.0, mp.bounds[1] + 12.0) for mp in (a_L, a_R)],
            req_search_mm=1.55,
            req_verify_mm=1.50,
            req_pass_mm=1.50,
            tight_req_mm=1.60,
        ))
    return obstacles


def _eval_obstacle_min_clearances(obstacles: list[dict], Vt32: np.ndarray) -> dict[str, float]:
    """Compute exact minimum signed clearance (mm) to each headset obstacle descriptor."""
    out: dict[str, float] = {}
    for obs in obstacles:
        if obs["kind"] == "nose_raycast":
            d = _bsb_nose_shell_clearance(obs["shell_sc"], Vt32)[0]
        else:
            d = 99.0
            for _, sc, b0, b1 in obs["parts"]:
                msk = np.all((Vt32 >= b0) & (Vt32 <= b1), axis=1)
                if msk.any():
                    val = float(sc.compute_signed_distance(Vt32[msk]).min())
                    if val < d:
                        d = val
        out[obs["key"]] = d
    return out


def _eval_obstacle_vertex_field(obstacles: list[dict], V_roi32: np.ndarray) -> np.ndarray:
    """Compute per-vertex minimum clearance across all obstacles for importance sampling."""
    sd_all = np.full(len(V_roi32), 99.0, dtype=np.float64)
    for obs in obstacles:
        if obs["kind"] == "nose_raycast":
            _, gaps = _bsb_nose_shell_clearance(obs["shell_sc"], V_roi32)
            sd_all = np.minimum(sd_all, gaps)
        else:
            for mp, _, _, _ in obs["parts"]:
                sd_all = np.minimum(sd_all, _signed_distance_aabb(mp, V_roi32, pad_mm=12.0))
    return sd_all


def solve_verified_autofix(job_dir: str | Path, conflict_ids: list[str] | None = None,
                           valve_cad_override: str | Path | None = None) -> dict:
    """Unified headset-agnostic real-geometry Auto-Fix solver.

    Searches minimal 4-axis pose adjustments (Eye Relief, Face Pitch, Shift X/Y) plus mechanical
    patches verified directly against each headset's real 3D obstacles so the next build clears
    every requested conflict on the first try while preserving FOV and brow/cheek balance.
    """
    from .face_fusion import _eval_brow_cheek_depths

    jdir = Path(job_dir)
    cfg = json.load(open(jdir / "config.json"))
    audit = json.load(open(jdir / "audit_report.json"))
    all_conflicts = audit.get("conflicts", [])
    target_conflicts = [c for c in all_conflicts if not conflict_ids or c["id"] in conflict_ids]
    target_ids = {c["id"] for c in target_conflicts}
    if not target_ids:
        return dict(patch={}, summary="No conflicts to fix.", verified=True, predicted_clearances={})

    headset_id = normalize_headset_id(cfg.get("headset", "steam_frame"))
    prof = get_headset_profile(headset_id)
    scfg = prof["solver"]
    mode = cfg["mode"]
    is_spacer = mode == "stock_spacer"
    user_ipd = float(cfg.get("ipd_mm", 64.0))
    er_min = float(scfg["er_search_min_mm"])
    er_max = float(scfg["er_search_max_mm"])

    patch: dict = {}
    notes: list[str] = []
    predicted: dict = {}
    verified = True

    # ---- 1. Unified 4-Axis 3D Face Alignment Solver (works across ALL headsets!) ----
    face_conflict_ids = {
        "face_vs_lenses", "face_vs_lenses_tight", "face_vs_amvr",
        "face_lens_collision", "face_lens_tight",
        "face_et2e_collision", "face_et2e_tight",
        "face_nose_collision", "face_nose_tight",
        "thin_forehead", "brow_cheek_balance",
    }
    placed_ply = jdir / "placed_face.ply"
    if (target_ids & face_conflict_ids) and placed_ply.exists():
        f_m = read_mesh(placed_ply)
        V_full = np.asarray(f_m.vertices, dtype=np.float64)
        ry0, ry1 = scfg["roi_y_band"]
        roi_mask = (
            (np.abs(V_full[:, 0]) < float(scfg["roi_x_mm"]))
            & (V_full[:, 1] > float(ry0))
            & (V_full[:, 1] < float(ry1))
            & (V_full[:, 2] > float(scfg["roi_z_min_mm"]))
        )
        V_roi = V_full[roi_mask] if roi_mask.sum() > 200 else V_full
        step = max(len(V_roi) // 1600, 1)
        V_sub = V_roi[::step]

        obstacles = _load_headset_solver_obstacles(
            headset_id, user_ipd, cfg, target_ids=target_ids, valve_cad_override=valve_cad_override,
        )
        # Importance-sample closest 350 vertices to active obstacles so sharp nose/brow peaks are never missed
        sd0 = _eval_obstacle_vertex_field(obstacles, V_roi.astype(np.float32))
        k_near = min(350, len(V_roi))
        near_idx = np.argpartition(sd0, k_near - 1)[:k_near]
        V_sub = np.vstack([V_sub, V_roi[near_idx]])

        cur_er = float(cfg.get("eye_relief_mm", prof["default_eye_relief_mm"]))
        cur_pitch = float(cfg.get("face_pitch_deg", 0.0))
        cur_shift = [float(x) for x in cfg.get("shift_xyz", [0.0, 0.0, 0.0])]
        piv = np.array([
            cur_shift[0],
            float(prof["opt_y"]) + cur_shift[1],
            float(prof["lens_plane_z"]) - cur_er + cur_shift[2],
        ], dtype=np.float64)

        fp_path = jdir / "face_placement.json"
        nose_x = 0.0
        if fp_path.exists():
            fp = json.load(open(fp_path))
            nose_x = float(fp.get("nose_tip_headset", [0.0, 0.0, 0.0])[0])

        dx_cands = [0.0]
        if abs(nose_x) > 1.2:
            dx_cands.extend([round(-0.5 * nose_x, 1), round(-nose_x, 1)])

        def transform_pts(V, d_er, d_pitch_deg, d_x, d_y):
            out_v = V - piv[None, :]
            if abs(d_pitch_deg) > 1e-6:
                th = math.radians(d_pitch_deg)
                c, s = math.cos(th), math.sin(th)
                R = np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
                out_v = out_v @ R.T
            out_v += (piv + np.array([d_x, d_y, -d_er]))[None, :]
            return out_v

        def eval_pose(V, d_er, d_pitch_deg, d_x, d_y):
            Vt = transform_pts(V, d_er, d_pitch_deg, d_x, d_y)
            clrs = _eval_obstacle_min_clearances(obstacles, Vt.astype(np.float32))
            db, dc, _ = _eval_brow_cheek_depths(Vt, half_ipd=0.5 * user_ipd, headset=headset_id)
            return clrs, db, dc

        min_brow = float(scfg["min_brow_depth_mm"])
        min_cheek = float(scfg["min_cheek_depth_mm"])
        tgt_diff = float(scfg["target_brow_cheek_diff_mm"])
        max_diff = float(scfg["max_brow_cheek_diff_mm"])
        er_anchor = float(scfg["er_cost_anchor_mm"])

        best_sol = None
        best_cost = 1e9
        best_fallback = None
        best_fb_score = -1e9

        for d_x in dx_cands:
            for d_pitch in (0.0, -2.0, 2.0, -4.0, 4.0, -6.0, 6.0, -8.0, 8.0, -10.0, 10.0):
                new_pitch = cur_pitch + d_pitch
                if new_pitch < -12.0 or new_pitch > 12.0:
                    continue
                for d_y in (0.0, -2.0, 2.0, -4.0, 4.0):
                    new_y = cur_shift[1] + d_y
                    if new_y < -10.0 or new_y > 10.0:
                        continue
                    for d_er in (0.0, -1.0, -2.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.5, 7.0, 9.0):
                        new_er = cur_er + d_er
                        if new_er < er_min or new_er > er_max:
                            continue
                        er_cost = 2.2 * max(d_er, 0.0) + 0.35 * max(-d_er, 0.0) + 0.28 * max(new_er - er_anchor, 0.0)
                        base_cost = er_cost + 0.30 * abs(new_pitch) + 0.35 * abs(d_y) + 0.20 * abs(d_x)
                        if best_sol is not None and base_cost >= best_cost:
                            continue
                        clrs, db, dc = eval_pose(V_sub, d_er, d_pitch, d_x, d_y)
                        bal_pen = 0.0
                        brow_ok = True
                        if np.isfinite(db) and np.isfinite(dc):
                            bal_pen = 0.42 * abs((db - dc) - tgt_diff)
                            if db < min_brow:
                                bal_pen += 6.0 * (min_brow - db)
                                brow_ok = False
                            if dc < min_cheek:
                                bal_pen += 6.0 * (min_cheek - dc)
                                brow_ok = False
                            if abs(db - dc) > max_diff:
                                brow_ok = False
                        cost = base_cost + bal_pen
                        min_margin = min((clrs[o["key"]] - o["req_search_mm"]) for o in obstacles) if obstacles else 99.0
                        if min_margin >= 0.0 and brow_ok and cost < best_cost:
                            best_cost = cost
                            best_sol = (d_er, d_pitch, d_x, d_y)
                        elif best_sol is None:
                            fb_score = min(min_margin, 0.0) - 0.12 * bal_pen - 0.08 * max(d_er, 0.0)
                            if fb_score > best_fb_score:
                                best_fb_score = fb_score
                                best_fallback = (d_er, d_pitch, d_x, d_y)

        chosen = best_sol if best_sol is not None else best_fallback
        if chosen is not None:
            d_er, d_pitch, d_x, d_y = chosen
            # Verify on 100% of full-res face vertices with minimal 0.5 mm fine steps
            clrs, _, _ = eval_pose(V_full, d_er, d_pitch, d_x, d_y)
            while any(clrs[o["key"]] < o["req_verify_mm"] for o in obstacles) and (cur_er + d_er + 0.5 <= er_max):
                d_er += 0.5
                clrs, _, _ = eval_pose(V_full, d_er, d_pitch, d_x, d_y)

            new_er = round(min(er_max, max(er_min, cur_er + d_er)), 1)
            new_pitch = round(cur_pitch + d_pitch, 1)
            new_shift = [round(cur_shift[0] + d_x, 1), round(cur_shift[1] + d_y, 1), round(cur_shift[2], 1)]
            patch["eye_relief_mm"] = new_er
            patch["face_pitch_deg"] = new_pitch
            patch["shift_xyz"] = new_shift
            for obs in obstacles:
                predicted[obs["autofix_key"]] = round(clrs[obs["key"]], 2)
                if clrs[obs["key"]] < obs["req_pass_mm"]:
                    verified = False

            parts_desc = [f"Eye Relief -> {new_er:.1f} mm"]
            if abs(d_pitch) > 0.1:
                parts_desc.append(f"Pitch -> {new_pitch:+.1f} deg")
            if abs(d_x) > 0.1:
                parts_desc.append(f"Center Nose X -> {new_shift[0]:+.1f} mm")
            if abs(d_y) > 0.1:
                parts_desc.append(f"Shift Y -> {new_shift[1]:+.1f} mm")
            notes.append(", ".join(parts_desc))

    # ---- 2. Unified Mechanical Conflict Solvers ----
    if "amvr_rx_inserts" in target_ids:
        if is_spacer:
            new_dz = min(16.0, round(math.ceil((max(float(cfg["spacer_dz_mm"]) + 1.0, 8.5)) * 2) / 2, 1))
            patch["spacer_dz_mm"] = new_dz
            notes.append(f"Spacer dZ -> {new_dz} mm")
        else:
            patch["enable_amvr_clearance"] = True
            notes.append("Carve exact +0.65 mm AMVR Rx relief")

    if target_ids & {"valve_optics", "prox_window", "bsb_optics_collision", "bsb2e_et_collision", "bsb_proxy_collision"}:
        if is_spacer:
            new_dz = min(16.0, round(math.ceil((float(cfg["spacer_dz_mm"]) + 1.5) * 2) / 2, 1))
            patch["spacer_dz_mm"] = max(patch.get("spacer_dz_mm", 0.0), new_dz)
            notes.append(f"Spacer dZ -> {patch['spacer_dz_mm']} mm")
        else:
            cur_fi = float(cfg.get("flare_in_mm", 0.0))
            patch["flare_in_mm"] = round(max(0.0, cur_fi - 0.75), 2) if (is_conformal_headset(headset_id) and cur_fi > 0.0) else 0.0
            if "bsb_proxy_collision" in target_ids and "eye_relief_mm" not in patch:
                cur_er = float(cfg.get("eye_relief_mm", prof["default_eye_relief_mm"]))
                patch["eye_relief_mm"] = round(min(er_max, cur_er + 1.5), 1)
            notes.append(f"Inner Flare -> {patch['flare_in_mm']:.2f} mm")

    if "magnet_pocket_breach" in target_ids or "spacer_stock_pull" in target_ids:
        req_dz = max(float(cfg.get("spacer_dz_mm", 8.0)) + 1.5, 8.5)
        new_dz = min(14.0, round(math.ceil(req_dz * 2) / 2, 1))
        patch["spacer_dz_mm"] = max(patch.get("spacer_dz_mm", 0.0), new_dz)
        patch["magnet_preset"] = "5x2"
        patch["magnet_d"] = 5.30
        patch["magnet_depth"] = 2.20
        notes.append(f"Spacer dZ -> {patch['spacer_dz_mm']} mm, 5x2 magnets")

    summary = " | ".join(notes) if notes else "No automatic patch required."
    return dict(patch=patch, summary=summary, verified=verified, predicted_clearances=predicted)


SNUGNESS_PRESETS: dict[str, dict] = {
    "standard": dict(
        label="Standard",
        lens_clear_mm=1.00,
        et_clear_mm=0.90,
        nose_clear_mm=1.50,
        amvr_clear_mm=1.00,
        brow_min_mm=8.50,
        max_abs_dy_mm=0.0,
        max_abs_dx_mm=1.5,
        max_abs_dpitch_deg=6.0,
    ),
    "thin": dict(
        label="Thin (Max FOV)",
        lens_clear_mm=0.50,
        et_clear_mm=0.50,
        nose_clear_mm=1.00,
        amvr_clear_mm=0.75,
        brow_min_mm=7.00,
        max_abs_dy_mm=0.0,
        max_abs_dx_mm=1.8,
        max_abs_dpitch_deg=8.0,
    ),
    "ultra": dict(
        label="Ultra-Thin",
        lens_clear_mm=0.00,
        et_clear_mm=0.00,
        nose_clear_mm=0.50,
        amvr_clear_mm=0.50,
        brow_min_mm=6.00,
        max_abs_dy_mm=0.0,
        max_abs_dx_mm=2.0,
        max_abs_dpitch_deg=8.0,
    ),
}


def resolve_snugness_preset(cfg: dict | None, override: str | None = None) -> tuple[str, dict | None]:
    """Return (preset_key, spec_dict_or_None) with backward compatibility for auto_snug_tight."""
    c = cfg or {}
    raw = override if override is not None else c.get("snugness_preset")
    if raw is None:
        raw = "standard" if c.get("auto_snug_tight") else "off"
    key = str(raw).strip().lower()
    if key == "off" or key == "":
        return "off", None
    if key not in SNUGNESS_PRESETS:
        key = "thin"
    return key, SNUGNESS_PRESETS[key]


def solve_tight_eye_relief(fused_mesh_path: str | Path,
                           pupil_L, pupil_R, nose_tip,
                           cfg: dict,
                           valve_cad_override: str | Path | None = None,
                           preset: str | None = None) -> dict:
    """Unified headset-agnostic joint 4-DoF Auto-Fit solver.

    Jointly solves (Eye Relief, Face Pitch, vertical Y, lateral X) for the thinnest wearable
    fit (maximum FOV) verified directly against the active headset's real 3D obstacle meshes.
    Search is deterministic & idempotent (starts from face_pitch=0, shift=[0,0,0] relative to
    the anatomical `base_pitch_deg` frame).
    """
    from .face_fusion import _eval_brow_cheek_depths, compute_headset_transform

    preset_key, spec = resolve_snugness_preset(cfg, override=preset)
    if spec is None:
        preset_key, spec = "thin", SNUGNESS_PRESETS["thin"]

    headset_id = normalize_headset_id(cfg.get("headset", "steam_frame"))
    prof = get_headset_profile(headset_id)
    scfg = prof["solver"]
    known_ipd = cfg.get("photogrammetry_known_ipd_mm") if cfg.get("photogrammetry_ipd_scale") else None
    base_pitch = float(cfg.get("base_pitch_deg", 0.0))
    user_ipd = float(cfg.get("ipd_mm", 64.0))

    max_dy = float(spec["max_abs_dy_mm"])
    max_dx = float(spec["max_abs_dx_mm"])
    max_dp = float(spec["max_abs_dpitch_deg"])

    # Place face once at anatomical neutral (ER=0, face_pitch=0, shift=0).
    T0, info0 = compute_headset_transform(
        pupil_L, pupil_R, nose_tip,
        eye_relief_mm=0.0,
        face_pitch_deg=0.0,
        shift_xyz=(0.0, 0.0, 0.0),
        known_ipd_mm=float(known_ipd) if known_ipd else None,
        base_pitch_deg=base_pitch,
        headset=headset_id,
    )
    if not cfg.get("ipd_mm"):
        ipd_lo, ipd_hi = scfg["ipd_clamp_mm"]
        user_ipd = float(np.clip(round(float(info0["measured_ipd_mm"]) * 10.0) / 10.0, ipd_lo, ipd_hi))
    nose_x = float(info0.get("nose_tip_headset", [0.0, 0.0, 0.0])[0])

    opt_y = float(prof["opt_y"])
    lens_plane_z = float(prof["lens_plane_z"])
    piv = np.array([0.0, opt_y, lens_plane_z], dtype=np.float64)

    m = read_mesh(fused_mesh_path)
    V0_full = (T0[:3, :3] @ m.vertices.T).T + T0[:3, 3]
    ry0, ry1 = scfg["roi_y_band"]
    m_front = (np.abs(V0_full[:, 0]) <= float(scfg["roi_x_mm"])) & (V0_full[:, 1] >= float(ry0)) & (V0_full[:, 1] <= float(ry1))
    V0 = V0_full[m_front] if m_front.sum() > 200 else V0_full

    obstacles = _load_headset_solver_obstacles(
        headset_id, user_ipd, cfg, target_ids=None, valve_cad_override=valve_cad_override,
    )

    # Scale each obstacle's required clearance cleanly by the selected preset
    req_by_key: dict[str, float] = {}
    for obs in obstacles:
        k = obs["key"]
        base_req = float(obs["tight_req_mm"])
        if preset_key == "standard":
            req_by_key[k] = base_req
        elif k in spec:
            req_by_key[k] = min(base_req, float(spec[k]))
        else:
            req_by_key[k] = min(base_req, float(spec["lens_clear_mm"]))

    min_depth_base = float(scfg["tight_min_depth_mm"])
    min_depth = min_depth_base if preset_key == "standard" else min(min_depth_base, float(spec["brow_min_mm"]))

    def _xform_pts(V: np.ndarray, er_mm: float, dp_deg: float, dx: float, dy: float) -> np.ndarray:
        dv = V - piv[None, :]
        if abs(dp_deg) > 1e-6:
            th = math.radians(dp_deg)
            c, s = math.cos(th), math.sin(th)
            out = np.empty_like(dv)
            out[:, 0] = dv[:, 0]
            out[:, 1] = c * dv[:, 1] - s * dv[:, 2]
            out[:, 2] = s * dv[:, 1] + c * dv[:, 2]
        else:
            out = dv.copy()
        out[:, 0] += piv[0] + dx
        out[:, 1] += piv[1] + dy
        out[:, 2] += piv[2] - er_mm
        return out

    # Importance-sample closest 450 vertices + ~650 uniform ROI vertices at nominal mid ER
    er_lo = float(scfg["tight_er_min_mm"])
    er_hi = float(scfg["tight_er_max_mm"])
    er_ref = min(er_hi, max(er_lo, 0.5 * (er_lo + er_hi) - 1.5))
    Vref32 = _xform_pts(V0, er_ref, 0.0, 0.0, 0.0).astype(np.float32)
    sd_ref = _eval_obstacle_vertex_field(obstacles, Vref32) if obstacles else np.zeros(len(V0))
    k_near = min(450, len(V0))
    near_idx = np.argpartition(sd_ref, k_near - 1)[:k_near]
    stride_u = max(1, len(V0) // 650)
    sub_idx = np.unique(np.concatenate([near_idx, np.arange(0, len(V0), stride_u)]))
    Vsub = V0[sub_idx]

    stride_bc = max(1, len(V0) // 3200)
    Vbc = V0[::stride_bc]

    # Direct L/R gap asymmetry detection across signed_dist parts for lateral X centering
    dx_cands = [0.0]
    dx_asym = 0.0
    sd_L, sd_R = 99.0, 99.0
    for obs in obstacles:
        if obs["kind"] != "signed_dist":
            continue
        for _, sc, b0, b1 in obs["parts"]:
            cx = 0.5 * (float(b0[0]) + float(b1[0]))
            msk = np.all((Vref32 >= b0) & (Vref32 <= b1), axis=1)
            if not msk.any():
                continue
            val = float(sc.compute_signed_distance(Vref32[msk]).min())
            if cx >= 0.0 and val < sd_L:
                sd_L = val
            elif cx < 0.0 and val < sd_R:
                sd_R = val
    if sd_L < 90.0 and sd_R < 90.0 and abs(sd_L - sd_R) > 0.6:
        dx_asym = float(np.clip(0.5 * (sd_L - sd_R), -max_dx, max_dx))
    elif abs(nose_x) > 0.8:
        dx_asym = float(np.clip(-0.5 * nose_x, -max_dx, max_dx))
    if abs(dx_asym) >= 0.4:
        dx_cands.append(round(0.5 * dx_asym, 1))
        dx_cands.append(round(dx_asym, 1))

    def _pose_penalty(dp: float, dx: float, dy: float) -> float:
        return 0.22 * abs(dy) + 0.30 * abs(dx) + 0.05 * abs(dp)

    def _eval_ok(V_chk: np.ndarray, V_bchk: np.ndarray, er_mm: float, dp: float, dx: float, dy: float):
        Vt32 = _xform_pts(V_chk, er_mm, dp, dx, dy).astype(np.float32)
        clrs = _eval_obstacle_min_clearances(obstacles, Vt32)
        if not all(clrs[o["key"]] >= req_by_key[o["key"]] for o in obstacles):
            return False, clrs, float("nan"), float("nan")
        Vbt = _xform_pts(V_bchk, er_mm, dp, dx, dy)
        db, dc, _ = _eval_brow_cheek_depths(Vbt, half_ipd=0.5 * user_ipd, headset=headset_id)
        ok_brow = (not np.isfinite(db)) or (db >= min_depth)
        ok_cheek = (not np.isfinite(dc)) or (dc >= min_depth)
        return (ok_brow and ok_cheek), clrs, db, dc

    # Stage 1: Fast Z branch-and-bound coarse search
    # 1,000-face Steam Frame CAD sweep showed the collision-minimum sweet spot is +1..+4 deg;
    # negative pitch spikes cheek/nose crashes and > +5 deg begins clipping the brow.
    dp_cands = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]
    dy_cands = sorted(set([round(-max_dy, 2), round(-0.5 * max_dy, 2), 0.0, round(0.5 * max_dy, 2), round(max_dy, 2)]))

    best_cost = 1e9
    best_pose = (0.0, 0.0, 0.0, er_hi)
    found = False

    for dx in dx_cands:
        for dp in dp_cands:
            for dy in dy_cands:
                pc = _pose_penalty(dp, dx, dy)
                if found and pc >= best_cost - er_lo:
                    continue
                hi_test = min(er_hi, best_cost - pc - 0.02) if found else er_hi
                if hi_test < er_lo:
                    continue
                ok_hi, *_ = _eval_ok(Vsub, Vbc, hi_test, dp, dx, dy)
                if not ok_hi:
                    continue
                lo, hi = er_lo, hi_test
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    ok_m, *_ = _eval_ok(Vsub, Vbc, mid, dp, dx, dy)
                    if ok_m:
                        hi = mid
                    else:
                        lo = mid
                cost = hi + pc
                if (not found) or (cost < best_cost):
                    found = True
                    best_cost = cost
                    best_pose = (float(dp), float(dx), float(dy), float(hi))

    # Stage 2: Fine local polish around winning pose
    if found:
        p0, x0, y0, _ = best_pose
        fine_dps = sorted(set([round(np.clip(p0 + d, -max_dp, max_dp), 1) for d in (-1.0, -0.5, 0.0, 0.5, 1.0)]))
        fine_dys = sorted(set([round(np.clip(y0 + d, -max_dy, max_dy), 2) for d in (-0.5, 0.0, 0.5)]))
        for dp in fine_dps:
            for dy in fine_dys:
                pc = _pose_penalty(dp, x0, dy)
                hi_test = min(er_hi, best_cost - pc - 0.02)
                if hi_test < er_lo:
                    continue
                ok_hi, *_ = _eval_ok(Vsub, Vbc, hi_test, dp, x0, dy)
                if not ok_hi:
                    continue
                lo, hi = er_lo, hi_test
                for _ in range(7):
                    mid = 0.5 * (lo + hi)
                    ok_m, *_ = _eval_ok(Vsub, Vbc, mid, dp, x0, dy)
                    if ok_m:
                        hi = mid
                    else:
                        lo = mid
                cost = hi + pc
                if cost < best_cost:
                    best_cost = cost
                    best_pose = (float(dp), float(x0), float(dy), float(hi))

    best_dp, best_dx, best_dy, best_er = best_pose
    # Stage 3: Full-resolution verification & snap UP to 0.5 mm step
    er_snapped = float(np.clip(math.ceil(best_er * 2.0) / 2.0, er_lo, er_hi))
    ok, clrs, db, dc = _eval_ok(V0, Vbc, er_snapped, best_dp, best_dx, best_dy)
    while not ok and er_snapped < er_hi:
        er_snapped = round(min(er_hi, er_snapped + 0.5), 1)
        ok, clrs, db, dc = _eval_ok(V0, Vbc, er_snapped, best_dp, best_dx, best_dy)

    # Identify bottleneck constraint
    bottleneck = obstacles[0]["label"] if obstacles else f"{prof['short_name']} Optics"
    min_margin = 1e9
    for obs in obstacles:
        m_val = clrs[obs["key"]] - req_by_key[obs["key"]]
        if m_val < min_margin:
            min_margin = m_val
            bottleneck = obs["label"]
    if np.isfinite(db) and (db - min_depth) < min_margin:
        bottleneck = "Minimum Forehead Cushion Thickness"

    return dict(
        preset=preset_key,
        eye_relief_mm=round(er_snapped, 1),
        face_pitch_deg=round(float(np.clip(best_dp, -12.0, 12.0)), 1),
        shift_xyz=[round(best_dx, 1), round(best_dy, 1), 0.0],
        delta_pitch_deg=round(best_dp, 1),
        delta_x_mm=round(best_dx, 1),
        delta_y_mm=round(best_dy, 1),
        lens_clear_mm=round(clrs["lens_clear_mm"], 2) if "lens_clear_mm" in clrs else None,
        et_clear_mm=round(clrs["et_clear_mm"], 2) if "et_clear_mm" in clrs else None,
        nose_clear_mm=round(clrs["nose_clear_mm"], 2) if "nose_clear_mm" in clrs else None,
        amvr_clear_mm=round(clrs["amvr_clear_mm"], 2) if "amvr_clear_mm" in clrs else None,
        brow_depth_mm=round(db, 2) if np.isfinite(db) else None,
        cheek_depth_mm=round(dc, 2) if np.isfinite(dc) else None,
        bottleneck=bottleneck,
        warning_free=bool(ok),
    )


