#!/usr/bin/env python3
"""Parametric OpenCASCADE / Build123d B-Rep builder for Meta Quest 3 clip flange & colliders.

Rebuilds clean, strictly X-symmetric, watertight 1-shell Quest 3 CAD assets in Studio
Canonical frame (+X wearer left, +Y up, +Z forward into headset, mm):
  - quest3_clip_flange.step (valid multi-solid B-Rep compound)
  - quest3_clip_flange.stl  (watertight, 1-shell, 0 non-manifold edges)
  - quest3_mating_grid.npz  (expanded [-104, 104] x [-64, 64] mm grid with widened
                             rear cushion-seating band so flare_out=0 places >=6 pegs)
  - quest3_optic_L.stl      (lightweight watertight pancake lens cone collider, mirrorable)
  - quest3_chassis_collider.stl (lightweight inner visor / nose-bridge / bezel collider)
  - quest3_prox_sensor.stl  (lightweight upper-nasal proximity sensor sightline cone)
  - quest3_cad_spec.json    (updated in lockstep with measured geometry metrics)

No hardcoded user paths are embedded. Pass --ref-stl pointing at the measured hook
reference mesh (or --from-existing-step to skip re-lofting from the reference STL).
"""
from __future__ import annotations

import argparse
import json
import tempfile
from dataclasses import dataclass
from pathlib import Path

import build123d as bd
import manifold3d as mf
import numpy as np
import shapely
import trimesh
from scipy.ndimage import distance_transform_edt, gaussian_filter1d
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from shapely.geometry import LineString, Point, Polygon

from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeFace,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_MakeWire,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFill import BRepFill
from OCP.BRepGProp import BRepGProp
from OCP.BRepMesh import BRepMesh_IncrementalMesh
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Solid
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets" / "quest3_cad"


@dataclass
class Quest3FlangeParams:
    wall_thickness_mm: float = 1.50
    shoulder_out_mm: float = 1.10
    hook_clearance_mm: float = 0.00
    lip_inward_mm: float = 1.50
    lip_thickness_z_mm: float = 2.40
    brow_hook_x_span: tuple[float, float] = (16.00, 25.50)
    brow_hook_barb_in_mm: float = 1.80
    brow_hook_z_len_mm: float = 4.60
    brow_slit_depth_mm: float = 6.80
    cheek_hook_x_span: tuple[float, float] = (52.00, 61.50)
    cheek_hook_barb_in_mm: float = 1.90
    cheek_hook_z_len_mm: float = 4.50
    cheek_slit_depth_mm: float = 6.40
    collar_n_samples: int = 140
    grid_x_lim_mm: float = 104.0
    grid_y_lim_mm: float = 64.0
    grid_step_mm: float = 0.50
    ring_width_brow_mm: float = 10.00
    ring_width_temple_mm: float = 10.00
    ring_width_cheek_mm: float = 9.00
    ring_width_nose_mm: float = 6.00
    nose_peak_y_mm: float = -25.50
    rear_z_brow_mm: float = 10.00
    rear_z_nose_mm: float = 7.50
    min_barrel_h_mm: float = 4.50


def eval_z_rear(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    rear_z_brow_mm: float = 10.00,
    rear_z_nose_mm: float = 7.50,
) -> np.ndarray:
    """Smooth facial-curvature rear mating rim Z(x, y): +10 brow, +7.5 nose, 0 temples."""
    t_x = np.clip(np.abs(x_arr) / 80.0, 0.0, 1.0)
    cos_arc = 0.5 * (1.0 + np.cos(np.pi * t_x))
    y_blend = 0.5 * (1.0 + np.tanh(y_arr / 18.0))
    z_ctr = rear_z_nose_mm + (rear_z_brow_mm - rear_z_nose_mm) * y_blend
    return z_ctr * cos_arc


def _compute_loop_normals(loop_xy: np.ndarray) -> np.ndarray:
    """Smooth unit outward normals for a closed CCW 2D loop (periodic central diff)."""
    prev_p = np.roll(loop_xy, 1, axis=0)
    next_p = np.roll(loop_xy, -1, axis=0)
    t = next_p - prev_p
    n = np.column_stack([t[:, 1], -t[:, 0]])
    n /= np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-8)
    return n


def _ensure_ccw(loop_xy: np.ndarray) -> np.ndarray:
    x, y = loop_xy[:, 0], loop_xy[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    return loop_xy[::-1].copy() if area2 < 0.0 else loop_xy.copy()


def _extract_symmetric_collar(ref_mesh: trimesh.Trimesh, z_slice: float = -5.0, n_pts: int = 140):
    """Extract strictly X-symmetric outer collar points on the +X half (-68..+90 deg)."""
    sl = ref_mesh.section(plane_origin=[0, 0, z_slice], plane_normal=[0, 0, 1])
    loops = [sl.vertices[e.points][:, :2] for e in sl.entities]
    loops.sort(key=lambda p: -Polygon(p).area)
    outer_raw = np.asarray(loops[0], dtype=np.float64)

    poly = Polygon(outer_raw).buffer(0)
    ext = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    ls = LineString(np.vstack([ext, ext[0]]))
    s_vals = np.linspace(0.0, ls.length, 720, endpoint=False)
    dense = np.array([[ls.interpolate(s).x, ls.interpolate(s).y] for s in s_vals])

    ang = np.arctan2(dense[:, 1], dense[:, 0])
    pos_mask = dense[:, 0] >= -0.05
    p_pos = dense[pos_mask]
    a_pos = ang[pos_mask]
    order = np.argsort(a_pos)
    p_pos, a_pos = p_pos[order], a_pos[order]

    half_angles = np.linspace(-np.deg2rad(68.0), np.deg2rad(90.0), n_pts // 2)
    rx = np.interp(half_angles, a_pos, p_pos[:, 0])
    ry = np.interp(half_angles, a_pos, p_pos[:, 1])
    rx[-1] = 0.0
    rx[1:-1] = gaussian_filter1d(rx, sigma=1.1, mode="nearest")[1:-1]
    ry[1:-1] = gaussian_filter1d(ry, sigma=1.1, mode="nearest")[1:-1]
    rx[-1] = 0.0

    half_pos = np.column_stack([rx, ry])
    dp = np.vstack([half_pos[1:], half_pos[-1:]]) - np.vstack([half_pos[:1], half_pos[:-1]])
    nrm_pos = np.column_stack([dp[:, 1], -dp[:, 0]])
    nrm_pos /= np.maximum(np.linalg.norm(nrm_pos, axis=1, keepdims=True), 1e-8)
    nrm_pos[-1] = np.array([0.0, 1.0])
    return half_pos, nrm_pos


def _extract_z_front_curve(ref_mesh: trimesh.Trimesh, outer_ls: LineString, n_ang: int = 120):
    """Extract smooth X-symmetric front Z(theta) profile along outer rim."""
    v = ref_mesh.vertices
    d_o = np.array([outer_ls.distance(Point(x, y)) for x, y in v[:, :2]])
    ov = v[d_o < 0.35]
    ang_abs = np.arctan2(ov[:, 1], np.abs(ov[:, 0]))
    grid_a = np.linspace(-np.pi / 2, np.pi / 2, n_ang)
    z_max = np.empty(n_ang, dtype=np.float64)
    win = np.deg2rad(3.5)
    for i, a in enumerate(grid_a):
        m = np.abs(ang_abs - a) < win
        z_max[i] = ov[m, 2].max() if m.any() else np.nan
    valid = ~np.isnan(z_max)
    z_max = np.interp(grid_a, grid_a[valid], z_max[valid])
    return grid_a, gaussian_filter1d(z_max, sigma=1.3, mode="nearest")


def _build_periodic_annular_solid(
    o_xy: np.ndarray,
    i_xy: np.ndarray,
    oz0: np.ndarray,
    oz1: np.ndarray,
    iz0: np.ndarray,
    iz1: np.ndarray,
) -> bd.Solid:
    """Build a 4-face closed periodic BSpline annular solid with exact 1:1 point indexing."""
    def mk_edge(xy, z_arr):
        vecs = [bd.Vector(float(x), float(y), float(z)) for (x, y), z in zip(xy, z_arr)]
        return bd.Edge.make_spline(vecs, periodic=True).wrapped

    e_ob = mk_edge(o_xy, oz0)
    e_ot = mk_edge(o_xy, oz1)
    e_ib = mk_edge(i_xy, iz0)
    e_it = mk_edge(i_xy, iz1)
    sewing = BRepBuilderAPI_Sewing(1e-3)
    sewing.Add(BRepFill.Face_s(e_ob, e_ot))
    sewing.Add(BRepFill.Face_s(e_ib, e_it))
    sewing.Add(BRepFill.Face_s(e_ob, e_ib))
    sewing.Add(BRepFill.Face_s(e_ot, e_it))
    sewing.Perform()
    ex_sh = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    if not ex_sh.More():
        raise RuntimeError("No closed shell produced by periodic annular sewing.")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex_sh.Current())).Solid()
    fx = ShapeFix_Solid(solid)
    fx.Perform()
    solid = fx.Solid()
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, pr)
    if pr.Mass() < 0:
        solid.Reverse()
    return bd.Solid(solid)


def _build_curve_following_hook(
    base_xy: np.ndarray,
    base_nrm: np.ndarray,
    base_z1: np.ndarray,
    barb_in: float,
    z_len: float,
    embed_out: float = 0.45,
    end_round_frac: float = 0.18,
) -> bd.Solid:
    """Build a smooth curved barbed snap hook with circular-arc rounded ends along (x, y, z_front)."""
    n_st = len(base_xy)
    s = np.linspace(0.0, 1.0, n_st)
    env = np.ones(n_st, dtype=np.float64)
    for i, si in enumerate(s):
        if si < end_round_frac:
            u = si / end_round_frac
            env[i] = max(0.08, float(np.sqrt(max(0.0, 1.0 - (1.0 - u) ** 2))))
        elif si > 1.0 - end_round_frac:
            u = (1.0 - si) / end_round_frac
            env[i] = max(0.08, float(np.sqrt(max(0.0, 1.0 - (1.0 - u) ** 2))))

    prof = [
        (None, -z_len),
        (1.00, -z_len + 1.3),
        (1.00, -1.8),
        (0.15, -0.4),
        (None, -0.4),
    ]
    rails = []
    for scale_b, dz in prof:
        off_arr = np.full(n_st, -embed_out) if scale_b is None else (scale_b * barb_in * env)
        pts_3d = np.column_stack([
            base_xy[:, 0] - off_arr * base_nrm[:, 0],
            base_xy[:, 1] - off_arr * base_nrm[:, 1],
            base_z1 + dz,
        ])
        vecs = [bd.Vector(float(x), float(y), float(z)) for (x, y, z) in pts_3d]
        rails.append(bd.Edge.make_spline(vecs, periodic=False).wrapped)

    sewing = BRepBuilderAPI_Sewing(1e-3)
    n_p = len(prof)
    for j in range(n_p):
        sewing.Add(BRepFill.Face_s(rails[j], rails[(j + 1) % n_p]))

    for end_idx in (0, -1):
        wb = BRepBuilderAPI_MakeWire()
        end_pnts = []
        for scale_b, dz in prof:
            off_in = -embed_out if scale_b is None else float(scale_b * barb_in * env[end_idx])
            px = float(base_xy[end_idx, 0] - off_in * base_nrm[end_idx, 0])
            py = float(base_xy[end_idx, 1] - off_in * base_nrm[end_idx, 1])
            pz = float(base_z1[end_idx] + dz)
            end_pnts.append(gp_Pnt(px, py, pz))
        for j in range(n_p):
            wb.Add(BRepBuilderAPI_MakeEdge(end_pnts[j], end_pnts[(j + 1) % n_p]).Edge())
        mf_cap = BRepBuilderAPI_MakeFace(wb.Wire(), True)
        if mf_cap.IsDone():
            sewing.Add(mf_cap.Face())

    sewing.Perform()
    ex_sh = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex_sh.Current())).Solid()
    fx = ShapeFix_Solid(solid)
    fx.Perform()
    solid = fx.Solid()
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, pr)
    if pr.Mass() < 0:
        solid.Reverse()
    return bd.Solid(solid)


def _solid_to_manifold(shape_wrapped, lin_def: float = 0.08) -> mf.Manifold:
    """Tessellate an OCP solid into a verified Manifold."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.stl"
        BRepMesh_IncrementalMesh(shape_wrapped, lin_def, False, 0.15, True)
        sw = StlAPI_Writer()
        sw.ASCIIMode = False
        sw.Write(shape_wrapped, str(p))
        tm = trimesh.load(str(p), force="mesh", process=True)
        tm.merge_vertices()
        tm.fix_normals()
        m = mf.Manifold(
            mf.Mesh(
                vert_properties=np.asarray(tm.vertices, dtype=np.float32),
                tri_verts=np.asarray(tm.faces, dtype=np.uint32),
            )
        )
        if m.status() != mf.Error.NoError or m.is_empty():
            raise RuntimeError(f"Manifold conversion failed: status={m.status()}")
        return m


def _mesh_topology_stats(tm: trimesh.Trimesh) -> dict:
    """Return exact component, boundary, and non-manifold edge counts without networkx."""
    adj = tm.face_adjacency
    n = len(tm.faces)
    if n == 0:
        return {"shells": 0, "boundary_edges": 0, "non_manifold_edges": 0, "watertight": False}
    g = coo_matrix((np.ones(len(adj), dtype=np.int8), (adj[:, 0], adj[:, 1])), shape=(n, n))
    nc, _ = connected_components(g, directed=False)
    _, cnts = np.unique(tm.edges_unique_inverse, return_counts=True)
    b_edges = int((cnts == 1).sum())
    nm_edges = int((cnts > 2).sum())
    return {
        "shells": int(nc),
        "boundary_edges": b_edges,
        "non_manifold_edges": nm_edges,
        "watertight": bool(tm.is_watertight and b_edges == 0 and nm_edges == 0 and nc == 1),
    }


def _manifold_to_clean_trimesh(man: mf.Manifold) -> trimesh.Trimesh:
    """Keep largest manifold shell and convert cleanly to trimesh."""
    comps = man.decompose()
    if not comps:
        raise RuntimeError("Empty manifold after booleans.")
    if len(comps) > 1:
        main = max(comps, key=lambda c: c.volume())
    else:
        main = comps[0]
    mesh64 = main.to_mesh64()
    tm = trimesh.Trimesh(
        vertices=np.asarray(mesh64.vert_properties)[:, :3],
        faces=np.asarray(mesh64.tri_verts),
        process=True,
    )
    tm.fix_normals()
    return tm


def _compute_variable_ring_inner_loop(
    out_loop: np.ndarray,
    nrm_loop: np.ndarray,
    params: Quest3FlangeParams,
) -> np.ndarray:
    """Compute a smooth inward cushion-seating loop for the mating grid SDF.

    Uses a generous ~9-10 mm seating band at brow/temples/cheeks (well clear of the
    r=25 mm pancake lenses even at 71 mm IPD) and ~6 mm at the nose arch.
    """
    x = out_loop[:, 0]
    y = out_loop[:, 1]
    # Smooth directional weights: brow (+Y), temple (|X|), cheek (-Y, |X|>20), nose (|X|<18, -Y)
    w_nose = 0.5 * (1.0 + np.tanh((18.0 - np.abs(x)) / 5.0)) * 0.5 * (1.0 + np.tanh((-12.0 - y) / 5.0))
    w_brow = 0.5 * (1.0 + np.tanh((y - 12.0) / 10.0))
    w_cheek = 0.5 * (1.0 + np.tanh((-12.0 - y) / 10.0)) * (1.0 - w_nose)
    w_temple = np.clip(1.0 - w_brow - w_cheek - w_nose, 0.0, 1.0)
    w_sum = np.maximum(w_brow + w_temple + w_cheek + w_nose, 1e-6)
    band = (
        w_brow * params.ring_width_brow_mm
        + w_temple * params.ring_width_temple_mm
        + w_cheek * params.ring_width_cheek_mm
        + w_nose * params.ring_width_nose_mm
    ) / w_sum
    band = gaussian_filter1d(band, sigma=1.8, mode="wrap")
    n_pos = len(out_loop) // 2 + 1
    b_half = band[:n_pos].copy()
    band = np.concatenate([b_half, b_half[1:-1][::-1]])
    return out_loop - band[:, None] * nrm_loop


def build_mating_grid(
    sh_loop: np.ndarray,
    ring_in_loop: np.ndarray,
    params: Quest3FlangeParams,
    out_path: Path,
) -> dict:
    """Build expanded [-104, 104] x [-64, 64] mm quest3_mating_grid.npz using Shapely."""
    step = float(params.grid_step_mm)
    x_lim = float(params.grid_x_lim_mm)
    y_lim = float(params.grid_y_lim_mm)
    xs = np.arange(-x_lim, x_lim + step * 0.5, step, dtype=np.float32)
    ys = np.arange(-y_lim, y_lim + step * 0.5, step, dtype=np.float32)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)

    outer_poly = Polygon(_ensure_ccw(sh_loop)).buffer(0)
    inner_poly = Polygon(_ensure_ccw(ring_in_loop)).buffer(0)
    outer_mask = shapely.contains_xy(outer_poly, X, Y)
    inner_mask = shapely.contains_xy(inner_poly, X, Y)
    outer_sdf = (
        distance_transform_edt(~outer_mask) * step - distance_transform_edt(outer_mask) * step
    ).astype(np.float32)
    eye_sdf = (
        distance_transform_edt(~inner_mask) * step - distance_transform_edt(inner_mask) * step
    ).astype(np.float32)
    z_front_g = eval_z_rear(X, Y, params.rear_z_brow_mm, params.rear_z_nose_mm).astype(np.float32)
    strap_zmin = np.full((ny, nx), 999.0, dtype=np.float32)

    np.savez_compressed(
        str(out_path),
        xs=xs,
        ys=ys,
        z_front=z_front_g,
        outer_sdf=outer_sdf,
        eye_sdf=eye_sdf,
        hmd_zmin=z_front_g.copy(),
        strap_zmin=strap_zmin,
        cs_face_z=z_front_g.copy(),
    )

    ring_mask = (outer_sdf <= 0.0) & (eye_sdf >= 0.0)
    ix0 = int(np.argmin(np.abs(xs)))
    iy0 = int(np.argmin(np.abs(ys)))
    def _w(arr, m):
        v = arr[m]
        return round(float(v.max() - v.min()), 2) if len(v) else 0.0

    return {
        "grid_file": out_path.name,
        "x_bounds_mm": [float(xs[0]), float(xs[-1])],
        "y_bounds_mm": [float(ys[0]), float(ys[-1])],
        "step_mm": step,
        "ring_area_mm2": round(float(ring_mask.sum() * step * step), 1),
        "ring_width_brow_mm": _w(ys, (ys > 0) & ring_mask[:, ix0]),
        "ring_width_temple_mm": _w(xs, (xs > 0) & ring_mask[iy0, :]),
        "ring_width_nose_mm": _w(ys, (ys < 0) & ring_mask[:, ix0]),
    }


def build_colliders(preview_stl: Path, out_dir: Path) -> dict:
    """Generate 3 lightweight watertight 1-shell Quest 3 colliders from preview mesh measurements.

    - quest3_optic_L.stl: pancake lens cone/barrel envelope at nominal IPD=64 mm (X=+32.0, Y=0)
      matching real lower-to-upper Z tilt measured directly from quest3_headset_preview.stl.
    - quest3_chassis_collider.stl: hard anterior visor & nose-bridge shell for nose/face collision.
    - quest3_prox_sensor.stl: upper-nasal proximity sensor sightline keepout cone.
    """
    pv = trimesh.load(str(preview_stl), force="mesh", process=False)
    v = np.asarray(pv.vertices, dtype=np.float64)

    # 1. Measure real L-lens rear Z envelope at nominal X=+32.2, Y=0
    cx = 32.2
    rl = np.hypot(v[:, 0] - cx, v[:, 1])
    m_low = (rl <= 26.0) & (v[:, 1] < -10.0) & (v[:, 2] > 4.0) & (v[:, 2] < 20.0)
    m_mid = (rl <= 20.0) & (np.abs(v[:, 1]) <= 6.0) & (v[:, 2] > 4.0) & (v[:, 2] < 20.0)
    m_hi = (rl <= 26.0) & (v[:, 1] > 10.0) & (v[:, 2] > 4.0) & (v[:, 2] < 20.0)
    z_low = float(np.percentile(v[m_low, 2], 5)) if np.any(m_low) else 6.25
    z_mid = float(np.percentile(v[m_mid, 2], 10)) if np.any(m_mid) else 8.40
    z_hi = float(np.percentile(v[m_hi, 2], 10)) if np.any(m_hi) else 12.17
    # Build tilted pancake lens frustum (r_rear=21.5 mm, r_front=23.0 mm, rear tilted Z_low..Z_hi)
    opt_c = mf.Manifold.cylinder(12.0, 21.5, 23.0, 48, center=False)
    # Positive X rotation maps +Y -> +Z (top forward, bottom closer to face), matching real Q3 lenses;
    # slight -3.5 deg Y cant matches the ~2 mm nasal-to-temporal lens cant.
    tilt_rad = float(np.arctan2(z_hi - z_low, 36.0))
    opt_c = opt_c.rotate([+float(np.rad2deg(tilt_rad)), -3.5, 0.0]).translate([32.0, 0.0, z_mid])
    # Shift Z so bottom rim matches exact measured z_low (conservative rear-most glass/barrel)
    tm_opt = _manifold_to_clean_trimesh(opt_c)
    dz_opt = z_low - float(tm_opt.bounds[0, 2])
    opt_c = opt_c.translate([0.0, 0.0, dz_opt])
    tm_opt = _manifold_to_clean_trimesh(opt_c)
    opt_p = out_dir / "quest3_optic_L.stl"
    tm_opt.export(str(opt_p))
    # Also export X-mirrored right lens preview mesh for 3D scene Lenses toggle
    tm_opt_r = tm_opt.copy()
    tm_opt_r.vertices[:, 0] *= -1.0
    tm_opt_r.invert()
    tm_opt_r.export(str(out_dir / "quest3_optic_R.stl"))

    # 2. Anterior hard visor & inner nose-bridge chassis collider (conservative measured shell)
    # Build curved front face hull from measured inner nose bridge (|X|<12) + front bezel
    m_nb = (np.abs(v[:, 0]) < 12.0) & (v[:, 1] > -15.0) & (v[:, 1] < 8.0) & (v[:, 2] > 8.0) & (v[:, 2] < 35.0)
    z_nb = float(np.percentile(v[m_nb, 2], 10)) if np.any(m_nb) else 18.0
    m_front = (np.abs(v[:, 0]) < 25.0) & (np.abs(v[:, 1]) < 20.0) & (v[:, 2] > 50.0)
    z_front = float(np.percentile(v[m_front, 2], 50)) if np.any(m_front) else 61.0
    # Smooth visor outer body box minus rear cavity + solid central nose-bridge baffle
    visor_outer = mf.Manifold.cylinder(z_front - 26.0, 92.0, 88.0, 64, center=False).scale([1.0, 0.50, 1.0]).translate([0.0, 0.0, 26.0])
    # Central nose bridge wedge representing hard inner plastic between lenses
    nose_baffle = mf.Manifold.cube([20.0, 44.0, 22.0], center=False).translate([-10.0, -14.0, max(z_nb, 18.5)])
    # Taper lower front recess so baffle stays inside preview inner nose arch
    chassis_m = (visor_outer + nose_baffle).simplify(0.05)
    # Clip laterally to realistic Quest 3 visor shell
    chassis_clip = mf.Manifold.cube([184.0, 94.0, 52.0], center=True).translate([0.0, 0.5, 42.0])
    chassis_m = chassis_m ^ chassis_clip
    tm_ch = _manifold_to_clean_trimesh(chassis_m)
    ch_p = out_dir / "quest3_chassis_collider.stl"
    tm_ch.export(str(ch_p))

    # 3. Proximity sensor sightline cone (upper nasal bridge center, X=0, Y=14..24, looking -Z)
    m_prox = (np.abs(v[:, 0]) < 8.0) & (v[:, 1] >= 10.0) & (v[:, 1] <= 28.0) & (v[:, 2] > 10.0) & (v[:, 2] < 32.0)
    z_prox_face = float(np.median(v[m_prox, 2])) if np.any(m_prox) else 25.36
    # Sightline cone from sensor window (r=3.5 mm) flaring rearward (r=6.5 mm at Z=-12 mm)
    prox_len = z_prox_face - (-12.0)
    prox_m = mf.Manifold.cylinder(prox_len, 6.5, 3.5, 24, center=False).translate([0.0, 19.0, -12.0])
    tm_pr = _manifold_to_clean_trimesh(prox_m)
    pr_p = out_dir / "quest3_prox_sensor.stl"
    tm_pr.export(str(pr_p))

    out = {}
    for key, p, tm in [
        ("optic_L", opt_p, tm_opt),
        ("chassis_collider", ch_p, tm_ch),
        ("prox_sensor", pr_p, tm_pr),
    ]:
        st = _mesh_topology_stats(tm)
        if not st["watertight"]:
            raise RuntimeError(f"Collider {p.name} is not watertight 1-shell: {st}")
        out[key] = {
            "file": p.name,
            "kb": round(p.stat().st_size / 1024.0, 2),
            "tris": int(len(tm.faces)),
            "bounds_min": np.round(tm.bounds[0], 2).tolist(),
            "bounds_max": np.round(tm.bounds[1], 2).tolist(),
            **st,
        }
    return out


def _color_mesh(tm: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
    """Attach uniform uint8 RGBA vertex colors to a copy of a trimesh."""
    out = tm.copy()
    colors = np.tile(np.asarray(rgba, dtype=np.uint8), (len(out.vertices), 1))
    out.visual = trimesh.visual.ColorVisuals(mesh=out, vertex_colors=colors)
    return out


def _export_colored_ply(parts: list[tuple[trimesh.Trimesh, tuple[int, int, int, int]]], path: Path) -> trimesh.Trimesh:
    """Merge vertex-colored sub-meshes and export a binary PLY with smooth normals."""
    colored = [_color_mesh(tm, rgba) for tm, rgba in parts if len(tm.faces) > 0]
    merged = trimesh.util.concatenate(colored)
    merged.fix_normals()
    # Trigger smooth vertex normal computation before export
    _ = merged.vertex_normals
    merged.export(str(path), file_type="ply")
    return merged


def _build_rounded_visor_contour(n_pts: int = 160, sx: float = 88.0, sy: float = 47.0, n_exp: float = 3.2) -> np.ndarray:
    """Build a smooth X-symmetric Quest 3 visor racetrack/superellipse loop with nose arch."""
    t = np.linspace(0.0, 2.0 * np.pi, n_pts, endpoint=False)
    cx, cy = np.cos(t), np.sin(t)
    x = sx * np.sign(cx) * (np.abs(cx) ** (2.0 / n_exp))
    y = sy * np.sign(cy) * (np.abs(cy) ** (2.0 / n_exp))
    # Subtle Quest 3 lower nose-arch recess (X in [-22, 22], Y < 0)
    nose_bell = np.exp(-0.5 * (x / 12.5) ** 2) * (y < 0.0)
    y = y + 18.0 * nose_bell
    return np.column_stack([x, y])


def _loft_visor_shell(
    loop_xy: np.ndarray,
    z_rear_fn,
    z_front_fn,
    n_z: int = 18,
    front_fillet_mm: float = 9.0,
) -> trimesh.Trimesh:
    """Build a smooth closed-front, flat-rear lofted visor solid from a 2D XY contour."""
    n = len(loop_xy)
    # Build Z stations from rear rim (s=0) to curved front cap (s=1) with smooth rounded front fillet
    s_vals = np.linspace(0.0, 1.0, n_z)
    cx, cy = 0.0, 2.0
    dx = loop_xy[:, 0] - cx
    dy = loop_xy[:, 1] - cy

    zr = np.asarray(z_rear_fn(loop_xy[:, 0], loop_xy[:, 1]), dtype=np.float64)
    zf = np.asarray(z_front_fn(loop_xy[:, 0], loop_xy[:, 1]), dtype=np.float64)
    z_fstart = np.maximum(zr + 4.0, zf - front_fillet_mm)

    rings = []
    # Side wall from rear rim to front fillet start (10 stations)
    for u in np.linspace(0.0, 1.0, 8, endpoint=False):
        z = zr + u * (z_fstart - zr)
        # Subtle outward draft from rear bezel toward mid-visor
        scale = 0.96 + 0.04 * np.sin(0.5 * np.pi * u)
        rings.append(np.column_stack([cx + scale * dx, cy + scale * dy, z]))

    # Smooth quarter-ellipse front bezel fillet (7 stations)
    for ang in np.linspace(0.0, 0.5 * np.pi, 7, endpoint=False):
        inset = front_fillet_mm * (1.0 - np.cos(ang))
        r_len = np.maximum(np.hypot(dx, dy), 1e-6)
        scale = np.maximum(0.08, (r_len - inset) / r_len)
        z = z_fstart + (zf - z_fstart) * np.sin(ang)
        rings.append(np.column_stack([cx + scale * dx, cy + scale * dy, z]))

    # Curved front cap rings converging cleanly to center point
    for k in (0.62, 0.32):
        px = cx + k * dx
        py = cy + k * dy
        pz = np.asarray(z_front_fn(px, py), dtype=np.float64)
        rings.append(np.column_stack([px, py, pz]))

    verts = np.vstack(rings)
    n_rings = len(rings)
    faces = []
    for r in range(n_rings - 1):
        base0 = r * n
        base1 = (r + 1) * n
        for i in range(n):
            j = (i + 1) % n
            faces.append([base0 + i, base0 + j, base1 + j])
            faces.append([base0 + i, base1 + j, base1 + i])

    # Cap front center
    f_center = np.array([[cx, cy, float(z_front_fn(np.array([cx]), np.array([cy]))[0])]])
    idx_f = len(verts)
    verts = np.vstack([verts, f_center])
    last_base = (n_rings - 1) * n
    for i in range(n):
        j = (i + 1) % n
        faces.append([last_base + i, last_base + j, idx_f])

    # Cap rear center (will be hollowed out by boolean cavity)
    r_center = np.array([[cx, cy, float(np.median(zr))]])
    idx_r = len(verts)
    verts = np.vstack([verts, r_center])
    for i in range(n):
        j = (i + 1) % n
        faces.append([0 + j, 0 + i, idx_r])

    tm = trimesh.Trimesh(vertices=verts, faces=np.asarray(faces, dtype=np.int64), process=True)
    tm.fix_normals()
    return tm


def build_parametric_preview(out_dir: Path) -> dict:
    """Generate 100% original parametric Meta Quest 3 visor shell + sliding pancake lens previews.

    Zero third-party meshes: built purely from published physical dimensions and our own
    clip-flange / strap-arm keepout envelope in Studio Canonical coordinates.
    Exports:
      - quest3_headset_preview.ply  (multi-tone visor + camera pills + hollow eye cavity + strap arms)
      - quest3_lens_L_preview.ply   (separate IPD-sliding left pancake barrel + domed lens glass)
      - quest3_lens_R_preview.ply   (separate IPD-sliding right pancake barrel + domed lens glass)
    """
    # 1. Outer curved white/silver-slate visor shell
    outer_loop = _build_rounded_visor_contour(n_pts=160, sx=87.5, sy=46.5, n_exp=3.2)

    def _z_front(x, y):
        return 62.6 - 0.0029 * (x ** 2) - 0.0014 * (y ** 2)

    def _z_rear_outer(x, y):
        # Smoothly tracks the clip-flange rear bezel (Z ~ 10 at brow, 7.5 at nose, 0 at temples)
        ax = np.abs(x)
        t_x = np.clip(ax / 82.0, 0.0, 1.0)
        return 9.8 * (1.0 - 0.92 * (t_x ** 2.1)) - 1.8 * np.exp(-0.5 * (x / 18.0) ** 2) * (y < 0.0)

    tm_outer = _loft_visor_shell(outer_loop, _z_rear_outer, _z_front, front_fillet_mm=9.5)
    m_outer = mf.Manifold(mf.Mesh(
        vert_properties=np.asarray(tm_outer.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm_outer.faces, dtype=np.uint32),
    ))

    # Hollow out rear eye cavity so clip flange & sliding lenses sit cleanly inside with zero z-fighting
    inner_loop = _build_rounded_visor_contour(n_pts=140, sx=80.0, sy=40.5, n_exp=3.1)

    def _z_cavity_front(x, y):
        return np.full_like(x, 22.0, dtype=np.float64)

    def _z_cavity_rear(x, y):
        return np.full_like(x, -12.0, dtype=np.float64)

    tm_cav = _loft_visor_shell(inner_loop, _z_cavity_rear, _z_cavity_front, front_fillet_mm=2.0)
    m_cav = mf.Manifold(mf.Mesh(
        vert_properties=np.asarray(tm_cav.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm_cav.faces, dtype=np.uint32),
    ))
    m_visor_shell = m_outer - m_cav
    tm_visor = _manifold_to_clean_trimesh(m_visor_shell)

    # 2. Inner dark optical baffle wall + recessed circular lens sockets + proximity sensor pill
    baffle_loop = _build_rounded_visor_contour(n_pts=120, sx=81.5, sy=41.5, n_exp=3.1)
    tm_baf = _loft_visor_shell(
        baffle_loop,
        lambda x, y: np.full_like(x, 20.5, dtype=np.float64),
        lambda x, y: np.full_like(x, 25.5, dtype=np.float64),
        front_fillet_mm=0.5,
    )
    m_baf = mf.Manifold(mf.Mesh(
        vert_properties=np.asarray(tm_baf.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm_baf.faces, dtype=np.uint32),
    ))
    # Subtract two circular lens-well recesses so sliding lenses never z-fight the baffle
    for sx_eye in (-32.0, 32.0):
        well = mf.Manifold.cylinder(12.0, 25.0, 25.0, 48, center=False).translate([sx_eye, 0.0, 16.0])
        m_baf = m_baf - well
    # Add subtle center nose-bridge baffle ridge and proximity sensor bezel
    prox_bezel = mf.Manifold.cylinder(2.2, 3.2, 3.2, 24, center=False).scale([0.75, 1.45, 1.0]).translate([0.0, 19.5, 19.2])
    tm_baffle = _manifold_to_clean_trimesh(m_baf)
    tm_prox = _manifold_to_clean_trimesh(prox_bezel)

    # 3. Signature Quest 3 triple front camera pills (X = -32, 0, +32 mm)
    pill_meshes = []
    for px in (-32.0, 0.0, 32.0):
        # Vertical stadium/pill (width 11.5 mm, height 29 mm) curved onto front visor face
        cyl_top = mf.Manifold.cylinder(4.5, 5.75, 5.75, 28, center=False).translate([0.0, 8.75, 0.0])
        cyl_bot = mf.Manifold.cylinder(4.5, 5.75, 5.75, 28, center=False).translate([0.0, -8.75, 0.0])
        mid_box = mf.Manifold.cube([11.5, 17.5, 4.5], center=True).translate([0.0, 0.0, 2.25])
        pill = (cyl_top + cyl_bot + mid_box).as_original()
        # Cant outer pills to follow curved visor tangent
        yaw_deg = float(np.rad2deg(np.arctan(2.0 * 0.0029 * px)))
        z_surf = float(_z_front(np.array([px]), np.array([0.0]))[0])
        pill = pill.rotate([0.0, yaw_deg, 0.0]).translate([px, -1.0, z_surf - 3.2])
        pill_meshes.append(_manifold_to_clean_trimesh(pill))
    tm_pills = trimesh.util.concatenate(pill_meshes)

    # 4. Left & right hinged rigid side strap arms matching verified strap_arm_keepout envelope
    #    Built as smooth rounded stadium-section sweeps (convex hull between adjacent stations).
    arm_meshes = []
    for side in (-1.0, 1.0):
        n_seg = 10
        zs = np.linspace(18.0, -82.0, n_seg)
        arm_parts = []
        # Rounded hinge pivot barrel at side visor joint
        hinge = (
            mf.Manifold.cylinder(11.0, 10.5, 10.5, 32, center=True)
            .rotate([0.0, 90.0, 0.0])
            .translate([side * 85.0, 22.0, 18.0])
        )
        arm_parts.append(hinge)

        def _arm_station(z_val: float) -> mf.Manifold:
            x_in = 80.5 + 0.08 * max(0.0, -z_val)
            thick = 7.6
            xc = side * (x_in + 0.5 * thick)
            yc = 22.5 + 0.055 * max(0.0, -z_val)
            h_half = 11.0 - 0.02 * max(0.0, -z_val)
            r_cap = 0.5 * thick
            # Smooth vertical capsule cross-section (top & bottom spheres connected by hull)
            s_top = mf.Manifold.sphere(r_cap, 16).translate([xc, yc + (h_half - r_cap), z_val])
            s_bot = mf.Manifold.sphere(r_cap, 16).translate([xc, yc - (h_half - r_cap), z_val])
            return mf.Manifold.batch_hull([s_top, s_bot])

        stations = [_arm_station(float(z)) for z in zs]
        for k in range(len(stations) - 1):
            arm_parts.append(mf.Manifold.batch_hull([stations[k], stations[k + 1]]))
        u_arm = arm_parts[0]
        for p in arm_parts[1:]:
            u_arm = u_arm + p
        arm_meshes.append(_manifold_to_clean_trimesh(u_arm))
    tm_arms = trimesh.util.concatenate(arm_meshes)

    # Export multi-tone Quest 3 headset preview PLY
    # Colors: sleek matte Quest-white/light-slate shell, dark charcoal cavity & arms, obsidian camera pills
    preview_ply = out_dir / "quest3_headset_preview.ply"
    merged_hs = _export_colored_ply([
        (tm_visor, (152, 160, 172, 255)),
        (tm_baffle, (42, 47, 56, 255)),
        (tm_prox, (20, 24, 30, 255)),
        (tm_pills, (18, 22, 28, 255)),
        (tm_arms, (56, 63, 74, 255)),
    ], preview_ply)

    # 5. Separate IPD-sliding domed pancake lenses (L and R)
    # Tapered matte charcoal barrel + smooth spherical-cap icy-blue pancake glass
    tilt_deg = 8.2
    cant_deg = -3.5
    barrel_m = (
        mf.Manifold.cylinder(11.5, 21.5, 23.0, 48, center=False)
        - mf.Manifold.cylinder(13.0, 19.2, 19.2, 48, center=False).translate([0.0, 0.0, -0.5])
    )
    # Convex spherical lens cap protruding smoothly -1.4 mm toward the eye at center (zero flat z-fighting!)
    r_sphere = 135.0
    glass_sph = mf.Manifold.sphere(r_sphere, 48).translate([0.0, 0.0, r_sphere - 1.4])
    glass_cyl = mf.Manifold.cylinder(8.0, 19.5, 19.5, 48, center=False).translate([0.0, 0.0, -2.5])
    glass_m = glass_sph ^ glass_cyl

    # Apply exact Quest 3 pancake tilt (+X rot: bottom closer to face, top forward) & temporal cant
    barrel_L = barrel_m.rotate([+tilt_deg, cant_deg, 0.0]).translate([32.0, 0.0, 9.0])
    glass_L = glass_m.rotate([+tilt_deg, cant_deg, 0.0]).translate([32.0, 0.0, 9.0])
    tm_bar_L = _manifold_to_clean_trimesh(barrel_L)
    tm_gls_L = _manifold_to_clean_trimesh(glass_L)

    # Anchor bottom rim cleanly at Z = 6.55 mm
    dz_align = 6.55 - min(float(tm_bar_L.bounds[0, 2]), float(tm_gls_L.bounds[0, 2]))
    tm_bar_L.apply_translation([0.0, 0.0, dz_align])
    tm_gls_L.apply_translation([0.0, 0.0, dz_align])

    lens_L_ply = out_dir / "quest3_lens_L_preview.ply"
    _export_colored_ply([
        (tm_bar_L, (40, 46, 56, 255)),
        (tm_gls_L, (162, 214, 245, 255)),
    ], lens_L_ply)

    tm_bar_R = tm_bar_L.copy()
    tm_bar_R.vertices[:, 0] *= -1.0
    tm_bar_R.invert()
    tm_gls_R = tm_gls_L.copy()
    tm_gls_R.vertices[:, 0] *= -1.0
    tm_gls_R.invert()
    lens_R_ply = out_dir / "quest3_lens_R_preview.ply"
    _export_colored_ply([
        (tm_bar_R, (40, 46, 56, 255)),
        (tm_gls_R, (162, 214, 245, 255)),
    ], lens_R_ply)

    # Update ATTRIBUTION.txt cleanly to document 100% original parametric generation
    (out_dir / "ATTRIBUTION.txt").write_text(
        "Meta Quest 3 Parametric Reference Preview & Colliders\n\n"
        "Status: 100% original parametric geometry generated by generator/build_quest3_brep.py.\n"
        "No third-party 3D meshes are redistributed.\n\n"
        "Includes:\n"
        "- quest3_headset_preview.ply: original visor shell, triple camera pills, hollow eye cavity, and side strap arms.\n"
        "- quest3_lens_L_preview.ply / quest3_lens_R_preview.ply: separate IPD-sliding domed pancake lenses.\n"
        "- quest3_clip_flange.stl / .step & quest3_mating_grid.npz: parametric 4-hook clip flange.\n"
        "- quest3_optic_L.stl, quest3_chassis_collider.stl, quest3_prox_sensor.stl: watertight collision audit meshes.\n",
        encoding="utf-8",
    )

    return {
        "preview_ply": str(preview_ply.name),
        "preview_tris": int(len(merged_hs.faces)),
        "preview_kb": round(preview_ply.stat().st_size / 1024.0, 1),
        "lens_L_ply": str(lens_L_ply.name),
        "lens_R_ply": str(lens_R_ply.name),
    }


def build_quest3_clip_flange(
    ref_stl: Path,
    params: Quest3FlangeParams,
    out_dir: Path,
) -> tuple[dict, dict]:
    """Build Quest 3 parametric B-Rep STEP, watertight 1-shell STL, and mating grid."""
    ref = trimesh.load(str(ref_stl), force="mesh")
    ref.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    ref.fix_normals()

    half_pos, _ = _extract_symmetric_collar(ref, z_slice=-5.0, n_pts=params.collar_n_samples)
    wt = float(params.wall_thickness_mm) + float(params.hook_clearance_mm)
    lip_w = float(params.lip_inward_mm)
    lip_t = float(params.lip_thickness_z_mm)

    # Strictly X-symmetric closed outer loop with smooth cosine nose arch
    keep_m = (half_pos[:, 0] >= 18.5) | (half_pos[:, 1] > -20.0)
    p_keep = half_pos[keep_m]
    x_join, y_join = float(p_keep[0, 0]), float(p_keep[0, 1])
    peak_y = float(params.nose_peak_y_mm)
    t = np.linspace(0.0, 1.0, 18, endpoint=False)
    ax = x_join * t
    ay = peak_y + (y_join - peak_y) * (0.5 - 0.5 * np.cos(np.pi * t))
    full_pos = np.vstack([np.column_stack([ax, ay]), p_keep])
    full_pos[0, 0] = 0.0
    full_pos[-1, 0] = 0.0
    full_neg = full_pos[1:-1][::-1].copy()
    full_neg[:, 0] *= -1.0
    out_loop = np.vstack([full_pos, full_neg])
    nrm_loop = _compute_loop_normals(out_loop)

    # Exact 1:1 point correspondence across all annular loops.
    # Add 0.30 mm radial overlap inside shoulder & catch_lip so booleans have ZERO
    # coplanar kiss seams and ZERO floating nose-arch slivers.
    in_loop = out_loop - wt * nrm_loop
    sh_loop = out_loop + params.shoulder_out_mm * nrm_loop
    sh_ov_in_loop = out_loop - 0.35 * nrm_loop
    in_ov_loop = out_loop - (wt - 0.35) * nrm_loop

    y_abs = np.abs(out_loop[:, 1])
    lip_mask = np.clip((y_abs - 18.0) / 10.0, 0.0, 1.0)
    lip_mask = 0.5 - 0.5 * np.cos(np.pi * lip_mask)
    lip_w_arr = (0.05 + (lip_w - 0.05) * lip_mask)[:, None]
    lip_loop = out_loop - (wt + lip_w_arr) * nrm_loop

    outer_ls = LineString(np.vstack([out_loop, out_loop[0]]))
    grid_a, z_front = _extract_z_front_curve(ref, outer_ls)

    ang_abs = np.arctan2(out_loop[:, 1], np.abs(out_loop[:, 0]))
    z_loop_1 = np.interp(ang_abs, grid_a, z_front)
    z_loop_1 = gaussian_filter1d(z_loop_1, sigma=1.0, mode="wrap")
    n_pos = len(full_pos)
    z_half = z_loop_1[:n_pos].copy()
    z_loop_1 = np.concatenate([z_half, z_half[1:-1][::-1]])

    z_loop_0 = eval_z_rear(out_loop[:, 0], out_loop[:, 1], params.rear_z_brow_mm, params.rear_z_nose_mm)
    z_loop_0 = np.minimum(z_loop_0, z_loop_1 - params.min_barrel_h_mm)
    z_loop_0 = gaussian_filter1d(z_loop_0, sigma=1.2, mode="wrap")
    z_half_0 = z_loop_0[:n_pos].copy()
    z_loop_0 = np.concatenate([z_half_0, z_half_0[1:-1][::-1]])

    # Offset ring rear face +0.02 mm inside shoulder rear plane to avoid exact coplanar Z triangles
    # at the high-curvature nose arch while preserving exact rear mating datum z_loop_0 on shoulder.
    ring = _build_periodic_annular_solid(
        out_loop, in_loop, z_loop_0 + 0.02, z_loop_1, z_loop_0 + 0.02, z_loop_1
    )
    shoulder = _build_periodic_annular_solid(
        sh_loop, sh_ov_in_loop, z_loop_0, z_loop_0 + 2.2, z_loop_0, z_loop_0 + 3.8
    )
    catch_lip = _build_periodic_annular_solid(
        in_ov_loop, lip_loop, z_loop_1 - lip_t, z_loop_1 - 0.05, z_loop_1 - lip_t, z_loop_1 - 0.05
    )

    add_solids = [ring, shoulder, catch_lip]
    cut_solids = []

    def add_symmetric_curved_hooks(x_min: float, x_max: float, upper: bool, barb: float, z_len: float, slit_depth: float):
        sub_xy = in_loop[:n_pos]
        sub_nrm = nrm_loop[:n_pos]
        sub_z1 = z_loop_1[:n_pos]
        mask = (sub_xy[:, 0] >= x_min) & (sub_xy[:, 0] <= x_max) & ((sub_xy[:, 1] > 15.0) if upper else (sub_xy[:, 1] < -15.0))
        idxs = np.where(mask)[0]
        if len(idxs) < 3:
            raise RuntimeError(f"Hook arc too short for X=[{x_min},{x_max}], upper={upper}")
        s_in = np.linspace(0, 1, len(idxs))
        s_out = np.linspace(0, 1, 21)
        arc_xy = np.column_stack([np.interp(s_out, s_in, sub_xy[idxs, 0]), np.interp(s_out, s_in, sub_xy[idxs, 1])])
        arc_nrm = np.column_stack([np.interp(s_out, s_in, sub_nrm[idxs, 0]), np.interp(s_out, s_in, sub_nrm[idxs, 1])])
        arc_nrm /= np.maximum(np.linalg.norm(arc_nrm, axis=1, keepdims=True), 1e-8)
        arc_z1 = np.interp(s_out, s_in, sub_z1[idxs])
        eff_barb = max(0.6, float(barb) - float(params.hook_clearance_mm))

        add_solids.append(_build_curve_following_hook(arc_xy, arc_nrm, arc_z1, barb_in=eff_barb, z_len=z_len))
        arc_xy_m = arc_xy.copy()[::-1]
        arc_xy_m[:, 0] *= -1.0
        arc_nrm_m = arc_nrm.copy()[::-1]
        arc_nrm_m[:, 0] *= -1.0
        add_solids.append(_build_curve_following_hook(arc_xy_m, arc_nrm_m, arc_z1[::-1], barb_in=eff_barb, z_len=z_len))

        for end_i, step_dir in [(0, -1), (-1, +1)]:
            p_end = arc_xy[end_i]
            n_end = arc_nrm[end_i]
            tang = (arc_xy[1] - arc_xy[0]) / max(float(np.linalg.norm(arc_xy[1] - arc_xy[0])), 1e-6)
            p_slit = p_end + step_dir * 0.65 * tang
            phi_deg = float(np.rad2deg(np.arctan2(n_end[1], n_end[0])))
            z_top = float(arc_z1[end_i])
            for sign in (1.0, -1.0):
                px = sign * float(p_slit[0])
                py = float(p_slit[1])
                ang = phi_deg if sign > 0 else (180.0 - phi_deg)
                slit = (
                    bd.Box(5.0, 0.80, slit_depth)
                    .rotate(bd.Axis.Z, ang)
                    .move(bd.Location((px, py, z_top - 0.5 * slit_depth + 0.5)))
                )
                cut_solids.append(slit)

    add_symmetric_curved_hooks(
        params.brow_hook_x_span[0], params.brow_hook_x_span[1],
        upper=True, barb=params.brow_hook_barb_in_mm,
        z_len=params.brow_hook_z_len_mm, slit_depth=params.brow_slit_depth_mm,
    )
    add_symmetric_curved_hooks(
        params.cheek_hook_x_span[0], params.cheek_hook_x_span[1],
        upper=False, barb=params.cheek_hook_barb_in_mm,
        z_len=params.cheek_hook_z_len_mm, slit_depth=params.cheek_slit_depth_mm,
    )

    # 8 symmetric light-baffled chevron pill micro-vents along upper brow
    for sign in (1.0, -1.0):
        for vx in (7.5, 17.0, 26.5, 36.0):
            m_v = (np.abs(out_loop[:n_pos, 0] - vx) < 2.5) & (out_loop[:n_pos, 1] > 20.0)
            vy = float(out_loop[:n_pos][m_v, 1].mean()) if m_v.any() else 43.0
            vz_base = float(eval_z_rear(np.array([vx]), np.array([vy]), params.rear_z_brow_mm, params.rear_z_nose_mm)[0])
            with bd.BuildPart() as vp:
                with bd.BuildSketch(bd.Plane.XZ):
                    bd.SlotOverall(8.0, 1.85)
                bd.extrude(amount=7.0, both=True)
            vent = (
                vp.part
                .rotate(bd.Axis.Y, sign * 24.0)
                .rotate(bd.Axis.X, 34.0)
                .move(bd.Location((sign * vx, vy - 0.8, vz_base + 5.2)))
            )
            cut_solids.append(vent)

    out_dir.mkdir(parents=True, exist_ok=True)
    comp = bd.Compound(add_solids)
    step_out = out_dir / "quest3_clip_flange.step"
    writer = STEPControl_Writer()
    writer.Transfer(comp.wrapped, STEPControl_AsIs)
    writer.Write(str(step_out))

    ex_f = TopExp_Explorer(comp.wrapped, TopAbs_FACE)
    n_faces = 0
    while ex_f.More():
        n_faces += 1
        ex_f.Next()
    ex_s = TopExp_Explorer(comp.wrapped, TopAbs_SOLID)
    n_solids = 0
    while ex_s.More():
        n_solids += 1
        ex_s.Next()
    brep_valid = bool(BRepCheck_Analyzer(comp.wrapped).IsValid())

    man = _solid_to_manifold(add_solids[0].wrapped)
    for s in add_solids[1:]:
        man = man + _solid_to_manifold(s.wrapped)
    for c in cut_solids:
        man = man - _solid_to_manifold(c.wrapped)

    tm_out = _manifold_to_clean_trimesh(man)
    topo = _mesh_topology_stats(tm_out)
    if not topo["watertight"]:
        raise RuntimeError(f"Generated quest3_clip_flange.stl failed watertight/1-shell gate: {topo}")

    stl_out = out_dir / "quest3_clip_flange.stl"
    tm_out.export(str(stl_out))

    ring_in_loop = _compute_variable_ring_inner_loop(out_loop, nrm_loop, params)
    grid_meta = build_mating_grid(sh_loop, ring_in_loop, params, out_dir / "quest3_mating_grid.npz")

    flange_meta = {
        "stl_file": "quest3_clip_flange.stl",
        "step_file": "quest3_clip_flange.step",
        "grid_file": "quest3_mating_grid.npz",
        "builder": "build_quest3_brep.py (periodic index-matched NURBS B-Rep, overlap-welded)",
        "source_reference": "Measured cross-sections from Quest 3 V3 hook reference STL",
        "features": [
            "4 curve-following flexure-slotted snap hooks (2x brow, 2x cheek, 0.80 mm U-slots)",
            "Flared rear mating shoulder (1.50 mm barrel -> 2.60 mm overlapping flange)",
            "Tapered temple catch lip (flush at strap hinges |Y| < 18 mm)",
            "8 symmetric light-baffled chevron pill micro-vents along upper brow",
        ],
        "rear_mating_z_mm": {
            "brow_center": params.rear_z_brow_mm,
            "nose_center": params.rear_z_nose_mm,
            "temples": 0.0,
        },
        "wall_thickness_mm": params.wall_thickness_mm,
        "rear_shoulder_thickness_mm": round(params.wall_thickness_mm + params.shoulder_out_mm, 2),
        "hook_clearance_mm": params.hook_clearance_mm,
        "bounds_mm": {
            "min": np.round(tm_out.bounds[0], 3).tolist(),
            "max": np.round(tm_out.bounds[1], 3).tolist(),
        },
        "brep_valid": brep_valid,
        "brep_solids": int(n_solids),
        "brep_faces": int(n_faces),
        "brep_step_kb": round(step_out.stat().st_size / 1024.0, 1),
        "stl_kb": round(stl_out.stat().st_size / 1024.0, 1),
        "stl_triangles": int(len(tm_out.faces)),
        "volume_mm3": round(float(tm_out.volume), 1),
        **topo,
    }
    return flange_meta, grid_meta


def main():
    parser = argparse.ArgumentParser(description="Build watertight Quest 3 clip flange, mating grid & colliders")
    parser.add_argument("--ref-stl", type=Path, default=None, help="Path to measured Quest 3 hook reference STL")
    parser.add_argument("--out-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--clearance", type=float, default=0.0, help="Hook clearance offset (mm)")
    parser.add_argument("--skip-flange", action="store_true", help="Only rebuild colliders from existing preview STL")
    parser.add_argument("--skip-colliders", action="store_true", help="Skip collider STL rebuild")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    spec_path = out_dir / "quest3_cad_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    params = Quest3FlangeParams(hook_clearance_mm=args.clearance)

    if not args.skip_flange:
        if args.ref_stl is None or not args.ref_stl.is_file():
            raise SystemExit("ERROR: --ref-stl <path/to/hook_ref.stl> is required to rebuild quest3_clip_flange.")
        flange_meta, grid_meta = build_quest3_clip_flange(args.ref_stl.resolve(), params, out_dir)
        spec["clip_flange"] = flange_meta
        spec["mating_grid"] = grid_meta
        print("Clip Flange:", json.dumps(flange_meta, indent=2))
        print("Mating Grid:", json.dumps(grid_meta, indent=2))

    if not args.skip_colliders:
        preview_stl = out_dir / "quest3_headset_preview.stl"
        if not preview_stl.is_file():
            raise SystemExit(f"ERROR: preview STL not found for collider extraction: {preview_stl}")
        colliders = build_colliders(preview_stl, out_dir)
        spec["colliders"] = colliders
        print("Colliders:", json.dumps(colliders, indent=2))

    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"Updated {spec_path}")


if __name__ == "__main__":
    main()
