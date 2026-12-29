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
from scipy.interpolate import CubicSpline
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
    shoulder_out_mm: float = 0.00
    cone_height_z_mm: float = 3.20
    hook_clearance_mm: float = 0.00
    lip_inward_mm: float = 1.50
    lip_thickness_z_mm: float = 2.10
    brow_hook_x_span: tuple[float, float] = (18.75, 25.25)
    brow_hook_barb_in_mm: float = 1.80
    brow_hook_z_len_mm: float = 4.50
    brow_slit_depth_mm: float = 5.60
    cheek_hook_x_span: tuple[float, float] = (57.25, 64.75)
    cheek_hook_barb_in_mm: float = 2.10
    cheek_hook_z_len_mm: float = 4.60
    cheek_slit_depth_mm: float = 5.60
    collar_n_samples: int = 240
    grid_x_lim_mm: float = 104.0
    grid_y_lim_mm: float = 64.0
    grid_step_mm: float = 0.50
    ring_width_brow_mm: float = 8.80
    ring_width_temple_mm: float = 8.50
    ring_width_cheek_mm: float = 8.20
    ring_width_nose_mm: float = 1.50
    nose_peak_y_mm: float = -34.80
    temple_notch_y_mm: float = -15.00
    temple_notch_z_center_mm: float = 12.52
    temple_notch_radius_mm: float = 11.00
    rear_z_brow_mm: float = 9.20
    rear_z_nose_mm: float = 6.50
    rear_z_temple_mm: float = -3.50
    min_barrel_h_mm: float = 4.20
    pad_z_shift_brow_mm: float = 10.00
    pad_z_shift_cheek_mm: float = 7.25


def eval_z_rear(
    x_arr: np.ndarray,
    y_arr: np.ndarray,
    rear_z_brow_mm: float = 9.20,
    rear_z_nose_mm: float = 6.50,
    rear_z_temple_mm: float = -3.50,
) -> np.ndarray:
    """Globally C-infinity smooth skull-curved rear mating rim Z(x, y): +9.2 brow, +6.5 nose, -3.5 temples."""
    ax = np.abs(x_arr)
    y_blend = 0.5 * (1.0 + np.tanh(y_arr / 22.0))
    z_midline = rear_z_nose_mm + (rear_z_brow_mm - rear_z_nose_mm) * y_blend
    t = np.clip(ax / 80.5, 0.0, 1.0)
    return rear_z_temple_mm + (z_midline - rear_z_temple_mm) * (1.0 - t * t)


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


def _extract_positive_half_linestring(poly: Polygon) -> LineString:
    """Extract exact +X half open LineString of a symmetric CCW polygon from (0, y_bot) to (0, y_top)."""
    right_box = shapely.box(0.0, -250.0, 250.0, 250.0)
    half_poly = poly.intersection(right_box)
    if isinstance(half_poly, shapely.MultiPolygon):
        half_poly = max(half_poly.geoms, key=lambda g: g.area)
    coords = _ensure_ccw(np.asarray(half_poly.exterior.coords[:-1], dtype=np.float64))
    # Find the vertical X=0 cut segment from (0, y_top) down to (0, y_bot) and take the complementary +X arc
    on_axis = np.abs(coords[:, 0]) <= 1e-3
    bot_i = int(np.argmin(np.where(on_axis, coords[:, 1], 1e9)))
    top_i = int(np.argmax(np.where(on_axis, coords[:, 1], -1e9)))
    n = len(coords)
    chain = []
    idx = bot_i
    for _ in range(n + 1):
        chain.append(coords[idx])
        if idx == top_i:
            break
        idx = (idx + 1) % n
    arr = np.asarray(chain, dtype=np.float64)
    arr[0, 0] = 0.0
    arr[-1, 0] = 0.0
    return LineString(arr)


def _extract_half_arclength_curve(poly: Polygon, n_half: int) -> np.ndarray:
    """Extract +X half exterior curve from (0, y_bot) CCW along +X to (0, y_top), averaged L/R for exact symmetry."""
    ls_r = _extract_positive_half_linestring(poly)
    mirrored = shapely.affinity.scale(poly, xfact=-1.0, yfact=1.0, origin=(0.0, 0.0))
    ls_l = _extract_positive_half_linestring(mirrored)

    u_r = np.linspace(0.0, ls_r.length, n_half)
    u_l = np.linspace(0.0, ls_l.length, n_half)
    p_r = np.array([[ls_r.interpolate(s).x, ls_r.interpolate(s).y] for s in u_r], dtype=np.float64)
    p_l = np.array([[ls_l.interpolate(s).x, ls_l.interpolate(s).y] for s in u_l], dtype=np.float64)
    half = 0.5 * (p_r + p_l)
    half[0, 0] = 0.0
    half[-1, 0] = 0.0
    half[1:-1, 0] = gaussian_filter1d(half[:, 0], sigma=0.75, mode="nearest")[1:-1]
    half[1:-1, 1] = gaussian_filter1d(half[:, 1], sigma=0.75, mode="nearest")[1:-1]
    half[0, 0] = 0.0
    half[-1, 0] = 0.0
    return half


def _project_monotonic_onto_poly(ref_half: np.ndarray, target_poly: Polygon) -> np.ndarray:
    """Project ref_half stations onto target_poly's +X boundary monotonically with zero tangential drift."""
    ls = _extract_positive_half_linestring(target_poly)
    total = float(ls.length)
    n_half = len(ref_half)
    s_proj = np.array([float(ls.project(Point(float(x), float(y)))) for x, y in ref_half], dtype=np.float64)
    s_proj[0] = 0.0
    s_proj[-1] = total
    min_ds = max(0.04, 0.12 * total / max(n_half - 1, 1))
    for i in range(1, n_half - 1):
        s_proj[i] = max(s_proj[i], s_proj[i - 1] + min_ds)
    for i in range(n_half - 2, 0, -1):
        s_proj[i] = min(s_proj[i], s_proj[i + 1] - min_ds)
    pts = np.array([[ls.interpolate(float(s)).x, ls.interpolate(float(s)).y] for s in s_proj], dtype=np.float64)
    pts[0, 0] = 0.0
    pts[-1, 0] = 0.0
    pts[1:-1, 0] = gaussian_filter1d(pts[:, 0], sigma=0.45, mode="nearest")[1:-1]
    pts[1:-1, 1] = gaussian_filter1d(pts[:, 1], sigma=0.45, mode="nearest")[1:-1]
    pts[0, 0] = 0.0
    pts[-1, 0] = 0.0
    return _mirror_half_to_closed_loop(pts)


def _mirror_half_to_closed_loop(half_pos: np.ndarray) -> np.ndarray:
    """Mirror +X half curve [0..N_half-1] into a strictly X-symmetric closed CCW loop of 2*(N_half-1) stations."""
    neg = half_pos[1:-1][::-1].copy()
    neg[:, 0] *= -1.0
    return np.vstack([half_pos, neg])


def _extract_symmetric_collar(ref_mesh: trimesh.Trimesh, z_slice: float = -4.0, n_pts: int = 240):
    """Extract strictly X-symmetric closed outer collar loop directly from face_cover_v3.stl or hook_test.stl.

    Automatically detects whether ref_mesh is a full facial interface (face_cover_v3.stl, which flares
    outward/downward behind Z < +10 mm) vs a straight-extruded hook collar (hook_test.stl), extracting
    the exact 1.50 mm socket barrel outer wall (including the trapezoidal nose shelf) in either case.
    """
    is_full_cover = (float(ref_mesh.bounds[0, 2]) < -15.0) or (float(ref_mesh.bounds[0, 1]) < -47.0)
    if not is_full_cover:
        sl = ref_mesh.section(plane_origin=[0, 0, z_slice], plane_normal=[0, 0, 1])
        loops = [sl.vertices[e.points][:, :2] for e in sl.entities if len(e.points) >= 8]
        loops.sort(key=lambda p: -Polygon(p).buffer(0).area)
        outer_poly = Polygon(loops[0]).buffer(0)
    else:
        # On face_cover_v3.stl, collect all outward-facing vertical barrel wall faces (|nz| < 0.08)
        # across the socket barrel (Z >= 12.0 mm, plus Z >= 2.0 mm at mid-temples |X| > 72 & Y > -5)
        # excluding the center-brow top-strap loop bump (|X| < 18, Y > 44.05).
        fn = np.asarray(ref_mesh.face_normals, dtype=np.float64)
        tris = np.asarray(ref_mesh.triangles, dtype=np.float64)
        cent = np.asarray(ref_mesh.triangles_center, dtype=np.float64)
        outward = (fn[:, 0] * cent[:, 0] + fn[:, 1] * cent[:, 1]) > 0.0
        # At nose shelf (|X| <= 18, Y < -28), outward normal points -Y (fn_y < -0.5)
        nose_out = (np.abs(cent[:, 0]) <= 19.0) & (cent[:, 1] < -28.0) & (cent[:, 1] > -44.0) & (fn[:, 1] < -0.5)
        in_barrel_z = (
            ((cent[:, 1] > 35.0) & (cent[:, 2] >= 22.0))
            | ((cent[:, 1] > 16.0) & (cent[:, 1] <= 35.0) & (cent[:, 2] >= 12.0))
            | ((cent[:, 1] <= 16.0) & (cent[:, 2] >= 14.0))
            | ((np.abs(cent[:, 0]) > 71.0) & (cent[:, 1] >= -4.5) & (cent[:, 1] <= 22.0) & (cent[:, 2] >= 4.0))
        )
        not_top_bump = ~((np.abs(cent[:, 0]) < 22.0) & (cent[:, 1] > 44.05))
        keep_f = (np.abs(fn[:, 2]) < 0.08) & (outward | nose_out) & in_barrel_z & not_top_bump
        pts_xy = tris[keep_f].reshape(-1, 3)[:, :2]
        # Mirror symmetrically and reconstruct crisp closed outer collar polygon via alpha/buffer hull
        pts_sym = np.vstack([pts_xy, np.column_stack([-pts_xy[:, 0], pts_xy[:, 1]])])
        # Build smooth closed outer loop by projecting onto polar/arclength bins:
        # separate lower trapezoidal nose shelf (|X| <= 17.8, Y < -26) from the outer convex-ish perimeter!
        # Even cleaner: union tiny 0.55 mm disks around all barrel points, fill interior, and erode back 0.55 mm!
        u_pts = np.unique(np.round(pts_sym, 2), axis=0)
        # Bridge the lower-temple U-notch gap (Y in [-26, -4], |X| > 70) by sampling Z = +1.0..+14.0 along the barrel
        # using the exact ellipse-like temple arc from Z = -4..+2 inner/outer rim or smooth spline!
        # Check face_cover_v3 @ Z=+1.5..+2.0 at Y in [-26, -4]: outer barrel wall is continuous at Z = +1.0..+1.5 mm!
        m_notch_wall = (
            (np.abs(fn[:, 2]) < 0.12)
            & outward
            & (np.abs(cent[:, 0]) > 68.0)
            & (cent[:, 1] >= -27.5)
            & (cent[:, 1] <= -2.5)
            & (cent[:, 2] >= 0.0)
            & (cent[:, 2] <= 12.0)
        )
        if np.any(m_notch_wall):
            pts_nw = tris[m_notch_wall].reshape(-1, 3)[:, :2]
            pts_nw_sym = np.vstack([pts_nw, np.column_stack([-pts_nw[:, 0], pts_nw[:, 1]])])
            u_pts = np.vstack([u_pts, np.unique(np.round(pts_nw_sym, 2), axis=0)])

        # Construct a closed ring from u_pts by morphological closing (r=1.8 mm) and taking exterior
        # (Subtracting inner hole keeps the trapezoidal nose shelf indentation intact!)
        # Build dense 1D outer radius / nose-shelf contour by sorting +X points along perimeter!
        u_pos = u_pts[u_pts[:, 0] >= -0.05]
        # 1) Nose shelf (|X| <= 16.8, Y in [-37, -30]): outer Y_min ~ -34.80
        m_ns = (u_pos[:, 0] <= 16.8) & (u_pos[:, 1] < -26.0) & (u_pos[:, 1] > -38.0)
        y_nose = float(np.percentile(u_pos[m_ns, 1], 10)) if np.any(m_ns) else -34.80
        # 2) Outer perimeter outside nose (X >= 17.2 OR Y > -26.0): take outermost radial envelope by angle!
        m_per = (u_pos[:, 0] >= 17.2) | (u_pos[:, 1] > -26.0)
        up = u_pos[m_per]
        ang = np.arctan2(up[:, 1], np.maximum(up[:, 0], 1e-6))
        rad = np.hypot(up[:, 0], up[:, 1])
        a_min = float(np.min(ang))
        a_grid = np.linspace(a_min, 0.5 * np.pi, 160)
        r_out = np.full(len(a_grid), np.nan)
        for i, ag in enumerate(a_grid):
            ma = np.abs(ang - ag) <= np.deg2rad(1.8)
            if np.any(ma):
                r_out[i] = float(np.percentile(rad[ma], 96))
        val = ~np.isnan(r_out)
        r_out = np.interp(a_grid, a_grid[val], r_out[val])
        # Fit a Class-A 13-knot C2 CubicSpline to the +X outer perimeter (zero polar-binning ripples!)
        a_knots = np.linspace(a_min, 0.5 * np.pi, 13)
        r_knots = np.interp(a_knots, a_grid, r_out)
        kx = r_knots * np.cos(a_knots)
        ky = r_knots * np.sin(a_knots)
        kx[-1] = 0.0
        spl_x = CubicSpline(a_knots, kx, bc_type=("not-a-knot", (2, 0.0)))
        spl_y = CubicSpline(a_knots, ky, bc_type=("not-a-knot", (1, 0.0)))
        px_per = spl_x(a_grid)
        py_per = spl_y(a_grid)
        px_per[-1] = 0.0
        # Assemble +X half: horizontal nose shelf (0, y_nose) -> (16.8, y_nose) -> rounded drop to (px_per[0], py_per[0]) -> perimeter -> (0, py_per[-1])
        x_drop = float(px_per[0])
        y_drop = float(py_per[0])
        ns_xs = np.linspace(0.0, 16.6, 18, endpoint=False)
        ns_ys = np.full_like(ns_xs, y_nose)
        # Smooth drop from (16.6, y_nose) to (x_drop, y_drop)
        t_d = np.linspace(0.0, 1.0, 12, endpoint=False)
        dr_xs = 16.6 + (x_drop - 16.6) * t_d
        dr_ys = y_nose + (y_drop - y_nose) * t_d
        half_raw = np.vstack([
            np.column_stack([ns_xs, ns_ys]),
            np.column_stack([dr_xs, dr_ys]),
            np.column_stack([px_per, py_per]),
        ])
        full_raw = _mirror_half_to_closed_loop(half_raw)
        outer_poly = Polygon(_ensure_ccw(full_raw)).buffer(0)

    # Light morphological fillet (r=0.45 mm) guarantees smooth C2 offset curves at nose corners
    outer_poly = outer_poly.buffer(-0.45, join_style=1).buffer(0.45, join_style=1)
    n_half = n_pts // 2 + 1
    half_pos = _extract_half_arclength_curve(outer_poly, n_half)
    out_loop = _mirror_half_to_closed_loop(half_pos)
    nrm_loop = _compute_loop_normals(out_loop)
    return out_loop, nrm_loop, n_half


def _offset_symmetric_loop_shapely(out_loop: np.ndarray, offset_out_mm: float, n_half: int) -> np.ndarray:
    """Compute a strictly self-intersection-free, normal-projected symmetric offset loop via Shapely buffer."""
    base_poly = Polygon(_ensure_ccw(out_loop)).buffer(0)
    off_poly = base_poly.buffer(float(offset_out_mm), join_style=1)
    if isinstance(off_poly, shapely.MultiPolygon):
        off_poly = max(off_poly.geoms, key=lambda g: g.area)
    return _project_monotonic_onto_poly(out_loop[:n_half], off_poly)


def _extract_z_front_per_station(
    ref_mesh: trimesh.Trimesh,
    half_out_xy: np.ndarray,
    half_nrm_xy: np.ndarray,
    params: Quest3FlangeParams,
) -> tuple[np.ndarray, np.ndarray]:
    """Extract feature-preserving X-symmetric Z_front(s) along the +X half collar.

    Uses dense surface sampling + narrow +-0.48 mm tangential station slabs (instead of wide
    isotropic balls) so vertical steps at the lower-temple saddle notch (Y=-24 and Y=-6 mm)
    and nose-to-cheek drop (|X|=17..18 mm) suffer zero horizontal smearing.
    """
    pts_surf, _ = trimesh.sample.sample_surface(ref_mesh, 160000, seed=0)
    v_sym = np.vstack([np.asarray(ref_mesh.vertices, dtype=np.float64), np.asarray(pts_surf, dtype=np.float64)])
    v_sym[:, 0] = np.abs(v_sym[:, 0])

    n_half = len(half_out_xy)
    tang = np.zeros_like(half_out_xy)
    tang[1:-1] = half_out_xy[2:] - half_out_xy[:-2]
    tang[0] = half_out_xy[1] - half_out_xy[0]
    tang[-1] = half_out_xy[-1] - half_out_xy[-2]
    tang /= np.maximum(np.linalg.norm(tang, axis=1, keepdims=True), 1e-8)

    z_raw = np.full(n_half, np.nan, dtype=np.float64)
    wt_lim = float(params.wall_thickness_mm) + 0.25
    for i, ((px, py), (nx, ny), (tx, ty)) in enumerate(zip(half_out_xy, half_nrm_xy, tang)):
        dx = v_sym[:, 0] - px
        dy = v_sym[:, 1] - py
        # Quick AABB pre-filter
        near = (np.abs(dx) <= 2.4) & (np.abs(dy) <= 2.4)
        if not np.any(near):
            continue
        dx_n, dy_n, z_n = dx[near], dy[near], v_sym[near, 2]
        d_tang = np.abs(dx_n * tx + dy_n * ty)
        d_inw = -(dx_n * nx + dy_n * ny)  # 0 at outer wall, +1.5 at inner wall
        m = (d_tang <= 0.48) & (d_inw >= -0.25) & (d_inw <= wt_lim)
        if not np.any(m):
            m = (d_tang <= 0.95) & (d_inw >= -0.35) & (d_inw <= wt_lim + 0.35)
        if np.any(m):
            z_raw[i] = float(np.max(z_n[m]))

    valid = ~np.isnan(z_raw)
    idx_all = np.arange(n_half, dtype=np.float64)
    z_tip_half = np.interp(idx_all, idx_all[valid], z_raw[valid])

    # Bridge smoothly across the lower-temple U-notch zone (Y in [-26.5, -3.5], |X| > 67)
    # because the exact R=11.00 mm stadium boolean cutter carves the notch cleanly with ZERO BSpline ringing!
    hx = half_out_xy[:, 0]
    hy = half_out_xy[:, 1]
    in_notch = (hx > 67.0) & (hy >= -26.8) & (hy <= -3.2)
    z_unnotched = z_tip_half.copy()
    if np.any(~in_notch) and np.any(in_notch):
        z_unnotched = np.interp(idx_all, idx_all[~in_notch], z_unnotched[~in_notch])

    z_barrel = z_unnotched.copy()
    in_brow_hook = (hx >= params.brow_hook_x_span[0] - 0.55) & (hx <= params.brow_hook_x_span[1] + 0.55) & (hy > 20.0)
    in_cheek_hook = (hx >= params.cheek_hook_x_span[0] - 0.55) & (hx <= params.cheek_hook_x_span[1] + 0.55) & (hy < -20.0)
    hook_mask = in_brow_hook | in_cheek_hook
    if np.any(~hook_mask):
        z_barrel = np.interp(idx_all, idx_all[~hook_mask], z_barrel[~hook_mask])

    z_barrel_s = gaussian_filter1d(z_barrel, sigma=0.45, mode="nearest")
    return z_barrel_s, z_unnotched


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
    arc_in_xy: np.ndarray,
    arc_nrm: np.ndarray,
    arc_ztip: np.ndarray,
    barb_in: float,
    embed_out: float = 0.45,
    end_round_frac: float = 0.14,
) -> bd.Solid:
    """Build Quest 3 double-shoulder latch-pocket inner barb solid embedded 0.45 mm into the barrel wall.

    Matches the physical Quest 3 eye-relief latch bar geometry measured from hook_test.stl:
      - Front catch barb peaks at Z_tip - 0.72..1.12 mm (+barb_in inward)
      - Transverse latch-bar pocket groove spans Z_tip - 3.00..-1.52 mm (floor +0.44*barb_in)
      - Rear axial seating stop shoulder peaks at Z_tip - 3.05 mm (+0.90*barb_in, 45 deg FDM ramp)
    """
    n_st = len(arc_in_xy)
    s = np.linspace(0.0, 1.0, n_st)
    env = np.ones(n_st, dtype=np.float64)
    for i, si in enumerate(s):
        if si < end_round_frac:
            u = si / end_round_frac
            env[i] = max(0.16, float(np.sqrt(max(0.0, 1.0 - (1.0 - u) ** 2))))
        elif si > 1.0 - end_round_frac:
            u = (1.0 - si) / end_round_frac
            env[i] = max(0.16, float(np.sqrt(max(0.0, 1.0 - (1.0 - u) ** 2))))

    prof = [
        (None, -4.05),
        (0.05, -3.95),
        (0.90, -3.05),
        (0.44, -2.95),
        (0.44, -1.52),
        (1.00, -1.12),
        (1.00, -0.72),
        (0.50, -0.04),
        (None, -0.04),
    ]

    rails_pts = []
    for scale_b, dz in prof:
        off_arr = np.full(n_st, -embed_out) if scale_b is None else (scale_b * barb_in * env)
        pts_3d = np.column_stack([
            arc_in_xy[:, 0] - off_arr * arc_nrm[:, 0],
            arc_in_xy[:, 1] - off_arr * arc_nrm[:, 1],
            arc_ztip + dz,
        ])
        rails_pts.append(pts_3d)

    rails = [
        bd.Edge.make_spline([bd.Vector(float(x), float(y), float(z)) for (x, y, z) in pts], periodic=False).wrapped
        for pts in rails_pts
    ]

    sewing = BRepBuilderAPI_Sewing(1e-3)
    n_p = len(prof)
    for j in range(n_p):
        sewing.Add(BRepFill.Face_s(rails[j], rails[(j + 1) % n_p]))

    for end_idx in (0, -1):
        wb = BRepBuilderAPI_MakeWire()
        end_pnts = [gp_Pnt(float(pts[end_idx, 0]), float(pts[end_idx, 1]), float(pts[end_idx, 2])) for pts in rails_pts]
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


def _build_hook_outer_chamfer_cutter(
    arc_out_xy: np.ndarray,
    arc_nrm: np.ndarray,
    arc_ztip: np.ndarray,
    wt: float,
    chamfer_z: float = 2.28,
) -> bd.Solid:
    """Build a transverse outer lead-in bevel cutter: (Z_tip - 2.28, out_loop) -> (Z_tip, in_loop)."""
    n_st = len(arc_out_xy)
    # 4-corner wedge strictly outside the chamfer plane from (out_loop, -chamfer_z) to (in_loop, 0.0)
    prof = [
        (-0.80, -chamfer_z - (0.80 / max(wt, 0.5)) * chamfer_z),
        (wt + 0.02, 0.02 * (chamfer_z / max(wt, 0.5))),
        (wt + 0.02, 1.80),
        (-0.80, 1.80),
    ]
    rails_pts = []
    for in_off, dz in prof:
        pts_3d = np.column_stack([
            arc_out_xy[:, 0] - in_off * arc_nrm[:, 0],
            arc_out_xy[:, 1] - in_off * arc_nrm[:, 1],
            arc_ztip + dz,
        ])
        rails_pts.append(pts_3d)
    rails = [
        bd.Edge.make_spline([bd.Vector(float(x), float(y), float(z)) for (x, y, z) in pts], periodic=False).wrapped
        for pts in rails_pts
    ]
    sewing = BRepBuilderAPI_Sewing(1e-3)
    for j in range(4):
        sewing.Add(BRepFill.Face_s(rails[j], rails[(j + 1) % 4]))
    for end_idx in (0, -1):
        wb = BRepBuilderAPI_MakeWire()
        ep = [gp_Pnt(float(pts[end_idx, 0]), float(pts[end_idx, 1]), float(pts[end_idx, 2])) for pts in rails_pts]
        for j in range(4):
            wb.Add(BRepBuilderAPI_MakeEdge(ep[j], ep[(j + 1) % 4]).Edge())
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


def _solid_to_manifold(shape_wrapped, lin_def: float = 0.10) -> mf.Manifold:
    """Tessellate an OCP solid into a verified Manifold with fine angular deflection for smooth shading."""
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "s.stl"
        BRepMesh_IncrementalMesh(shape_wrapped, lin_def, False, 0.14, True)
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


def _manifold_to_clean_trimesh(man: mf.Manifold, simplify_eps: float = 0.0) -> trimesh.Trimesh:
    """Keep largest manifold shell, preserve clean NURBS triangulation, and verify binary-STL round-trip."""
    import io
    comps = man.decompose()
    if not comps:
        raise RuntimeError("Empty manifold after booleans.")
    base = max(comps, key=lambda c: c.volume()) if len(comps) > 1 else comps[0]
    eps_list = (0.0, 0.015, 0.025, 0.040) if simplify_eps <= 0.0 else (simplify_eps, 0.0, 0.025, 0.040)
    for eps in eps_list:
        cand = base.simplify(float(eps)) if eps > 0.0 else base
        if cand.status() != mf.Error.NoError or cand.is_empty():
            continue
        c_list = cand.decompose()
        cand = max(c_list, key=lambda c: c.volume()) if len(c_list) > 1 else c_list[0]
        m64 = cand.to_mesh64()
        tm_raw = trimesh.Trimesh(
            vertices=np.asarray(m64.vert_properties, dtype=np.float32)[:, :3],
            faces=np.asarray(m64.tri_verts, dtype=np.int64),
            process=False,
        )
        buf = io.BytesIO()
        tm_raw.export(buf, file_type="stl")
        buf.seek(0)
        tm_stl = trimesh.load(buf, file_type="stl", force="mesh", process=True)
        tm_stl.fix_normals()
        if _mesh_topology_stats(tm_stl)["watertight"]:
            return tm_stl
    mc = base.to_mesh64()
    tm = trimesh.Trimesh(
        vertices=np.asarray(mc.vert_properties)[:, :3],
        faces=np.asarray(mc.tri_verts),
        process=False,
    )
    tm.fix_normals()
    return tm


def _compute_variable_ring_inner_loop(
    out_loop: np.ndarray,
    n_half: int,
    params: Quest3FlangeParams,
) -> np.ndarray:
    """Compute a smooth, strictly non-self-intersecting inward cushion-seating loop for the mating grid SDF.

    Uses an ~8.2-8.8 mm seating band across brow/temples/cheeks (well clear of the pancake
    lenses even at 71 mm IPD) and a compact 2.2 mm rigid arch wall across the lower nose shelf.
    Constructed via Shapely local circles union / erosion so concave nose corners never fish-tail.
    """
    outer_poly = Polygon(_ensure_ccw(out_loop)).buffer(0)
    x = out_loop[:, 0]
    y = out_loop[:, 1]
    w_nose = 0.5 * (1.0 + np.tanh((19.5 - np.abs(x)) / 4.8)) * 0.5 * (1.0 + np.tanh((-24.0 - y) / 4.5))
    w_brow = 0.5 * (1.0 + np.tanh((y - 12.0) / 14.0))
    w_cheek = 0.5 * (1.0 + np.tanh((-12.0 - y) / 14.0)) * (1.0 - w_nose)
    w_temple = np.clip(1.0 - w_brow - w_cheek - w_nose, 0.0, 1.0)
    w_sum = np.maximum(w_brow + w_temple + w_cheek + w_nose, 1e-6)
    band = (
        w_brow * params.ring_width_brow_mm
        + w_temple * params.ring_width_temple_mm
        + w_cheek * params.ring_width_cheek_mm
        + w_nose * params.ring_width_nose_mm
    ) / w_sum
    band = gaussian_filter1d(band, sigma=3.0, mode="wrap")
    b_half = band[:n_half].copy()
    band = np.concatenate([b_half, b_half[1:-1][::-1]])

    # Subtract variable-radius boundary disks from outer_poly to form a guaranteed valid inner polygon,
    # then apply Class-A C2 smoothing along the +X half curve to remove any disk-union scalloping!
    disks = [Point(float(px), float(py)).buffer(float(r), resolution=24) for (px, py), r in zip(out_loop, band)]
    inner_poly = outer_poly.difference(shapely.unary_union(disks)).buffer(-0.45, join_style=1).buffer(0.45, join_style=1)
    if isinstance(inner_poly, shapely.MultiPolygon):
        inner_poly = max(inner_poly.geoms, key=lambda g: g.area)
    raw_in = _project_monotonic_onto_poly(out_loop[:n_half], inner_poly)
    ih = raw_in[:n_half].copy()
    # Smooth curved region (away from nose-bridge endpoints) for glass-smooth inner seating rim
    ih_sm_x = gaussian_filter1d(ih[:, 0], sigma=2.2, mode="nearest")
    ih_sm_y = gaussian_filter1d(ih[:, 1], sigma=2.2, mode="nearest")
    w_sm = np.clip((ih[:, 0] - 15.0) / 5.0, 0.0, 1.0)
    w_sm[-1] = 0.0
    ih[:, 0] = (1.0 - w_sm) * ih[:, 0] + w_sm * ih_sm_x
    ih[:, 1] = (1.0 - w_sm) * ih[:, 1] + w_sm * ih_sm_y
    ih[0, 0] = 0.0
    ih[-1, 0] = 0.0
    return _mirror_half_to_closed_loop(ih)


def _compute_mating_outer_loop(
    out_loop: np.ndarray,
    nrm_loop: np.ndarray,
    n_half: int,
    params: Quest3FlangeParams,
) -> np.ndarray:
    """Compute subtle external bezel-stop outer loop at Z_rear (tapered flush to 0.0 mm across strap hinges)."""
    y = out_loop[:, 1]
    ax = np.abs(out_loop[:, 0])
    # Attenuate outward shoulder to 0.0 mm in the hinged side strap-arm band (Y in [2, 35], |X| > 60)
    in_hinge = (
        0.5 * (1.0 + np.tanh((ax - 60.0) / 4.0))
        * 0.5 * (1.0 + np.tanh((y - 1.0) / 3.0))
        * 0.5 * (1.0 + np.tanh((36.0 - y) / 3.5))
    )
    # Also keep nose shelf outer bottom strictly flush with hook_test (-34.80 mm)
    in_nose = 0.5 * (1.0 + np.tanh((20.0 - ax) / 2.5)) * 0.5 * (1.0 + np.tanh((-26.0 - y) / 3.0))
    sh_w = 0.08 + (float(params.shoulder_out_mm) - 0.08) * np.clip(1.0 - in_hinge - in_nose, 0.0, 1.0)
    sh_w = gaussian_filter1d(sh_w, sigma=1.5, mode="wrap")
    sh_half = sh_w[:n_half].copy()
    sh_w = np.concatenate([sh_half, sh_half[1:-1][::-1]])
    raw_sh = out_loop + sh_w[:, None] * nrm_loop
    sh_poly = Polygon(_ensure_ccw(raw_sh)).buffer(0)
    return _project_monotonic_onto_poly(out_loop[:n_half], sh_poly)


def build_mating_grid_from_cushion_stl(
    cushion_stl: Path,
    params: Quest3FlangeParams,
    out_path: Path,
) -> dict:
    """Build exact right-side-up [-104, 104] x [-64, 64] mm quest3_mating_grid.npz from FaceCushionIsolated.stl.

    Matches the exact XY outer & inner silhouette and exact rear Z(x, y) surface of the isolated
    Quest 3 cushion plane (strictly X-symmetric to 0.000000 mm) so conformal_engine.py lofts
    flush off the Class-A bi-cubic cushion flange with 0.00 mm step, gap, or overhang.
    """
    c_mesh = trimesh.load(str(cushion_stl), force="mesh")
    c_mesh.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))
    c_mesh.fix_normals()
    fn = np.asarray(c_mesh.face_normals, dtype=np.float64)
    rear = c_mesh.submesh([fn[:, 2] < -0.15], append=True)

    # Trace exact single closed boundary loop of rear cushion sheet
    edges = rear.edges_sorted
    _, idx_u, counts = np.unique(edges, axis=0, return_index=True, return_counts=True)
    bedges = edges[idx_u[counts == 1]]
    adj: dict[int, list[int]] = {}
    for a, b in bedges:
        adj.setdefault(int(a), []).append(int(b))
        adj.setdefault(int(b), []).append(int(a))
    start = next(iter(adj))
    loop = [start]
    visited = {start}
    cur = start
    while True:
        nx_list = [n for n in adj[cur] if n not in visited]
        if not nx_list:
            break
        cur = nx_list[0]
        visited.add(cur)
        loop.append(cur)
    pts = np.asarray(rear.vertices[np.array(loop)], dtype=np.float64)
    n_loop = len(pts)

    i_out1 = int(np.argmin(np.where(pts[:, 1] > 45.0, np.abs(pts[:, 0]), 1e9)))
    i_in1 = int(np.argmin(np.where((pts[:, 1] > 20.0) & (pts[:, 1] < 42.0), np.abs(pts[:, 0]), 1e9)))

    def _trace_pos(a: int, b: int) -> np.ndarray:
        f, k = [], a
        while True:
            f.append(k)
            if k == b:
                break
            k = (k + 1) % n_loop
        r, k = [], a
        while True:
            r.append(k)
            if k == b:
                break
            k = (k - 1) % n_loop
        for seg in (f, r):
            if float(pts[seg, 0].min()) >= -0.05:
                return pts[seg]
        raise RuntimeError("Failed to locate +X cushion boundary path.")

    path = _trace_pos(i_out1, i_in1)
    m_co = (path[:, 0] > 15.0) & (path[:, 1] < -44.0)
    k_out0 = int(np.where(m_co)[0][np.argmin(path[m_co, 0])])
    m_ci = (path[:, 0] > 15.0) & (path[:, 1] < -35.0) & (path[:, 1] > -42.5)
    k_in0 = int(np.where(m_ci)[0][np.argmin(path[m_ci, 0])])

    c_out_pos = path[: k_out0 + 1][::-1][:, :2].copy()  # cheek outer (19.97,-45.39) -> brow outer (0, 54.01)
    c_in_pos = path[k_in0:][:, :2].copy()               # cheek inner (18.92,-40.25) -> brow inner (0, 32.00)
    c_out_pos[-1, 0] = 0.0
    c_in_pos[-1, 0] = 0.0

    # Bridge across open nose bay (|X| < 19.5) smoothly along the lower nose arch so closed-loop contour
    # extraction stays manifold (open_nose_cutout then carves the nose bay cleanly on carrier & cushion).
    x_br_o = np.linspace(0.0, float(c_out_pos[0, 0]), 10, endpoint=False)
    y_br_o = -44.20 + (float(c_out_pos[0, 1]) - (-44.20)) * ((x_br_o / max(float(c_out_pos[0, 0]), 1.0)) ** 2)
    half_out = np.vstack([np.column_stack([x_br_o, y_br_o]), c_out_pos])
    half_out[0, 0] = 0.0
    half_out[-1, 0] = 0.0

    x_br_i = np.linspace(0.0, float(c_in_pos[0, 0]), 10, endpoint=False)
    y_br_i = -40.80 + (float(c_in_pos[0, 1]) - (-40.80)) * ((x_br_i / max(float(c_in_pos[0, 0]), 1.0)) ** 2)
    half_in = np.vstack([np.column_stack([x_br_i, y_br_i]), c_in_pos])
    half_in[0, 0] = 0.0
    half_in[-1, 0] = 0.0

    full_out = _mirror_half_to_closed_loop(half_out)
    full_in = _mirror_half_to_closed_loop(half_in)

    step = float(params.grid_step_mm)
    x_lim = float(params.grid_x_lim_mm)
    y_lim = float(params.grid_y_lim_mm)
    xs = np.arange(-x_lim, x_lim + step * 0.5, step, dtype=np.float32)
    ys = np.arange(-y_lim, y_lim + step * 0.5, step, dtype=np.float32)
    nx, ny = len(xs), len(ys)
    X, Y = np.meshgrid(xs, ys)

    outer_poly = Polygon(_ensure_ccw(full_out)).buffer(0)
    inner_poly = Polygon(_ensure_ccw(full_in)).buffer(0)
    outer_mask = shapely.contains_xy(outer_poly, X, Y)
    inner_mask = shapely.contains_xy(inner_poly, X, Y)
    outer_sdf = distance_transform_edt(~outer_mask) * step - distance_transform_edt(outer_mask) * step
    eye_sdf = distance_transform_edt(~inner_mask) * step - distance_transform_edt(inner_mask) * step
    outer_sdf = (0.5 * (outer_sdf + outer_sdf[:, ::-1])).astype(np.float32)
    eye_sdf = (0.5 * (eye_sdf + eye_sdf[:, ::-1])).astype(np.float32)

    # Project rear cushion sheet triangles onto (Y, X) grid via exact 2D barycentric Z interpolation
    tris = np.asarray(rear.triangles, dtype=np.float64)
    z_raw = np.full((ny, nx), np.nan, dtype=np.float64)
    for t in tris:
        x0, y0, z0 = t[0]
        x1, y1, z1 = t[1]
        x2, y2, z2 = t[2]
        ix0 = max(0, int(np.floor((min(x0, x1, x2) + x_lim) / step)))
        ix1 = min(nx - 1, int(np.ceil((max(x0, x1, x2) + x_lim) / step)))
        iy0 = max(0, int(np.floor((min(y0, y1, y2) + y_lim) / step)))
        iy1 = min(ny - 1, int(np.ceil((max(y0, y1, y2) + y_lim) / step)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        sub_x = X[iy0 : iy1 + 1, ix0 : ix1 + 1]
        sub_y = Y[iy0 : iy1 + 1, ix0 : ix1 + 1]
        det = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2)
        if abs(det) < 1e-10:
            continue
        w0 = ((y1 - y2) * (sub_x - x2) + (x2 - x1) * (sub_y - y2)) / det
        w1 = ((y2 - y0) * (sub_x - x2) + (x0 - x2) * (sub_y - y2)) / det
        w2 = 1.0 - w0 - w1
        hit = (w0 >= -1e-4) & (w1 >= -1e-4) & (w2 >= -1e-4)
        if np.any(hit):
            z_tri = w0 * z0 + w1 * z1 + w2 * z2
            cur_z = z_raw[iy0 : iy1 + 1, ix0 : ix1 + 1]
            # Keep rearward-most Z (minimum Z) where overlapping
            upd = hit & (np.isnan(cur_z) | (z_tri < cur_z))
            cur_z[upd] = z_tri[upd]

    valid = np.isfinite(z_raw)
    if not np.any(valid):
        raise RuntimeError("No valid Z samples projected from cushion STL rear sheet.")
    # Nearest-neighbor fill outside the pad, then smooth ONLY outside the pad so inside stays <0.05 mm exact!
    dist_out, nn_idx = distance_transform_edt(~valid, return_indices=True)
    z_filled = z_raw[nn_idx[0], nn_idx[1]]
    from scipy.ndimage import gaussian_filter
    z_sm = gaussian_filter(z_filled, sigma=2.5)
    blend = np.clip((dist_out * step - 0.5) / 3.0, 0.0, 1.0)
    z_front_g = (1.0 - blend) * z_filled + blend * z_sm
    z_front_g = gaussian_filter(z_front_g, sigma=0.45)
    # Apply the exact same smooth forward +Z shift as the shortened clip flange B-Rep so carrier lofts 0.00 mm flush!
    zb_sh = float(params.pad_z_shift_brow_mm)
    zc_sh = float(params.pad_z_shift_cheek_mm)
    if abs(zb_sh) > 1e-6 or abs(zc_sh) > 1e-6:
        z_front_g = z_front_g + (0.5 * (zb_sh + zc_sh) + 0.5 * (zb_sh - zc_sh) * np.tanh(Y / 22.0))
    z_front_g = (0.5 * (z_front_g + z_front_g[:, ::-1])).astype(np.float32)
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
        "z_front_min_mm": round(float(z_front_g[ring_mask].min()), 2),
        "z_front_max_mm": round(float(z_front_g[ring_mask].max()), 2),
    }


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
    z_front_g = eval_z_rear(
        X, Y, params.rear_z_brow_mm, params.rear_z_nose_mm, params.rear_z_temple_mm
    ).astype(np.float32)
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
    # Measure true midline (|X| < 4.5 mm, clear of inner pancake lens rims at |X| ~ 10.5 mm) sloped nasal cavity Z(Y)
    m_nb_hi = (np.abs(v[:, 0]) < 4.5) & (v[:, 1] >= -5.0) & (v[:, 1] <= 12.0) & (v[:, 2] > 14.0) & (v[:, 2] < 40.0)
    m_nb_lo = (np.abs(v[:, 0]) < 6.0) & (v[:, 1] >= -38.0) & (v[:, 1] <= -22.0) & (v[:, 2] > 18.0) & (v[:, 2] < 45.0)
    z_nb_hi = float(np.percentile(v[m_nb_hi, 2], 10)) if np.any(m_nb_hi) else 25.5
    z_nb_lo = float(np.percentile(v[m_nb_lo, 2], 10)) if np.any(m_nb_lo) else 34.5
    m_front = (np.abs(v[:, 0]) < 25.0) & (np.abs(v[:, 1]) < 20.0) & (v[:, 2] > 50.0)
    z_front = float(np.percentile(v[m_front, 2], 50)) if np.any(m_front) else 61.0
    # Smooth visor outer body forward of Z=35.5 mm + sloped upper-to-lower nasal bridge baffle matching preview cavity
    visor_outer = mf.Manifold.cylinder(z_front - 35.5, 92.0, 88.0, 64, center=False).scale([1.0, 0.50, 1.0]).translate([0.0, 0.0, 35.5])
    nose_upper = mf.Manifold.cube([16.0, 26.0, 20.0], center=False).translate([-8.0, -4.0, max(z_nb_hi, 24.5)])
    s_top = mf.Manifold.cube([16.0, 4.0, 16.0], center=False).translate([-8.0, -6.0, max(z_nb_hi, 24.5)])
    s_bot = mf.Manifold.cube([28.0, 4.0, 10.0], center=False).translate([-14.0, -40.0, max(z_nb_lo - 0.5, 34.0)])
    nose_ramp = mf.Manifold.batch_hull([s_top, s_bot])
    chassis_m = (visor_outer + nose_upper + nose_ramp).simplify(0.05)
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


def _build_conical_transition_solid(
    out_bot: np.ndarray,
    in_bot: np.ndarray,
    out_top: np.ndarray,
    in_top: np.ndarray,
    z_bot_out: np.ndarray,
    z_bot_in: np.ndarray,
    z_top_out: np.ndarray,
    z_top_in: np.ndarray,
) -> bd.Solid:
    """Build a 4-face periodic BSpline conical annular base transitioning carrier rim -> 1.50 mm clip barrel."""
    def mk_edge(xy, z_arr):
        vecs = [bd.Vector(float(x), float(y), float(z)) for (x, y), z in zip(xy, z_arr)]
        return bd.Edge.make_spline(vecs, periodic=True).wrapped

    e_ob = mk_edge(out_bot, z_bot_out)
    e_ot = mk_edge(out_top, z_top_out)
    e_ib = mk_edge(in_bot, z_bot_in)
    e_it = mk_edge(in_top, z_top_in)
    sewing = BRepBuilderAPI_Sewing(1e-3)
    sewing.Add(BRepFill.Face_s(e_ob, e_ot))
    sewing.Add(BRepFill.Face_s(e_ib, e_it))
    sewing.Add(BRepFill.Face_s(e_ob, e_ib))
    sewing.Add(BRepFill.Face_s(e_ot, e_it))
    sewing.Perform()
    ex_sh = TopExp_Explorer(sewing.SewedShape(), TopAbs_SHELL)
    if not ex_sh.More():
        raise RuntimeError("No closed shell produced by conical annular sewing.")
    solid = BRepBuilderAPI_MakeSolid(TopoDS.Shell(ex_sh.Current())).Solid()
    fx = ShapeFix_Solid(solid)
    fx.Perform()
    solid = fx.Solid()
    pr = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, pr)
    if pr.Mass() < 0:
        solid.Reverse()
    return bd.Solid(solid)


def build_quest3_clip_test_ring(
    flange_man: mf.Manifold,
    sh_loop: np.ndarray,
    ring_in_loop: np.ndarray,
    params: Quest3FlangeParams,
    out_path: Path,
    flat_rear_z_mm: float = -5.00,
) -> dict:
    """Export a quick-print, flat-backed Quest 3 Clip-Flange Test Ring STL (~6-8 mm rear flange + 4 hooks).

    Drops flat onto Z = flat_rear_z_mm on any FDM printer bed with zero supports so users can
    physically test-fit the 4 grooved snap-hooks and perimeter seating on a real Quest 3 in ~15 min.
    """
    z_hi_skirt = float(params.rear_z_brow_mm) + 1.20
    outer_cs = _ensure_ccw(sh_loop).tolist()
    inner_cs = _ensure_ccw(ring_in_loop)[::-1].tolist()
    cs = mf.CrossSection([outer_cs, inner_cs])
    raw_skirt = mf.Manifold.extrude(cs, z_hi_skirt - float(flat_rear_z_mm), 1).translate([0.0, 0.0, float(flat_rear_z_mm)])

    # Cap top of test-ring skirt at z_rear(x, y) + 0.65 mm so it welds cleanly into flange_man without protruding into cavity
    step = 1.0
    xs = np.arange(-86.0, 87.0, step, dtype=np.float64)
    ys = np.arange(-50.0, 51.0, step, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    z_cap_grid = eval_z_rear(gx, gy, params.rear_z_brow_mm, params.rear_z_nose_mm, params.rear_z_temple_mm) + 0.65
    ny, nx = z_cap_grid.shape
    n_top = ny * nx
    z_floor = float(flat_rear_z_mm) - 2.0
    verts = np.vstack([
        np.column_stack([gx.ravel(), gy.ravel(), z_cap_grid.ravel()]),
        np.column_stack([gx.ravel(), gy.ravel(), np.full(n_top, z_floor, dtype=np.float64)]),
    ]).astype(np.float32)
    iy = np.arange(ny - 1, dtype=np.uint32)[:, None]
    ix = np.arange(nx - 1, dtype=np.uint32)[None, :]
    a = (iy * nx + ix).ravel()
    b, c, d = a + 1, a + nx + 1, a + nx
    f_surf = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
    f_cap = np.vstack([np.column_stack([a + n_top, c + n_top, b + n_top]), np.column_stack([a + n_top, d + n_top, c + n_top])])

    def _skirt_wall(idx_e: np.ndarray) -> np.ndarray:
        p0, p1 = idx_e[:-1], idx_e[1:]
        q0, q1 = p0 + n_top, p1 + n_top
        return np.vstack([np.column_stack([p0, q1, p1]), np.column_stack([p0, q0, q1])])

    bot_e = np.arange(nx, dtype=np.uint32)
    right_e = np.arange(ny, dtype=np.uint32) * nx + (nx - 1)
    top_e = (ny - 1) * nx + np.arange(nx - 1, -1, -1, dtype=np.uint32)
    left_e = np.arange(ny - 1, -1, -1, dtype=np.uint32) * nx
    faces = np.vstack([f_surf, f_cap] + [_skirt_wall(e) for e in (bot_e, right_e, top_e, left_e)]).astype(np.uint32)
    cap_man = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces))
    if cap_man.volume() < 0:
        cap_man = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces[:, ::-1]))

    test_man = (raw_skirt ^ cap_man) + flange_man
    tm_test = _manifold_to_clean_trimesh(test_man)
    topo = _mesh_topology_stats(tm_test)
    if not topo["watertight"]:
        raise RuntimeError(f"Quest 3 clip test ring failed watertight/1-shell gate: {topo}")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tm_test.export(str(out_path))
    return {
        "file": out_path.name,
        "path": str(out_path),
        "kb": round(out_path.stat().st_size / 1024.0, 1),
        "tris": int(len(tm_test.faces)),
        "volume_cm3": round(float(tm_test.volume) / 1000.0, 2),
        "bounds_min": np.round(tm_test.bounds[0], 2).tolist(),
        "bounds_max": np.round(tm_test.bounds[1], 2).tolist(),
        **topo,
    }


def build_quest3_clip_flange(
    ref_stl: Path,
    params: Quest3FlangeParams,
    out_dir: Path,
    test_ring_out: Path | None = None,
    cushion_stl: Path | None = None,
) -> tuple[dict, dict]:
    """Build right-side-up Quest 3 native 1-solid B-Rep STEP, watertight 1-shell STL, and flush mating grid.

    Delegates precision B-Rep construction to build_quest3_mating_collar_brep.py in verified
    right-side-up Studio Canonical coordinates (diag(-1, +1, -1, 1): +X wearer left, +Y up/brow,
    +Z forward into headset) with exact continuous wall contours, drafted 4.77-deg top-strap
    recess, 4 rim-parallel grooved snap hooks, R=11.00 mm strap-arm U-notches, open nose U-arch,
    and Class-A bi-cubic NURBS cushion mating surface when --cushion-stl is supplied.
    """
    try:
        from .build_quest3_mating_collar_brep import build_quest3_mating_collar_brep
    except ImportError:
        from build_quest3_mating_collar_brep import build_quest3_mating_collar_brep

    out_dir.mkdir(parents=True, exist_ok=True)
    step_out = out_dir / "quest3_clip_flange.step"
    stl_out = out_dir / "quest3_clip_flange.stl"
    rear_mode = "cushion_stl" if cushion_stl is not None else "mating"

    brep_meta = build_quest3_mating_collar_brep(
        ref_stl=ref_stl,
        out_step=step_out,
        out_stl=stl_out,
        rear_mode=rear_mode,
        cushion_stl=cushion_stl,
        pad_z_shift_brow_mm=float(params.pad_z_shift_brow_mm),
        pad_z_shift_cheek_mm=float(params.pad_z_shift_cheek_mm),
    )
    if not brep_meta.get("brep_valid") or not brep_meta.get("stl_watertight"):
        raise RuntimeError(f"Generated quest3_clip_flange failed B-Rep/watertight gate: {brep_meta}")

    if cushion_stl is not None:
        grid_meta = build_mating_grid_from_cushion_stl(
            cushion_stl, params, out_dir / "quest3_mating_grid.npz"
        )
    else:
        # Fallback mating grid directly from the right-side-up flange perimeter
        ref = trimesh.load(str(ref_stl), force="mesh")
        ref.apply_transform(np.diag([-1.0, 1.0, -1.0, 1.0]))
        ref.fix_normals()
        out_loop, nrm_loop, n_half = _extract_symmetric_collar(ref, z_slice=-4.0, n_pts=params.collar_n_samples)
        ring_in_loop = _compute_variable_ring_inner_loop(out_loop, n_half, params)
        grid_meta = build_mating_grid(out_loop, ring_in_loop, params, out_dir / "quest3_mating_grid.npz")

    # Always export the flat-backed quick-print right-side-up Clip-Flange Test Ring STL into the pack
    # (and copy to test_ring_out if requested) so both standalone test prints and Studio fit-check zips share it.
    pack_test_ring = out_dir / "quest3_clip_test_ring.stl"
    with tempfile.TemporaryDirectory() as td:
        tr_meta = build_quest3_mating_collar_brep(
            ref_stl=ref_stl,
            out_step=Path(td) / "quest3_clip_test_ring.step",
            out_stl=pack_test_ring,
            rear_mode="flat",
            flat_rear_z=-8.50,
        )
    if not tr_meta.get("stl_watertight"):
        raise RuntimeError(f"Quest 3 flat-backed clip test ring failed watertight gate: {tr_meta}")
    if test_ring_out is not None and test_ring_out.resolve() != pack_test_ring.resolve():
        import shutil
        test_ring_out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(pack_test_ring, test_ring_out)

    flange_meta = {
        "stl_file": "quest3_clip_flange.stl",
        "step_file": "quest3_clip_flange.step",
        "grid_file": "quest3_mating_grid.npz",
        "test_ring_file": "quest3_clip_test_ring.stl",
        "builder": "build_quest3_mating_collar_brep.py (native 1-solid OpenCASCADE B-Rep, right-side-up Canonical)",
        "source_reference": "Exact continuous cross-sections from Quest 3 V3 reference + isolated cushion surface",
        "rear_mode": rear_mode,
        "features": [
            "4 exact rim-parallel grooved snap hooks (upper brow X_out=58.35..65.15, lower cheek X_out=18.70..25.50)",
            "Exact 4.77-deg drafted top-strap recess with R=1.0/2.5 mm concentric corner fillet & recessed Z=25.55..28.63 shelf",
            "Exact R=11.00 mm strap-arm U-notches (Y=+15.00, Z=+12.50 -> Z_min=+1.50 mm) & open nose U-arch (Z=+38.3..+41.97 mm)",
            "Class-A bi-cubic NURBS facial-cushion mating flange (0.038 mm median vs FaceCushionIsolated, 0.00 mm^3 optics/prox overlap)",
        ],
        "wall_thickness_mm": params.wall_thickness_mm,
        "bounds_mm": {
            "min": brep_meta["bounds_min"],
            "max": brep_meta["bounds_max"],
        },
        "brep_valid": bool(brep_meta["brep_valid"]),
        "brep_solids": int(brep_meta["brep_solids"]),
        "brep_faces": int(brep_meta["brep_faces"]),
        "brep_step_kb": float(brep_meta["step_kb"]),
        "stl_kb": float(brep_meta["stl_kb"]),
        "stl_triangles": int(brep_meta["stl_tris"]),
        "volume_mm3": float(brep_meta["brep_volume_mm3"]),
        "shells": int(brep_meta["stl_shells"]),
        "boundary_edges": int(brep_meta["stl_boundary_edges"]),
        "non_manifold_edges": int(brep_meta["stl_non_manifold_edges"]),
        "watertight": bool(brep_meta["stl_watertight"]),
        "test_ring": {
            "file": pack_test_ring.name,
            "path": str(test_ring_out if test_ring_out is not None else pack_test_ring),
            "kb": float(tr_meta["stl_kb"]),
            "tris": int(tr_meta["stl_tris"]),
            "volume_cm3": round(float(tr_meta["brep_volume_mm3"]) / 1000.0, 2),
            "bounds_min": tr_meta["bounds_min"],
            "bounds_max": tr_meta["bounds_max"],
            "shells": int(tr_meta["stl_shells"]),
            "boundary_edges": int(tr_meta["stl_boundary_edges"]),
            "non_manifold_edges": int(tr_meta["stl_non_manifold_edges"]),
            "watertight": bool(tr_meta["stl_watertight"]),
        },
    }
    return flange_meta, grid_meta


def _legacy_build_quest3_clip_flange_unused(
    ref_stl: Path,
    params: Quest3FlangeParams,
    out_dir: Path,
    test_ring_out: Path | None = None,
) -> tuple[dict, dict]:
    """Build Quest 3 parametric B-Rep STEP, watertight 1-shell STL, and flush mating grid."""
    ref = trimesh.load(str(ref_stl), force="mesh")
    ref.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    ref.fix_normals()

    out_loop, nrm_loop, n_half = _extract_symmetric_collar(ref, z_slice=-4.0, n_pts=params.collar_n_samples)
    wt = float(params.wall_thickness_mm) + float(params.hook_clearance_mm)
    lip_w = float(params.lip_inward_mm)
    lip_t = float(params.lip_thickness_z_mm)

    # Self-intersection-free, index-matched annular loops via Shapely buffering
    in_loop = _offset_symmetric_loop_shapely(out_loop, -wt, n_half)
    in_ov_loop = _offset_symmetric_loop_shapely(out_loop, -(wt - 0.35), n_half)
    sh_loop = _compute_mating_outer_loop(out_loop, nrm_loop, n_half, params)
    ring_in_loop = _compute_variable_ring_inner_loop(out_loop, n_half, params)

    # Front stiffening rim lip: active along brow, mid/upper temples (Y >= -2.0), and lower cheeks;
    # suppressed across horizontal nose shelf (|X|<=19.5, Y<-24), lower-temple notch (Y in [-26.5,-2.5], |X|>68),
    # and the 4 cantilever hook + slot zones!
    ox = out_loop[:, 0]
    oy = out_loop[:, 1]
    ax = np.abs(ox)
    in_nose_shelf = 0.5 * (1.0 + np.tanh((20.0 - ax) / 1.0)) * 0.5 * (1.0 + np.tanh((-24.0 - oy) / 2.5))
    in_low_notch = (
        0.5 * (1.0 + np.tanh((ax - 67.0) / 2.0))
        * 0.5 * (1.0 + np.tanh((oy - (-26.8)) / 1.4))
        * 0.5 * (1.0 + np.tanh(((-2.5) - oy) / 1.4))
    )
    in_brow_hk = (
        0.5 * (1.0 + np.tanh((ax - (params.brow_hook_x_span[0] - 1.5)) / 0.6))
        * 0.5 * (1.0 + np.tanh(((params.brow_hook_x_span[1] + 1.5) - ax) / 0.6))
        * (oy > 20.0)
    )
    in_cheek_hk = (
        0.5 * (1.0 + np.tanh((ax - (params.cheek_hook_x_span[0] - 1.5)) / 0.6))
        * 0.5 * (1.0 + np.tanh(((params.cheek_hook_x_span[1] + 1.5) - ax) / 0.6))
        * (oy < -20.0)
    )
    lip_mask = np.clip(1.0 - in_nose_shelf - in_low_notch - in_brow_hk - in_cheek_hk, 0.0, 1.0)
    lip_mask_half = lip_mask[:n_half].copy()
    lip_mask = np.concatenate([lip_mask_half, lip_mask_half[1:-1][::-1]])
    in_nrm = _compute_loop_normals(in_loop)
    lip_w_arr = (0.04 + (lip_w - 0.04) * lip_mask)[:, None]
    lip_loop = in_loop - lip_w_arr * in_nrm

    # Feature-preserving Z_front(s) directly from ref_stl (including proud hook tips; flanking U-slots separate hooks!)
    _, z_tip_half = _extract_z_front_per_station(ref, out_loop[:n_half], nrm_loop[:n_half], params)
    z_front_half = gaussian_filter1d(z_tip_half, sigma=0.40, mode="nearest")
    z_loop_1 = np.concatenate([z_front_half, z_front_half[1:-1][::-1]])

    z_loop_0 = eval_z_rear(
        out_loop[:, 0], out_loop[:, 1],
        params.rear_z_brow_mm, params.rear_z_nose_mm, params.rear_z_temple_mm,
    )
    z_loop_0 = gaussian_filter1d(z_loop_0, sigma=2.5, mode="wrap")
    z_half_0 = z_loop_0[:n_half].copy()
    z_loop_0 = np.concatenate([z_half_0, z_half_0[1:-1][::-1]])

    # Clean unbroken outer wall (out_loop) from z_loop_0 to z_loop_1; inner conical seating base sits strictly inside!
    sh_loop = out_loop.copy() if float(params.shoulder_out_mm) <= 0.05 else _compute_mating_outer_loop(out_loop, nrm_loop, n_half, params)
    out_ov_loop = _offset_symmetric_loop_shapely(out_loop, -0.55, n_half)
    # Compute true notch-aware Z_top ceiling so conical base stays strictly behind the Z=+1.52 mm U-notch!
    dy_n = out_loop[:, 1] - float(params.temple_notch_y_mm)
    r_n = float(params.temple_notch_radius_mm)
    z_notch_floor = np.where(
        (np.abs(out_loop[:, 0]) > 65.0) & (np.abs(dy_n) < r_n),
        float(params.temple_notch_z_center_mm) - np.sqrt(np.maximum(0.0, r_n * r_n - dy_n * dy_n)),
        999.0,
    )
    z_avail_top = np.minimum(z_loop_1, z_notch_floor)
    h_cone_out = np.minimum(2.40, np.maximum(1.30, (z_avail_top - z_loop_0) * 0.40))
    h_cone_in = np.minimum(float(params.cone_height_z_mm), np.maximum(2.10, (z_avail_top - 2.35) - z_loop_0))

    ring = _build_periodic_annular_solid(
        out_loop, in_loop, z_loop_0, z_loop_1, z_loop_0, z_loop_1
    )
    conical_base = _build_conical_transition_solid(
        out_ov_loop, ring_in_loop,
        out_ov_loop, in_ov_loop,
        z_loop_0 + 0.04, z_loop_0,
        z_loop_0 + h_cone_out, z_loop_0 + h_cone_in,
    )
    # 45-deg beveled rear face on front stiffening lip for support-free FDM printing
    z_lip_bot_in = np.maximum(z_loop_0 + 0.40, z_loop_1 - lip_t)
    z_lip_bot_ov = np.maximum(z_loop_0 + 0.25, z_loop_1 - lip_t - 0.95 * lip_w_arr[:, 0])
    catch_lip = _build_periodic_annular_solid(
        in_ov_loop, lip_loop, z_lip_bot_ov, z_loop_1 - 0.04, z_lip_bot_in, z_loop_1 - 0.04
    )

    ring_solids = [ring, conical_base, catch_lip]
    hook_solids = []
    chamfer_cuts = []
    slit_cuts = []
    vent_cuts = []

    def add_symmetric_curved_hooks(x_min: float, x_max: float, upper: bool, barb: float, z_len: float, slit_depth: float):
        sub_out = out_loop[:n_half]
        sub_nrm = nrm_loop[:n_half]
        mask = (
            (sub_out[:, 0] >= x_min)
            & (sub_out[:, 0] <= x_max)
            & ((sub_out[:, 1] > 15.0) if upper else (sub_out[:, 1] < -15.0))
        )
        idxs = np.where(mask)[0]
        if len(idxs) < 3:
            raise RuntimeError(f"Hook arc too short for X=[{x_min},{x_max}], upper={upper}")
        s_in = np.linspace(0.0, 1.0, len(idxs))
        s_out = np.linspace(0.0, 1.0, 23)
        arc_out = np.column_stack([np.interp(s_out, s_in, sub_out[idxs, 0]), np.interp(s_out, s_in, sub_out[idxs, 1])])
        arc_nrm = np.column_stack([np.interp(s_out, s_in, sub_nrm[idxs, 0]), np.interp(s_out, s_in, sub_nrm[idxs, 1])])
        arc_nrm /= np.maximum(np.linalg.norm(arc_nrm, axis=1, keepdims=True), 1e-8)
        arc_in = arc_out - wt * arc_nrm
        arc_ztip = np.interp(s_out, s_in, z_front_half[idxs])
        eff_barb = max(0.8, float(barb) - float(params.hook_clearance_mm))

        slit_w = 0.85
        t0 = (arc_out[1] - arc_out[0]) / max(float(np.linalg.norm(arc_out[1] - arc_out[0])), 1e-6)
        t1 = (arc_out[-1] - arc_out[-2]) / max(float(np.linalg.norm(arc_out[-1] - arc_out[-2])), 1e-6)

        # Extend outer lead-in chamfer cutter slightly into the two flanking slit positions so tip bevel is crisp end-to-end
        ch_out = np.vstack([arc_out[0] - 0.5 * slit_w * t0, arc_out, arc_out[-1] + 0.5 * slit_w * t1])
        ch_nrm = np.vstack([arc_nrm[0], arc_nrm, arc_nrm[-1]])
        ch_ztip = np.concatenate([[arc_ztip[0]], arc_ztip, [arc_ztip[-1]]])
        chamfer_cuts.append(_build_hook_outer_chamfer_cutter(ch_out, ch_nrm, ch_ztip, wt=wt))
        ch_out_m = ch_out[::-1].copy(); ch_out_m[:, 0] *= -1.0
        ch_nrm_m = ch_nrm[::-1].copy(); ch_nrm_m[:, 0] *= -1.0
        chamfer_cuts.append(_build_hook_outer_chamfer_cutter(ch_out_m, ch_nrm_m, ch_ztip[::-1], wt=wt))

        # Flanking flexure U-slots down to Z_tip - slit_depth
        for end_i, step_dir, tang in [(0, -1.0, t0), (-1, +1.0, t1)]:
            p_end = 0.5 * (arc_out[end_i] + arc_in[end_i]) + step_dir * (0.5 * slit_w + 0.12) * tang
            n_end = arc_nrm[end_i]
            phi_deg = float(np.rad2deg(np.arctan2(n_end[1], n_end[0])))
            z_top = float(arc_ztip[end_i])
            for sign in (1.0, -1.0):
                px = sign * float(p_end[0])
                py = float(p_end[1])
                ang = phi_deg if sign > 0 else (180.0 - phi_deg)
                slit = (
                    bd.Box(6.0, slit_w, slit_depth + 2.0)
                    .rotate(bd.Axis.Z, ang)
                    .move(bd.Location((px, py, z_top - slit_depth + 0.5 * (slit_depth + 2.0))))
                )
                slit_cuts.append(slit)

        hook_solids.append(
            _build_curve_following_hook(arc_in, arc_nrm, arc_ztip, barb_in=eff_barb)
        )
        arc_in_m = arc_in[::-1].copy(); arc_in_m[:, 0] *= -1.0
        arc_nrm_m = arc_nrm[::-1].copy(); arc_nrm_m[:, 0] *= -1.0
        hook_solids.append(
            _build_curve_following_hook(arc_in_m, arc_nrm_m, arc_ztip[::-1], barb_in=eff_barb)
        )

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

    # Preserve solid upper brow barrel faithful to face_cover_v3.stl (no unrequested vent cutouts)

    out_dir.mkdir(parents=True, exist_ok=True)
    all_brep_solids = ring_solids + hook_solids
    comp = bd.Compound(all_brep_solids)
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

    # Exact lower-temple R=11.00 mm stadium boolean cutters in explicit world (X, Y, Z) coordinates
    # (centered at Y=-15.00, Z=+12.52 mm, bottom tangent at Z=+1.52 mm -> 0.01 mm match to face_cover_v3.stl!)
    r_n = float(params.temple_notch_radius_mm)
    y_nc = float(params.temple_notch_y_mm)
    z_nc = float(params.temple_notch_z_center_mm)
    notch_cyl = mf.Manifold.cylinder(35.0, r_n, r_n, 64, center=False).rotate([0.0, 90.0, 0.0]).translate([60.0, y_nc, z_nc])
    notch_box = mf.Manifold.cube([35.0, 2.0 * r_n, 36.0], center=False).translate([60.0, y_nc - r_n, z_nc])
    notch_pos_m = notch_cyl + notch_box
    notch_neg_m = notch_pos_m.translate([-155.0, 0.0, 0.0])

    man = _solid_to_manifold(ring_solids[0].wrapped)
    for s in ring_solids[1:]:
        man = man + _solid_to_manifold(s.wrapped)
    for h in hook_solids:
        man = man + _solid_to_manifold(h.wrapped)
    man = man - notch_pos_m - notch_neg_m
    for cc in chamfer_cuts:
        man = man - _solid_to_manifold(cc.wrapped)
    for sc in slit_cuts:
        man = man - _solid_to_manifold(sc.wrapped)
    for vc in vent_cuts:
        man = man - _solid_to_manifold(vc.wrapped)

    # Enforce 0.0000 mm exact bilateral X-symmetry via +X half-space mirror union in Manifold3D
    half_box = mf.Manifold.cube([120.0, 140.0, 140.0], center=False).translate([0.0, -70.0, -40.0])
    man_pos = man ^ half_box
    m_pos = man_pos.to_mesh64()
    v_neg = np.asarray(m_pos.vert_properties, dtype=np.float32)[:, :3].copy()
    v_neg[:, 0] *= -1.0
    f_neg = np.asarray(m_pos.tri_verts, dtype=np.uint32)[:, [0, 2, 1]].copy()
    man_neg = mf.Manifold(mf.Mesh(vert_properties=v_neg, tri_verts=f_neg))
    man = man_pos + man_neg

    tm_out = _manifold_to_clean_trimesh(man)
    topo = _mesh_topology_stats(tm_out)
    if not topo["watertight"]:
        raise RuntimeError(f"Generated quest3_clip_flange.stl failed watertight/1-shell gate: {topo}")

    stl_out = out_dir / "quest3_clip_flange.stl"
    tm_out.export(str(stl_out))

    grid_meta = build_mating_grid(sh_loop, ring_in_loop, params, out_dir / "quest3_mating_grid.npz")

    test_ring_meta = None
    if test_ring_out is not None:
        test_ring_meta = build_quest3_clip_test_ring(man, sh_loop, ring_in_loop, params, test_ring_out)

    flange_meta = {
        "stl_file": "quest3_clip_flange.stl",
        "step_file": "quest3_clip_flange.step",
        "grid_file": "quest3_mating_grid.npz",
        "builder": "build_quest3_brep.py (arclength-symmetric NURBS B-Rep, conical carrier base, grooved latch hooks)",
        "source_reference": "Measured cross-sections from Quest 3 V3 facial interface reference STL",
        "features": [
            "4 grooved double-shoulder latch-pocket snap hooks (brow |X|=18.75..25.25, cheek |X|=57.25..64.75, 0.85 mm U-slots)",
            "Feature-preserving Z_front collar with +1.52 mm lower-temple saddle notch & trapezoidal nose shelf (Y=-34.80 mm)",
            "Self-supporting inner conical carrier seating base (0.00 mm unbroken outer wall, flush at strap-arm hinges)",
        ],
        "rear_mating_z_mm": {
            "brow_center": params.rear_z_brow_mm,
            "nose_center": params.rear_z_nose_mm,
            "temples": params.rear_z_temple_mm,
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
    if test_ring_meta is not None:
        flange_meta["test_ring"] = test_ring_meta
    return flange_meta, grid_meta


def build_headset_preview_from_scan(
    scan_stl: Path,
    out_dir: Path,
    decimate_reduction: float = 0.84,
) -> dict:
    """Decimate a seated Quest 3 reference scan STL into crisp web-viewer preview PLY & STL assets.

    Produces clean binary PLY with smooth vertex normals and understated, anti-aliased optical shading
    (matte off-white visor, dark-charcoal facial cavity & strap arms, smooth dark-slate coated pancake lenses
    with zero jagged triangle-edge color jumps).
    """
    import pyvista as pv

    tm = trimesh.load(str(scan_stl), force="mesh", process=True)
    tm.merge_vertices()
    verts = np.asarray(tm.vertices, dtype=np.float64)
    faces = np.asarray(tm.faces, dtype=np.int64)
    f_pv = np.hstack([np.full((len(faces), 1), 3, dtype=np.int64), faces]).ravel()
    pv_mesh = pv.PolyData(verts, f_pv)
    pv_dec = pv_mesh.decimate(float(decimate_reduction)).triangulate()
    pv_dec = pv_dec.compute_normals(
        cell_normals=False, point_normals=True, feature_angle=35.0,
        auto_orient_normals=True, consistent_normals=True, split_vertices=False,
    )

    dv = np.asarray(pv_dec.points, dtype=np.float32)
    dn = np.asarray(pv_dec.point_normals, dtype=np.float32)
    n_len = np.linalg.norm(dn, axis=1, keepdims=True)
    dn = dn / np.maximum(n_len, 1e-6)
    df = np.asarray(pv_dec.faces, dtype=np.int32).reshape(-1, 4)[:, 1:4]

    # Color zones in Studio Canonical frame (+X wearer left, +Y up, +Z forward into headset)
    x, y, z = dv[:, 0], dv[:, 1], dv[:, 2]
    ax = np.abs(x)
    nz = dn[:, 2]
    # Base: matte Quest 3 light warm-grey outer visor shell
    rgb = np.tile(np.array([218.0, 222.0, 228.0], dtype=np.float64), (len(dv), 1))

    # Front visor dark camera pills & vents
    m_front_pills = (z > 54.0) & (
        ((ax < 10.5) & (y > -12.0) & (y < 14.0))
        | ((ax > 27.0) & (ax < 47.0) & (y > -11.0) & (y < 15.0))
    )
    rgb[m_front_pills] = [34.0, 38.0, 44.0]

    # Side strap arms & hinge knuckles (dark charcoal)
    m_straps = (ax > 82.0) | ((ax > 76.0) & (z < 12.0))
    rgb[m_straps] = [42.0, 46.0, 54.0]

    # Rear facial cavity, inner baffle & deep nose bridge recess (matte dark charcoal)
    ny = dn[:, 1]
    m_cavity = (
        ((z < 30.0) & (ax < 81.5))
        | ((z < 56.0) & (ax < 25.0) & (y < -4.0) & ((nz < 0.25) | (ny > 0.35)))
    )
    rgb[m_cavity] = [44.0, 49.0, 58.0]

    # Smooth coated pancake lens shading (NO hard binary threshold across coarse decimated triangles!).
    # Blend subtly from matte cavity charcoal [44, 49, 58] -> deep coated optical slate [66, 86, 108]
    # with soft center sheen [82, 106, 130], smoothly attenuated by radial distance & rear-facing normal.
    r_lens = np.hypot(ax - 32.0, y - 0.5)
    t_rad = np.clip((20.0 - r_lens) / 7.0, 0.0, 1.0)
    t_rad = t_rad * t_rad * (3.0 - 2.0 * t_rad)
    t_z = np.clip((14.5 - z) / 3.5, 0.0, 1.0) * np.clip((z - 6.0) / 2.0, 0.0, 1.0)
    t_nrm = np.clip((-nz - 0.65) / 0.30, 0.0, 1.0)
    w_lens = t_rad * t_z * t_nrm
    t_core = np.clip((12.5 - r_lens) / 8.5, 0.0, 1.0)
    t_core = t_core * t_core * (3.0 - 2.0 * t_core)
    lens_col = (
        (1.0 - t_core)[:, None] * np.array([66.0, 86.0, 108.0])
        + t_core[:, None] * np.array([82.0, 106.0, 130.0])
    )
    rgb = (1.0 - w_lens)[:, None] * rgb + w_lens[:, None] * lens_col

    rgba = np.column_stack([np.clip(np.round(rgb), 0, 255).astype(np.uint8), np.full(len(dv), 255, dtype=np.uint8)])

    out_dir.mkdir(parents=True, exist_ok=True)
    ply_out = out_dir / "quest3_headset_preview.ply"
    stl_out = out_dir / "quest3_headset_preview.stl"

    # Write clean binary little-endian PLY (exact vertex + face schema expected by viewer3d.js)
    hdr = (
        "ply\n"
        "format binary_little_endian 1.0\n"
        f"element vertex {len(dv)}\n"
        "property float x\n"
        "property float y\n"
        "property float z\n"
        "property float nx\n"
        "property float ny\n"
        "property float nz\n"
        "property uchar red\n"
        "property uchar green\n"
        "property uchar blue\n"
        "property uchar alpha\n"
        f"element face {len(df)}\n"
        "property list uchar int vertex_indices\n"
        "end_header\n"
    ).encode("ascii")
    v_dt = np.dtype([
        ("x", "<f4"), ("y", "<f4"), ("z", "<f4"),
        ("nx", "<f4"), ("ny", "<f4"), ("nz", "<f4"),
        ("r", "u1"), ("g", "u1"), ("b", "u1"), ("a", "u1"),
    ])
    v_buf = np.empty(len(dv), dtype=v_dt)
    v_buf["x"], v_buf["y"], v_buf["z"] = dv[:, 0], dv[:, 1], dv[:, 2]
    v_buf["nx"], v_buf["ny"], v_buf["nz"] = dn[:, 0], dn[:, 1], dn[:, 2]
    v_buf["r"], v_buf["g"], v_buf["b"], v_buf["a"] = rgba[:, 0], rgba[:, 1], rgba[:, 2], rgba[:, 3]

    f_dt = np.dtype([("cnt", "u1"), ("i0", "<i4"), ("i1", "<i4"), ("i2", "<i4")])
    f_buf = np.empty(len(df), dtype=f_dt)
    f_buf["cnt"] = 3
    f_buf["i0"], f_buf["i1"], f_buf["i2"] = df[:, 0], df[:, 1], df[:, 2]
    with open(ply_out, "wb") as fp:
        fp.write(hdr)
        fp.write(v_buf.tobytes())
        fp.write(f_buf.tobytes())

    tm_dec = trimesh.Trimesh(vertices=dv, faces=df, process=False)
    tm_dec.export(str(stl_out))
    return {
        "ply_file": ply_out.name,
        "stl_file": stl_out.name,
        "ply_kb": round(ply_out.stat().st_size / 1024.0, 1),
        "stl_kb": round(stl_out.stat().st_size / 1024.0, 1),
        "vertices": int(len(dv)),
        "triangles": int(len(df)),
        "bounds_mm": {
            "min": np.round(dv.min(axis=0), 3).tolist(),
            "max": np.round(dv.max(axis=0), 3).tolist(),
        },
    }


def main():
    parser = argparse.ArgumentParser(description="Build watertight Quest 3 clip flange, mating grid & colliders")
    parser.add_argument("--ref-stl", type=Path, default=None, help="Path to measured Quest 3 hook reference STL")
    parser.add_argument("--cushion-stl", type=Path, default=None, help="Optional path to isolated Quest 3 cushion surface STL")
    parser.add_argument("--preview-scan-stl", type=Path, default=None, help="Optional seated Quest 3 visor scan STL to decimate into preview PLY/STL")
    parser.add_argument("--out-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--test-ring-out", type=Path, default=None, help="Optional path to export quick-print Quest 3 clip test ring STL")
    parser.add_argument("--clearance", type=float, default=0.0, help="Hook clearance offset (mm)")
    parser.add_argument("--pad-z-shift-brow", type=float, default=10.0, help="Forward +Z flange shift at brow (mm)")
    parser.add_argument("--pad-z-shift-cheek", type=float, default=7.25, help="Forward +Z flange shift at cheeks (mm)")
    parser.add_argument("--skip-flange", action="store_true", help="Only rebuild colliders from existing preview STL")
    parser.add_argument("--skip-colliders", action="store_true", help="Skip collider STL rebuild")
    args = parser.parse_args()

    out_dir = args.out_dir.resolve()
    spec_path = out_dir / "quest3_cad_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    params = Quest3FlangeParams(
        hook_clearance_mm=args.clearance,
        pad_z_shift_brow_mm=args.pad_z_shift_brow,
        pad_z_shift_cheek_mm=args.pad_z_shift_cheek,
    )

    if args.preview_scan_stl is not None:
        if not args.preview_scan_stl.is_file():
            raise SystemExit(f"ERROR: --preview-scan-stl not found: {args.preview_scan_stl}")
        prev_meta = build_headset_preview_from_scan(args.preview_scan_stl.resolve(), out_dir)
        spec["headset_preview"] = prev_meta
        print("Headset Preview:", json.dumps(prev_meta, indent=2))

    if not args.skip_flange:
        if args.ref_stl is None or not args.ref_stl.is_file():
            raise SystemExit("ERROR: --ref-stl <path/to/hook_ref.stl> is required to rebuild quest3_clip_flange.")
        tr_out = args.test_ring_out.resolve() if args.test_ring_out is not None else None
        cush_path = args.cushion_stl.resolve() if args.cushion_stl is not None else None
        flange_meta, grid_meta = build_quest3_clip_flange(
            args.ref_stl.resolve(), params, out_dir, test_ring_out=tr_out, cushion_stl=cush_path
        )
        spec["clip_flange"] = {k: v for k, v in flange_meta.items() if k != "test_ring"}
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
