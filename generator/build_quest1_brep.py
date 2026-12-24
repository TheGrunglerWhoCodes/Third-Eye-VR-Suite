#!/usr/bin/env python3
"""Parametric OpenCASCADE / Build123d B-Rep builder for Oculus Quest 1 clip flange.

Reconstructs the Quest 1 facial interface clip flange asset pack in Studio
Canonical frame (+X left, +Y up/brow, +Z forward toward lenses/headset clips,
units in mm) from the downloaded reference mesh Faceplate_Curved.stl
(giraycep, "Easy Print! Oculus Quest Face Pad").

Deliverables written to --out-dir (default: generator/assets/quest1_cad/):
  - quest1_clip_flange.step   Valid OpenCASCADE B-Rep compound (smooth ruled
                              curved NURBS barrel + 4 snap-in clip hooks)
  - quest1_clip_flange.stl    Watertight, clean binary STL preserving exact OEM
                              snap-in clip hooks and perimeter contour
  - quest1_mating_grid.npz    Float32 mating grid matching bsb_mating_grid.npz
                              schema (xs, ys, z_front, outer_sdf, eye_sdf,
                              hmd_zmin, strap_zmin, cs_face_z)
  - quest1_cad_spec.json      Machine-readable spec and verification metrics
  - ATTRIBUTION.txt           Reference mesh credit and modifications log
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import manifold3d as mf
import numpy as np
import trimesh
from scipy.ndimage import (
    binary_closing,
    binary_fill_holes,
    distance_transform_edt,
    gaussian_filter1d,
)
from scipy.spatial import cKDTree
from shapely.geometry import LineString, Polygon

from OCP.BRepBuilderAPI import (
    BRepBuilderAPI_MakeEdge,
    BRepBuilderAPI_MakeSolid,
    BRepBuilderAPI_Sewing,
)
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFill import BRepFill
from OCP.BRepGProp import BRepGProp
from OCP.gp import gp_Pnt
from OCP.GProp import GProp_GProps
from OCP.ShapeFix import ShapeFix_Solid
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

import build123d as bd

ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets" / "quest1_cad"
DEFAULT_REF_STL = Path("/home/treepdx/Downloads/Faceplate_Curved.stl")


@dataclass
class Quest1FlangeParams:
    wall_thickness_mm: float = 2.00
    rear_brow_z_mm: float = 14.00
    raw_brow_rear_z_shift_mm: float = 31.00
    brow_notch_half_width_mm: float = 14.68
    brow_notch_y_mm: float = 39.40
    top_clip_x_span: tuple[float, float] = (22.80, 35.00)
    top_clip_y_span: tuple[float, float] = (41.05, 45.30)
    top_clip_z_protrusion_mm: float = 7.40
    bot_clip_x_span: tuple[float, float] = (28.80, 34.00)
    bot_clip_y_span: tuple[float, float] = (-42.80, -35.00)
    bot_clip_z_protrusion_mm: float = 5.50
    collar_n_samples: int = 160
    grid_res_mm: float = 0.50
    grid_x_range: tuple[float, float] = (-86.0, 86.0)
    grid_y_range: tuple[float, float] = (-54.0, 54.0)


def canonicalize_quest1_mesh(ref_stl: Path, params: Quest1FlangeParams) -> tuple[trimesh.Trimesh, dict]:
    """Rotate Faceplate_Curved.stl into Studio Canonical frame (+X left, +Y up, +Z fwd).

    Source orientation: X left/right, Z up/down (brow notch + 2 top clips at +Z),
    Y depth (-Y forward into Quest 1 headset/clips, +Y backward toward face).
    Right-handed rotation Rx(-90 deg) maps (x, y, z) -> (x, z, -y), det = +1.0.
    """
    raw = trimesh.load(str(ref_stl), force="mesh")
    rot = np.array([
        [1.0,  0.0,  0.0, 0.0],
        [0.0,  0.0,  1.0, 0.0],
        [0.0, -1.0,  0.0, 0.0],
        [0.0,  0.0,  0.0, 1.0],
    ], dtype=np.float64)
    assert np.isclose(np.linalg.det(rot[:3, :3]), 1.0), "Transform must be right-handed"

    mesh = raw.copy()
    mesh.apply_transform(rot)
    cx = 0.5 * (mesh.bounds[0, 0] + mesh.bounds[1, 0])
    cy = 0.5 * (mesh.bounds[0, 1] + mesh.bounds[1, 1])
    z_shift = float(params.raw_brow_rear_z_shift_mm)
    mesh.apply_translation([-cx, -cy, z_shift])

    # Clean via manifold3d + trimesh merge_vertices to guarantee watertight 1-shell STL
    mf_in = mf.Manifold(
        mf.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
    )
    status = mf_in.status()
    if status != mf.Error.NoError:
        raise RuntimeError(f"Input mesh failed manifold3d validation: {status}")

    out_m = mf_in.to_mesh64()
    clean = trimesh.Trimesh(
        vertices=np.asarray(out_m.vert_properties)[:, :3],
        faces=np.asarray(out_m.tri_verts),
        process=True,
    )
    clean.merge_vertices()
    clean.fix_normals()

    # Record exact 4x4 transform from raw STL to Studio Canonical mm
    t_center = np.eye(4, dtype=np.float64)
    t_center[:3, 3] = [-cx, -cy, z_shift]
    t_4x4 = t_center @ rot

    # Measure X-symmetry residual
    v = clean.vertices
    v_flip = v.copy()
    v_flip[:, 0] *= -1.0
    d_sym, _ = cKDTree(v).query(v_flip)

    meta = {
        "transform_4x4": np.round(t_4x4, 6).tolist(),
        "rotation_det": float(np.linalg.det(rot[:3, :3])),
        "raw_center_offset_xy_mm": [round(float(cx), 4), round(float(cy), 4)],
        "z_shift_mm": round(z_shift, 4),
        "symmetry_median_mm": round(float(np.median(d_sym)), 5),
        "symmetry_p95_mm": round(float(np.percentile(d_sym, 95)), 4),
    }
    return clean, meta


def _extract_xy_loops(mesh: trimesh.Trimesh, params: Quest1FlangeParams):
    """Extract strictly X-symmetric outer and inner 2D XY loops from silhouette mask."""
    pts = np.vstack([mesh.vertices, mesh.sample(160000)])
    # Use polar angular sweep on the +X half for clean single-valued radial curves
    cx_eye, cy_eye = 0.0, 0.0
    n_half = params.collar_n_samples // 2

    # Sample evenly in polar angle theta from -pi/2 (nose) to +pi/2 (brow) on +X side
    thetas_half = np.linspace(-np.pi / 2.0, np.pi / 2.0, n_half)
    r_out = np.empty(n_half, dtype=np.float64)
    r_in = np.empty(n_half, dtype=np.float64)

    p_pos = pts[pts[:, 0] >= -0.25]
    dx = p_pos[:, 0] - cx_eye
    dy = p_pos[:, 1] - cy_eye
    ang = np.arctan2(dy, np.maximum(dx, 0.0))
    rad = np.hypot(dx, dy)

    win = np.deg2rad(2.2)
    for i, th in enumerate(thetas_half):
        m = np.abs(ang - th) < win
        if not m.any():
            m = np.abs(ang - th) < (2.5 * win)
        rs = rad[m]
        r_out[i] = float(np.percentile(rs, 99.2))
        r_in[i] = float(np.percentile(rs, 1.0))

    # Smooth gently while preserving brow notch transition
    r_out_s = gaussian_filter1d(r_out, sigma=0.9, mode="nearest")
    r_in_s = gaussian_filter1d(r_in, sigma=0.9, mode="nearest")
    # Ensure minimum wall width along XY projection
    r_in_s = np.minimum(r_in_s, r_out_s - 2.0)

    out_pos = np.column_stack([r_out_s * np.cos(thetas_half), r_out_s * np.sin(thetas_half)])
    in_pos = np.column_stack([r_in_s * np.cos(thetas_half), r_in_s * np.sin(thetas_half)])
    # Snap endpoints strictly to X=0 symmetry plane
    out_pos[0, 0] = 0.0
    out_pos[-1, 0] = 0.0
    in_pos[0, 0] = 0.0
    in_pos[-1, 0] = 0.0

    # Mirror to full closed loop (+X from nose to brow, then -X from brow to nose)
    out_neg = out_pos[1:-1][::-1].copy()
    out_neg[:, 0] *= -1.0
    in_neg = in_pos[1:-1][::-1].copy()
    in_neg[:, 0] *= -1.0

    out_xy = np.vstack([out_pos, out_neg])
    in_xy = np.vstack([in_pos, in_neg])
    return out_pos, in_pos, out_xy, in_xy


def _sample_curved_z(mesh: trimesh.Trimesh, xy_pos: np.ndarray, mode: str) -> np.ndarray:
    """Measure X-symmetric rear or front Z along a +X curve using local vertex percentiles."""
    v = mesh.vertices
    vn = mesh.vertex_normals
    if mode == "rear":
        sub = v[vn[:, 2] < -0.25]
    else:
        sub = v[vn[:, 2] > 0.25]
    # Include mirrored copy so symmetry plane (X=0) has symmetric support
    sub_m = sub.copy()
    sub_m[:, 0] *= -1.0
    pts = np.vstack([sub, sub_m])
    tree = cKDTree(pts[:, :2])

    z_vals = np.empty(len(xy_pos), dtype=np.float64)
    for i, (x, y) in enumerate(xy_pos):
        idx = tree.query_ball_point([x, y], r=3.2)
        if len(idx) < 5:
            _, nn = tree.query([x, y], k=12)
            idx = nn
        zs = pts[idx, 2]
        z_vals[i] = float(np.percentile(zs, 8.0 if mode == "rear" else 88.0))
    return gaussian_filter1d(z_vals, sigma=1.4, mode="nearest")


def _build_curved_barrel_solid(
    out_xy: np.ndarray,
    in_xy: np.ndarray,
    z_out_rear: np.ndarray,
    z_out_front: np.ndarray,
    z_in_rear: np.ndarray,
    z_in_front: np.ndarray,
) -> bd.Solid:
    """Sew 4 periodic smooth BSpline curve pairs into a valid closed B-Rep SOLID."""

    def make_periodic_edge(xy: np.ndarray, z_arr: np.ndarray):
        pts = [bd.Vector(float(x), float(y), float(z)) for (x, y), z in zip(xy, z_arr)]
        return bd.Edge.make_spline(pts, periodic=True).wrapped

    e_ob = make_periodic_edge(out_xy, z_out_rear)
    e_ot = make_periodic_edge(out_xy, z_out_front)
    e_ib = make_periodic_edge(in_xy, z_in_rear)
    e_it = make_periodic_edge(in_xy, z_in_front)

    sewing = BRepBuilderAPI_Sewing(1e-2)
    sewing.Add(BRepFill.Face_s(e_ob, e_ot))  # outer curved wall
    sewing.Add(BRepFill.Face_s(e_ib, e_it))  # inner curved wall
    sewing.Add(BRepFill.Face_s(e_ob, e_ib))  # rear curved mating surface
    sewing.Add(BRepFill.Face_s(e_ot, e_it))  # front visor-facing rim
    sewing.Perform()

    sewed = sewing.SewedShape()
    ex_sh = TopExp_Explorer(sewed, TopAbs_SHELL)
    if not ex_sh.More():
        raise RuntimeError("No closed shell produced when sewing Quest 1 curved barrel.")
    shell = TopoDS.Shell(ex_sh.Current())
    sm = BRepBuilderAPI_MakeSolid(shell)
    if not sm.IsDone():
        raise RuntimeError("BRepBuilderAPI_MakeSolid failed for Quest 1 barrel.")
    solid = sm.Solid()
    fixer = ShapeFix_Solid(solid)
    fixer.Perform()
    solid = fixer.Solid()

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props)
    if props.Mass() < 0:
        solid.Reverse()
    return bd.Solid(solid)


def build_quest1_brep_step(mesh: trimesh.Trimesh, params: Quest1FlangeParams, step_out: Path) -> dict:
    """Build valid OpenCASCADE B-Rep compound (curved NURBS barrel + 4 snap-in hooks)."""
    out_pos, in_pos, out_xy, in_xy = _extract_xy_loops(mesh, params)
    z_out_r_p = _sample_curved_z(mesh, out_pos, "rear")
    z_in_r_p = _sample_curved_z(mesh, in_pos, "rear")
    # Use clean uniform 2.00 mm barrel thickness along Z in B-Rep for crisp manifold walls
    z_out_f_p = z_out_r_p + float(params.wall_thickness_mm)
    z_in_f_p = z_in_r_p + float(params.wall_thickness_mm)

    def mirror_z(zp: np.ndarray) -> np.ndarray:
        return np.concatenate([zp, zp[1:-1][::-1]])

    barrel = _build_curved_barrel_solid(
        out_xy=out_xy,
        in_xy=in_xy,
        z_out_rear=mirror_z(z_out_r_p),
        z_out_front=mirror_z(z_out_f_p),
        z_in_rear=mirror_z(z_in_r_p),
        z_in_front=mirror_z(z_in_f_p),
    )

    # 4 parametric snap-in clip hooks matched to measured OEM positions
    v = mesh.vertices
    hooks: list[bd.Solid] = []

    # 2x top brow snap hooks
    tx0, tx1 = params.top_clip_x_span
    for sign in (1.0, -1.0):
        xc = sign * 0.5 * (tx0 + tx1)
        dx = tx1 - tx0
        p = v[(v[:, 0] * sign >= tx0) & (v[:, 0] * sign <= tx1) & (v[:, 1] > 40.0)]
        y_top = float(np.percentile(p[:, 1], 95))
        y_in = float(np.percentile(p[:, 1], 15))
        z_base = float(np.percentile(p[:, 2], 12)) + 0.5
        z_tip = float(np.percentile(p[:, 2], 99))
        barb = 1.60
        yz_pts = [
            (y_top, z_base),
            (y_top, z_tip - 1.2),
            (y_top - barb * 0.5, z_tip),
            (y_top - barb, z_tip - 1.0),
            (y_top - barb, z_base + 1.8),
            (max(y_in, y_top - 2.6), z_base),
        ]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.YZ.offset(xc - 0.5 * dx)):
                with bd.BuildLine():
                    bd.Polyline(*yz_pts, close=True)
                bd.make_face()
            bd.extrude(amount=dx)
        hooks.append(bp.part)

    # 2x lower cheek snap hooks (compact tabs seated flush on the curved cheek slope)
    bx0, bx1 = params.bot_clip_x_span
    for sign in (1.0, -1.0):
        xc = sign * 0.5 * (bx0 + bx1)
        dx = bx1 - bx0
        p = v[(v[:, 0] * sign >= bx0) & (v[:, 0] * sign <= bx1) & (v[:, 1] < -33.0)]
        y_bot = float(np.percentile(p[:, 1], 10))
        y_in = float(np.percentile(p[:, 1], 80))
        z_rear = float(np.percentile(p[:, 2], 15))
        z_base = z_rear + 0.5
        z_tip = z_rear + float(params.bot_clip_z_protrusion_mm)
        barb = 1.45
        yz_pts = [
            (y_bot, z_base),
            (y_bot, z_tip - 1.1),
            (y_bot + barb * 0.5, z_tip),
            (y_bot + barb, z_tip - 1.0),
            (y_bot + barb, z_base + 1.6),
            (min(y_in, y_bot + 2.4), z_base),
        ]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.YZ.offset(xc - 0.5 * dx)):
                with bd.BuildLine():
                    bd.Polyline(*yz_pts, close=True)
                bd.make_face()
            bd.extrude(amount=dx)
        hooks.append(bp.part)

    solids_list = [barrel, *hooks]
    comp = bd.Compound(solids_list)
    shp = comp.wrapped
    is_valid = bool(BRepCheck_Analyzer(shp).IsValid())

    ex_sol = TopExp_Explorer(shp, TopAbs_SOLID)
    n_solids = 0
    while ex_sol.More():
        n_solids += 1
        ex_sol.Next()

    ex_f = TopExp_Explorer(shp, TopAbs_FACE)
    n_faces = 0
    while ex_f.More():
        n_faces += 1
        ex_f.Next()

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(shp, props)
    vol = float(props.Mass())

    writer = STEPControl_Writer()
    writer.Transfer(shp, STEPControl_AsIs)
    st = writer.Write(str(step_out))

    # Measure barrel deviation vs canonical OEM mesh
    sample_pts = np.vstack([
        np.column_stack([out_xy, mirror_z(z_out_r_p)]),
        np.column_stack([out_xy, mirror_z(z_out_f_p)]),
        np.column_stack([in_xy, mirror_z(z_in_r_p)]),
        np.column_stack([in_xy, mirror_z(z_in_f_p)]),
    ])
    d_brep, _ = cKDTree(mesh.vertices).query(sample_pts)

    return {
        "valid": is_valid,
        "status": int(st),
        "solids": n_solids,
        "faces": n_faces,
        "volume_mm3": round(vol, 2),
        "size_kb": round(step_out.stat().st_size / 1024.0, 1),
        "barrel_to_ref_median_mm": round(float(np.median(d_brep)), 3),
        "barrel_to_ref_p90_mm": round(float(np.percentile(d_brep, 90)), 3),
    }


def build_mating_grid(mesh: trimesh.Trimesh, params: Quest1FlangeParams, npz_out: Path) -> dict:
    """Generate float32 mating grid matching exact bsb_mating_grid.npz schema."""
    res = float(params.grid_res_mm)
    xs = np.arange(params.grid_x_range[0], params.grid_x_range[1] + 0.5 * res, res, dtype=np.float32)
    ys = np.arange(params.grid_y_range[0], params.grid_y_range[1] + 0.5 * res, res, dtype=np.float32)
    H, W = len(ys), len(xs)

    # Dense XY surface sample for accurate flange band occupancy
    pts = np.vstack([mesh.vertices, mesh.sample(220000)])
    occ = np.zeros((H, W), dtype=bool)
    ix = np.clip(np.round((pts[:, 0] - xs[0]) / res).astype(np.int32), 0, W - 1)
    iy = np.clip(np.round((pts[:, 1] - ys[0]) / res).astype(np.int32), 0, H - 1)
    occ[iy, ix] = True

    occ_closed = binary_closing(occ, iterations=2)
    filled = binary_fill_holes(occ_closed)
    eye = filled & (~occ_closed)

    # Standard Euclidean SDF convention (matching bsb_cad & quest3_cad):
    #   < 0 inside contour, > 0 outside contour
    d_out_in = distance_transform_edt(filled) * res
    d_out_out = distance_transform_edt(~filled) * res
    outer_sdf = (d_out_out - d_out_in).astype(np.float32)

    d_eye_in = distance_transform_edt(eye) * res
    d_eye_out = distance_transform_edt(~eye) * res
    eye_sdf = (d_eye_out - d_eye_in).astype(np.float32)

    # Build smooth curved rear mating surface Z(x, y) from rear-facing vertices
    vn = mesh.vertex_normals
    rear_v = mesh.vertices[vn[:, 2] < -0.25]
    rear_flip = rear_v.copy()
    rear_flip[:, 0] *= -1.0
    rear_sym = np.vstack([rear_v, rear_flip])

    gx, gy = np.meshgrid(xs, ys)
    qpts = np.column_stack([gx.ravel(), gy.ravel()])
    tree = cKDTree(rear_sym[:, :2])
    dists, nn_idx = tree.query(qpts, k=8)
    w = 1.0 / np.maximum(dists, 0.25) ** 2
    z_interp = np.sum(w * rear_sym[nn_idx, 2], axis=1) / np.sum(w, axis=1)
    z_front = z_interp.reshape(H, W).astype(np.float32)

    # hmd_zmin: curved rear Z on the physical flange footprint, 999.0 outside
    flange_band = occ_closed
    hmd_zmin = np.full((H, W), 999.0, dtype=np.float32)
    hmd_zmin[flange_band] = z_front[flange_band]

    strap_zmin = np.full((H, W), 999.0, dtype=np.float32)
    cs_face_z = z_front.copy()

    np.savez_compressed(
        str(npz_out),
        xs=xs,
        ys=ys,
        z_front=z_front,
        outer_sdf=outer_sdf,
        eye_sdf=eye_sdf,
        hmd_zmin=hmd_zmin,
        strap_zmin=strap_zmin,
        cs_face_z=cs_face_z,
    )

    return {
        "grid_shape": [int(H), int(W)],
        "grid_res_mm": res,
        "x_range_mm": [float(xs[0]), float(xs[-1])],
        "y_range_mm": [float(ys[0]), float(ys[-1])],
        "z_front_range_mm": [round(float(z_front.min()), 3), round(float(z_front.max()), 3)],
        "flange_area_mm2": round(float(flange_band.sum() * res * res), 1),
        "eye_area_mm2": round(float(eye.sum() * res * res), 1),
        "size_kb": round(npz_out.stat().st_size / 1024.0, 1),
    }


def write_attribution(out_dir: Path) -> None:
    text = (
        "Oculus Quest 1 Clip Flange Reference Asset Pack\n"
        "\n"
        "Reference source: giraycep, \"Easy Print! Oculus Quest Face Pad\"\n"
        "Source file: Faceplate_Curved.stl (35,596 triangles, watertight).\n"
        "Role: Dimensional and snap-in clip hook reference for Quest 1 compatibility.\n"
        "\n"
        "Modifications made for Studio asset pack:\n"
        "- Rotated into Studio Canonical frame (+X left, +Y up/brow, +Z forward toward\n"
        "  lenses and headset clips) via right-handed Rx(-90 deg) transform (det = +1).\n"
        "- Centered symmetrically on X and Y bounding-box midpoints.\n"
        "- Translated along Z so the brow rear mating face sits at Z = -8.50 mm.\n"
        "- Validated and re-emitted as clean watertight binary STL via manifold3d.\n"
        "- Built companion parametric OpenCASCADE B-Rep compound (quest1_clip_flange.step)\n"
        "  with smooth ruled curved NURBS barrel and 4 snap-in clip hook solids.\n"
        "- Computed float32 conformal mating grid (quest1_mating_grid.npz).\n"
    )
    (out_dir / "ATTRIBUTION.txt").write_text(text)


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Oculus Quest 1 clip flange B-Rep and Studio asset pack")
    parser.add_argument("--ref-stl", type=Path, default=DEFAULT_REF_STL)
    parser.add_argument("--out-dir", type=Path, default=ASSET_DIR)
    args = parser.parse_args()

    params = Quest1FlangeParams()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print("1. Canonicalizing Quest 1 reference mesh...")
    mesh, canon_meta = canonicalize_quest1_mesh(args.ref_stl, params)

    stl_out = args.out_dir / "quest1_clip_flange.stl"
    mesh.export(str(stl_out), file_type="stl")
    mf_check = mf.Manifold(
        mf.Mesh(
            vert_properties=np.asarray(mesh.vertices, dtype=np.float32),
            tri_verts=np.asarray(mesh.faces, dtype=np.uint32),
        )
    )
    stl_status = mf_check.status()
    assert stl_status == mf.Error.NoError, f"Exported STL failed manifold check: {stl_status}"
    print(
        f"   Wrote {stl_out} ({stl_out.stat().st_size / 1024:.1f} KB, "
        f"{len(mesh.faces)} tris, watertight={mesh.is_watertight}, "
        f"manifold={stl_status}, vol={mesh.volume:.2f} mm^3)"
    )

    print("2. Building parametric OpenCASCADE B-Rep STEP...")
    step_out = args.out_dir / "quest1_clip_flange.step"
    brep_meta = build_quest1_brep_step(mesh, params, step_out)
    print(
        f"   Wrote {step_out} ({brep_meta['size_kb']} KB, valid={brep_meta['valid']}, "
        f"solids={brep_meta['solids']}, faces={brep_meta['faces']}, "
        f"barrel->ref med={brep_meta['barrel_to_ref_median_mm']} mm)"
    )

    print("3. Computing float32 mating grid NPZ...")
    npz_out = args.out_dir / "quest1_mating_grid.npz"
    grid_meta = build_mating_grid(mesh, params, npz_out)
    print(
        f"   Wrote {npz_out} ({grid_meta['size_kb']} KB, shape={grid_meta['grid_shape']}, "
        f"z_front={grid_meta['z_front_range_mm']})"
    )

    print("4. Writing ATTRIBUTION.txt and quest1_cad_spec.json...")
    write_attribution(args.out_dir)

    spec = {
        "schema": 1,
        "headset": "quest1",
        "source": "giraycep, \"Easy Print! Oculus Quest Face Pad\" (dimensional reference)",
        "source_file": args.ref_stl.name,
        "coordinate_frame": "Studio Canonical (+X Left, +Y Up, +Z Forward into headset, mm)",
        "transform_stl_to_studio_4x4": canon_meta["transform_4x4"],
        "alignment": {
            "rotation_desc": "Rx(-90 deg): (x, y, z) -> (x, z, -y)",
            "rotation_det": canon_meta["rotation_det"],
            "raw_center_offset_xy_mm": canon_meta["raw_center_offset_xy_mm"],
            "z_shift_mm": canon_meta["z_shift_mm"],
            "rear_brow_z_mm": params.rear_brow_z_mm,
            "symmetry_median_mm": canon_meta["symmetry_median_mm"],
            "symmetry_p95_mm": canon_meta["symmetry_p95_mm"],
        },
        "optics": {
            "lens_plane_z": 10.0,
            "opt_y": 0.0,
            "nominal_ipd_mm": 64.0,
            "adjustable_ipd": True,
        },
        "clip_flange": {
            "stl_file": "quest1_clip_flange.stl",
            "step_file": "quest1_clip_flange.step",
            "grid_file": "quest1_mating_grid.npz",
            "builder": "build_quest1_brep.py (canonical OEM STL + parametric ruled curved NURBS B-Rep)",
            "source_reference": "giraycep, \"Easy Print! Oculus Quest Face Pad\" (Faceplate_Curved.stl)",
            "wall_thickness_mm": params.wall_thickness_mm,
            "rear_brow_z_mm": params.rear_brow_z_mm,
            "bounds_mm": {
                "min": np.round(mesh.bounds[0], 3).tolist(),
                "max": np.round(mesh.bounds[1], 3).tolist(),
            },
            "extents_mm": np.round(mesh.extents, 3).tolist(),
            "stl_triangles": int(len(mesh.faces)),
            "stl_vertices": int(len(mesh.vertices)),
            "stl_size_kb": round(stl_out.stat().st_size / 1024.0, 1),
            "stl_watertight": bool(mesh.is_watertight),
            "stl_is_volume": bool(mesh.is_volume),
            "stl_volume_mm3": round(float(mesh.volume), 2),
            "stl_manifold_status": str(stl_status),
            "brep_valid": brep_meta["valid"],
            "brep_solids": brep_meta["solids"],
            "brep_faces": brep_meta["faces"],
            "brep_volume_mm3": brep_meta["volume_mm3"],
            "brep_step_kb": brep_meta["size_kb"],
            "brep_barrel_to_ref_median_mm": brep_meta["barrel_to_ref_median_mm"],
            "brep_barrel_to_ref_p90_mm": brep_meta["barrel_to_ref_p90_mm"],
            "mating_grid": grid_meta,
        },
    }
    spec_path = args.out_dir / "quest1_cad_spec.json"
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"   Wrote {spec_path}")


if __name__ == "__main__":
    main()
