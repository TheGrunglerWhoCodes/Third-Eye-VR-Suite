#!/usr/bin/env python3
"""Parametric OpenCASCADE / Build123d B-Rep builder for Meta Quest 3 clip flange.

Reconstructs a clean, watertight, strictly X-symmetric parametric B-Rep SOLID
from measured reference cross-sections in Studio Canonical frame:
  +X left, +Y up, +Z forward (toward lenses/headset), units in mm.

Uses 4 smooth ruled NURBS/BSpline surfaces sewn into a closed manifold solid:
  - Flat rear mating annulus at Z = rear_mating_z_mm (-8.50 mm)
  - Smooth outer BSpline barrel wall
  - Smooth inner BSpline barrel wall
  - Smooth front visor-contour rim following Z_front(theta)
Plus a continuous front inward catch lip and 4 parametric barbed snap hooks
(2x top brow, 2x lower cheek).

All key dimensions are exposed as named parameters in Quest3FlangeParams.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import trimesh
from scipy.ndimage import gaussian_filter1d
from scipy.spatial import cKDTree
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
from OCP.ShapeFix import ShapeFix_Shape, ShapeFix_Solid
from OCP.STEPControl import STEPControl_AsIs, STEPControl_Writer
from OCP.StlAPI import StlAPI_Writer
from OCP.TopAbs import TopAbs_FACE, TopAbs_SHELL, TopAbs_SOLID
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS

import build123d as bd

ROOT = Path(__file__).resolve().parent
ASSET_DIR = ROOT / "assets" / "quest3_cad"
DEFAULT_REF_STL = Path(
    "/home/treepdx/.gemini/antigravity/brain/d2cc7222-2800-4494-bf4b-982c34ea5253/"
    ".user_uploaded/media_1798014455922_453596d5.stl"
)


@dataclass
class Quest3FlangeParams:
    wall_thickness_mm: float = 1.50
    hook_clearance_mm: float = 0.00
    rear_mating_z_mm: float = -8.50
    nose_half_width_mm: float = 16.33
    nose_top_y_mm: float = -34.80
    lip_inward_mm: float = 1.50
    lip_thickness_z_mm: float = 2.40
    brow_hook_x_span: tuple[float, float] = (15.00, 25.50)
    brow_hook_z_span: tuple[float, float] = (28.80, 34.00)
    brow_hook_barb_in_mm: float = 1.80
    cheek_hook_x_span: tuple[float, float] = (54.50, 64.50)
    cheek_hook_barb_in_mm: float = 1.90
    collar_n_samples: int = 120


def _extract_symmetric_collar(ref_mesh: trimesh.Trimesh, z_slice: float = -5.0, n_pts: int = 120):
    """Extract strictly X-symmetric outer collar points & smooth unit outward normals."""
    sl = ref_mesh.section(plane_origin=[0, 0, z_slice], plane_normal=[0, 0, 1])
    loops = [sl.vertices[e.points][:, :2] for e in sl.entities]
    loops.sort(key=lambda p: -Polygon(p).area)
    outer_raw = np.asarray(loops[0], dtype=np.float64)

    poly = Polygon(outer_raw).buffer(0)
    ext = np.asarray(poly.exterior.coords[:-1], dtype=np.float64)
    ls = LineString(np.vstack([ext, ext[0]]))
    s_vals = np.linspace(0.0, ls.length, 720, endpoint=False)
    dense = np.array([[ls.interpolate(s).x, ls.interpolate(s).y] for s in s_vals])

    # +X half sorted from nose (-68 deg) around temple (0) to brow (+90 deg)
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


def _mirror_loop(half_pos: np.ndarray, nose_hw: float, nose_top_y: float):
    """Return closed 2D loop: smooth body + crisp straight nose bridge arch."""
    half_neg = half_pos[:-1][::-1].copy()
    half_neg[:, 0] *= -1.0
    body = np.vstack([half_pos, half_neg])
    return body, np.array([-nose_hw, body[-1, 1]]), np.array([-nose_hw, nose_top_y]), np.array([nose_hw, nose_top_y]), np.array([nose_hw, body[0, 1]])


def _build_ruled_annular_solid(
    out_xy: np.ndarray,
    in_xy: np.ndarray,
    out_z0: np.ndarray,
    out_z1: np.ndarray,
    in_z0: np.ndarray,
    in_z1: np.ndarray,
    nose_hw_out: float,
    nose_hw_in: float,
    nose_y_out: float,
    nose_y_in: float,
    z_nose_0: float,
    z_nose_1: float,
) -> bd.Solid:
    """Sew 4 pairs of matching smooth BSpline/line edges into a closed valid B-Rep SOLID."""

    def make_edges(body_xy, z_arr, nhw, ny, z_bridge):
        vecs = [bd.Vector(float(x), float(y), float(z)) for (x, y), z in zip(body_xy, z_arr)]
        e_body = bd.Edge.make_spline(vecs).wrapped
        p0 = gp_Pnt(float(body_xy[0, 0]), float(body_xy[0, 1]), float(z_arr[0]))
        p1 = gp_Pnt(float(body_xy[-1, 0]), float(body_xy[-1, 1]), float(z_arr[-1]))
        p_bl = gp_Pnt(-float(nhw), float(body_xy[-1, 1]), float(z_arr[-1]))
        p_nl = gp_Pnt(-float(nhw), float(ny), float(z_bridge))
        p_nr = gp_Pnt(float(nhw), float(ny), float(z_bridge))
        p_br = gp_Pnt(float(nhw), float(body_xy[0, 1]), float(z_arr[0]))
        return [
            e_body,
            BRepBuilderAPI_MakeEdge(p1, p_bl).Edge(),
            BRepBuilderAPI_MakeEdge(p_bl, p_nl).Edge(),
            BRepBuilderAPI_MakeEdge(p_nl, p_nr).Edge(),
            BRepBuilderAPI_MakeEdge(p_nr, p_br).Edge(),
            BRepBuilderAPI_MakeEdge(p_br, p0).Edge(),
        ]

    e_ob = make_edges(out_xy, out_z0, nose_hw_out, nose_y_out, z_nose_0)
    e_ot = make_edges(out_xy, out_z1, nose_hw_out, nose_y_out, z_nose_1)
    e_ib = make_edges(in_xy, in_z0, nose_hw_in, nose_y_in, z_nose_0)
    e_it = make_edges(in_xy, in_z1, nose_hw_in, nose_y_in, z_nose_1)

    sewing = BRepBuilderAPI_Sewing(1e-3)
    for k in range(len(e_ob)):
        sewing.Add(BRepFill.Face_s(e_ob[k], e_ot[k]))  # outer wall
        sewing.Add(BRepFill.Face_s(e_ib[k], e_it[k]))  # inner wall
        sewing.Add(BRepFill.Face_s(e_ob[k], e_ib[k]))  # rear cap
        sewing.Add(BRepFill.Face_s(e_ot[k], e_it[k]))  # front rim

    sewing.Perform()
    sewed = sewing.SewedShape()
    ex_sh = TopExp_Explorer(sewed, TopAbs_SHELL)
    if not ex_sh.More():
        raise RuntimeError("No closed shell produced by 4-surface sewing.")
    shell = TopoDS.Shell(ex_sh.Current())
    sm = BRepBuilderAPI_MakeSolid(shell)
    if not sm.IsDone():
        raise RuntimeError("BRepBuilderAPI_MakeSolid failed.")
    solid = sm.Solid()
    fixer = ShapeFix_Solid(solid)
    fixer.Perform()
    solid = fixer.Solid()

    props = GProp_GProps()
    BRepGProp.VolumeProperties_s(solid, props)
    if props.Mass() < 0:
        solid.Reverse()
    return bd.Solid(solid)


def build_quest3_clip_brep(ref_stl: Path, params: Quest3FlangeParams):
    """Build smooth parametric Quest 3 clip flange B-Rep using OpenCASCADE + Build123d."""
    ref = trimesh.load(str(ref_stl), force="mesh")
    ref.apply_transform(np.diag([1.0, -1.0, -1.0, 1.0]))
    ref.fix_normals()

    half_pos, nrm_pos = _extract_symmetric_collar(
        ref, z_slice=-5.0, n_pts=params.collar_n_samples
    )
    wt = float(params.wall_thickness_mm) + float(params.hook_clearance_mm)
    in_pos = half_pos - wt * nrm_pos
    in_pos[-1, 0] = 0.0

    out_xy, _, _, _, _ = _mirror_loop(half_pos, params.nose_half_width_mm, params.nose_top_y_mm)
    in_xy, _, _, _, _ = _mirror_loop(in_pos, params.nose_half_width_mm + wt, params.nose_top_y_mm + wt)

    outer_ls = LineString(np.vstack([
        out_xy,
        [-params.nose_half_width_mm, out_xy[-1, 1]],
        [-params.nose_half_width_mm, params.nose_top_y_mm],
        [params.nose_half_width_mm, params.nose_top_y_mm],
        [params.nose_half_width_mm, out_xy[0, 1]],
        out_xy[0],
    ]))
    grid_a, z_front = _extract_z_front_curve(ref, outer_ls)

    def sample_z(xy_arr: np.ndarray) -> np.ndarray:
        ang_abs = np.arctan2(xy_arr[:, 1], np.abs(xy_arr[:, 0]))
        z_s = np.interp(ang_abs, grid_a, z_front)
        # Enforce strict X symmetry on Z
        mid = len(z_s) // 2
        z_half = 0.5 * (z_s[:mid] + z_s[mid + 1:][::-1])
        return np.concatenate([z_half, [z_s[mid]], z_half[::-1]])

    z0 = float(params.rear_mating_z_mm)
    z_out_1 = sample_z(out_xy)
    z_in_1 = z_out_1.copy()
    z_out_0 = np.full_like(z_out_1, z0)
    z_nose_1 = float(np.interp(-np.pi / 2, grid_a, z_front))

    # 1. Main smooth annular barrel (24 analytic/BSpline faces!)
    ring = _build_ruled_annular_solid(
        out_xy=out_xy,
        in_xy=in_xy,
        out_z0=z_out_0,
        out_z1=z_out_1,
        in_z0=z_out_0,
        in_z1=z_in_1,
        nose_hw_out=params.nose_half_width_mm,
        nose_hw_in=params.nose_half_width_mm + wt,
        nose_y_out=params.nose_top_y_mm,
        nose_y_in=params.nose_top_y_mm + wt,
        z_nose_0=z0,
        z_nose_1=z_nose_1,
    )
    print(f"  main barrel: vol={ring.volume:.1f} mm^3, valid={BRepCheck_Analyzer(ring.wrapped).IsValid()}, faces={len(ring.faces())}")

    # 2. Continuous front inward catch lip (exact 1.50 mm step, 2.40 mm Z-height)
    lip_w = float(params.lip_inward_mm)
    lip_t = float(params.lip_thickness_z_mm)
    lip_pos = in_pos - lip_w * nrm_pos
    lip_pos[-1, 0] = 0.0
    lip_xy, _, _, _, _ = _mirror_loop(
        lip_pos,
        params.nose_half_width_mm + wt + lip_w,
        params.nose_top_y_mm + wt + lip_w,
    )
    # Slight 0.05 mm overlap into inner wall guarantees rock-solid boolean fuse
    in_ov_pos = in_pos + 0.05 * nrm_pos
    in_ov_pos[-1, 0] = 0.0
    in_ov_xy, _, _, _, _ = _mirror_loop(
        in_ov_pos,
        params.nose_half_width_mm + wt - 0.05,
        params.nose_top_y_mm + wt - 0.05,
    )
    catch_lip = _build_ruled_annular_solid(
        out_xy=in_ov_xy,
        in_xy=lip_xy,
        out_z0=z_in_1 - lip_t,
        out_z1=z_in_1 - 0.03,
        in_z0=z_in_1 - lip_t,
        in_z1=z_in_1 - 0.03,
        nose_hw_out=params.nose_half_width_mm + wt - 0.05,
        nose_hw_in=params.nose_half_width_mm + wt + lip_w,
        nose_y_out=params.nose_top_y_mm + wt - 0.05,
        nose_y_in=params.nose_top_y_mm + wt + lip_w,
        z_nose_0=z_nose_1 - lip_t,
        z_nose_1=z_nose_1 - 0.03,
    )
    print(f"  catch lip:   vol={catch_lip.volume:.1f} mm^3, valid={BRepCheck_Analyzer(catch_lip.wrapped).IsValid()}, faces={len(catch_lip.faces())}")

    # Export clean valid multi-body B-Rep Compound (avoids OpenCASCADE BSpline-BSpline fuse defects)
    # and union tessellated solids via manifold3d for a guaranteed watertight 1-shell STL.
    solids_list = [ring, catch_lip]

    # 3. 4 parametric barbed snap hooks (2x top brow, 2x lower cheek)
    hooks = []
    for sign in (1.0, -1.0):
        x0, x1 = params.brow_hook_x_span
        xc = sign * 0.5 * (x0 + x1)
        dx = x1 - x0
        m_b = (np.abs(in_pos[:, 0] - abs(xc)) < 2.0) & (in_pos[:, 1] > 20.0)
        y_wall = float(in_pos[m_b, 1].mean()) if m_b.any() else 41.2
        barb = float(params.brow_hook_barb_in_mm) - float(params.hook_clearance_mm)
        z_a, z_b = params.brow_hook_z_span
        yz_pts = [
            (y_wall + 0.4, z_a),
            (y_wall - barb, z_a + 1.2),
            (y_wall - barb, z_b - 1.4),
            (y_wall - 0.5 * barb, z_b),
            (y_wall + 0.4, z_b),
        ]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.YZ.offset(xc - 0.5 * dx)):
                with bd.BuildLine():
                    bd.Polyline(*yz_pts, close=True)
                bd.make_face()
            bd.extrude(amount=dx)
        hooks.append(bp.part)

    for sign in (1.0, -1.0):
        x0, x1 = params.cheek_hook_x_span
        xc = sign * 0.5 * (x0 + x1)
        dx = x1 - x0
        m_c = (np.abs(in_pos[:, 0] - abs(xc)) < 2.0) & (in_pos[:, 1] < -15.0)
        y_wall = float(in_pos[m_c, 1].mean()) if m_c.any() else -34.5
        z_tip = float(np.interp(np.arctan2(y_wall, abs(xc)), grid_a, z_front))
        barb = float(params.cheek_hook_barb_in_mm) - float(params.hook_clearance_mm)
        z_a, z_b = z_tip - 5.2, z_tip - 0.4
        yz_pts = [
            (y_wall - 0.4, z_a),
            (y_wall + barb, z_a + 1.1),
            (y_wall + barb, z_b - 1.3),
            (y_wall + 0.4 * barb, z_b),
            (y_wall - 0.4, z_b),
        ]
        with bd.BuildPart() as bp:
            with bd.BuildSketch(bd.Plane.YZ.offset(xc - 0.5 * dx)):
                with bd.BuildLine():
                    bd.Polyline(*yz_pts, close=True)
                bd.make_face()
            bd.extrude(amount=dx)
        hooks.append(bp.part)

    solids_list.extend(hooks)
    comp = bd.Compound(solids_list)
    shp = comp.wrapped
    is_valid = BRepCheck_Analyzer(shp).IsValid()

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
    return shp, solids_list, is_valid, n_solids, n_faces, vol, ref


def _union_solids_to_manifold_stl(solids_list: list, stl_out: Path) -> trimesh.Trimesh:
    """Tessellate each clean B-Rep solid and boolean-union via manifold3d into 1-shell watertight STL."""
    import tempfile
    import manifold3d as mf

    man_list = []
    with tempfile.TemporaryDirectory() as td:
        for i, s in enumerate(solids_list):
            tmp_stl = Path(td) / f"part_{i}.stl"
            BRepMesh_IncrementalMesh(s.wrapped, 0.08, False, 0.15, True)
            sw = StlAPI_Writer()
            sw.ASCIIMode = False
            sw.Write(s.wrapped, str(tmp_stl))
            tm = trimesh.load(str(tmp_stl), force="mesh")
            m = mf.Manifold(
                mf.Mesh(
                    vert_properties=np.asarray(tm.vertices, dtype=np.float32),
                    tri_verts=np.asarray(tm.faces, dtype=np.uint32),
                )
            )
            man_list.append(m)

    merged = man_list[0]
    for m in man_list[1:]:
        merged = merged + m
    out_mesh = merged.to_mesh64()
    tm_out = trimesh.Trimesh(
        vertices=np.asarray(out_mesh.vert_properties)[:, :3],
        faces=np.asarray(out_mesh.tri_verts),
        process=True,
    )
    tm_out.fix_normals()
    tm_out.export(str(stl_out))
    return tm_out


def main():
    parser = argparse.ArgumentParser(description="Build parametric smooth Quest 3 clip flange B-Rep")
    parser.add_argument("--ref-stl", type=Path, default=DEFAULT_REF_STL)
    parser.add_argument("--out-dir", type=Path, default=ASSET_DIR)
    parser.add_argument("--clearance", type=float, default=0.0, help="Hook clearance offset (mm)")
    args = parser.parse_args()

    params = Quest3FlangeParams(hook_clearance_mm=args.clearance)
    shp, solids_list, is_valid, n_solids, n_faces, vol, ref = build_quest3_clip_brep(args.ref_stl, params)

    print("Smooth Parametric B-Rep Summary:")
    print(f"  valid={is_valid}, solids={n_solids}, faces={n_faces} (vs 3810 STL tris!)")
    print(f"  volume={vol:.2f} mm^3 (ref STL={ref.volume:.2f} mm^3, delta={vol-ref.volume:+.2f} mm^3)")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    step_out = args.out_dir / "quest3_clip_flange.step"
    writer = STEPControl_Writer()
    writer.Transfer(shp, STEPControl_AsIs)
    st = writer.Write(str(step_out))
    print(f"Wrote {step_out} ({step_out.stat().st_size / 1024:.1f} KB, status={st})")

    stl_out = args.out_dir / "quest3_clip_flange.stl"
    gen = _union_solids_to_manifold_stl(solids_list, stl_out)
    print(f"Wrote {stl_out} ({stl_out.stat().st_size / 1024:.1f} KB)")
    pts_g = gen.sample(15000)
    pts_r = ref.sample(15000)
    d_gr, _ = cKDTree(ref.vertices).query(pts_g)
    d_rg, _ = cKDTree(gen.vertices).query(pts_r)
    print(f"  gen STL: {len(gen.faces)} tris, watertight={gen.is_watertight}")
    print(f"  bounds min={np.round(gen.bounds[0],2).tolist()}, max={np.round(gen.bounds[1],2).tolist()}")
    print(f"  gen->ref dist: median={np.median(d_gr):.3f} mm, p90={np.percentile(d_gr,90):.3f} mm")
    print(f"  ref->gen dist: median={np.median(d_rg):.3f} mm, p90={np.percentile(d_rg,90):.3f} mm")

    spec_path = args.out_dir / "quest3_cad_spec.json"
    spec = json.loads(spec_path.read_text()) if spec_path.is_file() else {}
    spec["clip_flange"] = {
        "stl_file": "quest3_clip_flange.stl",
        "step_file": "quest3_clip_flange.step",
        "grid_file": "quest3_mating_grid.npz",
        "builder": "build_quest3_brep.py (parametric 4-surface ruled NURBS B-Rep)",
        "source_reference": "Measured cross-sections from furryWallpaper Quest 3 V3 hook_test.stl (Thingiverse 6287878)",
        "bounds_mm": {
            "min": np.round(gen.bounds[0], 3).tolist(),
            "max": np.round(gen.bounds[1], 3).tolist(),
        },
        "rear_mating_z_mm": params.rear_mating_z_mm,
        "wall_thickness_mm": params.wall_thickness_mm,
        "hook_clearance_mm": params.hook_clearance_mm,
        "brep_valid": bool(is_valid),
        "brep_solids": int(n_solids),
        "brep_faces": int(n_faces),
        "brep_volume_mm3": round(vol, 2),
        "stl_triangles": int(len(gen.faces)),
        "gen_to_ref_median_mm": round(float(np.median(d_gr)), 3),
        "ref_to_gen_median_mm": round(float(np.median(d_rg)), 3),
    }
    spec_path.write_text(json.dumps(spec, indent=2) + "\n")
    print(f"Updated {spec_path}")


if __name__ == "__main__":
    main()
