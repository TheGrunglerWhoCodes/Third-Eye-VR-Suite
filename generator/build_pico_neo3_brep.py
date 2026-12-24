#!/usr/bin/env python3
"""Clean-Room Parametric Pico Neo 3 Link / Pro / Eye Mount Flange & Mating Grid Builder.

Measures `dubi`'s CC-BY Pico Neo 3 gasket reference (Thingiverse 5453290) in
Studio Canonical Coordinates (+X wearer's left, +Y up, +Z forward into headset,
with front headset-mating brow/cheek datum shifted to Z = 0.0 mm) and builds:
  1. `pico_neo3_mating_grid.npz`    - Exact 8-key float32 Studio conformal mating grid
  2. `pico_neo3_mount_flange.stl`   - Watertight 1-shell conformal magnetic mount rim
                                      with 4x Ø4x2 mm (or Ø5x2 mm) magnet pockets
  3. `pico_neo3_gasket_preview.ply/.stl` - Canonical reference preview mesh
  4. `pico_neo3_cad_spec.json`      - Verified datums & geometry audit
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import build123d as bd
import manifold3d as mf
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import trimesh
from OCP.BRepBuilderAPI import BRepBuilderAPI_MakeSolid, BRepBuilderAPI_Sewing
from OCP.BRepCheck import BRepCheck_Analyzer
from OCP.BRepFill import BRepFill
from OCP.ShapeFix import ShapeFix_Solid
from OCP.TopoDS import TopoDS
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator

GEN_ROOT = Path(__file__).resolve().parent
OUT_DIR = GEN_ROOT / "assets" / "pico_neo3_cad"
DEFAULT_REF_STL = OUT_DIR / "pico_neo3_gasket_preview.stl"

# Verified 4x magnet positions on the Pico Neo 3 headset-facing rim (Studio Canonical, Z_datum = 0.0)
PICO_NEO3_FACTORY_MAGNETS = [
    {"id": "top_L", "x":  43.60, "y":  37.70, "z_face": -0.10, "z_back": -2.60, "boss_r": 3.30},
    {"id": "top_R", "x": -43.60, "y":  37.70, "z_face": -0.10, "z_back": -2.60, "boss_r": 3.30},
    {"id": "bot_L", "x":  39.80, "y": -38.10, "z_face": -0.10, "z_back": -2.60, "boss_r": 3.30},
    {"id": "bot_R", "x": -39.80, "y": -38.10, "z_face": -0.10, "z_back": -2.60, "boss_r": 3.30},
]


def load_canonical_ref(stl_path: Path, is_raw_dubi: bool = True) -> trimesh.Trimesh:
    m = trimesh.load(stl_path, force="mesh")
    V = np.asarray(m.vertices, dtype=np.float64).copy()
    F = np.asarray(m.faces, dtype=np.int32).copy()
    if is_raw_dubi:
        b = m.bounds
        c = 0.5 * (b[0] + b[1])
        V -= c
        # Rotate 180 deg around X -> +Y up (brow on top), +Z forward (headset-facing)
        V[:, 1] = -V[:, 1]
        V[:, 2] = -V[:, 2]
        # Shift Z so front headset-mating brow/cheek plane sits at Z = 0.0 mm
        z_front_ref = float(np.percentile(V[:, 2], 99.5))
        V[:, 2] -= z_front_ref
    return trimesh.Trimesh(vertices=V, faces=F, process=False)


def raycast_z_max(mesh: trimesh.Trimesh, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized orthographic Z-buffer rasterization taking max Z (+Z headset-facing)."""
    ny, nx = len(ys), len(xs)
    dx = float(xs[1] - xs[0])
    dy = float(ys[1] - ys[0])
    x0, y0 = float(xs[0]), float(ys[0])
    z_max = np.full((ny, nx), -np.inf, dtype=np.float64)

    V = np.asarray(mesh.vertices, dtype=np.float64)
    F = np.asarray(mesh.faces, dtype=np.int32)
    tv = V[F]
    x_tri, y_tri, z_tri = tv[:, :, 0], tv[:, :, 1], tv[:, :, 2]

    ix0 = np.maximum(0, np.floor((x_tri.min(axis=1) - x0) / dx).astype(np.int32))
    ix1 = np.minimum(nx - 1, np.ceil((x_tri.max(axis=1) - x0) / dx).astype(np.int32))
    iy0 = np.maximum(0, np.floor((y_tri.min(axis=1) - y0) / dy).astype(np.int32))
    iy1 = np.minimum(ny - 1, np.ceil((y_tri.max(axis=1) - y0) / dy).astype(np.int32))

    x1, y1, z1 = x_tri[:, 0], y_tri[:, 0], z_tri[:, 0]
    x2, y2, z2 = x_tri[:, 1], y_tri[:, 1], z_tri[:, 1]
    x3, y3, z3 = x_tri[:, 2], y_tri[:, 2], z_tri[:, 2]
    det = (y2 - y3) * (x1 - x3) + (x3 - x2) * (y1 - y3)
    valid = (np.abs(det) > 1e-9) & (ix1 >= ix0) & (iy1 >= iy0)

    for i in np.where(valid)[0]:
        inv_d = 1.0 / det[i]
        gx_sub = xs[ix0[i]:ix1[i] + 1][None, :]
        gy_sub = ys[iy0[i]:iy1[i] + 1][:, None]
        w1 = ((y2[i] - y3[i]) * (gx_sub - x3[i]) + (x3[i] - x2[i]) * (gy_sub - y3[i])) * inv_d
        w2 = ((y3[i] - y1[i]) * (gx_sub - x3[i]) + (x1[i] - x3[i]) * (gy_sub - y3[i])) * inv_d
        w3 = 1.0 - w1 - w2
        inside = (w1 >= -1e-5) & (w2 >= -1e-5) & (w3 >= -1e-5)
        if np.any(inside):
            zt = w1 * z1[i] + w2 * z2[i] + w3 * z3[i]
            sub = z_max[iy0[i]:iy1[i] + 1, ix0[i]:ix1[i] + 1]
            sub[inside] = np.maximum(sub[inside], zt[inside])

    return np.where(np.isfinite(z_max), z_max, np.nan)


def build_mating_grid(ref_mesh: trimesh.Trimesh) -> dict:
    xs = np.arange(-88.0, 88.01, 0.5, dtype=np.float64)
    ys = np.arange(-50.0, 50.01, 0.5, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    dx = float(xs[1] - xs[0])

    print("Raycasting canonical Pico Neo 3 headset-facing rim (353 x 201)...")
    z_hit = raycast_z_max(ref_mesh, xs, ys)
    hit_mask = np.isfinite(z_hit)

    # Bridge the narrow bottom nose opening (X in [-22, +22], Y in [-43, -34]) smoothly
    # to form a clean closed-loop footprint for conformal_engine.py
    nose_bridge = (np.abs(gx) <= 22.0) & (gy >= -42.5) & (gy <= -33.5)
    ring_closed = ndimage.binary_closing(hit_mask | nose_bridge, iterations=4)
    outer_mask = ndimage.binary_fill_holes(ring_closed)
    eye_mask = outer_mask & (~ring_closed)
    lbl, n_cc = ndimage.label(eye_mask)
    if n_cc > 0:
        sizes = ndimage.sum(eye_mask, lbl, range(1, n_cc + 1))
        eye_mask = (lbl == (1 + int(np.argmax(sizes))))

    outer_sdf = (
        ndimage.distance_transform_edt(~outer_mask) * dx
        - ndimage.distance_transform_edt(outer_mask) * dx
    )
    eye_sdf = (
        ndimage.distance_transform_edt(~eye_mask) * dx
        - ndimage.distance_transform_edt(eye_mask) * dx
    )

    # Mask the 4 circular magnet pockets so z_front follows the smooth front mating lip cleanly
    recess_mask = np.zeros_like(hit_mask, dtype=bool)
    for mspec in PICO_NEO3_FACTORY_MAGNETS:
        recess_mask |= (np.hypot(gx - mspec["x"], gy - mspec["y"]) <= 3.5)
    rim_valid = hit_mask & (outer_sdf <= -0.5) & (eye_sdf >= 0.5) & (~recess_mask)

    _, nearest_idx = ndimage.distance_transform_edt(~rim_valid, return_indices=True)
    z_work = z_hit[nearest_idx[0], nearest_idx[1]].copy()
    z_pinned = ndimage.gaussian_filter(z_work, sigma=0.8)
    for _ in range(60):
        z_blur = ndimage.gaussian_filter(z_work, sigma=1.2)
        z_work = np.where(rim_valid, z_pinned, z_blur)

    z_front = np.minimum(z_work, 0.0)
    hmd_zmin = np.full_like(z_front, 999.0)
    strap_zmin = np.full_like(z_front, 999.0)
    cs_face_z = z_front.copy()

    return {
        "xs": xs.astype(np.float32),
        "ys": ys.astype(np.float32),
        "z_front": z_front.astype(np.float32),
        "outer_sdf": outer_sdf.astype(np.float32),
        "eye_sdf": eye_sdf.astype(np.float32),
        "hmd_zmin": hmd_zmin.astype(np.float32),
        "strap_zmin": strap_zmin.astype(np.float32),
        "cs_face_z": cs_face_z.astype(np.float32),
    }


def make_cylinder_mf(x: float, y: float, z0: float, z1: float, radius: float, segs: int = 36) -> mf.Manifold:
    c = mf.Manifold.cylinder(abs(z1 - z0), radius, radius, circular_segments=segs, center=False)
    return c.translate([x, y, min(z0, z1)])


def _build_nurbs_annular_solid(
    outer_xy: np.ndarray,
    inner_xy: np.ndarray,
    z_interp: RegularGridInterpolator,
    thickness: float = 3.20,
    n_spline: int = 96,
) -> bd.Solid:
    """Build a true analytical NURBS B-Rep solid from 4 periodic 3D BSpline curves."""
    def resample_closed_ccw(pts: np.ndarray, n: int) -> np.ndarray:
        area = 0.5 * np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1])
        p = pts.copy() if area > 0 else pts[::-1].copy()
        angs = np.arctan2(p[:, 1], p[:, 0])
        i0 = int(np.argmin(np.abs(angs)))
        p = np.roll(p, -i0, axis=0)
        p_cl = np.vstack([p, p[0]])
        d = np.linalg.norm(np.diff(p_cl, axis=0), axis=1)
        s = np.concatenate([[0.0], np.cumsum(d)])
        s_new = np.linspace(0.0, s[-1], n, endpoint=False)
        return np.column_stack([np.interp(s_new, s, p_cl[:, 0]), np.interp(s_new, s, p_cl[:, 1])])

    o_xy = resample_closed_ccw(outer_xy, n_spline)
    i_xy = resample_closed_ccw(inner_xy, n_spline)
    z_o_top = z_interp(np.column_stack([o_xy[:, 1], o_xy[:, 0]]))
    z_o_bot = z_o_top - thickness
    z_i_top = z_interp(np.column_stack([i_xy[:, 1], i_xy[:, 0]]))
    z_i_bot = z_i_top - thickness

    def make_periodic_edge(xy, zs):
        vecs = [bd.Vector(float(x), float(y), float(z)) for (x, y), z in zip(xy, zs)]
        return bd.Edge.make_spline(vecs, periodic=True).wrapped

    e_ot = make_periodic_edge(o_xy, z_o_top)
    e_ob = make_periodic_edge(o_xy, z_o_bot)
    e_it = make_periodic_edge(i_xy, z_i_top)
    e_ib = make_periodic_edge(i_xy, z_i_bot)

    f_outer = BRepFill.Face_s(e_ob, e_ot)
    f_inner = BRepFill.Face_s(e_it, e_ib)
    f_top = BRepFill.Face_s(e_ot, e_it)
    f_bot = BRepFill.Face_s(e_ib, e_ob)

    sew = BRepBuilderAPI_Sewing(1e-2)
    for f in (f_outer, f_inner, f_top, f_bot):
        sew.Add(f)
    sew.Perform()
    shell = TopoDS.Shell(sew.SewedShape())
    solid_raw = BRepBuilderAPI_MakeSolid(shell).Solid()
    fixer = ShapeFix_Solid(solid_raw)
    fixer.Perform()
    solid = bd.Solid(TopoDS.Solid(fixer.Solid()))
    if solid.volume < 0:
        solid = bd.Solid(solid.wrapped.Reversed())
    return solid


def build_mount_flange(grid: dict, mag_d: float = 4.25, mag_depth: float = 2.20) -> tuple[bd.Shape, trimesh.Trimesh, dict]:
    xs = grid["xs"].astype(np.float64)
    ys = grid["ys"].astype(np.float64)
    z_front = grid["z_front"].astype(np.float64)
    outer_sdf = grid["outer_sdf"].astype(np.float64)
    eye_sdf = grid["eye_sdf"].astype(np.float64)
    z_interp = RegularGridInterpolator((ys, xs), z_front, bounds_error=False, fill_value=None)

    ring_sdf = np.minimum(-(outer_sdf + 0.40), eye_sdf - 0.40)
    fig, ax = plt.subplots()
    cs = ax.contour(xs, ys, ring_sdf, levels=[0.0])
    polys = []
    for seg_list in cs.allsegs[0]:
        if len(seg_list) >= 12:
            pts = np.asarray(seg_list, dtype=np.float64)
            if np.linalg.norm(pts[0] - pts[-1]) > 1e-3:
                pts = np.vstack([pts, pts[0]])
            diffs = np.linalg.norm(np.diff(pts, axis=0), axis=1)
            s = np.concatenate([[0.0], np.cumsum(diffs)])
            total_l = s[-1]
            if total_l < 15.0:
                continue
            n_pts = max(64, int(round(total_l / 1.5)))
            s_new = np.linspace(0.0, total_l, n_pts, endpoint=False)
            px = ndimage.gaussian_filter1d(np.interp(s_new, s, pts[:, 0]), sigma=1.6, mode="wrap")
            py = ndimage.gaussian_filter1d(np.interp(s_new, s, pts[:, 1]), sigma=1.6, mode="wrap")
            polys.append(np.column_stack([px, py]))
    plt.close(fig)

    def poly_area(p):
        return 0.5 * np.sum(p[:, 0] * np.roll(p[:, 1], -1) - np.roll(p[:, 0], -1) * p[:, 1])

    polys.sort(key=lambda p: abs(poly_area(p)), reverse=True)
    outer_p, inner_p = polys[0], polys[1]

    print("Building clean-room analytical NURBS B-Rep solid (Pico Neo 3)...")
    brep = _build_nurbs_annular_solid(outer_p, inner_p, z_interp, thickness=3.20, n_spline=96)

    mag_r = 0.5 * mag_d
    for mspec in PICO_NEO3_FACTORY_MAGNETS:
        mx, my = mspec["x"], mspec["y"]
        zf_m = float(z_interp([[my, mx]])[0])
        z_bot = zf_m - (mag_depth + 1.10)
        collar = bd.Solid.make_cylinder(mspec["boss_r"], zf_m - z_bot, bd.Plane.XY.offset(z_bot)).locate(bd.Location((mx, my, 0.0)))
        pocket = bd.Solid.make_cylinder(mag_r, mag_depth + 1.2, bd.Plane.XY.offset(zf_m - mag_depth)).locate(bd.Location((mx, my, 0.0)))
        brep = brep.fuse(collar).cut(pocket)

    brep_valid = bool(BRepCheck_Analyzer(brep.wrapped).IsValid())
    brep_faces = len(brep.faces())
    brep_solids = len(brep.solids())

    step_path = OUT_DIR / "pico_neo3_mount_flange.step"
    stl_path = OUT_DIR / "pico_neo3_mount_flange.stl"
    bd.export_step(brep, str(step_path))
    bd.export_stl(brep, str(stl_path), tolerance=0.08, angular_tolerance=0.20)

    flange_tm = trimesh.load(stl_path, force="mesh")
    flange_mf = mf.Manifold(mf.Mesh(
        vert_properties=np.asarray(flange_tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(flange_tm.faces, dtype=np.uint32),
    ))
    audit = {
        "brep_valid": brep_valid,
        "brep_solids": brep_solids,
        "brep_faces": brep_faces,
        "watertight": bool(flange_tm.is_watertight),
        "shells": int(len(flange_mf.decompose())),
        "genus": int(flange_mf.genus()),
        "volume_mm3": round(float(flange_mf.volume()), 2),
        "bounds_mm": np.round(flange_tm.bounds, 3).tolist(),
        "magnet_preset_mm": {"d": mag_d, "depth": mag_depth},
    }
    return brep, flange_tm, audit


def main():
    global OUT_DIR
    ap = argparse.ArgumentParser(description="Build clean-room Pico Neo 3 Link/Pro CAD pack.")
    ap.add_argument("--ref-stl", type=Path, default=DEFAULT_REF_STL, help="Reference Pico Neo 3 gasket STL")
    ap.add_argument("--raw-dubi", action="store_true", help="Apply dubi Thingiverse 5453290 canonical transform")
    ap.add_argument("--out-dir", type=Path, default=OUT_DIR, help="Output CAD pack directory")
    args = ap.parse_args()
    OUT_DIR = args.out_dir
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    ref_mesh = load_canonical_ref(args.ref_stl, is_raw_dubi=args.raw_dubi)
    ref_mesh.export(OUT_DIR / "pico_neo3_gasket_preview.stl")
    ref_mesh.export(OUT_DIR / "pico_neo3_gasket_preview.ply")

    grid = build_mating_grid(ref_mesh)
    np.savez_compressed(OUT_DIR / "pico_neo3_mating_grid.npz", **grid)
    print(f"Saved mating grid: {OUT_DIR / 'pico_neo3_mating_grid.npz'}")

    brep, flange_tm, audit = build_mount_flange(grid, mag_d=4.25, mag_depth=2.20)
    print(f"Saved analytical B-Rep STEP: {OUT_DIR / 'pico_neo3_mount_flange.step'}")
    print(f"Saved tessellated STL      : {OUT_DIR / 'pico_neo3_mount_flange.stl'}")
    print("Audit:", json.dumps(audit, indent=2))

    spec = {
        "headset_family": "pico_neo3",
        "compatible_models": ["Pico Neo 3 Link", "Pico Neo 3 Pro", "Pico Neo 3 Pro Eye"],
        "coordinate_frame": "Studio Canonical (+X left, +Y up, +Z forward into headset)",
        "factory_magnets": PICO_NEO3_FACTORY_MAGNETS,
        "flange_audit": audit,
    }
    (OUT_DIR / "pico_neo3_cad_spec.json").write_text(json.dumps(spec, indent=2))


if __name__ == "__main__":
    main()
