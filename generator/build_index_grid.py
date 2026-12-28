#!/usr/bin/env python3
"""Build Valve Index mating grid (.npz) and verified CAD metadata from official STEP.

Reads Valve Corporation's official `index_hmd_facegasket.stp` (from
ValveSoftware/IndexHardware, CC BY-NC-SA 4.0) and generates:
  - `generator/assets/index_cad/index_mating_grid.npz`
      Exact `bsb_mating_grid.npz` float32 schema:
      `xs`, `ys`, `z_front`, `outer_sdf`, `eye_sdf`,
      `hmd_zmin`, `strap_zmin`, `cs_face_z`
  - `generator/assets/index_cad/index_gasket_preview.ply` (optional lightweight preview)
  - Updates `generator/assets/index_cad/index_cad_spec.json` with exact B-Rep
    verified magnet post dimensions and mating grid stats.

Coordinate frame: Studio Canonical (+X wearer's left, +Y up, +Z forward into headset).
Valve Index native STEP coordinates match Studio Canonical 1:1 (identity transform).

Usage:
  .venv/bin/python generator/build_index_grid.py \
    --facegasket-step /path/to/index_hmd_facegasket.stp
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import build123d as b3d
import numpy as np
import open3d as o3d
import trimesh
from OCP.BRepAdaptor import BRepAdaptor_Surface
from OCP.BRepGProp import BRepGProp
from OCP.GeomAbs import GeomAbs_Cylinder, GeomAbs_Plane
from OCP.GProp import GProp_GProps
from OCP.TopAbs import TopAbs_FACE
from OCP.TopExp import TopExp_Explorer
from OCP.TopoDS import TopoDS
from scipy import ndimage


def _collect_leaves(node, path: str = ""):
    lbl = getattr(node, "label", "") or ""
    full = f"{path}/{lbl}" if path else lbl
    children = getattr(node, "children", None) or []
    if not children:
        return [(full, lbl, node)]
    out = []
    for ch in children:
        out.extend(_collect_leaves(ch, full))
    return out


def _shape_to_trimesh(shape, tol: float = 0.10, ang_tol: float = 0.25) -> trimesh.Trimesh:
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tf:
        tmp = tf.name
    try:
        b3d.export_stl(shape, tmp, tolerance=tol, angular_tolerance=ang_tol)
        return trimesh.load(tmp, force="mesh")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _raycast_z_envelope(mesh: trimesh.Trimesh, xs: np.ndarray, ys: np.ndarray, take: str = "max") -> np.ndarray:
    """Orthographic Z raycast envelope on a regular (ny, nx) grid."""
    sc = o3d.t.geometry.RaycastingScene()
    sc.add_triangles(
        o3d.core.Tensor(np.asarray(mesh.vertices, dtype=np.float32)),
        o3d.core.Tensor(np.asarray(mesh.faces, dtype=np.uint32)),
    )
    gx, gy = np.meshgrid(xs, ys)
    ny, nx = gx.shape
    z0 = 200.0 if take == "max" else -200.0
    dz = -1.0 if take == "max" else 1.0
    rays = np.zeros((ny * nx, 6), dtype=np.float32)
    rays[:, 0] = gx.ravel().astype(np.float32)
    rays[:, 1] = gy.ravel().astype(np.float32)
    rays[:, 2] = z0
    rays[:, 5] = dz
    res = sc.cast_rays(o3d.core.Tensor(rays))
    t = res["t_hit"].numpy().reshape(ny, nx)
    return np.where(np.isfinite(t), z0 + dz * t, np.nan).astype(np.float64)


def _inspect_magnet_brep(ws) -> dict:
    """Extract exact stepped cylindrical dimensions directly from OCC B-Rep faces."""
    cylinders = []
    planes_z = []
    exp = TopExp_Explorer(ws.wrapped, TopAbs_FACE)
    while exp.More():
        face = TopoDS.Face(exp.Current())
        surf = BRepAdaptor_Surface(face, True)
        props = GProp_GProps()
        BRepGProp.SurfaceProperties_s(face, props) if hasattr(BRepGProp, "SurfaceProperties_s") else BRepGProp.SurfaceProperties(face, props)
        area = float(props.Mass())
        stype = surf.GetType()
        if stype == GeomAbs_Cylinder:
            c = surf.Cylinder()
            cylinders.append({
                "r": float(c.Radius()),
                "d": float(2.0 * c.Radius()),
                "x": float(c.Location().X()),
                "y": float(c.Location().Y()),
                "area": area,
            })
        elif stype == GeomAbs_Plane:
            p = surf.Plane()
            planes_z.append((float(p.Location().Z()), area))
        exp.Next()

    bb = ws.bounding_box()
    cx = 0.5 * (float(bb.min.X) + float(bb.max.X))
    cy = 0.5 * (float(bb.min.Y) + float(bb.max.Y))
    z_rear = float(bb.min.Z)
    z_front = float(bb.max.Z)
    if cylinders:
        outer_d = max(c["d"] for c in cylinders)
        step_d = min(c["d"] for c in cylinders)
        cx = float(np.mean([c["x"] for c in cylinders if abs(c["d"] - outer_d) < 1e-3]))
        cy = float(np.mean([c["y"] for c in cylinders if abs(c["d"] - outer_d) < 1e-3]))
    else:
        outer_d = 0.5 * ((float(bb.max.X) - float(bb.min.X)) + (float(bb.max.Y) - float(bb.min.Y)))
        step_d = outer_d

    # Measure chamfer/step length at front/rear ends if present
    zs = sorted({round(z, 3) for z, _ in planes_z})
    step_len_front = round(z_front - zs[-2], 3) if len(zs) >= 2 else 0.0
    step_len_rear = round(zs[1] - z_rear, 3) if len(zs) >= 2 else 0.0

    side_y = "top" if cy >= 0.0 else "bot"
    side_x = "L" if cx >= 0.0 else "R"
    return {
        "id": f"{side_y}_{side_x}",
        "label": "MAGNET_N52",
        "x": round(cx, 3),
        "y": round(cy, 3),
        "z_center": round(0.5 * (z_rear + z_front), 3),
        "z_rear": round(z_rear, 3),
        "z_front": round(z_front, 3),
        "dia_mm": round(outer_d, 3),
        "dia_front_mm": round(step_d, 3),
        "dia_rear_mm": round(step_d, 3),
        "step_front_mm": step_len_front,
        "step_rear_mm": step_len_rear,
        "length_mm": round(z_front - z_rear, 3),
        "volume_mm3": round(float(ws.volume), 2),
    }


def _export_gasket_preview_ply(frame_mesh: trimesh.Trimesh, mag_meshes: list[trimesh.Trimesh], out_path: Path, target_tris: int = 12000) -> dict:
    """Create a lightweight smooth-normal colored PLY preview of the official gasket."""
    def _dec(m: trimesh.Trimesh, tgt: int) -> trimesh.Trimesh:
        if len(m.faces) <= tgt:
            return m
        om = o3d.geometry.TriangleMesh(
            o3d.utility.Vector3dVector(np.asarray(m.vertices, dtype=np.float64)),
            o3d.utility.Vector3iVector(np.asarray(m.faces, dtype=np.int32)),
        )
        om.merge_close_vertices(1e-4)
        om = om.simplify_quadric_decimation(target_number_of_triangles=int(tgt))
        om.remove_degenerate_triangles()
        om.remove_duplicated_triangles()
        om.remove_unreferenced_vertices()
        return trimesh.Trimesh(
            vertices=np.asarray(om.vertices, dtype=np.float64),
            faces=np.asarray(om.triangles, dtype=np.int64),
            process=False,
        )

    f_dec = _dec(frame_mesh, max(2000, target_tris - 1200))
    f_dec.visual.vertex_colors = np.tile([76, 86, 106, 255], (len(f_dec.vertices), 1)).astype(np.uint8)
    m_all = trimesh.util.concatenate(mag_meshes)
    m_dec = _dec(m_all, 1200)
    m_dec.visual.vertex_colors = np.tile([190, 198, 210, 255], (len(m_dec.vertices), 1)).astype(np.uint8)
    comb = trimesh.util.concatenate([f_dec, m_dec])
    comb.fix_normals()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    comb.export(str(out_path), file_type="ply")
    return {
        "file": out_path.name,
        "tris": int(len(comb.faces)),
        "kb": round(out_path.stat().st_size / 1024.0, 1),
        "bounds_min": [round(float(x), 2) for x in comb.bounds[0]],
        "bounds_max": [round(float(x), 2) for x in comb.bounds[1]],
    }


def build_index_mating_grid(
    frame_mesh: trimesh.Trimesh,
    mag_meshes: list[trimesh.Trimesh],
    magnets: list[dict],
    out_dir: Path,
    step: float = 0.5,
) -> dict:
    """Bake exact Studio-Canonical Valve Index mating surface heightfield & SDFs (.npz)."""
    # Full gasket extent is X in [-77.68, +77.68], Y in [-50.07, +53.09].
    # Use generous margin for wide-forehead carrier flare (up to +14 mm temple flare).
    x_half = 92.0
    y_min, y_max = -58.0, 60.0
    nx = int(round(2.0 * x_half / step)) + 1
    ny = int(round((y_max - y_min) / step)) + 1
    xs = np.linspace(-x_half, x_half, nx, dtype=np.float64)
    ys = np.linspace(y_min, y_max, ny, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    print(f"  Raycasting FRAME_GASKET_FACE on {step:.2f} mm grid ({ny} x {nx})...")
    frame_zmax = _raycast_z_envelope(frame_mesh, xs, ys, take="max")
    frame_zmin = _raycast_z_envelope(frame_mesh, xs, ys, take="min")

    mag_all = trimesh.util.concatenate(mag_meshes)
    mag_zmax = _raycast_z_envelope(mag_all, xs, ys, take="max")
    mag_zmin = _raycast_z_envelope(mag_all, xs, ys, take="min")

    # Combine frame and magnet footprints to close the 4 mounting pin holes cleanly
    frame_valid = np.isfinite(frame_zmax) & np.isfinite(frame_zmin)
    mag_valid = np.isfinite(mag_zmax) & np.isfinite(mag_zmin)
    body_mask = frame_valid | mag_valid

    # Enforce clean left-right symmetry (union to preserve outer/inner support across tiny tessellation asymmetry)
    body_mask = body_mask | body_mask[:, ::-1]
    struct3 = ndimage.generate_binary_structure(2, 2)
    # Close tiny 1-2 px seams around the stepped magnet collars
    body_mask = ndimage.binary_closing(body_mask, structure=struct3, iterations=2)

    # Separate outer boundary vs interior binocular eye opening using connected components
    bg = ~body_mask
    lbl, n_comp = ndimage.label(bg)
    outside_lbl = int(lbl[0, 0])
    # Also exclude any small corner background components touching the grid border
    border_labels = set(np.unique(np.concatenate([lbl[0, :], lbl[-1, :], lbl[:, 0], lbl[:, -1]])))
    is_outside = np.isin(lbl, list(border_labels))
    outer_mask = ~is_outside
    eye_hole_mask = bg & (~is_outside)

    # Keep only the largest interior hole (the binocular eye opening); fill any tiny pinholes in frame
    hole_lbl, n_holes = ndimage.label(eye_hole_mask)
    if n_holes > 1:
        sizes = ndimage.sum(eye_hole_mask, hole_lbl, range(1, n_holes + 1))
        main_hole = int(np.argmax(sizes)) + 1
        eye_hole_mask = hole_lbl == main_hole
        outer_mask = body_mask | eye_hole_mask
    eye_hole_mask = eye_hole_mask | eye_hole_mask[:, ::-1]
    outer_mask = outer_mask | outer_mask[:, ::-1]

    # Signed distance fields (in mm): negative inside, positive outside
    outer_sdf = (ndimage.distance_transform_edt(~outer_mask) - ndimage.distance_transform_edt(outer_mask)) * step
    outer_sdf = ndimage.gaussian_filter(outer_sdf, sigma=1.2)
    eye_sdf = (ndimage.distance_transform_edt(~eye_hole_mask) - ndimage.distance_transform_edt(eye_hole_mask)) * step
    eye_sdf = ndimage.gaussian_filter(eye_sdf, sigma=1.0)
    # Enforce exact left-right symmetry
    outer_sdf = 0.5 * (outer_sdf + outer_sdf[:, ::-1])
    eye_sdf = 0.5 * (eye_sdf + eye_sdf[:, ::-1])

    # Measure raw frame Z around each magnet hole (annulus r in [4.0, 7.0] mm)
    magnet_frame_z = {}
    for m in magnets:
        r = np.hypot(gx - m["x"], gy - m["y"])
        ring = frame_valid & (r >= 4.0) & (r <= 7.0)
        if np.any(ring):
            magnet_frame_z[m["id"]] = float(np.nanmedian(frame_zmax[ring]))

    # Build smooth mating surface z_front(y, x) from FRAME_GASKET_FACE front surface
    # Clamp extreme nose-lip forward fin spikes above +30 mm? No, keep actual geometry up to smooth cap:
    # Let's check the percentile and blend smoothly so the nasal bridge stays true to Valve's gasket.
    valid_m = frame_valid & np.isfinite(frame_zmax)
    z_sym = np.where(valid_m & valid_m[:, ::-1], 0.5 * (frame_zmax + frame_zmax[:, ::-1]), frame_zmax)
    _, idx = ndimage.distance_transform_edt(~valid_m, return_indices=True)
    z_filled = z_sym[idx[0], idx[1]]
    z_smooth = ndimage.gaussian_filter(z_filled, sigma=2.2)
    # Blend smoothly outside the gasket rim
    blend = np.clip((outer_sdf + 1.0) / 4.0, 0.0, 1.0)
    z_front = (1.0 - blend) * z_filled + blend * z_smooth
    # Continue smooth backward temple wrap beyond |X| > 74 mm
    extra_x = np.maximum(np.abs(gx) - 74.0, 0.0)
    z_front = z_front - 0.55 * extra_x
    z_front = ndimage.gaussian_filter(z_front, sigma=1.4)
    # Exact left-right symmetry
    z_front = 0.5 * (z_front + z_front[:, ::-1])

    # Official rear face-contact surface reference (cs_face_z)
    cs_face_z = np.where(frame_valid, frame_zmin, np.nan)
    cs_face_z = np.where(
        np.isfinite(cs_face_z) & np.isfinite(cs_face_z[:, ::-1]),
        0.5 * (cs_face_z + cs_face_z[:, ::-1]),
        cs_face_z,
    )

    # Valve's public IndexHardware STEP omits the middle HMD optical body, so there is
    # no separate rear HMD blocking mesh in the gasket plane (use 999.0 sentinel like BSB).
    hmd_zmin = np.full_like(z_front, 999.0, dtype=np.float32)
    strap_zmin = np.full_like(z_front, 999.0, dtype=np.float32)

    npz_path = out_dir / "index_mating_grid.npz"
    np.savez_compressed(
        npz_path,
        xs=xs.astype(np.float32),
        ys=ys.astype(np.float32),
        z_front=z_front.astype(np.float32),
        outer_sdf=outer_sdf.astype(np.float32),
        eye_sdf=eye_sdf.astype(np.float32),
        hmd_zmin=hmd_zmin,
        strap_zmin=strap_zmin,
        cs_face_z=np.where(np.isfinite(cs_face_z), cs_face_z, np.nan).astype(np.float32),
    )

    # Report interpolated z_front right at the 4 magnet centers
    magnet_z_front_grid = {}
    for m in magnets:
        ix = int(np.argmin(np.abs(xs - m["x"])))
        iy = int(np.argmin(np.abs(ys - m["y"])))
        magnet_z_front_grid[m["id"]] = round(float(z_front[iy, ix]), 2)

    stats = {
        "file": npz_path.name,
        "kb": round(npz_path.stat().st_size / 1024.0, 1),
        "shape": [int(ny), int(nx)],
        "step_mm": float(step),
        "x_range_mm": [round(float(xs[0]), 2), round(float(xs[-1]), 2)],
        "y_range_mm": [round(float(ys[0]), 2), round(float(ys[-1]), 2)],
        "z_front_range_mm": [round(float(np.nanmin(z_front)), 2), round(float(np.nanmax(z_front)), 2)],
        "outer_sdf_range_mm": [round(float(np.nanmin(outer_sdf)), 2), round(float(np.nanmax(outer_sdf)), 2)],
        "eye_sdf_range_mm": [round(float(np.nanmin(eye_sdf)), 2), round(float(np.nanmax(eye_sdf)), 2)],
        "cs_face_z_range_mm": [round(float(np.nanmin(cs_face_z)), 2), round(float(np.nanmax(cs_face_z)), 2)],
        "magnet_frame_annulus_z_mm": {k: round(v, 2) for k, v in magnet_frame_z.items()},
        "magnet_grid_z_front_mm": magnet_z_front_grid,
    }
    print(f"  Saved {npz_path.name} ({stats['kb']:.1f} KB, shape={stats['shape']})")
    return stats


def main():
    parser = argparse.ArgumentParser(description="Build Valve Index mating grid (.npz) from official STEP")
    parser.add_argument("--facegasket-step", type=Path, required=True, help="Path to index_hmd_facegasket.stp")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "index_cad")
    parser.add_argument("--step-mm", type=float, default=0.5, help="Grid resolution in mm (default 0.5)")
    parser.add_argument("--write-preview-ply", action="store_true", help="Also export lightweight index_gasket_preview.ply")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"1/4 Loading {args.facegasket_step.name}...")
    asm = b3d.import_step(str(args.facegasket_step))
    leaves = _collect_leaves(asm)

    frame_ws = None
    mag_ws_list = []
    magnets = []
    for full, lbl, node in leaves:
        ws = node.located(node.global_location)
        if "MAGNET" in lbl.upper():
            mag_ws_list.append(ws)
            magnets.append(_inspect_magnet_brep(ws))
        elif "FRAME" in lbl.upper() or "GASKET" in lbl.upper():
            frame_ws = ws

    if frame_ws is None or len(mag_ws_list) != 4:
        raise RuntimeError(f"Expected 1 FRAME_GASKET_FACE and 4 MAGNET_N52 solids, got frame={frame_ws is not None}, mags={len(mag_ws_list)}")

    magnets.sort(key=lambda d: (0 if d["y"] >= 0 else 1, -d["x"]))
    print("2/4 Verified 4x stepped magnetic posts (B-Rep exact):")
    for m in magnets:
        print(f"    {m['id']:5s}: x={m['x']:+7.3f}, y={m['y']:+7.3f}, z=[{m['z_rear']:.3f}, {m['z_front']:.3f}], D={m['dia_mm']:.3f} (step {m['dia_front_mm']:.3f})")

    frame_bb = frame_ws.bounding_box()
    frame_bounds = {
        "bounds_min": [round(float(frame_bb.min.X), 3), round(float(frame_bb.min.Y), 3), round(float(frame_bb.min.Z), 3)],
        "bounds_max": [round(float(frame_bb.max.X), 3), round(float(frame_bb.max.Y), 3), round(float(frame_bb.max.Z), 3)],
        "volume_mm3": round(float(frame_ws.volume), 2),
    }

    print("3/4 Tessellating gasket frame & building mating grid...")
    frame_mesh = _shape_to_trimesh(frame_ws, tol=0.10, ang_tol=0.25)
    mag_meshes = [_shape_to_trimesh(mw, tol=0.08, ang_tol=0.20) for mw in mag_ws_list]
    grid_stats = build_index_mating_grid(frame_mesh, mag_meshes, magnets, out_dir, step=args.step_mm)

    ply_meta = None
    if args.write_preview_ply:
        ply_meta = _export_gasket_preview_ply(frame_mesh, mag_meshes, out_dir / "index_gasket_preview.ply")
        print(f"  Exported {ply_meta['file']}: {ply_meta['tris']:,} tris ({ply_meta['kb']:.1f} KB)")

    print("4/4 Updating index_cad_spec.json...")
    spec_path = out_dir / "index_cad_spec.json"
    spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
    spec["mating_grid"] = grid_stats
    if ply_meta is not None:
        spec["gasket_preview"] = ply_meta
    spec.setdefault("face_gasket", {})
    spec["face_gasket"]["source_step"] = args.facegasket_step.name
    spec["face_gasket"]["mount_type"] = "4x_stepped_magnetic_posts"
    spec["face_gasket"]["magnets"] = magnets
    spec["face_gasket"]["frame_bounds"] = {
        "bounds_min": frame_bounds["bounds_min"],
        "bounds_max": frame_bounds["bounds_max"],
    }
    spec["face_gasket"]["frame_volume_mm3"] = frame_bounds["volume_mm3"]
    spec["face_gasket"]["notes"] = [
        "Valve Index face gasket attaches via 4x stepped N52 cylindrical magnetic posts (2 top brow, 2 lower cheek).",
        "Official IndexHardware STEP assembly contains front visor, frunk bay, and magnetic face gasket frame (middle HMD optical body is not included in Valve's public STEP release).",
        "Top magnets sit at X=+/-23.000 mm, Y=+38.000 mm (Z_rear=14.658 mm, Z_front=22.420 mm); bottom magnets sit at X=+/-44.000 mm, Y=-40.500 mm (Z_rear=6.657 mm, Z_front=14.420 mm).",
        "Each magnet is a 4.763 mm OD (3/16 in) x 7.763 mm long cylinder with 3.763 mm OD x 0.500 mm stepped chamfers on both ends (volume 131.56 mm3).",
    ]
    spec_text = json.dumps(spec, indent=2) + "\n"
    if "\u2014" in spec_text or "\u2013" in spec_text:
        raise RuntimeError("Em-dash or en-dash detected in generated JSON.")
    spec_path.write_text(spec_text, encoding="utf-8")
    print("=== VALVE INDEX MATING GRID COMPLETE ===")
    print(json.dumps(grid_stats, indent=2))


def build_index_optics(out_dir: Path) -> dict:
    """Build Valve Index 5-deg canted dual-element lens collider + IPD-sliding preview PLYs.

    Valve's public IndexHardware STEP omits the middle optical body/lenses. This generates
    100% original parametric Valve Index lens barrels matching Valve's published optical
    specs (5 deg outward cant per eye, ~49 mm outer eye-tube OD, nominal IPD 64 mm, rear
    lens plane Z = +10.0 mm at center):
      - index_optic_L.stl         (watertight 1-shell collider for verify.py, mirrorable)
      - index_lens_L_preview.ply  (matte charcoal barrel + domed icy-blue lens glass)
      - index_lens_R_preview.ply  (X-mirrored right eye preview)
    """
    import manifold3d as mf

    def _to_tm(m: mf.Manifold) -> trimesh.Trimesh:
        mm = m.to_mesh()
        tm = trimesh.Trimesh(
            vertices=np.asarray(mm.vert_properties[:, :3], dtype=np.float64),
            faces=np.asarray(mm.tri_verts, dtype=np.int64),
            process=True,
        )
        tm.fix_normals()
        return tm

    def _color(tm: trimesh.Trimesh, rgba: tuple[int, int, int, int]) -> trimesh.Trimesh:
        c = tm.copy()
        c.visual = trimesh.visual.ColorVisuals(
            mesh=c,
            vertex_colors=np.tile(np.asarray(rgba, dtype=np.uint8), (len(c.vertices), 1)),
        )
        return c

    cant_deg = 5.0  # +5 deg around +Y cants +X left eye outward (temporal side wraps rearward)
    cx, cy, cz = 32.0, 0.0, 10.0

    # 1. Watertight solid collider cylinder for verify.py (R_rear=24.5 mm -> R_front=26.0 mm, L=16 mm)
    col_m = mf.Manifold.cylinder(16.0, 24.5, 26.0, 48, center=False)
    col_m = col_m.rotate([0.0, cant_deg, 0.0]).translate([cx, cy, cz])
    tm_col = _to_tm(col_m)
    if not tm_col.is_watertight:
        raise RuntimeError("index_optic_L.stl is not watertight!")
    opt_p = out_dir / "index_optic_L.stl"
    tm_col.export(str(opt_p))

    # 2. Visual preview: dark charcoal tapered eye-tube barrel + subtle domed Fresnel glass
    barrel_m = (
        mf.Manifold.cylinder(15.5, 24.5, 26.0, 48, center=False)
        - mf.Manifold.cylinder(17.0, 22.0, 22.0, 48, center=False).translate([0.0, 0.0, -0.5])
    ).rotate([0.0, cant_deg, 0.0]).translate([cx, cy, cz])

    r_sph = 155.0
    glass_sph = mf.Manifold.sphere(r_sph, 48).translate([0.0, 0.0, r_sph - 1.3])
    glass_cyl = mf.Manifold.cylinder(8.0, 22.3, 22.3, 48, center=False).translate([0.0, 0.0, -2.5])
    glass_m = (glass_sph ^ glass_cyl).rotate([0.0, cant_deg, 0.0]).translate([cx, cy, cz])

    tm_bar_L = _to_tm(barrel_m)
    tm_gls_L = _to_tm(glass_m)

    lens_L_p = out_dir / "index_lens_L_preview.ply"
    m_L = trimesh.util.concatenate([
        _color(tm_bar_L, (42, 48, 58, 255)),
        _color(tm_gls_L, (162, 214, 245, 255)),
    ])
    m_L.fix_normals()
    _ = m_L.vertex_normals
    m_L.export(str(lens_L_p), file_type="ply")

    tm_bar_R = tm_bar_L.copy()
    tm_bar_R.vertices[:, 0] *= -1.0
    tm_bar_R.invert()
    tm_gls_R = tm_gls_L.copy()
    tm_gls_R.vertices[:, 0] *= -1.0
    tm_gls_R.invert()
    lens_R_p = out_dir / "index_lens_R_preview.ply"
    m_R = trimesh.util.concatenate([
        _color(tm_bar_R, (42, 48, 58, 255)),
        _color(tm_gls_R, (162, 214, 245, 255)),
    ])
    m_R.fix_normals()
    _ = m_R.vertex_normals
    m_R.export(str(lens_R_p), file_type="ply")

    # 3. Clean 4x stepped magnetic mounting posts preview (replaces stock gasket shell so
    #    cheeks/nose never clip through the stock gasket that the user is replacing!)
    mag_specs = [
        (23.0, 38.0, 14.657, 22.420),
        (-23.0, 38.0, 14.657, 22.420),
        (44.0, -40.5, 6.657, 14.420),
        (-44.0, -40.5, 6.657, 14.420),
    ]
    mount_parts = []
    for mx, my, z0, z1 in mag_specs:
        post = mf.Manifold.cylinder(z1 - z0, 2.38, 2.38, 28, center=False).translate([mx, my, z0])
        collar = mf.Manifold.cylinder(1.6, 4.2, 4.2, 28, center=False).translate([mx, my, z1 - 0.8])
        mount_parts.append(_color(_to_tm(post), (188, 198, 212, 255)))
        mount_parts.append(_color(_to_tm(collar), (72, 82, 98, 255)))
    mounts_p = out_dir / "index_mounts_preview.ply"
    m_mounts = trimesh.util.concatenate(mount_parts)
    m_mounts.fix_normals()
    _ = m_mounts.vertex_normals
    m_mounts.export(str(mounts_p), file_type="ply")

    return {
        "optic_L": {
            "file": opt_p.name,
            "kb": round(opt_p.stat().st_size / 1024.0, 2),
            "tris": int(len(tm_col.faces)),
            "watertight": bool(tm_col.is_watertight),
            "bounds_min": np.round(tm_col.bounds[0], 2).tolist(),
            "bounds_max": np.round(tm_col.bounds[1], 2).tolist(),
        },
        "lens_L_ply": lens_L_p.name,
        "lens_R_ply": lens_R_p.name,
        "mounts_ply": mounts_p.name,
    }


def clean_index_mating_grid(grid_path: Path) -> dict:
    """Strip magnet-pin volcanoes and thin injection-molded inner light-seal ribs from index_mating_grid.npz.

    The raw STEP raycast (`take="max"`) captures Valve's 4 tall stepped magnet pins (+10..18 mm
    cliffs) and thin vertical inner light-seal fins along the brow/cheek rim. Because
    `conformal_engine.py` already extrudes clean 36-segment cylindrical magnet bosses up to
    exact `z_face` from `INDEX_FACTORY_MAGNETS`, baking pins/fins into `z_front` causes
    faceted volcano cones and double-trough print artifacts.
    """
    d = dict(np.load(str(grid_path)))
    xs = np.asarray(d["xs"], dtype=np.float64)
    ys = np.asarray(d["ys"], dtype=np.float64)
    zf_orig = np.asarray(d["z_front"], dtype=np.float64)
    osdf = np.asarray(d["outer_sdf"], dtype=np.float64)
    esdf = np.asarray(d["eye_sdf"], dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)
    ring = (osdf <= 0.0) & (esdf >= 0.0)

    # 1. Mask out the 4 magnet pin footprints (r < 9.0 mm)
    mag_mask = np.zeros_like(ring, dtype=bool)
    for mx, my in ((23.0, 38.0), (-23.0, 38.0), (44.0, -40.5), (-44.0, -40.5)):
        mag_mask |= ((gx - mx) ** 2 + (gy - my) ** 2) < (9.0 ** 2)

    # 2. Mask out Valve's thin forward-jutting inner light-seal ribs along brow & lower cheeks
    #    (where z_front spikes sharply above the smooth outer gasket body!)
    #    Keep the nose bridge (|X| < 18, Y < -10) smoothly intact while stripping sharp ridges.
    opened = ndimage.grey_opening(zf_orig, size=(15, 15))
    spike_mask = (zf_orig - opened) > 1.8
    # Also strip the thin brow vent trough (|X| < 32, Y in [30, 41]) and cheek inner flange (|X| in [24, 62], Y in [-36, -24])
    brow_rib = (np.abs(gx) <= 32.0) & (gy >= 30.0) & (gy <= 40.5)
    cheek_rib = (np.abs(gx) >= 24.0) & (np.abs(gx) <= 64.0) & (gy >= -36.5) & (gy <= -24.0)

    bad_mask = mag_mask | spike_mask | brow_rib | cheek_rib
    clean_support = ring & (~bad_mask)
    if not np.any(clean_support):
        raise RuntimeError("No clean support pixels remaining in index_mating_grid.npz!")

    # Nearest-neighbor fill from clean gasket body, then smooth harmonic relaxation across masked regions
    _, idx = ndimage.distance_transform_edt(~clean_support, return_indices=True)
    zf = zf_orig[idx[0], idx[1]].copy()

    # Smooth iteratively while pinning clean_support pixels softly to the real gasket curvature
    for _ in range(18):
        zf_blur = ndimage.gaussian_filter(zf, sigma=2.2)
        zf = np.where(clean_support, 0.72 * zf_orig + 0.28 * zf_blur, zf_blur)
    # Final gentle polish + exact left-right symmetry
    zf = ndimage.gaussian_filter(zf, sigma=1.4)
    zf = 0.5 * (zf + zf[:, ::-1])

    # Compute before/after max gradient inside ring
    gy0, gx0 = np.gradient(zf_orig, ys[1] - ys[0], xs[1] - xs[0])
    gy1, gx1 = np.gradient(zf, ys[1] - ys[0], xs[1] - xs[0])
    g0_max = float(np.hypot(gx0, gy0)[ring].max())
    g1_max = float(np.hypot(gx1, gy1)[ring].max())

    d["z_front"] = zf.astype(np.float32)
    np.savez_compressed(str(grid_path), **d)
    return {
        "masked_ring_pct": round(100.0 * float((ring & bad_mask).sum()) / float(ring.sum()), 1),
        "max_grad_before": round(g0_max, 2),
        "max_grad_after": round(g1_max, 2),
    }


if __name__ == "__main__":
    main()
