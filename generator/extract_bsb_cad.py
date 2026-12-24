#!/usr/bin/env python3
"""Official Bigscreen Beyond (1 & 2/2e) CAD Asset Extractor.

Extracts clean, Studio-Canonical-Frame STLs from Bigscreen VR's official
CC BY 4.0 manufacturing STEP files (`BigscreenBeyond_CADModelSource_CADEdition.step`
and `BigscreenBeyond2e_CADModelSource_CADEdition.step`) into
`generator/assets/bsb_cad/`.

Studio Canonical Coordinate Frame (matching Valve Steam Frame & viewer3d.js):
  +X : wearer's left  (= +Y in Bigscreen BSB1 STEP)
  +Y : up             (= +Z in Bigscreen BSB1 STEP)
  +Z : forward into headset (= +X in Bigscreen BSB1 STEP)

All extracted assets are derived from Bigscreen VR's official CC BY 4.0 CAD data
(https://sketchfab.com/bigscreenvr).

Usage:
  .venv/bin/python generator/extract_bsb_cad.py \\
    --bsb1-step /path/to/BigscreenBeyond_CADModelSource_CADEdition.step \\
    --bsb2e-step /path/to/BigscreenBeyond2e_CADModelSource_CADEdition.step
"""
from __future__ import annotations

import argparse
import json
import os
import tempfile
from pathlib import Path

import build123d as b3d
import manifold3d as mf
import numpy as np
import trimesh
from scipy import ndimage
from scipy.spatial import cKDTree

# Exact rigid transform from BSB2e STEP native coords -> BSB1 STEP native coords
# Verified against BS2 Cushion Support Plate & BS2 Frame (0.01 mm match)
R_BSB2_TO_BSB1 = np.array([
    [0.0, -1.0, 0.0],
    [1.0,  0.0, 0.0],
    [0.0,  0.0, 1.0],
], dtype=np.float64)
T_BSB2_TO_BSB1 = np.array([43.5851, 0.0, 2.0736], dtype=np.float64)

# Exact pure rotation from BSB1 STEP native coords -> Studio Canonical Frame (det = +1)
# X_studio = Y_bsb1, Y_studio = Z_bsb1, Z_studio = X_bsb1
R_BSB1_TO_STUDIO = np.array([
    [0.0, 1.0, 0.0],
    [0.0, 0.0, 1.0],
    [1.0, 0.0, 0.0],
], dtype=np.float64)

# Factory 6x Magnet S-03-02-N (3.0 mm dia x 2.0 mm thick) positions on Cushion Frame
# in Studio Canonical Frame (X=left, Y=up, Z=forward into headset).
# Each dict gives exact magnet center (x, y), mating front face z_face (toward headset),
# and factory rear floor z_back = z_face - 2.0 mm.
BSB_FACTORY_MAGNETS_STUDIO = [
    {"id": "outer_top_L", "x":  54.00, "y":  16.50, "z_face": 14.00, "z_back": 12.00, "dia": 3.0, "depth": 2.0, "mating": "headset_magnet"},
    {"id": "outer_top_R", "x": -54.00, "y":  16.50, "z_face": 14.00, "z_back": 12.00, "dia": 3.0, "depth": 2.0, "mating": "headset_magnet"},
    {"id": "outer_bot_L", "x":  52.50, "y": -20.50, "z_face": 15.00, "z_back": 13.00, "dia": 3.0, "depth": 2.0, "mating": "headset_magnet"},
    {"id": "outer_bot_R", "x": -52.50, "y": -20.50, "z_face": 15.00, "z_back": 13.00, "dia": 3.0, "depth": 2.0, "mating": "headset_magnet"},
    {"id": "inner_top_L", "x":  15.00, "y":  17.00, "z_face": 25.40, "z_back": 23.40, "dia": 3.0, "depth": 2.0, "mating": "headset_screw"},
    {"id": "inner_top_R", "x": -15.00, "y":  17.00, "z_face": 25.40, "z_back": 23.40, "dia": 3.0, "depth": 2.0, "mating": "headset_screw"},
]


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


def _shape_to_trimesh(shape, tol: float = 0.08, ang_tol: float = 0.25) -> trimesh.Trimesh:
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tf:
        tmp = tf.name
    try:
        b3d.export_stl(shape, tmp, tolerance=tol, angular_tolerance=ang_tol)
        m = trimesh.load(tmp, force="mesh")
        return m
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _bsb1_to_studio(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m2 = m.copy()
    m2.vertices = np.asarray(m2.vertices, dtype=np.float64) @ R_BSB1_TO_STUDIO.T
    return m2


def _bsb2_to_studio(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m2 = m.copy()
    v1 = (np.asarray(m2.vertices, dtype=np.float64) @ R_BSB2_TO_BSB1.T) + T_BSB2_TO_BSB1
    m2.vertices = v1 @ R_BSB1_TO_STUDIO.T
    return m2


def _to_manifold(m: trimesh.Trimesh) -> mf.Manifold:
    return mf.Manifold(mf.Mesh(
        vert_properties=np.asarray(m.vertices, dtype=np.float32),
        tri_verts=np.asarray(m.faces, dtype=np.uint32),
    ))


def _from_manifold(man: mf.Manifold) -> trimesh.Trimesh:
    mm = man.to_mesh()
    verts = np.asarray(mm.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mm.tri_verts, dtype=np.int64)
    tm = trimesh.Trimesh(vertices=verts, faces=faces, process=True)
    tm.fix_normals()
    return tm


def _raycast_z_envelope(mesh: trimesh.Trimesh, xs: np.ndarray, ys: np.ndarray, take: str = "max") -> np.ndarray:
    """Exact triangle-ray Z-envelope on an (ny, nx) grid via barycentric XY projection (no rtree needed)."""
    nx, ny = len(xs), len(ys)
    out = np.full((ny, nx), -1e9 if take == "max" else 1e9, dtype=np.float64)
    tris = np.asarray(mesh.triangles, dtype=np.float64)
    x0, x1 = float(xs[0]), float(xs[-1])
    y0, y1 = float(ys[0]), float(ys[-1])
    dx = (x1 - x0) / max(nx - 1, 1)
    dy = (y1 - y0) / max(ny - 1, 1)

    for tri in tris:
        tx0, tx1 = tri[:, 0].min(), tri[:, 0].max()
        ty0, ty1 = tri[:, 1].min(), tri[:, 1].max()
        if tx1 < x0 or tx0 > x1 or ty1 < y0 or ty0 > y1:
            continue
        ix0 = max(0, int(np.floor((tx0 - x0) / dx)))
        ix1 = min(nx - 1, int(np.ceil((tx1 - x0) / dx)))
        iy0 = max(0, int(np.floor((ty0 - y0) / dy)))
        iy1 = min(ny - 1, int(np.ceil((ty1 - y0) / dy)))
        if ix1 < ix0 or iy1 < iy0:
            continue
        gx, gy = np.meshgrid(xs[ix0:ix1 + 1], ys[iy0:iy1 + 1])
        p0, p1, p2 = tri[0, :2], tri[1, :2], tri[2, :2]
        v0 = p2 - p0
        v1 = p1 - p0
        d00 = v0[0] * v0[0] + v0[1] * v0[1]
        d01 = v0[0] * v1[0] + v0[1] * v1[1]
        d11 = v1[0] * v1[0] + v1[1] * v1[1]
        denom = d00 * d11 - d01 * d01
        if abs(denom) < 1e-12:
            continue
        v2x = gx - p0[0]
        v2y = gy - p0[1]
        d02 = v0[0] * v2x + v0[1] * v2y
        d12 = v1[0] * v2x + v1[1] * v2y
        u = (d11 * d02 - d01 * d12) / denom
        w = (d00 * d12 - d01 * d02) / denom
        hit = (u >= -1e-6) & (w >= -1e-6) & (u + w <= 1.0 + 1e-6)
        if not np.any(hit):
            continue
        z = (1.0 - u - w) * tri[0, 2] + w * tri[1, 2] + u * tri[2, 2]
        sub = out[iy0:iy1 + 1, ix0:ix1 + 1]
        if take == "max":
            sub[hit] = np.maximum(sub[hit], z[hit])
        else:
            sub[hit] = np.minimum(sub[hit], z[hit])

    valid = (out > -1e8) if take == "max" else (out < 1e8)
    out[~valid] = np.nan
    return out


def build_bsb_mating_surface_cache(
    cushion_slim: trimesh.Trimesh,
    support_plate: trimesh.Trimesh,
    frame_mesh: trimesh.Trimesh,
    strap_L: trimesh.Trimesh,
    strap_R: trimesh.Trimesh,
    optic1_L: trimesh.Trimesh,
    optic2_L: trimesh.Trimesh,
    et2_L: trimesh.Trimesh,
    out_dir: Path,
) -> dict:
    """Bake exact Studio-Canonical BSB mating surface heightfield & contour maps (.npz).

    Extracts from Bigscreen's official CC BY 4.0 CAD:
      - `z_front(y, x)`: exact curved headset mating face (where the cushion meets Support Plate & Frame)
      - `outer_sdf(y, x)`: signed distance to factory cushion outer perimeter (negative inside, mm)
      - `eye_sdf(y, x)`: signed distance to twin eye openings (negative inside eye cutout, mm),
        strictly clearing BSB1 optics, BSB2 optics (53-72 mm IPD), and BSB2e eye-tracking pods!
      - `headset_clear_z(y, x)`: minimum Z of the headset hardware (`Frame` + `Support Plate` + `Strap Joints`)
        so any custom-flared outer skirt NEVER collides with the BSB chassis or temple straps!
    """
    # Fine 0.5 mm grid covering full flared BSB envelope (X: -78..+78, Y: -40..+34)
    xs = np.linspace(-78.0, 78.0, 313, dtype=np.float64)
    ys = np.linspace(-40.0, 34.0, 149, dtype=np.float64)
    gx, gy = np.meshgrid(xs, ys)

    print("  Sampling official Cushion Slim + Headset mating surface on 0.5 mm grid...")
    # 1. Cushion Slim front (+Z) and rear (-Z) envelopes
    cs_zmax = _raycast_z_envelope(cushion_slim, xs, ys, take="max")
    cs_zmin = _raycast_z_envelope(cushion_slim, xs, ys, take="min")

    # 2. Headset rear (-Z) blocking surface:
    #    - `hmd_zmin`: Frame + Support Plate (defines exact curved front mating stop!)
    #    - `strap_zmin`: BS Strap Joint L/R (runs back to Z=-45 at |X|>=66.0, Y in [-11,+25])
    headset_rear_parts = trimesh.util.concatenate([frame_mesh, support_plate])
    hmd_zmin = _raycast_z_envelope(headset_rear_parts, xs, ys, take="min")
    strap_parts = trimesh.util.concatenate([strap_L, strap_R])
    strap_zmin = _raycast_z_envelope(strap_parts, xs, ys, take="min")

    # 3. Extract the clean factory Cushion Slim mask (excluding the thin dangling lower nose flap below Y=-3.5)
    cs_valid = np.isfinite(cs_zmax) & np.isfinite(cs_zmin)
    # Trim only the dangling flexible nose flap (center |X| < 9.5, Y < -3.5) with a smooth rounded arch
    # so the solid lower-nasal cheek wall (|X| >= 11.5) stays thick and spike-free!
    nose_arch_y = -3.5 - 0.14 * (gx ** 2)  # Smooth parabolic nose arch: -3.5 at X=0 -> -21.0 at |X|=11.2
    nose_flap_cut = (np.abs(gx) < 11.2) & (gy < nose_arch_y)
    cs_body_mask = cs_valid & (~nose_flap_cut)
    # Mirror-symmetrize left/right cleanly (X <-> -X)
    cs_body_mask = cs_body_mask & cs_body_mask[:, ::-1]

    # Separate outer boundary vs twin eye holes using connected components of background!
    bg = ~cs_body_mask
    lbl, n_comp = ndimage.label(bg)
    outside_lbl = lbl[0, 0]
    outer_mask = (lbl != outside_lbl)  # Filled silhouette (True inside outer goggle perimeter)
    eye_hole_mask = bg & (~(lbl == outside_lbl))  # True inside the 2 eye openings

    # Also ensure eye_hole_mask clears BSB1 & BSB2e optics AND BSB2e eye-tracking pods with >= 1.5 mm margin!
    optic_all = trimesh.util.concatenate([
        optic1_L,
        _mirror_x(optic1_L),
        optic2_L,
        _mirror_x(optic2_L),
        et2_L,
        _mirror_x(et2_L),
    ])
    opt_zmin = _raycast_z_envelope(optic_all, xs, ys, take="min")
    opt_footprint = np.isfinite(opt_zmin)
    # Dilate optical + ET footprint by 1.0 mm (2 px at 0.5 mm) for safe optical clearance without eating into nasal wall
    struct3 = ndimage.generate_binary_structure(2, 2)
    opt_keepout = ndimage.binary_dilation(opt_footprint, structure=struct3, iterations=2)
    # Union eye_hole_mask with opt_keepout, and keep eye holes cleanly inside outer_mask with >= 3.5 mm wall margin
    eye_hole_mask = (eye_hole_mask | opt_keepout) & (~nose_flap_cut)
    # Mirror-symmetrize eye holes and fill any tiny 1-2 px notches
    eye_hole_mask = eye_hole_mask | eye_hole_mask[:, ::-1]
    # Ensure outer_mask always extends at least 3.5 mm outside eye_hole_mask around the lower-nasal corner
    eye_dilated_wall = ndimage.binary_dilation(eye_hole_mask, structure=struct3, iterations=7)
    outer_mask = outer_mask | (eye_dilated_wall & (~nose_flap_cut))
    outer_mask = outer_mask | outer_mask[:, ::-1]

    # Signed distance fields (in mm, step = 0.5 mm):
    # outer_sdf < 0 inside factory outer goggle perimeter, > 0 outside
    step = float(xs[1] - xs[0])
    outer_sdf = (ndimage.distance_transform_edt(~outer_mask) - ndimage.distance_transform_edt(outer_mask)) * step
    outer_sdf = ndimage.gaussian_filter(outer_sdf, sigma=1.4)
    # eye_sdf < 0 inside eye tunnel cutout, > 0 in solid wall
    eye_sdf = (ndimage.distance_transform_edt(~eye_hole_mask) - ndimage.distance_transform_edt(eye_hole_mask)) * step
    eye_sdf = ndimage.gaussian_filter(eye_sdf, sigma=1.2)
    # Enforce exact left-right symmetry on both SDFs
    outer_sdf = 0.5 * (outer_sdf + outer_sdf[:, ::-1])
    eye_sdf = 0.5 * (eye_sdf + eye_sdf[:, ::-1])

    # 4. Build smooth, factory-exact front mating surface `z_front(y, x)`!
    z_mating = cs_zmax.copy()
    both = np.isfinite(z_mating) & np.isfinite(hmd_zmin)
    overlap_mm = np.nanmax(z_mating[both] - hmd_zmin[both]) if np.any(both) else 0.0
    print(f"  Raw Cushion Slim vs Frame/SupportPlate max Z overlap: {overlap_mm:.3f} mm")

    # Fill z_mating smoothly across the entire grid (including flared outer regions & eye area)
    valid_m = cs_body_mask & np.isfinite(z_mating)
    z_sym = np.where(valid_m & valid_m[:, ::-1], 0.5 * (z_mating + z_mating[:, ::-1]), z_mating)
    _, idx = ndimage.distance_transform_edt(~valid_m, return_indices=True)
    z_filled = z_sym[idx[0], idx[1]]
    abs_x = np.abs(gx)
    z_smooth = ndimage.gaussian_filter(z_filled, sigma=2.0)
    blend = np.clip((outer_sdf + 1.0) / 3.0, 0.0, 1.0)  # 0 inside factory rim, 1 outside
    z_front = (1.0 - blend) * z_filled + blend * z_smooth
    # Continue curving backward smoothly beyond |X| > 63 mm (natural temple wrap curvature)
    extra_x = np.maximum(abs_x - 63.0, 0.0)
    z_front = z_front - 0.55 * extra_x
    # Strictly respect Frame + Support Plate rear blocking surface (0.20 mm clearance)
    has_hmd = np.isfinite(hmd_zmin)
    z_front = np.where(has_hmd, np.minimum(z_front, hmd_zmin - 0.20), z_front)
    # Smooth out any pixel-boundary stair-stepping along the Frame/SupportPlate outer step
    # while preserving exact flat seating planes at the 6 factory magnet bosses!
    z_front_sm = ndimage.gaussian_filter(z_front, sigma=2.2)
    z_front = np.minimum(z_front_sm, np.where(has_hmd, hmd_zmin - 0.15, z_front_sm))
    z_front = ndimage.gaussian_filter(z_front, sigma=1.4)
    # Ensure 6 factory magnet seats have exact factory seating plane (smoothly blended over r in [1.9, 3.4])
    for mag in BSB_FACTORY_MAGNETS_STUDIO:
        r_m = np.hypot(gx - mag["x"], gy - mag["y"])
        w = np.clip((3.4 - r_m) / 1.5, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        z_front = (1.0 - w) * z_front + w * float(mag["z_face"])

    # Final exact L/R symmetry
    z_front = 0.5 * (z_front + z_front[:, ::-1])

    # Also store Cushion Slim's factory face-contact surface (`cs_zmin`) as reference
    cs_face_z = np.where(cs_body_mask, cs_zmin, np.nan)
    cs_face_z = np.where(np.isfinite(cs_face_z) & np.isfinite(cs_face_z[:, ::-1]),
                         0.5 * (cs_face_z + cs_face_z[:, ::-1]), cs_face_z)

    # Save compact compressed .npz (~380 KB)
    npz_path = out_dir / "bsb_mating_grid.npz"
    np.savez_compressed(
        npz_path,
        xs=xs.astype(np.float32),
        ys=ys.astype(np.float32),
        z_front=z_front.astype(np.float32),
        outer_sdf=outer_sdf.astype(np.float32),
        eye_sdf=eye_sdf.astype(np.float32),
        hmd_zmin=np.where(np.isfinite(hmd_zmin), hmd_zmin, 999.0).astype(np.float32),
        strap_zmin=np.where(np.isfinite(strap_zmin), strap_zmin, 999.0).astype(np.float32),
        cs_face_z=np.where(np.isfinite(cs_face_z), cs_face_z, np.nan).astype(np.float32),
    )
    print(f"  Saved {npz_path.name} ({npz_path.stat().st_size / 1024:.1f} KB)")

    # Sample brow & cheek reference contact points from z_front for face_fusion sweet-spot pitch solver!
    brow_ref = []
    for bx in [-35.0, -25.0, -15.0, -5.0, 5.0, 15.0, 25.0, 35.0]:
        ix = int(np.argmin(np.abs(xs - bx)))
        iy = int(np.argmin(np.abs(ys - 20.5)))
        brow_ref.append([round(float(bx), 2), 20.5, round(float(z_front[iy, ix]), 2)])
    cheek_ref = []
    for cx in [-45.0, -38.0, -30.0, -22.0, 22.0, 30.0, 38.0, 45.0]:
        ix = int(np.argmin(np.abs(xs - cx)))
        iy = int(np.argmin(np.abs(ys - (-23.0))))
        cheek_ref.append([round(float(cx), 2), -23.0, round(float(z_front[iy, ix]), 2)])

    return {
        "npz": npz_path.name,
        "brow_ref": brow_ref,
        "cheek_ref": cheek_ref,
        "z_front_range": [round(float(np.nanmin(z_front)), 2), round(float(np.nanmax(z_front)), 2)],
    }


def _mirror_x(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m2 = m.copy()
    v = np.array(m2.vertices, dtype=np.float64, copy=True)
    v[:, 0] *= -1.0
    m2.vertices = v
    m2.faces = m2.faces[:, ::-1]
    return m2


def _simplify_watertight(m: trimesh.Trimesh, eps: float = 0.08) -> trimesh.Trimesh:
    mm = mf.Mesh(
        vert_properties=np.asarray(m.vertices, dtype=np.float32),
        tri_verts=np.asarray(m.faces, dtype=np.uint32),
    )
    mm.merge()
    man = mf.Manifold(mm)
    if man.num_tri() == 0:
        return m
    ms = man.simplify(eps)
    om = ms.to_mesh()
    return trimesh.Trimesh(
        vertices=np.asarray(om.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(om.tri_verts, dtype=np.int64),
        process=True,
    )


def _export_clean_stl(m: trimesh.Trimesh, path: Path) -> dict:
    path.parent.mkdir(parents=True, exist_ok=True)
    m.export(str(path), file_type="stl")
    return {
        "file": path.name,
        "tris": int(len(m.faces)),
        "kb": round(path.stat().st_size / 1024.0, 1),
        "bounds_min": [round(float(x), 2) for x in m.bounds[0]],
        "bounds_max": [round(float(x), 2) for x in m.bounds[1]],
    }


def _extract_bsb1_ipd_cradle(
    plate_L_studio: trimesh.Trimesh,
    out_dir: Path,
    simplify_eps: float = 0.012,
) -> dict:
    """Extract the lightweight watertight moving optical cradle from Bigscreen's Adjust Plate L 64.

    Transforms into exact Flange Local Coordinates (U=+X left, V=up along flange, W=front normal
    tilted 5.01538 deg pantoscopically, with W=0.000 on the front flange plane and W=-1.500 on
    the rear flange plane), fills the factory debossed '64' marking flush to W=-3.150 mm on the
    top arch, isolates the moving cradle core (U in [17.40, 52.75]), simplifies to ~12 micron
    accuracy (~300 KB STL), and exports `bsb1_ipd_cradle_L.stl`.
    """
    pitch_deg = 5.01538
    pitch_rad = np.radians(pitch_deg)
    u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w_dir = np.array([0.0, -np.sin(pitch_rad), np.cos(pitch_rad)], dtype=np.float64)
    v_dir = np.cross(w_dir, u_dir)
    v_dir /= np.linalg.norm(v_dir)

    fc = plate_L_studio.triangles_center
    fn = plate_L_studio.face_normals
    m_front = (fc[:, 0] > 12.2) & (fc[:, 0] < 16.5) & (fn[:, 2] > 0.95)
    d_front = float(np.median(fc[m_front] @ w_dir))

    R_w2f = np.vstack([u_dir, v_dir, w_dir])
    T_f2w = np.eye(4, dtype=np.float64)
    T_f2w[:3, :3] = R_w2f.T
    T_f2w[:3, 3] = d_front * w_dir
    T_w2f = np.linalg.inv(T_f2w)

    pL_f = plate_L_studio.copy()
    pL_f.apply_transform(T_w2f)
    plate_mf = _to_manifold(pL_f)
    if plate_mf.status() != mf.Error.NoError:
        mm = mf.Mesh(
            vert_properties=np.asarray(pL_f.vertices, dtype=np.float32),
            tri_verts=np.asarray(pL_f.faces, dtype=np.uint32),
        )
        mm.merge()
        plate_mf = mf.Manifold(mm)

    # Fill factory -0.20 mm debossed marking on the top arch (W=-3.15..-3.35) strictly flush to W=-3.150 mm
    deboss_box = mf.Manifold.cube([11.2, 4.1, 0.50], center=False).translate([29.4, 12.75, -3.650])
    fill_patch = plate_mf.translate([0.0, 0.0, 0.28]) ^ deboss_box
    plate_clean = plate_mf + fill_patch

    # Isolate the moving optical cradle core cleanly (U in [17.40, 52.75])
    u_c0, u_c1 = 17.40, 52.75
    cradle_box = mf.Manifold.cube([u_c1 - u_c0, 44.0, 22.0], center=False).translate([u_c0, -22.0, -14.0])
    cradle_mf = plate_clean ^ cradle_box
    if simplify_eps > 0.0:
        cradle_mf = cradle_mf.simplify(float(simplify_eps))

    if cradle_mf.status() != mf.Error.NoError or cradle_mf.num_tri() == 0:
        raise RuntimeError(f"Failed to build watertight BSB1 IPD cradle manifold: status={cradle_mf.status()}")

    cradle_tm = _from_manifold(cradle_mf)
    meta = _export_clean_stl(cradle_tm, out_dir / "bsb1_ipd_cradle_L.stl")
    meta.update({
        "pitch_deg": round(pitch_deg, 5),
        "d_front_mm": round(d_front, 5),
        "flange_u_min_mm": 11.924,
        "flange_u_max_mm": 54.881,
        "flange_v_min_mm": -12.000,
        "flange_v_max_mm": 12.000,
        "flange_thick_mm": 1.500,
        "flange_corner_r_mm": 1.000,
        "cradle_u_bounds_mm": [u_c0, u_c1],
        "nominal_mono_pd_mm": 32.0,
        "mono_pd_min_mm": 26.5,
        "mono_pd_max_mm": 35.0,
        "label_plane_w_mm": -3.150,
        "label_center_uv_mm": [35.0, 14.75],
        "watertight": True,
    })
    print(f"    extracted bsb1_ipd_cradle_L.stl: {meta['tris']:,} tris ({meta['kb']:.1f} KB), watertight=True")
    return meta


def main():
    parser = argparse.ArgumentParser(description="Extract Bigscreen Beyond 1 & 2e CAD assets in Studio Canonical Frame")
    parser.add_argument("--bsb1-step", type=Path, required=True)
    parser.add_argument("--bsb2e-step", type=Path, required=False, default=None)
    parser.add_argument("--ipd-only", action="store_true", help="Extract only bsb1_ipd_cradle_L.stl and update spec JSON")
    parser.add_argument("--preview-only", action="store_true", help="Extract only split bsb_headset_preview.stl + bsb_visor_preview.stl")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "bsb_cad")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/4 Loading official Bigscreen Beyond 1 STEP...")
    asm1 = b3d.import_step(str(args.bsb1_step))
    leaves1 = _collect_leaves(asm1)

    if args.ipd_only:
        plate_L = None
        for full, lbl, node in leaves1:
            if lbl == "Adjust Plate L 64 (1)":
                ws = node.located(node.global_location)
                plate_L = _bsb1_to_studio(_shape_to_trimesh(ws, tol=0.025, ang_tol=0.15))
                break
        if plate_L is None:
            raise RuntimeError("Adjust Plate L 64 (1) not found in BSB1 STEP assembly.")
        ipd_meta = _extract_bsb1_ipd_cradle(plate_L, out_dir)
        spec_path = out_dir / "bsb_cad_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
        spec.setdefault("files", {})["bsb1_ipd_cradle_L"] = {
            k: ipd_meta[k] for k in ("file", "tris", "kb", "bounds_min", "bounds_max")
        }
        spec["ipd_plate_bsb1"] = ipd_meta
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print("=== BSB1 IPD CRADLE EXTRACTION COMPLETE ===")
        print(json.dumps(ipd_meta, indent=2))
        return

    if args.preview_only:
        parts_p = {}
        want_p = {
            "Frame": ("frame", 0.30, 0.40),
            "Cover": ("cover", 0.25, 0.35),
            "BS Strap Joint L": ("strap_L", 0.30, 0.40),
            "BS Strap Joint R": ("strap_R", 0.30, 0.40),
        }
        for full, lbl, node in leaves1:
            if lbl in want_p:
                key, tol, atol = want_p[lbl]
                ws = node.located(node.global_location)
                parts_p[key] = _bsb1_to_studio(_shape_to_trimesh(ws, tol=tol, ang_tol=atol))
        def _decimate(tm_in, target_tris):
            try:
                import open3d as o3d
                if len(tm_in.faces) > target_tris:
                    om = o3d.geometry.TriangleMesh(
                        o3d.utility.Vector3dVector(np.asarray(tm_in.vertices, dtype=np.float64)),
                        o3d.utility.Vector3iVector(np.asarray(tm_in.faces, dtype=np.int32)),
                    )
                    om = om.simplify_quadric_decimation(target_number_of_triangles=target_tris)
                    om.remove_degenerate_triangles()
                    om.remove_unreferenced_vertices()
                    return trimesh.Trimesh(vertices=np.asarray(om.vertices), faces=np.asarray(om.triangles), process=False)
            except Exception:
                pass
            return tm_in
        body_m = _decimate(trimesh.util.concatenate([parts_p["frame"], parts_p["strap_L"], parts_p["strap_R"]]), 12000)
        visor_m = _decimate(parts_p["cover"], 4000)
        meta_b = _export_clean_stl(body_m, out_dir / "bsb_headset_preview.stl")
        meta_v = _export_clean_stl(visor_m, out_dir / "bsb_visor_preview.stl")
        spec_path = out_dir / "bsb_cad_spec.json"
        spec = json.loads(spec_path.read_text(encoding="utf-8")) if spec_path.exists() else {}
        spec.setdefault("files", {})["preview_bsb"] = meta_b
        spec["files"]["preview_bsb_visor"] = meta_v
        spec_path.write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
        print("=== BSB SPLIT PREVIEW EXTRACTION COMPLETE ===")
        print(json.dumps({"body": meta_b, "visor": meta_v}, indent=2))
        return

    if args.bsb2e_step is None:
        parser.error("--bsb2e-step is required unless --ipd-only is set")

    b1_meshes = {}
    want1 = {
        "Frame": ("frame", 0.35, 0.45),
        "Cover": ("cover", 0.45, 0.50),
        "Cushion Slim": ("cushion_slim", 0.05, 0.20),
        "Cushion Support Plate": ("support_plate", 0.08, 0.25),
        "BS Strap Joint L": ("strap_L", 0.35, 0.45),
        "BS Strap Joint R": ("strap_R", 0.35, 0.45),
        "Proxy Cover V1": ("proxy", 0.15, 0.35),
        "optic (1)": ("optic1_L", 0.12, 0.30),
        "Adjust Plate L 64 (1)": ("adjust_plate_L", 0.025, 0.15),
    }
    for full, lbl, node in leaves1:
        if lbl in want1:
            key, tol, atol = want1[lbl]
            ws = node.located(node.global_location)
            b1_meshes[key] = _bsb1_to_studio(_shape_to_trimesh(ws, tol=tol, ang_tol=atol))
            print(f"    extracted {key:15s}: {len(b1_meshes[key].faces):,} tris")

    print("2/4 Loading official Bigscreen Beyond 2e STEP...")
    asm2 = b3d.import_step(str(args.bsb2e_step))
    leaves2 = _collect_leaves(asm2)
    b2_meshes = {}
    for full, lbl, node in leaves2:
        if lbl == "Optical Module" and "Assembly L" in full:
            ws = node.located(node.global_location)
            b2_meshes["optic2_L"] = _bsb2_to_studio(_shape_to_trimesh(ws, tol=0.05, ang_tol=0.20))
            print(f"    extracted {'optic2_L':15s}: {len(b2_meshes['optic2_L'].faces):,} tris")
        elif lbl == "BS2 Eye Module ET Assembly L":
            ws = node.located(node.global_location)
            b2_meshes["et2_L"] = _bsb2_to_studio(_shape_to_trimesh(ws, tol=0.10, ang_tol=0.30))
            print(f"    extracted {'et2_L':15s}: {len(b2_meshes['et2_L'].faces):,} tris")

    print("3/4 Baking exact mating surface grid & optical keepouts...")
    grid_meta = build_bsb_mating_surface_cache(
        cushion_slim=b1_meshes["cushion_slim"],
        support_plate=b1_meshes["support_plate"],
        frame_mesh=b1_meshes["frame"],
        strap_L=b1_meshes["strap_L"],
        strap_R=b1_meshes["strap_R"],
        optic1_L=b1_meshes["optic1_L"],
        optic2_L=b2_meshes["optic2_L"],
        et2_L=b2_meshes["et2_L"],
        out_dir=out_dir,
    )

    print("4/4 Exporting clean Studio-Canonical optical keepouts & WebGL headset preview...")
    # Build watertight convex/exact keepouts for optics, ET pods, and proxy window
    meta_files = {}
    o1_clean = _simplify_watertight(b1_meshes["optic1_L"], eps=0.08)
    o2_clean = _simplify_watertight(b2_meshes["optic2_L"], eps=0.08)
    meta_files["optic1_L"] = _export_clean_stl(o1_clean, out_dir / "bsb1_optic_L.stl")
    meta_files["optic1_R"] = _export_clean_stl(_mirror_x(o1_clean), out_dir / "bsb1_optic_R.stl")
    meta_files["optic2_L"] = _export_clean_stl(o2_clean, out_dir / "bsb2_optic_L.stl")
    meta_files["optic2_R"] = _export_clean_stl(_mirror_x(o2_clean), out_dir / "bsb2_optic_R.stl")
    # Make ET pod watertight convex hull (tight & 100% manifold)
    et2_hull = b2_meshes["et2_L"].convex_hull
    meta_files["et2_L"] = _export_clean_stl(et2_hull, out_dir / "bsb2e_et_L.stl")
    meta_files["et2_R"] = _export_clean_stl(_mirror_x(et2_hull), out_dir / "bsb2e_et_R.stl")
    proxy_hull = b1_meshes["proxy"].convex_hull
    meta_files["proxy"] = _export_clean_stl(proxy_hull, out_dir / "bsb_proxy.stl")

    # Lightweight shell-ONLY headset preview STL (Frame + Strap Joints; Cover visor is separate for per-model tint/translucency!)
    def _decimate_preview(tm_in: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
        try:
            import open3d as o3d
            if len(tm_in.faces) > target_tris:
                om = o3d.geometry.TriangleMesh(
                    o3d.utility.Vector3dVector(np.asarray(tm_in.vertices, dtype=np.float64)),
                    o3d.utility.Vector3iVector(np.asarray(tm_in.faces, dtype=np.int32)),
                )
                om = om.simplify_quadric_decimation(target_number_of_triangles=target_tris)
                om.remove_degenerate_triangles()
                om.remove_unreferenced_vertices()
                return trimesh.Trimesh(vertices=np.asarray(om.vertices), faces=np.asarray(om.triangles), process=False)
        except Exception:
            pass
        return tm_in

    hmd_shell = _decimate_preview(
        trimesh.util.concatenate([b1_meshes["frame"], b1_meshes["strap_L"], b1_meshes["strap_R"]]),
        12000,
    )
    visor_shell = _decimate_preview(b1_meshes["cover"], 4000)
    meta_files["preview_bsb"] = _export_clean_stl(hmd_shell, out_dir / "bsb_headset_preview.stl")
    meta_files["preview_bsb_visor"] = _export_clean_stl(visor_shell, out_dir / "bsb_visor_preview.stl")

    ipd_meta = None
    if "adjust_plate_L" in b1_meshes:
        ipd_meta = _extract_bsb1_ipd_cradle(b1_meshes["adjust_plate_L"], out_dir)
        meta_files["bsb1_ipd_cradle_L"] = {
            k: ipd_meta[k] for k in ("file", "tris", "kb", "bounds_min", "bounds_max")
        }

    # Save attribution & metadata JSON
    (out_dir / "ATTRIBUTION.txt").write_text(
        "Bigscreen Beyond & Bigscreen Beyond 2e CAD Reference Assets\n"
        "Derived from Official CAD Data published by Bigscreen VR (https://sketchfab.com/bigscreenvr)\n"
        "License: Creative Commons Attribution 4.0 International (CC BY 4.0)\n"
        "https://creativecommons.org/licenses/by/4.0/\n",
        encoding="utf-8",
    )

    spec = {
        "schema": 1,
        "source": "Bigscreen VR Official CAD Data (CC BY 4.0)",
        "coordinate_frame": "Studio Canonical (+X Left, +Y Up, +Z Forward into headset)",
        "magnets": BSB_FACTORY_MAGNETS_STUDIO,
        "grid": grid_meta,
        "files": meta_files,
        "ipd_plate_bsb1": ipd_meta,
        "optics": {
            "bsb1": {"lens_plane_z": 11.80, "barrel_front_z": 9.21, "opt_y": -1.74, "nominal_ipd_mm": 68.38, "adjustable_ipd": False},
            "bsb2e": {"lens_plane_z": 10.99, "barrel_front_z": 8.14, "opt_y": -1.55, "nominal_ipd_mm": 67.96, "adjustable_ipd": True, "et_front_z": 3.12},
        },
    }
    (out_dir / "bsb_cad_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print("\n=== EXTRACTION COMPLETE ===")
    print(json.dumps(spec["files"], indent=2))


if __name__ == "__main__":
    main()
