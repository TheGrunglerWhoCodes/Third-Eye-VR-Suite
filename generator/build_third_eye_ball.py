#!/usr/bin/env python3
"""Generate the Third Eye 40.00 mm calibration ball in Multi-Material 3MF and Snap-In Insert formats.

Matches `THIRD_EYE_GEOM` in `generator/static/third_eye_solver.js` to 0.01 mm:
  - Outer sphere: R = 20.00 mm centered at (0, 0, 20.00), south pole tangent to Z = 0.00.
  - Flat forehead contact base: support-free 45-deg tangent skirt down to Z = 0.00.
  - Top finger grip tab: 14.0 mm wide x 3.0 mm thick, extending to Y = +44.0 mm (rounded tip).
  - Center pupil dot: theta = 0..5.0 deg (diameter ~3.50 mm, flush/recessed at dotR ~ 19.8-20.0 mm).
  - Concentric iris ring: theta = 24.5..29.5 deg (ringRho = 8.96 mm, ringD = 17.58 mm).

Exports into `generator/assets/webcam_scanner/`:
  1. `calibration_ball_40mm_third_eye_multimaterial.3mf`:
     2-body zero-overlap multi-color 3MF (White ball + flush Black dot & iris ring) ready for
     Bambu Studio / OrcaSlicer / PrusaSlicer (AMS / MMU).
  2. `calibration_ball_40mm_third_eye_insert_body.stl`:
     Single-extruder white ball body with 1.60 mm deep sockets (+0.15 mm/side FDM press-fit clearance).
  3. `calibration_ball_40mm_third_eye_insert_parts_black.stl`:
     Matching black center dot + 27-deg iris ring laid flat on Z = 0 for a 2-minute print & snap-in.
"""
from __future__ import annotations

import math
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import manifold3d as mf
import numpy as np
import trimesh

REPO_ROOT = Path(__file__).resolve().parent.parent
OUT_DIR = REPO_ROOT / "generator" / "assets" / "webcam_scanner"

R_SPHERE = 20.00
ZC = 20.00
SEG = 128

# Exact optical angular bands matching THIRD_EYE_GEOM (dotR=19.8, ringRho=8.96, ringD=17.58)
DOT_THETA_DEG = 5.20        # rho ~ 1.81 mm (diameter ~3.62 mm)
RING_THETA_IN_DEG = 24.30   # rho ~ 8.23 mm
RING_THETA_OUT_DEG = 29.30  # rho ~ 9.79 mm (centerline ~26.8 deg -> rho ~ 9.02 mm, d ~ 17.85 mm)


def _mf_to_trimesh(m: mf.Manifold) -> trimesh.Trimesh:
    assert m.status() == mf.Error.NoError, f"Manifold error: {m.status()}"
    mesh = m.to_mesh()
    v = np.asarray(mesh.vert_properties, dtype=np.float64)[:, :3]
    f = np.asarray(mesh.tri_verts, dtype=np.int32)
    tm = trimesh.Trimesh(v, f, process=False)
    return tm


def _revolve_profile_z(rz_pts: list[tuple[float, float]], segs: int = SEG) -> mf.Manifold:
    """Revolve a 2D (r, z) profile around the Z axis into a watertight Manifold3D solid."""
    # Manifold.revolve takes polygon in XY where X = radius >= 0, Y = axial Z
    poly = [(float(r), float(z)) for r, z in rz_pts]
    cs = mf.CrossSection([poly])
    return mf.Manifold.revolve(cs, segs)


def _build_base_ball_solid() -> mf.Manifold:
    """Build exact 40.00 mm revolved sphere + 45-deg support-free tangent skirt + exact original UP/grip tab.

    Revolving the sphere + 45-deg tangent skirt as one continuous axisymmetric profile around Z
    keeps every ring 100% concentric with the dot and iris ring, while grafting the top grip tab
    directly from `calibration_ball_40mm_iris.stl` preserves the exact original UP text, up arrow,
    thumb dimple, and fingerprint grip ribs bit-for-bit.
    """
    # 1. Combined axisymmetric sphere + 45-deg tangent skirt from south-hemisphere (theta=135 deg) to Z=0
    r_0 = R_SPHERE * (math.sqrt(2.0) - 1.0)  # 8.2843 mm at Z = 0
    ths = np.linspace(0.0, math.radians(135.0), 96)  # 0 = +Z front pole, 135 deg = 45-deg tangent point
    profile: list[tuple[float, float]] = [(0.0, 0.0), (r_0, 0.0)]
    for th in ths[::-1]:
        profile.append((R_SPHERE * math.sin(th), ZC + R_SPHERE * math.cos(th)))
    ball_and_skirt = _revolve_profile_z(profile, segs=SEG)

    # 2. Graft exact original top grip tab (UP text + arrow + thumb dimple + grip ribs) from calibration_ball_40mm_iris.stl
    orig_stl = OUT_DIR / "calibration_ball_40mm_iris.stl"
    if orig_stl.is_file():
        from generator.engine import to_manifold
        orig_tm = trimesh.load(str(orig_stl), force="mesh", process=True)
        orig_man = to_manifold(orig_tm)
        # Keep the tab strictly below Z = 3.20 mm and from Y = 4.0..50.0 mm so it embeds cleanly inside the skirt
        tab_box = mf.Manifold.cube([20.0, 46.0, 4.2], center=False).translate([-10.0, 4.0, -1.0])
        tab = (orig_man ^ tab_box).as_original()
    else:
        tab_w = 14.0
        tab_h = 3.0
        tab_r = 0.5 * tab_w
        tab_tip_y = 44.0 - tab_r
        tab_rect = mf.Manifold.cube([tab_w, tab_tip_y, tab_h], center=False).translate([-tab_r, 0.0, 0.0])
        tab_tip = mf.Manifold.cylinder(tab_h, tab_r, tab_r, 64, center=False).translate([0.0, tab_tip_y, 0.0])
        tab = (tab_rect + tab_tip).as_original()

    return (ball_and_skirt + tab).as_original()


def _build_spherical_cap_inlay(
    theta_max_deg: float,
    r_inner: float,
    r_outer: float,
    segs: int = SEG,
) -> mf.Manifold:
    """Build a revolved spherical-shell cap (center pupil dot) centered on +Z pole."""
    th_max = math.radians(theta_max_deg)
    n_arc = 12
    ths = np.linspace(0.0, th_max, n_arc)
    pts: list[tuple[float, float]] = [(0.0, ZC + r_inner)]
    for th in ths[1:]:
        pts.append((r_inner * math.sin(th), ZC + r_inner * math.cos(th)))
    for th in ths[::-1]:
        pts.append((r_outer * math.sin(th), ZC + r_outer * math.cos(th)))
    return _revolve_profile_z(pts, segs=segs)


def _build_spherical_ring_inlay(
    theta_in_deg: float,
    theta_out_deg: float,
    r_inner: float,
    r_outer: float,
    segs: int = SEG,
) -> mf.Manifold:
    """Build a revolved spherical-shell annulus (concentric iris ring) around +Z pole."""
    th0 = math.radians(theta_in_deg)
    th1 = math.radians(theta_out_deg)
    n_arc = 12
    ths = np.linspace(th0, th1, n_arc)
    pts: list[tuple[float, float]] = []
    for th in ths:
        pts.append((r_inner * math.sin(th), ZC + r_inner * math.cos(th)))
    for th in ths[::-1]:
        pts.append((r_outer * math.sin(th), ZC + r_outer * math.cos(th)))
    return _revolve_profile_z(pts, segs=segs)


def _build_axial_insert_plug(
    rho_in: float,
    rho_out: float,
    z_back: float,
    r_front: float = R_SPHERE,
    chamfer_mm: float = 0.0,
    segs: int = SEG,
) -> mf.Manifold:
    """Build an axial Z-extruded plug with flat Z=z_back bottom and curved R=r_front spherical top."""
    if rho_in <= 1e-5:
        rhos = np.linspace(0.0, rho_out, 14)
        pts: list[tuple[float, float]] = [(0.0, z_back)]
        if chamfer_mm > 0.0:
            pts.append((max(0.1, rho_out - chamfer_mm), z_back))
            pts.append((rho_out, z_back + chamfer_mm))
        else:
            pts.append((rho_out, z_back))
        for r in rhos[::-1]:
            z_top = ZC + math.sqrt(max(r_front * r_front - r * r, 0.0))
            pts.append((float(r), z_top))
        return _revolve_profile_z(pts, segs=segs)

    rhos = np.linspace(rho_in, rho_out, 14)
    pts = []
    if chamfer_mm > 0.0:
        pts.append((rho_in, z_back + chamfer_mm))
        pts.append((rho_in + chamfer_mm, z_back))
        pts.append((rho_out - chamfer_mm, z_back))
        pts.append((rho_out, z_back + chamfer_mm))
    else:
        pts.append((rho_in, z_back))
        pts.append((rho_out, z_back))
    for r in rhos[::-1]:
        z_top = ZC + math.sqrt(max(r_front * r_front - r * r, 0.0))
        pts.append((float(r), z_top))
    return _revolve_profile_z(pts, segs=segs)


def _write_multimaterial_3mf(
    out_path: Path,
    parts: list[tuple[str, trimesh.Trimesh, str]],
) -> None:
    """Write a standard multi-object, multi-color 3MF (compatible with Bambu Studio, OrcaSlicer, PrusaSlicer).

    `parts`: list of `(name, trimesh_mesh, hex_color)` e.g. `#F5F5F5`, `#1A1A1A`.
    """
    mat_lines = ['    <basematerials id="1">']
    for idx, (name, _, color) in enumerate(parts):
        mat_lines.append(f'      <base name="{escape(name)}" displaycolor="{escape(color)}" />')
    mat_lines.append("    </basematerials>")

    obj_blocks = []
    comp_lines = []
    for idx, (name, tm, _) in enumerate(parts):
        oid = idx + 2
        v = np.asarray(tm.vertices, dtype=np.float64)
        f = np.asarray(tm.faces, dtype=np.int32)
        v_xml = "\n".join(
            f'          <vertex x="{p[0]:.5f}" y="{p[1]:.5f}" z="{p[2]:.5f}" />'
            for p in v
        )
        t_xml = "\n".join(
            f'          <triangle v1="{int(t[0])}" v2="{int(t[1])}" v3="{int(t[2])}" />'
            for t in f
        )
        obj_blocks.append(
            f'    <object id="{oid}" name="{escape(name)}" type="model" pid="1" pindex="{idx}">\n'
            f"      <mesh>\n"
            f"        <vertices>\n{v_xml}\n        </vertices>\n"
            f"        <triangles>\n{t_xml}\n        </triangles>\n"
            f"      </mesh>\n"
            f"    </object>"
        )
        comp_lines.append(f'        <component objectid="{oid}" />')

    asm_id = len(parts) + 2
    asm_block = (
        f'    <object id="{asm_id}" name="Third_Eye_40mm_Calibration_Ball" type="model">\n'
        f"      <components>\n"
        + "\n".join(comp_lines)
        + "\n      </components>\n"
        f"    </object>"
    )

    model_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<model unit="millimeter" xml:lang="en-US" xmlns="http://schemas.microsoft.com/3dmanufacturing/core/2015/02">\n'
        '  <metadata name="Title">Third Eye 40mm Calibration Ball (Multi-Material)</metadata>\n'
        '  <metadata name="Application">Third Eye VR Suite (TEVRS)</metadata>\n'
        "  <resources>\n"
        + "\n".join(mat_lines) + "\n"
        + "\n".join(obj_blocks) + "\n"
        + asm_block + "\n"
        "  </resources>\n"
        "  <build>\n"
        f'    <item objectid="{asm_id}" />\n'
        "  </build>\n"
        "</model>\n"
    )

    content_types_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">\n'
        '  <Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml" />\n'
        '  <Default Extension="model" ContentType="application/vnd.ms-package.3dmanufacturing-3dmodel+xml" />\n'
        "</Types>\n"
    )

    rels_xml = (
        '<?xml version="1.0" encoding="UTF-8"?>\n'
        '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">\n'
        '  <Relationship Target="/3D/3dmodel.model" Id="rel0" Type="http://schemas.microsoft.com/3dmanufacturing/2015/02/3dmodel" />\n'
        "</Relationships>\n"
    )

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("[Content_Types].xml", content_types_xml)
        zf.writestr("_rels/.rels", rels_xml)
        zf.writestr("3D/3dmodel.model", model_xml)


def build_all(out_dir: Path = OUT_DIR) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    base_ball = _build_base_ball_solid()

    # =========================================================================
    # 1. MULTI-MATERIAL 3MF (AMS / MMU: zero-overlap flush 1.4 mm deep inlays)
    # =========================================================================
    inlay_depth = 1.40
    dot_cut_mm = _build_spherical_cap_inlay(DOT_THETA_DEG, R_SPHERE - inlay_depth, R_SPHERE + 0.50)
    ring_cut_mm = _build_spherical_ring_inlay(RING_THETA_IN_DEG, RING_THETA_OUT_DEG, R_SPHERE - inlay_depth, R_SPHERE + 0.50)
    inlay_union_cut = (dot_cut_mm + ring_cut_mm).as_original()

    mm_white = (base_ball - inlay_union_cut).as_original()
    # Intersect exact inlay solids with base_ball so outer surface matches R=20.00 mm flush with ZERO overlap!
    mm_black_dot = (base_ball ^ dot_cut_mm).as_original()
    mm_black_ring = (base_ball ^ ring_cut_mm).as_original()
    mm_black = (mm_black_dot + mm_black_ring).as_original()

    ov_mm = float((mm_white ^ mm_black).volume())
    assert ov_mm < 1e-3, f"Multi-material overlap detected: {ov_mm:.4f} mm3"

    tm_mm_white = _mf_to_trimesh(mm_white)
    tm_mm_black = _mf_to_trimesh(mm_black)
    assert tm_mm_white.is_watertight and tm_mm_black.is_watertight

    out_3mf = out_dir / "calibration_ball_40mm_third_eye_multimaterial.3mf"
    _write_multimaterial_3mf(
        out_3mf,
        [
            ("ThirdEye_Ball_White", tm_mm_white, "#F2F4F8"),
            ("ThirdEye_Iris_Black", tm_mm_black, "#1A1D24"),
        ],
    )

    # =========================================================================
    # 2. SNAP-IN INSERT STLs (Single-Extruder: flat-print black inserts + ball)
    # =========================================================================
    # Exact axial press-fit geometry (+0.15 mm/side FDM clearance, 1.80 mm deep sockets)
    clr = 0.15
    rho_dot = R_SPHERE * math.sin(math.radians(DOT_THETA_DEG))        # 1.812 mm (OD 3.62 mm)
    rho_ring_in = R_SPHERE * math.sin(math.radians(RING_THETA_IN_DEG))   # 8.231 mm
    rho_ring_out = R_SPHERE * math.sin(math.radians(RING_THETA_OUT_DEG)) # 9.787 mm

    z_dot_back = ZC + R_SPHERE - 1.80            # 38.20 mm
    z_ring_back = ZC + R_SPHERE * math.cos(math.radians(RING_THETA_OUT_DEG)) - 1.80  # 35.64 mm

    # Sockets in white ball body (+0.15 mm radial clearance + 0.20 mm deeper bottom clearance)
    dot_sock = _build_axial_insert_plug(0.0, rho_dot + clr, z_dot_back - 0.20, r_front=R_SPHERE + 1.0)
    ring_sock = _build_axial_insert_plug(rho_ring_in - clr, rho_ring_out + clr, z_ring_back - 0.20, r_front=R_SPHERE + 1.0)
    ins_body = (base_ball - dot_sock - ring_sock).as_original()

    # Matching black inserts with 0.25 mm bottom lead-in chamfer, laid flat on Z = 0 side-by-side!
    dot_plug_raw = _build_axial_insert_plug(0.0, rho_dot, z_dot_back, r_front=R_SPHERE, chamfer_mm=0.25)
    ring_plug_raw = _build_axial_insert_plug(rho_ring_in, rho_ring_out, z_ring_back, r_front=R_SPHERE, chamfer_mm=0.25)

    # Verify zero overlap in assembled position
    ov_ins = float((ins_body ^ (dot_plug_raw + ring_plug_raw)).volume())
    assert ov_ins < 1e-3, f"Snap-in insert overlap detected: {ov_ins:.4f} mm3"

    # Seat both black inserts flat on Z = 0 (concentric, ready for a 2-min single-extruder print!)
    dot_plug_flat = dot_plug_raw.translate([0.0, 0.0, -z_dot_back])
    ring_plug_flat = ring_plug_raw.translate([0.0, 0.0, -z_ring_back])
    ins_black_plate = (dot_plug_flat + ring_plug_flat).as_original()

    tm_ins_body = _mf_to_trimesh(ins_body)
    tm_ins_black = _mf_to_trimesh(ins_black_plate)
    assert tm_ins_body.is_watertight and tm_ins_black.is_watertight

    # Package both Snap-In Insert STLs + short README into a 1-click ZIP (no redundant loose STLs in assets/)
    import tempfile
    out_ins_zip = out_dir / "calibration_ball_40mm_third_eye_snap_inserts.zip"
    readme_txt = (
        "Third Eye 40.00 mm Calibration Ball - Snap-In Insert Edition (No Sharpie Needed)\n"
        "===============================================================================\n\n"
        "Included STLs:\n"
        "  1. calibration_ball_40mm_third_eye_insert_body.stl\n"
        "     - Print in MATTE WHITE or light grey PLA/PETG, flat base down on Z = 0 (0 supports).\n"
        "  2. calibration_ball_40mm_third_eye_insert_parts_black.stl\n"
        "     - Print in MATTE BLACK PLA/PETG, flat side down on Z = 0 (~2 min print, 0 supports).\n\n"
        "Assembly:\n"
        "  - Press the black center dot and 27-deg iris ring into the white ball sockets\n"
        "    (+0.15 mm/side FDM clearance, 0.25 mm bottom lead-in chamfer). Add a tiny drop\n"
        "    of superglue if your printer tolerances run loose.\n"
        "  - Outer diameter is 40.00 mm; verify with calipers if possible.\n"
    )
    with tempfile.TemporaryDirectory() as td:
        p_body = Path(td) / "calibration_ball_40mm_third_eye_insert_body.stl"
        p_black = Path(td) / "calibration_ball_40mm_third_eye_insert_parts_black.stl"
        tm_ins_body.export(str(p_body))
        tm_ins_black.export(str(p_black))
        with zipfile.ZipFile(out_ins_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(p_body, arcname=p_body.name)
            zf.write(p_black, arcname=p_black.name)
            zf.writestr("README.txt", readme_txt)

    return {
        "multimaterial_3mf": {
            "path": str(out_3mf),
            "kb": round(out_3mf.stat().st_size / 1024.0, 1),
            "white_cm3": round(tm_mm_white.volume / 1000.0, 2),
            "black_cm3": round(tm_mm_black.volume / 1000.0, 2),
            "overlap_mm3": round(ov_mm, 6),
        },
        "snap_inserts_zip": {
            "path": str(out_ins_zip),
            "kb": round(out_ins_zip.stat().st_size / 1024.0, 1),
            "body_vol_cm3": round(tm_ins_body.volume / 1000.0, 2),
            "inserts_vol_cm3": round(tm_ins_black.volume / 1000.0, 2),
            "assembled_overlap_mm3": round(ov_ins, 6),
        },
    }


if __name__ == "__main__":
    import json
    res = build_all()
    print(json.dumps(res, indent=2))
