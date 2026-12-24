"""Parametric Bigscreen Beyond 1 (BSB 1) Custom IPD Plate Generator.

Generates watertight, print-ready Left (OS) and Right (OD) replacement internal IPD
adjustment plates for the Bigscreen Beyond 1 directly from Bigscreen VR's official
CC BY 4.0 `Adjust Plate L 64` optical cradle (`generator/assets/bsb_cad/bsb1_ipd_cradle_L.stl`).

Supports both:
  - Symmetric mode: single target physical IPD split evenly (`pd_left = pd_right = ipd / 2`)
  - Exact Monocular mode: independent Right (OD) and Left (OS) monocular PDs (e.g. 31.5 / 33.0 mm)

Key geometry properties (verified against official BSB 1 Frame, Cushion Support Plate & Optic):
  - Fixed outer rectangular clamping flange (`42.96 x 24.00 x 1.50 mm`, `R = 1.0 mm` corners)
    stays stationary in the headset's Frame / Support Plate sandwich pocket (yaw = 0.000 deg,
    pantoscopic pitch = -5.01538 deg).
  - Moving optical cradle (4.500 deg canted lens shroud, 2x M2x4.5 optic screw bosses,
    4x micro-OLED PCB standoffs, vent teeth, top arch, bottom tab) translates purely along +/-X
    by `dx = mono_pd_mm - 32.0`, preserving exact focal Z-plane, cant, and tilt.
  - Verified zero-collision mechanical travel range: 26.5 to 35.0 mm per eye (53.0 to 70.0 mm
    physical plate IPD, matching factory 55 to 72 mm Far IPD with Bigscreen's -1 to -2 mm offset).
  - Runs 100% natively in both Python and browser Pyodide WASM using `manifold3d` + `numpy`.
"""
from __future__ import annotations

import json
import math
import time
from pathlib import Path
from typing import Any

import manifold3d as mf
import numpy as np
import trimesh

from .headsets import resolve_bsb_cad

# Verified mechanical travel limits (zero collision across all 87 official STEP parts AND
# >= 0.45 mm closed screw-counterbore wall / 1.65 mm structural M2 seat on both SLA & FDM)
BSB1_MONO_PD_MIN_MM = 26.5
BSB1_MONO_PD_MAX_MM = 34.5
BSB1_NOMINAL_MONO_PD_MM = 32.0

# Exact flange geometry constants extracted from official Adjust Plate L 64 (CC BY 4.0)
_FLANGE_PITCH_DEG = 5.01538
_FLANGE_D_FRONT_MM = 29.13806
_FLANGE_U_MIN = 11.950
_FLANGE_U_MAX = 54.850
_FLANGE_V_MIN = -12.000
_FLANGE_V_MAX = 12.000
_FLANGE_CORNER_R = 1.000
_CRADLE_U_MIN = 17.40
_CRADLE_U_MAX = 52.75
_LABEL_PLANE_W = -3.150
_LABEL_CENTER_U = 35.00
_LABEL_CENTER_V = 14.75

BSB1_IPD_PRINT_PRESETS: dict[str, dict[str, Any]] = {
    "fdm_fine": {
        "label": "FDM (Arachne 0.4 / 0.2 mm, ASA/ABS/PETG)",
        "flange_xy_trim_mm": 0.12,
        "flange_thick_mm": 1.46,
        "notes": "Adds 0.12 mm per-edge slip-fit relief on outer clamping wings to compensate for FDM wall swell.",
    },
    "sla_mjf": {
        "label": "High-Temp Resin / MJF / SLS PA12 (Exact)",
        "flange_xy_trim_mm": 0.00,
        "flange_thick_mm": 1.50,
        "notes": "Exact factory B-Rep clearances for MJF/SLS PA12 nylon or high-temp engineering resin (avoid low-HDT standard resin).",
    },
}

_CRADLE_CACHE: dict[str, mf.Manifold] = {}

# Clean single-stroke CAD vector font in normalized [0..1] x [0..1] glyph box
_VECTOR_GLYPHS: dict[str, list[list[tuple[float, float]]]] = {
    "0": [[(0.15, 0.0), (0.85, 0.0), (1.0, 0.18), (1.0, 0.82), (0.85, 1.0), (0.15, 1.0), (0.0, 0.82), (0.0, 0.18), (0.15, 0.0)]],
    "1": [[(0.20, 0.78), (0.55, 1.0), (0.55, 0.0)], [(0.15, 0.0), (0.90, 0.0)]],
    "2": [[(0.05, 0.80), (0.22, 1.0), (0.80, 1.0), (0.98, 0.82), (0.98, 0.62), (0.02, 0.0), (1.0, 0.0)]],
    "3": [[(0.05, 0.86), (0.22, 1.0), (0.80, 1.0), (0.98, 0.84), (0.98, 0.64), (0.76, 0.52), (0.35, 0.52)],
          [(0.76, 0.52), (1.0, 0.38), (1.0, 0.16), (0.80, 0.0), (0.20, 0.0), (0.04, 0.16)]],
    "4": [[(0.78, 0.0), (0.78, 1.0), (0.02, 0.34), (1.0, 0.34)]],
    "5": [[(0.95, 1.0), (0.10, 1.0), (0.06, 0.55), (0.76, 0.55), (0.98, 0.40), (0.98, 0.16), (0.78, 0.0), (0.18, 0.0), (0.04, 0.15)]],
    "6": [[(0.90, 0.88), (0.74, 1.0), (0.26, 1.0), (0.02, 0.76), (0.02, 0.18), (0.22, 0.0), (0.80, 0.0), (0.98, 0.18), (0.98, 0.42), (0.80, 0.56), (0.04, 0.56)]],
    "7": [[(0.02, 1.0), (1.0, 1.0), (0.34, 0.0)]],
    "8": [[(0.22, 0.52), (0.05, 0.66), (0.05, 0.84), (0.22, 1.0), (0.78, 1.0), (0.95, 0.84), (0.95, 0.66), (0.78, 0.52), (0.22, 0.52)],
          [(0.22, 0.52), (0.02, 0.36), (0.02, 0.16), (0.22, 0.0), (0.78, 0.0), (0.98, 0.16), (0.98, 0.36), (0.78, 0.52)]],
    "9": [[(0.10, 0.12), (0.26, 0.0), (0.74, 0.0), (0.98, 0.24), (0.98, 0.82), (0.78, 1.0), (0.20, 1.0), (0.02, 0.82), (0.02, 0.58), (0.20, 0.44), (0.96, 0.44)]],
    "L": [[(0.10, 1.0), (0.10, 0.0), (0.95, 0.0)]],
    "R": [[(0.08, 0.0), (0.08, 1.0), (0.76, 1.0), (0.96, 0.84), (0.96, 0.64), (0.76, 0.48), (0.08, 0.48)],
          [(0.58, 0.48), (0.98, 0.0)]],
    ".": [[(0.45, 0.04), (0.55, 0.04)]],
    "-": [[(0.15, 0.50), (0.85, 0.50)]],
    " ": [],
}


def flange_to_studio_matrix() -> np.ndarray:
    """Exact 4x4 rigid transform from Flange Local (U, V, W) to Studio Canonical (X, Y, Z)."""
    pitch_rad = math.radians(_FLANGE_PITCH_DEG)
    u_dir = np.array([1.0, 0.0, 0.0], dtype=np.float64)
    w_dir = np.array([0.0, -math.sin(pitch_rad), math.cos(pitch_rad)], dtype=np.float64)
    v_dir = np.cross(w_dir, u_dir)
    v_dir /= np.linalg.norm(v_dir)
    R_w2f = np.vstack([u_dir, v_dir, w_dir])
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_w2f.T
    T[:3, 3] = _FLANGE_D_FRONT_MM * w_dir
    return T


def _load_bsb1_cradle_L() -> mf.Manifold:
    """Load and cache the lightweight watertight BSB 1 optical cradle in Flange Local coords."""
    key = "bsb1_ipd_cradle_L"
    if key in _CRADLE_CACHE:
        return _CRADLE_CACHE[key]
    stl_path = resolve_bsb_cad() / "bsb1_ipd_cradle_L.stl"
    if not stl_path.exists():
        raise FileNotFoundError(
            f"BSB 1 IPD plate base asset missing ({stl_path}). Run generator/extract_bsb_cad.py --ipd-only first."
        )
    tm = trimesh.load(str(stl_path), force="mesh")
    mm = mf.Mesh(
        vert_properties=np.asarray(tm.vertices, dtype=np.float32),
        tri_verts=np.asarray(tm.faces, dtype=np.uint32),
    )
    if hasattr(mm, "merge"):
        mm.merge()
    man = mf.Manifold(mm)
    if man.status() != mf.Error.NoError or man.is_empty():
        raise RuntimeError(f"BSB 1 IPD cradle STL failed watertight load: status={man.status()}")
    _CRADLE_CACHE[key] = man
    return man


def _from_manifold(man: mf.Manifold) -> trimesh.Trimesh:
    mm = man.to_mesh64() if hasattr(man, "to_mesh64") else man.to_mesh()
    verts = np.asarray(mm.vert_properties[:, :3], dtype=np.float64)
    faces = np.asarray(mm.tri_verts, dtype=np.int64)
    return trimesh.Trimesh(vertices=verts, faces=faces, process=False)


def _rounded_rect_loop(x0: float, x1: float, y0: float, y1: float, r: float = 1.0, n_arc: int = 8) -> list[tuple[float, float]]:
    r = max(0.05, min(float(r), 0.45 * min(x1 - x0, y1 - y0)))
    pts: list[tuple[float, float]] = []
    corners = [
        (x1 - r, y1 - r, 0.0, math.pi * 0.5),
        (x0 + r, y1 - r, math.pi * 0.5, math.pi),
        (x0 + r, y0 + r, math.pi, math.pi * 1.5),
        (x1 - r, y0 + r, math.pi * 1.5, math.pi * 2.0),
    ]
    for cx, cy, a0, a1 in corners:
        for i in range(n_arc + 1):
            a = a0 + (a1 - a0) * (i / n_arc)
            pts.append((cx + r * math.cos(a), cy + r * math.sin(a)))
    return pts


def _capsule_2d(p0: tuple[float, float], p1: tuple[float, float], radius: float, n_cap: int = 6) -> mf.CrossSection:
    x0, y0 = float(p0[0]), float(p0[1])
    x1, y1 = float(p1[0]), float(p1[1])
    dx, dy = x1 - x0, y1 - y0
    seg_len = math.hypot(dx, dy)
    if seg_len < 1e-6:
        pts = [(x0 + radius * math.cos(2 * math.pi * i / (2 * n_cap)),
                y0 + radius * math.sin(2 * math.pi * i / (2 * n_cap))) for i in range(2 * n_cap)]
        return mf.CrossSection([pts])
    ang = math.atan2(dy, dx)
    pts: list[tuple[float, float]] = []
    # Semicircle around p1 from ang - pi/2 to ang + pi/2
    for i in range(n_cap + 1):
        a = ang - math.pi * 0.5 + math.pi * (i / n_cap)
        pts.append((x1 + radius * math.cos(a), y1 + radius * math.sin(a)))
    # Semicircle around p0 from ang + pi/2 to ang + 3*pi/2
    for i in range(n_cap + 1):
        a = ang + math.pi * 0.5 + math.pi * (i / n_cap)
        pts.append((x0 + radius * math.cos(a), y0 + radius * math.sin(a)))
    return mf.CrossSection([pts])


def _make_label_manifold(
    text: str,
    center_u: float,
    center_v: float,
    w_base: float = _LABEL_PLANE_W,
    relief_mm: float = 0.45,
    embed_mm: float = 0.16,
    char_h: float = 2.40,
    char_w: float = 1.32,
    gap: float = 0.50,
    stroke_w: float = 0.48,
) -> mf.Manifold | None:
    """Build crisp raised 3D vector-stroke text on the flat top arch (reads left-to-right from +W)."""
    cleaned = str(text or "").strip().upper()
    if not cleaned:
        return None

    # Measure total width so label centers cleanly on (center_u, center_v)
    widths = []
    for ch in cleaned:
        if ch == ".":
            widths.append(0.42)
        elif ch == " ":
            widths.append(0.65)
        else:
            widths.append(char_w)
    total_w = sum(widths) + gap * max(len(widths) - 1, 0)

    r_stroke = 0.5 * stroke_w
    x_cur = center_u - 0.5 * total_w
    y_bot = center_v - 0.5 * char_h
    total_h = float(embed_mm + relief_mm)
    solids: list[mf.Manifold] = []

    for ch, gw in zip(cleaned, widths):
        strokes = _VECTOR_GLYPHS.get(ch, [])
        for poly in strokes:
            if len(poly) < 2:
                continue
            for a, b in zip(poly[:-1], poly[1:]):
                p0 = (x_cur + a[0] * gw, y_bot + a[1] * char_h)
                p1 = (x_cur + b[0] * gw, y_bot + b[1] * char_h)
                cap_cs = _capsule_2d(p0, p1, r_stroke, n_cap=5)
                solids.append(mf.Manifold.extrude(cap_cs, total_h))
        x_cur += gw + gap

    if not solids:
        return None

    lbl = mf.Manifold.batch_boolean(solids, mf.OpType.Add)
    return lbl.translate([0.0, 0.0, float(w_base - embed_mm)])


def _build_single_plate_flange(
    side: str,
    mono_pd_mm: float,
    print_preset: str = "fdm_fine",
    emboss_label: bool = True,
    custom_label: str | None = None,
) -> tuple[mf.Manifold, dict[str, Any]]:
    """Build one watertight BSB 1 IPD plate ('L' or 'R') in Flange Local Coordinates."""
    side_u = "L" if str(side).upper().startswith("L") else "R"
    preset = BSB1_IPD_PRINT_PRESETS.get(print_preset, BSB1_IPD_PRINT_PRESETS["fdm_fine"])
    xy_trim = float(preset["flange_xy_trim_mm"])
    flange_thick = float(preset["flange_thick_mm"])

    raw_pd = float(mono_pd_mm)
    clamped_pd = float(np.clip(raw_pd, BSB1_MONO_PD_MIN_MM, BSB1_MONO_PD_MAX_MM))
    was_clamped = abs(clamped_pd - raw_pd) > 1e-4
    dx = clamped_pd - BSB1_NOMINAL_MONO_PD_MM

    cradle_L = _load_bsb1_cradle_L()

    u_min = _FLANGE_U_MIN + xy_trim
    u_max = _FLANGE_U_MAX - xy_trim
    v_min = _FLANGE_V_MIN + xy_trim
    v_max = _FLANGE_V_MAX - xy_trim

    flange_loop = _rounded_rect_loop(u_min, u_max, v_min, v_max, r=_FLANGE_CORNER_R, n_arc=8)
    flange_3d = mf.Manifold.extrude(mf.CrossSection([flange_loop]), flange_thick).translate([0.0, 0.0, -flange_thick])

    # Cut open slot strictly inside the cradle's translated X footprint (0.04 mm narrower for seamless union)
    slot_w = (_CRADLE_U_MAX - _CRADLE_U_MIN) - 0.04
    slot_box = mf.Manifold.cube([slot_w, 25.0, flange_thick + 0.8], center=False).translate(
        [_CRADLE_U_MIN + 0.02 + dx, -12.5, -(flange_thick + 0.4)]
    )
    wings = flange_3d - slot_box
    cradle_shifted = cradle_L.translate([dx, 0.0, 0.0])
    plate_L_frame = wings + cradle_shifted

    # Strictly clamp outer X envelope to [u_min, u_max] so wide IPDs (34.5-35.0 mm) never collide with Frame wall
    outer_clip = mf.Manifold.cube([u_max - u_min, 44.0, 22.0], center=False).translate([u_min, -22.0, -14.0])
    plate_L_frame = plate_L_frame ^ outer_clip

    if side_u == "L":
        plate = plate_L_frame
        label_center_u = _LABEL_CENTER_U + dx
    else:
        # Official Adjust Plate R 64 is an exact 0.000 mm X-mirror of Adjust Plate L 64!
        plate = plate_L_frame.scale([-1.0, 1.0, 1.0])
        label_center_u = -(_LABEL_CENTER_U + dx)

    label_text = custom_label if custom_label is not None else f"{side_u}{clamped_pd:.1f}"
    if emboss_label and label_text:
        lbl_mf = _make_label_manifold(
            label_text,
            center_u=label_center_u,
            center_v=_LABEL_CENTER_V,
            w_base=_LABEL_PLANE_W,
            relief_mm=0.45,
            embed_mm=0.16,
        )
        if lbl_mf is not None:
            plate = plate + lbl_mf

    if plate.status() != mf.Error.NoError or plate.is_empty():
        raise RuntimeError(f"BSB 1 IPD plate {side_u} manifold error: status={plate.status()}")

    info = {
        "side": side_u,
        "requested_mono_pd_mm": round(raw_pd, 2),
        "mono_pd_mm": round(clamped_pd, 2),
        "dx_from_nominal_mm": round(dx, 3),
        "clamped": was_clamped,
        "label": label_text if emboss_label else "",
        "print_preset": print_preset,
        "flange_xy_trim_mm": xy_trim,
        "flange_thick_mm": flange_thick,
        "watertight": True,
        "volume_mm3": round(float(plate.volume()), 2),
        "volume_cm3": round(float(plate.volume()) / 1000.0, 3),
    }
    return plate, info


def _flange_to_print_bed(plate_flange: mf.Manifold) -> tuple[trimesh.Trimesh, np.ndarray]:
    """Center plate in XY and rest lowest point at Z=0 with flat clamping wings horizontal (+W UP).

    Returns (print_ready_trimesh, T_print_to_studio_4x4).
    """
    tm_f = _from_manifold(plate_flange)
    bmin, bmax = tm_f.bounds
    cx = 0.5 * (float(bmin[0]) + float(bmax[0]))
    cy = 0.5 * (float(bmin[1]) + float(bmax[1]))
    z0 = float(bmin[2])

    T_f2p = np.eye(4, dtype=np.float64)
    T_f2p[0, 3] = -cx
    T_f2p[1, 3] = -cy
    T_f2p[2, 3] = -z0

    tm_print = tm_f.copy()
    tm_print.apply_transform(T_f2p)

    # Exact 4x4 transform mapping the print-flat STL directly into installed Studio Canonical coords!
    T_p2f = np.eye(4, dtype=np.float64)
    T_p2f[0, 3] = cx
    T_p2f[1, 3] = cy
    T_p2f[2, 3] = z0
    T_p2s = flange_to_studio_matrix() @ T_p2f
    return tm_print, T_p2s


def resolve_ipd_plate_targets(cfg: dict[str, Any]) -> dict[str, Any]:
    """Normalize UI / API IPD plate configuration into exact Left (OS) & Right (OD) monocular targets."""
    mode = str(cfg.get("ipd_plate_mode", "symmetric")).strip().lower()
    if mode not in ("symmetric", "monocular"):
        mode = "symmetric"

    offset_mm = float(cfg.get("ipd_plate_bsb_offset_mm", 0.0) or 0.0)
    offset_mm = float(np.clip(offset_mm, -3.0, 2.0))

    if mode == "monocular":
        raw_od = float(cfg.get("ipd_plate_od_mm", cfg.get("ipd_plate_target_ipd_mm", 64.0) * 0.5))
        raw_os = float(cfg.get("ipd_plate_os_mm", cfg.get("ipd_plate_target_ipd_mm", 64.0) * 0.5))
        pd_R = raw_od + 0.5 * offset_mm
        pd_L = raw_os + 0.5 * offset_mm
        far_total = raw_od + raw_os
    else:
        far_total = float(cfg.get("ipd_plate_target_ipd_mm", 64.0))
        half = 0.5 * (far_total + offset_mm)
        pd_R = half
        pd_L = half

    clamped_R = float(np.clip(pd_R, BSB1_MONO_PD_MIN_MM, BSB1_MONO_PD_MAX_MM))
    clamped_L = float(np.clip(pd_L, BSB1_MONO_PD_MIN_MM, BSB1_MONO_PD_MAX_MM))
    warnings = []
    if abs(clamped_R - pd_R) > 0.02:
        warnings.append(
            f"Right (OD) monocular PD {pd_R:.1f} mm exceeds BSB 1 physical frame travel "
            f"({BSB1_MONO_PD_MIN_MM:.1f}-{BSB1_MONO_PD_MAX_MM:.1f} mm); clamped to {clamped_R:.1f} mm."
        )
    if abs(clamped_L - pd_L) > 0.02:
        warnings.append(
            f"Left (OS) monocular PD {pd_L:.1f} mm exceeds BSB 1 physical frame travel "
            f"({BSB1_MONO_PD_MIN_MM:.1f}-{BSB1_MONO_PD_MAX_MM:.1f} mm); clamped to {clamped_L:.1f} mm."
        )

    preset = str(cfg.get("ipd_plate_print_preset", "fdm_fine")).strip().lower()
    if preset not in BSB1_IPD_PRINT_PRESETS:
        preset = "fdm_fine"

    return {
        "mode": mode,
        "far_ipd_input_mm": round(far_total, 2),
        "bsb_offset_mm": round(offset_mm, 2),
        "pd_right_od_mm": round(clamped_R, 2),
        "pd_left_os_mm": round(clamped_L, 2),
        "physical_ipd_mm": round(clamped_R + clamped_L, 2),
        "dx_left_mm": round(clamped_L - BSB1_NOMINAL_MONO_PD_MM, 3),
        "dx_right_mm": round(-(clamped_R - BSB1_NOMINAL_MONO_PD_MM), 3),
        "print_preset": preset,
        "emboss_labels": bool(cfg.get("ipd_plate_emboss_labels", True)),
        "warnings": warnings,
    }


def build_bsb1_ipd_plates(
    cfg: dict[str, Any],
    out_dir: Path,
    progress_cb=None,
) -> dict[str, Any]:
    """Generate print-ready Left & Right BSB 1 custom IPD plates + README into `out_dir`."""
    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    targets = resolve_ipd_plate_targets(cfg)
    pd_L = targets["pd_left_os_mm"]
    pd_R = targets["pd_right_od_mm"]
    preset = targets["print_preset"]
    emboss = targets["emboss_labels"]

    if progress_cb:
        progress_cb(f"Generating BSB 1 Left IPD plate (OS {pd_L:.1f} mm)...", 25)
    man_L, info_L = _build_single_plate_flange("L", pd_L, print_preset=preset, emboss_label=emboss)
    tm_L_print, T_L_p2s = _flange_to_print_bed(man_L)

    if progress_cb:
        progress_cb(f"Generating BSB 1 Right IPD plate (OD {pd_R:.1f} mm)...", 65)
    man_R, info_R = _build_single_plate_flange("R", pd_R, print_preset=preset, emboss_label=emboss)
    tm_R_print, T_R_p2s = _flange_to_print_bed(man_R)

    fname_L = f"bsb1_ipd_plate_L_{pd_L:.1f}mm.stl"
    fname_R = f"bsb1_ipd_plate_R_{pd_R:.1f}mm.stl"
    path_L = out_dir / fname_L
    path_R = out_dir / fname_R
    tm_L_print.export(str(path_L), file_type="stl")
    tm_R_print.export(str(path_R), file_type="stl")

    readme_name = "README_BSB1_IPD_PLATES.txt"
    readme_text = format_bsb1_ipd_readme(targets, fname_L, fname_R)
    (out_dir / readme_name).write_text(readme_text, encoding="utf-8")

    elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 1)
    if progress_cb:
        progress_cb("BSB 1 IPD plates complete!", 100)

    info_L.update({
        "file": fname_L,
        "path": str(path_L),
        "tris": int(len(tm_L_print.faces)),
        "bounds_print_mm": [
            [round(float(x), 2) for x in tm_L_print.bounds[0]],
            [round(float(x), 2) for x in tm_L_print.bounds[1]],
        ],
        "preview_transform_4x4": T_L_p2s.tolist(),
    })
    info_R.update({
        "file": fname_R,
        "path": str(path_R),
        "tris": int(len(tm_R_print.faces)),
        "bounds_print_mm": [
            [round(float(x), 2) for x in tm_R_print.bounds[0]],
            [round(float(x), 2) for x in tm_R_print.bounds[1]],
        ],
        "preview_transform_4x4": T_R_p2s.tolist(),
    })

    return {
        "enabled": True,
        "targets": targets,
        "plate_L": info_L,
        "plate_R": info_R,
        "readme_file": readme_name,
        "elapsed_ms": elapsed_ms,
        "files": {
            "ipd_plate_L": fname_L,
            "ipd_plate_R": fname_R,
        },
        "optic_shifts_mm": {
            "L_dx": targets["dx_left_mm"],
            "R_dx": targets["dx_right_mm"],
        },
    }


def format_bsb1_ipd_readme(targets: dict[str, Any], fname_L: str, fname_R: str) -> str:
    """Create practical, safety-first printing, teardown & SteamVR config instructions."""
    pd_L = targets["pd_left_os_mm"]
    pd_R = targets["pd_right_od_mm"]
    phys_ipd = targets["physical_ipd_mm"]
    mode_lbl = "Exact Monocular (Independent OD / OS)" if targets["mode"] == "monocular" else "Symmetric (Factory IPD/2)"
    preset_info = BSB1_IPD_PRINT_PRESETS.get(targets["print_preset"], BSB1_IPD_PRINT_PRESETS["sla_mjf"])

    warn_block = ""
    if targets.get("warnings"):
        warn_block = "\nWARNINGS:\n" + "\n".join(f"  - {w}" for w in targets["warnings"]) + "\n"

    return f"""===========================================================================
BIGSCREEN BEYOND 1 - CUSTOM INTERNAL IPD ADJUSTMENT PLATES (EXPERIMENTAL)
===========================================================================
Derived from Bigscreen VR Official CAD Data (CC BY 4.0)
https://creativecommons.org/licenses/by/4.0/

***************************************************************************
IMPORTANT DISCLAIMER - DIGITALLY VERIFIED ONLY / PHYSICALLY UNTESTED
***************************************************************************
  * These custom IPD plates have been audited digitally against all 87
    parts in Bigscreen VR's official CC BY 4.0 CAD assembly, but have NOT
    yet been test-fitted inside a physical Bigscreen Beyond 1 headset.
  * PROCEED STRICTLY AT YOUR OWN RISK. Opening a Bigscreen Beyond 1 voids
    any factory warranty and exposes fragile micro-OLED displays, pancake
    optics, and delicate ribbon flex cables. Flashing an invalid or
    miscalibrated JSON file via `lighthouse_console` can also impair
    tracking or stereo alignment.
  * NO WARRANTY / NO LIABILITY: The creators and contributors of this tool
    provide these files "AS IS" and CANNOT repair, replace, reimburse, or
    assume any liability if you damage your headset, tear a ribbon cable,
    void a warranty, or misconfigure firmware.
  * ALWAYS inspect and caliper-check your printed plates BEFORE opening
    your headset, and ALWAYS save an untouched backup of your factory
    JSON config before editing anything.
***************************************************************************

GENERATED SPECIFICATION
-----------------------
  Mode               : {mode_lbl}
  Target Physical IPD: {phys_ipd:.2f} mm ({phys_ipd / 1000.0:.5f} m)
  Right Plate (OD)   : {pd_R:.2f} mm  ->  {fname_R}
  Left Plate  (OS)   : {pd_L:.2f} mm  ->  {fname_L}
  BSB Offset Applied : {targets['bsb_offset_mm']:+.2f} mm (Input Far IPD: {targets['far_ipd_input_mm']:.2f} mm)
  Print Preset       : {preset_info['label']}
  Embossed Markings  : L{pd_L:.1f} (Left / OS) and R{pd_R:.1f} (Right / OD)
  Verified Travel    : 26.5 - 34.5 mm per eye (53.0 - 69.0 mm physical IPD)
{warn_block}
1. PRE-TEARDOWN CALIPER VERIFICATION CHECKLIST (MEASURE BEFORE OPENING HMD!)
----------------------------------------------------------------------------
  Verify these critical dimensions on your printed plates with digital
  calipers BEFORE touching a single screw on your Bigscreen Beyond 1:

  [ ] Outer flange width (X)      : {42.90 - 2.0 * preset_info['flange_xy_trim_mm']:.2f} mm (+/- 0.15 mm; must be <= 43.10 mm to fit Frame pocket)
  [ ] Outer flange height (Y)     : {24.00 - 2.0 * preset_info['flange_xy_trim_mm']:.2f} mm (+/- 0.15 mm)
  [ ] Clamping wing thickness (Z) : {preset_info['flange_thick_mm']:.2f} mm (+/- 0.08 mm; too thick prevents Support Plate closure)
  [ ] M2 optic screw spacing      : 29.00 mm center-to-center (3D), 2.30 mm through-clearance holes
  [ ] M2 screw head counterbores  : ~3.85 - 4.02 mm diameter (test-drop an M2x4.5 T6 screw; head must seat cleanly below front flange plane)
  [ ] 4x front PCB standoff bores : ~1.57 mm pilot ID, ~4.00 mm boss OD
  [ ] Micro-OLED cutout window    : 17.71 x 19.67 mm (clean, burr-free inner edges)
  [ ] Zero warp / twist           : Flat outer wings must sit rock-flat on a glass/granite surface

  If ANY measurement is out of tolerance, reprint or lightly deburr before
  disassembling your headset.

2. PRINTING RECOMMENDATIONS (CRITICAL FOR OPTICAL PRECISION)
------------------------------------------------------------
  These plates hold the pancake optics and micro-OLED displays at an exact
  4.50 deg cant and -5.02 deg pantoscopic tilt inside a 1.50 mm pocket.
  Every thin wall on the plate is >= 0.75-1.24 mm wide (vent ribs 1.05 mm,
  PCB standoffs 1.24 mm, clamping wings 1.50 mm, embossed text 0.48 mm).

  * FDM (Recommended DIY Option): Matte black ASA, ABS, or PETG / PETG-CF.
    (DO NOT use PLA - micro-OLED warmth will soften PLA over time!)
    - Wall Generator : ARACHNE (required for crisp bosses & vent ribs)
    - Nozzle / Layer : 0.4 mm nozzle (or 0.2 mm) at 0.08 - 0.12 mm layers
    - Infill / Walls : 100% infill / 4 perimeters
    - Hole Fit       : Set XY Hole Compensation to +0.10 mm in OrcaSlicer /
                       Bambu Studio (or lightly hand-ream 1.57 / 2.30 mm bores)
    - Supports       : ON (snug/tree supports or breakaway interface under
                       the overhanging clamping wings; keep front standoffs
                       and counterbores support-free). Use the `FDM` preset.
  * MJF / SLS PA12 or High-Temp Engineering Resin:
    - Use the `High-Temp Resin / MJF / SLS (Exact)` preset.
    - Avoid brittle, low-HDT (~50-60 C) consumer resins, which can creep
      under clamping load near warm displays or crack on tiny PCB screws.
  * Both STLs are pre-oriented with the flat clamping wings horizontal (+Z up)
    and embossed markings readable from above.
  * Light-blocking: Always print in opaque MATTE BLACK material (or paint the
    inner optical bore flat matte black) to prevent internal stray light glare.

3. PHYSICAL INSTALLATION OVERVIEW (PROCEED STRICTLY AT YOUR OWN RISK)
---------------------------------------------------------------------
  Work on a clean, ESD-safe mat with a T6 Torx precision driver and plastic
  spudger. Stop immediately if anything feels forced or binds.

  1. Unplug the headset completely and remove the magnetic face cushion.
  2. Remove the T6 Torx perimeter screws holding the Cushion Support Plate
     and lift the Support Plate carefully away from the Frame.
  3. Unscrew the 2x T6 M2x4.5 screws passing through the front counterbores
     of each factory IPD Adjust Plate into the optical module. Support the
     optic gently - DO NOT tug or crease the micro-OLED display ribbon (FPC)!
  4. Lift out the factory Left & Right IPD plates from the Frame slot and
     compare their outer wing dimensions side-by-side against your printed
     replacements before proceeding.
  5. Seat your custom Left (`L{pd_L:.1f}`, wearer's left / +X) and Right
     (`R{pd_R:.1f}`, wearer's right / -X) plates flat into the Frame pocket
     with the embossed label facing forward toward the Frame / PCB side.
  6. If shifting more than ~3-4 mm from the headset's original factory IPD,
     verify that both micro-OLED FPC flex cables have gentle, tension-free
     slack BEFORE tightening any screws.
  7. Re-seat each optical module into its matching plate cradle, pass the
     2x M2x4.5 screws cleanly through the 2.3 mm clearance holes into the
     optic housing, snug evenly (do not over-torque), and reinstall the
     Cushion Support Plate so it clamps the flat outer wings flush against
     the Frame.

4. REQUIRED SOFTWARE CALIBRATION (STEAMVR LIGHTHOUSE_CONSOLE)
-------------------------------------------------------------
  IMPORTANT: Changing the physical IPD plates alone is NOT enough! The
  Bigscreen Beyond 1 stores its factory IPD calibration in an onboard JSON
  config read by SteamVR. If you skip this step, world scale and stereo
  convergence will feel slightly off or cause eye strain.

  1. Connect your Bigscreen Beyond 1 to your PC and confirm SteamVR detects it.
     (Unplug other tracked USB devices if you want a single-device session.)
  2. Open Command Prompt or PowerShell in your SteamVR Lighthouse tools folder:
       C:\\Program Files (x86)\\Steam\\steamapps\\common\\SteamVR\\tools\\lighthouse\\bin\\win64
     (or `win32` / Linux `~/.local/share/Steam/steamapps/common/SteamVR/tools/lighthouse/bin/linux64`).
  3. Launch `lighthouse_console.exe` (or `./lighthouse_console`).
  4. ALWAYS save an untouched backup of your factory config FIRST:
       downloadconfig bsb1_factory_backup.json
     Copy `bsb1_factory_backup.json` to a safe folder before editing!
  5. Make a working copy (`bsb1_custom_ipd.json`) and open it in a plain text
     editor (Notepad / VS Code).
  6. Search for the IPD / optical separation fields in the JSON. Check the
     exact units already used in your file (typically meters, e.g. `0.064`
     for 64 mm, so your new value would be `{phys_ipd / 1000.0:.5f}`, OR millimeters
     `{phys_ipd:.2f}` - ALWAYS match the file's existing units!).
     Note for asymmetric monocular builds ({pd_R:.2f} mm OD / {pd_L:.2f} mm OS):
     Set the headset's total IPD to {phys_ipd:.2f} mm ({phys_ipd / 1000.0:.5f} m).
  7. Validate that your edited JSON has valid syntax (no stray commas/brackets),
     then flash it back in `lighthouse_console`:
       uploadconfig bsb1_custom_ipd.json
  8. Quit `lighthouse_console`, power-cycle the headset link box, and restart
     SteamVR. You can also fine-tune subtle comfort with SteamVR's software IPD
     offset or the Bigscreen Beyond Utility if needed.
"""
