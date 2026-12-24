#!/usr/bin/env python3
"""Official Valve Index CAD Preview & Reference Metadata Extractor.

Extracts a clean, lightweight Studio-Canonical-Frame WebGL preview STL and
reference metadata JSON from Valve's official `ValveSoftware/IndexHardware`
STEP release (`index_hmd_assembly.stp` and `index_hmd_facegasket.stp`) into
`generator/assets/index_cad/`.

Studio Canonical Coordinate Frame (matching Valve Steam Frame & viewer3d.js):
  +X : wearer's left  (= +X in Valve Index native STEP; Frunk USB-A bay at +X)
  +Y : up             (= +Y in Valve Index native STEP; brow at +Y, nose at -Y)
  +Z : forward into headset (= +Z in Valve Index native STEP; visor at +Z, face at -Z)

Source & License:
  Derived from Valve Corporation's official IndexHardware CAD release
  (https://github.com/ValveSoftware/IndexHardware).
  Copyright 2019 Valve Corporation.
  Licensed under Creative Commons Attribution-NonCommercial-ShareAlike 4.0
  International (CC BY-NC-SA 4.0): https://creativecommons.org/licenses/by-nc-sa/4.0/

Usage:
  .venv/bin/python generator/extract_index_cad.py \
    --assembly-step /path/to/index_hmd_assembly.stp \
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
import trimesh

# Valve Index native STEP coordinates already match Studio Canonical Orientation:
#   +X wearer's left, +Y up, +Z forward toward front visor, origin near optical center.
R_INDEX_TO_STUDIO = np.eye(3, dtype=np.float64)
T_INDEX_TO_STUDIO = np.zeros(3, dtype=np.float64)

ATTRIBUTION_TEXT = (
    "Valve Index Reference CAD Preview Assets\n"
    "Derived from official Valve Index Hardware CAD published by Valve Corporation:\n"
    "https://github.com/ValveSoftware/IndexHardware\n"
    "\n"
    "Copyright 2019 Valve Corporation.\n"
    "License: Creative Commons Attribution-NonCommercial-ShareAlike 4.0 International (CC BY-NC-SA 4.0)\n"
    "https://creativecommons.org/licenses/by-nc-sa/4.0/\n"
    "\n"
    "Modifications made for web preview:\n"
    "- Tessellated official STEP assembly (visor, visor magnets, frunk main housing,\n"
    "  and magnetic face gasket frame with 4x stepped mounting magnets) and applied\n"
    "  quadric mesh decimation to produce a lightweight binary STL for interactive WebGL viewing.\n"
    "- Coordinate frame verified in Studio Canonical orientation (+X left, +Y up, +Z forward).\n"
    "\n"
    "Disclaimer & Notice:\n"
    "This derived preview mesh is shared under CC BY-NC-SA 4.0 for NonCommercial use only.\n"
    "Provided as-is without warranties of any kind. Not affiliated with or endorsed by Valve Corporation.\n"
)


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


def _shape_to_trimesh(shape, tol: float = 0.15, ang_tol: float = 0.30) -> trimesh.Trimesh:
    with tempfile.NamedTemporaryFile(suffix=".stl", delete=False) as tf:
        tmp = tf.name
    try:
        b3d.export_stl(shape, tmp, tolerance=tol, angular_tolerance=ang_tol)
        return trimesh.load(tmp, force="mesh")
    finally:
        if os.path.exists(tmp):
            os.unlink(tmp)


def _to_studio(m: trimesh.Trimesh) -> trimesh.Trimesh:
    m2 = m.copy()
    v = np.asarray(m2.vertices, dtype=np.float64)
    m2.vertices = (v @ R_INDEX_TO_STUDIO.T) + T_INDEX_TO_STUDIO
    return m2


def _decimate_quadric(m: trimesh.Trimesh, target_tris: int) -> trimesh.Trimesh:
    if len(m.faces) <= target_tris:
        return m
    import open3d as o3d

    om = o3d.geometry.TriangleMesh(
        o3d.utility.Vector3dVector(np.asarray(m.vertices, dtype=np.float64)),
        o3d.utility.Vector3iVector(np.asarray(m.faces, dtype=np.int32)),
    )
    om.merge_close_vertices(1e-4)
    om = om.simplify_quadric_decimation(target_number_of_triangles=int(target_tris))
    om.remove_degenerate_triangles()
    om.remove_duplicated_triangles()
    om.remove_unreferenced_vertices()
    return trimesh.Trimesh(
        vertices=np.asarray(om.vertices, dtype=np.float64),
        faces=np.asarray(om.triangles, dtype=np.int64),
        process=False,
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


def _inspect_facegasket_step(step_path: Path) -> dict:
    """Extract magnet seat coordinates & gasket frame bounds from index_hmd_facegasket.stp."""
    asm = b3d.import_step(str(step_path))
    leaves = _collect_leaves(asm)
    magnets = []
    frame_bounds = None

    for full, lbl, node in leaves:
        ws = node.located(node.global_location)
        m = _to_studio(_shape_to_trimesh(ws, tol=0.10, ang_tol=0.25))
        bmin, bmax = m.bounds[0], m.bounds[1]
        if "MAGNET" in lbl.upper():
            cx, cy, cz = (0.5 * (bmin + bmax)).tolist()
            ext = (bmax - bmin).tolist()
            side_y = "top" if cy >= 0 else "bot"
            side_x = "L" if cx >= 0 else "R"
            # Check stepped cylinder profile along Z (rear flange vs front tip)
            v = np.asarray(m.vertices, dtype=np.float64)
            z_mid = 0.5 * (bmin[2] + bmax[2])
            r_all = np.hypot(v[:, 0] - cx, v[:, 1] - cy)
            r_front = float(np.max(r_all[v[:, 2] >= z_mid])) if np.any(v[:, 2] >= z_mid) else 0.0
            r_rear = float(np.max(r_all[v[:, 2] < z_mid])) if np.any(v[:, 2] < z_mid) else 0.0
            magnets.append({
                "id": f"{side_y}_{side_x}",
                "label": lbl,
                "x": round(float(cx), 2),
                "y": round(float(cy), 2),
                "z_center": round(float(cz), 2),
                "z_rear": round(float(bmin[2]), 2),
                "z_front": round(float(bmax[2]), 2),
                "dia_mm": round(float(0.5 * (ext[0] + ext[1])), 2),
                "dia_front_mm": round(2.0 * r_front, 2),
                "dia_rear_mm": round(2.0 * r_rear, 2),
                "length_mm": round(float(ext[2]), 2),
            })
        elif "FRAME" in lbl.upper() or "GASKET" in lbl.upper():
            frame_bounds = {
                "bounds_min": [round(float(x), 2) for x in bmin],
                "bounds_max": [round(float(x), 2) for x in bmax],
            }

    magnets.sort(key=lambda d: (0 if d["y"] >= 0 else 1, -d["x"]))
    return {
        "source_step": step_path.name,
        "mount_type": "4x_stepped_magnetic_posts",
        "magnets": magnets,
        "frame_bounds": frame_bounds,
        "notes": [
            "Valve Index face gasket attaches via 4x stepped N52 cylindrical magnetic posts (2 top brow, 2 lower cheek).",
            "Official IndexHardware STEP assembly contains front visor, frunk bay, and magnetic face gasket frame (middle HMD optical body is not included in Valve's public STEP release).",
            "Top magnets sit at X=+/-23.0 mm, Y=+38.0 mm (Z_front=+22.42 mm); bottom magnets sit at X=+/-44.0 mm, Y=-40.5 mm (Z_front=+14.42 mm).",
        ],
    }


def main():
    parser = argparse.ArgumentParser(
        description="Extract Valve Index preview STL & metadata in Studio Canonical Frame"
    )
    parser.add_argument("--assembly-step", type=Path, required=True, help="Path to index_hmd_assembly.stp")
    parser.add_argument("--facegasket-step", type=Path, default=None, help="Optional path to index_hmd_facegasket.stp")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "assets" / "index_cad")
    parser.add_argument("--target-tris", type=int, default=18000, help="Target total preview triangle count")
    args = parser.parse_args()

    out_dir = args.out.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    print("1/3 Loading official Valve Index HMD assembly STEP...")
    asm = b3d.import_step(str(args.assembly_step))
    leaves = _collect_leaves(asm)

    visor_parts = []
    frunk_parts = []
    gasket_parts = []
    part_stats = {}

    for full, lbl, node in leaves:
        ws = node.located(node.global_location)
        if lbl == "INDEX_HMD_FRUNK":
            # Keep only the main frunk housing solid (skip tiny ~0.3 mm3 embedded sensor diode dots)
            solids = [s for s in ws.solids() if s.volume > 50.0]
            if not solids:
                solids = list(ws.solids())
            for s in solids:
                frunk_parts.append(_to_studio(_shape_to_trimesh(s, tol=0.25, ang_tol=0.35)))
        elif lbl in ("INDEX_VISOR", "MAGNET_VISOR"):
            tol = 0.15 if lbl == "INDEX_VISOR" else 0.25
            visor_parts.append(_to_studio(_shape_to_trimesh(ws, tol=tol, ang_tol=0.30)))
        elif lbl in ("FRAME_GASKET_FACE", "MAGNET_FG_FRAME_STEPPED"):
            tol = 0.15 if lbl == "FRAME_GASKET_FACE" else 0.25
            gasket_parts.append(_to_studio(_shape_to_trimesh(ws, tol=tol, ang_tol=0.30)))

    if not visor_parts or not frunk_parts or not gasket_parts:
        raise RuntimeError("Expected INDEX_VISOR, INDEX_HMD_FRUNK, and FRAME_GASKET_FACE in assembly STEP.")

    # Allocate balanced per-subassembly triangle budgets so smooth visor & gasket silhouettes stay crisp
    t_total = max(8000, int(args.target_tris))
    t_visor = int(round(t_total * 0.24))
    t_frunk = int(round(t_total * 0.30))
    t_gasket = t_total - t_visor - t_frunk

    print("2/3 Decimating subassemblies into clean WebGL preview mesh...")
    m_visor = _decimate_quadric(trimesh.util.concatenate(visor_parts), t_visor)
    m_frunk = _decimate_quadric(trimesh.util.concatenate(frunk_parts), t_frunk)
    m_gasket = _decimate_quadric(trimesh.util.concatenate(gasket_parts), t_gasket)

    part_stats["visor_asm"] = {"tris": int(len(m_visor.faces)), "bounds_min": np.round(m_visor.bounds[0], 2).tolist(), "bounds_max": np.round(m_visor.bounds[1], 2).tolist()}
    part_stats["frunk_main"] = {"tris": int(len(m_frunk.faces)), "bounds_min": np.round(m_frunk.bounds[0], 2).tolist(), "bounds_max": np.round(m_frunk.bounds[1], 2).tolist()}
    part_stats["face_gasket_asm"] = {"tris": int(len(m_gasket.faces)), "bounds_min": np.round(m_gasket.bounds[0], 2).tolist(), "bounds_max": np.round(m_gasket.bounds[1], 2).tolist()}

    preview = trimesh.util.concatenate([m_visor, m_frunk, m_gasket])
    preview_meta = _export_clean_stl(preview, out_dir / "valve_index_headset_preview.stl")
    print(f"    exported {preview_meta['file']}: {preview_meta['tris']:,} tris ({preview_meta['kb']:.1f} KB)")

    gasket_meta = None
    if args.facegasket_step and args.facegasket_step.exists():
        print("3/3 Extracting face gasket & magnet seat metadata from index_hmd_facegasket.stp...")
        gasket_meta = _inspect_facegasket_step(args.facegasket_step)
    else:
        print("3/3 Skipping separate facegasket STEP inspection (not supplied).")

    (out_dir / "ATTRIBUTION.txt").write_text(ATTRIBUTION_TEXT, encoding="utf-8")

    T_4x4 = np.eye(4, dtype=np.float64)
    T_4x4[:3, :3] = R_INDEX_TO_STUDIO
    T_4x4[:3, 3] = T_INDEX_TO_STUDIO

    spec = {
        "schema": 1,
        "headset": "valve_index",
        "source": "ValveSoftware/IndexHardware (https://github.com/ValveSoftware/IndexHardware)",
        "copyright": "Copyright 2019 Valve Corporation",
        "license": "CC BY-NC-SA 4.0",
        "license_url": "https://creativecommons.org/licenses/by-nc-sa/4.0/",
        "coordinate_frame": "Studio Canonical (+X Left, +Y Up, +Z Forward into headset)",
        "transform_native_to_studio_4x4": T_4x4.tolist(),
        "assembly_composition": [
            "INDEX_VISOR + 4x MAGNET_VISOR",
            "INDEX_HMD_FRUNK (main housing solid, >50 mm3)",
            "FRAME_GASKET_FACE + 4x MAGNET_FG_FRAME_STEPPED (kept because Valve's public IndexHardware STEP omits the middle optical body)",
        ],
        "preview": preview_meta,
        "subassemblies": part_stats,
        "face_gasket": gasket_meta,
    }
    (out_dir / "index_cad_spec.json").write_text(json.dumps(spec, indent=2) + "\n", encoding="utf-8")
    print("\n=== VALVE INDEX EXTRACTION COMPLETE ===")
    print(json.dumps(preview_meta, indent=2))


if __name__ == "__main__":
    main()
