#!/usr/bin/env python3
"""Assemble the 100% static GitHub Pages bundle for Third Eye VR Suite (TEVRS).

Usage:
    python3 generator/build_gh_pages.py --out-dir _site
    python3 -m http.server -d _site 8080

Every file in `_site/` is pure static HTML/JS/CSS/Python/STL - zero backend server
required. Runs 100% locally in the user's browser via Pyodide + manifold-3d WASM.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import zipfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
GEN_ROOT = REPO_ROOT / "generator"

PY_MODULES = [
    "__init__.py",
    "headsets.py",
    "mesh_ops.py",
    "conformal_engine.py",
    "steam_frame_v2.py",
    "engine.py",
    "bsb_engine.py",
    "bsb_ipd_plates.py",
    "face_fusion.py",
    "verify.py",
    "webcam_reconstruct.py",
]

STATIC_FILES = [
    "styles.css",
    "viewer3d.js",
    "bvh_raycaster.js",
    "api_client.js",
    "pyodide_worker.js",
    "manifold_pyodide.py",
    "webcam_scanner.js",
    "third_eye_solver.js",
    "app.js",
    "tevrs_banner.png",
    "tevrs_loading_logo.png",
    "favicon.png",
    "third_eye_tool_icon.svg",
]


def _copy(src: Path, dst: Path) -> None:
    if not src.exists():
        raise FileNotFoundError(f"Required site asset missing: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)


def build_static_site(out_dir: Path) -> dict:
    out_dir = Path(out_dir).resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Entry HTML + .nojekyll
    _copy(GEN_ROOT / "static" / "index.html", out_dir / "index.html")
    (out_dir / ".nojekyll").write_text("", encoding="utf-8")

    # 2. Frontend JS/CSS + Pyodide manifold shim
    for fn in STATIC_FILES:
        _copy(GEN_ROOT / "static" / fn, out_dir / "static" / fn)

    # Manifest of files to mount inside Pyodide's /app/... virtual FS
    mount_files: list[dict[str, str]] = [
        {"src": "static/manifold_pyodide.py", "dst": "generator/static/manifold_pyodide.py"},
    ]

    # 3. Python CAD engine modules
    for fn in PY_MODULES:
        _copy(GEN_ROOT / fn, out_dir / "py" / "generator" / fn)
        mount_files.append({"src": f"py/generator/{fn}", "dst": f"generator/{fn}"})

    # 4. Vendored Valve CAD assets (headset preview served to WebGL only; CAD meshes mounted into Pyodide)
    valve_src = GEN_ROOT / "assets" / "valve_cad"
    # Pre-bake canonical SG08 station grids (.npz) if missing so WASM & local first-builds skip 6-20s of slicing!
    sg08_cache = valve_src / "sg08_stations_cache.npz"
    if not sg08_cache.exists():
        try:
            import sys
            if str(REPO_ROOT) not in sys.path:
                sys.path.insert(0, str(REPO_ROOT))
            from generator.engine import bake_sg08_station_cache
            bake_sg08_station_cache(sg08_cache)
        except Exception as exc:
            print(f"Note: skipped SG08 station cache bake ({exc})")

    for p in sorted(valve_src.rglob("*")):
        if not p.is_file():
            continue
        rel = p.relative_to(valve_src).as_posix()
        _copy(p, out_dir / "assets" / "valve_cad" / rel)
        if rel not in ("steam_frame_headset_preview.stl", "steam_frame_headset_preview.ply", "head_strap/NG__01.stl", "head_strap/NG__02.stl") and not rel.endswith("_preview.ply"):
            mount_files.append({
                "src": f"assets/valve_cad/{rel}",
                "dst": f"generator/assets/valve_cad/{rel}",
            })

    # 4b. Auto-discover lazy-loaded released/experimental headset CAD packs under `generator/assets/*_cad/`
    #     Skip unreleased/unverified coming-soon packs (Quest, Pico, Index) from the v2.5 static bundle.
    skip_unreleased_packs = {"index_cad", "quest1_cad", "quest2_cad", "quest3_cad", "pico4_cad", "pico_neo3_cad"}
    skip_unused_pack_files = {"quest3_headset_preview.stl", "valve_index_headset_preview.stl", "index_gasket_preview.ply"}
    headset_packs: dict[str, list[dict[str, str]]] = {}
    assets_dir = GEN_ROOT / "assets"
    for pack_dir in sorted(assets_dir.glob("*_cad")):
        if not pack_dir.is_dir() or pack_dir.name == "valve_cad" or pack_dir.name in skip_unreleased_packs:
            continue
        pack_name = pack_dir.name
        pack_items: list[dict[str, str]] = []
        for p in sorted(pack_dir.rglob("*")):
            if not p.is_file():
                continue
            rel = p.relative_to(pack_dir).as_posix()
            if rel.endswith(".step") or rel in skip_unused_pack_files:
                continue
            _copy(p, out_dir / "assets" / pack_name / rel)
            if not rel.endswith("_preview.stl") and not rel.endswith("_R.stl") and not rel.endswith(".ply") and rel != "ATTRIBUTION.txt":
                pack_items.append({
                    "src": f"assets/{pack_name}/{rel}",
                    "dst": f"generator/assets/{pack_name}/{rel}",
                })
        if pack_items:
            headset_packs[pack_name] = pack_items

    import sys as _sys
    if str(REPO_ROOT) not in _sys.path:
        _sys.path.insert(0, str(REPO_ROOT))
    from generator.headsets import headset_pack_map
    pack_map = headset_pack_map()

    # 5. Lazy-loaded parametric face basis (Google GNM v4) and self-hosted MediaPipe models
    webcam_files: list[dict[str, str]] = []
    wc_src_dir = GEN_ROOT / "assets" / "webcam_scanner"
    if wc_src_dir.exists():
        skip_legacy = {"ict_face_basis.npz", "ICT_FACEKIT_LICENSE.txt", "ICT_FACEKIT_CREDITS.md", "flame_face_basis.npz", "FLAME2023_OPEN_LICENSE.txt"}
        basis_models = {
            "gnm_face_basis.npz": "gnm",
        }
        for p in sorted(wc_src_dir.iterdir()):
            if not p.is_file() or p.name in skip_legacy:
                continue
            _copy(p, out_dir / "assets" / "webcam_scanner" / p.name)
            if p.name in basis_models:
                webcam_files.append({
                    "model": basis_models[p.name],
                    "src": f"assets/webcam_scanner/{p.name}",
                    "dst": f"generator/assets/webcam_scanner/{p.name}",
                })

    # 7. Bundle pure-Python `trimesh` package into a single compressed zip (~580 KB)
    #    so Pyodide never depends on micropip or PyPI at runtime!
    import importlib.util as _importlib_util
    _tm_spec = _importlib_util.find_spec("trimesh")
    if _tm_spec is None or not _tm_spec.submodule_search_locations:
        raise RuntimeError("Pure-Python 'trimesh' package must be installed to bundle trimesh_pkg.zip")
    tm_root = Path(next(iter(_tm_spec.submodule_search_locations))).resolve()
    tm_zip = out_dir / "assets" / "trimesh_pkg.zip"
    tm_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(tm_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for p in sorted(tm_root.rglob("*")):
            if not p.is_file() or "__pycache__" in p.parts or p.suffix in (".pyc", ".pyo"):
                continue
            zf.write(p, arcname="trimesh/" + p.relative_to(tm_root).as_posix())
    mount_files.append({"src": "assets/trimesh_pkg.zip", "dst": "trimesh_pkg.zip"})

    # Compute content hash over all Python, JS & CSS files so returning visitors NEVER get stale caches!
    h = hashlib.sha256()
    for item in mount_files:
        if item["src"].endswith(".py"):
            h.update((out_dir / item["src"]).read_bytes())
    for fn in STATIC_FILES:
        h.update((out_dir / "static" / fn).read_bytes())
    for item in webcam_files:
        h.update((out_dir / item["src"]).read_bytes())
    build_id = h.hexdigest()[:12]

    # Stamp ?v=<build_id> into built index.html & static ES modules (replacing any existing ?v=... tag!)
    import re as _re
    idx_path = out_dir / "index.html"
    idx_txt = idx_path.read_text(encoding="utf-8")
    for asset_name in ("styles.css", "app.js", "favicon.png", "tevrs_banner.png", "tevrs_loading_logo.png", "third_eye_tool_icon.svg"):
        idx_txt = _re.sub(
            rf'\./static/{_re.escape(asset_name)}(\?v=[^"]*)?',
            f'./static/{asset_name}?v={build_id}',
            idx_txt,
        )
    idx_path.write_text(idx_txt, encoding="utf-8")

    app_js_path = out_dir / "static" / "app.js"
    app_js_txt = app_js_path.read_text(encoding="utf-8")
    for mod_name in ("viewer3d.js", "api_client.js", "webcam_scanner.js"):
        app_js_txt = _re.sub(
            rf'\./{_re.escape(mod_name)}(\?v=[^"]*)?',
            f'./{mod_name}?v={build_id}',
            app_js_txt,
        )
    app_js_path.write_text(app_js_txt, encoding="utf-8")

    wc_js_path = out_dir / "static" / "webcam_scanner.js"
    wc_js_txt = wc_js_path.read_text(encoding="utf-8")
    wc_js_txt = _re.sub(r'\./third_eye_solver\.js(\?v=[^"]*)?', f'./third_eye_solver.js?v={build_id}', wc_js_txt)
    wc_js_path.write_text(wc_js_txt, encoding="utf-8")

    api_js_path = out_dir / "static" / "api_client.js"
    api_js_txt = api_js_path.read_text(encoding="utf-8")
    api_js_txt = _re.sub(r'\./pyodide_worker\.js(\?v=[^"]*)?', f'./pyodide_worker.js?v={build_id}', api_js_txt)
    api_js_path.write_text(api_js_txt, encoding="utf-8")

    worker_js_path = out_dir / "static" / "pyodide_worker.js"
    worker_js_txt = worker_js_path.read_text(encoding="utf-8")
    worker_js_txt = _re.sub(r'\./bvh_raycaster\.js(\?v=[^"]*)?', f'./bvh_raycaster.js?v={build_id}', worker_js_txt)
    worker_js_path.write_text(worker_js_txt, encoding="utf-8")

    # Root-scoped Service Worker stamped with build_id for instant repeat GitHub Pages loads
    sw_src = GEN_ROOT / "static" / "sw.js"
    if sw_src.exists():
        sw_txt = sw_src.read_text(encoding="utf-8").replace("__BUILD_ID__", build_id)
        (out_dir / "sw.js").write_text(sw_txt, encoding="utf-8")

    manifest = {
        "schema": 4,
        "build_id": build_id,
        "files": mount_files,
        "lazy_files": [],
        "headset_packs": headset_packs,
        "headset_pack_map": pack_map,
        "webcam_files": webcam_files,
    }
    (out_dir / "web_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    total_bytes = sum(p.stat().st_size for p in out_dir.rglob("*") if p.is_file())
    summary = {
        "out_dir": str(out_dir),
        "total_files": sum(1 for p in out_dir.rglob("*") if p.is_file()),
        "mounted_worker_files": len(mount_files),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
    }
    print(json.dumps(summary, indent=2))
    return summary


def main():
    parser = argparse.ArgumentParser(description="Build static GitHub Pages site for Third Eye VR Suite (TEVRS)")
    parser.add_argument("--out-dir", type=Path, default=REPO_ROOT / "_site")
    args = parser.parse_args()
    build_static_site(args.out_dir)


if __name__ == "__main__":
    main()
