"""Unified Closed-Loop Conformal Parametric CAD Engine (Multi-Headset V2).

Generates glass-smooth, boundary-conforming, watertight, 1-shell, factory-accurate custom
facial interfaces, face-adaptive wide-forehead rigid carriers, soft cushions, closed-loop
2-part silicone cast molds, and PLA fit-check rings for ANY closed-loop VR headset declared
in `generator/headsets.py` (`engine == "conformal_closed_loop"`):
  - Bigscreen Beyond 1, Beyond 2, Beyond 2e (6x magnetic)
  - Valve Index (4x stepped magnetic posts + wide-forehead rigid carrier flare)
  - Meta Quest 2, Quest 3, Quest 3S (rigid snap-clip flange + wide-forehead carrier flare)

Key architecture features:
  - Driven 100% by each headset's baked `<pack>/<grid_file>.npz` + declarative `conformal_spec`
    (mating surface, cable/port relief channels, pluggable magnetic or rigid-clip mount adapter,
    and wide-forehead 2-profile flared loft from fixed headset rim to custom face rim)
  - Diffeomorphic outward-only XY flare field (Jacobian >= 1 everywhere -> zero self-intersections)
    with seamless carrier/cushion split-plane matching and automatic medial-axis peg placement
  - Parametric 2-part silicone mold sizing (auto-placed bolts, alignment keys, and top vents)
  - Runs identically in native Python and browser Pyodide + manifold-3d WASM
"""
from __future__ import annotations

import gc
import io
import json
import math
import time
from pathlib import Path
from typing import Any, Callable

import manifold3d as mf
import numpy as np
import shapely
import shapely.geometry as shg
import trimesh
from scipy import ndimage
from scipy.interpolate import RegularGridInterpolator
from scipy.spatial import Delaunay, cKDTree

from .headsets import (
    BSB_FACTORY_MAGNETS,
    get_headset_profile,
    normalize_headset_id,
    resolve_headset_pack,
)
from .mesh_ops import RaycastingScene, read_mesh

_GRID_CACHE: dict[tuple[str, str], dict] = {}
_OBSTACLE_KEEPOUT_CACHE: dict[tuple[str, float, float, float], mf.Manifold | None] = {}


def _tm_to_manifold_local(tm: trimesh.Trimesh) -> mf.Manifold:
    v = np.ascontiguousarray(np.asarray(tm.vertices, dtype=np.float32)[:, :3])
    f = np.ascontiguousarray(np.asarray(tm.faces, dtype=np.uint32)[:, :3])
    mm = mf.Mesh(vert_properties=v, tri_verts=f)
    if hasattr(mm, "merge"):
        mm.merge()
    return mf.Manifold(mm)


def _build_conformal_obstacle_keepout(
    prof: dict[str, Any],
    cfg: dict[str, Any],
    clearance_mm: float = 0.25,
) -> mf.Manifold | None:
    """Build & cache a dilated 3D keepout manifold for declarative optics/ET/prox obstacles at user IPD."""
    obs_specs = prof.get("obstacles") or []
    if not obs_specs:
        return None
    hid = str(prof["id"])
    nom_ipd = float(prof.get("nominal_ipd_mm", 64.0))
    user_ipd = float(cfg.get("ipd_mm", nom_ipd) or nom_ipd)
    can_slide = bool(prof.get("adjustable_ipd", False))
    dx_L = 0.5 * (user_ipd - nom_ipd) if can_slide else 0.0
    dx_R = -dx_L

    if (prof.get("capabilities") or {}).get("bsb1_ipd_plates") and bool(cfg.get("build_ipd_plates", False)):
        try:
            from .bsb_ipd_plates import resolve_bsb1_ipd_targets
            t_ipd = resolve_bsb1_ipd_targets(cfg)
            dx_L = float(t_ipd.get("dx_left_mm", 0.0))
            dx_R = float(t_ipd.get("dx_right_mm", 0.0))
            can_slide = True
        except Exception:
            pass

    ck = (hid, round(dx_L, 2), round(dx_R, 2), round(float(clearance_mm), 2))
    if ck in _OBSTACLE_KEEPOUT_CACHE:
        return _OBSTACLE_KEEPOUT_CACHE[ck]

    pack_dir = resolve_headset_pack(hid)
    c = float(clearance_mm)
    offsets = (
        (0.0, 0.0, 0.0),
        (c, 0.0, 0.0), (-c, 0.0, 0.0),
        (0.0, c, 0.0), (0.0, -c, 0.0),
        (0.0, 0.0, c), (0.0, 0.0, -c),
    )
    # Sweep +Z slightly so any inner optical barrel relief stays +Z-monotone (zero mold demold undercuts)
    z_sweeps = (0.0, 1.8)
    solids: list[mf.Manifold] = []

    for spec in obs_specs:
        if spec.get("kind") not in ("optics", "eye_tracker", "proximity_sensor"):
            continue
        if spec.get("check_cushion") is False:
            continue
        asset_L = spec.get("asset_L") or spec.get("asset")
        if not asset_L:
            continue
        pL = pack_dir / asset_L
        if not pL.is_file():
            continue
        tm_L = trimesh.load(str(pL), force="mesh", process=False)
        use_slide = can_slide and (bool(spec.get("ipd_slide", False)) or hid == "bsb1")
        sL = dx_L if use_slide else 0.0
        sR = dx_R if use_slide else 0.0

        mL = _tm_to_manifold_local(tm_L)
        if abs(sL) > 1e-5:
            mL = mL.translate([sL, 0.0, 0.0])
        lr_parts = [mL]

        if spec.get("mirror_R", False):
            tm_R = tm_L.copy()
            tm_R.vertices = np.asarray(tm_R.vertices, dtype=np.float64).copy()
            tm_R.vertices[:, 0] *= -1.0
            tm_R.faces = np.asarray(tm_R.faces, dtype=np.int64)[:, [0, 2, 1]]
            mR = _tm_to_manifold_local(tm_R)
            if abs(sR) > 1e-5:
                mR = mR.translate([sR, 0.0, 0.0])
            lr_parts.append(mR)
        elif spec.get("asset_R") and (pack_dir / spec["asset_R"]).is_file():
            tm_R = trimesh.load(str(pack_dir / spec["asset_R"]), force="mesh", process=False)
            mR = _tm_to_manifold_local(tm_R)
            if abs(sR) > 1e-5:
                mR = mR.translate([sR, 0.0, 0.0])
            lr_parts.append(mR)

        for mp in lr_parts:
            if mp.status() != mf.Error.NoError or mp.is_empty():
                continue
            for ox, oy, oz in offsets:
                for zs in z_sweeps:
                    solids.append(mp.translate([ox, oy, oz + zs]))

    keepout = mf.Manifold.batch_boolean(solids, mf.OpType.Add) if solids else None
    if len(_OBSTACLE_KEEPOUT_CACHE) >= 16:
        _OBSTACLE_KEEPOUT_CACHE.pop(next(iter(_OBSTACLE_KEEPOUT_CACHE)))
    _OBSTACLE_KEEPOUT_CACHE[ck] = keepout
    return keepout


# --------------------------------------------------------------------------- Grid & Mating Surface Loading
def load_conformal_grid(headset_id: str) -> dict:
    """Load and cache the baked headset CAD mating surface grid (`.npz`)."""
    prof = get_headset_profile(headset_id)
    spec = prof.get("conformal_spec") or {}
    pack_dir = resolve_headset_pack(headset_id)
    grid_file = str(spec.get("grid_file") or f"{prof['id']}_mating_grid.npz")
    key = (str(pack_dir), grid_file)
    if key in _GRID_CACHE:
        return _GRID_CACHE[key]
    p = pack_dir / grid_file
    if not p.exists():
        raise FileNotFoundError(
            f"{prof['name']} CAD mating grid missing ({p}). Extract its CAD pack first."
        )
    data = np.load(p)
    grid = {
        "xs": np.asarray(data["xs"], dtype=np.float64),
        "ys": np.asarray(data["ys"], dtype=np.float64),
        "z_front": np.asarray(data["z_front"], dtype=np.float64),
        "outer_sdf": np.asarray(data["outer_sdf"], dtype=np.float64),
        "eye_sdf": np.asarray(data["eye_sdf"], dtype=np.float64),
        "hmd_zmin": np.asarray(data["hmd_zmin"], dtype=np.float64) if "hmd_zmin" in data else None,
        "strap_zmin": np.asarray(data["strap_zmin"], dtype=np.float64) if "strap_zmin" in data else None,
        "cs_face_z": np.asarray(data["cs_face_z"], dtype=np.float64) if "cs_face_z" in data else None,
    }
    _GRID_CACHE[key] = grid
    return grid


def _eval_relief_channels(
    x: np.ndarray,
    y: np.ndarray,
    channels: list[dict[str, Any]],
) -> np.ndarray:
    """Evaluate smooth declarative cable / port / strap-hinge Z-relief sweeps."""
    sweep = np.zeros_like(x, dtype=np.float64)
    if not channels:
        return sweep
    ax = np.abs(x)
    for ch in channels:
        kind = ch.get("kind", "")
        if kind == "bilateral_port_sweep":
            x_start = float(ch.get("x_start", 55.5))
            x_step = float(ch.get("x_step", 57.2))
            x_step_w = float(ch.get("x_step_w", 1.6))
            yc = float(ch.get("y_center", -9.6))
            yhw = float(ch.get("y_half_w", 6.8))
            wing_q = float(ch.get("wing_quad", 0.095))
            port_q = float(ch.get("port_quad", 0.055))
            port_d = float(ch.get("port_depth", 8.8))
            over = np.maximum(ax - x_start, 0.0)
            wy = np.exp(-((y - yc) / max(yhw, 0.5)) ** 4)
            wx = 0.5 * (1.0 + np.tanh((ax - x_step) / max(x_step_w, 0.2)))
            sweep = sweep + wing_q * (over ** 2) + wy * (port_q * (over ** 2) + port_d * wx)
        elif kind == "rect_pocket":
            side = str(ch.get("side", "both")).lower()
            xc = float(ch.get("x_center", 0.0))
            xhw = float(ch.get("x_half_w", 8.0))
            yc = float(ch.get("y_center", 0.0))
            yhw = float(ch.get("y_half_w", 6.0))
            depth = float(ch.get("depth", 4.0))
            xv = ax if side == "both" else x
            wx = np.exp(-((xv - xc) / max(xhw, 0.5)) ** 4)
            wy = np.exp(-((y - yc) / max(yhw, 0.5)) ** 4)
            sweep = sweep + depth * wx * wy
    return sweep


def _eval_bsb_z_front(
    x: np.ndarray | float,
    y: np.ndarray | float,
    relief_channels: list[dict[str, Any]] | None = None,
) -> np.ndarray:
    """Glass-smooth curved BSB mating surface fitted to Bigscreen's official Support Plate & Cushion Slim."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    ax = np.abs(xv)
    u = ax / 50.0
    v = yv / 25.0
    base = (
        25.05
        - 11.47 * (u ** 2)
        - 0.88 * (u ** 4)
        + 0.20 * v
        - 0.25 * v * (u ** 2)
        - 1.45 * (u ** 4) * (v ** 2)
    )
    if relief_channels:
        sweep = _eval_relief_channels(xv, yv, relief_channels)
    else:
        over = np.maximum(ax - 58.0, 0.0)
        usbc_w = np.exp(-((yv - (-9.6)) / 6.6) ** 4)
        usbc_x = 0.5 * (1.0 + np.tanh((ax - 57.6) / 1.5))
        sweep = 0.015 * (over ** 2) + usbc_w * (0.14 * (over ** 2) + 11.5 * usbc_x)
    return base - sweep


def make_z_front_evaluator(
    prof: dict[str, Any],
    grid: dict,
) -> Callable[[np.ndarray | float, np.ndarray | float], np.ndarray]:
    """Build a vectorized smooth `z_front(x, y)` evaluator for any closed-loop headset."""
    spec = prof.get("conformal_spec") or {}
    mode = str(spec.get("z_front_mode") or "grid")
    channels = list(spec.get("relief_channels") or [])

    if mode == "bsb_analytic":
        return lambda x, y: _eval_bsb_z_front(x, y, relief_channels=channels)

    zf_raw = np.asarray(grid["z_front"], dtype=np.float64)
    zf_smooth = ndimage.gaussian_filter(zf_raw, sigma=1.2)
    interp = RegularGridInterpolator(
        (grid["ys"], grid["xs"]),
        zf_smooth,
        bounds_error=False,
        fill_value=float(np.nanmedian(zf_smooth)),
    )

    def _eval_grid(x: np.ndarray | float, y: np.ndarray | float) -> np.ndarray:
        xa = np.asarray(x, dtype=np.float64)
        ya = np.asarray(y, dtype=np.float64)
        shape = np.broadcast_shapes(xa.shape, ya.shape)
        xb = np.broadcast_to(xa, shape)
        yb = np.broadcast_to(ya, shape)
        # Nearest-edge clamping prevents discontinuous jump to fill_value on wide flares
        xc = np.clip(xb, float(grid["xs"][0]), float(grid["xs"][-1]))
        yc = np.clip(yb, float(grid["ys"][0]), float(grid["ys"][-1]))
        z = interp(np.column_stack([yc.ravel(), xc.ravel()])).reshape(shape)
        if channels:
            z = z - _eval_relief_channels(xb, yb, channels)
        return z

    return _eval_grid


def _clamped_grid_interp(
    xs: np.ndarray,
    ys: np.ndarray,
    values: np.ndarray,
    fill_value: float = 0.0,
) -> Callable[[np.ndarray], np.ndarray]:
    """Build a 2D interpolator that clamps out-of-bounds XY to the nearest grid edge."""
    x_lo, x_hi = float(xs[0]), float(xs[-1])
    y_lo, y_hi = float(ys[0]), float(ys[-1])
    rgi = RegularGridInterpolator((ys, xs), values, bounds_error=False, fill_value=fill_value)

    def _eval(yx: np.ndarray) -> np.ndarray:
        arr = np.asarray(yx, dtype=np.float64)
        yc = np.clip(arr[:, 0], y_lo, y_hi)
        xc = np.clip(arr[:, 1], x_lo, x_hi)
        return rgi(np.column_stack([yc, xc]))

    return _eval


def _sampling_grid_bounds(grid: dict, prof: dict[str, Any], cfg: dict) -> tuple[float, float, float]:
    """Expand sampling bounds beyond mating grid by max flare + margin to kill Z-cliffs."""
    fspec = (prof.get("conformal_spec") or {}).get("carrier_flare_spec") or {}
    pad_x = 0.0
    pad_y = 0.0
    if fspec.get("enabled", False):
        max_tf = max(float(fspec.get("max_temple_flare_mm", 0.0)), float(cfg.get("carrier_temple_flare_mm") or 0.0))
        max_bf = max(float(fspec.get("max_brow_flare_mm", 0.0)), float(cfg.get("carrier_brow_flare_mm") or 0.0))
        fl_out = max(0.0, float(cfg.get("flare_out_mm", 1.5)))
        pad_x = max_tf + fl_out + 4.0
        pad_y = max_bf + fl_out + 4.0
    x_lim = float(max(abs(grid["xs"][0]), abs(grid["xs"][-1]))) + pad_x
    y_lo = float(grid["ys"][0]) - pad_y
    y_hi = float(grid["ys"][-1]) + pad_y
    return x_lim, y_lo, y_hi


# --------------------------------------------------------------------------- Wide-Forehead Diffeomorphic Flare Field
def _smootherstep(u: np.ndarray) -> np.ndarray:
    c = np.clip(u, 0.0, 1.0)
    return c * c * c * (c * (6.0 * c - 15.0) + 10.0)


def _estimate_face_width_flare(
    prof: dict[str, Any],
    outer_xy: np.ndarray,
    z_face_grid: np.ndarray | None,
    xs: np.ndarray,
    ys: np.ndarray,
    cfg: dict,
) -> tuple[float, float]:
    """Compute outward temple & brow flare (mm) for wide-forehead / face-adaptive carriers.

    Returns `(temple_flare_mm, brow_flare_mm)` >= 0.0.
    The headset mating side (`t = 0`) stays strictly locked to the headset's rigid mount/clips,
    while the carrier/cushion rim smoothly flares outward toward the user's real face width.
    """
    spec = prof.get("conformal_spec") or {}
    fspec = spec.get("carrier_flare_spec") or {}
    if not fspec.get("enabled", False):
        return 0.0, 0.0

    max_temple = float(fspec.get("max_temple_flare_mm", 8.0))
    max_brow = float(fspec.get("max_brow_flare_mm", 4.0))

    # Explicit user override takes precedence when provided
    req_temple = cfg.get("carrier_temple_flare_mm")
    req_brow = cfg.get("carrier_brow_flare_mm")
    if req_temple is not None or req_brow is not None:
        return (
            float(np.clip(float(req_temple or 0.0), 0.0, max_temple)),
            float(np.clip(float(req_brow or 0.0), 0.0, max_brow)),
        )

    if not fspec.get("auto_fit_face_width", False) or z_face_grid is None:
        return 0.0, 0.0

    # For headsets whose stock rim already spans right up to strap hinges (e.g., BSB at +-64 mm
    # vs strap hinges at +-66 mm), skip automatic widening unless user explicitly requests it.
    stock_half_w = float(np.max(np.abs(outer_xy[:, 0])))
    if prof.get("family") == "bsb" and stock_half_w >= 62.0:
        return 0.0, 0.0

    # Measure user's scanned forehead/temple contact half-width at upper brow band (Y in [10, 42])
    gx, gy = np.meshgrid(xs, ys)
    brow_rows = (ys >= 10.0) & (ys <= min(42.0, float(np.max(outer_xy[:, 1]))))
    if not np.any(brow_rows):
        return 0.0, 0.0
    sub_z = z_face_grid[brow_rows, :]
    z_center = float(np.median(sub_z[:, np.abs(xs) <= 20.0]))
    # Face surface still forward of the temple wrap-around (within 24 mm behind brow center)
    face_front = sub_z >= (z_center - 24.0)
    if not np.any(face_front):
        return 0.0, 0.0
    face_half_w = float(np.percentile(np.abs(gx[brow_rows, :][face_front]), 96))
    needed_temple = max(0.0, (face_half_w - stock_half_w) + 2.0)
    return float(np.clip(needed_temple, 0.0, max_temple)), 0.0


def _make_xy_flare_warp(
    outer_xy: np.ndarray,
    temple_flare_mm: float = 0.0,
    brow_flare_mm: float = 0.0,
    cheek_flare_floor: float = 0.35,
    cheek_flare_y0: float = -18.0,
    strap_arm_keepout: dict[str, Any] | None = None,
) -> Callable[[np.ndarray, float], np.ndarray] | None:
    """Build a strictly monotonic, Jacobian >= 1 outward XY flare warp `(xy, s) -> xy_warped`.

    Guarantees mathematically zero triangle inversion or self-intersection for any `s in [0, 1]`.
    When `strap_arm_keepout` is declared, attenuates outward temple flare strictly as a smooth
    function of `(y, s)` (independent of `x`) so `dx'/dx >= 1` holds everywhere while curving
    cleanly inside rigid strap arms and preserving full wide-brow and cheek flare.
    """
    tf = float(max(0.0, temple_flare_mm))
    bf = float(max(0.0, brow_flare_mm))
    if tf < 1e-3 and bf < 1e-3:
        return None

    x_outer = max(float(np.max(np.abs(outer_xy[:, 0]))), 40.0)
    y_top = float(np.max(outer_xy[:, 1]))
    x_start = 0.45 * x_outer
    y_start = 0.25 * y_top

    # Precompute smooth max |x| profile of the un-warped outer loop as a function of y
    arm_cfg = strap_arm_keepout if (strap_arm_keepout and strap_arm_keepout.get("y_samples_mm")) else None
    y_grid_ring = None
    x_ring_prof = None
    if arm_cfg is not None:
        ys_arm = np.asarray(arm_cfg["y_samples_mm"], dtype=np.float64)
        xf_arm = np.asarray(arm_cfg["x_front_mm"], dtype=np.float64)
        xr_arm = np.asarray(arm_cfg["x_rear_mm"], dtype=np.float64)
        arm_margin = float(arm_cfg.get("margin_mm", 1.5))
        arm_y_lo, arm_y_hi = float(ys_arm[0]), float(ys_arm[-1])
        arm_fade = float(arm_cfg.get("fade_mm", 5.0))
        y_min_o, y_max_o = float(np.min(outer_xy[:, 1])), float(np.max(outer_xy[:, 1]))
        y_grid_ring = np.linspace(y_min_o, y_max_o, 121, dtype=np.float64)
        ox_abs = np.abs(outer_xy[:, 0])
        oy = outer_xy[:, 1]
        x_ring_raw = np.zeros_like(y_grid_ring)
        for i, yg in enumerate(y_grid_ring):
            m = np.abs(oy - yg) <= 1.25
            x_ring_raw[i] = float(np.max(ox_abs[m])) if np.any(m) else 0.0
        # Fill any sparse row linearly before light smoothing
        good = x_ring_raw > 1e-3
        if np.any(good):
            x_ring_prof = np.interp(y_grid_ring, y_grid_ring[good], x_ring_raw[good])
            x_ring_prof = ndimage.gaussian_filter1d(x_ring_prof, sigma=1.4, mode="nearest")
            x_ring_prof = np.maximum(x_ring_prof, x_ring_raw)
        else:
            arm_cfg = None

    def _warp(xy: np.ndarray, s: float) -> np.ndarray:
        sf = float(np.clip(s, 0.0, 1.0))
        if sf <= 1e-6:
            return xy.copy()
        out = np.asarray(xy, dtype=np.float64).copy()
        if tf > 1e-3:
            ax = np.abs(out[:, 0])
            wx = _smootherstep((ax - x_start) / max(x_outer - x_start, 5.0))
            # Concentrate flare across temples/brow; profile-configurable cheek_flare_floor preserves
            # lateral zygomatic clearance on wider-cheekbone faces (e.g. East Asian Pico ergonomics).
            cf = float(np.clip(cheek_flare_floor, 0.0, 1.0))
            y0_cf = float(cheek_flare_y0)
            wy = cf + (1.0 - cf) * _smootherstep((out[:, 1] - y0_cf) / max(y_top - y0_cf, 10.0))
            w_arm = 1.0
            if arm_cfg is not None and y_grid_ring is not None and x_ring_prof is not None:
                yy = out[:, 1]
                # Smoothly interpolate real strap-arm inner wall X(y, s) minus running margin
                x_safe = ((1.0 - sf) * np.interp(yy, ys_arm, xf_arm) + sf * np.interp(yy, ys_arm, xr_arm)) - arm_margin
                x_base = np.interp(yy, y_grid_ring, x_ring_prof)
                # Compute smooth per-y attenuation factor independent of x (preserves dx'/dx >= 1!)
                req_dx = np.maximum(sf * tf * wy, 1e-6)
                avail_dx = np.maximum(0.0, x_safe - x_base)
                ratio = np.clip(avail_dx / req_dx, 0.0, 1.0)
                # Band weight = 1 inside [arm_y_lo, arm_y_hi], tapering smoothly to 0 outside fade
                in_lo = _smootherstep((yy - (arm_y_lo - arm_fade)) / max(arm_fade, 1.0))
                in_hi = _smootherstep(((arm_y_hi + arm_fade) - yy) / max(arm_fade, 1.0))
                band_w = in_lo * in_hi
                w_arm = (1.0 - band_w) + band_w * ratio
            out[:, 0] += np.sign(out[:, 0]) * (sf * tf) * wx * wy * w_arm
        if bf > 1e-3:
            wy_b = _smootherstep((out[:, 1] - y_start) / max(y_top - y_start, 5.0))
            out[:, 1] += (sf * bf) * wy_b
        return out

    return _warp


# --------------------------------------------------------------------------- 2D Ring & Conformal Mesher
def _contains_xy(poly: shg.base.BaseGeometry, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """Fast vectorized point-in-polygon compatible with both Shapely 2.0 (Pyodide) and 2.2+."""
    return shapely.contains_xy(poly, xs, ys)


def _marching_squares_loops(field: np.ndarray, xs: np.ndarray, ys: np.ndarray, level: float = 0.0) -> list[np.ndarray]:
    """Pure-NumPy marching-squares zero-contour extractor (no matplotlib/skimage needed in WASM)."""
    ny, nx = field.shape
    f = field - float(level)
    f = np.where(np.abs(f) < 1e-9, 1e-9, f)

    def _interp(p0: tuple[float, float], p1: tuple[float, float], v0: float, v1: float) -> tuple[float, float]:
        t = v0 / (v0 - v1)
        return (p0[0] + t * (p1[0] - p0[0]), p0[1] + t * (p1[1] - p0[1]))

    segs: list[tuple[tuple[float, float], tuple[float, float]]] = []
    for j in range(ny - 1):
        y0, y1 = float(ys[j]), float(ys[j + 1])
        row0, row1 = f[j], f[j + 1]
        for i in range(nx - 1):
            v00 = float(row0[i])
            v10 = float(row0[i + 1])
            v11 = float(row1[i + 1])
            v01 = float(row1[i])
            code = (1 if v00 < 0 else 0) | (2 if v10 < 0 else 0) | (4 if v11 < 0 else 0) | (8 if v01 < 0 else 0)
            if code == 0 or code == 15:
                continue
            x0, x1 = float(xs[i]), float(xs[i + 1])
            p00, p10, p11, p01 = (x0, y0), (x1, y0), (x1, y1), (x0, y1)
            e0 = _interp(p00, p10, v00, v10) if (v00 < 0) != (v10 < 0) else None
            e1 = _interp(p10, p11, v10, v11) if (v10 < 0) != (v11 < 0) else None
            e2 = _interp(p11, p01, v11, v01) if (v11 < 0) != (v01 < 0) else None
            e3 = _interp(p01, p00, v01, v00) if (v01 < 0) != (v00 < 0) else None
            if code == 5:
                center = 0.25 * (v00 + v10 + v11 + v01)
                if center < 0:
                    segs.extend([(e0, e1), (e2, e3)])
                else:
                    segs.extend([(e0, e3), (e1, e2)])
            elif code == 10:
                center = 0.25 * (v00 + v10 + v11 + v01)
                if center < 0:
                    segs.extend([(e0, e3), (e1, e2)])
                else:
                    segs.extend([(e0, e1), (e2, e3)])
            else:
                pts = [e for e in (e0, e1, e2, e3) if e is not None]
                if len(pts) == 2:
                    segs.append((pts[0], pts[1]))

    if not segs:
        return []

    def _key(pt: tuple[float, float]) -> tuple[int, int]:
        return (int(round(pt[0] * 10000)), int(round(pt[1] * 10000)))

    adj: dict[tuple[int, int], list[tuple[tuple[int, int], tuple[float, float]]]] = {}
    coord: dict[tuple[int, int], tuple[float, float]] = {}
    for a, b in segs:
        ka, kb = _key(a), _key(b)
        if ka == kb:
            continue
        coord[ka] = a
        coord[kb] = b
        adj.setdefault(ka, []).append((kb, b))
        adj.setdefault(kb, []).append((ka, a))

    visited: set[tuple[tuple[int, int], tuple[int, int]]] = set()
    loops: list[np.ndarray] = []
    for start in list(adj.keys()):
        for nxt, _ in adj[start]:
            edge = (start, nxt) if start < nxt else (nxt, start)
            if edge in visited:
                continue
            loop = [coord[start]]
            prev, cur = start, nxt
            visited.add(edge)
            while cur != start:
                loop.append(coord[cur])
                cands = adj.get(cur, [])
                stepped = False
                for nb, _ in cands:
                    e2 = (cur, nb) if cur < nb else (nb, cur)
                    if nb != prev and e2 not in visited:
                        visited.add(e2)
                        prev, cur = cur, nb
                        stepped = True
                        break
                if not stepped:
                    break
            if len(loop) >= 12 and cur == start:
                loops.append(np.asarray(loop, dtype=np.float64))
    return loops


def _resample_closed_loop(
    pts: np.ndarray,
    spacing_mm: float = 0.90,
    smooth_iters: int = 3,
    smooth_sigma_mm: float = 2.0,
) -> np.ndarray:
    """Resample a closed 2D loop uniformly by arclength with periodic Gaussian smoothing."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) >= 2 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    closed = np.vstack([p, p[0]])
    seg = np.hypot(np.diff(closed[:, 0]), np.diff(closed[:, 1]))
    s = np.concatenate([[0.0], np.cumsum(seg)])
    total = float(s[-1])
    if total < 1e-6:
        return p
    n_out = max(32, int(round(total / max(spacing_mm, 0.25))))
    s_new = np.linspace(0.0, total, n_out, endpoint=False)
    x_new = np.interp(s_new, s, closed[:, 0])
    y_new = np.interp(s_new, s, closed[:, 1])
    out = np.column_stack([x_new, y_new])
    if smooth_iters > 0 and smooth_sigma_mm > 0.0:
        sig_pts = max(0.5, smooth_sigma_mm / max(total / n_out, 0.1))
        for _ in range(smooth_iters):
            ox = ndimage.gaussian_filter1d(out[:, 0], sigma=sig_pts, mode="wrap")
            oy = ndimage.gaussian_filter1d(out[:, 1], sigma=sig_pts, mode="wrap")
            out = np.column_stack([ox, oy])
        closed2 = np.vstack([out, out[0]])
        seg2 = np.hypot(np.diff(closed2[:, 0]), np.diff(closed2[:, 1]))
        s2 = np.concatenate([[0.0], np.cumsum(seg2)])
        total2 = float(s2[-1])
        s2_new = np.linspace(0.0, total2, n_out, endpoint=False)
        out = np.column_stack([np.interp(s2_new, s2, closed2[:, 0]), np.interp(s2_new, s2, closed2[:, 1])])
    return out


def _orient_ccw(pts: np.ndarray, ccw: bool = True) -> np.ndarray:
    x, y = pts[:, 0], pts[:, 1]
    area2 = float(np.sum(x * np.roll(y, -1) - np.roll(x, -1) * y))
    if (area2 < 0 and ccw) or (area2 > 0 and not ccw):
        return pts[::-1].copy()
    return pts.copy()


def _extract_closed_ring_v2(
    grid: dict,
    prof: dict[str, Any],
    flare_out_mm: float = 1.5,
    flare_in_mm: float = 0.0,
    spacing_mm: float = 0.90,
    z_face_grid: np.ndarray | None = None,
    face_xs: np.ndarray | None = None,
    face_ys: np.ndarray | None = None,
) -> tuple[shg.Polygon, np.ndarray, list[np.ndarray]]:
    """Build smooth L/R-symmetric closed-loop goggle ring with face-aware nose-wing clearance."""
    xs, ys = grid["xs"], grid["ys"]
    gx, gy = np.meshgrid(xs, ys)
    is_bsb = prof.get("family") == "bsb"
    mspec = (prof.get("conformal_spec") or {}).get("mount_spec") or {}
    is_clip_shell = (mspec.get("type") == "clip_shell") or (mspec.get("kind") == "clip_shell")

    # Never let positive flare_out_mm shrink the nose arch inward into the user's nose!
    # On rigid clip_shell mounts, keep the s=0 front mating seam locked flush to the clip flange
    # (positive flare_out_mm is routed smoothly into the rearward s=0->1 face-side flare instead).
    nose_arch_mask = (
        0.5 * (1.0 + np.tanh((21.0 - np.abs(gx)) / 3.0))
        * 0.5 * (1.0 + np.tanh(((-4.0) - gy) / 3.0))
    )
    clamped_flare = float(np.clip(flare_out_mm, -2.0, 10.0))
    if is_clip_shell:
        clamped_flare = min(clamped_flare, 0.0)
    eff_flare = clamped_flare * (1.0 - nose_arch_mask)

    # Pre-compensate outer & eye contours by 0.55 mm for wrapped fillet rims on non-clip headsets;
    # on rigid clip_shell mounts, keep s=0 locked 0.00 mm flush onto the exact clip-flange contour!
    fillet_comp = 0.0 if is_clip_shell else 0.55
    outer_field = grid["outer_sdf"] - eff_flare + fillet_comp

    # Face-aware lower nose-wing carving: automatically widens lower nose arch to clear user's 3D nose wings
    # (Skip on clip_shell mounts so s=0 stays locked to the rigid clip-flange contour; open_nose_cutout clears the face side.)
    if z_face_grid is not None and not is_clip_shell:
        if face_xs is not None and face_ys is not None and (z_face_grid.shape != gx.shape):
            interp_zf = RegularGridInterpolator(
                (face_ys, face_xs), z_face_grid, bounds_error=False, fill_value=float(np.median(z_face_grid))
            )
            zf_on_grid = interp_zf(np.column_stack([gy.ravel(), gx.ravel()])).reshape(gx.shape)
        else:
            zf_on_grid = np.asarray(z_face_grid, dtype=np.float64)
        m_ch = (np.abs(xs) >= 22.0) & (np.abs(xs) <= 30.0)
        if np.any(m_ch):
            z_cheek = np.median(zf_on_grid[:, m_ch], axis=1, keepdims=True)
            nw_thresh = float((prof.get("conformal_spec") or {}).get("nose_wing_relief_thresh_mm", 5.0))
            eye_min = 5.2 if is_bsb else 0.8
            nose_wing = (
                (zf_on_grid - z_cheek > nw_thresh)
                & (np.abs(gx) <= 21.0)
                & (gy <= -13.0)
                & (grid["eye_sdf"] >= eye_min)
            )
            nose_wing = nose_wing | nose_wing[:, ::-1]
            if np.any(nose_wing):
                step_mm = float(xs[1] - xs[0])
                d_from_nose = ndimage.distance_transform_edt(~nose_wing) * step_mm
                d_in_nose = ndimage.distance_transform_edt(nose_wing) * step_mm
                nose_sdf = (d_in_nose - d_from_nose) + 2.05
                y_fade = 0.5 * (1.0 + np.tanh(((-17.5) - gy) / 5.5))
                if is_bsb:
                    eye_guard = np.clip((grid["eye_sdf"] - 4.8) / 3.0, 0.0, 1.0)
                else:
                    eye_guard = np.clip((grid["eye_sdf"] - 0.5) / 1.5, 0.0, 1.0)
                carve = ndimage.gaussian_filter(nose_sdf * y_fade * eye_guard, sigma=3.5)
                outer_field = np.maximum(outer_field, np.where((y_fade * eye_guard) > 0.03, carve, -99.0))

    if is_bsb:
        # Stay 1.4 mm clear of BSB strap hinges at |X| = 66.0 mm
        outer_field = np.maximum(outer_field, np.abs(gx) - 64.05)

    # Declarative strap-arm keepout clamp on the front/socket ring so extreme flare_out_mm stays inside strap arms
    # (Skip on clip_shell mounts where s=0 already tracks the verified clip flange and _make_xy_flare_warp clamps s=0->1.)
    arm_cfg = ((prof.get("conformal_spec") or {}).get("carrier_flare_spec") or {}).get("strap_arm_keepout")
    if arm_cfg and arm_cfg.get("y_samples_mm") and not is_clip_shell:
        ys_arm = np.asarray(arm_cfg["y_samples_mm"], dtype=np.float64)
        xf_arm = np.asarray(arm_cfg["x_front_mm"], dtype=np.float64)
        arm_margin = float(arm_cfg.get("margin_mm", 1.5))
        arm_y_lo, arm_y_hi = float(ys_arm[0]), float(ys_arm[-1])
        x_lim_y = np.interp(gy, ys_arm, xf_arm) - arm_margin
        in_arm = (gy >= arm_y_lo) & (gy <= arm_y_hi)
        outer_field = np.where(in_arm, np.maximum(outer_field, np.abs(gx) - x_lim_y), outer_field)

    outer_field = ndimage.gaussian_filter(outer_field, sigma=1.6)
    outer_field = 0.5 * (outer_field + outer_field[:, ::-1])

    temple_eye_lobe = (
        (2.2 if is_bsb else 0.0)
        * 0.5 * (1.0 + np.tanh((np.abs(gx) - 46.0) / 3.5))
        * np.exp(-0.5 * ((gy - (-3.0)) / 6.8) ** 2)
    )
    eye_field = ndimage.gaussian_filter(
        grid["eye_sdf"] + float(np.clip(flare_in_mm, -1.5, 6.0)) - fillet_comp - temple_eye_lobe,
        sigma=1.3,
    )
    eye_field = 0.5 * (eye_field + eye_field[:, ::-1])

    outer_loops = _marching_squares_loops(outer_field, xs, ys, level=0.0)
    eye_loops = _marching_squares_loops(eye_field, xs, ys, level=0.0)
    if not outer_loops:
        raise RuntimeError(f"Failed to extract {prof['short_name']} outer contour from mating grid.")

    outer_polys = [(shg.Polygon(lp).buffer(0).area, lp) for lp in outer_loops]
    outer_polys.sort(key=lambda t: t[0], reverse=True)
    outer_xy = _orient_ccw(
        _resample_closed_loop(outer_polys[0][1], spacing_mm=spacing_mm, smooth_iters=4, smooth_sigma_mm=2.6),
        ccw=True,
    )

    holes = []
    for lp in eye_loops:
        p = shg.Polygon(lp).buffer(0)
        if not p.is_empty and p.area > 400.0:
            holes.append((
                p.centroid.x,
                _orient_ccw(
                    _resample_closed_loop(lp, spacing_mm=spacing_mm, smooth_iters=4, smooth_sigma_mm=2.4),
                    ccw=False,
                ),
            ))
    holes.sort(key=lambda t: t[0])
    hole_xys = [h[1] for h in holes]

    ring_poly = shg.Polygon(outer_xy, hole_xys).buffer(0)
    if isinstance(ring_poly, shg.MultiPolygon):
        ring_poly = max(ring_poly.geoms, key=lambda g: g.area)
    return ring_poly, outer_xy, hole_xys


def _build_conformal_solid(
    ring_poly: shg.Polygon,
    outer_xy: np.ndarray,
    hole_xys: list[np.ndarray],
    z_front_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    z_back_fn: Callable[[np.ndarray, np.ndarray], np.ndarray],
    edge_round_mm: float = 2.5,
    front_chamfer_mm: float = 0.35,
    min_wall_mm: float = 3.2,
    interior_spacing_mm: float = 1.65,
    apply_edge_round: bool = True,
    xy_warp_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
    flare_s_front: float = 0.0,
    flare_s_back: float = 0.0,
    flare_start_t: float = 0.16,
) -> mf.Manifold:
    """Build a 100% boundary-conforming, glass-smooth, watertight genus-2 solid.

    When `xy_warp_fn` is provided with `flare_s_back > flare_s_front`, smoothly flares the
    solid outward in XY from the front mating rim (`s = flare_s_front`) to the rear rim
    (`s = flare_s_back`) via a Jacobian >= 1 diffeomorphism so wide-forehead rigid carriers
    and cushions fit wide faces without pinching or self-intersections.
    """
    loops = [outer_xy] + hole_xys
    pts_list = [lp for lp in loops]

    r_ed = float(np.clip(edge_round_mm, 0.5, 7.0)) if apply_edge_round else 1.2
    r_ring = min(r_ed, 2.85)
    d_rings = [0.14 * r_ring, 0.34 * r_ring, 0.60 * r_ring, 0.90 * r_ring] if apply_edge_round else [0.45, 1.15]
    outer_ds = float(np.median(np.hypot(np.diff(outer_xy[:, 0]), np.diff(outer_xy[:, 1]))))
    ring_spacing = max(0.70, min(outer_ds, interior_spacing_mm * 0.65))
    min_pt_sep = max(0.38, 0.42 * ring_spacing)
    accepted_pts = np.vstack(pts_list)
    for d in d_rings:
        if d < 0.22:
            continue
        eroded = ring_poly.buffer(-d, join_style=1)
        if eroded.is_empty:
            continue
        geoms = list(eroded.geoms) if isinstance(eroded, shg.MultiPolygon) else [eroded]
        cand_list = []
        for g in geoms:
            if g.area < 6.0:
                continue
            cand_list.append(_resample_closed_loop(np.asarray(g.exterior.coords[:-1]), spacing_mm=ring_spacing, smooth_iters=2, smooth_sigma_mm=0.9))
            for inter in g.interiors:
                cand_list.append(_resample_closed_loop(np.asarray(inter.coords[:-1]), spacing_mm=ring_spacing, smooth_iters=2, smooth_sigma_mm=0.9))
        if not cand_list:
            continue
        cands = np.vstack(cand_list)
        tree = cKDTree(accepted_pts)
        keep_c = tree.query(cands)[0] >= min_pt_sep
        if np.any(keep_c):
            filtered = cands[keep_c]
            sel = []
            for pt in filtered:
                if not sel or np.min(np.hypot(pt[0] - np.asarray(sel)[:, 0], pt[1] - np.asarray(sel)[:, 1])) >= min_pt_sep:
                    sel.append(pt)
            if sel:
                arr_sel = np.asarray(sel, dtype=np.float64)
                pts_list.append(arr_sel)
                accepted_pts = np.vstack([accepted_pts, arr_sel])

    core = ring_poly.buffer(-(max(d_rings) + 0.48), join_style=1)
    if not core.is_empty:
        bx0, by0, bx1, by1 = core.bounds
        dx = float(interior_spacing_mm)
        dy = dx * 0.8660254
        ys_h = np.arange(by0, by1 + dy, dy)
        xs_base = np.arange(bx0, bx1 + dx, dx)
        hx, hy = [], []
        for j, yv in enumerate(ys_h):
            xv = xs_base + (0.5 * dx if (j % 2 == 1) else 0.0)
            hx.append(xv)
            hy.append(np.full_like(xv, yv))
        hpts = np.column_stack([np.concatenate(hx), np.concatenate(hy)])
        inside = _contains_xy(core, hpts[:, 0], hpts[:, 1])
        if np.any(inside):
            cand_h = hpts[inside]
            keep_h = cKDTree(accepted_pts).query(cand_h)[0] >= min_pt_sep
            if np.any(keep_h):
                pts_list.append(cand_h[keep_h])

    all_xy = np.vstack(pts_list)
    n_pts = len(all_xy)

    tri = Delaunay(all_xy)
    simps = tri.simplices
    s0 = all_xy[simps[:, 0]]
    s1 = all_xy[simps[:, 1]]
    s2 = all_xy[simps[:, 2]]
    s_cross = (s1[:, 0] - s0[:, 0]) * (s2[:, 1] - s0[:, 1]) - (s1[:, 1] - s0[:, 1]) * (s2[:, 0] - s0[:, 0])
    c_xy = (s0 + s1 + s2) / 3.0
    m01 = 0.5 * (s0 + s1)
    m12 = 0.5 * (s1 + s2)
    m20 = 0.5 * (s2 + s0)
    ring_eps = ring_poly.buffer(1e-3)
    keep = (
        (np.abs(s_cross) > 1e-3)
        & _contains_xy(ring_poly, c_xy[:, 0], c_xy[:, 1])
        & _contains_xy(ring_eps, m01[:, 0], m01[:, 1])
        & _contains_xy(ring_eps, m12[:, 0], m12[:, 1])
        & _contains_xy(ring_eps, m20[:, 0], m20[:, 1])
    )
    tris_2d = simps[keep].copy()
    cross = s_cross[keep]

    flip = cross < 0
    if np.any(flip):
        tris_2d[flip] = tris_2d[flip][:, [0, 2, 1]]

    # Iteratively prune any non-manifold bowtie pinch vertex (boundary vertex with degree != 2)
    for _ in range(6):
        directed_edges = np.vstack([tris_2d[:, [0, 1]], tris_2d[:, [1, 2]], tris_2d[:, [2, 0]]])
        u_edges = np.sort(directed_edges, axis=1)
        _, idx_first, counts = np.unique(u_edges, axis=0, return_index=True, return_counts=True)
        boundary_dir_edges = directed_edges[idx_first[counts == 1]]
        b_verts, b_degs = np.unique(boundary_dir_edges.ravel(), return_counts=True)
        bad_verts = b_verts[b_degs != 2]
        if len(bad_verts) == 0:
            break
        bad_set = set(bad_verts.tolist())
        b_edge_set = set(map(tuple, np.sort(boundary_dir_edges, axis=1).tolist()))
        drop_mask = np.zeros(len(tris_2d), dtype=bool)
        for ti, (a, b, c) in enumerate(tris_2d):
            if (int(a) in bad_set) or (int(b) in bad_set) or (int(c) in bad_set):
                n_be = (
                    (tuple(sorted((int(a), int(b)))) in b_edge_set)
                    + (tuple(sorted((int(b), int(c)))) in b_edge_set)
                    + (tuple(sorted((int(c), int(a)))) in b_edge_set)
                )
                if n_be >= 2:
                    drop_mask[ti] = True
        if not np.any(drop_mask):
            t0, t1, t2 = all_xy[tris_2d[:, 0]], all_xy[tris_2d[:, 1]], all_xy[tris_2d[:, 2]]
            areas = np.abs((t1[:, 0] - t0[:, 0]) * (t2[:, 1] - t0[:, 1]) - (t1[:, 1] - t0[:, 1]) * (t2[:, 0] - t0[:, 0]))
            for bv in bad_verts:
                inc = np.where((tris_2d[:, 0] == bv) | (tris_2d[:, 1] == bv) | (tris_2d[:, 2] == bv))[0]
                if len(inc):
                    drop_mask[inc[np.argmin(areas[inc])]] = True
        tris_2d = tris_2d[~drop_mask]

    # Map canonical ring XY onto front & rear profiles when wide-forehead flare is active
    xy_front = xy_warp_fn(all_xy, flare_s_front) if xy_warp_fn is not None else all_xy
    xy_back = xy_warp_fn(all_xy, flare_s_back) if xy_warp_fn is not None else all_xy

    zf = np.asarray(z_front_fn(xy_front[:, 0], xy_front[:, 1]), dtype=np.float64)
    zb_raw = np.asarray(z_back_fn(xy_back[:, 0], xy_back[:, 1]), dtype=np.float64)

    outer_tree = cKDTree(outer_xy)
    holes_xy = np.vstack(hole_xys) if hole_xys else np.zeros((1, 2), dtype=np.float64)
    eye_tree = cKDTree(holes_xy)
    d_out = outer_tree.query(all_xy)[0]
    d_eye = eye_tree.query(all_xy)[0]

    # Soft-minimum wall thickness clamping (eliminates hard flat-shelf creases on shallow cheeks/brow!)
    gap = (zf - float(min_wall_mm)) - zb_raw
    tau = 1.6
    gap_smooth = np.where(gap > 16.0, gap, tau * np.log1p(np.exp(np.clip(gap / tau, -30.0, 30.0))))
    zb_base = (zf - float(min_wall_mm)) - gap_smooth

    grad_z_grid = None
    if apply_edge_round and edge_round_mm >= 0.25:
        g_step = 0.50
        pad_g = 4.0
        gx0 = float(all_xy[:, 0].min()) - pad_g
        gx1 = float(all_xy[:, 0].max()) + pad_g
        gy0 = float(all_xy[:, 1].min()) - pad_g
        gy1 = float(all_xy[:, 1].max()) + pad_g
        gxs = np.arange(gx0, gx1 + 0.5 * g_step, g_step)
        gys = np.arange(gy0, gy1 + 0.5 * g_step, g_step)
        gXX, gYY = np.meshgrid(gxs, gys)
        g_pts = np.column_stack([gXX.ravel(), gYY.ravel()])

        in_out = shapely.contains_xy(shg.Polygon(outer_xy), g_pts[:, 0], g_pts[:, 1])
        in_hole = np.zeros(len(g_pts), dtype=bool)
        for hxy in hole_xys:
            in_hole |= shapely.contains_xy(shg.Polygon(hxy), g_pts[:, 0], g_pts[:, 1])

        d_out_raw = outer_tree.query(g_pts)[0]
        d_eye_raw = eye_tree.query(g_pts)[0]
        sd_out = np.where(in_out, d_out_raw, -d_out_raw)
        sd_eye = np.where(in_hole, -d_eye_raw, d_eye_raw)

        g_pts_f = xy_warp_fn(g_pts, flare_s_front) if xy_warp_fn is not None else g_pts
        g_pts_b = xy_warp_fn(g_pts, flare_s_back) if xy_warp_fn is not None else g_pts
        zf_g = np.asarray(z_front_fn(g_pts_f[:, 0], g_pts_f[:, 1]), dtype=np.float64)
        zb_raw_g = np.asarray(z_back_fn(g_pts_b[:, 0], g_pts_b[:, 1]), dtype=np.float64)
        gap_g = (zf_g - float(min_wall_mm)) - zb_raw_g
        gap_sg = np.where(gap_g > 16.0, gap_g, tau * np.log1p(np.exp(np.clip(gap_g / tau, -30.0, 30.0))))
        zb_base_g = (zf_g - float(min_wall_mm)) - gap_sg

        local_wall_g = np.maximum(np.maximum(sd_out, 0.0) + np.maximum(sd_eye, 0.0), 3.0)
        # Upper-outer brow-corner (temporal ridge) outer-rim feathering + subtle outer-half relief
        brow_corner_g = np.exp(
            -0.5 * ((np.abs(g_pts[:, 0]) - 44.0) / 13.0) ** 2
            - 0.5 * ((g_pts[:, 1] - 36.0) / 11.0) ** 2
        )
        r_out_g = np.minimum(r_ed * (1.0 + 0.55 * brow_corner_g), (0.40 + 0.12 * brow_corner_g) * local_wall_g)
        temple_boost_g = 1.0 + 0.35 * (
            0.5 * (1.0 + np.tanh((np.abs(g_pts[:, 0]) - 46.0) / 4.5))
            * np.exp(-0.5 * ((g_pts[:, 1] - (-3.0)) / 9.5) ** 2)
        )
        r_eye_g = np.minimum(r_ed * 1.45 * temple_boost_g, 0.48 * local_wall_g)
        u_out_g = np.clip((r_out_g - sd_out) / np.maximum(r_out_g, 0.1), 0.0, 1.25)
        u_eye_g = np.clip((r_eye_g - sd_eye) / np.maximum(r_eye_g, 0.1), 0.0, 1.25)
        dz_out_g = (0.36 + 0.34 * brow_corner_g) * r_out_g * (u_out_g ** 2.25)
        # Outer-half bony-ridge relief (tapers to 0 toward inner eye opening -> preserves light seal)
        u_outer_half = np.clip(1.0 - np.maximum(sd_out, 0.0) / np.maximum(0.55 * local_wall_g, 1.5), 0.0, 1.0)
        dz_brow_relief_g = 0.90 * brow_corner_g * (u_outer_half * u_outer_half * (3.0 - 2.0 * u_outer_half))
        dz_eye_g = 0.68 * r_eye_g * (u_eye_g ** 2.35)
        dz_roll_g = dz_out_g + dz_brow_relief_g + dz_eye_g

        rem_g = (zf_g - 1.6) - (zb_base_g + dz_roll_g)
        tau_r = 0.85
        rem_sg = np.where(rem_g > 12.0, rem_g, tau_r * np.log1p(np.exp(np.clip(rem_g / tau_r, -30.0, 30.0))))
        zb_grid = ((zf_g - 1.6) - rem_sg).reshape(gXX.shape)

        sd_min_g = np.minimum(sd_out, sd_eye)
        r_eff_g = np.where(sd_eye < sd_out, r_eye_g, r_out_g)
        band_g = np.minimum(1.35 * r_eff_g, 0.70 * local_wall_g)
        u_rim_g = np.clip((band_g - np.maximum(sd_min_g, 0.0)) / np.maximum(band_g, 0.1), 0.0, 1.0)
        w_rim_g = (u_rim_g * u_rim_g * (3.0 - 2.0 * u_rim_g)).reshape(gXX.shape)
        zb_blur_rim = ndimage.gaussian_filter(zb_grid, sigma=2.4, mode="nearest")
        zb_blur_mid = ndimage.gaussian_filter(zb_grid, sigma=1.1, mode="nearest")
        zb_smooth_g = (1.0 - w_rim_g) * zb_blur_mid + w_rim_g * zb_blur_rim
        zb_smooth_g = np.minimum(zb_smooth_g, zf_g.reshape(gXX.shape) - 1.5)

        fx_idx = (all_xy[:, 0] - gx0) / g_step
        fy_idx = (all_xy[:, 1] - gy0) / g_step
        zb = ndimage.map_coordinates(zb_smooth_g, [fy_idx, fx_idx], order=3, mode="nearest")
        zb = np.minimum(zb, zf - 1.5)

        gy_dz, gx_dz = np.gradient(zb_smooth_g, g_step, g_step)
        grad_z_grid = (gx_dz, gy_dz, gx0, gy0, g_step)
    else:
        zb = np.minimum(zb_base, zf - 1.4)

    v_front = np.column_stack([xy_front[:, 0], xy_front[:, 1], zf])
    v_back = np.column_stack([xy_back[:, 0], xy_back[:, 1], zb])

    b_verts_u = np.unique(boundary_dir_edges.ravel())
    n_b = len(b_verts_u)
    b_map = np.full(n_pts, -1, dtype=np.int32)
    b_map[b_verts_u] = np.arange(n_b, dtype=np.int32)
    ba = b_map[boundary_dir_edges[:, 0]]
    bb = b_map[boundary_dir_edges[:, 1]]

    # Outward-into-air 2D unit normal along both outer CCW loop & inner CW eye holes
    e_vec = xy_back[boundary_dir_edges[:, 1]] - xy_back[boundary_dir_edges[:, 0]]
    e_len = np.hypot(e_vec[:, 0], e_vec[:, 1])
    e_nrm = np.column_stack([e_vec[:, 1], -e_vec[:, 0]]) / np.maximum(e_len[:, None], 1e-9)
    n_out = np.zeros((n_b, 2), dtype=np.float64)
    np.add.at(n_out, ba, e_nrm)
    np.add.at(n_out, bb, e_nrm)
    n_out /= np.maximum(np.hypot(n_out[:, 0], n_out[:, 1])[:, None], 1e-9)

    b_xy = all_xy[b_verts_u]
    b_xy_f = xy_front[b_verts_u]
    b_xy_b = xy_back[b_verts_u]
    zf_b = zf[b_verts_u]
    zb_b = zb[b_verts_u]
    avail = np.maximum(zf_b - zb_b, 1.2)
    has_flare = (xy_warp_fn is not None) and (abs(flare_s_back - flare_s_front) > 1e-5)

    def _side_base_xy(z_r: np.ndarray) -> np.ndarray:
        if not has_flare:
            return b_xy_f
        # Normalized progression t in [0, 1] from front mating face (zf_b) to rear face (zb_b)
        t_raw = np.clip((zf_b - z_r) / np.maximum(zf_b - zb_b, 1e-3), 0.0, 1.0)
        # Keep first flare_start_t perpendicular to headset mating mount when starting at front (flare_s_front == 0)
        if flare_s_front <= 1e-4 and flare_start_t > 1e-3:
            w = _smootherstep((t_raw - flare_start_t) / max(1.0 - flare_start_t, 0.2))
        else:
            w = t_raw
        return b_xy_f + w[:, None] * (b_xy_b - b_xy_f)

    ring_verts_list = []
    ring_idx_list = [b_verts_u.astype(np.uint32)]
    next_v_off = 2 * n_pts

    def _push_ring(dr_r: np.ndarray, z_r: np.ndarray) -> None:
        nonlocal next_v_off
        xy_r = _side_base_xy(z_r) + dr_r[:, None] * n_out
        ring_verts_list.append(np.column_stack([xy_r[:, 0], xy_r[:, 1], z_r]))
        ring_idx_list.append(np.arange(next_v_off, next_v_off + n_b, dtype=np.uint32))
        next_v_off += n_b

    if apply_edge_round and edge_round_mm >= 0.25:
        dr_max = np.minimum(0.55, 0.36 * avail)
        ch_r = np.minimum(dr_max, 0.22 * avail)
        is_eye_b = d_eye[b_verts_u] < d_out[b_verts_u]
        eye_temple_w = (
            0.5 * (1.0 + np.tanh((np.abs(b_xy[:, 0]) - 46.0) / 4.5))
            * np.exp(-0.5 * ((b_xy[:, 1] - (-3.0)) / 9.5) ** 2)
        )
        nose_arch_b = (
            0.5 * (1.0 + np.tanh((22.0 - np.abs(b_xy[:, 0])) / 3.5))
            * 0.5 * (1.0 + np.tanh(((-6.0) - b_xy[:, 1]) / 3.5))
        )
        dz_out_target = 0.95 + 0.80 * nose_arch_b
        dz_eye_target = 2.15 + 1.05 * eye_temple_w
        dz_target = np.where(is_eye_b, dz_eye_target, dz_out_target)
        dz_max = np.minimum(dz_target, 0.45 * avail)
        z_front_sh = zf_b - ch_r
        z_tan = np.minimum(zb_b + dz_max, z_front_sh - 0.15)
        z_mid = 0.5 * (z_front_sh + z_tan)

        _push_ring(0.500 * dr_max, zf_b - 0.134 * ch_r)
        _push_ring(0.866 * dr_max, zf_b - 0.500 * ch_r)
        _push_ring(dr_max, z_front_sh)
        _push_ring(dr_max, z_mid)
        _push_ring(dr_max, z_tan)

        if grad_z_grid is not None:
            gx_dz, gy_dz, gx0_g, gy0_g, gs_g = grad_z_grid
            bx_i = (b_xy[:, 0] - gx0_g) / gs_g
            by_i = (b_xy[:, 1] - gy0_g) / gs_g
            dzdx_b = ndimage.map_coordinates(gx_dz, [by_i, bx_i], order=1, mode="nearest")
            dzdy_b = ndimage.map_coordinates(gy_dz, [by_i, bx_i], order=1, mode="nearest")
            s_b = dzdx_b * n_out[:, 0] + dzdy_b * n_out[:, 1]
        else:
            s_b = np.zeros(n_b, dtype=np.float64)
        s_b = np.clip(s_b, -0.95, 1.80)
        for _ in range(3):
            s_acc = np.zeros(n_b, dtype=np.float64)
            s_cnt = np.zeros(n_b, dtype=np.float64)
            np.add.at(s_acc, ba, s_b[bb])
            np.add.at(s_acc, bb, s_b[ba])
            np.add.at(s_cnt, ba, 1.0)
            np.add.at(s_cnt, bb, 1.0)
            s_b = 0.5 * s_b + 0.5 * (s_acc / np.maximum(s_cnt, 1.0))

        dz_span = np.maximum(z_tan - zb_b, 0.05)
        bez_a = 0.5523
        bez_b = 0.5523
        p0_r, p0_z = np.zeros_like(dr_max), zb_b
        p1_r = bez_a * dr_max
        p1_z = np.minimum(zb_b + bez_a * dr_max * s_b, z_tan - 0.18 * dz_span)
        p2_r = dr_max
        p2_z = z_tan - bez_b * dz_span
        p3_r, p3_z = dr_max, z_tan

        u_dense = np.linspace(0.0, 1.0, 33)[:, None]
        mu = 1.0 - u_dense
        r_d = (mu**3) * p0_r + 3.0 * (mu**2) * u_dense * p1_r + 3.0 * mu * (u_dense**2) * p2_r + (u_dense**3) * p3_r
        z_d = (mu**3) * p0_z + 3.0 * (mu**2) * u_dense * p1_z + 3.0 * mu * (u_dense**2) * p2_z + (u_dense**3) * p3_z
        dr_seg = np.diff(r_d, axis=0)
        dz_seg = np.diff(z_d, axis=0)
        seg_len = np.hypot(dr_seg, dz_seg)
        cum_len = np.vstack([np.zeros((1, n_b)), np.cumsum(seg_len, axis=0)])
        cum_len /= np.maximum(cum_len[-1:, :], 1e-9)
        seg_ang = np.arctan2(dz_seg, np.maximum(dr_seg, 1e-9))
        d_ang = np.abs(np.diff(seg_ang, axis=0))
        seg_turn = np.zeros_like(seg_len)
        seg_turn[:-1] += 0.5 * d_ang
        seg_turn[1:] += 0.5 * d_ang
        cum_turn = np.vstack([np.zeros((1, n_b)), np.cumsum(seg_turn, axis=0)])
        cum_turn /= np.maximum(cum_turn[-1:, :], 1e-9)
        s_param = 0.78 * cum_turn + 0.22 * cum_len
        col_idx = np.arange(n_b)
        n_wrap_rings = 8
        for step_i in range(n_wrap_rings, 0, -1):
            target_s = step_i / float(n_wrap_rings + 1)
            k0 = np.clip(np.sum(s_param < target_s, axis=0) - 1, 0, 31)
            k1 = k0 + 1
            s0 = s_param[k0, col_idx]
            s1 = s_param[k1, col_idx]
            frac = np.clip((target_s - s0) / np.maximum(s1 - s0, 1e-9), 0.0, 1.0)
            dr_k = r_d[k0, col_idx] + frac * (r_d[k1, col_idx] - r_d[k0, col_idx])
            z_k = z_d[k0, col_idx] + frac * (z_d[k1, col_idx] - z_d[k0, col_idx])
            _push_ring(dr_k, z_k)
    else:
        dr_flat = np.minimum(0.55, 0.28 * avail)
        ch_z = np.minimum(max(float(front_chamfer_mm), 0.35), 0.22 * avail)
        _push_ring(0.500 * dr_flat, zf_b - 0.134 * ch_z)
        _push_ring(0.866 * dr_flat, zf_b - 0.500 * ch_z)
        _push_ring(dr_flat, zf_b - ch_z)
        # Extra intermediate side rings keep wide-forehead flared carrier walls glass-smooth!
        if has_flare:
            for frac_w in (0.25, 0.50, 0.75):
                _push_ring(dr_flat, zf_b - ch_z - frac_w * ((zf_b - ch_z) - (zb_b + ch_z)))
        else:
            _push_ring(dr_flat, 0.5 * (zf_b + zb_b))
        _push_ring(dr_flat, zb_b + ch_z)

    ring_idx_list.append((b_verts_u + n_pts).astype(np.uint32))

    verts = np.vstack([v_front, v_back] + ring_verts_list).astype(np.float64)

    f_front = tris_2d.astype(np.uint32)
    f_back = (tris_2d[:, [0, 2, 1]] + n_pts).astype(np.uint32)
    side_tris = []
    for k in range(len(ring_idx_list) - 1):
        r0 = ring_idx_list[k]
        r1 = ring_idx_list[k + 1]
        a0, b0 = r0[ba], r0[bb]
        a1, b1 = r1[ba], r1[bb]
        side_tris.append(np.column_stack([b0, a0, a1]))
        side_tris.append(np.column_stack([b0, a1, b1]))

    faces = np.vstack([f_front, f_back] + side_tris).astype(np.uint32)

    man = mf.Manifold(mf.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces))
    if man.volume() < 0:
        faces = faces[:, ::-1]
        man = mf.Manifold(mf.Mesh(vert_properties=verts.astype(np.float32), tri_verts=faces))
    return man


def _polygon_to_extruded_manifold(poly: shg.Polygon, z_lo: float, z_hi: float) -> mf.Manifold:
    """Extrude a Shapely Polygon (with arbitrary holes) cleanly via Manifold3D CrossSection."""
    if isinstance(poly, shg.MultiPolygon):
        poly = max(poly.geoms, key=lambda g: g.area)

    def _orient_ring(coords, ccw: bool) -> list[list[float]]:
        arr = np.asarray(coords, dtype=np.float64)
        if len(arr) >= 2 and np.allclose(arr[0], arr[-1]):
            arr = arr[:-1]
        return _orient_ccw(arr, ccw=ccw).tolist()

    rings = [_orient_ring(poly.exterior.coords, ccw=True)]
    for interior in poly.interiors:
        rings.append(_orient_ring(interior.coords, ccw=False))
    cs = mf.CrossSection(rings)
    return mf.Manifold.extrude(cs, float(z_hi - z_lo), 1).translate([0.0, 0.0, float(z_lo)])


def _heightfield_solid(xs: np.ndarray, ys: np.ndarray, z_grid: np.ndarray, z_cap: float, keep_below: bool = True) -> mf.Manifold:
    """Watertight heightfield box solid (used for 2-part silicone mold parting)."""
    ny, nx = z_grid.shape
    gx, gy = np.meshgrid(xs, ys)
    n_top = ny * nx
    verts = np.vstack([
        np.column_stack([gx.ravel(), gy.ravel(), z_grid.ravel()]),
        np.column_stack([gx.ravel(), gy.ravel(), np.full(n_top, float(z_cap), dtype=np.float64)]),
    ]).astype(np.float32)

    iy = np.arange(ny - 1, dtype=np.uint32)[:, None]
    ix = np.arange(nx - 1, dtype=np.uint32)[None, :]
    a = (iy * nx + ix).ravel()
    b, c, d = a + 1, a + nx + 1, a + nx

    if keep_below:
        f_surf = np.vstack([np.column_stack([a, b, c]), np.column_stack([a, c, d])])
        f_cap = np.vstack([np.column_stack([a + n_top, c + n_top, b + n_top]), np.column_stack([a + n_top, d + n_top, c + n_top])])
    else:
        f_surf = np.vstack([np.column_stack([a, c, b]), np.column_stack([a, d, c])])
        f_cap = np.vstack([np.column_stack([a + n_top, b + n_top, c + n_top]), np.column_stack([a + n_top, c + n_top, d + n_top])])

    def _skirt(idx_edge: np.ndarray, flip: bool) -> np.ndarray:
        p0, p1 = idx_edge[:-1], idx_edge[1:]
        q0, q1 = p0 + n_top, p1 + n_top
        if flip:
            return np.vstack([np.column_stack([p0, q1, p1]), np.column_stack([p0, q0, q1])])
        return np.vstack([np.column_stack([p0, p1, q1]), np.column_stack([p0, q1, q0])])

    bot_e = np.arange(nx, dtype=np.uint32)
    right_e = np.arange(ny, dtype=np.uint32) * nx + (nx - 1)
    top_e = (ny - 1) * nx + np.arange(nx - 1, -1, -1, dtype=np.uint32)
    left_e = np.arange(ny - 1, -1, -1, dtype=np.uint32) * nx
    f_sides = np.vstack([_skirt(e, keep_below) for e in (bot_e, right_e, top_e, left_e)])
    faces = np.vstack([f_surf, f_cap, f_sides]).astype(np.uint32)
    man = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces))
    if man.volume() < 0:
        faces = faces[:, ::-1]
        man = mf.Manifold(mf.Mesh(vert_properties=verts, tri_verts=faces))
    return man


# --------------------------------------------------------------------------- Face-Surface Sampling & Conditioning
def _sample_face_surface(
    face_mesh_path: str | Path,
    xs: np.ndarray,
    ys: np.ndarray,
    prof: dict[str, Any],
    cfg: dict,
    transform_4x4: np.ndarray | None = None,
) -> tuple[np.ndarray, dict]:
    """Raycast placed face scan onto (ys, xs) grid and apply hairline guard, symmetry, smoothness & squeeze."""
    m = read_mesh(face_mesh_path)
    if transform_4x4 is not None:
        m.transform(np.asarray(transform_4x4, dtype=np.float64))

    tm = trimesh.Trimesh(vertices=m.vertices, faces=m.faces, process=False)
    sc = RaycastingScene.from_trimesh(tm)
    ny, nx = len(ys), len(xs)
    gx, gy = np.meshgrid(xs, ys)

    origins = np.column_stack([gx.ravel(), gy.ravel(), np.full(ny * nx, 60.0, dtype=np.float32)]).astype(np.float32)
    dirs = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (ny * nx, 1))
    rays = np.hstack([origins, dirs]).astype(np.float32)
    try:
        res = sc.cast_rays(rays)
    finally:
        sc.close()

    t_hit = np.asarray(res["t_hit"], dtype=np.float64).reshape(ny, nx)
    hit_ok = np.isfinite(t_hit) & (t_hit > 0.0) & (t_hit < 140.0)
    z_skin = np.where(hit_ok, 60.0 - t_hit, np.nan)
    valid = hit_ok & (z_skin > -58.0) & (z_skin < 35.0)
    if not np.any(valid):
        raise RuntimeError(f"Face scan did not intersect the {prof['name']} facial envelope. Check scan alignment.")

    _, nn_idx = ndimage.distance_transform_edt(~valid, return_indices=True)
    z_filled = z_skin[nn_idx[0], nn_idx[1]]

    hair_warning = False
    hair_pct = 0.0
    if bool(cfg.get("hairline_guard", True)):
        ss = prof.get("sweet_spot") or {}
        by0, by1 = ss.get("brow_y_band", (14.0, 34.0))
        brow_band = valid & (gy >= float(by0)) & (gy <= float(by1)) & (np.abs(gx) <= 58.0)
        if np.sum(brow_band) > 30:
            step_mm = float(xs[1] - xs[0])
            win = max(5, int(round(8.0 / max(step_mm, 0.3))) | 1)
            z_ref = ndimage.percentile_filter(z_filled, percentile=20, size=(win, win))
            spike = brow_band & ((z_filled - z_ref) > 2.8)
            hair_pct = float(100.0 * np.sum(spike) / max(int(np.sum(brow_band)), 1))
            if hair_pct > 8.0:
                hair_warning = True
            z_filled = np.where(spike, z_ref + 0.8, z_filled)

    dist_out = ndimage.distance_transform_edt(~valid) * float(xs[1] - xs[0])
    z_filled = z_filled - 0.12 * np.minimum(dist_out, 18.0)

    sym = float(np.clip(cfg.get("symmetry_blend", 0.0), 0.0, 1.0))
    if sym > 1e-4:
        z_filled = (1.0 - sym) * z_filled + sym * (0.5 * (z_filled + z_filled[:, ::-1]))

    smooth = float(np.clip(cfg.get("surface_smoothness", 0.60), 0.0, 1.0))
    step_mm = float(xs[1] - xs[0])
    sigma_mm = 1.0 + 3.6 * smooth
    z_smooth = ndimage.gaussian_filter(z_filled, sigma=sigma_mm / max(step_mm, 0.2))

    squeeze = float(cfg.get("squeeze_mm", 0.0))
    temple_sq = float(cfg.get("temple_squeeze_mm", 0.0))
    temple_w = np.clip((np.abs(gx) - 40.0) / 18.0, 0.0, 1.0)
    # Face extends toward -Z (behind headset at +Z), so +squeeze pushes cushion deeper into soft tissue (snugger)
    z_face = z_smooth - squeeze - temple_sq * temple_w

    meta = {
        "hair_warning": hair_warning,
        "hair_coverage_pct": round(hair_pct, 1),
        "bilateral_hair_pct": round(hair_pct, 1),
        "face_z_range": [round(float(np.min(z_face)), 2), round(float(np.max(z_face)), 2)],
    }
    return z_face, meta


# --------------------------------------------------------------------------- Pluggable Mount Adapters (Magnetic / Rigid Clip Shell)
def _apply_mount_adapter(
    solid: mf.Manifold,
    prof: dict[str, Any],
    z_front_fn: Callable[[np.ndarray | float, np.ndarray | float], np.ndarray],
    cfg: dict,
    side: str = "front",
    z_shift: float = 0.0,
) -> mf.Manifold:
    """Attach the headset's declarative mount hardware (magnetic bosses/pockets OR rigid snap-clip shell)."""
    spec = prof.get("conformal_spec") or {}
    mspec = spec.get("mount_spec") or {}
    mtype = str(mspec.get("type") or prof.get("mount_type") or "magnetic")

    if mtype == "clip_shell":
        shell_name = mspec.get("mount_shell_stl")
        if not shell_name or side != "front":
            return solid
        p = resolve_headset_pack(prof["id"]) / str(shell_name)
        if not p.is_file():
            return solid
        tm = trimesh.load(str(p), force="mesh", process=True)
        tm.merge_vertices()
        tm.remove_unreferenced_vertices()
        clip_m = mf.Manifold(
            mf.Mesh(
                vert_properties=np.asarray(tm.vertices, dtype=np.float32),
                tri_verts=np.asarray(tm.faces, dtype=np.uint32),
            )
        )
        # Guard against multi-shell or debris-contaminated clip STLs before boolean union
        comps = clip_m.decompose()
        if len(comps) > 1:
            clip_m = max(comps, key=lambda c: c.volume())
        if abs(z_shift) > 1e-6:
            clip_m = clip_m.translate([0.0, 0.0, float(z_shift)])
        merged = solid + clip_m
        m_comps = merged.decompose()
        if len(m_comps) > 1:
            merged = max(m_comps, key=lambda c: c.volume())
        return merged

    # Magnetic socket mount (BSB 6x, Valve Index 4x stepped posts, etc.)
    sockets = list(mspec.get("sockets") or BSB_FACTORY_MAGNETS)
    tol = float(cfg.get("fit_tolerance_mm", 0.0))
    mag_d = float(np.clip(float(cfg.get("magnet_d", 3.25)) + tol, 2.2, 8.5))
    mag_depth = float(np.clip(float(cfg.get("magnet_depth", 2.20)), 0.8, 8.5))
    rad = 0.5 * mag_d
    default_boss_r = max(rad + 1.05, 2.65)

    bosses = []
    cutters = []
    for m in sockets:
        mx, my, zf = float(m["x"]), float(m["y"]), float(m["z_face"]) + float(z_shift)
        boss_r = float(m.get("boss_r", default_boss_r))
        z_surf = float(np.asarray(z_front_fn(mx, my)).reshape(-1)[0]) + float(z_shift)
        if side == "front":
            if zf > z_surf + 0.30:
                h_cyl = (zf - 0.45) - (z_surf - 2.6)
                r_base = boss_r if m.get("straight_peg") else (boss_r + 0.35)
                b1 = mf.Manifold.cylinder(h_cyl, r_base, boss_r, 36, center=False).translate([mx, my, z_surf - 2.6])
                b2 = mf.Manifold.cylinder(0.45, boss_r, boss_r - 0.35, 36, center=False).translate([mx, my, zf - 0.45])
                bosses.extend([b1, b2])
            c1 = mf.Manifold.cylinder(mag_depth + 2.5, rad, rad, 36, center=False).translate([mx, my, zf - mag_depth])
            c2 = mf.Manifold.cylinder(0.38, rad, rad + 0.25, 36, center=False).translate([mx, my, zf - 0.22])
            cutters.extend([c1, c2])
        else:
            c1 = mf.Manifold.cylinder(mag_depth + 2.5, rad, rad, 36, center=False).translate([mx, my, zf - 2.5])
            c2 = mf.Manifold.cylinder(0.38, rad + 0.25, rad, 36, center=False).translate([mx, my, zf - 0.16])
            cutters.extend([c1, c2])

    if side == "front":
        for p in (mspec.get("alignment_pins") or []):
            px, py = float(p["x"]), float(p["y"])
            pr = 0.5 * float(p.get("pin_d", 2.80))
            z_tip = float(p["pin_tip_z"]) + float(z_shift)
            z_surf = float(np.asarray(z_front_fn(px, py)).reshape(-1)[0]) + float(z_shift)
            z_base = z_surf - 2.6
            cham = min(0.60, 0.35 * pr)
            h_cyl = max(0.5, (z_tip - z_base) - cham)
            bosses.append(mf.Manifold.cylinder(h_cyl, pr, pr, 32, center=False).translate([px, py, z_base]))
            bosses.append(mf.Manifold.cylinder(cham, pr, max(0.4, pr - cham), 32, center=False).translate([px, py, z_base + h_cyl]))

    if bosses:
        solid = solid + mf.Manifold.batch_boolean(bosses, mf.OpType.Add)
    if cutters:
        solid = solid - mf.Manifold.batch_boolean(cutters, mf.OpType.Add)
    return solid


def _enforce_mount_backing(
    z_back: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    prof: dict[str, Any],
    cfg: dict,
    min_backing_mm: float = 1.4,
) -> np.ndarray:
    """Smoothly guarantee >= min_backing_mm of solid wall behind every magnetic socket (zero bleed-through)."""
    spec = prof.get("conformal_spec") or {}
    mspec = spec.get("mount_spec") or {}
    if str(mspec.get("type") or prof.get("mount_type") or "magnetic") != "magnetic":
        return z_back
    sockets = list(mspec.get("sockets") or BSB_FACTORY_MAGNETS)
    mag_depth = float(cfg.get("magnet_depth", 2.20))
    mag_r = 0.5 * float(cfg.get("magnet_d", 3.25)) + 1.8
    gx, gy = np.meshgrid(xs, ys)
    out = z_back.copy()
    for m in sockets:
        mx, my, zf = float(m["x"]), float(m["y"]), float(m["z_face"])
        z_limit = zf - mag_depth - float(min_backing_mm)
        r = np.hypot(gx - mx, gy - my)
        w = np.clip((mag_r + 5.0 - r) / 5.0, 0.0, 1.0)
        w = w * w * (3.0 - 2.0 * w)
        out = (1.0 - w) * out + w * np.minimum(out, z_limit)
    return out


# --------------------------------------------------------------------------- Automatic Medial Peg Placement
def _is_open_nose_cutout_enabled(cfg: dict, prof: dict[str, Any]) -> bool:
    """Resolve whether the face-side open nose cutout is active for this build."""
    if bool((prof.get("capabilities") or {}).get("open_nose_only", False)):
        return True
    default_open = bool(prof.get("default_open_nose_cutout", prof.get("family") == "meta"))
    if "open_nose_cutout" in cfg and cfg["open_nose_cutout"] is not None:
        return bool(cfg["open_nose_cutout"])
    return default_open


def _estimate_open_nose_cutout_bounds(
    z_face_grid: np.ndarray | None,
    xs: np.ndarray | None,
    ys: np.ndarray | None,
) -> tuple[float, float]:
    """Estimate adaptive (half_w_mm, y_top_mm) for the open nose cutout from the 3D face scan."""
    half_w = 19.5
    y_top = -13.0
    if z_face_grid is None or xs is None or ys is None:
        return half_w, y_top
    gx, gy = np.meshgrid(xs, ys)
    m_ch = (np.abs(xs) >= 24.0) & (np.abs(xs) <= 34.0)
    if np.any(m_ch):
        z_cheek = np.median(z_face_grid[:, m_ch], axis=1, keepdims=True)
        nose_mask = (
            ((z_face_grid - z_cheek) > 4.0)
            & (np.abs(gx) <= 22.0)
            & (gy >= -42.0)
            & (gy <= -12.0)
        )
        if np.any(nose_mask):
            max_nx = float(np.percentile(np.abs(gx[nose_mask]), 95))
            half_w = float(np.clip(max_nx + 3.5, 17.5, 22.5))
    return half_w, y_top


def _build_open_nose_cutter(
    half_w: float,
    y_top: float,
    z_min: float,
    z_max: float,
) -> mf.Manifold:
    """Build a smooth rounded-tip open-C nose cutter that rounds both inner and lower cheek ends.

    Instead of a narrow-top diagonal wedge (which leaves sharp shark-fin horns on the inner
    eye rim), the sidewalls bow smoothly inward at mid-cheek (y ~ -39 mm) and flare gently
    outward toward both the inner eye rim and bottom cheek edge, leaving soft rounded C-tips.
    """
    hw = float(half_w)
    yt = float(y_top)
    y_mid = min(yt - 18.0, -39.0)
    # Sample smooth C-tip rounding curve from bottom (-70 mm) up to y_top
    ys_wall = np.linspace(-72.0, yt, 41)
    # Parabolic/cosine flare: narrowest (hw - 1.5 mm) at mid-cheek, flaring smoothly +6.5 mm
    # at the inner eye rim and +4.5 mm at the lower cheek edge to round off sharp corners
    dy = ys_wall - y_mid
    flare = np.where(
        dy >= 0.0,
        6.5 * np.minimum(1.0, (np.maximum(0.0, dy) / max(yt - y_mid, 10.0)) ** 1.8),
        4.5 * np.minimum(1.0, (np.maximum(0.0, -dy) / 14.0) ** 1.8),
    )
    xs_right = (hw - 1.0) + flare
    pts = []
    # Bottom bar -> right curved wall (bottom to top) -> top bar -> left curved wall (top to bottom)
    pts.append((float(xs_right[0]), -120.0))
    for xw, yw in zip(xs_right, ys_wall):
        pts.append((float(xw), float(yw)))
    for xw, yw in zip(xs_right[::-1], ys_wall[::-1]):
        pts.append((-float(xw), float(yw)))
    pts.append((-float(xs_right[0]), -120.0))
    poly = shg.Polygon(pts).buffer(0)
    return _polygon_to_extruded_manifold(poly, float(z_min), float(z_max))


def _audit_closed_loop_nose_clearance(
    placed_face_mesh: Path,
    manifolds: list[mf.Manifold],
    nose_x_lim: float = 16.0,
    nose_y_range: tuple[float, float] = (-40.0, -12.0),
) -> float | None:
    """Measure real 3D nose clearance (mm, positive = air gap, negative = collision) against final interface."""
    try:
        face_tm = trimesh.load(placed_face_mesh, force="mesh")
        if not isinstance(face_tm, trimesh.Trimesh) or len(face_tm.vertices) == 0:
            return None
        v = np.asarray(face_tm.vertices, dtype=np.float64)
        mask = (
            (np.abs(v[:, 0]) <= float(nose_x_lim))
            & (v[:, 1] >= float(nose_y_range[0]))
            & (v[:, 1] <= float(nose_y_range[1]))
        )
        if not np.any(mask):
            return None
        nose_v = v[mask]
        # Keep front-facing surface points only (exclude back of head if full head scan)
        z_cut = float(np.max(nose_v[:, 2])) - 30.0
        nose_v = nose_v[nose_v[:, 2] >= z_cut]
        if len(nose_v) == 0:
            return None
        if len(nose_v) > 350:
            idx = np.linspace(0, len(nose_v) - 1, 350, dtype=np.int64)
            nose_v = nose_v[idx]

        from scipy.spatial import cKDTree

        def _points_inside_watertight_mesh(pts: np.ndarray, verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
            """Exact vectorized +Z ray-parity inside/outside test (zero rtree dependency)."""
            tris = verts[faces]  # (F, 3, 3)
            # Fast XY AABB cull to triangles overlapping the nose query box
            px_min, px_max = float(pts[:, 0].min()), float(pts[:, 0].max())
            py_min, py_max = float(pts[:, 1].min()), float(pts[:, 1].max())
            tx_min = tris[:, :, 0].min(axis=1)
            tx_max = tris[:, :, 0].max(axis=1)
            ty_min = tris[:, :, 1].min(axis=1)
            ty_max = tris[:, :, 1].max(axis=1)
            keep = (tx_max >= px_min) & (tx_min <= px_max) & (ty_max >= py_min) & (ty_min <= py_max)
            if not np.any(keep):
                return np.zeros(len(pts), dtype=bool)
            t = tris[keep]
            v0 = t[:, 0, :]
            e1 = t[:, 1, :] - v0
            e2 = t[:, 2, :] - v0
            # Small irrational XY jitter prevents rays from hitting exact triangle edges/vertices
            px = pts[:, 0:1] + 1.37e-6
            py = pts[:, 1:2] + 2.91e-6
            pz = pts[:, 2:3]
            dx = px - v0[None, :, 0]
            dy = py - v0[None, :, 1]
            det = e1[None, :, 0] * e2[None, :, 1] - e1[None, :, 1] * e2[None, :, 0]
            valid_det = np.abs(det) > 1e-12
            safe_det = np.where(valid_det, det, 1.0)
            u = (dx * e2[None, :, 1] - dy * e2[None, :, 0]) / safe_det
            v_b = (e1[None, :, 0] * dy - e1[None, :, 1] * dx) / safe_det
            in_tri = valid_det & (u >= 0.0) & (v_b >= 0.0) & ((u + v_b) <= 1.0)
            z_hit = v0[None, :, 2] + u * e1[None, :, 2] + v_b * e2[None, :, 2]
            hits = np.sum(in_tri & (z_hit > pz), axis=1)
            return (hits % 2) == 1

        min_clear = float("inf")
        for man in manifolds:
            if man is None or man.is_empty():
                continue
            mm = man.to_mesh()
            verts = np.asarray(mm.vert_properties[:, :3], dtype=np.float64)
            faces = np.asarray(mm.tri_verts, dtype=np.int64)
            if len(faces) == 0:
                continue
            tri_c = verts[faces].mean(axis=1)
            surf_pts = np.vstack([verts, tri_c])
            tree = cKDTree(surf_pts)
            dists, _ = tree.query(nose_v, k=1)
            inside = _points_inside_watertight_mesh(nose_v, verts, faces)
            signed_clear = np.where(inside, -dists, dists)
            clear = float(np.min(signed_clear))
            if clear < min_clear:
                min_clear = clear
        return None if not np.isfinite(min_clear) else round(min_clear, 2)
    except Exception:
        return None


def _auto_place_pegs(
    ring_poly: shg.Polygon,
    prof: dict[str, Any],
    xy_warp_fn: Callable[[np.ndarray, float], np.ndarray] | None = None,
    flare_s_split: float = 0.0,
    min_edge_margin: float = 3.0,
    min_sock_dist: float = 5.5,
    nose_cutout_xy: tuple[float, float] | None = None,
) -> list[tuple[float, float]]:
    """Compute balanced L/R-symmetric peg or magnet locations along the carrier rim, avoiding headset magnet pockets."""
    if prof.get("family") == "bsb" and xy_warp_fn is None:
        return [
            (-36.0,  21.0), (  0.0,  20.0), ( 36.0,  21.0),
            (-56.0,   4.0), ( 56.0,   4.0),
            (-36.0, -25.0), ( 36.0, -25.0),
        ]
    # Generic parametric peg/magnet placement along eroded ring centerline (works for ANY headset & flared wide carrier!).
    # Uses normalized ellipse coordinates + strict bilateral L/R mirror symmetry so sites are evenly distributed
    # around the entire perimeter (zero brow bunching, zero off-center drift) and always populate thinner temple/cheek
    # walls via a per-sector centerline fallback (which automatically receives watertight coaxial bosses when needed).
    bx0, by0, bx1, by1 = ring_poly.bounds
    cx = 0.5 * (bx0 + bx1)
    cy = 0.5 * (by0 + by1)
    rx = max(0.5 * (bx1 - bx0), 1.0)
    ry = max(0.5 * (by1 - by0), 1.0)
    is_sym_x = abs(cx) <= 1.5

    def _sample_pool(margin_mm: float) -> np.ndarray:
        poly = ring_poly.buffer(-float(margin_mm), join_style=1) if margin_mm > 0.0 else ring_poly
        if poly.is_empty:
            return np.empty((0, 2), dtype=np.float64)
        pbx0, pby0, pbx1, pby1 = poly.bounds
        step_mm = 0.85 if poly.area < 900.0 else 1.25
        gx = np.arange(pbx0, pbx1 + step_mm, step_mm)
        gy = np.arange(pby0, pby1 + step_mm, step_mm)
        XX, YY = np.meshgrid(gx, gy)
        pts = np.column_stack([XX.ravel(), YY.ravel()])
        pts = pts[_contains_xy(poly, pts[:, 0], pts[:, 1])]
        if nose_cutout_xy is not None and len(pts) > 0:
            nhw, ny_top = float(nose_cutout_xy[0]), float(nose_cutout_xy[1])
            keep = ~((np.abs(pts[:, 0]) < nhw + 4.5) & (pts[:, 1] < ny_top + 4.5))
            pts = pts[keep]
        return pts

    # Primary pool respects full min_edge_margin; secondary centerline pools rescue thinner temples/cheeks (e.g. 6x3 mm magnets)
    pools: list[np.ndarray] = []
    for m_try in (float(min_edge_margin), min(float(min_edge_margin), 2.2), 1.35, 0.70):
        if pools and any(abs(m_try - prev_m) < 0.15 for prev_m in [float(min_edge_margin), 2.2, 1.35, 0.70][:len(pools)]):
            continue
        p = _sample_pool(m_try)
        if len(p) > 0:
            pools.append(p)
    if not pools:
        return []

    sockets = ((prof.get("conformal_spec") or {}).get("mount_spec") or {}).get("sockets") or []
    sock_xy = np.array([[float(m["x"]), float(m["y"])] for m in sockets], dtype=np.float64) if sockets else None
    bdy = ring_poly.boundary

    def _safe_from_sockets(cand: np.ndarray, check_mirror: bool = False) -> np.ndarray:
        if sock_xy is None or len(cand) == 0:
            return cand
        d_sock = np.min(np.hypot(cand[:, None, 0] - sock_xy[None, :, 0], cand[:, None, 1] - sock_xy[None, :, 1]), axis=1)
        m_ok = d_sock >= float(min_sock_dist)
        if check_mirror:
            d_sock_m = np.min(np.hypot((-cand[:, None, 0]) - sock_xy[None, :, 0], cand[:, None, 1] - sock_xy[None, :, 1]), axis=1)
            m_ok = m_ok & (d_sock_m >= float(min_sock_dist))
        safe = cand[m_ok]
        return safe if len(safe) else cand

    def _pick_sector_pt(deg: float, lock_center: bool = False, require_pos_x: bool = False) -> tuple[float, float] | None:
        for pool in pools:
            angs = np.degrees(np.arctan2((pool[:, 1] - cy) / ry, (pool[:, 0] - cx) / rx))
            diff = np.abs(((angs - deg + 180.0) % 360.0) - 180.0)
            if lock_center:
                cand_mask = (np.abs(pool[:, 0] - (0.0 if is_sym_x else cx)) <= 1.25) & (pool[:, 1] > cy)
                cand = pool[cand_mask]
                if len(cand) == 0:
                    cand = pool[diff <= 8.0]
            else:
                cand_mask = diff <= 7.5
                if require_pos_x:
                    cand_mask = cand_mask & (pool[:, 0] >= 2.0)
                cand = pool[cand_mask]
            if len(cand) == 0:
                continue
            cand = _safe_from_sockets(cand, check_mirror=(require_pos_x and is_sym_x))
            cand_angs = np.degrees(np.arctan2((cand[:, 1] - cy) / ry, (cand[:, 0] - cx) / rx))
            cand_diff = np.abs(((cand_angs - deg + 180.0) % 360.0) - 180.0)
            # Balance radial wall centering against angular sector centering (prevents drifting to wedge edge on flat brow!)
            best_i = max(
                range(len(cand)),
                key=lambda i: bdy.distance(shg.Point(float(cand[i, 0]), float(cand[i, 1]))) - 0.35 * float(cand_diff[i]),
            )
            px, py = float(cand[best_i, 0]), float(cand[best_i, 1])
            if lock_center and is_sym_x:
                px = 0.0
            return (px, py)
        return None

    raw_sites: list[tuple[float, float]] = []
    # 1) Exact center-brow site (X = 0.0)
    c_pt = _pick_sector_pt(90.0, lock_center=True)
    if c_pt is not None:
        raw_sites.append(c_pt)
    # 2) 3 evenly-spaced bilateral pairs on normalized ellipse: outer brow (44 deg), lower-mid temple (-14 deg), lower cheek (-56 deg)
    for deg_pos in (44.0, -14.0, -56.0):
        pt_r = _pick_sector_pt(deg_pos, require_pos_x=True)
        if pt_r is not None:
            raw_sites.append(pt_r)
            if is_sym_x and ring_poly.contains(shg.Point(-pt_r[0], pt_r[1])):
                raw_sites.append((-pt_r[0], pt_r[1]))
            else:
                deg_neg = ((180.0 - deg_pos + 180.0) % 360.0) - 180.0
                pt_l = _pick_sector_pt(deg_neg, require_pos_x=False)
                if pt_l is not None:
                    raw_sites.append(pt_l)

    sites: list[tuple[float, float]] = []
    for px, py in raw_sites:
        pt_arr = np.array([[px, py]], dtype=np.float64)
        if xy_warp_fn is not None and flare_s_split > 1e-4:
            pt_arr = xy_warp_fn(pt_arr, flare_s_split)
        sites.append((float(pt_arr[0, 0]), float(pt_arr[0, 1])))
    return sites


# --------------------------------------------------------------------------- Closed-Loop Parametric 2-Part Silicone Mold
def _build_two_part_mold(
    cushion_man: mf.Manifold,
    outer_xy: np.ndarray,
    xs: np.ndarray,
    ys: np.ndarray,
    z_split_grid: np.ndarray,
    z_face_grid: np.ndarray,
    mold_core_pins: list[mf.Manifold] | None = None,
) -> tuple[mf.Manifold, mf.Manifold]:
    """Build a closed-loop, twin-eye-core 2-part ASA Silicone Cast Mold sized parametrically to outer_xy."""
    c_bb = cushion_man.bounding_box()
    z_min_c = float(c_bb[2]) - 5.5
    z_max_c = float(c_bb[5]) + 6.0

    outer_poly = shg.Polygon(outer_xy).buffer(0)
    ox0, oy0, ox1, oy1 = outer_poly.bounds
    hx = max(abs(ox0), abs(ox1))
    mold_box_poly = outer_poly.buffer(11.0, join_style=1).simplify(0.25, preserve_topology=True)

    # Parametrically derive 6 bolt holes & 4 alignment keys from the actual cushion silhouette!
    bolt_x = 0.87 * hx
    bolt_top_y = oy1 + 7.5
    bolt_bot_y = oy0 - 6.5
    bolt_mid_bot_y = oy0 + 0.35 * (oy1 - oy0) - 6.0
    bolt_sites = [
        (-bolt_x, bolt_top_y), (0.0, oy1 + 9.5), (bolt_x, bolt_top_y),
        (-bolt_x, bolt_bot_y), (0.0, min(bolt_mid_bot_y, -13.0)), (bolt_x, bolt_bot_y),
    ]
    key_x = hx + 7.5
    key_sites = [
        (-key_x, 0.5 * (oy0 + oy1) + 5.0), (key_x, 0.5 * (oy0 + oy1) + 5.0),
        (-0.44 * hx, oy1 + 9.0), (0.44 * hx, oy1 + 9.0),
    ]
    for bx, by in bolt_sites:
        mold_box_poly = mold_box_poly.union(shg.Point(bx, by).buffer(5.8, resolution=16))
    for kx, ky in key_sites:
        mold_box_poly = mold_box_poly.union(shg.Point(kx, ky).buffer(4.8, resolution=16))
    mold_box_poly = mold_box_poly.buffer(0)

    mold_block = _polygon_to_extruded_manifold(mold_box_poly, z_min_c, z_max_c)

    # Seat parting plane cleanly ~0.35 mm inside the cushion sidewall (never grazing the z_split front-face knife edge!)
    z_part = np.minimum(ndimage.gaussian_filter(z_split_grid, sigma=1.5) - 0.35, z_split_grid - 0.22)
    z_part = ndimage.gaussian_filter(z_part, sigma=0.8)
    part_lower = _heightfield_solid(xs, ys, z_part - 0.04, z_cap=z_min_c - 10.0, keep_below=True)
    part_upper = _heightfield_solid(xs, ys, z_part + 0.04, z_cap=z_max_c + 10.0, keep_below=False)

    if mold_core_pins:
        pins_u = mf.Manifold.batch_boolean(mold_core_pins, mf.OpType.Add)
        half_a = (mold_block ^ part_lower) - (cushion_man + pins_u)
        half_b = ((mold_block ^ part_upper) - cushion_man) + pins_u
        half_a = max(half_a.decompose(), key=lambda c: c.volume())
        half_b = max(half_b.decompose(), key=lambda c: c.volume())
    else:
        mold_with_cav = mold_block - cushion_man
        half_a = mold_with_cav ^ part_lower
        half_b = mold_with_cav ^ part_upper

    interp_part = RegularGridInterpolator((ys, xs), z_part, bounds_error=False, fill_value=float(np.median(z_part)))
    pins, sockets = [], []
    for kx, ky in key_sites:
        zp = float(interp_part([[ky, kx]])[0])
        pins.append(mf.Manifold.cylinder(4.2, 2.35, 2.10, 24, center=False).translate([kx, ky, zp - 3.4]))
        sockets.append(mf.Manifold.cylinder(4.8, 2.65, 2.45, 24, center=False).translate([kx, ky, zp - 4.0]))
    half_b = half_b + mf.Manifold.batch_boolean(pins, mf.OpType.Add)
    half_a = half_a - mf.Manifold.batch_boolean(sockets, mf.OpType.Add)
    half_a = half_a - half_b

    bolts = [
        mf.Manifold.cylinder(z_max_c - z_min_c + 10.0, 1.75, 1.75, 24, center=False).translate([bx, by, z_min_c - 5.0])
        for bx, by in bolt_sites
    ]
    bolt_union = mf.Manifold.batch_boolean(bolts, mf.OpType.Add)
    half_a = half_a - bolt_union
    half_b = half_b - bolt_union

    interp_face = RegularGridInterpolator((ys, xs), z_face_grid, bounds_error=False, fill_value=float(np.median(z_face_grid)))
    vents = []
    vent_y_inner = oy1 - 1.5
    vent_y_outer = oy1 - 3.5
    for vx, vy, vr in [
        (-0.34 * hx, vent_y_inner, 2.75), (0.34 * hx, vent_y_inner, 2.75),
        (-0.78 * hx, vent_y_outer, 1.45), (0.78 * hx, vent_y_outer, 1.45),
    ]:
        zf_v = float(interp_face([[vy, vx]])[0])
        zp_v = float(interp_part([[vy, vx]])[0])
        z_start = min(zf_v, zp_v) + 1.5
        vents.append(mf.Manifold.cylinder(z_max_c - z_start + 5.0, vr, vr + 0.6, 24, center=False).translate([vx, vy, z_start]))
    half_b = half_b - mf.Manifold.batch_boolean(vents, mf.OpType.Add)
    return half_a, half_b


# --------------------------------------------------------------------------- Fast Live Preview (~80-160 ms)
def build_fast_conformal_preview_stl(
    cfg: dict,
    face_mesh_path: str | Path,
    transform_4x4: np.ndarray | None = None,
) -> tuple[bytes, dict]:
    """Ultra-fast, glass-smooth live-slider preview STL for any closed-loop headset."""
    t0 = time.perf_counter()
    headset_id = normalize_headset_id(cfg.get("headset", "bsb2e"))
    prof = get_headset_profile(headset_id)
    grid = load_conformal_grid(headset_id)
    z_front_fn = make_z_front_evaluator(prof, grid)

    x_lim, y_lo, y_hi = _sampling_grid_bounds(grid, prof, cfg)
    xs = np.linspace(-x_lim, x_lim, 105, dtype=np.float64)
    ys = np.linspace(y_lo, y_hi, 51, dtype=np.float64)

    flare_out = float(cfg.get("flare_out_mm", 1.5))
    flare_in = float(cfg.get("flare_in_mm", 0.0))
    edge_round = float(cfg.get("edge_round_mm", 2.8))

    z_face_grid, face_meta = _sample_face_surface(face_mesh_path, xs, ys, prof, cfg, transform_4x4=transform_4x4)
    z_face_grid = _enforce_mount_backing(z_face_grid, xs, ys, prof, cfg, min_backing_mm=1.2)
    ring_poly, outer_xy, hole_xys = _extract_closed_ring_v2(
        grid, prof, flare_out_mm=flare_out, flare_in_mm=flare_in, spacing_mm=1.25,
        z_face_grid=z_face_grid, face_xs=xs, face_ys=ys,
    )
    temple_fl, brow_fl = _estimate_face_width_flare(prof, outer_xy, z_face_grid, xs, ys, cfg)
    mspec_p = (prof.get("conformal_spec") or {}).get("mount_spec") or {}
    is_clip_shell_p = (mspec_p.get("type") == "clip_shell") or (mspec_p.get("kind") == "clip_shell")
    fspec = (prof.get("conformal_spec") or {}).get("carrier_flare_spec") or {}
    if is_clip_shell_p and flare_out > 0.0:
        max_tf_p = float(fspec.get("max_temple_flare_mm", 12.0))
        max_bf_p = float(fspec.get("max_brow_flare_mm", 6.0))
        temple_fl = float(np.clip(temple_fl + flare_out, 0.0, max_tf_p))
        brow_fl = float(np.clip(brow_fl + 0.5 * flare_out, 0.0, max_bf_p))
    xy_warp = _make_xy_flare_warp(
        outer_xy, temple_fl, brow_fl,
        cheek_flare_floor=float(fspec.get("cheek_flare_floor", 0.35)),
        cheek_flare_y0=float(fspec.get("cheek_flare_y0", -18.0)),
        strap_arm_keepout=fspec.get("strap_arm_keepout"),
    )
    flare_start_t = float(fspec.get("flare_start_t", 0.16))
    interp_face = _clamped_grid_interp(xs, ys, z_face_grid, fill_value=float(np.median(z_face_grid)))

    body = _build_conformal_solid(
        ring_poly, outer_xy, hole_xys,
        z_front_fn=z_front_fn,
        z_back_fn=lambda x, y: interp_face(np.column_stack([y, x])),
        edge_round_mm=edge_round,
        min_wall_mm=3.0,
        interior_spacing_mm=2.2,
        xy_warp_fn=xy_warp,
        flare_s_front=0.0,
        flare_s_back=1.0 if xy_warp is not None else 0.0,
        flare_start_t=flare_start_t,
    )
    if _is_open_nose_cutout_enabled(cfg, prof):
        nhw, ny_top = _estimate_open_nose_cutout_bounds(z_face_grid, xs, ys)
        if is_clip_shell_p:
            nhw = min(nhw, 19.6)
        bb = body.bounding_box()
        z_cut_hi = float(bb[5]) + 8.0
        if z_cut_hi > float(bb[2]) + 1.0:
            body = body - _build_open_nose_cutter(nhw, ny_top, float(bb[2]) - 8.0, z_cut_hi)
    obs_keepout_p = _build_conformal_obstacle_keepout(prof, cfg, clearance_mm=0.25)
    if obs_keepout_p is not None:
        body = body - obs_keepout_p
    if is_clip_shell_p:
        body = _apply_mount_adapter(body, prof, z_front_fn, cfg, side="front", z_shift=0.0)

    mm = body.to_mesh()
    tm = trimesh.Trimesh(
        vertices=np.asarray(mm.vert_properties[:, :3], dtype=np.float64),
        faces=np.asarray(mm.tri_verts, dtype=np.int64),
        process=False,
    )
    buf = io.BytesIO()
    tm.export(buf, file_type="stl")
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return buf.getvalue(), {"elapsed_ms": elapsed_ms, "tris": int(len(tm.faces)), **face_meta}


def _build_brow_text(text: str, y_top: float, z_center: float, height_mm: float = 4.2, depth_mm: float = 0.65) -> mf.Manifold | None:
    """Build a crisp deboss text cutter along the top brow of a closed-loop cushion."""
    try:
        from matplotlib.font_manager import FontProperties
        from matplotlib.textpath import TextPath
    except Exception:
        return None
    tp = TextPath((0.0, 0.0), text, size=1.0, prop=FontProperties(family="DejaVu Sans", weight="bold"))
    polys = []
    for p in tp.to_polygons():
        if len(p) >= 3:
            poly = shg.Polygon(p).buffer(0)
            if not poly.is_empty and poly.area > 1e-6:
                polys.append(poly)
    if not polys:
        return None
    union = polys[0]
    for p in polys[1:]:
        union = union.symmetric_difference(p)
    union = union.buffer(0)
    if union.is_empty:
        return None
    b = union.bounds
    scale = min(height_mm / max(b[3] - b[1], 1e-3), 36.0 / max(b[2] - b[0], 1e-3))
    cx, cy = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    geoms = list(union.geoms) if isinstance(union, shg.MultiPolygon) else [union]
    solids = []
    for g in geoms:
        if g.area < 1e-5:
            continue
        def _xform(coords):
            arr = np.asarray(coords[:-1], dtype=np.float64)
            return np.column_stack([(arr[:, 0] - cx) * scale, (arr[:, 1] - cy) * scale + z_center])
        poly_xz = shg.Polygon(_xform(g.exterior.coords), [_xform(r.coords) for r in g.interiors]).buffer(0)
        if poly_xz.is_empty:
            continue
        solids.append(_polygon_to_extruded_manifold(poly_xz, -depth_mm, 3.0).rotate([-90.0, 0.0, 0.0]).translate([0.0, y_top, 0.0]))
    return mf.Manifold.batch_boolean(solids, mf.OpType.Add) if solids else None


# --------------------------------------------------------------------------- Main Unified Build Entrypoint
def generate_conformal_interface(
    cfg: dict,
    out_dir: Path,
    placed_face_mesh: Path | None = None,
    progress_cb: Callable[[str, int], None] | None = None,
) -> dict:
    """Generate production watertight STLs for ANY closed-loop conformal headset."""
    from .engine import export_verified_stl

    def prog(stage: str, pct: int):
        if progress_cb:
            progress_cb(stage, pct)

    t0 = time.perf_counter()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    headset_id = normalize_headset_id(cfg.get("headset", "bsb2e"))
    prof = get_headset_profile(headset_id)
    mode = str(cfg.get("mode", prof.get("default_mode", "custom_1piece_tpu")))
    quality = str(cfg.get("mesh_quality", "standard"))
    file_prefix = "bsb" if prof.get("family") == "bsb" else headset_id

    # Guard against unsupported mode (e.g., 1-piece TPU requested on a rigid clip-in Quest headset!)
    supported = prof.get("supported_modes") or ["custom_1piece_tpu", "custom_face"]
    if mode not in supported and mode != "stock_spacer":
        raise ValueError(f"Mode '{mode}' is not supported for {prof['name']} (supported: {', '.join(supported)}).")

    # Normalize magnet defaults cleanly for magnetic headsets
    if prof.get("mount_type") == "magnetic" and prof.get("family") == "bsb":
        if str(cfg.get("magnet_preset", "")).startswith(("5x", "6x", "7x")) or float(cfg.get("magnet_d", 3.25)) > 4.8:
            cfg = dict(cfg)
            cfg["magnet_preset"] = "3x2"
            cfg["magnet_d"] = 3.25
            cfg["magnet_depth"] = 2.20
            cfg["rear_magnet_preset"] = "3x2"
            cfg["rear_magnet_d"] = 3.25
            cfg["rear_magnet_depth"] = 2.20

    parts: dict[str, dict] = {}
    notes: list[str] = []
    ipd_plates_meta: dict | None = None
    flare_meta: dict[str, float] = {"temple_flare_mm": 0.0, "brow_flare_mm": 0.0}
    nose_clearance_mm: float | None = None

    if mode == "bsb1_ipd_plates":
        if not (prof.get("capabilities") or {}).get("bsb1_ipd_plates"):
            raise ValueError("Custom internal IPD plates are only supported for Bigscreen Beyond 1.")
        from .bsb_ipd_plates import build_bsb1_ipd_plates
        prog("Generating Bigscreen Beyond 1 custom Left & Right IPD plates...", 25)
        ipd_plates_meta = build_bsb1_ipd_plates(
            cfg,
            out_dir,
            progress_cb=lambda s, p: prog(s, 25 + int(p * 0.65)),
        )
        pL = ipd_plates_meta["plate_L"]
        pR = ipd_plates_meta["plate_R"]
        parts["ipd_plate_L"] = dict(
            path=pL["path"], file=pL["file"], watertight=True, shells=1,
            tris=pL["tris"], volume_cm3=pL["volume_cm3"],
            preview_transform_4x4=pL["preview_transform_4x4"],
            label=pL["label"], mono_pd_mm=pL["mono_pd_mm"],
        )
        parts["ipd_plate_R"] = dict(
            path=pR["path"], file=pR["file"], watertight=True, shells=1,
            tris=pR["tris"], volume_cm3=pR["volume_cm3"],
            preview_transform_4x4=pR["preview_transform_4x4"],
            label=pR["label"], mono_pd_mm=pR["mono_pd_mm"],
        )
        t_ipd = ipd_plates_meta["targets"]
        notes.append(
            f"BSB 1 custom IPD plates generated: Left (OS) {t_ipd['pd_left_os_mm']:.1f} mm, "
            f"Right (OD) {t_ipd['pd_right_od_mm']:.1f} mm (Total {t_ipd['physical_ipd_mm']:.1f} mm)."
        )
        notes.extend(t_ipd.get("warnings") or [])
    else:
        prog(f"Loading official {prof['name']} CAD mating geometry...", 8)
        grid = load_conformal_grid(headset_id)
        z_front_fn = make_z_front_evaluator(prof, grid)

        q_map = {
            "fast":     (129, 63, 1.15, 2.00),
            "standard": (169, 81, 0.85, 1.55),
            "ultra":    (209, 101, 0.65, 1.25),
        }
        nx, ny, loop_sp, int_sp = q_map.get(quality, q_map["standard"])
        x_lim, y_lo, y_hi = _sampling_grid_bounds(grid, prof, cfg)
        xs = np.linspace(-x_lim, x_lim, nx, dtype=np.float64)
        ys = np.linspace(y_lo, y_hi, ny, dtype=np.float64)
        gx, gy = np.meshgrid(xs, ys)
        z_front_grid = z_front_fn(gx, gy)

    if mode == "bsb1_ipd_plates":
        pass
    elif mode == "stock_spacer":
        dz = float(np.clip(cfg.get("spacer_dz_mm", prof.get("default_spacer_dz_mm", 6.0)), float(prof.get("spacer_min_mm", 4.0)), 16.0))
        prog(f"Building {prof['short_name']} {dz:.1f} mm magnetic spacer...", 40)
        sp_poly, sp_out, sp_holes = _extract_closed_ring_v2(grid, prof, flare_out_mm=0.0, flare_in_mm=0.0, spacing_mm=loop_sp)
        sp_man = _build_conformal_solid(
            sp_poly, sp_out, sp_holes,
            z_front_fn=z_front_fn,
            z_back_fn=lambda x, y: z_front_fn(x, y) - dz,
            edge_round_mm=0.6,
            min_wall_mm=dz - 0.1,
            interior_spacing_mm=int_sp,
            apply_edge_round=False,
        )
        obs_keepout_sp = _build_conformal_obstacle_keepout(prof, cfg, clearance_mm=0.25)
        if obs_keepout_sp is not None:
            sp_man = sp_man - obs_keepout_sp
        sp_man = _apply_mount_adapter(sp_man, prof, z_front_fn, cfg, side="front", z_shift=0.0)
        sp_man = _apply_mount_adapter(sp_man, prof, z_front_fn, cfg, side="rear", z_shift=-dz)
        parts["spacer_fdm"] = export_verified_stl(sp_man, out_dir / f"{file_prefix}_spacer_fdm.stl", f"{file_prefix}_spacer_fdm")
    else:
        if placed_face_mesh is None or not Path(placed_face_mesh).exists():
            raise ValueError(f"{mode} mode requires a placed face scan mesh.")

        flare_out = float(cfg.get("flare_out_mm", 1.5))
        flare_in = float(cfg.get("flare_in_mm", 0.0))
        edge_round = float(cfg.get("edge_round_mm", 2.8))

        prog("Sampling face scan & applying hairline guard / comfort smoothing...", 24)
        z_face_grid, face_meta = _sample_face_surface(placed_face_mesh, xs, ys, prof, cfg)
        z_face_grid = _enforce_mount_backing(z_face_grid, xs, ys, prof, cfg, min_backing_mm=1.4)
        interp_face = _clamped_grid_interp(xs, ys, z_face_grid, fill_value=float(np.median(z_face_grid)))

        prog(f"Building smooth closed-loop {prof['short_name']} contour & face-aware nose arch...", 36)
        ring_poly, outer_xy, hole_xys = _extract_closed_ring_v2(
            grid, prof, flare_out_mm=flare_out, flare_in_mm=flare_in, spacing_mm=loop_sp,
            z_face_grid=z_face_grid, face_xs=xs, face_ys=ys,
        )

        # Compute optional wide-forehead / face-adaptive 2-profile XY flare (locked at mount side, flared at face side!)
        temple_fl, brow_fl = _estimate_face_width_flare(prof, outer_xy, z_face_grid, xs, ys, cfg)
        fspec = (prof.get("conformal_spec") or {}).get("carrier_flare_spec") or {}
        mspec = (prof.get("conformal_spec") or {}).get("mount_spec") or {}
        is_clip_shell = (mspec.get("type") == "clip_shell") or (mspec.get("kind") == "clip_shell")
        if is_clip_shell and flare_out > 0.0:
            max_tf = float(fspec.get("max_temple_flare_mm", 12.0))
            max_bf = float(fspec.get("max_brow_flare_mm", 6.0))
            temple_fl = float(np.clip(temple_fl + flare_out, 0.0, max_tf))
            brow_fl = float(np.clip(brow_fl + 0.5 * flare_out, 0.0, max_bf))
        flare_meta = {"temple_flare_mm": round(temple_fl, 2), "brow_flare_mm": round(brow_fl, 2)}
        xy_warp = _make_xy_flare_warp(
            outer_xy, temple_fl, brow_fl,
            cheek_flare_floor=float(fspec.get("cheek_flare_floor", 0.35)),
            cheek_flare_y0=float(fspec.get("cheek_flare_y0", -18.0)),
            strap_arm_keepout=fspec.get("strap_arm_keepout"),
        )
        flare_start_t = float(fspec.get("flare_start_t", 0.16))
        if temple_fl > 0.25 or brow_fl > 0.25:
            notes.append(
                f"Face-adaptive wide-forehead carrier flare active: +{temple_fl:.1f} mm/side at temples"
                + (f", +{brow_fl:.1f} mm at brow." if brow_fl > 0.25 else ".")
            )

        open_nose = _is_open_nose_cutout_enabled(cfg, prof)
        nose_cut_hw, nose_cut_ytop = _estimate_open_nose_cutout_bounds(z_face_grid, xs, ys)
        if is_clip_shell:
            # Align open nose cutout flush with the FaceCushionIsolated cheek tips (|X| = 18.92..19.97 mm)
            nose_cut_hw = min(nose_cut_hw, 19.6)
        nose_cutout_xy = (nose_cut_hw, nose_cut_ytop) if open_nose else None
        z_front_nose = float(np.asarray(z_front_fn(0.0, -24.0)).reshape(-1)[0])
        if open_nose:
            notes.append(
                f"Open nose cutout active: +/-{nose_cut_hw:.1f} mm bay (front clip arch kept closed for rigidity)."
            )

        if mode == "custom_1piece_tpu":
            prog(f"Generating conformal 1-piece TPU {prof['short_name']} cushion...", 52)
            body = _build_conformal_solid(
                ring_poly, outer_xy, hole_xys,
                z_front_fn=z_front_fn,
                z_back_fn=lambda x, y: interp_face(np.column_stack([y, x])),
                edge_round_mm=edge_round,
                min_wall_mm=3.2,
                interior_spacing_mm=int_sp,
                apply_edge_round=True,
                xy_warp_fn=xy_warp,
                flare_s_front=0.0,
                flare_s_back=1.0 if xy_warp is not None else 0.0,
                flare_start_t=flare_start_t,
            )
            if open_nose:
                b_bb = body.bounding_box()
                z_cut_hi = float(b_bb[5]) + 10.0
                if z_cut_hi > float(b_bb[2]) + 1.0:
                    body = body - _build_open_nose_cutter(nose_cut_hw, nose_cut_ytop, float(b_bb[2]) - 10.0, z_cut_hi)
            obs_keepout = _build_conformal_obstacle_keepout(prof, cfg, clearance_mm=0.25)
            if obs_keepout is not None:
                body = body - obs_keepout
            body = _apply_mount_adapter(body, prof, z_front_fn, cfg, side="front", z_shift=0.0)

            brow_text = str(cfg.get("brow_text", "") or "").strip()
            if brow_text:
                top_xy = xy_warp(outer_xy, 0.5) if xy_warp is not None else outer_xy
                y_top = float(np.max(top_xy[:, 1])) - 0.1
                z_mid = float(np.asarray(z_front_fn(0.0, 20.0)).reshape(-1)[0]) - 4.5
                txt_cut = _build_brow_text(brow_text, y_top=y_top, z_center=z_mid)
                if txt_cut is not None:
                    body = body - txt_cut

            nose_clearance_mm = _audit_closed_loop_nose_clearance(placed_face_mesh, [body])
            prog(f"Verifying & exporting 1-piece TPU {prof['short_name']} cushion STL...", 78)
            parts["gasket_1piece_tpu"] = export_verified_stl(body, out_dir / f"{file_prefix}_1piece_tpu.stl", f"{file_prefix}_1piece_tpu")
            notes.append(f"Face contact Z range: {face_meta['face_z_range'][0]} to {face_meta['face_z_range'][1]} mm.")
            if face_meta.get("hair_warning"):
                notes.append(f"Hairline guard smoothed {face_meta['hair_coverage_pct']}% of upper-brow points.")
        else:
            prog(f"Splitting {prof['short_name']} into rigid carrier & soft cushion...", 48)
            cush_target = float(np.clip(cfg.get("cushion_target_mm", prof.get("default_cushion_target_mm", 7.5)), 4.5, 14.0))
            use_cush_mags = str(cfg.get("cushion_mount_type", "pegs")).lower() == "magnets"
            tol_cush = float(cfg.get("fit_tolerance_mm", 0.0))
            cush_mag_d = float(np.clip(float(cfg.get("cushion_magnet_d", 5.30)) + tol_cush, 2.2, 8.5))
            cush_mag_depth = float(np.clip(float(cfg.get("cushion_magnet_depth", 2.20)), 0.8, 5.0))
            carrier_min_base = float(cfg.get("carrier_min_mm", 3.5))
            if is_clip_shell:
                # Rigid clip_shell already carries a 1.65 mm structural cushion-backing flange on z_front_grid.
                # For normal-aligned magnetic pockets on sloped brow/cheek walls, guarantee >= 1.15 mm solid
                # backing behind the full magnet pocket depth even at low eye relief (ER = 11 mm).
                if use_cush_mags:
                    carrier_min_clip = max(1.80, cush_mag_depth + 0.15)
                else:
                    carrier_min_clip = 0.80
                carrier_min = float(np.clip(carrier_min_clip, 0.70, 5.50))
                z_split_floor = carrier_min
            else:
                if use_cush_mags:
                    carrier_min_base = max(carrier_min_base, min(cush_mag_depth + 1.2, 6.0))
                carrier_min = float(np.clip(carrier_min_base, 2.5, 8.0))
                z_split_floor = 2.4
            z_split_grid = np.minimum(z_front_grid - carrier_min, z_face_grid + cush_target)
            z_split_grid = _enforce_mount_backing(z_split_grid, xs, ys, prof, cfg, min_backing_mm=1.4)
            z_split_grid = np.maximum(z_split_grid, z_face_grid + 3.5)
            z_split_grid = ndimage.gaussian_filter(z_split_grid, sigma=1.8)
            z_split_grid = np.minimum(z_split_grid, z_front_grid - z_split_floor)
            interp_split = _clamped_grid_interp(xs, ys, z_split_grid, fill_value=float(np.median(z_split_grid)))

            # In 2-piece mode, flare smoothly from headset mount (s=0) -> rigid carrier rear (s=0.65) -> soft cushion face (s=1.0)
            s_split = 0.65 if xy_warp is not None else 0.0
            s_face = 1.0 if xy_warp is not None else 0.0

            # Embed a 0.65 mm positive overlap skirt into rigid clip_shell flange so booleans never kiss coplanarly
            z_carrier_front_fn = (
                (lambda x, y: z_front_fn(x, y) + 0.65) if is_clip_shell else z_front_fn
            )
            carrier_man = _build_conformal_solid(
                ring_poly, outer_xy, hole_xys,
                z_front_fn=z_carrier_front_fn,
                z_back_fn=lambda x, y: interp_split(np.column_stack([y, x])),
                edge_round_mm=0.5,
                min_wall_mm=1.3 if is_clip_shell else 2.4,
                interior_spacing_mm=int_sp,
                apply_edge_round=False,
                xy_warp_fn=xy_warp,
                flare_s_front=0.0,
                flare_s_back=s_split,
                flare_start_t=flare_start_t,
            )
            if open_nose and is_clip_shell:
                # Carve open nose bay from the lofted carrier BEFORE unioning clip_shell so zero floating
                # carrier ribbon remains across the upper nasal bridge while 100% of the clip arch stays intact.
                c_bb = carrier_man.bounding_box()
                carrier_man = carrier_man - _build_open_nose_cutter(
                    nose_cut_hw, nose_cut_ytop, float(c_bb[2]) - 10.0, float(c_bb[5]) + 10.0
                )
            carrier_man = _apply_mount_adapter(carrier_man, prof, z_front_fn, cfg, side="front", z_shift=0.0)
            if open_nose and is_clip_shell:
                # Smoothly unify the rear cheek tips of the 1.65 mm clip flange pad & lofted carrier into one
                # clean rounded C-curve strictly behind the closed front nose arch & lower snap hooks (Z <= 22.8 mm).
                c_bb = carrier_man.bounding_box()
                z_tip_trim = min(22.8, float(z_front_fn(19.5, -40.0)) + 2.2)
                if z_tip_trim > float(c_bb[2]) + 1.0:
                    carrier_man = carrier_man - _build_open_nose_cutter(
                        nose_cut_hw, nose_cut_ytop, float(c_bb[2]) - 10.0, z_tip_trim
                    )
            if open_nose and not is_clip_shell:
                c_bb = carrier_man.bounding_box()
                z_cut_hi = float(c_bb[5]) + 10.0
                if z_cut_hi > float(c_bb[2]) + 1.0:
                    carrier_man = carrier_man - _build_open_nose_cutter(nose_cut_hw, nose_cut_ytop, float(c_bb[2]) - 10.0, z_cut_hi)
            obs_keepout = _build_conformal_obstacle_keepout(prof, cfg, clearance_mm=0.25)
            if obs_keepout is not None:
                carrier_man = carrier_man - obs_keepout

            cushion_man = _build_conformal_solid(
                ring_poly, outer_xy, hole_xys,
                z_front_fn=lambda x, y: interp_split(np.column_stack([y, x])),
                z_back_fn=lambda x, y: interp_face(np.column_stack([y, x])),
                edge_round_mm=edge_round,
                front_chamfer_mm=0.0,
                min_wall_mm=3.2,
                interior_spacing_mm=int_sp,
                apply_edge_round=True,
                xy_warp_fn=xy_warp,
                flare_s_front=s_split,
                flare_s_back=s_face,
                flare_start_t=0.0,
            )
            if open_nose:
                cu_bb = cushion_man.bounding_box()
                cushion_man = cushion_man - _build_open_nose_cutter(
                    nose_cut_hw, nose_cut_ytop, float(cu_bb[2]) - 10.0, float(cu_bb[5]) + 10.0
                )
            if obs_keepout is not None:
                cushion_man = cushion_man - obs_keepout

            mold_core_pins: list[mf.Manifold] = []
            if str(cfg.get("peg_mode", "pegged")) == "pegged":
                if use_cush_mags:
                    cush_mag_r = 0.5 * cush_mag_d
                    mag_sites = _auto_place_pegs(
                        ring_poly, prof, xy_warp_fn=xy_warp, flare_s_split=s_split,
                        min_edge_margin=max(3.0, cush_mag_r + 1.1),
                        min_sock_dist=max(5.5, cush_mag_r + 3.8),
                        nose_cutout_xy=nose_cutout_xy,
                    )
                    car_bosses, cush_bosses = [], []
                    car_pockets, cush_pockets = [], []
                    if xy_warp is not None and s_split > 1e-4:
                        split_poly = shg.Polygon(
                            xy_warp(outer_xy, s_split),
                            [xy_warp(h, s_split) for h in hole_xys],
                        ).buffer(0)
                        if split_poly.is_empty:
                            split_poly = ring_poly
                        s_cb = max(0.0, 0.55 * s_split)
                        s_ub = min(1.0, s_split + 0.35 * (s_face - s_split))
                        car_bot_poly = shg.Polygon(
                            xy_warp(outer_xy, s_cb),
                            [xy_warp(h, s_cb) for h in hole_xys],
                        ).buffer(0)
                        cush_bot_poly = shg.Polygon(
                            xy_warp(outer_xy, s_ub),
                            [xy_warp(h, s_ub) for h in hole_xys],
                        ).buffer(0)
                        if car_bot_poly.is_empty:
                            car_bot_poly = split_poly
                        if cush_bot_poly.is_empty:
                            cush_bot_poly = split_poly
                    else:
                        split_poly = ring_poly
                        car_bot_poly = ring_poly
                        cush_bot_poly = ring_poly

                    # Smooth local surface normals of z_split_grid so every magnet pocket is drilled
                    # strictly perpendicular to the curved split face (zero buried/half-moon oblique holes!).
                    z_sp_smooth = ndimage.gaussian_filter(z_split_grid, sigma=1.2)
                    dx_g = float(xs[1] - xs[0])
                    dy_g = float(ys[1] - ys[0])
                    dz_dy_sp, dz_dx_sp = np.gradient(z_sp_smooth, dy_g, dx_g)
                    interp_gx = _clamped_grid_interp(xs, ys, dz_dx_sp, fill_value=0.0)
                    interp_gy = _clamped_grid_interp(xs, ys, dz_dy_sp, fill_value=0.0)

                    # Require >= 0.75 mm solid surrounding wall on BOTH carrier and cushion (mouth to bottom)
                    # so magnets NEVER seep through thin temple walls or require bulging outer bosses.
                    min_rim_wall = 0.75
                    chamf_w = min(0.35, 0.14 * cush_mag_r)
                    n_seg = 64
                    flange_thick = 1.65 if is_clip_shell else 0.0
                    rim_ang = np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False)
                    rim_cos, rim_sin = np.cos(rim_ang), np.sin(rim_ang)

                    def _signed_poly_dist(poly: shg.Polygon, x_pt: float, y_pt: float) -> float:
                        pt_s = shg.Point(float(x_pt), float(y_pt))
                        d_b = float(poly.boundary.distance(pt_s))
                        return d_b if poly.contains(pt_s) else -d_b

                    def _eval_mag_site(px: float, py: float) -> dict | None:
                        zs = float(interp_split([[py, px]])[0])
                        gx = float(interp_gx([[py, px]])[0])
                        gy = float(interp_gy([[py, px]])[0])
                        n_hat = np.array([-gx, -gy, 1.0], dtype=np.float64)
                        n_hat /= max(float(np.linalg.norm(n_hat)), 1e-8)
                        ref_v = np.array([1.0, 0.0, 0.0]) if abs(n_hat[0]) < 0.8 else np.array([0.0, 1.0, 0.0])
                        u_hat = np.cross(ref_v, n_hat)
                        u_hat /= max(float(np.linalg.norm(u_hat)), 1e-8)
                        v_hat = np.cross(n_hat, u_hat)
                        p0 = np.array([float(px), float(py), zs], dtype=np.float64)
                        mat = np.array([
                            [u_hat[0], v_hat[0], n_hat[0], p0[0]],
                            [u_hat[1], v_hat[1], n_hat[1], p0[1]],
                            [u_hat[2], v_hat[2], n_hat[2], p0[2]],
                        ], dtype=np.float64)

                        # Measure true normal-axis backing across full pocket bottom disk (center + 16 rim pts)
                        disk_off = cush_mag_r * (rim_cos[:, None] * u_hat[None, :] + rim_sin[:, None] * v_hat[None, :])
                        car_bot_pts = np.vstack([p0 + cush_mag_depth * n_hat, (p0 + cush_mag_depth * n_hat)[None, :] + disk_off])
                        cush_bot_pts = np.vstack([p0 - cush_mag_depth * n_hat, (p0 - cush_mag_depth * n_hat)[None, :] + disk_off])
                        zf_bot = np.asarray(z_front_fn(car_bot_pts[:, 0], car_bot_pts[:, 1]), dtype=np.float64).ravel() + flange_thick
                        zfa_bot = np.asarray(interp_face(np.column_stack([cush_bot_pts[:, 1], cush_bot_pts[:, 0]])), dtype=np.float64).ravel()
                        car_avail_n = float(cush_mag_depth + np.min((zf_bot - car_bot_pts[:, 2]) * n_hat[2]))
                        cush_avail_n = float(cush_mag_depth + np.min((cush_bot_pts[:, 2] - zfa_bot) * n_hat[2]))
                        if car_avail_n < 1.6 or cush_avail_n < 2.0:
                            return None
                        d_car = min(cush_mag_depth, max(0.8, car_avail_n - 1.00))
                        d_cush = min(cush_mag_depth, max(0.8, cush_avail_n - 1.10))

                        # Check true lateral rim wall thickness across split mouth, carrier bottom, and cushion bottom!
                        # Skip any thin-wall site (e.g. narrow Quest 3 temples) instead of letting pockets seep through.
                        p_cb = p0 + d_car * n_hat
                        p_ub = p0 - d_cush * n_hat
                        w_split = _signed_poly_dist(split_poly, px, py)
                        w_car_b = _signed_poly_dist(car_bot_poly, p_cb[0], p_cb[1])
                        w_cush_b = _signed_poly_dist(cush_bot_poly, p_ub[0], p_ub[1])
                        if min(w_split, w_car_b, w_cush_b) < (cush_mag_r + min_rim_wall):
                            return None
                        return {"mat": mat, "d_car": d_car, "d_cush": d_cush}

                    # Group sites into center + exact L/R mirror pairs so skipping a thin site stays 100% L/R symmetric!
                    grouped_sites: list[list[tuple[float, float]]] = []
                    used_idx: set[int] = set()
                    for i_s, (sx, sy) in enumerate(mag_sites):
                        if i_s in used_idx:
                            continue
                        if abs(sx) <= 0.5:
                            grouped_sites.append([(sx, sy)])
                            used_idx.add(i_s)
                        else:
                            partner = None
                            for j_s in range(i_s + 1, len(mag_sites)):
                                if j_s in used_idx:
                                    continue
                                tx, ty = mag_sites[j_s]
                                if abs(tx + sx) < 0.5 and abs(ty - sy) < 0.5:
                                    partner = j_s
                                    break
                            if partner is not None:
                                grouped_sites.append([(sx, sy), mag_sites[partner]])
                                used_idx.add(i_s)
                                used_idx.add(partner)
                            else:
                                grouped_sites.append([(sx, sy)])
                                used_idx.add(i_s)

                    skipped_thin = 0
                    for grp in grouped_sites:
                        evals = [_eval_mag_site(px, py) for (px, py) in grp]
                        if any(ev is None for ev in evals):
                            skipped_thin += len(grp)
                            continue
                        for ev in evals:
                            mat = ev["mat"]
                            d_car = ev["d_car"]
                            d_cush = ev["d_cush"]
                            # Crisp 64-segment normal-aligned pockets with 4.5 mm open-air clearance (zero bridging roof!)
                            # + smooth 45-deg lead-in entry chamfer right at s = 0 for clean printing & press-fit seating.
                            car_bore = mf.Manifold.cylinder(d_car + 4.50, cush_mag_r, cush_mag_r, n_seg, center=False).translate([0.0, 0.0, -4.50])
                            car_chamf = mf.Manifold.cylinder(chamf_w + 0.45, cush_mag_r + chamf_w + 0.45, cush_mag_r, n_seg, center=False).translate([0.0, 0.0, -0.45])
                            car_pockets.append((car_bore + car_chamf).transform(mat))

                            cush_bore = mf.Manifold.cylinder(d_cush + 4.50, cush_mag_r, cush_mag_r, n_seg, center=False).translate([0.0, 0.0, -d_cush])
                            cush_chamf = mf.Manifold.cylinder(chamf_w + 0.45, cush_mag_r, cush_mag_r + chamf_w + 0.45, n_seg, center=False).translate([0.0, 0.0, -chamf_w])
                            cush_pockets.append((cush_bore + cush_chamf).transform(mat))

                            # Coaxial mold core pin anchored cleanly into Mold Half B (+n_hat) with matching entry chamfer & gentle 0.05 mm demold draft
                            r_tip = max(cush_mag_r - 0.05, 0.8)
                            pin_tip = mf.Manifold.cylinder(d_cush, r_tip, cush_mag_r, n_seg, center=False).translate([0.0, 0.0, -d_cush])
                            pin_fillet = mf.Manifold.cylinder(chamf_w, cush_mag_r, cush_mag_r + chamf_w, n_seg, center=False).translate([0.0, 0.0, -chamf_w])
                            pin_root = mf.Manifold.cylinder(3.60, cush_mag_r + chamf_w, cush_mag_r + chamf_w, n_seg, center=False)
                            mold_core_pins.append((pin_tip + pin_fillet + pin_root).transform(mat))
                    if car_bosses:
                        carrier_man = carrier_man + mf.Manifold.batch_boolean(car_bosses, mf.OpType.Add)
                    if cush_bosses:
                        cushion_man = cushion_man + mf.Manifold.batch_boolean(cush_bosses, mf.OpType.Add)
                    if car_pockets:
                        carrier_man = carrier_man - mf.Manifold.batch_boolean(car_pockets, mf.OpType.Add)
                        cushion_man = cushion_man - mf.Manifold.batch_boolean(cush_pockets, mf.OpType.Add)
                        skip_txt = f" (skipped {skipped_thin} thin-wall sites to prevent cushion seepage)" if skipped_thin else ""
                        notes.append(
                            f"Carrier-to-cushion magnetic coupling: {len(mold_core_pins)} coaxial "
                            f"Ø{cush_mag_d:.2f} x {cush_mag_depth:.2f} mm magnet pockets + mold core pins{skip_txt}."
                        )
                else:
                    peg_sites = _auto_place_pegs(
                        ring_poly, prof, xy_warp_fn=xy_warp, flare_s_split=s_split,
                        nose_cutout_xy=nose_cutout_xy,
                    )
                    peg_solids, sock_solids, peg_car_bosses, peg_cush_bosses = [], [], [], []
                    if xy_warp is not None and s_split > 1e-4:
                        split_poly = shg.Polygon(
                            xy_warp(outer_xy, s_split),
                            [xy_warp(h, s_split) for h in hole_xys],
                        ).buffer(0)
                        bdy_ring = split_poly.boundary if not split_poly.is_empty else ring_poly.boundary
                    else:
                        bdy_ring = ring_poly.boundary
                    for px, py in peg_sites:
                        zs = float(interp_split([[py, px]])[0])
                        zf = float(np.asarray(z_front_fn(np.array([px]), np.array([py]))).ravel()[0])
                        zface = float(interp_face([[py, px]])[0])
                        # Add smooth coaxial bosses if local rim wall distance < 2.8 mm
                        w_local = float(bdy_ring.distance(shg.Point(px, py)))
                        if w_local < 2.80:
                            car_h = max(0.0, min(zf - zs - 0.15, 2.2))
                            cush_h = max(0.0, min(zs - zface - 0.25, 3.6))
                            if car_h > 0.6:
                                peg_car_bosses.append(mf.Manifold.cylinder(car_h, 2.65, 2.65, 24, center=False).translate([px, py, zs]))
                            if cush_h > 1.8:
                                peg_cush_bosses.append(mf.Manifold.cylinder(cush_h, 2.65, 2.65, 24, center=False).translate([px, py, zs - cush_h]))
                        peg_solids.append(mf.Manifold.cylinder(2.65, 1.45, 1.45, 24, center=False).translate([px, py, zs - 1.85]))
                        peg_solids.append(mf.Manifold.cylinder(1.50, 2.05, 1.45, 24, center=False).translate([px, py, zs - 3.00]))
                        sock_solids.append(mf.Manifold.cylinder(2.65, 1.60, 1.60, 24, center=False).translate([px, py, zs - 1.85]))
                        sock_solids.append(mf.Manifold.cylinder(1.70, 2.25, 1.60, 24, center=False).translate([px, py, zs - 3.20]))
                    if peg_car_bosses:
                        carrier_man = carrier_man + mf.Manifold.batch_boolean(peg_car_bosses, mf.OpType.Add)
                    if peg_cush_bosses:
                        cushion_man = cushion_man + mf.Manifold.batch_boolean(peg_cush_bosses, mf.OpType.Add)
                    if peg_solids:
                        carrier_man = carrier_man + mf.Manifold.batch_boolean(peg_solids, mf.OpType.Add)
                        cushion_man = cushion_man - mf.Manifold.batch_boolean(sock_solids, mf.OpType.Add)

            nose_clearance_mm = _audit_closed_loop_nose_clearance(placed_face_mesh, [carrier_man, cushion_man])
            prog(f"Exporting {prof['short_name']} rigid carrier & soft cushion STLs...", 65)
            parts["carrier_fdm"] = export_verified_stl(carrier_man, out_dir / f"{file_prefix}_carrier_fdm.stl", f"{file_prefix}_carrier_fdm")
            parts["cushion"] = export_verified_stl(cushion_man, out_dir / f"{file_prefix}_cushion.stl", f"{file_prefix}_cushion")

            if bool(cfg.get("build_mold", True)):
                prog("Building closed-loop 2-part ASA silicone cast mold...", 76)
                mold_outer_xy = xy_warp(outer_xy, s_face) if xy_warp is not None else outer_xy
                ha, hb = _build_two_part_mold(
                    cushion_man, mold_outer_xy, xs, ys, z_split_grid, z_face_grid,
                    mold_core_pins=mold_core_pins if mold_core_pins else None,
                )
                parts["mold_halfA"] = export_verified_stl(ha, out_dir / f"{file_prefix}_mold_half_A.stl", f"{file_prefix}_mold_half_A")
                parts["mold_halfB"] = export_verified_stl(hb, out_dir / f"{file_prefix}_mold_half_B.stl", f"{file_prefix}_mold_half_B")

            if bool(cfg.get("build_fit_check_ring", False)):
                prog("Building quick PLA fit-check ring...", 86)
                fit_ring = _build_conformal_solid(
                    ring_poly, outer_xy, hole_xys,
                    z_front_fn=lambda x, y: np.minimum(z_front_fn(x, y) - 1.2, interp_face(np.column_stack([y, x])) + 6.0),
                    z_back_fn=lambda x, y: interp_face(np.column_stack([y, x])),
                    edge_round_mm=edge_round,
                    front_chamfer_mm=0.2,
                    min_wall_mm=2.5,
                    interior_spacing_mm=int_sp,
                    apply_edge_round=True,
                    xy_warp_fn=xy_warp,
                    flare_s_front=s_split,
                    flare_s_back=s_face,
                    flare_start_t=0.0,
                )
                if open_nose:
                    fr_bb = fit_ring.bounding_box()
                    fit_ring = fit_ring - _build_open_nose_cutter(
                        nose_cut_hw, nose_cut_ytop, float(fr_bb[2]) - 10.0, float(fr_bb[5]) + 10.0
                    )
                if obs_keepout is not None:
                    fit_ring = fit_ring - obs_keepout
                parts["fit_check_ring"] = export_verified_stl(fit_ring, out_dir / f"{file_prefix}_fit_check_ring.stl", f"{file_prefix}_fit_check_ring")
                if is_clip_shell:
                    # Export the flat-backed quick-print Clip-Flange Test Ring STL so users can test
                    # physical 4-hook clip retention on the headset in ~15 min before printing the full carrier.
                    prebuilt_tr = resolve_headset_pack(prof["id"]) / f"{file_prefix}_clip_test_ring.stl"
                    if prebuilt_tr.is_file():
                        tm_tr = trimesh.load(str(prebuilt_tr), force="mesh", process=True)
                        tm_tr.merge_vertices()
                        tm_tr.remove_unreferenced_vertices()
                        clip_test = mf.Manifold(
                            mf.Mesh(
                                vert_properties=np.asarray(tm_tr.vertices, dtype=np.float32),
                                tri_verts=np.asarray(tm_tr.faces, dtype=np.uint32),
                            )
                        )
                    else:
                        z_flat_clip = float(np.min(z_front_grid)) - 2.50
                        clip_skirt = _build_conformal_solid(
                            ring_poly, outer_xy, hole_xys,
                            z_front_fn=z_carrier_front_fn,
                            z_back_fn=lambda x, y: np.full_like(np.asarray(x, dtype=np.float64), z_flat_clip),
                            edge_round_mm=0.4,
                            min_wall_mm=1.8,
                            interior_spacing_mm=int_sp,
                            apply_edge_round=False,
                        )
                        if open_nose:
                            cs_bb = clip_skirt.bounding_box()
                            clip_skirt = clip_skirt - _build_open_nose_cutter(
                                nose_cut_hw, nose_cut_ytop, float(cs_bb[2]) - 10.0, float(cs_bb[5]) + 10.0
                            )
                        clip_test = _apply_mount_adapter(clip_skirt, prof, z_front_fn, cfg, side="front", z_shift=0.0)
                    parts["clip_test_ring"] = export_verified_stl(
                        clip_test, out_dir / f"{file_prefix}_clip_test_ring.stl", f"{file_prefix}_clip_test_ring"
                    )

        if nose_clearance_mm is not None:
            if nose_clearance_mm < 0.0:
                fix_hint = (
                    "Increase eye relief (face Z offset) so your nose clears the front clip arch."
                    if open_nose
                    else "Enable 'Open Nose Cutout' or increase eye relief."
                )
                notes.append(
                    f"Nose collision warning: {abs(nose_clearance_mm):.1f} mm interference detected in the nose zone. {fix_hint}"
                )
            elif nose_clearance_mm < 2.0:
                fix_hint = (
                    "Consider increasing eye relief slightly for extra nose clearance."
                    if open_nose
                    else "Consider enabling 'Open Nose Cutout' or increasing eye relief."
                )
                notes.append(
                    f"Tight nose clearance warning: only +{nose_clearance_mm:.1f} mm clearance in the nose zone (< 2.0 mm). {fix_hint}"
                )
            else:
                notes.append(f"Nose clearance audit: +{nose_clearance_mm:.1f} mm clear in the nose zone.")

    # Optional headset add-on hook: Bigscreen Beyond 1 bundled internal IPD plates
    if (prof.get("capabilities") or {}).get("bsb1_ipd_plates") and mode != "bsb1_ipd_plates" and bool(cfg.get("build_ipd_plates", False)):
        from .bsb_ipd_plates import build_bsb1_ipd_plates
        prog("Generating bundled Bigscreen Beyond 1 custom IPD plates (L & R)...", 92)
        ipd_plates_meta = build_bsb1_ipd_plates(cfg, out_dir)
        pL = ipd_plates_meta["plate_L"]
        pR = ipd_plates_meta["plate_R"]
        parts["ipd_plate_L"] = dict(
            path=pL["path"], file=pL["file"], watertight=True, shells=1,
            tris=pL["tris"], volume_cm3=pL["volume_cm3"],
            preview_transform_4x4=pL["preview_transform_4x4"],
            label=pL["label"], mono_pd_mm=pL["mono_pd_mm"],
        )
        parts["ipd_plate_R"] = dict(
            path=pR["path"], file=pR["file"], watertight=True, shells=1,
            tris=pR["tris"], volume_cm3=pR["volume_cm3"],
            preview_transform_4x4=pR["preview_transform_4x4"],
            label=pR["label"], mono_pd_mm=pR["mono_pd_mm"],
        )
        t_ipd = ipd_plates_meta["targets"]
        notes.append(
            f"Bundled BSB 1 IPD plates: Left (OS) {t_ipd['pd_left_os_mm']:.1f} mm / "
            f"Right (OD) {t_ipd['pd_right_od_mm']:.1f} mm (Total {t_ipd['physical_ipd_mm']:.1f} mm)."
        )
        notes.extend(t_ipd.get("warnings") or [])

    gc.collect()
    elapsed = round(time.perf_counter() - t0, 2)
    manifest = {
        "headset": headset_id,
        "headset_name": prof["name"],
        "mode": mode,
        "config": cfg,
        "elapsed_s": elapsed,
        "parts": parts,
        "notes": notes,
        "nose_clearance_mm": nose_clearance_mm,
        "carrier_flare": flare_meta,
        "ipd_plates": ipd_plates_meta,
        "placed_face_mesh": str(placed_face_mesh) if placed_face_mesh else None,
        "valve_cad_full_detected": False,
        "output_dir": str(out_dir),
    }
    (out_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")
    (out_dir / "build_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    prog(f"{prof['name']} build complete!", 100)
    return manifest
