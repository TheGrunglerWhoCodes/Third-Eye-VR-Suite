"""Hybrid Multi-View Webcam 3D Face Reconstruction Engine (100% Local / Pyodide-Compatible).

Reconstructs a metric-scaled (millimeter) 3D upper/mid-face mesh suitable for
Steam Frame custom facial interfaces from:
  1. A small curated webcam HFOV/distortion prior table (starting guess only),
  2. An ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) pressed flat against the forehead
     (supporting guided 3-shot multi-distance IPD lock with outlier rejection, plus
     optional multi-angle card tilt for exact focal length & k1),
  3. 5-14 guided multi-pose webcam keyframes (including double-pass return sweeps:
     Front, +/-25 deg, +/-50 deg, profile, return passes, up/down pitch) with
     MediaPipe 2D landmarks & outer profile silhouettes.

Runs identically in native Python (Flask backend) and browser Pyodide WASM
using only `numpy`, `scipy`, and the Apache-2.0 Google GNM v4 PCA basis.
"""
from __future__ import annotations

import base64
import gc
import io
import json
import math
import re
from pathlib import Path
from typing import Callable

import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from . import GEN_ROOT
from .face_fusion import estimate_optimal_headset_pitch
from .mesh_ops import IS_PYODIDE, SimpleMesh, decimate_preview_mesh, read_mesh, taubin_smooth, write_ply

# ISO/IEC 7810 ID-1 standard card dimensions (credit, debit, gift, transit, library, ID cards)
CARD_WIDTH_MM = 85.60
CARD_HEIGHT_MM = 53.98
CARD_THICKNESS_MM = 0.76
# Gullstrand schematic eye:
# - Optical entrance pupil sits 3.05 mm behind corneal apex (GNM's pL_neu/pR_neu sits 0.85 mm behind cornea -> +2.20 mm deeper).
# - Eyeball center of rotation sits 13.50 mm behind corneal apex -> 10.45 mm behind entrance pupil.
ENTRANCE_PUPIL_DEPTH_OFFSET_MM = 2.20
EYE_ROTATION_CENTER_OFFSET_MM = 10.45


def _tilt_invariant_card_mm_per_px(quad_ordered: np.ndarray) -> tuple[float, float, float]:
    """Compute exact 3D-tilt-invariant mm/px scale at the card center using the 2x2 Jacobian SVD.

    A flat ID-1 card tilted by arbitrary 3D pitch, yaw, and roll always retains an unforeshortened
    axis (line of nodes). The larger singular value sqrt(lambda_max) of [u_vec, v_vec] equals the
    true un-tilted scale f/Z with < 0.1 mm error up to 35 deg tilt, without focal-length dependency.
    Smoothly blends from Shoelace area (0.00 mm bias when nearly flat < 6 deg) to SVD (>= 12 deg).
    Returns (mm_per_px, est_tilt_deg, area_mm_per_px).
    """
    q = np.asarray(quad_ordered, dtype=np.float64)
    area_px = 0.5 * abs(sum(
        q[j, 0] * q[(j + 1) % 4, 1] - q[(j + 1) % 4, 0] * q[j, 1]
        for j in range(4)
    ))
    area_mm_per_px = math.sqrt((CARD_WIDTH_MM * CARD_HEIGHT_MM) / max(area_px, 1.0))

    # Mid-edge vectors cancel 1st-order perspective trapezoid distortion at the card center
    u_vec = 0.5 * ((q[1] - q[0]) + (q[2] - q[3])) / CARD_WIDTH_MM
    v_vec = 0.5 * ((q[3] - q[0]) + (q[2] - q[1])) / CARD_HEIGHT_MM
    a = float(np.dot(u_vec, u_vec))
    b = float(np.dot(v_vec, v_vec))
    c = float(np.dot(u_vec, v_vec))
    disc = math.sqrt((a - b) * (a - b) + 4.0 * c * c)
    lam_max = max(0.5 * ((a + b) + disc), 1e-12)
    lam_min = max(0.5 * ((a + b) - disc), 1e-12)
    svd_mm_per_px = 1.0 / math.sqrt(lam_max)
    cos_t = min(1.0, math.sqrt(lam_min / lam_max))
    est_tilt_deg = math.degrees(math.acos(cos_t))

    # Smoothstep blend: pure Shoelace area when nearly flat (<= 6 deg), exact SVD when tilted (>= 12 deg)
    t_b = min(1.0, max(0.0, (est_tilt_deg - 6.0) / 6.0))
    w_svd = t_b * t_b * (3.0 - 2.0 * t_b)
    mm_per_px = (1.0 - w_svd) * area_mm_per_px + w_svd * svd_mm_per_px
    return float(mm_per_px), float(est_tilt_deg), float(area_mm_per_px)


def solve_single_sphere_pose(
    sphere_circle_px: np.ndarray | list[float],
    diameter_mm: float,
    f: float,
    cx: float,
    cy: float,
    k1: float = 0.0,
) -> dict:
    """Solve exact 3D depth of a calibration sphere of known diameter (mm) from its fitted image circle.

    Uses the exact perspective tangent-cone relation (zero tilt error in pitch/yaw/roll):
      r_minor = r_fit / (0.5 + 0.5 * sec(theta))
      Z_center = R * sqrt((f / r_minor)^2 + cos^2(theta))
      Z_forehead = Z_center + R  (sphere back pole resting lightly against forehead skin)
    """
    u_s = float(sphere_circle_px[0])
    v_s = float(sphere_circle_px[1])
    r_px = max(float(sphere_circle_px[2]), 3.0)
    R_sph = 0.5 * float(np.clip(float(diameter_mm), 12.0, 90.0))
    f_safe = max(float(f), 100.0)

    # First-order radial undistortion of circle center & apparent radius
    x_n = (u_s - cx) / f_safe
    y_n = (v_s - cy) / f_safe
    r2_n = x_n * x_n + y_n * y_n
    if abs(k1) > 1e-6:
        denom = max(1.0 + k1 * r2_n, 0.75)
        x_n /= denom
        y_n /= denom
        r_px_u = r_px / max(1.0 + k1 * r2_n, 0.75)
    else:
        r_px_u = r_px

    sec_theta = math.sqrt(1.0 + x_n * x_n + y_n * y_n)
    exact = _third_eye_exact_pose(sphere_circle_px, R_sph, f_safe, cx, cy, k1)
    if exact is not None:
        # Third Eye v2: exact perspective-cone fit on edge-model-refined rim samples + center-dot axis
        z_center = exact["z_center"]
        z_forehead = exact["z_contact"]
        r_minor = f_safe * R_sph / math.sqrt(max(exact["dist"] ** 2 - R_sph * R_sph, 1.0))
    else:
        # Legacy isotropic circle heuristic:
        #   b_minor = f * R / sqrt(Z_c^2 - R^2)  =>  Z_c = R * sqrt((f / b_minor)^2 + 1)
        #   r_fit = b_minor * (0.62 + 0.38 * sec(theta))
        r_minor = max(r_px_u / (0.62 + 0.38 * sec_theta), 2.5)
        z_center = R_sph * math.sqrt((f_safe / r_minor) ** 2 + 1.0)
        z_forehead = z_center + R_sph
    mm_per_px_center = z_center / f_safe
    return dict(
        u_px=u_s,
        v_px=v_s,
        r_px=r_px,
        r_minor_px=r_minor,
        diameter_mm=2.0 * R_sph,
        radius_mm=R_sph,
        sphere_z_center_mm=float(z_center),
        card_z_mm=float(z_forehead),  # forehead skin plane depth (matches card_back convention!)
        mm_per_px=float(mm_per_px_center),
        tilt_deg=float(exact["tilt_deg"]) if exact is not None else 0.0,
        reproj_rms_px=float(exact["rim_rms_px"]) if exact is not None else 0.0,
        is_sphere=True,
        third_eye_exact=exact is not None,
        contact_mm=[float(v) for v in exact["contact_mm"]] if exact is not None else None,
    )


THIRD_EYE_CONTACT_ANCHOR = True  # anchor the forehead depth at the solved ball contact point (Third Eye v2.1)
THIRD_EYE_BASE_OFFSET_MM = 19.93  # 40 mm Third Eye ball: center -> flat-base contact plane
THIRD_EYE_DOT_R_MM = 19.8  # center -> dark front-pole dot


def _third_eye_exact_pose(sphere_circle_px, R_sph: float, f: float, cx: float, cy: float, k1: float = 0.0) -> dict | None:
    """Exact Third Eye v2 pose from an extended sphere payload (mirror of `third_eye_solver.js`).

    Payload layout: [cx, cy, r, dot_x, dot_y, x1, y1, x2, y2, ...] (dot = NaN when not detected). The rim samples
    are the client's physically-modeled sub-pixel silhouette points. Each rim ray u_i satisfies
    u_i . C_hat = cos(beta) -> linear least squares u_i . w = 1, w = C_hat / cos(beta), D = R / sin(beta);
    then 3-iteration Gauss-Newton on angular residuals with Tukey reweighting. The dot ray intersected with the
    sphere gives the ball axis n, so the forehead contact sits at C - 19.93 n (not C + R along the view ray).
    """
    try:
        arr = np.asarray(sphere_circle_px, dtype=np.float64).ravel()
    except Exception:
        return None
    if arr.size < 5 + 2 * 16:
        return None
    rim = arr[5:5 + 2 * ((arr.size - 5) // 2)].reshape(-1, 2)
    rim = rim[np.all(np.isfinite(rim), axis=1)]
    if rim.shape[0] < 16:
        return None
    xn = (rim[:, 0] - cx) / f
    yn = (rim[:, 1] - cy) / f
    if abs(k1) > 1e-6:
        d = np.maximum(1.0 + k1 * (xn * xn + yn * yn), 0.75)
        xn, yn = xn / d, yn / d
    U = np.stack([xn, yn, np.ones_like(xn)], axis=1)
    U /= np.linalg.norm(U, axis=1, keepdims=True)
    w_rob = np.ones(U.shape[0])
    C = None
    for _ in range(3):
        A = (U * w_rob[:, None]).T @ U
        b = (U * w_rob[:, None]).sum(axis=0)
        try:
            wv = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return None
        wn = float(np.linalg.norm(wv))
        if not wn > 1.0:
            return None
        cos_b = 1.0 / wn
        sin_b = math.sqrt(max(1e-12, 1.0 - cos_b * cos_b))
        dist = R_sph / sin_b
        C = wv / wn * dist
        ang = np.arccos(np.clip(U @ (C / dist), -1.0, 1.0))
        res_px = (ang - math.asin(sin_b)) * f / np.maximum(U[:, 2], 0.2) ** 2
        mad = max(1.4826 * float(np.median(np.abs(res_px - np.median(res_px)))), 0.25)
        u = np.abs(res_px - np.median(res_px)) / (4.685 * mad)
        w_rob = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.0) + 1e-3
    dist = float(np.linalg.norm(C))
    to_cam = -C / dist
    n_axis = to_cam
    dot = arr[3:5]
    if np.all(np.isfinite(dot)):
        ud = np.array([(dot[0] - cx) / f, (dot[1] - cy) / f, 1.0])
        ud /= np.linalg.norm(ud)
        bb = float(ud @ C)
        disc = bb * bb - (dist * dist - R_sph * R_sph)
        t = bb - math.sqrt(disc) if disc > 0 else bb
        nd = ud * t - C
        nd /= max(float(np.linalg.norm(nd)), 1e-9)
        if float(nd @ to_cam) > math.cos(math.radians(45.0)):
            # Dot centroid lies at THIRD_EYE_DOT_R_MM (slightly inside R): one fixed-point correction
            n_axis = nd
    base_offset = THIRD_EYE_BASE_OFFSET_MM * (R_sph / 20.0)
    contact = C - base_offset * n_axis
    tilt = math.degrees(math.acos(float(np.clip(n_axis @ to_cam, -1.0, 1.0))))
    rms = float(np.sqrt(np.average(res_px**2, weights=w_rob)))
    return dict(z_center=float(C[2]), z_contact=float(contact[2]), dist=dist, tilt_deg=tilt, rim_rms_px=rms, center_mm=C,
                contact_mm=contact)


def _contact_offset_head(contact_mm, pupil_L_px, pupil_R_px, R_head: np.ndarray, f: float, cx: float, cy: float,
                         dz_guess_mm: float = 8.0) -> tuple[float, float] | None:
    """Lateral x and height h (mm, head frame) of the solved ball contact point relative to the pupil midpoint."""
    if contact_mm is None or pupil_L_px is None or pupil_R_px is None:
        return None
    P = np.asarray(contact_mm, dtype=np.float64)
    em_px = 0.5 * (np.asarray(pupil_L_px, dtype=np.float64) + np.asarray(pupil_R_px, dtype=np.float64))
    z_eye = float(P[2]) + dz_guess_mm
    E = np.array([(em_px[0] - cx) / f * z_eye, (em_px[1] - cy) / f * z_eye, z_eye])
    o_head = R_head.T @ (P - E)
    return float(o_head[0]), float(o_head[1])


def _forehead_contact_patch(basis: dict, x_h: float, h: float, radius_mm: float = 3.0) -> tuple[np.ndarray, np.ndarray] | None:
    """Neutral position + PCA basis (K x 3) of the forehead surface patch at (x_h, h) above the neutral pupil midpoint.

    Third Eye v2 contact anchoring: the ball touches ONE point whose depth relative to the eyes depends strongly
    on placement height (forehead slopes back ~0.35 mm per mm above the brows), so the broad card-contact patch
    mean (`fh_neutral`) is replaced by the local surface patch actually under the ball. Being linear in beta,
    the personal (fitted) depth at that spot falls out of every downstream `s * (fh_neu + beta @ fh_bas)` use.
    """
    V0 = basis["neutral_verts"]
    em0 = 0.5 * (basis["pupil_L_neutral"] + basis["pupil_R_neutral"])
    tx, ty = float(em0[0] + x_h), float(em0[1] + h)
    d2 = (V0[:, 0] - tx) ** 2 + (V0[:, 1] - ty) ** 2
    # Front-surface vertices only (exclude eyeball / back-of-head shells), 4 nearest in (x, y), inverse-distance weighted
    cand = np.where((d2 <= (2.5 * radius_mm) ** 2) & (V0[:, 2] > em0[2] - 25.0))[0]
    if cand.size < 3:
        return None
    zc = V0[cand, 2]
    cand = cand[zc >= np.percentile(zc, 30)] if cand.size > 6 else cand
    order = np.argsort(d2[cand])[:4]
    top = cand[order]
    w = 1.0 / (d2[top] + 1.0)
    w /= w.sum()
    fh_neu_c = (V0[top] * w[:, None]).sum(axis=0)
    dq = basis["deltas_q"]
    K = int(basis["K"])
    fh_bas_c = ((dq[:K][:, top].astype(np.float64) * float(basis["delta_scale"])) * w[None, :, None]).sum(axis=1)
    return fh_neu_c, fh_bas_c


def _estimate_sphere_far_ipd(
    pv_c: dict,
    sphere_pose: dict,
    R_c: np.ndarray,
    f_px: float,
    brow_to_ep_dz: float,
    pL_vec: np.ndarray,
    pR_vec: np.ndarray,
    vergence_offset_mm: float = EYE_ROTATION_CENTER_OFFSET_MM,
) -> dict | None:
    """Compute exact, tilt-free, depth-offset & vergence-corrected Far (VR) IPD from a forehead sphere frame."""
    if pv_c["pupil_L_px"] is None or pv_c["pupil_R_px"] is None:
        return None
    ipd_px = float(np.linalg.norm(pv_c["pupil_L_px"] - pv_c["pupil_R_px"]))
    eye_axis = pL_vec - pR_vec
    eye_dir0 = R_c @ (eye_axis / max(float(np.linalg.norm(eye_axis)), 1e-6))
    foreshort0 = max(float(math.hypot(eye_dir0[0], eye_dir0[1])), 0.88)

    z_sph_center = max(float(sphere_pose["sphere_z_center_mm"]), 150.0)
    R_sph = float(sphere_pose["radius_mm"])
    # Sphere back pole touches forehead -> entrance pupil sits (R_sph + brow_to_ep_dz) behind sphere center!
    total_dz = R_sph + float(brow_to_ep_dz)
    z_ep = max(z_sph_center + total_dz, 180.0)
    mm_per_px_ep = z_ep / max(float(f_px), 1.0)
    near_ipd = (ipd_px / foreshort0) * mm_per_px_ep
    verg = 1.0 + float(vergence_offset_mm) / z_ep
    far_ipd = near_ipd * verg
    return dict(
        far_ipd_mm=round(far_ipd, 2),
        near_ipd_mm=round(near_ipd, 2),
        vergence_correction_mm=round(far_ipd - near_ipd, 2),
        card_dist_mm=round(z_sph_center + R_sph, 1),
        svd_tilt_deg=0.0,
        brow_to_cornea_dz_mm=round(float(brow_to_ep_dz), 2),
    )


def _estimate_card_far_ipd(
    pv_c: dict,
    card_pose: dict,
    R_c: np.ndarray,
    f_px: float,
    brow_to_cornea_dz: float,
    pL_vec: np.ndarray,
    pR_vec: np.ndarray,
    vergence_offset_mm: float = EYE_ROTATION_CENTER_OFFSET_MM,
) -> dict | None:
    """Compute tilt-invariant, pitch-compensated, vergence-corrected Far (VR) IPD from card frame."""
    if pv_c["pupil_L_px"] is None or pv_c["pupil_R_px"] is None:
        return None
    ipd_px = float(np.linalg.norm(pv_c["pupil_L_px"] - pv_c["pupil_R_px"]))
    eye_axis = pL_vec - pR_vec
    eye_dir0 = R_c @ (eye_axis / max(float(np.linalg.norm(eye_axis)), 1e-6))
    foreshort0 = max(float(math.hypot(eye_dir0[0], eye_dir0[1])), 0.88)

    q_ord = card_pose["quad_ordered"]
    mm_per_px_brow, svd_tilt_deg, _ = _tilt_invariant_card_mm_per_px(q_ord)
    z_card_svd = max(f_px * mm_per_px_brow, 180.0)
    z_cornea_svd = max(z_card_svd + brow_to_cornea_dz, 180.0)
    # Near-distance eye vergence correction: looking at camera at distance D converges pupils by D/(D+10.5mm)
    verg_svd = 1.0 + vergence_offset_mm / z_cornea_svd
    near_ipd_svd = (ipd_px / foreshort0) * mm_per_px_brow * (1.0 + brow_to_cornea_dz / z_card_svd)
    far_ipd_svd = near_ipd_svd * verg_svd

    z_card_pnp = max(float(card_pose["card_z_mm"]) + 0.5 * CARD_THICKNESS_MM, 180.0)
    z_cornea_pnp = max(z_card_pnp + brow_to_cornea_dz, 180.0)
    verg_pnp = 1.0 + vergence_offset_mm / z_cornea_pnp
    far_ipd_pnp = (ipd_px / foreshort0) * (z_cornea_pnp / max(f_px, 1.0)) * verg_pnp

    tilt_pnp = float(card_pose["tilt_deg"])
    if tilt_pnp <= 14.0 and abs(far_ipd_pnp - far_ipd_svd) <= 2.2:
        est_far_ipd = float(0.70 * far_ipd_svd + 0.30 * far_ipd_pnp)
    else:
        est_far_ipd = float(far_ipd_svd)

    return dict(
        far_ipd_mm=round(est_far_ipd, 2),
        near_ipd_mm=round(near_ipd_svd, 2),
        vergence_correction_mm=round(far_ipd_svd - near_ipd_svd, 2),
        card_dist_mm=round(z_card_svd, 1),
        svd_tilt_deg=round(svd_tilt_deg, 1),
        brow_to_cornea_dz_mm=round(float(brow_to_cornea_dz), 2),
    )
CARD_CORNERS_3D = np.array(
    [
        [-0.5 * CARD_WIDTH_MM, +0.5 * CARD_HEIGHT_MM, 0.0],  # Top-Left
        [+0.5 * CARD_WIDTH_MM, +0.5 * CARD_HEIGHT_MM, 0.0],  # Top-Right
        [+0.5 * CARD_WIDTH_MM, -0.5 * CARD_HEIGHT_MM, 0.0],  # Bottom-Right
        [-0.5 * CARD_WIDTH_MM, -0.5 * CARD_HEIGHT_MM, 0.0],  # Bottom-Left
    ],
    dtype=np.float64,
)

# Curated starting priors for recognizable webcams (starting guess ONLY - refined by solver!)
# Each entry: (regex_pattern, friendly_name, nominal_hfov_deg_16x9, nominal_k1, prior_weight)
WEBCAM_FOV_PRIORS: list[tuple[str, str, float, float, float]] = [
    (r"elgato.*facecam.*pro", "Elgato Facecam Pro", 82.0, -0.04, 0.35),
    (r"elgato.*facecam", "Elgato Facecam", 74.0, -0.02, 0.35),
    (r"mx\s*brio", "Logitech MX Brio", 78.0, -0.03, 0.25),
    (r"brio\s*4k|logitech\s*brio", "Logitech Brio", 78.0, -0.04, 0.20),
    (r"streamcam", "Logitech StreamCam", 70.0, -0.02, 0.30),
    (r"c930e|c930", "Logitech C930e", 82.0, -0.05, 0.30),
    (r"c922|c920|hd\s*pro\s*webcam", "Logitech C920/C922", 70.4, -0.03, 0.40),
    (r"c270", "Logitech C270", 52.0, -0.02, 0.35),
    (r"c505|c525", "Logitech C505/C525", 58.0, -0.02, 0.30),
    (r"razer.*kiyo.*pro", "Razer Kiyo Pro", 80.0, -0.05, 0.20),
    (r"razer.*kiyo", "Razer Kiyo", 72.0, -0.03, 0.35),
    (r"insta360\s*link", "Insta360 Link", 69.0, -0.02, 0.35),
    (r"obsbot.*tiny", "OBSBOT Tiny", 75.0, -0.03, 0.25),
    (r"lifecam\s*studio|lifecam\s*cinema", "Microsoft LifeCam", 66.0, -0.03, 0.35),
    (r"anker.*powerconf|ankerwork", "Anker PowerConf", 78.0, -0.04, 0.25),
    (r"studio\s*display", "Apple Studio Display", 78.0, -0.02, 0.20),
    (r"continuity\s*camera", "iPhone Continuity Camera", 68.0, -0.01, 0.25),
    (r"facetime\s*hd", "Apple FaceTime HD", 74.0, -0.02, 0.15),
    (r"front\s*camera|truedepth", "Mobile Front Camera", 68.0, -0.01, 0.15),
]

# Curated MediaPipe 468 landmark subsets weighted by anatomical rigidity for VR gasket fitting
# Tier A (weight 2.4): Eye corners, nose bridge/tip, eyebrows (highest rigidity & precision)
_LM_TIER_A = [
    # Right & Left eye inner/outer corners + lids
    33, 133, 159, 145, 160, 158, 153, 144,
    362, 263, 386, 374, 385, 387, 373, 380,
    # Nose bridge centerline (glabella -> nasion -> dorsum -> tip)
    9, 8, 168, 6, 197, 195, 5, 4, 1, 2,
    # Upper/mid nasal sidewalls (pins true left/right nose-bridge width & prevents narrow-bridge prior collapse!)
    193, 188, 174, 236,
    417, 412, 399, 456,
    # Eyebrows (outer -> inner, both sides)
    70, 63, 105, 66, 107, 46, 53, 52, 65, 55,
    300, 293, 334, 296, 336, 276, 283, 282, 295, 285,
]
# Tier B (weight 1.4): Forehead, temples, cheekbones, inner-canthus nasal walls & nose alae
_LM_TIER_B = [
    # Forehead & upper brow rim
    10, 151, 109, 67, 103, 54, 21, 108, 69, 104, 68,
    338, 297, 332, 284, 251, 337, 299, 333, 298,
    # Inner-canthus & lower nasal sidewall flare
    245, 198, 131,
    465, 420, 360,
    # Temples & outer orbital rim
    127, 162, 139, 71, 156, 35, 124, 143, 111, 117, 118, 119, 120, 121, 128,
    356, 389, 368, 301, 383, 265, 353, 372, 340, 346, 347, 348, 349, 350, 357,
    # Cheekbones & mid-face
    50, 101, 123, 116, 147, 187, 205, 36, 142, 126, 209, 49, 48, 115, 220, 45, 98, 97,
    280, 330, 352, 345, 376, 411, 425, 266, 371, 355, 429, 279, 278, 344, 440, 275, 327, 326,
]
# Tier C (weight 0.65): Lower cheeks, jaw & chin front profile (gives realistic chin/jaw profile without overriding upper face)
_LM_TIER_C = [
    234, 93, 132, 58, 172, 136, 150, 149, 176, 148, 152,
    454, 323, 361, 288, 397, 365, 379, 378, 400, 377,
    164, 0, 17, 18, 200, 199, 175, 170, 395, 211, 431,
    61, 291,
]

_BASIS_CACHE: dict[str, dict] = {}


def resolve_basis_path(basis_model: str | None = None) -> Path:
    """Resolve requested parametric basis (`gnm` default)."""
    gnm_p = GEN_ROOT / "assets" / "webcam_scanner" / "gnm_face_basis.npz"
    if gnm_p.exists():
        return gnm_p
    return GEN_ROOT / "assets" / "webcam_scanner" / "ict_face_basis.npz"


def default_basis_path() -> Path:
    return resolve_basis_path("gnm")


def lookup_webcam_prior(device_label: str | None, img_w: int, img_h: int) -> dict:
    """Return initial HFOV/focal-length & radial-distortion prior for a browser camera label."""
    label = (device_label or "").strip()
    aspect = float(img_w) / max(float(img_h), 1.0)
    hfov_deg = 70.0
    k1 = 0.0
    weight = 0.12
    matched = "Generic Webcam (Auto-Calibrated)"

    if label:
        for pat, name, fov_16x9, k1_val, w_val in WEBCAM_FOV_PRIORS:
            if re.search(pat, label, flags=re.IGNORECASE):
                matched = name
                hfov_rad_16x9 = math.radians(fov_16x9)
                if aspect < 1.0:
                    # Portrait mobile camera: the sensor is rotated 90 deg so the longer (vertical)
                    # axis carries the nominal wide-angle FOV; horizontal FOV scales by aspect = w / h.
                    hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * hfov_rad_16x9) * aspect))
                else:
                    # Landscape webcam: adjust 16:9 nominal HFOV if stream is cropped to 4:3
                    scale_crop = min(aspect / (16.0 / 9.0), 1.0)
                    hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * hfov_rad_16x9) * scale_crop))
                k1 = k1_val
                weight = w_val
                break
        else:
            if aspect < 1.0:
                # Portrait mobile camera: horizontal FOV is the shorter axis (~44-54 deg)
                vfov_rad = math.radians(68.0)
                hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * vfov_rad) * aspect))
                matched = "Portrait Camera (Auto-Calibrated)"
    elif aspect < 1.0:
        vfov_rad = math.radians(68.0)
        hfov_deg = math.degrees(2.0 * math.atan(math.tan(0.5 * vfov_rad) * aspect))

    f_px = 0.5 * float(img_w) / math.tan(0.5 * math.radians(hfov_deg))
    return dict(
        device_label=label,
        matched_profile=matched,
        hfov_deg_prior=round(hfov_deg, 2),
        f_px_prior=round(f_px, 2),
        k1_prior=k1,
        prior_weight=weight,
    )


def load_ict_basis(basis_path: str | Path | None = None, n_fit_modes: int = 45) -> dict:
    """Load and cache the compact FLAME 2023 Open PCA basis + precomputed MediaPipe landmark basis."""
    p = Path(basis_path) if basis_path else default_basis_path()
    key = f"{p.resolve()}::{n_fit_modes}"
    if key in _BASIS_CACHE:
        return _BASIS_CACHE[key]
    if not p.exists():
        raise FileNotFoundError(
            f"Webcam face basis not found at {p}. Run generator/build_flame_basis.py first."
        )

    raw = np.load(p)
    neutral_verts = raw["neutral_verts"].astype(np.float64)
    faces = raw["faces"].astype(np.int32)
    n_skin_tris = int(raw["n_skin_tris"])
    deltas_q = raw["deltas_q"]  # (K_all, V, 3) int16
    delta_scale = float(raw["delta_scale"])
    K_all = deltas_q.shape[0]
    K = min(int(n_fit_modes), K_all)

    mp_tri_idx = raw["mp_tri_idx"].astype(np.int32)
    mp_bary = raw["mp_bary"].astype(np.float64)
    pupil_L_neutral = raw["pupil_L_neutral"].astype(np.float64)
    pupil_R_neutral = raw["pupil_R_neutral"].astype(np.float64)
    pupil_L_basis = raw["pupil_L_basis"][:K].astype(np.float64)
    pupil_R_basis = raw["pupil_R_basis"][:K].astype(np.float64)
    nose_tip_vidx = int(raw["nose_tip_vidx"])
    sil_vidx = raw["sil_vidx"].astype(np.int32)

    # Deduplicated ordered fit landmark list + weights (use all 468 MP landmarks;
    # keep Tier A/B/C rigidity weights and include the remaining 288 at gentle weight 0.45
    # so denser contour coverage helps without letting lips/beards override upper-face anchors)
    lm_ids: list[int] = []
    lm_wts: list[float] = []
    seen: set[int] = set()
    for grp, w in ((_LM_TIER_A, 2.4), (_LM_TIER_B, 1.4), (_LM_TIER_C, 0.65)):
        for idx in grp:
            if idx not in seen:
                seen.add(idx)
                lm_ids.append(idx)
                lm_wts.append(w)
    for idx in range(468):
        if idx not in seen:
            seen.add(idx)
            lm_ids.append(idx)
            lm_wts.append(0.45)
    lm_ids_arr = np.asarray(lm_ids, dtype=np.int32)
    lm_wts_arr = np.asarray(lm_wts, dtype=np.float64)

    # Precompute barycentric landmark neutral positions (L, 3), outward normals (L, 3), & PCA basis (K, L, 3)
    tri_vidx = faces[mp_tri_idx[lm_ids_arr]]  # (L, 3)
    bary_sel = mp_bary[lm_ids_arr]  # (L, 3)
    lm_neutral = np.einsum("lj,ljk->lk", bary_sel, neutral_verts[tri_vidx])

    # Triangle outward normals at each landmark for view-dependent visibility gating
    e1 = neutral_verts[tri_vidx[:, 1]] - neutral_verts[tri_vidx[:, 0]]
    e2 = neutral_verts[tri_vidx[:, 2]] - neutral_verts[tri_vidx[:, 0]]
    lm_normals = np.cross(e1, e2)
    lm_normals /= np.maximum(np.linalg.norm(lm_normals, axis=1, keepdims=True), 1e-9)

    lm_basis = np.zeros((K, len(lm_ids_arr), 3), dtype=np.float64)
    sil_basis = np.zeros((K, len(sil_vidx), 3), dtype=np.float64)
    for k in range(K):
        dk = deltas_q[k].astype(np.float64) * delta_scale
        lm_basis[k] = np.einsum("lj,ljk->lk", bary_sel, dk[tri_vidx])
        sil_basis[k] = dk[sil_vidx]

    # Forehead contact patch vertices (center forehead directly under card: |X|<=24, Y in [54, 86], Z>85)
    fh_mask = (
        (np.abs(neutral_verts[:, 0]) <= 24.0)
        & (neutral_verts[:, 1] >= 54.0)
        & (neutral_verts[:, 1] <= 86.0)
        & (neutral_verts[:, 2] >= 80.0)
    )
    fh_vidx = np.where(fh_mask)[0].astype(np.int32)
    fh_neutral = neutral_verts[fh_vidx].mean(axis=0)
    fh_basis = np.zeros((K, 3), dtype=np.float64)
    for k in range(K):
        fh_basis[k] = (deltas_q[k, fh_vidx].astype(np.float64) * delta_scale).mean(axis=0)

    # Precompute vertex normals for neutral mesh (for silhouette visibility & vertex color blending)
    v_nrm = np.zeros_like(neutral_verts)
    skin_f = faces[:n_skin_tris]
    fn = np.cross(
        neutral_verts[skin_f[:, 1]] - neutral_verts[skin_f[:, 0]],
        neutral_verts[skin_f[:, 2]] - neutral_verts[skin_f[:, 0]],
    )
    np.add.at(v_nrm, skin_f[:, 0], fn)
    np.add.at(v_nrm, skin_f[:, 1], fn)
    np.add.at(v_nrm, skin_f[:, 2], fn)
    v_nrm /= np.maximum(np.linalg.norm(v_nrm, axis=1, keepdims=True), 1e-9)

    data = dict(
        neutral_verts=neutral_verts,
        faces=faces,
        n_skin_tris=n_skin_tris,
        deltas_q=deltas_q[:K],
        delta_scale=delta_scale,
        K=K,
        lm_ids=lm_ids_arr,
        lm_wts=lm_wts_arr,
        lm_neutral=lm_neutral,
        lm_normals=lm_normals,
        lm_basis=lm_basis,
        pupil_L_neutral=pupil_L_neutral,
        pupil_R_neutral=pupil_R_neutral,
        pupil_L_basis=pupil_L_basis,
        pupil_R_basis=pupil_R_basis,
        nose_tip_vidx=nose_tip_vidx,
        fh_neutral=fh_neutral,
        fh_basis=fh_basis,
        sil_vidx=sil_vidx,
        sil_neutral=neutral_verts[sil_vidx],
        sil_normals=v_nrm[sil_vidx],
        sil_basis=sil_basis,
        v_normals=v_nrm,
    )
    _BASIS_CACHE[key] = data
    return data


# --------------------------------------------------------------------------- Camera Projection Helpers
def _rotvec_to_matrix(rvec: np.ndarray) -> np.ndarray:
    """Fast exact Rodrigues 3x3 rotation matrix from a 3-element rotation vector."""
    rx, ry, rz = float(rvec[0]), float(rvec[1]), float(rvec[2])
    theta2 = rx * rx + ry * ry + rz * rz
    if theta2 < 1e-8:
        a = 1.0 - theta2 / 6.0
        b = 0.5 - theta2 / 24.0
    else:
        theta = math.sqrt(theta2)
        a = math.sin(theta) / theta
        b = (1.0 - math.cos(theta)) / theta2
    rxx, ryy, rzz = rx * rx, ry * ry, rz * rz
    rxy, rxz, ryz = rx * ry, rx * rz, ry * rz
    return np.array(
        [
            [1.0 - b * (ryy + rzz), -a * rz + b * rxy, a * ry + b * rxz],
            [a * rz + b * rxy, 1.0 - b * (rxx + rzz), -a * rx + b * ryz],
            [-a * ry + b * rxz, a * rx + b * ryz, 1.0 - b * (rxx + ryy)],
        ],
        dtype=np.float64,
    )


def _project_points_R(pts_3d: np.ndarray, R: np.ndarray, tvec: np.ndarray,
                      f: float, cx: float, cy: float, k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points using a precomputed 3x3 rotation matrix R (avoids duplicate rotvec calls)."""
    pc = pts_3d @ R.T + tvec[None, :]
    z = np.maximum(pc[:, 2], 1.0)
    xn = pc[:, 0] / z
    yn = pc[:, 1] / z
    if abs(k1) > 1e-7:
        r2 = xn * xn + yn * yn
        d = 1.0 + k1 * r2
        xn = xn * d
        yn = yn * d
    u = cx + f * xn
    v = cy + f * yn
    return np.column_stack([u, v]), pc


def _project_points(pts_3d: np.ndarray, rvec: np.ndarray, tvec: np.ndarray,
                    f: float, cx: float, cy: float, k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Project 3D points into image pixel coordinates (x-right, y-down; camera looks along +Z).

    Note: Face coordinates are (+X subject's left, +Y up, +Z forward out of nose).
    Standard OpenCV/browser image coordinates have +u right, +v down, +z into scene.
    """
    return _project_points_R(pts_3d, _rotvec_to_matrix(rvec), tvec, f, cx, cy, k1)


def _order_quad_tl_tr_br_bl(pts: np.ndarray) -> np.ndarray:
    """Order 4 image corners deterministically as [Top-Left, Top-Right, Bottom-Right, Bottom-Left]."""
    p = np.asarray(pts, dtype=np.float64).reshape(4, 2)
    # Sort by y first to split top pair & bottom pair, then x within each pair
    s_y = np.argsort(p[:, 1])
    top = p[s_y[:2]]
    bot = p[s_y[2:]]
    tl, tr = top[np.argsort(top[:, 0])]
    bl, br = bot[np.argsort(bot[:, 0])]
    return np.vstack([tl, tr, br, bl])


def _homography_dlt(src_2d: np.ndarray, dst_2d: np.ndarray) -> np.ndarray:
    """Direct Linear Transform homography mapping src_2d (N,2) -> dst_2d (N,2)."""
    A = []
    for (x, y), (u, v) in zip(src_2d, dst_2d):
        A.append([-x, -y, -1.0, 0.0, 0.0, 0.0, u * x, u * y, u])
        A.append([0.0, 0.0, 0.0, -x, -y, -1.0, v * x, v * y, v])
    _, _, Vt = np.linalg.svd(np.asarray(A, dtype=np.float64))
    H = Vt[-1].reshape(3, 3)
    return H / (H[2, 2] if abs(H[2, 2]) > 1e-12 else 1.0)


def _init_planar_pose_from_homography(card_corners_px: np.ndarray, f: float, cx: float, cy: float) -> tuple[np.ndarray, np.ndarray]:
    """Initialize 6-DoF planar card pose (rvec, tvec) from 4 image corners + camera intrinsics."""
    # Note: image +v is down while CARD_CORNERS_3D has +Y up; handle cleanly in rotation
    H = _homography_dlt(CARD_CORNERS_3D[:, :2], card_corners_px)
    K_inv = np.array([[1.0 / f, 0.0, -cx / f], [0.0, 1.0 / f, -cy / f], [0.0, 0.0, 1.0]], dtype=np.float64)
    M = K_inv @ H
    lam = 0.5 * (np.linalg.norm(M[:, 0]) + np.linalg.norm(M[:, 1]))
    if lam < 1e-9:
        return np.array([math.pi, 0.0, 0.0]), np.array([0.0, 0.0, 500.0])
    r1 = M[:, 0] / lam
    r2 = M[:, 1] / lam
    t = M[:, 2] / lam
    if t[2] < 0.0:
        r1, r2, t = -r1, -r2, -t
    r3 = np.cross(r1, r2)
    U, _, Vt = np.linalg.svd(np.column_stack([r1, r2, r3]))
    R = U @ Vt
    if np.linalg.det(R) < 0.0:
        U[:, 2] *= -1.0
        R = U @ Vt
    rvec = Rotation.from_matrix(R).as_rotvec()
    return rvec, t


def solve_single_card_pose(card_corners_px: np.ndarray, f: float, cx: float, cy: float,
                           k1: float = 0.0) -> dict:
    """Solve exact 3D pose of an ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) in camera coords."""
    quad = _order_quad_tl_tr_br_bl(card_corners_px)
    r0, t0 = _init_planar_pose_from_homography(quad, f, cx, cy)
    x0 = np.concatenate([r0, t0])

    def res_fn(x):
        proj, _ = _project_points(CARD_CORNERS_3D, x[:3], x[3:6], f, cx, cy, k1)
        return (proj - quad).ravel()

    sol = least_squares(res_fn, x0, method="lm", max_nfev=80)
    rvec = sol.x[:3]
    tvec = sol.x[3:6]
    R = Rotation.from_rotvec(rvec).as_matrix()
    # Card normal in camera coordinates (oriented toward camera, i.e. n_z < 0)
    n_cam = R[:, 2]
    if n_cam[2] > 0.0:
        n_cam = -n_cam
    tilt_deg = math.degrees(math.acos(float(np.clip(-n_cam[2], -1.0, 1.0))))
    proj, _ = _project_points(CARD_CORNERS_3D, rvec, tvec, f, cx, cy, k1)
    reproj_rms = float(np.sqrt(np.mean(np.sum((proj - quad) ** 2, axis=1))))

    # Also compute pixel aspect vs expected 85.60 / 53.98 = 1.5858 (sanity diagnostic)
    w_px = 0.5 * (np.linalg.norm(quad[1] - quad[0]) + np.linalg.norm(quad[2] - quad[3]))
    h_px = 0.5 * (np.linalg.norm(quad[3] - quad[0]) + np.linalg.norm(quad[2] - quad[1]))

    return dict(
        rvec=rvec,
        tvec=tvec,
        R=R,
        normal_cam=n_cam,
        center_cam=tvec,
        card_z_mm=float(tvec[2]),
        tilt_deg=round(tilt_deg, 2),
        reproj_rms_px=round(reproj_rms, 3),
        mm_per_px=round(float(tvec[2] / f), 4),
        quad_w_px=round(float(w_px), 1),
        quad_h_px=round(float(h_px), 1),
        quad_ordered=quad,
    )


def refine_intrinsics_from_card_quads(card_quads_px: list[np.ndarray], img_w: int, img_h: int,
                                      f_prior: float, k1_prior: float = 0.0,
                                      prior_weight: float = 0.25) -> dict:
    """Optional multi-frame Zhang-style refinement of (f, k1) when >= 3 tilted card frames exist."""
    cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
    quads = [_order_quad_tl_tr_br_bl(q) for q in card_quads_px]
    n_q = len(quads)
    if n_q < 3:
        pose0 = solve_single_card_pose(quads[0], f_prior, cx, cy, k1_prior)
        return dict(
            f_px=float(f_prior),
            k1=float(k1_prior),
            refined_from_card_tilt=False,
            n_card_frames=n_q,
            mean_reproj_px=pose0["reproj_rms_px"],
        )

    # Initialize per-quad poses at f_prior
    p0_list = []
    tilts = []
    reprojs = []
    for q in quads:
        ps = solve_single_card_pose(q, f_prior, cx, cy, k1_prior)
        p0_list.append(np.concatenate([ps["rvec"], ps["tvec"]]))
        tilts.append(ps["tilt_deg"])
        reprojs.append(ps["reproj_rms_px"])

    # Require meaningful perspective diversity (at least one tilted card >= 18 deg)
    # so normal flat-ish forehead cards (1 - 15 deg) never distort a matched webcam HFOV prior.
    if max(tilts) < 18.0:
        return dict(
            f_px=float(f_prior),
            k1=float(k1_prior),
            refined_from_card_tilt=False,
            n_card_frames=n_q,
            mean_reproj_px=float(np.mean(reprojs)),
        )

    x0 = np.concatenate([[math.log(f_prior), k1_prior]] + p0_list)
    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    lb[0], ub[0] = math.log(0.40 * img_w), math.log(2.40 * img_w)
    lb[1], ub[1] = -0.35, 0.15

    w_f_reg = math.sqrt(max(prior_weight, 0.05)) * 0.45
    w_k_reg = 5.0

    def res_fn(x):
        f_cur = math.exp(x[0])
        k1_cur = x[1]
        errs = []
        for i in range(n_q):
            off = 2 + 6 * i
            proj, _ = _project_points(CARD_CORNERS_3D, x[off:off + 3], x[off + 3:off + 6], f_cur, cx, cy, k1_cur)
            errs.append((proj - quads[i]).ravel())
        errs.append(np.array([w_f_reg * (x[0] - math.log(f_prior)), w_k_reg * (k1_cur - k1_prior)]))
        return np.concatenate(errs)

    sol = least_squares(res_fn, x0, bounds=(lb, ub), method="trf", loss="soft_l1", f_scale=1.5, max_nfev=200)
    f_est = float(math.exp(sol.x[0]))
    k1_est = float(sol.x[1])
    rms_list = []
    for i in range(n_q):
        off = 2 + 6 * i
        proj, _ = _project_points(CARD_CORNERS_3D, sol.x[off:off + 3], sol.x[off + 3:off + 6], f_est, cx, cy, k1_est)
        rms_list.append(float(np.sqrt(np.mean(np.sum((proj - quads[i]) ** 2, axis=1)))))

    return dict(
        f_px=round(f_est, 2),
        k1=round(k1_est, 5),
        refined_from_card_tilt=True,
        n_card_frames=n_q,
        mean_reproj_px=round(float(np.mean(rms_list)), 3),
    )


# --------------------------------------------------------------------------- Landmark & Silhouette Helpers
def _to_pixel_landmarks(lm_raw, img_w: int, img_h: int) -> np.ndarray:
    """Accept normalized [0..1] OR pixel (u,v[,z]) landmarks and return float64 (N, 2) in pixels."""
    arr = np.asarray(lm_raw, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] < 2:
        raise ValueError("Landmarks must be an (N, 2) or (N, 3) array.")
    xy = arr[:, :2].copy()
    if float(np.nanmax(np.abs(xy))) <= 2.5:
        xy[:, 0] *= float(img_w)
        xy[:, 1] *= float(img_h)
    return xy


def _extract_iris_pixels(lm_px: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    """Return (pupil_L_px, pupil_R_px) with automatic L/R proximity disambiguation (immune to mirroring!)."""
    if len(lm_px) >= 478:
        c0 = lm_px[468]
        c1 = lm_px[473]
        leye_mid = 0.5 * (lm_px[362] + lm_px[263])
        reye_mid = 0.5 * (lm_px[33] + lm_px[133])
        if np.linalg.norm(c0 - leye_mid) + np.linalg.norm(c1 - reye_mid) <= np.linalg.norm(c1 - leye_mid) + np.linalg.norm(c0 - reye_mid):
            return c0.copy(), c1.copy()
        return c1.copy(), c0.copy()
    # Fallback to eye-corner midpoints if iris refinement wasn't enabled
    if len(lm_px) >= 468:
        return 0.5 * (lm_px[362] + lm_px[263]), 0.5 * (lm_px[33] + lm_px[133])
    return None, None


def _init_head_pose_pnp(pts_3d: np.ndarray, pts_2d: np.ndarray, f: float, cx: float, cy: float,
                        k1: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """Fast weak-perspective + LM nonlinear PnP initialization for a single view."""
    # Pick stable central anchors (eye corners + nose bridge/tip + brows)
    c3 = pts_3d.mean(axis=0)
    c2 = pts_2d.mean(axis=0)
    span3 = float(np.sqrt(np.mean(np.sum((pts_3d - c3) ** 2, axis=1))))
    span2 = float(np.sqrt(np.mean(np.sum((pts_2d - c2) ** 2, axis=1))))
    z_init = float(np.clip(f * span3 / max(span2, 1.0), 180.0, 2200.0))

    # Face +Y is up while image +v is down, and face +Z points toward camera (-z_cam),
    # so neutral frontal face looking straight into webcam has R = diag(-1, -1, -1)??
    # Check handedness:
    # Subject's LEFT (+X) appears on viewer's RIGHT (+u in unmirrored webcam -> +x_cam)
    # Wait: in an UNMIRRORED webcam facing the user:
    #   - Subject's RIGHT (-X_face) is on image LEFT (-u -> -x_cam) => x_cam = +X_face!
    #   - Subject's UP (+Y_face) is on image TOP (-v -> -y_cam) => y_cam = -Y_face!
    #   - Subject's FORWARD (+Z_face) points TOWARD camera (-z_cam) => z_cam = -Z_face!
    # Check det(diag(+1, -1, -1)) = +1 (proper rotation: 180 deg around X axis)!
    r_front = np.array([math.pi, 0.0, 0.0], dtype=np.float64)
    R0 = Rotation.from_rotvec(r_front).as_matrix()
    t0 = np.array([(c2[0] - cx) * z_init / f, (c2[1] - cy) * z_init / f, z_init], dtype=np.float64) - R0 @ c3

    # Test 5 coarse yaw seeds (-65, -30, 0, +30, +65 deg) so near-profile frames never fall in local minima
    best_sol = None
    for yaw_deg in (0.0, -35.0, 35.0, -70.0, 70.0):
        R_seed = Rotation.from_euler("y", math.radians(yaw_deg)).as_matrix() @ R0
        r_seed = Rotation.from_matrix(R_seed).as_rotvec()
        t_seed = np.array([(c2[0] - cx) * z_init / f, (c2[1] - cy) * z_init / f, z_init], dtype=np.float64) - R_seed @ c3
        x0 = np.concatenate([r_seed, t_seed])

        def res_fn(x):
            proj, _ = _project_points(pts_3d, x[:3], x[3:6], f, cx, cy, k1)
            return (proj - pts_2d).ravel()

        sol = least_squares(res_fn, x0, method="lm", max_nfev=40)
        if best_sol is None or sol.cost < best_sol.cost:
            best_sol = sol

    return best_sol.x[:3], best_sol.x[3:6]


def _yaw_deg_from_rvec(rvec: np.ndarray) -> float:
    """Return signed head yaw in degrees (0 = facing camera, + = nose pointing image-right, - = image-left)."""
    R = Rotation.from_rotvec(rvec).as_matrix()
    # Face +Z axis in camera coordinates: facing camera is (0, 0, -1)
    fwd = R[:, 2]
    return math.degrees(math.atan2(float(fwd[0]), float(-fwd[2])))


def _profile_silhouette_residual(sil_pts_3d: np.ndarray, sil_nrm_3d: np.ndarray,
                                 rvec: np.ndarray, tvec: np.ndarray,
                                 f: float, cx: float, cy: float, k1: float,
                                 contour_px: np.ndarray, yaw_deg: float,
                                 R: np.ndarray | None = None) -> np.ndarray:
    """Vectorized profile/3/4 outer silhouette contour residual (pixels, ALWAYS fixed length len(contour_px)).

    For a head turned left or right (|yaw| >= 22 deg), the front facial profile
    (forehead -> brow -> nasion -> nose bridge -> nose tip -> upper cheek) forms the
    extremal X boundary (max-u if nose points right, min-u if nose points left) as a
    function of image row v. Comparing this 1D envelope u_model(v) against the measured
    contour u_obs(v) directly constrains true Z depth of brow, nose, and cheek!
    """
    n_c = len(contour_px) if contour_px is not None else 0
    if n_c < 6 or abs(yaw_deg) < 22.0:
        return np.zeros(n_c, dtype=np.float64)

    if R is None:
        R = Rotation.from_rotvec(rvec).as_matrix()
    proj, _ = _project_points_R(sil_pts_3d, R, tvec, f, cx, cy, k1)
    # Keep vertices on the front/grazing hemisphere (exclude far-back skull)
    n_cam_z = sil_nrm_3d @ R[2, :]
    keep = n_cam_z <= 0.35
    if keep.sum() < 40:
        return np.zeros(n_c, dtype=np.float64)
    pu = proj[keep, 0]
    pv = proj[keep, 1]

    # For each measured contour point (u_c, v_c), find the extremal model u within a narrow vertical band |pv - v_c| <= dv
    v_span = max(float(contour_px[:, 1].max() - contour_px[:, 1].min()), 30.0)
    dv = max(v_span / 24.0, 5.5)
    # Determine side directly from projected geometry (immune to Euler/yaw sign conventions!)
    nose_right = float(np.median(contour_px[:, 0])) > float(np.median(pu))
    # Ignore any contour rows that fall outside the projected upper-face vertical span
    pv_lo, pv_hi = float(pv.min()) - 2.0, float(pv.max()) + 2.0
    in_v_span = (contour_px[:, 1] >= pv_lo) & (contour_px[:, 1] <= pv_hi)

    diff_v = np.abs(pv[None, :] - contour_px[:, 1:2])  # (C, M)
    in_band = diff_v <= dv
    has_pts = in_band.any(axis=1) & in_v_span
    if not has_pts.any():
        return np.zeros(n_c, dtype=np.float64)

    if nose_right:
        u_ext = np.where(in_band, pu[None, :], -1e9).max(axis=1)
    else:
        u_ext = np.where(in_band, pu[None, :], +1e9).min(axis=1)

    # IMPORTANT: Always return fixed-length (n_c,) array so scipy least_squares never sees changing residual shapes!
    return np.where(has_pts, u_ext - contour_px[:, 0], 0.0)


# --------------------------------------------------------------------------- Vertex Color Baking
def _decode_rgb_image(img_b64: str) -> np.ndarray | None:
    """Decode base64 JPEG/PNG data-URL or raw bytes to float32 RGB [0..1] (H, W, 3)."""
    if not img_b64:
        return None
    s = img_b64.split(",", 1)[1] if "," in img_b64 else img_b64
    raw = base64.b64decode(s)
    try:
        from PIL import Image
        im = Image.open(io.BytesIO(raw)).convert("RGB")
        return np.asarray(im, dtype=np.float32) / 255.0
    except Exception:
        try:
            import matplotlib.image as mpimg
            arr = mpimg.imread(io.BytesIO(raw), format="jpg")
            arr = np.asarray(arr, dtype=np.float32)
            if arr.max() > 1.5:
                arr /= 255.0
            return arr[..., :3]
        except Exception:
            return None


def _subdivide_mesh_midpoint(verts: np.ndarray, faces: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """1x exact 1-to-4 midpoint triangle subdivision (pure NumPy, ~8 ms in Pyodide).

    Preserves all original vertices at indices 0..len(verts)-1 so landmark/nose indices
    remain valid, while giving 4x crisper baked vertex colors & smooth gasket sampling.
    """
    n_v = len(verts)
    f = np.asarray(faces, dtype=np.int32)
    e01 = np.sort(f[:, [0, 1]], axis=1)
    e12 = np.sort(f[:, [1, 2]], axis=1)
    e20 = np.sort(f[:, [2, 0]], axis=1)
    edges_all = np.vstack([e01, e12, e20])
    keys = edges_all[:, 0].astype(np.int64) * np.int64(n_v) + edges_all[:, 1].astype(np.int64)
    uniq_keys, inv = np.unique(keys, return_inverse=True)
    u0 = (uniq_keys // np.int64(n_v)).astype(np.int32)
    u1 = (uniq_keys % np.int64(n_v)).astype(np.int32)
    mid_verts = 0.5 * (verts[u0] + verts[u1])
    new_verts = np.vstack([verts, mid_verts])

    n_f = len(f)
    m01 = (inv[:n_f] + n_v).astype(np.int32)
    m12 = (inv[n_f:2 * n_f] + n_v).astype(np.int32)
    m20 = (inv[2 * n_f:] + n_v).astype(np.int32)
    v0, v1, v2 = f[:, 0], f[:, 1], f[:, 2]
    new_faces = np.vstack([
        np.column_stack([v0, m01, m20]),
        np.column_stack([v1, m12, m01]),
        np.column_stack([v2, m20, m12]),
        np.column_stack([m01, m12, m20]),
    ]).astype(np.int32)
    return new_verts, new_faces


def _compute_vertex_normals_fast(verts: np.ndarray, faces: np.ndarray) -> np.ndarray:
    vn = np.zeros_like(verts, dtype=np.float64)
    fn = np.cross(verts[faces[:, 1]] - verts[faces[:, 0]], verts[faces[:, 2]] - verts[faces[:, 0]])
    np.add.at(vn, faces[:, 0], fn)
    np.add.at(vn, faces[:, 1], fn)
    np.add.at(vn, faces[:, 2], fn)
    vn /= np.maximum(np.linalg.norm(vn, axis=1, keepdims=True), 1e-9)
    return vn


def _blend_webcam_fits(fits: list[dict], K: int) -> dict:
    """Quality- and delta-weighted multi-scan average in shared PCA + scale space.

    Uses adaptive MAD outlier rejection (scaled to the session's own scan-to-scan deltas
    rather than a wide hardcoded floor) plus smooth Tukey biweight down-weighting so
    high-precision sphere sessions automatically reject or down-weight stray scans.
    """
    n = len(fits)
    betas = np.array([np.pad(np.asarray(f["beta"], dtype=np.float64)[:K], (0, max(0, K - len(f["beta"])))) for f in fits])
    scales = np.array([float(f["global_scale"]) for f in fits], dtype=np.float64)
    ipds = np.array([float(f["solved_ipd_mm"]) for f in fits], dtype=np.float64)

    # Base quality weights: grade + landmark precision + gentle card-tilt penalty
    q_map = {"good": 1.0, "fair": 0.65, "check_calibration": 0.35}
    wts = np.zeros(n, dtype=np.float64)
    for i, f in enumerate(fits):
        wq = q_map.get(str(f.get("quality_grade", "fair")), 0.6)
        w_lm = 1.0 / max(float(f.get("landmark_rms_px", 2.5)), 1.2)
        tilt = f.get("card_tilt_deg")
        w_tilt = 0.7 if (tilt is not None and float(tilt) > 18.0) else 1.0
        wts[i] = max(wq * w_lm * w_tilt, 0.05)

    # Adaptive MAD outlier rejection + smooth Tukey biweight down-weighting when >= 3 scans exist
    inlier = np.ones(n, dtype=bool)
    delta_wts = np.ones(n, dtype=np.float64)
    if n >= 3:
        med_ipd = float(np.median(ipds))
        devs = np.abs(ipds - med_ipd)
        mad_ipd = float(1.4826 * np.median(devs))
        # Tight adaptive floor once a session reaches >= 5 scans; forgiving enough at n=3..4
        floor_mm = 0.60 if n <= 4 else 0.35
        thresh_ipd = min(2.2, max(floor_mm, 2.4 * mad_ipd))
        inlier &= devs <= thresh_ipd

        med_beta = np.median(betas, axis=0)
        b_dists = np.linalg.norm(betas - med_beta[None, :], axis=1)
        med_bd = float(np.median(b_dists))
        if med_bd > 1e-4:
            inlier &= b_dists <= max(2.8 * med_bd, 4.0)

        # Guarantee at least 2 closest-to-median scans remain inliers
        if int(inlier.sum()) < 2:
            closest2 = np.argsort(devs)[:2]
            inlier[:] = False
            inlier[closest2] = True

        # Smooth Tukey biweight on surviving inliers so borderline deltas barely pull the mean
        tukey_c = max(1.10 * thresh_ipd, 0.40)
        u = devs / tukey_c
        delta_wts = np.where(u < 1.0, (1.0 - u * u) ** 2, 0.05)
        delta_wts = np.clip(delta_wts, 0.08, 1.0)

    w_use = wts * delta_wts * inlier.astype(np.float64)
    w_sum = float(np.sum(w_use))
    beta_avg = (w_use[:, None] * betas).sum(axis=0) / max(w_sum, 1e-9)
    s_avg = float(np.sum(w_use * scales) / max(w_sum, 1e-9))

    in_ipds = ipds[inlier]
    ipd_spread = float(in_ipds.max() - in_ipds.min()) if len(in_ipds) >= 2 else 0.0
    outlier_indices = [int(i) for i in range(n) if not inlier[i]]
    w_max = float(np.max(w_use)) if np.max(w_use) > 1e-9 else 1.0
    rel_weights = [round(float(w / w_max), 2) for w in w_use]

    return dict(
        beta_avg=beta_avg,
        scale_avg=s_avg,
        multi_scan=dict(
            count=n,
            inliers=int(inlier.sum()),
            outliers=len(outlier_indices),
            outlier_indices=outlier_indices,
            ipd_spread_mm=round(ipd_spread, 4),
            scan_ipds=[round(float(x), 1) for x in ipds],
            scan_grades=[str(f.get("quality_grade", "fair")) for f in fits],
            scan_weights=rel_weights,
        ),
    )


def _compute_card_shots_consensus(shot_evals: list[dict], outlier_tol_mm: float = 1.5) -> dict:
    """Apply robust median outlier rejection across multi-shot card Far IPD estimates.

    If >= 3 shots have valid far_ipd_mm, computes median and marks any shot with
    |val - med| > outlier_tol_mm as an outlier (provided >= 2 inliers remain).
    Picks the single cleanest inlier (closest to consensus, tie-break by lowest svd_tilt_deg).
    """
    valid = [
        ev for ev in shot_evals
        if ev.get("info") is not None and 48.0 <= float(ev["info"]["far_ipd_mm"]) <= 82.0
    ]
    if not valid:
        return dict(inliers=[], outliers=[], consensus_ipd_mm=None, spread_mm=None, best_eval=None)

    vals = np.array([float(ev["info"]["far_ipd_mm"]) for ev in valid], dtype=np.float64)
    inliers = list(valid)
    outliers: list[dict] = []

    if len(valid) >= 3:
        med = float(np.median(vals))
        keep_mask = np.abs(vals - med) <= outlier_tol_mm
        if int(keep_mask.sum()) >= 2:
            inliers = [ev for ev, keep in zip(valid, keep_mask) if keep]
            outliers = [ev for ev, keep in zip(valid, keep_mask) if not keep]

    inlier_ipds = [float(ev["info"]["far_ipd_mm"]) for ev in inliers]
    if len(inlier_ipds) == 2 and abs(inlier_ipds[0] - inlier_ipds[1]) <= outlier_tol_mm:
        consensus_ipd = round(float(np.mean(inlier_ipds)), 2)
    else:
        consensus_ipd = round(float(np.median(inlier_ipds)), 2)
    spread_mm = round(float(max(inlier_ipds) - min(inlier_ipds)), 2)

    best_eval = min(
        inliers,
        key=lambda ev: (
            round(abs(float(ev["info"]["far_ipd_mm"]) - consensus_ipd), 4),
            float(ev["info"]["svd_tilt_deg"]),
        ),
    )
    return dict(
        inliers=inliers,
        outliers=outliers,
        consensus_ipd_mm=consensus_ipd,
        spread_mm=spread_mm,
        best_eval=best_eval,
    )


def _bake_vertex_colors(verts: np.ndarray, v_normals: np.ndarray,
                        views_meta: list[dict], f: float, cx: float, cy: float,
                        k1: float, img_w: int, img_h: int) -> np.ndarray:
    """Project fitted mesh vertices into captured RGB keyframes to bake vertex colors."""
    V = len(verts)
    c_acc = np.zeros((V, 3), dtype=np.float64)
    w_acc = np.zeros(V, dtype=np.float64)
    has_primary_front = any(
        vm.get("rgb_img") is not None and str(vm.get("pose_tag", "")) == "front"
        for vm in views_meta
    )

    for vm in views_meta:
        rgb = vm.get("rgb_img")
        if rgb is None:
            continue
        ih, iw = rgb.shape[:2]
        sx = float(iw) / float(img_w)
        sy = float(ih) / float(img_h)
        rvec = vm["rvec"]
        tvec = vm["tvec"]
        R = Rotation.from_rotvec(rvec).as_matrix()
        n_cam_z = v_normals @ R[2, :]  # negative when facing camera
        facing = np.clip(-n_cam_z, 0.0, 1.0)
        vis = facing > 0.25
        if not vis.any():
            continue
        proj, _ = _project_points_R(verts[vis], R, tvec, f, cx, cy, k1)
        u_s = proj[:, 0] * sx
        v_s = proj[:, 1] * sy
        in_b = (u_s >= 1.0) & (u_s < iw - 2.0) & (v_s >= 1.0) & (v_s < ih - 2.0)
        if not in_b.any():
            continue
        vis_idx = np.where(vis)[0][in_b]
        ui = np.round(u_s[in_b]).astype(np.int32)
        vi = np.round(v_s[in_b]).astype(np.int32)
        # Prefer primary frontal view to keep consistent skin exposure; blend return-sweep frames cleanly
        tag = str(vm.get("pose_tag", ""))
        if tag == "front":
            view_w = 1.8
        elif abs(vm.get("yaw_deg", 0.0)) < 15.0:
            view_w = 1.0 if has_primary_front else 1.6
        elif tag.endswith("_2"):
            view_w = 0.75
        else:
            view_w = 0.9
        w = (facing[vis_idx] ** 2.5) * view_w
        c_acc[vis_idx] += rgb[vi, ui] * w[:, None]
        w_acc[vis_idx] += w

    ok = w_acc > 1e-6
    if ok.any():
        med_skin = np.median(c_acc[ok] / w_acc[ok, None], axis=0)
    else:
        med_skin = np.array([0.78, 0.70, 0.65], dtype=np.float64)
    out = np.tile(med_skin, (V, 1))
    out[ok] = c_acc[ok] / w_acc[ok, None]
    return np.clip(out, 0.0, 1.0).astype(np.float64)


# --------------------------------------------------------------------------- Main Reconstruction Entry Point
def reconstruct_webcam_face(payload: dict, out_dir: str | Path,
                            basis_path: str | Path | None = None,
                            progress_cb: Callable[[str, int], None] | None = None) -> dict:
    """Reconstruct a metric 3D face mesh from guided multi-view webcam keyframes + forehead card.

    Writes `fused_face_native.ply`, `fused_face_preview.ply`, and `fusion_report.json`
    into `out_dir`, returning the exact `fusion_report` dict expected by Steps 3 & 4!
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_bp = Path(basis_path) if basis_path else resolve_basis_path(payload.get("basis_model"))
    bp_low = str(resolved_bp).lower()
    basis_label = (
        "Google GNM v4" if "gnm" in bp_low else ("FLAME 2023 Open" if "flame" in bp_low else "ICT-FaceKit")
    )
    if progress_cb:
        progress_cb(f"Loading {basis_label} parametric basis...", 8)

    n_modes = int(payload.get("n_modes", 45))
    basis = load_ict_basis(resolved_bp, n_fit_modes=n_modes)
    K = basis["K"]

    img_w = int(payload["img_w"])
    img_h = int(payload["img_h"])
    cx, cy = 0.5 * float(img_w), 0.5 * float(img_h)
    device_label = str(payload.get("device_label", ""))

    # 1. Lookup webcam prior & optionally refine (f, k1) from multi-angle card tilt frames
    prior = lookup_webcam_prior(device_label, img_w, img_h)
    f_init = float(prior["f_px_prior"])
    k1_est = float(prior["k1_prior"])
    prior_w = float(prior["prior_weight"])

    # Share/lock camera focal length across back-to-back passes on the same webcam & resolution!
    # Eliminates pass-to-pass HFOV drift (like a calibrated lens) without requiring extra hardware.
    session_f_vals: list[float] = []
    for pf in (payload.get("previous_fits") or []):
        if not isinstance(pf, dict):
            continue
        pf_w = pf.get("img_w")
        if pf_w is not None and int(pf_w) != int(img_w):
            continue
        if pf.get("f_solved_px") is not None:
            fv = float(pf["f_solved_px"])
            if 0.45 * img_w <= fv <= 2.25 * img_w:
                session_f_vals.append(fv)
        elif pf.get("hfov_solved_deg") is not None:
            hv = float(pf["hfov_solved_deg"])
            if 32.0 <= hv <= 115.0:
                session_f_vals.append(0.5 * float(img_w) / math.tan(math.radians(0.5 * hv)))
    has_session_f_lock = len(session_f_vals) > 0
    if has_session_f_lock:
        f_session = float(np.median(session_f_vals))
        f_init = f_session
        prior_w = max(prior_w, 0.85)

    card_cal = payload.get("card_calibration") or {}
    raw_ref_type = str(card_cal.get("ref_type", "card")).strip().lower()
    ref_type = "sphere" if raw_ref_type in ("sphere", "sphere_dot") else ("card" if raw_ref_type == "card" else "card")
    sphere_dot_tilts: list[float] = []
    sphere_diameter_mm = float(np.clip(float(card_cal.get("sphere_diameter_mm") or 40.0), 12.0, 90.0))
    sphere_circle_top = card_cal.get("sphere_circle_px")
    card_corners = card_cal.get("card_corners_px")
    card_shots_raw = card_cal.get("card_shots") or []
    extra_quads = card_cal.get("extra_card_quads_px") or []
    gaze_mode = str(card_cal.get("gaze_mode", "lens")).strip().lower()
    vergence_offset_mm = 0.0 if gaze_mode == "far" else EYE_ROTATION_CENTER_OFFSET_MM
    raw_card_samples = card_cal.get("card_ipd_samples_mm") or []
    card_ipd_samples_mm = [
        float(v) for v in raw_card_samples
        if isinstance(v, (int, float)) and 48.0 <= float(v) <= 82.0
    ]
    known_ipd_mm = card_cal.get("known_ipd_mm")
    if known_ipd_mm is not None:
        known_ipd_mm = float(known_ipd_mm)
        if known_ipd_mm < 45.0 or known_ipd_mm > 82.0:
            known_ipd_mm = None

    lm_ids = basis["lm_ids"]
    lm_wts = basis["lm_wts"]
    L = len(lm_ids)
    lm_neutral = basis["lm_neutral"]
    lm_normals = basis["lm_normals"]
    lm_basis = basis["lm_basis"]
    pL_neu, pR_neu = basis["pupil_L_neutral"], basis["pupil_R_neutral"]
    pL_bas, pR_bas = basis["pupil_L_basis"], basis["pupil_R_basis"]
    fh_neu, fh_bas = basis["fh_neutral"], basis["fh_basis"]

    # On card_calibration / sphere frames, forehead landmarks are occluded -> mask forehead/brow weights!
    _FOREHEAD_BROW_IDS = {10, 151, 109, 67, 103, 54, 21, 108, 69, 104, 68, 338, 297, 332, 284, 251, 337, 299, 333, 298, 9, 8}
    is_fh_lm = np.array([int(i) in _FOREHEAD_BROW_IDS for i in lm_ids], dtype=bool)

    # Parse optional multi-shot multi-distance card OR sphere calibration frames (filtering excluded/invalid shots)
    parsed_card_shots: list[dict] = []
    for idx_s, s in enumerate(card_shots_raw):
        if not isinstance(s, dict) or bool(s.get("excluded", False)):
            continue
        lm_raw = s.get("landmarks_2d")
        if lm_raw is None:
            continue
        s_ref = str(s.get("ref_type", ref_type)).strip().lower()
        try:
            lm_all = _to_pixel_landmarks(lm_raw, img_w, img_h)
            if len(lm_all) < 468:
                continue
            lm_sel = lm_all[lm_ids]
            if not np.all(np.isfinite(lm_sel)):
                continue
        except Exception:
            continue
        pL_s, pR_s = _extract_iris_pixels(lm_all)
        if s_ref in ("sphere", "sphere_dot") or s.get("sphere_circle_px") is not None:
            sc_raw = s.get("sphere_circle_px")
            if sc_raw is None or len(sc_raw) < 3:
                continue
            sc_arr = np.asarray(sc_raw[:3], dtype=np.float64)
            if not np.all(np.isfinite(sc_arr)) or sc_arr[2] < 4.0:
                continue
            # Third Eye v2: append [dot_x, dot_y, rim x/y ...] so every solve_single_sphere_pose() call site
            # (Pass 1, joint BA tie, Pass 2, final f_opt) uses the exact cone + dot-axis pose automatically.
            rim_raw = s.get("sphere_rim_pts_px")
            if rim_raw:
                try:
                    rim_arr = np.asarray(rim_raw, dtype=np.float64).reshape(-1, 2)
                    dot_raw = s.get("sphere_dot_px")
                    dot_arr = np.asarray(dot_raw[:2], dtype=np.float64) if dot_raw else np.array([np.nan, np.nan])
                    if rim_arr.shape[0] >= 16 and np.all(np.isfinite(rim_arr)):
                        sc_arr = np.concatenate([sc_arr, dot_arr, rim_arr.ravel()])
                except Exception:
                    pass
            s_diam = float(np.clip(float(s.get("sphere_diameter_mm") or sphere_diameter_mm), 12.0, 90.0))
            if s.get("sphere_dot_tilt_deg") is not None:
                try:
                    dt_val = float(s.get("sphere_dot_tilt_deg"))
                    if np.isfinite(dt_val) and 0.0 <= dt_val <= 90.0:
                        sphere_dot_tilts.append(dt_val)
                except Exception:
                    pass
            parsed_card_shots.append(
                dict(
                    index=idx_s,
                    label=str(s.get("label", f"shot_{idx_s + 1}")),
                    ref_type="sphere",
                    lm_px=lm_sel,
                    pupil_L_px=pL_s,
                    pupil_R_px=pR_s,
                    card_corners_px=None,
                    sphere_circle_px=sc_arr,
                    sphere_diameter_mm=s_diam,
                )
            )
            continue

        c_raw = s.get("card_corners_px")
        if c_raw is None:
            continue
        try:
            c_arr = np.asarray(c_raw, dtype=np.float64)
            if c_arr.ndim != 2 or c_arr.shape[0] != 4 or c_arr.shape[1] < 2:
                continue
            c_arr = c_arr[:, :2].copy()
            if not np.all(np.isfinite(c_arr)):
                continue
        except Exception:
            continue
        parsed_card_shots.append(
            dict(
                index=idx_s,
                label=str(s.get("label", f"shot_{idx_s + 1}")),
                ref_type="card",
                lm_px=lm_sel,
                pupil_L_px=pL_s,
                pupil_R_px=pR_s,
                card_corners_px=c_arr,
                sphere_circle_px=None,
                sphere_diameter_mm=None,
            )
        )

    is_sphere_mode = (
        ref_type == "sphere"
        or (bool(parsed_card_shots) and all(sh.get("ref_type") == "sphere" for sh in parsed_card_shots))
        or (sphere_circle_top is not None and len(sphere_circle_top) >= 3)
    )

    card_tilt_report = None
    has_card = (not is_sphere_mode) and card_corners is not None and len(card_corners) == 4
    has_sphere = is_sphere_mode and sphere_circle_top is not None and len(sphere_circle_top) >= 3
    primary_quad_for_tilt = card_corners if has_card else (
        parsed_card_shots[0]["card_corners_px"] if (parsed_card_shots and not is_sphere_mode) else None
    )
    if primary_quad_for_tilt is not None and len(extra_quads) >= 2:
        if progress_cb:
            progress_cb("Refining lens focal length & distortion from card tilt...", 15)
        all_quads = [np.asarray(primary_quad_for_tilt, dtype=np.float64)] + [
            np.asarray(q, dtype=np.float64) for q in extra_quads if len(q) == 4
        ]
        card_tilt_report = refine_intrinsics_from_card_quads(all_quads, img_w, img_h, f_init, k1_est, prior_w)
        f_init = float(card_tilt_report["f_px"])
        k1_est = float(card_tilt_report["k1"])
        if card_tilt_report["refined_from_card_tilt"]:
            prior_w = max(prior_w, 0.55)

    # 2. Parse multi-view keyframes (+ forehead calibration view if landmarks were captured on it)
    raw_views = list(payload.get("views") or [])
    if not raw_views:
        raise ValueError("No webcam keyframes provided for reconstruction.")

    parsed_views: list[dict] = []
    for idx_v, v in enumerate(raw_views):
        lm_px_all = _to_pixel_landmarks(v["landmarks_2d"], img_w, img_h)
        if len(lm_px_all) < 468:
            raise ValueError(f"View {idx_v} has only {len(lm_px_all)} landmarks (need >= 468).")
        pL_px, pR_px = _extract_iris_pixels(lm_px_all)
        sil_raw = v.get("silhouette_contour")
        sil_px = None
        if sil_raw is not None and len(sil_raw) >= 6:
            sil_px = _to_pixel_landmarks(sil_raw, img_w, img_h)
        rgb_img = _decode_rgb_image(v.get("rgb_jpeg_b64")) if v.get("rgb_jpeg_b64") else None
        parsed_views.append(
            dict(
                pose_tag=str(v.get("pose_tag", f"view_{idx_v}")),
                lm_px=lm_px_all[lm_ids],  # (L, 2)
                pupil_L_px=pL_px,
                pupil_R_px=pR_px,
                sil_px=sil_px,
                rgb_img=rgb_img,
                is_card_frame=bool(v.get("is_card_frame", False)),
                card_corners_px=np.asarray(v["card_corners_px"], dtype=np.float64) if v.get("card_corners_px") else None,
            )
        )

    # Evaluate multi-shot card calibration frames (Pass 1) with robust outlier rejection
    eye_mid_0 = 0.5 * (pL_neu + pR_neu)
    inlier_card_shots: list[dict] = []
    best_card_eval: dict | None = None
    multi_shot_consensus_ipd: float | None = None
    card_shots_total = len(card_shots_raw)
    card_shots_used = 0
    card_ipd_spread_mm: float | None = None

    contact_anchor_info = None
    if THIRD_EYE_CONTACT_ANCHOR and parsed_card_shots and any(sh.get("ref_type") == "sphere" for sh in parsed_card_shots):
        offs = []
        for sh in parsed_card_shots:
            if sh.get("ref_type") != "sphere" or sh.get("sphere_circle_px") is None:
                continue
            sp = solve_single_sphere_pose(sh["sphere_circle_px"], sh["sphere_diameter_mm"], f_init, cx, cy, k1_est)
            if not sp.get("third_eye_exact") or sp.get("contact_mm") is None:
                continue
            rv_a, _ = _init_head_pose_pnp(lm_neutral[~is_fh_lm], sh["lm_px"][~is_fh_lm], f_init, cx, cy, k1_est)
            R_a = Rotation.from_rotvec(rv_a).as_matrix()
            dz0 = float(np.clip((R_a @ (eye_mid_0 - fh_neu))[2] + ENTRANCE_PUPIL_DEPTH_OFFSET_MM, 0.0, 26.0))
            off = _contact_offset_head(sp["contact_mm"], sh["pupil_L_px"], sh["pupil_R_px"], R_a, f_init, cx, cy, dz0)
            if off is not None and -25.0 <= off[0] <= 25.0 and 5.0 <= off[1] <= 70.0:
                offs.append(off)
        if offs:
            x_med = float(np.median([o[0] for o in offs]))
            h_med = float(np.median([o[1] for o in offs]))
            patch = _forehead_contact_patch(basis, x_med, h_med)
            if patch is not None:
                fh_neu, fh_bas = patch
                contact_anchor_info = dict(contact_x_mm=round(x_med, 2), contact_h_mm=round(h_med, 2), n_shots=len(offs))

    if parsed_card_shots:
        non_fh_mask = ~is_fh_lm
        card_shot_evals: list[dict] = []
        for sh in parsed_card_shots:
            rv_s, tv_s = _init_head_pose_pnp(
                lm_neutral[non_fh_mask], sh["lm_px"][non_fh_mask], f_init, cx, cy, k1_est
            )
            R_s = Rotation.from_rotvec(rv_s).as_matrix()
            if sh.get("ref_type") == "sphere" and sh.get("sphere_circle_px") is not None:
                cpose_s = solve_single_sphere_pose(
                    sh["sphere_circle_px"], sh["sphere_diameter_mm"], f_init, cx, cy, k1_est
                )
                dz_cam = float(
                    np.clip(
                        (R_s @ (eye_mid_0 - fh_neu))[2] + ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
                        0.0,
                        26.0,
                    )
                )
                info_s = _estimate_sphere_far_ipd(
                    sh, cpose_s, R_s, f_init, dz_cam, pL_neu, pR_neu,
                    vergence_offset_mm=vergence_offset_mm,
                )
            else:
                cpose_s = solve_single_card_pose(sh["card_corners_px"], f_init, cx, cy, k1_est)
                dz_cam = float(
                    np.clip(
                        (R_s @ (eye_mid_0 - fh_neu))[2] + 0.5 * CARD_THICKNESS_MM + ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
                        0.0,
                        26.0,
                    )
                )
                info_s = _estimate_card_far_ipd(
                    sh, cpose_s, R_s, f_init, dz_cam, pL_neu, pR_neu,
                    vergence_offset_mm=vergence_offset_mm,
                )
            sh["rvec0"] = rv_s
            sh["tvec0"] = tv_s
            card_shot_evals.append(dict(shot=sh, card_pose=cpose_s, info=info_s))

        cons1 = _compute_card_shots_consensus(card_shot_evals, outlier_tol_mm=1.5)
        inlier_card_shots = cons1["inliers"]
        best_card_eval = cons1["best_eval"]
        multi_shot_consensus_ipd = cons1["consensus_ipd_mm"]
        card_ipd_spread_mm = cons1["spread_mm"]
        card_shots_used = len(inlier_card_shots)
        if best_card_eval is None and card_shot_evals:
            best_card_eval = min(card_shot_evals, key=lambda ev: float(ev["card_pose"]["tilt_deg"]))

    # Include the forehead calibration frame itself as a view if its landmarks were passed separately
    card_view_idx: int | None = None
    for i, pv in enumerate(parsed_views):
        if pv["is_card_frame"] and (pv["card_corners_px"] is not None or pv.get("sphere_circle_px") is not None):
            card_view_idx = i
            break
    if card_view_idx is None:
        if best_card_eval is not None:
            sh_best = best_card_eval["shot"]
            parsed_views.insert(
                0,
                dict(
                    pose_tag="card_calibration",
                    lm_px=sh_best["lm_px"],
                    pupil_L_px=sh_best["pupil_L_px"],
                    pupil_R_px=sh_best["pupil_R_px"],
                    sil_px=None,
                    rgb_img=None,
                    is_card_frame=True,
                    ref_type=sh_best.get("ref_type", "card"),
                    card_corners_px=sh_best.get("card_corners_px"),
                    sphere_circle_px=sh_best.get("sphere_circle_px"),
                    sphere_diameter_mm=sh_best.get("sphere_diameter_mm"),
                    _pre_rvec0=sh_best["rvec0"],
                    _pre_tvec0=sh_best["tvec0"],
                    _card_shot_index=sh_best["index"],
                ),
            )
            card_view_idx = 0
        elif (has_card or has_sphere) and card_cal.get("landmarks_2d") is not None:
            lm_card_all = _to_pixel_landmarks(card_cal["landmarks_2d"], img_w, img_h)
            pL_c, pR_c = _extract_iris_pixels(lm_card_all)
            parsed_views.insert(
                0,
                dict(
                    pose_tag="card_calibration",
                    lm_px=lm_card_all[lm_ids],
                    pupil_L_px=pL_c,
                    pupil_R_px=pR_c,
                    sil_px=None,
                    rgb_img=None,
                    is_card_frame=True,
                    ref_type="sphere" if has_sphere else "card",
                    card_corners_px=None if has_sphere else np.asarray(card_corners, dtype=np.float64),
                    sphere_circle_px=np.asarray(sphere_circle_top[:3], dtype=np.float64) if has_sphere else None,
                    sphere_diameter_mm=sphere_diameter_mm if has_sphere else None,
                ),
            )
            card_view_idx = 0

    if not card_shots_raw:
        if card_view_idx is not None:
            card_shots_total = 1
            card_shots_used = 1
            card_ipd_spread_mm = 0.0
        else:
            card_shots_total = 0
            card_shots_used = 0
            card_ipd_spread_mm = None

    V = len(parsed_views)
    if progress_cb:
        progress_cb(f"Initializing 6-DoF head poses across {V} views...", 25)

    # 3. Stage 1: Initial per-view PnP on neutral face
    rvecs0 = []
    tvecs0 = []
    for i, pv in enumerate(parsed_views):
        if pv.get("_pre_rvec0") is not None and pv.get("_pre_tvec0") is not None:
            rv, tv = pv["_pre_rvec0"].copy(), pv["_pre_tvec0"].copy()
        else:
            # Use non-occluded landmarks for initial PnP
            use_m = ~is_fh_lm if pv["is_card_frame"] else np.ones(L, dtype=bool)
            rv, tv = _init_head_pose_pnp(lm_neutral[use_m], pv["lm_px"][use_m], f_init, cx, cy, k1_est)
        rvecs0.append(rv)
        tvecs0.append(tv)

    # Compute initial global scale from the forehead card or sphere (or known IPD fallback)
    s_init = 1.0
    card_pose_init = None
    card_est_ipd_mm = None
    card_ipd_info = None
    active_sphere_circle = None
    active_sphere_diam = sphere_diameter_mm
    if card_view_idx is not None:
        pv_c = parsed_views[card_view_idx]
        if pv_c.get("sphere_circle_px") is not None:
            active_sphere_circle = pv_c["sphere_circle_px"]
            active_sphere_diam = float(pv_c.get("sphere_diameter_mm") or sphere_diameter_mm)
            if best_card_eval is not None and pv_c.get("_card_shot_index") is not None:
                card_pose_init = best_card_eval["card_pose"]
            else:
                card_pose_init = solve_single_sphere_pose(
                    active_sphere_circle, active_sphere_diam, f_init, cx, cy, k1_est
                )
        elif best_card_eval is not None and pv_c.get("_card_shot_index") is not None:
            card_pose_init = best_card_eval["card_pose"]
        else:
            card_pose_init = solve_single_card_pose(
                pv_c["card_corners_px"], f_init, cx, cy, k1_est
            )
        # Distance ratio between true forehead contact depth and neutral-face PnP forehead depth
        R_c = Rotation.from_rotvec(rvecs0[card_view_idx]).as_matrix()
        fh_cam_neutral = R_c @ fh_neu + tvecs0[card_view_idx]
        z_face_fh = float(fh_cam_neutral[2])
        if active_sphere_circle is not None:
            z_card = float(card_pose_init["card_z_mm"])  # already Z_center + R_sph = forehead plane!
        else:
            z_card = float(card_pose_init["card_z_mm"]) + 0.5 * CARD_THICKNESS_MM
        if z_face_fh > 80.0 and z_card > 80.0:
            s_init = float(np.clip(z_card / z_face_fh, 0.79, 1.25))
            # Rescale all initial translations by s_init so projections stay unchanged!
            tvecs0 = [tv * s_init for tv in tvecs0]
        # Direct tilt-invariant, pitch-compensated, vergence-corrected Far IPD estimate
        if multi_shot_consensus_ipd is not None and best_card_eval is not None:
            card_est_ipd_mm = multi_shot_consensus_ipd
            card_ipd_info = best_card_eval["info"]
        elif active_sphere_circle is not None:
            brow_to_ep_dz0 = float(
                np.clip((R_c @ (eye_mid_0 - fh_neu))[2] + ENTRANCE_PUPIL_DEPTH_OFFSET_MM, 0.0, 26.0)
            )
            card_ipd_info = _estimate_sphere_far_ipd(
                pv_c, card_pose_init, R_c, f_init, brow_to_ep_dz0, pL_neu, pR_neu,
                vergence_offset_mm=vergence_offset_mm,
            )
            if card_ipd_info is not None:
                card_est_ipd_mm = card_ipd_info["far_ipd_mm"]
                if card_ipd_samples_mm:
                    card_est_ipd_mm = round(float(np.median(card_ipd_samples_mm + [card_est_ipd_mm])), 2)
        else:
            brow_to_cornea_dz0 = float(
                np.clip(
                    (R_c @ (eye_mid_0 - fh_neu))[2] + 0.5 * CARD_THICKNESS_MM + ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
                    0.0,
                    26.0,
                )
            )
            card_ipd_info = _estimate_card_far_ipd(
                pv_c, card_pose_init, R_c, f_init, brow_to_cornea_dz0, pL_neu, pR_neu,
                vergence_offset_mm=vergence_offset_mm,
            )
            if card_ipd_info is not None:
                card_est_ipd_mm = card_ipd_info["far_ipd_mm"]
                if card_ipd_samples_mm:
                    all_s = card_ipd_samples_mm + [card_est_ipd_mm]
                    card_est_ipd_mm = round(float(np.median(all_s)), 2)
    elif known_ipd_mm is not None:
        neu_ipd = float(np.linalg.norm(pL_neu - pR_neu))
        s_init = float(np.clip(known_ipd_mm / neu_ipd, 0.75, 1.30))
        tvecs0 = [tv * s_init for tv in tvecs0]

    # Precompute view-dependent landmark visibility weights (down-weight far-side grazing landmarks!)
    view_lm_weights = []
    view_yaws = []
    for i, pv in enumerate(parsed_views):
        R_i = Rotation.from_rotvec(rvecs0[i]).as_matrix()
        # Landmark outward normal in camera frame: facing camera means n_cam_z < 0
        n_cam_z = lm_normals @ R_i[2, :]
        w_vis = np.clip((-n_cam_z - 0.12) / 0.35, 0.0, 1.0)
        w = np.sqrt(lm_wts) * w_vis
        if pv["is_card_frame"]:
            w[is_fh_lm] = 0.0
        view_lm_weights.append(w)
        view_yaws.append(_yaw_deg_from_rvec(rvecs0[i]))

    # 4. Stage 2: Joint Multi-View Bundle Adjustment (beta + log_scale + log_f + V * 6 poses)
    if progress_cb:
        progress_cb("Solving multi-view 3D face geometry & silhouette fit...", 48)

    # Keep silhouette vertices strictly on the rigid upper/mid-face (Y >= -18 mm: above mouth/chin!)
    # so lower-face shadows, beards, or jaw motion can never trigger Habsburg-chin/caveman-brow PCA blowups.
    upper_sil_m = basis["sil_neutral"][:, 1] >= -18.0
    sil_neutral = basis["sil_neutral"][upper_sil_m]
    sil_normals = basis["sil_normals"][upper_sil_m]
    sil_basis = basis["sil_basis"][:, upper_sil_m, :]

    # Identify which views have usable, geometrically sane profile silhouettes
    # (filters out messy background segmentation masks in dim/backlit rooms automatically!)
    sil_views = []
    for i, pv in enumerate(parsed_views):
        if pv["sil_px"] is None or len(pv["sil_px"]) < 6 or abs(view_yaws[i]) < 22.0:
            continue
        s0 = _profile_silhouette_residual(
            sil_neutral * s_init, sil_normals, rvecs0[i], tvecs0[i], f_init, cx, cy, k1_est, pv["sil_px"], view_yaws[i]
        )
        nz = np.abs(s0[s0 != 0.0])
        if len(nz) >= 6 and float(np.median(nz)) <= 20.0:
            sil_views.append(i)

    # Parameter vector: [beta (K), log_s (1), log_f (1), poses (V * 6), optional card_pose (6)]
    has_sphere_opt = card_view_idx is not None and active_sphere_circle is not None and card_pose_init is not None
    has_card_pose_opt = card_view_idx is not None and (not has_sphere_opt) and card_pose_init is not None
    x0_parts = [np.zeros(K, dtype=np.float64), np.array([math.log(s_init), math.log(f_init)], dtype=np.float64)]
    for i in range(V):
        x0_parts.append(np.concatenate([rvecs0[i], tvecs0[i]]))
    if has_card_pose_opt:
        x0_parts.append(np.concatenate([card_pose_init["rvec"], card_pose_init["tvec"]]))
    x0 = np.concatenate(x0_parts)

    lb = np.full_like(x0, -np.inf)
    ub = np.full_like(x0, np.inf)
    # Tight anatomical bounds (+/-2.5 sigma per PCA mode) prevent caricature brow/chin blowups under noisy frames!
    lb[:K], ub[:K] = -2.5, 2.5
    lb[K], ub[K] = math.log(0.78), math.log(1.26)
    long_dim = float(max(img_w, img_h))
    if has_session_f_lock:
        lb[K + 1], ub[K + 1] = math.log(max(0.45 * long_dim, f_init * 0.975)), math.log(min(2.25 * long_dim, f_init * 1.025))
    else:
        lb[K + 1], ub[K + 1] = math.log(0.45 * long_dim), math.log(2.25 * long_dim)
    # Guarantee x0 is strictly feasible inside [lb, ub] regardless of card/prior extremes
    x0[:K + 2] = np.clip(x0[:K + 2], lb[:K + 2] + 1e-5, ub[:K + 2] - 1e-5)

    # Regularization weights (calibrated in pixel-equivalent residual units)
    # Realistic MAP prior on PCA modes (beta ~ N(0, I)) prevents noisy views from chasing extreme modes
    mode_idx = np.arange(K, dtype=np.float64)
    w_beta_reg = 1.65 * (1.0 + 0.05 * mode_idx)
    w_scale_reg = 0.6
    w_f_reg = 24.0 if has_session_f_lock else (12.0 * math.sqrt(max(prior_w, 0.05)))
    w_iris = 3.5
    w_sil = 0.90
    w_card_corners = 4.5  # Exact 4-corner card reprojection inside joint BA (smooth d/df!)
    w_card_plane = 3.5    # Soft forehead depth tie (lets card pose follow forehead without distorting scale!)
    w_card_ipd = 0.0 if known_ipd_mm is not None else 7.5  # Pure card-frame metric IPD anchor (yields cleanly if user enters Known IPD)
    w_known_ipd = 12.0    # Replicated across 16 entries so explicit known IPD is strictly respected under soft_l1

    card_quad_ordered = card_pose_init["quad_ordered"] if has_card_pose_opt else None
    card_off = K + 2 + 6 * V

    # Pre-reshape basis matrices for single-BLAS matmul speed in Pyodide
    lm_basis_2d = lm_basis.reshape(K, L * 3)
    sil_basis_2d = sil_basis.reshape(K, len(sil_neutral) * 3) if sil_views else None
    sil_views_set = set(sil_views)

    # Precompute static residual slice offsets for exact block-colored finite-difference Jacobian.
    # Keeps exact dense TRF SVD solver while cutting residual evaluations by >2x on 12-14 views.
    view_slices: list[tuple[int, int]] = []
    cur_off = 0
    for i, pv in enumerate(parsed_views):
        v_start = cur_off
        cur_off += 2 * L
        if abs(view_yaws[i]) < 48.0 and pv["pupil_L_px"] is not None and pv["pupil_R_px"] is not None:
            cur_off += 4
        if i in sil_views_set:
            cur_off += len(pv["sil_px"])
        view_slices.append((v_start, cur_off))
    card_slice_start = cur_off
    card_pose_slice_end = card_slice_start + (23 if has_card_pose_opt else (12 if has_sphere_opt else 0))

    def residuals(x: np.ndarray) -> np.ndarray:
        beta = x[:K]
        s_g = math.exp(x[K])
        f_cur = math.exp(x[K + 1])

        lm_3d = s_g * (lm_neutral + (beta @ lm_basis_2d).reshape(L, 3))
        pL_3d = s_g * (pL_neu + beta @ pL_bas)
        pR_3d = s_g * (pR_neu + beta @ pR_bas)
        p_mid = 0.5 * (pL_3d + pR_3d)
        p_half = 0.5 * (pL_3d - pR_3d)

        if sil_views_set:
            sil_3d = s_g * (sil_neutral + (beta @ sil_basis_2d).reshape(-1, 3))
        else:
            sil_3d = None

        parts: list[np.ndarray] = []
        R_card_view = None

        # A. Multi-view landmark + iris reprojection residuals
        for i, pv in enumerate(parsed_views):
            off = K + 2 + 6 * i
            rv = x[off:off + 3]
            tv = x[off + 3:off + 6]
            R_i_cur = _rotvec_to_matrix(rv)
            if i == card_view_idx:
                R_card_view = R_i_cur
            proj, _ = _project_points_R(lm_3d, R_i_cur, tv, f_cur, cx, cy, k1_est)
            diff = (proj - pv["lm_px"]) * view_lm_weights[i][:, None]
            parts.append(diff.ravel())

            # Sub-pixel iris centers (when head is within +-48 deg yaw), modeling exact physical
            # near-camera eye vergence so 3D pL_3d / pR_3d represent true Far / VR Optical-Infinity IPD!
            if abs(view_yaws[i]) < 48.0 and pv["pupil_L_px"] is not None and pv["pupil_R_px"] is not None:
                d_eye_cam = max(float((R_i_cur @ p_mid + tv)[2]), 180.0)
                k_verg = d_eye_cam / (d_eye_cam + vergence_offset_mm)
                eyes_verged = np.vstack([p_mid + k_verg * p_half, p_mid - k_verg * p_half])
                e_proj, _ = _project_points_R(eyes_verged, R_i_cur, tv, f_cur, cx, cy, k1_est)
                parts.append(((e_proj[0] - pv["pupil_L_px"]) * w_iris))
                parts.append(((e_proj[1] - pv["pupil_R_px"]) * w_iris))

            # B. Profile / 3/4 outer silhouette contour residual
            if sil_3d is not None and i in sil_views_set:
                s_res = _profile_silhouette_residual(
                    sil_3d, sil_normals, rv, tv, f_cur, cx, cy, k1_est, pv["sil_px"], view_yaws[i],
                    R=R_i_cur,
                )
                if len(s_res) > 0:
                    parts.append(s_res * w_sil)

        # C. Exact joint ID-1 card pose + forehead-contact metric scale constraint (100% smooth d/df!)
        if has_card_pose_opt:
            rc_card = x[card_off:card_off + 3]
            tc_card = x[card_off + 3:card_off + 6]
            R_card_cur = _rotvec_to_matrix(rc_card)
            c_proj, _ = _project_points_R(CARD_CORNERS_3D, R_card_cur, tc_card, f_cur, cx, cy, k1_est)
            parts.append(((c_proj - card_quad_ordered) * w_card_corners).ravel())

            n_card = R_card_cur[:, 2]
            if n_card[2] > 0.0:
                n_card = -n_card
            off = K + 2 + 6 * card_view_idx
            R_c = R_card_view if R_card_view is not None else _rotvec_to_matrix(x[off:off + 3])
            t_c = x[off + 3:off + 6]
            # Card is pressed flat against the forehead -> card normal softly tracks head forward axis (+Z_face in cam coords)
            # Breaks the classic planar-PnP tilt/depth flip while still permitting real +/-10 deg forehead slope!
            n_fh_cam = R_c[:, 2]
            if n_fh_cam[2] > 0.0:
                n_fh_cam = -n_fh_cam
            parts.append((n_card - n_fh_cam) * 6.0)

            # Bound PCA contribution to the forehead card-contact plane (+/-5 mm max) so the optimizer
            # respects real forehead depth while NEVER mutating beta into a protruding brow/chin to chase a card offset!
            fh_3d = s_g * (fh_neu + np.clip(beta @ fh_bas, -5.0, 5.0))
            fh_cam = R_c @ fh_3d + t_c
            card_back = tc_card - CARD_THICKNESS_MM * n_card
            plane_err_mm = float(np.dot(fh_cam - card_back, n_card))
            # Replicate across 12 entries (scaled by 1/sqrt(12)) so soft_l1's per-element cap cannot
            # crush the only physical scale constraint under 3,000 real-world MediaPipe landmark residuals!
            parts.append(np.full(12, plane_err_mm * w_card_plane / math.sqrt(12.0), dtype=np.float64))

            # Direct FOV-invariant card-frame metric IPD anchor: locks solved 3D IPD directly to the
            # pure card-frame measurement (`card_est_ipd_mm`), preventing noisy multi-view landmarks or
            # focal-length drift from pulling tc_card backward and swinging IPD by +/-4-6 mm across scans!
            if w_card_ipd > 0.0 and card_est_ipd_mm is not None and 48.0 <= card_est_ipd_mm <= 82.0:
                cur_ipd = float(np.linalg.norm(pL_3d - pR_3d))
                parts.append(np.full(16, (cur_ipd - card_est_ipd_mm) * w_card_ipd / 4.0, dtype=np.float64))
        elif has_sphere_opt:
            # C-Sphere: Exact closed-form forehead-contact depth tie (zero tilt DoF needed!)
            sph_pose_cur = solve_single_sphere_pose(
                active_sphere_circle, active_sphere_diam, f_cur, cx, cy, k1_est
            )
            off = K + 2 + 6 * card_view_idx
            R_c = R_card_view if R_card_view is not None else _rotvec_to_matrix(x[off:off + 3])
            t_c = x[off + 3:off + 6]
            fh_3d = s_g * (fh_neu + np.clip(beta @ fh_bas, -5.0, 5.0))
            fh_cam = R_c @ fh_3d + t_c
            z_err_mm = float(fh_cam[2] - sph_pose_cur["card_z_mm"])
            parts.append(np.full(12, z_err_mm * w_card_plane / math.sqrt(12.0), dtype=np.float64))
            if w_card_ipd > 0.0 and card_est_ipd_mm is not None and 48.0 <= card_est_ipd_mm <= 82.0:
                cur_ipd = float(np.linalg.norm(pL_3d - pR_3d))
                parts.append(np.full(16, (cur_ipd - card_est_ipd_mm) * w_card_ipd / 4.0, dtype=np.float64))

        # D. Optional known-IPD cross-constraint (replicated so soft_l1 cannot ignore it)
        if known_ipd_mm is not None:
            cur_ipd = float(np.linalg.norm(pL_3d - pR_3d))
            parts.append(np.full(16, (cur_ipd - known_ipd_mm) * w_known_ipd / 4.0, dtype=np.float64))

        # E. Statistical priors (MAP regularization)
        # Replicate focal-length prior across 8 entries so soft_l1 cannot cap it against 2,800 landmark residuals
        parts.append(w_beta_reg * beta)
        parts.append(np.array([w_scale_reg * x[K]], dtype=np.float64))
        parts.append(np.full(8, w_f_reg * (x[K + 1] - math.log(f_init)) / math.sqrt(8.0), dtype=np.float64))
        return np.concatenate(parts)

    _res_cache: list = [None, None]

    def residuals_cached(x: np.ndarray) -> np.ndarray:
        r = residuals(x)
        _res_cache[0] = x.copy()
        _res_cache[1] = r
        return r

    def jac_block_fd(x: np.ndarray) -> np.ndarray:
        if _res_cache[0] is not None and np.array_equal(x, _res_cache[0]):
            r0 = _res_cache[1]
        else:
            r0 = residuals(x)
        J = np.zeros((len(r0), len(x)), dtype=np.float64)
        # Match scipy.optimize._numdiff._compute_absolute_step(rel_step=3e-5, method="2-point") exactly
        sign_x = np.where(x >= 0.0, 1.0, -1.0)
        default_h = 1.4901161193847656e-8 * sign_x * np.maximum(1.0, np.abs(x))
        h_vec = 3e-5 * sign_x * np.abs(x)
        h_vec = np.where((x + h_vec) - x == 0.0, default_h, h_vec)
        out_of_b = (x + h_vec > ub) | (x + h_vec < lb)
        h_vec = np.where(out_of_b, -h_vec, h_vec)
        x_work = x.copy()

        # 1. Global shape, scale, and focal length columns (K + 2)
        for j in range(K + 2):
            xj = float(x[j])
            x_pert = xj + float(h_vec[j])
            dx = x_pert - xj
            x_work[j] = x_pert
            J[:, j] = (residuals(x_work) - r0) / dx
            x_work[j] = xj

        # 2. Block-colored per-view 6-DoF poses (all V views in 6 calls instead of 6*V)
        for d in range(6):
            dxs = np.empty(V, dtype=np.float64)
            for i in range(V):
                col = K + 2 + 6 * i + d
                xc = float(x[col])
                x_pert = xc + float(h_vec[col])
                dxs[i] = x_pert - xc
                x_work[col] = x_pert
            diff_r = residuals(x_work) - r0
            for i in range(V):
                col = K + 2 + 6 * i + d
                s0, s1 = view_slices[i]
                J[s0:s1, col] = diff_r[s0:s1] / dxs[i]
                x_work[col] = x[col]
            if has_card_pose_opt or has_sphere_opt:
                c_col = K + 2 + 6 * card_view_idx + d
                J[card_slice_start:card_pose_slice_end, c_col] = (
                    diff_r[card_slice_start:card_pose_slice_end] / dxs[card_view_idx]
                )

        # 3. Optional 6-DoF card pose (only touches the 23 card pose/plane entries)
        if has_card_pose_opt:
            for d in range(6):
                col = card_off + d
                xc = float(x[col])
                x_pert = xc + float(h_vec[col])
                dx = x_pert - xc
                x_work[col] = x_pert
                r_pert = residuals(x_work)
                J[card_slice_start:card_pose_slice_end, col] = (
                    r_pert[card_slice_start:card_pose_slice_end] - r0[card_slice_start:card_pose_slice_end]
                ) / dx
                x_work[col] = xc

        return J

    sol = least_squares(
        residuals_cached,
        x0,
        jac=jac_block_fd,
        bounds=(lb, ub),
        method="trf",
        loss="soft_l1",
        f_scale=2.2,
        x_scale="jac",
        xtol=1e-4,
        ftol=1e-4,
        max_nfev=75,
    )

    # Pass 2: Personalized 3D Brow-to-Cornea Depth Re-Anchoring!
    # Pass 1 used neutral average brow depth (~10.5 mm); now re-compute card/sphere Far IPD using the user's
    # OWN solved 3D forehead-to-cornea Z offset and solved focal length, then warm-start polish (~30 ms).
    if (has_card_pose_opt or has_sphere_opt) and known_ipd_mm is None and card_est_ipd_mm is not None:
        beta_p1 = sol.x[:K]
        s_p1 = float(math.exp(sol.x[K]))
        f_p1 = float(math.exp(sol.x[K + 1]))
        off_c = K + 2 + 6 * card_view_idx
        R_c_p1 = Rotation.from_rotvec(sol.x[off_c:off_c + 3]).as_matrix()
        fh_p1 = s_p1 * (fh_neu + np.clip(beta_p1 @ fh_bas, -6.0, 6.0))
        pL_p1 = s_p1 * (pL_neu + beta_p1 @ pL_bas)
        pR_p1 = s_p1 * (pR_neu + beta_p1 @ pR_bas)
        eye_mid_p1 = 0.5 * (pL_p1 + pR_p1)

        if inlier_card_shots:
            # Re-evaluate across ALL inlier card/sphere shots, each with its own camera-space head pitch R_s!
            lm_3d_p1 = s_p1 * (lm_neutral + (beta_p1 @ lm_basis_2d).reshape(L, 3))
            non_fh_mask = ~is_fh_lm
            lm_p1_nonfh = lm_3d_p1[non_fh_mask]
            primary_shot_idx = parsed_views[card_view_idx].get("_card_shot_index")
            p2_evals: list[dict] = []
            for ev in inlier_card_shots:
                sh = ev["shot"]
                if primary_shot_idx is not None and sh["index"] == primary_shot_idx:
                    R_s_p1 = R_c_p1
                else:
                    # Warm-started LM PnP on personal 3D landmarks at solved f_p1 (~1 ms)
                    x_pnp0 = np.concatenate([sh["rvec0"], sh["tvec0"] * s_p1])
                    obs_nonfh = sh["lm_px"][non_fh_mask]

                    def _pnp_res(xp, _obs=obs_nonfh):
                        pr, _ = _project_points(lm_p1_nonfh, xp[:3], xp[3:6], f_p1, cx, cy, k1_est)
                        return (pr - _obs).ravel()

                    pnp_sol = least_squares(_pnp_res, x_pnp0, method="lm", max_nfev=25)
                    R_s_p1 = Rotation.from_rotvec(pnp_sol.x[:3]).as_matrix()

                if sh.get("ref_type") == "sphere" and sh.get("sphere_circle_px") is not None:
                    dz_personal_s = float(
                        np.clip((R_s_p1 @ (eye_mid_p1 - fh_p1))[2] + ENTRANCE_PUPIL_DEPTH_OFFSET_MM, 0.0, 26.0)
                    )
                    cpose_s_p1 = solve_single_sphere_pose(
                        sh["sphere_circle_px"], sh["sphere_diameter_mm"], f_p1, cx, cy, k1_est
                    )
                    info_s_p2 = _estimate_sphere_far_ipd(
                        sh, cpose_s_p1, R_s_p1, f_p1, dz_personal_s, pL_p1, pR_p1,
                        vergence_offset_mm=vergence_offset_mm,
                    )
                else:
                    dz_personal_s = float(
                        np.clip(
                            (R_s_p1 @ (eye_mid_p1 - fh_p1))[2] + 0.5 * CARD_THICKNESS_MM + ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
                            0.0,
                            26.0,
                        )
                    )
                    cpose_s_p1 = solve_single_card_pose(sh["card_corners_px"], f_p1, cx, cy, k1_est)
                    info_s_p2 = _estimate_card_far_ipd(
                        sh, cpose_s_p1, R_s_p1, f_p1, dz_personal_s, pL_p1, pR_p1,
                        vergence_offset_mm=vergence_offset_mm,
                    )
                p2_evals.append(dict(shot=sh, card_pose=cpose_s_p1, info=info_s_p2))

            valid_p2 = [
                ev for ev in p2_evals
                if ev["info"] is not None and 48.0 <= float(ev["info"]["far_ipd_mm"]) <= 82.0
            ]
            if valid_p2:
                p2_ipds = np.array([float(ev["info"]["far_ipd_mm"]) for ev in valid_p2], dtype=np.float64)
                p2_med = float(np.median(p2_ipds))
                inlier_ev = [
                    ev for ev, val in zip(valid_p2, p2_ipds)
                    if abs(val - p2_med) <= 1.6
                ] or valid_p2
                in_vals = np.array([float(ev["info"]["far_ipd_mm"]) for ev in inlier_ev], dtype=np.float64)
                # Inverse-variance weight inlier shots by physical rim fit RMS (fallback 0.35 px for legacy/card)
                in_rms = np.array(
                    [
                        max(0.10, float(ev["card_pose"].get("reproj_rms_px") or 0.35))
                        if ev["card_pose"].get("third_eye_exact")
                        else 0.35
                        for ev in inlier_ev
                    ],
                    dtype=np.float64,
                )
                w_p2 = 1.0 / (in_rms * in_rms + 0.15 * 0.15)
                next_ipd = round(float(np.sum(w_p2 * in_vals) / np.sum(w_p2)), 2)
                card_ipd_spread_mm = round(float(np.max(p2_ipds) - np.min(p2_ipds)), 4)
                prim_p2 = next(
                    (ev for ev in valid_p2 if primary_shot_idx is not None and ev["shot"]["index"] == primary_shot_idx),
                    min(valid_p2, key=lambda ev: abs(float(ev["info"]["far_ipd_mm"]) - next_ipd)),
                )
                delta_ipd = abs(next_ipd - card_est_ipd_mm)
                card_ipd_info = prim_p2["info"]
                card_est_ipd_mm = next_ipd
                if delta_ipd > 0.12:
                    _res_cache[0] = None
                    sol = least_squares(
                        residuals_cached,
                        sol.x,
                        jac=jac_block_fd,
                        bounds=(lb, ub),
                        method="trf",
                        loss="soft_l1",
                        f_scale=2.2,
                        x_scale="jac",
                        xtol=1e-4,
                        ftol=1e-4,
                        max_nfev=30,
                    )
        else:
            if has_sphere_opt:
                dz_personal = float(
                    np.clip((R_c_p1 @ (eye_mid_p1 - fh_p1))[2] + ENTRANCE_PUPIL_DEPTH_OFFSET_MM, 0.0, 26.0)
                )
                card_pose_p1 = solve_single_sphere_pose(
                    active_sphere_circle, active_sphere_diam, f_p1, cx, cy, k1_est
                )
                info_p2 = _estimate_sphere_far_ipd(
                    parsed_views[card_view_idx], card_pose_p1, R_c_p1, f_p1, dz_personal, pL_p1, pR_p1,
                    vergence_offset_mm=vergence_offset_mm,
                )
            else:
                dz_personal = float(
                    np.clip(
                        (R_c_p1 @ (eye_mid_p1 - fh_p1))[2] + 0.5 * CARD_THICKNESS_MM + ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
                        0.0,
                        26.0,
                    )
                )
                card_pose_p1 = solve_single_card_pose(
                    parsed_views[card_view_idx]["card_corners_px"], f_p1, cx, cy, k1_est
                )
                info_p2 = _estimate_card_far_ipd(
                    parsed_views[card_view_idx], card_pose_p1, R_c_p1, f_p1, dz_personal, pL_p1, pR_p1,
                    vergence_offset_mm=vergence_offset_mm,
                )
            if info_p2 is not None and 48.0 <= info_p2["far_ipd_mm"] <= 82.0:
                next_ipd = info_p2["far_ipd_mm"]
                if card_ipd_samples_mm:
                    next_ipd = round(float(np.median(card_ipd_samples_mm + [next_ipd])), 2)
                delta_ipd = abs(next_ipd - card_est_ipd_mm)
                card_ipd_info = info_p2
                card_est_ipd_mm = next_ipd
                if delta_ipd > 0.12:
                    _res_cache[0] = None
                    sol = least_squares(
                        residuals_cached,
                        sol.x,
                        jac=jac_block_fd,
                        bounds=(lb, ub),
                        method="trf",
                        loss="soft_l1",
                        f_scale=2.2,
                        x_scale="jac",
                        xtol=1e-4,
                        ftol=1e-4,
                        max_nfev=30,
                    )

    if progress_cb:
        progress_cb("Reconstructing metric 3D face mesh & baking skin color...", 78)

    x_opt = sol.x
    beta_opt = x_opt[:K]
    s_opt = float(math.exp(x_opt[K]))
    f_opt = float(math.exp(x_opt[K + 1]))
    hfov_opt_deg = math.degrees(2.0 * math.atan(0.5 * float(img_w) / f_opt))

    # 5. Evaluate final diagnostic metrics (landmark RMS px, silhouette RMS px, card scale agreement)
    lm_3d_opt = s_opt * (lm_neutral + (beta_opt @ lm_basis_2d).reshape(L, 3))
    pL_opt = s_opt * (pL_neu + beta_opt @ pL_bas)
    pR_opt = s_opt * (pR_neu + beta_opt @ pR_bas)

    per_view_rms = []
    sil_errs_all = []
    views_meta_for_bake = []
    sil_3d_opt = s_opt * (sil_neutral + (beta_opt @ sil_basis_2d).reshape(-1, 3)) if sil_views else None

    for i, pv in enumerate(parsed_views):
        off = K + 2 + 6 * i
        rv = x_opt[off:off + 3]
        tv = x_opt[off + 3:off + 6]
        proj, _ = _project_points(lm_3d_opt, rv, tv, f_opt, cx, cy, k1_est)
        vis_m = view_lm_weights[i] > 0.25
        if vis_m.any():
            d_px = np.linalg.norm(proj[vis_m] - pv["lm_px"][vis_m], axis=1)
            per_view_rms.append(float(np.sqrt(np.mean(d_px ** 2))))
        yaw_i = _yaw_deg_from_rvec(rv)
        if sil_3d_opt is not None and i in sil_views:
            sr = _profile_silhouette_residual(
                sil_3d_opt, sil_normals, rv, tv, f_opt, cx, cy, k1_est, pv["sil_px"], yaw_i
            )
            if len(sr) > 0:
                sil_errs_all.append(np.abs(sr))
        views_meta_for_bake.append(
            dict(pose_tag=pv.get("pose_tag", ""), rvec=rv, tvec=tv, yaw_deg=yaw_i, rgb_img=pv.get("rgb_img"))
        )

    lm_rms_px = round(float(np.mean(per_view_rms)) if per_view_rms else 0.0, 2)
    sil_rms_px = round(float(np.sqrt(np.mean(np.concatenate(sil_errs_all) ** 2))) if sil_errs_all else 0.0, 2)
    solved_ipd_mm = float(np.linalg.norm(pL_opt - pR_opt))

    # Re-evaluate final card or sphere calibration at solved f_opt
    card_final = None
    scale_warnings: list[str] = []
    if card_view_idx is not None:
        if has_sphere_opt:
            card_final = solve_single_sphere_pose(
                active_sphere_circle, active_sphere_diam, f_opt, cx, cy, k1_est
            )
        else:
            card_final = solve_single_card_pose(
                parsed_views[card_view_idx]["card_corners_px"], f_opt, cx, cy, k1_est
            )
            if card_final["tilt_deg"] > 20.0:
                scale_warnings.append(
                    f"Card was tilted {card_final['tilt_deg']:.0f} deg - press the card flatter against your forehead for highest accuracy."
                )
            if card_final["reproj_rms_px"] > 3.5:
                scale_warnings.append(
                    f"Card corner fit residual was {card_final['reproj_rms_px']:.1f} px - verify all 4 corners sat cleanly on the card edges."
                )
        ref_lbl = "Sphere Est." if has_sphere_opt else "Card Est."
        if card_est_ipd_mm is not None and abs(solved_ipd_mm - card_est_ipd_mm) > 2.5:
            scale_warnings.append(
                f"Solved IPD ({solved_ipd_mm:.1f} mm) differed from {ref_lbl} IPD ({card_est_ipd_mm:.1f} mm) - check reference alignment."
            )
        if known_ipd_mm is not None and abs(solved_ipd_mm - known_ipd_mm) > 2.5:
            scale_warnings.append(
                f"Reference scale ({solved_ipd_mm:.1f} mm IPD) differed from entered IPD ({known_ipd_mm:.1f} mm) - check alignment or IPD."
            )
    elif known_ipd_mm is None:
        scale_warnings.append(
            "No forehead reference or known IPD provided - mesh uses average adult scale; enable IPD calibration in Step 3!"
        )

    # Compute overall scan confidence badge for THIS individual scan (normalize RMS to 720p-equivalent px!)
    rms_norm_720 = lm_rms_px * (1280.0 / max(float(img_w), 320.0))
    if rms_norm_720 <= 2.6 and (card_view_idx is not None or known_ipd_mm is not None) and len(sil_views) >= 2:
        quality_grade = "good"
    elif rms_norm_720 <= 4.2 and (card_view_idx is not None or known_ipd_mm is not None):
        quality_grade = "fair"
    else:
        quality_grade = "check_calibration"

    basis_key = "gnm" if "gnm" in bp_low else ("flame" if "flame" in bp_low else "ict")

    # Compact ~400-byte anonymous fit record (NO images, NO landmarks!) for multi-scan averaging
    cur_fit = dict(
        basis_key=basis_key,
        beta=[round(float(b), 5) for b in beta_opt],
        global_scale=round(s_opt, 5),
        solved_ipd_mm=round(solved_ipd_mm, 4),
        card_est_ipd_mm=card_est_ipd_mm,
        card_tilt_deg=card_final["tilt_deg"] if card_final else None,
        landmark_rms_px=lm_rms_px,
        silhouette_rms_px=sil_rms_px,
        hfov_solved_deg=round(hfov_opt_deg, 2),
        f_solved_px=round(f_opt, 2),
        img_w=int(img_w),
        quality_grade=quality_grade,
        n_views=V,
    )

    # Optional multi-scan quality-weighted PCA averaging (zero ICP drift, MAD outlier rejection!)
    # Strictly filter to matching basis_key so GNM and FLAME PCA vectors are never blended together.
    prev_fits = [
        f for f in (payload.get("previous_fits") or [])
        if isinstance(f, dict)
        and isinstance(f.get("beta"), list)
        and f.get("global_scale") is not None
        and f.get("basis_key", basis_key) == basis_key
    ]
    multi_scan_meta = None
    beta_export = beta_opt
    s_export = s_opt
    if prev_fits:
        blended = _blend_webcam_fits([*prev_fits, cur_fit], K)
        beta_export = blended["beta_avg"]
        s_export = float(blended["scale_avg"])
        multi_scan_meta = blended["multi_scan"]
        pL_opt = s_export * (pL_neu + beta_export @ pL_bas)
        pR_opt = s_export * (pR_neu + beta_export @ pR_bas)
        solved_ipd_mm = float(np.linalg.norm(pL_opt - pR_opt))
        multi_scan_meta["avg_ipd_mm"] = round(solved_ipd_mm, 4)
        if multi_scan_meta["outliers"] > 0:
            scale_warnings.append(
                f"Multi-scan average excluded {multi_scan_meta['outliers']} outlier scan(s) that disagreed with the others."
            )

    # 6. Build full high-res 3D mesh in mm (from single OR averaged fit) + bake vertex RGB colors
    verts_full = basis["neutral_verts"].copy()
    dq = basis["deltas_q"]
    d_scale = basis["delta_scale"]
    for k in range(K):
        if abs(beta_export[k]) > 1e-6:
            verts_full += (beta_export[k] * d_scale) * dq[k].astype(np.float64)
    verts_full *= s_export

    nose_tip_opt = verts_full[basis["nose_tip_vidx"]].copy()
    faces_out = basis["faces"].copy()
    if len(faces_out) < 16000:
        # 1x midpoint subdivision (FLAME 8k -> 32k tris) for silky surface & 4x crisper vertex RGB baking
        verts_full, faces_out = _subdivide_mesh_midpoint(verts_full, faces_out)
        mesh_tmp = taubin_smooth(SimpleMesh(verts_full, faces_out), n_iter=2, lam=0.30, mu=-0.32, drop_folded=False)
        verts_full = np.asarray(mesh_tmp.vertices, dtype=np.float64)
        v_nrm_bake = _compute_vertex_normals_fast(verts_full, faces_out)
    else:
        v_nrm_bake = basis["v_normals"]

    vcols = _bake_vertex_colors(
        verts_full, v_nrm_bake, views_meta_for_bake, f_opt, cx, cy, k1_est, img_w, img_h
    )

    mesh_native = SimpleMesh(verts_full, faces_out, vcols)
    mesh_native.compute_vertex_normals()

    # Exact landmarks directly from solved parametric anatomy (zero heuristic guessing!)
    landmarks_auto = dict(
        nose_tip=[round(float(c), 3) for c in nose_tip_opt],
        pupil_L=[round(float(c), 3) for c in pL_opt],
        pupil_R=[round(float(c), 3) for c in pR_opt],
        source="webcam_3dmm",
    )

    if progress_cb:
        progress_cb("Solving optical sweet-spot pitch & exporting scan...", 90)

    sweet_spot = estimate_optimal_headset_pitch(
        mesh_native,
        landmarks_auto["pupil_L"],
        landmarks_auto["pupil_R"],
        landmarks_auto["nose_tip"],
        eye_relief_mm=16.5,
    )

    fused_path = out_dir / "fused_face_native.ply"
    write_ply(fused_path, mesh_native, landmarks=landmarks_auto)

    # Preview mesh: 32k tris is already light, polish gently for crisp WebGL display
    prev = mesh_native if len(mesh_native.faces) <= 34000 else decimate_preview_mesh(mesh_native, target_tris=30000)
    prev = taubin_smooth(prev, n_iter=2, lam=0.35, mu=-0.38, drop_folded=False)
    prev_path = out_dir / "fused_face_preview.ply"
    write_ply(prev_path, prev, landmarks=landmarks_auto)

    webcam_diag = dict(
        source="webcam_multiview_3dmm",
        basis_model=(
            "Google_GNM_v4_Apache_2.0"
            if "gnm" in bp_low
            else ("FLAME_2023_Open_CC_BY_4.0" if "flame" in bp_low else "ICT_FaceKit_MIT")
        ),
        device_label=device_label,
        matched_prior=prior["matched_profile"],
        hfov_prior_deg=prior["hfov_deg_prior"],
        hfov_solved_deg=round(hfov_opt_deg, 2),
        f_solved_px=round(f_opt, 2),
        k1_used=round(k1_est, 5),
        card_tilt_calibration=card_tilt_report,
        ref_type="sphere" if has_sphere_opt else ("card" if card_view_idx is not None else "none"),
        sphere_diameter_mm=round(active_sphere_diam, 2) if has_sphere_opt else None,
        sphere_dot_tilt_deg=round(float(np.median(sphere_dot_tilts)), 2) if sphere_dot_tilts else None,
        sphere_contact_anchor=contact_anchor_info,
        card_used=card_view_idx is not None,
        card_z_mm=round(card_final["card_z_mm"], 1) if card_final else None,
        card_tilt_deg=card_final["tilt_deg"] if card_final else None,
        card_tilt_svd_deg=card_ipd_info["svd_tilt_deg"] if card_ipd_info else None,
        card_reproj_px=card_final["reproj_rms_px"] if card_final else None,
        card_est_ipd_mm=card_est_ipd_mm,
        card_shots_used=card_shots_used,
        card_shots_total=card_shots_total,
        card_ipd_spread_mm=card_ipd_spread_mm,
        vergence_correction_mm=card_ipd_info["vergence_correction_mm"] if card_ipd_info else None,
        brow_to_cornea_dz_mm=card_ipd_info["brow_to_cornea_dz_mm"] if card_ipd_info else None,
        card_dist_mm=card_ipd_info["card_dist_mm"] if card_ipd_info else None,
        known_ipd_mm=known_ipd_mm,
        solved_ipd_mm=round(solved_ipd_mm, 4),
        global_scale=round(s_export, 4),
        n_views=V,
        n_silhouette_views=len(sil_views),
        landmark_rms_px=lm_rms_px,
        silhouette_rms_px=sil_rms_px,
        beta_norm=round(float(np.linalg.norm(beta_export)), 2),
        quality_grade=quality_grade,
        warnings=scale_warnings,
        fit_params=cur_fit,
        multi_scan=multi_scan_meta,
    )

    report = dict(
        scans=[dict(filename="webcam_multiview_scan.ply", detected_unit="mm", has_color=True, raw_verts=int(len(verts_full)))],
        icp=[dict(scan="webcam_multiview", role="3dmm_ba", fitness=1.0, rmse_mm=round(lm_rms_px * (card_final["mm_per_px"] if card_final else 0.45), 2))],
        fusion=dict(method="webcam_3dmm", scan_count=V, landmark_rms_px=lm_rms_px, silhouette_rms_px=sil_rms_px),
        webcam=webcam_diag,
        landmarks_auto=landmarks_auto,
        sweet_spot_auto=sweet_spot,
        fused_mesh=str(fused_path),
        preview_mesh=str(prev_path),
        fused_verts=int(len(verts_full)),
        fused_tris=int(len(mesh_native.faces)),
    )

    with open(out_dir / "fusion_report.json", "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    # In browser Pyodide WASM (especially iOS Safari), drop cached float64 PCA matrices (~18 MB)
    # immediately after export so maximum RAM stays free for the manifold-3d gasket build!
    if IS_PYODIDE:
        _BASIS_CACHE.clear()
    gc.collect()
    if progress_cb:
        progress_cb("Webcam 3D face scan complete!", 100)
    return report


def reblend_webcam_scan(
    out_dir: str | Path,
    fits: list[dict],
    basis_model: str | None = None,
) -> dict:
    """Fast (< 0.1 s) in-place re-blend of an existing webcam scan after discarding individual fits.

    Reuses the already-baked vertex RGB colors from `fused_face_native.ply` while recomputing
    the exact averaged 3D mesh, landmarks, IPD, and sweet-spot pitch from the kept fits.
    """
    out_dir = Path(out_dir)
    if not fits:
        raise ValueError("At least 1 kept scan fit is required to re-blend.")

    rep_path = out_dir / "fusion_report.json"
    prev_rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    inferred_basis = basis_model or (fits[0].get("basis_key") if isinstance(fits[0], dict) else None) or "gnm"
    bpath = resolve_basis_path(inferred_basis)
    basis = load_ict_basis(bpath)
    K = int(basis["lm_basis"].shape[0])

    pL_neu, pR_neu = basis["pupil_L_neutral"], basis["pupil_R_neutral"]
    pL_bas, pR_bas = basis["pupil_L_basis"], basis["pupil_R_basis"]

    if len(fits) >= 2:
        blend_res = _blend_webcam_fits(fits, K)
        beta_export = blend_res["beta_avg"]
        s_export = blend_res["scale_avg"]
        multi_scan_meta = blend_res["multi_scan"]
    else:
        f0 = fits[0]
        b0 = np.asarray(f0["beta"], dtype=np.float64)
        beta_export = np.pad(b0[:K], (0, max(0, K - len(b0))))
        s_export = float(f0["global_scale"])
        multi_scan_meta = None

    pL_opt = s_export * (pL_neu + beta_export @ pL_bas)
    pR_opt = s_export * (pR_neu + beta_export @ pR_bas)
    solved_ipd_mm = float(np.linalg.norm(pL_opt - pR_opt))
    if multi_scan_meta is not None:
        multi_scan_meta["avg_ipd_mm"] = round(solved_ipd_mm, 4)

    verts_full = basis["neutral_verts"].astype(np.float64).copy()
    dq = basis["deltas_q"]
    d_scale = float(basis["delta_scale"])
    for k in range(K):
        if abs(beta_export[k]) > 1e-6:
            verts_full += (beta_export[k] * d_scale) * dq[k].astype(np.float64)
    verts_full *= s_export

    nose_tip_opt = verts_full[basis["nose_tip_vidx"]].copy()
    faces_out = basis["faces"].copy()
    if len(faces_out) < 16000:
        verts_full, faces_out = _subdivide_mesh_midpoint(verts_full, faces_out)
        mesh_tmp = taubin_smooth(SimpleMesh(verts_full, faces_out), n_iter=2, lam=0.30, mu=-0.32, drop_folded=False)
        verts_full = np.asarray(mesh_tmp.vertices, dtype=np.float64)

    # Preserve existing baked skin vertex colors if vertex count matches
    fused_path = out_dir / "fused_face_native.ply"
    vcols = None
    if fused_path.exists():
        try:
            old_mesh = read_mesh(fused_path)
            if old_mesh.vertex_colors is not None and len(old_mesh.vertex_colors) == len(verts_full):
                vcols = old_mesh.vertex_colors.copy()
        except Exception:
            vcols = None
    if vcols is None:
        vcols = np.full((len(verts_full), 3), [205, 178, 162], dtype=np.uint8)

    mesh_native = SimpleMesh(verts_full, faces_out, vcols)
    mesh_native.compute_vertex_normals()

    landmarks_auto = dict(
        nose_tip=[round(float(c), 3) for c in nose_tip_opt],
        pupil_L=[round(float(c), 3) for c in pL_opt],
        pupil_R=[round(float(c), 3) for c in pR_opt],
        source="webcam_3dmm",
    )
    sweet_spot = estimate_optimal_headset_pitch(
        mesh_native,
        landmarks_auto["pupil_L"],
        landmarks_auto["pupil_R"],
        landmarks_auto["nose_tip"],
        eye_relief_mm=16.5,
    )
    write_ply(fused_path, mesh_native, landmarks=landmarks_auto)

    prev = mesh_native if len(mesh_native.faces) <= 34000 else decimate_preview_mesh(mesh_native, target_tris=30000)
    prev = taubin_smooth(prev, n_iter=2, lam=0.35, mu=-0.38, drop_folded=False)
    prev_path = out_dir / "fused_face_preview.ply"
    write_ply(prev_path, prev, landmarks=landmarks_auto)

    wc_diag = dict(prev_rep.get("webcam") or {})
    wc_diag["solved_ipd_mm"] = round(solved_ipd_mm, 4)
    wc_diag["global_scale"] = round(s_export, 4)
    wc_diag["multi_scan"] = multi_scan_meta
    if fits:
        wc_diag["fit_params"] = fits[-1]

    report = dict(prev_rep)
    report["webcam"] = wc_diag
    report["landmarks_auto"] = landmarks_auto
    report["sweet_spot_auto"] = sweet_spot
    report["fused_mesh"] = str(fused_path)
    report["preview_mesh"] = str(prev_path)
    report["fused_verts"] = int(len(verts_full))
    report["fused_tris"] = int(len(mesh_native.faces))

    with open(rep_path, "w", encoding="utf-8") as fp:
        json.dump(report, fp, indent=2)

    if IS_PYODIDE:
        _BASIS_CACHE.clear()
    gc.collect()
    return report
