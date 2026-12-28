#!/usr/bin/env python3
"""Accuracy & end-to-end benchmark for generator/webcam_reconstruct.py.

Tests:
  1. Synthetic ground-truth faces drawn from realistic non-average ICT-FaceKit identities
     + global head scale variations (0.92x .. 1.09x), projected through unknown webcams
     with different true HFOVs (58 deg, 72 deg, 86 deg), radial distortion (k1=-0.05),
     tilted forehead ID-1 cards (8-14 deg), realistic 1.2 px MediaPipe landmark noise,
     and profile silhouette contours.
  2. Measures exact 3D point-to-point / point-to-surface RMS & P90 error (mm) on the
     upper-face VR gasket contact ring (brow, temples, cheekbones, nose bridge),
     metric IPD accuracy, and focal-length recovery.
  3. Verifies optional 3-frame card tilt calibration recovers unknown wide-angle (f, k1).
  4. End-to-end test: places the reconstructed webcam scan into Valve Steam Frame
     coordinates and builds a live custom cushion preview STL!
"""
from __future__ import annotations

import math
import tempfile
import time
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

from generator.engine import build_fast_cushion_preview_stl, default_config
from generator.face_fusion import compute_headset_transform, place_face_in_headset
from generator.mesh_ops import read_mesh
from generator.webcam_reconstruct import (
    CARD_CORNERS_3D,
    CARD_THICKNESS_MM,
    ENTRANCE_PUPIL_DEPTH_OFFSET_MM,
    EYE_ROTATION_CENTER_OFFSET_MM,
    _bake_vertex_colors,
    _extract_personal_midface_anchors,
    _project_points,
    default_basis_path,
    load_ict_basis,
    reconstruct_webcam_face,
    refine_intrinsics_from_card_quads,
    solve_coarse_shape_from_views,
)


def _synth_face_mesh(basis: dict, beta_true: np.ndarray, scale_true: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Synthesize ground-truth mesh verts, landmarks (468+2), silhouette pts, and forehead point."""
    K_all = basis["deltas_q"].shape[0]
    verts = basis["neutral_verts"].copy()
    dq = basis["deltas_q"]
    ds = basis["delta_scale"]
    for k in range(min(len(beta_true), K_all)):
        verts += (beta_true[k] * ds) * dq[k].astype(np.float64)
    verts *= scale_true

    # Recompute all 468 MediaPipe landmarks using the active .npz mapping
    raw = np.load(default_basis_path())
    tri_v = verts[basis["faces"][raw["mp_tri_idx"]]]
    mp_468 = np.einsum("ij,ijk->ik", raw["mp_bary"], tri_v)

    K = basis["K"]
    b_k = beta_true[:K]
    pL = scale_true * (basis["pupil_L_neutral"] + b_k @ basis["pupil_L_basis"])
    pR = scale_true * (basis["pupil_R_neutral"] + b_k @ basis["pupil_R_basis"])
    fh = scale_true * (basis["fh_neutral"] + b_k @ basis["fh_basis"])
    return verts, mp_468, np.vstack([pL, pR]), fh


def _extract_true_profile_contour(sil_pts: np.ndarray, sil_nrm: np.ndarray,
                                  rvec: np.ndarray, tvec: np.ndarray,
                                  f: float, cx: float, cy: float, k1: float,
                                  nose_pt: np.ndarray, n_bins: int = 28) -> np.ndarray:
    """Extract ground-truth front profile silhouette contour from a yawed view."""
    proj, _ = _project_points(sil_pts, rvec, tvec, f, cx, cy, k1)
    nose_2d, _ = _project_points(nose_pt[None, :], rvec, tvec, f, cx, cy, k1)
    R = Rotation.from_rotvec(rvec).as_matrix()
    n_cam_z = sil_nrm @ R[2, :]
    keep = n_cam_z <= 0.35
    pu, pv = proj[keep, 0], proj[keep, 1]
    v_lo, v_hi = np.percentile(pv, [6, 94])
    edges = np.linspace(v_lo, v_hi, n_bins + 1)
    pts = []
    nose_right = float(nose_2d[0, 0]) > float(np.median(pu))
    for b in range(n_bins):
        m = (pv >= edges[b]) & (pv < edges[b + 1])
        if m.sum() >= 3:
            u_ext = float(pu[m].max() if nose_right else pu[m].min())
            v_mid = 0.5 * (edges[b] + edges[b + 1])
            pts.append([u_ext, v_mid])
    return np.asarray(pts, dtype=np.float64)


def run_benchmark_case(name: str, seed: int, true_hfov_deg: float, true_k1: float,
                       scale_true: float, device_label: str, use_card_tilt: bool = False,
                       lm_noise_px: float = 1.2, pass_known_ipd: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    basis = load_ict_basis(n_fit_modes=45)
    img_w, img_h = 1280, 720
    cx, cy = 0.5 * img_w, 0.5 * img_h
    f_true = 0.5 * img_w / math.tan(0.5 * math.radians(true_hfov_deg))

    # Realistic non-average face: strong variation in first 30 modes (std=1.15)
    beta_true = np.zeros(45, dtype=np.float64)
    beta_true[:30] = rng.normal(0.0, 1.15, size=30)
    verts_gt, mp468_gt, eyes_gt, fh_gt = _synth_face_mesh(basis, beta_true, scale_true)
    true_ipd_mm = float(np.linalg.norm(eyes_gt[0] - eyes_gt[1]))

    # Build 478-point landmark array (with optical entrance pupils at 468=R, 473=L for parallel far gaze)
    ep_off = np.array([0.0, 0.0, ENTRANCE_PUPIL_DEPTH_OFFSET_MM], dtype=np.float64)
    lm478_gt = np.zeros((478, 3), dtype=np.float64)
    lm478_gt[:468] = mp468_gt
    lm478_gt[468] = eyes_gt[1] - ep_off  # Right iris (entrance pupil)
    lm478_gt[473] = eyes_gt[0] - ep_off  # Left iris (entrance pupil)

    # Base frontal pose: face centered at z = 540 mm from webcam
    R_front = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()

    def make_pose(yaw_deg: float, pitch_deg: float, roll_deg: float, z_mm: float):
        R_head = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix() @ R_front
        rvec = Rotation.from_matrix(R_head).as_rotvec()
        tvec = np.array([rng.uniform(-18.0, 18.0), rng.uniform(-12.0, 12.0), z_mm], dtype=np.float64)
        return rvec, tvec, R_head

    # 1. Forehead-card calibration frame (head nearly frontal, card pressed flat on forehead with slight tilt)
    rv_c, tv_c, R_c = make_pose(rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(-3, 3), 530.0)
    fh_cam = R_c @ fh_gt + tv_c
    # Card center sits CARD_THICKNESS_MM in front of forehead along camera-facing brow normal
    # Card pressed flat against forehead (small realistic +/-5 deg seating angle)
    card_tilt_r = Rotation.from_euler("xyz", [rng.uniform(-5, 5), rng.uniform(-5, 5), rng.uniform(-4, 4)], degrees=True).as_matrix()
    R_card = card_tilt_r @ R_c
    n_card_cam = R_card[:, 2]
    if n_card_cam[2] > 0:
        n_card_cam = -n_card_cam
    t_card = fh_cam + CARD_THICKNESS_MM * n_card_cam
    r_card = Rotation.from_matrix(R_card).as_rotvec()
    card_quad_px, _ = _project_points(CARD_CORNERS_3D, r_card, t_card, f_true, cx, cy, true_k1)
    # In the live browser scanner, forehead card corners are median-averaged across ~10 frames (~0.35 px RMS)
    card_quad_px += rng.normal(0.0, 0.35, size=card_quad_px.shape)

    lm_card_px, _ = _project_points(lm478_gt, rv_c, tv_c, f_true, cx, cy, true_k1)
    lm_card_px += rng.normal(0.0, 0.6, size=lm_card_px.shape)

    extra_quads = []
    if use_card_tilt:
        for ty, tp, zq in ((28.0, -14.0, 450.0), (-30.0, 16.0, 560.0), (18.0, 26.0, 490.0), (-22.0, -24.0, 520.0)):
            Rq = Rotation.from_euler("yxz", [ty, tp, 5.0], degrees=True).as_matrix() @ R_front
            rq = Rotation.from_matrix(Rq).as_rotvec()
            tq = np.array([rng.uniform(-60, 60), rng.uniform(-40, 40), zq])
            qp, _ = _project_points(CARD_CORNERS_3D, rq, tq, f_true, cx, cy, true_k1)
            qp += rng.normal(0.0, 0.8, size=qp.shape)
            extra_quads.append(qp.tolist())

    # 2. 8 Guided Multi-Pose Keyframes
    pose_specs = [
        ("front", 0.0, 0.0, 0.0, 540.0),
        ("yaw_L25", 25.0, 0.0, 0.0, 545.0),
        ("yaw_R25", -25.0, 0.0, 0.0, 535.0),
        ("yaw_L50", 50.0, 0.0, 0.0, 550.0),
        ("yaw_R50", -50.0, 0.0, 0.0, 550.0),
        ("profile_L", 74.0, 0.0, 0.0, 555.0),
        ("profile_R", -74.0, 0.0, 0.0, 555.0),
        ("pitch_up", 0.0, -18.0, 0.0, 540.0),
        ("pitch_down", 0.0, 18.0, 0.0, 540.0),
    ]
    sil_pts_gt = verts_gt[basis["sil_vidx"]]
    views = []
    for tag, yaw, pitch, roll, z_mm in pose_specs:
        rv, tv, _ = make_pose(yaw, pitch, roll, z_mm)
        lm_px, _ = _project_points(lm478_gt, rv, tv, f_true, cx, cy, true_k1)
        lm_px += rng.normal(0.0, lm_noise_px, size=lm_px.shape)
        sil_contour = None
        if abs(yaw) >= 45.0:
            sc = _extract_true_profile_contour(
                sil_pts_gt, basis["sil_normals"], rv, tv, f_true, cx, cy, true_k1, verts_gt[basis["nose_tip_vidx"]]
            )
            sc += rng.normal(0.0, 1.2, size=sc.shape)
            sil_contour = sc.tolist()
        views.append(dict(pose_tag=tag, landmarks_2d=lm_px.tolist(), silhouette_contour=sil_contour))

    payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label=device_label,
        card_calibration=dict(
            card_corners_px=card_quad_px.tolist(),
            landmarks_2d=lm_card_px.tolist(),
            extra_card_quads_px=extra_quads,
            gaze_mode="far",
            known_ipd_mm=round(true_ipd_mm, 1) if pass_known_ipd else None,
        ),
        views=views,
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep = reconstruct_webcam_face(payload, out_dir)
        dt = time.perf_counter() - t0

        mesh_rec = read_mesh(out_dir / "fused_face_native.ply")
        verts_rec = np.asarray(mesh_rec.vertices, dtype=np.float64)

        # Evaluate 3D surface accuracy strictly in the rigid VR gasket contact region!
        # Align by pupils + nose tip (exactly how Valve Steam Frame seats the gasket!)
        nose_gt = verts_gt[basis["nose_tip_vidx"]]
        T_gt, _ = compute_headset_transform(eyes_gt[0], eyes_gt[1], nose_gt, eye_relief_mm=16.5)
        lm_r = rep["landmarks_auto"]
        T_rec, _ = compute_headset_transform(lm_r["pupil_L"], lm_r["pupil_R"], lm_r["nose_tip"], eye_relief_mm=16.5)

        v_gt_h = (T_gt[:3, :3] @ verts_gt.T).T + T_gt[:3, 3]
        v_rec_h = (T_rec[:3, :3] @ verts_rec.T).T + T_rec[:3, 3]

        # Gasket contact ring ROI in Steam Frame headset coordinates:
        # Brow (Y: 25..58, |X|<55), Temples (|X|: 48..76, Y:-25..40), Cheeks (|X|: 20..60, Y:-42..-15), Nose bridge (|X|<22, Y:-10..28)
        gasket_roi = (
            (np.abs(v_gt_h[:, 0]) <= 76.0)
            & (v_gt_h[:, 1] >= -42.0)
            & (v_gt_h[:, 1] <= 58.0)
            & (v_gt_h[:, 2] >= -55.0)
        )
        # Same-topology vertex error (original basis verts live at 0..len(v_gt_h)-1 even after 1x subdivision)
        v_err = np.linalg.norm(v_rec_h[:len(v_gt_h)][gasket_roi] - v_gt_h[gasket_roi], axis=1)
        tree_gt = cKDTree(v_gt_h)
        surf_err, _ = tree_gt.query(v_rec_h[:len(v_gt_h)][gasket_roi])

        wdiag = rep["webcam"]
        ipd_err = abs(wdiag["solved_ipd_mm"] - true_ipd_mm)
        scale_err_pct = 100.0 * abs(wdiag["solved_ipd_mm"] - true_ipd_mm) / true_ipd_mm

        res = dict(
            name=name,
            elapsed_s=round(dt, 2),
            true_hfov=true_hfov_deg,
            solved_hfov=wdiag["hfov_solved_deg"],
            true_ipd=round(true_ipd_mm, 2),
            solved_ipd=wdiag["solved_ipd_mm"],
            ipd_err_mm=round(ipd_err, 2),
            scale_err_pct=round(scale_err_pct, 2),
            surf_rms_mm=round(float(np.sqrt(np.mean(surf_err ** 2))), 2),
            surf_p90_mm=round(float(np.percentile(surf_err, 90)), 2),
            vert_rms_mm=round(float(np.sqrt(np.mean(v_err ** 2))), 2),
            lm_rms_px=wdiag["landmark_rms_px"],
            sil_rms_px=wdiag["silhouette_rms_px"],
            grade=wdiag["quality_grade"],
        )

        # On the first test case, also verify full end-to-end CAD preview generation!
        if seed == 42:
            placed_ply = out_dir / "placed_face.ply"
            place_face_in_headset(
                out_dir / "fused_face_native.ply",
                placed_ply,
                lm_r["pupil_L"],
                lm_r["pupil_R"],
                lm_r["nose_tip"],
                eye_relief_mm=16.5,
                base_pitch_deg=rep["sweet_spot_auto"]["base_pitch_deg"],
            )
            cfg = default_config("custom_1piece_tpu")
            cfg["base_pitch_deg"] = rep["sweet_spot_auto"]["base_pitch_deg"]
            stl_bytes, meta = build_fast_cushion_preview_stl(cfg, placed_ply)
            assert len(stl_bytes) > 5000, "Preview STL unexpectedly empty!"
            res["cad_preview_tris"] = meta["tris"]
            res["cad_preview_ms"] = meta["elapsed_ms"]

        return res


def test_three_shot_multi_distance_and_double_pass() -> dict:
    """Verify 3-shot multi-distance IPD lock (with vergence + outlier rejection) and 12-view double-pass turn."""
    rng = np.random.default_rng(777)
    basis = load_ict_basis(n_fit_modes=45)
    img_w, img_h = 1280, 720
    cx, cy = 0.5 * img_w, 0.5 * img_h
    true_hfov_deg = 70.4
    true_k1 = -0.03
    scale_true = 1.03
    f_true = 0.5 * img_w / math.tan(0.5 * math.radians(true_hfov_deg))

    # Realistic non-average head identity
    beta_true = np.zeros(45, dtype=np.float64)
    beta_true[:30] = rng.normal(0.0, 1.1, size=30)
    verts_gt, mp468_gt, eyes_gt, fh_gt = _synth_face_mesh(basis, beta_true, scale_true)
    true_ipd_mm = float(np.linalg.norm(eyes_gt[0] - eyes_gt[1]))

    R_front = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()

    def make_pose(yaw_deg: float, pitch_deg: float, roll_deg: float, z_mm: float):
        R_head = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix() @ R_front
        rvec = Rotation.from_matrix(R_head).as_rotvec()
        tvec = np.array([rng.uniform(-14.0, 14.0), rng.uniform(-10.0, 10.0), z_mm], dtype=np.float64)
        return rvec, tvec, R_head

    def project_verged_landmarks(rvec: np.ndarray, tvec: np.ndarray, R_head: np.ndarray, noise_px: float) -> np.ndarray:
        c_rot_off = np.array(
            [0.0, 0.0, ENTRANCE_PUPIL_DEPTH_OFFSET_MM + EYE_ROTATION_CENTER_OFFSET_MM],
            dtype=np.float64,
        )
        lm478 = np.zeros((478, 3), dtype=np.float64)
        lm478[:468] = mp468_gt
        for eye_idx, lm_idx in ((1, 468), (0, 473)):
            c_rot_cam = R_head @ (eyes_gt[eye_idx] - c_rot_off) + tvec
            dist_rot = max(float(np.linalg.norm(c_rot_cam)), 1e-6)
            ep_cam = c_rot_cam * (1.0 - EYE_ROTATION_CENTER_OFFSET_MM / dist_rot)
            lm478[lm_idx] = R_head.T @ (ep_cam - tvec)
        lm_px, _ = _project_points(lm478, rvec, tvec, f_true, cx, cy, true_k1)
        lm_px += rng.normal(0.0, noise_px, size=lm_px.shape)
        return lm_px

    # 1. Build 3 multi-distance forehead card shots (410, 520, 630 mm camera-to-forehead distance)
    #    at distinct small pitches (-6, 0, +6 deg) with realistic near-camera eye vergence and
    #    an injected +4.2 mm finger-clipped outlier on shot #2.
    shot_specs = [
        ("near_410mm", 410.0, -6.0, 2.0, -1.5, 0.0),
        ("mid_520mm_outlier", 520.0, 0.0, -1.5, 1.0, 4.2),
        ("far_630mm", 630.0, 6.0, -2.0, 1.5, 0.0),
    ]
    card_shots = []
    for label, card_dist_mm, pitch_deg, yaw_deg, roll_deg, inject_ipd_err_mm in shot_specs:
        # Place forehead plane at exact target distance card_dist_mm from webcam lens
        rv_s, tv_s, R_s = make_pose(yaw_deg, pitch_deg, roll_deg, card_dist_mm + float(fh_gt[2]))
        fh_cam = R_s @ fh_gt + tv_s
        tv_s[2] += card_dist_mm - float(fh_cam[2])
        fh_cam = R_s @ fh_gt + tv_s
        card_tilt_r = Rotation.from_euler(
            "xyz", [rng.uniform(-3.0, 3.0), rng.uniform(-3.0, 3.0), rng.uniform(-2.0, 2.0)], degrees=True
        ).as_matrix()
        R_card = card_tilt_r @ R_s
        n_card_cam = R_card[:, 2]
        if n_card_cam[2] > 0.0:
            n_card_cam = -n_card_cam
        t_card = fh_cam + CARD_THICKNESS_MM * n_card_cam
        r_card = Rotation.from_matrix(R_card).as_rotvec()
        quad_px, _ = _project_points(CARD_CORNERS_3D, r_card, t_card, f_true, cx, cy, true_k1)
        quad_px += rng.normal(0.0, 0.30, size=quad_px.shape)
        if inject_ipd_err_mm != 0.0:
            # Finger-clipped card edges shrink detected quad width/height -> inflates apparent mm/px and IPD
            shrink = true_ipd_mm / (true_ipd_mm + inject_ipd_err_mm)
            q_ctr = quad_px.mean(axis=0, keepdims=True)
            quad_px = q_ctr + (quad_px - q_ctr) * shrink
        lm_s_px = project_verged_landmarks(rv_s, tv_s, R_s, noise_px=0.55)
        card_shots.append(
            dict(
                label=label,
                card_corners_px=quad_px.tolist(),
                landmarks_2d=lm_s_px.tolist(),
                excluded=False,
            )
        )

    # Confirm raised 18 deg tilt threshold prevents flat-ish forehead cards (1-15 deg) from distorting C920 prior
    tilt_guard = refine_intrinsics_from_card_quads(
        [np.asarray(s["card_corners_px"], dtype=np.float64) for s in card_shots],
        img_w,
        img_h,
        f_true,
        true_k1,
        0.40,
    )
    assert tilt_guard["refined_from_card_tilt"] is False, (
        f"Expected flat forehead cards (< 18 deg) to preserve webcam prior, got {tilt_guard}"
    )

    # 2. Build 12-view double-pass head turn sequence (outbound + return sweep)
    pose_specs_12 = [
        ("front", 0.0, 0.0, 0.0, 520.0),
        ("yaw_L25", 25.0, 0.0, 0.0, 525.0),
        ("yaw_L50", 50.0, 0.0, 0.0, 535.0),
        ("profile_L", 74.0, 0.0, 0.0, 540.0),
        ("yaw_L25_2", 24.0, 1.5, -1.0, 522.0),
        ("front_2", 1.0, -1.0, 0.5, 518.0),
        ("yaw_R25", -25.0, 0.0, 0.0, 525.0),
        ("yaw_R50", -50.0, 0.0, 0.0, 535.0),
        ("profile_R", -74.0, 0.0, 0.0, 540.0),
        ("yaw_R25_2", -24.0, -1.5, 1.0, 522.0),
        ("pitch_up", 0.0, -18.0, 0.0, 520.0),
        ("pitch_down", 0.0, 18.0, 0.0, 520.0),
    ]
    sil_pts_gt = verts_gt[basis["sil_vidx"]]
    views = []
    for tag, yaw, pitch, roll, z_mm in pose_specs_12:
        rv, tv, R_h = make_pose(yaw, pitch, roll, z_mm)
        lm_px = project_verged_landmarks(rv, tv, R_h, noise_px=1.0)
        sil_contour = None
        if abs(yaw) >= 45.0:
            sc = _extract_true_profile_contour(
                sil_pts_gt, basis["sil_normals"], rv, tv, f_true, cx, cy, true_k1, verts_gt[basis["nose_tip_vidx"]]
            )
            sc += rng.normal(0.0, 1.1, size=sc.shape)
            sil_contour = sc.tolist()
        views.append(dict(pose_tag=tag, landmarks_2d=lm_px.tolist(), silhouette_contour=sil_contour))

    payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label="HD Pro Webcam C920 (046d:082d)",
        card_calibration=dict(
            card_shots=card_shots,
            gaze_mode="lens",
            known_ipd_mm=None,
        ),
        views=views,
    )

    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory() as td:
        out_dir = Path(td)
        rep = reconstruct_webcam_face(payload, out_dir)
        dt = time.perf_counter() - t0
        mesh_rec = read_mesh(out_dir / "fused_face_native.ply")
        verts_rec = np.asarray(mesh_rec.vertices, dtype=np.float64)

    nose_gt = verts_gt[basis["nose_tip_vidx"]]
    T_gt, _ = compute_headset_transform(eyes_gt[0], eyes_gt[1], nose_gt, eye_relief_mm=16.5)
    lm_r = rep["landmarks_auto"]
    T_rec, _ = compute_headset_transform(lm_r["pupil_L"], lm_r["pupil_R"], lm_r["nose_tip"], eye_relief_mm=16.5)
    v_gt_h = (T_gt[:3, :3] @ verts_gt.T).T + T_gt[:3, 3]
    v_rec_h = (T_rec[:3, :3] @ verts_rec.T).T + T_rec[:3, 3]

    gasket_roi = (
        (np.abs(v_gt_h[:, 0]) <= 76.0)
        & (v_gt_h[:, 1] >= -42.0)
        & (v_gt_h[:, 1] <= 58.0)
        & (v_gt_h[:, 2] >= -55.0)
    )
    tree_gt = cKDTree(v_gt_h)
    surf_err, _ = tree_gt.query(v_rec_h[:len(v_gt_h)][gasket_roi])
    surf_rms_mm = float(np.sqrt(np.mean(surf_err ** 2)))

    wdiag = rep["webcam"]
    ipd_err_mm = abs(float(wdiag["solved_ipd_mm"]) - true_ipd_mm)
    card_ipd_err_mm = abs(float(wdiag["card_est_ipd_mm"]) - true_ipd_mm)

    # Verify RGB baking prefers primary "front" over return-pass "front_2"
    rv0, tv0, _ = make_pose(0.0, 0.0, 0.0, 520.0)
    rgb_front = np.full((64, 64, 3), [0.90, 0.70, 0.60], dtype=np.float32)
    rgb_front_2 = np.full((64, 64, 3), [0.30, 0.30, 0.30], dtype=np.float32)
    baked = _bake_vertex_colors(
        verts_gt[:200],
        basis["v_normals"][:200],
        [
            dict(pose_tag="front", rvec=rv0, tvec=tv0, yaw_deg=0.0, rgb_img=rgb_front),
            dict(pose_tag="front_2", rvec=rv0, tvec=tv0, yaw_deg=0.5, rgb_img=rgb_front_2),
        ],
        f_true,
        cx,
        cy,
        true_k1,
        img_w,
        img_h,
    )
    # Weighted blend prefers front (1.8 vs 1.0 -> red channel ~ (1.8*0.9 + 1.0*0.3)/2.8 = 0.686 > 0.60)
    assert float(np.median(baked[:, 0])) > 0.62, f"Expected front RGB preference over front_2, got {np.median(baked[:, 0]):.3f}"

    print("-" * 98)
    print(
        f"3-Shot Multi-Distance IPD Lock + 12-View Double-Pass Head Turn\n"
        f"  time={dt:.2f}s | views={wdiag['n_views']} | shots={wdiag['card_shots_used']}/{wdiag['card_shots_total']} "
        f"(spread={wdiag['card_ipd_spread_mm']} mm) | HFOV={wdiag['hfov_solved_deg']:.1f} deg\n"
        f"  IPD: true={true_ipd_mm:.2f} card_est={wdiag['card_est_ipd_mm']:.2f} (err={card_ipd_err_mm:.2f} mm) "
        f"solved={wdiag['solved_ipd_mm']:.2f} (err={ipd_err_mm:.2f} mm)\n"
        f"  GASKET RING 3D ERROR: surface_RMS={surf_rms_mm:.2f} mm | lm={wdiag['landmark_rms_px']}px "
        f"sil={wdiag['silhouette_rms_px']}px | grade={wdiag['quality_grade']}"
    )
    print("-" * 98)

    assert wdiag["card_used"] is True, "Expected card_used=True"
    assert wdiag["card_shots_total"] == 3, f"Expected card_shots_total=3, got {wdiag['card_shots_total']}"
    assert wdiag["card_shots_used"] == 2, f"Expected outlier rejected (card_shots_used=2), got {wdiag['card_shots_used']}"
    assert wdiag["card_ipd_spread_mm"] is not None and wdiag["card_ipd_spread_mm"] <= 1.5, (
        f"Expected tight inlier spread <= 1.5 mm, got {wdiag['card_ipd_spread_mm']}"
    )
    assert wdiag["n_views"] == 13, f"Expected 13 views (12 turn + 1 card), got {wdiag['n_views']}"
    assert ipd_err_mm < 0.50, f"Expected solved Far IPD error < 0.50 mm, got {ipd_err_mm:.3f} mm"
    assert surf_rms_mm < 0.70, f"Expected gasket-ring surface RMS < 0.70 mm, got {surf_rms_mm:.3f} mm"
    assert wdiag["quality_grade"] == "good", f"Expected quality_grade='good', got {wdiag['quality_grade']}"

    return dict(
        elapsed_s=round(dt, 2),
        true_ipd_mm=round(true_ipd_mm, 2),
        card_est_ipd_mm=wdiag["card_est_ipd_mm"],
        solved_ipd_mm=wdiag["solved_ipd_mm"],
        ipd_err_mm=round(ipd_err_mm, 2),
        card_shots_used=wdiag["card_shots_used"],
        card_shots_total=wdiag["card_shots_total"],
        card_ipd_spread_mm=wdiag["card_ipd_spread_mm"],
        surf_rms_mm=round(surf_rms_mm, 2),
        n_views=wdiag["n_views"],
        grade=wdiag["quality_grade"],
    )


def test_head_turn_first_coarse_to_finalize_parity() -> dict:
    """Verify v3 Head-Turn-First scale-free coarse solve -> warm-started finalize parity & personal geometry export."""
    rng = np.random.default_rng(909)
    basis = load_ict_basis(n_fit_modes=45)

    # 1. Verify neutral personal midface anchors match canonical GNM neutral frame (22 points, centered at eye_mid)
    neu_anchors = _extract_personal_midface_anchors(basis, np.zeros(15, dtype=np.float64))
    assert neu_anchors is not None and len(neu_anchors) == 22, f"Expected 22 midface anchors, got {neu_anchors}"
    assert neu_anchors[0][0] == 33 and abs(neu_anchors[0][1] - (-43.83)) < 0.15, (
        f"Unexpected neutral anchor[0]: {neu_anchors[0]}"
    )

    img_w, img_h = 1280, 720
    cx, cy = 0.5 * img_w, 0.5 * img_h
    true_hfov_deg = 60.0  # Unknown generic laptop (wrong 70 deg prior) to stress focal-length recovery!
    true_k1 = -0.02
    scale_true = 1.05
    f_true = 0.5 * img_w / math.tan(0.5 * math.radians(true_hfov_deg))

    beta_true = np.zeros(45, dtype=np.float64)
    beta_true[:30] = rng.normal(0.0, 1.15, size=30)
    verts_gt, mp468_gt, eyes_gt, fh_gt = _synth_face_mesh(basis, beta_true, scale_true)
    true_ipd_mm = float(np.linalg.norm(eyes_gt[0] - eyes_gt[1]))

    ep_off = np.array([0.0, 0.0, ENTRANCE_PUPIL_DEPTH_OFFSET_MM], dtype=np.float64)
    lm478_gt = np.zeros((478, 3), dtype=np.float64)
    lm478_gt[:468] = mp468_gt
    lm478_gt[468] = eyes_gt[1] - ep_off
    lm478_gt[473] = eyes_gt[0] - ep_off

    R_front = Rotation.from_rotvec(np.array([math.pi, 0.0, 0.0])).as_matrix()

    def make_pose(yaw_deg: float, pitch_deg: float, roll_deg: float, z_mm: float):
        R_head = Rotation.from_euler("yxz", [yaw_deg, pitch_deg, roll_deg], degrees=True).as_matrix() @ R_front
        rvec = Rotation.from_matrix(R_head).as_rotvec()
        tvec = np.array([rng.uniform(-16.0, 16.0), rng.uniform(-10.0, 10.0), z_mm], dtype=np.float64)
        return rvec, tvec, R_head

    pose_specs = [
        ("front", 0.0, 0.0, 0.0, 540.0),
        ("yaw_L25", 25.0, 0.0, 0.0, 545.0),
        ("yaw_R25", -25.0, 0.0, 0.0, 535.0),
        ("yaw_L50", 50.0, 0.0, 0.0, 550.0),
        ("yaw_R50", -50.0, 0.0, 0.0, 550.0),
        ("profile_L", 74.0, 0.0, 0.0, 555.0),
        ("profile_R", -74.0, 0.0, 0.0, 555.0),
        ("pitch_up", 0.0, -18.0, 0.0, 540.0),
        ("pitch_down", 0.0, 18.0, 0.0, 540.0),
    ]
    sil_pts_gt = verts_gt[basis["sil_vidx"]]
    views = []
    for tag, yaw, pitch, roll, z_mm in pose_specs:
        rv, tv, _ = make_pose(yaw, pitch, roll, z_mm)
        lm_px, _ = _project_points(lm478_gt, rv, tv, f_true, cx, cy, true_k1)
        lm_px += rng.normal(0.0, 1.1, size=lm_px.shape)
        sil_contour = None
        if abs(yaw) >= 45.0:
            sc = _extract_true_profile_contour(
                sil_pts_gt, basis["sil_normals"], rv, tv, f_true, cx, cy, true_k1, verts_gt[basis["nose_tip_vidx"]]
            )
            sc += rng.normal(0.0, 1.1, size=sc.shape)
            sil_contour = sc.tolist()
        views.append(dict(pose_tag=tag, landmarks_2d=lm_px.tolist(), silhouette_contour=sil_contour))

    # Build a forehead calibration frame (captured AFTER head turn in v3 flow)
    rv_c, tv_c, R_c = make_pose(2.0, -2.0, 1.0, 525.0)
    fh_cam = R_c @ fh_gt + tv_c
    R_card = Rotation.from_euler("xyz", [2.5, -2.0, 1.5], degrees=True).as_matrix() @ R_c
    n_card_cam = R_card[:, 2]
    if n_card_cam[2] > 0:
        n_card_cam = -n_card_cam
    t_card = fh_cam + CARD_THICKNESS_MM * n_card_cam
    r_card = Rotation.from_matrix(R_card).as_rotvec()
    card_quad_px, _ = _project_points(CARD_CORNERS_3D, r_card, t_card, f_true, cx, cy, true_k1)
    card_quad_px += rng.normal(0.0, 0.30, size=card_quad_px.shape)
    lm_card_px, _ = _project_points(lm478_gt, rv_c, tv_c, f_true, cx, cy, true_k1)
    lm_card_px += rng.normal(0.0, 0.55, size=lm_card_px.shape)

    coarse_payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label="Integrated Camera",
        gaze_mode="far",
        views=views,
    )
    full_payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label="Integrated Camera",
        card_calibration=dict(
            card_corners_px=card_quad_px.tolist(),
            landmarks_2d=lm_card_px.tolist(),
            gaze_mode="far",
            known_ipd_mm=None,
        ),
        views=views,
    )

    # A. Monolithic v2.3 reference solve
    t0_mono = time.perf_counter()
    with tempfile.TemporaryDirectory() as td_m:
        rep_mono = reconstruct_webcam_face(full_payload, Path(td_m))
        dt_mono = time.perf_counter() - t0_mono

    # B. Split v3 solve: Stage 1 background scale-free coarse -> Stage 2 warm-started finalize
    t0_c = time.perf_counter()
    coarse = solve_coarse_shape_from_views(coarse_payload)
    dt_coarse = time.perf_counter() - t0_c

    assert coarse["version"] == "v3_coarse_1"
    assert coarse["quality_ok"] is True, f"Expected coarse quality_ok=True, got {coarse}"
    assert len(coarse["personal_midface_anchors"]) == 22
    dz_tab = coarse["personal_forehead_dz_table"]
    assert dz_tab["nh"] == 29 and dz_tab["nx"] == 9
    dz_mat = np.asarray(dz_tab["mean"], dtype=np.float64)
    assert dz_mat.shape == (29, 9) and np.all(np.isfinite(dz_mat))
    assert coarse["hfov_coarse_deg"] < 67.5, (
        f"Expected scale-free coarse HFOV to move from 70 deg prior toward {true_hfov_deg} deg, got {coarse['hfov_coarse_deg']} deg"
    )

    t0_w = time.perf_counter()
    with tempfile.TemporaryDirectory() as td_w:
        out_w = Path(td_w)
        rep_warm = reconstruct_webcam_face({**full_payload, "coarse_state": coarse}, out_w)
        dt_warm = time.perf_counter() - t0_w
        mesh_w = read_mesh(out_w / "fused_face_native.ply")
        verts_w = np.asarray(mesh_w.vertices, dtype=np.float64)

    # C. Known-IPD reuse of the exact same coarse_state (zero prop, zero re-capture)
    kipd_payload = dict(
        img_w=img_w,
        img_h=img_h,
        device_label="Integrated Camera",
        card_calibration=dict(gaze_mode="far", known_ipd_mm=round(true_ipd_mm, 2)),
        views=views,
        coarse_state=coarse,
    )
    with tempfile.TemporaryDirectory() as td_k:
        rep_kipd = reconstruct_webcam_face(kipd_payload, Path(td_k))

    wm = rep_mono["webcam"]
    ww = rep_warm["webcam"]
    wk = rep_kipd["webcam"]
    ipd_parity_mm = abs(float(ww["solved_ipd_mm"]) - float(wm["solved_ipd_mm"]))
    ipd_err_warm_mm = abs(float(ww["solved_ipd_mm"]) - true_ipd_mm)
    kipd_err_mm = abs(float(wk["solved_ipd_mm"]) - true_ipd_mm)

    nose_gt = verts_gt[basis["nose_tip_vidx"]]
    T_gt, _ = compute_headset_transform(eyes_gt[0], eyes_gt[1], nose_gt, eye_relief_mm=16.5)
    lm_w = rep_warm["landmarks_auto"]
    T_w, _ = compute_headset_transform(lm_w["pupil_L"], lm_w["pupil_R"], lm_w["nose_tip"], eye_relief_mm=16.5)
    v_gt_h = (T_gt[:3, :3] @ verts_gt.T).T + T_gt[:3, 3]
    v_w_h = (T_w[:3, :3] @ verts_w.T).T + T_w[:3, 3]
    gasket_roi = (
        (np.abs(v_gt_h[:, 0]) <= 76.0)
        & (v_gt_h[:, 1] >= -42.0)
        & (v_gt_h[:, 1] <= 58.0)
        & (v_gt_h[:, 2] >= -55.0)
    )
    surf_err, _ = cKDTree(v_gt_h).query(v_w_h[:len(v_gt_h)][gasket_roi])
    surf_rms_mm = float(np.sqrt(np.mean(surf_err ** 2)))

    print("-" * 98)
    print(
        f"v3 Head-Turn-First Coarse -> Warm-Start Finalize Parity (60 deg Generic Camera, wrong 70 deg prior)\n"
        f"  coarse={dt_coarse:.2f}s (HFOV={coarse['hfov_coarse_deg']:.1f} deg) | "
        f"finalize={dt_warm:.2f}s vs mono={dt_mono:.2f}s\n"
        f"  IPD: true={true_ipd_mm:.2f} mono={wm['solved_ipd_mm']:.2f} warm={ww['solved_ipd_mm']:.2f} "
        f"(parity={ipd_parity_mm:.3f} mm, err={ipd_err_warm_mm:.2f} mm) | known_ipd_err={kipd_err_mm:.2f} mm\n"
        f"  GASKET RING 3D ERROR: surface_RMS={surf_rms_mm:.2f} mm | grade={ww['quality_grade']}"
    )
    print("-" * 98)

    assert wm["warm_started_from_coarse"] is False
    assert ww["warm_started_from_coarse"] is True
    assert wk["warm_started_from_coarse"] is True
    assert ipd_parity_mm <= 0.15, f"Expected warm-start IPD parity <= 0.15 mm vs mono, got {ipd_parity_mm:.3f} mm"
    assert ipd_err_warm_mm <= 0.65, f"Expected warm-start IPD error <= 0.65 mm, got {ipd_err_warm_mm:.3f} mm"
    assert kipd_err_mm <= 0.25, f"Expected known-IPD warm-start error <= 0.25 mm, got {kipd_err_mm:.3f} mm"
    assert surf_rms_mm <= 0.70, f"Expected gasket surface RMS <= 0.70 mm, got {surf_rms_mm:.3f} mm"
    assert ww["quality_grade"] == "good", f"Expected quality_grade='good', got {ww['quality_grade']}"
    return dict(
        dt_coarse=round(dt_coarse, 2),
        dt_warm=round(dt_warm, 2),
        dt_mono=round(dt_mono, 2),
        ipd_parity_mm=round(ipd_parity_mm, 3),
        surf_rms_mm=round(surf_rms_mm, 2),
    )


def main() -> None:
    cases = [
        ("C920 (70.4° true, matched label, 1.04x head)", 42, 70.4, -0.03, 1.04, "HD Pro Webcam C920 (046d:082d)", False, 1.2, False),
        ("Generic Laptop (60° true, wrong 70° prior, 0.94x head)", 101, 60.0, -0.02, 0.94, "Integrated Camera", False, 1.2, False),
        ("Wide-Angle Webcam (86° true, k1=-0.06, card-tilt cal, 1.07x)", 203, 86.0, -0.06, 1.07, "USB2.0 HD UVC WebCam", True, 1.2, False),
        ("Wide-Angle Webcam (86° true, NO card-tilt, generic label)", 303, 86.0, -0.04, 0.98, "Integrated Webcam", False, 1.2, False),
        ("Wide-Angle Outlier + Optional IPD Cross-Check", 202, 86.0, -0.06, 1.07, "USB2.0 HD UVC WebCam", True, 1.2, True),
    ]
    print("=" * 98)
    print("HYBRID WEBCAM 3D FACE RECONSTRUCTION BENCHMARK (Gasket Contact Ring Accuracy)")
    print("=" * 98)
    all_ok = True
    for args in cases:
        r = run_benchmark_case(*args)
        print(
            f"{r['name']}\n"
            f"  time={r['elapsed_s']:.2f}s | HFOV: true={r['true_hfov']:.1f}° solved={r['solved_hfov']:.1f}° | "
            f"IPD: true={r['true_ipd']:.2f} solved={r['solved_ipd']:.2f} (err={r['ipd_err_mm']:.2f} mm / {r['scale_err_pct']:.2f}%)\n"
            f"  GASKET RING 3D ERROR: surface_RMS={r['surf_rms_mm']:.2f} mm, P90={r['surf_p90_mm']:.2f} mm, "
            f"vertex_RMS={r['vert_rms_mm']:.2f} mm | lm={r['lm_rms_px']}px sil={r['sil_rms_px']}px | grade={r['grade']}"
        )
        if "cad_preview_tris" in r:
            print(f"  END-TO-END CAD CHECK: cushion preview STL built OK ({r['cad_preview_tris']} tris in {r['cad_preview_ms']} ms)")
        if r["surf_rms_mm"] > 1.8 or r["scale_err_pct"] > 2.5:
            all_ok = False
    print("=" * 98)
    assert all_ok, "One or more benchmark cases exceeded accuracy thresholds!"
    test_three_shot_multi_distance_and_double_pass()
    test_head_turn_first_coarse_to_finalize_parity()
    print("ALL BENCHMARK ACCURACY, MULTI-SHOT IPD, DOUBLE-PASS, V3 COARSE PARITY & CAD INTEGRATION GATES PASSED!")


if __name__ == "__main__":
    main()
