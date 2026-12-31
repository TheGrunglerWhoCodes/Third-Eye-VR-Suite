"""End-to-end server check of Third Eye contact anchoring (synthetic GNM faces, exact ball geometry).

    .venv/bin/python -m generator.third_eye_bench.test_sphere_contact_anchor

For several random identities and ball placement heights, synthesizes 3 Step-1 ball shots (exact tangent-cone
rim samples + dot, 0.15 px / 0.3 px noise, entrance pupils 3.0537 mm behind the GNM pupil, near-camera vergence) plus
a 5-view head turn, runs the real `reconstruct_webcam_face()` with contact anchoring OFF and ON, and reports
the error of both the sphere-frame IPD (`card_est_ipd_mm`) and the bundle-adjusted IPD (`solved_ipd_mm`).
"""
from __future__ import annotations

import math
import tempfile
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

import generator.webcam_reconstruct as WR
from generator.test_webcam_reconstruct import _extract_true_profile_contour, _synth_face_mesh

EP_OFFSET = WR.ENTRANCE_PUPIL_DEPTH_OFFSET_MM


def run_case(seed: int, h_mm: float, anchor: bool, hfov: float = 70.4) -> dict:
    rng = np.random.default_rng(seed)
    basis = WR.load_ict_basis(n_fit_modes=45)
    img_w, img_h = 1280, 720
    cx, cy = 0.5 * img_w, 0.5 * img_h
    f_true = 0.5 * img_w / math.tan(0.5 * math.radians(hfov))
    k1 = -0.02
    scale_true = float(rng.uniform(0.95, 1.06))
    beta = np.zeros(45)
    beta[:30] = rng.normal(0.0, 1.0, 30)
    verts, mp468, eyes, _ = _synth_face_mesh(basis, beta, scale_true)
    em = 0.5 * (eyes[0] + eyes[1])
    true_ipd = float(np.linalg.norm(eyes[0] - eyes[1]))

    # Ball contact: forehead surface point at height h above the pupil midpoint (midline)
    m = (np.abs(verts[:, 0] - em[0]) < 3.5) & (np.abs(verts[:, 1] - (em[1] + h_mm)) < 3.0) & (verts[:, 2] > em[2] - 25)
    contact = verts[m][np.argmax(verts[m][:, 2])]
    patch = verts[(np.linalg.norm(verts[:, :2] - contact[:2], axis=1) < 8.0) & (verts[:, 2] > contact[2] - 6.0)]
    _, _, vt = np.linalg.svd(patch - patch.mean(axis=0))
    n_fh = vt[2] if vt[2][2] > 0 else -vt[2]
    R_front = Rotation.from_rotvec([math.pi, 0.0, 0.0]).as_matrix()

    def pose(yaw, pitch, roll, z):
        R = Rotation.from_euler("yxz", [yaw, pitch, roll], degrees=True).as_matrix() @ R_front
        t = np.array([rng.uniform(-12, 12), rng.uniform(-8, 8), z])
        return Rotation.from_matrix(R).as_rotvec(), t, R

    def landmarks(rv, tv, R, noise):
        lm = np.zeros((478, 3))
        lm[:468] = mp468
        c_rot_off = np.array([0.0, 0.0, EP_OFFSET + WR.EYE_ROTATION_CENTER_OFFSET_MM])
        for eye_idx, lm_idx in ((1, 468), (0, 473)):
            c_rot_cam = R @ (eyes[eye_idx] - c_rot_off) + tv
            dist_rot = max(float(np.linalg.norm(c_rot_cam)), 1e-6)
            ep_cam = c_rot_cam * (1.0 - WR.EYE_ROTATION_CENTER_OFFSET_MM / dist_rot)
            lm[lm_idx] = R.T @ (ep_cam - tv)
        px, _ = WR._project_points(lm, rv, tv, f_true, cx, cy, k1)
        return px + rng.normal(0.0, noise, px.shape)

    def undistort_free_project(P):
        return WR._project_points(np.asarray(P, dtype=float)[None, :], np.zeros(3), np.zeros(3), f_true, cx, cy, k1)[0][0]

    shots = []
    for lbl, z, pitch in [("normal", 470.0, -2.0), ("closer", 380.0, 1.0), ("back", 570.0, 2.5)]:
        rv, tv, R = pose(rng.normal(0, 2.0), pitch, rng.normal(0, 1.5), z)
        tilt = Rotation.from_euler("xy", [rng.normal(0, 5.0), rng.normal(0, 5.0)], degrees=True).as_matrix()
        n_head = tilt @ n_fh
        c_head = contact + WR.THIRD_EYE_BASE_OFFSET_MM * n_head
        C = R @ c_head + tv
        n_cam = R @ n_head
        D = float(np.linalg.norm(C))
        ch = C / D
        sb = 20.0 / D
        cb = math.sqrt(1 - sb * sb)
        e1 = np.cross([0, 1, 0], ch)
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ch, e1)
        rim = []
        for a in np.linspace(0, 2 * math.pi, 48, endpoint=False):
            u = ch * cb + (e1 * math.cos(a) + e2 * math.sin(a)) * sb
            rim.append(undistort_free_project(u * 500.0) + rng.normal(0, 0.15, 2))
        rim = np.array(rim)
        dot = undistort_free_project(C + WR.THIRD_EYE_DOT_R_MM * n_cam) + rng.normal(0, 0.3, 2)
        ctr = rim.mean(axis=0)
        r_fit = float(np.mean(np.linalg.norm(rim - ctr, axis=1)))
        shots.append(dict(
            label=lbl, ref_type="sphere", sphere_diameter_mm=40.0,
            sphere_circle_px=[float(ctr[0]), float(ctr[1]), r_fit],
            sphere_dot_px=[float(dot[0]), float(dot[1])],
            sphere_rim_pts_px=rim.round(3).tolist(),
            landmarks_2d=landmarks(rv, tv, R, 0.5).tolist(), excluded=False,
        ))
    views = []
    sil_gt = verts[basis["sil_vidx"]]
    for tag, yaw in [("front", 0.0), ("yaw_L25", 25.0), ("yaw_L50", 50.0), ("yaw_R25", -25.0), ("yaw_R50", -50.0)]:
        rv, tv, R = pose(yaw, 0.0, 0.0, 520.0)
        sil = None
        if abs(yaw) >= 45:
            sc = _extract_true_profile_contour(sil_gt, basis["sil_normals"], rv, tv, f_true, cx, cy, k1, verts[basis["nose_tip_vidx"]])
            sil = (sc + rng.normal(0, 1.0, sc.shape)).tolist()
        views.append(dict(pose_tag=tag, landmarks_2d=landmarks(rv, tv, R, 1.0).tolist(), silhouette_contour=sil))
    payload = dict(img_w=img_w, img_h=img_h, device_label="HD Pro Webcam C920 (046d:082d)",
                   card_calibration=dict(ref_type="sphere", sphere_diameter_mm=40.0, card_shots=shots, gaze_mode="lens",
                                         sphere_circle_px=shots[0]["sphere_circle_px"], landmarks_2d=shots[0]["landmarks_2d"]),
                   views=views)
    WR.THIRD_EYE_CONTACT_ANCHOR = anchor
    with tempfile.TemporaryDirectory() as td:
        rep = WR.reconstruct_webcam_face(payload, Path(td))
    wd = rep["webcam"]
    return dict(true_ipd=true_ipd, card_err=float(wd["card_est_ipd_mm"]) - true_ipd,
                solved_err=float(wd["solved_ipd_mm"]) - true_ipd, anchor=wd.get("sphere_contact_anchor"))


def main():
    res = {False: [], True: []}
    for seed in [11, 23, 37, 41, 59, 73]:
        for h in [22.0, 38.0, 50.0]:
            line = f"seed {seed:3d} h {h:4.0f} |"
            for anchor in (False, True):
                r = run_case(seed, h, anchor)
                res[anchor].append(r)
                a = r["anchor"]
                line += f" {'ANCHOR' if anchor else 'patch '} card {r['card_err']:+.2f} solved {r['solved_err']:+.2f}"
                if a:
                    line += f" (h_est {a['contact_h_mm']:.1f})"
                line += " |"
            print(line, flush=True)
    for anchor in (False, True):
        ce = np.array([r["card_err"] for r in res[anchor]])
        se = np.array([r["solved_err"] for r in res[anchor]])
        print(f"{'contact-anchored' if anchor else 'card-patch fh   '}: sphere-frame IPD MAE {np.abs(ce).mean():.3f} (bias {ce.mean():+.3f}) | "
              f"solved IPD MAE {np.abs(se).mean():.3f} (bias {se.mean():+.3f}) mm")


if __name__ == "__main__":
    main()
