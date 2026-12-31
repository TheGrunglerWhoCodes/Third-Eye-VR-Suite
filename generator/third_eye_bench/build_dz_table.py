"""Build the population forehead-contact -> entrance-pupil depth table used by `third_eye_solver.js`.

    .venv/bin/python generator/third_eye_bench/build_dz_table.py

For 400 random GNM v4 identities, measure (in head frame, mm) the depth from the forehead surface point at
height h above the pupil midpoint and lateral offset x, back to the ENTRANCE pupil plane
(GNM pupil + 3.0537 mm, matching `ENTRANCE_PUPIL_DEPTH_OFFSET_MM` in webcam_reconstruct.py):

    dz(h, x) = z_forehead(h, x) - z_pupil_mid + 3.0537

and print a JS literal table (population mean + sd) over h = 0..70 mm, x = -20..20 mm.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
GNM = HERE.parent / "assets" / "webcam_scanner" / "gnm_face_basis.npz"
EP_OFFSET = 3.0537
HS = np.arange(0.0, 70.01, 2.5)
XS = np.arange(-20.0, 20.01, 5.0)


def surface_depth(V: np.ndarray, em: np.ndarray, h: float, x: float) -> float:
    m = (np.abs(V[:, 0] - em[0] - x) < 2.0) & (np.abs(V[:, 1] - em[1] - h) < 2.0) & (V[:, 2] > em[2] - 25.0)
    if not m.any():
        return float("nan")
    return float(V[m][:, 2].max() - em[2] + EP_OFFSET)


def main():
    g = np.load(GNM, allow_pickle=True)
    V0 = g["neutral_verts"].astype(np.float64)
    D = g["deltas_q"].astype(np.float64) * float(g["delta_scale"])
    pL0, pR0 = g["pupil_L_neutral"].astype(np.float64), g["pupil_R_neutral"].astype(np.float64)
    pLB, pRB = g["pupil_L_basis"].astype(np.float64), g["pupil_R_basis"].astype(np.float64)
    em0 = 0.5 * (pL0 + pR0)
    strip = np.where((np.abs(V0[:, 0] - em0[0]) < 26) & (V0[:, 1] > em0[1] - 6) & (V0[:, 1] < em0[1] + 78) & (V0[:, 2] > em0[2] - 25))[0]
    rng = np.random.default_rng(4242)
    tabs = []
    for _ in range(400):
        beta = np.clip(rng.normal(0.0, 1.0, D.shape[0]), -2.6, 2.6)
        V = V0[strip] + np.tensordot(beta, D[:, strip, :], axes=(0, 0))
        em = 0.5 * ((pL0 + beta @ pLB) + (pR0 + beta @ pRB))
        tabs.append([[surface_depth(V, em, h, x) for x in XS] for h in HS])
    T = np.array(tabs)
    mean = np.nanmean(T, axis=0)
    sd = np.nanstd(T, axis=0)
    out = dict(h0=float(HS[0]), dh=2.5, x0=float(XS[0]), dx=5.0, nh=len(HS), nx=len(XS),
               mean=np.round(mean, 2).tolist(), sd=np.round(sd, 2).tolist())
    print("h   " + " ".join(f"{x:6.0f}" for x in XS))
    for i, h in enumerate(HS):
        print(f"{h:4.1f} " + " ".join(f"{v:6.2f}" for v in mean[i]) + f"   sd(x=0) {sd[i, len(XS) // 2]:.2f}")
    (HERE / "dz_table.json").write_text(json.dumps(out))
    print("JS:", json.dumps({k: out[k] for k in ("h0", "dh", "x0", "dx", "nh", "nx", "mean")}))


if __name__ == "__main__":
    main()
