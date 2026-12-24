// Third Eye ball-math benchmark on Blender Cycles ground-truth renders (real JS detectors, no fictional probes).
//
//   node generator/third_eye_bench/bench.mjs [framesDir] [--split train|test|all] [--json out.json]
//
// For each degraded frame: seed -> real snapSphereCircleSubpixel (coarse + fine) -> detectSphereCenterDot ->
// detectSphereIrisEllipse -> compare depth/scale math variants against exact ground truth.
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import {
  snapSphereCircleSubpixel,
  detectSphereCenterDot,
  detectSphereIrisEllipse,
} from "../static/webcam_scanner.js";
import { solveThirdEyePose, THIRD_EYE_GEOM, harvestRimCandidates, selectOuterLimb, refineRimEdgeModel, measureThirdEyeBall, rimResidualPx, conicSampsonPx, circleImageConic, pixelRay } from "../static/third_eye_solver.js";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO = path.resolve(HERE, "..", "..");
const args = process.argv.slice(2);
const framesDir = args[0] && !args[0].startsWith("--") ? args[0] : path.join(REPO, "outputs/third_eye_bench/frames");
const opt = (k, d) => {
  const i = args.indexOf(k);
  return i >= 0 ? args[i + 1] : d;
};
const split = opt("--split", "all");
const outJson = opt("--json", null);
const LEAN = args.includes("--lean");
const geomOverride = opt("--geom", null) ? JSON.parse(opt("--geom", null)) : {};
const EYE_DZ = 11.6; // same brow->entrance-pupil prior for every method (isolates the ball math)
const IPD = 63.0;

let seedState = 12345;
const rnd = () => {
  seedState = (seedState * 1103515245 + 12345) & 0x7fffffff;
  return seedState / 0x7fffffff;
};

function legacyContactZ(circle, f, cx, cy, R = 20.0) {
  const xN = (circle.cx - cx) / f;
  const yN = (circle.cy - cy) / f;
  const sec = Math.sqrt(1 + xN * xN + yN * yN);
  const rMinor = Math.max(circle.r / (0.62 + 0.38 * sec), 2.5);
  return R * Math.hypot(f / rMinor, 1.0) + R;
}

const index = JSON.parse(fs.readFileSync(path.join(framesDir, "frames.json"), "utf8"));
const rows = [];
for (const fr of index) {
  const idNum = Number(fr.gt.id.split("_")[1]);
  const isTrain = idNum % 2 === 0;
  if (split === "train" && !isTrain) continue;
  if (split === "test" && isTrain) continue;
  const buf = fs.readFileSync(path.join(framesDir, `${fr.name}.rgba`));
  const img = { data: new Uint8ClampedArray(buf.buffer, buf.byteOffset, buf.length), width: fr.w, height: fr.h };
  const gt = fr.gt;
  const camGt = { f: gt.f_px, cx: gt.cx - fr.x0, cy: gt.cy - fr.y0 };
  const fEst = (0.5 * Math.max(gt.img_w, 320)) / Math.tan((35.0 * Math.PI) / 180.0); // app's 70 deg HFOV prior
  const camEst = { f: fEst, cx: gt.cx - fr.x0, cy: gt.cy - fr.y0 };
  const C = gt.ball_center_mm;
  const D = Math.hypot(...C);
  // Exact off-axis silhouette ellipse semi-axes -> mean radius
  const sinB = 20 / D;
  const cosT = C[2] / D;
  const den = cosT * cosT - sinB * sinB;
  const bGt = (gt.f_px * sinB) / Math.sqrt(den);
  const aGt = (gt.f_px * sinB * Math.sqrt(1 - sinB * sinB)) / den;
  const rGt = 0.5 * (aGt + bGt);
  const ucGt = gt.center_px[0] - fr.x0;
  const vcGt = gt.center_px[1] - fr.y0;
  // Seed like detectForeheadSphere's coarse vote (+-12 % radius, +-12 % r center jitter)
  const seed = { cx: ucGt + (rnd() - 0.5) * 0.24 * rGt, cy: vcGt + (rnd() - 0.5) * 0.24 * rGt, r: rGt * (0.88 + 0.24 * rnd()) };
  const coarseRad = Math.max(9, Math.min(18, Math.round(seed.r * 0.32)));
  const s1 = snapSphereCircleSubpixel(img, seed, coarseRad);
  if (!s1.accepted) {
    rows.push({ name: fr.name, rig: gt.rig, fail: "snap1" });
    continue;
  }
  const s2 = snapSphereCircleSubpixel(img, s1.circle, 5);
  const fin = s2.accepted && s2.inliers >= s1.inliers * 0.85 ? s2 : s1;
  const circle = fin.circle;
  const dot = detectSphereCenterDot(img, circle);
  const iris = detectSphereIrisEllipse(img, circle, dot);

  const contactGt = gt.contact_mm[2];
  const sGt = (contactGt + EYE_DZ) / gt.f_px; // true pupil-plane mm per px
  const row = {
    name: fr.name,
    rig: gt.rig,
    hfov: gt.hfov_deg,
    tilt: gt.tilt_deg,
    ringInk: gt.ring_ink,
    distMm: contactGt,
    rPx: circle.r,
    circle: { cx: circle.cx + fr.x0, cy: circle.cy + fr.y0, r: circle.r },
    iris: iris ? { cx: iris.center.x + fr.x0, cy: iris.center.y + fr.y0, a: iris.a_maj, b: iris.b_min, th: iris.theta, det: iris.detected } : null,
    dot: dot && dot.detected ? [dot.x + fr.x0, dot.y + fr.y0] : null,
    rGt,
    irisDetected: !!(iris && iris.detected),
    irisConf: iris ? iris.confidence : 0,
    dotDetected: !!(dot && dot.detected),
    m: {},
  };
  const record = (key, contactZ, f, tiltDeg = null) => {
    if (!Number.isFinite(contactZ)) return;
    const s = (contactZ + EYE_DZ) / f;
    row.m[key] = {
      ipdErr: IPD * (s / sGt - 1.0),
      depthErr: contactZ * (gt.f_px / f) - contactGt, // depth error expressed at the true focal length
      tiltErr: tiltDeg == null ? null : tiltDeg - gt.tilt_deg,
    };
  };
  if (LEAN) {
    record("legacy_gt", legacyContactZ(circle, camGt.f, camGt.cx, camGt.cy), camGt.f);
    record("legacy_est", legacyContactZ(circle, camEst.f, camEst.cx, camEst.cy), camEst.f);
    for (const [tag, cam] of [["gt", camGt], ["est", camEst]]) {
      const v2 = measureThirdEyeBall(img, circle, dot, cam, { multiHypothesis: !args.includes("--nohyp") });
      if (v2) {
        record(`V2_${tag}`, v2.contactDepthMm, cam.f, v2.tiltDeg);
        row[`rms_${tag}`] = v2.rimRmsPx;
        row[`rec_${tag}`] = v2.recovered;
      }
    }
    rows.push(row);
    continue;
  }
  const rimCands = harvestRimCandidates(img, circle);
  // ---- Ground-truth diagnostics: true rim offset of each rim source, best-fit ring constants at the GT pose ----
  const nGt = gt.ball_axis;
  const medRes = (pts) => {
    if (!pts || !pts.length) return null;
    const a = pts.map((q) => rimResidualPx(camGt, C, 20.0, pixelRay(camGt, q[0], q[1]), q[0], q[1])).sort((x, y) => x - y);
    return a[Math.floor(a.length / 2)];
  };
  row.gtRimOffSnap = medRes(circle.rimPts);
  const limbGt = selectOuterLimb(rimCands, camGt, 20.0, circle.rimPts);
  row.gtRimOffLimb = limbGt ? medRes(limbGt.rimPts) : null;
  const EDGE_PASSES = Number(opt("--passes", 2));
  let edgeSnap = refineRimEdgeModel(img, [circle.cx, circle.cy], circle.rimPts, { search: Number(opt("--s1", 3.0)), halfWin: Number(opt("--hw", 6.0)) });
  for (let ps = 1; ps < EDGE_PASSES; ps++) edgeSnap = refineRimEdgeModel(img, [circle.cx, circle.cy], edgeSnap.rimPts, { search: 2.0 });
  row.gtRimOffEdge = medRes(edgeSnap.rimPts);
  row.edgeSigma = edgeSnap.fits.length ? edgeSnap.fits.map((f) => f.sigma).sort((a, b) => a - b)[Math.floor(edgeSnap.fits.length / 2)] : null;
  if (iris && iris.inlierPts && iris.inlierPts.length >= 16) {
    let best = null;
    for (let rho = 8.2; rho <= 9.6; rho += 0.02) {
      for (let dd = 16.6; dd <= 18.6; dd += 0.05) {
        const P = [C[0] + dd * nGt[0], C[1] + dd * nGt[1], C[2] + dd * nGt[2]];
        const Q = circleImageConic(camGt, P, nGt, rho);
        const e = iris.inlierPts.map((q) => Math.abs(conicSampsonPx(Q, q[0], q[1]))).sort((x, y) => x - y);
        const med = e[Math.floor(e.length / 2)] + 0.5 * e[Math.floor(e.length * 0.8)];
        if (!best || med < best.med) best = { rho, dd, med };
      }
    }
    row.gtRingRho = best.rho;
    row.gtRingD = best.dd;
    row.gtRingFit = best.med;
    // Signed mean ring residual at the nominal constants (scale mismatch indicator)
  }
  for (const [tag, cam] of [["gt", camGt], ["est", camEst]]) {
    record(`legacy_${tag}`, legacyContactZ(circle, cam.f, cam.cx, cam.cy), cam.f);
    const obsBase = { rimPts: circle.rimPts, rimW: circle.rimW };
    const dotObs = dot && dot.detected ? { x: dot.x, y: dot.y } : null;
    const ringOk = iris && iris.inlierPts && iris.inlierPts.length >= 16 && iris.detected;
    const ringObs = ringOk ? { ringPts: iris.inlierPts, ringW: iris.inlierW } : {};
    const g = { geom: geomOverride };
    const pCone = solveThirdEyePose({ ...obsBase }, cam, { ...g, useRing: false, useDot: false, useDelta: false });
    if (pCone) record(`cone_${tag}`, pCone.coneC[2] + 20.0, cam.f);
    const pDot = solveThirdEyePose({ ...obsBase, dot: dotObs }, cam, { ...g, useRing: false, useDelta: false });
    if (pDot) record(`cone_dot_${tag}`, pDot.contactDepthMm, cam.f, pDot.tiltDeg);
    const pJ0 = solveThirdEyePose({ ...obsBase, dot: dotObs, ...ringObs }, cam, { ...g, useDelta: false });
    if (pJ0) record(`joint_nodelta_${tag}`, pJ0.contactDepthMm, cam.f, pJ0.tiltDeg);
    const pJ = solveThirdEyePose({ ...obsBase, dot: dotObs, ...ringObs }, cam, { ...g });
    if (pJ) {
      record(`joint_${tag}`, pJ.contactDepthMm, cam.f, pJ.tiltDeg);
      if (tag === "gt") {
        row.rimBias = pJ.rimBiasPx;
        row.ringRms = pJ.ringRmsPx;
        row.rimRms = pJ.rimRmsPx;
        // Ring-only scale diagnostics for constant calibration: implied ring radius at the GT pose
        if (ringOk) {
          row.irisAmaj = iris.a_maj;
          row.irisBmin = iris.b_min;
        }
      }
    }
    {
      const obsE = { rimPts: edgeSnap.rimPts, rimW: edgeSnap.rimW };
      const pE = solveThirdEyePose({ ...obsE, dot: dotObs }, cam, { ...g, useRing: false, useDelta: false });
      if (pE) record(`edge_dot_${tag}`, pE.contactDepthMm, cam.f, pE.tiltDeg);
      const pEJ = solveThirdEyePose({ ...obsE, dot: dotObs, ...ringObs }, cam, { ...g, sigmaDelta: Number(opt("--sdelta", 0.35)) });
      if (pEJ) record(`edge_joint_${tag}`, pEJ.contactDepthMm, cam.f, pEJ.tiltDeg);
      const pEJ0 = solveThirdEyePose({ ...obsE, dot: dotObs, ...ringObs }, cam, { ...g, useDelta: false });
      if (pEJ0) record(`edge_joint0_${tag}`, pEJ0.contactDepthMm, cam.f, pEJ0.tiltDeg);
    }
    {
      const v2 = measureThirdEyeBall(img, circle, dot, cam);
      if (v2) record(`V2_shipped_${tag}`, v2.contactDepthMm, cam.f, v2.tiltDeg);
      const v2m = measureThirdEyeBall(img, { cx: circle.cx, cy: circle.cy, r: circle.r, manual: true }, dot, cam);
      if (v2m) record(`V2_manualseed_${tag}`, v2m.contactDepthMm, cam.f, v2m.tiltDeg);
    }
    const limb = selectOuterLimb(rimCands, cam, 20.0, circle.rimPts);
    if (limb) {
      const obsL = { rimPts: limb.rimPts, rimW: limb.rimW };
      const pL = solveThirdEyePose({ ...obsL, dot: dotObs }, cam, { ...g, useRing: false, useDelta: false });
      if (pL) record(`limb_dot_${tag}`, pL.contactDepthMm, cam.f, pL.tiltDeg);
      const pLJ = solveThirdEyePose({ ...obsL, dot: dotObs, ...ringObs }, cam, { ...g, sigmaDelta: Number(opt("--sdelta", 0.35)) });
      if (pLJ) {
        record(`limb_joint_${tag}`, pLJ.contactDepthMm, cam.f, pLJ.tiltDeg);
        if (tag === "gt") {
          row.limbOff = limb.lockOffsetPx;
          row.limbSupport = limb.support;
          row.limbBias = pLJ.rimBiasPx;
        }
      }
    }
    if (iris && iris.detected) row.irisTiltErr = iris.tiltDeg - gt.tilt_deg;
  }
  rows.push(row);
}

// ---------- Summaries ----------
const valid = rows.filter((r) => !r.fail);
const stat = (arr) => {
  const a = arr.filter(Number.isFinite).map(Math.abs).sort((x, y) => x - y);
  if (!a.length) return null;
  const q = (p) => a[Math.min(a.length - 1, Math.floor(p * a.length))];
  return { n: a.length, mae: a.reduce((s, v) => s + v, 0) / a.length, med: q(0.5), p95: q(0.95), max: a[a.length - 1] };
};
const bias = (arr) => {
  const a = arr.filter(Number.isFinite);
  return a.length ? a.reduce((s, v) => s + v, 0) / a.length : null;
};
const keys = [...new Set(valid.flatMap((r) => Object.keys(r.m)))];
const fmt = (v, d = 3) => (v == null ? "  -  " : v.toFixed(d));
console.log(`frames ${rows.length}  valid ${valid.length}  iris-detected ${valid.filter((r) => r.irisDetected).length}  dot ${valid.filter((r) => r.dotDetected).length}`);
console.log("method                 | IPD-equiv |err| mm: MAE   med    P95  | bias mm | depth MAE mm | tilt MAE deg");
const summary = {};
for (const k of keys) {
  const ipd = valid.map((r) => r.m[k]?.ipdErr);
  const s = stat(ipd);
  const dep = stat(valid.map((r) => r.m[k]?.depthErr));
  const tl = stat(valid.map((r) => r.m[k]?.tiltErr));
  summary[k] = { ipd: s, bias: bias(ipd), depth: dep, tilt: tl };
  console.log(`${k.padEnd(22)} | ${fmt(s?.mae)} ${fmt(s?.med)} ${fmt(s?.p95)} | ${fmt(bias(ipd))} | ${fmt(dep?.mae, 2)} | ${fmt(tl?.mae, 2)}`);
}
console.log("\nper-rig IPD-equiv MAE (mm):");
const rigs = [...new Set(valid.map((r) => r.rig))];
const showKeys = keys.filter((k) => k.endsWith("_est"));
console.log("rig".padEnd(12) + showKeys.map((k) => k.replace("_est", "").padStart(15)).join(""));
for (const rg of rigs) {
  const sub = valid.filter((r) => r.rig === rg);
  console.log(rg.padEnd(12) + showKeys.map((k) => fmt(stat(sub.map((r) => r.m[k]?.ipdErr))?.mae).padStart(15)).join(""));
}
const rb = valid.filter((r) => Number.isFinite(r.rimBias));
if (rb.length) console.log(`\nmean solved rim bias ${fmt(bias(rb.map((r) => r.rimBias)))} px, mean ring rms ${fmt(bias(rb.map((r) => r.ringRms)))} px`);
console.log(`iris tilt MAE (legacy b/a) ${fmt(stat(valid.map((r) => r.irisTiltErr))?.mae, 2)} deg`);
if (outJson) fs.writeFileSync(outJson, JSON.stringify({ summary, rows }, null, 1));
