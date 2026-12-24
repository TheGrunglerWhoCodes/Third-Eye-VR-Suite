/**
 * Third Eye joint sphere + iris-ring + center-dot 3D pose solver (40 mm `calibration_ball_40mm_iris.stl`).
 *
 * Replaces the legacy isotropic-circle heuristic (`r_minor = r_fit / (0.62 + 0.38 sec(theta))`) with
 * exact projective geometry and fuses all three ball features in one robust least-squares bundle:
 *
 *   1. Rim (silhouette)  - every rim inlier is a camera ray tangent to the sphere:  angle(u_i, C) = asin(R / |C|).
 *                          Solved first in closed form (linear: u_i . w = 1, w = C_hat / cos(beta)), then refined.
 *   2. Iris ring          - a 3D circle (radius rho, offset d along the ball axis n) whose exact image conic is
 *                          Q = H^-T diag(1, 1, -rho^2) H^-1 with H = K [e1 e2 (C + d n)]; residual = Sampson distance.
 *                          A symmetric groove trough is first-order immune to lighting gradients and blur, so it
 *                          anchors absolute scale even when the silhouette edge is biased by dim / one-sided light.
 *   3. Center dot         - projection of the front pole C + R_dot n.
 *   4. Rim-bias nuisance  - one shared inward edge offset (delta px, Gaussian prior) absorbs systematic silhouette
 *                          bias (limb darkening, background blending) instead of letting it corrupt depth.
 *
 * Coordinates: OpenCV camera frame (x right, y down, z forward), pixels with integer-centered sampling.
 */

export const THIRD_EYE_GEOM = Object.freeze({
  R: 20.0, // outer sphere radius (mm)
  baseOffset: 19.93, // ball center -> flat-base contact plane (mm)
  dotR: 19.8, // ball center -> dark dot centroid along the axis (mm)
  ringRho: 8.96, // effective radius of the visible groove trough (mm)
  ringD: 17.58, // effective axial offset of the groove trough plane from the ball center (mm)
});

const DEG = 180.0 / Math.PI;

function norm3(v) {
  return Math.hypot(v[0], v[1], v[2]);
}
function unit3(v) {
  const n = norm3(v) || 1.0;
  return [v[0] / n, v[1] / n, v[2] / n];
}
function dot3(a, b) {
  return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}
function cross3(a, b) {
  return [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
}

/** Solve dense N x N system (Gaussian elimination w/ partial pivoting). Returns null if singular. */
function solveDense(A, b, n) {
  const m = A.slice();
  const x = b.slice();
  for (let c = 0; c < n; c++) {
    let piv = c;
    let best = Math.abs(m[c * n + c]);
    for (let r = c + 1; r < n; r++) {
      const v = Math.abs(m[r * n + c]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (!(best > 1e-14)) return null;
    if (piv !== c) {
      for (let k = 0; k < n; k++) {
        const t = m[c * n + k];
        m[c * n + k] = m[piv * n + k];
        m[piv * n + k] = t;
      }
      const t = x[c];
      x[c] = x[piv];
      x[piv] = t;
    }
    for (let r = c + 1; r < n; r++) {
      const f = m[r * n + c] / m[c * n + c];
      if (f === 0) continue;
      for (let k = c; k < n; k++) m[r * n + k] -= f * m[c * n + k];
      x[r] -= f * x[c];
    }
  }
  for (let r = n - 1; r >= 0; r--) {
    let s = x[r];
    for (let k = r + 1; k < n; k++) s -= m[r * n + k] * x[k];
    x[r] = s / m[r * n + r];
    if (!Number.isFinite(x[r])) return null;
  }
  return x;
}

function inv3(M) {
  const [a, b, c, d, e, f, g, h, i] = M;
  const A = e * i - f * h;
  const B = -(d * i - f * g);
  const Cc = d * h - e * g;
  const det = a * A + b * B + c * Cc;
  if (!(Math.abs(det) > 1e-18)) return null;
  const s = 1.0 / det;
  return [
    A * s, -(b * i - c * h) * s, (b * f - c * e) * s,
    B * s, (a * i - c * g) * s, -(a * f - c * d) * s,
    Cc * s, -(a * h - b * g) * s, (a * e - b * d) * s,
  ];
}

/** Camera helper: { f, cx, cy } -> unit ray through pixel (x, y). */
export function pixelRay(cam, x, y) {
  return unit3([(x - cam.cx) / cam.f, (y - cam.cy) / cam.f, 1.0]);
}

export function projectPoint(cam, P) {
  const z = Math.max(P[2], 1e-6);
  return [cam.cx + (cam.f * P[0]) / z, cam.cy + (cam.f * P[1]) / z];
}

/**
 * Closed-form sphere center from silhouette rim pixels (exact perspective cone, any off-axis position).
 * Each rim ray u_i satisfies u_i . C_hat = cos(beta)  =>  u_i . w = 1 with w = C_hat / cos(beta).
 */
export function fitSphereConeLinear(rimPts, cam, R, weights = null) {
  if (!rimPts || rimPts.length < 6) return null;
  const A = new Array(9).fill(0);
  const b = [0, 0, 0];
  for (let i = 0; i < rimPts.length; i++) {
    const w = weights ? weights[i] : 1.0;
    if (!(w > 0)) continue;
    const u = pixelRay(cam, rimPts[i][0], rimPts[i][1]);
    for (let r = 0; r < 3; r++) {
      b[r] += w * u[r];
      for (let c = 0; c < 3; c++) A[r * 3 + c] += w * u[r] * u[c];
    }
  }
  const wv = solveDense(A, b, 3);
  if (!wv) return null;
  const wn = norm3(wv);
  if (!(wn > 1.0)) return null;
  const cosB = 1.0 / wn;
  const sinB = Math.sqrt(Math.max(1e-12, 1.0 - cosB * cosB));
  const D = R / sinB;
  const ch = [wv[0] / wn, wv[1] / wn, wv[2] / wn];
  return { C: [ch[0] * D, ch[1] * D, ch[2] * D], D, betaRad: Math.asin(sinB) };
}

/** Signed rim residual in pixels: + when the observed rim lies OUTSIDE the predicted silhouette. */
export function rimResidualPx(cam, C, R, u, px, py) {
  const D = norm3(C);
  const beta = Math.asin(Math.min(0.999999, R / D));
  const ang = Math.acos(Math.max(-1, Math.min(1, dot3(u, C) / D)));
  // Local radial pixel scale of an angular offset at this ray (image-plane stretch ~ f / u_z^2)
  const uz = Math.max(u[2], 0.2);
  return (ang - beta) * (cam.f / (uz * uz));
}

/** Exact image conic (3x3, pixel coords) of a 3D circle with center P, unit normal n, radius rho. */
export function circleImageConic(cam, P, n, rho) {
  const helper = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const e1 = unit3(cross3(helper, n));
  const e2 = cross3(n, e1);
  // H = K [e1 e2 P]
  const col = (v) => [cam.f * v[0] + cam.cx * v[2], cam.f * v[1] + cam.cy * v[2], v[2]];
  const h1 = col(e1);
  const h2 = col(e2);
  const h3 = col(P);
  const Hm = [h1[0], h2[0], h3[0], h1[1], h2[1], h3[1], h1[2], h2[2], h3[2]];
  const Hi = inv3(Hm);
  if (!Hi) return null;
  const Dg = [1, 1, -rho * rho];
  // Q = Hi^T D Hi
  const Q = new Array(9).fill(0);
  for (let r = 0; r < 3; r++) {
    for (let c = 0; c < 3; c++) {
      let s = 0;
      for (let k = 0; k < 3; k++) s += Hi[k * 3 + r] * Dg[k] * Hi[k * 3 + c];
      Q[r * 3 + c] = s;
    }
  }
  return Q;
}

export function conicSampsonPx(Q, x, y) {
  const q0 = Q[0] * x + Q[1] * y + Q[2];
  const q1 = Q[3] * x + Q[4] * y + Q[5];
  const q2 = Q[6] * x + Q[7] * y + Q[8];
  const val = x * q0 + y * q1 + q2;
  const g = 2.0 * Math.hypot(q0, q1);
  return val / Math.max(g, 1e-12);
}

function tangentBasis(n) {
  const helper = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const t1 = unit3(cross3(helper, n));
  const t2 = cross3(n, t1);
  return [t1, t2];
}

/** Front (camera-facing) intersection of a pixel ray with the sphere, or the closest approach point. */
function raySphereFront(u, C, R) {
  const b = dot3(u, C);
  const c = dot3(C, C) - R * R;
  const disc = b * b - c;
  const t = disc > 0 ? b - Math.sqrt(disc) : b;
  return [u[0] * t, u[1] * t, u[2] * t];
}

/**
 * Dense multi-peak rim harvest: for `nRays` rays from the snapped circle center, keep EVERY sharp RGB step
 * between `inner * r` and `outer * r` (sub-pixel, parabolic). Unlike the 2-peak circle snapper this keeps both
 * the inner shading terminator (lit body -> darkened limb band) and the true outer silhouette so the
 * outer-limb selector below can choose physically.
 */
export function harvestRimCandidates(imgData, circle, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const nRays = opts.nRays ?? 144;
  const r0 = Number(circle.r);
  const cx = Number(circle.cx);
  const cy = Number(circle.cy);
  const rIn = r0 * (opts.inner ?? 0.80);
  const rOut = r0 * (opts.outer ?? 1.22) + 3.0;
  const step = 0.25;
  const nS = Math.max(8, Math.floor((rOut - rIn) / step) + 1);
  const prof = new Float64Array(nS * 3);
  const mag = new Float64Array(nS);
  const lum = new Float64Array(nS);
  const sgn = new Float64Array(nS);
  const rays = [];
  const samp = (x, y, k) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) return false;
    const fx = x - x0;
    const fy = y - y0;
    const p00 = (y0 * W + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + W * 4;
    const p11 = p01 + 4;
    for (let c = 0; c < 3; c++) {
      prof[k * 3 + c] =
        (1 - fx) * ((1 - fy) * data[p00 + c] + fy * data[p01 + c]) + fx * ((1 - fy) * data[p10 + c] + fy * data[p11 + c]);
    }
    return true;
  };
  const dk = 4; // +-1.0 px central difference (robust to JPEG / sensor noise)
  for (let k = 0; k < nRays; k++) {
    const ang = (k / nRays) * Math.PI * 2;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    let ok = true;
    for (let j = 0; j < nS; j++) {
      const rr = rIn + j * step;
      if (!samp(cx + rr * ca, cy + rr * sa, j)) {
        ok = false;
        break;
      }
    }
    let peaks = [];
    if (ok) {
      mag.fill(0);
      for (let j = 0; j < nS; j++) lum[j] = 0.299 * prof[j * 3] + 0.587 * prof[j * 3 + 1] + 0.114 * prof[j * 3 + 2];
      for (let j = dk; j < nS - dk; j++) {
        let s2 = 0;
        for (let c = 0; c < 3; c++) {
          const g = 0.5 * (prof[(j + dk) * 3 + c] - prof[(j - dk) * 3 + c]);
          s2 += g * g;
        }
        mag[j] = Math.sqrt(s2 / 3.0);
        sgn[j] = lum[j + dk] - lum[j - dk];
      }
      for (let j = dk + 1; j < nS - dk - 1; j++) {
        const m = mag[j];
        if (m < 3.0 || m < mag[j - 1] || m < mag[j + 1]) continue;
        const den = mag[j - 1] - 2 * m + mag[j + 1];
        const ds = Math.abs(den) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (mag[j - 1] - mag[j + 1])) / den)) : 0;
        const rr = rIn + (j + ds) * step;
        peaks.push({ j, rr, x: cx + rr * ca, y: cy + rr * sa, mag: m, w: (m - 2.0) / (m - 2.0 + 12.0), dark: sgn[j] < 0 });
      }
      // Limb valley: a darkening edge followed (<= 5 px outward) by a brightening edge with a luminance minimum
      // between them = front-lit matte sphere limb (cos-falloff radiance -> 0 at grazing). The silhouette sits at
      // the valley floor, NOT at either flanking gradient peak; replace the pair by one sub-pixel valley event.
      if (opts.valleys !== false) {
        const merged = [];
        for (let i = 0; i < peaks.length; i++) {
          const a = peaks[i];
          const b = peaks[i + 1];
          if (a.dark && b && !b.dark && b.rr - a.rr <= 5.0) {
            let jm = a.j;
            for (let j = a.j; j <= b.j; j++) if (lum[j] < lum[jm]) jm = j;
            const depth = Math.min(lum[a.j - dk] ?? lum[a.j], lum[Math.min(nS - 1, b.j + dk)]) - lum[jm];
            if (depth >= 2.5 && jm > 0 && jm < nS - 1) {
              const den = lum[jm - 1] - 2 * lum[jm] + lum[jm + 1];
              const ds = den > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (lum[jm - 1] - lum[jm + 1])) / den)) : 0;
              const rr = rIn + (jm + ds) * step;
              const m = Math.max(a.mag, b.mag);
              merged.push({ j: jm, rr, x: cx + rr * ca, y: cy + rr * sa, mag: m, w: (m - 2.0) / (m - 2.0 + 12.0), valley: true });
              i++;
              continue;
            }
          }
          merged.push(a);
        }
        peaks = merged;
      }
    }
    rays.push({ ang, peaks });
  }
  return { rays, nRays };
}

/**
 * Outer-limb selector: the true sphere silhouette is the OUTERMOST concentric edge with broad angular support.
 * Iteratively (a) scores every candidate by its signed exact-cone residual, (b) builds a ray-unique support
 * histogram, (c) locks the outermost strong mode, (d) refits the exact cone on those peaks.
 */
export function selectOuterLimb(cands, cam, R, initRimPts, opts = {}) {
  let cone = fitSphereConeLinear(initRimPts, cam, R);
  if (!cone || !cands) return null;
  const bin = 0.25;
  const lo = -5.0;
  const hi = 7.0;
  const nB = Math.round((hi - lo) / bin) + 1;
  let chosen = null;
  let lockOff = 0;
  let support = 0;
  let validRays = 0;
  for (let iter = 0; iter < 4; iter++) {
    const C = cone.C;
    const hist = new Float64Array(nB);
    validRays = 0;
    const resByRay = cands.rays.map((ray) => {
      if (!ray.peaks.length) return [];
      validRays++;
      const seen = new Uint8Array(nB);
      return ray.peaks.map((pk) => {
        const u = pixelRay(cam, pk.x, pk.y);
        const res = rimResidualPx(cam, C, R, u, pk.x, pk.y);
        const b0 = Math.round((res - lo) / bin);
        for (let db = -2; db <= 2; db++) {
          const b = b0 + db;
          if (b < 0 || b >= nB || seen[b]) continue;
          seen[b] = 1;
          hist[b] += 0.5 + 0.5 * pk.w;
        }
        return res;
      });
    });
    let maxS = 0;
    for (let b = 0; b < nB; b++) maxS = Math.max(maxS, hist[b]);
    if (!(maxS > 0)) return null;
    const minS = Math.max(0.28 * validRays, (opts.outerFrac ?? 0.50) * maxS);
    let pick = -1;
    for (let b = nB - 2; b >= 1; b--) {
      if (hist[b] >= minS && hist[b] >= hist[b - 1] && hist[b] >= hist[b + 1]) {
        pick = b;
        break;
      }
    }
    if (pick < 0) return null;
    lockOff = lo + pick * bin;
    support = hist[pick] / Math.max(validRays, 1);
    const tol = iter === 0 ? 1.0 : 0.7;
    const pts = [];
    const wts = [];
    cands.rays.forEach((ray, k) => {
      let best = null;
      let bestE = tol;
      ray.peaks.forEach((pk, i) => {
        const e = Math.abs(resByRay[k][i] - lockOff);
        if (e <= bestE) {
          bestE = e;
          best = pk;
        }
      });
      if (best) {
        pts.push([best.x, best.y]);
        wts.push(best.w);
      }
    });
    if (pts.length < 24) return null;
    const next = fitSphereConeLinear(pts, cam, R, wts);
    if (!next) return null;
    cone = next;
    chosen = { rimPts: pts, rimW: wts };
    if (Math.abs(lockOff) < 0.15 && iter > 0) break;
  }
  return chosen ? { ...chosen, cone, lockOffsetPx: lockOff, support, validRays } : null;
}

// 9-point Gauss-Hermite nodes/weights (probabilists' normalization: E[g(Z)], Z ~ N(0, 1))
const GH_X = [-4.512745863399783, -3.20542900285647, -2.07684797867783, -1.02325566378913, 0.0, 1.02325566378913, 2.07684797867783, 3.20542900285647, 4.512745863399783];
const GH_W = [2.23458440077466e-5, 2.78914132123177e-3, 4.99164067652179e-2, 0.244097502894939, 0.406349206349206, 0.244097502894939, 4.99164067652179e-2, 2.78914132123177e-3, 2.23458440077466e-5];

function solveSym4(A, b) {
  return solveDense(A, b, 4);
}

/**
 * Physically-modeled sub-pixel silhouette refinement (variable projection, per ray, RGB joint).
 *
 * Near the limb of a matte sphere the radiance follows a + b * sqrt(rho - s) (Lambertian foreshortening of
 * n . l close to grazing); outside, the forehead/background is c + d * (s - rho). Both are blurred by the
 * lens/JPEG PSF (Gaussian sigma). For each ray we grid-search (rho, sigma), solve the 4 linear coefficients per
 * channel in closed form, and keep the minimum-SSE rho (parabolic sub-sample). This places the silhouette
 * correctly whether the limb appears as a bright step, a dark limb valley, or a low-contrast ramp.
 */
export function refineRimEdgeModel(imgData, center, rimPts, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const half = opts.halfWin ?? 6.0;
  const ds = 0.5;
  const nSm = Math.round((2 * half) / ds) + 1;
  const sigmas = opts.sigmas ?? [0.5, 0.75, 1.05, 1.45, 1.9];
  const search = opts.search ?? 3.0;
  const dRho = 0.1;
  const out = [];
  const wOut = [];
  const fits = [];
  const I = new Float64Array(nSm * 3);
  const B = new Float64Array(nSm * 4);
  const samp = (x, y, k) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) return false;
    const fx = x - x0;
    const fy = y - y0;
    const p00 = (y0 * W + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + W * 4;
    const p11 = p01 + 4;
    for (let c = 0; c < 3; c++) {
      I[k * 3 + c] =
        (1 - fx) * ((1 - fy) * data[p00 + c] + fy * data[p01 + c]) + fx * ((1 - fy) * data[p10 + c] + fy * data[p11 + c]);
    }
    return true;
  };
  const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
  const phi = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);
  for (const p of rimPts) {
    const dx = p[0] - center[0];
    const dy = p[1] - center[1];
    const r0 = Math.hypot(dx, dy);
    if (!(r0 > 4)) continue;
    const ux = dx / r0;
    const uy = dy / r0;
    let ok = true;
    for (let k = 0; k < nSm; k++) {
      const s = r0 - half + k * ds;
      if (!samp(center[0] + s * ux, center[1] + s * uy, k)) {
        ok = false;
        break;
      }
    }
    if (!ok) continue;
    let best = null;
    const nR = Math.round((2 * search) / dRho) + 1;
    const sseGrid = new Float64Array(nR);
    const stepGrid = new Float64Array(nR);
    for (const sg of sigmas) {
      for (let ir = 0; ir < nR; ir++) {
        const rho = r0 - search + ir * dRho;
        for (let k = 0; k < nSm; k++) {
          const s = r0 - half + k * ds;
          const z = (rho - s) / sg; // > 0 inside the ball
          const pin = Phi(z);
          B[k * 4 + 0] = pin;
          B[k * 4 + 2] = 1 - pin;
          // E[(X - rho)+], X ~ N(s, sg^2)
          B[k * 4 + 3] = (s - rho) * (1 - pin) + sg * phi(z);
          // E[sqrt((rho - X)+)] via Gauss-Hermite
          let acc = 0;
          for (let q = 0; q < 9; q++) {
            const xq = s + sg * GH_X[q];
            if (xq < rho) acc += GH_W[q] * Math.sqrt(rho - xq);
          }
          B[k * 4 + 1] = acc;
        }
        const A = new Array(16).fill(0);
        for (let k = 0; k < nSm; k++) {
          for (let a = 0; a < 4; a++) for (let b = a; b < 4; b++) A[a * 4 + b] += B[k * 4 + a] * B[k * 4 + b];
        }
        for (let a = 0; a < 4; a++) {
          for (let b = 0; b < a; b++) A[a * 4 + b] = A[b * 4 + a];
          A[a * 4 + a] += 1e-6;
        }
        let sse = 0;
        let stepC2 = 0;
        for (let c = 0; c < 3; c++) {
          const rhs = [0, 0, 0, 0];
          for (let k = 0; k < nSm; k++) for (let a = 0; a < 4; a++) rhs[a] += B[k * 4 + a] * I[k * 3 + c];
          const coef = solveSym4(A, rhs);
          if (!coef) {
            sse = Infinity;
            break;
          }
          const dc = coef[0] - coef[2];
          stepC2 += dc * dc;
          for (let k = 0; k < nSm; k++) {
            const e = I[k * 3 + c] - (coef[0] * B[k * 4] + coef[1] * B[k * 4 + 1] + coef[2] * B[k * 4 + 2] + coef[3] * B[k * 4 + 3]);
            sse += e * e;
          }
        }
        sseGrid[ir] = sse;
        stepGrid[ir] = Math.sqrt(stepC2 / 3);
      }
      for (let ir = 1; ir < nR - 1; ir++) {
        const e = sseGrid[ir];
        if (!(e <= sseGrid[ir - 1] && e <= sseGrid[ir + 1])) continue;
        if (!best || e < best.sse) {
          const den = sseGrid[ir - 1] - 2 * e + sseGrid[ir + 1];
          const off = den > 1e-12 ? Math.max(-0.5, Math.min(0.5, (0.5 * (sseGrid[ir - 1] - sseGrid[ir + 1])) / den)) : 0;
          best = { rho: r0 - search + (ir + off) * dRho, sse: e, sigma: sg, stepC: stepGrid[ir] || 0 };
        }
      }
    }
    if (!best) continue;
    // Contrast-normalized confidence: residual RMS vs. step contrast between inside and outside
    const rms = Math.sqrt(best.sse / (3 * nSm));
    const cFactor = best.stepC / (best.stepC + 8.0);
    out.push([center[0] + best.rho * ux, center[1] + best.rho * uy]);
    wOut.push(Math.max(0.05, cFactor / (1.0 + rms / 4.0)));
    fits.push(best);
  }
  const _sc = fits.map((x) => x.stepC || 0).sort((a, b) => a - b);
  const medianStepC = _sc.length ? _sc[Math.floor(_sc.length * 0.5)] : 0;
  return { rimPts: out, rimW: wOut, fits, medianStepC };
}

function erf(x) {
  // Abramowitz-Stegun 7.1.26 (|err| < 1.5e-7)
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a);
  return s * y;
}

/**
 * Population forehead-contact -> ENTRANCE-pupil depth table (mm, head frame), built from 400 random GNM v4
 * identities by `third_eye_bench/build_dz_table.py`. Rows: contact height h above the pupil midpoint
 * (h0 + i*dh), columns: lateral offset x (x0 + j*dx). The forehead slopes back, so the depth from the ball's
 * contact point to the eyes falls from ~12 mm just above the brows to ~4 mm at 50 mm up - a fixed 11.6 mm
 * prior over-states IPD by up to ~1 mm when the ball sits high (as the Step 1 guide shows).
 */
export const FOREHEAD_DZ_TABLE = Object.freeze({
  h0: 0.0, dh: 2.5, x0: -20.0, dx: 5.0, nh: 29, nx: 9,
  mean: [
    [1.25, 1.94, 6.07, 10.45, 11.49, 10.49, 6.23, 1.96, 1.25],
    [2.70, 3.51, 6.76, 10.01, 10.87, 10.03, 6.85, 3.52, 2.70],
    [4.16, 5.44, 7.79, 10.06, 10.76, 10.07, 7.86, 5.44, 4.15],
    [5.80, 7.35, 9.00, 10.43, 11.02, 10.43, 9.06, 7.43, 5.87],
    [7.46, 8.95, 10.03, 10.91, 11.35, 10.90, 10.10, 9.05, 7.53],
    [8.97, 10.17, 10.85, 11.36, 11.65, 11.36, 10.89, 10.21, 9.02],
    [10.03, 10.95, 11.41, 11.70, 11.92, 11.71, 11.44, 11.00, 10.07],
    [10.59, 11.37, 11.73, 11.91, 12.06, 11.91, 11.75, 11.42, 10.62],
    [10.75, 11.51, 11.84, 11.97, 12.06, 11.97, 11.86, 11.54, 10.78],
    [10.55, 11.41, 11.75, 11.81, 11.86, 11.82, 11.73, 11.41, 10.55],
    [10.13, 11.06, 11.43, 11.52, 11.51, 11.50, 11.43, 11.03, 10.12],
    [9.53, 10.52, 10.95, 11.01, 11.03, 11.03, 10.92, 10.52, 9.45],
    [8.75, 9.81, 10.27, 10.35, 10.35, 10.36, 10.23, 9.77, 8.72],
    [7.82, 8.85, 9.45, 9.61, 9.63, 9.64, 9.40, 8.80, 7.76],
    [6.90, 7.93, 8.68, 8.82, 8.78, 8.88, 8.64, 7.86, 6.85],
    [5.98, 7.07, 7.66, 8.00, 8.02, 7.98, 7.62, 6.94, 5.91],
    [4.97, 5.92, 6.81, 7.16, 7.24, 7.11, 6.77, 5.93, 4.80],
    [4.21, 5.30, 5.95, 6.39, 6.41, 6.34, 5.98, 5.15, 4.11],
    [3.24, 4.19, 5.05, 5.60, 5.61, 5.56, 5.06, 4.21, 3.17],
    [2.39, 3.58, 4.25, 4.67, 4.73, 4.68, 4.17, 3.44, 2.23],
    [1.30, 2.62, 3.32, 3.82, 3.89, 3.84, 3.34, 2.45, 1.21],
    [0.05, 1.41, 2.38, 2.84, 2.91, 2.85, 2.28, 1.46, -0.06],
    [-0.87, 0.44, 0.95, 1.60, 1.67, 1.58, 0.99, 0.28, -1.13],
    [-2.49, -0.86, -0.02, 0.75, 0.86, 0.66, -0.08, -0.85, -2.65],
    [-4.02, -2.69, -1.75, -0.94, -0.86, -1.00, -1.82, -2.66, -4.13],
    [-5.36, -3.86, -3.02, -2.38, -2.24, -2.43, -3.16, -3.87, -5.41],
    [-7.27, -5.77, -4.94, -3.89, -3.80, -3.94, -5.15, -5.95, -7.31],
    [-9.17, -7.86, -6.64, -5.88, -5.72, -6.00, -6.82, -7.79, -9.21],
    [-11.25, -9.65, -8.65, -7.51, -7.46, -7.59, -8.79, -9.71, -11.42],
  ],
});

/** Bilinear lookup of the population contact->entrance-pupil depth at (hMm, xMm), clamped to the table. */
export function foreheadDzAt(hMm, xMm = 0.0, table = FOREHEAD_DZ_TABLE) {
  const fi = Math.max(0, Math.min(table.nh - 1.0001, (hMm - table.h0) / table.dh));
  const fj = Math.max(0, Math.min(table.nx - 1.0001, (xMm - table.x0) / table.dx));
  const i = Math.floor(fi);
  const j = Math.floor(fj);
  const a = fi - i;
  const b = fj - j;
  const M = table.mean;
  return (1 - a) * ((1 - b) * M[i][j] + b * M[i][j + 1]) + a * ((1 - b) * M[i + 1][j] + b * M[i + 1][j + 1]);
}

/**
 * Contact-anchored brow->entrance-pupil depth in CAMERA z (replaces the fixed `11.6 cos p + 34 sin p` prior).
 *
 * Uses the solved 3D contact point (pose.contactMm) and the two pupil pixels to measure WHERE on the forehead
 * the ball touches (height h above the eye line, lateral x), looks up the forehead depth there, then rotates by
 * head pitch:  dz_cam = dz_head(h, x) * cos(p) + h * sin(p),  with  h = (O_vert + dz_head sin p) / cos p.
 * Sign convention for `pitchRad` matches evaluateSphereMetrics().
 */
export function contactAnchoredBrowDz(pose, pupilA, pupilB, cam, pitchRad = 0.0, opts = {}) {
  if (!pose || !Array.isArray(pose.contactMm) || !pupilA || !pupilB || !cam) return null;
  const P = pose.contactMm;
  if (!(P[2] > 80)) return null;
  const ex = pupilA[0] - pupilB[0];
  const ey = pupilA[1] - pupilB[1];
  const en = Math.hypot(ex, ey);
  if (!(en > 6)) return null;
  // Image "face-up" unit vector: perpendicular to the eye line, pointing toward negative image y
  let ux = -ey / en;
  let uy = ex / en;
  if (uy > 0) {
    ux = -ux;
    uy = -uy;
  }
  const lx = ex / en;
  const ly = ey / en;
  const Em = [0.5 * (pupilA[0] + pupilB[0]), 0.5 * (pupilA[1] + pupilB[1])];
  const cp = Math.cos(pitchRad);
  const sp = Math.sin(pitchRad);
  let dzHead = opts.dzInit ?? 8.0;
  let dzCam = dzHead * cp;
  let h = 0;
  let x = 0;
  for (let it = 0; it < 4; it++) {
    const zEye = P[2] + dzCam;
    // Eye-mid 3D on its pixel ray at depth zEye; offset of the contact from the eye midpoint (camera mm)
    const Ex = ((Em[0] - cam.cx) / cam.f) * zEye;
    const Ey = ((Em[1] - cam.cy) / cam.f) * zEye;
    const Ox = P[0] - Ex;
    const Oy = P[1] - Ey;
    const oVert = Ox * ux + Oy * uy;
    x = Ox * lx + Oy * ly;
    h = (oVert + dzHead * sp) / Math.max(cp, 0.5);
    dzHead = foreheadDzAt(h, x, opts.table);
    dzCam = dzHead * cp + h * sp;
  }
  return { dzCam: Math.max(-6.0, Math.min(26.0, dzCam)), dzHead, hMm: h, xMm: x };
}

/**
 * One-call Third Eye v2 ball measurement used by the scanner (and mirrored server-side in
 * `webcam_reconstruct._third_eye_exact_pose`):
 *   snapped rim seeds -> 3-pass physically-modeled edge refinement -> exact perspective cone -> dot axis.
 * The iris ring is intentionally NOT used for scale: on Blender ground truth an un-inked printed groove is
 * detected at its shadowed inner wall (rho ~ 8.1-8.2 mm) or its center (~8.85 mm) depending on light, a +-4 %
 * scale ambiguity that is worse than the refined silhouette. It remains a tilt/roll diagnostic.
 *
 * @param imgData ImageData-like {data, width, height}
 * @param circle  snapped circle {cx, cy, r, rimPts?}; pass `manual: true` (or omit rimPts) after user drags
 * @param dot     detectSphereCenterDot() result (optional)
 * @param cam     {f, cx, cy}
 */
export function measureThirdEyeBall(imgData, circle, dot, cam, opts = {}) {
  if (!imgData || !circle || !(circle.r > 8) || !cam) return null;
  const R = opts.R ?? THIRD_EYE_GEOM.R;
  const dotObs = dot && dot.detected ? { x: dot.x, y: dot.y } : null;
  const circleSeeds = (cx, cy, r) => {
    const pts = [];
    for (let k = 0; k < 96; k++) {
      const a = (k / 96) * Math.PI * 2;
      pts.push([cx + r * Math.cos(a), cy + r * Math.sin(a)]);
    }
    return pts;
  };
  const fitFrom = (ctr, seeds, search) => {
    const ref = refineRimEdgeModel(imgData, ctr, seeds, { search });
    if (ref.rimPts.length < 24) return null;
    const pose = solveThirdEyePose({ rimPts: ref.rimPts, rimW: ref.rimW }, cam, { useRing: false, useDot: false, useDelta: false });
    return pose && pose.D > 80 ? { ref, pose } : null;
  };
  // Multi-hypothesis silhouette search: the detector can lock onto the inked ring / limb terminator (a smaller,
  // off-center circle). Each radius hypothesis is refined with the physical edge model and re-seeded from its own
  // exact-cone silhouette for up to 3 rounds; the hypothesis with the lowest cone-fit residual wins
  // (true limb ~0.5-1.0 px RMS vs 1.6-2.1 px for ring/terminator mixtures on Blender ground truth).
  const expR = Number(opts.expectedR) || 0;
  const refR = expR > 8 ? expR * 1.05 : circle.r;
  const scoreCand = (pose) => {
    const rPx = (cam.f * R) / Math.sqrt(Math.max(pose.D * pose.D - R * R, 1));
    const sizePen = expR > 8 && rPx < 0.93 * expR ? 2.5 : 1.0;
    const baseRms = Number.isFinite(pose.robustRimRmsPx) ? pose.robustRimRmsPx : pose.rimRmsPx;
    const cov = Number.isFinite(pose.octantCov) ? pose.octantCov : 1.0;
    const covPen = cov < 0.75 ? 1.0 + (0.75 - cov) * 1.5 : 1.0;
    return baseRms * sizePen * covPen * (1 + 0.15 * Math.abs(Math.log(rPx / refR)));
  };

  const hyps = [];
  const hasSnapRim = Array.isArray(circle.rimPts) && circle.rimPts.length >= 24 && !circle.manual;
  hyps.push({ ctr: [circle.cx, circle.cy], seeds: hasSnapRim ? circle.rimPts : circleSeeds(circle.cx, circle.cy, circle.r) });
  if (opts.multiHypothesis !== false) {
    for (const sc of opts.radiusScales ?? [0.88, 1.13, 1.27]) {
      hyps.push({ ctr: [circle.cx, circle.cy], seeds: circleSeeds(circle.cx, circle.cy, circle.r * sc) });
    }
  }
  let best = null;
  for (let hi = 0; hi < hyps.length; hi++) {
    const hy = hyps[hi];
    let ctr = hy.ctr;
    let seeds = hy.seeds;
    let cur = null;
    for (let round = 0; round < (opts.reseedRounds ?? 3); round++) {
      const nxt = fitFrom(ctr, seeds, circle.manual && round === 0 ? 2.5 : 3.0);
      if (!nxt) break;
      const moved = cur ? Math.abs(nxt.pose.D - cur.pose.D) : Infinity;
      cur = nxt;
      const sil = coneSilhouettePts(cam, cur.pose.C, R, 96);
      if (!sil) break;
      ctr = projectPoint(cam, cur.pose.C);
      seeds = sil;
      if (moved < 0.05 * R) break;
    }
    if (!cur) continue;
    const rPx = (cam.f * R) / Math.sqrt(Math.max(cur.pose.D * cur.pose.D - R * R, 1));
    const score = scoreCand(cur.pose);
    if (!best || score < best.score) best = { ...cur, ctr, seeds, score, rPx };
    // Fast-path short-circuit: if primary snapped rim already converges cleanly in the valid outer-rim band,
    // skip extra radius hypotheses (~3-4x faster on clean frames with zero accuracy loss).
    if (hi === 0 && cur.pose.rimRmsPx < 0.90 && (!(expR > 8) || (rPx >= 0.94 * expR && rPx <= 1.25 * expR))) {
      break;
    }
  }
  // Fast inner-ring outward-cast seeder: locates the darkest compact interior feature in the forehead ROI
  // and casts 36 rays strictly outside 0.72 * expR (skipping the top tab) to lock onto the outer rim in ~15 ms
  // without needing the multi-second recovery grid.
  const outwardSeedFromInner = (exR, exC) => {
    const { data, width: w, height: h } = imgData;
    const lum = (x, y) => {
      const ix = Math.max(0, Math.min(w - 1, Math.round(x)));
      const iy = Math.max(0, Math.min(h - 1, Math.round(y)));
      const p = (iy * w + ix) * 4;
      return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
    };
    const tryTier = (maskFrac) => {
      const pad = maskFrac + 0.02;
      const rx0 = Math.max(4, Math.floor(exC[0] - pad * exR));
      const rx1 = Math.min(w - 5, Math.ceil(exC[0] + pad * exR));
      const ry0 = Math.max(4, Math.floor(exC[1] - pad * exR));
      const ry1 = Math.min(h - 5, Math.ceil(exC[1] + pad * exR));
      const maskR2 = (maskFrac * exR) * (maskFrac * exR);
      let minL = 255;
      for (let y = ry0; y <= ry1; y += 2) {
        const dy = y - exC[1];
        for (let x = rx0; x <= rx1; x += 2) {
          const dx = x - exC[0];
          if (dx * dx + dy * dy > maskR2) continue;
          const v = lum(x, y);
          if (v < minL) minL = v;
        }
      }
      const thresh = minL + 28;
      let sx = 0, sy = 0, sw = 0;
      for (let y = ry0; y <= ry1; y += 2) {
        const dy = y - exC[1];
        for (let x = rx0; x <= rx1; x += 2) {
          const dx = x - exC[0];
          if (dx * dx + dy * dy > maskR2) continue;
          const v = lum(x, y);
          if (v <= thresh) {
            const wt = thresh - v + 1;
            sx += x * wt; sy += y * wt; sw += wt;
          }
        }
      }
      if (!(sw > 0)) return null;
      const rcx = sx / sw, rcy = sy / sw;
      const rLo = Math.max(10, 0.72 * exR);
      const rHi = 1.38 * exR;
      const rawHits = [];
      for (let k = 0; k < 36; k++) {
        const a = (k / 36) * Math.PI * 2;
        const deg = ((a * 180) / Math.PI + 360) % 360;
        if (deg > 245 && deg < 295) continue;
        const ca = Math.cos(a), sa = Math.sin(a);
        let bestG = 0, bestR = exR * 1.05;
        for (let r = rLo; r <= rHi; r += 1.0) {
          const g = Math.abs(lum(rcx + (r + 1.5) * ca, rcy + (r + 1.5) * sa) - lum(rcx + (r - 1.5) * ca, rcy + (r - 1.5) * sa));
          if (g > bestG) { bestG = g; bestR = r; }
        }
        if (bestG > 4) rawHits.push({ pt: [rcx + bestR * ca, rcy + bestR * sa], r: bestR });
      }
      if (rawHits.length < 12) return null;
      // 1-step MAD trimming on ray radii before Kasa algebraic fit
      const rs = rawHits.map((h) => h.r).sort((a, b) => a - b);
      const medR = rs[Math.floor(rs.length * 0.5)];
      const devs = rs.map((r) => Math.abs(r - medR)).sort((a, b) => a - b);
      const madR = Math.max(devs[Math.floor(devs.length * 0.5)] * 1.4826, 1.5);
      const trimmed = rawHits.filter((h) => Math.abs(h.r - medR) <= Math.max(3.5, 2.5 * madR)).map((h) => h.pt);
      const outPts = trimmed.length >= 12 ? trimmed : rawHits.map((h) => h.pt);
      let mx = 0, my = 0;
      for (const p of outPts) { mx += p[0]; my += p[1]; }
      mx /= outPts.length; my /= outPts.length;
      let suu = 0, suv = 0, svv = 0, suuu = 0, svvv = 0, suvv = 0, svuu = 0;
      for (const p of outPts) {
        const u = p[0] - mx, v = p[1] - my;
        suu += u * u; suv += u * v; svv += v * v;
        suuu += u * u * u; svvv += v * v * v; suvv += u * v * v; svuu += v * u * u;
      }
      const det = 2 * (suu * svv - suv * suv);
      if (Math.abs(det) <= 1e-6) return null;
      const uc = (svv * (suuu + suvv) - suv * (svvv + svuu)) / det;
      const vc = (suu * (svvv + svuu) - suv * (suuu + suvv)) / det;
      const rFit = Math.sqrt(uc * uc + vc * vc + (suu + svv) / outPts.length);
      if (rFit >= 0.88 * exR && rFit <= 1.32 * exR) return { cx: mx + uc, cy: my + vc, r: rFit };
      return null;
    };
    return tryTier(0.30) || tryTier(0.55);
  };

  // Poor fit or suspiciously small radius (typical of a detector lock on the inked inner ring in dim light):
  // first try the fast outward-cast seeder (~150 ms); only escalate to the full offset grid if still needed.
  const bestTooSmall = !!(best && expR > 8 && best.rPx < 0.93 * expR);
  let needGridRecovery = opts.multiHypothesis !== false && (!best || bestTooSmall || best.pose.rimRmsPx > (opts.recoverRmsPx ?? 1.2));
  if (needGridRecovery && !circle.manual && expR > 8 && Array.isArray(opts.expectedCenter) && opts.expectedCenter.length >= 2) {
    const outSeed = outwardSeedFromInner(expR, opts.expectedCenter);
    if (outSeed) {
      let cur = null;
      let ctr = [outSeed.cx, outSeed.cy];
      let seeds = circleSeeds(outSeed.cx, outSeed.cy, outSeed.r);
      for (let round = 0; round < 3 && seeds; round++) {
        const nxt = fitFrom(ctr, seeds, round === 0 ? 4.5 : 2.5);
        if (!nxt) break;
        cur = nxt;
        ctr = projectPoint(cam, cur.pose.C);
        seeds = coneSilhouettePts(cam, cur.pose.C, R, 96);
      }
      if (cur && seeds) {
        const rPx = (cam.f * R) / Math.sqrt(Math.max(cur.pose.D * cur.pose.D - R * R, 1));
        const score = scoreCand(cur.pose);
        if (!best || score < best.score) best = { ...cur, ctr, seeds, score, rPx, recovered: true };
        if (rPx >= 0.92 * expR && rPx <= 1.28 * expR && cur.pose.rimRmsPx <= 1.15) {
          needGridRecovery = false;
        }
      }
    }
  }
  if (needGridRecovery) {
    const screened = [];
    const rBase = expR > 8 ? expR * 1.05 : circle.r;
    const anchors = [[circle.cx, circle.cy]];
    if (Array.isArray(opts.expectedCenter) && opts.expectedCenter.length >= 2) {
      const ecx = Number(opts.expectedCenter[0]);
      const ecy = Number(opts.expectedCenter[1]);
      if (Number.isFinite(ecx) && Number.isFinite(ecy)) {
        anchors.push([ecx, ecy - 0.45 * rBase]);
      }
    }
    for (const [ax, ay] of anchors) {
      const scales = expR > 8 ? [0.98, 1.06, 1.14] : [1.0, 1.15, 1.3];
      for (const sc of scales) {
        // Center anchor itself + 8-point ring at 0.28 * rBase
        const ptsC = [[ax, ay]];
        for (let k = 0; k < 8; k++) {
          const ang = (k / 8) * Math.PI * 2;
          ptsC.push([ax + 0.28 * rBase * Math.cos(ang), ay + 0.28 * rBase * Math.sin(ang)]);
        }
        for (const [cx, cy] of ptsC) {
          const seeds = circleSeeds(cx, cy, rBase * sc).filter((_, i) => i % 2 === 0);
          const ref = refineRimEdgeModel(imgData, [cx, cy], seeds, { search: 4.0, sigmas: [1.0] });
          if (ref.rimPts.length < 24) continue;
          const pose = solveThirdEyePose({ rimPts: ref.rimPts, rimW: ref.rimW }, cam, { useRing: false, useDot: false, useDelta: false });
          if (pose && pose.D > 80) screened.push({ pose, score: scoreCand(pose) });
        }
      }
    }
    screened.sort((a, b) => a.score - b.score);
    for (const sc of screened.slice(0, 2)) {
      let cur = null;
      let ctr = projectPoint(cam, sc.pose.C);
      let seeds = coneSilhouettePts(cam, sc.pose.C, R, 96);
      for (let round = 0; round < 3 && seeds; round++) {
        const nxt = fitFrom(ctr, seeds, 3.0);
        if (!nxt) break;
        cur = nxt;
        ctr = projectPoint(cam, cur.pose.C);
        seeds = coneSilhouettePts(cam, cur.pose.C, R, 96);
      }
      if (!cur || !seeds) continue;
      const rPx = (cam.f * R) / Math.sqrt(Math.max(cur.pose.D * cur.pose.D - R * R, 1));
      const score = scoreCand(cur.pose);
      if (!best || score < best.score) best = { ...cur, ctr, seeds, score, rPx, recovered: true };
    }
  }
  if (!best || !(best.pose.rimRmsPx < 2.5)) return null;
  // Polish: 2 more physically-modeled passes around the winning silhouette, then the joint dot-axis solve
  let ref = best.ref;
  for (let p = 1; p < (opts.passes ?? 3) && ref.rimPts.length >= 24; p++) {
    ref = refineRimEdgeModel(imgData, best.ctr, ref.rimPts, { search: 2.0 });
  }
  if (ref.rimPts.length < 24) return null;
  // Re-detect the center dot inside the FINAL refined silhouette (the detector's circle may have been off-center)
  let dotUse = dotObs;
  if (typeof opts.dotDetector === "function") {
    const pre = solveThirdEyePose({ rimPts: ref.rimPts, rimW: ref.rimW }, cam, { useRing: false, useDot: false, useDelta: false });
    if (pre) {
      const cpx = projectPoint(cam, pre.C);
      const rpx = (cam.f * R) / Math.sqrt(Math.max(pre.D * pre.D - R * R, 1));
      const d2 = opts.dotDetector(imgData, { cx: cpx[0], cy: cpx[1], r: rpx });
      if (d2 && d2.detected) dotUse = { x: d2.x, y: d2.y };
    }
  }
  const pose = solveThirdEyePose({ rimPts: ref.rimPts, rimW: ref.rimW, dot: dotUse }, cam, {
    geom: opts.geom,
    useRing: false,
    useDelta: false,
  });
  if (!pose || !(pose.D > 80) || !(pose.rimRmsPx < 2.5)) return null;
  const projFinal = projectPoint(cam, pose.C);
  const rFinal = (cam.f * R) / Math.sqrt(Math.max(pose.D * pose.D - R * R, 1));
  // 4-direction opposing-sector diameter spread & trimmed-sector agreement check
  let sectorSpreadPx = 0;
  let outlineAgreePx = 0;
  {
    const octR = [[], [], [], [], [], [], [], []];
    const ptOct = [];
    for (let i = 0; i < ref.rimPts.length; i++) {
      const dx = ref.rimPts[i][0] - projFinal[0];
      const dy = ref.rimPts[i][1] - projFinal[1];
      const ang = ((Math.atan2(dy, dx) * 180) / Math.PI + 360 + 22.5) % 360;
      const oct = Math.floor(ang / 45) % 8;
      octR[oct].push(Math.hypot(dx, dy));
      ptOct.push(oct);
    }
    const diams = [null, null, null, null];
    for (let k = 0; k < 4; k++) {
      const a = octR[k], b = octR[k + 4];
      if (a.length && b.length) {
        a.sort((u, v) => u - v);
        b.sort((u, v) => u - v);
        diams[k] = a[Math.floor(a.length / 2)] + b[Math.floor(b.length / 2)];
      }
    }
    const validD = diams.filter((v) => v != null);
    if (validD.length >= 2) {
      validD.sort((u, v) => u - v);
      const medD = validD[Math.floor(validD.length / 2)];
      sectorSpreadPx = +(validD[validD.length - 1] - validD[0]).toFixed(2);
      outlineAgreePx = +Math.abs(0.5 * medD - rFinal).toFixed(3);
    }
  }
  const step = Math.max(1, Math.floor(ref.rimPts.length / 48));
  const rimSub = [];
  for (let i = 0; i < ref.rimPts.length; i += step) rimSub.push([+ref.rimPts[i][0].toFixed(2), +ref.rimPts[i][1].toFixed(2)]);
  return {
    ...pose,
    medianStepC: best.ref?.medianStepC ?? null,
    version: "third_eye_v2",
    rimPtsSub: rimSub,
    cam: { ...cam },
    hypothesisScore: best.score,
    recovered: !!best.recovered,
    sectorSpreadPx,
    outlineAgreePx,
    outlineAgreementOk: outlineAgreePx <= 0.45 && sectorSpreadPx <= 2.6,
    fittedCircle: { cx: projFinal[0], cy: projFinal[1], r: rFinal },
  };
}

/** Exact perspective silhouette (tangent-cone) of a sphere (center C, radius R) sampled at n image points. */
export function coneSilhouettePts(cam, C, R, n = 96) {
  const D = norm3(C);
  if (!(D > R * 1.05)) return null;
  const ch = [C[0] / D, C[1] / D, C[2] / D];
  const sb = R / D;
  const cb = Math.sqrt(1 - sb * sb);
  const e1 = unit3(cross3(Math.abs(ch[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], ch));
  const e2 = cross3(ch, e1);
  const pts = [];
  for (let k = 0; k < n; k++) {
    const a = (k / n) * Math.PI * 2;
    const u = [0, 1, 2].map((i) => ch[i] * cb + (e1[i] * Math.cos(a) + e2[i] * Math.sin(a)) * sb);
    if (!(u[2] > 1e-3)) return null;
    pts.push([cam.cx + (cam.f * u[0]) / u[2], cam.cy + (cam.f * u[1]) / u[2]]);
  }
  return pts;
}

/**
 * Joint robust Levenberg-Marquardt pose of the Third Eye ball.
 *
 * @param {object} obs  { rimPts: [[x,y],...], rimW?: [...], ringPts?: [[x,y],...], ringW?: [...], dot?: {x,y} }
 * @param {object} cam  { f, cx, cy }
 * @param {object} opts { geom, sigmaRim, sigmaRing, sigmaDot, sigmaDelta, useRing, useDot, useDelta }
 * @returns pose { C, n, D, tiltDeg, rimBiasPx, contactDepthMm, rms*, usedRing, usedDot, ... } or null
 */
export function solveThirdEyePose(obs, cam, opts = {}) {
  const G = { ...THIRD_EYE_GEOM, ...(opts.geom || {}) };
  const R = G.R;
  const rim = obs && Array.isArray(obs.rimPts) ? obs.rimPts : [];
  if (rim.length < 12 || !cam || !(cam.f > 50)) return null;
  const cone = fitSphereConeLinear(rim, cam, R, obs.rimW || null);
  if (!cone) return null;

  const ringPts = opts.useRing !== false && Array.isArray(obs.ringPts) && obs.ringPts.length >= 16 ? obs.ringPts : [];
  const hasDot = opts.useDot !== false && obs.dot && Number.isFinite(obs.dot.x) && Number.isFinite(obs.dot.y);
  const useDelta = opts.useDelta !== false && ringPts.length >= 16;
  const sRim = opts.sigmaRim ?? 0.30;
  const sRing = opts.sigmaRing ?? 0.30;
  const sDot = opts.sigmaDot ?? 0.60;
  const sDelta = opts.sigmaDelta ?? 0.45;

  const rimRays = rim.map((p) => pixelRay(cam, p[0], p[1]));
  const rimW = rim.map((_, i) => (obs.rimW ? Math.max(0.05, Number(obs.rimW[i]) || 0) : 1.0));
  const ringW = ringPts.map((_, i) => (obs.ringW ? Math.max(0.05, Number(obs.ringW[i]) || 0) : 1.0));

  // Axis initialization: dot ray -> sphere front point; else straight toward the camera
  let C0 = cone.C.slice();
  let n0 = unit3([-C0[0], -C0[1], -C0[2]]);
  if (hasDot) {
    const ud = pixelRay(cam, obs.dot.x, obs.dot.y);
    const Pf = raySphereFront(ud, C0, R);
    const nd = unit3([Pf[0] - C0[0], Pf[1] - C0[1], Pf[2] - C0[2]]);
    if (dot3(nd, n0) > Math.cos(45 / DEG)) n0 = nd;
  }
  const [t1, t2] = tangentBasis(n0);
  const axisOf = (a, b) => unit3([n0[0] + a * t1[0] + b * t2[0], n0[1] + a * t1[1] + b * t2[1], n0[2] + a * t1[2] + b * t2[2]]);

  // params: Cx, Cy, Cz, a, b, delta
  const nP = 6;
  let p = [C0[0], C0[1], C0[2], 0, 0, 0];
  const rimScaleW = rim.length ? 1.0 / Math.sqrt(rim.length / 48.0) : 1.0; // keep group influence count-balanced

  const residuals = (pp, robustW) => {
    const C = [pp[0], pp[1], pp[2]];
    const n = axisOf(pp[3], pp[4]);
    const delta = useDelta ? pp[5] : 0.0;
    const out = [];
    for (let i = 0; i < rim.length; i++) {
      const r = (rimResidualPx(cam, C, R, rimRays[i], rim[i][0], rim[i][1]) + delta) / sRim;
      out.push(r * Math.sqrt(rimW[i]) * rimScaleW * (robustW ? robustW[out.length] : 1.0));
    }
    if (ringPts.length) {
      const P = [C[0] + G.ringD * n[0], C[1] + G.ringD * n[1], C[2] + G.ringD * n[2]];
      const Q = circleImageConic(cam, P, n, G.ringRho);
      const ringScaleW = 1.0 / Math.sqrt(ringPts.length / 48.0);
      for (let i = 0; i < ringPts.length; i++) {
        const r = Q ? conicSampsonPx(Q, ringPts[i][0], ringPts[i][1]) / sRing : 50.0;
        out.push(r * Math.sqrt(ringW[i]) * ringScaleW * (robustW ? robustW[out.length] : 1.0));
      }
    }
    if (hasDot) {
      const Pd = [C[0] + G.dotR * n[0], C[1] + G.dotR * n[1], C[2] + G.dotR * n[2]];
      const pr = projectPoint(cam, Pd);
      out.push(((pr[0] - obs.dot.x) / sDot) * (robustW ? robustW[out.length] : 1.0));
      out.push(((pr[1] - obs.dot.y) / sDot) * (robustW ? robustW[out.length] : 1.0));
    }
    if (useDelta) out.push(pp[5] / sDelta);
    return out;
  };

  const steps = [0.02, 0.02, 0.08, 2e-4, 2e-4, 0.01];
  let robustW = null;
  let lambda = 1e-3;
  let cur = residuals(p, robustW);
  let cost = cur.reduce((s, v) => s + v * v, 0);
  for (let outer = 0; outer < 3; outer++) {
    for (let it = 0; it < 25; it++) {
      const m = cur.length;
      const J = new Float64Array(m * nP);
      for (let k = 0; k < nP; k++) {
        if (k === 5 && !useDelta) continue;
        const pk = p.slice();
        pk[k] += steps[k];
        const rk = residuals(pk, robustW);
        for (let i = 0; i < m; i++) J[i * nP + k] = (rk[i] - cur[i]) / steps[k];
      }
      const JtJ = new Array(nP * nP).fill(0);
      const Jtr = new Array(nP).fill(0);
      for (let i = 0; i < m; i++) {
        for (let a = 0; a < nP; a++) {
          const ja = J[i * nP + a];
          if (ja === 0) continue;
          Jtr[a] += ja * cur[i];
          for (let b = a; b < nP; b++) JtJ[a * nP + b] += ja * J[i * nP + b];
        }
      }
      for (let a = 0; a < nP; a++) for (let b = 0; b < a; b++) JtJ[a * nP + b] = JtJ[b * nP + a];
      if (!useDelta) {
        for (let k = 0; k < nP; k++) {
          JtJ[5 * nP + k] = 0;
          JtJ[k * nP + 5] = 0;
        }
        JtJ[5 * nP + 5] = 1;
        Jtr[5] = 0;
      }
      let improved = false;
      for (let tries = 0; tries < 8; tries++) {
        const A = JtJ.slice();
        for (let a = 0; a < nP; a++) A[a * nP + a] += lambda * Math.max(A[a * nP + a], 1e-9);
        const dx = solveDense(A, Jtr.map((v) => -v), nP);
        if (!dx) {
          lambda *= 10;
          continue;
        }
        const pn = p.map((v, i) => v + dx[i]);
        if (!(pn[2] > 60)) {
          lambda *= 10;
          continue;
        }
        const rn = residuals(pn, robustW);
        const cn = rn.reduce((s, v) => s + v * v, 0);
        if (cn < cost) {
          p = pn;
          cur = rn;
          const rel = (cost - cn) / Math.max(cost, 1e-12);
          cost = cn;
          lambda = Math.max(lambda / 4, 1e-7);
          improved = true;
          if (rel < 1e-9) it = 99;
          break;
        }
        lambda *= 8;
      }
      if (!improved) break;
    }
    // Tukey reweighting (per residual) on the unweighted residual vector
    const raw = residuals(p, null);
    const absr = raw.map((v) => Math.abs(v)).sort((a, b) => a - b);
    const mad = Math.max(absr[Math.floor(absr.length * 0.5)] * 1.4826, 0.5);
    const c = 4.685 * mad;
    robustW = raw.map((v) => {
      const u = Math.abs(v) / c;
      return u < 1 ? 1 - u * u : 0.02;
    });
    cur = residuals(p, robustW);
    cost = cur.reduce((s, v) => s + v * v, 0);
  }

  const C = [p[0], p[1], p[2]];
  const n = axisOf(p[3], p[4]);
  const D = norm3(C);
  const toCam = unit3([-C[0], -C[1], -C[2]]);
  const tiltDeg = Math.acos(Math.max(-1, Math.min(1, dot3(n, toCam)))) * DEG;
  // Groupwise RMS (pixels) for diagnostics
  let rimSq = 0;
  let robSq = 0;
  let robW = 0;
  let octMask = 0;
  const cProj = projectPoint(cam, C);
  for (let i = 0; i < rim.length; i++) {
    const r = rimResidualPx(cam, C, R, rimRays[i], rim[i][0], rim[i][1]) + (useDelta ? p[5] : 0);
    rimSq += r * r;
    const rw = robustW && i < robustW.length ? robustW[i] : 1.0;
    robSq += rw * r * r;
    robW += rw;
    if (rw > 0.25 && cProj) {
      const ang = (Math.atan2(rim[i][1] - cProj[1], rim[i][0] - cProj[0]) + Math.PI * 2) % (Math.PI * 2);
      octMask |= (1 << Math.min(7, Math.floor((ang / (Math.PI * 2)) * 8)));
    }
  }
  let octCount = 0;
  for (let b = 0; b < 8; b++) if (octMask & (1 << b)) octCount++;
  let ringSq = 0;
  if (ringPts.length) {
    const P = [C[0] + G.ringD * n[0], C[1] + G.ringD * n[1], C[2] + G.ringD * n[2]];
    const Q = circleImageConic(cam, P, n, G.ringRho);
    for (const q of ringPts) {
      const r = Q ? conicSampsonPx(Q, q[0], q[1]) : 0;
      ringSq += r * r;
    }
  }
  const contact = [C[0] - G.baseOffset * n[0], C[1] - G.baseOffset * n[1], C[2] - G.baseOffset * n[2]];
  return {
    C,
    n,
    D,
    tiltDeg,
    rimBiasPx: useDelta ? p[5] : 0.0,
    contactDepthMm: contact[2],
    contactMm: contact,
    coneC: cone.C,
    rimRmsPx: Math.sqrt(rimSq / Math.max(rim.length, 1)),
    robustRimRmsPx: Math.sqrt(robSq / Math.max(robW, 1e-6)),
    octantCov: octCount / 8,
    ringRmsPx: ringPts.length ? Math.sqrt(ringSq / ringPts.length) : null,
    usedRing: ringPts.length > 0,
    usedDot: !!hasDot,
    nRim: rim.length,
    nRing: ringPts.length,
  };
}
