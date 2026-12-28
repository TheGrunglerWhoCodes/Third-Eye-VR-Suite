/**
 * Third Eye Super-Hybrid v2.3 Euclidean Sphere + Iris-Ring + Center-Dot 3D Pose Solver
 * (`calibration_ball_40mm_iris.stl`, self-contained zero-dependency browser ES module).
 *
 * Combines:
 *   1. Caustic-safe 6-step Newton-Raphson Brown-Conrady `(k1, k2)` undistortion & projection.
 *   2. Exact `t = z - y^2` Lambertian dome quadrature LUT (`0.01`-step) + O(1) Ordered 4-Column
 *      QR-NNLS (`c_dome >= 0` with luminance-consistent channel polarity), DoG USM halo basis,
 *      and analytical 2D transverse-Gaussian mean-curvature PSF radius correction.
 *   3. Classical Euclidean seeding & outlier immunity:
 *      - Multi-Chord Euclid Book III Prop. 1 gnomonic tangent-plane perpendicular bisectors,
 *      - Thales Book III Prop. 31 90-degree L-square dot-free seeder & `verifyGenuinePoleDot` glare/scuff veto,
 *      - Exterior ball-albedo annulus inner-groove trap detector (`0.45 R` -> `2.22x` outer-limb step),
 *      - Roll-invariant grip-tab & shadow-terminator guards + 82-triple 3-ray tangent-cone finger-pinch masking,
 *      - Blur-adaptive Dual-Ring inked conic fast-path with Poncelet coaxal limit-point `L1` dot sanity gate.
 *   4. Guard-weight-aware Levenberg-Marquardt 3D cone pose solver + Fisher depth covariance +
 *      15-30 frame streaming Euclidean consensus engine (`fuseStreamingThirdEyePoses`).
 *
 * Coordinates: OpenCV camera frame (x right, y down, z forward), integer-centered `ImageData` pixels.
 */

export const THIRD_EYE_GEOM = Object.freeze({
  R: 20.0, // outer sphere radius (mm)
  baseOffset: 20.0, // exact STL Z = 0 south-pole tangent skirt contact plane (mm)
  dotR: 19.8, // ball center -> dark front-pole dot centroid along axis (mm)
  ringRho: 8.96, // effective radius of the visible iris groove trough (mm)
  ringD: 17.58, // effective axial offset of the iris groove trough plane from ball center (mm)
});

const DEG = 180.0 / Math.PI;
const RAD = Math.PI / 180.0;
const RAD_TO_DEG = DEG;
const TWO_PI = Math.PI * 2.0;
const LAMBDA_PONCELET_0 =
  (THIRD_EYE_GEOM.R * THIRD_EYE_GEOM.R -
    THIRD_EYE_GEOM.ringRho * THIRD_EYE_GEOM.ringRho -
    THIRD_EYE_GEOM.ringD * THIRD_EYE_GEOM.ringD) /
  (2.0 * THIRD_EYE_GEOM.ringD);

// ============================================================================
// 1. VECTOR, LINEAR ALGEBRA, ELLIPSE & CAUSTIC-SAFE BROWN-CONRADY OPTICS
// ============================================================================

function clamp(v, lo, hi) {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(edge0, edge1, x) {
  const t = clamp((x - edge0) / Math.max(edge1 - edge0, 1e-9), 0.0, 1.0);
  return t * t * (3.0 - 2.0 * t);
}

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
  return [
    a[1] * b[2] - a[2] * b[1],
    a[2] * b[0] - a[0] * b[2],
    a[0] * b[1] - a[1] * b[0],
  ];
}

function medianOf(arr) {
  if (!arr || !arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const m = s.length >> 1;
  return s.length % 2 ? s[m] : 0.5 * (s[m - 1] + s[m]);
}

function percentileOf(arr, p) {
  if (!arr || !arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  return s[Math.min(s.length - 1, Math.max(0, Math.floor(p * s.length)))];
}

function weightedMedian(vals, wts) {
  if (!vals || !vals.length) return 0;
  const pairs = vals.map((v, i) => [v, Math.max(0, wts[i] || 0)]).sort((a, b) => a[0] - b[0]);
  let tot = 0;
  for (const p of pairs) tot += p[1];
  if (!(tot > 0)) return pairs[Math.floor(pairs.length * 0.5)][0];
  let acc = 0;
  for (const [v, w] of pairs) {
    acc += w;
    if (acc >= 0.5 * tot) return v;
  }
  return pairs[pairs.length - 1][0];
}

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

function invertDense(M, n) {
  const aug = new Float64Array(n * 2 * n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) aug[r * 2 * n + c] = M[r * n + c];
    aug[r * 2 * n + n + r] = 1.0;
  }
  for (let c = 0; c < n; c++) {
    let piv = c;
    let best = Math.abs(aug[c * 2 * n + c]);
    for (let r = c + 1; r < n; r++) {
      const v = Math.abs(aug[r * 2 * n + c]);
      if (v > best) {
        best = v;
        piv = r;
      }
    }
    if (!(best > 1e-14)) return null;
    if (piv !== c) {
      for (let k = 0; k < 2 * n; k++) {
        const t = aug[c * 2 * n + k];
        aug[c * 2 * n + k] = aug[piv * 2 * n + k];
        aug[piv * 2 * n + k] = t;
      }
    }
    const diag = aug[c * 2 * n + c];
    for (let k = 0; k < 2 * n; k++) aug[c * 2 * n + k] /= diag;
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = aug[r * 2 * n + c];
      if (f === 0) continue;
      for (let k = 0; k < 2 * n; k++) aug[r * 2 * n + k] -= f * aug[c * 2 * n + k];
    }
  }
  const inv = new Float64Array(n * n);
  for (let r = 0; r < n; r++) {
    for (let c = 0; c < n; c++) inv[r * n + c] = aug[r * 2 * n + n + c];
  }
  return inv;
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

function solve3x3Fast(A, b) {
  const [a00, a01, a02, a10, a11, a12, a20, a21, a22] = A;
  const det = a00 * (a11 * a22 - a12 * a21) - a01 * (a10 * a22 - a12 * a20) + a02 * (a10 * a21 - a11 * a20);
  if (!(Math.abs(det) > 1e-12)) return null;
  const inv = 1.0 / det;
  const [b0, b1, b2] = b;
  return [
    ((a11 * a22 - a12 * a21) * b0 + (a02 * a21 - a01 * a22) * b1 + (a01 * a12 - a02 * a11) * b2) * inv,
    ((a12 * a20 - a10 * a22) * b0 + (a00 * a22 - a02 * a20) * b1 + (a02 * a10 - a00 * a12) * b2) * inv,
    ((a10 * a21 - a11 * a20) * b0 + (a01 * a20 - a00 * a21) * b1 + (a00 * a11 - a01 * a10) * b2) * inv,
  ];
}

function solveLinear5x5(matIn, rhsIn) {
  const m = new Float64Array(matIn);
  const b = new Float64Array(rhsIn);
  for (let col = 0; col < 5; col++) {
    let piv = col;
    let maxAbs = Math.abs(m[col * 5 + col]);
    for (let r = col + 1; r < 5; r++) {
      const v = Math.abs(m[r * 5 + col]);
      if (v > maxAbs) {
        maxAbs = v;
        piv = r;
      }
    }
    if (!(maxAbs > 1e-11)) return null;
    if (piv !== col) {
      for (let c = col; c < 5; c++) {
        const tmp = m[col * 5 + c];
        m[col * 5 + c] = m[piv * 5 + c];
        m[piv * 5 + c] = tmp;
      }
      const tb = b[col];
      b[col] = b[piv];
      b[piv] = tb;
    }
    const diag = m[col * 5 + col];
    for (let r = col + 1; r < 5; r++) {
      const f = m[r * 5 + col] / diag;
      if (f === 0) continue;
      m[r * 5 + col] = 0;
      for (let c = col + 1; c < 5; c++) {
        m[r * 5 + c] -= f * m[col * 5 + c];
      }
      b[r] -= f * b[col];
    }
  }
  const x = new Float64Array(5);
  for (let r = 4; r >= 0; r--) {
    let s = b[r];
    for (let c = r + 1; c < 5; c++) {
      s -= m[r * 5 + c] * x[c];
    }
    x[r] = s / m[r * 5 + r];
    if (!Number.isFinite(x[r])) return null;
  }
  return x;
}

/**
 * Centered & RMS-normalized algebraic ellipse fitter with Sampson geometric-distance refinement.
 * Inlined directly to keep `third_eye_solver.js` 100% zero-import and circular-dependency-free.
 */
export function fitEllipseAlgebraic(pts, weights = null) {
  if (!Array.isArray(pts) || pts.length < 5) return null;
  const n = pts.length;
  const xs = new Float64Array(n);
  const ys = new Float64Array(n);
  const ws = new Float64Array(n);
  let sw = 0;
  let mx = 0;
  let my = 0;
  let activeCount = 0;
  for (let i = 0; i < n; i++) {
    const p = pts[i];
    const px = Array.isArray(p) ? Number(p[0]) : Number(p?.x);
    const py = Array.isArray(p) ? Number(p[1]) : Number(p?.y);
    const w = weights ? Number(weights[i]) : 1.0;
    if (!Number.isFinite(px) || !Number.isFinite(py) || !(w > 0)) continue;
    xs[i] = px;
    ys[i] = py;
    ws[i] = w;
    sw += w;
    mx += w * px;
    my += w * py;
    activeCount++;
  }
  if (activeCount < 5 || !(sw > 1e-9)) return null;
  mx /= sw;
  my /= sw;

  let sr2 = 0;
  for (let i = 0; i < n; i++) {
    if (!(ws[i] > 0)) continue;
    const dx = xs[i] - mx;
    const dy = ys[i] - my;
    sr2 += ws[i] * (dx * dx + dy * dy);
  }
  const scale = Math.sqrt(sr2 / sw);
  if (!(scale > 1.0)) return null;

  const decodeConic = (sol) => {
    if (!sol) return null;
    const A = sol[0], B = sol[1], C = sol[2], D = sol[3], E = sol[4];
    const disc = 4.0 * A * C - B * B;
    if (!(disc > 1e-8) || !(A > 0) || !(C > 0)) return null;
    const uc = (B * E - 2.0 * C * D) / disc;
    const vc = (B * D - 2.0 * A * E) / disc;
    const rhsVal = 1.0 - 0.5 * (D * uc + E * vc);
    if (!(rhsVal > 1e-7)) return null;
    const a11 = A / rhsVal;
    const a12 = (0.5 * B) / rhsVal;
    const a22 = C / rhsVal;
    const tr = a11 + a22;
    const hDiff = Math.hypot(a11 - a22, 2.0 * a12);
    const lamMin = 0.5 * (tr - hDiff);
    const lamMax = 0.5 * (tr + hDiff);
    if (!(lamMin > 1e-7) || !(lamMax >= lamMin)) return null;
    const a_maj = scale / Math.sqrt(lamMin);
    const b_min = scale / Math.sqrt(lamMax);
    const theta = 0.5 * Math.atan2(-2.0 * a12, a22 - a11);
    const cx = mx + uc * scale;
    const cy = my + vc * scale;
    if (!Number.isFinite(cx) || !Number.isFinite(cy) || !Number.isFinite(a_maj) || !Number.isFinite(b_min)) return null;
    return { center: { x: cx, y: cy }, a_maj, b_min, theta };
  };

  const mat = new Float64Array(25);
  const rhs = new Float64Array(5);
  const z = new Float64Array(5);
  let curSol = null;
  let bestDecoded = null;
  const maxPasses = activeCount > 5 ? 3 : 1;

  for (let pass = 0; pass < maxPasses; pass++) {
    mat.fill(0);
    rhs.fill(0);
    for (let i = 0; i < n; i++) {
      let w = ws[i];
      if (!(w > 0)) continue;
      const u = (xs[i] - mx) / scale;
      const v = (ys[i] - my) / scale;
      if (pass > 0 && curSol) {
        const gx = 2.0 * curSol[0] * u + curSol[1] * v + curSol[3];
        const gy = curSol[1] * u + 2.0 * curSol[2] * v + curSol[4];
        const g2 = Math.max(gx * gx + gy * gy, 0.04);
        w /= g2;
      }
      z[0] = u * u;
      z[1] = u * v;
      z[2] = v * v;
      z[3] = u;
      z[4] = v;
      for (let r = 0; r < 5; r++) {
        const wr = w * z[r];
        rhs[r] += wr;
        for (let c = r; c < 5; c++) {
          mat[r * 5 + c] += wr * z[c];
        }
      }
    }
    for (let r = 1; r < 5; r++) {
      for (let c = 0; c < r; c++) {
        mat[r * 5 + c] = mat[c * 5 + r];
      }
    }
    const nextSol = solveLinear5x5(mat, rhs);
    const dec = decodeConic(nextSol);
    if (!dec) break;
    curSol = nextSol;
    bestDecoded = dec;
  }
  return bestDecoded;
}

function ellipseSampsonDistPx(fit, px, py) {
  const dx = px - fit.center.x;
  const dy = py - fit.center.y;
  const ct = Math.cos(fit.theta);
  const st = Math.sin(fit.theta);
  const xp = ct * dx + st * dy;
  const yp = -st * dx + ct * dy;
  const a2 = Math.max(fit.a_maj * fit.a_maj, 1e-6);
  const b2 = Math.max(fit.b_min * fit.b_min, 1e-6);
  const fVal = (xp * xp) / a2 + (yp * yp) / b2 - 1.0;
  const grad = 2.0 * Math.hypot(xp / a2, yp / b2);
  return Math.abs(fVal) / Math.max(grad, 1e-6);
}

function hasDistortion(cam) {
  return !!(cam && (Math.abs(cam.k1 || 0) > 1e-8 || Math.abs(cam.k2 || 0) > 1e-8));
}

function validImgData(imgData, minDim = 8) {
  return !!(
    imgData &&
    imgData.data &&
    Number.isFinite(imgData.width) &&
    Number.isFinite(imgData.height) &&
    imgData.width >= minDim &&
    imgData.height >= minDim &&
    imgData.data.length >= imgData.width * imgData.height * 4
  );
}

function validCam(cam, minF = 10.0) {
  const fx = cam ? (cam.fx ?? cam.f) : NaN;
  const fy = cam ? (cam.fy ?? cam.f) : NaN;
  return !!(
    cam &&
    Number.isFinite(fx) &&
    Number.isFinite(fy) &&
    fx > minF &&
    fy > minF &&
    Number.isFinite(cam.cx) &&
    Number.isFinite(cam.cy)
  );
}

/**
 * Caustic-safe 6-iteration Newton-Raphson Brown-Conrady radial undistortion to ideal normalized coords (xu, yu).
 * Computes the exact caustic fold root `u_crit` of `1 + 3*k1*u + 5*k2*u^2 = 0` and brackets `r_u in [0, sqrt(u_crit)]`
 * so extreme wide-FOV corners (`k1 <= -0.25`) can never cross the fold and diverge.
 */
export function undistortNorm(cam, px, py) {
  if (!validCam(cam, 1e-6)) return [0, 0];
  const fx = cam.fx ?? cam.f;
  const fy = cam.fy ?? cam.f;
  const xd = (px - cam.cx) / fx;
  const yd = (py - cam.cy) / fy;
  if (!Number.isFinite(xd) || !Number.isFinite(yd)) return [0, 0];
  const k1 = Number(cam.k1) || 0;
  const k2 = Number(cam.k2) || 0;
  if (Math.abs(k1) <= 1e-12 && Math.abs(k2) <= 1e-12) return [xd, yd];
  const rd = Math.hypot(xd, yd);
  if (rd <= 1e-12) return [0, 0];

  let uCrit = Infinity;
  if (Math.abs(k2) <= 1e-14) {
    if (k1 < 0) uCrit = -1.0 / (3.0 * k1);
  } else {
    const a = 5.0 * k2;
    const b = 3.0 * k1;
    const disc = b * b - 4.0 * a;
    if (disc >= 0) {
      const sq = Math.sqrt(disc);
      const r1 = (-b - sq) / (2.0 * a);
      const r2 = (-b + sq) / (2.0 * a);
      if (r1 > 1e-9 && r1 < uCrit) uCrit = r1;
      if (r2 > 1e-9 && r2 < uCrit) uCrit = r2;
    }
  }

  let ruMax = Infinity;
  if (Number.isFinite(uCrit)) {
    ruMax = Math.sqrt(uCrit);
    const rdMax = ruMax * (1.0 + k1 * uCrit + k2 * uCrit * uCrit);
    if (rd >= rdMax) {
      const sClamp = ruMax / rd;
      return [xd * sClamp, yd * sClamp];
    }
  }

  let ru = Math.min(rd, Number.isFinite(ruMax) ? 0.99 * ruMax : rd);
  for (let i = 0; i < 6; i++) {
    const r2 = ru * ru;
    const r4 = r2 * r2;
    const f = ru * (1.0 + k1 * r2 + k2 * r4) - rd;
    const fp = 1.0 + 3.0 * k1 * r2 + 5.0 * k2 * r4;
    if (fp <= 1e-9) {
      ru = Math.min(ru, ruMax);
      break;
    }
    ru = Math.min(Math.max(0.0, ru - f / fp), ruMax);
  }
  const scale = ru / rd;
  return [xd * scale, yd * scale];
}

/** Undistort distorted pixel (px, py) to ideal pinhole pixel coordinates. */
export function undistortPixel(cam, px, py) {
  if (!hasDistortion(cam)) return [px, py];
  const [xu, yu] = undistortNorm(cam, px, py);
  return [cam.cx + (cam.fx ?? cam.f) * xu, cam.cy + (cam.fy ?? cam.f) * yu];
}

/** Forward Brown-Conrady projection from 3D camera-frame point P to distorted pixel (px, py). */
export function projectPoint(cam, P) {
  if (!validCam(cam, 1e-6) || !P) return [0, 0];
  const z = Math.max(P[2], 1e-6);
  const xu = P[0] / z;
  const yu = P[1] / z;
  const k1 = Number(cam.k1) || 0;
  const k2 = Number(cam.k2) || 0;
  let s = 1.0;
  if (Math.abs(k1) > 1e-8 || Math.abs(k2) > 1e-8) {
    const r2 = xu * xu + yu * yu;
    s = Math.max(0.35, 1.0 + k1 * r2 + k2 * r2 * r2);
  }
  return [
    cam.cx + (cam.fx ?? cam.f) * xu * s,
    cam.cy + (cam.fy ?? cam.f) * yu * s,
  ];
}

/** Camera helper: { f, cx, cy, k1?, k2? } -> unit 3D ray through pixel (x, y). */
export function pixelRay(cam, x, y) {
  const [xu, yu] = undistortNorm(cam, x, y);
  return unit3([xu, yu, 1.0]);
}

/** Exact perspective silhouette (tangent-cone) of a sphere (center C, radius R) sampled at n image points. */
export function coneSilhouettePts(cam, C, R, n = 96) {
  if (!validCam(cam, 1e-6) || !Array.isArray(C) || !(R > 0)) return null;
  const D = norm3(C);
  if (!(D > R * 1.05)) return null;
  const ch = [C[0] / D, C[1] / D, C[2] / D];
  const sb = R / D;
  const cb = Math.sqrt(1 - sb * sb);
  const e1 = unit3(cross3(Math.abs(ch[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], ch));
  const e2 = cross3(ch, e1);
  const pts = new Array(n);
  for (let k = 0; k < n; k++) {
    const a = (k / n) * TWO_PI;
    const ca = Math.cos(a);
    const sa = Math.sin(a);
    const u = [
      ch[0] * cb + (e1[0] * ca + e2[0] * sa) * sb,
      ch[1] * cb + (e1[1] * ca + e2[1] * sa) * sb,
      ch[2] * cb + (e1[2] * ca + e2[2] * sa) * sb,
    ];
    if (!(u[2] > 1e-3)) return null;
    pts[k] = projectPoint(cam, u);
  }
  return pts;
}

/**
 * Closed-form sphere center from silhouette rim pixels (exact perspective cone, any off-axis position).
 * Each rim ray u_i satisfies u_i . C_hat = cos(beta) => u_i . w = 1 with w = C_hat / cos(beta).
 */
export function fitSphereConeLinear(rimPts, cam, R, weights = null) {
  if (!Array.isArray(rimPts) || rimPts.length < 6 || !validCam(cam, 10.0) || !(R > 0)) return null;
  const A = new Array(9).fill(0);
  const b = [0, 0, 0];
  let used = 0;
  for (let i = 0; i < rimPts.length; i++) {
    const pt = rimPts[i];
    if (!pt || !Number.isFinite(pt[0]) || !Number.isFinite(pt[1])) continue;
    const w = weights ? Number(weights[i]) : 1.0;
    if (!(w > 0)) continue;
    const u = pixelRay(cam, pt[0], pt[1]);
    for (let r = 0; r < 3; r++) {
      b[r] += w * u[r];
      for (let c = 0; c < 3; c++) A[r * 3 + c] += w * u[r] * u[c];
    }
    used++;
  }
  if (used < 6) return null;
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
export function rimResidualPx(cam, C, R, u) {
  const D = norm3(C);
  const beta = Math.asin(Math.min(0.999999, R / Math.max(D, 1e-6)));
  const ang = Math.acos(Math.max(-1, Math.min(1, dot3(u, C) / Math.max(D, 1e-6))));
  const uz = Math.max(u[2], 0.2);
  return (ang - beta) * ((cam.fx ?? cam.f) / (uz * uz));
}

/** Exact image conic (3x3, pixel coords) of a 3D circle with center P, unit normal n, radius rho. */
export function circleImageConic(cam, P, n, rho) {
  if (!validCam(cam, 1e-6) || !P || !n || !(rho > 0)) return null;
  const helper = Math.abs(n[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const e1 = unit3(cross3(helper, n));
  const e2 = cross3(n, e1);
  const fx = cam.fx ?? cam.f;
  const fy = cam.fy ?? cam.f;
  const col = (v) => [fx * v[0] + cam.cx * v[2], fy * v[1] + cam.cy * v[2], v[2]];
  const h1 = col(e1);
  const h2 = col(e2);
  const h3 = col(P);
  const Hm = [h1[0], h2[0], h3[0], h1[1], h2[1], h3[1], h1[2], h2[2], h3[2]];
  const Hi = inv3(Hm);
  if (!Hi) return null;
  const Dg = [1, 1, -rho * rho];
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
  if (!Q) return 0;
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

function raySphereFront(u, C, R) {
  const b = dot3(u, C);
  const c = dot3(C, C) - R * R;
  const disc = b * b - c;
  const t = disc > 0 ? b - Math.sqrt(disc) : b;
  return [u[0] * t, u[1] * t, u[2] * t];
}

function sampleLumBilin(data, W, H, x, y) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) return -1.0;
  const fx = x - x0;
  const fy = y - y0;
  const p00 = (y0 * W + x0) * 4;
  const p10 = p00 + 4;
  const p01 = p00 + W * 4;
  const p11 = p01 + 4;
  const l00 = 0.299 * data[p00] + 0.587 * data[p00 + 1] + 0.114 * data[p00 + 2];
  const l10 = 0.299 * data[p10] + 0.587 * data[p10 + 1] + 0.114 * data[p10 + 2];
  const l01 = 0.299 * data[p01] + 0.587 * data[p01 + 1] + 0.114 * data[p01 + 2];
  const l11 = 0.299 * data[p11] + 0.587 * data[p11 + 1] + 0.114 * data[p11 + 2];
  return (1 - fx) * ((1 - fy) * l00 + fy * l01) + fx * ((1 - fy) * l10 + fy * l11);
}

function sampleRgbBilinOut(data, W, H, x, y, out) {
  const x0 = Math.floor(x);
  const y0 = Math.floor(y);
  if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) return false;
  const fx = x - x0;
  const fy = y - y0;
  const p00 = (y0 * W + x0) * 4;
  const p10 = p00 + 4;
  const p01 = p00 + W * 4;
  const p11 = p01 + 4;
  const w00 = (1 - fx) * (1 - fy);
  const w10 = fx * (1 - fy);
  const w01 = (1 - fx) * fy;
  const w11 = fx * fy;
  out[0] = w00 * data[p00] + w10 * data[p10] + w01 * data[p01] + w11 * data[p11];
  out[1] = w00 * data[p00 + 1] + w10 * data[p10 + 1] + w01 * data[p01 + 1] + w11 * data[p11 + 1];
  out[2] = w00 * data[p00 + 2] + w10 * data[p10 + 2] + w01 * data[p01 + 2] + w11 * data[p11 + 2];
  return true;
}

function sampleRgbBilinArr(data, W, H, x, y) {
  const out = [0, 0, 0];
  return sampleRgbBilinOut(data, W, H, x, y, out) ? out : null;
}

// ============================================================================
// 2. LEGACY MULTI-PEAK HARVEST & OUTER-LIMB SELECTOR (EXPORT PARITY)
// ============================================================================

export function harvestRimCandidates(imgData, circle, opts = {}) {
  opts = opts || {};
  if (!validImgData(imgData) || !circle || !Number.isFinite(circle.cx + circle.cy + circle.r) || !(circle.r > 2)) {
    return { rays: [], nRays: 0 };
  }
  const { data, width: W, height: H } = imgData;
  const nRays = opts.nRays ?? 144;
  const r0 = Number(circle.r);
  const cx = Number(circle.cx);
  const cy = Number(circle.cy);
  const rIn = r0 * (opts.inner ?? 0.80);
  const rOut = r0 * (opts.outer ?? 1.22) + 3.0;
  const step = 0.25;
  const nS = Math.max(8, Math.floor((rOut - rIn) / step) + 1);
  if (nS > 8192) return { rays: [], nRays: 0 };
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
        (1 - fx) * ((1 - fy) * data[p00 + c] + fy * data[p01 + c]) +
        fx * ((1 - fy) * data[p10 + c] + fy * data[p11 + c]);
    }
    return true;
  };
  const dk = 4;
  for (let k = 0; k < nRays; k++) {
    const ang = (k / nRays) * TWO_PI;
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

export function selectOuterLimb(cands, cam, R, initRimPts, opts = {}) {
  opts = opts || {};
  let cone = fitSphereConeLinear(initRimPts, cam, R);
  if (!cone || !cands || !Array.isArray(cands.rays)) return null;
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

// ============================================================================
// 3. ORDERED QR + EXACT KKT NON-NEGATIVE LEAST SQUARES (`c_dome >= 0`) ENGINE
// ============================================================================

const LUT_IDENTITY = new Float64Array(256);
const LUT_SRGB_TO_LIN = new Float64Array(256);
for (let i = 0; i < 256; i++) {
  LUT_IDENTITY[i] = i;
  const x = i / 255.0;
  const lin = x <= 0.04045 ? x / 12.92 : Math.pow((x + 0.055) / 1.055, 2.4);
  LUT_SRGB_TO_LIN[i] = lin * 255.0;
}

function erf(x) {
  const s = x < 0 ? -1 : 1;
  const a = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * a);
  const y =
    1 -
    (((((1.061405429 * t - 1.453152027) * t + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t) *
      Math.exp(-a * a);
  return s * y;
}
const Phi = (z) => 0.5 * (1 + erf(z / Math.SQRT2));
const phi = (z) => Math.exp(-0.5 * z * z) / Math.sqrt(2 * Math.PI);

function exactSqrtZQuadrature(z) {
  const yMax = Math.sqrt(Math.max(0, z + 6.5));
  if (yMax <= 1e-9) return 0;
  const N = 64;
  const dy = yMax / N;
  let sum = 0;
  for (let i = 0; i < N; i++) {
    const y = (i + 0.5) * dy;
    const t = z - y * y;
    sum += 2 * y * y * Math.exp(-0.5 * t * t);
  }
  return (sum * dy) / Math.sqrt(2 * Math.PI);
}

const SQRT_Z_MIN = -6.5;
const SQRT_Z_MAX = 25.5;
const SQRT_Z_STEP = 0.01;
const SQRT_Z_LEN = Math.round((SQRT_Z_MAX - SQRT_Z_MIN) / SQRT_Z_STEP) + 1;
const LUT_EXACT_SQRT_Z = new Float64Array(SQRT_Z_LEN);
for (let i = 0; i < SQRT_Z_LEN; i++) {
  LUT_EXACT_SQRT_Z[i] = exactSqrtZQuadrature(SQRT_Z_MIN + i * SQRT_Z_STEP);
}

function exactSqrtZ(z) {
  if (z <= SQRT_Z_MIN) return 0.0;
  if (z >= SQRT_Z_MAX) {
    const z2 = z * z;
    return Math.sqrt(z) * (1.0 - 0.125 / z2 - 15.0 / (128.0 * z2 * z2));
  }
  const pos = (z - SQRT_Z_MIN) / SQRT_Z_STEP;
  const idx = pos | 0;
  const frac = pos - idx;
  return LUT_EXACT_SQRT_Z[idx] + frac * (LUT_EXACT_SQRT_Z[idx + 1] - LUT_EXACT_SQRT_Z[idx]);
}

function evalOrderedBasis(u, dr, sg, out4) {
  const z = (dr - u) / sg;
  const pin = Phi(z);
  out4[0] = pin;
  out4[1] = 1.0 - pin;
  out4[2] = (u - dr) * (1.0 - pin) + sg * phi(z);
  out4[3] = Math.sqrt(sg) * exactSqrtZ(z);
}

const QR_BASIS_CACHE = new Map();
const QR_BASIS_CACHE_MAX = 96;

export function getOrderedBasisTable(half, ds, search, dRho, sg, kUsm = 0.0, rUsm = 1.5) {
  half = clamp(Math.round((Number(half) || 6.0) * 4) / 4, 2.0, 16.0);
  search = clamp(Math.round((Number(search) || 3.0) * 10) / 10, 0.5, 12.0);
  ds = clamp(Math.round((Number(ds) || 0.5) * 20) / 20, 0.1, 2.0);
  dRho = clamp(Math.round((Number(dRho) || 0.1) * 100) / 100, 0.02, 1.0);
  sg = clamp(Number(sg) || 1.0, 0.2, 6.0);
  kUsm = clamp(Number(kUsm) || 0.0, 0.0, 4.0);
  rUsm = clamp(Number(rUsm) || 1.5, 0.25, 6.0);

  const key = `${half.toFixed(2)}|${ds.toFixed(2)}|${search.toFixed(1)}|${dRho.toFixed(2)}|${sg.toFixed(3)}|${kUsm.toFixed(2)}|${rUsm.toFixed(2)}`;
  const cached = QR_BASIS_CACHE.get(key);
  if (cached) return cached;

  const nSm = Math.round((2 * half) / ds) + 1;
  const nR = Math.round((2 * search) / dRho) + 1;
  const B_all = new Float64Array(nR * 4 * nSm);
  const Q_all = new Float64Array(nR * 4 * nSm);
  const D_all = new Float64Array(nR * 4);
  const sgH = Math.hypot(sg, rUsm);
  const b1 = new Float64Array(4);
  const b2 = new Float64Array(4);
  const v = new Float64Array(nSm);
  const R = new Float64Array(16);
  const Rinv = new Float64Array(16);

  for (let ir = 0; ir < nR; ir++) {
    const dr = -search + ir * dRho;
    const base = ir * 4 * nSm;
    for (let k = 0; k < nSm; k++) {
      const u = -half + k * ds;
      evalOrderedBasis(u, dr, sg, b1);
      if (kUsm > 0) {
        evalOrderedBasis(u, dr, sgH, b2);
        const w1 = 1.0 + kUsm;
        for (let a = 0; a < 4; a++) B_all[base + a * nSm + k] = w1 * b1[a] - kUsm * b2[a];
      } else {
        for (let a = 0; a < 4; a++) B_all[base + a * nSm + k] = b1[a];
      }
    }
    R.fill(0);
    for (let j = 0; j < 4; j++) {
      for (let k = 0; k < nSm; k++) v[k] = B_all[base + j * nSm + k];
      for (let i = 0; i < j; i++) {
        let dot = 0;
        const qi = base + i * nSm;
        for (let k = 0; k < nSm; k++) dot += Q_all[qi + k] * v[k];
        R[i * 4 + j] = dot;
        for (let k = 0; k < nSm; k++) v[k] -= dot * Q_all[qi + k];
      }
      let n2 = 0;
      for (let k = 0; k < nSm; k++) n2 += v[k] * v[k];
      const nrm = Math.sqrt(n2 + 1e-10);
      R[j * 4 + j] = nrm;
      const qj = base + j * nSm;
      const invN = 1.0 / nrm;
      for (let k = 0; k < nSm; k++) Q_all[qj + k] = v[k] * invN;
    }
    Rinv.fill(0);
    for (let j = 0; j < 4; j++) {
      Rinv[j * 4 + j] = 1.0 / R[j * 4 + j];
      for (let i = j - 1; i >= 0; i--) {
        let s = 0;
        for (let m = i + 1; m <= j; m++) s += R[i * 4 + m] * Rinv[m * 4 + j];
        Rinv[i * 4 + j] = -s / R[i * 4 + i];
      }
    }
    for (let j = 0; j < 4; j++) D_all[ir * 4 + j] = Rinv[0 * 4 + j] - Rinv[1 * 4 + j];
  }

  if (QR_BASIS_CACHE.size >= QR_BASIS_CACHE_MAX) {
    QR_BASIS_CACHE.delete(QR_BASIS_CACHE.keys().next().value);
  }
  const entry = { nSm, nR, B_all, Q_all, D_all };
  QR_BASIS_CACHE.set(key, entry);
  return entry;
}

/** Optional async/idle cache pre-warmer so even Frame 1 runs in ~25-30 ms in browser. */
export function prewarmQRBasis() {
  for (const hw of [5.5, 6.0]) {
    for (const search of [3.5, 2.5, 2.4, 1.8]) {
      for (const sg of [0.5, 0.75, 1.05, 1.45, 1.9]) {
        getOrderedBasisTable(hw, 0.5, search, 0.1, sg, 0.0, 1.5);
      }
    }
  }
}

function evalOneIndexFastNNLS(I, normI2, table, ir, useNNLS) {
  const { nSm, Q_all, D_all } = table;
  const q0 = ir * 4 * nSm;
  const q1 = q0 + nSm;
  const q2 = q1 + nSm;
  const q3 = q2 + nSm;
  const d0 = D_all[ir * 4];
  const d1 = D_all[ir * 4 + 1];
  const d2 = D_all[ir * 4 + 2];
  const d3 = D_all[ir * 4 + 3];

  const a0Arr = [0, 0, 0];
  const a1Arr = [0, 0, 0];
  const a2Arr = [0, 0, 0];
  const a3Arr = [0, 0, 0];
  const dc3Arr = [0, 0, 0];

  for (let c = 0; c < 3; c++) {
    const cOff = c * nSm;
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (let k = 0; k < nSm; k++) {
      const iv = I[cOff + k];
      a0 += Q_all[q0 + k] * iv;
      a1 += Q_all[q1 + k] * iv;
      a2 += Q_all[q2 + k] * iv;
      a3 += Q_all[q3 + k] * iv;
    }
    a0Arr[c] = a0;
    a1Arr[c] = a1;
    a2Arr[c] = a2;
    a3Arr[c] = a3;
    dc3Arr[c] = d0 * a0 + d1 * a1 + d2 * a2;
  }

  // Luminance-consistent dome polarity guard (RV-2 OOD_8 fix):
  // All 3 RGB channels share the same physical surface normal / illumination geometry on the sphere,
  // so enforce `c_dome >= 0` uniformly across R, G, B whenever the ball limb is illuminated
  // (preventing Red vs Blue opposing polarity pulls on colored balls against warm skin).
  const dc3Lum = 0.299 * dc3Arr[0] + 0.587 * dc3Arr[1] + 0.114 * dc3Arr[2];
  const a3Lum = 0.299 * a3Arr[0] + 0.587 * a3Arr[1] + 0.114 * a3Arr[2];
  const maxDc3 = Math.max(dc3Arr[0], dc3Arr[1], dc3Arr[2]);
  const clampPositiveDome = useNNLS && (dc3Lum > 2.0 || (maxDc3 > 6.0 && a3Lum > 0.0));

  let projSq = 0;
  let stepC2 = 0;
  const dcV = [0, 0, 0];
  const a3V = [0, 0, 0];
  for (let c = 0; c < 3; c++) {
    const a3Use = clampPositiveDome && a3Arr[c] < 0 ? 0.0 : a3Arr[c];
    projSq += a0Arr[c] * a0Arr[c] + a1Arr[c] * a1Arr[c] + a2Arr[c] * a2Arr[c] + a3Use * a3Use;
    const dc = dc3Arr[c] + d3 * a3Use;
    dcV[c] = dc;
    a3V[c] = a3Use;
    stepC2 += dc * dc;
  }
  // First-order Gauss-Newton shift factor from 4:2:0 2x2 chroma subsampling smoothing BT.601 Cb/Cr dome curvature
  const a3Cb = -0.168736 * a3V[0] - 0.331264 * a3V[1] + 0.5 * a3V[2];
  const a3Cr = 0.5 * a3V[0] - 0.418688 * a3V[1] - 0.081312 * a3V[2];
  const chrDomeTerm = stepC2 > 36.0
    ? ((1.772 * dcV[2] - 0.344136 * dcV[1]) * a3Cb + (1.402 * dcV[0] - 0.714136 * dcV[1]) * a3Cr) / stepC2
    : 0.0;
  return { sse: Math.max(0, normI2 - projSq), stepC: Math.sqrt(stepC2 / 3.0), chrDomeTerm };
}

function evalOneIndexWeightedNNLS(I, clipW, table, ir, useNNLS) {
  const { nSm, B_all } = table;
  const b0 = ir * 4 * nSm;
  const A4 = new Array(16).fill(0);
  for (let a = 0; a < 4; a++) {
    const baOff = b0 + a * nSm;
    for (let b = a; b < 4; b++) {
      const bbOff = b0 + b * nSm;
      let s = 0;
      for (let k = 0; k < nSm; k++) s += clipW[k] * B_all[baOff + k] * B_all[bbOff + k];
      A4[a * 4 + b] = s;
    }
  }
  for (let a = 0; a < 4; a++) {
    for (let b = 0; b < a; b++) A4[a * 4 + b] = A4[b * 4 + a];
    A4[a * 4 + a] += 1e-6;
  }
  const A3 = [A4[0], A4[1], A4[2], A4[4], A4[5], A4[6], A4[8], A4[9], A4[10]];
  const sols4 = [null, null, null];
  const sols3 = [null, null, null];
  const dc3Arr = [0, 0, 0];

  for (let c = 0; c < 3; c++) {
    const cOff = c * nSm;
    const rhs = [0, 0, 0, 0];
    for (let a = 0; a < 4; a++) {
      const baOff = b0 + a * nSm;
      let s = 0;
      for (let k = 0; k < nSm; k++) s += clipW[k] * B_all[baOff + k] * I[cOff + k];
      rhs[a] = s;
    }
    const s4 = solveDense(A4, rhs, 4);
    if (!s4) return { sse: Infinity, stepC: 0 };
    sols4[c] = s4;
    const s3 = solveDense(A3, [rhs[0], rhs[1], rhs[2]], 3);
    sols3[c] = s3;
    dc3Arr[c] = s3 ? s3[0] - s3[1] : s4[0] - s4[1];
  }

  // RV-1 E3 + RV-2 OOD_8 fix: test 3-column `s3[0] - s3[1] > 2.0` with luminance-consistent channel polarity
  const dc3Lum = 0.299 * dc3Arr[0] + 0.587 * dc3Arr[1] + 0.114 * dc3Arr[2];
  const c3Lum = 0.299 * sols4[0][3] + 0.587 * sols4[1][3] + 0.114 * sols4[2][3];
  const maxDc3 = Math.max(dc3Arr[0], dc3Arr[1], dc3Arr[2]);
  const clampPositiveDome = useNNLS && (dc3Lum > 2.0 || (maxDc3 > 6.0 && c3Lum > 0.0));

  let sse = 0;
  let stepC2 = 0;
  for (let c = 0; c < 3; c++) {
    const cOff = c * nSm;
    let sol = sols4[c];
    if (clampPositiveDome && sol[3] < 0 && sols3[c]) {
      sol = [sols3[c][0], sols3[c][1], sols3[c][2], 0.0];
    }
    const dc = sol[0] - sol[1];
    stepC2 += dc * dc;
    for (let k = 0; k < nSm; k++) {
      const pred =
        sol[0] * B_all[b0 + k] +
        sol[1] * B_all[b0 + nSm + k] +
        sol[2] * B_all[b0 + 2 * nSm + k] +
        sol[3] * B_all[b0 + 3 * nSm + k];
      const e = I[cOff + k] - pred;
      sse += clipW[k] * e * e;
    }
  }
  return { sse, stepC: Math.sqrt(stepC2 / 3.0), chrDomeTerm: 0.0 };
}

function searchRayOnTable(ray, table, search, dRho, useNNLS) {
  const { nR } = table;
  const evalIr = ray.clipW
    ? (ir) => evalOneIndexWeightedNNLS(ray.I, ray.clipW, table, ir, useNNLS)
    : (ir) => evalOneIndexFastNNLS(ray.I, ray.normI2, table, ir, useNNLS);

  const stride = 4;
  const cIdx = [];
  const cVal = [];
  for (let ir = 0; ir < nR; ir += stride) {
    cIdx.push(ir);
    cVal.push(evalIr(ir).sse);
  }
  if (cIdx[cIdx.length - 1] !== nR - 1) {
    cIdx.push(nR - 1);
    cVal.push(evalIr(nR - 1).sse);
  }

  let iBest1 = 0, vBest1 = Infinity;
  let iBest2 = -1, vBest2 = Infinity;
  for (let m = 0; m < cIdx.length; m++) {
    if (cVal[m] < vBest1) {
      iBest2 = iBest1; vBest2 = vBest1;
      iBest1 = cIdx[m]; vBest1 = cVal[m];
    } else if (cVal[m] < vBest2 && Math.abs(cIdx[m] - iBest1) > stride) {
      iBest2 = cIdx[m]; vBest2 = cVal[m];
    }
  }

  const centers = iBest2 >= 0 ? [iBest1, iBest2] : [iBest1];
  const evalMap = new Map();
  const getEv = (ir) => {
    let e = evalMap.get(ir);
    if (!e) {
      e = evalIr(ir);
      evalMap.set(ir, e);
    }
    return e;
  };

  let best = null;
  for (const ctr of centers) {
    const lo = Math.max(1, ctr - stride);
    const hi = Math.min(nR - 2, ctr + stride);
    for (let ir = lo - 1; ir <= hi + 1; ir++) getEv(ir);
    for (let ir = lo; ir <= hi; ir++) {
      const e0 = getEv(ir).sse;
      const em = getEv(ir - 1).sse;
      const ep = getEv(ir + 1).sse;
      if (!(e0 <= em && e0 <= ep)) continue;
      if (!best || e0 < best.sse) {
        const den = em - 2 * e0 + ep;
        const off = den > 1e-12 ? Math.max(-0.5, Math.min(0.5, (0.5 * (em - ep)) / den)) : 0;
        best = {
          rho: ray.r0 - search + (ir + off) * dRho,
          sse: e0,
          stepC: getEv(ir).stepC,
          chrDomeTerm: getEv(ir).chrDomeTerm || 0.0,
        };
      }
    }
  }
  return best;
}

/**
 * Physical QR-NNLS sub-pixel silhouette refinement (`refineRimEdgeModel`):
 *   - Exact `t = z - y^2` quadrature LUT + `c_dome >= 0` KKT convexity enforcement,
 *   - Un-gated DoG USM halo strength estimation,
 *   - Analytical 2D transverse-Gaussian mean-curvature PSF radius correction `+0.55 * max(0, sg^2 - 1.15^2) / rho`.
 */
export function refineRimEdgeModel(imgData, center, rimPts, opts = {}) {
  opts = opts || {};
  if (
    !validImgData(imgData) ||
    !Array.isArray(center) ||
    !Number.isFinite(center[0] + center[1]) ||
    !Array.isArray(rimPts) ||
    !rimPts.length
  ) {
    return { rimPts: [], rimW: [], fits: [], medianStepC: 0, kUsm: 0 };
  }
  const { data, width: W, height: H } = imgData;
  const linearize = opts.linearize ?? "none";
  const lut = linearize === "srgb" ? LUT_SRGB_TO_LIN : LUT_IDENTITY;
  const isLin = linearize !== "none";
  const clipMask = opts.clipMask !== false;
  const lockSigma = opts.lockSigma !== false;
  const useNNLS = opts.useNNLS !== false;
  const curvaturePsfCorr = opts.curvaturePsfCorr !== false;
  const chromaDomePsfCorr = opts.chromaDomePsfCorr === true;
  const haloMode = opts.haloMode ?? "none";

  const half = clamp(Math.round((Number(opts.halfWin) || 6.0) * 4) / 4, 2.0, 16.0);
  const ds = 0.5;
  const nSm = Math.round((2 * half) / ds) + 1;
  const sigmas = Array.isArray(opts.sigmas) && opts.sigmas.length ? opts.sigmas : [0.5, 0.75, 1.05, 1.45, 1.9];
  const search = clamp(Math.round((Number(opts.search) || 3.0) * 10) / 10, 0.5, 12.0);
  const dRho = 0.1;

  const rawRays = [];
  const rawMax = new Uint8Array(nSm);
  const rawMin = new Uint8Array(nSm);
  const rawLuma = new Float64Array(nSm);
  const rawSpread = new Float64Array(nSm);

  for (const p of rimPts) {
    if (!p || !Number.isFinite(p[0]) || !Number.isFinite(p[1])) continue;
    const dx = p[0] - center[0];
    const dy = p[1] - center[1];
    const r0 = Math.hypot(dx, dy);
    if (!(r0 > 4)) continue;
    const ux = dx / r0;
    const uy = dy / r0;
    let ok = true;
    let rayPeakU8 = 0;
    let hasWhiteClip = false;
    let hasZeroClip = false;
    let nWhiteClipIn = 0;
    const midK = Math.floor(nSm * 0.5) + 1;
    const I = new Float64Array(nSm * 3);

    for (let k = 0; k < nSm; k++) {
      const s = r0 - half + k * ds;
      const x = center[0] + s * ux;
      const y = center[1] + s * uy;
      const x0 = Math.floor(x);
      const y0 = Math.floor(y);
      if (x0 < 0 || y0 < 0 || x0 >= W - 1 || y0 >= H - 1) {
        ok = false;
        break;
      }
      const fx = x - x0;
      const fy = y - y0;
      const p00 = (y0 * W + x0) * 4;
      const p10 = p00 + 4;
      const p01 = p00 + W * 4;
      const p11 = p01 + 4;
      let kMax = 0;
      let kMin = 255;
      let sR8 = 0;
      let sG8 = 0;
      let sB8 = 0;
      for (let c = 0; c < 3; c++) {
        const v00 = data[p00 + c];
        const v10 = data[p10 + c];
        const v01 = data[p01 + c];
        const v11 = data[p11 + c];
        const mx = Math.max(v00, v10, v01, v11);
        const mn = Math.min(v00, v10, v01, v11);
        if (mx > kMax) kMax = mx;
        if (mn < kMin) kMin = mn;
        const v8 = (1 - fx) * ((1 - fy) * v00 + fy * v01) + fx * ((1 - fy) * v10 + fy * v11);
        if (c === 0) sR8 = v8;
        else if (c === 1) sG8 = v8;
        else sB8 = v8;
        I[c * nSm + k] =
          (1 - fx) * ((1 - fy) * lut[v00] + fy * lut[v01]) +
          fx * ((1 - fy) * lut[v10] + fy * lut[v11]);
      }
      rawMax[k] = kMax;
      rawMin[k] = kMin;
      rawLuma[k] = 0.299 * sR8 + 0.587 * sG8 + 0.114 * sB8;
      rawSpread[k] = Math.max(sR8, sG8, sB8) - Math.min(sR8, sG8, sB8);
      if (kMax > rayPeakU8) rayPeakU8 = kMax;
      if (kMax >= 253) hasWhiteClip = true;
      if (kMin === 0) hasZeroClip = true;
      if (k <= midK) {
        const lumaK = 0.299 * I[k] + 0.587 * I[nSm + k] + 0.114 * I[2 * nSm + k];
        if (kMax >= 253 && lumaK >= (isLin ? 210.0 : 235.0)) nWhiteClipIn++;
      }
    }
    if (!ok) continue;

    let normI2 = 0;
    for (let i = 0; i < I.length; i++) normI2 += I[i] * I[i];

    let useClip = null;
    if (clipMask && (hasWhiteClip || (hasZeroClip && rayPeakU8 > 85))) {
      const cw = new Float64Array(nSm);
      let nClip = 0;
      for (let k = 0; k < nSm; k++) {
        const isClipped = rawMax[k] >= 253 || (rayPeakU8 > 85 && rawMin[k] === 0);
        cw[k] = isClipped ? 0.1 : 1.0;
        if (isClipped) nClip++;
      }
      if (nClip > 0 && nClip < nSm * 0.45) useClip = cw;
    }
    // Detect gain-scaled / YUV-limited sensor-clipped highlight plateaus (e.g. clipped 255 scaled into [218..252]
    // with flat radial slope and near-zero chroma spread), independent of whether linearize="srgb" is active.
    let plateauClipFrac = 0.0;
    if (nSm >= 15) {
      const kOutP = Math.min(nSm - 2, midK + 5);
      const lOutP = rawLuma[kOutP];
      const minFlatSteps = Math.max(3, Math.min(4, Math.round(0.14 * r0)));
      let flatRun = 0;
      let maxFlatRun = 0;
      let nPlat = 0;
      let prevLP = -999;
      for (let k = 1; k <= midK; k++) {
        const lP = rawLuma[k];
        if (lP >= 218.0 && rawSpread[k] <= 6.0 && lP - lOutP >= 22.0) {
          nPlat++;
          if (Math.abs(lP - prevLP) <= 1.25) {
            flatRun++;
            if (flatRun > maxFlatRun) maxFlatRun = flatRun;
          } else {
            flatRun = 1;
          }
          prevLP = lP;
        } else {
          flatRun = 0;
          prevLP = -999;
        }
      }
      if (maxFlatRun >= minFlatSteps) {
        plateauClipFrac = nPlat / Math.max(1, midK + 1);
      }
    }
    const whiteClipInFrac = Math.max(nWhiteClipIn / Math.max(1, midK + 1), plateauClipFrac);
    rawRays.push({ r0, ux, uy, ang: Math.atan2(uy, ux), I, normI2, clipW: useClip, whiteClipInFrac });
  }
  if (!rawRays.length) return { rimPts: [], rimW: [], fits: [], medianStepC: 0, kUsm: 0 };

  const fitOneRay = (ray, sgList, kUsm, rUsm) => {
    let best = null;
    for (const sg of sgList) {
      const table = getOrderedBasisTable(half, ds, search, dRho, sg, kUsm, rUsm);
      const b = searchRayOnTable(ray, table, search, dRho, useNNLS);
      if (b && (!best || b.sse < best.sse)) {
        best = { rho: b.rho, sse: b.sse, sigma: sg, stepC: b.stepC, chrDomeTerm: b.chrDomeTerm || 0.0 };
      }
    }
    return best;
  };

  let chosenK = Number.isFinite(opts.fixedKUsm) ? opts.fixedKUsm : 0.0;
  const rUsm = opts.rUsm ?? 1.5;
  if (!Number.isFinite(opts.fixedKUsm) && haloMode === "dog_global") {
    const stride = Math.max(1, Math.floor(rawRays.length / 18));
    const subRays = [];
    let brightEdgeCnt = 0;
    let moatRingCnt = 0;
    for (let i = 0; i < rawRays.length; i += stride) {
      const deg = ((rawRays[i].ang * RAD_TO_DEG) + 360.0) % 360.0;
      if (deg >= 242 && deg <= 298) continue;
      const ray = rawRays[i];
      subRays.push(ray);
      const gOff = nSm;
      const gIn = 0.5 * (ray.I[gOff + 1] + ray.I[gOff + 2]);
      const gOut = 0.5 * (ray.I[gOff + nSm - 3] + ray.I[gOff + nSm - 2]);
      if (gIn - gOut > (isLin ? 8.0 : 14.0)) {
        brightEdgeCnt++;
        let gMax = -Infinity;
        let gMin = Infinity;
        for (let k = 2; k <= nSm - 3; k++) {
          const v = ray.I[gOff + k];
          if (v > gMax) gMax = v;
          if (v < gMin) gMin = v;
        }
        const thrMoat = isLin ? 1.8 : 2.8;
        if (gMax - gIn > thrMoat && gOut - gMin > thrMoat) moatRingCnt++;
      }
    }

    if (brightEdgeCnt >= 5 && moatRingCnt >= Math.ceil(0.30 * brightEdgeCnt)) {
      const kCands = opts.kUsmGrid ?? [0.0, 0.7, 1.35];
      const usmScale = Math.max(1.0, rUsm / 1.5);
      const probeSigmas = sigmas.filter((s) => s >= 0.70 && s <= 1.6 * usmScale);
      const useProbeSigmas = probeSigmas.length ? probeSigmas : sigmas.filter((s) => s <= 2.0 * usmScale);
      let bestKScore = Infinity;
      let baseScore = Infinity;
      for (const kc of kCands) {
        let tot = 0;
        let cnt = 0;
        for (const ray of subRays) {
          const b = fitOneRay(ray, useProbeSigmas, kc, rUsm);
          if (b && b.stepC > (isLin ? 1.5 : 4.0)) {
            tot += b.sse / (b.stepC * b.stepC + (isLin ? 4.0 : 25.0));
            cnt++;
          }
        }
        if (cnt < 6) continue;
        const meanNormSse = tot / cnt;
        if (kc === 0.0) baseScore = meanNormSse;
        const penalized = meanNormSse * (1.0 + 0.018 * kc);
        if (penalized < bestKScore) {
          bestKScore = penalized;
          chosenK = kc;
        }
      }
      if (chosenK > 0 && bestKScore > baseScore * 0.975) chosenK = 0.0;
    }
  }

  const pass1 = rawRays.map((ray) => fitOneRay(ray, sigmas, chosenK, rUsm));

  let finalFits = pass1;
  if (lockSigma && sigmas.length >= 3 && rawRays.length >= 24) {
    const cMin = isLin ? 1.5 : 4.0;
    const validIdx = [];
    for (let i = 0; i < rawRays.length; i++) {
      if (pass1[i] && pass1[i].stepC >= cMin) validIdx.push(i);
    }
    if (validIdx.length >= 16) {
      const A3 = new Array(9).fill(0);
      const b3 = [0, 0, 0];
      const wArr = validIdx.map((i) => Math.min(4.0, pass1[i].stepC / cMin));
      let coef3 = [Math.log(sigmas[Math.floor(sigmas.length / 2)]), 0, 0];
      for (let it = 0; it < 2; it++) {
        A3.fill(0);
        b3[0] = b3[1] = b3[2] = 0;
        for (let m = 0; m < validIdx.length; m++) {
          const i = validIdx[m];
          const w = wArr[m];
          const th2 = 2 * rawRays[i].ang;
          const f = [1.0, Math.cos(th2), Math.sin(th2)];
          const y = Math.log(pass1[i].sigma);
          for (let r = 0; r < 3; r++) {
            b3[r] += w * f[r] * y;
            for (let c = 0; c < 3; c++) A3[r * 3 + c] += w * f[r] * f[c];
          }
        }
        A3[4] += 2.0;
        A3[8] += 2.0;
        const sol = solveDense(A3, b3, 3);
        if (!sol) break;
        coef3 = sol;
        for (let m = 0; m < validIdx.length; m++) {
          const i = validIdx[m];
          const th2 = 2 * rawRays[i].ang;
          const pred = coef3[0] + coef3[1] * Math.cos(th2) + coef3[2] * Math.sin(th2);
          const e = Math.abs(Math.log(pass1[i].sigma) - pred);
          wArr[m] = Math.min(4.0, pass1[i].stepC / cMin) / (1.0 + (e / 0.35) ** 2);
        }
      }
      finalFits = rawRays.map((ray, i) => {
        const th2 = 2 * ray.ang;
        const sgPred = Math.exp(coef3[0] + coef3[1] * Math.cos(th2) + coef3[2] * Math.sin(th2));
        const ranked = sigmas
          .map((s) => ({ s, d: Math.abs(Math.log(s / sgPred)) }))
          .sort((a, b) => a.d - b.d);
        const allowed = ranked.slice(0, 2).map((x) => x.s);
        if (pass1[i] && allowed.includes(pass1[i].sigma)) return pass1[i];
        return fitOneRay(ray, allowed, chosenK, rUsm) || pass1[i];
      });
    }
  }

  const out = [];
  const wOut = [];
  const fits = [];
  const cScale = isLin ? 3.5 : 8.0;
  for (let i = 0; i < rawRays.length; i++) {
    const best = finalFits[i];
    if (!best) continue;
    const ray = rawRays[i];
    let rhoUse = best.rho;
    if (curvaturePsfCorr && best.sigma > 1.15) {
      const excVar = Math.max(0.0, best.sigma * best.sigma - 1.15 * 1.15);
      rhoUse += (0.55 * excVar) / Math.max(best.rho, 14.0);
    }
    // Compensate 4:2:0 2x2 chroma-subsampling inward shift on opposing-color / concave-Cb sphere domes
    if (chromaDomePsfCorr && !isLin && best.chrDomeTerm) {
      const cdMag = Math.max(0.0, Math.abs(best.chrDomeTerm) - 0.020);
      if (cdMag > 0.0) {
        const cdEff = best.chrDomeTerm < 0 ? -cdMag : cdMag;
        rhoUse += clamp(-0.75 * cdEff, -0.12, 0.24);
      }
    }
    const rms = Math.sqrt(best.sse / (3 * nSm));
    const cFactor = best.stepC / (best.stepC + cScale);
    const rmsRel = rms / Math.max(best.stepC, cScale * 0.35);
    // Physical sensor white-clipping bloom guard: when the inner limb saturates in luminance (raw clip or
    // gain-scaled flat highlight plateau over >25% of the inner ray), the truncated upper plateau shifts the
    // 50% edge outward by +0.4..0.8 px; gently down-weight bloomed rays relative to unclipped rays.
    const satW = ray.whiteClipInFrac > 0.25 ? 1.0 / (1.0 + 3.5 * ray.whiteClipInFrac) : 1.0;
    const wt = Math.max(0.05, (cFactor * satW) / (1.0 + 3.0 * rmsRel));
    out.push([center[0] + rhoUse * ray.ux, center[1] + rhoUse * ray.uy]);
    wOut.push(wt);
    fits.push({ ...best, rho: rhoUse, whiteClipInFrac: ray.whiteClipInFrac });
  }
  const sc = fits.map((x) => x.stepC || 0).sort((a, b) => a - b);
  const medianStepC = sc.length ? sc[Math.floor(sc.length * 0.5)] : 0;
  return { rimPts: out, rimW: wOut, fits, medianStepC, kUsm: chosenK };
}

// ============================================================================
// 4. POPULATION FOREHEAD-CONTACT -> ENTRANCE-PUPIL DEPTH TABLE & YAW PROJECTION
// ============================================================================

/**
 * Population forehead-contact -> ENTRANCE-pupil depth table (mm, head frame), built from 400 random GNM v4
 * identities by `third_eye_bench/build_dz_table.py` with Gullstrand #1 `EP_OFFSET = 3.0537 mm`.
 */
export const FOREHEAD_DZ_TABLE = Object.freeze({
  h0: 0.0, dh: 2.5, x0: -20.0, dx: 5.0, nh: 29, nx: 9,
  mean: [
    [2.11, 2.80, 6.92, 11.30, 12.34, 11.34, 7.08, 2.81, 2.11],
    [3.56, 4.36, 7.61, 10.86, 11.73, 10.88, 7.71, 4.37, 3.55],
    [5.02, 6.29, 8.64, 10.91, 11.62, 10.93, 8.71, 6.30, 5.01],
    [6.66, 8.20, 9.86, 11.28, 11.88, 11.29, 9.91, 8.28, 6.72],
    [8.31, 9.80, 10.89, 11.76, 12.20, 11.76, 10.95, 9.90, 8.38],
    [9.82, 11.02, 11.70, 12.21, 12.50, 12.21, 11.74, 11.06, 9.87],
    [10.88, 11.80, 12.26, 12.56, 12.77, 12.56, 12.30, 11.85, 10.92],
    [11.44, 12.23, 12.58, 12.76, 12.91, 12.77, 12.60, 12.27, 11.48],
    [11.60, 12.37, 12.69, 12.82, 12.91, 12.83, 12.71, 12.39, 11.63],
    [11.40, 12.26, 12.60, 12.66, 12.72, 12.67, 12.58, 12.27, 11.40],
    [10.99, 11.91, 12.29, 12.37, 12.36, 12.35, 12.28, 11.88, 10.97],
    [10.38, 11.37, 11.80, 11.86, 11.88, 11.88, 11.77, 11.37, 10.31],
    [9.60, 10.66, 11.13, 11.21, 11.20, 11.21, 11.09, 10.63, 9.58],
    [8.67, 9.70, 10.30, 10.46, 10.48, 10.50, 10.25, 9.65, 8.61],
    [7.76, 8.78, 9.53, 9.68, 9.64, 9.74, 9.49, 8.71, 7.70],
    [6.83, 7.93, 8.51, 8.85, 8.88, 8.83, 8.47, 7.80, 6.77],
    [5.82, 6.77, 7.66, 8.01, 8.09, 7.97, 7.62, 6.78, 5.66],
    [5.06, 6.16, 6.81, 7.24, 7.26, 7.19, 6.83, 6.00, 4.96],
    [4.10, 5.04, 5.90, 6.46, 6.47, 6.41, 5.91, 5.06, 4.02],
    [3.25, 4.43, 5.10, 5.52, 5.59, 5.53, 5.03, 4.30, 3.09],
    [2.16, 3.48, 4.17, 4.67, 4.74, 4.69, 4.19, 3.30, 2.06],
    [0.90, 2.26, 3.23, 3.70, 3.76, 3.71, 3.13, 2.31, 0.79],
    [-0.01, 1.30, 1.80, 2.45, 2.53, 2.43, 1.84, 1.13, -0.27],
    [-1.64, -0.01, 0.83, 1.60, 1.71, 1.51, 0.77, 0.01, -1.80],
    [-3.16, -1.84, -0.90, -0.09, -0.01, -0.15, -0.97, -1.80, -3.28],
    [-4.50, -3.00, -2.17, -1.52, -1.39, -1.58, -2.31, -3.02, -4.56],
    [-6.42, -4.92, -4.09, -3.03, -2.95, -3.08, -4.30, -5.10, -6.46],
    [-8.31, -7.00, -5.78, -5.03, -4.86, -5.15, -5.97, -6.94, -8.36],
    [-10.39, -8.79, -7.80, -6.66, -6.60, -6.73, -7.94, -8.86, -10.57],
  ],
});

/** Bilinear lookup of the population contact->entrance-pupil depth at (hMm, xMm), clamped to the table. */
export function foreheadDzAt(hMm, xMm = 0.0, table = FOREHEAD_DZ_TABLE) {
  const T = table || FOREHEAD_DZ_TABLE;
  const fi = Math.max(0, Math.min(T.nh - 1.0001, (hMm - T.h0) / T.dh));
  const fj = Math.max(0, Math.min(T.nx - 1.0001, (xMm - T.x0) / T.dx));
  const i = Math.floor(fi);
  const j = Math.floor(fj);
  const a = fi - i;
  const b = fj - j;
  const M = T.mean;
  return (1 - a) * ((1 - b) * M[i][j] + b * M[i][j + 1]) + a * ((1 - b) * M[i + 1][j] + b * M[i + 1][j + 1]);
}

/**
 * Contact-anchored brow->entrance-pupil depth in CAMERA z with 3D pitch & yaw compensation.
 * Sign convention:
 *   - `pupilA` = OS (subject Left eye, `+X_cam`), `pupilB` = OD (subject Right eye, `-X_cam`)
 *   - `pitchRad > 0` when head pitches down (forehead moves closer to camera)
 *   - `opts.yawRad > 0` when nose shifts toward `+X_cam` (subject Left side swings away from camera)
 */
export function contactAnchoredBrowDz(pose, pupilA, pupilB, cam, pitchRad = 0.0, opts = {}) {
  opts = opts || {};
  if (!pose || !Array.isArray(pose.contactMm) || !pupilA || !pupilB || !validCam(cam, 10.0)) return null;
  const P = pose.contactMm;
  if (!Number.isFinite(P[0] + P[1] + P[2]) || !(P[2] > 80)) return null;
  if (!Number.isFinite(pupilA[0] + pupilA[1] + pupilB[0] + pupilB[1])) return null;
  const ex = pupilA[0] - pupilB[0];
  const ey = pupilA[1] - pupilB[1];
  const en = Math.hypot(ex, ey);
  if (!(en > 6)) return null;

  let ux = -ey / en;
  let uy = ex / en;
  if (uy > 0) {
    ux = -ux;
    uy = -uy;
  }
  const lx = ex / en;
  const ly = ey / en;
  const [xuA, yuA] = undistortNorm(cam, pupilA[0], pupilA[1]);
  const [xuB, yuB] = undistortNorm(cam, pupilB[0], pupilB[1]);
  const xBarN = 0.5 * (xuA + xuB);
  const yBarN = 0.5 * (yuA + yuB);

  const cp = Math.cos(Number(pitchRad) || 0.0);
  const sp = Math.sin(Number(pitchRad) || 0.0);
  const yawRad = Number(opts.yawRad) || 0.0;
  const cyaw = Math.cos(yawRad);
  const syaw = Math.sin(yawRad);
  // Orient syaw along (pupilA - pupilB) so swapping pupilA/pupilB never flips the lateral yaw sign
  const sgnL = lx >= 0 ? 1.0 : -1.0;
  const syawOriented = syaw * sgnL;

  let dzHead = opts.dzInit ?? 8.8;
  let dzCam = dzHead * cp * cyaw;
  let h = 0;
  let x = 0;
  for (let it = 0; it < 4; it++) {
    const zEye = P[2] + dzCam;
    const Ex = xBarN * zEye;
    const Ey = yBarN * zEye;
    const Ox = P[0] - Ex;
    const Oy = P[1] - Ey;
    const oVert = Ox * ux + Oy * uy;
    const oHoriz = Ox * lx + Oy * ly;
    h = (oVert + dzHead * sp) / Math.max(cp, 0.5);
    const fwdProj = dzHead * cp + h * sp;
    x = (oHoriz - fwdProj * syawOriented) / Math.max(cyaw, 0.5);
    dzHead = foreheadDzAt(h, x, opts.table);
    dzCam = (dzHead * cp + h * sp) * cyaw - x * syawOriented;
  }
  return { dzCam: Math.max(-6.0, Math.min(27.0, dzCam)), dzHead, hMm: h, xMm: x };
}

// ============================================================================
// 5. POSE SOLVERS (`solveThirdEyePose` & GUARD-WEIGHTED `solveThirdEyePoseExactV23`)
// ============================================================================

export function solveThirdEyePose(obs, cam, opts = {}) {
  opts = opts || {};
  const G = { ...THIRD_EYE_GEOM, ...(opts.geom || {}) };
  const R = G.R;
  const rim = obs && Array.isArray(obs.rimPts) ? obs.rimPts : [];
  if (rim.length < 12 || !validCam(cam, 50.0)) return null;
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
  const rimW = rim.map((_, i) => (obs.rimW ? Math.max(0.02, Number(obs.rimW[i]) || 0) : 1.0));
  const ringPtsIdeal = hasDistortion(cam) ? ringPts.map((pt) => undistortPixel(cam, pt[0], pt[1])) : ringPts;
  const ringW = ringPts.map((_, i) => (obs.ringW ? Math.max(0.05, Number(obs.ringW[i]) || 0) : 1.0));
  const dotIdeal = hasDot ? undistortPixel(cam, obs.dot.x, obs.dot.y) : null;
  const camPinhole = { f: cam.f, fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy };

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

  const nP = 6;
  let p = [C0[0], C0[1], C0[2], 0, 0, 0];
  const rimScaleW = rim.length ? 1.0 / Math.sqrt(rim.length / 48.0) : 1.0;

  const residuals = (pp, robustW) => {
    const C = [pp[0], pp[1], pp[2]];
    const n = axisOf(pp[3], pp[4]);
    const delta = useDelta ? pp[5] : 0.0;
    const out = [];
    for (let i = 0; i < rim.length; i++) {
      const r = (rimResidualPx(camPinhole, C, R, rimRays[i]) + delta) / sRim;
      out.push(r * Math.sqrt(rimW[i]) * rimScaleW * (robustW ? robustW[out.length] : 1.0));
    }
    if (ringPtsIdeal.length) {
      const P = [C[0] + G.ringD * n[0], C[1] + G.ringD * n[1], C[2] + G.ringD * n[2]];
      const Q = circleImageConic(camPinhole, P, n, G.ringRho);
      const ringScaleW = 1.0 / Math.sqrt(ringPtsIdeal.length / 48.0);
      for (let i = 0; i < ringPtsIdeal.length; i++) {
        const r = Q ? conicSampsonPx(Q, ringPtsIdeal[i][0], ringPtsIdeal[i][1]) / sRing : 50.0;
        out.push(r * Math.sqrt(ringW[i]) * ringScaleW * (robustW ? robustW[out.length] : 1.0));
      }
    }
    if (hasDot) {
      const Pd = [C[0] + G.dotR * n[0], C[1] + G.dotR * n[1], C[2] + G.dotR * n[2]];
      const pr = projectPoint(camPinhole, Pd);
      out.push(((pr[0] - dotIdeal[0]) / sDot) * (robustW ? robustW[out.length] : 1.0));
      out.push(((pr[1] - dotIdeal[1]) / sDot) * (robustW ? robustW[out.length] : 1.0));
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
  let rimSq = 0;
  let robSq = 0;
  let robW = 0;
  let octMask = 0;
  const cProj = projectPoint(cam, C);
  for (let i = 0; i < rim.length; i++) {
    const r = rimResidualPx(camPinhole, C, R, rimRays[i]) + (useDelta ? p[5] : 0);
    rimSq += r * r;
    const isGuarded = rimW[i] < 0.045;
    const rw = (isGuarded ? 0.02 : 1.0) * (robustW && i < robustW.length ? robustW[i] : 1.0);
    robSq += rw * r * r;
    robW += rw;
    if (rw > 0.25 && cProj && !isGuarded) {
      const ang = (Math.atan2(rim[i][1] - cProj[1], rim[i][0] - cProj[0]) + TWO_PI) % TWO_PI;
      octMask |= 1 << Math.min(7, Math.floor((ang / TWO_PI) * 8));
    }
  }
  let octCount = 0;
  for (let b = 0; b < 8; b++) if (octMask & (1 << b)) octCount++;
  let ringSq = 0;
  if (ringPtsIdeal.length) {
    const P = [C[0] + G.ringD * n[0], C[1] + G.ringD * n[1], C[2] + G.ringD * n[2]];
    const Q = circleImageConic(camPinhole, P, n, G.ringRho);
    for (const q of ringPtsIdeal) {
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
    ringRmsPx: ringPtsIdeal.length ? Math.sqrt(ringSq / ringPtsIdeal.length) : null,
    usedRing: ringPtsIdeal.length > 0,
    usedDot: !!hasDot,
    nRim: rim.length,
    nRing: ringPtsIdeal.length,
  };
}

function solveThirdEyePoseExactV23(obs, cam, opts = {}) {
  opts = opts || {};
  const G = { ...THIRD_EYE_GEOM, ...(opts.geom || {}) };
  const R = G.R;
  const rim = obs && Array.isArray(obs.rimPts) ? obs.rimPts : [];
  if (rim.length < 12 || !validCam(cam, 50.0)) return null;
  const cone = fitSphereConeLinear(rim, cam, R, obs.rimW || null);
  if (!cone) return null;

  const hasDot = opts.useDot !== false && obs.dot && Number.isFinite(obs.dot.x) && Number.isFinite(obs.dot.y);
  const sRim = opts.sigmaRim ?? 0.30;
  const sDot = opts.sigmaDot ?? 0.60;

  const rimRays = rim.map((p) => pixelRay(cam, p[0], p[1]));
  const rimW = rim.map((_, i) => (obs.rimW ? Math.max(0.001, Number(obs.rimW[i]) || 0) : 1.0));
  const dotIdeal = hasDot ? undistortPixel(cam, obs.dot.x, obs.dot.y) : null;
  const camPinhole = { f: cam.f, fx: cam.fx, fy: cam.fy, cx: cam.cx, cy: cam.cy };

  let C0 = cone.C.slice();
  let n0 = unit3([-C0[0], -C0[1], -C0[2]]);
  if (hasDot) {
    const ud = pixelRay(cam, obs.dot.x, obs.dot.y);
    const Pf = raySphereFront(ud, C0, R);
    const nd = unit3([Pf[0] - C0[0], Pf[1] - C0[1], Pf[2] - C0[2]]);
    if (dot3(nd, n0) > Math.cos(45 / DEG)) n0 = nd;
  }
  const [t1, t2] = tangentBasis(n0);
  const axisOf = (a, b) =>
    unit3([n0[0] + a * t1[0] + b * t2[0], n0[1] + a * t1[1] + b * t2[1], n0[2] + a * t1[2] + b * t2[2]]);

  const nP = hasDot ? 5 : 3;
  let p = hasDot ? [C0[0], C0[1], C0[2], 0, 0] : [C0[0], C0[1], C0[2]];
  const rimScaleW = rim.length ? 1.0 / Math.sqrt(rim.length / 48.0) : 1.0;

  const residuals = (pp, robustW) => {
    const C = [pp[0], pp[1], pp[2]];
    const out = new Float64Array(rim.length + (hasDot ? 2 : 0));
    for (let i = 0; i < rim.length; i++) {
      const r = rimResidualPx(camPinhole, C, R, rimRays[i]) / sRim;
      out[i] = r * Math.sqrt(rimW[i]) * rimScaleW * (robustW ? robustW[i] : 1.0);
    }
    if (hasDot) {
      const n = axisOf(pp[3], pp[4]);
      const Pd = [C[0] + G.dotR * n[0], C[1] + G.dotR * n[1], C[2] + G.dotR * n[2]];
      const pr = projectPoint(camPinhole, Pd);
      out[rim.length] = ((pr[0] - dotIdeal[0]) / sDot) * (robustW ? robustW[rim.length] : 1.0);
      out[rim.length + 1] = ((pr[1] - dotIdeal[1]) / sDot) * (robustW ? robustW[rim.length + 1] : 1.0);
    }
    return out;
  };

  const steps = [0.01, 0.01, 0.04, 1e-4, 1e-4];
  let robustW = null;
  let lambda = 1e-3;
  let cur = residuals(p, robustW);
  const sqSum = (arr) => {
    let s = 0;
    for (let i = 0; i < arr.length; i++) s += arr[i] * arr[i];
    return s;
  };
  let cost = sqSum(cur);
  let lastJtJ = null;
  const outerIters = opts.outerIters ?? 4;

  for (let outer = 0; outer < outerIters; outer++) {
    for (let it = 0; it < 28; it++) {
      const m = cur.length;
      const J = new Float64Array(m * nP);
      for (let k = 0; k < nP; k++) {
        const pp = p.slice();
        const pm = p.slice();
        pp[k] += steps[k];
        pm[k] -= steps[k];
        const rp = residuals(pp, robustW);
        const rm = residuals(pm, robustW);
        const inv2h = 0.5 / steps[k];
        for (let i = 0; i < m; i++) J[i * nP + k] = (rp[i] - rm[i]) * inv2h;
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
      lastJtJ = JtJ;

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
        const cn = sqSum(rn);
        if (cn < cost) {
          p = pn;
          cur = rn;
          const rel = (cost - cn) / Math.max(cost, 1e-12);
          cost = cn;
          lambda = Math.max(lambda / 4, 1e-8);
          improved = true;
          if (rel < 1e-11) it = 99;
          break;
        }
        lambda *= 8;
      }
      if (!improved) break;
    }

    const raw = residuals(p, null);
    const absRim = [];
    for (let i = 0; i < rim.length; i++) {
      if (rimW[i] >= 0.045) absRim.push(Math.abs(raw[i]));
    }
    absRim.sort((a, b) => a - b);
    const mad = absRim.length ? Math.max(absRim[Math.floor(absRim.length * 0.5)] * 1.4826, 0.45) : 1.0;
    const c = 4.685 * mad;
    robustW = new Float64Array(raw.length);
    for (let i = 0; i < rim.length; i++) {
      const u = Math.abs(raw[i]) / c;
      robustW[i] = u < 1 ? 1 - u * u : 0.0;
    }
    if (hasDot) {
      for (let i = rim.length; i < raw.length; i++) {
        const ar = Math.abs(raw[i]);
        robustW[i] = ar <= 3.0 ? 1.0 : Math.sqrt(3.0 / ar);
      }
    }
    cur = residuals(p, robustW);
    cost = sqSum(cur);
  }

  const C = [p[0], p[1], p[2]];
  const n = hasDot ? axisOf(p[3], p[4]) : unit3([-C[0], -C[1], -C[2]]);
  const D = norm3(C);
  const toCam = unit3([-C[0], -C[1], -C[2]]);
  const tiltDeg = Math.acos(Math.max(-1, Math.min(1, dot3(n, toCam)))) * DEG;
  const contact = [C[0] - G.baseOffset * n[0], C[1] - G.baseOffset * n[1], C[2] - G.baseOffset * n[2]];

  const ch = [C[0] / D, C[1] / D, C[2] / D];
  const [ce1, ce2] = tangentBasis(ch);
  let rimSq = 0;
  let robSq = 0;
  let robW = 0;
  let octMask = 0;
  const octRes = [[], [], [], [], [], [], [], []];
  const binN = 36;
  const binRes = new Float64Array(binN);
  const binW = new Float64Array(binN);

  let nonGuardN = 0;
  for (let i = 0; i < rim.length; i++) {
    const r = rimResidualPx(camPinhole, C, R, rimRays[i]);
    rimSq += r * r;
    const tkw = robustW && i < robustW.length ? robustW[i] * robustW[i] : 1.0;
    const isGuarded = rimW[i] < 0.045;
    if (!isGuarded) nonGuardN++;
    const effW = (isGuarded ? 0.02 : 1.0) * tkw;
    robSq += effW * r * r;
    robW += effW;
    if (tkw > 0.15 && !isGuarded) {
      const u = rimRays[i];
      const phiAng = (Math.atan2(dot3(u, ce2), dot3(u, ce1)) + TWO_PI) % TWO_PI;
      const oct = Math.min(7, Math.floor((phiAng / TWO_PI) * 8));
      octMask |= 1 << oct;
      octRes[oct].push(r);
      const b = Math.min(binN - 1, Math.floor((phiAng / TWO_PI) * binN));
      binRes[b] += effW * r;
      binW[b] += effW;
    }
  }
  let octCount = 0;
  for (let b = 0; b < 8; b++) if (octMask & (1 << b)) octCount++;
  const robustRimRmsPx = Math.sqrt(robSq / Math.max(robW, 1e-6));
  const inlierFrac = robW / Math.max(nonGuardN, 1);

  const oppDiams = [];
  for (let k = 0; k < 4; k++) {
    if (octRes[k].length >= 2 && octRes[k + 4].length >= 2) {
      oppDiams.push(medianOf(octRes[k]) + medianOf(octRes[k + 4]));
    }
  }
  const coneChordSpreadPx = oppDiams.length >= 2 ? Math.max(...oppDiams) - Math.min(...oppDiams) : 3.0;
  let symSq = 0, symN = 0;
  for (let b = 0; b < binN / 2; b++) {
    const bOpp = b + binN / 2;
    if (binW[b] > 0.15 && binW[bOpp] > 0.15) {
      const diff = 0.5 * (binRes[b] / binW[b] - binRes[bOpp] / binW[bOpp]);
      symSq += diff * diff;
      symN++;
    }
  }
  const coneMidShiftPx = symN >= 6 ? Math.sqrt(symSq / symN) : 2.0;

  let fisherSigmaZMm = null;
  if (lastJtJ) {
    const finv = invertDense(lastJtJ, nP);
    if (finv) {
      const dof = Math.max(1, rim.length - nP);
      const s2 = Math.max(cost / dof, 0.20);
      const gZ = new Float64Array(nP);
      gZ[2] = 1.0;
      if (hasDot) {
        for (const k of [3, 4]) {
          const pp = p.slice();
          const pm = p.slice();
          pp[k] += 1e-4;
          pm[k] -= 1e-4;
          const np = axisOf(pp[3], pp[4]);
          const nm = axisOf(pm[3], pm[4]);
          gZ[k] = (-G.baseOffset * (np[2] - nm[2])) / 2e-4;
        }
      }
      let varZ = 0;
      for (let a = 0; a < nP; a++) {
        for (let b = 0; b < nP; b++) varZ += gZ[a] * finv[a * nP + b] * gZ[b];
      }
      fisherSigmaZMm = Math.sqrt(Math.max(0, s2 * varZ));
    }
  }

  return {
    C,
    n,
    D,
    tiltDeg,
    rimBiasPx: 0.0,
    contactDepthMm: contact[2],
    contactMm: contact,
    coneC: cone.C,
    rimRmsPx: Math.sqrt(rimSq / Math.max(rim.length, 1)),
    robustRimRmsPx,
    octantCov: octCount / 8,
    ringRmsPx: null,
    usedRing: false,
    usedDot: !!hasDot,
    nRim: rim.length,
    nRing: 0,
    coneChordSpreadPx,
    coneMidShiftPx,
    fisherSigmaZMm,
    inlierEffN: robW,
    inlierFrac,
  };
}

// ============================================================================
// 6. CLASSICAL EUCLIDEAN SEEDERS & OUTLIER GATES (CC-1, CC-2, CC-6, CE-1, CE-2, CE-7)
// ============================================================================

function rgbChroma(r, g, b, out) {
  const s = r + g + b + 24.0;
  out[0] = r / s;
  out[1] = g / s;
}

function detectDotSymmetric(imgData, seed, opts = {}) {
  opts = opts || {};
  if (!validImgData(imgData) || !seed || !(seed.r > 8)) return null;
  const { data, width: W, height: H } = imgData;
  const sx = Number(seed.cx);
  const sy = Number(seed.cy);
  const sr = Number(seed.r);
  if (!Number.isFinite(sx + sy + sr)) return null;

  const extraMargin = opts.searchMarginPx ?? 28;
  const rSearch = opts.tight
    ? Math.max(5, sr * 0.56)
    : Math.min(Math.min(W, H) * 0.46, Math.max(sr * 0.65, sr * 0.52 + extraMargin));

  const dr = Math.max(1.4, Math.min(4.8, 0.062 * sr));
  const rAnnIn = 1.85 * dr;
  const rAnnOut = 3.05 * dr;
  const rCurve = 2.25 * dr;
  const pad = Math.ceil(Math.max(rAnnOut, rCurve)) + 1;

  const x0 = Math.max(1, Math.floor(sx - rSearch - pad));
  const x1 = Math.min(W - 2, Math.ceil(sx + rSearch + pad));
  const y0 = Math.max(1, Math.floor(sy - rSearch - pad));
  const y1 = Math.min(H - 2, Math.ceil(sy + rSearch + pad));
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < 2 * pad + 4 || bh < 2 * pad + 4) return null;

  const lum = new Float32Array(bw * bh);
  const rArr = new Float32Array(bw * bh);
  const gArr = new Float32Array(bw * bh);
  const bArr = new Float32Array(bw * bh);
  const lumsIn = [];
  const rSearch2 = rSearch * rSearch;

  for (let y = y0; y <= y1; y++) {
    const dy = y - sy;
    for (let x = x0; x <= x1; x++) {
      const k = (y - y0) * bw + (x - x0);
      const p = (y * W + x) * 4;
      const rr = data[p], gg = data[p + 1], bb = data[p + 2];
      rArr[k] = rr; gArr[k] = gg; bArr[k] = bb;
      const lv = 0.299 * rr + 0.587 * gg + 0.114 * bb;
      lum[k] = lv;
      const dx = x - sx;
      if (dx * dx + dy * dy <= rSearch2) lumsIn.push(lv);
    }
  }
  if (lumsIn.length < 32) return null;
  lumsIn.sort((a, b) => a - b);
  const ballBright = lumsIn[Math.floor(lumsIn.length * 0.85)];
  const brightThresh = lumsIn[Math.floor(lumsIn.length * 0.82)];

  let bR = 0, bG = 0, bB = 0, bN = 0;
  let cBx = 0, cBy = 0;
  for (let y = y0; y <= y1; y += 2) {
    const dy = y - sy;
    for (let x = x0; x <= x1; x += 2) {
      const dx = x - sx;
      if (dx * dx + dy * dy > rSearch2) continue;
      const k = (y - y0) * bw + (x - x0);
      if (lum[k] >= brightThresh) {
        bR += rArr[k]; bG += gArr[k]; bB += bArr[k]; bN++;
        cBx += x; cBy += y;
      }
    }
  }
  const ballCh = [0.33, 0.33];
  if (bN > 0) rgbChroma(bR / bN, bG / bN, bB / bN, ballCh);
  const brightCentroid = bN > 0 ? { x: cBx / bN, y: cBy / bN } : { x: sx, y: sy };

  const discO = [];
  const secO = [[], [], [], [], [], [], [], []];
  const rIn2 = dr * dr;
  const rAIn2 = rAnnIn * rAnnIn;
  const rAOut2 = rAnnOut * rAnnOut;
  for (let oy = -pad; oy <= pad; oy++) {
    for (let ox = -pad; ox <= pad; ox++) {
      const d2 = ox * ox + oy * oy;
      if (d2 <= rIn2) {
        discO.push(oy * bw + ox);
      } else if (d2 >= rAIn2 && d2 <= rAOut2) {
        const ang = (Math.atan2(oy, ox) + TWO_PI) % TWO_PI;
        const sIdx = Math.min(7, Math.floor((ang / TWO_PI) * 8));
        secO[sIdx].push(oy * bw + ox);
      }
    }
  }
  if (!discO.length) return null;
  const activeSecs = secO.filter((s) => s.length > 0);
  if (activeSecs.length < 6) return null;

  const secVals = new Float64Array(activeSecs.length);
  const curveCos = new Float64Array(16);
  const curveSin = new Float64Array(16);
  for (let q = 0; q < 16; q++) {
    const aq = (q / 16) * TWO_PI;
    curveCos[q] = Math.cos(aq);
    curveSin[q] = Math.sin(aq);
  }
  const curveLums = new Float64Array(16);
  const tmpCh = [0, 0];

  const evalDotAt = (lx, ly) => {
    const gx = lx + x0;
    const gy = ly + y0;
    const dx = gx - sx;
    const dy = gy - sy;
    if (dx * dx + dy * dy > rSearch2) return null;
    const k = ly * bw + lx;
    let sd = 0;
    for (let i = 0; i < discO.length; i++) sd += lum[k + discO[i]];
    const mDisc = sd / discO.length;

    let annR = 0, annG = 0, annB = 0, annN = 0;
    for (let s = 0; s < activeSecs.length; s++) {
      const off = activeSecs[s];
      let sum = 0;
      for (let i = 0; i < off.length; i++) {
        const idx = k + off[i];
        sum += lum[idx];
        annR += rArr[idx]; annG += gArr[idx]; annB += bArr[idx];
      }
      secVals[s] = sum / off.length;
      annN += off.length;
    }
    secVals.sort();
    const sMin0 = secVals[0];
    const sMin2 = secVals[1];
    const sMed = secVals[Math.floor(activeSecs.length * 0.5)];
    const medContrast = sMed - mDisc;
    if (!(medContrast > 7.0)) return null;
    // Topological 0D-point isolation: ALL 8 surrounding sectors must be bright (vetoes 1D inked ring arcs!)
    if (sMin0 - mDisc < Math.max(4.0, 0.38 * medContrast)) return null;
    const cSym = 0.55 * (sMin0 - mDisc) + 0.45 * (sMin2 - mDisc);
    if (!(cSym > 5.5)) return null;
    if (sMin2 < 0.42 * ballBright) return null;

    // 16-angle fine continuation check at r = 2.25 * dr: a 1D inked ring enters & exits through at least 2 dark rays,
    // whereas an isolated 0D center dot sits inside open ball surface in all 16 directions.
    for (let q = 0; q < 16; q++) {
      const cxq = Math.round(lx + rCurve * curveCos[q]);
      const cyq = Math.round(ly + rCurve * curveSin[q]);
      curveLums[q] = lum[cyq * bw + cxq];
    }
    curveLums.sort();
    if (curveLums[1] - mDisc < Math.max(4.5, 0.42 * medContrast)) return null;

    rgbChroma(annR / annN, annG / annN, annB / annN, tmpCh);
    const dCh = Math.hypot(tmpCh[0] - ballCh[0], tmpCh[1] - ballCh[1]);
    const chW = Math.exp(-(dCh * dCh) / (2 * 0.036 * 0.036));
    const brW = Math.min(1.15, sMed / Math.max(ballBright, 30.0));
    const distFrac = Math.hypot(dx, dy) / Math.max(sr, 20);
    const proxW = 1.0 / (1.0 + 0.28 * distFrac * distFrac);

    const score = (0.65 * cSym + 0.35 * medContrast) * chW * brW * proxW;
    return { score, cSym, sMed, mDisc, lx, ly };
  };

  const stride = opts.tight ? 1 : 2;
  let best = null;
  for (let ly = pad; ly < bh - pad; ly += stride) {
    for (let lx = pad; lx < bw - pad; lx += stride) {
      const res = evalDotAt(lx, ly);
      if (res && (!best || res.score > best.score)) best = res;
    }
  }
  if (best && stride > 1) {
    const cx0 = best.lx, cy0 = best.ly;
    for (let ly = Math.max(pad, cy0 - 2); ly <= Math.min(bh - pad - 1, cy0 + 2); ly++) {
      for (let lx = Math.max(pad, cx0 - 2); lx <= Math.min(bw - pad - 1, cx0 + 2); lx++) {
        const res = evalDotAt(lx, ly);
        if (res && res.score > best.score) best = res;
      }
    }
  }

  const minContrast = best ? Math.max(10.0, 0.09 * best.sMed) : Infinity;
  if (!best || !(best.cSym >= minContrast)) {
    return { x: brightCentroid.x, y: brightCentroid.y, detected: false, anchorFallback: true, contrast: 0 };
  }

  const localThresh = best.sMed - 0.35 * (best.sMed - best.mDisc);
  const rr = Math.max(2.5, 1.6 * dr);
  let sumW = 0, sumX = 0, sumY = 0, countDark = 0;
  for (let ly = Math.max(0, Math.floor(best.ly - rr)); ly <= Math.min(bh - 1, Math.ceil(best.ly + rr)); ly++) {
    for (let lx = Math.max(0, Math.floor(best.lx - rr)); lx <= Math.min(bw - 1, Math.ceil(best.lx + rr)); lx++) {
      if ((lx - best.lx) ** 2 + (ly - best.ly) ** 2 > rr * rr) continue;
      const v = localThresh - lum[ly * bw + lx];
      if (v > 0) {
        const w = v * v;
        sumW += w;
        sumX += w * (lx + x0);
        sumY += w * (ly + y0);
        countDark++;
      }
    }
  }
  if (countDark < 4 || sumW <= 1e-6) {
    return { x: brightCentroid.x, y: brightCentroid.y, detected: false, anchorFallback: true, contrast: 0 };
  }
  return { x: sumX / sumW, y: sumY / sumW, detected: true, anchorFallback: false, contrast: best.cSym, score: best.score };
}

/**
 * CE-1 `verifyGenuinePoleDot`: verifies that a candidate dark dot `(dx, dy)` inside `(cx, cy, rApp)`
 * is a genuine isotropic center dot rather than an off-center surface scuff (`OOD_8`), inked ring segment,
 * or false dark pixel adjacent to a specular glare highlight.
 */
function verifyGenuinePoleDot(imgData, dx, dy, cx, cy, rApp) {
  const { data, width: W, height: H } = imgData;
  if (Math.hypot(dx - cx, dy - cy) > 0.50 * rApp) return false;
  const lCenter = sampleLumBilin(data, W, H, dx, dy);
  if (lCenter < 0) return false;

  let maxCapLum = lCenter;
  for (let k = 0; k < 16; k++) {
    const a = (k / 16) * TWO_PI;
    for (const f of [0.14, 0.28, 0.40]) {
      const l = sampleLumBilin(data, W, H, cx + f * rApp * Math.cos(a), cy + f * rApp * Math.sin(a));
      if (l > maxCapLum) maxCapLum = l;
    }
  }
  const hasCapGlare = maxCapLum >= 236.0;

  const rAnn = Math.max(3.2, Math.min(10.5, 0.16 * rApp));
  const surr = [];
  for (let s = 0; s < 16; s++) {
    const a = (s / 16) * TWO_PI;
    const l1 = sampleLumBilin(data, W, H, dx + 0.82 * rAnn * Math.cos(a), dy + 0.82 * rAnn * Math.sin(a));
    const l2 = sampleLumBilin(data, W, H, dx + 1.15 * rAnn * Math.cos(a), dy + 1.15 * rAnn * Math.sin(a));
    if (l1 < 0 || l2 < 0) return false;
    surr.push(0.5 * (l1 + l2));
  }
  surr.sort((a, b) => a - b);
  const minSector = surr[0];
  const secondMin = surr[1];
  const medSurr = surr[8];
  const medDiff = medSurr - lCenter;

  // Veto 1D inked ring segments: a ring enters and exits `(dx, dy)` along 2 dark tangent rays (`surr[0]`, `surr[1]`)!
  if (secondMin - lCenter < Math.max(4.0, 0.36 * medDiff)) return false;

  if (hasCapGlare) {
    return minSector - lCenter >= Math.max(6.0, 0.065 * medSurr) && medDiff >= Math.max(14.0, 0.15 * medSurr);
  }
  return minSector - lCenter >= Math.max(3.5, 0.040 * medSurr) && medDiff >= Math.max(7.5, 0.085 * medSurr);
}

function isTabSectorDeg(angDeg, tabLo = 242, tabHi = 298) {
  const a = ((angDeg % 360) + 360) % 360;
  if (tabLo <= tabHi) return a >= tabLo && a <= tabHi;
  return a >= tabLo || a <= tabHi;
}

function localRgbEdgeNormal(data, W, H, x, y) {
  const cpx = new Float64Array(3);
  const cmx = new Float64Array(3);
  const cpy = new Float64Array(3);
  const cmy = new Float64Array(3);
  if (
    !sampleRgbBilinOut(data, W, H, x + 1.0, y, cpx) ||
    !sampleRgbBilinOut(data, W, H, x - 1.0, y, cmx) ||
    !sampleRgbBilinOut(data, W, H, x, y + 1.0, cpy) ||
    !sampleRgbBilinOut(data, W, H, x, y - 1.0, cmy)
  ) {
    return null;
  }
  let jxx = 0, jxy = 0, jyy = 0;
  let dlx = 0, dly = 0;
  const wLum = [0.299, 0.587, 0.114];
  for (let c = 0; c < 3; c++) {
    const gx = 0.5 * (cpx[c] - cmx[c]);
    const gy = 0.5 * (cpy[c] - cmy[c]);
    jxx += gx * gx;
    jxy += gx * gy;
    jyy += gy * gy;
    dlx += wLum[c] * gx;
    dly += wLum[c] * gy;
  }
  const tr = jxx + jyy;
  const diff = jxx - jyy;
  const disc = Math.hypot(diff, 2 * jxy);
  const lamMax = 0.5 * (tr + disc);
  const mag = Math.sqrt(lamMax / 3.0);
  if (!(mag > 1.1)) return null;
  const ang = 0.5 * Math.atan2(2 * jxy, diff);
  let ux = Math.cos(ang);
  let uy = Math.sin(ang);
  if (ux * dlx + uy * dly < 0) {
    ux = -ux;
    uy = -uy;
  }
  return { ux, uy, mag };
}

function verifyTrueOuterAnchor(data, W, H, ax, ay, nx, ny, exR) {
  const cIn1 = new Float64Array(3);
  const cIn2 = new Float64Array(3);
  const cOn = new Float64Array(3);
  const cOut1 = new Float64Array(3);
  const cOut2 = new Float64Array(3);
  const dFlank = clamp(0.14 * exR, 3.8, 7.0);
  if (
    !sampleRgbBilinOut(data, W, H, ax + dFlank * nx, ay + dFlank * ny, cIn1) ||
    !sampleRgbBilinOut(data, W, H, ax + 1.8 * dFlank * nx, ay + 1.8 * dFlank * ny, cIn2) ||
    !sampleRgbBilinOut(data, W, H, ax, ay, cOn) ||
    !sampleRgbBilinOut(data, W, H, ax - dFlank * nx, ay - dFlank * ny, cOut1)
  ) {
    return null;
  }
  const lumIn1 = 0.299 * cIn1[0] + 0.587 * cIn1[1] + 0.114 * cIn1[2];
  const lumIn2 = 0.299 * cIn2[0] + 0.587 * cIn2[1] + 0.114 * cIn2[2];
  const lumOn = 0.299 * cOn[0] + 0.587 * cOn[1] + 0.114 * cOn[2];
  const lumOut1 = 0.299 * cOut1[0] + 0.587 * cOut1[1] + 0.114 * cOut1[2];
  const inRough = Math.abs(lumIn2 - lumIn1);
  if (lumIn1 < 30 || inRough > 28) return null;

  const flankRgbDiff = Math.hypot(cIn1[0] - cOut1[0], cIn1[1] - cOut1[1], cIn1[2] - cOut1[2]) / Math.sqrt(3.0);
  const troughDepth = Math.min(lumIn1, lumOut1) - lumOn;
  if (troughDepth > 6.5 && flankRgbDiff < 21.0 && Math.abs(lumIn1 - lumOut1) < 18.0) {
    return null;
  }

  const dProbeOut = clamp(0.32 * exR, 6.5, 16.0);
  if (sampleRgbBilinOut(data, W, H, ax - dProbeOut * nx, ay - dProbeOut * ny, cOut2)) {
    const ballMatchOut1 = Math.hypot(cIn1[0] - cOut1[0], cIn1[1] - cOut1[1], cIn1[2] - cOut1[2]) / Math.sqrt(3.0);
    const ballMatchOut2 = Math.hypot(cIn1[0] - cOut2[0], cIn1[1] - cOut2[1], cIn1[2] - cOut2[2]) / Math.sqrt(3.0);
    if (ballMatchOut1 < 14.0 && ballMatchOut2 < 16.0) {
      let maxOuterStep = 0;
      let prevL = lumOut1;
      for (let t = dFlank; t <= 1.12 * exR; t += 1.5) {
        const l = sampleLumBilin(data, W, H, ax - t * nx, ay - t * ny);
        if (l < 0) break;
        maxOuterStep = Math.max(maxOuterStep, Math.abs(l - prevL));
        prevL = l;
      }
      if (maxOuterStep > 9.0) return null;
    }
  }

  const ds = clamp(0.22 * exR, 4.5, 10.0);
  const tx = -ny;
  const ty = nx;
  const findFlankShift = (sgnT) => {
    const bx = ax + sgnT * ds * tx;
    const by = ay + sgnT * ds * ty;
    let bestG = 0;
    let bestS = null;
    for (let s = -4.0; s <= 4.5; s += 0.5) {
      const lp = sampleLumBilin(data, W, H, bx + (s + 1.0) * nx, by + (s + 1.0) * ny);
      const lm = sampleLumBilin(data, W, H, bx + (s - 1.0) * nx, by + (s - 1.0) * ny);
      if (lp < 0 || lm < 0) return null;
      const g = Math.abs(lp - lm);
      if (g > bestG) {
        bestG = g;
        bestS = s;
      }
    }
    return bestG >= 3.0 ? bestS : null;
  };
  const sPlus = findFlankShift(1.0);
  const sMinus = findFlankShift(-1.0);
  if (sPlus !== null && sMinus !== null && 0.5 * (sPlus + sMinus) < -0.15) return null;

  const ballRgb = [0.5 * (cIn1[0] + cIn2[0]), 0.5 * (cIn1[1] + cIn2[1]), 0.5 * (cIn1[2] + cIn2[2])];
  return { lumIn: 0.5 * (lumIn1 + lumIn2), inRough, flankRgbDiff, ballRgb };
}

function discoverThalesOuterAnchors(imgData, exC, exR, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const tabLo = opts.tabLoDeg ?? 242;
  const tabHi = opts.tabHiDeg ?? 298;
  const off = 0.48 * exR;
  const targets = [
    [exC[0], exC[1]],
    [exC[0] - off, exC[1]],
    [exC[0] + off, exC[1]],
    [exC[0], exC[1] - off],
    [exC[0], exC[1] + off],
  ];

  const rawAnchors = [];
  const rgbTmp = new Float64Array(3);
  const nDirs = 36;
  const step = 0.75;
  const rOuterStart = 1.48 * exR;
  const rInnerStop = Math.max(5.0, 0.42 * exR);
  const nS = Math.floor((rOuterStart - rInnerStop) / step) + 1;
  if (nS < 12 || nS > 4096) return [];
  const prof = new Float64Array(nS * 3);
  const lum = new Float64Array(nS);
  const mag = new Float64Array(nS);

  for (const [tx, ty] of targets) {
    for (let k = 0; k < nDirs; k++) {
      const deg = (k / nDirs) * 360.0;
      const ca = Math.cos(deg * RAD);
      const sa = Math.sin(deg * RAD);
      let validLen = 0;
      for (let j = 0; j < nS; j++) {
        const rr = rOuterStart - j * step;
        if (!sampleRgbBilinOut(data, W, H, tx + rr * ca, ty + rr * sa, rgbTmp)) continue;
        if (validLen === 0 && j > 0) break;
        prof[j * 3] = rgbTmp[0];
        prof[j * 3 + 1] = rgbTmp[1];
        prof[j * 3 + 2] = rgbTmp[2];
        lum[j] = 0.299 * rgbTmp[0] + 0.587 * rgbTmp[1] + 0.114 * rgbTmp[2];
        validLen = j + 1;
      }
      if (validLen < 12) continue;

      mag.fill(0);
      let maxM = 0;
      for (let j = 2; j < validLen - 2; j++) {
        let s2 = 0;
        for (let c = 0; c < 3; c++) {
          const g = 0.5 * (prof[(j + 2) * 3 + c] - prof[(j - 2) * 3 + c]);
          s2 += g * g;
        }
        mag[j] = Math.sqrt(s2 / 3.0);
        if (mag[j] > maxM) maxM = mag[j];
      }
      if (maxM < 3.4) continue;

      let picked = 0;
      for (let j = 3; j < validLen - 3 && picked < 2; j++) {
        const m = mag[j];
        if (m < Math.max(3.4, 0.36 * maxM) || m < mag[j - 1] || m < mag[j + 1]) continue;
        const den = mag[j - 1] - 2 * m + mag[j + 1];
        const ds = Math.abs(den) > 1e-9 ? clamp((0.5 * (mag[j - 1] - mag[j + 1])) / den, -0.5, 0.5) : 0;
        const rr = rOuterStart - (j + ds) * step;
        const ax = tx + rr * ca;
        const ay = ty + rr * sa;
        if (Math.hypot(ax - exC[0], ay - exC[1]) > 1.85 * exR) continue;

        const ed = localRgbEdgeNormal(data, W, H, ax, ay);
        if (!ed || ed.mag < 3.2) continue;
        const dotIn = ed.ux * -ca + ed.uy * -sa;
        if (Math.abs(dotIn) < 0.55) continue;
        const nx = dotIn >= 0 ? ed.ux : -ed.ux;
        const ny = dotIn >= 0 ? ed.uy : -ed.uy;
        const outAngDeg = ((Math.atan2(-ny, -nx) * DEG) + 360) % 360;
        if (opts.excludeTab !== false && isTabSectorDeg(outAngDeg, tabLo, tabHi)) continue;

        const ver = verifyTrueOuterAnchor(data, W, H, ax, ay, nx, ny, exR);
        if (!ver) continue;

        const quality =
          ed.mag *
          (ver.lumIn / (ver.lumIn + 40.0)) *
          (1.0 + 0.015 * Math.min(40.0, ver.flankRgbDiff)) /
          (1.0 + ver.inRough / 14.0);
        rawAnchors.push({ x: ax, y: ay, nx, ny, lumIn: ver.lumIn, ballRgb: ver.ballRgb, mag: ed.mag, quality });
        picked++;
      }
    }
  }
  rawAnchors.sort((a, b) => b.quality - a.quality);
  const anchors = [];
  const minSep = Math.max(2.8, 0.12 * exR);
  for (const a of rawAnchors) {
    if (!anchors.some((u) => Math.hypot(u.x - a.x, u.y - a.y) < minSep)) {
      anchors.push(a);
      if (anchors.length >= (opts.maxAnchors ?? 44)) break;
    }
  }
  return anchors;
}

function castThalesChordRay(data, W, H, A, rx, ry, tMin, tMax, exR) {
  const step = 0.5;
  const tStart = 3.0;
  if (tMax <= tMin + 3.0) return [];
  const nS = Math.floor((tMax - tStart) / step) + 1;
  if (nS < 12 || nS > 4096) return [];

  const prof = new Float64Array(nS * 3);
  const lum = new Float64Array(nS);
  const rgbTmp = new Float64Array(3);
  let validLen = 0;
  for (let j = 0; j < nS; j++) {
    const t = tStart + j * step;
    if (!sampleRgbBilinOut(data, W, H, A.x + t * rx, A.y + t * ry, rgbTmp)) break;
    prof[j * 3] = rgbTmp[0];
    prof[j * 3 + 1] = rgbTmp[1];
    prof[j * 3 + 2] = rgbTmp[2];
    lum[j] = 0.299 * rgbTmp[0] + 0.587 * rgbTmp[1] + 0.114 * rgbTmp[2];
    validLen = j + 1;
  }
  const jMin = Math.max(2, Math.round((tMin - tStart) / step));
  if (validLen <= jMin + 4) return [];

  let earlySum = 0, earlyN = 0;
  const jEarlyEnd = Math.min(validLen - 1, Math.max(4, Math.round(0.45 * jMin)));
  for (let j = 1; j <= jEarlyEnd; j += 2) {
    earlySum += lum[j];
    earlyN++;
  }
  if (earlyN > 0 && A.lumIn > 45 && earlySum / earlyN < 0.36 * A.lumIn) return [];

  const dk = 2;
  const mag = new Float64Array(validLen);
  const sgn = new Float64Array(validLen);
  for (let j = dk; j < validLen - dk; j++) {
    let s2 = 0;
    for (let c = 0; c < 3; c++) {
      const g = 0.5 * (prof[(j + dk) * 3 + c] - prof[(j - dk) * 3 + c]);
      s2 += g * g;
    }
    mag[j] = Math.sqrt(s2 / 3.0);
    sgn[j] = lum[j + dk] - lum[j - dk];
  }

  const raw = [];
  for (let j = Math.max(dk + 1, jMin); j < validLen - dk - 1; j++) {
    const m = mag[j];
    if (m < 2.5 || m < mag[j - 1] || m < mag[j + 1]) continue;
    const den = mag[j - 1] - 2 * m + mag[j + 1];
    const ds = Math.abs(den) > 1e-9 ? clamp((0.5 * (mag[j - 1] - mag[j + 1])) / den, -0.5, 0.5) : 0;
    raw.push({ j, t: tStart + (j + ds) * step, mag: m, dark: sgn[j] < 0 });
  }
  if (!raw.length) return [];

  const wGroove = Math.max(6, Math.round((0.13 * exR) / step));
  const merged = [];
  for (let i = 0; i < raw.length; i++) {
    const a = raw[i];
    const b = raw[i + 1];
    if (a.dark && b && !b.dark && b.t - a.t <= 5.5) {
      let jm = a.j;
      for (let j = a.j; j <= b.j; j++) if (lum[j] < lum[jm]) jm = j;
      const jIn = Math.max(0, a.j - wGroove);
      const jOut = Math.min(validLen - 1, b.j + wGroove);
      const rgbDiff =
        Math.hypot(
          prof[jOut * 3] - prof[jIn * 3],
          prof[jOut * 3 + 1] - prof[jIn * 3 + 1],
          prof[jOut * 3 + 2] - prof[jIn * 3 + 2]
        ) / Math.sqrt(3.0);
      const isInteriorGroove =
        a.t < 1.42 * exR &&
        rgbDiff < 20.0 &&
        Math.abs(lum[jOut] - lum[jIn]) < 18.0 &&
        lum[jOut] > 0.65 * Math.max(A.lumIn, lum[jIn]);
      if (isInteriorGroove) {
        i++;
        continue;
      }
      const den = jm > 0 && jm < validLen - 1 ? lum[jm - 1] - 2 * lum[jm] + lum[jm + 1] : 0;
      const ds = den > 1e-9 ? clamp((0.5 * (lum[jm - 1] - lum[jm + 1])) / den, -0.5, 0.5) : 0;
      merged.push({ j: jm, t: tStart + (jm + ds) * step, mag: Math.max(a.mag, b.mag) });
      i++;
      continue;
    }
    const jOut = Math.min(validLen - 1, a.j + wGroove);
    const jIn = Math.max(0, a.j - wGroove);
    const diffAcross =
      Math.hypot(
        prof[jOut * 3] - prof[jIn * 3],
        prof[jOut * 3 + 1] - prof[jIn * 3 + 1],
        prof[jOut * 3 + 2] - prof[jIn * 3 + 2]
      ) / Math.sqrt(3.0);
    if (a.t < 1.32 * exR && diffAcross < 13.0 && lum[jOut] > 0.72 * A.lumIn) continue;
    merged.push(a);
  }
  if (!merged.length) return [];

  let maxMag = 0;
  for (const pk of merged) if (pk.mag > maxMag) maxMag = pk.mag;
  const out = [];
  for (const pk of merged) {
    if (pk.mag < Math.max(2.6, 0.34 * maxMag)) continue;
    const jBefore = Math.max(1, pk.j - 5);
    if (A.lumIn > 55 && lum[jBefore] < 0.25 * A.lumIn) continue;
    out.push({ t: pk.t, x: A.x + pk.t * rx, y: A.y + pk.t * ry, mag: pk.mag, score: pk.mag });
  }
  if (!out.length) return [];
  out.sort((a, b) => b.score - a.score);
  const res = [out[0]];
  const outermost = out.reduce((a, b) => (b.t > a.t ? b : a));
  if (Math.abs(outermost.t - out[0].t) >= 2.0) res.push(outermost);
  return res;
}

/**
 * CE-1 Dot-Free Thales Right-Angle Semicircle Casting Seeder (Euclid Book III Prop. 31).
 */
function solveThalesSemicircleCast(imgData, exC, exR, opts = {}) {
  opts = opts || {};
  if (!validImgData(imgData) || !(exR > 8)) return null;
  const { data, width: W, height: H } = imgData;
  const tabLo = opts.tabLoDeg ?? 242;
  const tabHi = opts.tabHiDeg ?? 298;

  const anchors = discoverThalesOuterAnchors(imgData, exC, exR, {
    tabLoDeg: tabLo,
    tabHiDeg: tabHi,
    excludeTab: opts.excludeTab !== false,
    maxAnchors: opts.maxAnchors ?? 36,
  });
  if (anchors.length < 3) return null;

  const etas = [-16 * RAD, -10.5 * RAD, -5 * RAD, 0, 5 * RAD, 10.5 * RAD, 16 * RAD];
  const tMin = Math.max(7.0, 0.78 * exR);
  const tMax = 2.05 * exR;
  const cands = [];

  for (const A of anchors) {
    const alpha = Math.atan2(A.ny, A.nx);
    const anchorHyps = [];

    for (const eta of etas) {
      const phi1 = alpha + eta - Math.PI * 0.25;
      const phi2 = phi1 + Math.PI * 0.5;
      const r1x = Math.cos(phi1), r1y = Math.sin(phi1);
      const r2x = Math.cos(phi2), r2y = Math.sin(phi2);

      const hitsB = castThalesChordRay(data, W, H, A, r1x, r1y, tMin, tMax, exR);
      if (!hitsB.length) continue;
      const hitsC = castThalesChordRay(data, W, H, A, r2x, r2y, tMin, tMax, exR);
      if (!hitsC.length) continue;

      let bestEtaHyp = null;
      for (const B of hitsB) {
        for (const C of hitsC) {
          const ox = 0.5 * (B.x + C.x);
          const oy = 0.5 * (B.y + C.y);
          const rBC = 0.5 * Math.hypot(B.x - C.x, B.y - C.y);
          if (rBC < 0.72 * exR || rBC > 1.56 * exR) continue;
          if (Math.hypot(ox - exC[0], oy - exC[1]) > Math.max(28.0, 1.15 * exR)) continue;

          if (opts.excludeTab !== false) {
            const angA = ((Math.atan2(A.y - oy, A.x - ox) * DEG) + 360) % 360;
            const angB = ((Math.atan2(B.y - oy, B.x - ox) * DEG) + 360) % 360;
            const angC = ((Math.atan2(C.y - oy, C.x - ox) * DEG) + 360) % 360;
            if (isTabSectorDeg(angA, tabLo, tabHi) || isTabSectorDeg(angB, tabLo, tabHi) || isTabSectorDeg(angC, tabLo, tabHi)) {
              continue;
            }
          }

          const nuAx = (A.x - ox) / rBC;
          const nuAy = (A.y - oy) / rBC;
          const alignA = -(A.nx * nuAx + A.ny * nuAy);
          if (alignA < 0.85) continue;

          const edB = localRgbEdgeNormal(data, W, H, B.x, B.y);
          const edC = localRgbEdgeNormal(data, W, H, C.x, C.y);
          if (!edB || !edC) continue;
          const nuBx = (B.x - ox) / rBC;
          const nuBy = (B.y - oy) / rBC;
          const alignB = Math.abs(edB.ux * nuBx + edB.uy * nuBy);
          const alignC = Math.abs(edC.ux * -nuBx + edC.uy * -nuBy);
          if (alignB < 0.83 || alignC < 0.83) continue;

          const checkArcMid = (Px, Py) => {
            let mx = (A.x - ox) + (Px - ox);
            let my = (A.y - oy) + (Py - oy);
            const mn = Math.hypot(mx, my);
            if (!(mn > 1e-3)) return 0.5;
            mx /= mn;
            my /= mn;
            const angM = ((Math.atan2(my, mx) * DEG) + 360) % 360;
            if (opts.excludeTab !== false && isTabSectorDeg(angM, tabLo, tabHi)) return 0.85;
            let bestG = 0;
            for (const dr of [-1.5, 0.0, 1.5]) {
              const lOut = sampleLumBilin(data, W, H, ox + (rBC + dr + 1.2) * mx, oy + (rBC + dr + 1.2) * my);
              const lIn = sampleLumBilin(data, W, H, ox + (rBC + dr - 1.2) * mx, oy + (rBC + dr - 1.2) * my);
              if (lOut >= 0 && lIn >= 0) bestG = Math.max(bestG, Math.abs(lIn - lOut) * 0.5);
            }
            return bestG >= 2.4 ? 1.0 : 0.22;
          };
          const arcSup = 0.5 * (checkArcMid(B.x, B.y) + checkArcMid(C.x, C.y));
          if (arcSup < 0.55) continue;

          const sizePrior = rBC < 0.88 * exR
            ? Math.exp(-3.5 * (0.88 - rBC / exR))
            : 1.0 / (1.0 + 0.30 * Math.abs(Math.log(rBC / exR)));
          const wt = Math.cbrt(A.quality * B.score * C.score) * alignA * alignB * alignC * arcSup * sizePrior;
          if (!bestEtaHyp || wt > bestEtaHyp.w) {
            bestEtaHyp = { ox, oy, r: rBC, w: wt, eta };
          }
        }
      }
      if (bestEtaHyp) anchorHyps.push(bestEtaHyp);
    }

    for (let i = 0; i < anchorHyps.length; i++) {
      const hi = anchorHyps[i];
      let nStationary = 0;
      for (let j = 0; j < anchorHyps.length; j++) {
        if (i === j) continue;
        const hj = anchorHyps[j];
        if (
          Math.hypot(hi.ox - hj.ox, hi.oy - hj.oy) <= Math.max(2.2, 0.08 * exR) &&
          Math.abs(hi.r - hj.r) <= Math.max(1.8, 0.07 * exR)
        ) {
          nStationary++;
        }
      }
      cands.push({ ox: hi.ox, oy: hi.oy, r: hi.r, w: hi.w * (1.0 + 0.65 * nStationary) });
    }
  }
  if (cands.length < 3) return null;

  const bwPos = Math.max(3.2, 0.14 * exR);
  const bwRad = Math.max(2.8, 0.12 * exR);
  cands.sort((a, b) => b.w - a.w);
  const nSeeds = Math.min(cands.length, 96);
  let bestModeScore = -1;
  let modeIdx = 0;
  for (let i = 0; i < nSeeds; i++) {
    const ci = cands[i];
    let sc = 0;
    for (let j = 0; j < cands.length; j++) {
      const cj = cands[j];
      const dp = Math.hypot(cj.ox - ci.ox, cj.oy - ci.oy) / bwPos;
      if (dp > 1.8) continue;
      const dr = Math.abs(cj.r - ci.r) / bwRad;
      if (dr > 1.6) continue;
      sc += cj.w * Math.exp(-0.5 * (dp * dp + dr * dr));
    }
    if (sc > bestModeScore) {
      bestModeScore = sc;
      modeIdx = i;
    }
  }

  const m0 = cands[modeIdx];
  const cluster = cands.filter(
    (c) => Math.hypot(c.ox - m0.ox, c.oy - m0.oy) <= 1.45 * bwPos && Math.abs(c.r - m0.r) <= 1.35 * bwRad
  );
  if (cluster.length < 2) return null;

  let ox = m0.ox;
  let oy = m0.oy;
  for (let it = 0; it < 10; it++) {
    let nx = 0, ny = 0, den = 0;
    for (const c of cluster) {
      const d = Math.hypot(c.ox - ox, c.oy - oy);
      const w = c.w / Math.max(d, 0.12);
      nx += w * c.ox;
      ny += w * c.oy;
      den += w;
    }
    if (!(den > 1e-12)) break;
    ox = nx / den;
    oy = ny / den;
  }
  const rOut = weightedMedian(
    cluster.map((c) => c.r),
    cluster.map((c) => c.w)
  );
  const radDevs = cluster.map((c) => Math.abs(c.r - rOut));
  const ctrDevs = cluster.map((c) => Math.hypot(c.ox - ox, c.oy - oy));
  return {
    cx: ox,
    cy: oy,
    r: rOut,
    thalesDiamMadPx: medianOf(radDevs) * 1.4826,
    thalesCenterMadPx: medianOf(ctrDevs) * 1.4826,
    nTriangles: cands.length,
    nCluster: cluster.length,
    tag: "thales_cast",
  };
}

// Multi-Chord Euclid Book III Prop. 1 helpers (CC-1)
function findDotIsotropic(imgData, exC, exR, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const rSearch = opts.rSearch ?? Math.min(Math.max(1.15 * exR, 44), 88);
  const x0 = Math.max(2, Math.floor(exC[0] - rSearch));
  const x1 = Math.min(W - 3, Math.ceil(exC[0] + rSearch));
  const y0 = Math.max(2, Math.floor(exC[1] - rSearch));
  const y1 = Math.min(H - 3, Math.ceil(exC[1] + rSearch));
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < 10 || bh < 10) return null;

  const lum = new Float32Array(bw * bh);
  const r2Max = rSearch * rSearch;
  for (let y = y0; y <= y1; y++) {
    const rowOff = (y - y0) * bw;
    for (let x = x0; x <= x1; x++) {
      const idx = (y * W + x) * 4;
      lum[rowOff + (x - x0)] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
    }
  }

  const dr = Math.max(1.5, Math.min(6.0, 0.08 * exR));
  const rIn = 1.65 * dr;
  const rOut = 2.65 * dr;
  const roi = Math.ceil(rOut);
  const discO = [];
  const qO = [[], [], [], []];
  for (let oy = -roi; oy <= roi; oy++) {
    for (let ox = -roi; ox <= roi; ox++) {
      const d = Math.hypot(ox, oy);
      if (d <= dr) discO.push(oy * bw + ox);
      else if (d >= rIn && d <= rOut) {
        const qi = (oy >= 0 ? 2 : 0) + (ox >= 0 ? 1 : 0);
        qO[qi].push(oy * bw + ox);
      }
    }
  }
  if (!discO.length || qO.some((q) => !q.length)) return null;

  let bestScore = -Infinity, bestIso = 0, bx = -1, by = -1, bestSurr = 0;
  const evalAt = (lx, ly) => {
    const gx = lx + x0, gy = ly + y0;
    const dx = gx - exC[0], dy = gy - exC[1];
    if (dx * dx + dy * dy > r2Max) return null;
    const k = ly * bw + lx;
    let sd = 0;
    for (let i = 0; i < discO.length; i++) sd += lum[k + discO[i]];
    const md = sd / discO.length;
    let qMin = Infinity, qSum = 0;
    for (let q = 0; q < 4; q++) {
      let sq = 0;
      const arr = qO[q];
      for (let i = 0; i < arr.length; i++) sq += lum[k + arr[i]];
      const mq = sq / arr.length;
      if (mq < qMin) qMin = mq;
      qSum += mq;
    }
    const ma = 0.25 * qSum;
    const iso = qMin - md;
    const distNorm = Math.hypot(dx, dy) / Math.max(exR, 20);
    const sc = iso * (1.0 / (1.0 + 0.05 * distNorm * distNorm));
    return { sc, iso, ma, md };
  };

  for (let ly = roi; ly < bh - roi; ly += 2) {
    for (let lx = roi; lx < bw - roi; lx += 2) {
      const r = evalAt(lx, ly);
      if (r && r.sc > bestScore) { bestScore = r.sc; bestIso = r.iso; bx = lx; by = ly; bestSurr = r.ma; }
    }
  }
  if (bx < 0) return null;
  const bx0 = bx, by0 = by;
  for (let ly = Math.max(roi, by0 - 2); ly <= Math.min(bh - roi - 1, by0 + 2); ly++) {
    for (let lx = Math.max(roi, bx0 - 2); lx <= Math.min(bw - roi - 1, bx0 + 2); lx++) {
      const r = evalAt(lx, ly);
      if (r && r.sc > bestScore) { bestScore = r.sc; bestIso = r.iso; bx = lx; by = ly; bestSurr = r.ma; }
    }
  }
  if (!(bestIso > Math.max(7.5, 0.075 * bestSurr))) return null;

  const localThresh = bestSurr - 0.35 * bestIso;
  const rr = Math.max(2.5, 1.6 * dr);
  let sumW = 0, sumX = 0, sumY = 0;
  for (let ly = Math.max(0, Math.floor(by - rr)); ly <= Math.min(bh - 1, Math.ceil(by + rr)); ly++) {
    for (let lx = Math.max(0, Math.floor(bx - rr)); lx <= Math.min(bw - 1, Math.ceil(bx + rr)); lx++) {
      if ((lx - bx) ** 2 + (ly - by) ** 2 > rr * rr) continue;
      const v = localThresh - lum[ly * bw + lx];
      if (v > 0) {
        const w2 = v * v;
        sumW += w2; sumX += w2 * (lx + x0); sumY += w2 * (ly + y0);
      }
    }
  }
  if (!(sumW > 1e-6)) return null;
  const dotX = sumX / sumW, dotY = sumY / sumW;

  let sR = 0, sG = 0, sB = 0, nBall = 0;
  const rA1 = Math.max(3, Math.round(1.8 * dr)), rA2 = Math.max(5, Math.round(3.0 * dr));
  for (let oy = -rA2; oy <= rA2; oy++) {
    for (let ox = -rA2; ox <= rA2; ox++) {
      const d = Math.hypot(ox, oy);
      if (d < rA1 || d > rA2) continue;
      const gx = Math.round(dotX + ox), gy = Math.round(dotY + oy);
      if (gx < 0 || gy < 0 || gx >= W || gy >= H) continue;
      const p = (gy * W + gx) * 4;
      sR += data[p]; sG += data[p + 1]; sB += data[p + 2]; nBall++;
    }
  }
  const ballRgb = nBall > 0 ? [sR / nBall, sG / nBall, sB / nBall] : [180, 180, 180];
  return { x: dotX, y: dotY, iso: bestIso, surr: bestSurr, ballRgb };
}

function solveMultiChordEuclid(pts, rEst, opts = {}) {
  if (!pts || pts.length < 8) return null;
  const tabLo = opts.tabLoDeg ?? 238;
  const tabHi = opts.tabHiDeg ?? 302;
  const filt = opts.excludeTab !== false
    ? pts.filter((p) => p.angDeg == null || !isTabSectorDeg(p.angDeg, tabLo, tabHi))
    : pts;
  if (filt.length < 8) return null;

  const sorted = filt.slice().sort((a, b) => (a.angDeg ?? 0) - (b.angDeg ?? 0));
  const M = sorted.length;
  const minChord = Math.max(6, (opts.minChordFrac ?? 0.90) * rEst);
  const chords = [];
  const strides = [
    Math.max(2, Math.round(M * 0.25)),
    Math.max(3, Math.round(M * 0.36)),
    Math.max(4, Math.round(M * 0.48)),
  ];
  const seen = new Set();
  for (const st of strides) {
    for (let i = 0; i < M; i++) {
      const j = (i + st) % M;
      const a = Math.min(i, j), b = Math.max(i, j);
      if (a === b) continue;
      const key = a * 2048 + b;
      if (seen.has(key)) continue;
      seen.add(key);
      const pi = sorted[a], pj = sorted[b];
      const dx = pj.x - pi.x, dy = pj.y - pi.y;
      const L = Math.hypot(dx, dy);
      if (L < minChord) continue;
      const nx = dx / L, ny = dy / L;
      const mx = 0.5 * (pi.x + pj.x), my = 0.5 * (pi.y + pj.y);
      const c = nx * mx + ny * my;
      const wBase = Math.sqrt((pi.w ?? 1) * (pj.w ?? 1)) * Math.min(1.0, L / Math.max(1.8 * rEst, 1));
      chords.push({ nx, ny, c, w: wBase, L });
    }
  }
  if (chords.length < 6) return null;

  const K = chords.length;
  const xs = [], ys = [], ws = [];
  const stepA = Math.max(1, Math.floor(K / 36));
  const stepB = Math.max(1, Math.floor(K / 24));
  for (let a = 0; a < K; a += stepA) {
    const la = chords[a];
    for (let b = a + 1; b < K; b += stepB) {
      const lb = chords[b];
      const det = la.nx * lb.ny - la.ny * lb.nx;
      if (Math.abs(det) < 0.58) continue;
      const ix = (la.c * lb.ny - lb.c * la.ny) / det;
      const iy = (la.nx * lb.c - lb.nx * la.c) / det;
      if (!Number.isFinite(ix) || !Number.isFinite(iy)) continue;
      xs.push(ix); ys.push(iy); ws.push(la.w * lb.w * Math.abs(det));
    }
  }
  if (xs.length < 4) return null;

  const sX = xs.slice().sort((a, b) => a - b);
  const sY = ys.slice().sort((a, b) => a - b);
  let ox = sX[Math.floor(sX.length * 0.5)];
  let oy = sY[Math.floor(sY.length * 0.5)];

  const maxRad = Math.max(12, 0.85 * rEst);
  const fx = [], fy = [], fw = [];
  for (let i = 0; i < xs.length; i++) {
    if (Math.hypot(xs[i] - ox, ys[i] - oy) <= maxRad) {
      fx.push(xs[i]); fy.push(ys[i]); fw.push(ws[i]);
    }
  }
  const ux = fx.length >= 4 ? fx : xs;
  const uy = fx.length >= 4 ? fy : ys;
  const uw = fx.length >= 4 ? fw : ws;

  for (let it = 0; it < 10; it++) {
    let numX = 0, numY = 0, den = 0;
    for (let i = 0; i < ux.length; i++) {
      const d = Math.hypot(ux[i] - ox, uy[i] - oy);
      const wi = uw[i] / Math.max(d, 0.15);
      numX += wi * ux[i]; numY += wi * uy[i]; den += wi;
    }
    if (!(den > 1e-12)) break;
    ox = numX / den; oy = numY / den;
  }

  for (let it = 0; it < 8; it++) {
    const absRes = chords.map((ch) => Math.abs(ch.nx * ox + ch.ny * oy - ch.c)).sort((a, b) => a - b);
    const mad = Math.max(absRes[Math.floor(absRes.length * 0.5)] * 1.4826, 0.25);
    let a00 = 0, a01 = 0, a11 = 0, b0 = 0, b1 = 0;
    for (let k = 0; k < K; k++) {
      const ch = chords[k];
      const r = Math.abs(ch.nx * ox + ch.ny * oy - ch.c);
      let rw;
      if (it < 4) {
        const dH = Math.max(0.40, 1.345 * mad);
        rw = r <= dH ? 1.0 : dH / r;
      } else {
        const cT = Math.max(1.0, 4.685 * mad);
        const u = r / cT;
        rw = u < 1.0 ? (1 - u * u) * (1 - u * u) : 0.0;
      }
      const w = ch.w * rw;
      if (!(w > 1e-9)) continue;
      a00 += w * ch.nx * ch.nx; a01 += w * ch.nx * ch.ny; a11 += w * ch.ny * ch.ny;
      b0 += w * ch.nx * ch.c; b1 += w * ch.ny * ch.c;
    }
    const det = a00 * a11 - a01 * a01;
    if (!(det > 1e-9)) break;
    const nx = (a11 * b0 - a01 * b1) / det;
    const ny = (a00 * b1 - a01 * b0) / det;
    if (Number.isFinite(nx) && Number.isFinite(ny)) { ox = nx; oy = ny; }
  }

  const dists = sorted.map((p) => Math.hypot(p.x - ox, p.y - oy));
  const dSorted = dists.slice().sort((a, b) => a - b);
  const medR = dSorted[Math.floor(dSorted.length * 0.5)];
  const dDevs = dSorted.map((d) => Math.abs(d - medR)).sort((a, b) => a - b);
  const madR = Math.max(dDevs[Math.floor(dDevs.length * 0.5)] * 1.4826, 0.25);
  const tolR = Math.max(opts.minInlierTol ?? 1.2, (opts.inlierMadMult ?? 2.5) * madR);
  let rSum = 0, rW = 0, magSum = 0;
  const inliers = [];
  for (let i = 0; i < sorted.length; i++) {
    if (Math.abs(dists[i] - medR) <= tolR) {
      const w = sorted[i].w ?? 1.0;
      rSum += w * dists[i]; rW += w; magSum += sorted[i].mag ?? 10;
      inliers.push(sorted[i]);
    }
  }
  const rFit = rW > 0 ? rSum / rW : medR;
  const bRes = chords.map((ch) => Math.abs(ch.nx * ox + ch.ny * oy - ch.c)).sort((a, b) => a - b);
  const bisectorMadPx = bRes[Math.floor(bRes.length * 0.5)] * 1.4826;
  return {
    cx: ox, cy: oy, r: rFit, medR, madR, bisectorMadPx,
    inlierFrac: inliers.length / sorted.length,
    inlierCount: inliers.length,
    meanMag: inliers.length ? magSum / inliers.length : 0,
    inliers,
  };
}

function solveMultiChordTangentPlane(rimPts, rimW, cam, initC, R, opts = {}) {
  if (!rimPts || rimPts.length < 12 || !cam || !initC) return null;
  const D0 = norm3(initC);
  if (!(D0 > R * 1.1)) return null;
  const ch = [initC[0] / D0, initC[1] / D0, initC[2] / D0];
  const e1 = unit3(cross3(Math.abs(ch[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0], ch));
  const e2 = cross3(ch, e1);
  const rEst = (cam.f * R) / Math.sqrt(Math.max(D0 * D0 - R * R, 1));
  const tabLo = opts.tabLoDeg ?? 238;
  const tabHi = opts.tabHiDeg ?? 302;

  const tanPts = [];
  for (let i = 0; i < rimPts.length; i++) {
    const p = rimPts[i];
    const u = unit3([(p[0] - cam.cx) / cam.f, (p[1] - cam.cy) / cam.f, 1.0]);
    const uz = dot3(u, ch);
    if (!(uz > 0.2)) continue;
    const tx = (cam.f * dot3(u, e1)) / uz;
    const ty = (cam.f * dot3(u, e2)) / uz;
    const angDeg = ((Math.atan2(ty, tx) * DEG) + 360) % 360;
    if (opts.excludeTab !== false && isTabSectorDeg(angDeg, tabLo, tabHi)) continue;
    tanPts.push({ x: tx, y: ty, w: rimW ? Math.max(0.05, rimW[i]) : 1.0, angDeg, idx: i });
  }
  if (tanPts.length < 12) return null;

  const mc = solveMultiChordEuclid(tanPts, rEst, {
    excludeTab: false,
    minChordFrac: 0.95,
    minInlierTol: opts.minInlierTol ?? 0.9,
    inlierMadMult: opts.inlierMadMult ?? 2.8,
  });
  if (!mc || !(mc.r > 5)) return null;

  const vNew = [
    ch[0] + (mc.cx / cam.f) * e1[0] + (mc.cy / cam.f) * e2[0],
    ch[1] + (mc.cx / cam.f) * e1[1] + (mc.cy / cam.f) * e2[1],
    ch[2] + (mc.cx / cam.f) * e1[2] + (mc.cy / cam.f) * e2[2],
  ];
  const chNew = unit3(vNew);
  const shiftNorm = Math.hypot(mc.cx, mc.cy) / cam.f;
  const tanBeta = (mc.r / cam.f) / Math.sqrt(1 + shiftNorm * shiftNorm);
  const sinBeta = tanBeta / Math.sqrt(1 + tanBeta * tanBeta);
  const Dmc = R / Math.max(sinBeta, 1e-6);
  const Cmc = [chNew[0] * Dmc, chNew[1] * Dmc, chNew[2] * Dmc];
  const centerImg = [cam.cx + (cam.f * Cmc[0]) / Cmc[2], cam.cy + (cam.f * Cmc[1]) / Cmc[2]];

  return {
    C: Cmc,
    D: Dmc,
    centerImg,
    rTanPx: mc.r,
    bisectorMadPx: mc.bisectorMadPx,
    madR: mc.madR,
    inlierFrac: mc.inlierFrac,
  };
}

function multiChordCircleCastSeed(imgData, exC, exR, opts = {}) {
  opts = opts || {};
  const { data, width: W, height: H } = imgData;
  const dot = opts.dot || findDotIsotropic(imgData, exC, exR, opts);
  const origin = dot ? [dot.x, dot.y] : [exC[0], exC[1]];
  const ballRgb = dot && dot.ballRgb ? dot.ballRgb : null;
  const ballLum = ballRgb ? 0.299 * ballRgb[0] + 0.587 * ballRgb[1] + 0.114 * ballRgb[2] : null;
  const rgbTmp = new Float64Array(3);

  const harvestRays = (cx, cy, rLo, rHi, nRays, checkRing, tabMask) => {
    const step = 0.5;
    const nS = Math.max(12, Math.floor((rHi - rLo) / step) + 1);
    if (nS > 4096) return [];
    const prof = new Float64Array(nS * 3);
    const lum = new Float64Array(nS);
    const mag = new Float64Array(nS);
    const sgn = new Float64Array(nS);
    const dk = 2;
    const wRingSteps = Math.max(6, Math.round((0.11 * exR) / step));
    const rays = [];
    for (let k = 0; k < nRays; k++) {
      const angDeg = (k / nRays) * 360.0;
      if (tabMask && isTabSectorDeg(angDeg, 238, 302)) continue;
      const ang = angDeg * RAD;
      const ca = Math.cos(ang), sa = Math.sin(ang);
      let validLen = 0;
      for (let j = 0; j < nS; j++) {
        const rr = rLo + j * step;
        if (!sampleRgbBilinOut(data, W, H, cx + rr * ca, cy + rr * sa, rgbTmp)) break;
        prof[j * 3] = rgbTmp[0]; prof[j * 3 + 1] = rgbTmp[1]; prof[j * 3 + 2] = rgbTmp[2];
        lum[j] = 0.299 * rgbTmp[0] + 0.587 * rgbTmp[1] + 0.114 * rgbTmp[2];
        validLen = j + 1;
      }
      if (validLen < 12) continue;
      mag.fill(0);
      for (let j = dk; j < validLen - dk; j++) {
        let s2 = 0;
        for (let c = 0; c < 3; c++) {
          const g = 0.5 * (prof[(j + dk) * 3 + c] - prof[(j - dk) * 3 + c]);
          s2 += g * g;
        }
        mag[j] = Math.sqrt(s2 / 3.0);
        sgn[j] = lum[j + dk] - lum[j - dk];
      }
      const raw = [];
      for (let j = dk + 1; j < validLen - dk - 1; j++) {
        const m = mag[j];
        if (m < 2.8 || m < mag[j - 1] || m < mag[j + 1]) continue;
        const den = mag[j - 1] - 2 * m + mag[j + 1];
        const ds = Math.abs(den) > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (mag[j - 1] - mag[j + 1])) / den)) : 0;
        raw.push({ j, rr: rLo + (j + ds) * step, mag: m, dark: sgn[j] < 0 });
      }
      const peaks = [];
      for (let i = 0; i < raw.length; i++) {
        const a = raw[i], b = raw[i + 1];
        if (a.dark && b && !b.dark && b.rr - a.rr <= 5.5) {
          let jm = a.j;
          for (let j = a.j; j <= b.j; j++) if (lum[j] < lum[jm]) jm = j;
          const jIn = Math.max(0, a.j - wRingSteps);
          const jOut = Math.min(validLen - 1, b.j + wRingSteps);
          const rgbDiff = Math.hypot(
            prof[jOut * 3] - prof[jIn * 3],
            prof[jOut * 3 + 1] - prof[jIn * 3 + 1],
            prof[jOut * 3 + 2] - prof[jIn * 3 + 2]
          ) / Math.sqrt(3);
          const isThinRing =
            checkRing &&
            a.rr < 0.68 * exR &&
            rgbDiff < 20 &&
            Math.abs(lum[jOut] - lum[jIn]) < 18 &&
            lum[jOut] > 0.65 * (ballLum ?? lum[jIn]);
          if (isThinRing) { i++; continue; }
          const den = jm > 0 && jm < validLen - 1 ? lum[jm - 1] - 2 * lum[jm] + lum[jm + 1] : 0;
          const ds = den > 1e-9 ? Math.max(-0.5, Math.min(0.5, (0.5 * (lum[jm - 1] - lum[jm + 1])) / den)) : 0;
          const rr = rLo + (jm + ds) * step;
          const m = Math.max(a.mag, b.mag);
          peaks.push({ j: jm, rr, x: cx + rr * ca, y: cy + rr * sa, mag: m, w: (m - 1.5) / (m + 10), angDeg, valley: true });
          i++;
          continue;
        }
        if (checkRing && a.rr < 0.62 * exR) {
          const jIn = Math.max(0, a.j - wRingSteps);
          const jOut = Math.min(validLen - 1, a.j + wRingSteps);
          const rgbDiff = Math.hypot(
            prof[jOut * 3] - prof[jIn * 3],
            prof[jOut * 3 + 1] - prof[jIn * 3 + 1],
            prof[jOut * 3 + 2] - prof[jIn * 3 + 2]
          ) / Math.sqrt(3);
          if (rgbDiff < 16 && Math.abs(lum[jOut] - lum[jIn]) < 15 && lum[jOut] > 0.68 * (ballLum ?? lum[jIn])) {
            continue;
          }
        }
        peaks.push({ j: a.j, rr: a.rr, x: cx + a.rr * ca, y: cy + a.rr * sa, mag: a.mag, w: (a.mag - 1.5) / (a.mag + 10), angDeg, valley: false });
      }
      if (peaks.length) rays.push({ angDeg, ca, sa, peaks });
    }
    return rays;
  };

  const rays1 = harvestRays(origin[0], origin[1], Math.max(8, 0.50 * exR), 1.66 * exR, 72, true, true);
  if (rays1.length < 12) return null;

  const setOuter = [], setBand = [], setStrong = [];
  for (const ray of rays1) {
    let maxM = 0;
    for (const pk of ray.peaks) if (pk.mag > maxM) maxM = pk.mag;
    const minM = Math.max(3.2, 0.25 * maxM);
    let outerPk = null;
    for (let i = ray.peaks.length - 1; i >= 0; i--) {
      const pk = ray.peaks[i];
      if (pk.rr >= 0.54 * exR && pk.rr <= 1.62 * exR && pk.mag >= minM) { outerPk = pk; break; }
    }
    if (outerPk) setOuter.push(outerPk);
    let bandPk = null;
    for (const pk of ray.peaks) {
      if (pk.rr >= 0.68 * exR && pk.rr <= 1.56 * exR && (!bandPk || pk.mag > bandPk.mag)) bandPk = pk;
    }
    if (bandPk) setBand.push(bandPk);
    let strongPk = null;
    for (const pk of ray.peaks) {
      if (!strongPk || pk.mag > strongPk.mag) strongPk = pk;
    }
    if (strongPk) setStrong.push(strongPk);
  }

  const candSeeds = [];
  if (dot && setOuter.length >= 16) {
    let minR = Infinity, minIdx = -1;
    for (let i = 0; i < setOuter.length; i++) {
      const prev = setOuter[(i - 1 + setOuter.length) % setOuter.length].rr;
      const cur = setOuter[i].rr;
      const next = setOuter[(i + 1) % setOuter.length].rr;
      const sm = [prev, cur, next].sort((a, b) => a - b)[1];
      if (sm < minR) { minR = sm; minIdx = i; }
    }
    if (minIdx >= 0) {
      const p1 = setOuter[minIdx];
      const oppAng = (p1.angDeg + 180) % 360;
      const oppCands = setOuter.filter((h) => {
        let d = Math.abs(h.angDeg - oppAng);
        if (d > 180) d = 360 - d;
        return d <= 22;
      });
      if (oppCands.length >= 1) {
        oppCands.sort((a, b) => a.rr - b.rr);
        const p2 = oppCands[Math.floor(oppCands.length / 2)];
        const r1 = p1.rr;
        const r2 = Math.max(0, p2.rr - r1);
        const rCC = r1 + 0.5 * r2;
        const eCC = 0.5 * r2;
        if (rCC >= 0.72 * exR && rCC <= 1.56 * exR && eCC <= 0.55 * rCC) {
          const u1x = (p1.x - dot.x) / Math.max(r1, 1e-6);
          const u1y = (p1.y - dot.y) / Math.max(r1, 1e-6);
          candSeeds.push({ tag: "c12_outer", cx: dot.x - eCC * u1x, cy: dot.y - eCC * u1y, r: rCC });
        }
      }
    }
  }

  for (const [tag, pts] of [["outer", setOuter], ["band", setBand], ["strong", setStrong]]) {
    const mc = solveMultiChordEuclid(pts, exR, { excludeTab: true, minChordFrac: 0.85 });
    if (mc && mc.r >= 0.68 * exR && mc.r <= 1.58 * exR) {
      candSeeds.push({ tag, cx: mc.cx, cy: mc.cy, r: mc.r });
      if (mc.r < 0.90 * exR) {
        candSeeds.push({ tag: tag + "_exp", cx: mc.cx, cy: mc.cy, r: Math.max(exR, mc.r * 1.22) });
      }
    }
  }

  if (setOuter.length >= 16) {
    let sx = 0, sy = 0;
    for (const p of setOuter) { sx += p.x; sy += p.y; }
    const mcx = sx / setOuter.length, mcy = sy / setOuter.length;
    const rs = setOuter.map((p) => Math.hypot(p.x - mcx, p.y - mcy)).sort((a, b) => a - b);
    const mr = rs[Math.floor(rs.length * 0.5)];
    if (mr >= 0.72 * exR && mr <= 1.56 * exR) {
      candSeeds.push({ tag: "mean_outer", cx: mcx, cy: mcy, r: mr });
    }
  }
  candSeeds.push({ tag: "dot_exR", cx: origin[0], cy: origin[1], r: exR });

  const uniqueSeeds = [];
  for (const s of candSeeds) {
    if (!uniqueSeeds.some((u) => Math.hypot(u.cx - s.cx, u.cy - s.cy) < 3.0 && Math.abs(u.r - s.r) < 3.0)) {
      uniqueSeeds.push(s);
    }
  }

  const refineHypothesis = (seed) => {
    let cx = seed.cx, cy = seed.cy, r = seed.r;
    let cur = null;
    for (let pass = 0; pass < 2; pass++) {
      const bandFrac = pass === 0 ? 0.22 : 0.14;
      const rays2 = harvestRays(cx, cy, Math.max(7, (1 - bandFrac) * r), (1 + bandFrac) * r, 72, false, true);
      if (rays2.length < 16) return cur;
      const bin = 0.75;
      const lo = -bandFrac * r, hi = bandFrac * r;
      const nB = Math.max(8, Math.round((hi - lo) / bin) + 1);
      const hist = new Float64Array(nB);
      for (const ray of rays2) {
        const seen = new Uint8Array(nB);
        for (const pk of ray.peaks) {
          const b0 = Math.round((pk.rr - r - lo) / bin);
          for (let db = -2; db <= 2; db++) {
            const b = b0 + db;
            if (b >= 0 && b < nB && !seen[b]) {
              seen[b] = 1;
              hist[b] += 0.5 + 0.5 * pk.w;
            }
          }
        }
      }
      let maxH = 0;
      for (let b = 0; b < nB; b++) if (hist[b] > maxH) maxH = hist[b];
      if (!(maxH > 8)) return cur;
      const minH = Math.max(0.28 * rays2.length, 0.55 * maxH);
      let pickB = -1;
      for (let b = nB - 2; b >= 1; b--) {
        if (hist[b] >= minH && hist[b] >= hist[b - 1] && hist[b] >= hist[b + 1]) { pickB = b; break; }
      }
      if (pickB < 0) return cur;
      const targetR = r + lo + pickB * bin;
      const tol = Math.max(2.2, (pass === 0 ? 0.08 : 0.06) * r);
      const pts2 = [];
      for (const ray of rays2) {
        let chosen = null, bestD = tol;
        for (const pk of ray.peaks) {
          const d = Math.abs(pk.rr - targetR);
          if (d <= bestD) { bestD = d; chosen = pk; }
        }
        if (chosen) pts2.push(chosen);
      }
      if (pts2.length < 14) return cur;
      const mc2 = solveMultiChordEuclid(pts2, targetR, { excludeTab: true, minChordFrac: 1.0 });
      if (!mc2) return cur;
      const moved = Math.hypot(mc2.cx - cx, mc2.cy - cy) + Math.abs(mc2.r - r);
      cur = mc2;
      cx = mc2.cx; cy = mc2.cy; r = mc2.r;
      if (moved < 2.0) break;
    }
    return cur;
  };

  let best = null;
  for (const seed of uniqueSeeds) {
    const mc2 = refineHypothesis(seed);
    if (!mc2) continue;
    if (mc2.r < 0.72 * exR || mc2.r > 1.58 * exR) continue;
    if (dot && Math.hypot(dot.x - mc2.cx, dot.y - mc2.cy) > 0.58 * mc2.r) continue;
    let qMask = 0;
    for (const p of mc2.inliers) {
      const a = ((Math.atan2(p.y - mc2.cy, p.x - mc2.cx) * DEG) + 360) % 360;
      qMask |= 1 << Math.min(3, Math.floor(a / 90));
    }
    const qCnt = ((qMask & 1) ? 1 : 0) + ((qMask & 2) ? 1 : 0) + ((qMask & 4) ? 1 : 0) + ((qMask & 8) ? 1 : 0);
    if (qCnt < 3) continue;

    const covFrac = mc2.inlierCount / 58.0;
    const sizePen = mc2.r < 0.86 * exR ? 1.8 : 1.0;
    const score =
      (mc2.bisectorMadPx + 0.35) *
      (1.0 / (0.25 + Math.min(1.0, covFrac))) *
      sizePen *
      (1.0 + 0.12 * Math.abs(Math.log(mc2.r / exR)));
    if (!best || score < best.score) {
      best = { ...mc2, score, tag: seed.tag, dot };
    }
  }
  return best;
}

// CC-6 Roll-Invariant Grip-Tab, Background Mahalanobis, Circle-Cast & Shadow-Terminator Guards
function angDiffDeg(a, b) {
  return Math.abs(((a - b + 540.0) % 360.0) - 180.0);
}

function isTabAngleDegObj(angDeg, tab) {
  if (!tab || !tab.active) return false;
  return angDiffDeg(angDeg, tab.angleDeg) <= tab.halfWidthDeg;
}

function lumRgb(c) {
  return 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2];
}

function chrRgb(c) {
  const s = c[0] + c[1] + c[2] + 12.0;
  return [c[0] / s, c[1] / s];
}

function detectGripTabAngle(imgData, cx, cy, R, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const nBins = 72;
  const stepDeg = 360.0 / nBins;
  const halfWidthDeg = opts.halfWidthDeg ?? 28.0;
  const upperOnly = opts.upperOnly ?? false;
  const maxRollFromTop = opts.maxRollFromTop ?? 55.0;

  const valid = new Uint8Array(nBins);
  const outLum = new Float64Array(nBins);
  const outCh0 = new Float64Array(nBins);
  const outCh1 = new Float64Array(nBins);
  const radStep = new Float64Array(nBins);
  const intCh0 = [];
  const intCh1 = [];
  const tmp1 = [0, 0, 0], tmp2 = [0, 0, 0], o1 = [0, 0, 0], o2 = [0, 0, 0], o3 = [0, 0, 0];

  for (let k = 0; k < nBins; k++) {
    const a = (k / nBins) * TWO_PI;
    const ca = Math.cos(a), sa = Math.sin(a);
    const okIn1 = sampleRgbBilinOut(data, W, H, cx + 0.65 * R * ca, cy + 0.65 * R * sa, tmp1);
    const okIn2 = sampleRgbBilinOut(data, W, H, cx + 0.84 * R * ca, cy + 0.84 * R * sa, tmp2);
    const okO1 = sampleRgbBilinOut(data, W, H, cx + 1.12 * R * ca, cy + 1.12 * R * sa, o1);
    const okO2 = sampleRgbBilinOut(data, W, H, cx + 1.32 * R * ca, cy + 1.32 * R * sa, o2);
    const okO3 = sampleRgbBilinOut(data, W, H, cx + 1.50 * R * ca, cy + 1.50 * R * sa, o3);
    if (!okIn1 || !okIn2 || !okO1 || !okO2) continue;
    valid[k] = 1;
    const cIn = [0.5 * (tmp1[0] + tmp2[0]), 0.5 * (tmp1[1] + tmp2[1]), 0.5 * (tmp1[2] + tmp2[2])];
    const cOut = okO3
      ? [(o1[0] + o2[0] + o3[0]) / 3, (o1[1] + o2[1] + o3[1]) / 3, (o1[2] + o2[2] + o3[2]) / 3]
      : [0.5 * (o1[0] + o2[0]), 0.5 * (o1[1] + o2[1]), 0.5 * (o1[2] + o2[2])];
    const chIn = chrRgb(cIn);
    const chOut = chrRgb(cOut);
    intCh0.push(chIn[0]);
    intCh1.push(chIn[1]);
    outLum[k] = lumRgb(cOut);
    outCh0[k] = chOut[0];
    outCh1[k] = chOut[1];
    radStep[k] = Math.hypot(o1[0] - tmp2[0], o1[1] - tmp2[1], o1[2] - tmp2[2]);
  }
  if (intCh0.length < 24) {
    return { detected: false, active: opts.fallbackTop !== false, angleDeg: 270.0, halfWidthDeg, confidence: 0 };
  }
  const ballCh0 = medianOf(intCh0);
  const ballCh1 = medianOf(intCh1);

  const ballLike = new Float64Array(nBins);
  for (let k = 0; k < nBins; k++) {
    if (!valid[k]) continue;
    const chDist = Math.hypot(outCh0[k] - ballCh0, outCh1[k] - ballCh1);
    ballLike[k] = -chDist * 350.0 + outLum[k] * 0.35 - radStep[k] * 0.35;
  }

  const scores = new Float64Array(nBins);
  let bestSc = -Infinity;
  let bestIdx = -1;
  for (let k = 0; k < nBins; k++) {
    const deg = k * stepDeg;
    if (upperOnly && angDiffDeg(deg, 270.0) > maxRollFromTop) continue;
    let cSum = 0, cN = 0;
    for (let d = -2; d <= 2; d++) {
      const idx = (k + d + nBins) % nBins;
      if (valid[idx]) { cSum += ballLike[idx]; cN++; }
    }
    let fSum = 0, fN = 0;
    for (const sgn of [-1, 1]) {
      for (let d = 4; d <= 7; d++) {
        const idx = (k + sgn * d + nBins) % nBins;
        if (valid[idx]) { fSum += ballLike[idx]; fN++; }
      }
    }
    if (cN < 3 || fN < 4) continue;
    const sc = cSum / cN - fSum / fN;
    scores[k] = sc;
    if (sc > bestSc) { bestSc = sc; bestIdx = k; }
  }
  if (bestIdx < 0) {
    return { detected: false, active: opts.fallbackTop !== false, angleDeg: 270.0, halfWidthDeg, confidence: 0 };
  }
  const sm = scores[(bestIdx - 1 + nBins) % nBins];
  const s0 = scores[bestIdx];
  const sp = scores[(bestIdx + 1) % nBins];
  const den = sm - 2 * s0 + sp;
  const off = Math.abs(den) > 1e-6 ? clamp((0.5 * (sm - sp)) / den, -0.5, 0.5) : 0;
  const angleDeg = (((bestIdx + off) * stepDeg) % 360.0 + 360.0) % 360.0;
  const detected = bestSc > (opts.minConf ?? 8.0);
  return {
    detected,
    active: detected || opts.fallbackTop !== false,
    angleDeg: detected ? angleDeg : 270.0,
    halfWidthDeg,
    confidence: bestSc,
  };
}

function extractBallBgStats(imgData, cx, cy, R, tab) {
  const { data, width: W, height: H } = imgData;
  const nAng = 48;
  const bgPts = [];
  const inPts = [];
  const nearLums = [];
  const tmp = [0, 0, 0];

  for (let k = 0; k < nAng; k++) {
    const deg = (k / nAng) * 360.0;
    if (isTabAngleDegObj(deg, tab)) continue;
    const a = deg * RAD;
    const ca = Math.cos(a), sa = Math.sin(a);
    for (const f of [0.60, 0.78]) {
      if (sampleRgbBilinOut(data, W, H, cx + f * R * ca, cy + f * R * sa, tmp)) {
        inPts.push([tmp[0], tmp[1], tmp[2]]);
        if (f > 0.70) nearLums.push(lumRgb(tmp));
      }
    }
    for (const f of [1.18, 1.34]) {
      if (sampleRgbBilinOut(data, W, H, cx + f * R * ca, cy + f * R * sa, tmp)) {
        bgPts.push([tmp[0], tmp[1], tmp[2]]);
      }
    }
  }
  const mean3 = (pts) => {
    if (!pts.length) return [128, 128, 128];
    let r = 0, g = 0, b = 0;
    for (const p of pts) { r += p[0]; g += p[1]; b += p[2]; }
    return [r / pts.length, g / pts.length, b / pts.length];
  };
  const cov3 = (pts, mu, reg = 36.0) => {
    const C = [reg, 0, 0, 0, reg, 0, 0, 0, reg];
    if (pts.length < 4) return C;
    const invN = 1.0 / pts.length;
    for (const p of pts) {
      const d0 = p[0] - mu[0], d1 = p[1] - mu[1], d2 = p[2] - mu[2];
      C[0] += d0 * d0 * invN; C[1] += d0 * d1 * invN; C[2] += d0 * d2 * invN;
      C[4] += d1 * d1 * invN; C[5] += d1 * d2 * invN; C[8] += d2 * d2 * invN;
    }
    C[3] = C[1]; C[6] = C[2]; C[7] = C[5];
    return C;
  };

  const muBg = mean3(bgPts);
  const muIn = mean3(inPts);
  const invCovBg = inv3(cov3(bgPts, muBg, 64.0)) || [1 / 400, 0, 0, 0, 1 / 400, 0, 0, 0, 1 / 400];
  const invCovIn = inv3(cov3(inPts, muIn, 64.0)) || [1 / 400, 0, 0, 0, 1 / 400, 0, 0, 0, 1 / 400];

  nearLums.sort((a, b) => a - b);
  const l15 = nearLums.length ? nearLums[Math.floor(nearLums.length * 0.15)] : 80;
  const l50 = nearLums.length ? nearLums[Math.floor(nearLums.length * 0.50)] : 120;
  const l85 = nearLums.length ? nearLums[Math.floor(nearLums.length * 0.85)] : 160;
  const illumAsym = (l85 - l15) / (l85 + l15 + 12.0);
  const ballChr = chrRgb(muIn);
  const bgChr = chrRgb(muBg);
  const chrSep = Math.hypot(ballChr[0] - bgChr[0], ballChr[1] - bgChr[1]);

  return { muBg, muIn, invCovBg, invCovIn, l15, l50, l85, illumAsym, ballChr, bgChr, chrSep };
}

function mahaDist(rgb, mu, invCov) {
  const d0 = rgb[0] - mu[0], d1 = rgb[1] - mu[1], d2 = rgb[2] - mu[2];
  const q =
    d0 * (invCov[0] * d0 + invCov[1] * d1 + invCov[2] * d2) +
    d1 * (invCov[3] * d0 + invCov[4] * d1 + invCov[5] * d2) +
    d2 * (invCov[6] * d0 + invCov[7] * d1 + invCov[8] * d2);
  return Math.sqrt(Math.max(0, q));
}

function castSingleRayOuter(imgData, ox, oy, ux, uy, rMin, rMax, stats, opts = {}) {
  const { data, width: W, height: H } = imgData;
  const useChromaMaha = opts.useChromaMaha !== false;
  const step = opts.step ?? 0.5;
  const nS = Math.floor((rMax - rMin) / step) + 1;
  if (nS < 8 || nS > 4096) return null;

  const R_ = new Float64Array(nS);
  const G_ = new Float64Array(nS);
  const B_ = new Float64Array(nS);
  const L_ = new Float64Array(nS);
  const C0 = new Float64Array(nS);
  const C1 = new Float64Array(nS);
  const M_ = new Float64Array(nS);
  const tmp = [0, 0, 0];

  for (let j = 0; j < nS; j++) {
    const r = rMin + j * step;
    if (!sampleRgbBilinOut(data, W, H, ox + r * ux, oy + r * uy, tmp)) return null;
    R_[j] = tmp[0]; G_[j] = tmp[1]; B_[j] = tmp[2];
    L_[j] = lumRgb(tmp);
    const s = tmp[0] + tmp[1] + tmp[2] + 12.0;
    C0[j] = tmp[0] / s;
    C1[j] = tmp[1] / s;
    if (useChromaMaha && stats) {
      M_[j] = mahaDist(tmp, stats.muBg, stats.invCovBg) - 0.55 * mahaDist(tmp, stats.muIn, stats.invCovIn);
    }
  }

  const dk = Math.max(1, Math.round(1.0 / step));
  const resp = new Float64Array(nS);
  const rgbG = new Float64Array(nS);
  const chrG = new Float64Array(nS);
  const sgnL = new Float64Array(nS);

  for (let j = dk; j < nS - dk; j++) {
    const dr = 0.5 * (R_[j + dk] - R_[j - dk]);
    const dg = 0.5 * (G_[j + dk] - G_[j - dk]);
    const db = 0.5 * (B_[j + dk] - B_[j - dk]);
    const gm = Math.sqrt((dr * dr + dg * dg + db * db) / 3.0);
    rgbG[j] = gm;
    sgnL[j] = L_[j + dk] - L_[j - dk];

    const dc0 = 0.5 * (C0[j + dk] - C0[j - dk]);
    const dc1 = 0.5 * (C1[j + dk] - C1[j - dk]);
    const cm = Math.hypot(dc0, dc1) * 420.0;
    chrG[j] = cm;

    if (useChromaMaha && stats) {
      const dm = Math.max(0, 0.5 * (M_[j - dk] - M_[j + dk])) * 8.5;
      resp[j] = 0.45 * gm + 0.40 * cm + 0.25 * dm;
    } else {
      resp[j] = gm;
    }
  }

  let peaks = [];
  let maxResp = 0;
  for (let j = dk + 1; j < nS - dk - 1; j++) {
    const v = resp[j];
    if (v > maxResp) maxResp = v;
    if (v < 3.0 || v < resp[j - 1] || v < resp[j + 1]) continue;
    const den = resp[j - 1] - 2 * v + resp[j + 1];
    const ds = Math.abs(den) > 1e-9 ? clamp((0.5 * (resp[j - 1] - resp[j + 1])) / den, -0.5, 0.5) : 0;
    const rr = rMin + (j + ds) * step;
    peaks.push({ j, r: rr, v, rgb: rgbG[j], chr: chrG[j], dark: sgnL[j] < 0 });
  }
  if (!peaks.length) return null;

  const merged = [];
  for (let i = 0; i < peaks.length; i++) {
    const a = peaks[i], b = peaks[i + 1];
    if (a.dark && b && !b.dark && b.r - a.r <= 4.5) {
      let jm = a.j;
      for (let j = a.j; j <= b.j; j++) if (L_[j] < L_[jm]) jm = j;
      const depth = Math.min(L_[Math.max(0, a.j - dk)], L_[Math.min(nS - 1, b.j + dk)]) - L_[jm];
      if (depth >= 2.5 && jm > 0 && jm < nS - 1) {
        const den = L_[jm - 1] - 2 * L_[jm] + L_[jm + 1];
        const ds = den > 1e-9 ? clamp((0.5 * (L_[jm - 1] - L_[jm + 1])) / den, -0.5, 0.5) : 0;
        const rr = rMin + (jm + ds) * step;
        merged.push({ j: jm, r: rr, v: Math.max(a.v, b.v), rgb: Math.max(a.rgb, b.rgb), chr: Math.max(a.chr, b.chr), valley: true });
        i++;
        continue;
      }
    }
    merged.push(a);
  }
  peaks = merged;

  let chosen = null;
  if (Number.isFinite(opts.rTarget)) {
    let bestSc = -Infinity;
    for (const pk of peaks) {
      const dist = Math.abs(pk.r - opts.rTarget);
      const prox = Math.exp(-0.5 * (dist / Math.max(2.5, opts.rTargetTol ?? 4.5)) ** 2);
      const sc = pk.v * (0.35 + 0.65 * prox);
      if (sc > bestSc) { bestSc = sc; chosen = pk; }
    }
  } else {
    const strongThresh = Math.max(4.5, 0.45 * maxResp);
    for (let i = peaks.length - 1; i >= 0; i--) {
      if (peaks[i].v >= strongThresh) { chosen = peaks[i]; break; }
    }
    if (!chosen) chosen = peaks.reduce((a, b) => (b.v > a.v ? b : a));
  }
  if (!chosen) return null;

  const jIn = Math.max(0, Math.min(nS - 1, Math.round(chosen.j - 3.5 / step)));
  return {
    r: chosen.r,
    x: ox + chosen.r * ux,
    y: oy + chosen.r * uy,
    snr: chosen.v,
    rgbG: chosen.rgb,
    chrG: chosen.chr,
    lumIn: L_[jIn],
  };
}

function solveChordBisectors(hits) {
  if (hits.length < 8) return null;
  const chords = [];
  const n = hits.length;
  const stride = Math.max(1, Math.floor(n / 24));
  for (let i = 0; i < n; i += stride) {
    const a = hits[i];
    for (let j = i + 1; j < n; j += stride) {
      const b = hits[j];
      const dAng = angDiffDeg(a.angDeg, b.angDeg);
      if (dAng < 65 || dAng > 165) continue;
      const dx = b.x - a.x;
      const dy = b.y - a.y;
      const len = Math.hypot(dx, dy);
      if (len < 6.0) continue;
      const nx = dx / len;
      const ny = dy / len;
      const rhs = 0.5 * (b.x * b.x + b.y * b.y - a.x * a.x - a.y * a.y) / len;
      const wBase = Math.min(a.w, b.w) * Math.sin(0.5 * dAng * RAD);
      chords.push({ nx, ny, rhs, wBase });
    }
  }
  if (chords.length < 6) return null;

  let ox = 0, oy = 0;
  let wts = chords.map((c) => c.wBase);
  for (let pass = 0; pass < 3; pass++) {
    let sxx = 0, sxy = 0, syy = 0, bx = 0, by = 0;
    for (let i = 0; i < chords.length; i++) {
      const c = chords[i];
      const w = wts[i];
      sxx += w * c.nx * c.nx;
      sxy += w * c.nx * c.ny;
      syy += w * c.ny * c.ny;
      bx += w * c.nx * c.rhs;
      by += w * c.ny * c.rhs;
    }
    const det = sxx * syy - sxy * sxy;
    if (!(Math.abs(det) > 1e-8)) return null;
    ox = (syy * bx - sxy * by) / det;
    oy = (sxx * by - sxy * bx) / det;
    const res = chords.map((c) => Math.abs(c.nx * ox + c.ny * oy - c.rhs));
    const medRes = Math.max(medianOf(res) * 1.4826, 0.5);
    const kHub = 1.5 * medRes;
    wts = chords.map((c, i) => (res[i] <= kHub ? c.wBase : c.wBase * (kHub / res[i])));
  }

  const rads = hits.map((h) => Math.hypot(h.x - ox, h.y - oy));
  const hitW = hits.map((h) => h.w);
  const R = weightedMedian(rads, hitW);
  const dev = medianOf(rads.map((r) => Math.abs(r - R)));
  return { cx: ox, cy: oy, r: R, madPx: dev };
}

function solveCircleCast(imgData, seedCircle, dot, cam, opts = {}) {
  opts = opts || {};
  if (!validImgData(imgData) || !seedCircle || !(seedCircle.r > 8) || !validCam(cam, 10.0)) return null;
  const useTabMask = opts.useTabMask !== false;
  const useZeroTiltBlend = opts.useZeroTiltBlend !== false;
  const useChromaMaha = opts.useChromaMaha !== false;
  const useHalfLimbSym = opts.useHalfLimbSym !== false;

  const rEst = seedCircle.r;
  const c0x = seedCircle.cx;
  const c0y = seedCircle.cy;
  const dotValid = !!(
    dot &&
    dot.detected &&
    Math.hypot(dot.x - c0x, dot.y - c0y) <= 0.58 * rEst
  );
  const dx0 = dotValid ? dot.x : c0x;
  const dy0 = dotValid ? dot.y : c0y;

  const tab = useTabMask
    ? detectGripTabAngle(imgData, c0x, c0y, rEst, {
        upperOnly: opts.tabUpperOnly ?? false,
        halfWidthDeg: opts.tabHalfWidthDeg ?? 28.0,
      })
    : { detected: false, active: false, angleDeg: 270.0, halfWidthDeg: 0, confidence: 0 };

  const stats = extractBallBgStats(imgData, c0x, c0y, rEst, tab);

  const nRays = 72;
  const hits = [];
  for (let k = 0; k < nRays; k++) {
    const deg = (k / nRays) * 360.0;
    if (isTabAngleDegObj(deg, tab)) continue;
    const a = deg * RAD;
    const ca = Math.cos(a), sa = Math.sin(a);
    const h = castSingleRayOuter(imgData, c0x, c0y, ca, sa, Math.max(6, 0.74 * rEst), 1.26 * rEst, stats, {
      useChromaMaha,
      step: 0.5,
      rTarget: rEst,
      rTargetTol: Math.max(3.5, 0.16 * rEst),
    });
    if (!h) continue;
    const w = h.snr / (h.snr + 10.0);
    hits.push({ ...h, angDeg: deg, a, w });
  }
  if (hits.length < 16) return null;

  let symHits = hits;
  if (useHalfLimbSym) {
    const lums = hits.map((h) => h.lumIn).sort((a, b) => a - b);
    const lumMed = lums[Math.floor(lums.length * 0.5)];
    const brightHits = hits.filter((h) => h.lumIn >= lumMed);
    const darkHits = hits.filter((h) => h.lumIn < lumMed);
    const snrBright = medianOf(brightHits.map((h) => h.snr));
    const snrDark = medianOf(darkHits.map((h) => h.snr));
    const snrRatio = snrDark / Math.max(snrBright, 1e-6);

    if (brightHits.length >= 14 && (stats.illumAsym > 0.18 || snrRatio < 0.78)) {
      const bf = solveChordBisectors(brightHits);
      // RV-3 fix: check `bf != null` BEFORE accessing `bf.cx, bf.cy`!
      const dotOk = !dotValid || (bf != null && Math.hypot(dx0 - bf.cx, dy0 - bf.cy) <= 0.58 * bf.r);
      if (bf && bf.r >= 0.80 * rEst && bf.r <= 1.24 * rEst && dotOk && bf.madPx < 1.6) {
        symHits = [];
        for (const h of hits) {
          if (h.lumIn >= lumMed) {
            symHits.push(h);
          } else {
            const err = Math.hypot(h.x - bf.cx, h.y - bf.cy) - bf.r;
            if (err < -0.65 || h.snr < 0.45 * snrBright) {
              symHits.push({ ...h, w: h.w * 0.08 });
            } else if (Math.abs(err) <= 1.2) {
              symHits.push({ ...h, w: h.w * 0.75 });
            } else {
              symHits.push({ ...h, w: h.w * 0.20 });
            }
          }
        }
      }
    }
  }

  const symFit = solveChordBisectors(symHits);
  if (!symFit) return null;

  let fit12 = null;
  let r1 = NaN, r2 = 0, tau = 0;
  if (dotValid) {
    let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0;
    let b0 = 0, b1 = 0, b2 = 0;
    for (const h of symHits) {
      const rx = h.x - dx0, ry = h.y - dy0;
      const rd = Math.hypot(rx, ry);
      if (!(rd > 4)) continue;
      const c = rx / rd, s = ry / rd, w = h.w;
      s00 += w; s01 += w * c; s02 += w * s;
      s11 += w * c * c; s12 += w * c * s; s22 += w * s * s;
      b0 += w * rd; b1 += w * rd * c; b2 += w * rd * s;
    }
    const coef = solveDense([s00, s01, s02, s01, s11, s12, s02, s12, s22], [b0, b1, b2], 3);
    if (coef) {
      const eEst = Math.hypot(coef[1], coef[2]);
      const phi = Math.atan2(-coef[2], -coef[1]);
      const ux = Math.cos(phi), uy = Math.sin(phi);
      const deg1 = ((phi * DEG) % 360 + 360) % 360;
      const deg2 = (deg1 + 180.0) % 360.0;
      if (!isTabAngleDegObj(deg1, tab) && !isTabAngleDegObj(deg2, tab)) {
        const r1s = [], snr1s = [];
        const r1Expect = Math.max(0.52 * rEst, symFit.r - eEst);
        for (const dDeg of [-6, -3, 0, 3, 6]) {
          const angD = (deg1 + dDeg + 360) % 360;
          if (isTabAngleDegObj(angD, tab)) continue;
          const ar = angD * RAD;
          const h1 = castSingleRayOuter(
            imgData, dx0, dy0, Math.cos(ar), Math.sin(ar),
            Math.max(4, r1Expect - 6.0), r1Expect + 6.0, stats,
            { useChromaMaha, step: 0.25, rTarget: r1Expect, rTargetTol: 3.5 }
          );
          if (h1) { r1s.push(h1.r); snr1s.push(h1.snr); }
        }
        if (r1s.length >= 2) {
          r1 = medianOf(r1s);
          const p1x = dx0 + r1 * ux;
          const p1y = dy0 + r1 * uy;
          const q1x = 2 * dx0 - p1x;
          const q1y = 2 * dy0 - p1y;
          const r2Expect = Math.max(0, 2.0 * eEst);
          const r2s = [], snr2s = [];
          for (const dDeg of [-6, -3, 0, 3, 6]) {
            const angD = (deg2 + dDeg + 360) % 360;
            if (isTabAngleDegObj(angD, tab)) continue;
            const ar = angD * RAD;
            const d2Expect = r1 + r2Expect;
            const h2 = castSingleRayOuter(
              imgData, dx0, dy0, Math.cos(ar), Math.sin(ar),
              Math.max(0.52 * rEst, d2Expect - 6.0), d2Expect + 6.0, stats,
              { useChromaMaha, step: 0.25, rTarget: d2Expect, rTargetTol: 3.5 }
            );
            if (h2) { r2s.push(h2.r - r1); snr2s.push(h2.snr); }
          }
          if (r2s.length >= 2) {
            r2 = Math.max(0, medianOf(r2s));
            const p2x = q1x - r2 * ux;
            const p2y = q1y - r2 * uy;
            const o12x = 0.5 * (p1x + p2x);
            const o12y = 0.5 * (p1y + p2y);
            const R12 = 0.5 * Math.hypot(p1x - p2x, p1y - p2y);
            const minSnr12 = Math.min(medianOf(snr1s), medianOf(snr2s));
            const medSnrAll = medianOf(hits.map((h) => h.snr));
            const q12 = clamp(minSnr12 / Math.max(medSnrAll, 1e-6), 0.0, 1.0);
            if (R12 >= 0.82 * rEst && R12 <= 1.22 * rEst) {
              fit12 = { cx: o12x, cy: o12y, r: R12, q12 };
              tau = r2 / Math.max(R12, 1.0);
            }
          }
        }
      }
    }
  }

  let cxOut = symFit.cx;
  let cyOut = symFit.cy;
  let rOut = symFit.r;
  if (fit12) {
    if (useZeroTiltBlend) {
      const wTilt = smoothstep(0.08, 0.24, tau) * fit12.q12;
      const alpha = (opts.cc12Weight ?? 0.30) * wTilt;
      cxOut = alpha * fit12.cx + (1 - alpha) * symFit.cx;
      cyOut = alpha * fit12.cy + (1 - alpha) * symFit.cy;
      rOut = alpha * fit12.r + (1 - alpha) * symFit.r;
    } else {
      cxOut = 0.5 * (fit12.cx + symFit.cx);
      cyOut = 0.5 * (fit12.cy + symFit.cy);
      rOut = 0.5 * (fit12.r + symFit.r);
    }
  }

  const rimPts = [];
  const rimW = [];
  for (const h of symHits) {
    const rDev = Math.abs(Math.hypot(h.x - cxOut, h.y - cyOut) - rOut);
    if (rDev > Math.max(3.0, 0.09 * rOut)) continue;
    rimPts.push([h.x, h.y]);
    rimW.push(h.w);
  }
  const dotObs = dotValid ? { x: dx0, y: dy0 } : null;
  const pose = rimPts.length >= 12
    ? solveThirdEyePose({ rimPts, rimW, dot: dotObs }, cam, { useRing: false, useDelta: false })
    : null;
  if (!pose || !(pose.D > 80)) return null;
  const projFinal = projectPoint(cam, pose.C);
  const rFinal = (cam.f * THIRD_EYE_GEOM.R) / Math.sqrt(Math.max(pose.D * pose.D - 400.0, 1));
  return {
    ...pose,
    fittedCircle: { cx: projFinal[0], cy: projFinal[1], r: rFinal },
    ccCircle: { cx: cxOut, cy: cyOut, r: rOut },
  };
}

function applyTabAndShadowGuards(ref, cam, R, tab, stats, opts = {}) {
  if (!ref || ref.rimPts.length < 24) return ref ? ref.rimW : [];
  const wAdj = ref.rimW.slice();
  const useTabGuard = opts.useTabGuard !== false;
  const useShadowGuard = opts.useShadowGuard !== false;

  const ntPts = [], ntW = [], ntSteps = [];
  for (let i = 0; i < ref.rimPts.length; i++) {
    if (tab && tab.active && isTabAngleDegObj(ref.meta[i].angDeg, tab)) continue;
    ntPts.push(ref.rimPts[i]);
    ntW.push(ref.rimW[i]);
    ntSteps.push(ref.meta[i].stepC);
  }
  const refCone = ntPts.length >= 20 ? fitSphereConeLinear(ntPts, cam, R, ntW) : null;
  const medStep = ntSteps.length ? medianOf(ntSteps) : 10;

  if (useTabGuard && tab && tab.active && refCone && refCone.D > 80) {
    for (let i = 0; i < ref.rimPts.length; i++) {
      if (!isTabAngleDegObj(ref.meta[i].angDeg, tab)) continue;
      const p = ref.rimPts[i];
      const res = rimResidualPx(cam, refCone.C, R, pixelRay(cam, p[0], p[1]));
      if (res > 1.05 || res < -1.4 || ref.meta[i].stepC < 0.40 * medStep) {
        wAdj[i] = 0.02;
      }
    }
  }

  if (useShadowGuard && stats && stats.illumAsym > 0.22) {
    const ntMeta = ref.meta.filter((m) => !(tab && tab.active && isTabAngleDegObj(m.angDeg, tab)));
    if (ntMeta.length >= 24) {
      const lums = ntMeta.map((m) => m.lumIn).sort((a, b) => a - b);
      const lumMed = lums[Math.floor(lums.length * 0.5)];
      const bPts = [], bW = [], bSteps = [];
      for (let i = 0; i < ref.rimPts.length; i++) {
        const m = ref.meta[i];
        if (tab && tab.active && isTabAngleDegObj(m.angDeg, tab)) continue;
        if (m.lumIn >= lumMed && (m.whiteClipInFrac || 0) <= 0.25 && !(stats.illumAsym >= 0.31 && m.lumIn >= 228.0)) {
          bPts.push(ref.rimPts[i]);
          bW.push(wAdj[i]);
          bSteps.push(m.stepC);
        }
      }
      if (bPts.length >= 20) {
        const bCone = fitSphereConeLinear(bPts, cam, R, bW);
        if (bCone && bCone.D > 80) {
          const brightStep = medianOf(bSteps);
          for (let i = 0; i < ref.rimPts.length; i++) {
            const m = ref.meta[i];
            if (tab && tab.active && isTabAngleDegObj(m.angDeg, tab)) continue;
            if (m.lumIn >= lumMed) continue;
            const p = ref.rimPts[i];
            const res = rimResidualPx(cam, bCone.C, R, pixelRay(cam, p[0], p[1]));
            if (res < -0.65 || m.stepC < 0.35 * brightStep) {
              wAdj[i] = Math.max(0.02, wAdj[i] * 0.15);
            } else if (Math.abs(res) > 1.45) {
              wAdj[i] = Math.max(0.02, wAdj[i] * 0.25);
            }
          }
        }
      }
    }
  }
  return wAdj;
}

// CE-7 Pinch-Immune 82-Triple 3-Ray Tangent-Cone Consensus
function solveCone3Rays(ua, ub, uc, R) {
  const c0x = ub[1] * uc[2] - ub[2] * uc[1];
  const c0y = ub[2] * uc[0] - ub[0] * uc[2];
  const c0z = ub[0] * uc[1] - ub[1] * uc[0];
  const det = ua[0] * c0x + ua[1] * c0y + ua[2] * c0z;
  if (Math.abs(det) < 1e-7) return null;
  const inv = 1.0 / det;
  const c1x = uc[1] * ua[2] - uc[2] * ua[1];
  const c1y = uc[2] * ua[0] - uc[0] * ua[2];
  const c1z = uc[0] * ua[1] - uc[1] * ua[0];
  const c2x = ua[1] * ub[2] - ua[2] * ub[1];
  const c2y = ua[2] * ub[0] - ua[0] * ub[2];
  const c2z = ua[0] * ub[1] - ua[1] * ub[0];
  const wx = (c0x + c1x + c2x) * inv;
  const wy = (c0y + c1y + c2y) * inv;
  const wz = (c0z + c1z + c2z) * inv;
  const wn = Math.hypot(wx, wy, wz);
  if (!(wn > 1.0002)) return null;
  const cosB = 1.0 / wn;
  const sinB = Math.sqrt(Math.max(1e-12, 1.0 - cosB * cosB));
  const D = R / sinB;
  return {
    C: [(wx / wn) * D, (wy / wn) * D, (wz / wn) * D],
    D,
    ch: [wx / wn, wy / wn, wz / wn],
    beta: Math.asin(sinB),
  };
}

const EUCLID_TRIPLE_FRACS = (() => {
  const list = [];
  for (let k = 0; k < 24; k++) {
    const f0 = k / 24;
    list.push([f0, (f0 + 1 / 3) % 1, (f0 + 2 / 3) % 1]);
  }
  for (let k = 0; k < 24; k++) {
    const f0 = k / 24;
    list.push([f0, (f0 + 70 / 360) % 1, (f0 + 140 / 360) % 1]);
  }
  for (let k = 0; k < 18; k++) {
    const f0 = k / 18;
    list.push([f0, (f0 + 50 / 360) % 1, (f0 + 100 / 360) % 1]);
  }
  const bilatDegs = [
    [55, 95, 130], [45, 90, 135], [60, 115, 240], [65, 115, 300],
    [50, 100, 235], [50, 100, 305], [70, 125, 242], [70, 120, 298],
    [40, 85, 232], [45, 95, 310], [55, 125, 238], [60, 130, 302],
    [35, 90, 145], [220, 248, 305], [215, 300, 325], [75, 235, 305],
  ];
  for (const [a, b, c] of bilatDegs) {
    list.push([a / 360, b / 360, c / 360]);
  }
  return list;
})();

function sampleBallAndExteriorColors(imgData, cx, cy, r, tab) {
  const { data, width: W, height: H } = imgData;
  const ballR = [], ballG = [], ballB = [];
  const extR = [], extG = [], extB = [];
  for (let k = 0; k < 36; k++) {
    const deg = k * 10;
    const a = deg * RAD;
    const ca = Math.cos(a), sa = Math.sin(a);
    const pIn = sampleRgbBilinArr(data, W, H, cx + 0.60 * r * ca, cy + 0.60 * r * sa);
    if (pIn) {
      ballR.push(pIn[0]); ballG.push(pIn[1]); ballB.push(pIn[2]);
    }
    if (!(tab && tab.active && isTabAngleDegObj(deg, tab)) && !(deg > 245 && deg < 295)) {
      const pOut = sampleRgbBilinArr(data, W, H, cx + 1.32 * r * ca, cy + 1.32 * r * sa);
      if (pOut) {
        extR.push(pOut[0]); extG.push(pOut[1]); extB.push(pOut[2]);
      }
    }
  }
  return {
    ballRgb: ballR.length ? [medianOf(ballR), medianOf(ballG), medianOf(ballB)] : [170, 170, 170],
    extRgb: extR.length ? [medianOf(extR), medianOf(extG), medianOf(extB)] : [110, 85, 72],
  };
}

function rgbChromaDist(a, b) {
  if (!a || !b) return 999;
  const daRG = (a[0] - a[1]) - (b[0] - b[1]);
  const daGB = (a[1] - a[2]) - (b[1] - b[2]);
  const dLum = 0.25 * ((a[0] + a[1] + a[2]) / 3 - (b[0] + b[1] + b[2]) / 3);
  return Math.hypot(daRG, daGB, dLum);
}

export function detectAndMaskPinchOcclusion(imgData, refWithMeta, baseRimW, cam, R, opts = {}) {
  opts = opts || {};
  if (!validImgData(imgData) || !refWithMeta || !Array.isArray(refWithMeta.rimPts) || !Array.isArray(refWithMeta.meta)) {
    return { activated: false, rimW: baseRimW || [], pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }
  const pts = refWithMeta.rimPts;
  const meta = refWithMeta.meta;
  const n = pts.length;
  if (n < 36) return { activated: false, rimW: baseRimW, pinchArcDeg: 0, cleanInlierFrac: 1.0 };

  const tab = opts.tab || null;
  const refR = opts.refR || 0;
  const dot = opts.dot || null;
  const estSigmaPx = opts.estSigmaPx || 1.0;

  const baseCone = fitSphereConeLinear(pts, cam, R, baseRimW);
  if (!baseCone || !(baseCone.D > 80)) {
    return { activated: false, rimW: baseRimW, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }

  const rays = new Array(n);
  const scalePx = new Float64Array(n);
  const baseRes = new Float64Array(n);
  for (let i = 0; i < n; i++) {
    const u = pixelRay(cam, pts[i][0], pts[i][1]);
    rays[i] = u;
    const uz = Math.max(u[2], 0.2);
    scalePx[i] = cam.f / (uz * uz);
    baseRes[i] = rimResidualPx(cam, baseCone.C, R, u);
  }

  const nonTabRes = [];
  const stepCs = [];
  for (let i = 0; i < n; i++) {
    if (tab && tab.active && isTabAngleDegObj(meta[i].angDeg, tab)) continue;
    nonTabRes.push(Math.abs(baseRes[i]));
    stepCs.push(meta[i].stepC);
  }
  const baseMadPx = medianOf(nonTabRes) * 1.4826;
  const baseP85Px = percentileOf(nonTabRes, 0.85);
  const medStepC = Math.max(4.0, medianOf(stepCs));

  let maxOutlierRun = 0, curRun = 0;
  for (let k = 0; k < 2 * n; k++) {
    const i = k % n;
    const isTab = tab && tab.active && isTabAngleDegObj(meta[i].angDeg, tab);
    if (!isTab && Math.abs(baseRes[i]) > Math.max(0.72, 0.48 * estSigmaPx)) {
      curRun++;
      if (curRun > maxOutlierRun) maxOutlierRun = curRun;
    } else {
      curRun = 0;
    }
  }
  maxOutlierRun = Math.min(n, maxOutlierRun);
  const maxOutlierRunDeg = (maxOutlierRun / n) * 360.0;

  if (baseMadPx <= 0.52 && baseP85Px <= 0.82 && maxOutlierRunDeg < 25.0) {
    return { activated: false, rimW: baseRimW, cone: baseCone, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }
  if (maxOutlierRunDeg < 24.0) {
    return { activated: false, rimW: baseRimW, cone: baseCone, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }

  const cBaseProj = projectPoint(cam, baseCone.C);
  const rBasePx = (cam.f * R) / Math.sqrt(Math.max(baseCone.D * baseCone.D - R * R, 1.0));
  const { ballRgb, extRgb } = sampleBallAndExteriorColors(imgData, cBaseProj[0], cBaseProj[1], rBasePx, tab);
  const hasChromaSep = rgbChromaDist(ballRgb, extRgb) >= 10.0;

  const rayLooksSolidBallInside = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    if (meta[i].stepC < 0.38 * medStepC) continue;
    if (!hasChromaSep) {
      rayLooksSolidBallInside[i] = 1;
    } else if (meta[i].rgbIn) {
      const dToBall = rgbChromaDist(meta[i].rgbIn, ballRgb);
      const dToExt = rgbChromaDist(meta[i].rgbIn, extRgb);
      if (dToBall <= dToExt * 1.15 + 6.0) rayLooksSolidBallInside[i] = 1;
    }
  }

  const tauIn = Math.max(0.55, Math.min(1.05, 0.42 * estSigmaPx));
  const candidates = [baseCone];
  for (const [f0, f1, f2] of EUCLID_TRIPLE_FRACS) {
    const i0 = Math.floor(f0 * n) % n;
    const i1 = Math.floor(f1 * n) % n;
    const i2 = Math.floor(f2 * n) % n;
    if (i0 === i1 || i1 === i2 || i0 === i2) continue;
    if (tab && tab.active) {
      if (isTabAngleDegObj(meta[i0].angDeg, tab) || isTabAngleDegObj(meta[i1].angDeg, tab) || isTabAngleDegObj(meta[i2].angDeg, tab)) {
        continue;
      }
    }
    if (meta[i0].stepC < 0.28 * medStepC || meta[i1].stepC < 0.28 * medStepC || meta[i2].stepC < 0.28 * medStepC) {
      continue;
    }
    const c3 = solveCone3Rays(rays[i0], rays[i1], rays[i2], R);
    if (!c3 || !(c3.D > 80)) continue;
    const rCand = (cam.f * R) / Math.sqrt(Math.max(c3.D * c3.D - R * R, 1.0));
    if (refR > 8 && (rCand < 0.78 * refR || rCand > 1.56 * refR)) continue;
    if (dot && Number.isFinite(dot.x)) {
      const cp = projectPoint(cam, c3.C);
      if (Math.hypot(dot.x - cp[0], dot.y - cp[1]) > 0.60 * rCand * 1.15) continue;
    }
    candidates.push({ C: c3.C, D: c3.D, ch: c3.ch, beta: c3.beta });
  }

  let bestCand = null;
  let bestObj = -Infinity;
  const resBuf = new Float64Array(n);

  for (const cand of candidates) {
    const D = cand.D;
    const chx = cand.C[0] / D, chy = cand.C[1] / D, chz = cand.C[2] / D;
    const beta = Math.asin(Math.min(0.999999, R / D));
    const rCand = (cam.f * R) / Math.sqrt(Math.max(D * D - R * R, 1.0));

    let inlierScore = 0;
    let inlierCount = 0;
    let outwardViolationPen = 0;
    let octMask = 0;

    for (let i = 0; i < n; i++) {
      if (tab && tab.active && isTabAngleDegObj(meta[i].angDeg, tab)) {
        resBuf[i] = 0;
        continue;
      }
      const u = rays[i];
      const dotC = Math.max(-1, Math.min(1, u[0] * chx + u[1] * chy + u[2] * chz));
      const res = (Math.acos(dotC) - beta) * scalePx[i];
      resBuf[i] = res;

      const ar = Math.abs(res);
      if (ar <= tauIn && meta[i].stepC >= 0.25 * medStepC) {
        const uNorm = ar / tauIn;
        const wStep = Math.min(1.25, 0.55 + 0.70 * (meta[i].stepC / (medStepC + 4.0)));
        inlierScore += wStep * (1.0 - 0.55 * uNorm * uNorm);
        inlierCount++;
        const oct = Math.min(7, Math.floor((meta[i].angDeg / 360.0) * 8));
        octMask |= 1 << oct;
      } else if (res > tauIn + 0.45 && rayLooksSolidBallInside[i]) {
        outwardViolationPen += Math.min(3.2, 0.85 * (res - tauIn));
      }
    }

    if (inlierCount < Math.floor(0.42 * n)) continue;
    let octCnt = 0;
    for (let b = 0; b < 8; b++) if (octMask & (1 << b)) octCnt++;
    const spanBonus = 0.85 * octCnt;

    let scalePriorPen = 0;
    if (refR > 8) {
      const lr = Math.abs(Math.log(rCand / refR));
      if (lr > 0.28) scalePriorPen = 10.0 * (lr - 0.28);
    }

    const obj = inlierScore + spanBonus - 1.35 * outwardViolationPen - scalePriorPen;
    if (obj > bestObj) {
      bestObj = obj;
      bestCand = { C: cand.C, D: cand.D, inlierCount, res: Float64Array.from(resBuf) };
    }
  }

  if (!bestCand) {
    return { activated: false, rimW: baseRimW, cone: baseCone, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }

  const rawOut = new Uint8Array(n);
  const thrStrict = Math.max(0.75, 0.52 * estSigmaPx);
  for (let i = 0; i < n; i++) {
    if (tab && tab.active && isTabAngleDegObj(meta[i].angDeg, tab)) continue;
    if (Math.abs(bestCand.res[i]) > thrStrict) rawOut[i] = 1;
  }

  const closed = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const im1 = (i + n - 1) % n, ip1 = (i + 1) % n;
    closed[i] = rawOut[i] || (rawOut[im1] && rawOut[ip1]) ? 1 : 0;
  }

  const visited = new Uint8Array(n);
  const pinchMask = new Uint8Array(n);
  let totalPinchRays = 0;
  for (let i = 0; i < n; i++) {
    if (!closed[i] || visited[i]) continue;
    const comp = [i];
    visited[i] = 1;
    let cur = (i + 1) % n;
    while (closed[cur] && !visited[cur]) {
      visited[cur] = 1;
      comp.push(cur);
      cur = (cur + 1) % n;
    }
    let back = (i + n - 1) % n;
    while (closed[back] && !visited[back]) {
      visited[back] = 1;
      comp.unshift(back);
      back = (back + n - 1) % n;
    }
    if (comp.length >= Math.max(4, Math.round(n * 0.052))) {
      const leftPad = (comp[0] + n - 1) % n;
      const rightPad = (comp[comp.length - 1] + 1) % n;
      pinchMask[leftPad] = 1;
      pinchMask[rightPad] = 1;
      for (const idx of comp) pinchMask[idx] = 1;
    }
  }

  for (let i = 0; i < n; i++) if (pinchMask[i]) totalPinchRays++;
  const pinchArcDeg = (totalPinchRays / n) * 360.0;
  const cleanRaysRemaining = n - totalPinchRays;

  if (pinchArcDeg < 25.0 || cleanRaysRemaining < Math.floor(0.42 * n)) {
    return { activated: false, rimW: baseRimW, cone: baseCone, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }

  // Require sharp localized sector contrast: pinched arc error must be >= 2.8x clean-arc MAD
  // so uniform blur, USM ringing, or pink/warm global lighting never triggers false pinch masking!
  const pinchErrs = [];
  const cleanErrs = [];
  for (let i = 0; i < n; i++) {
    if (tab && tab.active && isTabAngleDegObj(meta[i].angDeg, tab)) continue;
    const ar = Math.abs(bestCand.res[i]);
    if (pinchMask[i]) pinchErrs.push(ar);
    else cleanErrs.push(ar);
  }
  const cleanMad = Math.max(0.18, medianOf(cleanErrs) * 1.4826);
  const pinchMed = medianOf(pinchErrs);
  if (cleanMad > 0.52 || pinchMed < Math.max(1.25, 2.8 * cleanMad)) {
    return { activated: false, rimW: baseRimW, cone: baseCone, pinchArcDeg: 0, cleanInlierFrac: 1.0 };
  }

  const newW = baseRimW.slice();
  for (let i = 0; i < n; i++) {
    if (pinchMask[i]) {
      newW[i] = 0.001;
    } else if (Math.abs(bestCand.res[i]) > thrStrict * 1.45) {
      newW[i] *= 0.15;
    }
  }

  const cleanCone = fitSphereConeLinear(pts, cam, R, newW) || bestCand;
  return {
    activated: true,
    rimW: newW,
    cone: cleanCone,
    pinchArcDeg,
    cleanInlierFrac: cleanRaysRemaining / n,
  };
}

// ============================================================================
// 7. BLUR-ADAPTIVE INNER IRIS CIRCLE-CASTING & PONCELET COAXAL TRIAD GATE
// ============================================================================

const N_ANG_IN = 72;
const COS_IN = new Float64Array(N_ANG_IN);
const SIN_IN = new Float64Array(N_ANG_IN);
for (let k = 0; k < N_ANG_IN; k++) {
  const a = (k / N_ANG_IN) * TWO_PI;
  COS_IN[k] = Math.cos(a);
  SIN_IN[k] = Math.sin(a);
}

function runInnerCircleCastBlurAware(imgData, startX, startY, r0, dotPt, ballCtr, excludeDot, estSigmaPx = 1.0) {
  const { data, width: W, height: H } = imgData;
  if (!(r0 >= 10)) return null;
  const stepPx = Math.max(0.35, Math.min(0.65, 0.014 * r0));
  const isBlurred = estSigmaPx >= 1.65;
  const hDip = Math.max(1.0, isBlurred ? 1.35 * estSigmaPx : 0, Math.min(3.4, 0.042 * r0));
  const djD = Math.max(1, Math.round(hDip / stepPx));
  const hTr = Math.max(1.3, isBlurred ? Math.min(0.145 * r0, 1.85 * estSigmaPx) : 0, Math.min(4.6, 0.068 * r0));
  const djTr = Math.max(2, Math.round(hTr / stepPx));
  const pad = Math.max(djTr, djD);

  const rStart = Math.max(2.0, 0.16 * r0);
  const rEnd = 0.74 * r0;
  const nR = Math.floor((rEnd - rStart) / stepPx) + 1;
  if (nR < 2 * pad + 8) return null;
  const rs = new Float64Array(nR);
  const rn = new Float64Array(nR);
  for (let j = 0; j < nR; j++) {
    rs[j] = rStart + j * stepPx;
    rn[j] = (rs[j] - rStart) / Math.max(rEnd - rStart, 1e-6) - 0.5;
  }

  const maxBallR2 = (0.94 * r0) * (0.94 * r0);
  const minDotR2 = excludeDot && dotPt ? Math.max(2.4, 0.135 * r0) ** 2 : 0.0;

  const sampleAndDetrend = (cxP, cyP, finMax, foutMin) => {
    const L = new Float64Array(nR * N_ANG_IN);
    const ok = new Uint8Array(nR * N_ANG_IN);
    for (let j = 0; j < nR; j++) {
      const rr = rs[j], row = j * N_ANG_IN;
      for (let k = 0; k < N_ANG_IN; k++) {
        const px = cxP + rr * COS_IN[k], py = cyP + rr * SIN_IN[k];
        if (ballCtr) {
          const dx = px - ballCtr[0], dy = py - ballCtr[1];
          if (dx * dx + dy * dy > maxBallR2) continue;
        }
        if (minDotR2 > 0) {
          const ddx = px - dotPt.x, ddy = py - dotPt.y;
          if (ddx * ddx + ddy * ddy < minDotR2) continue;
        }
        const v = sampleLumBilin(data, W, H, px, py);
        if (v < 0) continue;
        L[row + k] = v;
        ok[row + k] = 1;
      }
    }
    const Lsm = new Float64Array(nR * N_ANG_IN);
    const validLums = [];
    for (let j = 0; j < nR; j++) {
      const row = j * N_ANG_IN;
      for (let k = 0; k < N_ANG_IN; k++) {
        if (!ok[row + k]) continue;
        const kp = (k + N_ANG_IN - 1) % N_ANG_IN, kn = (k + 1) % N_ANG_IN;
        let wt = 0.5, acc = 0.5 * L[row + k];
        if (ok[row + kp]) { wt += 0.25; acc += 0.25 * L[row + kp]; }
        if (ok[row + kn]) { wt += 0.25; acc += 0.25 * L[row + kn]; }
        const val = acc / wt;
        Lsm[row + k] = val;
        validLums.push(val);
      }
    }
    const Lres = new Float64Array(nR * N_ANG_IN);
    for (let k = 0; k < N_ANG_IN; k++) {
      const fitMask = (useFlank) => {
        const A = new Float64Array(9), b = new Float64Array(3);
        let cnt = 0;
        for (let j = 0; j < nR; j++) {
          if (!ok[j * N_ANG_IN + k]) continue;
          if (useFlank && rs[j] > finMax && rs[j] < foutMin) continue;
          const u = rn[j], u2 = u * u, y = Lsm[j * N_ANG_IN + k];
          A[0] += 1; A[1] += u; A[2] += u2;
          A[4] += u2; A[5] += u2 * u; A[8] += u2 * u2;
          b[0] += y; b[1] += u * y; b[2] += u2 * y;
          cnt++;
        }
        if (cnt < 6) return null;
        A[3] = A[1]; A[6] = A[2]; A[7] = A[5];
        A[0] += 1e-4; A[4] += 1e-4; A[8] += 1e-4;
        return solve3x3Fast(A, b);
      };
      const c = fitMask(true) || fitMask(false);
      if (!c) continue;
      for (let j = 0; j < nR; j++) {
        const idx = j * N_ANG_IN + k;
        if (!ok[idx]) continue;
        const u = rn[j];
        Lres[idx] = Lsm[idx] - (c[0] + c[1] * u + c[2] * u * u);
      }
    }
    return { Lsm, Lres, ok, validLums };
  };

  const computeMaps = (Lsm, ok) => {
    const nS = nR - 2 * pad;
    const trough = new Float64Array(nS * N_ANG_IN);
    for (let js = 0; js < nS; js++) {
      const j = js + pad;
      for (let k = 0; k < N_ANG_IN; k++) {
        const idx = j * N_ANG_IN + k, outIdx = js * N_ANG_IN + k;
        if (!ok[idx]) continue;
        const idxTin = (j - djTr) * N_ANG_IN + k, idxTout = (j + djTr) * N_ANG_IN + k;
        if (ok[idxTin] && ok[idxTout]) {
          const dIn = Lsm[idxTin] - Lsm[idx], dOut = Lsm[idxTout] - Lsm[idx];
          const msh = Math.min(dIn, dOut);
          if (msh > 0) trough[outIdx] = 0.5 * (dIn + dOut) * Math.min(1.0, msh / (isBlurred ? 2.5 : 3.5));
        }
      }
    }
    return { trough, nS };
  };

  const g1 = sampleAndDetrend(startX, startY, 0.31 * r0, 0.60 * r0);
  if (g1.validLums.length < 80) return null;
  const ballLum = Math.max(20.0, percentileOf(g1.validLums, 0.75));
  const m1 = computeMaps(g1.Lsm, g1.ok);
  const nS = m1.nS;
  const rsS = new Float64Array(nS);
  for (let js = 0; js < nS; js++) rsS[js] = rs[js + pad];

  let jb0 = -1, jb1 = -1;
  for (let js = 0; js < nS; js++) {
    if (rsS[js] >= 0.33 * r0 && jb0 < 0) jb0 = js;
    if (rsS[js] <= 0.57 * r0) jb1 = js;
  }
  if (jb0 < 0 || jb1 - jb0 < 3) return null;

  const rayMaxTr = [];
  for (let k = 0; k < N_ANG_IN; k++) {
    let mx = 0;
    for (let js = jb0; js <= jb1; js++) {
      const v = m1.trough[js * N_ANG_IN + k];
      if (v > mx) mx = v;
    }
    rayMaxTr.push(mx);
  }
  const medTr = medianOf(rayMaxTr);
  const p25Tr = percentileOf(rayMaxTr, 0.25);
  const relThr = isBlurred ? 0.105 : 0.16;
  const absThr = isBlurred ? 5.2 : 6.0;
  const p25Thr = isBlurred ? 0.055 : 0.08;
  const isInked = medTr / ballLum >= relThr && medTr >= absThr && p25Tr / ballLum >= p25Thr;
  if (!isInked) return null;

  const vBest = new Float64Array(N_ANG_IN);
  const rBest = new Float64Array(N_ANG_IN);
  const strong = new Uint8Array(N_ANG_IN);
  let strongCnt = 0;
  const thr = Math.max(2.6, 0.22 * medTr);
  for (let k = 0; k < N_ANG_IN; k++) {
    let bv = -1, bj = jb0;
    for (let js = jb0; js <= jb1; js++) {
      const v = m1.trough[js * N_ANG_IN + k];
      if (v > bv) { bv = v; bj = js; }
    }
    vBest[k] = bv; rBest[k] = rsS[bj];
    if (bv >= thr) { strong[k] = 1; strongCnt++; }
  }
  if (strongCnt < 16) return null;

  const strongRs = [], ptsAll = new Array(N_ANG_IN);
  for (let k = 0; k < N_ANG_IN; k++) {
    ptsAll[k] = [startX + rBest[k] * COS_IN[k], startY + rBest[k] * SIN_IN[k]];
    if (strong[k]) strongRs.push(rBest[k]);
  }
  const rMed = medianOf(strongRs);
  const mad = Math.max(1.2, medianOf(strongRs.map((v) => Math.abs(v - rMed))) * 1.4826);
  const keepPts = [], keepW = [];
  for (let k = 0; k < N_ANG_IN; k++) {
    if (strong[k] && Math.abs(rBest[k] - rMed) <= Math.max(2.4, 2.6 * mad)) {
      keepPts.push(ptsAll[k]);
      keepW.push(vBest[k]);
    }
  }
  if (keepPts.length < 12) return null;
  let seedFit = fitEllipseAlgebraic(keepPts, keepW);
  if (!seedFit || !(seedFit.a_maj >= 0.35 * r0 && seedFit.a_maj <= 0.57 * r0)) {
    seedFit = { center: { x: startX, y: startY }, a_maj: rMed, b_min: rMed, theta: 0.0 };
  }

  let icx = seedFit.center.x, icy = seedFit.center.y;
  if (Math.hypot(icx - startX, icy - startY) > 0.25 * r0) { icx = startX; icy = startY; }

  const g2 = sampleAndDetrend(icx, icy, 0.68 * seedFit.b_min, 1.30 * seedFit.a_maj);
  const m2 = computeMaps(g2.Lsm, g2.ok);
  const ct = Math.cos(seedFit.theta), st = Math.sin(seedFit.theta);
  const rSeedRay = new Float64Array(N_ANG_IN);
  for (let k = 0; k < N_ANG_IN; k++) {
    const ce = ct * COS_IN[k] + st * SIN_IN[k], se = -st * COS_IN[k] + ct * SIN_IN[k];
    rSeedRay[k] = 1.0 / Math.hypot(ce / Math.max(seedFit.a_maj, 1), se / Math.max(seedFit.b_min, 1));
  }

  const scoreGrid = new Float64Array(nS * N_ANG_IN);
  const bandW = Math.max(2.4, 0.13 * r0);
  for (let js = 0; js < nS; js++) {
    for (let k = 0; k < N_ANG_IN; k++) {
      if (Math.abs(rsS[js] - rSeedRay[k]) <= bandW) scoreGrid[js * N_ANG_IN + k] = m2.trough[js * N_ANG_IN + k];
    }
  }
  const minPk = Math.max(2.2, (isBlurred ? 0.038 : 0.05) * ballLum);

  const rayPts = [], rayWts = [], rayAngs = [];
  for (let k = 0; k < N_ANG_IN; k++) {
    let bestJ = -1, bestVal = minPk;
    for (let js = 1; js < nS - 1; js++) {
      const m = scoreGrid[js * N_ANG_IN + k];
      const mp = scoreGrid[(js - 1) * N_ANG_IN + k];
      const mn = scoreGrid[(js + 1) * N_ANG_IN + k];
      if (m >= bestVal && m >= mp && m >= mn && (m > mp || m > mn)) { bestVal = m; bestJ = js; }
    }
    if (bestJ < 0) continue;
    const mp = scoreGrid[(bestJ - 1) * N_ANG_IN + k];
    const m = scoreGrid[bestJ * N_ANG_IN + k];
    const mn = scoreGrid[(bestJ + 1) * N_ANG_IN + k];
    const den = mp - 2 * m + mn;
    const dsOff = Math.abs(den) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (mp - mn)) / den)) : 0;
    const rr = rsS[bestJ] + dsOff * stepPx;
    rayPts.push([icx + rr * COS_IN[k], icy + rr * SIN_IN[k]]);
    rayWts.push(m / (m + 10.0));
    rayAngs.push((k / N_ANG_IN) * 360.0);
  }
  if (rayPts.length < 18) return null;

  let cur = seedFit, tol = Math.max(1.0, Math.min(2.2, 0.045 * r0)), finalIdx = null;
  for (let ps = 0; ps < 3; ps++) {
    let errs = rayPts.map((p) => ellipseSampsonDistPx(cur, p[0], p[1]));
    let idx = [];
    for (let i = 0; i < rayPts.length; i++) if (errs[i] <= tol) idx.push(i);
    if (idx.length < 16 && ps === 0) {
      const ref0 = fitEllipseAlgebraic(rayPts, rayWts);
      if (ref0) {
        cur = ref0;
        errs = rayPts.map((p) => ellipseSampsonDistPx(cur, p[0], p[1]));
        idx = [];
        for (let i = 0; i < rayPts.length; i++) if (errs[i] <= tol) idx.push(i);
      }
    }
    if (idx.length < 16) return null;
    const ptsM = idx.map((i) => rayPts[i]);
    const wtsM = idx.map((i) => {
      const u = errs[i] / Math.max(tol, 1e-6);
      return rayWts[i] * (0.25 + 0.75 * (u < 1 ? (1 - u * u) ** 2 : 0.05));
    });
    const ref = fitEllipseAlgebraic(ptsM, wtsM);
    if (!ref || !(ref.a_maj >= 0.36 * r0 && ref.a_maj <= 0.57 * r0 && ref.b_min >= 0.65 * ref.a_maj && ref.b_min <= ref.a_maj * 1.001)) break;
    cur = ref;
    finalIdx = idx;
    if (ps === 1) tol = Math.max(0.45, Math.min(tol, 2.8 * Math.max(medianOf(idx.map((i) => errs[i])), 0.14)));
  }
  if (!finalIdx || finalIdx.length < 18) return null;

  const finalPts = finalIdx.map((i) => rayPts[i]);
  const finalWts = finalIdx.map((i) => rayWts[i]);
  const sortedAng = finalIdx.map((i) => rayAngs[i]).sort((a, b) => a - b);
  let maxGap = 0;
  for (let i = 0; i < sortedAng.length; i++) {
    const nxt = i + 1 < sortedAng.length ? sortedAng[i + 1] : sortedAng[0] + 360.0;
    maxGap = Math.max(maxGap, nxt - sortedAng[i]);
  }
  const arcDeg = Math.max(0, 360.0 - maxGap);
  let errSq = 0;
  for (const p of finalPts) { const e = ellipseSampsonDistPx(cur, p[0], p[1]); errSq += e * e; }
  const rmsPx = Math.sqrt(errSq / finalPts.length);

  const detected = finalPts.length >= 24 && arcDeg >= 190.0 && rmsPx <= Math.max(1.25, 0.034 * r0);
  return {
    detected,
    isInked: true,
    center: cur.center,
    a_maj: cur.a_maj,
    b_min: cur.b_min,
    theta: cur.theta,
    tiltDeg: Math.acos(Math.max(0, Math.min(1, cur.b_min / Math.max(cur.a_maj, 1e-6)))) * DEG,
    inlierCount: finalPts.length,
    arcDeg,
    rmsPx,
    inlierPts: finalPts,
    inlierW: finalWts,
  };
}

function verifyInkedIrisFlanksV23(imgData, inner, cxOut, cyOut, rOut, estSigmaPx = 1.0) {
  if (!inner || !inner.detected || !inner.isInked) return false;
  const isBlurred = estSigmaPx >= 1.65;
  const maxRatio = isBlurred ? 0.555 : 0.52;
  if (!(inner.a_maj >= 0.39 * rOut && inner.a_maj <= maxRatio * rOut)) return false;
  if (!(inner.b_min >= 0.68 * inner.a_maj && inner.b_min <= inner.a_maj * 1.01)) return false;
  if (Math.hypot(inner.center.x - cxOut, inner.center.y - cyOut) > 0.46 * rOut) return false;

  const { data, width: W, height: H } = imgData;
  const ct = Math.cos(inner.theta);
  const st = Math.sin(inner.theta);
  const fIn = isBlurred ? Math.max(0.58, 1.0 - Math.max(0.28, (1.85 * estSigmaPx) / Math.max(inner.a_maj, 8))) : 0.72;
  const fOut = isBlurred ? Math.min(1.42, 1.0 + Math.max(0.30, (1.85 * estSigmaPx) / Math.max(inner.a_maj, 8))) : 1.30;
  const depths = [];
  const flankLums = [];
  const nChk = 36;
  for (let k = 0; k < nChk; k++) {
    const a = (k / nChk) * TWO_PI;
    const ex = inner.a_maj * Math.cos(a);
    const ey = inner.b_min * Math.sin(a);
    const gx = ct * ex - st * ey;
    const gy = st * ex + ct * ey;
    const pInX = inner.center.x + fIn * gx;
    const pInY = inner.center.y + fIn * gy;
    const pOnX = inner.center.x + 1.00 * gx;
    const pOnY = inner.center.y + 1.00 * gy;
    const pOutX = inner.center.x + fOut * gx;
    const pOutY = inner.center.y + fOut * gy;
    if (Math.hypot(pOutX - cxOut, pOutY - cyOut) > (isBlurred ? 0.90 : 0.88) * rOut) continue;
    const lIn = sampleLumBilin(data, W, H, pInX, pInY);
    const lOn = sampleLumBilin(data, W, H, pOnX, pOnY);
    const lOut = sampleLumBilin(data, W, H, pOutX, pOutY);
    if (lIn < 0 || lOn < 0 || lOut < 0) continue;
    depths.push(Math.min(lIn, lOut) - lOn);
    flankLums.push(0.5 * (lIn + lOut));
  }
  if (depths.length < 18) return false;
  const ballRef = Math.max(25.0, percentileOf(flankLums, 0.75));
  const medDepth = medianOf(depths);
  const p25Depth = percentileOf(depths, 0.25);
  if (isBlurred) {
    return medDepth >= 5.2 && medDepth / ballRef >= 0.098 && p25Depth / ballRef >= 0.055;
  }
  return medDepth >= 6.5 && medDepth / ballRef >= 0.14 && p25Depth / ballRef >= 0.085;
}

function detectDotInsideIris(imgData, inner, rOuterEst) {
  const { data, width: W, height: H } = imgData;
  const cx = inner.center.x, cy = inner.center.y;
  const rSearch = Math.max(3.5, 0.45 * inner.a_maj);
  const dr = Math.max(1.4, 0.08 * rOuterEst);
  const rOut = 2.5 * dr, rIn2 = (1.6 * dr) ** 2, roi = Math.ceil(rOut);
  const x0 = Math.max(1, Math.floor(cx - rSearch - roi)), x1 = Math.min(W - 2, Math.ceil(cx + rSearch + roi));
  const y0 = Math.max(1, Math.floor(cy - rSearch - roi)), y1 = Math.min(H - 2, Math.ceil(cy + rSearch + roi));
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1;
  if (bw <= 2 * roi + 2 || bh <= 2 * roi + 2) return null;
  const lum = new Float32Array(bw * bh);
  for (let y = y0; y <= y1; y++) for (let x = x0; x <= x1; x++) {
    const idx = (y * W + x) * 4;
    lum[(y - y0) * bw + (x - x0)] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
  }
  const discO = [], annO = [];
  for (let oy = -roi; oy <= roi; oy++) for (let ox = -roi; ox <= roi; ox++) {
    const d2 = ox * ox + oy * oy;
    if (d2 <= dr * dr) discO.push(oy * bw + ox);
    else if (d2 >= rIn2 && d2 <= rOut * rOut) annO.push(oy * bw + ox);
  }
  if (!discO.length || !annO.length) return null;
  let bestScore = -Infinity, bx = -1, by = -1, bestSur = 0, bestDiff = 0;
  for (let y = roi; y < bh - roi; y++) for (let x = roi; x < bw - roi; x++) {
    if ((x + x0 - cx) ** 2 + (y + y0 - cy) ** 2 > rSearch * rSearch) continue;
    const k = y * bw + x;
    let sd = 0, sa = 0;
    for (const o of discO) sd += lum[k + o];
    for (const o of annO) sa += lum[k + o];
    const md = sd / discO.length, ma = sa / annO.length, diff = ma - md;
    const rel = diff / Math.max(ma, 15.0);
    if (diff > 5.0 && rel > bestScore) { bestScore = rel; bestDiff = diff; bestSur = ma; bx = x; by = y; }
  }
  if (!(bestScore > 0.12 && bestDiff > 6.0)) return null;
  const localThresh = bestSur - 0.35 * bestDiff, rr = Math.max(2.2, 1.5 * dr);
  let sumW = 0, sumX = 0, sumY = 0, cnt = 0;
  for (let y = Math.max(0, Math.floor(by - rr)); y <= Math.min(bh - 1, Math.ceil(by + rr)); y++) {
    for (let x = Math.max(0, Math.floor(bx - rr)); x <= Math.min(bw - 1, Math.ceil(bx + rr)); x++) {
      if ((x - bx) ** 2 + (y - by) ** 2 > rr * rr) continue;
      const v = localThresh - lum[y * bw + x];
      if (v > 0) { sumW += v * v; sumX += v * v * (x + x0); sumY += v * v * (y + y0); cnt++; }
    }
  }
  if (cnt < 3 || !(sumW > 1e-6)) return null;
  return { x: sumX / sumW, y: sumY / sumW, detected: true };
}

function predictedOuterRadiusFromIris(inner, cam, rhoEff = 8.96, geom = THIRD_EYE_GEOM) {
  const R = geom.R ?? 20.0;
  const ringD = geom.ringD ?? 17.58;
  const cosT = Math.max(0.80, Math.min(1.0, inner.b_min / Math.max(inner.a_maj, 1e-6)));
  let rOut = inner.a_maj / (rhoEff / R);
  for (let it = 0; it < 3; it++) {
    const D = R * Math.hypot(cam.f / Math.max(rOut, 5), 1.0);
    const eta = (rhoEff / R) * (Math.sqrt(Math.max(1, D * D - R * R)) / Math.max(D - ringD * cosT, 50));
    rOut = inner.a_maj / eta;
  }
  return rOut;
}

function solveInnerRingOnlyPose(inner, dotUse, cam, rhoEff = 8.96, geom = THIRD_EYE_GEOM) {
  if (!inner || !inner.detected || !inner.inlierPts || inner.inlierPts.length < 16) return null;
  const G = { ...THIRD_EYE_GEOM, ...(geom || {}) };
  const R = G.R;
  const rPred = predictedOuterRadiusFromIris(inner, cam, rhoEff, G);
  const D0 = R * Math.hypot(cam.f / Math.max(rPred, 5), 1.0);
  const uC = pixelRay(cam, inner.center.x, inner.center.y);
  let p = [uC[0] * D0, uC[1] * D0, uC[2] * D0, 0, 0];
  const n0 = [-uC[0], -uC[1], -uC[2]];
  const [t1, t2] = tangentBasis(n0);
  const axisOf = (a, b) => unit3([n0[0] + a * t1[0] + b * t2[0], n0[1] + a * t1[1] + b * t2[1], n0[2] + a * t1[2] + b * t2[2]]);
  const cosT = Math.max(0.75, Math.min(1.0, inner.b_min / Math.max(inner.a_maj, 1e-6)));
  const sinT = Math.sqrt(Math.max(0, 1 - cosT * cosT));
  let tx = -Math.sin(inner.theta), ty = Math.cos(inner.theta);
  if (dotUse) {
    const ddx = dotUse.x - inner.center.x, ddy = dotUse.y - inner.center.y;
    if (Math.hypot(ddx, ddy) > 0.25 && tx * ddx + ty * ddy < 0) { tx = -tx; ty = -ty; }
  }
  p[3] = sinT * (tx * t1[0] + ty * t1[1]);
  p[4] = sinT * (tx * t2[0] + ty * t2[1]);
  const nInit = axisOf(p[3], p[4]);
  const P0 = [uC[0] * (D0 - G.ringD * cosT), uC[1] * (D0 - G.ringD * cosT), uC[2] * (D0 - G.ringD * cosT)];
  p[0] = P0[0] - G.ringD * nInit[0];
  p[1] = P0[1] - G.ringD * nInit[1];
  p[2] = P0[2] - G.ringD * nInit[2];

  const ringPts = inner.inlierPts, ringW = inner.inlierW;
  const sRing = 0.25, sDot = 0.35, ringScaleW = 1.0 / Math.sqrt(ringPts.length / 48.0);
  const resFn = (pp) => {
    const C = [pp[0], pp[1], pp[2]], n = axisOf(pp[3], pp[4]);
    const P = [C[0] + G.ringD * n[0], C[1] + G.ringD * n[1], C[2] + G.ringD * n[2]];
    const Q = circleImageConic(cam, P, n, rhoEff);
    const out = [];
    for (let i = 0; i < ringPts.length; i++) {
      out.push((Q ? conicSampsonPx(Q, ringPts[i][0], ringPts[i][1]) / sRing : 50.0) * Math.sqrt(ringW[i]) * ringScaleW);
    }
    if (dotUse) {
      const Pd = [C[0] + G.dotR * n[0], C[1] + G.dotR * n[1], C[2] + G.dotR * n[2]];
      const pr = projectPoint(cam, Pd);
      out.push((pr[0] - dotUse.x) / sDot);
      out.push((pr[1] - dotUse.y) / sDot);
    }
    out.push(pp[3] * 0.2);
    out.push(pp[4] * 0.2);
    return out;
  };

  const steps = [0.04, 0.04, 0.15, 5e-4, 5e-4];
  let cur = resFn(p), cost = cur.reduce((s, v) => s + v * v, 0), lam = 1e-2;
  for (let it = 0; it < 20; it++) {
    const m = cur.length, J = new Float64Array(m * 5);
    for (let k = 0; k < 5; k++) {
      const pk = p.slice(); pk[k] += steps[k]; const rk = resFn(pk);
      for (let i = 0; i < m; i++) J[i * 5 + k] = (rk[i] - cur[i]) / steps[k];
    }
    const JtJ = new Array(25).fill(0), Jtr = new Array(5).fill(0);
    for (let i = 0; i < m; i++) for (let a = 0; a < 5; a++) {
      const ja = J[i * 5 + a]; Jtr[a] += ja * cur[i];
      for (let b = a; b < 5; b++) JtJ[a * 5 + b] += ja * J[i * 5 + b];
    }
    for (let a = 0; a < 5; a++) for (let b = 0; b < a; b++) JtJ[a * 5 + b] = JtJ[b * 5 + a];
    let imp = false;
    for (let tr = 0; tr < 6; tr++) {
      const A = JtJ.slice(); for (let a = 0; a < 5; a++) A[a * 5 + a] += lam * Math.max(A[a * 5 + a], 1e-6);
      const dx = solveDense(A, Jtr.map((v) => -v), 5);
      if (!dx) { lam *= 10; continue; }
      const pn = p.map((v, i) => v + dx[i]);
      if (!(pn[2] > 100 && pn[2] < 2000)) { lam *= 10; continue; }
      const rn = resFn(pn), cn = rn.reduce((s, v) => s + v * v, 0);
      if (cn < cost) { p = pn; cur = rn; const rel = (cost - cn) / Math.max(cost, 1e-12); cost = cn; lam = Math.max(lam / 4, 1e-6); imp = true; if (rel < 1e-8) it = 99; break; }
      lam *= 8;
    }
    if (!imp) break;
  }
  const C = [p[0], p[1], p[2]], n = axisOf(p[3], p[4]), D = norm3(C);
  const toCam = unit3([-C[0], -C[1], -C[2]]);
  const tiltDeg = Math.acos(Math.max(-1, Math.min(1, dot3(n, toCam)))) * DEG;
  const contact = [C[0] - G.baseOffset * n[0], C[1] - G.baseOffset * n[1], C[2] - G.baseOffset * n[2]];
  const prC = projectPoint(cam, C);
  return {
    C,
    n,
    D,
    tiltDeg,
    rimBiasPx: 0.0,
    contactDepthMm: contact[2],
    contactMm: contact,
    coneC: C,
    ringRmsPx: inner.rmsPx ?? null,
    usedRing: true,
    usedDot: !!dotUse,
    nRim: 0,
    nRing: ringPts.length,
    fittedCircle: { cx: prC[0], cy: prC[1], r: (cam.f * R) / Math.sqrt(Math.max(D * D - R * R, 1)) },
  };
}

// CE-2 Poncelet Coaxal Limit-Point `L1` Coarse Dot Sanity Gate (`<= 3.5 px`)
function crossRatio1D(a, b, c, d) {
  const den = (a - d) * (b - c);
  return Math.abs(den) > 1e-12 ? ((a - c) * (b - d)) / den : NaN;
}

function theoreticalFivePoints(thetaRad, kappa, R = THIRD_EYE_GEOM.R) {
  const scale = R / THIRD_EYE_GEOM.R;
  const Dc = kappa * R;
  const c = Math.cos(thetaRad);
  const s = Math.sin(thetaRad);
  const dR = THIRD_EYE_GEOM.ringD * scale;
  const rho = THIRD_EYE_GEOM.ringRho * scale;
  const dD = THIRD_EYE_GEOM.dotR * scale;
  const uP1 = R / Math.sqrt(Math.max(1.0, Dc * Dc - R * R));
  const uP2 = -uP1;
  const uI1 = (dR * s + rho * c) / (Dc - dR * c + rho * s);
  const uI2 = (dR * s - rho * c) / (Dc - dR * c - rho * s);
  const uD = (dD * s) / (Dc - dD * c);
  return [uP2, uI2, uD, uI1, uP1];
}

export function evaluateCoaxalTriad(cam, C_out, inner, dotPt, R = THIRD_EYE_GEOM.R) {
  if (!validCam(cam, 10.0) || !Array.isArray(C_out)) return null;
  const Dc = norm3(C_out);
  if (!(Dc > R * 1.1) || !inner || !inner.inlierPts || inner.inlierPts.length < 16) return null;
  const scale = R / THIRD_EYE_GEOM.R;
  const lam0 = LAMBDA_PONCELET_0 * scale;
  const cHat = [C_out[0] / Dc, C_out[1] / Dc, C_out[2] / Dc];
  const helper = Math.abs(cHat[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  const e1 = unit3(cross3(helper, cHat));
  const e2 = cross3(cHat, e1);

  const toGnomonic = (px, py) => {
    const u = pixelRay(cam, px, py);
    const uz = Math.max(1e-6, dot3(u, cHat));
    return [(cam.f * dot3(u, e1)) / uz, (cam.f * dot3(u, e2)) / uz];
  };
  const fromGnomonic = (gx, gy) => {
    const dir = [
      cHat[0] + (gx / cam.f) * e1[0] + (gy / cam.f) * e2[0],
      cHat[1] + (gx / cam.f) * e1[1] + (gy / cam.f) * e2[1],
      cHat[2] + (gx / cam.f) * e1[2] + (gy / cam.f) * e2[2],
    ];
    return projectPoint(cam, dir);
  };

  const rOutGno = (cam.f * R) / Math.sqrt(Math.max(1.0, Dc * Dc - R * R));
  const gPts = inner.inlierPts.map((p) => toGnomonic(p[0], p[1]));
  const fitIn = fitEllipseAlgebraic(gPts, inner.inlierW);
  if (!fitIn) return null;

  const oIn = [fitIn.center.x, fitIn.center.y];
  const deltaIn = Math.hypot(oIn[0], oIn[1]);
  const wPonc = deltaIn > 0.05 ? [oIn[0] / deltaIn, oIn[1] / deltaIn] : [1.0, 0.0];
  const ct = Math.cos(fitIn.theta);
  const st = Math.sin(fitIn.theta);
  const radiusAlong = (wx, wy) => {
    const ce = ct * wx + st * wy;
    const se = -st * wx + ct * wy;
    return 1.0 / Math.hypot(ce / Math.max(fitIn.a_maj, 1e-4), se / Math.max(fitIn.b_min, 1e-4));
  };
  const rInPar = radiusAlong(wPonc[0], wPonc[1]);

  let thetaPonceletRad = 0;
  let dPredPx = fromGnomonic(0, 0);

  if (deltaIn > 0.03 && deltaIn + rInPar < rOutGno * 0.995) {
    const sRad = (rOutGno * rOutGno - rInPar * rInPar + deltaIn * deltaIn) / (2.0 * deltaIn);
    const hL = Math.sqrt(Math.max(0.0, sRad * sRad - rOutGno * rOutGno));
    const sL1 = sRad - hL;
    const uL1 = sL1 / cam.f;
    const arg0 = Math.min(0.999, (Dc * uL1) / (lam0 * Math.hypot(1.0, uL1)));
    const th0 = Math.max(0.0, Math.asin(arg0) - Math.atan(uL1));
    let lam1 = lam0;
    if (th0 > 0.01) {
      const pts0 = theoreticalFivePoints(th0, Dc / R, R);
      const mb = 0.5 * (pts0[1] + pts0[3]);
      const pb = pts0[1] * pts0[3];
      const pa = pts0[0] * pts0[4];
      if (Math.abs(mb) > 1e-9) {
        const S = (pb - pa) / mb;
        const P = -pa;
        const disc = Math.max(0.0, S * S - 4.0 * P);
        const l1a = 0.5 * (S - Math.sqrt(disc));
        const l1b = 0.5 * (S + Math.sqrt(disc));
        const uL1Th = Math.abs(l1a - mb) < Math.abs(l1b - mb) ? l1a : l1b;
        lam1 = (Dc * uL1Th) / (Math.sin(th0) + uL1Th * Math.cos(th0));
      }
    }
    const arg1 = Math.min(0.999, (Dc * uL1) / (lam1 * Math.hypot(1.0, uL1)));
    thetaPonceletRad = Math.max(0.0, Math.asin(arg1) - Math.atan(uL1));
    const dotRScaled = THIRD_EYE_GEOM.dotR * scale;
    const sDPred = cam.f * ((dotRScaled * Math.sin(thetaPonceletRad)) / (Dc - dotRScaled * Math.cos(thetaPonceletRad)));
    dPredPx = fromGnomonic(sDPred * wPonc[0], sDPred * wPonc[1]);
  }

  let wAxis = wPonc;
  if (dotPt && Number.isFinite(dotPt.x)) {
    const gDot = toGnomonic(dotPt.x, dotPt.y);
    if (Math.hypot(gDot[0], gDot[1]) > 0.35) {
      const sx = oIn[0] + gDot[0];
      const sy = oIn[1] + gDot[1];
      const sn = Math.hypot(sx, sy);
      if (sn > 0.1) wAxis = [sx / sn, sy / sn];
    }
  }
  const rInAxis = radiusAlong(wAxis[0], wAxis[1]);
  const sCtrIn = oIn[0] * wAxis[0] + oIn[1] * wAxis[1];
  const pxP2 = fromGnomonic(-rOutGno * wAxis[0], -rOutGno * wAxis[1]);
  const pxI2 = fromGnomonic((sCtrIn - rInAxis) * wAxis[0], (sCtrIn - rInAxis) * wAxis[1]);
  const pxI1 = fromGnomonic((sCtrIn + rInAxis) * wAxis[0], (sCtrIn + rInAxis) * wAxis[1]);
  const pxP1 = fromGnomonic(+rOutGno * wAxis[0], +rOutGno * wAxis[1]);
  const lDir = unit3([pxP1[0] - pxP2[0], pxP1[1] - pxP2[1], 0]);
  const raw1D = (pt) => (pt[0] - pxP2[0]) * lDir[0] + (pt[1] - pxP2[1]) * lDir[1];

  let cr1 = NaN;
  let cr2 = NaN;
  let ponceletDotDiffPx = NaN;
  if (dotPt && Number.isFinite(dotPt.x)) {
    const sD = raw1D([dotPt.x, dotPt.y]);
    cr1 = crossRatio1D(0.0, raw1D(pxI2), sD, raw1D(pxP1));
    cr2 = crossRatio1D(0.0, raw1D(pxI1), sD, raw1D(pxP1));
    ponceletDotDiffPx = Math.hypot(dotPt.x - dPredPx[0], dotPt.y - dPredPx[1]);
  }

  return {
    dPredPx,
    thetaPonceletDeg: thetaPonceletRad * DEG,
    cr1,
    cr2,
    ponceletDotDiffPx,
  };
}

// ============================================================================
// 8. GRAND UNIFIED SUPER-HYBRID v2.3 (`measureThirdEyeBall`)
// ============================================================================

function circleSeeds(cx, cy, r, n = 96) {
  const pts = new Array(n);
  for (let k = 0; k < n; k++) {
    const a = (k / n) * TWO_PI;
    pts[k] = [cx + r * Math.cos(a), cy + r * Math.sin(a)];
  }
  return pts;
}

function apparentRadiusPx(pose, cam, R) {
  const D = pose.D;
  const sinB = Math.min(0.999, R / D);
  const cosT = Math.max(0.2, pose.C[2] / D);
  const den = Math.max(1e-6, cosT * cosT - sinB * sinB);
  const b = (cam.f * sinB) / Math.sqrt(den);
  const a = (cam.f * sinB * Math.sqrt(Math.max(1e-6, 1 - sinB * sinB))) / den;
  return 0.5 * (a + b);
}

function measureRoiRadiometry(imgData, cx, cy, r0) {
  const { data, width: W, height: H } = imgData;
  const rad = Math.max(8, 0.85 * r0);
  const x0 = Math.max(2, Math.floor(cx - rad));
  const x1 = Math.min(W - 3, Math.ceil(cx + rad));
  const y0 = Math.max(2, Math.floor(cy - rad));
  const y1 = Math.min(H - 3, Math.ceil(cy + rad));
  const lums = [];
  const d2s = [];
  const lumAt = (x, y) => {
    const p = (y * W + x) * 4;
    return 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
  };
  for (let y = y0; y <= y1; y += 3) {
    for (let x = x0; x <= x1; x += 3) {
      const lc = lumAt(x, y);
      lums.push(lc);
      const d = Math.abs(4 * lc - lumAt(x - 1, y) - lumAt(x + 1, y) - lumAt(x, y - 1) - lumAt(x, y + 1)) / Math.sqrt(20);
      d2s.push(d);
    }
  }
  const medLuma = lums.length ? medianOf(lums) : 128;
  const noiseSigmaEst = d2s.length ? medianOf(d2s) * 1.4826 : 1.5;
  return { medLuma, noiseSigmaEst };
}

function attachRayMeta(imgData, ctr, ref) {
  const { data, width: W, height: H } = imgData;
  const meta = new Array(ref.rimPts.length);
  for (let i = 0; i < ref.rimPts.length; i++) {
    const p = ref.rimPts[i];
    const dx = p[0] - ctr[0];
    const dy = p[1] - ctr[1];
    const rr = Math.hypot(dx, dy) || 1.0;
    const angDeg = ((Math.atan2(dy, dx) * RAD_TO_DEG) + 360.0) % 360.0;
    const sIn = Math.max(2.0, rr - Math.max(2.6, 0.13 * rr));
    const sOut = rr + Math.max(2.6, 0.10 * rr);
    const lumIn = sampleLumBilin(data, W, H, ctr[0] + (dx / rr) * sIn, ctr[1] + (dy / rr) * sIn);
    const rgbIn = sampleRgbBilinArr(data, W, H, ctr[0] + (dx / rr) * sIn, ctr[1] + (dy / rr) * sIn);
    const rgbOut = sampleRgbBilinArr(data, W, H, ctr[0] + (dx / rr) * sOut, ctr[1] + (dy / rr) * sOut);
    meta[i] = {
      angDeg,
      rr,
      ux: dx / rr,
      uy: dy / rr,
      stepC: ref.fits[i] ? ref.fits[i].stepC || 0 : 0,
      whiteClipInFrac: ref.fits[i] ? ref.fits[i].whiteClipInFrac || 0 : 0,
      lumIn: lumIn >= 0 ? lumIn : 0,
      rgbIn,
      rgbOut,
    };
  }
  return { ...ref, meta };
}

/**
 * RV-2 0.05 ms Exterior Ball-Albedo Annulus Check (`isEnclosedInnerGroove`):
 * Detects when a coarse circle `(cx, cy, rCand)` snapped onto the `0.448 R` inner iris groove
 * instead of the outer ball silhouette:
 *   1. Both `0.62 * rCand` (inside groove) and `1.44 * rCand` (outside groove, inside outer ball)
 *      share matching matte ball RGB & high luminance while `1.00 * rCand` is a dark trough/groove;
 *   2. An enclosing concentric outer drop-off exists near `~2.05..2.42 * rCand` (`r_outer / r_groove ~ 2.23`).
 */
function detectEnclosedInnerGroove(imgData, cx, cy, rCand, expR = 0) {
  const resScale = validImgData(imgData) ? Math.max(1.0, imgData.width / 1280.0) : 1.0;
  if (!validImgData(imgData) || !(rCand >= 6.0 && rCand <= 38.0 * resScale)) return { enclosed: false, rOuterEst: 0 };
  // An inner iris groove (`0.448 R`) is NEVER > 0.68 * expR (even on narrow faces where expR = 0.75 * gtR)
  if (expR > 8 && rCand > 0.68 * expR) return { enclosed: false, rOuterEst: 0 };
  const { data, width: W, height: H } = imgData;
  if (rCand > 0.16 * Math.min(W, H)) return { enclosed: false, rOuterEst: 0 };

  const rgbIn = [0, 0, 0], rgbMid = [0, 0, 0], rgbFar = [0, 0, 0];
  const upperFlankDiffs = [];
  const upperDrops = [];
  const domeDiffs = [];
  const rUpperL = [];
  const rUpperR = [];
  const rLower = [];
  let validUpper = 0;

  for (let k = 0; k < 36; k++) {
    const deg = k * 10.0;
    if (deg >= 240 && deg <= 300) continue; // skip top grip tab
    const a = deg * RAD;
    const ca = Math.cos(a), sa = Math.sin(a);
    const isUpperSky = (deg >= 190 && deg < 240) || (deg > 300 && deg <= 350);
    if (
      !sampleRgbBilinOut(data, W, H, cx + 0.72 * rCand * ca, cy + 0.72 * rCand * sa, rgbIn) ||
      !sampleRgbBilinOut(data, W, H, cx + 1.34 * rCand * ca, cy + 1.34 * rCand * sa, rgbMid) ||
      !sampleRgbBilinOut(data, W, H, cx + 1.62 * rCand * ca, cy + 1.62 * rCand * sa, rgbFar)
    ) {
      continue;
    }
    const lIn = lumRgb(rgbIn);
    const lMid = lumRgb(rgbMid);
    const diffFlank = Math.hypot(rgbIn[0] - rgbMid[0], rgbIn[1] - rgbMid[1], rgbIn[2] - rgbMid[2]) / Math.sqrt(3.0);
    const diffDome = Math.hypot(rgbMid[0] - rgbFar[0], rgbMid[1] - rgbFar[1], rgbMid[2] - rgbFar[2]) / Math.sqrt(3.0);
    domeDiffs.push(diffDome);
    if (isUpperSky) {
      validUpper++;
      upperFlankDiffs.push(diffFlank);
      upperDrops.push(lIn - lMid);
    }

    // Search for real concentric enclosing outer ball limb in [1.94 * rCand, 2.46 * rCand]
    let bestG = 0;
    let bestMult = 2.22;
    for (let m = 1.94; m <= 2.46; m += 0.06) {
      const l1 = sampleLumBilin(data, W, H, cx + (m - 0.11) * rCand * ca, cy + (m - 0.11) * rCand * sa);
      const l2 = sampleLumBilin(data, W, H, cx + (m + 0.11) * rCand * ca, cy + (m + 0.11) * rCand * sa);
      if (l1 >= 0 && l2 >= 0) {
        const g = Math.abs(l1 - l2);
        if (g > bestG) {
          bestG = g;
          bestMult = m;
        }
      }
    }
    if (bestG >= 9.5) {
      const rEst = bestMult * rCand;
      if (deg >= 190 && deg < 240) rUpperL.push(rEst);
      else if (deg > 300 && deg <= 350) rUpperR.push(rEst);
      else if (deg >= 15 && deg <= 165) rLower.push(rEst);
    }
  }

  if (validUpper < 6) return { enclosed: false, rOuterEst: 0 };
  const medUpperFlank = medianOf(upperFlankDiffs);
  const medUpperDrop = medianOf(upperDrops);
  const medDomeDiff = medianOf(domeDiffs);
  // Check upper-sky rays strictly (immune to lower forehead skin matching ball brightness):
  // across a `0.45 R` inner groove, both `0.72 r` and `1.34..1.62 r` in upper sky sit on the ball dome!
  if (!(medUpperFlank < 18.0 && medDomeDiff < 18.0 && Math.abs(medUpperDrop) < 15.0)) {
    return { enclosed: false, rOuterEst: 0 };
  }

  if (rUpperL.length < 2 || rUpperR.length < 2 || rLower.length < 4) {
    return { enclosed: false, rOuterEst: 0 };
  }
  const mUL = medianOf(rUpperL);
  const mUR = medianOf(rUpperR);
  const mLo = medianOf(rLower);
  const upperPts = [...rUpperL, ...rUpperR];
  const rAll = medianOf([...upperPts, ...rLower]);
  const upperMad = medianOf(upperPts.map((v) => Math.abs(v - rAll)));
  if (
    upperMad <= 0.08 * rAll &&
    Math.abs(mUL - rAll) <= 0.12 * rAll &&
    Math.abs(mUR - rAll) <= 0.12 * rAll &&
    Math.abs(mLo - rAll) <= 0.13 * rAll
  ) {
    return { enclosed: true, rOuterEst: rAll };
  }
  return { enclosed: false, rOuterEst: 0 };
}

export function measureThirdEyeBall(imgData, circle, dot, cam, opts = {}) {
  opts = opts || {};
  if (
    !validImgData(imgData) ||
    !circle ||
    !Number.isFinite(Number(circle.cx) + Number(circle.cy) + Number(circle.r)) ||
    !(Number(circle.r) > 6) ||
    !validCam(cam, 10.0)
  ) {
    return null;
  }

  const resScale = Math.max(1.0, imgData.width / 1280.0);
  const G = { ...THIRD_EYE_GEOM, ...(opts.geom || {}) };
  const R = Number(opts.R) || G.R;
  const expR = Number(opts.expectedR) || 0;

  const seedInit = { cx: Number(circle.cx), cy: Number(circle.cy), r: Number(circle.r), tag: "init" };
  const secInit = Math.hypot((seedInit.cx - cam.cx) / cam.f, (seedInit.cy - cam.cy) / cam.f, 1.0);
  const offAxisStretch = 0.5 * (secInit + secInit * secInit);

  // RV-2 Blind-Init Guard: check whether coarse `circle` snapped onto the `0.45 R` inner iris groove!
  const grooveCheck = !circle.manual ? detectEnclosedInnerGroove(imgData, seedInit.cx, seedInit.cy, seedInit.r, expR) : { enclosed: false, rOuterEst: 0 };
  const initLooksInnerRing = grooveCheck.enclosed || (expR > 8 && seedInit.r < 0.68 * expR);
  const allowWideUpperScale = initLooksInnerRing || (expR > 8 && seedInit.r < 0.84 * expR);
  const rExpandedFromGroove = grooveCheck.rOuterEst > 8 ? grooveCheck.rOuterEst : seedInit.r * 2.22;

  const refR = expR > 8
    ? (grooveCheck.enclosed ? Math.max(expR, rExpandedFromGroove / Math.max(1.0, offAxisStretch)) : expR)
    : (grooveCheck.enclosed ? rExpandedFromGroove / Math.max(1.0, offAxisStretch) : seedInit.r);
  const refRApp = refR * Math.min(1.32, offAxisStretch);

  const expCenter =
    Array.isArray(opts.expectedCenter) &&
    opts.expectedCenter.length >= 2 &&
    Number.isFinite(Number(opts.expectedCenter[0]) + Number(opts.expectedCenter[1]))
      ? [Number(opts.expectedCenter[0]), Number(opts.expectedCenter[1])]
      : [seedInit.cx, seedInit.cy];

  const prevPose = opts.prevPose && Array.isArray(opts.prevPose.C) && opts.prevPose.D > 80 ? opts.prevPose : null;

  // Stage 1A: Wide-basin symmetric center-dot detector + fast O(1) `verifyGenuinePoleDot` scuff/glare veto (`OOD_8` fix).
  // Heavy Thales L-square casting is evaluated LAZILY inside `buildSecondaryCands()` only when primary seed does not fast-lock!
  const dotWideRaw = !circle.manual
    ? detectDotSymmetric(
        imgData,
        prevPose
          ? { cx: projectPoint(cam, prevPose.C)[0], cy: projectPoint(cam, prevPose.C)[1], r: apparentRadiusPx(prevPose, cam, R) }
          : { cx: expCenter[0], cy: expCenter[1], r: Math.max(refR, seedInit.r) },
        prevPose ? { tight: false, searchMarginPx: 14 } : {}
      )
    : null;
  let hasStrongDot = !!(dotWideRaw && dotWideRaw.detected && !dotWideRaw.anchorFallback);
  let dotWide = dotWideRaw;

  const rCheckInit = initLooksInnerRing ? Math.max(rExpandedFromGroove, refRApp) : Math.max(seedInit.r, refRApp);
  const dotInsideInitRaw =
    !hasStrongDot || Math.hypot(dotWide.x - seedInit.cx, dotWide.y - seedInit.cy) <= 0.48 * rCheckInit;
  const dotGenuineAtInit =
    hasStrongDot && verifyGenuinePoleDot(imgData, dotWide.x, dotWide.y, seedInit.cx, seedInit.cy, Math.max(rCheckInit, 12.0));
  const dotGenuineAtExp =
    hasStrongDot && verifyGenuinePoleDot(imgData, dotWide.x, dotWide.y, expCenter[0], expCenter[1], Math.max(rCheckInit, 12.0));

  if (hasStrongDot && !circle.manual && (!dotInsideInitRaw || (!dotGenuineAtInit && !dotGenuineAtExp))) {
    if (!dotGenuineAtInit && !dotGenuineAtExp) {
      hasStrongDot = false;
      dotWide = null;
    }
  }

  let thalesSeed = undefined;
  const getThalesSeed = () => {
    if (thalesSeed !== undefined) return thalesSeed;
    thalesSeed = !circle.manual ? solveThalesSemicircleCast(imgData, expCenter, refRApp, { cam }) : null;
    if (
      thalesSeed &&
      hasStrongDot &&
      thalesSeed.thalesCenterMadPx <= 2.4 &&
      Math.hypot(dotWide.x - thalesSeed.cx, dotWide.y - thalesSeed.cy) > 0.58 * thalesSeed.r &&
      !verifyGenuinePoleDot(imgData, dotWide.x, dotWide.y, thalesSeed.cx, thalesSeed.cy, thalesSeed.r)
    ) {
      hasStrongDot = false;
      dotWide = null;
    }
    return thalesSeed;
  };

  const dotInsideInit =
    !hasStrongDot || Math.hypot(dotWide.x - seedInit.cx, dotWide.y - seedInit.cy) <= 0.48 * rCheckInit;

  const primaryCands = [];
  if (prevPose && !circle.manual) {
    const pCtr = projectPoint(cam, prevPose.C);
    const pRApp = apparentRadiusPx(prevPose, cam, R);
    if (!hasStrongDot || Math.hypot(dotWide.x - pCtr[0], dotWide.y - pCtr[1]) <= 0.54 * pRApp) {
      primaryCands.push({ cx: pCtr[0], cy: pCtr[1], r: pRApp, tag: "prev_track", silC: prevPose.C });
    }
  }

  // Fast outward RGB rim cast from a verified 0D pole dot:
  // - Samples inner-iris ball color `C_iris(a)` at `0.24 * rNom` (strictly between center dot and `0.45 R` groove),
  // - Vetoes the outer wall of an inked `0.45 R` U-groove ring (where stepping outward returns BACK toward `C_iris`!),
  // - Fits a 1st-harmonic shifted-circle law `rr(a) = c0 + c1 cos(a) + c2 sin(a)` so tilted off-center dots keep all 360 deg rays!
  const castOuterSphereFromDot = (dx0, dy0, rNom) => {
    const { data, width: W, height: H } = imgData;
    const rLo = Math.max(8.0, 0.56 * rNom);
    const rHi = Math.min(Math.min(W, H) * 0.38, 1.52 * rNom);
    if (!(rHi > rLo + 6.0)) return null;
    const step = 0.5;
    const nS = Math.floor((rHi - rLo) / step) + 1;
    const prof = new Float64Array(nS * 3);
    const hits = [];
    const cTmp = [0, 0, 0];
    const cIris = [0, 0, 0];
    const rIrisSample = Math.max(4.5, Math.min(rLo - 2.0, 0.24 * rNom));
    for (let k = 0; k < 36; k++) {
      const deg = (k / 36) * 360.0;
      if (deg >= 242 && deg <= 298) continue;
      const a = deg * RAD;
      const ca = Math.cos(a), sa = Math.sin(a);
      if (!sampleRgbBilinOut(data, W, H, dx0 + rIrisSample * ca, dy0 + rIrisSample * sa, cIris)) continue;
      let nValid = 0;
      for (let j = 0; j < nS; j++) {
        const rr = rLo + j * step;
        if (!sampleRgbBilinOut(data, W, H, dx0 + rr * ca, dy0 + rr * sa, cTmp)) break;
        prof[j * 3] = cTmp[0];
        prof[j * 3 + 1] = cTmp[1];
        prof[j * 3 + 2] = cTmp[2];
        nValid++;
      }
      if (nValid < 14) continue;
      const lumP = new Float64Array(nValid);
      const gP = new Float64Array(nValid);
      const sgnP = new Float64Array(nValid);
      for (let j = 0; j < nValid; j++) {
        lumP[j] = 0.299 * prof[j * 3] + 0.587 * prof[j * 3 + 1] + 0.114 * prof[j * 3 + 2];
      }
      for (let j = 2; j < nValid - 2; j++) {
        const dr = 0.5 * (prof[(j + 2) * 3] - prof[(j - 2) * 3]);
        const dg = 0.5 * (prof[(j + 2) * 3 + 1] - prof[(j - 2) * 3 + 1]);
        const db = 0.5 * (prof[(j + 2) * 3 + 2] - prof[(j - 2) * 3 + 2]);
        gP[j] = Math.sqrt((dr * dr + dg * dg + db * db) / 3.0);
        sgnP[j] = lumP[j + 2] - lumP[j - 2];
      }
      const rayPeaks = [];
      for (let j = 5; j < nValid - 6; j++) {
        const g = gP[j];
        if (g < 3.4 || g < gP[j - 1] || g < gP[j + 1]) continue;
        rayPeaks.push({ j, g, dark: sgnP[j] < 0 });
      }
      // Merge dark-to-bright grazing-shadow V-valley pairs to the valley minimum (matching harvestRimCandidates)
      const candsJ = [];
      for (let pi = 0; pi < rayPeaks.length; pi++) {
        const a = rayPeaks[pi];
        const b = rayPeaks[pi + 1];
        if (a.dark && b && !b.dark && (b.j - a.j) * step <= 5.0) {
          let jm = a.j;
          for (let j = a.j; j <= b.j; j++) if (lumP[j] < lumP[jm]) jm = j;
          const depth = Math.min(lumP[Math.max(0, a.j - 2)], lumP[Math.min(nValid - 1, b.j + 2)]) - lumP[jm];
          if (depth >= 2.5) {
            candsJ.push({ j: jm, g: Math.max(a.g, b.g) * 1.12, jOutRef: Math.min(nValid - 1, b.j + 4) });
            pi++;
            continue;
          }
        }
        candsJ.push({ j: a.j, g: a.g, jOutRef: Math.min(nValid - 1, a.j + 6) });
      }
      let bestScore = 4.2, bestJ = -1;
      for (const cj of candsJ) {
        const j = cj.j;
        if (cj.g < 4.2) continue;
        // Compare inside (j - 5 => -2.5 px) vs outside (jOutRef) distance to ball surface color cIris:
        // At the inked 0.45R groove outer wall, (j - 5) is black ink and outside returns to cIris (dOut < dIn) -> VETO!
        const jIn = Math.max(0, j - 5);
        const jOut = cj.jOutRef;
        const dIn = Math.sqrt(
          ((prof[jIn * 3] - cIris[0]) ** 2 + (prof[jIn * 3 + 1] - cIris[1]) ** 2 + (prof[jIn * 3 + 2] - cIris[2]) ** 2) / 3.0
        );
        const dOut = Math.sqrt(
          ((prof[jOut * 3] - cIris[0]) ** 2 + (prof[jOut * 3 + 1] - cIris[1]) ** 2 + (prof[jOut * 3 + 2] - cIris[2]) ** 2) / 3.0
        );
        if (dOut + 4.0 < dIn) continue;
        // Reward genuine ball-to-background departure (dOut - dIn) so outer sphere beats any faint interior shading
        const score = cj.g * (dOut > dIn + 6.0 ? 1.25 : 0.85);
        if (score >= bestScore) {
          bestScore = score;
          bestJ = j;
        }
      }
      if (bestJ >= 0) {
        const rr = rLo + bestJ * step;
        hits.push([dx0 + rr * ca, dy0 + rr * sa, rr, ca, sa]);
      }
    }
    if (hits.length < 14) return null;
    // 2-pass 1st-harmonic IRLS (`rr ≈ c0 + c1*cos(a) + c2*sin(a)`) handles off-center tilted pole dots cleanly!
    let wH = new Float64Array(hits.length).fill(1.0);
    let c0 = rNom, c1 = 0, c2 = 0;
    for (let it = 0; it < 3; it++) {
      let s00 = 0, s01 = 0, s02 = 0, s11 = 0, s12 = 0, s22 = 0, y0 = 0, y1 = 0, y2 = 0;
      for (let i = 0; i < hits.length; i++) {
        const w = wH[i], r = hits[i][2], ca = hits[i][3], sa = hits[i][4];
        s00 += w; s01 += w * ca; s02 += w * sa;
        s11 += w * ca * ca; s12 += w * ca * sa; s22 += w * sa * sa;
        y0 += w * r; y1 += w * r * ca; y2 += w * r * sa;
      }
      const sol = solveDense([s00, s01, s02, s01, s11, s12, s02, s12, s22], [y0, y1, y2], 3);
      if (!sol) break;
      [c0, c1, c2] = sol;
      const res = hits.map((h) => Math.abs(h[2] - (c0 + c1 * h[3] + c2 * h[4]))).sort((u, v) => u - v);
      const mad = Math.max(1.4, res[Math.floor(res.length * 0.5)] * 1.4826);
      for (let i = 0; i < hits.length; i++) {
        const e = Math.abs(hits[i][2] - (c0 + c1 * hits[i][3] + c2 * hits[i][4]));
        wH[i] = e <= 2.2 * mad ? 1.0 / (1.0 + (e / mad) ** 2) : 0.0;
      }
    }
    const inl = hits.filter((_, i) => wH[i] > 0.05);
    if (inl.length < 12) return null;
    let mx = 0, my = 0;
    for (const p of inl) { mx += p[0]; my += p[1]; }
    mx /= inl.length; my /= inl.length;
    let suu = 0, suv = 0, svv = 0, b1 = 0, b2 = 0;
    for (const p of inl) {
      const u = p[0] - mx, v = p[1] - my, u2 = u * u, v2 = v * v;
      suu += u2; suv += u * v; svv += v2;
      b1 += 0.5 * (u2 * u + u * v2);
      b2 += 0.5 * (v2 * v + v * u2);
    }
    const det = suu * svv - suv * suv;
    if (!(Math.abs(det) > 1e-4)) return null;
    const uc = (b1 * svv - b2 * suv) / det;
    const vc = (suu * b2 - suv * b1) / det;
    let r2 = 0;
    for (const p of inl) r2 += (p[0] - mx - uc) ** 2 + (p[1] - my - vc) ** 2;
    const rFit = Math.sqrt(r2 / inl.length);
    if (!(rFit >= 0.72 * rNom && rFit <= 1.48 * rNom)) return null;
    return { cx: mx + uc, cy: my + vc, r: rFit, tag: "dot_outer_cast" };
  };

  let dotOuterCastSeed = null;
  if (hasStrongDot && !circle.manual) {
    dotOuterCastSeed = castOuterSphereFromDot(dotWide.x, dotWide.y, refRApp);
    if (dotOuterCastSeed) primaryCands.push(dotOuterCastSeed);
  }

  if (initLooksInnerRing && !circle.manual) {
    // Coarse seed trapped on `0.45 R` inner iris groove -> promote `~2.22x` outer-sphere seeds first!
    for (const mult of [1.0, 0.94, 1.07]) {
      primaryCands.push({
        cx: seedInit.cx,
        cy: seedInit.cy,
        r: rExpandedFromGroove * mult,
        tag: `groove_exp_${mult.toFixed(2)}`,
      });
    }
    const ts = getThalesSeed();
    if (ts && Number.isFinite(ts.cx)) {
      primaryCands.push({ cx: ts.cx, cy: ts.cy, r: ts.r, tag: ts.tag });
    }
  }

  // RV-2 L4c fix: ALWAYS keep both `seedInit` (true 2D `rApp` from image detectors) AND `init_offaxis`
  // (on-axis `gtR` seed stretched off-axis), placing `seedInit` first when `expR === 0` or `seedInit.r > expR * 1.01`!
  if (dotInsideInit && !initLooksInnerRing) {
    if (offAxisStretch > 1.015) {
      const seedAlreadyStretched = !(expR > 8) || Math.abs(seedInit.r - expR * offAxisStretch) < Math.abs(seedInit.r - expR);
      if (seedAlreadyStretched) {
        primaryCands.push(seedInit);
        primaryCands.push({ cx: seedInit.cx, cy: seedInit.cy, r: seedInit.r * offAxisStretch, tag: "init_offaxis" });
      } else {
        primaryCands.push({ cx: seedInit.cx, cy: seedInit.cy, r: seedInit.r * offAxisStretch, tag: "init_offaxis" });
        primaryCands.push(seedInit);
      }
    } else {
      primaryCands.push(seedInit);
    }
  } else if (dotInsideInit && initLooksInnerRing) {
    primaryCands.push(seedInit);
  }

  const buildSecondaryCands = () => {
    const extra = [];
    if (!circle.manual) {
      const upperMult = allowWideUpperScale ? 1.62 : 1.48;
      if (!hasStrongDot || !dotInsideInit || initLooksInnerRing) {
        const ts = getThalesSeed();
        if (ts && Number.isFinite(ts.cx) && ts.r >= 0.70 * refR && ts.r <= upperMult * refR) {
          extra.push({ cx: ts.cx, cy: ts.cy, r: ts.r, tag: ts.tag });
        }
      }
      const mcSeed = multiChordCircleCastSeed(imgData, expCenter, refRApp, {
        dot: hasStrongDot ? dotWide : null,
      });
      if (mcSeed && Number.isFinite(mcSeed.cx) && mcSeed.r >= 0.70 * refR && mcSeed.r <= upperMult * refR) {
        extra.push({ cx: mcSeed.cx, cy: mcSeed.cy, r: mcSeed.r, tag: "mc_" + mcSeed.tag });
      }
      if (!dotInsideInit && hasStrongDot) {
        extra.push({ cx: dotWide.x, cy: dotWide.y, r: refR * offAxisStretch, tag: "dot_nom" });
        if (offAxisStretch > 1.06) extra.push({ cx: dotWide.x, cy: dotWide.y, r: refR, tag: "dot_onax" });
      }
      if (!dotInsideInit) extra.push(seedInit);

      // RV-2 L3a/L4a outward expansion hypotheses when expectedR is absent or underestimated
      if (!(expR > 8) || initLooksInnerRing) {
        for (const sc of [1.13, 1.27]) {
          extra.push({ cx: seedInit.cx, cy: seedInit.cy, r: seedInit.r * sc, tag: `scale_${sc}` });
        }
        if (initLooksInnerRing || seedInit.r <= 31.0 * resScale) {
          extra.push({ cx: seedInit.cx, cy: seedInit.cy, r: seedInit.r * 2.20, tag: "scale_2.20" });
        }
      } else if (seedInit.r < 0.88 * expR) {
        extra.push({ cx: seedInit.cx, cy: seedInit.cy, r: expR * offAxisStretch, tag: "expR_app" });
      }

      if (!extra.length) {
        const a0 = primaryCands[0] || seedInit;
        try {
          const cc6 = solveCircleCast(imgData, { cx: a0.cx, cy: a0.cy, r: a0.r }, hasStrongDot ? dotWide : dot, cam, {
            useTabMask: true,
            useZeroTiltBlend: true,
            useChromaMaha: true,
            useHalfLimbSym: true,
            tabUpperOnly: false,
            tabHalfWidthDeg: 24.0,
          });
          const c6 = cc6 && (cc6.ccCircle || cc6.fittedCircle);
          if (c6 && Number.isFinite(c6.cx) && c6.r >= 0.74 * refR && c6.r <= 1.60 * refR) {
            extra.push({ cx: c6.cx, cy: c6.cy, r: c6.r, tag: "cc6_cast" });
          }
        } catch (_) {
          // Guard any unforeseen Circle-Cast edge failure cleanly
        }
      }
    }
    return extra;
  };

  const uniqCands = [];
  const pushUnique = (list) => {
    for (const c of list) {
      if (!Number.isFinite(c.cx) || !Number.isFinite(c.cy) || !(c.r > 6)) continue;
      const dup = uniqCands.some((u) => Math.hypot(u.cx - c.cx, u.cy - c.cy) < 2.2 && Math.abs(u.r - c.r) < 1.6);
      if (!dup) uniqCands.push(c);
    }
  };
  pushUnique(primaryCands);
  if (!uniqCands.length) pushUnique(buildSecondaryCands());
  if (!uniqCands.length) uniqCands.push(seedInit);

  // Stage 0: Radiometry & Adaptive PSF + USM Halo Probe
  const probeAnchor = uniqCands[0];
  const { medLuma, noiseSigmaEst } = measureRoiRadiometry(imgData, probeAnchor.cx, probeAnchor.cy, probeAnchor.r);
  const lowSnr = medLuma < 85 || noiseSigmaEst > 4.2;
  const linearize = opts.linearize ?? "none";

  const probeHw = Math.round(Math.max(4.5, Math.min(8.5, 0.28 * probeAnchor.r)) * 2) / 2;
  const probeRef = refineRimEdgeModel(
    imgData,
    [probeAnchor.cx, probeAnchor.cy],
    probeAnchor.silC
      ? coneSilhouettePts(cam, probeAnchor.silC, R, 24) || circleSeeds(probeAnchor.cx, probeAnchor.cy, probeAnchor.r, 24)
      : circleSeeds(probeAnchor.cx, probeAnchor.cy, probeAnchor.r, 24),
    {
      linearize,
      lockSigma: false,
      clipMask: false,
      haloMode: "none",
      curvaturePsfCorr: false,
      halfWin: probeHw,
      sigmas: [0.5, 0.85, 1.3, 1.9, 2.7, 3.6],
      search: 3.0,
    }
  );
  let estSigmaPx = 1.0;
  if (probeRef.fits.length >= 8) {
    const sgs = probeRef.fits.map((f) => f.sigma).sort((a, b) => a - b);
    estSigmaPx = sgs[Math.floor(sgs.length * 0.5)];
  }

  const pickBandForR = (rEst) => {
    if (estSigmaPx <= 1.45) {
      return {
        halfWin: Math.round(Math.max(4.5, Math.min(6.0, 0.22 * rEst)) * 2) / 2,
        sigmas: [0.5, 0.75, 1.05, 1.45, 1.9],
      };
    }
    if (estSigmaPx <= 2.20) {
      return {
        halfWin: Math.round(Math.max(5.0, Math.min(7.5, 0.26 * rEst)) * 2) / 2,
        sigmas: [0.85, 1.3, 1.9, 2.7],
      };
    }
    return {
      halfWin: Math.round(Math.max(5.5, Math.min(8.5, 0.29 * rEst)) * 2) / 2,
      sigmas: [1.3, 1.9, 2.7, 3.6],
    };
  };

  const haloMode = opts.haloMode ?? (estSigmaPx <= 1.65 * resScale && medLuma >= 35 ? "dog_global" : "none");
  const rUsmScaled = 1.5 * resScale;
  let cachedKUsm = undefined;

  const fitRoundQR = (ctr, seeds, rEst, search, sigOverride = null, useLockSigma = true, useGuards = false, tab = null, stats = null, usePinchGuard = false) => {
    const band = pickBandForR(rEst);
    // On high-radiance directional side-lit spheres, evaluate guarded Stage-2B polish in linear sRGB radiance
    // so Lambertian cosine shading and optical PSF convolution avoid upper-shoulder sRGB gamma outward bias.
    const linMode =
      useGuards && !opts.linearize && medLuma >= 125 && stats && stats.illumAsym >= 0.32 ? "srgb" : linearize;
    const useCachedUsm = linMode === linearize ? cachedKUsm : 0.0;
    const refRaw = refineRimEdgeModel(imgData, ctr, seeds, {
      linearize: linMode,
      lockSigma: useLockSigma,
      clipMask: !lowSnr,
      chromaDomePsfCorr: useGuards && medLuma >= 145,
      haloMode: useCachedUsm !== undefined ? (useCachedUsm > 0 ? "dog_global" : "none") : haloMode,
      fixedKUsm: useCachedUsm,
      rUsm: rUsmScaled,
      halfWin: band.halfWin,
      sigmas: sigOverride || band.sigmas,
      search,
    });
    if (linMode === linearize && cachedKUsm === undefined && useLockSigma && Number.isFinite(refRaw.kUsm)) {
      cachedKUsm = refRaw.kUsm;
    }
    if (refRaw.rimPts.length < 24) return null;

    let rimW = refRaw.rimW;
    let ref = refRaw;
    let pinchInfo = null;
    if (useGuards) {
      ref = attachRayMeta(imgData, ctr, refRaw);
      const camUndist = { f: cam.f, cx: cam.cx, cy: cam.cy };
      const refForGuard = hasDistortion(cam)
        ? { ...ref, rimPts: ref.rimPts.map((pt) => undistortPixel(cam, pt[0], pt[1])) }
        : ref;
      rimW = applyTabAndShadowGuards(refForGuard, camUndist, R, tab, stats, {
        useTabGuard: true,
        useShadowGuard: true,
      });
      if (usePinchGuard && opts.enablePinchGuard !== false) {
        pinchInfo = detectAndMaskPinchOcclusion(imgData, refForGuard, rimW, camUndist, R, {
          tab,
          refR,
          dot: hasStrongDot ? dotWide : null,
          estSigmaPx,
        });
        if (pinchInfo && pinchInfo.activated) {
          rimW = pinchInfo.rimW;
        }
      }
    }
    const pose = solveThirdEyePoseExactV23({ rimPts: ref.rimPts, rimW }, cam, { geom: G, useDot: false, outerIters: 3 });
    return pose && pose.D > 80 ? { ref, rimW, pose, pinchInfo } : null;
  };

  const camPinhole = { f: cam.f, cx: cam.cx, cy: cam.cy };
  const ringRhoScaled = G.ringRho ?? THIRD_EYE_GEOM.ringRho * (R / THIRD_EYE_GEOM.R);

  const scoreCandidate = (cur, _refMaxStepC, nTargetRays = 72) => {
    const pose = cur.pose;
    const rPx = (cam.f * R) / Math.sqrt(Math.max(pose.D * pose.D - R * R, 1.0));
    const rApp = apparentRadiusPx(pose, camPinhole, R);
    const cProj = projectPoint(cam, pose.C);
    const baseRms = pose.robustRimRmsPx;
    const symTerm = 0.16 * pose.coneMidShiftPx + 0.05 * pose.coneChordSpreadPx;
    const covPen = 1.0 + 1.4 * Math.pow(Math.max(0, 0.875 - pose.octantCov), 1.5);
    const stepC = cur.ref.medianStepC || 0;
    const contrastPen = 1.0 + 4.0 / (stepC + 3.0);
    const rayFrac = Math.min(1.0, cur.ref.rimPts.length / Math.max(24, nTargetRays * 0.90));
    const rayPen = rayFrac < 0.75 ? 1.0 + 2.5 * (0.75 - rayFrac) : 1.0;
    const inlFrac = Number.isFinite(pose.inlierFrac) ? pose.inlierFrac : 0.85;
    const inlierPen = inlFrac < 0.72 ? 1.0 + 3.2 * (0.72 - inlFrac) : 1.0;

    const hiLrPx = allowWideUpperScale ? 0.36 : 0.22;
    let sizePen = 1.0;
    if (expR > 8) {
      const lrPx = Math.log(rPx / refR);
      sizePen = 1.0 + 0.18 * Math.abs(lrPx);
      if (lrPx < -0.10) sizePen *= 1.0 + 28.0 * (lrPx + 0.10) ** 2;
      else if (lrPx > hiLrPx) sizePen *= 1.0 + 14.0 * (lrPx - hiLrPx) ** 2;
    } else if (refR > 8 && !grooveCheck.enclosed) {
      const lrApp = Math.log(rApp / (refR * Math.min(1.32, offAxisStretch)));
      sizePen = 1.0 + 0.14 * Math.abs(lrApp);
      if (lrApp < -0.15) sizePen *= 1.0 + 24.0 * (lrApp + 0.15) ** 2;
      else if (lrApp > 0.28) sizePen *= 1.0 + 12.0 * (lrApp - 0.28) ** 2;
    } else if (grooveCheck.enclosed) {
      // When blind `expR === 0` flagged an enclosed inner groove, allow BOTH `seedInit` and `~2.2x`
      // outer-ball candidates without an artificial `sizePen` lock, requiring the `~2.2x` outer candidate
      // to prove a genuine crisp, high-coverage sphere silhouette before overriding `seedInit`!
      const isExpanded = rApp > 1.55 * seedInit.r;
      if (isExpanded && (pose.octantCov < 0.75 || pose.robustRimRmsPx > 0.90 || stepC < 8.5)) {
        sizePen = 6.0;
      }
    }

    let innerTrapPen = 1.0;
    if (!circle.manual && rApp <= 34.0 * resScale) {
      const chk = detectEnclosedInnerGroove(imgData, cProj[0], cProj[1], rApp, expR);
      if (chk.enclosed) innerTrapPen = 2.6;
    }

    let dotPen = 1.0;
    if (hasStrongDot) {
      const dFrac = Math.hypot(dotWide.x - cProj[0], dotWide.y - cProj[1]) / Math.max(rApp, 8.0);
      if (dFrac > 0.62) dotPen = 1.0 + 12.0 * (dFrac - 0.62) ** 2;
    }

    // Per-azimuth ball-dome boundary consistency (domePen) along the 3D perspective cone silhouette:
    // - Samples (0.74, 0.90, 1.00, 1.10) along coneSilhouettePts(cam, pose.C, R, 24) so off-axis cone eccentricity
    //   never misaligns the boundary probe, and accounts for genuine Lambertian grazing-shadow V-troughs at 1.00
    //   while still penalizing half-inside flat circles and oversized hair-ring traps.
    let domePen = 1.0;
    if (!circle.manual && rApp >= 16.0) {
      const { data: dImg, width: wImg, height: hImg } = imgData;
      const sil24 = coneSilhouettePts(cam, pose.C, R, 24);
      const pMid = [0, 0, 0], pIn = [0, 0, 0], pRim = [0, 0, 0], pOut = [0, 0, 0];
      let nValidAz = 0, nFlatCross = 0, nPreCliff = 0;
      const flatCrossLim = Math.max(5.5, 0.25 * stepC);
      const preCliffLim = Math.max(18.0, 0.72 * stepC);
      for (let k = 0; k < 24; k++) {
        const sx = sil24 ? sil24[k][0] - cProj[0] : rApp * Math.cos((k / 24) * TWO_PI);
        const sy = sil24 ? sil24[k][1] - cProj[1] : rApp * Math.sin((k / 24) * TWO_PI);
        const deg = ((Math.atan2(sy, sx) * DEG) + 360.0) % 360.0;
        if (deg >= 242 && deg <= 298) continue;
        if (
          !sampleRgbBilinOut(dImg, wImg, hImg, cProj[0] + 0.74 * sx, cProj[1] + 0.74 * sy, pMid) ||
          !sampleRgbBilinOut(dImg, wImg, hImg, cProj[0] + 0.90 * sx, cProj[1] + 0.90 * sy, pIn) ||
          !sampleRgbBilinOut(dImg, wImg, hImg, cProj[0] + 1.00 * sx, cProj[1] + 1.00 * sy, pRim) ||
          !sampleRgbBilinOut(dImg, wImg, hImg, cProj[0] + 1.10 * sx, cProj[1] + 1.10 * sy, pOut)
        ) {
          continue;
        }
        nValidAz++;
        const dPre = Math.sqrt(((pIn[0] - pMid[0]) ** 2 + (pIn[1] - pMid[1]) ** 2 + (pIn[2] - pMid[2]) ** 2) / 3.0);
        const dCross = Math.sqrt(((pOut[0] - pIn[0]) ** 2 + (pOut[1] - pIn[1]) ** 2 + (pOut[2] - pIn[2]) ** 2) / 3.0);
        const dOutMid = Math.sqrt(((pOut[0] - pMid[0]) ** 2 + (pOut[1] - pMid[1]) ** 2 + (pOut[2] - pMid[2]) ** 2) / 3.0);
        const lumaMid = 0.299 * pMid[0] + 0.587 * pMid[1] + 0.114 * pMid[2];
        const lumaIn = 0.299 * pIn[0] + 0.587 * pIn[1] + 0.114 * pIn[2];
        const lumaRim = 0.299 * pRim[0] + 0.587 * pRim[1] + 0.114 * pRim[2];
        const lumaOut = 0.299 * pOut[0] + 0.587 * pOut[1] + 0.114 * pOut[2];
        const troughDepth = Math.min(lumaIn - lumaRim, lumaOut - lumaRim);
        const dEdge = Math.max(dCross, troughDepth > 0 ? 1.8 * troughDepth : 0.0);
        const monoLimbTrough = lumaMid > lumaIn && lumaIn > lumaRim + 1.5 && lumaOut > lumaRim + 1.5;
        if (dEdge < flatCrossLim && lumaOut >= 28.0) nFlatCross++;
        if (
          dPre > preCliffLim &&
          !monoLimbTrough &&
          (dPre > 1.35 * dEdge || (dOutMid < 0.92 * dPre && dEdge < 0.85 * dPre))
        ) {
          nPreCliff++;
        }
      }
      if (nValidAz >= 12) {
        const fracFlat = nFlatCross / nValidAz;
        const fracPre = nPreCliff / nValidAz;
        if (fracFlat > 0.20) domePen *= 1.0 + 28.0 * (fracFlat - 0.20) ** 2;
        if (fracPre > 0.20) domePen *= 1.0 + 26.0 * (fracPre - 0.20) ** 2;
      }
    }

    return (baseRms + symTerm) * covPen * contrastPen * rayPen * inlierPen * sizePen * innerTrapPen * dotPen * domePen;
  };

  const convergeSeed = (cand, nRays = 72) => {
    let ctr = [cand.cx, cand.cy];
    let rCur = cand.r;
    let seeds = cand.silC
      ? coneSilhouettePts(cam, cand.silC, R, nRays) || circleSeeds(cand.cx, cand.cy, cand.r, nRays)
      : circleSeeds(cand.cx, cand.cy, cand.r, nRays);
    const maxRounds = cand.tag === "prev_track" ? 2 : 3;
    let cur = null;
    for (let round = 0; round < maxRounds; round++) {
      const isFirst = round === 0 && cand.tag !== "prev_track";
      const nxt = fitRoundQR(
        ctr,
        seeds,
        rCur,
        isFirst ? 3.5 : 2.4,
        isFirst ? pickBandForR(rCur).sigmas.slice(0, 3) : null,
        !isFirst,
        false
      );
      if (!nxt) break;
      const moved = cur ? Math.abs(nxt.pose.D - cur.pose.D) : Infinity;
      cur = nxt;
      const sil = coneSilhouettePts(cam, cur.pose.C, R, nRays);
      if (!sil) break;
      ctr = projectPoint(cam, cur.pose.C);
      rCur = apparentRadiusPx(cur.pose, camPinhole, R);
      seeds = sil;
      if (moved < 0.03 * R && (round >= 1 || cand.tag === "prev_track")) break;
    }
    if (!cur) return null;
    const rPx = (cam.f * R) / Math.sqrt(Math.max(cur.pose.D * cur.pose.D - R * R, 1.0));
    const rApp = apparentRadiusPx(cur.pose, camPinhole, R);
    return { ...cur, ctr, rPx, rApp, tag: cand.tag };
  };

  const converged = [];
  let fastLocked = false;

  // RV-2 L4c & Blind-Init Guard:
  // 1) Never fast-lock on an enclosed inner groove!
  // 2) If `uniqCands[0]` is `init_offaxis` and `uniqCands[1]` is `init` (or vice versa), evaluate BOTH
  //    before fast-locking so real 2D `rApp` seeds can never be double-stretched by `offAxisStretch^2`!
  const nInitialEval =
    uniqCands.length >= 2 &&
    ((uniqCands[0].tag === "init_offaxis" && uniqCands[1].tag === "init") ||
      (uniqCands[0].tag === "init" && uniqCands[1].tag === "init_offaxis"))
      ? 2
      : Math.min(1, uniqCands.length);

  for (let i = 0; i < nInitialEval; i++) {
    const resI = convergeSeed(uniqCands[i], 72);
    if (resI) converged.push(resI);
  }

  if (converged.length > 0 && !initLooksInnerRing) {
    for (const res0 of converged) {
      const fastRmsLim = res0.tag === "prev_track" ? 0.66 : 0.65;
      const fastHiMult = allowWideUpperScale ? 1.38 : 1.16;
      const enclosed0 =
        !circle.manual &&
        res0.rApp <= 34.0 * resScale &&
        detectEnclosedInnerGroove(imgData, res0.ctr[0], res0.ctr[1], res0.rApp, expR).enclosed;
      if (
        !enclosed0 &&
        res0.pose.robustRimRmsPx < fastRmsLim &&
        res0.pose.octantCov >= 0.875 &&
        (res0.pose.inlierFrac ?? 1.0) >= 0.74 &&
        res0.rPx >= 0.94 * refR &&
        res0.rPx <= fastHiMult * refR &&
        (!hasStrongDot || Math.hypot(dotWide.x - res0.ctr[0], dotWide.y - res0.ctr[1]) <= 0.48 * res0.rApp)
      ) {
        fastLocked = true;
        break;
      }
    }
  }

  if (!fastLocked) {
    pushUnique(buildSecondaryCands());
    for (let i = nInitialEval; i < uniqCands.length; i++) {
      const res = convergeSeed(uniqCands[i], 72);
      if (res) converged.push(res);
    }
  }

  const pickBest = (list) => {
    if (!list.length) return null;
    let maxSC = 0;
    for (const c of list) if ((c.ref.medianStepC || 0) > maxSC) maxSC = c.ref.medianStepC || 0;
    const scored = list.map((c) => ({ ...c, score: scoreCandidate(c, maxSC, 72) }));
    scored.sort((a, b) => a.score - b.score);
    return scored[0];
  };

  let best = pickBest(converged);
  const backupHiMult = allowWideUpperScale ? 1.44 : 1.22;
  const gridHiMult = allowWideUpperScale ? 1.60 : 1.26;
  const needBackup =
    !fastLocked &&
    (!best ||
      best.pose.robustRimRmsPx > 0.98 ||
      best.rPx < 0.88 * refR ||
      best.rPx > backupHiMult * refR ||
      (hasStrongDot && Math.hypot(dotWide.x - best.ctr[0], dotWide.y - best.ctr[1]) > 0.60 * best.rApp));

  if (needBackup && !circle.manual) {
    const anchor = dotOuterCastSeed
      ? [dotOuterCastSeed.cx, dotOuterCastSeed.cy]
      : hasStrongDot
        ? [0.5 * (dotWide.x + (best ? best.ctr[0] : expCenter[0])), 0.5 * (dotWide.y + (best ? best.ctr[1] : expCenter[1]))]
        : best
          ? best.ctr
          : expCenter;
    const secAnc = Math.hypot((anchor[0] - cam.cx) / cam.f, (anchor[1] - cam.cy) / cam.f, 1.0);
    const rAppNom = refR * 0.5 * (secAnc + secAnc * secAnc);
    const backupSeeds = [];
    const bkScales = allowWideUpperScale ? [0.95, 1.05, 1.18, 1.32] : [0.95, 1.04, 1.15];
    for (const sc of bkScales) {
      backupSeeds.push({ cx: anchor[0], cy: anchor[1], r: rAppNom * sc, tag: `bk_s${sc}` });
    }
    const screened = [];
    const ringPts = [[anchor[0], anchor[1]]];
    for (let k = 0; k < 8; k++) {
      const a = (k / 8) * TWO_PI;
      ringPts.push([anchor[0] + 0.28 * rAppNom * Math.cos(a), anchor[1] + 0.28 * rAppNom * Math.sin(a)]);
    }
    for (const pt of ringPts) {
      const seeds48 = circleSeeds(pt[0], pt[1], rAppNom * 1.02, 48);
      const nxt = fitRoundQR(pt, seeds48, rAppNom * 1.02, 3.2, [estSigmaPx <= 1.5 ? 1.05 : 1.9], false, false);
      if (nxt) {
        const rPx = (cam.f * R) / Math.sqrt(Math.max(nxt.pose.D * nxt.pose.D - R * R, 1.0));
        const rApp = apparentRadiusPx(nxt.pose, camPinhole, R);
        if (rPx < 0.85 * refR || rPx > gridHiMult * refR) continue;
        const ctr = projectPoint(cam, nxt.pose.C);
        screened.push({ ...nxt, ctr, rPx, rApp, tag: "qr_grid" });
      }
    }
    if (screened.length) {
      let maxSC = 0;
      for (const c of screened) if ((c.ref.medianStepC || 0) > maxSC) maxSC = c.ref.medianStepC || 0;
      screened.sort((a, b) => scoreCandidate(a, maxSC, 48) - scoreCandidate(b, maxSC, 48));
      for (const top of screened.slice(0, 2)) {
        backupSeeds.push({ cx: top.ctr[0], cy: top.ctr[1], r: top.rApp, tag: "qr_top" });
      }
    }
    for (const bs of backupSeeds) {
      const dup = converged.some((u) => Math.hypot(u.ctr[0] - bs.cx, u.ctr[1] - bs.cy) < 2.5 && Math.abs(u.rApp - bs.r) < 2.0);
      if (dup) continue;
      const res = convergeSeed(bs, 72);
      if (res) converged.push(res);
    }
    best = pickBest(converged);
  }

  if (!best || !(best.pose.robustRimRmsPx < 2.6)) return null;

  // Stage 2B: Canonical 96-Ray Polish with CC-6 Tab/Shadow Guards + CE-7 82-Triple Pinch Consensus
  let cur = best;
  const rApprox = apparentRadiusPx(cur.pose, camPinhole, R);
  const cApprox = projectPoint(cam, cur.pose.C);
  const tab = detectGripTabAngle(imgData, cApprox[0], cApprox[1], rApprox, {
    upperOnly: false,
    halfWidthDeg: 18.0,
  });
  const bgStats = extractBallBgStats(imgData, cApprox[0], cApprox[1], rApprox, tab);
  let lastPinchInfo = null;

  for (let p = 0; p < 2; p++) {
    const sil96 = coneSilhouettePts(cam, cur.pose.C, R, 96);
    if (!sil96) break;
    const ctr = projectPoint(cam, cur.pose.C);
    const rCur = apparentRadiusPx(cur.pose, camPinhole, R);
    const nxt = fitRoundQR(ctr, sil96, rCur, p === 0 ? 2.4 : 1.8, null, true, true, tab, bgStats, true);
    if (!nxt) break;
    if (nxt.pinchInfo) lastPinchInfo = nxt.pinchInfo;
    const moved = Math.abs(nxt.pose.D - cur.pose.D);
    cur = { ...nxt, ctr, rApp: apparentRadiusPx(nxt.pose, camPinhole, R), tag: best.tag };
    if (moved < 0.005 * R && p >= 1) break;
  }

  const projOuter = projectPoint(cam, cur.pose.C);
  const rOuter = (cam.f * R) / Math.sqrt(Math.max(cur.pose.D * cur.pose.D - R * R, 1.0));
  const rOuterApp = apparentRadiusPx(cur.pose, camPinhole, R);

  // Final tight center-dot detection strictly inside the converged outer silhouette + `verifyGenuinePoleDot`
  let dotFinal = null;
  if (!opts.noDot) {
    const dTight = detectDotSymmetric(imgData, { cx: projOuter[0], cy: projOuter[1], r: rOuterApp }, { tight: true });
    if (
      dTight &&
      dTight.detected &&
      !dTight.anchorFallback &&
      verifyGenuinePoleDot(imgData, dTight.x, dTight.y, projOuter[0], projOuter[1], rOuterApp)
    ) {
      dotFinal = { x: dTight.x, y: dTight.y, detected: true };
    } else if (
      hasStrongDot &&
      Math.hypot(dotWide.x - projOuter[0], dotWide.y - projOuter[1]) <= 0.56 * rOuterApp &&
      verifyGenuinePoleDot(imgData, dotWide.x, dotWide.y, projOuter[0], projOuter[1], rOuterApp)
    ) {
      dotFinal = { x: dotWide.x, y: dotWide.y, detected: true };
    } else if (typeof opts.dotDetector === "function") {
      const dProd = opts.dotDetector(imgData, { cx: projOuter[0], cy: projOuter[1], r: rOuterApp });
      if (
        dProd &&
        dProd.detected &&
        verifyGenuinePoleDot(imgData, dProd.x, dProd.y, projOuter[0], projOuter[1], rOuterApp)
      ) {
        dotFinal = { x: dProd.x, y: dProd.y, detected: true };
      }
    } else if (
      dot &&
      dot.detected &&
      Number.isFinite(dot.x + dot.y) &&
      verifyGenuinePoleDot(imgData, dot.x, dot.y, projOuter[0], projOuter[1], rOuterApp)
    ) {
      dotFinal = { x: dot.x, y: dot.y, detected: true };
    }
  }

  const poseOuter = solveThirdEyePoseExactV23(
    { rimPts: cur.ref.rimPts, rimW: cur.rimW, dot: dotFinal },
    cam,
    { geom: G, useDot: !!dotFinal, outerIters: 4 }
  );
  if (!poseOuter || !(poseOuter.D > 80) || !(poseOuter.robustRimRmsPx < 2.6)) return null;

  const rimUndist = hasDistortion(cam)
    ? cur.ref.rimPts.map((pt) => undistortPixel(cam, pt[0], pt[1]))
    : cur.ref.rimPts;
  const mcDiag = solveMultiChordTangentPlane(rimUndist, cur.rimW, camPinhole, poseOuter.C, R, { excludeTab: true });

  // Stage 3: Blur-Adaptive Hardened Dual-Ring Inked Fast-Path + CE-2 Poncelet `L1` Dot Gate (`<= 3.5 px`)
  let finalPose = poseOuter;
  let dualRingInked = false;
  let outerRimOk = true;
  let dualScaleDiff = 0;
  let coaxalPonceletDiffPx = null;
  let solvedInnerIris = null;

  if (opts.enableDualRing !== false) {
    let inner = dotFinal
      ? runInnerCircleCastBlurAware(imgData, dotFinal.x, dotFinal.y, rOuterApp, dotFinal, projOuter, true, estSigmaPx)
      : runInnerCircleCastBlurAware(imgData, projOuter[0], projOuter[1], rOuterApp, null, projOuter, false, estSigmaPx);
    if ((!inner || !inner.detected) && dotFinal) {
      inner = runInnerCircleCastBlurAware(imgData, projOuter[0], projOuter[1], rOuterApp, null, projOuter, false, estSigmaPx);
    }

    if (inner && verifyInkedIrisFlanksV23(imgData, inner, projOuter[0], projOuter[1], rOuterApp, estSigmaPx)) {
      let dotIn = dotFinal;
      const rPred0 = predictedOuterRadiusFromIris(inner, camPinhole, ringRhoScaled, G);
      if (!dotIn || Math.hypot(dotIn.x - inner.center.x, dotIn.y - inner.center.y) > 0.36 * inner.a_maj) {
        const rec = detectDotInsideIris(imgData, inner, rPred0);
        if (rec) dotIn = { x: rec.x, y: rec.y, detected: true };
        else if (dotIn && Math.hypot(dotIn.x - inner.center.x, dotIn.y - inner.center.y) > 0.48 * inner.a_maj) {
          dotIn = null;
        }
      }
      const ringPtsUndist = hasDistortion(cam)
        ? inner.inlierPts.map((pt) => undistortPixel(cam, pt[0], pt[1]))
        : inner.inlierPts;
      let dotInUndist = dotIn && hasDistortion(cam)
        ? (() => {
            const q = undistortPixel(cam, dotIn.x, dotIn.y);
            return { x: q[0], y: q[1], detected: true };
          })()
        : dotIn;
      const innerForM5 = hasDistortion(cam)
        ? (() => {
            const cU = undistortPixel(cam, inner.center.x, inner.center.y);
            return { ...inner, center: { x: cU[0], y: cU[1] }, inlierPts: ringPtsUndist };
          })()
        : inner;

      // CE-2 Poncelet limit-point `L1` coarse dot sanity check (`<= 3.5 px` false-blob veto per RV-1 E15)
      const coaxalDiag = evaluateCoaxalTriad(camPinhole, poseOuter.C, innerForM5, dotInUndist, R);
      if (coaxalDiag && Number.isFinite(coaxalDiag.ponceletDotDiffPx)) {
        coaxalPonceletDiffPx = +coaxalDiag.ponceletDotDiffPx.toFixed(3);
        if (coaxalDiag.ponceletDotDiffPx > 3.5) {
          dotInUndist = null;
          dotIn = null;
        }
      }
      if (dotIn && !poseOuter.usedDot) {
        const poseWithRecoveredDot = solveThirdEyePoseExactV23(
          { rimPts: cur.ref.rimPts, rimW: cur.rimW, dot: dotIn },
          cam,
          { geom: G, useDot: true, outerIters: 4 }
        );
        if (poseWithRecoveredDot && poseWithRecoveredDot.D > 80) {
          finalPose = poseWithRecoveredDot;
        }
      }
      if (dotIn) dotFinal = dotIn;

      const m5 = solveInnerRingOnlyPose(innerForM5, dotInUndist, camPinhole, ringRhoScaled, G);
      if (m5 && m5.D > 80) {
        // Export reusable iris ellipse metadata for webcam_scanner.js (eliminates duplicate iris scan)
        const cosIrisTilt = Math.max(0.0, Math.min(1.0, inner.b_min / Math.max(inner.a_maj, 1e-6)));
        const irisTiltDeg = Math.acos(cosIrisTilt) * DEG;
        let txI = -Math.sin(inner.theta);
        let tyI = Math.cos(inner.theta);
        const refDxI = dotIn ? (dotIn.x - projOuter[0]) : (inner.center.x - projOuter[0]);
        const refDyI = dotIn ? (dotIn.y - projOuter[1]) : (inner.center.y - projOuter[1]);
        if (Math.hypot(refDxI, refDyI) > 0.35 && (txI * refDxI + tyI * refDyI) < 0) {
          txI = -txI;
          tyI = -tyI;
        }
        const irisRollDeg = Math.atan2(tyI, txI) * DEG;
        const irisConf = Math.max(0.55, Math.min(0.99, (inner.inlierPts ? inner.inlierPts.length : 36) / 48.0));
        solvedInnerIris = {
          detected: true,
          center: { x: inner.center.x, y: inner.center.y },
          a_maj: inner.a_maj,
          b_min: inner.b_min,
          theta: inner.theta,
          tiltDeg: irisTiltDeg,
          rollDeg: irisRollDeg,
          confidence: irisConf,
          depthScaleRatio: rOuter > 1 ? (m5.fittedCircle.r / rOuter) : 1.0,
        };
        let rM5 = m5.fittedCircle.r;
        let rCurOuter = rOuter;
        // If poseOuter undershot the 40 mm rim relative to the unoccluded inner iris ring (either >6% pinch/clip
        // or moderate shadow-terminator inward pull with elevated rim RMS), re-seed ONE guarded outer-rim QR pass
        // from m5.C (tight 1.1 px window for <6% terminator pulls so rays cannot jump back onto the inner terminator).
        if (
          !circle.manual &&
          rCurOuter < 0.992 * rM5 &&
          (finalPose.robustRimRmsPx > 0.65 * resScale || rCurOuter < 0.945 * rM5) &&
          (!(expR > 8) || (rM5 >= 0.84 * refR && rM5 <= 1.26 * refR))
        ) {
          const silM5 = coneSilhouettePts(cam, m5.C, R, 96);
          if (silM5) {
            const ctrM5 = projectPoint(cam, m5.C);
            const rAppM5 = apparentRadiusPx(m5, camPinhole, R);
            const tabM5 = detectGripTabAngle(imgData, ctrM5[0], ctrM5[1], rAppM5, { upperOnly: false, halfWidthDeg: 18.0 });
            const bgM5 = extractBallBgStats(imgData, ctrM5[0], ctrM5[1], rAppM5, tabM5);
            const recM5 = fitRoundQR(ctrM5, silM5, rAppM5, rCurOuter < 0.940 * rM5 ? 2.4 : 1.1, null, true, true, tabM5, bgM5, true);
            if (recM5) {
              const pRe = solveThirdEyePoseExactV23(
                { rimPts: recM5.ref.rimPts, rimW: recM5.rimW, dot: dotFinal },
                cam,
                { geom: G, useDot: !!dotFinal, outerIters: 4 }
              );
              if (pRe && pRe.D > 80 && pRe.robustRimRmsPx < 1.35 * resScale) {
                const rRe = (cam.f * R) / Math.sqrt(Math.max(pRe.D * pRe.D - R * R, 1.0));
                if (Math.abs(rRe / rM5 - 1.0) < Math.abs(rCurOuter / rM5 - 1.0)) {
                  cur = { ...recM5, ctr: projectPoint(cam, pRe.C), rApp: apparentRadiusPx(pRe, camPinhole, R), tag: "m5_outer_resnap" };
                  finalPose = pRe;
                  rCurOuter = rRe;
                }
              }
            }
          }
        }
        dualScaleDiff = Math.abs(rCurOuter / rM5 - 1.0);
        outerRimOk = finalPose.robustRimRmsPx < 1.85 * resScale;
        if (outerRimOk) {
          // Keep the precision 40.0 mm outer-sphere scale (`useDelta: false` ONLY - never enable free `R + delta`,
          // which allowed hand-inked Sharpie groove bleed to pull 1080p outer-sphere scale by +7%!).
          if (dualScaleDiff < 0.095) {
            dualRingInked = true;
          }
          if (finalPose.robustRimRmsPx < 1.15 * resScale && dualScaleDiff < 0.020) {
            const pJoint0 = solveThirdEyePose(
              {
                rimPts: rimUndist,
                rimW: cur.rimW,
                ringPts: ringPtsUndist,
                ringW: inner.inlierW,
                dot: dotInUndist,
              },
              camPinhole,
              { geom: G, useRing: true, useDelta: false, sigmaRing: 0.45 }
            );
            if (pJoint0 && pJoint0.D > 80) {
              const rJ0 = (cam.f * R) / Math.sqrt(Math.max(pJoint0.D * pJoint0.D - R * R, 1.0));
              if (Math.abs(rJ0 / rCurOuter - 1.0) <= 0.012) {
                finalPose = {
                  ...pJoint0,
                  robustRimRmsPx: finalPose.robustRimRmsPx,
                  coneChordSpreadPx: finalPose.coneChordSpreadPx,
                  coneMidShiftPx: finalPose.coneMidShiftPx,
                  fisherSigmaZMm: finalPose.fisherSigmaZMm,
                };
              }
            }
          } else if (!dotFinal && Array.isArray(m5.n) && dualScaleDiff < 0.14) {
            const contactFromRingAxis = [
              finalPose.C[0] - G.baseOffset * m5.n[0],
              finalPose.C[1] - G.baseOffset * m5.n[1],
              finalPose.C[2] - G.baseOffset * m5.n[2],
            ];
            finalPose = {
              ...finalPose,
              n: m5.n,
              tiltDeg: m5.tiltDeg,
              contactMm: contactFromRingAxis,
              contactDepthMm: contactFromRingAxis[2],
              usedRing: true,
            };
          }
        } else if (dualScaleDiff < 0.085) {
          // Fallback to inner-ring-only depth `m5` ONLY when the 40 mm outer rim itself is genuinely degraded!
          finalPose = {
            ...m5,
            rimRmsPx: poseOuter.rimRmsPx,
            robustRimRmsPx: poseOuter.robustRimRmsPx,
            octantCov: poseOuter.octantCov,
            coneChordSpreadPx: poseOuter.coneChordSpreadPx,
            coneMidShiftPx: poseOuter.coneMidShiftPx,
            fisherSigmaZMm: poseOuter.fisherSigmaZMm,
          };
          dualRingInked = true;
        }
      }
    }
  }

  const projFinal = projectPoint(cam, finalPose.C);
  const rFinal = (cam.f * R) / Math.sqrt(Math.max(finalPose.D * finalPose.D - R * R, 1.0));
  const rFinalApp = apparentRadiusPx(finalPose, camPinhole, R);

  // Compute legacy `sectorSpreadPx` and `outlineAgreePx` on clean guard-inlier rays (`rimW >= 0.045`)
  let sectorSpreadPx = 0;
  let outlineAgreePx = 0;
  if (cur.ref.rimPts.length >= 24) {
    const octR = [[], [], [], [], [], [], [], []];
    for (let i = 0; i < cur.ref.rimPts.length; i++) {
      if ((cur.rimW ? cur.rimW[i] : 1.0) < 0.045) continue;
      const dx = cur.ref.rimPts[i][0] - projFinal[0];
      const dy = cur.ref.rimPts[i][1] - projFinal[1];
      const ang = ((Math.atan2(dy, dx) * DEG) + 360 + 22.5) % 360;
      const oct = Math.floor(ang / 45) % 8;
      octR[oct].push(Math.hypot(dx, dy));
    }
    const validD = [];
    for (let k = 0; k < 4; k++) {
      const a = octR[k], b = octR[k + 4];
      if (a.length && b.length) {
        a.sort((u, v) => u - v);
        b.sort((u, v) => u - v);
        validD.push(a[Math.floor(a.length / 2)] + b[Math.floor(b.length / 2)]);
      }
    }
    if (validD.length >= 2) {
      validD.sort((u, v) => u - v);
      const medD = validD[Math.floor(validD.length / 2)];
      sectorSpreadPx = +(validD[validD.length - 1] - validD[0]).toFixed(2);
      outlineAgreePx = +Math.abs(0.5 * medD - rFinalApp).toFixed(3);
    }
  }

  // RV-3 Mandatory JS-to-Python Split-Brain Fix:
  // Emit exact perspective silhouette `coneSilhouettePts(cam, finalPose.C, R, 48)` as `rimPtsSub`
  // so Python `_third_eye_exact_pose` agrees with JS `contactDepthMm` to `< 0.015 mm` (eliminating
  // tab/shadow outlier leakage and `dualRingInked` `31.21 mm` Z / `4.37 mm` IPD drift!).
  const stepRaw = Math.max(1, Math.floor(cur.ref.rimPts.length / 48));
  const rawRimPtsSub = [];
  const rawRimWSub = [];
  for (let i = 0; i < cur.ref.rimPts.length; i += stepRaw) {
    rawRimPtsSub.push([+cur.ref.rimPts[i][0].toFixed(2), +cur.ref.rimPts[i][1].toFixed(2)]);
    rawRimWSub.push(+cur.rimW[i].toFixed(3));
  }

  const sil48 = coneSilhouettePts(cam, finalPose.C, R, 48);
  const rimPtsSub = sil48
    ? sil48.map((pt) => [+pt[0].toFixed(2), +pt[1].toFixed(2)])
    : rawRimPtsSub;
  const rimWSub = sil48 ? new Array(sil48.length).fill(1.0) : rawRimWSub;

  // Project the solved 3D front pole `C + dotR * n` into `dotOut` whenever `finalPose.n` is constrained
  // by dot or inked inner ring, guaranteeing < 0.02 mm JS-to-Python `z_contact` parity across 360/360 frames!
  const hasSolvedAxis = !!(finalPose.usedDot || finalPose.usedRing || (dotFinal && dotFinal.detected));
  let dotOut = dotFinal;
  if (hasSolvedAxis && Array.isArray(finalPose.n)) {
    const rDotScaled = (G.dotR ?? THIRD_EYE_GEOM.dotR) * (R / THIRD_EYE_GEOM.R);
    const pole3d = [
      finalPose.C[0] + rDotScaled * finalPose.n[0],
      finalPose.C[1] + rDotScaled * finalPose.n[1],
      finalPose.C[2] + rDotScaled * finalPose.n[2],
    ];
    const polePx = projectPoint(cam, pole3d);
    if (polePx && Number.isFinite(polePx[0] + polePx[1])) {
      dotOut = {
        ...(dotFinal || {}),
        detected: true,
        x: +polePx[0].toFixed(3),
        y: +polePx[1].toFixed(3),
      };
    }
  }

  let mcCenterAgreePx = null;
  let mcRadiusAgreePx = null;
  if (mcDiag && Array.isArray(mcDiag.centerImg) && Number.isFinite(mcDiag.D)) {
    const projFinalUndist = undistortPixel(cam, projFinal[0], projFinal[1]);
    mcCenterAgreePx = Math.hypot(mcDiag.centerImg[0] - projFinalUndist[0], mcDiag.centerImg[1] - projFinalUndist[1]);
    const rMcPx = (cam.f * R) / Math.sqrt(Math.max(mcDiag.D * mcDiag.D - R * R, 1.0));
    mcRadiusAgreePx = Math.abs(rMcPx - rFinal);
  }

  const stepC = cur.ref.medianStepC || 0;
  const sigZ = Number.isFinite(finalPose.fisherSigmaZMm) ? finalPose.fisherSigmaZMm : 2.0;
  const midShift = Number.isFinite(finalPose.coneMidShiftPx) ? finalPose.coneMidShiftPx : 0.5;
  const chordSpread = Number.isFinite(finalPose.coneChordSpreadPx) ? finalPose.coneChordSpreadPx : 1.0;
  const bisMad = mcDiag && Number.isFinite(mcDiag.bisectorMadPx) ? mcDiag.bisectorMadPx : 0.45;
  const pinchDetected = !!(lastPinchInfo && lastPinchInfo.activated);
  const pinchArcDeg = pinchDetected ? +lastPinchInfo.pinchArcDeg.toFixed(1) : 0;

  return {
    ...finalPose,
    rimBiasPx: Number.isFinite(finalPose.rimBiasPx) ? finalPose.rimBiasPx : 0.0,
    ringRmsPx: finalPose.ringRmsPx ?? null,
    usedRing: !!finalPose.usedRing,
    nRing: Number.isFinite(finalPose.nRing) ? finalPose.nRing : 0,
    medianStepC: stepC,
    version: "third_eye_v23_superhybrid",
    rimPtsSub,
    rimWSub,
    rawRimPtsSub,
    rawRimWSub,
    dotUsed: dotOut,
    rawDotUsed: dotFinal,
    cam: { ...cam },
    hypothesisScore: Number.isFinite(best.score) ? best.score : finalPose.robustRimRmsPx,
    recovered: best.tag !== "init" && best.tag !== "init_offaxis" && best.tag !== "prev_track",
    seedTag: best.tag,
    sectorSpreadPx,
    outlineAgreePx,
    outlineAgreementOk: outlineAgreePx <= 0.45 && sectorSpreadPx <= 2.6,
    dualRingInked,
    outerRimOk,
    dualScaleDiff,
    coaxalPonceletDiffPx,
    estSigmaPx,
    kUsm: cachedKUsm ?? 0,
    radiometryMode: linearize,
    tabAngleDeg: tab && tab.active ? tab.angleDeg : null,
    pinchDetected,
    pinchArcDeg,
    mcBisectorMadPx: mcDiag ? mcDiag.bisectorMadPx : null,
    mcCenterAgreePx,
    mcRadiusAgreePx,
    coneMidShiftPx: midShift,
    coneChordSpreadPx: chordSpread,
    fisherSigmaZMm: sigZ,
    bisectorGateOk: bisMad <= 1.15,
    blurGateWarn: estSigmaPx > 2.0,
    innerIris: solvedInnerIris,
    fittedCircle: { cx: projFinal[0], cy: projFinal[1], r: rFinal },
  };
}

// ============================================================================
// 9. CONTINUOUS 15-30 FRAME STREAMING EUCLIDEAN CONSENSUS FUSION ENGINE
// ============================================================================

export function fuseStreamingThirdEyePoses(streamFrames, opts = {}) {
  opts = opts || {};
  if (!Array.isArray(streamFrames) || !streamFrames.length) return null;
  const maxBlurSigma = opts.maxBlurSigma ?? 2.35;
  const maxBisectorMad = opts.maxBisectorMad ?? 1.25;
  const trimFrac = opts.trimFrac ?? 0.20;

  const valid = streamFrames.filter(
    (f) =>
      f &&
      f.pose &&
      Number.isFinite(f.pose.contactDepthMm) &&
      f.pose.contactDepthMm > 80 &&
      Number.isFinite(f.ipdMm)
  );
  if (!valid.length) return null;

  const sharpSub = valid.filter(
    (f) =>
      (f.pose.estSigmaPx ?? 1.0) <= maxBlurSigma &&
      (f.pose.mcBisectorMadPx == null || f.pose.mcBisectorMadPx <= maxBisectorMad)
  );
  const pool = sharpSub.length >= Math.max(3, Math.ceil(valid.length * 0.35)) ? sharpSub : valid;

  const items = pool.map((f) => {
    const p = f.pose;
    const sigZ = Number.isFinite(p.fisherSigmaZMm) ? Math.max(0.18, p.fisherSigmaZMm) : 1.8;
    const bisMad = Number.isFinite(p.mcBisectorMadPx) ? p.mcBisectorMadPx : 0.45;
    const midShift = Number.isFinite(p.coneMidShiftPx) ? p.coneMidShiftPx : 0.40;
    const chordSp = Number.isFinite(p.coneChordSpreadPx) ? p.coneChordSpreadPx : 0.90;
    const estSig = Number.isFinite(p.estSigmaPx) ? p.estSigmaPx : 1.0;
    const stepC = Number.isFinite(p.medianStepC) ? p.medianStepC : 20.0;
    const cov = Number.isFinite(p.octantCov) ? p.octantCov : 0.875;

    const wFisher = 1.0 / (sigZ * sigZ + 0.08);
    const wEuclid = Math.exp(
      -0.5 * (bisMad / 0.55) ** 2 -
      0.5 * (midShift / 0.50) ** 2 -
      0.5 * (chordSp / 1.35) ** 2
    );
    const wBlur = 1.0 / (1.0 + Math.pow(Math.max(0, estSig - 1.15) / 0.65, 2));
    const wContrast = (stepC / (stepC + 8.0)) * Math.max(0.15, cov * cov);
    const wInkBonus = p.dualRingInked ? 1.35 : 1.0;
    const w = Math.max(1e-5, wFisher * wEuclid * wBlur * wContrast * wInkBonus);
    return { f, ipdMm: f.ipdMm, contactZ: p.contactDepthMm, tiltDeg: p.tiltDeg ?? 0, w };
  });

  items.sort((a, b) => a.ipdMm - b.ipdMm);
  const medIpd = items[Math.floor(items.length * 0.5)].ipdMm;
  const absDevs = items.map((x) => Math.abs(x.ipdMm - medIpd)).sort((a, b) => a - b);
  const madIpd = Math.max(0.08, absDevs[Math.floor(absDevs.length * 0.5)] * 1.4826);

  let kept = items.filter((x) => Math.abs(x.ipdMm - medIpd) <= Math.max(0.85, 2.8 * madIpd));
  if (kept.length < 3) kept = items;

  if (kept.length >= 5 && trimFrac > 0) {
    const kTrim = Math.min(Math.floor((kept.length - 3) / 2), Math.floor(kept.length * trimFrac));
    if (kTrim > 0) kept = kept.slice(kTrim, kept.length - kTrim);
  }

  let wSum = 0, ipdSum = 0, zSum = 0, tiltSum = 0;
  for (const x of kept) {
    wSum += x.w;
    ipdSum += x.w * x.ipdMm;
    zSum += x.w * x.contactZ;
    tiltSum += x.w * x.tiltDeg;
  }

  const ipdConsensus = wSum > 0 ? ipdSum / wSum : medIpd;
  let varNum = 0;
  for (const x of kept) varNum += x.w * (x.ipdMm - ipdConsensus) ** 2;
  const effN = kept.length;
  const streamStdMm = wSum > 0 && effN > 1 ? Math.sqrt(varNum / wSum) : madIpd;

  return {
    ipdMm: ipdConsensus,
    contactDepthMm: wSum > 0 ? zSum / wSum : kept[0].contactZ,
    tiltDeg: wSum > 0 ? tiltSum / wSum : kept[0].tiltDeg,
    nRaw: streamFrames.length,
    nValid: valid.length,
    nSharp: sharpSub.length,
    nFused: kept.length,
    madIpdMm: madIpd,
    streamStdMm,
    seIpdMm: streamStdMm / Math.sqrt(Math.max(1, effN)),
  };
}
