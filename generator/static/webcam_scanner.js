/**
 * 100% Client-Side RAM-Only Webcam 3D Face Scanner for Third Eye VR Suite (TEVRS).
 *
 * Uses MediaPipe Face Landmarker + Selfie Segmenter (WASM/WebGL via jsDelivr,
 * lazy-loaded ONLY when the user opens the scanner) to capture:
 *   1. Forehead ISO/IEC 7810 ID-1 card (85.60 x 53.98 mm) calibration frame with
 *      automatic forehead ROI quad detection + interactive 4-corner fine-tuning
 *      (plus optional known-IPD cross-check / skip-card mode).
 *   2. Guided FaceID-style multi-pose keyframes (Front, +/-22°, +/-38°, +/-50° profile,
 *      up/down pitch) with live framing, motion-blur, and neutral-expression guards,
 *      plus outer profile silhouette extraction on yawed views.
 *
 * Zero camera frames ever leave browser RAM; stream tracks stop the instant capture ends.
 */

import {
  measureThirdEyeBall,
  contactAnchoredBrowDz,
  undistortNorm,
  prewarmQRBasis,
  fuseStreamingThirdEyePoses,
} from "./third_eye_solver.js?v=20261227a";

const MEDIAPIPE_VERSION = "0.10.18";
// Exact pinned immutable upstream module (matches path-scoped CSP; no mutable +esm rebundle)
const MEDIAPIPE_ESM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/vision_bundle.mjs`;
const MEDIAPIPE_WASM = `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${MEDIAPIPE_VERSION}/wasm`;
// Self-hosted same-origin model files (zero calls to storage.googleapis.com!)
const FACE_LANDMARKER_FILE = "face_landmarker.task";
const SELFIE_SEGMENTER_FILE = "selfie_segmenter.tflite";

const CARD_W_MM = 85.60;
const CARD_H_MM = 53.98;
const CARD_CORNER_R_MM = 3.18; // ISO/IEC 7810 ID-1 standard corner radius
const CARD_ASPECT = CARD_W_MM / CARD_H_MM; // 1.58577
const CARD_R_FRAC_W = CARD_CORNER_R_MM / CARD_W_MM; // 0.03715
const CARD_R_FRAC_H = CARD_CORNER_R_MM / CARD_H_MM; // 0.05891
const DEFAULT_SPHERE_DIAM_MM = 40.0;
const SPHERE_ARC_SPAN_DEG = 360.0; // Full 360-deg 4-quadrant RANSAC (auto-ignores top handle, side handle, or bottom fingers!)
const IRIS_RING_POLAR_DEG = 27.0; // Concentric U-groove iris ring at 27.0 deg polar angle (major circle ~18.28 mm on 40.00 mm ball)
const IRIS_RING_COS_POLAR = Math.cos((IRIS_RING_POLAR_DEG * Math.PI) / 180.0);
const IRIS_RING_MID_CHORD_RATIO = 0.448; // 3D mid-groove chord / outer diameter ratio (~17.92 / 40.00 mm; ~0.464 apparent at 50 cm)

// Gullstrand #1 exact schematic eye & monitor-preview gaze geometry (100% parity with webcam_reconstruct.py)
const EYE_ROTATION_CENTER_OFFSET_MM = 10.4463;
const CORNEAL_CURVATURE_ROT_OFFSET_MM = 5.8000;
const CLINICAL_ANGLE_KAPPA_DEG = 5.0;
const SCREEN_PREVIEW_VERTICAL_OFFSET_MM = 165.0;

/**
 * Convert 3D near dark-entrance-pupil baseline to Far VR IPD under the active gaze mode:
 *   - "far": Parallel far gaze (0.0 mm vergence).
 *   - "screen" / "auto": Monitor preview gaze (~165 mm below top-bezel webcam) with 3D slant distance,
 *     downward gaze lever foreshortening cos(alpha), and Gullstrand #1 clinical Angle Kappa conversion
 *     from dark anatomical pupil center to visual-axis / corneal-reflex Far IPD.
 *   - "lens": Direct convergence onto the physical camera lens pinhole (10.4463 mm rotation-center offset).
 */
export function nearToFarIpdForGaze(nearIpdMm, zEpMm, gazeMode = "lens") {
  const nearVal = Number(nearIpdMm);
  if (!Number.isFinite(nearVal)) return null;
  const mode = String(gazeMode || "lens").trim().toLowerCase();
  if (mode === "far") return nearVal;
  const zEp = Math.max(Number(zEpMm) || 450.0, 180.0);
  if (mode === "screen" || mode === "auto") {
    const dScreen = Math.hypot(zEp, SCREEN_PREVIEW_VERTICAL_OFFSET_MM);
    const cosAlpha = zEp / dScreen;
    const kappaRad = (CLINICAL_ANGLE_KAPPA_DEG * Math.PI) / 180.0;
    const vergMult = 1.0 + (EYE_ROTATION_CENTER_OFFSET_MM * Math.cos(kappaRad)) / dScreen;
    const kappaShiftMm =
      2.0 *
      Math.max(0.0, EYE_ROTATION_CENTER_OFFSET_MM * cosAlpha - CORNEAL_CURVATURE_ROT_OFFSET_MM) *
      Math.sin(kappaRad);
    return nearVal * vergMult - kappaShiftMm;
  }
  return nearVal * (1.0 + EYE_ROTATION_CENTER_OFFSET_MM / zEp);
}

// Guided 3-shot multi-distance Step 1 forehead calibration targets (narrow +-4% lean stops prevent AF/perspective drift)
const CARD_SHOT_TARGETS = [
  {
    id: "normal",
    short: "1. Normal",
    tabShort: "Normal",
    scale: 1.00,
    label: "HOLD TOP EDGE · STARE AT THE THIRD EYE DOT ON SCREEN",
    prompt: "Shot 1/3 (Normal): Hold tool by TOP edge, stare at the Third Eye dot on screen & hold steady...",
  },
  {
    id: "closer",
    short: "2. Closer",
    tabShort: "Closer",
    scale: 1.06,
    label: "LEAN ~3 CM SLIGHTLY CLOSER · STARE AT THE DOT ON SCREEN",
    prompt: "Shot 2/3 (Closer): Lean ~3 cm slightly closer while staring at the dot on screen & hold steady...",
  },
  {
    id: "farther",
    short: "3. Back",
    tabShort: "Back",
    scale: 0.94,
    label: "LEAN ~3 CM SLIGHTLY BACK · STARE AT THE DOT ON SCREEN",
    prompt: "Shot 3/3 (Back): Lean ~3 cm slightly back while staring at the dot on screen & hold steady...",
  },
];

// Client-side port of `webcam_reconstruct.py:WEBCAM_FOV_PRIORS` (nominal 16:9 HFOV deg, Brown-Conrady k1, prior weight)
const WEBCAM_FOV_PRIORS = [
  [/elgato.*facecam.*pro/i, "Elgato Facecam Pro", 82.0, -0.04, 0.35],
  [/elgato.*facecam/i, "Elgato Facecam", 74.0, -0.02, 0.35],
  [/mx\s*brio/i, "Logitech MX Brio", 78.0, -0.03, 0.25],
  [/brio\s*4k|logitech\s*brio/i, "Logitech Brio", 78.0, -0.04, 0.20],
  [/streamcam/i, "Logitech StreamCam", 70.0, -0.02, 0.30],
  [/c930e|c930/i, "Logitech C930e", 82.0, -0.05, 0.30],
  [/c922|c920|hd\s*pro\s*webcam/i, "Logitech C920/C922", 70.4, -0.03, 0.40],
  [/c270/i, "Logitech C270", 52.0, -0.02, 0.35],
  [/c505|c525/i, "Logitech C505/C525", 58.0, -0.02, 0.30],
  [/razer.*kiyo.*pro/i, "Razer Kiyo Pro", 80.0, -0.05, 0.20],
  [/razer.*kiyo/i, "Razer Kiyo", 72.0, -0.03, 0.35],
  [/insta360\s*link/i, "Insta360 Link", 69.0, -0.02, 0.35],
  [/obsbot.*tiny/i, "OBSBOT Tiny", 75.0, -0.03, 0.25],
  [/lifecam\s*studio|lifecam\s*cinema/i, "Microsoft LifeCam", 66.0, -0.03, 0.35],
  [/anker.*powerconf|ankerwork/i, "Anker PowerConf", 78.0, -0.04, 0.25],
  [/studio\s*display/i, "Apple Studio Display", 78.0, -0.02, 0.20],
  [/continuity\s*camera/i, "iPhone Continuity Camera", 68.0, -0.01, 0.25],
  [/facetime\s*hd/i, "Apple FaceTime HD", 74.0, -0.02, 0.15],
  [/front\s*camera|truedepth/i, "Mobile Front Camera", 68.0, -0.01, 0.15],
];

export function lookupWebcamPrior(deviceLabel, imgW = 1280, imgH = 720) {
  const w = Math.max(Number(imgW) || 1280, 160);
  const h = Math.max(Number(imgH) || 720, 120);
  const label = String(deviceLabel || "").trim();
  const aspect = w / h;
  let hfovDeg = 70.0;
  let k1 = 0.0;
  let weight = 0.12;
  let matched = "Generic Webcam (Auto-Calibrated)";

  if (label) {
    let hit = false;
    for (const [rx, name, fov16x9, k1Val, wVal] of WEBCAM_FOV_PRIORS) {
      if (rx.test(label)) {
        hit = true;
        matched = name;
        const hfovRad16x9 = (fov16x9 * Math.PI) / 180.0;
        if (aspect < 1.0) {
          hfovDeg = (2.0 * Math.atan(Math.tan(0.5 * hfovRad16x9) * aspect) * 180.0) / Math.PI;
        } else {
          const scaleCrop = Math.min(aspect / (16.0 / 9.0), 1.0);
          hfovDeg = (2.0 * Math.atan(Math.tan(0.5 * hfovRad16x9) * scaleCrop) * 180.0) / Math.PI;
        }
        k1 = k1Val;
        weight = wVal;
        break;
      }
    }
    if (!hit && aspect < 1.0) {
      const vfovRad = (68.0 * Math.PI) / 180.0;
      hfovDeg = (2.0 * Math.atan(Math.tan(0.5 * vfovRad) * aspect) * 180.0) / Math.PI;
      matched = "Portrait Camera (Auto-Calibrated)";
    }
  } else if (aspect < 1.0) {
    const vfovRad = (68.0 * Math.PI) / 180.0;
    hfovDeg = (2.0 * Math.atan(Math.tan(0.5 * vfovRad) * aspect) * 180.0) / Math.PI;
  }

  const fPx = (0.5 * w) / Math.tan((0.5 * hfovDeg * Math.PI) / 180.0);
  return {
    matchedProfile: matched,
    hfovDegPrior: hfovDeg,
    fPxPrior: fPx,
    k1Prior: k1,
    priorWeight: weight,
  };
}

// Guided multi-pose targets (yaw in raw unmirrored camera deg: + = nose points image-right, - = image-left)
// Ordered as smooth continuous sweeps: Center -> Left (1, 2, 3) -> Right (1, 2, 3) -> Up -> Down.
// Any pose is still auto-captured in any order the user turns!
const POSE_TARGETS = [
  { id: "front",      label: "Look Straight Ahead",    cue: "Look Straight",     short: "Center",  dir: "center", tier: 0, check: (y, p) => Math.abs(y) <= 8.5 && Math.abs(p) <= 10, rgb: true,  sil: false, core: true },
  { id: "yaw_L25",    label: "Turn Slowly Left",       cue: "Turn Left",         short: "Left 1",  dir: "left",   tier: 1, check: (y, p) => y >= 15 && y <= 31 && Math.abs(p) <= 20,  rgb: true,  sil: false, core: true },
  { id: "yaw_L50",    label: "Keep Turning Left",      cue: "Keep Turning Left", short: "Left 2",  dir: "left",   tier: 2, check: (y, p) => y >= 32 && y <= 46 && Math.abs(p) <= 26,  rgb: false, sil: true,  core: true },
  { id: "profile_L",  label: "Turn Further Left",      cue: "Full Left",         short: "Left 3",  dir: "left",   tier: 3, check: (y, p) => y >= 47 && Math.abs(p) <= 32,               rgb: false, sil: true,  core: false },
  { id: "yaw_R25",    label: "Turn Slowly Right",      cue: "Turn Right",        short: "Right 1", dir: "right",  tier: 1, check: (y, p) => y <= -15 && y >= -31 && Math.abs(p) <= 20, rgb: true,  sil: false, core: true },
  { id: "yaw_R50",    label: "Keep Turning Right",     cue: "Keep Turning Right",short: "Right 2", dir: "right",  tier: 2, check: (y, p) => y <= -32 && y >= -46 && Math.abs(p) <= 26, rgb: false, sil: true,  core: true },
  { id: "profile_R",  label: "Turn Further Right",     cue: "Full Right",        short: "Right 3", dir: "right",  tier: 3, check: (y, p) => y <= -47 && Math.abs(p) <= 32,              rgb: false, sil: true,  core: false },
  { id: "pitch_up",   label: "Tilt Head Slightly Up",  cue: "Tilt Up",           short: "Up",      dir: "up",     tier: 1, check: (y, p) => Math.abs(y) <= 18 && p <= -10.5,            rgb: false, sil: false, core: false },
  { id: "pitch_down", label: "Tilt Head Slightly Down",cue: "Tilt Down",         short: "Down",    dir: "down",   tier: 1, check: (y, p) => Math.abs(y) <= 18 && p >= 10.5,             rgb: false, sil: false, core: false },
];

// Up/Down pitch poses stay locked until Center + Left + Right horizontal sweep completes (then Up -> Down!)
const HORIZONTAL_POSE_IDS = ["front", "yaw_L25", "yaw_L50", "profile_L", "yaw_R25", "yaw_R50", "profile_R"];

// Silent double-pass return-sweep keyframes captured as the user turns back from +/-50 deg extremes
const BONUS_RETURN_TARGETS = [
  { id: "yaw_L25_2", baseId: "yaw_L25", reqExtremes: ["yaw_L50"],            check: (y, p) => y >= 15 && y <= 31 && Math.abs(p) <= 20 },
  { id: "front_2",   baseId: "front",   reqExtremes: ["yaw_L50", "yaw_R50"], check: (y, p) => Math.abs(y) <= 8.5 && Math.abs(p) <= 10 },
  { id: "yaw_R25_2", baseId: "yaw_R25", reqExtremes: ["yaw_R50"],            check: (y, p) => y <= -15 && y >= -31 && Math.abs(p) <= 20 },
];

const _NAV = typeof navigator !== "undefined" ? navigator : null;
const IS_IOS_OR_MOBILE =
  /iPad|iPhone|iPod|Android/i.test(_NAV?.userAgent || "")
  || (_NAV?.platform === "MacIntel" && (_NAV?.maxTouchPoints || 0) > 1);
const IS_IOS =
  /iPad|iPhone|iPod/i.test(_NAV?.userAgent || "")
  || (_NAV?.platform === "MacIntel" && (_NAV?.maxTouchPoints || 0) > 1);

let mpModulePromise = null;
let faceLandmarkerPromise = null;
let faceLandmarkerDelegate = null;
let imageSegmenterPromise = null;

async function releaseMediaPipeMemory() {
  try {
    if (faceLandmarkerPromise) {
      const lm = await faceLandmarkerPromise.catch(() => null);
      lm?.close?.();
    }
  } catch (_) {}
  try {
    if (imageSegmenterPromise) {
      const seg = await imageSegmenterPromise.catch(() => null);
      seg?.close?.();
    }
  } catch (_) {}
  faceLandmarkerPromise = null;
  faceLandmarkerDelegate = null;
  imageSegmenterPromise = null;
}

async function loadMediaPipe(api, onStatus) {
  if (!mpModulePromise) {
    if (onStatus) onStatus("Loading MediaPipe Face Vision (WASM, 100% local)...");
    mpModulePromise = import(MEDIAPIPE_ESM).catch((err) => {
      mpModulePromise = null;
      throw err;
    });
  }
  const mp = await mpModulePromise;
  const { FilesetResolver, FaceLandmarker, ImageSegmenter } = mp;
  const landmarkerUrl = api.webcamAssetUrl(FACE_LANDMARKER_FILE);
  const segmenterUrl = api.webcamAssetUrl(SELFIE_SEGMENTER_FILE);

  if (!faceLandmarkerPromise) {
    faceLandmarkerPromise = (async () => {
      const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
      const create = async (delegate) =>
        FaceLandmarker.createFromOptions(vision, {
          baseOptions: { modelAssetPath: landmarkerUrl, delegate },
          runningMode: "VIDEO",
          numFaces: 1,
          outputFaceBlendshapes: true,
          outputFacialTransformationMatrixes: true,
          minFaceDetectionConfidence: 0.45,
          minFacePresenceConfidence: 0.45,
          minTrackingConfidence: 0.45,
        });
      // On iOS Safari, CPU WASM avoids competing with WebGL 3D viewer GPU contexts & saves tab RAM
      if (IS_IOS) {
        faceLandmarkerDelegate = "CPU";
        return await create("CPU");
      }
      try {
        const lm = await create("GPU");
        faceLandmarkerDelegate = "GPU";
        return lm;
      } catch (err) {
        console.warn("[WebcamScanner] GPU delegate unavailable, falling back to CPU:", err);
        faceLandmarkerDelegate = "CPU";
        return await create("CPU");
      }
    })().catch((err) => {
      faceLandmarkerPromise = null;
      faceLandmarkerDelegate = null;
      throw err;
    });
  }

  // Lazy non-fatal selfie segmenter for crisp profile silhouette extraction (self-hosted!)
  if (!imageSegmenterPromise) {
    imageSegmenterPromise = (async () => {
      try {
        const vision = await FilesetResolver.forVisionTasks(MEDIAPIPE_WASM);
        return await ImageSegmenter.createFromOptions(vision, {
          baseOptions: { modelAssetPath: segmenterUrl, delegate: "CPU" },
          runningMode: "IMAGE",
          outputCategoryMask: false,
          outputConfidenceMasks: true,
        });
      } catch (err) {
        console.warn("[WebcamScanner] Selfie segmenter unavailable, falling back to landmark-only:", err);
        return null;
      }
    })();
  }

  const [landmarker, segmenter] = await Promise.all([faceLandmarkerPromise, imageSegmenterPromise]);
  return { landmarker, segmenter, delegate: faceLandmarkerDelegate || "CPU" };
}

/** Extract signed yaw & pitch (degrees) + OpenCV-frame 3D inter-eye unit vector from MediaPipe's 4x4 matrix. */
function poseAnglesFromMatrix(matData, lmNorm = null) {
  if (!matData || matData.length < 16) return null;
  // MediaPipe Tasks Vision outputs a column-major 4x4 OpenGL matrix (+X right, +Y up, +Z toward cam).
  // Column 0 = (m[0], m[1], m[2]) is +X head; Column 2 = (m[8], m[9], m[10]) is +Z face normal.
  let fx = matData[8];
  const fy = matData[9];
  const fz = matData[10];
  const isColMajor = Math.hypot(fx, fy, fz) >= 0.2;
  if (!isColMajor) {
    fx = matData[2];
  }
  let yawDeg = (Math.atan2(fx, Math.abs(fz) + 1e-6) * 180) / Math.PI;
  const pitchDeg = (Math.atan2(-fy, Math.hypot(fx, fz) + 1e-6) * 180) / Math.PI;
  if (lmNorm && lmNorm.length >= 264) {
    const noseX = lmNorm[4].x;
    const eyeMidX = 0.5 * (lmNorm[33].x + lmNorm[263].x);
    if (Math.abs(noseX - eyeMidX) > 0.015 && (noseX - eyeMidX) * yawDeg < 0) {
      yawDeg = -yawDeg;
    }
  }
  // RV-1 OpenGL -> OpenCV pinhole conversion: negate Y and Z on column 0 `(m[0], -m[1], -m[2])`
  let eyeAxisCv = null;
  if (isColMajor) {
    const ex = Number(matData[0]);
    const ey = -Number(matData[1]);
    const ez = -Number(matData[2]);
    const en = Math.hypot(ex, ey, ez);
    if (Number.isFinite(en) && en > 0.2) {
      eyeAxisCv = [ex / en, ey / en, ez / en];
    }
  }
  return { yawDeg, pitchDeg, eyeAxisCv };
}

/**
 * Exact 3D off-axis projective inter-eye baseline factor `hypot(ex - ez*xBarN, ey - ez*yBarN)` in OpenCV camera coords.
 * Cancels off-axis camera parallax `X_m / Z_m * sin(yaw)` identically (`0.000 mm` error vs `1/cos(yaw)` `1-2 mm` bias).
 */
function computeOffAxisEyeBaselineDenom(xnOs, ynOs, xnOd, ynOd, cardPose) {
  const dxN = xnOs - xnOd;
  const dyN = ynOs - ynOd;
  const dNorm = Math.hypot(dxN, dyN);
  if (!(dNorm > 1e-6)) return 1.0;
  const xBarN = 0.5 * (xnOs + xnOd);
  const yBarN = 0.5 * (ynOs + ynOd);

  let ex, ey, ez;
  if (cardPose && Array.isArray(cardPose.eyeAxisCv) && cardPose.eyeAxisCv.length === 3) {
    ex = cardPose.eyeAxisCv[0];
    ey = cardPose.eyeAxisCv[1];
    ez = cardPose.eyeAxisCv[2];
    if (ex * dxN + ey * dyN < 0) {
      ex = -ex;
      ey = -ey;
      ez = -ez;
    }
  } else {
    const yawRad = ((cardPose?.yawDeg || 0) * Math.PI) / 180.0;
    const cy = Math.cos(yawRad);
    const sy = Math.sin(yawRad);
    const uxE = dxN / dNorm;
    const uyE = dyN / dNorm;
    // When yawRad > 0 (nose shifts toward +X_cam), OS (+X_cam) swings deeper into +Z_cam (+sin(yaw))
    const sgnX = dxN >= 0 ? 1.0 : -1.0;
    ex = cy * uxE;
    ey = cy * uyE;
    ez = sy * sgnX;
  }
  return Math.max(0.75, Math.hypot(ex - ez * xBarN, ey - ez * yBarN));
}

/** Fallback geometric yaw/pitch from 2D landmarks if matrix isn't available. */
function poseAnglesFromLandmarks(lm) {
  const nose = lm[4];
  const lEye = lm[263];
  const rEye = lm[33];
  const midX = 0.5 * (lEye.x + rEye.x);
  const midY = 0.5 * (lEye.y + rEye.y);
  const eyeSpan = Math.max(Math.hypot(lEye.x - rEye.x, lEye.y - rEye.y), 0.04);
  const yawDeg = Math.max(-85, Math.min(85, ((nose.x - midX) / (0.5 * eyeSpan)) * 45));
  const pitchDeg = Math.max(-45, Math.min(45, (((nose.y - midY) / eyeSpan) - 0.42) * 75));
  return { yawDeg, pitchDeg };
}

/**
 * 22 rigid un-occluded mid-face anchors in the canonical GNM v4 head frame (mm, centered at the neutral pupil
 * midpoint - identical zero-pitch coordinate frame to `FOREHEAD_DZ_TABLE`).
 * Excludes all forehead/brow landmarks (occluded by the 40 mm Third Eye ball, ID-1 card, and fingers during Step 1)
 * and all mobile lower-jaw/mouth landmarks (`y >= -49.15 mm` subnasale).
 * Format: [mpIdx, xMm, yMm, zMm, weight].
 */
const MIDFACE_GNM_ANCHORS = Object.freeze([
  [33, -43.83, -3.04, -9.38, 1.40],
  [133, -18.38, -3.79, -4.19, 1.50],
  [362, 18.47, -3.82, -4.16, 1.50],
  [263, 43.85, -3.10, -9.45, 1.40],
  [168, 0.06, 2.62, 8.38, 1.50],
  [6, 0.07, -11.27, 15.53, 1.50],
  [197, 0.07, -22.14, 23.94, 1.20],
  [195, 0.06, -26.98, 27.74, 1.10],
  [5, 0.12, -30.48, 29.90, 1.00],
  [4, 0.11, -34.67, 31.34, 0.90],
  [1, 0.02, -39.87, 30.54, 0.90],
  [2, 0.05, -49.15, 17.15, 1.00],
  [98, -16.76, -47.87, 8.16, 1.10],
  [327, 16.85, -47.85, 8.19, 1.10],
  [205, -37.85, -43.99, 3.03, 0.90],
  [425, 37.89, -44.05, 2.96, 0.90],
  [36, -28.49, -36.74, 4.67, 1.00],
  [266, 28.54, -36.86, 4.61, 1.00],
  [123, -62.49, -34.82, -20.05, 0.80],
  [352, 62.62, -34.95, -20.10, 0.80],
  [93, -72.00, -40.33, -62.37, 0.65],
  [323, 71.96, -40.49, -62.51, 0.65],
]);

/** Solve a 6x6 symmetric positive-definite linear system `A * x = b` via Gaussian elimination with partial pivoting. */
function solveLinear6x6(A, b) {
  const M = new Float64Array(42);
  for (let r = 0; r < 6; r++) {
    for (let c = 0; c < 6; c++) M[r * 7 + c] = A[r * 6 + c];
    M[r * 7 + 6] = b[r];
  }
  for (let col = 0; col < 6; col++) {
    let piv = col;
    let maxV = Math.abs(M[col * 7 + col]);
    for (let r = col + 1; r < 6; r++) {
      const v = Math.abs(M[r * 7 + col]);
      if (v > maxV) {
        maxV = v;
        piv = r;
      }
    }
    if (!(maxV > 1e-12)) return null;
    if (piv !== col) {
      for (let c = col; c < 7; c++) {
        const tmp = M[col * 7 + c];
        M[col * 7 + c] = M[piv * 7 + c];
        M[piv * 7 + c] = tmp;
      }
    }
    const diag = M[col * 7 + col];
    for (let r = col + 1; r < 6; r++) {
      const f = M[r * 7 + col] / diag;
      if (f === 0) continue;
      for (let c = col; c < 7; c++) M[r * 7 + c] -= f * M[col * 7 + c];
    }
  }
  const x = new Float64Array(6);
  for (let r = 5; r >= 0; r--) {
    let s = M[r * 7 + 6];
    for (let c = r + 1; c < 6; c++) s -= M[r * 7 + c] * x[c];
    x[r] = s / M[r * 7 + r];
  }
  return x;
}

/**
 * Exact intrinsics-aware (`f, cx, cy, k1`), forehead-occlusion-immune 6-DoF GNM mid-face PnP head pose solver.
 * Eliminates MediaPipe `FaceGeometry`'s hardcoded 63 deg VFOV (`91.7 deg` HFOV at 16:9) perspective/viewing-ray
 * pitch slope across Step-1 multi-distance shots and ignores occluded forehead/brow landmarks.
 * Gracefully returns `null` if `lmPx` is synthetic/incomplete so callers fall back to `cardPose`.
 */
export function solveMidfaceHeadPose(lmPx, camEye, anchors = MIDFACE_GNM_ANCHORS) {
  if (!Array.isArray(lmPx) || lmPx.length < 468 || !camEye || !(camEye.f > 50)) return null;
  const anc = Array.isArray(anchors) && anchors.length >= 16 ? anchors : MIDFACE_GNM_ANCHORS;
  const p33 = lmPx[33];
  const p263 = lmPx[263];
  const p168 = lmPx[168];
  const p2 = lmPx[2];
  if (!p33 || !p263 || !p168 || !p2) return null;
  const eyeSpanPx = Math.hypot(p263[0] - p33[0], p263[1] - p33[1]);
  const midHeightPx = Math.hypot(p2[0] - p168[0], p2[1] - p168[1]);
  // Reject degenerate/synthetic landmark arrays (e.g. harnesses that only populate eye/brow landmarks)
  if (!(eyeSpanPx >= 24.0) || !(midHeightPx >= 0.22 * eyeSpanPx) || midHeightPx > 1.35 * eyeSpanPx) {
    return null;
  }

  const N = anc.length;
  const ux = new Float64Array(N);
  const uy = new Float64Array(N);
  let c2x = 0, c2y = 0;
  let c3x = 0, c3y = 0, c3z = 0;
  for (let i = 0; i < N; i++) {
    const a = anc[i];
    const pt = lmPx[a[0]];
    if (!pt || !Number.isFinite(pt[0] + pt[1])) return null;
    const [xn, yn] = undistortNorm(camEye, pt[0], pt[1]);
    ux[i] = xn;
    uy[i] = yn;
    c2x += xn;
    c2y += yn;
    c3x += a[1];
    c3y += a[2];
    c3z += a[3];
  }
  c2x /= N; c2y /= N;
  c3x /= N; c3y /= N; c3z /= N;

  let sp2Sq = 0, sp3Sq = 0;
  for (let i = 0; i < N; i++) {
    const a = anc[i];
    const dx2 = ux[i] - c2x, dy2 = uy[i] - c2y;
    const dx3 = a[1] - c3x, dy3 = a[2] - c3y;
    sp2Sq += dx2 * dx2 + dy2 * dy2;
    sp3Sq += dx3 * dx3 + dy3 * dy3;
  }
  const sp2 = Math.sqrt(sp2Sq / N);
  const sp3 = Math.sqrt(sp3Sq / N);
  if (!(sp2 > 1e-4)) return null;
  const z0 = Math.max(160.0, Math.min(1600.0, sp3 / sp2));

  // Frontal pose in OpenCV camera coords (+X right, +Y down, +Z into scene): R = diag(1, -1, -1)
  let r00 = 1, r01 = 0, r02 = 0;
  let r10 = 0, r11 = -1, r12 = 0;
  let r20 = 0, r21 = 0, r22 = -1;
  let tx = c2x * z0 - c3x;
  let ty = c2y * z0 + c3y;
  let tz = z0 + c3z;

  const JtJ = new Float64Array(36);
  const Jtr = new Float64Array(6);
  for (let it = 0; it < 6; it++) {
    JtJ.fill(0);
    Jtr.fill(0);
    for (let i = 0; i < N; i++) {
      const a = anc[i];
      const px = a[1], py = a[2], pz = a[3], wi = a[4];
      const X = r00 * px + r01 * py + r02 * pz + tx;
      const Y = r10 * px + r11 * py + r12 * pz + ty;
      const Z = Math.max(50.0, r20 * px + r21 * py + r22 * pz + tz);
      const iz = 1.0 / Z;
      const iz2 = iz * iz;
      const rx = wi * (X * iz - ux[i]);
      const ry = wi * (Y * iz - uy[i]);

      const jx0 = wi * (-X * Y * iz2);
      const jx1 = wi * (1.0 + X * X * iz2);
      const jx2 = wi * (-Y * iz);
      const jx3 = wi * iz;
      const jx5 = wi * (-X * iz2);

      const jy0 = wi * (-(1.0 + Y * Y * iz2));
      const jy1 = wi * (X * Y * iz2);
      const jy2 = wi * (X * iz);
      const jy4 = wi * iz;
      const jy5 = wi * (-Y * iz2);

      const jx = [jx0, jx1, jx2, jx3, 0.0, jx5];
      const jy = [jy0, jy1, jy2, 0.0, jy4, jy5];
      for (let r = 0; r < 6; r++) {
        Jtr[r] += jx[r] * rx + jy[r] * ry;
        for (let c = r; c < 6; c++) {
          JtJ[r * 6 + c] += jx[r] * jx[c] + jy[r] * jy[c];
        }
      }
    }
    for (let r = 0; r < 6; r++) {
      for (let c = 0; c < r; c++) JtJ[r * 6 + c] = JtJ[c * 6 + r];
    }
    JtJ[0] += 1e-4; JtJ[7] += 1e-4; JtJ[14] += 1e-4;
    JtJ[21] += 1e-7; JtJ[28] += 1e-7; JtJ[35] += 1e-7;

    const negJtr = new Float64Array(6);
    for (let k = 0; k < 6; k++) negJtr[k] = -Jtr[k];
    const dx = solveLinear6x6(JtJ, negJtr);
    if (!dx) return null;

    // Exact Rodrigues left-update dR = exp([w]_x)
    const wx = dx[0], wy = dx[1], wz = dx[2];
    const th = Math.hypot(wx, wy, wz);
    let d00 = 1, d01 = -wz, d02 = wy;
    let d10 = wz, d11 = 1, d12 = -wx;
    let d20 = -wy, d21 = wx, d22 = 1;
    if (th > 1e-8) {
      const kx = wx / th, ky = wy / th, kz = wz / th;
      const ct = Math.cos(th), st = Math.sin(th), vt = 1.0 - ct;
      d00 = ct + kx * kx * vt;      d01 = kx * ky * vt - kz * st; d02 = kx * kz * vt + ky * st;
      d10 = ky * kx * vt + kz * st; d11 = ct + ky * ky * vt;      d12 = ky * kz * vt - kx * st;
      d20 = kz * kx * vt - ky * st; d21 = kz * ky * vt + kx * st; d22 = ct + kz * kz * vt;
    }
    const n00 = d00 * r00 + d01 * r10 + d02 * r20;
    const n01 = d00 * r01 + d01 * r11 + d02 * r21;
    const n02 = d00 * r02 + d01 * r12 + d02 * r22;
    const n10 = d10 * r00 + d11 * r10 + d12 * r20;
    const n11 = d10 * r01 + d11 * r11 + d12 * r21;
    const n12 = d10 * r02 + d11 * r12 + d12 * r22;
    const n20 = d20 * r00 + d21 * r10 + d22 * r20;
    const n21 = d20 * r01 + d21 * r11 + d22 * r21;
    const n22 = d20 * r02 + d21 * r12 + d22 * r22;
    r00 = n00; r01 = n01; r02 = n02;
    r10 = n10; r11 = n11; r12 = n12;
    r20 = n20; r21 = n21; r22 = n22;

    const ntx = d00 * tx + d01 * ty + d02 * tz + dx[3];
    const nty = d10 * tx + d11 * ty + d12 * tz + dx[4];
    const ntz = d20 * tx + d21 * ty + d22 * tz + dx[5];
    tx = ntx; ty = nty; tz = ntz;

    if (th < 1e-5 && Math.hypot(dx[3], dx[4], dx[5]) < 1e-3) break;
  }

  if (!(tz >= 120.0 && tz <= 2000.0) || !(r22 < -0.15)) return null;
  let sqErr = 0;
  for (let i = 0; i < N; i++) {
    const a = anc[i];
    const X = r00 * a[1] + r01 * a[2] + r02 * a[3] + tx;
    const Y = r10 * a[1] + r11 * a[2] + r12 * a[3] + ty;
    const Z = Math.max(50.0, r20 * a[1] + r21 * a[2] + r22 * a[3] + tz);
    const ex = X / Z - ux[i];
    const ey = Y / Z - uy[i];
    sqErr += ex * ex + ey * ey;
  }
  const rmsNorm = Math.sqrt(sqErr / (2 * N));
  if (!Number.isFinite(rmsNorm) || rmsNorm > 0.030) return null;

  const pitchDeg = (Math.atan2(r12, Math.hypot(r02, -r22) + 1e-9) * 180) / Math.PI;
  const yawDeg = (Math.atan2(r02, Math.abs(r22) + 1e-9) * 180) / Math.PI;
  if (Math.abs(pitchDeg) > 45.0 || Math.abs(yawDeg) > 75.0) return null;
  const en = Math.hypot(r00, r10, r20);
  const eyeAxisCv = en > 0.2 ? [r00 / en, r10 / en, r20 / en] : null;
  return { yawDeg, pitchDeg, eyeAxisCv, rmsNorm, source: "gnm_midface_pnp" };
}

/** Order 4 arbitrary 2D points as [TL, TR, BR, BL] (in raw image coordinates). */
function orderQuadCorners(pts) {
  const arr = pts.map((p) => [p[0], p[1]]);
  arr.sort((a, b) => a[1] - b[1]);
  const top = arr.slice(0, 2).sort((a, b) => a[0] - b[0]);
  const bot = arr.slice(2, 4).sort((a, b) => a[0] - b[0]);
  return [top[0], top[1], bot[1], bot[0]];
}

/** Compute live card aspect ratio, perspective skew, and pitch/vergence-compensated Far & Near IPD (mm). */
function evaluateCardQuadMetrics(rawCorners, lmPx, imgW = 1280, cardPose = null, gazeMode = "lens", imgH = 720, deviceLabel = "", personalGeo = null) {
  const [tl, tr, br, bl] = orderQuadCorners(rawCorners);
  const wTop = Math.hypot(tr[0] - tl[0], tr[1] - tl[1]);
  const wBot = Math.hypot(br[0] - bl[0], br[1] - bl[1]);
  const hLeft = Math.hypot(bl[0] - tl[0], bl[1] - tl[1]);
  const hRight = Math.hypot(br[0] - tr[0], br[1] - tr[1]);
  const wMean = 0.5 * (wTop + wBot);
  const hMean = 0.5 * (hLeft + hRight);
  const ratio = wMean / Math.max(hMean, 1e-3);
  const wSkew = Math.abs(wTop - wBot) / Math.max(wMean, 1e-3);
  const hSkew = Math.abs(hLeft - hRight) / Math.max(hMean, 1e-3);

  // Shoelace quad area (in px^2) -> roll-invariant mm/px when flat
  const poly = [tl, tr, br, bl];
  let area2 = 0;
  for (let i = 0; i < 4; i++) {
    const j = (i + 1) % 4;
    area2 += poly[i][0] * poly[j][1] - poly[j][0] * poly[i][1];
  }
  const areaPx = Math.max(0.5 * Math.abs(area2), 1.0);
  const areaMmPerPx = Math.sqrt((CARD_W_MM * CARD_H_MM) / areaPx);

  // Exact 3D-tilt-invariant 2x2 Jacobian SVD scale: invariant to arbitrary pitch/yaw/roll tilt!
  const ux = (0.5 * ((tr[0] - tl[0]) + (br[0] - bl[0]))) / CARD_W_MM;
  const uy = (0.5 * ((tr[1] - tl[1]) + (br[1] - bl[1]))) / CARD_W_MM;
  const vx = (0.5 * ((bl[0] - tl[0]) + (br[0] - tr[0]))) / CARD_H_MM;
  const vy = (0.5 * ((bl[1] - tl[1]) + (br[1] - tr[1]))) / CARD_H_MM;
  const a = ux * ux + uy * uy;
  const b = vx * vx + vy * vy;
  const c = ux * vx + uy * vy;
  const disc = Math.sqrt((a - b) * (a - b) + 4 * c * c);
  const lamMax = Math.max(0.5 * ((a + b) + disc), 1e-12);
  const lamMin = Math.max(0.5 * ((a + b) - disc), 1e-12);
  const svdMmPerPx = 1.0 / Math.sqrt(lamMax);
  const svdTiltDeg = (Math.acos(Math.min(1.0, Math.sqrt(lamMin / lamMax))) * 180) / Math.PI;
  const tBlend = Math.min(1, Math.max(0, (svdTiltDeg - 6.0) / 6.0));
  const wSvd = tBlend * tBlend * (3 - 2 * tBlend);
  const mmPerPxBrow = (1 - wSvd) * areaMmPerPx + wSvd * svdMmPerPx;

  // Backward forehead pitch INCREASES ratio (> 1.59); ratio < 1.52 on a straight-ahead face
  // almost always means fingers clipped a vertical edge -> flag amber instead of green!
  const ratioOk = ratio >= 1.52 && ratio <= 1.95 && svdTiltDeg <= 28.0 && wSkew < 0.16 && hSkew < 0.16;

  let estIpdMm = null;
  let nearIpdMm = null;
  let estDistMm = null;
  let browDzMm = 9.0;
  let monoOdMm = null;
  let monoOsMm = null;
  if (lmPx && lmPx.length >= 468) {
    const lEyeMid = [0.5 * (lmPx[362][0] + lmPx[263][0]), 0.5 * (lmPx[362][1] + lmPx[263][1])];
    const rEyeMid = [0.5 * (lmPx[33][0] + lmPx[133][0]), 0.5 * (lmPx[33][1] + lmPx[133][1])];
    let pOs = lEyeMid; // Anatomical Left (OS)
    let pOd = rEyeMid; // Anatomical Right (OD)
    if (lmPx.length >= 478) {
      const c0 = lmPx[468];
      const c1 = lmPx[473];
      const dDirect =
        Math.hypot(c0[0] - lEyeMid[0], c0[1] - lEyeMid[1]) +
        Math.hypot(c1[0] - rEyeMid[0], c1[1] - rEyeMid[1]);
      const dSwap =
        Math.hypot(c1[0] - lEyeMid[0], c1[1] - lEyeMid[1]) +
        Math.hypot(c0[0] - rEyeMid[0], c0[1] - rEyeMid[1]);
      if (dDirect <= dSwap) {
        pOs = c0;
        pOd = c1;
      } else {
        pOs = c1;
        pOd = c0;
      }
    }
    const dxEye = pOs[0] - pOd[0];
    const dyEye = pOs[1] - pOd[1];
    const ipdPx = Math.hypot(dxEye, dyEye);
    const prior = lookupWebcamPrior(deviceLabel, imgW || 1280, imgH || 720);
    const fEstPx = (personalGeo?.camIntrinsics?.f > 50 ? personalGeo.camIntrinsics.f : prior.fPxPrior);
    const k1Est = (personalGeo?.camIntrinsics && Number.isFinite(personalGeo.camIntrinsics.k1) ? personalGeo.camIntrinsics.k1 : prior.k1Prior);
    const camEye = { f: fEstPx, cx: 0.5 * (imgW || 1280), cy: 0.5 * (imgH || 720), k1: k1Est };
    estDistMm = Math.max(180.0, Math.min(950.0, fEstPx * mmPerPxBrow));
    const effPose = solveMidfaceHeadPose(lmPx, camEye, personalGeo?.midfaceAnchors) || cardPose;

    // Pitch-compensated forehead-to-entrance-pupil Z offset (Gullstrand #1 d_ep = 3.0537 mm)
    const pitchRad = ((effPose?.pitchDeg || 0) * Math.PI) / 180;
    browDzMm = Math.max(1.5, Math.min(25.0, 12.0 * Math.cos(pitchRad) + 34.0 * Math.sin(pitchRad)));

    const estEpDistMm = estDistMm + browDzMm;
    const [xnOs, ynOs] = undistortNorm(camEye, pOs[0], pOs[1]);
    const [xnOd, ynOd] = undistortNorm(camEye, pOd[0], pOd[1]);
    const dEyeNorm = Math.hypot(xnOs - xnOd, ynOs - ynOd);
    const projDenom = computeOffAxisEyeBaselineDenom(xnOs, ynOs, xnOd, ynOd, effPose);
    nearIpdMm = estEpDistMm * (dEyeNorm / projDenom);
    estIpdMm = nearToFarIpdForGaze(nearIpdMm, estEpDistMm, gazeMode);

    // Monocular OD (Right) / OS (Left) projected along eye axis from rigid nasal bridge (lm[168] & lm[6])
    if (ipdPx > 8 && lmPx[168] && lmPx[6]) {
      const bridgeX = 0.5 * (lmPx[168][0] + lmPx[6][0]);
      const bridgeY = 0.5 * (lmPx[168][1] + lmPx[6][1]);
      const uxE = dxEye / ipdPx;
      const uyE = dyEye / ipdPx;
      const odFrac = Math.max(0.35, Math.min(0.65, ((bridgeX - pOd[0]) * uxE + (bridgeY - pOd[1]) * uyE) / ipdPx));
      monoOdMm = estIpdMm * odFrac;
      monoOsMm = estIpdMm * (1.0 - odFrac);
    }
  }
  const ipdOk = estIpdMm !== null && estIpdMm >= 52.0 && estIpdMm <= 76.0;
  return {
    ratio, ratioOk, estIpdMm, nearIpdMm, estDistMm, browDzMm,
    monoOdMm, monoOsMm, ipdOk, wMean, hMean, svdTiltDeg,
  };
}

/**
 * Exact closed-form perspective sphere metrics for zero-tilt forehead ball calibration.
 * Uses the exact tangent-cone relation:
 *   r_minor = r_fit / (0.55 + 0.45 * sec(theta))
 *   Z_center = R * sqrt((f / r_minor)^2 + 1)
 *   Z_forehead = Z_center + R  (back pole touching forehead skin)
 */
export function evaluateSphereMetrics(circle, diameterMm, lmPx, imgW = 1280, imgH = 720, cardPose = null, gazeMode = "lens", ballPose = null, deviceLabel = "", personalGeo = null) {
  const diam = Math.max(15.0, Math.min(80.0, Number(diameterMm) || DEFAULT_SPHERE_DIAM_MM));
  const R = 0.5 * diam;
  const rPx = Math.max(Number(circle?.r) || 0, 2.5);
  const coordShift = circle && !circle.manual ? 0.5 : 0.0;
  const cxS = (Number(circle?.cx) || 0.5 * (imgW || 1280)) + coordShift;
  const cyS = (Number(circle?.cy) || 0.5 * (imgH || 720)) + coordShift;
  const prior = lookupWebcamPrior(deviceLabel, imgW || 1280, imgH || 720);
  const fEstPx =
    Number.isFinite(ballPose?.cam?.f) && ballPose.cam.f > 50
      ? ballPose.cam.f
      : personalGeo?.camIntrinsics?.f > 50
        ? personalGeo.camIntrinsics.f
        : prior.fPxPrior;
  const k1Est =
    Number.isFinite(ballPose?.cam?.k1)
      ? ballPose.cam.k1
      : personalGeo?.camIntrinsics && Number.isFinite(personalGeo.camIntrinsics.k1)
        ? personalGeo.camIntrinsics.k1
        : prior.k1Prior;
  const camEye = { f: fEstPx, cx: 0.5 * (imgW || 1280), cy: 0.5 * (imgH || 720), k1: k1Est };
  const [xN, yN] = undistortNorm(camEye, cxS, cyS);
  const secTheta = Math.sqrt(1.0 + xN * xN + yN * yN);
  const rMinor = Math.max(rPx / (0.62 + 0.38 * secTheta), 2.5);
  // Third Eye v2/v2.3: accept any `third_eye_v2*` pose across caliper diameters `diam in [36.0, 44.0]` mm!
  const v2 =
    ballPose &&
    typeof ballPose.version === "string" &&
    ballPose.version.startsWith("third_eye_v2") &&
    diam >= 36.0 &&
    diam <= 44.0 &&
    Number.isFinite(ballPose.contactDepthMm)
      ? ballPose
      : null;
  const zCenter = v2 ? v2.C[2] : R * Math.hypot(fEstPx / rMinor, 1.0);
  const zForehead = v2 ? v2.contactDepthMm : zCenter + R;
  const estDistMm = Math.max(160.0, Math.min(950.0, zForehead));

  let estIpdMm = null;
  let nearIpdMm = null;
  let browDzMm = 12.45;
  let monoOdMm = null;
  let monoOsMm = null;
  let contactHeightMm = null;
  if (lmPx && lmPx.length >= 468) {
    const lEyeMid = [0.5 * (lmPx[362][0] + lmPx[263][0]), 0.5 * (lmPx[362][1] + lmPx[263][1])];
    const rEyeMid = [0.5 * (lmPx[33][0] + lmPx[133][0]), 0.5 * (lmPx[33][1] + lmPx[133][1])];
    let pOs = lEyeMid;
    let pOd = rEyeMid;
    if (lmPx.length >= 478) {
      const c0 = lmPx[468];
      const c1 = lmPx[473];
      const dDirect =
        Math.hypot(c0[0] - lEyeMid[0], c0[1] - lEyeMid[1]) +
        Math.hypot(c1[0] - rEyeMid[0], c1[1] - rEyeMid[1]);
      const dSwap =
        Math.hypot(c1[0] - lEyeMid[0], c1[1] - lEyeMid[1]) +
        Math.hypot(c0[0] - rEyeMid[0], c0[1] - rEyeMid[1]);
      if (dDirect <= dSwap) {
        pOs = c0;
        pOd = c1;
      } else {
        pOs = c1;
        pOd = c0;
      }
    }
    const dxEye = pOs[0] - pOd[0];
    const dyEye = pOs[1] - pOd[1];
    const ipdPx = Math.hypot(dxEye, dyEye);

    const effPose = solveMidfaceHeadPose(lmPx, camEye, personalGeo?.midfaceAnchors) || cardPose;
    const pitchRad = ((effPose?.pitchDeg || 0) * Math.PI) / 180;
    const yawRad = ((effPose?.yawDeg || 0) * Math.PI) / 180;
    browDzMm = Math.max(1.5, Math.min(26.0, 12.45 * Math.cos(pitchRad) + 34.0 * Math.sin(pitchRad)));
    if (v2) {
      const anc = contactAnchoredBrowDz(v2, pOs, pOd, camEye, pitchRad, {
        yawRad,
        table: personalGeo?.foreheadDzTable || undefined,
      });
      if (anc && Number.isFinite(anc.dzCam)) {
        browDzMm = anc.dzCam;
        contactHeightMm = anc.hMm;
      }
    }

    const zEp = estDistMm + browDzMm;
    const [xnOs, ynOs] = undistortNorm(camEye, pOs[0], pOs[1]);
    const [xnOd, ynOd] = undistortNorm(camEye, pOd[0], pOd[1]);
    const dEyeNorm = Math.hypot(xnOs - xnOd, ynOs - ynOd);
    const projDenom = computeOffAxisEyeBaselineDenom(xnOs, ynOs, xnOd, ynOd, effPose);
    nearIpdMm = zEp * (dEyeNorm / projDenom);
    estIpdMm = nearToFarIpdForGaze(nearIpdMm, zEp, gazeMode);

    if (ipdPx > 8 && lmPx[168] && lmPx[6]) {
      const bridgeX = 0.5 * (lmPx[168][0] + lmPx[6][0]);
      const bridgeY = 0.5 * (lmPx[168][1] + lmPx[6][1]);
      const uxE = dxEye / ipdPx;
      const uyE = dyEye / ipdPx;
      const odFrac = Math.max(0.35, Math.min(0.65, ((bridgeX - pOd[0]) * uxE + (bridgeY - pOd[1]) * uyE) / ipdPx));
      monoOdMm = estIpdMm * odFrac;
      monoOsMm = estIpdMm * (1.0 - odFrac);
    }
  }

  const inlierFrac = circle?.inlierFrac != null ? Number(circle.inlierFrac) : 1.0;
  const arcDeg = circle?.arcDeg != null ? Number(circle.arcDeg) : SPHERE_ARC_SPAN_DEG;
  const ratioOk = rPx >= 8.0 && rPx <= 260.0 && inlierFrac >= 0.25 && arcDeg >= 150.0;
  const ipdOk = estIpdMm !== null && estIpdMm >= 52.0 && estIpdMm <= 76.0;
  return {
    isSphere: true,
    ratio: inlierFrac,
    ratioOk,
    estIpdMm,
    nearIpdMm,
    estDistMm,
    browDzMm,
    monoOdMm,
    monoOsMm,
    ipdOk,
    radiusPx: rPx,
    inlierFrac,
    arcDeg,
    diameterMm: diam,
    svdTiltDeg: v2 ? v2.tiltDeg : 0.0,
    ballMath: v2 ? (contactHeightMm != null ? "third_eye_v2.1_contact_anchored" : "third_eye_v2") : "legacy_circle",
    // Physical-edge cone-fit residual (robust Tukey-weighted & 720p-normalized so 1080p ISO grain or 2 hair rays never false-fail!)
    ballFitRmsPx: v2
      ? (Number(v2.robustRimRmsPx ?? v2.rimRmsPx) || 0) * (1280.0 / Math.max(imgW || 1280, 320.0))
      : null,
    contactHeightMm,
  };
}

/** Exact algebraic least-squares circle fit (centered Kasa) on 2D points [[x, y], ...]. */
function fitCircleKasa(pts) {
  const n = pts.length;
  if (n < 3) return null;
  let mx = 0, my = 0;
  for (let i = 0; i < n; i++) {
    mx += pts[i][0];
    my += pts[i][1];
  }
  mx /= n;
  my /= n;

  let suu = 0, suv = 0, svv = 0, suuu = 0, svvv = 0, suvv = 0, svuu = 0;
  for (let i = 0; i < n; i++) {
    const u = pts[i][0] - mx;
    const v = pts[i][1] - my;
    const u2 = u * u;
    const v2 = v * v;
    suu += u2;
    suv += u * v;
    svv += v2;
    suuu += u2 * u;
    svvv += v2 * v;
    suvv += u * v2;
    svuu += v * u2;
  }
  const det = suu * svv - suv * suv;
  if (Math.abs(det) < 1e-6) return null;
  const b1 = 0.5 * (suuu + suvv);
  const b2 = 0.5 * (svvv + svuu);
  const uc = (b1 * svv - b2 * suv) / det;
  const vc = (suu * b2 - suv * b1) / det;
  let r2Sum = 0;
  for (let i = 0; i < n; i++) {
    const du = (pts[i][0] - mx) - uc;
    const dv = (pts[i][1] - my) - vc;
    r2Sum += du * du + dv * dv;
  }
  const r = Math.sqrt(Math.max(r2Sum / n, 1e-6));
  if (!Number.isFinite(uc) || !Number.isFinite(vc) || !Number.isFinite(r) || r < 4.0) return null;
  return { cx: mx + uc, cy: my + vc, r };
}

/**
 * Sub-pixel radial-gradient 360-deg 4-quadrant RANSAC circle snapper for a calibration sphere.
 * Samples 96 rays evenly around the full 360 deg circumference and draws 3-point triplets from
 * every 3-of-4 quadrant combination, automatically ignoring a top forehead handle (~29 deg),
 * side handle, OR bottom fingers (~100 deg on a ping-pong ball) with zero orientation setup.
 */
export function snapSphereCircleSubpixel(imgData, rawCircle, searchRadOverride = null) {
  if (
    !imgData ||
    !imgData.data ||
    !(imgData.width >= 16) ||
    !(imgData.height >= 16) ||
    imgData.data.length < imgData.width * imgData.height * 4 ||
    !rawCircle ||
    !Number.isFinite(Number(rawCircle.cx)) ||
    !Number.isFinite(Number(rawCircle.cy)) ||
    !Number.isFinite(Number(rawCircle.r)) ||
    !(Number(rawCircle.r) > 2 && Number(rawCircle.r) < 2000)
  ) {
    return {
      circle: rawCircle && Number.isFinite(Number(rawCircle.cx) + Number(rawCircle.cy) + Number(rawCircle.r))
        ? { ...rawCircle }
        : { cx: 0, cy: 0, r: 0 },
      inliers: 0,
      accepted: false,
    };
  }
  const w = imgData.width;
  const h = imgData.height;
  const data = imgData.data;
  const r0 = Math.max(8.0, Number(rawCircle.r) || 28.0);
  const cx0 = Number(rawCircle.cx);
  const cy0 = Number(rawCircle.cy);
  const searchRad = searchRadOverride
    ? Math.max(4, Math.min(24, Math.round(searchRadOverride)))
    : Math.max(8, Math.min(18, Math.round(r0 * 0.25)));

  const sampleRgb = (x, y, outRgb) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return false;
    const fx = x - x0;
    const fy = y - y0;
    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;
    const p00 = (y0 * w + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + w * 4;
    const p11 = p01 + 4;
    outRgb[0] = w00 * data[p00] + w10 * data[p10] + w01 * data[p01] + w11 * data[p11];
    outRgb[1] = w00 * data[p00 + 1] + w10 * data[p10 + 1] + w01 * data[p01 + 1] + w11 * data[p11 + 1];
    outRgb[2] = w00 * data[p00 + 2] + w10 * data[p10 + 2] + w01 * data[p01 + 2] + w11 * data[p11 + 2];
    return true;
  };

  const nRays = 96;
  const nProf = 2 * searchRad + 3;
  const nGrad = 2 * searchRad + 1;
  const profR = new Float64Array(nProf);
  const profG = new Float64Array(nProf);
  const profB = new Float64Array(nProf);
  const mags = new Float64Array(nGrad);
  const tmpRgb = new Float64Array(3);

  const rayPeaks = new Array(nRays);
  const quads = [[], [], [], []];

  for (let k = 0; k < nRays; k++) {
    const angDeg = (k / nRays) * 360.0;
    const ang = (angDeg * Math.PI) / 180.0;
    const ca = Math.cos(ang);
    const sa = Math.sin(ang);
    let valid = true;
    for (let idx = 0; idx < nProf; idx++) {
      const rr = r0 + (idx - searchRad - 1);
      if (rr < 3.0 || !sampleRgb(cx0 + rr * ca, cy0 + rr * sa, tmpRgb)) {
        valid = false;
        break;
      }
      profR[idx] = tmpRgb[0];
      profG[idx] = tmpRgb[1];
      profB[idx] = tmpRgb[2];
    }
    if (!valid) {
      rayPeaks[k] = [];
      continue;
    }

    for (let j = 0; j < nGrad; j++) {
      const gr = 0.5 * (profR[j + 2] - profR[j]);
      const gg = 0.5 * (profG[j + 2] - profG[j]);
      const gb = 0.5 * (profB[j + 2] - profB[j]);
      mags[j] = Math.sqrt((gr * gr + gg * gg + gb * gb) / 3.0);
    }

    const peaks = [];
    for (let j = 1; j < nGrad - 1; j++) {
      const m = mags[j];
      if (m >= 4.0 && m >= mags[j - 1] && m >= mags[j + 1]) {
        const denom = mags[j - 1] - 2.0 * m + mags[j + 1];
        let ds = 0.0;
        if (Math.abs(denom) > 1e-6) {
          ds = Math.max(-0.5, Math.min(0.5, (0.5 * (mags[j - 1] - mags[j + 1])) / denom));
        }
        const sOff = (j - searchRad) + ds;
        const rr = r0 + sOff;
        const satM = (m - 3.0) / ((m - 3.0) + 14.0);
        const inwardPen = sOff < -3.0 ? 0.015 * (-sOff - 3.0) : 0.0;
        const prox = Math.max(0.25, 1.0 - 0.012 * Math.abs(sOff) - inwardPen);
        peaks.push({
          ray: k,
          angDeg,
          x: cx0 + rr * ca,
          y: cy0 + rr * sa,
          satM,
          score: satM * prox,
        });
      }
    }
    peaks.sort((a, b) => b.score - a.score);
    const keep = peaks.slice(0, 2);
    rayPeaks[k] = keep;
    const qIdx = Math.min(3, Math.floor(angDeg / 90.0));
    for (let p = 0; p < keep.length; p++) quads[qIdx].push(keep[p]);
  }

  const nonEmptyQuads = quads.filter((q) => q.length >= 2).length;
  if (nonEmptyQuads < 3) {
    return { circle: { ...rawCircle }, inliers: 0, accepted: false };
  }

  const tol = Math.max(1.25, Math.min(3.2, 0.032 * r0));
  const rMin = Math.max(7.0, r0 * 0.68);
  const rMax = Math.min(260.0, r0 * 1.38);
  const maxCenterShift = Math.max(searchRad * 1.45, 14.0);

  const circleFrom3 = (p1, p2, p3) => {
    const ax = p1.x, ay = p1.y;
    const bx = p2.x, by = p2.y;
    const cx = p3.x, cy = p3.y;
    const d = 2.0 * (ax * (by - cy) + bx * (cy - ay) + cx * (ay - by));
    if (Math.abs(d) < 1e-4) return null;
    const a2 = ax * ax + ay * ay;
    const b2 = bx * bx + by * by;
    const c2 = cx * cx + cy * cy;
    const ux = (a2 * (by - cy) + b2 * (cy - ay) + c2 * (ay - by)) / d;
    const uy = (a2 * (cx - bx) + b2 * (ax - cx) + c2 * (bx - ax)) / d;
    const rr = Math.hypot(ux - ax, uy - ay);
    if (!Number.isFinite(ux) || !Number.isFinite(uy) || !Number.isFinite(rr)) return null;
    return { cx: ux, cy: uy, r: rr };
  };

  // Cycle across all 4 choose-3 quadrant triples so ANY occluded handle/finger sector is cleanly ignored!
  const qCombos = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
  let bestFit = null;
  let bestScore = -1;
  for (const [qa, qb, qc] of qCombos) {
    const sA = quads[qa], sB = quads[qb], sC = quads[qc];
    if (sA.length < 2 || sB.length < 2 || sC.length < 2) continue;
    for (let t = 0; t < 56; t++) {
      const p1 = sA[(t * 7 + 3) % sA.length];
      const p2 = sB[(t * 11 + 5) % sB.length];
      const p3 = sC[(t * 13 + 2) % sC.length];
      const cand = circleFrom3(p1, p2, p3);
      if (!cand) continue;
      if (cand.r < rMin || cand.r > rMax) continue;
      if (Math.hypot(cand.cx - cx0, cand.cy - cy0) > maxCenterShift) continue;

      let sc = 0;
      let cnt = 0;
      for (let k = 0; k < nRays; k++) {
        const list = rayPeaks[k];
        let bestRaySc = 0;
        for (let p = 0; p < list.length; p++) {
          const q = list[p];
          const err = Math.abs(Math.hypot(q.x - cand.cx, q.y - cand.cy) - cand.r);
          if (err <= tol) {
            const rSc = (0.65 + 0.55 * q.satM) * (1.0 - 0.35 * (err / tol));
            if (rSc > bestRaySc) bestRaySc = rSc;
          }
        }
        if (bestRaySc > 0) {
          sc += bestRaySc;
          cnt++;
        }
      }
      if (cnt < 24) continue;
      const shiftPen = 1.0 - 0.008 * Math.hypot(cand.cx - cx0, cand.cy - cy0) - 0.010 * Math.abs(cand.r - r0);
      const total = sc * Math.max(0.35, shiftPen);
      if (total > bestScore) {
        bestScore = total;
        bestFit = cand;
      }
    }
  }

  if (!bestFit) {
    return { circle: { ...rawCircle }, inliers: 0, accepted: false };
  }

  // 2-pass Kasa least-squares refinement over unique per-ray inliers
  let cur = bestFit;
  let finalInliers = [];
  for (let pass = 0; pass < 2; pass++) {
    const passTol = pass === 0 ? tol : Math.max(1.0, Math.min(2.4, 0.025 * cur.r));
    const inl = [];
    for (let k = 0; k < nRays; k++) {
      const list = rayPeaks[k];
      let chosen = null;
      let bestErr = passTol;
      for (let p = 0; p < list.length; p++) {
        const q = list[p];
        const err = Math.abs(Math.hypot(q.x - cur.cx, q.y - cur.cy) - cur.r);
        if (err <= bestErr) {
          bestErr = err;
          chosen = q;
        }
      }
      if (chosen) inl.push(chosen);
    }
    if (inl.length < 24) break;
    const refit = fitCircleKasa(inl.map((q) => [q.x, q.y]));
    if (!refit || refit.r < rMin || refit.r > rMax || Math.hypot(refit.cx - cx0, refit.cy - cy0) > maxCenterShift) {
      break;
    }
    cur = refit;
    finalInliers = inl;
  }

  if (finalInliers.length < 24) {
    return { circle: { ...rawCircle }, inliers: 0, accepted: false };
  }
  // Exact wrap-safe circular arc span: 360 - largest angular gap between consecutive inliers
  const sortedAng = finalInliers.map((q) => q.angDeg).sort((a, b) => a - b);
  let maxGap = 0;
  for (let i = 0; i < sortedAng.length; i++) {
    const nxt = i + 1 < sortedAng.length ? sortedAng[i + 1] : sortedAng[0] + 360.0;
    const gap = nxt - sortedAng[i];
    if (gap > maxGap) maxGap = gap;
  }
  const arcDeg = Math.max(0, 360.0 - maxGap);
  const inlierFrac = finalInliers.length / nRays;
  if (arcDeg < 150.0 || cur.cx < 4 || cur.cx > w - 4 || cur.cy < 4 || cur.cy > h - 4) {
    return { circle: { ...rawCircle }, inliers: 0, accepted: false };
  }
  return {
    circle: {
      cx: cur.cx,
      cy: cur.cy,
      r: cur.r,
      inlierFrac,
      arcDeg,
      // Raw sub-pixel rim samples for the exact perspective-cone / joint Third Eye pose solver
      rimPts: finalInliers.map((q) => [q.x, q.y]),
      rimW: finalInliers.map((q) => q.satM),
    },
    inliers: finalInliers.length,
    accepted: true,
  };
}

/**
 * Forehead calibration sphere detector (raw image coordinates).
 * Uses radial-aligned RGB gradients over the upper 240 deg arc to locate the sphere center & radius
 * regardless of ball color or background, then runs 2-pass sub-pixel RANSAC circle refinement.
 */
export function detectForeheadSphere(offCanvas, lmPx, imgW, imgH, diameterMm = DEFAULT_SPHERE_DIAM_MM, preImgData = null) {
  const lEye = lmPx[263];
  const rEye = lmPx[33];
  const browL = lmPx[334];
  const browR = lmPx[105];
  const midX = 0.5 * (lEye[0] + rEye[0]);
  const browY = Math.min(browL[1], browR[1]);
  const eyeSpan = Math.max(Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]), 40);
  const diam = Math.max(15.0, Math.min(80.0, Number(diameterMm) || DEFAULT_SPHERE_DIAM_MM));

  // MediaPipe outer eye span `lm[33]..lm[263]` (~87 mm) sits ~35 mm behind the forehead sphere center -> ~81 mm apparent span at sphere depth
  const estR = Math.max(11.0, Math.min(imgW * 0.20, 0.5 * eyeSpan * (diam / 81.0)));
  const rPhysMin = Math.max(9.0, estR * 0.64);
  const rPhysMax = Math.min(imgW * 0.28, estR * 1.56);
  const defCx = midX;
  const defCy = Math.max(estR + 8.0, browY - estR * 0.65);
  const fallback = { cx: defCx, cy: defCy, r: estR, inlierFrac: 0.0, arcDeg: 0.0 };

  // Generous vertical ROI covering both low-glabella (between brows) and high-forehead placements with full 360 deg clearance
  const x0 = Math.max(4, Math.floor(defCx - estR * 2.5));
  const y0 = Math.max(4, Math.floor(browY - estR * 3.1));
  const x1 = Math.min(imgW - 4, Math.ceil(defCx + estR * 2.5));
  const y1 = Math.min(imgH - 4, Math.floor(browY + estR * 1.45));
  const rw = x1 - x0;
  const rh = y1 - y0;
  if (rw < 28 || rh < 28) return { circle: fallback, autoDetected: false, score: 0.0 };

  try {
    const fullImg = preImgData || offCanvas.getContext("2d", { willReadFrequently: true }).getImageData(0, 0, imgW, imgH);
    const fullData = fullImg.data;
    const nPix = rw * rh;

    // 1. Soft-saturated RGB Sobel-like directional gradients inside the forehead ROI
    const gx = new Float32Array(nPix);
    const gy = new Float32Array(nPix);
    const invSqrt3 = 1.0 / Math.sqrt(3.0);
    for (let y = 1; y < rh - 1; y++) {
      const fy = y0 + y;
      const row = y * rw;
      for (let x = 1; x < rw - 1; x++) {
        const fx = x0 + x;
        const pL = (fy * imgW + (fx - 1)) * 4;
        const pR = (fy * imgW + (fx + 1)) * 4;
        const pU = ((fy - 1) * imgW + fx) * 4;
        const pD = ((fy + 1) * imgW + fx) * 4;

        const drx = 0.5 * (fullData[pR] - fullData[pL]);
        const dgx = 0.5 * (fullData[pR + 1] - fullData[pL + 1]);
        const dbx = 0.5 * (fullData[pR + 2] - fullData[pL + 2]);
        const dry = 0.5 * (fullData[pD] - fullData[pU]);
        const dgy = 0.5 * (fullData[pD + 1] - fullData[pU + 1]);
        const dby = 0.5 * (fullData[pD + 2] - fullData[pU + 2]);

        const mag = Math.sqrt((drx * drx + dgx * dgx + dbx * dbx + dry * dry + dgy * dgy + dby * dby) / 3.0);
        if (mag > 4.0) {
          const sat = (mag - 4.0) / ((mag - 4.0) + 14.0);
          // Signed dominant gradient direction across RGB channels (handles blue/cyan ball against equal-luminance brown hair/skin!)
          let domX = 0.299 * drx + 0.587 * dgx + 0.114 * dbx;
          let domY = 0.299 * dry + 0.587 * dgy + 0.114 * dby;
          let domMag = Math.hypot(domX, domY);
          const rMag = Math.hypot(drx, dry);
          const gMag = Math.hypot(dgx, dgy);
          const bMag = Math.hypot(dbx, dby);
          if (rMag > domMag) { domX = drx; domY = dry; domMag = rMag; }
          if (gMag > domMag) { domX = dgx; domY = dgy; domMag = gMag; }
          if (bMag > domMag) { domX = dbx; domY = dby; domMag = bMag; }
          if (domMag > 1.0) {
            gx[row + x] = (domX / domMag) * sat;
            gy[row + x] = (domY / domMag) * sat;
          } else {
            const mx = Math.sqrt(drx * drx + dgx * dgx + dbx * dbx) * invSqrt3;
            const my = Math.sqrt(dry * dry + dgy * dgy + dby * dby) * invSqrt3;
            const mn = Math.max(Math.hypot(mx, my), 1e-6);
            gx[row + x] = (mx / mn) * sat;
            gy[row + x] = (my / mn) * sat;
          }
        }
      }
    }

    // 2. Coarse radial-aligned circle voting over the full 360 deg circumference (trimmed top 24/32 rays -> immune to handle/fingers!)
    const nAng = 32;
    const cosA = new Float64Array(nAng);
    const sinA = new Float64Array(nAng);
    for (let k = 0; k < nAng; k++) {
      const a = (k / nAng) * Math.PI * 2.0;
      cosA[k] = Math.cos(a);
      sinA[k] = Math.sin(a);
    }
    const rayScores = new Float32Array(nAng);

    const midRx = defCx - x0;
    const midRy = defCy - y0;
    const rMults = [0.72, 0.80, 0.88, 0.96, 1.04, 1.12, 1.20, 1.30, 1.40];
    const step = Math.max(2, Math.round(estR * 0.08));
    const topCands = [];

    for (let mi = 0; mi < rMults.length; mi++) {
      const rTest = estR * rMults[mi];
      if (rTest < rPhysMin || rTest > rPhysMax || rTest * 2.0 >= Math.min(rw, rh) - 4) continue;
      const rPen = 0.08 * Math.abs(rMults[mi] - 1.0);
      const minX = Math.max(2, Math.ceil(rTest + 1));
      const maxX = Math.min(rw - 3, Math.floor(rw - rTest - 1));
      const minY = Math.max(2, Math.ceil(rTest + 1));
      const maxY = Math.min(rh - 3, Math.floor(rh - rTest - 1));

      for (let cyR = minY; cyR <= maxY; cyR += step) {
        const dyPen = 0.04 * Math.abs(cyR - midRy) / Math.max(estR, 1.0);
        for (let cxR = minX; cxR <= maxX; cxR += step) {
          const dxPen = 0.10 * Math.abs(cxR - midRx) / Math.max(estR, 1.0);
          if (dxPen > 0.22) continue;
          let strongHits = 0;
          for (let k = 0; k < nAng; k++) {
            const px = Math.round(cxR + rTest * cosA[k]);
            const py = Math.round(cyR + rTest * sinA[k]);
            if (px < 1 || px >= rw - 1 || py < 1 || py >= rh - 1) {
              rayScores[k] = 0;
              continue;
            }
            const idx = py * rw + px;
            const d0 = Math.abs(gx[idx] * cosA[k] + gy[idx] * sinA[k]);
            const d1 = Math.abs(gx[idx + 1] * cosA[k] + gy[idx + 1] * sinA[k]);
            const d2 = Math.abs(gx[idx - 1] * cosA[k] + gy[idx - 1] * sinA[k]);
            const d3 = Math.abs(gx[idx + rw] * cosA[k] + gy[idx + rw] * sinA[k]);
            const d4 = Math.abs(gx[idx - rw] * cosA[k] + gy[idx - rw] * sinA[k]);
            const bestD = Math.max(d0, d1, d2, d3, d4);
            rayScores[k] = bestD;
            if (bestD >= 0.25) strongHits++;
          }
          if (strongHits < 10) continue;
          // Sum top 24 of 32 rays (75%) so a top handle (~3 rays) or bottom fingers (~8 rays) never lowers the peak!
          rayScores.sort();
          let sumTop = 0.0;
          for (let k = 8; k < nAng; k++) sumTop += rayScores[k];
          const avg = sumTop / 24.0;
          const cov = Math.min(1.0, strongHits / 24.0);
          const sc = (0.65 * avg + 0.35 * cov) * Math.max(0.2, 1.0 - dxPen - dyPen - rPen);
          if (topCands.length < 8 || sc > topCands[topCands.length - 1].sc) {
            topCands.push({ sc, cx: x0 + cxR, cy: y0 + cyR, r: rTest });
            topCands.sort((a, b) => b.sc - a.sc);
            if (topCands.length > 8) topCands.pop();
          }
        }
      }
    }

    // 3. Deduplicate top seeds and run 2-pass sub-pixel 360-deg RANSAC refinement!
    const seeds = [];
    for (const c of topCands) {
      if (seeds.every((s) => Math.hypot(s.cx - c.cx, s.cy - c.cy) > estR * 0.30 || Math.abs(s.r - c.r) > estR * 0.15)) {
        seeds.push(c);
        if (seeds.length >= 3) break;
      }
    }
    seeds.push({ sc: 0.1, cx: defCx, cy: Math.max(estR + 8.0, browY - estR * 0.65), r: estR });

    let bestCircle = null;
    let bestFinalScore = -1;
    const coarseRad = Math.max(9, Math.min(18, Math.round(estR * 0.32)));
    for (const sd of seeds) {
      const s1 = snapSphereCircleSubpixel(fullImg, sd, coarseRad);
      if (!s1.accepted) continue;
      if (s1.circle.r < rPhysMin || s1.circle.r > rPhysMax) continue;
      const s2 = snapSphereCircleSubpixel(fullImg, s1.circle, 5);
      const fin = s2.accepted && s2.inliers >= s1.inliers * 0.85 && s2.circle.r >= rPhysMin && s2.circle.r <= rPhysMax ? s2 : s1;
      const finalSc = fin.circle.inlierFrac * (fin.circle.arcDeg / 360.0) * (0.7 + 0.3 * sd.sc);
      if (finalSc > bestFinalScore) {
        bestFinalScore = finalSc;
        bestCircle = fin.circle;
      }
    }

    if (bestCircle && bestCircle.inlierFrac >= 0.40) {
      return { circle: bestCircle, autoDetected: true, score: bestFinalScore };
    }
    if (topCands.length && topCands[0].sc > 0.25) {
      return {
        circle: { cx: topCands[0].cx, cy: topCands[0].cy, r: topCands[0].r, inlierFrac: 0.35, arcDeg: 220 },
        autoDetected: true,
        score: topCands[0].sc,
      };
    }
  } catch (_) {}

  return { circle: fallback, autoDetected: false, score: 0.0 };
}

/**
 * Check whether both eyes are cleanly open (not mid-blink) from MediaPipe eye-lid landmarks.
 */
function areEyesOpen(lmPx) {
  if (!lmPx || lmPx.length < 468) return true;
  const lW = Math.max(Math.hypot(lmPx[263][0] - lmPx[362][0], lmPx[263][1] - lmPx[362][1]), 4);
  const lH = Math.hypot(lmPx[386][0] - lmPx[374][0], lmPx[386][1] - lmPx[374][1]);
  const rW = Math.max(Math.hypot(lmPx[133][0] - lmPx[33][0], lmPx[133][1] - lmPx[33][1]), 4);
  const rH = Math.hypot(lmPx[159][0] - lmPx[145][0], lmPx[159][1] - lmPx[145][1]);
  return (lH / lW) >= 0.19 && (rH / rW) >= 0.19;
}

/**
 * High-res sub-pixel dark-pupil refinement inside MediaPipe's iris circle on raw ImageData.
 * Masks out bright specular catchlights and stays strictly inside 0.84 * r_iris so dark
 * eyelashes or upper eyelid shadows cannot pull the pupil center upward.
 */
/**
 * Proximity-disambiguated MediaPipe 478 iris center landmark index (`468` vs `473`) for subject side `"L"` or `"R"`.
 * In real MediaPipe 478 output, `468..472` sit on the subject's RIGHT eye (`33/133`), while `473..477` sit on the
 * subject's LEFT eye (`362/263`). Disambiguating by Euclidean distance to eye corners prevents L/R swaps under any mirror state!
 */
function irisIndicesForSide(lmPx, side) {
  if (!Array.isArray(lmPx) || lmPx.length < 478) return null;
  const isL = side === "L";
  const innerId = isL ? 362 : 133;
  const outerId = isL ? 263 : 33;
  const pIn = lmPx[innerId];
  const pOut = lmPx[outerId];
  const c468 = lmPx[468];
  const c473 = lmPx[473];
  if (!pIn || !pOut || !c468 || !c473) return null;
  if (!Number.isFinite(pIn[0] + pIn[1] + pOut[0] + pOut[1] + c468[0] + c468[1] + c473[0] + c473[1])) return null;
  const midX = 0.5 * (pIn[0] + pOut[0]);
  const midY = 0.5 * (pIn[1] + pOut[1]);
  const use468 = Math.hypot(c468[0] - midX, c468[1] - midY) <= Math.hypot(c473[0] - midX, c473[1] - midY);
  return {
    cIdx: use468 ? 468 : 473,
    ringIds: use468 ? [469, 470, 471, 472] : [474, 475, 476, 477],
    upperLidIds: isL ? [385, 386, 387] : [158, 159, 160],
    lowerLidIds: isL ? [380, 374, 373] : [144, 145, 153],
    innerId,
    outerId,
  };
}

/**
 * Horizontal (`+-38 deg`) sclera-to-iris limbus parallel-chord bisector fallback with clinical nasal pupil offset.
 * Invoked ONLY when dark-pupil contrast fails (`p75 - p15 < 14`, e.g., very dark-brown iris or bright-light miosis).
 * Operates in `[0, W-1]` integer `ImageData` coordinates and returns `[rx_idx, ry_idx]` (caller adds `+0.5` for `[0, W]` canvas).
 */
function refineLimbusHorizontalFallbackIdx(data, w, h, cx0, cy0, rIris, pInIdx, pOutIdx) {
  const canthDx = pInIdx[0] - pOutIdx[0];
  const canthDy = pInIdx[1] - pOutIdx[1];
  const canthLen = Math.hypot(canthDx, canthDy);
  if (!(canthLen > 6.0) || !(rIris >= 4.0)) return null;
  // Unit vector pointing NASALLY (from outer canthus toward inner nasal canthus)
  const uxN = canthDx / canthLen;
  const uyN = canthDy / canthLen;
  const uxV = -uyN;
  const uyV = uxN;

  const sampleLum = (x, y) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return -1.0;
    const fx = x - x0;
    const fy = y - y0;
    const p00 = (y0 * w + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + w * 4;
    const p11 = p01 + 4;
    const l00 = 0.299 * data[p00] + 0.587 * data[p00 + 1] + 0.114 * data[p00 + 2];
    const l10 = 0.299 * data[p10] + 0.587 * data[p10 + 1] + 0.114 * data[p10 + 2];
    const l01 = 0.299 * data[p01] + 0.587 * data[p01 + 1] + 0.114 * data[p01 + 2];
    const l11 = 0.299 * data[p11] + 0.587 * data[p11 + 1] + 0.114 * data[p11 + 2];
    return (1 - fx) * ((1 - fy) * l00 + fy * l01) + fx * ((1 - fy) * l10 + fy * l11);
  };

  // 9 horizontal chords across `v in [-0.58, +0.58] * rIris` (`|angle| <= 35.5 deg < 38 deg`, eyelid-free)
  const step = 0.5;
  const uMin = Math.max(2.5, 0.66 * rIris);
  const uMax = 1.38 * rIris;
  const nU = Math.floor((uMax - uMin) / step) + 1;
  if (nU < 5) return null;
  const prof = new Float64Array(nU);
  const grad = new Float64Array(nU);

  const findLimbusCross = (bx, by, sgnU) => {
    for (let j = 0; j < nU; j++) {
      const u = sgnU * (uMin + j * step);
      const lv = sampleLum(bx + u * uxN, by + u * uyN);
      if (lv < 0) return null;
      prof[j] = lv;
    }
    let bestJ = -1;
    let bestG = 2.8;
    for (let j = 1; j < nU - 1; j++) {
      // Outward step from darker iris (smaller j) to brighter sclera (larger j)
      const g = (prof[j + 1] - prof[j - 1]) / (2.0 * step);
      grad[j] = g;
    }
    for (let j = 2; j < nU - 2; j++) {
      const g = grad[j];
      if (g >= bestG && g >= grad[j - 1] && g >= grad[j + 1]) {
        bestG = g;
        bestJ = j;
      }
    }
    if (bestJ < 0) return null;
    const gm = grad[bestJ - 1], g0 = grad[bestJ], gp = grad[bestJ + 1];
    const den = gm - 2 * g0 + gp;
    const ds = Math.abs(den) > 1e-6 ? Math.max(-0.5, Math.min(0.5, (0.5 * (gm - gp)) / den)) : 0;
    return sgnU * (uMin + (bestJ + ds) * step);
  };

  const uMids = [];
  const rEsts = [];
  for (let k = -4; k <= 4; k++) {
    const vOff = (k / 4) * 0.58 * rIris;
    const bx = cx0 + vOff * uxV;
    const by = cy0 + vOff * uyV;
    const uTemp = findLimbusCross(bx, by, -1.0);
    const uNasal = findLimbusCross(bx, by, +1.0);
    if (uTemp === null || uNasal === null) continue;
    const halfW = 0.5 * (uNasal - uTemp);
    const rEst = Math.hypot(halfW, vOff);
    if (rEst < 0.72 * rIris || rEst > 1.32 * rIris) continue;
    uMids.push(0.5 * (uTemp + uNasal));
    rEsts.push(rEst);
  }
  if (uMids.length < 4) return null;
  const uMed = medianOf(uMids);
  const uMad = medianOf(uMids.map((u) => Math.abs(u - uMed))) * 1.4826;
  if (uMad > 1.25) return null;
  const rLimbusPx = medianOf(rEsts);
  // Shift limbus center NASALLY by `+(0.22 / 5.85) * rLimbusPx` along `(uxN, uyN)` to match clinical entrance pupil!
  const uPupil = uMed + (0.22 / 5.85) * rLimbusPx;
  const rx = cx0 + uPupil * uxN;
  const ry = cy0 + uPupil * uyN;
  if (!Number.isFinite(rx) || !Number.isFinite(ry)) return null;
  return [rx, ry];
}

/**
 * High-res sub-pixel dark-pupil refinement inside MediaPipe's iris circle on raw ImageData.
 * Converts `[0, W]` MediaPipe canvas coordinates to `[0, W-1]` integer `ImageData` indices (`-0.5` in, `+0.5` out)
 * so 1-eye fallback jump vs MediaPipe `p.x * W` is `0.000 mm`. Masks Pass-0 Purkinje corneal glints, unclamps
 * `rIris` for 1080p/4K, disambiguates `468/473` by corner proximity, and falls back to horizontal limbus chords
 * shifted nasally ONLY when dark-pupil contrast fails (`p75 - p15 < 14.0`).
 */
export function refinePupilSubpixel(imgData, lmPx, side) {
  if (
    !imgData ||
    !imgData.data ||
    !(imgData.width >= 16) ||
    !(imgData.height >= 16) ||
    imgData.data.length < imgData.width * imgData.height * 4 ||
    !Array.isArray(lmPx) ||
    lmPx.length < 478
  ) {
    return null;
  }
  const info = irisIndicesForSide(lmPx, side);
  if (!info) return null;
  const { cIdx, ringIds, upperLidIds, lowerLidIds, innerId, outerId } = info;
  // Convert continuous `[0, W]` MediaPipe coordinates to `[0, W-1]` integer `ImageData` pixel centers
  const cx0 = lmPx[cIdx][0] - 0.5;
  const cy0 = lmPx[cIdx][1] - 0.5;
  let rSum = 0;
  for (const id of ringIds) {
    if (!lmPx[id] || !Number.isFinite(lmPx[id][0] + lmPx[id][1])) return null;
    rSum += Math.hypot((lmPx[id][0] - 0.5) - cx0, (lmPx[id][1] - 0.5) - cy0);
  }
  const w = imgData.width;
  const h = imgData.height;
  const data = imgData.data;
  const rIrisCap = Math.max(32.0, w * 0.035);
  const rIris = Math.max(3.5, Math.min(rIrisCap, rSum * 0.25));
  // Stay strictly inside the pupil-core zone (`0.56 * rIris`) and below the upper eyelid/eyelash shadow band!
  // On bright-lit light irises, `0.84 * rIris` swallowed the dark outer-upper eyelashes and pulled IPD outward +1-2 mm.
  const rSearch = 0.56 * rIris;

  let yUpperLid = null;
  if (Array.isArray(upperLidIds)) {
    for (const id of upperLidIds) {
      if (lmPx[id] && Number.isFinite(lmPx[id][1])) {
        const yv = lmPx[id][1] - 0.5;
        if (yUpperLid === null || yv > yUpperLid) yUpperLid = yv;
      }
    }
  }
  let yLowerLid = null;
  if (Array.isArray(lowerLidIds)) {
    for (const id of lowerLidIds) {
      if (lmPx[id] && Number.isFinite(lmPx[id][1])) {
        const yv = lmPx[id][1] - 0.5;
        if (yLowerLid === null || yv < yLowerLid) yLowerLid = yv;
      }
    }
  }
  const yUpperSafe =
    yUpperLid !== null
      ? Math.min(cy0 - 0.14 * rIris, yUpperLid + 0.28 * rIris)
      : cy0 - 0.40 * rIris;
  const yLowerSafe =
    yLowerLid !== null
      ? Math.max(cy0 + 0.16 * rIris, yLowerLid - 0.08 * rIris)
      : cy0 + 0.56 * rIris;

  const x0 = Math.max(0, Math.floor(cx0 - rSearch));
  const x1 = Math.min(w - 1, Math.ceil(cx0 + rSearch));
  const y0 = Math.max(0, Math.floor(Math.max(cy0 - rSearch, yUpperSafe)));
  const y1 = Math.min(h - 1, Math.ceil(Math.min(cy0 + rSearch, yLowerSafe)));
  if (x1 - x0 < 3 || y1 - y0 < 2) return null;

  const lumas = [];
  const pts = [];
  const r2Max = rSearch * rSearch;
  for (let y = y0; y <= y1; y++) {
    const dy = y - cy0;
    for (let x = x0; x <= x1; x++) {
      const dx = x - cx0;
      const d2 = dx * dx + dy * dy;
      if (d2 > r2Max) continue;
      const p = (y * w + x) * 4;
      const lum = 0.299 * data[p] + 0.587 * data[p + 1] + 0.114 * data[p + 2];
      lumas.push(lum);
      pts.push([x, y, lum]);
    }
  }
  if (pts.length < 12) return null;
  lumas.sort((u, v) => u - v);
  const p15 = lumas[Math.floor(lumas.length * 0.15)];
  const p50 = lumas[Math.floor(lumas.length * 0.50)];
  const p75 = lumas[Math.floor(lumas.length * 0.75)];
  const maxShift = Math.min(3.2 * Math.max(1.0, w / 1280.0), 0.30 * rIris);

  if (p75 - p15 < 14.0) {
    // Low iris-to-pupil contrast (dark-brown iris / miosis): try horizontal limbus chord-bisector + nasal pupil offset
    const pInIdx = [lmPx[innerId][0] - 0.5, lmPx[innerId][1] - 0.5];
    const pOutIdx = [lmPx[outerId][0] - 0.5, lmPx[outerId][1] - 0.5];
    const limb = refineLimbusHorizontalFallbackIdx(data, w, h, cx0, cy0, rIris, pInIdx, pOutIdx);
    if (!limb) return null;
    if (Math.hypot(limb[0] - cx0, limb[1] - cy0) > maxShift) return null;
    return [limb[0] + 0.5, limb[1] + 0.5];
  }

  const thresh = p15 + 0.45 * (p50 - p15);
  const glintThresh = Math.max(p75 + 22.0, 175.0);
  // Indoor 1080p auto-exposure monitor/window Purkinje catchlights often peak at 120-174 luma (< 175 floor),
  // and a hard 175 cliff between left/right eyes causes asymmetric 1 px jumps. By convexity of the dark pupil disk,
  // any pixel inside or on the pupil margin sees dark pupil (`<= thresh + 10`) across >= 4 of 8 compass rays at
  // radius `sGlint`, whereas outer iris stroma around a constricted pupil sees dark pupil in <= 2 rays.
  const softGlintThresh = Math.max(p75 + 20.0, p50 + 36.0, 118.0);
  const darkFlankMax = thresh + 10.0;
  const sGlint = Math.max(2, Math.min(5, Math.round(0.22 * rIris)));
  const dGlintDiag = Math.max(2, Math.round(sGlint * 0.7071));
  const compassDirs = [
    [-sGlint, 0], [sGlint, 0], [0, -sGlint], [0, sGlint],
    [-dGlintDiag, -dGlintDiag], [dGlintDiag, -dGlintDiag], [-dGlintDiag, dGlintDiag], [dGlintDiag, dGlintDiag],
  ];
  const lumAtClamped = (ix, iy) => {
    const cxCl = Math.max(0, Math.min(w - 1, ix));
    const cyCl = Math.max(0, Math.min(h - 1, iy));
    const q = (cyCl * w + cxCl) * 4;
    return 0.299 * data[q] + 0.587 * data[q + 1] + 0.114 * data[q + 2];
  };
  let rx = cx0;
  let ry = cy0;
  const sig2 = (0.35 * rIris) * (0.35 * rIris);
  const yClimbFloor = Math.max(yUpperSafe + 0.08 * rIris, cy0 - 0.22 * rIris);
  for (let pass = 0; pass < 3; pass++) {
    let sw = 0;
    let sx = 0;
    let sy = 0;
    const rGlintMax2 = (0.38 * rIris) * (0.38 * rIris);
    for (let i = 0; i < pts.length; i++) {
      const [px, py, lum] = pts[i];
      const d2 = (px - rx) * (px - rx) + (py - ry) * (py - ry);
      let effLum = lum;
      // Mask Pass-0+ bright Purkinje corneal catchlights inside the pupil core immediately so Pass 0 cannot drift!
      if (d2 <= rGlintMax2) {
        if (lum >= glintThresh) {
          effLum = p15;
        } else if (lum >= softGlintThresh) {
          let darkRays = 0;
          for (let d = 0; d < 8; d++) {
            if (lumAtClamped(px + compassDirs[d][0], py + compassDirs[d][1]) <= darkFlankMax) darkRays++;
          }
          if (darkRays >= 4) effLum = p15;
        }
      }
      if (effLum > thresh) continue;
      const dark = Math.max(0, thresh - effLum) + 0.5;
      const wt = dark * dark * Math.exp(-0.5 * d2 / sig2);
      sw += wt;
      sx += wt * px;
      sy += wt * py;
    }
    if (sw <= 1e-6) return null;
    rx = sx / sw;
    ry = Math.max(sy / sw, yClimbFloor);
  }

  const shift = Math.hypot(rx - cx0, ry - cy0);
  if (!Number.isFinite(rx) || !Number.isFinite(ry) || shift > maxShift) return null;
  return [rx + 0.5, ry + 0.5];
}

function medianOf(arr) {
  if (!arr.length) return 0;
  const s = arr.slice().sort((a, b) => a - b);
  const mid = s.length >> 1;
  return s.length % 2 ? s[mid] : 0.5 * (s[mid - 1] + s[mid]);
}

/**
 * Exact JS mirror of Python `_blend_webcam_fits()` adaptive MAD + Tukey biweight scoring.
 * Enables instant (0 ms) live re-averaging in the Review Panel when discarding/restoring individual scans.
 */
function blendWebcamFitsSummary(fits) {
  const n = fits.length;
  if (n === 0) return null;
  const ipds = fits.map((f) => Number(f.solved_ipd_mm) || 0);
  if (n === 1) {
    return {
      count: 1,
      inliers: 1,
      outliers: 0,
      outlier_indices: [],
      ipd_spread_mm: 0.0,
      avg_ipd_mm: Number(ipds[0].toFixed(4)),
      scan_weights: [1.0],
    };
  }

  const qMap = { good: 1.0, fair: 0.65, check_calibration: 0.35 };
  const baseWts = fits.map((f) => {
    const wq = qMap[String(f.quality_grade || "fair")] ?? 0.6;
    const wLm = 1.0 / Math.max(Number(f.landmark_rms_px ?? 2.5), 1.2);
    const tilt = f.card_tilt_deg;
    const wTilt = tilt != null && Number(tilt) > 18.0 ? 0.7 : 1.0;
    return Math.max(wq * wLm * wTilt, 0.05);
  });

  const inlier = new Array(n).fill(true);
  const deltaWts = new Array(n).fill(1.0);
  if (n >= 3) {
    const medIpd = medianOf(ipds);
    const devs = ipds.map((v) => Math.abs(v - medIpd));
    const madIpd = 1.4826 * medianOf(devs);
    const floorMm = n <= 4 ? 0.60 : 0.35;
    const threshIpd = Math.min(2.2, Math.max(floorMm, 2.4 * madIpd));
    for (let i = 0; i < n; i++) {
      if (devs[i] > threshIpd) inlier[i] = false;
    }

    // Shape-vector distance check when beta arrays are present
    const kLen = Array.isArray(fits[0].beta) ? fits[0].beta.length : 0;
    if (kLen > 0) {
      const medBeta = new Array(kLen);
      for (let k = 0; k < kLen; k++) {
        medBeta[k] = medianOf(fits.map((f) => (Array.isArray(f.beta) ? (Number(f.beta[k]) || 0) : 0)));
      }
      const bDists = fits.map((f) => {
        let s2 = 0;
        for (let k = 0; k < kLen; k++) {
          const d = (Array.isArray(f.beta) ? (Number(f.beta[k]) || 0) : 0) - medBeta[k];
          s2 += d * d;
        }
        return Math.sqrt(s2);
      });
      const medBd = medianOf(bDists);
      if (medBd > 1e-4) {
        const bLim = Math.max(2.8 * medBd, 4.0);
        for (let i = 0; i < n; i++) {
          if (bDists[i] > bLim) inlier[i] = false;
        }
      }
    }

    const nInl = inlier.filter(Boolean).length;
    if (nInl < 2) {
      const order = devs.map((d, idx) => ({ d, idx })).sort((a, b) => a.d - b.d);
      inlier.fill(false);
      inlier[order[0].idx] = true;
      inlier[order[1].idx] = true;
    }

    const tukeyC = Math.max(1.10 * threshIpd, 0.40);
    for (let i = 0; i < n; i++) {
      const u = devs[i] / tukeyC;
      const tw = u < 1.0 ? (1.0 - u * u) ** 2 : 0.05;
      deltaWts[i] = Math.max(0.08, Math.min(1.0, tw));
    }
  }

  const wUse = baseWts.map((w, i) => (inlier[i] ? w * deltaWts[i] : 0.0));
  const wSum = wUse.reduce((a, b) => a + b, 0) || 1e-9;
  const avgIpd = ipds.reduce((acc, v, i) => acc + v * wUse[i], 0) / wSum;
  const inIpds = ipds.filter((_, i) => inlier[i]);
  const spread = inIpds.length >= 2 ? (Math.max(...inIpds) - Math.min(...inIpds)) : 0.0;
  const outlierIndices = [];
  for (let i = 0; i < n; i++) {
    if (!inlier[i]) outlierIndices.push(i);
  }
  const wMax = Math.max(...wUse, 1e-9);
  return {
    count: n,
    inliers: inIpds.length,
    outliers: outlierIndices.length,
    outlier_indices: outlierIndices,
    ipd_spread_mm: Number(spread.toFixed(4)),
    avg_ipd_mm: Number(avgIpd.toFixed(4)),
    scan_weights: wUse.map((w) => Number((w / wMax).toFixed(2))),
  };
}

/**
 * Sub-pixel straight-edge line snap for an ISO/IEC 7810 ID-1 card quad.
 * Uses directional RGB color gradients (catches colored cards whose luminance matches skin),
 * collects up to top-2 local gradient peaks per scanline across 18 scanlines (middle 72%
 * of each side, skipping the 3.18 mm rounded corners & immune to interior magstripes/text),
 * fits 4 color-step-consistent straight lines via 1D RANSAC + weighted OLS, and intersects
 * them for exact sharp virtual corners. Uses < 20 KB transient memory on the existing ImageData.
 */
function snapCardQuadSubpixel(imgData, rawCorners, searchRadOverride = null) {
  const w = imgData.width;
  const h = imgData.height;
  const data = imgData.data;
  const ordered = orderQuadCorners(rawCorners);

  const sampleRgb = (x, y, outRgb) => {
    const x0 = Math.floor(x);
    const y0 = Math.floor(y);
    if (x0 < 0 || y0 < 0 || x0 >= w - 1 || y0 >= h - 1) return false;
    const fx = x - x0;
    const fy = y - y0;
    const w00 = (1 - fx) * (1 - fy);
    const w10 = fx * (1 - fy);
    const w01 = (1 - fx) * fy;
    const w11 = fx * fy;
    const p00 = (y0 * w + x0) * 4;
    const p10 = p00 + 4;
    const p01 = p00 + w * 4;
    const p11 = p01 + 4;
    outRgb[0] = w00 * data[p00] + w10 * data[p10] + w01 * data[p01] + w11 * data[p11];
    outRgb[1] = w00 * data[p00 + 1] + w10 * data[p10 + 1] + w01 * data[p01 + 1] + w11 * data[p11 + 1];
    outRgb[2] = w00 * data[p00 + 2] + w10 * data[p10 + 2] + w01 * data[p01 + 2] + w11 * data[p11 + 2];
    return true;
  };

  const wMean = 0.5 * (
    Math.hypot(ordered[1][0] - ordered[0][0], ordered[1][1] - ordered[0][1]) +
    Math.hypot(ordered[2][0] - ordered[3][0], ordered[2][1] - ordered[3][1])
  );
  const hMean = 0.5 * (
    Math.hypot(ordered[3][0] - ordered[0][0], ordered[3][1] - ordered[0][1]) +
    Math.hypot(ordered[2][0] - ordered[1][0], ordered[2][1] - ordered[1][1])
  );
  const searchRad = searchRadOverride
    ? Math.max(4, Math.min(20, Math.round(searchRadOverride)))
    : Math.max(7, Math.min(15, Math.round(Math.min(wMean, hMean) * 0.11)));

  const cMidX = 0.25 * (ordered[0][0] + ordered[1][0] + ordered[2][0] + ordered[3][0]);
  const cMidY = 0.25 * (ordered[0][1] + ordered[1][1] + ordered[2][1] + ordered[3][1]);

  const lines = [];
  const edgeInliers = [0, 0, 0, 0];
  let snappedEdges = 0;
  const tmpRgb = new Float64Array(3);
  const nProf = 2 * searchRad + 3;
  const profR = new Float64Array(nProf);
  const profG = new Float64Array(nProf);
  const profB = new Float64Array(nProf);
  const nGrad = 2 * searchRad + 1;
  const mags = new Float64Array(nGrad);
  const dR = new Float64Array(nGrad);
  const dG = new Float64Array(nGrad);
  const dB = new Float64Array(nGrad);

  for (let e = 0; e < 4; e++) {
    const pA = ordered[e];
    const pB = ordered[(e + 1) % 4];
    const ex = pB[0] - pA[0];
    const ey = pB[1] - pA[1];
    const elen = Math.hypot(ex, ey);
    if (elen < 20) return { corners: ordered, snappedEdges: 0, accepted: false };
    const tx = ex / elen;
    const ty = ey / elen;
    let nx = -ty;
    let ny = tx;
    // Ensure normal points strictly OUTWARD from card center (+s = outside, -s = inside card)
    const midX = 0.5 * (pA[0] + pB[0]);
    const midY = 0.5 * (pA[1] + pB[1]);
    if ((midX - cMidX) * nx + (midY - cMidY) * ny < 0) {
      nx = -nx;
      ny = -ny;
    }

    const origLine = { nx, ny, c: nx * pA[0] + ny * pA[1] };

    const samples = [];
    const nScan = 18;
    for (let k = 0; k < nScan; k++) {
      const t = 0.14 + (k / (nScan - 1)) * 0.72;
      const bx = pA[0] + t * ex;
      const by = pA[1] + t * ey;
      let valid = true;
      for (let idx = 0; idx < nProf; idx++) {
        const s = idx - searchRad - 1;
        if (!sampleRgb(bx + s * nx, by + s * ny, tmpRgb)) {
          valid = false;
          break;
        }
        profR[idx] = tmpRgb[0];
        profG[idx] = tmpRgb[1];
        profB[idx] = tmpRgb[2];
      }
      if (!valid) continue;

      for (let j = 0; j < nGrad; j++) {
        const gr = 0.5 * (profR[j + 2] - profR[j]);
        const gg = 0.5 * (profG[j + 2] - profG[j]);
        const gb = 0.5 * (profB[j + 2] - profB[j]);
        dR[j] = gr;
        dG[j] = gg;
        dB[j] = gb;
        mags[j] = Math.sqrt((gr * gr + gg * gg + gb * gb) / 3.0);
      }

      // Collect up to top-2 local maxima per scanline (prevents interior magstripes/text from hiding outer border!)
      const peaks = [];
      for (let j = 1; j < nGrad - 1; j++) {
        const m = mags[j];
        if (m >= 4.5 && m >= mags[j - 1] && m >= mags[j + 1]) {
          const denom = mags[j - 1] - 2.0 * m + mags[j + 1];
          let ds = 0.0;
          if (Math.abs(denom) > 1e-6) {
            ds = Math.max(-0.5, Math.min(0.5, (0.5 * (mags[j - 1] - mags[j + 1])) / denom));
          }
          const sPos = (j - searchRad) + ds;
          const vNorm = Math.max(Math.hypot(dR[j], dG[j], dB[j]), 1e-6);
          const satM = (m - 3.5) / ((m - 3.5) + 14.0);
          peaks.push({
            u: t - 0.5,
            s: sPos,
            satM,
            ur: dR[j] / vNorm,
            ug: dG[j] / vNorm,
            ub: dB[j] / vNorm,
          });
        }
      }
      peaks.sort((a, b) => b.satM - a.satM);
      for (let p = 0; p < Math.min(2, peaks.length); p++) {
        samples.push(peaks[p]);
      }
    }

    // 1D RANSAC requiring consistent RGB color-step direction along the straight card side
    let bestInliers = [];
    let bestScore = -1;
    for (let i = 0; i < samples.length; i++) {
      const si = samples[i];
      for (let j = i + 1; j < samples.length; j++) {
        const sj = samples[j];
        const du = sj.u - si.u;
        if (Math.abs(du) < 0.22) continue;
        const dotIJ = si.ur * sj.ur + si.ug * sj.ug + si.ub * sj.ub;
        if (dotIJ < 0.65) continue;
        const b = (sj.s - si.s) / du;
        if (Math.abs(b) > elen * 0.24) continue;
        const a = si.s - b * si.u;
        let score = 0;
        const inl = [];
        for (let m = 0; m < samples.length; m++) {
          const q = samples[m];
          const dotQ = si.ur * q.ur + si.ug * q.ug + si.ub * q.ub;
          if (dotQ < 0.60) continue;
          if (Math.abs(q.s - (a + b * q.u)) <= 1.35) {
            inl.push(q);
            score += 0.65 + 0.55 * q.satM;
          }
        }
        // Mild proximity prior around current edge (extra mild penalty against jumping inward into magstripes)
        const inwardPen = a < -3.0 ? 0.012 * (-a - 3.0) : 0.0;
        score *= Math.max(0.2, 1.0 - 0.015 * Math.abs(a) - inwardPen);
        if (score > bestScore) {
          bestScore = score;
          bestInliers = inl;
        }
      }
    }

    if (bestInliers.length < 6) {
      lines.push(origLine);
      continue;
    }

    // Deduplicate to at most 1 strongest inlier per scanline u, then weighted OLS refit: s = a + b * u
    const byU = new Map();
    for (const q of bestInliers) {
      const key = Math.round(q.u * 10000);
      const prev = byU.get(key);
      if (!prev || q.satM > prev.satM) byU.set(key, q);
    }
    const uniqInl = Array.from(byU.values());
    if (uniqInl.length < 6) {
      lines.push(origLine);
      continue;
    }

    let sw = 0, su = 0, ss = 0, suu = 0, sus = 0;
    for (const q of uniqInl) {
      const wt = q.satM;
      sw += wt;
      su += wt * q.u;
      ss += wt * q.s;
      suu += wt * q.u * q.u;
      sus += wt * q.u * q.s;
    }
    const det = sw * suu - su * su;
    if (Math.abs(det) < 1e-6) {
      lines.push(origLine);
      continue;
    }
    const a = (suu * ss - su * sus) / det;
    const b = (sw * sus - su * ss) / det;
    if (Math.abs(a) > searchRad * 0.95 || Math.abs(b) > elen * 0.24) {
      lines.push(origLine);
      continue;
    }

    const q0x = pA[0] + (a - 0.5 * b) * nx;
    const q0y = pA[1] + (a - 0.5 * b) * ny;
    const q1x = pB[0] + (a + 0.5 * b) * nx;
    const q1y = pB[1] + (a + 0.5 * b) * ny;
    const dl = Math.hypot(q1x - q0x, q1y - q0y);
    if (dl < 20) {
      lines.push(origLine);
      continue;
    }
    const lnx = -(q1y - q0y) / dl;
    const lny = (q1x - q0x) / dl;
    lines.push({ nx: lnx, ny: lny, c: lnx * q0x + lny * q0y });
    edgeInliers[e] = uniqInl.length;
    snappedEdges++;
  }

  if (snappedEdges === 0) {
    return { corners: ordered, snappedEdges: 0, accepted: false };
  }

  const intersectQuad = (lnArr) => {
    const pts = [];
    for (let i = 0; i < 4; i++) {
      const l1 = lnArr[(i + 3) % 4];
      const l2 = lnArr[i];
      const det = l1.nx * l2.ny - l1.ny * l2.nx;
      if (Math.abs(det) < 0.25) return null;
      const x = (l1.c * l2.ny - l1.ny * l2.c) / det;
      const y = (l1.nx * l2.c - l1.c * l2.nx) / det;
      if (!Number.isFinite(x) || !Number.isFinite(y) || x < 2 || x > w - 2 || y < 2 || y > h - 2) return null;
      pts.push([x, y]);
    }
    return pts;
  };

  let out = intersectQuad(lines);
  if (!out) {
    return { corners: ordered, snappedEdges: 0, accepted: false };
  }
  for (let i = 0; i < 4; i++) {
    if (Math.hypot(out[i][0] - ordered[i][0], out[i][1] - ordered[i][1]) > Math.max(searchRad * 1.75, 18)) {
      return { corners: ordered, snappedEdges: 0, accepted: false };
    }
  }

  // Finger-occlusion recovery: on a straight-ahead forehead card, pitch tilt makes ratio > 1.59,
  // NEVER < 1.53. If ratio < 1.53 and top/bottom + one clean vertical side snapped well, the weaker
  // vertical side was clipped inward by fingers -> project exact ISO width from the clean vertical side!
  let mAfter = evaluateCardQuadMetrics(out, null);
  if (
    mAfter.ratio < 1.53 &&
    edgeInliers[0] >= 8 &&
    edgeInliers[2] >= 8 &&
    Math.max(edgeInliers[1], edgeInliers[3]) >= 8
  ) {
    const weakIdx = edgeInliers[1] <= edgeInliers[3] ? 1 : 3;
    const strongIdx = weakIdx === 1 ? 3 : 1;
    // Measure clean side height (distance along strong vertical edge)
    const pS0 = strongIdx === 1 ? out[1] : out[3];
    const pS1 = strongIdx === 1 ? out[2] : out[0];
    const strongH = Math.hypot(pS1[0] - pS0[0], pS1[1] - pS0[1]);
    const targetW = strongH * CARD_ASPECT;
    const sLine = lines[strongIdx];
    const wLine = lines[weakIdx];
    // Orient normal from strong edge toward weak edge (card interior direction)
    const midS = [0.5 * (pS0[0] + pS1[0]), 0.5 * (pS0[1] + pS1[1])];
    const midW = weakIdx === 1
      ? [0.5 * (out[1][0] + out[2][0]), 0.5 * (out[1][1] + out[2][1])]
      : [0.5 * (out[3][0] + out[0][0]), 0.5 * (out[3][1] + out[0][1])];
    let dirX = sLine.nx;
    let dirY = sLine.ny;
    if ((midW[0] - midS[0]) * dirX + (midW[1] - midS[1]) * dirY < 0) {
      dirX = -dirX;
      dirY = -dirY;
    }
    const cStrong = dirX * midS[0] + dirY * midS[1];
    const recLines = lines.slice();
    recLines[weakIdx] = { nx: dirX, ny: dirY, c: cStrong + targetW };
    const recOut = intersectQuad(recLines);
    if (recOut) {
      const mRec = evaluateCardQuadMetrics(recOut, null);
      if (mRec.ratio >= 1.54 && mRec.ratio <= 1.66) {
        out = recOut;
        mAfter = mRec;
      }
    }
  }

  if (mAfter.ratio < 1.32 || mAfter.ratio > 1.92) {
    return { corners: ordered, snappedEdges: 0, accepted: false };
  }
  return { corners: out, snappedEdges, accepted: true };
}

/**
 * 2-stage RGB integral-image + oriented forehead ID-1 card detector (raw image coordinates).
 * - Uses soft-saturated RGB color gradients (catches same-luminance colored cards & resists internal magstripes/logos)
 * - Scores strictly the middle 70% of all 4 sides via O(1) integral images (ignores eyebrows, hair, & background)
 * - Applies 3-of-4 side balance + corner-termination checks (resists dark card on dark hair & finger occlusion)
 * - Refines roll angle across +/-10 deg around the user's eye line so tilted cards lock cleanly!
 */
function detectForeheadCardQuad(offCanvas, lmPx, imgW, imgH) {
  const lEye = lmPx[263];
  const rEye = lmPx[33];
  const browL = lmPx[334];
  const browR = lmPx[105];
  const midX = 0.5 * (lEye[0] + rEye[0]);
  const browY = Math.min(browL[1], browR[1]);
  const eyeSpan = Math.max(Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]), 40);

  // Eye-line roll angle (safe against mirrored cameras by sorting left/right in pixel X)
  const leftEyePx = lEye[0] < rEye[0] ? lEye : rEye;
  const rightEyePx = lEye[0] < rEye[0] ? rEye : lEye;
  const eyeRollRad = Math.max(-0.25, Math.min(0.25, Math.atan2(rightEyePx[1] - leftEyePx[1], rightEyePx[0] - leftEyePx[0])));

  // Expected card width on forehead: ~85.6 mm vs outer eye span ~90 mm => ~0.96 * eyeSpan
  const estW = Math.max(55, Math.min(imgW * 0.45, eyeSpan * 0.96));
  const estH = estW / CARD_ASPECT;
  const defCx = midX;
  const defCy = Math.max(estH * 0.55 + 8, browY - estH * 0.54);

  const fallback = [
    [defCx - estW * 0.5, defCy - estH * 0.5],
    [defCx + estW * 0.5, defCy - estH * 0.5],
    [defCx + estW * 0.5, defCy + estH * 0.5],
    [defCx - estW * 0.5, defCy + estH * 0.5],
  ];

  const x0 = Math.max(4, Math.floor(defCx - estW * 0.90));
  const y0 = Math.max(4, Math.floor(defCy - estH * 0.90));
  const x1 = Math.min(imgW - 4, Math.ceil(defCx + estW * 0.90));
  const y1 = Math.min(Math.floor(browY + estH * 0.30), Math.ceil(defCy + estH * 0.90));
  const rw = x1 - x0;
  const rh = y1 - y0;
  if (rw < 48 || rh < 34) return { quad: fallback, autoDetected: false };

  try {
    const ctx = offCanvas.getContext("2d", { willReadFrequently: true });
    const rgba = ctx.getImageData(x0, y0, rw, rh).data;
    const nPix = rw * rh;

    // 1. Soft-saturated RGB directional edge maps in [0, 1]
    const gx = new Float32Array(nPix);
    const gy = new Float32Array(nPix);
    const invSqrt3 = 1.0 / Math.sqrt(3.0);
    for (let y = 1; y < rh - 1; y++) {
      const row = y * rw;
      for (let x = 1; x < rw - 1; x++) {
        const idx = row + x;
        const pL = (idx - 1) * 4;
        const pR = (idx + 1) * 4;
        const drx = rgba[pR] - rgba[pL];
        const dgx = rgba[pR + 1] - rgba[pL + 1];
        const dbx = rgba[pR + 2] - rgba[pL + 2];
        const mx = 0.5 * Math.sqrt(drx * drx + dgx * dgx + dbx * dbx) * invSqrt3;
        const exVal = mx > 3.5 ? mx - 3.5 : 0.0;
        gx[idx] = exVal / (exVal + 12.0);

        const pU = (idx - rw) * 4;
        const pD = (idx + rw) * 4;
        const dry = rgba[pD] - rgba[pU];
        const dgy = rgba[pD + 1] - rgba[pU + 1];
        const dby = rgba[pD + 2] - rgba[pU + 2];
        const my = 0.5 * Math.sqrt(dry * dry + dgy * dgy + dby * dby) * invSqrt3;
        const eyVal = my > 3.5 ? my - 3.5 : 0.0;
        gy[idx] = eyVal / (eyVal + 12.0);
      }
    }

    // 5-px perpendicular tolerance blur so cards rolled up to ~10 deg still peak cleanly
    const gxS = new Float32Array(nPix);
    const gyS = new Float32Array(nPix);
    for (let y = 0; y < rh; y++) {
      const row = y * rw;
      for (let x = 2; x < rw - 2; x++) {
        const idx = row + x;
        gxS[idx] = 0.10 * gx[idx - 2] + 0.22 * gx[idx - 1] + 0.36 * gx[idx] + 0.22 * gx[idx + 1] + 0.10 * gx[idx + 2];
      }
    }
    for (let y = 2; y < rh - 2; y++) {
      const row = y * rw;
      for (let x = 0; x < rw; x++) {
        const idx = row + x;
        gyS[idx] = 0.10 * gy[idx - 2 * rw] + 0.22 * gy[idx - rw] + 0.36 * gy[idx] + 0.22 * gy[idx + rw] + 0.10 * gy[idx + 2 * rw];
      }
    }

    // 2. O(1) Integral images: colSum[(y+1)*rw + x] along columns of gxS, rowSum[y*(rw+1) + x+1] along rows of gyS
    const colSum = new Float32Array((rh + 1) * rw);
    for (let y = 0; y < rh; y++) {
      const srcRow = y * rw;
      const prevRow = y * rw;
      const dstRow = (y + 1) * rw;
      for (let x = 0; x < rw; x++) {
        colSum[dstRow + x] = colSum[prevRow + x] + gxS[srcRow + x];
      }
    }
    const rw1 = rw + 1;
    const rowSum = new Float32Array(rh * rw1);
    for (let y = 0; y < rh; y++) {
      const srcRow = y * rw;
      const dstRow = y * rw1;
      let acc = 0.0;
      for (let x = 0; x < rw; x++) {
        acc += gyS[srcRow + x];
        rowSum[dstRow + x + 1] = acc;
      }
    }

    // 3. Stage 1: Fast integral-image coarse search across realistic adult forehead card width [0.85..1.18]*estW
    const midRx = defCx - x0;
    const midRy = defCy - y0;
    const topCands = [];
    const cwMin = Math.max(48, Math.round(estW * 0.85));
    const cwMax = Math.min(rw - 8, Math.round(estW * 1.18));
    for (let cw = cwMin; cw <= cwMax; cw += 4) {
      const ch = Math.round(cw / CARD_ASPECT);
      if (ch < 30 || ch >= rh - 8) continue;
      const padX = Math.max(2, Math.round(cw * 0.15));
      const padY = Math.max(2, Math.round(ch * 0.15));
      const spanX = Math.max(cw - 2 * padX, 1);
      const spanY = Math.max(ch - 2 * padY, 1);
      const extY = Math.max(4, Math.round(ch * 0.12));
      const sizePen = 0.16 * Math.abs(cw - estW) / Math.max(estW, 1.0);

      for (let lx = 3; lx + cw < rw - 3; lx += 4) {
        const rx = lx + cw;
        const cxPen = Math.abs(0.5 * (lx + rx) - midRx) / Math.max(estW, 1.0);
        if (cxPen > 0.42) continue;
        for (let ty = 3; ty + ch < rh - 3; ty += 4) {
          const by = ty + ch;
          const cyPen = Math.abs(0.5 * (ty + by) - midRy) / Math.max(estH, 1.0);
          if (cyPen > 0.55) continue;

          const yLo = ty + padY;
          const yHi = by - padY;
          const eL = (colSum[yHi * rw + lx] - colSum[yLo * rw + lx]) / spanY;
          const eR = (colSum[yHi * rw + rx] - colSum[yLo * rw + rx]) / spanY;
          const xLo = lx + padX;
          const xHi = rx - padX;
          const eT = (rowSum[ty * rw1 + xHi] - rowSum[ty * rw1 + xLo]) / spanX;
          const eB = (rowSum[by * rw1 + xHi] - rowSum[by * rw1 + xLo]) / spanX;

          // Sort 4 side strengths (fast 4-element sort network)
          let s0 = eL, s1 = eR, s2 = eT, s3 = eB, tmp;
          if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
          if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
          if (s0 > s2) { tmp = s0; s0 = s2; s2 = tmp; }
          if (s1 > s3) { tmp = s1; s1 = s3; s3 = tmp; }
          if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }

          // Vertical continuation penalty past top/bottom corners (blocks internal magstripes!)
          let cont = 0.0;
          if (ty - extY >= 1) {
            const av = 0.5 * (
              (colSum[(ty - 1) * rw + lx] - colSum[(ty - extY) * rw + lx]) +
              (colSum[(ty - 1) * rw + rx] - colSum[(ty - extY) * rw + rx])
            ) / Math.max(extY - 1, 1);
            if (av > 0.12) cont += av - 0.12;
          }
          if (by + extY < rh) {
            const bv = 0.5 * (
              (colSum[(by + extY) * rw + lx] - colSum[(by + 1) * rw + lx]) +
              (colSum[(by + extY) * rw + rx] - colSum[(by + 1) * rw + rx])
            ) / Math.max(extY - 1, 1);
            if (bv > 0.12) cont += bv - 0.12;
          }

          const sc = (0.42 * s1 + 0.34 * s2 + 0.16 * s3 + 0.08 * s0 - 0.25 * cont) *
            (1.0 - 0.14 * cxPen - 0.08 * cyPen - sizePen);
          if (topCands.length < 10 || sc > topCands[topCands.length - 1].sc) {
            topCands.push({ sc, cx: 0.5 * (lx + rx), cy: 0.5 * (ty + by), cw });
            topCands.sort((a, b) => b.sc - a.sc);
            if (topCands.length > 10) topCands.pop();
          }
        }
      }
    }

    // 4. Stage 2: Oriented fine search (roll -10..+10 deg around eye line + local dx/dy/dw)
    const sampleSide = (ax, ay, bx, by, emap) => {
      let acc = 0.0;
      const n = 9;
      for (let k = 0; k < n; k++) {
        const t = 0.15 + (k / (n - 1)) * 0.70;
        const ix = Math.round(ax + t * (bx - ax));
        const iy = Math.round(ay + t * (by - ay));
        acc += emap[iy * rw + ix];
      }
      return acc / n;
    };

    const seeds = topCands.slice(0, 5).map((c) => [c.cx, c.cy, c.cw]);
    seeds.push([midRx, midRy, estW]);

    const rollDegs = [-10.0, -7.5, -5.0, -2.5, 0.0, 2.5, 5.0, 7.5, 10.0];
    const dws = [-6, 0, 6];
    const dys = [-10, -5, 0, 5, 10];
    const dxs = [-6, 0, 6];

    let bestSc = -1.0;
    let bestQuad = null;
    for (let si = 0; si < seeds.length; si++) {
      const [scx, scy, scw] = seeds[si];
      for (let ri = 0; ri < rollDegs.length; ri++) {
        const rDeg = rollDegs[ri];
        const rr = eyeRollRad + (rDeg * Math.PI) / 180.0;
        const c = Math.cos(rr);
        const s = Math.sin(rr);
        for (let wi = 0; wi < dws.length; wi++) {
          const cw = Math.max(estW * 0.84, Math.min(estW * 1.18, scw + dws[wi]));
          const ch = cw / CARD_ASPECT;
          const hw = 0.5 * cw;
          const hh = 0.5 * ch;
          const sizePen = 0.14 * Math.abs(cw - estW) / Math.max(estW, 1.0);
          const extY = Math.max(4.0, ch * 0.12);
          const extX = Math.max(4.0, cw * 0.10);

          for (let yi = 0; yi < dys.length; yi++) {
            const cyR = scy + dys[yi];
            const cyPen = Math.abs(cyR - midRy) / Math.max(estH, 1.0);
            for (let xi = 0; xi < dxs.length; xi++) {
              const cxR = scx + dxs[xi];
              const cxPen = Math.abs(cxR - midRx) / Math.max(estW, 1.0);

              const p0x = cxR - c * hw + s * hh;
              const p0y = cyR - s * hw - c * hh;
              const p1x = cxR + c * hw + s * hh;
              const p1y = cyR + s * hw - c * hh;
              const p2x = cxR + c * hw - s * hh;
              const p2y = cyR + s * hw + c * hh;
              const p3x = cxR - c * hw - s * hh;
              const p3y = cyR - s * hw + c * hh;

              if (
                p0x < 2 || p0x >= rw - 2 || p0y < 2 || p0y >= rh - 2 ||
                p1x < 2 || p1x >= rw - 2 || p1y < 2 || p1y >= rh - 2 ||
                p2x < 2 || p2x >= rw - 2 || p2y < 2 || p2y >= rh - 2 ||
                p3x < 2 || p3x >= rw - 2 || p3y < 2 || p3y >= rh - 2
              ) {
                continue;
              }

              const eT = sampleSide(p0x, p0y, p1x, p1y, gyS);
              const eR = sampleSide(p1x, p1y, p2x, p2y, gxS);
              const eB = sampleSide(p2x, p2y, p3x, p3y, gyS);
              const eL = sampleSide(p3x, p3y, p0x, p0y, gxS);

              let s0 = eL, s1 = eR, s2 = eT, s3 = eB, tmp;
              if (s0 > s1) { tmp = s0; s0 = s1; s1 = tmp; }
              if (s2 > s3) { tmp = s2; s2 = s3; s3 = tmp; }
              if (s0 > s2) { tmp = s0; s0 = s2; s2 = tmp; }
              if (s1 > s3) { tmp = s1; s1 = s3; s3 = tmp; }
              if (s1 > s2) { tmp = s1; s1 = s2; s2 = tmp; }

              let edgeSc = 0.42 * s1 + 0.34 * s2 + 0.16 * s3 + 0.08 * s0;

              // Corner-termination continuation check along all 4 sides
              let cont = 0.0;
              for (const sgnY of [-1, 1]) {
                const yyE = sgnY * (hh + extY);
                for (const xxE of [-hw, hw]) {
                  const px = Math.round(cxR + c * xxE - s * yyE);
                  const py = Math.round(cyR + s * xxE + c * yyE);
                  if (px >= 1 && px < rw - 1 && py >= 1 && py < rh - 1) {
                    const g = gxS[py * rw + px];
                    if (g > 0.12) cont += g - 0.12;
                  }
                }
              }
              for (const sgnX of [-1, 1]) {
                const xxE = sgnX * (hw + extX);
                for (const yyE of [-hh, hh]) {
                  const px = Math.round(cxR + c * xxE - s * yyE);
                  const py = Math.round(cyR + s * xxE + c * yyE);
                  if (px >= 1 && px < rw - 1 && py >= 1 && py < rh - 1) {
                    const g = gyS[py * rw + px];
                    if (g > 0.12) cont += g - 0.12;
                  }
                }
              }
              edgeSc -= 0.16 * cont;

              const tot = edgeSc * (1.0 - 0.12 * cxPen - 0.08 * cyPen - sizePen - 0.004 * Math.abs(rDeg));
              if (tot > bestSc) {
                bestSc = tot;
                bestQuad = [
                  [x0 + p0x, y0 + p0y],
                  [x0 + p1x, y0 + p1y],
                  [x0 + p2x, y0 + p2y],
                  [x0 + p3x, y0 + p3y],
                ];
              }
            }
          }
        }
      }
    }

    if (bestQuad && bestSc > 0.16) {
      return { quad: bestQuad, autoDetected: true, score: bestSc };
    }
  } catch (_) {}

  return { quad: fallback, autoDetected: false, score: 0.0 };
}

/** Extract front-facing profile silhouette contour (28 points) from SelfieSegmenter mask on a yawed frame. */
function extractProfileSilhouette(segmenter, offCanvas, lmPx, imgW, imgH, yawDeg) {
  if (!segmenter || Math.abs(yawDeg) < 34) return null;
  try {
    const res = segmenter.segment(offCanvas);
    const masks = res?.confidenceMasks;
    if (!masks || !masks.length) return null;
    const mask = masks[0];
    const mw = mask.width;
    const mh = mask.height;
    const buf = mask.getAsFloat32Array();
    if (!buf || buf.length < mw * mh) return null;

    // Restrict silhouette strictly to the rigid upper/mid-face (forehead -> brow -> nose bridge -> upper cheek)
    // Stopping near the base of the nose (lm 2) excludes mouth, jaw, beard, chin shadow & collars!
    const nose = lmPx[4];
    const noseBot = lmPx[2];
    const fh = lmPx[10];
    const faceMidX = 0.5 * (lmPx[33][0] + lmPx[263][0]);
    const noseRight = nose[0] > faceMidX;

    const sx = mw / imgW;
    const sy = mh / imgH;
    const upperSpanY = Math.max(Math.abs(noseBot[1] - fh[1]), 45);
    const yTopPx = Math.max(4, fh[1] - 0.14 * upperSpanY);
    const yBotPx = Math.min(imgH - 4, noseBot[1] + 0.08 * upperSpanY);
    const xSearchMin = Math.max(2, Math.floor((Math.min(faceMidX, nose[0]) - 0.95 * upperSpanY) * sx));
    const xSearchMax = Math.min(mw - 3, Math.ceil((Math.max(faceMidX, nose[0]) + 0.95 * upperSpanY) * sx));

    const nBins = 22;
    const contour = [];
    for (let b = 0; b < nBins; b++) {
      const yPx = yTopPx + ((b + 0.5) / nBins) * (yBotPx - yTopPx);
      const my = Math.max(0, Math.min(mh - 1, Math.round(yPx * sy)));
      const rowOff = my * mw;
      let edgeX = -1;
      if (noseRight) {
        // Scan from right to left to find the outermost foreground pixel on the nose/brow profile
        for (let mx = xSearchMax; mx >= xSearchMin; mx--) {
          if (buf[rowOff + mx] >= 0.55) {
            edgeX = mx;
            break;
          }
        }
      } else {
        for (let mx = xSearchMin; mx <= xSearchMax; mx++) {
          if (buf[rowOff + mx] >= 0.55) {
            edgeX = mx;
            break;
          }
        }
      }
      if (edgeX >= 0) {
        const uPx = (edgeX + 0.5) / sx;
        // Sanity check: contour point must sit reasonably near the upper-face profile
        if (Math.abs(uPx - nose[0]) < 0.90 * upperSpanY) {
          contour.push([Number(uPx.toFixed(1)), Number(yPx.toFixed(1))]);
        }
      }
    }
    mask.close?.();
    res.close?.();
    return contour.length >= 10 ? contour : null;
  } catch (err) {
    console.warn("[WebcamScanner] Silhouette extraction skipped:", err);
    return null;
  }
}

/**
 * Detect a high-contrast dark "Third Eye" center dot on the front pole of the snapped calibration sphere.
 * Returns sub-pixel dot centroid (x, y) and exact 3D ball tilt angle: tilt = asin(offset / r_px).
 */
export function detectSphereCenterDot(imageData, circle) {
  if (
    !imageData ||
    !imageData.data ||
    !(imageData.width >= 16) ||
    !(imageData.height >= 16) ||
    imageData.data.length < imageData.width * imageData.height * 4 ||
    !circle ||
    !Number.isFinite(Number(circle.cx)) ||
    !Number.isFinite(Number(circle.cy)) ||
    !Number.isFinite(Number(circle.r)) ||
    !(Number(circle.r) > 8 && Number(circle.r) < 2000)
  ) {
    return null;
  }
  const { data, width: W, height: H } = imageData;
  const cx = Number(circle.cx);
  const cy = Number(circle.cy);
  const r = Number(circle.r);
  const rSearch = Math.max(4, r * 0.56);
  const x0 = Math.max(1, Math.floor(cx - rSearch));
  const x1 = Math.min(W - 2, Math.ceil(cx + rSearch));
  const y0 = Math.max(1, Math.floor(cy - rSearch));
  const y1 = Math.min(H - 2, Math.ceil(cy + rSearch));
  const bw = x1 - x0 + 1;
  const bh = y1 - y0 + 1;
  if (bw < 6 || bh < 6) return null;

  const lum = new Float32Array(bw * bh);
  const inside = new Uint8Array(bw * bh);
  const lums = [];
  const r2Max = rSearch * rSearch;
  for (let y = y0; y <= y1; y++) {
    for (let x = x0; x <= x1; x++) {
      const k = (y - y0) * bw + (x - x0);
      const idx = (y * W + x) * 4;
      lum[k] = 0.299 * data[idx] + 0.587 * data[idx + 1] + 0.114 * data[idx + 2];
      const dx = x - cx;
      const dy = y - cy;
      if (dx * dx + dy * dy <= r2Max) {
        inside[k] = 1;
        lums.push(lum[k]);
      }
    }
  }
  if (lums.length < 16) return null;
  lums.sort((a, b) => a - b);
  const ballBright = lums[Math.floor(lums.length * 0.78)];
  const darkThresh = ballBright - Math.max(24, ballBright * 0.24);

  // Third Eye v2.1: the inked iris ring (~0.45 r) also passes the darkness threshold, so a plain weighted
  // centroid over the whole 0.56 r disc is dragged 10-19 px toward the ring on tilted balls (Blender GT).
  // Center-surround matched filter (dot radius ~0.08 r): a solid dark dot fills the inner disc while its
  // surrounding annulus stays bright; a thin ring line only crosses both, and a broad side-lit shadow darkens
  // both equally - so neither the inked ring nor shading can capture the dot.
  const dr = Math.max(1.5, 0.08 * r);
  const rOut = 2.6 * dr;
  const rIn2 = (1.7 * dr) ** 2;
  const roi = Math.ceil(rOut);
  const discO = [];
  const annO = [];
  for (let oy = -roi; oy <= roi; oy++) {
    for (let ox = -roi; ox <= roi; ox++) {
      const d2 = ox * ox + oy * oy;
      if (d2 <= dr * dr) discO.push(oy * bw + ox);
      else if (d2 >= rIn2 && d2 <= rOut * rOut) annO.push(oy * bw + ox);
    }
  }
  let best = -Infinity;
  let bx = -1;
  let by = -1;
  let bestSurround = ballBright;
  for (let y = roi; y < bh - roi; y++) {
    for (let x = roi; x < bw - roi; x++) {
      const k = y * bw + x;
      if (!inside[k]) continue;
      let sd = 0;
      for (const o of discO) sd += lum[k + o];
      let sa = 0;
      for (const o of annO) sa += lum[k + o];
      const md = sd / discO.length;
      const ma = sa / annO.length;
      const sc = ma - md;
      if (sc > best) {
        best = sc;
        bx = x;
        by = y;
        bestSurround = ma;
      }
    }
  }
  if (!(best > Math.max(12, 0.12 * bestSurround))) return { x: cx, y: cy, tiltDeg: 0.0, detected: false };

  // Sub-pixel darkness-squared centroid within ~1.6 dot radii of the peak, thresholded against its local surround
  const localThresh = bestSurround - 0.35 * best;
  const rr = Math.max(2.5, 1.6 * dr);
  let sumW = 0;
  let sumX = 0;
  let sumY = 0;
  let countDark = 0;
  for (let y = Math.max(0, Math.floor(by - rr)); y <= Math.min(bh - 1, Math.ceil(by + rr)); y++) {
    for (let x = Math.max(0, Math.floor(bx - rr)); x <= Math.min(bw - 1, Math.ceil(bx + rr)); x++) {
      if ((x - bx) ** 2 + (y - by) ** 2 > rr * rr) continue;
      const v = localThresh - lum[y * bw + x];
      if (v > 0) {
        sumW += v * v;
        sumX += v * v * (x + x0);
        sumY += v * v * (y + y0);
        countDark++;
      }
    }
  }
  if (countDark < 4 || sumW <= 1e-6) {
    return { x: cx, y: cy, tiltDeg: 0.0, detected: false };
  }
  const dotX = sumX / sumW;
  const dotY = sumY / sumW;
  const offPx = Math.hypot(dotX - cx, dotY - cy);
  const tiltDeg = (Math.asin(Math.min(0.99, offPx / Math.max(r, 1))) * 180) / Math.PI;
  return { x: dotX, y: dotY, tiltDeg, detected: true };
}

/** Solve 5x5 linear system M * x = b via Gaussian elimination with partial pivoting. */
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

/** First-order orthogonal (Sampson) pixel distance from (px, py) to a fitted ellipse. */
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

/**
 * Centered & RMS-normalized algebraic ellipse fitter with Sampson geometric-distance refinement.
 * Accepts >= 5 points as [[x, y], ...] or [{ x, y }, ...] plus optional positive weights.
 * Returns { center: { x, y }, a_maj, b_min, theta } (theta in [-pi/2, pi/2]), or null if non-elliptic.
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

/**
 * Detect the concentric 27.0-deg "Third Eye" iris U-groove ellipse on `calibration_ball_40mm_iris.stl`.
 *
 * Keeps the outer 40.00 mm sphere silhouette (`circle.cx, circle.cy, circle.r`) as the primary center
 * (never extrapolates center from `dot - iris_center`) and uses the fitted iris major semi-axis (`a_maj`)
 * and foreshortening ratio (`b_min / a_maj = cos(tilt)`) strictly for 3D tilt estimation (`tiltDeg`,
 * `rollDeg`) and redundant depth-scale cross-check (`depthScaleRatio`).
 * Degrades gracefully (`null` or `detected: false` with low confidence) on plain balls without an iris ring.
 */
export function detectSphereIrisEllipse(imageData, circle, dotResult = null) {
  if (!imageData || !circle || !(circle.r >= 10)) return null;
  const { data, width: W, height: H } = imageData;
  if (!(W >= 32) || !(H >= 32) || !data) return null;

  const sx0 = Number(circle.cx);
  const sy0 = Number(circle.cy);
  const r = Number(circle.r);
  if (!Number.isFinite(sx0) || !Number.isFinite(sy0) || !(r >= 10)) return null;

  const hasDot = !!(dotResult && dotResult.detected && Number.isFinite(dotResult.x) && Number.isFinite(dotResult.y));
  let dxDot = hasDot ? dotResult.x - sx0 : 0.0;
  let dyDot = hasDot ? dotResult.y - sy0 : 0.0;
  const dotOff = Math.hypot(dxDot, dyDot);
  if (dotOff > 0.64 * r) {
    const sc = (0.64 * r) / dotOff;
    dxDot *= sc;
    dyDot *= sc;
  }

  const sampleLum = (x, y) => {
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
  };

  const nRays = 72;
  const cosRay = new Float64Array(nRays);
  const sinRay = new Float64Array(nRays);
  for (let k = 0; k < nRays; k++) {
    const ang = (k / nRays) * Math.PI * 2.0;
    cosRay[k] = Math.cos(ang);
    sinRay[k] = Math.sin(ang);
  }

  const runAnnulusPass = (cxEst, cyEst, rMinFrac, rMaxFrac, tightCenter) => {
    const stepPx = Math.max(0.35, Math.min(0.75, r * 0.014));
    const h1 = Math.max(1.25, Math.min(4.2, 0.062 * r));
    const h2 = Math.max(1.80, Math.min(5.6, 0.096 * r));
    const padPx = h2 + stepPx;
    const rStart = Math.max(2.5, r * rMinFrac - padPx);
    const rEnd = r * rMaxFrac + padPx;
    const nSteps = Math.max(9, Math.round((rEnd - rStart) / stepPx) + 1);
    const jSearch0 = Math.max(1, Math.ceil(padPx / stepPx));
    const jSearch1 = Math.min(nSteps - 2, Math.floor((rEnd - rStart - padPx) / stepPx));
    if (jSearch1 - jSearch0 < 4) return null;

    const rawGrid = new Float32Array(nRays * nSteps);
    const validGrid = new Uint8Array(nRays * nSteps);
    const maxBallR2 = (0.85 * r) * (0.85 * r);
    const minDotR2 = hasDot ? Math.max(2.8, 0.135 * r) ** 2 : 0.0;

    for (let k = 0; k < nRays; k++) {
      const ca = cosRay[k];
      const sa = sinRay[k];
      const rowOff = k * nSteps;
      for (let j = 0; j < nSteps; j++) {
        const rr = rStart + j * stepPx;
        const px = cxEst + rr * ca;
        const py = cyEst + rr * sa;
        const dbx = px - sx0;
        const dby = py - sy0;
        if (dbx * dbx + dby * dby > maxBallR2) continue;
        if (hasDot) {
          const ddx = px - dotResult.x;
          const ddy = py - dotResult.y;
          if (ddx * ddx + ddy * ddy < minDotR2) continue;
        }
        const lum = sampleLum(px, py);
        if (lum < 0) continue;
        rawGrid[rowOff + j] = lum;
        validGrid[rowOff + j] = 1;
      }
    }

    // Tangential 3-ray smoothing suppresses uncorrelated sensor noise >2x while preserving the ring trough
    const smGrid = new Float32Array(nRays * nSteps);
    for (let k = 0; k < nRays; k++) {
      const kPrev = ((k + nRays - 1) % nRays) * nSteps;
      const kCur = k * nSteps;
      const kNext = ((k + 1) % nRays) * nSteps;
      for (let j = 0; j < nSteps; j++) {
        if (!validGrid[kCur + j]) continue;
        let wt = 0.50;
        let acc = 0.50 * rawGrid[kCur + j];
        if (validGrid[kPrev + j]) { acc += 0.25 * rawGrid[kPrev + j]; wt += 0.25; }
        if (validGrid[kNext + j]) { acc += 0.25 * rawGrid[kNext + j]; wt += 0.25; }
        smGrid[kCur + j] = acc / wt;
      }
    }

    const dj1 = Math.max(1, Math.round(h1 / stepPx));
    const dj2 = Math.max(dj1 + 1, Math.round(h2 / stepPx));
    const resp = new Float64Array(nSteps);
    const rayPeaks = new Array(nRays);
    const sectors = [[], [], [], [], [], []];
    const allPeaks = [];
    const rNominal = 0.462 * r;

    for (let k = 0; k < nRays; k++) {
      const angDeg = (k / nRays) * 360.0;
      const ca = cosRay[k];
      const sa = sinRay[k];
      const rowOff = k * nSteps;
      resp.fill(0);

      for (let j = jSearch0; j <= jSearch1; j++) {
        if (!validGrid[rowOff + j]) continue;
        const lc = smGrid[rowOff + j];
        let bestS = 0.0;
        if (j - dj1 >= 0 && j + dj1 < nSteps && validGrid[rowOff + j - dj1] && validGrid[rowOff + j + dj1]) {
          const dIn = smGrid[rowOff + j - dj1] - lc;
          const dOut = smGrid[rowOff + j + dj1] - lc;
          const minSh = Math.min(dIn, dOut);
          if (minSh >= 1.8) {
            const gate = Math.min(1.0, (minSh - 1.4) / 4.2);
            bestS = 0.5 * (dIn + dOut) * gate;
          }
        }
        if (j - dj2 >= 0 && j + dj2 < nSteps && validGrid[rowOff + j - dj2] && validGrid[rowOff + j + dj2]) {
          const dIn2 = smGrid[rowOff + j - dj2] - lc;
          const dOut2 = smGrid[rowOff + j + dj2] - lc;
          const minSh2 = Math.min(dIn2, dOut2);
          if (minSh2 >= 2.0) {
            const gate2 = Math.min(1.0, (minSh2 - 1.6) / 4.2);
            const s2 = 0.5 * (dIn2 + dOut2) * gate2;
            if (s2 > bestS) bestS = s2;
          }
        }
        resp[j] = bestS;
      }

      const peaks = [];
      for (let j = jSearch0; j <= jSearch1; j++) {
        const m = resp[j];
        if (m >= 4.2 && m >= resp[j - 1] && m >= resp[j + 1] && (m > resp[j - 1] || m > resp[j + 1])) {
          const denom = resp[j - 1] - 2.0 * m + resp[j + 1];
          let ds = 0.0;
          if (Math.abs(denom) > 1e-6) {
            ds = Math.max(-0.5, Math.min(0.5, (0.5 * (resp[j - 1] - resp[j + 1])) / denom));
          }
          const rr = rStart + (j + ds) * stepPx;
          if (rr < r * rMinFrac || rr > r * rMaxFrac) continue;
          const satScore = (m - 3.0) / ((m - 3.0) + 14.0);
          const prior = Math.max(0.45, 1.0 - 0.55 * (Math.abs(rr - rNominal) / Math.max(0.20 * r, 1.0)));
          const pk = {
            ray: k,
            angDeg,
            x: cxEst + rr * ca,
            y: cyEst + rr * sa,
            contrast: m,
            satScore,
            score: satScore * prior,
          };
          peaks.push(pk);
        }
      }
      peaks.sort((a, b) => b.score - a.score);
      const keep = peaks.slice(0, 2);
      rayPeaks[k] = keep;
      const secIdx = Math.min(5, Math.floor(angDeg / 60.0));
      for (let p = 0; p < keep.length; p++) {
        sectors[secIdx].push(keep[p]);
        allPeaks.push(keep[p]);
      }
    }

    if (allPeaks.length < 14) return null;

    const aMin = 0.36 * r;
    const aMax = 0.57 * r;
    const maxShiftEst = tightCenter ? 0.17 * r : 0.38 * r;
    const maxShiftSphere = 0.58 * r;
    const tol = Math.max(0.95, Math.min(2.4, 0.044 * r));

    const isPlausible = (cand) => {
      if (!cand) return false;
      if (cand.a_maj < aMin || cand.a_maj > aMax) return false;
      if (cand.b_min < 0.48 * cand.a_maj || cand.b_min > cand.a_maj * 1.001) return false;
      if (Math.hypot(cand.center.x - cxEst, cand.center.y - cyEst) > maxShiftEst) return false;
      if (Math.hypot(cand.center.x - sx0, cand.center.y - sy0) > maxShiftSphere) return false;
      return true;
    };

    let bestFit = null;
    let bestScore = -1;
    const evalCandidate = (cand) => {
      if (!isPlausible(cand)) return;
      let sc = 0.0;
      let cnt = 0;
      for (let k = 0; k < nRays; k++) {
        const list = rayPeaks[k];
        let bestRaySc = 0.0;
        for (let p = 0; p < list.length; p++) {
          const q = list[p];
          const err = ellipseSampsonDistPx(cand, q.x, q.y);
          if (err <= tol) {
            const rSc = (0.55 + 0.45 * q.satScore) * (1.0 - 0.35 * (err / tol));
            if (rSc > bestRaySc) bestRaySc = rSc;
          }
        }
        if (bestRaySc > 0) {
          sc += bestRaySc;
          cnt++;
        }
      }
      if (cnt < 14) return;
      if (sc > bestScore) {
        bestScore = sc;
        bestFit = cand;
      }
    };

    // 6-choose-5 sector RANSAC draws (guarantees wide angular spacing & ignores any occluded 60-deg sector)
    const secCombos = [
      [0, 1, 2, 3, 4], [0, 1, 2, 3, 5], [0, 1, 2, 4, 5],
      [0, 1, 3, 4, 5], [0, 2, 3, 4, 5], [1, 2, 3, 4, 5],
    ];
    for (const comb of secCombos) {
      const s0 = sectors[comb[0]], s1 = sectors[comb[1]], s2 = sectors[comb[2]];
      const s3 = sectors[comb[3]], s4 = sectors[comb[4]];
      if (!s0.length || !s1.length || !s2.length || !s3.length || !s4.length) continue;
      for (let t = 0; t < 14; t++) {
        const sub = [
          s0[(t * 5 + 1) % s0.length],
          s1[(t * 7 + 2) % s1.length],
          s2[(t * 11 + 3) % s2.length],
          s3[(t * 13 + 1) % s3.length],
          s4[(t * 17 + 4) % s4.length],
        ];
        evalCandidate(fitEllipseAlgebraic(sub));
      }
    }

    // Fallback strided draws across all peaks when >=2 sectors are occluded
    const nAll = allPeaks.length;
    for (let t = 0; t < 32; t++) {
      const base = (t * 19) % nAll;
      const stride = Math.max(1, Math.floor(nAll / 5) + ((t % 3) - 1));
      const sub = [
        allPeaks[base % nAll],
        allPeaks[(base + stride) % nAll],
        allPeaks[(base + 2 * stride) % nAll],
        allPeaks[(base + 3 * stride) % nAll],
        allPeaks[(base + 4 * stride) % nAll],
      ];
      evalCandidate(fitEllipseAlgebraic(sub));
    }

    if (!bestFit) return null;

    // 3-pass trimmed Tukey-weighted algebraic/Sampson refinement (Pass 3 uses MAD-adaptive tight residual gate)
    let cur = bestFit;
    let finalInliers = [];
    let adaptiveTol = Math.max(0.75, Math.min(1.85, 0.034 * r));
    for (let pass = 0; pass < 3; pass++) {
      const passTol = pass === 0 ? tol : adaptiveTol;
      const inl = [];
      const wts = [];
      const errs = [];
      for (let k = 0; k < nRays; k++) {
        const list = rayPeaks[k];
        let chosen = null;
        let bestErr = passTol;
        for (let p = 0; p < list.length; p++) {
          const q = list[p];
          const err = ellipseSampsonDistPx(cur, q.x, q.y);
          if (err <= bestErr) {
            bestErr = err;
            chosen = q;
          }
        }
        if (chosen) {
          const u = bestErr / Math.max(passTol, 1e-6);
          const tukey = u < 1.0 ? (1.0 - u * u) ** 2 : 0.05;
          inl.push(chosen);
          errs.push(bestErr);
          wts.push(Math.max(0.05, chosen.satScore * (0.30 + 0.70 * tukey)));
        }
      }
      if (inl.length < 14) break;
      const refit = fitEllipseAlgebraic(inl, wts);
      if (!isPlausible(refit)) break;
      cur = refit;
      finalInliers = inl;
      if (pass === 1 && errs.length >= 16) {
        const medE = medianOf(errs);
        adaptiveTol = Math.max(0.42, Math.min(adaptiveTol, 3.0 * Math.max(medE, 0.12)));
      }
    }

    if (finalInliers.length < 14) return null;
    return { fit: cur, inliers: finalInliers };
  };

  const cxInit = sx0 + IRIS_RING_COS_POLAR * dxDot;
  const cyInit = sy0 + IRIS_RING_COS_POLAR * dyDot;
  let res = hasDot
    ? runAnnulusPass(cxInit, cyInit, 0.34, 0.58, true)
    : runAnnulusPass(sx0, sy0, 0.26, 0.62, false);
  if (!res) return null;

  // Re-center radial rays onto the discovered iris center if tilted without a center dot (or slight offset)
  if (Math.hypot(res.fit.center.x - cxInit, res.fit.center.y - cyInit) > 0.04 * r) {
    const res2 = runAnnulusPass(res.fit.center.x, res.fit.center.y, 0.34, 0.58, true);
    if (res2 && res2.inliers.length >= res.inliers.length * 0.92) {
      res = res2;
    }
  }

  const { fit, inliers } = res;
  const inlierCount = inliers.length;

  // Wrap-safe angular span (360 - max gap)
  const sortedAng = inliers.map((q) => q.angDeg).sort((a, b) => a - b);
  let maxGap = 0.0;
  for (let i = 0; i < sortedAng.length; i++) {
    const nxt = i + 1 < sortedAng.length ? sortedAng[i + 1] : sortedAng[0] + 360.0;
    const gap = nxt - sortedAng[i];
    if (gap > maxGap) maxGap = gap;
  }
  const arcDeg = Math.max(0.0, 360.0 - maxGap);

  let sumErr2 = 0.0;
  let sumContrast = 0.0;
  for (let i = 0; i < inlierCount; i++) {
    const q = inliers[i];
    const e = ellipseSampsonDistPx(fit, q.x, q.y);
    sumErr2 += e * e;
    sumContrast += q.contrast;
  }
  const rmsPx = Math.sqrt(sumErr2 / inlierCount);
  const meanContrast = sumContrast / inlierCount;

  // Tilt magnitude strictly from foreshortening ratio b_min / a_maj = cos(tilt)
  const cosTilt = Math.max(0.0, Math.min(1.0, fit.b_min / Math.max(fit.a_maj, 1e-6)));
  const tiltDeg = (Math.acos(cosTilt) * 180.0) / Math.PI;

  // Tilt azimuth (rollDeg) along minor axis (theta + pi/2), disambiguated by pole shift vector
  let tx = -Math.sin(fit.theta);
  let ty = Math.cos(fit.theta);
  const refDx = hasDot && dotOff > 0.4 ? dxDot : (fit.center.x - sx0);
  const refDy = hasDot && dotOff > 0.4 ? dyDot : (fit.center.y - sy0);
  if (Math.hypot(refDx, refDy) > 0.35 && (tx * refDx + ty * refDy) < 0) {
    tx = -tx;
    ty = -ty;
  }
  const rollDeg = (Math.atan2(ty, tx) * 180.0) / Math.PI;

  // Redundant depth-scale cross-check comparing iris major semi-axis against outer 40.00 mm silhouette
  const fEstPx = (0.5 * Math.max(W || 1280, 320)) / Math.tan((35.0 * Math.PI) / 180.0);
  const zOverR = Math.hypot(fEstPx / Math.max(r, 2.5), 1.0);
  const expectedRatio = IRIS_RING_MID_CHORD_RATIO * (zOverR / Math.max(zOverR - 0.875 * cosTilt, 2.0));
  const depthScaleRatio = (fit.a_maj / r) / Math.max(expectedRatio, 1e-6);

  const covScore = Math.min(1.0, inlierCount / 48.0);
  const arcScore = Math.max(0.0, Math.min(1.0, (arcDeg - 120.0) / 180.0));
  const contrastScore = Math.max(0.0, Math.min(1.0, (meanContrast - 3.5) / 16.0));
  const fitScore = Math.max(0.0, 1.0 - rmsPx / Math.max(1.6, 0.04 * r));
  const scaleScore = Math.max(0.0, 1.0 - Math.abs(depthScaleRatio - 1.0) / 0.18);
  const confidence = Math.max(
    0.0,
    Math.min(1.0, covScore * (0.30 * arcScore + 0.25 * contrastScore + 0.25 * fitScore + 0.20 * scaleScore)),
  );
  const detected = inlierCount >= 24 && arcDeg >= 195.0 && scaleScore > 0.15 && confidence >= 0.45;

  return {
    detected,
    center: { x: fit.center.x, y: fit.center.y },
    a_maj: fit.a_maj,
    b_min: fit.b_min,
    theta: fit.theta,
    tiltDeg,
    rollDeg,
    confidence,
    inlierCount,
    arcDeg,
    rmsPx,
    depthScaleRatio,
    // Raw sub-pixel groove-trough samples for the joint sphere + ring + dot pose solver
    inlierPts: inliers.map((q) => [q.x, q.y]),
    inlierW: inliers.map((q) => q.satScore),
  };
}

/** Main WebcamScannerModal controller */
export class WebcamFaceScanner {
  constructor(api, { onComplete, onClose } = {}) {
    this.api = api;
    this.onComplete = onComplete;
    this.onClose = onClose;

    this.modal = document.getElementById("webcamScannerModal");
    this.video = document.getElementById("wcVideo");
    this.canvas = document.getElementById("wcCanvas");
    this.ctx = this.canvas ? this.canvas.getContext("2d") : null;
    this.offCanvas = document.createElement("canvas");
    this.offCtx = this.offCanvas.getContext("2d", { willReadFrequently: true });
    this.thumbCanvas = document.createElement("canvas");
    this.thumbCanvas.width = 320;
    this.thumbCanvas.height = 180;
    this.thumbCtx = this.thumbCanvas.getContext("2d");

    this.stream = null;
    this.landmarker = null;
    this.segmenter = null;
    this.rafId = 0;
    this.lastVideoTime = -1;
    this.imgW = 1920;
    this.imgH = 1080;
    this.preferredRes = "1080"; // "1080" (default, crisp sub-pixel burst & pupil metrology) | "720" (legacy low-CPU)
    this.unflipPreMirroredSource = false; // Optional pixel un-flip for pre-mirrored virtual/UVC camera streams
    this.deviceLabel = "";
    this.selectedDeviceId = "";
    setTimeout(() => {
      try {
        prewarmQRBasis();
      } catch (_) {}
    }, 60);

    // Wizard state: "loading" | "card_live" | "card_adjust" | "poses" | "solving"
    this.phase = "loading";
    this.latestLmPx = null;
    this.latestPose = null;
    this.latestBlend = null;
    this.lmHistory = []; // rolling 6-frame history for jitter-averaging & motion velocity

    // Guided 3-shot multi-distance card / sphere calibration data
    this.setupChoice = "sphere_dot"; // "sphere_dot" (Third Eye default) | "sphere" | "card" | "none"
    this.refMode = "sphere_dot"; // "sphere_dot" (Third Eye) | "sphere" (Ping-Pong) | "card"
    this.sphereDiameterMm = DEFAULT_SPHERE_DIAM_MM;
    this.sphereCircle = null; // { cx, cy, r, inlierFrac, arcDeg } in RAW (unmirrored) image coords
    this.sphereCircleBeforeSnap = null;
    this.dragSpherePart = null; // "center" | "edge" | null
    this.dragSphereAng = -Math.PI * 0.5;
    this.cardShots = [null, null, null];
    this.activeCardShotIdx = 0;
    this.retakeSingleShotIdx = null;
    this._lightSuggested = false;
    this._el("btnWcScreenLight")?.classList.remove("is-light-suggest");
    this._el("wcRingLightSlider")?.classList.remove("has-rec");
    this.retakeReadyAt = 0;
    this.baseCardEyeSpan = null;
    this.cardAutoArmed = false;
    this.cardAutoHoldStart = 0;
    this.cardAutoFlashUntil = 0;
    this.cardAutoFlashText = "";
    this.cardFrozenImage = null;
    this.cardCorners = null; // [[u,v] x 4] in RAW (unmirrored) image coords
    this.cardCornersBeforeSnap = null;
    this.cardLmPx = null;
    this._latchedPersonalGeo = null;
    this.cardPose = null;
    this.cardGazeMode = "auto"; // "auto" (on-screen preview gaze), "lens" (physical camera lens), or "far"
    this.confirmedGazeMode = "screen"; // Resolved "screen" | "lens" | "far" snapshotted on Step 1 confirm
    this.confirmedCardShots = []; // Compact post-confirm card shots (ZERO pixel buffers!)
    this.confirmedCardIpdSamples = []; // Inlier Far IPD values (mm) from confirmed Step 2 shots
    this._capturingCard = false;
    this._coarseJobId = 0;
    this._coarsePromise = null;
    this._coarseState = null;
    this._latchedPersonalGeo = null;
    this._frameSeq = 0;
    this._lastShotTabsHtml = "";
    this.extraCardQuads = [];
    this.dragCornerIdx = -1;
    this.dragPupilLmIdx = -1; // 468 or 473 when dragging a pupil crosshair on card_adjust
    this.skipCardMode = false;
    this.blurCardInterior = true; // Default ON: obscures printed digits/photos/barcodes while keeping edges crisp
    this.previousFits = []; // Compact ~400-byte anonymous prior fits for multi-scan averaging
    this.discardedFitsStack = []; // Local undo stack for individual scan discards in Review Panel
    this._fitsDirtySinceSolve = false;
    this.latestResult = null; // Latest solved { scan_job_id, report } waiting for user accept or add-another in review phase
    this.lastIrisSummary = null; // Optional Third Eye Iris ring tilt/confidence summary from confirmed Step 1 shots

    // Multi-pose captures keyed by target id (+ silent double-pass return-sweep keyframes)
    // Back-to-back multi-pass mode: captures 3 head-turn passes in a row off one locked Step 1 scale!
    this.posePassTarget = 3;
    this.completedPosePasses = [];
    this._passTransitionUntil = 0;
    this._passFlashText = "";
    this.capturedViews = new Map();
    this.poseHoldCounters = new Map();
    this.poseCaptureTimes = new Map();
    this.bonusReturnViews = new Map();
    this.bonusHoldCounters = new Map();

    this._bindUI();
    this._bindPrivacyGuards();
  }

  _bindPrivacyGuards() {
    // Auto-kill camera tracks immediately if the user switches tabs, minimizes, or leaves the page!
    document.addEventListener("visibilitychange", () => {
      if (document.hidden && this.stream) {
        this.close("Camera paused automatically because you switched tabs.");
      }
    });
    const hardCleanup = () => {
      this._stopCamera();
      this._wipeCanvasBuffers();
    };
    window.addEventListener("pagehide", hardCleanup);
    window.addEventListener("beforeunload", hardCleanup);
  }

  _wipeCanvasBuffers() {
    this.cardFrozenImage = null;
    if (Array.isArray(this.cardShots)) {
      for (let i = 0; i < this.cardShots.length; i++) {
        if (this.cardShots[i]) {
          this.cardShots[i].frozenImage = null;
        }
      }
    }
    for (const c of [this.canvas, this.offCanvas, this.thumbCanvas]) {
      if (!c) continue;
      try {
        const ctx = c.getContext("2d");
        if (ctx) ctx.clearRect(0, 0, c.width, c.height);
      } catch (_) {}
    }
  }

  _resetCardCalibrationState() {
    if (Array.isArray(this.cardShots)) {
      for (let i = 0; i < this.cardShots.length; i++) {
        if (this.cardShots[i]) this.cardShots[i].frozenImage = null;
        this.cardShots[i] = null;
      }
    } else {
      this.cardShots = [null, null, null];
    }
    this.activeCardShotIdx = 0;
    this.retakeSingleShotIdx = null;
    this._lightSuggested = false;
    this._el("btnWcScreenLight")?.classList.remove("is-light-suggest");
    this._el("wcRingLightSlider")?.classList.remove("has-rec");
    this.retakeReadyAt = 0;
    this.baseCardEyeSpan = null;
    this.cardAutoArmed = false;
    this.cardAutoHoldStart = 0;
    this.cardAutoFlashUntil = 0;
    this.cardAutoFlashText = "";
    this.cardFrozenImage = null;
    this.cardCorners = null;
    this.cardCornersBeforeSnap = null;
    this.sphereCircle = null;
    this.sphereCircleBeforeSnap = null;
    this.dragSpherePart = null;
    this.dragSphereAng = -Math.PI * 0.5;
    this.cardLmPx = null;
    this._latchedPersonalGeo = null;
    this.cardPose = null;
    this.confirmedCardShots = [];
    this.confirmedCardIpdSamples = [];
    this.lastIrisSummary = null;
    this.extraCardQuads = [];
    this.dragCornerIdx = -1;
    this.dragPupilLmIdx = -1;
    this._lastShotTabsHtml = "";
    this._el("btnWcUndoSnap")?.classList.add("hidden");
  }

  _resetCoarseState() {
    this._coarseJobId++;
    this._coarsePromise = null;
    this._coarseState = null;
    this._latchedPersonalGeo = null;
  }

  _resetPoseState(clearCompletedPasses = true) {
    this.capturedViews.clear();
    this.poseHoldCounters.clear();
    this.poseCaptureTimes.clear();
    this.bonusReturnViews.clear();
    this.bonusHoldCounters.clear();
    if (clearCompletedPasses) {
      this.completedPosePasses = [];
      this._passTransitionUntil = 0;
      this._passFlashText = "";
      this._resetCoarseState();
    }
  }

  _el(id) {
    return document.getElementById(id);
  }

  _isPoseUnlocked(poseId) {
    if (poseId === "pitch_up") {
      return HORIZONTAL_POSE_IDS.every((id) => this.capturedViews.has(id));
    }
    if (poseId === "pitch_down") {
      return HORIZONTAL_POSE_IDS.every((id) => this.capturedViews.has(id)) && this.capturedViews.has("pitch_up");
    }
    return true;
  }

  _resolveEffectiveGazeMode() {
    if (this.cardGazeMode === "screen") {
      return { mode: "screen", isAuto: false, reason: "manual" };
    }
    if (this.cardGazeMode === "lens") {
      return { mode: "lens", isAuto: false, reason: "manual" };
    }
    if (this.cardGazeMode === "far") {
      return { mode: "far", isAuto: false, reason: "manual" };
    }
    // Live UI instructs users to look at their eyes / Third Eye dot on the on-screen preview feed:
    // uses Gullstrand #1 monitor-preview slant vergence + Angle Kappa visual-axis conversion.
    return { mode: "screen", isAuto: true, reason: "screen_preview" };
  }

  _inferBaseCardEyeSpan() {
    if (this.baseCardEyeSpan && this.baseCardEyeSpan > 20) return this.baseCardEyeSpan;
    const spanOf = (s) => (s?.lmPx ? Math.hypot(s.lmPx[263][0] - s.lmPx[33][0], s.lmPx[263][1] - s.lmPx[33][1]) : 0);
    if (this.cardShots[0]) {
      const sp = spanOf(this.cardShots[0]);
      if (sp > 20) return sp;
    }
    if (this.cardShots[1]) {
      const sp = spanOf(this.cardShots[1]);
      if (sp > 20) return sp / CARD_SHOT_TARGETS[1].scale;
    }
    if (this.cardShots[2]) {
      const sp = spanOf(this.cardShots[2]);
      if (sp > 20) return sp / CARD_SHOT_TARGETS[2].scale;
    }
    return null;
  }

  _evaluateShotDistance(shotIdx, eyeSpan) {
    const base = this._inferBaseCardEyeSpan();
    if (!base) {
      const isCompact = IS_IOS_OR_MOBILE || window.innerWidth <= 720 || this.imgW < this.imgH;
      const ovalRx = Math.min(this.imgW * (isCompact ? 0.24 : 0.26), this.imgH * 0.24);
      const ratio = eyeSpan / Math.max(ovalRx, 80);
      const b = { minR: 0.78, maxR: 1.24, idealR: 1.01 };
      if (ratio < b.minR) {
        return { hasGauge: true, status: "too_far", ratio, ...b, cue: "TOO FAR · LEAN CLOSER →" };
      }
      if (ratio > b.maxR) {
        return { hasGauge: true, status: "too_close", ratio, ...b, cue: "TOO CLOSE · LEAN BACK ←" };
      }
      return { hasGauge: true, status: "ok", ratio, ...b, cue: "✓ GREAT DISTANCE" };
    }
    const bands = [
      { minR: 0.88, maxR: 1.12, idealR: 1.00 },    // Shot #1 (Normal)
      { minR: 1.025, maxR: 1.125, idealR: 1.075 }, // Shot #2 (Gentle ~3-4 cm closer, symmetric around center)
      { minR: 0.875, maxR: 0.975, idealR: 0.925 }, // Shot #3 (Gentle ~3-4 cm back, symmetric around center)
    ];
    const b = bands[shotIdx] || bands[0];
    const ratio = eyeSpan / base;
    if (ratio < b.minR) {
      return { hasGauge: true, status: "too_far", ratio, ...b, cue: "TOO FAR · LEAN CLOSER →" };
    }
    if (ratio > b.maxR) {
      return { hasGauge: true, status: "too_close", ratio, ...b, cue: "TOO CLOSE · LEAN BACK ←" };
    }
    return { hasGauge: true, status: "ok", ratio, ...b, cue: "✓ RIGHT THERE · HOLD STEADY" };
  }

  _drawDistanceGauge(ctx, cx, y, barW, distInfo, fontPx) {
    const barH = 12;
    const x0 = cx - barW * 0.5;
    // Always center the green target band in the middle of the gauge so lean-in/out never crowds the edges
    const centerR = 0.5 * (distInfo.minR + distInfo.maxR);
    const bandW = Math.max(0.06, distInfo.maxR - distInfo.minR);
    const halfSpan = Math.max(0.18, bandW * 1.45);
    const rMinVis = centerR - halfSpan;
    const rMaxVis = centerR + halfSpan;
    const toX = (r) => x0 + Math.max(0, Math.min(1, (r - rMinVis) / (rMaxVis - rMinVis))) * barW;

    ctx.save();
    ctx.fillStyle = "rgba(6, 12, 20, 0.84)";
    ctx.strokeStyle = "rgba(148, 163, 184, 0.35)";
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(x0, y - barH * 0.5, barW, barH, 6);
    else ctx.rect(x0, y - barH * 0.5, barW, barH);
    ctx.fill();
    ctx.stroke();

    const zx0 = toX(distInfo.minR);
    const zx1 = toX(distInfo.maxR);
    const inZone = distInfo.status === "ok";
    ctx.fillStyle = inZone ? "rgba(0, 240, 185, 0.50)" : "rgba(0, 220, 175, 0.24)";
    ctx.strokeStyle = inZone ? "#00f5c4" : "rgba(0, 229, 192, 0.65)";
    ctx.lineWidth = inZone ? 2.0 : 1.2;
    ctx.beginPath();
    if (ctx.roundRect) ctx.roundRect(zx0, y - barH * 0.5 + 1, Math.max(6, zx1 - zx0), barH - 2, 4);
    else ctx.rect(zx0, y - barH * 0.5 + 1, Math.max(6, zx1 - zx0), barH - 2);
    ctx.fill();
    ctx.stroke();

    const lblPx = Math.max(9, Math.round(fontPx * 0.72));
    ctx.font = `700 ${lblPx}px system-ui, -apple-system, sans-serif`;
    ctx.textBaseline = "middle";
    ctx.fillStyle = distInfo.status === "too_far" ? "#ffd166" : "rgba(203, 213, 225, 0.80)";
    ctx.textAlign = "right";
    ctx.fillText("BACK", x0 - 7, y);
    ctx.fillStyle = distInfo.status === "too_close" ? "#ffd166" : "rgba(203, 213, 225, 0.80)";
    ctx.textAlign = "left";
    ctx.fillText("CLOSER", x0 + barW + 7, y);

    const px = toX(distInfo.ratio);
    ctx.beginPath();
    ctx.arc(px, y, 7.5, 0, Math.PI * 2);
    ctx.fillStyle = inZone ? "#00f5c4" : "#ffd166";
    ctx.shadowColor = inZone ? "#00f5c4" : "#ffd166";
    ctx.shadowBlur = 8;
    ctx.fill();
    ctx.lineWidth = 2.0;
    ctx.strokeStyle = "#06101a";
    ctx.stroke();
    ctx.restore();
  }

  _evaluateShotMetrics(shot, gazeOverride = null) {
    if (!shot) return null;
    const effGaze = gazeOverride || this._resolveEffectiveGazeMode().mode;
    if ((shot.refType === "sphere" || shot.refType === "sphere_dot") && shot.sphereCircle) {
      return evaluateSphereMetrics(
        shot.sphereCircle,
        shot.sphereDiameterMm || this.sphereDiameterMm,
        shot.lmPx,
        this.imgW,
        this.imgH,
        shot.pose,
        effGaze,
        shot.ballPose || null,
        this.deviceLabel,
        this._latchedPersonalGeo,
      );
    }
    if (shot.corners) {
      return evaluateCardQuadMetrics(
        shot.corners,
        shot.lmPx,
        this.imgW,
        shot.pose,
        effGaze,
        this.imgH,
        this.deviceLabel,
        this._latchedPersonalGeo,
      );
    }
    return null;
  }

  /**
   * Third Eye v2.3 ball measurement (physically-modeled QR-NNLS rim edges -> exact perspective cone -> dot axis).
   * Uses the device-matched `(f, k1)` prior and integer `[0, W-1]` `ImageData` principal point `0.5 * (w - 1)`.
   */
  _measureBallPose(img, circle, dot, lmPx = null) {
    const diam = Number(this.sphereDiameterMm) || DEFAULT_SPHERE_DIAM_MM;
    if (!img || !circle || diam < 36.0 || diam > 44.0) return null;
    try {
      const w = this.imgW || 1280;
      const h = this.imgH || 720;
      const prior = lookupWebcamPrior(this.deviceLabel, w, h);
      const cIntr = this._latchedPersonalGeo?.camIntrinsics;
      const fEst = cIntr && cIntr.f > 50 ? cIntr.f : prior.fPxPrior;
      const k1Est = cIntr && Number.isFinite(cIntr.k1) ? cIntr.k1 : prior.k1Prior;
      const manualShift = circle.manual ? -0.5 : 0.0;
      const circleIdx = circle.manual
        ? { ...circle, cx: circle.cx + manualShift, cy: circle.cy + manualShift }
        : circle;
      const useDot = this._isSphereMode() && dot && dot.detected ? dot : null;
      const scale = diam / 40.0;
      const isPrintedTool = this._isThirdEyeMode();
      const opts = {
        R: 0.5 * diam,
        geom: isPrintedTool
          ? { R: 0.5 * diam, baseOffset: 20.0 * scale, dotR: 19.8 * scale, ringRho: 8.96 * scale, ringD: 17.58 * scale }
          : { R: 0.5 * diam, baseOffset: 0.5 * diam, dotR: 0.5 * diam },
        dotDetector: this._isSphereMode() ? detectSphereCenterDot : null,
      };
      if (!circle.manual && lmPx && lmPx[263] && lmPx[33] && lmPx[334] && lmPx[105]) {
        const eyeSpan = Math.max(Math.hypot(lmPx[263][0] - lmPx[33][0], lmPx[263][1] - lmPx[33][1]), 40);
        const estR = 0.5 * eyeSpan * (diam / 81.0);
        const midX = 0.5 * (lmPx[263][0] + lmPx[33][0]) - 0.5;
        const browY = Math.min(lmPx[334][1], lmPx[105][1]) - 0.5;
        opts.expectedR = estR;
        opts.expectedCenter = [midX, Math.max(estR + 8.0, browY - estR * 0.65)];
      }
      return measureThirdEyeBall(
        img,
        circleIdx,
        useDot,
        { f: fEst, cx: 0.5 * (w - 1), cy: 0.5 * (h - 1), k1: k1Est },
        opts,
      );
    } catch (_) {
      return null;
    }
  }

  _isSphereMode() {
    return this.refMode === "sphere" || this.refMode === "sphere_dot";
  }

  _isThirdEyeMode() {
    return this.refMode === "sphere_dot";
  }

  _updateActiveRefBadge() {
    const badge = this._el("wcActiveRefBadge");
    if (!badge) return;
    if (this.setupChoice === "none") {
      badge.textContent = "No Reference (Iris / Known IPD)";
    } else if (this.refMode === "sphere_dot") {
      const dLbl = Math.abs(this.sphereDiameterMm - Math.round(this.sphereDiameterMm)) > 0.005
        ? this.sphereDiameterMm.toFixed(2)
        : String(Math.round(this.sphereDiameterMm));
      badge.textContent = `Third Eye Tool • ${dLbl} mm`;
    } else if (this.refMode === "sphere") {
      const dLbl = Math.abs(this.sphereDiameterMm - Math.round(this.sphereDiameterMm)) > 0.005
        ? this.sphereDiameterMm.toFixed(2)
        : String(Math.round(this.sphereDiameterMm));
      badge.textContent = `Ping-Pong Ball • ${dLbl} mm`;
    } else {
      badge.textContent = "Gift / Library Card";
    }
  }

  _setSetupChoice(choice) {
    const prevChoice = this.setupChoice;
    const next = ["sphere_dot", "sphere", "card", "none"].includes(choice) ? choice : "sphere_dot";
    this.setupChoice = next;
    this.modal?.querySelectorAll(".wc-setup-card[data-wc-setup]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.wcSetup === next);
    });
    const showGuide = next === "sphere_dot" || next === "sphere" || next === "card";
    this._el("wcSphereGuideWrap")?.classList.toggle("hidden", !showGuide);
    this._el("btnWcDownloadIrisBall")?.classList.toggle("hidden", next !== "sphere_dot");
    this._el("wcNoRefIcon")?.classList.toggle("hidden", next !== "none");
    this._el("wcKnownIpdWrap")?.classList.toggle("hidden", next !== "none");
    this._el("wcCardSetupNote")?.classList.add("hidden");
    this._el("wcNoRefNote")?.classList.toggle("hidden", next !== "none");

    if (next === "sphere_dot") {
      const diamEl = this._el("wcSphereDiamMm");
      const curIn = diamEl ? parseFloat(diamEl.value) : NaN;
      const keepCustom = prevChoice === "sphere_dot" && Number.isFinite(curIn) && curIn >= 36.0 && curIn <= 44.0;
      this.sphereDiameterMm = keepCustom ? curIn : 40.0;
      const presetEl = this._el("wcSpherePreset");
      if (presetEl) presetEl.value = Math.abs(this.sphereDiameterMm - 40.0) < 0.005 ? "40.0" : "custom";
      if (diamEl) diamEl.value = this.sphereDiameterMm.toFixed(2);
      this._setRefMode("sphere_dot", { resetShots: false });
    } else if (next === "sphere") {
      this.sphereDiameterMm = 40.2;
      const presetEl = this._el("wcSpherePreset");
      const diamEl = this._el("wcSphereDiamMm");
      if (presetEl) presetEl.value = "40.2";
      if (diamEl) diamEl.value = "40.20";
      this._setRefMode("sphere", { resetShots: false });
    } else if (next === "card") {
      this._setRefMode("card", { resetShots: false });
    }
    this._updateActiveRefBadge();
    this._syncWebcamAssetUrls();
  }

  _setRefMode(mode, { resetShots = true } = {}) {
    const nextMode = mode === "sphere" || mode === "sphere_dot" ? mode : "card";
    const changed = nextMode !== this.refMode;
    this.refMode = nextMode;
    const isSph = this._isSphereMode();
    const isDot = this._isThirdEyeMode();

    this.modal?.querySelectorAll(".wc-ref-btn[data-wc-ref]").forEach((btn) => {
      btn.classList.toggle("active", btn.dataset.wcRef === this.refMode);
    });
    this._el("wcSphereOpts")?.classList.toggle("hidden", !isSph);

    const step1Pill = this._el("wcStep1Pill");
    if (step1Pill) step1Pill.textContent = "2. Scale";

    const liveHint = this._el("wcCardLiveHint");
    if (liveHint) {
      liveHint.innerHTML = isDot
        ? `<b>Step 2 - Third Eye Sphere (Ball + Center Dot):</b> Mark a small dark dot on the front center of our 40 mm ball, press the <b>flat back base</b> against your forehead (<b>hold by top tab only</b>), and <b>stare at the Third Eye dot on screen</b>. Click <b>Start 3-Shot Capture</b> (or press <b>Space</b>).`
        : isSph
          ? `<b>Step 2 - Zero-Tilt Sphere Scale:</b> Remove glasses &amp; pull hair off your forehead. Press the <b>flat back base</b> of our 40 mm printed ball directly against your forehead (<b>hold by top tab only</b>), <b>stare right at the ball on screen</b>, and click <b>Start 3-Shot Capture</b> (or press <b>Space</b>).`
          : `<b>Step 2 - 3-Shot Metric Scale:</b> Remove glasses &amp; pull hair off your forehead. Hold any standard card (<b>gift/library card</b> - <code>85.6 × 54.0 mm</code>) <b>by its top edge</b> flat against your forehead, <b>look naturally at the screen or webcam</b>, and click <b>Start 3-Shot Capture</b> (or press <b>Space</b>) when ready. Shots 2 (<b>Closer</b>) and 3 (<b>Back</b>) will auto-capture once you lean into the green distance zone and hold steady.`;
    }

    const adjHint = this._el("wcCardAdjustHint");
    if (adjHint) {
      adjHint.innerHTML = isDot
        ? `<b>Verify 3-Shot Third Eye Lock:</b> Inspect the cyan sphere circle, magenta Third Eye center dot (tilt check), &amp; amber pupil crosshairs across all 3 shots.`
        : isSph
          ? `<b>Verify 3-Shot Sphere IPD Lock:</b> Click any shot tab below to inspect its cyan sphere circle &amp; amber pupil crosshairs (drag the center, circle rim, or pupil dot with the zoom loupe to fine-tune).`
          : `<b>Verify 3-Shot IPD Lock:</b> Click any shot tab below to inspect its cyan card outline &amp; amber pupil crosshairs (drag any corner or pupil dot with the zoom loupe to fine-tune).`;
    }

    const snapBtn = this._el("btnWcSnapEdges");
    if (snapBtn) {
      snapBtn.textContent = isSph ? "🧲 Snap Circle" : "🧲 Snap Edges";
      snapBtn.title = isSph
        ? "Automatically snap the cyan circle onto the sphere's upper silhouette to sub-pixel precision"
        : "Automatically snap the 4 straight card edges on this shot to sub-pixel precision";
    }

    const blurBtn = this._el("btnWcToggleCardBlur");
    if (blurBtn) blurBtn.classList.toggle("hidden", isSph);

    const posesHint = this._el("wcPanelPoses")?.querySelector(".wc-hint");
    if (posesHint) {
      posesHint.innerHTML = isSph
        ? `<b>Step 2 - Multi-Angle Capture:</b> Set the ball aside, relax your face (<b>neutral expression</b>), and follow the glowing arrows: slowly turn straight left, straight right, then tilt up and down.`
        : `<b>Step 2 - Multi-Angle Capture:</b> Remove the card, relax your face (<b>neutral expression</b>), and follow the glowing arrows: slowly turn straight left, straight right, then tilt up and down.`;
    }

    if (resetShots && changed) {
      this._resetCardCalibrationState();
      if (this.phase === "card_live") {
        this._renderCardStepPips();
      }
    }
  }

  _syncWebcamAssetUrls() {
    if (!this.api?.webcamAssetUrl) return;
    const dlIrisBall = this._el("btnWcDownloadIrisBall");
    if (dlIrisBall) {
      dlIrisBall.href = this.api.webcamAssetUrl("calibration_ball_40mm_iris.stl");
    }
    const guideImg = this._el("wcSphereGuideImg");
    if (guideImg) {
      const alt = !!this.altGuidesEnabled;
      const fn = this.setupChoice === "sphere"
        ? (alt ? "ping_pong_guide_alt.png" : "ping_pong_guide.png")
        : (this.setupChoice === "card"
            ? (alt ? "card_guide_alt.png" : "card_guide.png")
            : (alt ? "third_eye_guide_alt.png" : "third_eye_guide.png"));
      const nextSrc = this.api.webcamAssetUrl(fn) + "?v=5";
      if (guideImg.getAttribute("src") !== nextSrc) guideImg.src = nextSrc;
    }
  }

  _bindUI() {
    if (!this.modal) return;
    this._el("btnWcClose")?.addEventListener("click", () => this.close());
    const lockSecret = this._el("wcPrivacyGlyph");
    if (lockSecret) {
      const toggleAltGuides = () => {
        this.altGuidesEnabled = !this.altGuidesEnabled;
        lockSecret.textContent = this.altGuidesEnabled ? "🔓" : "🔒";
        this._syncWebcamAssetUrls();
        if (this.altGuidesEnabled) window.__tevrsEggHunter?.recordFound("lock_guides");
        window.__tevrsEggHunter?.refresh();
      };
      window.__tevrsEggHunter?.register("lock_guides", toggleAltGuides, () => !!this.altGuidesEnabled);
      lockSecret.addEventListener("click", toggleAltGuides);
      lockSecret.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          toggleAltGuides();
        }
      });
    }
    this._syncWebcamAssetUrls();
    this.modal.querySelectorAll(".wc-setup-card[data-wc-setup]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (this._capturingCard) return;
        this._setSetupChoice(btn.dataset.wcSetup);
      });
    });
    this._el("wcVerifyAdjustDrawer")?.querySelector("summary")?.addEventListener("click", () => {
      this._verifyDrawerTouched = true;
    });
    document.addEventListener("click", (ev) => {
      const pop = this._el("wcSettingsPop");
      if (pop && pop.open && !pop.contains(ev.target)) pop.open = false;
      const vPop = this._el("wcVerifyAdjustDrawer");
      if (vPop && vPop.open && !vPop.contains(ev.target)) vPop.open = false;
    });
    this._el("btnWcContinueToScanner")?.addEventListener("click", () => this._continueFromSetup());
    this._el("btnWcBackToSetup")?.addEventListener("click", () => {
      if (this._capturingCard) return;
      if (this.rafId) {
        cancelAnimationFrame(this.rafId);
        this.rafId = 0;
      }
      this._stopCamera();
      this._wipeCanvasBuffers();
      this._resetCardCalibrationState();
      this._setPhase("setup");
    });
    const veilChk = this._el("optWcBgVeil");
    this.bgVeilEnabled = veilChk ? !!veilChk.checked : true;
    veilChk?.addEventListener("change", () => {
      this.bgVeilEnabled = !!veilChk.checked;
    });
    this.ringLightEnabled = false;
    this.ringLightLevel = 75;
    this.mirrorPreview = true;
    this._activeVideoTrack = null;
    this._hwExpKey = null;
    const lightBtn = this._el("btnWcScreenLight");
    if (lightBtn) {
      let holdTimer = null;
      let draggingLight = false;
      let dragGhost = null;
      let suppressNextClick = false;
      const cleanupLightDrag = (resetTree = true) => {
        if (holdTimer) { clearTimeout(holdTimer); holdTimer = null; }
        draggingLight = false;
        if (dragGhost) { dragGhost.remove(); dragGhost = null; }
        const treeEl = this._el("wcRingTreeMark");
        if (resetTree && treeEl) {
          treeEl.style.opacity = "";
          treeEl.style.filter = "";
        }
        window.removeEventListener("pointermove", onDragMove);
        window.removeEventListener("pointerup", onDragUp);
        window.removeEventListener("pointercancel", onDragUp);
      };
      const updateTreeProximity = (clientX, clientY) => {
        const treeEl = this._el("wcRingTreeMark");
        if (!treeEl) return Infinity;
        const r = treeEl.getBoundingClientRect();
        const tx = r.left + r.width * 0.5;
        const ty = r.top + r.height * 0.5;
        const dist = Math.hypot(clientX - tx, clientY - ty);
        const maxD = Math.max(300, Math.hypot(window.innerWidth * 0.55, window.innerHeight * 0.55));
        const prox = Math.max(0, Math.min(1, 1 - dist / maxD));
        const op = 0.10 + Math.pow(prox, 1.35) * 0.90;
        treeEl.style.opacity = op.toFixed(3);
        treeEl.style.filter = prox > 0.72 ? `drop-shadow(0 0 ${Math.round(prox * 14)}px rgba(250, 204, 21, 0.85))` : "";
        return dist;
      };
      const onDragMove = (ev) => {
        if (!draggingLight || !dragGhost) return;
        dragGhost.style.left = `${ev.clientX}px`;
        dragGhost.style.top = `${ev.clientY}px`;
        updateTreeProximity(ev.clientX, ev.clientY);
      };
      const onDragUp = (ev) => {
        if (!draggingLight) {
          cleanupLightDrag(true);
          return;
        }
        const dist = updateTreeProximity(ev.clientX, ev.clientY);
        if (dist <= 64) {
          cleanupLightDrag(false);
          const treeEl = this._el("wcRingTreeMark");
          if (treeEl) treeEl.style.opacity = "0";
          // Trigger immediately inside pointerup so AudioContext has a valid user gesture!
          if (typeof window.__tevrsTriggerChristmas === "function") {
            window.__tevrsTriggerChristmas();
          }
          setTimeout(() => {
            if (treeEl) { treeEl.style.opacity = ""; treeEl.style.filter = ""; }
            this.close();
          }, 560);
        } else {
          cleanupLightDrag(true);
        }
      };
      lightBtn.addEventListener("pointerdown", (ev) => {
        if (!this.ringLightEnabled) return;
        const sx = ev.clientX;
        const sy = ev.clientY;
        holdTimer = setTimeout(() => {
          draggingLight = true;
          suppressNextClick = true;
          dragGhost = document.createElement("div");
          dragGhost.className = "wc-light-drag-ghost";
          dragGhost.innerHTML = lightBtn.innerHTML;
          dragGhost.style.left = `${sx}px`;
          dragGhost.style.top = `${sy}px`;
          document.body.appendChild(dragGhost);
          updateTreeProximity(sx, sy);
        }, 380);
        window.addEventListener("pointermove", onDragMove);
        window.addEventListener("pointerup", onDragUp);
        window.addEventListener("pointercancel", onDragUp);
      });
      lightBtn.addEventListener("click", () => {
        if (suppressNextClick) {
          suppressNextClick = false;
          return;
        }
        this._setRingLight(!this.ringLightEnabled);
      });
    }
    this._el("wcRingLightSlider")?.addEventListener("input", (ev) => {
      this.ringLightLevel = Math.max(20, Math.min(100, Number(ev.target.value) || 75));
      this._applyRingLightStyle();
    });
    const mirrorChk = this._el("optWcMirror");
    if (mirrorChk) {
      this.mirrorPreview = !!mirrorChk.checked;
      mirrorChk.addEventListener("change", () => {
        this.mirrorPreview = !!mirrorChk.checked;
        this._syncVideoMirrorCss();
        if (this.phase === "card_adjust") this._drawFrozenCardAdjust();
      });
    }
    const srcMirrorChk = this._el("optWcSourceMirrored");
    if (srcMirrorChk) {
      this.unflipPreMirroredSource = !!srcMirrorChk.checked;
      srcMirrorChk.addEventListener("change", () => {
        this.unflipPreMirroredSource = !!srcMirrorChk.checked;
        this._syncVideoMirrorCss();
        if (this.phase === "card_live" || this.phase === "card_adjust") {
          this._resetCardCalibrationState();
          this._setPhase("card_live");
        }
      });
    }
    this._el("wcCamExposureSlider")?.addEventListener("input", async (ev) => {
      const tr = this._activeVideoTrack;
      if (!tr || !this._hwExpKey) return;
      const val = Number(ev.target.value);
      const valEl = this._el("wcCamExposureVal");
      if (valEl) valEl.textContent = Number.isFinite(val) ? (Math.abs(val) < 10 ? val.toFixed(1) : String(Math.round(val))) : "";
      try {
        await tr.applyConstraints({ advanced: [{ [this._hwExpKey]: val }] });
      } catch (_) {}
    });
    this._el("optWcFocusLock")?.addEventListener("change", async (ev) => {
      const tr = this._activeVideoTrack;
      if (!tr) return;
      const locked = !!ev.target.checked;
      const fSlider = this._el("wcCamFocusSlider");
      if (fSlider && this._hasFocusDist) fSlider.classList.toggle("hidden", !locked);
      try {
        const c = { focusMode: locked ? "manual" : "continuous" };
        if (locked && this._hasFocusDist && fSlider) c.focusDistance = Number(fSlider.value);
        await tr.applyConstraints({ advanced: [c] });
      } catch (_) {}
    });
    this._el("wcCamFocusSlider")?.addEventListener("input", async (ev) => {
      const tr = this._activeVideoTrack;
      if (!tr || !this._hasFocusDist) return;
      try {
        await tr.applyConstraints({ advanced: [{ focusMode: "manual", focusDistance: Number(ev.target.value) }] });
      } catch (_) {}
    });
    this._el("wcCamZoomSlider")?.addEventListener("input", async (ev) => {
      const tr = this._activeVideoTrack;
      if (!tr) return;
      const val = Number(ev.target.value);
      const valEl = this._el("wcCamZoomVal");
      if (valEl) valEl.textContent = `${val.toFixed(1)}×`;
      try {
        await tr.applyConstraints({ advanced: [{ zoom: val }] });
      } catch (_) {}
    });
    this.modal.querySelectorAll(".wc-ref-btn[data-wc-ref]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (this._capturingCard) return;
        this._setRefMode(btn.dataset.wcRef, { resetShots: true });
      });
    });
    this._el("wcSpherePreset")?.addEventListener("change", (e) => {
      const val = e.target.value;
      const inp = this._el("wcSphereDiamMm");
      if (val === "custom") {
        inp?.focus();
        inp?.select?.();
        return;
      }
      const d = parseFloat(val);
      if (Number.isFinite(d) && d >= 15 && d <= 80) {
        this.sphereDiameterMm = d;
        if (inp) inp.value = d.toFixed(2);
        for (const s of this.cardShots) {
          if (s && (s.refType === "sphere" || s.refType === "sphere_dot")) s.sphereDiameterMm = d;
        }
        if (this.phase === "card_adjust") this._drawFrozenCardAdjust();
      }
    });
    this._el("wcSphereDiamMm")?.addEventListener("input", (e) => {
      const d = parseFloat(e.target.value);
      if (!Number.isFinite(d) || d < 15 || d > 80) return;
      this.sphereDiameterMm = d;
      const presetEl = this._el("wcSpherePreset");
      if (presetEl) {
        const known = ["40.0", "40.2", "42.67"];
        const hit = known.find((k) => Math.abs(parseFloat(k) - d) < 0.005);
        presetEl.value = hit || "custom";
      }
      for (const s of this.cardShots) {
        if (s && (s.refType === "sphere" || s.refType === "sphere_dot")) s.sphereDiameterMm = d;
      }
      if (this.phase === "card_adjust") this._drawFrozenCardAdjust();
      this._updateActiveRefBadge();
    });
    this._setSetupChoice(this.setupChoice);
    this._el("wcCameraSelect")?.addEventListener("change", (e) => {
      this.selectedDeviceId = e.target.value || "";
      if (this.phase === "card_live" || this.phase === "card_adjust") {
        this._resetCardCalibrationState();
        this._setPhase("card_live");
      }
      this._startCamera(this.selectedDeviceId);
    });
    this.modal?.querySelectorAll(".wc-res-btn[data-wc-res]").forEach((btn) => {
      btn.addEventListener("click", () => {
        if (this._capturingCard) return;
        const res = btn.dataset.wcRes === "1080" ? "1080" : "720";
        if (res === this.preferredRes) return;
        this.preferredRes = res;
        this.modal?.querySelectorAll(".wc-res-btn[data-wc-res]").forEach((b) => {
          b.classList.toggle("active", b.dataset.wcRes === this.preferredRes);
        });
        this._smoothFx = null;
        this._smoothPupils = null;
        if (this.phase === "card_live" || this.phase === "card_adjust") {
          this._resetCardCalibrationState();
          this._setPhase("card_live");
        }
        this._startCamera(this.selectedDeviceId);
      });
    });
    this._syncModelToggleUI();

    this._el("btnWcCaptureCard")?.addEventListener("click", () => this._captureCardFrame(false));
    document.addEventListener("keydown", (ev) => {
      if (ev.code !== "Space") return;
      if (!this.modal?.classList.contains("show") || this.phase !== "card_live" || this._capturingCard) return;
      const tag = (ev.target && ev.target.tagName) || "";
      if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || tag === "BUTTON" || tag === "A") return;
      if (this.latestLmPx) {
        ev.preventDefault();
        this._captureCardFrame(false);
      }
    });
    this._el("btnWcSkipCard")?.addEventListener("click", () => this._skipCardAndStartPoses());
    this._el("btnWcLiveResetShots")?.addEventListener("click", () => {
      if (this._capturingCard) return;
      this._resetCardCalibrationState();
      this._renderCardStepPips();
      const isSph = this._isSphereMode();
      this._setStatus(
        isSph
          ? "Shots cleared. Hold calibration ball flat-base-in (tab up) & click Start 3-Shot Capture when ready."
          : "Shots cleared. Hold card flat on forehead & click Start 3-Shot Capture when ready.",
      );
    });

    // Unified 3-shot review tabs (delegated click handler)
    this._el("wcShotTabs")?.addEventListener("click", (ev) => {
      const btn = ev.target?.closest?.(".wc-shot-tab");
      if (!btn) return;
      const idx = parseInt(btn.dataset.shotIdx, 10);
      if (!Number.isFinite(idx) || idx < 0 || idx >= CARD_SHOT_TARGETS.length) return;
      if (!this.cardShots[idx]) return;
      this.dragCornerIdx = -1;
      this.dragSpherePart = null;
      this.dragPupilLmIdx = -1;
      this._syncActiveCardShotToFields(idx);
      this._updateRetakeButtonLabel();
      this._drawFrozenCardAdjust();
    });

    // Retake ONLY the currently active shot -> returns straight to card_adjust once recaptured
    this._el("btnWcCardRetake")?.addEventListener("click", () => {
      const idx = this.activeCardShotIdx;
      if (this.cardShots[idx]) {
        this.cardShots[idx].frozenImage = null;
        this.cardShots[idx] = null;
      }
      this.retakeSingleShotIdx = idx;
      this.retakeReadyAt = performance.now() + 1350;
      this.cardFrozenImage = null;
      this.cardCorners = null;
      this.cardCornersBeforeSnap = null;
      this.sphereCircle = null;
      this.sphereCircleBeforeSnap = null;
      this.dragSpherePart = null;
      this.cardLmPx = null;
    this._latchedPersonalGeo = null;
      this.cardPose = null;
      this.cardAutoArmed = true;
      this.cardAutoHoldStart = 0;
      this.cardAutoFlashUntil = 0;
      this.cardAutoFlashText = "";
      this.dragCornerIdx = -1;
      this.dragPupilLmIdx = -1;
      if (idx === 0) {
        this.baseCardEyeSpan = null;
      } else if (!this.baseCardEyeSpan && this.cardShots[0]?.lmPx) {
        const s0Lm = this.cardShots[0].lmPx;
        this.baseCardEyeSpan = Math.hypot(s0Lm[263][0] - s0Lm[33][0], s0Lm[263][1] - s0Lm[33][1]);
      }
      this._el("btnWcUndoSnap")?.classList.add("hidden");
      this._setPhase("card_live");
    });

    // Restart all 3 shots from Shot 1/3
    this._el("btnWcCardRetakeAll")?.addEventListener("click", () => {
      this._resetCardCalibrationState();
      this._setPhase("card_live");
    });

    this._el("btnWcSnapEdges")?.addEventListener("click", () => this._snapCardEdgesNow());
    this._el("btnWcToggleCardBlur")?.addEventListener("click", () => {
      this.blurCardInterior = !this.blurCardInterior;
      this._syncCardBlurButton();
      this._drawFrozenCardAdjust();
    });
    this._el("btnWcToggleGazeMode")?.addEventListener("click", () => {
      // Cycle: auto -> lens (Screen/Lens Near) -> far (Parallel) -> auto
      this.cardGazeMode = this.cardGazeMode === "auto" ? "lens" : (this.cardGazeMode === "lens" ? "far" : "auto");
      this._syncGazeModeButton();
      this._drawFrozenCardAdjust();
    });
    this._el("btnWcUndoSnap")?.addEventListener("click", () => {
      const shot = this.cardShots[this.activeCardShotIdx];
      if (this._isSphereMode()) {
        const before = shot?.sphereCircleBeforeSnap || this.sphereCircleBeforeSnap;
        if (!before) return;
        const restored = { ...before };
        this.sphereCircle = restored;
        this.sphereCircleBeforeSnap = null;
        if (shot) {
          shot.sphereCircle = restored;
          shot.sphereCircleBeforeSnap = null;
          if (this._isSphereMode() && this.cardFrozenImage) {
            shot.sphereDot = detectSphereCenterDot(this.cardFrozenImage, restored);
            shot.sphereIris = this._isThirdEyeMode() ? detectSphereIrisEllipse(this.cardFrozenImage, restored, shot.sphereDot) : null;
          }
          shot.ballPose = this._measureBallPose(this.cardFrozenImage, restored, shot.sphereDot);
        }
        this._el("btnWcUndoSnap")?.classList.add("hidden");
        this._setStatus("Reverted circle snap - drag the center or rim with the 3× loupe to fine-tune.");
        this._drawFrozenCardAdjust();
        return;
      }
      const before = shot?.cornersBeforeSnap || this.cardCornersBeforeSnap;
      if (!before) return;
      const restored = before.map((p) => [p[0], p[1]]);
      this.cardCorners = restored;
      this.cardCornersBeforeSnap = null;
      if (shot) {
        shot.corners = restored;
        shot.cornersBeforeSnap = null;
      }
      this._el("btnWcUndoSnap")?.classList.add("hidden");
      this._setStatus("Reverted edge snap - drag any corner with the 3× loupe to fine-tune.");
      this._drawFrozenCardAdjust();
    });
    this._el("btnWcCardConfirm")?.addEventListener("click", () => {
      if (this._verifyPrimaryMode === "retake_one" && Number.isInteger(this._verifyBadShotIdx)) {
        this._retakeSingleCardShot(this._verifyBadShotIdx);
      } else if (this._verifyPrimaryMode === "redo_all") {
        this._resetCardCalibrationState();
        this._setPhase("card_live");
      } else {
        this._confirmCardAndStartPoses();
      }
    });
    this._el("btnWcCardSecondary")?.addEventListener("click", () => this._confirmCardAndStartPoses());
    this._el("btnWcBackToScale")?.addEventListener("click", () => {
      this._resetCardCalibrationState();
      this._resetPoseState();
      this.skipCardMode = false;
      if (this.setupChoice === "none") {
        if (this.rafId) { cancelAnimationFrame(this.rafId); this.rafId = 0; }
        this._stopCamera();
        this._wipeCanvasBuffers();
        this._setPhase("setup");
        return;
      }
      this._setPhase("card_live");
      this._setStatus("Back to Step 1 - ready to redo your 3-shot scale capture.");
    });
    this._el("btnWcRestartPoses")?.addEventListener("click", () => {
      this._resetPoseState();
      this._renderPoseChips();
    });
    this._el("btnWcFinishSolve")?.addEventListener("click", () => this._onHeadTurnComplete());
    this._el("btnWcReviewAddMore")?.addEventListener("click", () => this._startAnotherScanInModal());
    this._el("btnWcReviewReset")?.addEventListener("click", () => {
      this.previousFits = [];
      this.discardedFitsStack = [];
      this._fitsDirtySinceSolve = false;
      this.latestResult = null;
      this._startAnotherScanInModal();
    });
    this._el("btnWcReviewAccept")?.addEventListener("click", () => this._acceptReviewAndClose());

    // Delegated per-scan discard (x) & undo handler on Review Panel scan chips
    this._el("wcReviewChips")?.addEventListener("click", (ev) => {
      const delBtn = ev.target?.closest?.(".wc-chip-del");
      if (delBtn) {
        const idx = parseInt(delBtn.dataset.fitIdx, 10);
        if (!Number.isFinite(idx) || idx < 0 || idx >= this.previousFits.length) return;
        if (this.previousFits.length <= 1) return;
        const [removed] = this.previousFits.splice(idx, 1);
        this.discardedFitsStack.push({ fit: removed, idx });
        this._fitsDirtySinceSolve = true;
        this._recomputeReviewSummaryFromFits();
        return;
      }
      const undoBtn = ev.target?.closest?.(".wc-chip-undo");
      if (undoBtn && this.discardedFitsStack.length) {
        const last = this.discardedFitsStack.pop();
        const pos = Math.max(0, Math.min(this.previousFits.length, last.idx));
        this.previousFits.splice(pos, 0, last.fit);
        this._fitsDirtySinceSolve = true;
        this._recomputeReviewSummaryFromFits();
      }
    });

    // Pointer handlers for dragging the 4 card corners on frozen card_adjust canvas
    const getRawCanvasPt = (ev) => {
      const rect = this.canvas.getBoundingClientRect();
      const dispX = ((ev.clientX - rect.left) / Math.max(rect.width, 1)) * this.imgW;
      const dispY = ((ev.clientY - rect.top) / Math.max(rect.height, 1)) * this.imgH;
      // Display is horizontally mirrored -> convert back to raw camera pixel X!
      return [this.imgW - dispX, dispY];
    };

    this.canvas?.addEventListener("pointerdown", (ev) => {
      if (this.phase !== "card_adjust") return;
      const [rx, ry] = getRawCanvasPt(ev);

      // Always hit-test the 2 draggable sub-pixel pupil crosshairs (468 & 473)
      let bestPupil = -1;
      let bestPupilD = Math.max(Math.min(this.imgW, this.imgH) * (IS_IOS_OR_MOBILE ? 0.065 : 0.036), 24);
      if (this.cardLmPx && this.cardLmPx.length >= 478) {
        for (const pIdx of [468, 473]) {
          const pt = this.cardLmPx[pIdx];
          if (!pt) continue;
          const d = Math.hypot(pt[0] - rx, pt[1] - ry);
          if (d < bestPupilD) {
            bestPupilD = d;
            bestPupil = pIdx;
          }
        }
      }

      if (this._isSphereMode() && this.sphereCircle) {
        const sc = this.sphereCircle;
        const hitR = Math.max(Math.min(this.imgW, this.imgH) * (IS_IOS_OR_MOBILE ? 0.075 : 0.045), 26);
        const dCenter = Math.hypot(rx - sc.cx, ry - sc.cy);
        const dEdge = Math.abs(dCenter - sc.r);
        let sphereHit = null;
        let sphereD = Infinity;
        if (dCenter <= Math.min(sc.r * 0.52, hitR)) {
          sphereHit = "center";
          sphereD = dCenter;
        } else if (dEdge <= hitR) {
          sphereHit = "edge";
          sphereD = dEdge;
        } else if (dCenter < sc.r) {
          // Clicking anywhere comfortably inside the circle drags center smoothly
          sphereHit = "center";
          sphereD = dCenter;
        }

        if (bestPupil >= 0 && (!sphereHit || bestPupilD < sphereD)) {
          this.dragPupilLmIdx = bestPupil;
          this.dragSpherePart = null;
          this.dragCornerIdx = -1;
          this.canvas.setPointerCapture?.(ev.pointerId);
          this._drawFrozenCardAdjust();
          ev.preventDefault();
        } else if (sphereHit) {
          this.dragSpherePart = sphereHit;
          this.dragSphereAng = Math.atan2(ry - sc.cy, rx - sc.cx);
          this.dragPupilLmIdx = -1;
          this.dragCornerIdx = -1;
          this.canvas.setPointerCapture?.(ev.pointerId);
          this._drawFrozenCardAdjust();
          ev.preventDefault();
        }
        return;
      }

      if (!this.cardCorners) return;
      let bestCorner = -1;
      const hitFrac = IS_IOS_OR_MOBILE ? 0.085 : 0.055;
      let bestCornerD = Math.max(Math.min(this.imgW, this.imgH) * hitFrac, 38);
      this.cardCorners.forEach((pt, idx) => {
        const d = Math.hypot(pt[0] - rx, pt[1] - ry);
        if (d < bestCornerD) {
          bestCornerD = d;
          bestCorner = idx;
        }
      });

      if (bestPupil >= 0 && (bestCorner < 0 || bestPupilD < bestCornerD)) {
        this.dragPupilLmIdx = bestPupil;
        this.dragCornerIdx = -1;
        this.canvas.setPointerCapture?.(ev.pointerId);
        this._drawFrozenCardAdjust();
        ev.preventDefault();
      } else if (bestCorner >= 0) {
        this.dragCornerIdx = bestCorner;
        this.dragPupilLmIdx = -1;
        this.canvas.setPointerCapture?.(ev.pointerId);
        this._drawFrozenCardAdjust();
        ev.preventDefault();
      }
    });

    this.canvas?.addEventListener("pointermove", (ev) => {
      if (this.phase !== "card_adjust") return;
      if (this.dragPupilLmIdx >= 0 && this.cardLmPx && this.cardLmPx[this.dragPupilLmIdx]) {
        const [rx, ry] = getRawCanvasPt(ev);
        this.cardLmPx[this.dragPupilLmIdx] = [
          Math.max(4, Math.min(this.imgW - 4, rx)),
          Math.max(4, Math.min(this.imgH - 4, ry)),
        ];
        this._drawFrozenCardAdjust();
        ev.preventDefault();
        return;
      }
      if (this.dragSpherePart && this.sphereCircle) {
        const [rx, ry] = getRawCanvasPt(ev);
        if (this.dragSpherePart === "center") {
          this.sphereCircle.cx = Math.max(8, Math.min(this.imgW - 8, rx));
          this.sphereCircle.cy = Math.max(8, Math.min(this.imgH - 8, ry));
        } else if (this.dragSpherePart === "edge") {
          const dx = rx - this.sphereCircle.cx;
          const dy = ry - this.sphereCircle.cy;
          this.sphereCircle.r = Math.max(8, Math.min(260, Math.hypot(dx, dy)));
          this.dragSphereAng = Math.atan2(dy, dx);
        }
        // User-adjusted sphere circle is manually verified
        this.sphereCircle.inlierFrac = Math.max(this.sphereCircle.inlierFrac || 0, 1.0);
        this.sphereCircle.arcDeg = Math.max(this.sphereCircle.arcDeg || 0, SPHERE_ARC_SPAN_DEG);
        this._drawFrozenCardAdjust();
        ev.preventDefault();
        return;
      }
      if (this.dragCornerIdx < 0 || !this.cardCorners) return;
      const [rx, ry] = getRawCanvasPt(ev);
      this.cardCorners[this.dragCornerIdx] = [
        Math.max(4, Math.min(this.imgW - 4, rx)),
        Math.max(4, Math.min(this.imgH - 4, ry)),
      ];
      this._drawFrozenCardAdjust();
      ev.preventDefault();
    });

    const stopDrag = () => {
      if (this.dragCornerIdx >= 0 || this.dragPupilLmIdx >= 0 || this.dragSpherePart) {
        const wasSphereDrag = !!this.dragSpherePart;
        this.dragCornerIdx = -1;
        this.dragPupilLmIdx = -1;
        this.dragSpherePart = null;
        if (wasSphereDrag && this.cardFrozenImage && this.sphereCircle) {
          const activeShot = this.cardShots[this.activeCardShotIdx];
          if (activeShot) {
            if (this._isSphereMode()) {
              activeShot.sphereDot = detectSphereCenterDot(this.cardFrozenImage, this.sphereCircle);
              activeShot.sphereIris = this._isThirdEyeMode() ? detectSphereIrisEllipse(this.cardFrozenImage, this.sphereCircle, activeShot.sphereDot) : null;
            }
            // Hand-dragged circle: stale snap rim samples are discarded and the edge model re-seeds from the drag
            activeShot.ballPose = this._measureBallPose(
              this.cardFrozenImage,
              { cx: this.sphereCircle.cx, cy: this.sphereCircle.cy, r: this.sphereCircle.r, manual: true },
              activeShot.sphereDot,
            );
          }
        }
        this._drawFrozenCardAdjust();
      }
    };
    this.canvas?.addEventListener("pointerup", stopDrag);
    this.canvas?.addEventListener("pointercancel", stopDrag);
  }

  async open(previousFits = []) {
    if (!this.modal) return;
    this._syncWebcamAssetUrls();
    // Clickjacking / cross-origin iframe protection (GitHub Pages cannot emit X-Frame-Options headers)
    if (window.self !== window.top) {
      alert("For your security, webcam scanning is disabled inside embedded iframes. Open this page directly in its own browser tab.");
      if (this.onClose) this.onClose();
      return;
    }
    this.previousFits = Array.isArray(previousFits) ? previousFits.slice() : [];
    this.discardedFitsStack = [];
    this._fitsDirtySinceSolve = false;
    this.latestResult = null;
    this.cardGazeMode = "auto";
    this._resetCardCalibrationState();
    this._resetPoseState();
    if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia) {
      alert("Your browser does not support webcam capture (`navigator.mediaDevices.getUserMedia`). Make sure you are on HTTPS or localhost.");
      if (this.onClose) this.onClose();
      return;
    }

    this.modal.classList.remove("hidden");
    this.modal.classList.add("show");
    this.lmHistory = [];
    this._capturingCard = false;
    this.skipCardMode = false;
    this._setSetupChoice(this.setupChoice);
    this._setPhase("setup");
  }

  async _continueFromSetup() {
    if (!this.modal || !this.modal.classList.contains("show")) return;
    this._updateActiveRefBadge();
    this.skipCardMode = this.setupChoice === "none";
    this._setPhase("loading");
    this._setStatus("Requesting camera permission & loading local AI vision...");

    try {
      // Kick off MediaPipe WASM + self-hosted model load in parallel while starting camera immediately
      const mpPromise = loadMediaPipe(this.api, (msg) => this._setStatus(msg));
      await this._startCamera(this.selectedDeviceId);
      // Guard against modal being closed while camera permission prompt was up!
      if (!this.modal.classList.contains("show") || this.phase === "setup") {
        this._stopCamera();
        return;
      }
      await this._populateCameras();
      if (!this.modal.classList.contains("show") || this.phase === "setup") {
        this._stopCamera();
        return;
      }
      // Start drawing live mirrored video immediately so the user sees their camera while AI loads!
      this._startLoop();
      this._setStatus("Camera active! Finishing local MediaPipe face tracker setup...");

      const mpRes = await mpPromise;
      // Guard against modal being closed while MediaPipe was still loading
      if (!this.modal.classList.contains("show") || this.phase === "setup") {
        this._stopCamera();
        return;
      }
      this.landmarker = mpRes.landmarker;
      this.segmenter = mpRes.segmenter;
      this._updateDelegateBadge(mpRes.delegate);
      this.skipCardMode = this.setupChoice === "none";
      this._resetCardCalibrationState();
      this._resetPoseState(true);
      this._setPhase("poses");
      if (this.skipCardMode) {
        const ipdVal = parseFloat(this._el("wcKnownIpd")?.value || "");
        const hasIpd = Number.isFinite(ipdVal) && ipdVal >= 48 && ipdVal <= 80;
        this._setStatus(
          hasIpd
            ? `Using Known IPD (${ipdVal.toFixed(1)} mm). Relax your face and follow the glowing arrows!`
            : "No reference mode (rough iris scale). Relax your face and follow the glowing arrows!",
        );
      } else {
        this._setStatus("Step 1/2 (Head Turn): No prop needed yet! Relax your face and follow the glowing arrows.");
      }
    } catch (err) {
      this._stopCamera();
      this._setStatus(`Error: ${err.message || err}`);
      console.error("[WebcamScanner] open failed:", err);
    }
  }

  _ringLightRgbTriplet() {
    const t = Math.max(0.2, Math.min(1.0, (this.ringLightLevel || 75) / 100));
    // Smooth ramp from dark-neutral (~58) up to crisp studio white (255)
    const r = Math.round(18 + t * 234);
    const g = Math.round(28 + t * 226);
    const b = Math.round(38 + t * 217);
    return `${r}, ${g}, ${b}`;
  }

  _applyRingLightStyle() {
    if (!this.modal) return;
    if (this.ringLightEnabled) {
      this.modal.style.setProperty("--wc-ring-bg", `rgba(${this._ringLightRgbTriplet()}, 0.98)`);
    } else {
      this.modal.style.removeProperty("--wc-ring-bg");
    }
  }

  _suggestRingLight(medianStepC, meanLuma = null) {
    const btn = this._el("btnWcScreenLight");
    const slider = this._el("wcRingLightSlider");
    if (!btn || !slider) return;
    const lowContrast = Number.isFinite(medianStepC) && medianStepC < 38;
    const dimFace = Number.isFinite(meanLuma) && meanLuma < 120;
    if (!lowContrast && !dimFace) {
      if (!this._lightSuggested) {
        btn.classList.remove("is-light-suggest");
        slider.classList.remove("has-rec");
      }
      return;
    }
    this._lightSuggested = true;
    // Map measured contrast (18..38 LSB) / brightness -> recommended brightness (65..95%)
    const cVal = Number.isFinite(medianStepC) ? medianStepC : 28;
    const rawRec = 90 - ((cVal - 18) / 20) * 25;
    const rec = Math.round(Math.max(60, Math.min(95, rawRec)) / 5) * 5;
    const toPct = (v) => Math.max(0, Math.min(100, ((v - 20) / 80) * 100));
    const lo = toPct(Math.max(20, rec - 10));
    const hi = toPct(Math.min(100, rec + 10));
    slider.style.setProperty("--wc-light-rec-lo", `${lo.toFixed(1)}%`);
    slider.style.setProperty("--wc-light-rec-hi", `${hi.toFixed(1)}%`);
    slider.classList.add("has-rec");
    slider.title = `Adjust ring-light brightness (recommended: ${rec}%)`;
    if (!this.ringLightEnabled) {
      btn.classList.add("is-light-suggest");
      btn.title = `Dim / low ball contrast detected - turn on for cleaner scans (sweet spot: ${rec}%)`;
    }
  }

  _setRingLight(on) {
    this.ringLightEnabled = !!on;
    this.modal?.classList.toggle("is-ring-light", this.ringLightEnabled);
    const btn = this._el("btnWcScreenLight");
    if (btn) {
      btn.classList.toggle("is-on", this.ringLightEnabled);
      if (this.ringLightEnabled) btn.classList.remove("is-light-suggest");
      btn.setAttribute("aria-pressed", String(this.ringLightEnabled));
    }
    this._el("wcRingLightSlider")?.classList.toggle("hidden", !this.ringLightEnabled);
    this._applyRingLightStyle();
  }

  close(reason = null) {
    this._setRingLight(false);
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    this._stopSolvingSpinner();
    this._stopCamera();
    this._wipeCanvasBuffers();
    this._resetCardCalibrationState();
    this._resetPoseState();
    this._capturingCard = false;
    this.lmHistory = [];
    if (IS_IOS_OR_MOBILE) {
      this.landmarker = null;
      this.segmenter = null;
      releaseMediaPipeMemory();
    }
    if (this.modal) {
      this.modal.classList.remove("show");
      this.modal.classList.add("hidden");
    }
    if (this.onClose) this.onClose(reason);
  }

  _stopCamera() {
    if (this.stream) {
      for (const t of this.stream.getTracks()) {
        try { t.stop(); } catch (_) {}
      }
      this.stream = null;
    }
    if (this.video) this.video.srcObject = null;
  }

  async _startCamera(deviceId) {
    if (window.self !== window.top) {
      throw new Error("Webcam scanning is disabled inside embedded frames.");
    }
    const hadStream = !!this.stream;
    this._stopCamera();
    if (IS_IOS_OR_MOBILE && hadStream) {
      // Give iOS AVFoundation a brief moment to release the hardware camera lock before reopening
      await new Promise((r) => setTimeout(r, 220));
    }
    // Cap resolution on mobile so high-MP phone cameras don't bloat canvas/WASM RAM!
    const makeConstraints = (useDeviceId, force720 = false) => {
      const want1080 = !force720 && this.preferredRes === "1080";
      const vc = IS_IOS_OR_MOBILE
        ? want1080
          ? { width: { ideal: 1920, max: 1920 }, height: { ideal: 1080, max: 1920 }, frameRate: { ideal: 30, max: 30 }, resizeMode: "none" }
          : { width: { ideal: 1280, max: 1280 }, height: { ideal: 720, max: 1280 }, frameRate: { ideal: 24, max: 30 }, resizeMode: "none" }
        : want1080
          ? { width: { ideal: 1920 }, height: { ideal: 1080 }, frameRate: { ideal: 30 }, resizeMode: "none" }
          : { width: { ideal: 1280 }, height: { ideal: 720 }, frameRate: { ideal: 30 }, resizeMode: "none" };
      if (useDeviceId) {
        vc.deviceId = { exact: useDeviceId };
      } else {
        vc.facingMode = "user";
      }
      return { video: vc, audio: false };
    };
    try {
      this.stream = await navigator.mediaDevices.getUserMedia(makeConstraints(deviceId, false));
    } catch (firstErr) {
      try {
        if (deviceId) {
          this.selectedDeviceId = "";
          await new Promise((r) => setTimeout(r, 180));
        }
        // Graceful 1280x720 fallback before bare facingMode so mobile/USB cameras never drop to 640x480 VGA!
        this.stream = await navigator.mediaDevices.getUserMedia(makeConstraints("", true));
      } catch (_) {
        if (IS_IOS_OR_MOBILE) {
          await new Promise((r) => setTimeout(r, 250));
          this.stream = await navigator.mediaDevices.getUserMedia({
            video: { facingMode: "user", width: { ideal: 1280 }, height: { ideal: 720 } },
            audio: false,
          });
        } else {
          throw firstErr;
        }
      }
    }
    const track = this.stream.getVideoTracks()[0];
    this.deviceLabel = track?.label || "";
    this.video.srcObject = this.stream;
    await this.video.play();

    this.imgW = this.video.videoWidth || 1280;
    this.imgH = this.video.videoHeight || 720;
    this.canvas.width = this.imgW;
    this.canvas.height = this.imgH;
    this.canvas.style.aspectRatio = `${this.imgW} / ${this.imgH}`;
    this.offCanvas.width = this.imgW;
    this.offCanvas.height = this.imgH;

    const infoEl = this._el("wcCameraInfo");
    if (infoEl) {
      const pr = lookupWebcamPrior(this.deviceLabel, this.imgW, this.imgH);
      infoEl.textContent = `${this.deviceLabel || "Webcam"} • ${this.imgW}×${this.imgH} • ~${Math.round(pr.hfovDegPrior)}° FOV`;
    }
    this._syncVideoMirrorCss();
    this._syncHardwareCameraControls(track);
  }

  _syncVideoMirrorCss() {
    // When source pixels are already pre-mirrored (`unflipPreMirroredSource`), showing `mirrorPreview` requires
    // NO CSS flip on `<video>` (it's already mirrored!), whereas showing unmirrored requires CSS un-mirroring!
    const wantCssMirror = this.unflipPreMirroredSource ? !this.mirrorPreview : this.mirrorPreview !== false;
    this.video?.classList.toggle("is-unmirrored", !wantCssMirror);
  }

  _syncHardwareCameraControls(track) {
    this._activeVideoTrack = track || null;
    this._hwExpKey = null;
    this._hasFocusDist = false;
    const expRow = this._el("wcCamExposureRow");
    const focRow = this._el("wcCamFocusRow");
    const zoomRow = this._el("wcCamZoomRow");
    expRow?.classList.add("hidden");
    focRow?.classList.add("hidden");
    zoomRow?.classList.add("hidden");
    if (!track || typeof track.getCapabilities !== "function") return;
    try {
      const caps = track.getCapabilities() || {};
      const sets = typeof track.getSettings === "function" ? (track.getSettings() || {}) : {};
      // 1. Exposure Compensation (preferred) or Hardware Brightness
      const expKey = caps.exposureCompensation ? "exposureCompensation" : (caps.brightness ? "brightness" : null);
      if (expKey && expRow) {
        const rng = caps[expKey];
        if (rng && Number.isFinite(rng.min) && Number.isFinite(rng.max) && rng.max > rng.min) {
          this._hwExpKey = expKey;
          const sl = this._el("wcCamExposureSlider");
          const lbl = this._el("wcCamExposureLbl");
          const valEl = this._el("wcCamExposureVal");
          if (lbl) lbl.textContent = expKey === "exposureCompensation" ? "Exposure" : "Brightness";
          if (sl) {
            sl.min = String(rng.min);
            sl.max = String(rng.max);
            sl.step = String(rng.step || (rng.max - rng.min) / 40);
            const cur = Number.isFinite(sets[expKey]) ? sets[expKey] : (0.5 * (rng.min + rng.max));
            sl.value = String(cur);
            if (valEl) valEl.textContent = Math.abs(cur) < 10 ? cur.toFixed(1) : String(Math.round(cur));
          }
          expRow.classList.remove("hidden");
        }
      }
      // 2. Focus Lock (+ optional manual focus distance)
      const modes = Array.isArray(caps.focusMode) ? caps.focusMode : [];
      if (modes.includes("manual") && focRow) {
        const fChk = this._el("optWcFocusLock");
        const fSl = this._el("wcCamFocusSlider");
        if (fChk) fChk.checked = sets.focusMode === "manual";
        if (caps.focusDistance && Number.isFinite(caps.focusDistance.min) && caps.focusDistance.max > caps.focusDistance.min && fSl) {
          this._hasFocusDist = true;
          fSl.min = String(caps.focusDistance.min);
          fSl.max = String(caps.focusDistance.max);
          fSl.step = String(caps.focusDistance.step || (caps.focusDistance.max - caps.focusDistance.min) / 40);
          fSl.value = String(Number.isFinite(sets.focusDistance) ? sets.focusDistance : caps.focusDistance.min);
          fSl.classList.toggle("hidden", sets.focusMode !== "manual");
        } else if (fSl) {
          fSl.classList.add("hidden");
        }
        focRow.classList.remove("hidden");
      }
      // 3. Hardware Zoom & ISP Sharpness Hygiene (default to minimum zoom = full native FOV & minimum artificial sharpening)
      const hygieneAdv = {};
      if (caps.zoom && Number.isFinite(caps.zoom.min) && Number.isFinite(caps.zoom.max) && caps.zoom.max > caps.zoom.min) {
        hygieneAdv.zoom = caps.zoom.min;
        if (zoomRow) {
          const zSl = this._el("wcCamZoomSlider");
          const zVal = this._el("wcCamZoomVal");
          if (zSl) {
            zSl.min = String(caps.zoom.min);
            zSl.max = String(caps.zoom.max);
            zSl.step = String(caps.zoom.step || 0.1);
            zSl.value = String(caps.zoom.min);
            if (zVal) zVal.textContent = `${Number(caps.zoom.min).toFixed(1)}×`;
          }
          zoomRow.classList.remove("hidden");
        }
      }
      if (caps.sharpness && Number.isFinite(caps.sharpness.min) && Number.isFinite(caps.sharpness.max) && caps.sharpness.max > caps.sharpness.min) {
        hygieneAdv.sharpness = caps.sharpness.min;
      }
      if (Object.keys(hygieneAdv).length > 0 && typeof track.applyConstraints === "function") {
        track.applyConstraints({ advanced: [hygieneAdv] }).catch(() => {});
      }
    } catch (_) {}
  }

  async _populateCameras() {
    const sel = this._el("wcCameraSelect");
    if (!sel || !navigator.mediaDevices?.enumerateDevices) return;
    const devs = await navigator.mediaDevices.enumerateDevices();
    const cams = devs.filter((d) => d.kind === "videoinput");
    sel.innerHTML = "";
    cams.forEach((c, idx) => {
      const opt = document.createElement("option");
      opt.value = c.deviceId;
      opt.textContent = c.label || `Camera ${idx + 1}`;
      if (this.deviceLabel && c.label === this.deviceLabel) opt.selected = true;
      sel.appendChild(opt);
    });
    sel.classList.toggle("hidden", cams.length <= 1);
  }

  _selectedBasisModel() {
    return "gnm";
  }

  _syncModelToggleUI() {
    const attrib = this._el("wcModelAttribution");
    if (attrib) {
      attrib.innerHTML = 'Face shape prior powered by <a href="https://github.com/google/GNM" target="_blank" rel="noopener noreferrer">Google GNM v4</a> (<a href="https://google.github.io/GNM/" target="_blank" rel="noopener noreferrer">Generative aNthropometric Model</a> • <a href="https://www.apache.org/licenses/LICENSE-2.0" target="_blank" rel="noopener noreferrer">Apache-2.0</a>)';
    }
  }

  _setStatus(msg) {
    const el = this._el("wcStatusBanner");
    if (el) el.textContent = msg;
  }

  _setPhase(phase) {
    this.phase = phase;
    const panels = {
      setup: "wcPanelSetup",
      loading: "wcPanelLoading",
      card_live: "wcPanelCardLive",
      card_adjust: "wcPanelCardAdjust",
      poses: "wcPanelPoses",
      solving: "wcPanelSolving",
      review: "wcPanelReview",
    };
    Object.entries(panels).forEach(([k, id]) => {
      const el = this._el(id);
      if (el) el.classList.toggle("hidden", k !== phase);
    });
    // Hide the empty camera canvas stage & step bar cleanly during pre-scan setup and post-solve review
    const stageWrap = this.modal?.querySelector(".wc-stage-wrap");
    if (stageWrap) {
      stageWrap.classList.toggle("hidden", phase === "setup" || phase === "review");
      stageWrap.classList.toggle("is-solving", phase === "solving");
    }
    const stepBar = this.modal?.querySelector(".wc-step-bar");
    if (stepBar) {
      stepBar.classList.toggle("hidden", phase === "setup");
    }
    const privLine = this._el("wcPrivacyLine");
    if (privLine) {
      privLine.classList.toggle("hidden", phase !== "setup");
    }
    const settingsPop = this._el("wcSettingsPop");
    if (settingsPop) {
      if (phase === "setup") settingsPop.open = false;
      settingsPop.classList.toggle("hidden", phase === "setup");
    }
    const backToSetupBtn = this._el("btnWcBackToSetup");
    if (backToSetupBtn) {
      backToSetupBtn.classList.toggle("hidden", phase !== "poses" && phase !== "card_live");
    }
    const veilWrap = this._el("wcVeilToggleWrap");
    if (veilWrap) {
      veilWrap.classList.toggle("hidden", phase !== "card_live" && phase !== "poses");
    }
    const lightBar = this._el("wcScreenLightBar");
    const isLiveCam = phase === "card_live" || phase === "poses";
    const showLightBar = isLiveCam || phase === "card_adjust";
    if (lightBar) {
      lightBar.classList.toggle("hidden", !showLightBar);
    }
    if (!showLightBar && this.ringLightEnabled) {
      this._setRingLight(false);
    }
    const verifyGear = this._el("wcVerifyAdjustDrawer");
    if (verifyGear) {
      if (phase !== "card_adjust") verifyGear.open = false;
      verifyGear.classList.toggle("hidden", phase !== "card_adjust");
    }
    if (phase !== "solving") {
      this._stopSolvingSpinner();
    }
    // Hardware-accelerated <video> shows live behind transparent vector <canvas>; hide it during frozen card_adjust
    if (this.video) {
      this.video.classList.toggle("is-frozen", phase === "card_adjust" || phase === "solving" || phase === "review");
    }

    document.querySelectorAll(".wc-step-pill").forEach((p) => {
      const s = p.dataset.wcStep;
      const isCard = phase === "card_live" || phase === "card_adjust";
      const isEnd = phase === "solving" || phase === "review";
      p.classList.toggle("active", (s === "poses" && phase === "poses") || (s === "card" && isCard) || (s === "solve" && isEnd));
      p.classList.toggle("done", (s === "poses" && (isCard || isEnd)) || (s === "card" && isEnd));
    });
    if (phase === "card_adjust") {
      this._verifyDrawerTouched = false;
      const dr = this._el("wcVerifyAdjustDrawer");
      if (dr) { dr.open = false; dr.classList.remove("is-warn"); }
    }
    if (phase === "card_live") this._renderCardStepPips();
    if (phase === "poses") this._renderPoseChips();
  }

  _recomputeReviewSummaryFromFits() {
    if (!this.latestResult?.report?.webcam || !this.previousFits.length) return;
    const wc = this.latestResult.report.webcam;
    const ms = blendWebcamFitsSummary(this.previousFits);
    if (ms && this.previousFits.length >= 2) {
      wc.multi_scan = ms;
      wc.solved_ipd_mm = ms.avg_ipd_mm;
    } else if (this.previousFits.length === 1) {
      wc.multi_scan = null;
      wc.solved_ipd_mm = Number(this.previousFits[0].solved_ipd_mm);
    }
    this._renderReviewPanel(this.latestResult);
  }

  _renderReviewPanel(result) {
    const wc = result?.report?.webcam;
    if (!wc) return;
    const ms = wc.multi_scan;
    const nScans = this.previousFits.length;
    const isAvg = !!(ms && ms.count >= 2);

    const titleEl = this._el("wcReviewTitle");
    if (titleEl) {
      titleEl.textContent = isAvg
        ? `Averaged ${ms.inliers}/${ms.count} Webcam Scans`
        : `Scan #${Math.max(1, nScans)} Complete`;
    }
    const subEl = this._el("wcReviewSub");
    const modelTag = "GNM v4";
    if (subEl) {
      subEl.textContent = isAvg
        ? `Camera stopped. ${ms.inliers} inlier scan(s) blended in ${modelTag} shape space (IPD spread ${ms.ipd_spread_mm} mm).`
        : "Camera stopped. Review your solved IPD below - you can add another scan to average or continue right away.";
    }
    const ipdLbl = this._el("wcReviewIpdLabel");
    if (ipdLbl) ipdLbl.textContent = isAvg ? "Averaged IPD" : "Solved IPD";
    const ipdVal = this._el("wcReviewIpdValue");
    if (ipdVal) ipdVal.textContent = `${Number(wc.solved_ipd_mm).toFixed(3)} mm`;

    const metricsEl = this._el("wcReviewMetrics");
    if (metricsEl) {
      const pills = [];
      const isSphRes = wc.ref_type === "sphere";
      if (wc.card_est_ipd_mm != null) {
        const diff = Math.abs(Number(wc.solved_ipd_mm) - Number(wc.card_est_ipd_mm));
        const refLbl = isSphRes ? "Sphere Est" : "Card Est";
        pills.push(`<span class="wc-metric-pill ${diff <= 2.5 ? "ok" : "warn"}">${refLbl}: ${Number(wc.card_est_ipd_mm).toFixed(2)} mm</span>`);
      }
      if (isSphRes && wc.sphere_diameter_mm != null) {
        const dNum = Number(wc.sphere_diameter_mm);
        const diamFmt = Math.abs(dNum * 10 - Math.round(dNum * 10)) > 0.05 ? dNum.toFixed(2) : dNum.toFixed(1);
        const ballTilt = wc.sphere_dot_tilt_deg ?? (wc.sphere_contact_anchor ? wc.card_tilt_deg : null);
        if (ballTilt != null && Number.isFinite(Number(ballTilt))) {
          const tVal = Number(ballTilt);
          pills.push(
            `<span class="wc-metric-pill ${tVal <= 18.0 ? "ok" : "warn"}">Ø${diamFmt} mm Third Eye (${tVal.toFixed(1)}° tilt-comp)</span>`,
          );
        } else {
          pills.push(`<span class="wc-metric-pill ok">Ø${diamFmt} mm Sphere</span>`);
        }
        if (this.lastIrisSummary && this.lastIrisSummary.shotsDetected > 0) {
          const ir = this.lastIrisSummary;
          const irOk = ir.irisTiltDeg <= 16.0;
          pills.push(
            `<span class="wc-metric-pill ${irOk ? "ok" : "warn"}">Iris Tilt: ${ir.irisTiltDeg.toFixed(1)}° (${Math.round(ir.irisConfidence * 100)}%)</span>`,
          );
        }
      } else if (wc.card_tilt_deg != null) {
        pills.push(`<span class="wc-metric-pill ${wc.card_tilt_deg <= 16 ? "ok" : "warn"}">Card Tilt: ${wc.card_tilt_deg}°</span>`);
      }
      if (wc.landmark_rms_px != null) {
        const rmsNorm =
          wc.landmark_rms_720p_px != null
            ? Number(wc.landmark_rms_720p_px)
            : Number(wc.landmark_rms_px) * (1280 / Math.max(this.imgW || 1280, 320));
        pills.push(`<span class="wc-metric-pill ${rmsNorm <= 3.1 ? "ok" : "warn"}">Fit: ${rmsNorm.toFixed(2)} px RMS</span>`);
      }
      if (wc.hfov_solved_deg != null) {
        pills.push(`<span class="wc-metric-pill">HFOV: ${wc.hfov_solved_deg}°</span>`);
      }
      pills.push(`<span class="wc-metric-pill ${wc.quality_grade === "good" ? "ok" : "warn"}">Quality: ${wc.quality_grade}</span>`);
      metricsEl.innerHTML = pills.join("");
    }

    const spreadMm = isAvg && ms.ipd_spread_mm != null ? Number(ms.ipd_spread_mm) : 0;
    const hasWideSpread = isAvg && spreadMm > 1.0;

    const warnEl = this._el("wcReviewWarn");
    if (warnEl) {
      const warnMsgs = Array.isArray(wc.warnings) ? wc.warnings.slice() : [];
      if (hasWideSpread) {
        warnMsgs.unshift(
          `Wide IPD spread across passes (Δ${spreadMm.toFixed(3)} mm > 1.0 mm) - we recommend clicking "Discard & Restart" or "Scan Again & Average" for a tighter lock (or click × on a stray chip below).`,
        );
      }
      if (warnMsgs.length) {
        warnEl.textContent = `⚠ ${warnMsgs.join(" • ")}`;
        warnEl.classList.remove("hidden");
      } else {
        warnEl.classList.add("hidden");
      }
    }

    const chipsEl = this._el("wcReviewChips");
    if (chipsEl) {
      const outliers = new Set(ms?.outlier_indices || []);
      const weights = Array.isArray(ms?.scan_weights) ? ms.scan_weights : [];
      const canRemove = this.previousFits.length > 1;
      let html = this.previousFits.map((f, i) => {
        const isOut = outliers.has(i);
        const relW = weights[i] != null ? Number(weights[i]) : 1.0;
        const isDown = !isOut && isAvg && relW < 0.55;
        const cls = isOut ? "wc-avg-chip outlier" : (isDown ? "wc-avg-chip downweighted" : "wc-avg-chip");
        const tag = isOut ? " (outlier)" : (isDown ? ` (${Math.round(relW * 100)}% wt)` : "");
        const title = isOut
          ? "Automatically excluded as statistical outlier. Click x to discard permanently."
          : (isDown
            ? `Down-weighted to ${Math.round(relW * 100)}% based on delta from cluster median. Click x to discard.`
            : (canRemove ? "Inlier scan. Click x to discard this scan from the average." : "Kept scan"));
        const delHtml = canRemove
          ? `<button type="button" class="wc-chip-del" data-fit-idx="${i}" title="Discard Scan #${i + 1}" aria-label="Discard Scan #${i + 1}">×</button>`
          : "";
        return `<span class="${cls}" title="${title}">Scan #${i + 1}: ${Number(f.solved_ipd_mm).toFixed(3)} mm${tag}${delHtml}</span>`;
      }).join("");
      if (isAvg) {
        const avgCls = hasWideSpread ? "wc-avg-chip avg-warn" : "wc-avg-chip avg";
        html += `<span class="${avgCls}">Avg: ${Number(ms.avg_ipd_mm).toFixed(3)} mm (Δ${spreadMm.toFixed(3)})</span>`;
      }
      if (this.discardedFitsStack.length) {
        html += `<button type="button" class="wc-avg-chip wc-chip-undo" title="Restore the last discarded scan">↩ Undo (${this.discardedFitsStack.length})</button>`;
      }
      chipsEl.innerHTML = html;
    }

    const addBtn = this._el("btnWcReviewAddMore");
    const acceptBtn = this._el("btnWcReviewAccept");
    if (nScans <= 1) {
      if (addBtn) {
        addBtn.classList.add("btn-primary");
        addBtn.classList.remove("btn-webcam");
        addBtn.textContent = "➕ Scan Again & Average (Recommended)";
      }
      if (acceptBtn) {
        acceptBtn.classList.remove("btn-primary");
        acceptBtn.classList.add("btn-sm");
        acceptBtn.textContent = "Continue with 1 scan →";
      }
    } else if (hasWideSpread) {
      if (addBtn) {
        addBtn.classList.add("btn-primary");
        addBtn.classList.remove("btn-webcam");
        addBtn.textContent = `➕ Scan Again & Average (Recommended)`;
      }
      if (acceptBtn) {
        acceptBtn.classList.remove("btn-primary");
        acceptBtn.classList.add("btn-sm");
        acceptBtn.textContent = "Continue Anyway (Wide Spread) →";
      }
    } else {
      if (acceptBtn) {
        acceptBtn.classList.add("btn-primary");
        acceptBtn.classList.remove("btn-sm");
        acceptBtn.textContent = "✓ Use Averaged Scan → Continue";
      }
      if (addBtn) {
        addBtn.classList.remove("btn-primary");
        addBtn.classList.add("btn-webcam");
        addBtn.textContent = `➕ Add 3 More Passes (Scan #${nScans + 1}+)`;
      }
    }
    const tipEl = this._el("wcReviewTip");
    if (tipEl) {
      if (nScans <= 1) {
        tipEl.innerHTML = "💡 <b>Tip:</b> Taking <b>2-3 scans</b> averages out small alignment &amp; framing jitter (and enables adaptive outlier rejection at 3+).";
      } else if (hasWideSpread) {
        tipEl.innerHTML = `⚠ <b>Wide spread (Δ${spreadMm.toFixed(3)} mm):</b> Your passes disagreed by more than 1.0 mm. Click <b>Discard &amp; Restart</b>, <b>Scan Again &amp; Average</b>, or <b>×</b> on a stray chip above for a tighter sub-millimeter fit.`;
      } else if (nScans === 2) {
        tipEl.innerHTML = "💡 <b>2 scans averaged!</b> Taking a <b>3rd scan</b> enables adaptive outlier rejection; click <b>×</b> on any chip above to discard an individual scan.";
      } else {
        tipEl.innerHTML = `✅ <b>${nScans} scans accumulated</b> with adaptive delta-weighted outlier rejection - click <b>×</b> on any chip above to discard a stray scan, add more, or click <b>Use Averaged Scan</b>.`;
      }
    }
  }

  async _startAnotherScanInModal() {
    this.skipCardMode = this.setupChoice === "none";
    this._wipeCanvasBuffers();
    this._resetCardCalibrationState();
    this._resetPoseState(true);
    this.lmHistory = [];
    this._setPhase("loading");
    this._setStatus(`Restarting camera for Scan #${this.previousFits.length + 1}...`);
    try {
      await this._startCamera(this.selectedDeviceId);
      await this._populateCameras();
      if (!this.landmarker) {
        this._setStatus("Reloading local AI vision...");
        const mp = await loadMediaPipe(this.api, (m) => this._setStatus(m));
        this.landmarker = mp.landmarker;
        this.segmenter = mp.segmenter;
        this._updateDelegateBadge(mp.delegate);
      }
      this._setPhase("poses");
      this._setStatus(`Scan #${this.previousFits.length + 1} - Step 1/2 (Head Turn): Relax your face and follow the glowing arrows.`);
      this._startLoop();
    } catch (err) {
      console.error("[WebcamScanner] restart failed:", err);
      alert(`Could not restart webcam: ${err.message || err}`);
      if (this.latestResult) {
        this._setPhase("review");
      } else {
        this.close();
      }
    }
  }

  async _acceptReviewAndClose() {
    let res = this.latestResult;
    if (!res) {
      this.close();
      return;
    }
    const allFits = this.previousFits.slice();
    if (this._fitsDirtySinceSolve && res.scan_job_id && allFits.length >= 1 && this.api?.reblendWebcamScan) {
      const acceptBtn = this._el("btnWcReviewAccept");
      const prevTxt = acceptBtn?.textContent || "";
      if (acceptBtn) {
        acceptBtn.disabled = true;
        acceptBtn.textContent = "Updating averaged mesh...";
      }
      try {
        const reblended = await this.api.reblendWebcamScan(
          res.scan_job_id,
          allFits,
          this._selectedBasisModel(),
        );
        res = reblended;
        this._fitsDirtySinceSolve = false;
      } catch (err) {
        console.warn("[WebcamScanner] reblend failed, using latest scan:", err);
      } finally {
        if (acceptBtn) {
          acceptBtn.disabled = false;
          acceptBtn.textContent = prevTxt;
        }
      }
    }
    this.latestResult = null;
    this.discardedFitsStack = [];
    this.modal.classList.remove("show");
    this.modal.classList.add("hidden");
    if (this.onComplete) await this.onComplete({ ...res, all_fits: allFits });
  }

  _startLoop() {
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    const tick = () => {
      this.rafId = requestAnimationFrame(tick);
      if (!this.video || this.video.readyState < 2) return;
      if (this.phase === "card_adjust" || this.phase === "solving") return;

      const t = this.video.currentTime;
      if (t === this.lastVideoTime) return;
      this.lastVideoTime = t;

      // Zero-copy live path: hardware <video> renders directly behind the transparent vector overlay,
      // and MediaPipe reads directly from <video>. We only copy to offCanvas on-demand during captures!
      let lmPx = null;
      let pose = null;
      let blend = null;
      if (this.landmarker) {
        try {
          let mpSource = this.video;
          if (this.unflipPreMirroredSource) {
            this._grabCurrentFrameToOffscreen();
            mpSource = this.offCanvas;
          }
          const res = this.landmarker.detectForVideo(mpSource, performance.now());
          if (res?.faceLandmarks?.length) {
            const lmNorm = res.faceLandmarks[0];
            lmPx = lmNorm.map((p) => [p.x * this.imgW, p.y * this.imgH]);
            const mat = res.facialTransformationMatrixes?.[0]?.data;
            pose = poseAnglesFromMatrix(mat, lmNorm) || poseAnglesFromLandmarks(lmNorm);
            blend = {};
            const cats = res.faceBlendshapes?.[0]?.categories || [];
            for (const c of cats) blend[c.categoryName] = c.score;
          }
        } catch (_) {}
      }

      this.latestLmPx = lmPx;
      this.latestPose = pose;
      this.latestBlend = blend;
      this._frameSeq++;

      if (lmPx) {
        this.lmHistory.push(lmPx);
        if (this.lmHistory.length > 6) this.lmHistory.shift();
      } else {
        this.lmHistory = [];
      }

      // Check pose capture BEFORE rendering so the newly captured segment flashes bright green immediately!
      let completedAllNow = false;
      if (this.phase === "poses" && lmPx && pose) {
        completedAllNow = this._checkPoseAutoCapture(lmPx, pose, blend);
      }

      this._renderLiveOverlay(lmPx, pose, blend);

      if (completedAllNow) {
        // Hold the 100% green completed ring visible briefly (~350 ms) so the user gets crisp confirmation!
        if (this.rafId) {
          cancelAnimationFrame(this.rafId);
          this.rafId = 0;
        }
        setTimeout(() => {
          if (this.phase === "poses") this._onHeadTurnComplete();
        }, 350);
      }
    };
    this.rafId = requestAnimationFrame(tick);
  }

  _motionVelocityPx() {
    if (this.lmHistory.length < 3) return 99.0;
    const a = this.lmHistory[this.lmHistory.length - 1];
    const b = this.lmHistory[this.lmHistory.length - 2];
    let sum = 0;
    // Exclude forehead landmark 10 (occluded when holding a calibration card!)
    const sampleIds = [4, 33, 133, 263, 362, 152];
    for (const id of sampleIds) {
      sum += Math.hypot(a[id][0] - b[id][0], a[id][1] - b[id][1]);
    }
    return sum / sampleIds.length;
  }

  _averagedLandmarks() {
    if (!this.lmHistory.length) return this.latestLmPx;
    const n = this.lmHistory.length;
    const L = this.lmHistory[0].length;
    const out = new Array(L);
    for (let i = 0; i < L; i++) {
      let sx = 0, sy = 0;
      for (let k = 0; k < n; k++) {
        sx += this.lmHistory[k][i][0];
        sy += this.lmHistory[k][i][1];
      }
      out[i] = [sx / n, sy / n];
    }
    return out;
  }

  _updateDelegateBadge(delegate) {
    const el = this._el("wcDelegateBadge");
    if (!el) return;
    if (!delegate) {
      el.classList.add("hidden");
      el.classList.remove("is-gpu", "is-cpu");
      el.textContent = "";
      return;
    }
    const isGpu = delegate === "GPU";
    el.textContent = isGpu ? "GPU" : "CPU";
    el.classList.remove("hidden", "is-gpu", "is-cpu");
    el.classList.add(isGpu ? "is-gpu" : "is-cpu");
    el.title = isGpu
      ? "MediaPipe FaceLandmarker is running with WebGL GPU acceleration"
      : "MediaPipe FaceLandmarker fell back to CPU WASM (slower frame rate)";
  }

  _isHeadsetInsideOval(lmPx, ovalRx, ovalRy) {
    if (!lmPx || !ovalRx || !ovalRy) return true;
    const cx = this.imgW * 0.5;
    const cy = this.imgH * 0.5;
    const pIdx = lmPx.length >= 478 ? [468, 473] : [33, 263];
    const ax = lmPx[pIdx[0]][0];
    const ay = lmPx[pIdx[0]][1];
    const bx = lmPx[pIdx[1]][0];
    const by = lmPx[pIdx[1]][1];
    const pd = Math.hypot(bx - ax, by - ay);
    if (pd < 12) return false;
    const gx = 0.5 * (ax + bx);
    const gy = 0.5 * (ay + by);
    const hw = pd * 1.15;
    const topY = gy - pd * 0.42;
    const botY = gy + pd * 0.53;
    const vh = botY - topY;
    // Sample 6 perimeter points along the actual rounded VR visor silhouette
    const pts = [
      [gx - hw * 0.86, topY + vh * 0.12],
      [gx + hw * 0.86, topY + vh * 0.12],
      [gx - hw * 0.99, topY + vh * 0.56],
      [gx + hw * 0.99, topY + vh * 0.56],
      [gx - hw * 0.55, botY],
      [gx + hw * 0.55, botY],
    ];
    for (const [px, py] of pts) {
      const dx = (px - cx) / ovalRx;
      const dy = (py - cy) / ovalRy;
      if (dx * dx + dy * dy > 1.38) return false;
    }
    return true;
  }

  _isCenteredInLens(lmPx, ovalRx = null, ovalRy = null) {
    if (ovalRx && ovalRy) {
      const nose = lmPx[4];
      const cx = this.imgW * 0.5;
      const cy = this.imgH * 0.5;
      const nx = (nose[0] - cx) / (ovalRx * 0.68);
      const ny = (nose[1] - cy) / (ovalRy * 0.68);
      if (nx * nx + ny * ny > 1.0) return false;
      return this._isHeadsetInsideOval(lmPx, ovalRx, ovalRy);
    }
    const nose = lmPx[4];
    const rx = Math.abs(nose[0] / this.imgW - 0.5);
    const ry = Math.abs(nose[1] / this.imgH - 0.5);
    const lim = IS_IOS_OR_MOBILE ? 0.36 : 0.30;
    return rx <= lim && ry <= lim;
  }

  _isNeutralExpression(blend) {
    if (!blend) return true;
    const smile = Math.max(blend.mouthSmileLeft || 0, blend.mouthSmileRight || 0);
    const jaw = blend.jawOpen || 0;
    const browUp = blend.browInnerUp || 0;
    return smile < 0.38 && jaw < 0.25 && browUp < 0.48;
  }

  _grabCurrentFrameToOffscreen() {
    if (!this.video || this.video.readyState < 2) return;
    if (this.unflipPreMirroredSource) {
      this.offCtx.save();
      this.offCtx.translate(this.imgW, 0);
      this.offCtx.scale(-1, 1);
      this.offCtx.drawImage(this.video, 0, 0, this.imgW, this.imgH);
      this.offCtx.restore();
    } else {
      this.offCtx.drawImage(this.video, 0, 0, this.imgW, this.imgH);
    }
  }

  _syncOverlayCanvasDpr() {
    if (!this.canvas || !this.ctx || !this.imgW || !this.imgH) return;
    const rect = this.canvas.getBoundingClientRect();
    const dpr = Math.min(window.devicePixelRatio || 1, 2);
    const targetW = Math.max(1, Math.round((rect.width || this.imgW) * dpr));
    const targetH = Math.max(1, Math.round((rect.height || this.imgH) * dpr));
    if (this.canvas.width !== targetW || this.canvas.height !== targetH) {
      this.canvas.width = targetW;
      this.canvas.height = targetH;
    }
    this.ctx.setTransform(targetW / this.imgW, 0, 0, targetH / this.imgH, 0, 0);
    this.ctx.clearRect(0, 0, this.imgW, this.imgH);
  }

  _drawMirroredBase() {
    const ctx = this.ctx;
    ctx.save();
    if (this.mirrorPreview !== false) {
      ctx.translate(this.imgW, 0);
      ctx.scale(-1, 1);
    }
    ctx.drawImage(this.offCanvas, 0, 0, this.imgW, this.imgH);
    ctx.restore();
  }

  _mx(rawX) {
    return this.mirrorPreview !== false ? (this.imgW - rawX) : rawX;
  }

  _drawAnimatedChevrons(ctx, originX, originY, dir, count, size, phase01, accentColor) {
    // Draw 1..3 crisp animated chevron arrowheads sweeping straight along dir ("left"|"right"|"up"|"down")
    const dx = dir === "right" ? 1 : dir === "left" ? -1 : 0;
    const dy = dir === "down" ? 1 : dir === "up" ? -1 : 0;
    const step = size * 0.92;
    const drift = Math.sin(phase01 * Math.PI * 2) * (size * 0.24);
    const arm = size * 0.68;

    ctx.save();
    ctx.lineCap = "round";
    ctx.lineJoin = "round";
    for (let i = 0; i < count; i++) {
      // Traveling wave brightens chevron 0 -> 1 -> 2 outward in the turn direction!
      const wave = 0.5 + 0.5 * Math.sin((phase01 - i * 0.18) * Math.PI * 2);
      const alpha = 0.36 + 0.64 * wave;
      const dist = i * step + drift;
      const tipX = originX + dx * (dist + arm * 0.5);
      const tipY = originY + dy * (dist + arm * 0.5);
      // Perpendicular vector
      const px = -dy;
      const py = dx;
      const p1x = tipX - dx * arm + px * arm * 0.85;
      const p1y = tipY - dy * arm + py * arm * 0.85;
      const p2x = tipX - dx * arm - px * arm * 0.85;
      const p2y = tipY - dy * arm - py * arm * 0.85;

      // Dark halo for contrast on bright backgrounds
      ctx.beginPath();
      ctx.moveTo(p1x, p1y);
      ctx.lineTo(tipX, tipY);
      ctx.lineTo(p2x, p2y);
      ctx.lineWidth = Math.max(5.5, size * 0.36);
      ctx.strokeStyle = `rgba(6, 12, 19, ${(0.72 * alpha).toFixed(2)})`;
      ctx.stroke();

      ctx.lineWidth = Math.max(2.8, size * 0.20);
      ctx.strokeStyle = accentColor.replace("ALPHA", alpha.toFixed(2));
      ctx.stroke();
    }
    ctx.restore();
  }

  _drawOverlayLabel(ctx, text, x, y, fontPx, fillStyle, maxWidth = null) {
    ctx.save();
    ctx.font = `bold ${fontPx}px system-ui, -apple-system, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    ctx.lineJoin = "round";
    ctx.lineWidth = Math.max(3, fontPx * 0.24);
    ctx.strokeStyle = "rgba(6, 12, 19, 0.88)";
    const glowActive = document.body.classList.contains("is-third-eye-glow") && /third eye/i.test(String(text || ""));
    if (glowActive) {
      ctx.shadowColor = "rgba(0, 245, 212, 0.96)";
      ctx.shadowBlur = Math.max(12, Math.round(fontPx * 0.72));
    }
    if (maxWidth && maxWidth > 0) {
      ctx.strokeText(text, x, y, maxWidth);
      ctx.fillStyle = glowActive ? "#c4fff6" : fillStyle;
      ctx.fillText(text, x, y, maxWidth);
    } else {
      ctx.strokeText(text, x, y);
      ctx.fillStyle = glowActive ? "#c4fff6" : fillStyle;
      ctx.fillText(text, x, y);
    }
    ctx.restore();
  }

  _drawFlashBadge(ctx, text, cx, cy, fontPx) {
    ctx.save();
    ctx.font = `700 ${fontPx}px system-ui, -apple-system, sans-serif`;
    ctx.textAlign = "center";
    ctx.textBaseline = "middle";
    const padX = Math.round(fontPx * 0.9);
    const padY = Math.round(fontPx * 0.48);
    const tw = ctx.measureText(text).width + padX * 2;
    const th = fontPx + padY * 2;
    const x = cx - tw * 0.5;
    const y = cy - th * 0.5;
    const r = Math.min(th * 0.5, 16);
    ctx.beginPath();
    ctx.moveTo(x + r, y);
    ctx.lineTo(x + tw - r, y);
    ctx.quadraticCurveTo(x + tw, y, x + tw, y + r);
    ctx.lineTo(x + tw, y + th - r);
    ctx.quadraticCurveTo(x + tw, y + th, x + tw - r, y + th);
    ctx.lineTo(x + r, y + th);
    ctx.quadraticCurveTo(x, y + th, x, y + th - r);
    ctx.lineTo(x, y + r);
    ctx.quadraticCurveTo(x, y, x + r, y);
    ctx.closePath();
    ctx.fillStyle = "rgba(4, 38, 28, 0.90)";
    ctx.fill();
    ctx.lineWidth = 2.5;
    ctx.strokeStyle = "#00f0b5";
    ctx.stroke();
    ctx.fillStyle = "#d1fae5";
    ctx.fillText(text, cx, cy);
    ctx.restore();
  }

  _drawVrHeadsetGuide(ctx, cx, cy, ovalRx, ovalRy, lineW, lmPx, fontPx, isOutOfOval = false) {
    let hasFace = false;
    let gx = cx;
    let hw = ovalRx * 0.73;
    let topY = cy - ovalRy * 0.44;
    let topMidY = cy - ovalRy * 0.47;
    let botY = cy + ovalRy * 0.035;
    let noseY = cy - ovalRy * 0.14;

    if (lmPx) {
      const pIdx = lmPx.length >= 478 ? [468, 473] : [33, 263];
      const ax = this._mx(lmPx[pIdx[0]][0]);
      const ay = lmPx[pIdx[0]][1];
      const bx = this._mx(lmPx[pIdx[1]][0]);
      const by = lmPx[pIdx[1]][1];
      const pupilDist = Math.hypot(bx - ax, by - ay);
      if (pupilDist >= 12) {
        hasFace = true;
        gx = 0.5 * (ax + bx);
        const gy = 0.5 * (ay + by);
        // Scale outer visor half-width & vertical bounds directly from live pixel pupil distance
        hw = pupilDist * 1.15;
        topY = gy - pupilDist * 0.42;
        topMidY = gy - pupilDist * 0.45;
        botY = gy + pupilDist * 0.53;
        noseY = gy + pupilDist * 0.25;
      }
    }

    const vh = botY - topY;
    const cornerY = topY + vh * 0.12;
    const upperSideY = topY + vh * 0.46;
    const midSideY = topY + vh * 0.76;

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(gx, topMidY);
    // Top bar -> upper-right corner
    ctx.bezierCurveTo(
      gx + hw * 0.44, topMidY,
      gx + hw * 0.74, topY,
      gx + hw * 0.86, cornerY,
    );
    // Upper-right shoulder -> outer right edge
    ctx.bezierCurveTo(
      gx + hw * 0.99, topY + vh * 0.24,
      gx + hw * 1.00, upperSideY,
      gx + hw * 0.97, midSideY,
    );
    // Lower-right cheek -> bottom-right lobe
    ctx.bezierCurveTo(
      gx + hw * 0.94, botY + vh * 0.02,
      gx + hw * 0.72, botY + vh * 0.10,
      gx + hw * 0.48, botY - vh * 0.02,
    );
    // Right inner sweep -> nose bridge arch apex
    ctx.bezierCurveTo(
      gx + hw * 0.29, botY - vh * 0.12,
      gx + hw * 0.18, noseY,
      gx, noseY,
    );
    // Mirror: nose bridge arch apex -> bottom-left lobe
    ctx.bezierCurveTo(
      gx - hw * 0.18, noseY,
      gx - hw * 0.29, botY - vh * 0.12,
      gx - hw * 0.48, botY - vh * 0.02,
    );
    // Bottom-left lobe -> outer left edge
    ctx.bezierCurveTo(
      gx - hw * 0.72, botY + vh * 0.10,
      gx - hw * 0.94, botY + vh * 0.02,
      gx - hw * 0.97, midSideY,
    );
    // Outer left edge -> upper-left corner
    ctx.bezierCurveTo(
      gx - hw * 1.00, upperSideY,
      gx - hw * 0.99, topY + vh * 0.24,
      gx - hw * 0.86, cornerY,
    );
    // Upper-left corner -> top bar
    ctx.bezierCurveTo(
      gx - hw * 0.74, topY,
      gx - hw * 0.44, topMidY,
      gx, topMidY,
    );
    ctx.closePath();

    // Brand purple translucent tint (shifts warm amber if visor slips outside the dashed oval!)
    if (isOutOfOval && hasFace) {
      ctx.fillStyle = "rgba(255, 195, 65, 0.14)";
    } else {
      ctx.fillStyle = hasFace ? "rgba(110, 37, 148, 0.14)" : "rgba(110, 37, 148, 0.25)";
    }
    ctx.fill();

    ctx.lineJoin = "round";
    ctx.lineWidth = lineW + 2.4;
    ctx.strokeStyle = "rgba(12, 34, 49, 0.55)";
    ctx.stroke();

    ctx.shadowColor = isOutOfOval && hasFace ? "rgba(255, 195, 65, 0.85)" : "rgba(110, 37, 148, 0.88)";
    ctx.shadowBlur = hasFace ? 10 : 14;
    ctx.lineWidth = lineW;
    ctx.strokeStyle = isOutOfOval && hasFace
      ? "rgba(255, 209, 102, 0.94)"
      : (hasFace ? "rgba(196, 142, 240, 0.82)" : "rgba(196, 142, 240, 0.95)");
    ctx.stroke();
    ctx.restore();

    if (!hasFace) {
      this._drawOverlayLabel(
        ctx,
        "ALIGN EYES HERE",
        cx,
        cy - ovalRy * 0.24,
        Math.max(10, Math.round(fontPx * 0.88)),
        "#e6cbff",
      );
    }
  }

  _renderLiveOverlay(lmPx, pose, blend) {
    const ctx = this.ctx;
    // Transparent DPR-scaled vector overlay on top of hardware-accelerated mirrored <video>
    this._syncOverlayCanvasDpr();

    const cx = this.imgW * 0.5;
    const cy = this.imgH * 0.5;
    const minDim = Math.min(this.imgW, this.imgH);
    const isCompact = IS_IOS_OR_MOBILE || window.innerWidth <= 720 || this.imgW < this.imgH;
    const dispW = this.canvas?.clientWidth || this.imgW;
    const cssScale = Math.max(0.25, Math.min(1.5, dispW / Math.max(this.imgW, 1)));

    const doneLW = Math.max(5, Math.min(10, Math.round(minDim * (isCompact ? 0.013 : 0.012))));
    const idleLW = Math.max(3, Math.round(doneLW * 0.52));
    const fontPx = Math.max(
      11,
      Math.min(Math.round(minDim * 0.034), Math.round((isCompact ? 10.5 : 12) / cssScale)),
    );
    const edgePad = Math.max(10, Math.round(minDim * 0.024));

    let rx = Math.min(this.imgW * (isCompact ? 0.24 : 0.26), this.imgH * 0.24);
    let ry = Math.min(this.imgH * (isCompact ? 0.28 : 0.31), this.imgW * 0.34);

    // Compute 4-axis guide geometry for "poses" so nested horizontal side arcs + animated arrows always fit inside canvas
    const availX = Math.max(40, cx - rx - edgePad);
    const availY = Math.max(36, cy - ry - edgePad);
    const chevSize = Math.max(12, Math.min(22, Math.round(minDim * (isCompact ? 0.032 : 0.030))));
    const arcGap0 = Math.max(12, Math.min(24, availX * 0.14));
    const arcStep = Math.max(11, Math.min(26, (availX - arcGap0 - chevSize * 2.9) / 2.2));
    const sideOffsets = [arcGap0, arcGap0 + arcStep, arcGap0 + arcStep * 2];
    const sideRadii = sideOffsets.map((off) => rx + off);
    const vertGap = Math.max(12, Math.min(24, availY * 0.32));
    const vertArcR = ry + vertGap;

    // Scale oval cleanly per multi-distance card shot (clamped inside canvas bounds with padding)
    const cardShotIdx = this.retakeSingleShotIdx !== null ? this.retakeSingleShotIdx : this.activeCardShotIdx;
    const cardTarget = CARD_SHOT_TARGETS[cardShotIdx] || CARD_SHOT_TARGETS[0];
    const ovalPad = Math.max(edgePad + 14, 24);
    const ovalRx = this.phase === "card_live" ? Math.min(cx - ovalPad, rx * cardTarget.scale) : rx;
    const ovalRy = this.phase === "card_live" ? Math.min(cy - ovalPad, ry * cardTarget.scale) : ry;

    ctx.save();

    // Sharp-cutoff studio-navy portrait veil: keeps face & shoulders clear while solidly masking room background
    if (this.bgVeilEnabled !== false) {
      const veilCy = cy + ovalRy * 0.28;
      const veilRx = this.phase === "poses"
        ? Math.min(cx * 0.94, Math.max(ovalRx * 1.72, sideRadii[2] + chevSize * 2.2))
        : Math.min(cx * 0.86, ovalRx * 1.66);
      const veilTopTarget = Math.max(edgePad + fontPx * 2.4, (cy - ovalRy) * 0.62);
      const veilRy = Math.max(ovalRy * 1.48, veilCy - veilTopTarget);
      const veilScaleY = Math.max(0.5, veilRy / Math.max(1, veilRx));
      const innerR = Math.max(24, veilRx * 0.78);
      const outerR = Math.max(innerR + 22, veilRx);
      ctx.save();
      ctx.translate(cx, veilCy);
      ctx.scale(1, veilScaleY);
      const veilGrad = ctx.createRadialGradient(0, 0, innerR, 0, 0, outerR);
      const vc = this.ringLightEnabled ? this._ringLightRgbTriplet() : "10, 24, 36";
      veilGrad.addColorStop(0.0, `rgba(${vc}, 0)`);
      veilGrad.addColorStop(0.45, `rgba(${vc}, 0.28)`);
      veilGrad.addColorStop(0.82, `rgba(${vc}, 0.88)`);
      veilGrad.addColorStop(1.0, `rgba(${vc}, 1)`);
      ctx.fillStyle = veilGrad;
      ctx.fillRect(-cx - 2, -(veilCy / veilScaleY) - 2, this.imgW + 4, (this.imgH / veilScaleY) + 4);
      ctx.restore();
    }

    // Centered oval framing guide (glows emerald when headset sits cleanly inside oval AND in target distance band!)
    let ovalDistOk = true;
    let ovalCenteredOk = true;
    if (this.phase === "card_live" && lmPx) {
      const spNow = Math.hypot(lmPx[263][0] - lmPx[33][0], lmPx[263][1] - lmPx[33][1]);
      ovalDistOk = this._evaluateShotDistance(cardShotIdx, spNow).status === "ok";
      ovalCenteredOk = this._isCenteredInLens(lmPx, ovalRx, ovalRy);
    } else if (lmPx) {
      ovalCenteredOk = this._isCenteredInLens(lmPx);
    }
    ctx.strokeStyle = lmPx && ovalCenteredOk && ovalDistOk ? "rgba(0, 230, 185, 0.85)" : "rgba(255, 195, 65, 0.82)";
    ctx.lineWidth = isCompact ? 2.5 : 3;
    ctx.setLineDash([10, 7]);
    ctx.beginPath();
    ctx.ellipse(cx, cy, ovalRx, ovalRy, 0, 0, Math.PI * 2);
    ctx.stroke();
    ctx.setLineDash([]);

    if (this.phase === "card_live") {
      const now = performance.now();
      const inFlash = now < this.cardAutoFlashUntil;
      const btn = this._el("btnWcCaptureCard");

      // Show fixed purple VR headset silhouette when scanner first opens,
      // then take it down as soon as Shot 1 capture / ball sequence starts.
      const showVrGuide = (
        cardShotIdx === 0
        && !this.cardAutoArmed
        && this.retakeSingleShotIdx === null
        && !this._capturingCard
      );
      if (showVrGuide) {
        this._drawVrHeadsetGuide(
          ctx,
          cx,
          cy,
          ovalRx,
          ovalRy,
          isCompact ? 2.6 : 3.4,
          lmPx,
          fontPx,
          !!lmPx && !ovalCenteredOk,
        );
      }

      if (lmPx) {
        const lEye = lmPx[263];
        const rEye = lmPx[33];
        const eyeSpan = Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]);
        const fx = this._mx(0.5 * (lEye[0] + rEye[0]));
        const eyeMidY = 0.5 * (lEye[1] + rEye[1]);
        // Rigid eye-line anchor (zero lag, zero jump when raising eyebrows!)
        const gBrowY = eyeMidY - eyeSpan * 0.28;
        const gEyeSpan = eyeSpan;
        const isSph = this._isSphereMode();
        const isDot = this._isThirdEyeMode();
        const holdLabel = isDot
          ? (cardShotIdx === 0 ? `STARE INTO THE THIRD EYE DOT ON SCREEN` : cardTarget.label)
          : isSph
            ? (cardShotIdx === 0 ? `HOLD Ø${this.sphereDiameterMm.toFixed(0)}MM BALL · STARE AT THE DOT ON SCREEN` : cardTarget.label)
            : cardTarget.label;
        const shotPrompt = isDot && cardShotIdx === 0
          ? "Shot 1/3 (Normal): Press flat base of Third Eye ball against forehead (top tab only), stare at the Third Eye dot on screen & hold steady..."
          : isSph && cardShotIdx === 0
            ? "Shot 1/3 (Normal): Press flat base of calibration ball against forehead (top tab only), stare at the dot on screen & hold steady..."
            : cardTarget.prompt;

        if (isSph) {
          const sr = Math.max(12, Math.min(this.imgW * 0.20, 0.5 * gEyeSpan * (this.sphereDiameterMm / 88.0)));
          const sy = Math.max(sr + 28, gBrowY - sr * 1.05);
          ctx.strokeStyle = "#00e5c0";
          ctx.lineWidth = 2.5;
          ctx.beginPath();
          ctx.arc(fx, sy, sr, 0, Math.PI * 2);
          ctx.stroke();
          // Glowing Third Eye gaze target dot right at the center of the forehead ball guide!
          ctx.beginPath();
          ctx.arc(fx, sy, isDot ? Math.max(4.5, sr * 0.16) : Math.max(3.0, sr * 0.10), 0, Math.PI * 2);
          ctx.fillStyle = isDot ? "rgba(0, 240, 208, 0.85)" : "rgba(0, 240, 208, 0.55)";
          ctx.fill();
          if (isDot) {
            ctx.beginPath();
            ctx.arc(fx, sy, Math.max(2.0, sr * 0.07), 0, Math.PI * 2);
            ctx.fillStyle = "#081018";
            ctx.fill();
          }
          // Subtle top paddle-tab silhouette outline showing handle pointing up
          const tw = sr * 0.70;
          const th = sr * 0.85;
          ctx.strokeStyle = "rgba(0, 229, 192, 0.42)";
          ctx.lineWidth = 1.8;
          ctx.beginPath();
          ctx.moveTo(fx - tw * 0.5, sy - sr * 0.94);
          ctx.lineTo(fx - tw * 0.5, sy - sr - th + tw * 0.5);
          ctx.arc(fx, sy - sr - th + tw * 0.5, tw * 0.5, Math.PI, 0, false);
          ctx.lineTo(fx + tw * 0.5, sy - sr * 0.94);
          ctx.stroke();
        } else {
          const cw = gEyeSpan * 0.96;
          const ch = cw / CARD_ASPECT;
          const fy = gBrowY - ch * 0.54;
          ctx.strokeStyle = "#00e5c0";
          ctx.lineWidth = 2.5;
          ctx.strokeRect(fx - cw * 0.5, fy - ch * 0.5, cw, ch);
        }

        // Large centered top instruction banner well above the dashed face oval
        const topBannerFontPx = Math.max(16, Math.round(fontPx * (isCompact ? 1.28 : 1.52)));
        const ovalTopGap = Math.max(0, cy - ovalRy);
        const topBannerY = Math.max(
          edgePad + topBannerFontPx * 0.72,
          Math.min(ovalTopGap * 0.48, edgePad + topBannerFontPx * 1.15),
        );
        this._drawOverlayLabel(
          ctx,
          holdLabel,
          cx,
          topBannerY,
          topBannerFontPx,
          "#9fffe8",
          Math.max(120, this.imgW - edgePad * 2.5),
        );

        // Zero-lag crisp pupil dots straight from full-res MediaPipe video inference
        const pIdx = lmPx.length >= 478 ? [468, 473] : [33, 263];
        ctx.fillStyle = "#00f0ff";
        for (const id of pIdx) {
          ctx.beginPath();
          ctx.arc(this._mx(lmPx[id][0]), lmPx[id][1], 4.5, 0, Math.PI * 2);
          ctx.fill();
        }

        // Two-sided distance band (shows "TOO FAR", "✓ RIGHT THERE", or "TOO CLOSE" + live gauge bar!)
        const distInfo = this._evaluateShotDistance(cardShotIdx, eyeSpan);
        const distOk = distInfo.status === "ok";

        const centeredOk = ovalCenteredOk;
        const levelOk = pose && Math.abs(pose.yawDeg) < 11 && Math.abs(pose.pitchDeg) < 14;
        const eyesOk = areEyesOpen(lmPx);
        const velOk = this._motionVelocityPx() <= (IS_IOS_OR_MOBILE ? 3.8 : 2.3);
        const isRetake = this.retakeSingleShotIdx !== null;
        const retakeGraceDone = !isRetake || now >= this.retakeReadyAt;
        const autoAllowed = this.cardAutoArmed && (isRetake ? retakeGraceDone : cardShotIdx > 0);
        const steadyOk = autoAllowed && centeredOk && levelOk && eyesOk && distOk && velOk && !inFlash && !this._capturingCard;

        // Disable/grey out manual capture button once the 3-shot auto sequence has started
        if (btn) {
          const seqRunning = this.cardAutoArmed || this.cardShots.some(Boolean) || this._capturingCard;
          btn.disabled = seqRunning;
          btn.classList.toggle("btn-ready-breathe", !seqRunning && !this._capturingCard);
        }

        const cueY = Math.min(
          this.imgH - edgePad - fontPx * 0.55,
          Math.max(cy + ovalRy + Math.max(28, fontPx * 1.6), this.imgH - edgePad - fontPx * 0.85),
        );
        const gaugeY = cueY - Math.max(24, fontPx * 1.45);

        if (distInfo.hasGauge) {
          const barW = Math.max(130, Math.min(240, Math.round(this.imgW * (isCompact ? 0.34 : 0.22))));
          this._drawDistanceGauge(ctx, cx, gaugeY, barW, distInfo, fontPx);
        }

        if (steadyOk) {
          if (!this.cardAutoHoldStart) this.cardAutoHoldStart = now;
          const holdProgress = Math.min(1.0, (now - this.cardAutoHoldStart) / 850.0);

          // Glowing emerald-cyan progress arc right along the oval perimeter
          const startAng = -Math.PI * 0.5;
          const endAng = startAng + holdProgress * Math.PI * 2;
          ctx.save();
          ctx.lineCap = "round";
          ctx.beginPath();
          ctx.ellipse(cx, cy, ovalRx, ovalRy, 0, startAng, endAng);
          ctx.lineWidth = (isCompact ? 5.5 : 7.0) + 3.0;
          ctx.strokeStyle = "rgba(4, 24, 22, 0.72)";
          ctx.stroke();

          ctx.shadowColor = "#00f5d4";
          ctx.shadowBlur = 14;
          ctx.beginPath();
          ctx.ellipse(cx, cy, ovalRx, ovalRy, 0, startAng, endAng);
          ctx.lineWidth = isCompact ? 5.5 : 7.0;
          ctx.strokeStyle = "#00f5c4";
          ctx.stroke();
          ctx.restore();

          this._drawOverlayLabel(ctx, "✓ RIGHT THERE · HOLD STEADY...", cx, cueY, Math.max(10, fontPx), "#6ee7d2");
          this._setStatus(`Shot ${cardShotIdx + 1}/3 (${cardTarget.tabShort}): Right there! Hold steady - auto-capturing...`);

          if (holdProgress >= 1.0) {
            this.cardAutoHoldStart = 0;
            this._captureCardFrame(true);
          }
        } else {
          this.cardAutoHoldStart = 0;
          if (!this._capturingCard) {
            const isDot = this._isThirdEyeMode();
            const holdInstr = isDot
              ? "Press the Third Eye Tool flat on your forehead (hold top tab only)"
              : (isSph ? "Hold the 40 mm ball gently against your forehead (top tab only)" : "Hold the card flat on your forehead");
            const gazeInstr = isDot ? "stare at the dot on screen" : "look naturally at the screen";
            if (inFlash && this.cardAutoFlashText) {
              this._setStatus(`${this.cardAutoFlashText} - ${shotPrompt}`);
            } else if (!centeredOk) {
              this._drawOverlayLabel(ctx, "CENTER YOUR FACE IN THE OVAL", cx, cueY, Math.max(11, fontPx), "#ffd166");
              this._setStatus("Center your face cleanly inside the dashed oval.");
            } else if (!distOk) {
              this._drawOverlayLabel(ctx, distInfo.cue, cx, cueY, Math.max(11, fontPx), "#ffd166");
              const moveMsg = distInfo.status === "too_far"
                ? "Too far back - lean closer into the green bar"
                : "Too close - lean back into the green bar";
              this._setStatus(`Shot ${cardShotIdx + 1}/3 (${cardTarget.tabShort}): ${moveMsg} (auto-captures when steady, or press Space).`);
            } else if (!autoAllowed) {
              const actionTxt = isRetake
                ? (IS_IOS_OR_MOBILE ? "hold steady or tap Capture" : "hold steady or press Space")
                : (IS_IOS_OR_MOBILE ? "tap Start 3-Shot Capture" : "click Start 3-Shot Capture or press Space");
              if (!levelOk) {
                this._setStatus(`${holdInstr} and ${gazeInstr}.`);
              } else {
                this._drawOverlayLabel(ctx, "✓ GREAT DISTANCE · READY", cx, cueY, Math.max(10, fontPx), "#6ee7d2");
                this._setStatus(`Ready! ${holdInstr}, ${gazeInstr}, then ${actionTxt}.`);
              }
            } else if (!levelOk) {
              this._setStatus(`Shot ${cardShotIdx + 1}/3 (${cardTarget.tabShort}): ${holdInstr} and ${gazeInstr}.`);
            } else if (!eyesOk) {
              this._setStatus(`Shot ${cardShotIdx + 1}/3 (${cardTarget.tabShort}): Keep both eyes open and ${gazeInstr}.`);
            } else {
              this._drawOverlayLabel(ctx, "✓ GREAT DISTANCE · HOLD STILL", cx, cueY, Math.max(10, fontPx), "#6ee7d2");
              this._setStatus(`Shot ${cardShotIdx + 1}/3 (${cardTarget.tabShort}): ${holdInstr} and ${gazeInstr} - hold steady to auto-capture.`);
            }
          }
        }
      } else {
        this.cardAutoHoldStart = 0;
        if (!this._capturingCard) {
          if (btn) btn.disabled = true;
          this._setStatus("Position your face inside the oval (glasses off, hair pulled back).");
        }
      }

      // Brief green confirmation flash badge after Shot 1 & Shot 2 auto-advance
      if (inFlash && this.cardAutoFlashText) {
        const badgeY = Math.min(this.imgH - edgePad - fontPx * 1.6, cy + ovalRy * 0.56);
        this._drawFlashBadge(ctx, this.cardAutoFlashText, cx, badgeY, Math.max(12, Math.round(fontPx * 1.05)));
      }
    }

    if (this.phase === "poses") {
      const animT = (performance.now() % 1150) / 1150;
      const pulse = 0.5 + 0.5 * Math.sin(animT * Math.PI * 2);
      const nextTarget = POSE_TARGETS.find((t) => !this.capturedViews.has(t.id) && this._isPoseUnlocked(t.id));
      const curPass = Math.min(this.posePassTarget, this.completedPosePasses.length + 1);
      const inPassTransition = performance.now() < this._passTransitionUntil;
      // Top-left corner badge (kept cleanly clear of the top-center "✓ UP" pose arc!)
      this._drawOverlayLabel(
        ctx,
        `PASS ${curPass} / ${this.posePassTarget}`,
        Math.max(edgePad + fontPx * 4.2, this.imgW * 0.095),
        edgePad + fontPx * 0.95,
        Math.max(10, Math.round(fontPx * 0.95)),
        this.completedPosePasses.length > 0 ? "#6ee7d2" : "#7ef2da",
      );

      // Center oval turns solid green once "front" is captured, or softly pulses when Center is next
      if (this.capturedViews.has("front")) {
        ctx.strokeStyle = "#00e5a8";
        ctx.lineWidth = isCompact ? 3 : 4;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx, ry, 0, 0, Math.PI * 2);
        ctx.stroke();
      } else if (nextTarget?.id === "front") {
        ctx.strokeStyle = `rgba(0, 240, 208, ${(0.45 + 0.5 * pulse).toFixed(2)})`;
        ctx.lineWidth = isCompact ? 3.5 : 4.5;
        ctx.beginPath();
        ctx.ellipse(cx, cy, rx + 3, ry + 3, 0, 0, Math.PI * 2);
        ctx.stroke();
        this._drawOverlayLabel(ctx, "LOOK STRAIGHT", cx, cy + ry * 0.68, fontPx, "#7ef2da");
      }

      // 1. STRICTLY HORIZONTAL LEFT & RIGHT PROGRESSIVE DEPTH ARCS (3 nested arcs per side centered on eye-line cy!)
      //    Lights up inner -> middle -> outer as you turn straight left/right (never diagonal, zero down-right confusion!)
      const leftIds = ["yaw_L25", "yaw_L50", "profile_L"];
      const rightIds = ["yaw_R25", "yaw_R50", "profile_R"];
      const sideSpan = 0.52; // +/- ~30 deg around strictly horizontal 0 / PI

      const drawSideGroup = (ids, isRight) => {
        const baseAng = isRight ? 0 : Math.PI;
        const allDone = ids.every((id) => this.capturedViews.has(id));
        const activeTierIdx = ids.findIndex((id) => nextTarget && nextTarget.id === id);

        ids.forEach((id, idx) => {
          const done = this.capturedViews.has(id);
          const hold = !done ? (this.poseHoldCounters.get(id) || 0) : 0;
          const isNext = idx === activeTierIdx;
          const off = sideOffsets[idx];
          // Slightly shorten outer arcs so they nest like crisp radar/signal waves following the oval contour
          const halfA = sideSpan * (1.0 - idx * 0.08);
          ctx.beginPath();
          ctx.lineCap = "round";
          ctx.ellipse(cx, cy, rx + off, ry + off, 0, baseAng - halfA, baseAng + halfA);
          if (done) {
            ctx.lineWidth = doneLW;
            ctx.strokeStyle = "#00e5a8";
          } else if (hold > 0) {
            ctx.lineWidth = doneLW + 1;
            ctx.strokeStyle = "#ffd166";
          } else if (isNext) {
            ctx.lineWidth = Math.round(doneLW * 0.92);
            ctx.strokeStyle = `rgba(0, 240, 208, ${(0.42 + 0.52 * pulse).toFixed(2)})`;
          } else {
            ctx.lineWidth = idleLW;
            ctx.strokeStyle = "rgba(180, 200, 220, 0.30)";
          }
          ctx.stroke();
        });

        // Clean axis label ("LEFT" / "RIGHT") placed neatly below/outside the side stack
        const sign = isRight ? 1 : -1;
        const outerX = cx + sign * (sideRadii[2] + doneLW + 8);
        const dirName = isRight ? "right" : "left";

        // Draw animated sweeping horizontal chevrons pointing strictly straight left or straight right!
        if (activeTierIdx >= 0) {
          const nChev = activeTierIdx + 1; // 1 -> 2 -> 3 chevrons as turn gets deeper!
          const chevPad = edgePad + (nChev * 0.95 + 0.55) * chevSize;
          const chevStartX = Math.max(
            chevPad,
            Math.min(this.imgW - chevPad, outerX + sign * (chevSize * 0.55)),
          );
          this._drawAnimatedChevrons(ctx, chevStartX, cy, dirName, nChev, chevSize, animT, "rgba(0, 245, 212, ALPHA)");
          const lblY = Math.min(this.imgH - fontPx - edgePad, cy + ry * 0.62);
          const lblX = Math.max(46, Math.min(this.imgW - 46, cx + sign * Math.min(sideRadii[1], cx - 48)));
          this._drawOverlayLabel(ctx, nextTarget.cue.toUpperCase(), lblX, lblY, Math.max(10, fontPx - 1), "#7ef2da");
        } else {
          const lbl = allDone ? (isRight ? "✓ RIGHT" : "✓ LEFT") : (isRight ? "RIGHT" : "LEFT");
          const lblX = Math.max(36, Math.min(this.imgW - 36, outerX + sign * (fontPx * 1.4)));
          this._drawOverlayLabel(
            ctx,
            lbl,
            lblX,
            cy,
            fontPx,
            allDone ? "#6ee7d2" : "rgba(210, 225, 240, 0.72)",
          );
        }
      };

      drawSideGroup(leftIds, false);
      drawSideGroup(rightIds, true);

      // 2. STRICTLY VERTICAL TOP ("UP") & BOTTOM ("DOWN") PITCH ARCS (locked until Left/Right finish; then Up -> Down!)
      const vertSegs = [
        { id: "pitch_up",   dir: "up",   ang: -Math.PI / 2, lbl: "UP" },
        { id: "pitch_down", dir: "down", ang:  Math.PI / 2, lbl: "DOWN" },
      ];
      const vHalfA = 0.46;
      for (const vs of vertSegs) {
        const done = this.capturedViews.has(vs.id);
        const unlocked = this._isPoseUnlocked(vs.id);
        const hold = !done && unlocked ? (this.poseHoldCounters.get(vs.id) || 0) : 0;
        const isNext = unlocked && nextTarget && nextTarget.id === vs.id;
        ctx.beginPath();
        ctx.lineCap = "round";
        ctx.ellipse(cx, cy, rx + vertGap, ry + vertGap, 0, vs.ang - vHalfA, vs.ang + vHalfA);
        if (done) {
          ctx.lineWidth = doneLW;
          ctx.strokeStyle = "#00e5a8";
        } else if (!unlocked) {
          ctx.lineWidth = Math.max(2, idleLW - 1);
          ctx.strokeStyle = "rgba(148, 163, 184, 0.14)";
        } else if (hold > 0) {
          ctx.lineWidth = doneLW + 1;
          ctx.strokeStyle = "#ffd166";
        } else if (isNext) {
          ctx.lineWidth = Math.round(doneLW * 0.92);
          ctx.strokeStyle = `rgba(0, 240, 208, ${(0.42 + 0.52 * pulse).toFixed(2)})`;
        } else {
          ctx.lineWidth = idleLW;
          ctx.strokeStyle = "rgba(180, 200, 220, 0.30)";
        }
        ctx.stroke();

        const sgnY = vs.dir === "down" ? 1 : -1;
        if (isNext) {
          const chevY = Math.max(
            edgePad + chevSize * 1.6,
            Math.min(this.imgH - edgePad - chevSize * 1.6, cy + sgnY * (vertArcR + doneLW + chevSize * 0.45)),
          );
          this._drawAnimatedChevrons(ctx, cx, chevY, vs.dir, 2, chevSize * 0.9, animT, "rgba(0, 245, 212, ALPHA)");
          const cueLblY = cy + sgnY * (vertArcR - fontPx * 1.15);
          this._drawOverlayLabel(ctx, vs.dir === "up" ? "TILT UP" : "TILT DOWN", cx, cueLblY, Math.max(10, fontPx - 1), "#7ef2da");
        } else {
          const lblY = Math.max(
            edgePad + fontPx * 0.6,
            Math.min(this.imgH - edgePad - fontPx * 0.6, cy + sgnY * (vertArcR + doneLW + fontPx * 0.85)),
          );
          const txt = done ? `✓ ${vs.lbl}` : (unlocked ? vs.lbl : `🔒 ${vs.lbl}`);
          this._drawOverlayLabel(
            ctx,
            txt,
            cx,
            lblY,
            fontPx,
            done ? "#6ee7d2" : (unlocked ? "rgba(210, 225, 240, 0.72)" : "rgba(148, 163, 184, 0.42)"),
          );
        }
      }

      if (lmPx) {
        // Subtle green landmark dots across brow, nose bridge, and cheeks
        ctx.fillStyle = "rgba(0, 229, 175, 0.72)";
        const showIds = [4, 6, 9, 10, 33, 133, 263, 362, 70, 105, 107, 300, 334, 336, 127, 356, 50, 280];
        for (const id of showIds) {
          ctx.beginPath();
          ctx.arc(this._mx(lmPx[id][0]), lmPx[id][1], 3, 0, Math.PI * 2);
          ctx.fill();
        }
      }

      if (inPassTransition && this._passFlashText) {
        this._drawFlashBadge(ctx, this._passFlashText, cx, cy + ry * 0.52, Math.max(12, Math.round(fontPx * 1.02)));
        this._setStatus(
          `Pass ${this.completedPosePasses.length}/${this.posePassTarget} captured! Starting Pass ${curPass}/${this.posePassTarget} - look straight ahead...`,
        );
      } else if (!lmPx) {
        this._setStatus(`Pass ${curPass}/${this.posePassTarget}: Keep your face visible inside the oval.`);
      } else if (!this._isNeutralExpression(blend)) {
        this._setStatus(`Pass ${curPass}/${this.posePassTarget}: Relax your face (neutral expression - no smiling or raising eyebrows).`);
      } else if (nextTarget) {
        const extraHint =
          nextTarget.dir === "left" || nextTarget.dir === "right"
            ? " (keep head level, turn straight to the side)"
            : "";
        this._setStatus(`Pass ${curPass}/${this.posePassTarget} - Next: ${nextTarget.label}${extraHint}`);
      } else {
        this._setStatus(`All ${this.posePassTarget} passes captured! Solving & averaging your 3D face...`);
      }

      // Peripheral-vision wide inward-blooming neon-emerald edge glow when Left (3/3) or Right (3/3) turn completes
      const flashNow = performance.now();
      if (this._posePeripheralFlashUntil && flashNow < this._posePeripheralFlashUntil) {
        const elapsed = flashNow - (this._posePeripheralFlashStart || flashNow);
        const dur = Math.max(1, this._posePeripheralFlashUntil - (this._posePeripheralFlashStart || flashNow));
        const tNorm = Math.max(0, Math.min(1, elapsed / dur));
        const flashAlpha = tNorm < 0.25 ? 1.0 : Math.pow(1.0 - (tNorm - 0.25) / 0.75, 1.45);
        const w = this.imgW;
        const h = this.imgH;
        const glowX = Math.max(54, Math.round(w * 0.14));
        const glowY = Math.max(46, Math.round(h * 0.16));
        const aEdge = (0.82 * flashAlpha).toFixed(3);
        const aMid = (0.34 * flashAlpha).toFixed(3);
        ctx.save();
        // Left inward bloom
        const gL = ctx.createLinearGradient(0, 0, glowX, 0);
        gL.addColorStop(0, `rgba(16, 255, 148, ${aEdge})`);
        gL.addColorStop(0.42, `rgba(0, 245, 140, ${aMid})`);
        gL.addColorStop(1, "rgba(0, 245, 140, 0)");
        ctx.fillStyle = gL;
        ctx.fillRect(0, 0, glowX, h);
        // Right inward bloom
        const gR = ctx.createLinearGradient(w, 0, w - glowX, 0);
        gR.addColorStop(0, `rgba(16, 255, 148, ${aEdge})`);
        gR.addColorStop(0.42, `rgba(0, 245, 140, ${aMid})`);
        gR.addColorStop(1, "rgba(0, 245, 140, 0)");
        ctx.fillStyle = gR;
        ctx.fillRect(w - glowX, 0, glowX, h);
        // Top inward bloom
        const gT = ctx.createLinearGradient(0, 0, 0, glowY);
        gT.addColorStop(0, `rgba(16, 255, 148, ${aEdge})`);
        gT.addColorStop(0.42, `rgba(0, 245, 140, ${aMid})`);
        gT.addColorStop(1, "rgba(0, 245, 140, 0)");
        ctx.fillStyle = gT;
        ctx.fillRect(0, 0, w, glowY);
        // Bottom inward bloom
        const gB = ctx.createLinearGradient(0, h, 0, h - glowY);
        gB.addColorStop(0, `rgba(16, 255, 148, ${aEdge})`);
        gB.addColorStop(0.42, `rgba(0, 245, 140, ${aMid})`);
        gB.addColorStop(1, "rgba(0, 245, 140, 0)");
        ctx.fillStyle = gB;
        ctx.fillRect(0, h - glowY, w, glowY);
        // Crisp bright inner rim
        const rimLW = Math.max(6, Math.round(minDim * 0.011));
        ctx.strokeStyle = `rgba(110, 255, 185, ${(0.98 * flashAlpha).toFixed(3)})`;
        ctx.lineWidth = rimLW;
        ctx.strokeRect(rimLW * 0.5, rimLW * 0.5, w - rimLW, h - rimLW);
        ctx.restore();
      }
    }

    ctx.restore();
  }

  _snapCardEdgesNow() {
    if (!this.cardFrozenImage) return;
    if (this._isSphereMode()) {
      if (!this.sphereCircle) return;
      const prev = { ...this.sphereCircle };
      const snap1 = snapSphereCircleSubpixel(this.cardFrozenImage, this.sphereCircle, 14);
      if (snap1.accepted) {
        const snap2 = snapSphereCircleSubpixel(this.cardFrozenImage, snap1.circle, 5);
        const fin = snap2.accepted && snap2.inliers >= snap1.inliers * 0.85 ? snap2 : snap1;
        this.sphereCircleBeforeSnap = prev;
        this.sphereCircle = fin.circle;
        const dotRes = this._isSphereMode() ? detectSphereCenterDot(this.cardFrozenImage, fin.circle) : null;
        const irisRes = this._isThirdEyeMode() ? detectSphereIrisEllipse(this.cardFrozenImage, fin.circle, dotRes) : null;
        const activeShot = this.cardShots[this.activeCardShotIdx];
        if (activeShot) {
          activeShot.sphereCircleBeforeSnap = prev;
          activeShot.sphereCircle = fin.circle;
          activeShot.sphereDot = dotRes;
          activeShot.sphereIris = irisRes;
          activeShot.ballPose = this._measureBallPose(this.cardFrozenImage, fin.circle, dotRes);
        }
        this._el("btnWcUndoSnap")?.classList.remove("hidden");
        const pct = Math.round((fin.circle.inlierFrac || 0) * 100);
        this._setStatus(
          `Shot #${this.activeCardShotIdx + 1}: Snapped sphere silhouette (${pct}% 360° fit, r=${fin.circle.r.toFixed(1)} px)! Verify the cyan circle & Locked IPD below.`,
        );
        this._drawFrozenCardAdjust();
      } else {
        this._setStatus("Sphere silhouette had low contrast or was too far from the circle - drag closer first, then click Snap Circle.");
      }
      return;
    }

    if (!this.cardCorners) return;
    const prev = this.cardCorners.map((p) => [p[0], p[1]]);
    // 2-pass coarse (14 px) -> tight sub-pixel (5 px) edge snap
    const snap1 = snapCardQuadSubpixel(this.cardFrozenImage, this.cardCorners, 14);
    if (snap1.accepted) {
      const snap2 = snapCardQuadSubpixel(this.cardFrozenImage, snap1.corners, 5);
      const finalSnap = snap2.accepted && snap2.snappedEdges >= snap1.snappedEdges ? snap2 : snap1;
      this.cardCornersBeforeSnap = prev;
      this.cardCorners = finalSnap.corners;
      const activeShot = this.cardShots[this.activeCardShotIdx];
      if (activeShot) {
        activeShot.cornersBeforeSnap = prev;
        activeShot.corners = finalSnap.corners;
      }
      this._el("btnWcUndoSnap")?.classList.remove("hidden");
      this._setStatus(
        finalSnap.snappedEdges === 4
          ? `Shot #${this.activeCardShotIdx + 1}: Snapped all 4 straight edges (sub-pixel)! Verify the cyan outline & Locked IPD below.`
          : `Shot #${this.activeCardShotIdx + 1}: Snapped ${finalSnap.snappedEdges}/4 straight edges - drag any low-contrast corner with the 3× loupe.`,
      );
      this._drawFrozenCardAdjust();
    } else {
      this._setStatus("Card edges had low contrast or were too far from the handles - drag closer first, then click Snap Edges.");
    }
  }

  _renderCardStepPips() {
    const host = this._el("wcCardStepPips");
    const targetIdx = this.retakeSingleShotIdx !== null ? this.retakeSingleShotIdx : this.activeCardShotIdx;
    if (host) {
      host.innerHTML = CARD_SHOT_TARGETS.map((t, idx) => {
        const shot = this.cardShots[idx];
        const isActive = idx === targetIdx;
        const isDone = !!shot && !isActive;
        const cls = isActive ? "wc-shot-pip active" : isDone ? "wc-shot-pip done" : "wc-shot-pip";
        const dot = isDone ? "✓" : (isActive ? "●" : "○");
        return `<span class="${cls}">${dot} ${t.tabShort}</span>`;
      }).join('<span style="opacity:0.45;">→</span>');
    }
    const btn = this._el("btnWcCaptureCard");
    if (btn) {
      const spaceHint = IS_IOS_OR_MOBILE ? "" : " (Space)";
      const seqRunning = this.cardAutoArmed || this.cardShots.some(Boolean);
      if (seqRunning) {
        btn.disabled = true;
        btn.classList.remove("btn-ready-breathe");
        btn.textContent = `Auto-capturing ${targetIdx + 1}/3...`;
      } else {
        btn.textContent = `Start 3-Shot Capture${spaceHint}`;
      }
    }
    const resetLiveBtn = this._el("btnWcLiveResetShots");
    if (resetLiveBtn) {
      const hasAnyProgress = this.cardShots.some(Boolean) || this.retakeSingleShotIdx !== null || this.cardAutoArmed;
      resetLiveBtn.classList.toggle("hidden", !hasAnyProgress);
    }
  }

  _computeCardShotsConsensus() {
    const items = CARD_SHOT_TARGETS.map((t, idx) => {
      const shot = this.cardShots[idx];
      if (!shot) return null;
      const metrics = this._evaluateShotMetrics(shot);
      if (!metrics) return null;
      let excluded = false;
      let outlierReason = null;
      const isThirdEyeShot = shot.refType === "sphere_dot";
      const missingDot = !shot.sphereDot?.detected;
      const missingIris = !shot.sphereIris?.detected;
      const bareForeheadThirdEye = isThirdEyeShot && missingIris && (missingDot || !shot.autoDetected || (metrics.inlierFrac || 0) < 0.65);
      const missingGeneralSphere = metrics.isSphere && missingDot && (metrics.inlierFrac || 0) < 0.60;
      if (bareForeheadThirdEye || missingGeneralSphere) {
        excluded = true;
        outlierReason = "no_tool";
      } else if (!metrics.ipdOk || metrics.estIpdMm === null) {
        excluded = true;
        outlierReason = "bad_ipd";
      } else if (!metrics.isSphere && metrics.ratio < 1.52) {
        excluded = true;
        outlierReason = "ratio_low";
      } else if (metrics.isSphere && (!metrics.ratioOk || (metrics.inlierFrac || 0) < 0.45)) {
        excluded = true;
        outlierReason = "fit_low";
      }
      return { idx, target: t, shot, metrics, excluded, outlierReason };
    });

    // Third Eye v2.1: drop a shaky-silhouette ball shot ONLY when at least one other shot has a clean fit
    const cleanBall = items.filter((it) => it && !it.excluded && it.metrics.ballFitRmsPx != null && it.metrics.ballFitRmsPx <= 1.3);
    if (cleanBall.length >= 1) {
      for (const it of items) {
        if (it && !it.excluded && it.metrics.ballFitRmsPx != null && it.metrics.ballFitRmsPx > 1.3) {
          it.excluded = true;
          it.outlierReason = "fit_low";
        }
      }
    }

    const isSphConsensus = this._isSphereMode();
    const valid = items.filter((it) => it && !it.excluded);
    if (valid.length >= 3) {
      const med = medianOf(valid.map((it) => it.metrics.estIpdMm));
      const devThresh = isSphConsensus ? 0.90 : 1.5;
      const pairThresh = isSphConsensus ? 0.65 : 1.4;
      for (const it of valid) {
        const dev = Math.abs(it.metrics.estIpdMm - med);
        if (dev > devThresh) {
          const others = valid.filter((o) => o !== it).map((o) => o.metrics.estIpdMm);
          const othersSpread = Math.max(...others) - Math.min(...others);
          if (othersSpread <= pairThresh) {
            it.excluded = true;
            it.outlierReason = "outlier";
          }
        }
      }
    }

    const inliers = items.filter((it) => it && !it.excluded);
    const inlierCount = inliers.length;
    let lockedFarIpdMm = null;
    let spreadMm = 0.0;
    if (inlierCount > 0) {
      const vals = inliers.map((it) => it.metrics.estIpdMm);
      lockedFarIpdMm = medianOf(vals);
      spreadMm = vals.length >= 2 ? (Math.max(...vals) - Math.min(...vals)) : 0.0;
    }

    let bestInlierIdx = -1;
    if (inliers.length > 0) {
      let bestScore = Infinity;
      for (const it of inliers) {
        const distMed = Math.abs(it.metrics.estIpdMm - lockedFarIpdMm);
        const qualErr = it.metrics.isSphere
          ? (1.0 - Math.min(1.0, it.metrics.inlierFrac || 0))
          : Math.abs(it.metrics.ratio - CARD_ASPECT);
        const score = distMed * 2.0 + (it.metrics.ratioOk ? 0 : 1.5) + qualErr;
        if (score < bestScore) {
          bestScore = score;
          bestInlierIdx = it.idx;
        }
      }
    } else {
      const firstAny = items.find((it) => !!it);
      bestInlierIdx = firstAny ? firstAny.idx : 0;
    }

    const greenMaxSpread = isSphConsensus ? 0.95 : 1.5;
    const yellowMaxSpread = 1.5;
    const hasWarning = inlierCount < 2 || spreadMm > greenMaxSpread;
    let trafficState = "red";
    if (inlierCount === 3 && spreadMm <= greenMaxSpread) {
      trafficState = "green";
    } else if ((inlierCount === 3 && spreadMm <= yellowMaxSpread) || (inlierCount === 2 && spreadMm <= greenMaxSpread)) {
      trafficState = "yellow";
    }
    const badItem = items.find((it) => it && it.excluded);
    const badShotIdx = badItem ? badItem.idx : -1;

    return { items, inliers, inlierCount, lockedFarIpdMm, spreadMm, hasWarning, bestInlierIdx, trafficState, badShotIdx };
  }

  _retakeSingleCardShot(idx) {
    if (idx < 0 || idx >= CARD_SHOT_TARGETS.length) return;
    this.activeCardShotIdx = idx;
    if (this.cardShots[idx]) {
      this.cardShots[idx].frozenImage = null;
      this.cardShots[idx] = null;
    }
    this.retakeSingleShotIdx = idx;
    this.retakeReadyAt = performance.now() + 900;
    this.cardFrozenImage = null;
    this.cardAutoArmed = true;
    this.cardAutoHoldStart = 0;
    this._el("btnWcUndoSnap")?.classList.add("hidden");
    this._setPhase("card_live");
  }

  _drawShotThumbCanvas(canvas, shot) {
    if (!canvas || !shot?.frozenImage) return;
    const img = shot.frozenImage;
    const iw = img.width;
    const ih = img.height;
    const cw = canvas.width;
    const ch = canvas.height;
    const tctx = canvas.getContext("2d");
    if (!tctx) return;

    // Crop tightly around forehead tool + both eyes
    const lm = shot.lmPx;
    let sx = iw * 0.25, sy = ih * 0.12, sw = iw * 0.5, sh = ih * 0.42;
    if (lm && lm[33] && lm[263]) {
      const midX = 0.5 * (lm[33][0] + lm[263][0]);
      const eyeY = 0.5 * (lm[33][1] + lm[263][1]);
      const span = Math.max(Math.hypot(lm[263][0] - lm[33][0], lm[263][1] - lm[33][1]), 50);
      sw = Math.min(iw, span * 2.1);
      sh = sw * (ch / cw);
      sx = Math.max(0, Math.min(iw - sw, midX - sw * 0.5));
      sy = Math.max(0, Math.min(ih - sh, eyeY - sh * 0.72));
    }

    // Use reusable scratch canvas to draw cropped & mirrored thumbnail
    if (!this._thumbScratch) {
      this._thumbScratch = document.createElement("canvas");
    }
    if (this._thumbScratch.width !== iw || this._thumbScratch.height !== ih) {
      this._thumbScratch.width = iw;
      this._thumbScratch.height = ih;
    }
    const sctx = this._thumbScratch.getContext("2d");
    sctx.putImageData(img, 0, 0);

    tctx.save();
    tctx.clearRect(0, 0, cw, ch);
    tctx.translate(cw, 0);
    tctx.scale(-1, 1);
    tctx.drawImage(this._thumbScratch, sx, sy, sw, sh, 0, 0, cw, ch);
    tctx.restore();
  }

  _updateRetakeButtonLabel() {
    const retakeBtn = this._el("btnWcCardRetake");
    if (retakeBtn) {
      retakeBtn.textContent = `↺ Retake Shot #${this.activeCardShotIdx + 1}`;
    }
  }

  _syncActiveCardShotToFields(idx) {
    const shot = this.cardShots[idx];
    if (!shot) return;
    this.activeCardShotIdx = idx;
    this.cardFrozenImage = shot.frozenImage;
    this.cardCorners = shot.corners || null;
    this.cardCornersBeforeSnap = shot.cornersBeforeSnap || null;
    this.sphereCircle = shot.sphereCircle || null;
    this.sphereCircleBeforeSnap = shot.sphereCircleBeforeSnap || null;
    this.cardLmPx = shot.lmPx;
    this.cardPose = shot.pose;
    const hasUndo = this._isSphereMode() ? !!this.sphereCircleBeforeSnap : !!this.cardCornersBeforeSnap;
    this._el("btnWcUndoSnap")?.classList.toggle("hidden", !hasUndo);
  }

  _enterCardAdjust(selectedIdx) {
    this._lastShotTabsHtml = "";
    this._syncActiveCardShotToFields(selectedIdx);
    this._syncCardBlurButton();
    this._syncGazeModeButton();
    this._updateRetakeButtonLabel();
    this._setPhase("card_adjust");
    const consensus = this._computeCardShotsConsensus();
    const isSph = this._isSphereMode();
    const hasHeadTurn = this.completedPosePasses.length > 0 || this.capturedViews.size >= 4;
    if (hasHeadTurn && consensus.trafficState === "green" && consensus.lockedFarIpdMm !== null) {
      this._setStatus(`Scale locked cleanly (Δ${consensus.spreadMm.toFixed(1)} mm) - building 3D face scan...`);
      this._drawFrozenCardAdjust();
      setTimeout(() => {
        if (this.phase === "card_adjust") this._confirmCardAndAdvance();
      }, 450);
      return;
    }
    if (consensus.trafficState === "green" && consensus.lockedFarIpdMm !== null) {
      this._setStatus(`Scale locked at ${consensus.lockedFarIpdMm.toFixed(1)} mm. Click Build 3D Face Scan or open Adjust to fine-tune.`);
    } else {
      this._setStatus(
        isSph
          ? "Drag the circle or eye markers to fix them, or redo all 3 shots."
          : "Drag the corners or eye markers to fix them, or redo all 3 shots.",
      );
    }
    this._drawFrozenCardAdjust();
  }

  async _captureCardFrame(isAuto = false) {
    if (!this.latestLmPx || this._capturingCard) return;
    this._capturingCard = true;
    this.cardAutoHoldStart = 0;
    const capBtn = this._el("btnWcCaptureCard");
    if (capBtn) capBtn.disabled = true;

    const shotIdx = this.retakeSingleShotIdx !== null ? this.retakeSingleShotIdx : this.activeCardShotIdx;
    const target = CARD_SHOT_TARGETS[shotIdx] || CARD_SHOT_TARGETS[0];

    try {
      // Calmest eyes-open frame picker (both desktop & mobile): samples up to ~240 ms and locks onto
      // the sharpest, lowest-motion frame with BOTH eyes cleanly open (never locks mid-blink!)
      this._setStatus(`Shot ${shotIdx + 1}/3 (${target.tabShort}): Capturing sharpest eyes-open frame...`);
      const resScale = Math.max(1.0, (this.imgW || 1280) / 1280);
      const calmThresh = (IS_IOS_OR_MOBILE ? 2.4 : 1.7) * resScale;
      const tBestStart = performance.now();
      let bestVel = areEyesOpen(this.latestLmPx) ? this._motionVelocityPx() : 999;
      let bestLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
      let bestPose = this.latestPose ? { ...this.latestPose } : null;
      this._grabCurrentFrameToOffscreen();
      if (bestVel > calmThresh || !areEyesOpen(bestLm)) {
        let prevSeqBest = this._frameSeq;
        while (performance.now() - tBestStart < 240) {
          await new Promise((r) => requestAnimationFrame(r));
          if (!this.modal?.classList.contains("show") || this.phase !== "card_live") return;
          if (this._frameSeq === prevSeqBest || !this.latestLmPx) continue;
          prevSeqBest = this._frameSeq;
          if (!areEyesOpen(this.latestLmPx)) continue;
          const vel = this._motionVelocityPx();
          if (vel < bestVel) {
            bestVel = vel;
            bestLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
            bestPose = this.latestPose ? { ...this.latestPose } : bestPose;
            this._grabCurrentFrameToOffscreen();
            if (vel <= calmThresh) break;
          }
        }
      }
      const bestImg = this.offCtx.getImageData(0, 0, this.imgW, this.imgH);
      this.latestLmPx = bestLm;

      // Base full frame (single allocation, overwritten in-place in forehead ROI with denoised pixels)
      const baseLm = bestLm;
      const baseImg = bestImg;

      // Center-anchored unclamped forehead + dual-eye ROI (prevents top-left `maxRoiW = 540` right-eye truncation at 1080p/4K!)
      const lEye = baseLm[263];
      const rEye = baseLm[33];
      const eyeSpan = Math.max(Math.hypot(lEye[0] - rEye[0], lEye[1] - rEye[1]), 40);
      const midX = 0.5 * (lEye[0] + rEye[0]);
      const browY = Math.min(baseLm[105][1], baseLm[334][1]);
      const eyeBotY = Math.max(lEye[1], rEye[1]) + eyeSpan * 0.28;
      const estW = Math.min(this.imgW * 0.48, Math.max(eyeSpan * 1.12, 80));
      const estH = estW / CARD_ASPECT;
      const rawX0 = Math.max(0, Math.floor(midX - estW * 1.08));
      const rawY0 = Math.max(0, Math.floor(browY - estH * 1.72));
      const rawX1 = Math.min(this.imgW, Math.ceil(midX + estW * 1.08));
      const rawY1 = Math.min(this.imgH, Math.ceil(Math.max(browY + estH * 0.40, eyeBotY)));
      const maxRoiW = Math.min(this.imgW, IS_IOS_OR_MOBILE ? 1440 : 1920);
      const maxRoiH = Math.min(this.imgH, IS_IOS_OR_MOBILE ? 1080 : 1440);
      const cxRoi = 0.5 * (rawX0 + rawX1);
      const cyRoi = 0.5 * (rawY0 + rawY1);
      const rw = Math.min(maxRoiW, Math.max(0, rawX1 - rawX0));
      const rh = Math.min(maxRoiH, Math.max(0, rawY1 - rawY0));
      const rx0 = Math.max(0, Math.min(this.imgW - rw, Math.round(cxRoi - 0.5 * rw)));
      const ry0 = Math.max(0, Math.min(this.imgH - rh, Math.round(cyRoi - 0.5 * rh)));

      let nAcc = 1;
      const burstPLx = [];
      const burstPLy = [];
      const burstPRx = [];
      const burstPRy = [];
      const burstPoses = [];
      if (bestPose && Number.isFinite(bestPose.yawDeg) && Number.isFinite(bestPose.pitchDeg)) {
        burstPoses.push(bestPose);
      }
      const burstLookIn = [];
      const burstLookDown = [];
      const recordGazeBlend = (bl) => {
        if (!bl) return;
        const li = 0.5 * ((bl.eyeLookInLeft || 0) + (bl.eyeLookInRight || 0));
        const ld = 0.5 * ((bl.eyeLookDownLeft || 0) + (bl.eyeLookDownRight || 0));
        if (Number.isFinite(li)) burstLookIn.push(li);
        if (Number.isFinite(ld)) burstLookDown.push(ld);
      };
      recordGazeBlend(this.latestBlend);
      const idxSideL0 = irisIndicesForSide(baseLm, "L")?.cIdx ?? 473;
      const idxSideR0 = irisIndicesForSide(baseLm, "R")?.cIdx ?? 468;
      const collectPupilSample = (frameImg, frameLm) => {
        if (!frameLm || frameLm.length < 478 || !areEyesOpen(frameLm)) return;
        const idL = irisIndicesForSide(frameLm, "L")?.cIdx ?? idxSideL0;
        const idR = irisIndicesForSide(frameLm, "R")?.cIdx ?? idxSideR0;
        const rL = refinePupilSubpixel(frameImg, frameLm, "L") || frameLm[idL];
        const rR = refinePupilSubpixel(frameImg, frameLm, "R") || frameLm[idR];
        if (rL && Number.isFinite(rL[0] + rL[1])) {
          burstPLx.push(rL[0]);
          burstPLy.push(rL[1]);
        }
        if (rR && Number.isFinite(rR[0] + rR[1])) {
          burstPRx.push(rR[0]);
          burstPRy.push(rR[1]);
        }
      };
      collectPupilSample(baseImg, baseLm);

      if (rw >= 40 && rh >= 30 && this.video && this.video.readyState >= 2) {
        const objWord = this._isSphereMode() ? "sphere" : "card";
        this._setStatus(`Shot ${shotIdx + 1}/3 (${target.tabShort}): Hold still (~0.25s) - aligning sharp 5-of-8 ${objWord} burst...`);

        // Do NOT toggle UVC focusMode/exposureMode manual<->continuous mid-sequence:
        // on Linux V4L2/UVC webcams, unlocking continuous AF/AE after Shot #1 triggers focus-breathing hunt into Shot #2!
        {
          const scoreSharpness = (rgba) => {
            let sum = 0, cnt = 0;
            const stride = 4;
            for (let y = stride; y < rh - stride; y += stride) {
              const row = y * rw * 4;
              for (let x = stride; x < rw - stride; x += stride) {
                const p = row + x * 4;
                const gx = rgba[p + 4 + 1] - rgba[p - 4 + 1];
                const gy = rgba[p + rw * 4 + 1] - rgba[p - rw * 4 + 1];
                sum += gx * gx + gy * gy;
                cnt++;
              }
            }
            return cnt > 0 ? sum / cnt : 0;
          };

          // Translational sub-pixel (0.25 px) SSD registration around upper-face landmark displacement
          const estimateShiftSSD = (refRgba, curRgba, initDx, initDy) => {
            const xLo = Math.max(8, Math.floor(rw * 0.22));
            const xHi = Math.min(rw - 9, Math.ceil(rw * 0.78));
            const yLo = Math.max(8, Math.floor(rh * 0.14));
            const yHi = Math.min(rh - 9, Math.ceil(rh * 0.76));
            if (xHi - xLo < 16 || yHi - yLo < 16) return { dx: initDx, dy: initDy, residPx: 0 };

            const sampleG = (buf, fx, fy) => {
              const ix = Math.floor(fx), iy = Math.floor(fy);
              if (ix < 0 || iy < 0 || ix >= rw - 1 || iy >= rh - 1) return -1;
              const ax = fx - ix, ay = fy - iy;
              const p00 = (iy * rw + ix) * 4 + 1;
              const p10 = p00 + 4;
              const p01 = p00 + rw * 4;
              const p11 = p01 + 4;
              return (1 - ax) * ((1 - ay) * buf[p00] + ay * buf[p01]) + ax * ((1 - ay) * buf[p10] + ay * buf[p11]);
            };

            let bestDx = Math.max(-4.0, Math.min(4.0, initDx));
            let bestDy = Math.max(-4.0, Math.min(4.0, initDy));
            for (const [rad, step] of [[1.5, 0.5], [0.5, 0.25]]) {
              let minSsd = Infinity;
              let pickX = bestDx, pickY = bestDy;
              for (let oy = -rad; oy <= rad + 1e-6; oy += step) {
                for (let ox = -rad; ox <= rad + 1e-6; ox += step) {
                  const tx = bestDx + ox, ty = bestDy + oy;
                  let ssd = 0, cnt = 0;
                  for (let y = yLo; y <= yHi; y += 4) {
                    const row = y * rw * 4 + 1;
                    for (let x = xLo; x <= xHi; x += 4) {
                      const gCur = sampleG(curRgba, x + tx, y + ty);
                      if (gCur < 0) continue;
                      const d = gCur - refRgba[row + x * 4];
                      ssd += d * d;
                      cnt++;
                    }
                  }
                  if (cnt >= 32 && ssd / cnt < minSsd) {
                    minSsd = ssd / cnt;
                    pickX = tx;
                    pickY = ty;
                  }
                }
              }
              bestDx = pickX;
              bestDy = pickY;
            }
            const residPx = Math.hypot(bestDx - initDx, bestDy - initDy);
            return { dx: bestDx, dy: bestDy, residPx };
          };

          const refRoi = this.offCtx.getImageData(rx0, ry0, rw, rh);
          const burstPool = [
            {
              rgba: refRoi.data,
              lm: baseLm.map((p) => [p[0], p[1]]),
              sharp: scoreSharpness(refRoi.data),
              dx: 0.0,
              dy: 0.0,
              isRef: true,
            },
          ];

          // Collect up to 7 additional steady eyes-open frames (8 total candidates -> sharpest 5 aligned, max ~300 ms)
          const tStart = performance.now();
          let prevSeq = this._frameSeq;
          const maxRawFrames = 8;
          while (burstPool.length < maxRawFrames && performance.now() - tStart < 300) {
            await new Promise((r) => requestAnimationFrame(r));
            if (!this.modal?.classList.contains("show") || this.phase !== "card_live") return;
            if (this._frameSeq === prevSeq) continue;
            prevSeq = this._frameSeq;
            const curLm = this.latestLmPx;
            if (!curLm) break;
            if (!areEyesOpen(curLm)) continue;
            const dxLm = ((curLm[33][0] - baseLm[33][0]) + (curLm[263][0] - baseLm[263][0]) + (curLm[168][0] - baseLm[168][0])) / 3.0;
            const dyLm = ((curLm[33][1] - baseLm[33][1]) + (curLm[263][1] - baseLm[263][1]) + (curLm[168][1] - baseLm[168][1])) / 3.0;
            const maxMotion = Math.max(
              Math.hypot(curLm[33][0] - baseLm[33][0], curLm[33][1] - baseLm[33][1]),
              Math.hypot(curLm[263][0] - baseLm[263][0], curLm[263][1] - baseLm[263][1]),
              Math.hypot(curLm[4][0] - baseLm[4][0], curLm[4][1] - baseLm[4][1]),
            );
            if (maxMotion > (IS_IOS_OR_MOBILE ? 3.2 : 2.35) * resScale) continue;

            this._grabCurrentFrameToOffscreen();
            const roiImg = this.offCtx.getImageData(rx0, ry0, rw, rh);
            const reg = estimateShiftSSD(refRoi.data, roiImg.data, dxLm, dyLm);
            // Residual gate (`<= 1.0 px`): drop frames where forehead tool slipped relative to skull landmarks!
            if (reg.residPx > 1.0) continue;

            if (curLm.length >= 478) {
              const shiftedLm = curLm.map((pt) => [pt[0] - rx0, pt[1] - ry0]);
              const idL = irisIndicesForSide(shiftedLm, "L")?.cIdx ?? idxSideL0;
              const idR = irisIndicesForSide(shiftedLm, "R")?.cIdx ?? idxSideR0;
              const rL = refinePupilSubpixel(roiImg, shiftedLm, "L");
              const rR = refinePupilSubpixel(roiImg, shiftedLm, "R");
              burstPLx.push((rL ? rL[0] + rx0 : curLm[idL][0]) - reg.dx);
              burstPLy.push((rL ? rL[1] + ry0 : curLm[idL][1]) - reg.dy);
              burstPRx.push((rR ? rR[0] + rx0 : curLm[idR][0]) - reg.dx);
              burstPRy.push((rR ? rR[1] + ry0 : curLm[idR][1]) - reg.dy);
            }
            recordGazeBlend(this.latestBlend);
            if (this.latestPose && Number.isFinite(this.latestPose.yawDeg) && Number.isFinite(this.latestPose.pitchDeg)) {
              burstPoses.push({ ...this.latestPose });
            }
            burstPool.push({
              rgba: roiImg.data,
              lm: curLm.map((p) => [p[0] - reg.dx, p[1] - reg.dy]),
              pose: this.latestPose ? { ...this.latestPose } : null,
              sharp: scoreSharpness(roiImg.data),
              dx: reg.dx,
              dy: reg.dy,
              isRef: false,
            });
          }

          // Keep sharpest 5 of 8 frames (always retaining Frame 0 reference coordinate anchor)
          let chosen = burstPool;
          if (burstPool.length > 5) {
            const others = burstPool.slice(1).sort((a, b) => b.sharp - a.sharp).slice(0, 4);
            chosen = [burstPool[0], ...others];
          }
          nAcc = chosen.length;

          if (nAcc > 1) {
            const acc = new Float64Array(rw * rh * 3);
            const cntBuf = new Uint8Array(rw * rh);
            const lmAcc = baseLm.map(() => [0, 0]);
            for (const fr of chosen) {
              const src = fr.rgba;
              const dx = fr.dx, dy = fr.dy;
              if (Math.abs(dx) < 1e-4 && Math.abs(dy) < 1e-4) {
                for (let i = 0, p = 0, q = 0; i < rw * rh; i++, p += 4, q += 3) {
                  acc[q] += src[p];
                  acc[q + 1] += src[p + 1];
                  acc[q + 2] += src[p + 2];
                  cntBuf[i]++;
                }
              } else {
                for (let y = 0; y < rh; y++) {
                  const sy = y + dy;
                  const iy = Math.floor(sy);
                  if (iy < 0 || iy >= rh - 1) continue;
                  const fy = sy - iy;
                  for (let x = 0; x < rw; x++) {
                    const sx = x + dx;
                    const ix = Math.floor(sx);
                    if (ix < 0 || ix >= rw - 1) continue;
                    const fx = sx - ix;
                    const w00 = (1 - fx) * (1 - fy), w10 = fx * (1 - fy), w01 = (1 - fx) * fy, w11 = fx * fy;
                    const p00 = (iy * rw + ix) * 4;
                    const p10 = p00 + 4, p01 = p00 + rw * 4, p11 = p01 + 4;
                    const idx = y * rw + x;
                    const q = idx * 3;
                    acc[q] += w00 * src[p00] + w10 * src[p10] + w01 * src[p01] + w11 * src[p11];
                    acc[q + 1] += w00 * src[p00 + 1] + w10 * src[p10 + 1] + w01 * src[p01 + 1] + w11 * src[p11 + 1];
                    acc[q + 2] += w00 * src[p00 + 2] + w10 * src[p10 + 2] + w01 * src[p01 + 2] + w11 * src[p11 + 2];
                    cntBuf[idx]++;
                  }
                }
              }
              for (let i = 0; i < lmAcc.length; i++) {
                lmAcc[i][0] += fr.lm[i][0];
                lmAcc[i][1] += fr.lm[i][1];
              }
            }

            const dst = baseImg.data;
            for (let y = 0; y < rh; y++) {
              let dp = ((ry0 + y) * this.imgW + rx0) * 4;
              let idx = y * rw;
              for (let x = 0; x < rw; x++, dp += 4, idx++) {
                const c = cntBuf[idx];
                if (c > 0) {
                  const q = idx * 3;
                  dst[dp] = Math.round(acc[q] / c);
                  dst[dp + 1] = Math.round(acc[q + 1] / c);
                  dst[dp + 2] = Math.round(acc[q + 2] / c);
                }
              }
            }
            for (let i = 0; i < baseLm.length; i++) {
              baseLm[i][0] = lmAcc[i][0] / nAcc;
              baseLm[i][1] = lmAcc[i][1] / nAcc;
            }
          }
        }
      }

      // Lock sub-pixel burst-median pupils onto proximity-matched baseLm[idxL] / baseLm[idxR]
      if (baseLm.length >= 478) {
        const idxL = irisIndicesForSide(baseLm, "L")?.cIdx ?? 473;
        const idxR = irisIndicesForSide(baseLm, "R")?.cIdx ?? 468;
        const finalL = refinePupilSubpixel(baseImg, baseLm, "L");
        const finalR = refinePupilSubpixel(baseImg, baseLm, "R");
        if (burstPLx.length >= 3 && burstPRx.length >= 3) {
          const medL = [medianOf(burstPLx), medianOf(burstPLy)];
          const medR = [medianOf(burstPRx), medianOf(burstPRy)];
          baseLm[idxL] = finalL ? [0.5 * (medL[0] + finalL[0]), 0.5 * (medL[1] + finalL[1])] : medL;
          baseLm[idxR] = finalR ? [0.5 * (medR[0] + finalR[0]), 0.5 * (medR[1] + finalR[1])] : medR;
        } else {
          if (finalL) baseLm[idxL] = finalL;
          if (finalR) baseLm[idxR] = finalR;
        }
      }

      const gazeStats = {
        lookInAvg: burstLookIn.length ? burstLookIn.reduce((a, b) => a + b, 0) / burstLookIn.length : null,
        lookDownAvg: burstLookDown.length ? burstLookDown.reduce((a, b) => a + b, 0) / burstLookDown.length : null,
      };
      if (burstPoses.length >= 2) {
        const medYaw = medianOf(burstPoses.map((p) => p.yawDeg));
        const medPitch = medianOf(burstPoses.map((p) => p.pitchDeg));
        let ax = 0, ay = 0, az = 0, nAx = 0;
        for (const bp of burstPoses) {
          if (Array.isArray(bp.eyeAxisCv) && bp.eyeAxisCv.length === 3) {
            ax += bp.eyeAxisCv[0];
            ay += bp.eyeAxisCv[1];
            az += bp.eyeAxisCv[2];
            nAx++;
          }
        }
        const axNorm = Math.hypot(ax, ay, az);
        bestPose = {
          ...(bestPose || {}),
          yawDeg: medYaw,
          pitchDeg: medPitch,
          eyeAxisCv: nAx > 0 && axNorm > 0.2 ? [ax / axNorm, ay / axNorm, az / axNorm] : (bestPose?.eyeAxisCv || null),
        };
      }
      // Latch personal coarse 3D geometry ONCE at Shot #1 start (never switch mid-run between Shot #1 and #2/#3!)
      // Always feed personal 22-pt mid-face anchors + personal forehead dz table; only override (f, k1) with
      // coarse camIntrinsics on unknown/low-prior webcams (matched C920/Brio hardware priors stay sharper in Step 2).
      const priorShotPose = lookupWebcamPrior(this.deviceLabel, this.imgW || 1280, this.imgH || 720);
      if (shotIdx === 0 || !this.cardShots.some(Boolean)) {
        if (this._coarseState && this._coarseState.quality_ok) {
          const useCoarseCam = !(priorShotPose.priorWeight >= 0.30);
          this._latchedPersonalGeo = {
            midfaceAnchors: this._coarseState.personal_midface_anchors || null,
            foreheadDzTable: this._coarseState.personal_forehead_dz_table || null,
            camIntrinsics: useCoarseCam ? (this._coarseState.cam_intrinsics || null) : null,
          };
        } else {
          this._latchedPersonalGeo = null;
        }
      }
      const cIntrShot = this._latchedPersonalGeo?.camIntrinsics;
      const midfaceShotPose = solveMidfaceHeadPose(
        baseLm,
        {
          f: cIntrShot && cIntrShot.f > 50 ? cIntrShot.f : priorShotPose.fPxPrior,
          cx: 0.5 * (this.imgW || 1280),
          cy: 0.5 * (this.imgH || 720),
          k1: cIntrShot && Number.isFinite(cIntrShot.k1) ? cIntrShot.k1 : priorShotPose.k1Prior,
        },
        this._latchedPersonalGeo?.midfaceAnchors,
      );
      if (midfaceShotPose) {
        bestPose = midfaceShotPose;
      }
      let shotObj = null;
      if (this._isSphereMode()) {
        this._setStatus(`Shot ${shotIdx + 1}/3 (${target.tabShort}): Measuring calibration ball...`);
        await new Promise((r) => requestAnimationFrame(r));
        const detS = detectForeheadSphere(this.offCanvas, baseLm, this.imgW, this.imgH, this.sphereDiameterMm, baseImg);
        let shotCircle = detS.circle;
        let detDot = null;
        // measureThirdEyeBall runs wide + tight symmetric center-dot detection & inner-ring-first pose solve internally.
        const ballPose = this._measureBallPose(baseImg, shotCircle, null, baseLm);
        if (ballPose) {
          // Sample forehead/ball brightness so dim backlit rooms trigger the lightbulb nudge too
          let lumaSum = 0, lumaN = 0;
          const bdata = baseImg.data, bw = baseImg.width, bh = baseImg.height;
          const bx0 = Math.max(0, Math.floor(shotCircle.cx - shotCircle.r));
          const bx1 = Math.min(bw - 1, Math.ceil(shotCircle.cx + shotCircle.r));
          const by0 = Math.max(0, Math.floor(shotCircle.cy - shotCircle.r));
          const by1 = Math.min(bh - 1, Math.ceil(shotCircle.cy + shotCircle.r));
          for (let yy = by0; yy <= by1; yy += 4) {
            for (let xx = bx0; xx <= bx1; xx += 4) {
              const p = (yy * bw + xx) * 4;
              lumaSum += 0.299 * bdata[p] + 0.587 * bdata[p + 1] + 0.114 * bdata[p + 2];
              lumaN++;
            }
          }
          const meanLuma = lumaN ? lumaSum / lumaN : null;
          this._suggestRingLight(ballPose.medianStepC, meanLuma);
        }
        if (ballPose && ballPose.fittedCircle) {
          if (!shotCircle.manual) {
            const solvedInlier = Math.max(
              Number(shotCircle.inlierFrac) || 0,
              Number.isFinite(ballPose.inlierFrac) ? Number(ballPose.inlierFrac) : 0,
              Number.isFinite(ballPose.octantCov) ? Number(ballPose.octantCov) : 0.85,
            );
            const solvedArc = Math.max(
              Number(shotCircle.arcDeg) || 0,
              Number.isFinite(ballPose.octantCov) ? Number(ballPose.octantCov) * 360.0 : 270.0,
            );
            shotCircle = {
              ...shotCircle,
              ...ballPose.fittedCircle,
              inlierFrac: solvedInlier,
              arcDeg: solvedArc,
              rimPts: ballPose.rimPtsSub,
            };
          }
          if (ballPose.dotUsed && ballPose.dotUsed.detected) {
            detDot = {
              x: ballPose.dotUsed.x,
              y: ballPose.dotUsed.y,
              tiltDeg: Number.isFinite(ballPose.tiltDeg) ? ballPose.tiltDeg : 0,
              detected: true,
            };
          } else if (!shotCircle.manual) {
            detDot = this._isSphereMode() ? detectSphereCenterDot(baseImg, shotCircle) : null;
          }
        } else if (!shotCircle.manual) {
          detDot = this._isSphereMode() ? detectSphereCenterDot(baseImg, shotCircle) : null;
        }
        const detIris = this._isThirdEyeMode()
          ? (ballPose?.innerIris?.detected ? ballPose.innerIris : detectSphereIrisEllipse(baseImg, shotCircle, detDot))
          : null;
        const autoDetFinal = !!(detS.autoDetected || (ballPose && ballPose.fittedCircle));
        if (this.cardShots[shotIdx]) {
          this.cardShots[shotIdx].frozenImage = null;
        }
        shotObj = {
          idx: shotIdx,
          id: target.id,
          label: target.tabShort,
          refType: this.refMode,
          frozenImage: baseImg,
          corners: null,
          cornersBeforeSnap: null,
          sphereCircle: shotCircle,
          sphereCircleBeforeSnap: null,
          sphereDot: detDot,
          sphereIris: detIris,
          ballPose,
          sphereDiameterMm: this.sphereDiameterMm,
          lmPx: baseLm,
          pose: bestPose,
          gazeStats,
          autoDetected: autoDetFinal,
          autoSnapped: autoDetFinal ? 1 : 0,
          nAcc,
        };
      } else {
        this.offCtx.putImageData(baseImg, 0, 0);
        const det = detectForeheadCardQuad(this.offCanvas, baseLm, this.imgW, this.imgH);
        let shotCorners = det.quad;

        // Automatically refine detected quad edges with 2-pass coarse -> sub-pixel straight-line snap!
        let autoSnapped = 0;
        if (det.autoDetected) {
          const snap1 = snapCardQuadSubpixel(baseImg, shotCorners, 14);
          if (snap1.accepted && snap1.snappedEdges >= 3) {
            const snap2 = snapCardQuadSubpixel(baseImg, snap1.corners, 5);
            const bestSnap = snap2.accepted && snap2.snappedEdges >= snap1.snappedEdges ? snap2 : snap1;
            shotCorners = bestSnap.corners;
            autoSnapped = bestSnap.snappedEdges;
          }
        }

        if (this.cardShots[shotIdx]) {
          this.cardShots[shotIdx].frozenImage = null;
        }
        shotObj = {
          idx: shotIdx,
          id: target.id,
          label: target.tabShort,
          refType: "card",
          frozenImage: baseImg,
          corners: shotCorners,
          cornersBeforeSnap: null,
          sphereCircle: null,
          sphereCircleBeforeSnap: null,
          sphereDiameterMm: null,
          lmPx: baseLm,
          pose: bestPose,
          gazeStats,
          autoDetected: det.autoDetected,
          autoSnapped,
          nAcc,
        };
      }
      this.cardShots[shotIdx] = shotObj;

      if (shotIdx === 0) {
        this.baseCardEyeSpan = Math.hypot(baseLm[263][0] - baseLm[33][0], baseLm[263][1] - baseLm[33][1]);
      }

      const m = this._evaluateShotMetrics(shotObj);

      if (this.retakeSingleShotIdx !== null) {
        this.retakeSingleShotIdx = null;
        this._enterCardAdjust(shotIdx);
        return;
      }

      const nextEmpty = this.cardShots.findIndex((s) => !s);
      if (nextEmpty !== -1) {
        this.activeCardShotIdx = nextEmpty;
        this.cardFrozenImage = null;
        this.cardAutoArmed = true;
        this.cardAutoHoldStart = 0;
        this.cardAutoFlashUntil = performance.now() + 950;
        const ipdTxt = m.estIpdMm !== null ? `${m.estIpdMm.toFixed(3)} mm` : "captured";
        this.cardAutoFlashText = `✓ Shot ${shotIdx + 1}/3: ${ipdTxt}`;
        this._renderCardStepPips();
        return;
      }
      this.cardAutoArmed = false;

      // All 3 shots captured -> run consensus & outlier detection, open unified 3-shot review!
      const consensus = this._computeCardShotsConsensus();
      const firstFlagged = consensus.items.find(
        (it) => it && (it.excluded || !it.metrics.ratioOk || !it.metrics.ipdOk),
      );
      const initIdx = firstFlagged
        ? firstFlagged.idx
        : (consensus.bestInlierIdx >= 0 ? consensus.bestInlierIdx : 0);
      this._enterCardAdjust(initIdx);
    } finally {
      this._capturingCard = false;
      if (capBtn && this.phase === "card_live") {
        const seqRunning = this.cardAutoArmed || this.cardShots.some(Boolean);
        capBtn.disabled = seqRunning || !this.latestLmPx;
        capBtn.classList.toggle("btn-ready-breathe", !seqRunning && !!this.latestLmPx);
      }
    }
  }

  _updateCardMetricsReadout() {
    const isSph = this._isSphereMode();
    if (isSph ? !this.sphereCircle : !this.cardCorners) return;
    const effGaze = this._resolveEffectiveGazeMode();
    this._syncGazeModeButton();
    const consensus = this._computeCardShotsConsensus();
    const activeItem = consensus.items[this.activeCardShotIdx];
    const activeShotObj = this.cardShots[this.activeCardShotIdx];
    const m = activeItem
      ? activeItem.metrics
      : (isSph
        ? evaluateSphereMetrics(
            this.sphereCircle,
            this.sphereDiameterMm,
            this.cardLmPx,
            this.imgW,
            this.imgH,
            this.cardPose,
            effGaze.mode,
            activeShotObj?.ballPose || null,
            this.deviceLabel,
          )
        : evaluateCardQuadMetrics(this.cardCorners, this.cardLmPx, this.imgW, this.cardPose, effGaze.mode, this.imgH, this.deviceLabel));

    // 1. Render clickable 3-shot zoomed thumbnail cards (#wcShotTabs) with non-contradictory badges
    const tabsEl = this._el("wcShotTabs");
    if (tabsEl) {
      const html = CARD_SHOT_TARGETS.map((t, idx) => {
        const it = consensus.items[idx];
        const isActive = idx === this.activeCardShotIdx;
        if (!it) {
          return `<button type="button" class="wc-shot-tab${isActive ? " active" : ""}" role="tab" aria-selected="${isActive}" data-shot-idx="${idx}"><canvas class="wc-shot-thumb-canvas" width="108" height="54" data-thumb-idx="${idx}"></canvas><div class="wc-shot-tab-meta">#${idx + 1} ${t.tabShort} · -</div></button>`;
        }
        const sm = it.metrics;
        const noTool = it.outlierReason === "no_tool";
        const ipdStr = noTool ? "No tool" : (sm.estIpdMm !== null ? `${sm.estIpdMm.toFixed(1)} mm` : "Err");
        let stateCls = "ok";
        let badge = "✓";
        if (noTool) {
          stateCls = "outlier";
          badge = "Missing";
        } else if (it.excluded) {
          stateCls = it.outlierReason === "outlier" ? "outlier" : "warn";
          badge = it.outlierReason === "outlier" ? "Off" : "Check";
        } else if (consensus.trafficState === "red") {
          // Never show green ✓ when the shots as a group disagree!
          stateCls = "warn";
          badge = "Check";
        } else if (!sm.ratioOk) {
          stateCls = "warn";
          badge = "Check";
        }
        const cls = `wc-shot-tab${isActive ? " active" : ""} ${stateCls}`;
        return `<button type="button" class="${cls}" role="tab" aria-selected="${isActive}" data-shot-idx="${idx}"><canvas class="wc-shot-thumb-canvas" width="108" height="54" data-thumb-idx="${idx}"></canvas><div class="wc-shot-tab-meta"><span>#${idx + 1} · ${ipdStr}</span><span class="wc-shot-tab-badge">${badge}</span></div></button>`;
      }).join("");
      if (html !== this._lastShotTabsHtml) {
        tabsEl.innerHTML = html;
        this._lastShotTabsHtml = html;
        tabsEl.querySelectorAll("canvas[data-thumb-idx]").forEach((cv) => {
          const idx = Number(cv.dataset.thumbIdx);
          if (this.cardShots[idx]) this._drawShotThumbCanvas(cv, this.cardShots[idx]);
        });
      }
    }

    // 1b. Visual spread strip (#wcSpreadStrip) showing agreement across the 3 shots with zero math
    const spreadEl = this._el("wcSpreadStrip");
    if (spreadEl) {
      const plotted = consensus.items
        .filter((it) => it && it.outlierReason !== "no_tool" && it.metrics?.estIpdMm !== null)
        .map((it) => ({
          idx: it.idx,
          val: it.metrics.estIpdMm,
          cls: it.excluded ? "outlier" : (consensus.trafficState === "red" ? "warn" : "ok"),
        }));
      if (plotted.length >= 2) {
        const vals = plotted.map((p) => p.val);
        const minV = Math.min(...vals);
        const maxV = Math.max(...vals);
        const span = Math.max(maxV - minV, 3.0);
        const pad = span * 0.18;
        const lo = minV - pad;
        const hi = maxV + pad;
        const toPct = (v) => Math.max(5, Math.min(95, ((v - lo) / Math.max(0.01, hi - lo)) * 100));
        const inlierVals = plotted.filter((p) => p.cls !== "outlier").map((p) => p.val);
        const bLo = inlierVals.length >= 2 ? toPct(Math.min(...inlierVals)) : toPct(minV);
        const bHi = inlierVals.length >= 2 ? toPct(Math.max(...inlierVals)) : toPct(maxV);
        const dotsHtml = plotted.map((p) => `<span class="wc-spread-dot ${p.cls}" style="left:${toPct(p.val).toFixed(1)}%" title="Shot #${p.idx + 1}: ${p.val.toFixed(1)} mm">${p.idx + 1}</span>`).join("");
        spreadEl.innerHTML = `<div class="wc-spread-head"><span>${minV.toFixed(1)} mm</span><span>Shot spread: Δ${(maxV - minV).toFixed(1)} mm</span><span>${maxV.toFixed(1)} mm</span></div><div class="wc-spread-track"><div class="wc-spread-rail"></div><div class="wc-spread-band ${consensus.trafficState}" style="left:${bLo.toFixed(1)}%;width:${Math.max(2, bHi - bLo).toFixed(1)}%"></div>${dotsHtml}</div>`;
        spreadEl.classList.remove("hidden");
      } else {
        spreadEl.classList.add("hidden");
      }
    }

    // 2. Traffic-light Verdict Banner (#wcVerifyVerdict) ABOVE the primary button + Known IPD comparison
    const verdictEl = this._el("wcVerifyVerdict");
    const verdictText = this._el("wcVerifyVerdictText");
    const verdictSub = this._el("wcVerifyVerdictSub");
    const knownIpdRaw = this.setupChoice === "none" ? Number(this._el("wcKnownIpd")?.value) : NaN;
    const hasKnownIpd = Number.isFinite(knownIpdRaw) && knownIpdRaw >= 48 && knownIpdRaw <= 80;
    const activeItemNow = consensus.items[this.activeCardShotIdx];
    const reasonText = (it) => {
      if (!it) return "not captured";
      if (it.outlierReason === "no_tool") return "tool not found in this shot";
      if (it.outlierReason === "fit_low") return "edge wasn't clear enough";
      if (it.outlierReason === "ratio_low") return "card looked tilted or cropped";
      return "measured differently from the others";
    };

    if (verdictEl && verdictText) {
      verdictEl.classList.remove("is-green", "is-yellow", "is-red");
      verdictEl.classList.add(`is-${consensus.trafficState}`);
      let subMsg = "";
      if (consensus.trafficState === "green" && consensus.lockedFarIpdMm !== null) {
        verdictText.textContent = `✓ Scale locked · ${consensus.lockedFarIpdMm.toFixed(1)} mm`;
        if (hasKnownIpd) {
          const delta = consensus.lockedFarIpdMm - knownIpdRaw;
          const sign = delta >= 0 ? "+" : "";
          subMsg = `Your known IPD is ${knownIpdRaw.toFixed(1)} mm and this scan measured ${consensus.lockedFarIpdMm.toFixed(1)} mm (${sign}${delta.toFixed(1)} mm).`;
        }
      } else if (consensus.trafficState === "yellow" && consensus.badShotIdx >= 0) {
        const badIt = consensus.items[consensus.badShotIdx];
        if (badIt?.outlierReason === "fit_low") {
          verdictText.textContent = `Shot #${consensus.badShotIdx + 1}'s outline wasn't clear enough.`;
        } else if (badIt?.outlierReason === "no_tool") {
          verdictText.textContent = `Tool wasn't found in Shot #${consensus.badShotIdx + 1}.`;
        } else {
          verdictText.textContent = `Shot #${consensus.badShotIdx + 1} doesn't match the other two (${reasonText(badIt)}).`;
        }
        if (consensus.lockedFarIpdMm !== null) {
          subMsg = `The other 2 shots agree at ${consensus.lockedFarIpdMm.toFixed(1)} mm.`
            + (hasKnownIpd ? ` (Known IPD: ${knownIpdRaw.toFixed(1)} mm)` : "");
        }
      } else if (consensus.trafficState === "yellow" && consensus.lockedFarIpdMm !== null) {
        verdictText.textContent = `Moderate shot spread (Δ${consensus.spreadMm.toFixed(1)} mm) · median ${consensus.lockedFarIpdMm.toFixed(1)} mm`;
        subMsg = "For sub-millimeter precision with the 40 mm ball, redo all 3 shots aiming for Δ0.9 mm or tighter, or continue with the median.";
      } else {
        const validItems = consensus.items.filter(Boolean);
        const noToolCount = validItems.filter((it) => it.outlierReason === "no_tool").length;
        if (validItems.length > 0 && noToolCount === validItems.length) {
          verdictText.textContent = "Tool not found in these shots.";
          subMsg = "Make sure the 40 mm ball is centered on your forehead in even light with the dot facing forward.";
        } else if (noToolCount >= 2) {
          verdictText.textContent = `Tool not found in ${noToolCount} of ${validItems.length} shots.`;
          subMsg = "Make sure the 40 mm ball is centered on your forehead in even light with the dot facing forward.";
        } else {
          verdictText.textContent = "These shots don't agree, so your scale isn't reliable yet.";
          subMsg = isSph
            ? "Keep the ball flat against your forehead, stare at the dot, and hold still during capture."
            : "Keep the card flat and vertical on your forehead (no tilt) in even light.";
          if (this._lightSuggested && !this.ringLightEnabled) {
            subMsg += " Dim light detected - try turning on the Screen Ring-Light (💡) at the top before redoing.";
          }
        }
      }
      if (verdictSub) {
        verdictSub.textContent = subMsg;
        verdictSub.classList.toggle("hidden", !subMsg);
      }
    }

    // 3. Active shot quality pill (#wcCardRatioPill - inside Details)
    const rEl = this._el("wcCardRatioPill");
    if (rEl) {
      const shotNum = this.activeCardShotIdx + 1;
      if (activeItemNow?.outlierReason === "no_tool") {
        rEl.textContent = `Shot #${shotNum}: Tool not found`;
        rEl.classList.remove("ok");
        rEl.classList.add("warn");
      } else if (m.isSphere) {
        const pct = Math.round(Math.min(1, m.inlierFrac || 0) * 100);
        const arcGood = m.ratioOk && (m.inlierFrac || 0) >= 0.50;
        const diamTxt = `Ø${(m.diameterMm || this.sphereDiameterMm).toFixed(1)} mm`;
        const activeShotRef = this.cardShots[this.activeCardShotIdx];
        const dot = activeShotRef?.sphereDot;
        const iris = activeShotRef?.sphereIris;
        const pinchDeg = Number(activeShotRef?.ballPose?.pinchArcDeg) || 0;
        let dotTxt = "";
        if (this._isSphereMode()) {
          if (this._isThirdEyeMode() && dot?.detected && iris?.detected) {
            const maxT = Math.max(dot.tiltDeg, iris.tiltDeg);
            dotTxt = ` · Dot ${dot.tiltDeg.toFixed(1)}° · Iris ${iris.tiltDeg.toFixed(1)}° ${maxT <= 12 ? "✓" : "⚠"}`;
          } else if (dot?.detected) {
            dotTxt = ` · Dot ${dot.tiltDeg.toFixed(1)}° ${dot.tiltDeg <= 12 ? "✓" : "⚠"}`;
          }
          if (pinchDeg >= 50) {
            dotTxt += ` · Finger on rim (${Math.round(pinchDeg)}° masked - hold top tab only) ⚠`;
          }
        }
        rEl.textContent = arcGood
          ? `Shot #${shotNum} ${diamTxt}: ${pct}% arc ✓${dotTxt}`
          : `Shot #${shotNum} ${diamTxt}: ${pct}% arc (low fit)${pinchDeg >= 50 ? " · Finger on rim ⚠" : ""}`;
        rEl.classList.toggle("ok", arcGood && pinchDeg < 50);
        rEl.classList.toggle("warn", !arcGood || pinchDeg >= 50);
      } else {
        const tiltTxt = m.svdTiltDeg >= 8 ? ` · ${m.svdTiltDeg.toFixed(0)}° tilt-comp` : "";
        const warnTxt = m.ratio < 1.52 ? "⚠ (check finger side)" : "⚠ (check corners)";
        rEl.textContent = m.ratioOk
          ? `Shot #${shotNum} Ratio: ${m.ratio.toFixed(2)} ✓${tiltTxt}`
          : `Shot #${shotNum} Ratio: ${m.ratio.toFixed(2)} ${warnTxt}`;
        rEl.classList.toggle("ok", m.ratioOk);
        rEl.classList.toggle("warn", !m.ratioOk);
      }
    }

    // 4. Active shot technical detail pill (#wcCardDetailPill - inside Details)
    const dEl = this._el("wcCardDetailPill");
    if (dEl) {
      if (m.nearIpdMm !== null && m.estDistMm !== null) {
        const parts = [
          `Near: ${m.nearIpdMm.toFixed(3)} mm`,
          `~${Math.round(m.estDistMm / 10)} cm`,
        ];
        if (m.monoOdMm !== null && m.monoOsMm !== null) {
          parts.push(`OD/OS: ${m.monoOdMm.toFixed(3)} / ${m.monoOsMm.toFixed(3)}`);
        }
        dEl.textContent = parts.join(" · ");
        dEl.classList.remove("hidden");
      } else {
        dEl.classList.add("hidden");
      }
    }

    // 5. Traffic-light Adjust drawer & hide irrelevant drawer buttons
    const verifyDrawer = this._el("wcVerifyAdjustDrawer");
    if (verifyDrawer) {
      verifyDrawer.classList.toggle("is-warn", consensus.trafficState !== "green");
      if (!this._verifyDrawerTouched && consensus.trafficState === "green") {
        verifyDrawer.open = false;
      }
    }
    const hintEl = this._el("wcCardAdjustHint");
    if (hintEl) {
      hintEl.textContent = isSph
        ? "Drag the circle or eye markers to fix them, or redo all 3 shots."
        : "Drag the corners or eye markers to fix them, or redo all 3 shots.";
    }
    this._el("btnWcSnapEdges")?.classList.toggle("hidden", activeItemNow?.outlierReason === "no_tool");
    this._el("btnWcCardRetakeAll")?.classList.toggle("hidden", consensus.trafficState !== "green");

    // 6. Traffic-light Primary & Secondary CTA buttons
    const confirmBtn = this._el("btnWcCardConfirm");
    const secondaryBtn = this._el("btnWcCardSecondary");
    if (confirmBtn) {
      confirmBtn.disabled = consensus.items.every((it) => !it);
      confirmBtn.classList.remove("btn-verify-warn", "btn-verify-danger", "btn-ready-breathe");
      if (consensus.trafficState === "green") {
        this._verifyPrimaryMode = "confirm";
        this._verifyBadShotIdx = -1;
        confirmBtn.textContent = "Build 3D Face Scan →";
        confirmBtn.classList.add("btn-ready-breathe");
        secondaryBtn?.classList.add("hidden");
      } else if (consensus.trafficState === "yellow" && consensus.badShotIdx >= 0) {
        this._verifyPrimaryMode = "redo_all";
        this._verifyBadShotIdx = -1;
        confirmBtn.textContent = "↺ Redo All 3 Shots";
        confirmBtn.classList.add("btn-verify-warn");
        if (secondaryBtn) {
          secondaryBtn.textContent = `Ignore Shot #${consensus.badShotIdx + 1} & continue →`;
          secondaryBtn.classList.remove("hidden");
        }
      } else if (consensus.trafficState === "yellow" && consensus.lockedFarIpdMm !== null) {
        this._verifyPrimaryMode = "redo_all";
        this._verifyBadShotIdx = -1;
        confirmBtn.textContent = "↺ Redo All 3 Shots";
        confirmBtn.classList.add("btn-verify-warn");
        if (secondaryBtn) {
          secondaryBtn.textContent = `Use ${consensus.lockedFarIpdMm.toFixed(1)} mm median & continue →`;
          secondaryBtn.classList.remove("hidden");
        }
      } else {
        this._verifyPrimaryMode = "redo_all";
        this._verifyBadShotIdx = -1;
        confirmBtn.textContent = "↺ Redo All 3 Shots";
        confirmBtn.classList.add("btn-verify-danger");
        if (secondaryBtn) {
          const estOff = Math.max(1, Math.round(consensus.spreadMm * 0.5));
          secondaryBtn.textContent = consensus.spreadMm > 1.5
            ? `Continue anyway (size may be off by ~${estOff} mm)`
            : "Continue anyway";
          secondaryBtn.classList.remove("hidden");
        }
      }
    }
  }

  _syncGazeModeButton() {
    const btn = this._el("btnWcToggleGazeMode");
    if (!btn) return;
    const eff = this._resolveEffectiveGazeMode();
    const isNear = eff.mode !== "far";
    if (eff.isAuto) {
      btn.textContent = "👁 Gaze: Auto (Screen)";
    } else if (eff.mode === "screen") {
      btn.textContent = "👁 Gaze: Screen Preview";
    } else if (eff.mode === "lens") {
      btn.textContent = "👁 Gaze: Camera Lens";
    } else {
      btn.textContent = "👁 Gaze: Far (Parallel)";
    }
    btn.classList.toggle("active", isNear);
    btn.title = eff.isAuto
      ? "On-screen preview gaze (looking at your eyes or Third Eye dot on monitor -> Gullstrand screen vergence + Angle Kappa visual-axis Far IPD). Click to cycle."
      : eff.mode === "lens"
        ? "Direct camera-lens gaze (staring straight into the physical webcam lens). Click to cycle."
        : "Parallel Far gaze (looking past monitor at distant wall -> zero vergence offset). Click to cycle.";
  }

  _syncCardBlurButton() {
    const btn = this._el("btnWcToggleCardBlur");
    if (!btn) return;
    btn.textContent = this.blurCardInterior ? "🔒 Blur Interior: ON" : "🔓 Blur Interior: OFF";
    btn.setAttribute("aria-pressed", String(this.blurCardInterior));
    btn.classList.toggle("active", this.blurCardInterior);
  }

  /**
   * Draw an irreversible frosted mosaic over the interior of `rawQuad` (~4.5 mm crisp border preserved
   * all the way around for exact straight-edge alignment!). Reads directly from `this.cardFrozenImage`
   * without mutating it, so `snapCardQuadSubpixel()` retains full unblurred sub-pixel RGB precision.
   * Zero `ctx.filter` dependency (works identically on iOS Safari, Android, and desktop) and 0 extra canvas RAM.
   */
  _drawBlurredCardInterior(ctx, rawQuad, displayPts, drawLabel = true) {
    if (!this.blurCardInterior || !this.cardFrozenImage || !rawQuad || !displayPts) return;
    const data = this.cardFrozenImage.data;
    const iw = this.cardFrozenImage.width;
    const ih = this.cardFrozenImage.height;

    const bilerp = (q, u, v) => {
      const topX = q[0][0] + (q[1][0] - q[0][0]) * u;
      const topY = q[0][1] + (q[1][1] - q[0][1]) * u;
      const botX = q[3][0] + (q[2][0] - q[3][0]) * u;
      const botY = q[3][1] + (q[2][1] - q[3][1]) * u;
      return [topX + (botX - topX) * v, topY + (botY - topY) * v];
    };

    // Inset slightly (5.5% L/R, 8.0% T/B -> ~4.5 mm clear border) so all 4 straight sides stay razor-sharp
    // while obscuring 100% of card numbers, names, CVV, logos, barcodes, and portrait photos!
    const u0 = 0.055, u1 = 0.945;
    const v0 = 0.080, v1 = 0.920;
    const cols = 10;
    const rows = 6;

    const cTL = bilerp(displayPts, u0, v0);
    const cTR = bilerp(displayPts, u1, v0);
    const cBR = bilerp(displayPts, u1, v1);
    const cBL = bilerp(displayPts, u0, v1);

    ctx.save();
    ctx.beginPath();
    ctx.moveTo(cTL[0], cTL[1]);
    ctx.lineTo(cTR[0], cTR[1]);
    ctx.lineTo(cBR[0], cBR[1]);
    ctx.lineTo(cBL[0], cBL[1]);
    ctx.closePath();
    ctx.clip();

    // Fill each coarse cell (~7.5 x 7.5 mm) with the average of 4 interior samples -> completely unrecoverable!
    for (let r = 0; r < rows; r++) {
      const rv0 = v0 + (r / rows) * (v1 - v0);
      const rv1 = v0 + ((r + 1) / rows) * (v1 - v0);
      for (let c = 0; c < cols; c++) {
        const cu0 = u0 + (c / cols) * (u1 - u0);
        const cu1 = u0 + ((c + 1) / cols) * (u1 - u0);

        let sr = 0, sg = 0, sb = 0, cnt = 0;
        for (const sv of [0.28, 0.72]) {
          for (const su of [0.28, 0.72]) {
            const [rx, ry] = bilerp(rawQuad, cu0 + su * (cu1 - cu0), rv0 + sv * (rv1 - rv0));
            const ix = Math.max(0, Math.min(iw - 1, Math.round(rx)));
            const iy = Math.max(0, Math.min(ih - 1, Math.round(ry)));
            const p = (iy * iw + ix) * 4;
            sr += data[p];
            sg += data[p + 1];
            sb += data[p + 2];
            cnt++;
          }
        }
        const mr = Math.round((sr / cnt) * 0.78 + 18 * 0.22);
        const mg = Math.round((sg / cnt) * 0.78 + 28 * 0.22);
        const mb = Math.round((sb / cnt) * 0.78 + 42 * 0.22);

        const q0 = bilerp(displayPts, cu0 - 0.004, rv0 - 0.004);
        const q1 = bilerp(displayPts, cu1 + 0.004, rv0 - 0.004);
        const q2 = bilerp(displayPts, cu1 + 0.004, rv1 + 0.004);
        const q3 = bilerp(displayPts, cu0 - 0.004, rv1 + 0.004);
        ctx.fillStyle = `rgb(${mr},${mg},${mb})`;
        ctx.beginPath();
        ctx.moveTo(q0[0], q0[1]);
        ctx.lineTo(q1[0], q1[1]);
        ctx.lineTo(q2[0], q2[1]);
        ctx.lineTo(q3[0], q3[1]);
        ctx.closePath();
        ctx.fill();
      }
    }

    if (drawLabel) {
      const mid = bilerp(displayPts, 0.5, 0.5);
      const wPx = Math.hypot(cTR[0] - cTL[0], cTR[1] - cTL[1]);
      const fontPx = Math.max(9, Math.min(14, Math.round(wPx * 0.068)));
      ctx.font = `600 ${fontPx}px system-ui, -apple-system, sans-serif`;
      ctx.textAlign = "center";
      ctx.textBaseline = "middle";
      const label = "🔒 Interior blurred";
      const tw = ctx.measureText(label).width + 12;
      const th = fontPx + 8;
      ctx.fillStyle = "rgba(8, 16, 28, 0.58)";
      ctx.fillRect(mid[0] - tw * 0.5, mid[1] - th * 0.5, tw, th);
      ctx.fillStyle = "rgba(226, 248, 242, 0.92)";
      ctx.fillText(label, mid[0], mid[1]);
    }
    ctx.restore();
  }

  _drawFrozenCardAdjust() {
    const isSph = this._isSphereMode();
    if (!this.cardFrozenImage || (isSph ? !this.sphereCircle : !this.cardCorners)) return;
    // Restore exact native camera pixel grid for frozen review, loupe, and drag handles
    if (this.canvas.width !== this.imgW || this.canvas.height !== this.imgH) {
      this.canvas.width = this.imgW;
      this.canvas.height = this.imgH;
    }
    this.ctx.setTransform(1, 0, 0, 1, 0, 0);
    this.offCtx.putImageData(this.cardFrozenImage, 0, 0);
    this._drawMirroredBase();
    this._updateCardMetricsReadout();

    const ctx = this.ctx;
    const handleR = Math.max(IS_IOS_OR_MOBILE ? 17 : 11, Math.round(Math.min(this.imgW, this.imgH) * (IS_IOS_OR_MOBILE ? 0.030 : 0.016)));
    const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
    let pts = null;

    ctx.save();
    if (isSph) {
      const sc = this.sphereCircle;
      const sx = this._mx(sc.cx);
      const sy = sc.cy;
      const sr = sc.r;

      // 1. Subtle translucent fill + crisp full 360 deg cyan fitted circle
      ctx.beginPath();
      ctx.arc(sx, sy, sr, 0, Math.PI * 2);
      ctx.fillStyle = "rgba(0, 240, 208, 0.09)";
      ctx.fill();
      ctx.strokeStyle = this.dragSpherePart === "edge" ? "#ffd166" : "#00f0d0";
      ctx.lineWidth = 2.6;
      ctx.stroke();

      // 2. Center drag crosshair handle
      const cActive = this.dragSpherePart === "center";
      ctx.strokeStyle = cActive ? "#ffd166" : "#00f0d0";
      ctx.lineWidth = cActive ? 2.4 : 1.8;
      ctx.beginPath();
      ctx.moveTo(sx - 10, sy); ctx.lineTo(sx + 10, sy);
      ctx.moveTo(sx, sy - 10); ctx.lineTo(sx, sy + 10);
      ctx.stroke();
      ctx.beginPath();
      ctx.arc(sx, sy, Math.min(handleR * 0.72, Math.max(7, sr * 0.28)), 0, Math.PI * 2);
      ctx.fillStyle = cActive ? "rgba(255, 209, 102, 0.28)" : "rgba(0, 229, 192, 0.16)";
      ctx.fill();
      ctx.stroke();

      // 2b. Third Eye detected center dot crosshair & optional concentric iris ring ellipse (sphere_dot mode)
      const activeShotOverlay = this.cardShots[this.activeCardShotIdx];
      const activeIris = activeShotOverlay?.sphereIris;
      if (this._isThirdEyeMode() && activeIris && activeIris.detected) {
        const ix = this._mx(activeIris.center.x);
        const iy = activeIris.center.y;
        ctx.save();
        ctx.strokeStyle = activeIris.tiltDeg <= 12 ? "#a78bfa" : "#fb923c";
        ctx.lineWidth = 1.9;
        ctx.setLineDash([4, 3]);
        ctx.beginPath();
        ctx.ellipse(ix, iy, activeIris.a_maj, activeIris.b_min, -activeIris.theta, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
      const activeDot = activeShotOverlay?.sphereDot;
      if (this._isSphereMode() && activeDot && activeDot.detected) {
        const dx = this._mx(activeDot.x);
        const dy = activeDot.y;
        ctx.strokeStyle = activeDot.tiltDeg <= 12 ? "#ff5cc8" : "#ff6b6b";
        ctx.lineWidth = 2.0;
        ctx.beginPath();
        ctx.arc(dx, dy, 6, 0, Math.PI * 2);
        ctx.moveTo(dx - 9, dy); ctx.lineTo(dx + 9, dy);
        ctx.moveTo(dx, dy - 9); ctx.lineTo(dx, dy + 9);
        ctx.stroke();
      }

      // 3. Four open-ring rim resize handles (Top, Right, Bottom, Left)
      const rimAngles = [-Math.PI * 0.5, 0, Math.PI * 0.5, Math.PI];
      const rimR = Math.max(7, Math.round(handleR * 0.65));
      for (const ang of rimAngles) {
        const hx = sx + sr * Math.cos(ang);
        const hy = sy + sr * Math.sin(ang);
        ctx.beginPath();
        ctx.arc(hx, hy, rimR, 0, Math.PI * 2);
        ctx.fillStyle = this.dragSpherePart === "edge" ? "rgba(255, 209, 102, 0.28)" : "rgba(0, 229, 192, 0.20)";
        ctx.fill();
        ctx.lineWidth = this.dragSpherePart === "edge" ? 2.6 : 2.0;
        ctx.strokeStyle = this.dragSpherePart === "edge" ? "#ffd166" : "#00f0d0";
        ctx.stroke();
      }
    } else {
      // Display points (mirrored X) in exact cyclic order matching this.cardCorners[0..3]
      pts = this.cardCorners.map(([rx, ry]) => [this._mx(rx), ry]);

      // Privacy: obscure card interior right on the display canvas (edges stay 100% sharp for alignment!)
      this._drawBlurredCardInterior(ctx, this.cardCorners, pts, true);

      // 1. Faint dashed sharp-corner extension box (shows virtual corner intersections outside the 3.18 mm fillets)
      ctx.strokeStyle = "rgba(0, 240, 208, 0.35)";
      ctx.lineWidth = 1.5;
      ctx.setLineDash([5, 5]);
      ctx.beginPath();
      ctx.moveTo(pts[0][0], pts[0][1]);
      for (let i = 1; i < 4; i++) ctx.lineTo(pts[i][0], pts[i][1]);
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);

      // 2. Solid ISO/IEC 7810 ID-1 rounded-corner outline (3.18 mm corner radius on 85.60 x 53.98 mm card)
      const [p0, p1, p2, p3] = pts;
      const c0_in  = lerp(p0, p3, CARD_R_FRAC_H);
      const c0_out = lerp(p0, p1, CARD_R_FRAC_W);
      const c1_in  = lerp(p1, p0, CARD_R_FRAC_W);
      const c1_out = lerp(p1, p2, CARD_R_FRAC_H);
      const c2_in  = lerp(p2, p1, CARD_R_FRAC_H);
      const c2_out = lerp(p2, p3, CARD_R_FRAC_W);
      const c3_in  = lerp(p3, p2, CARD_R_FRAC_W);
      const c3_out = lerp(p3, p0, CARD_R_FRAC_H);

      ctx.beginPath();
      ctx.moveTo(c0_out[0], c0_out[1]);
      ctx.lineTo(c1_in[0], c1_in[1]);
      ctx.quadraticCurveTo(p1[0], p1[1], c1_out[0], c1_out[1]);
      ctx.lineTo(c2_in[0], c2_in[1]);
      ctx.quadraticCurveTo(p2[0], p2[1], c2_out[0], c2_out[1]);
      ctx.lineTo(c3_in[0], c3_in[1]);
      ctx.quadraticCurveTo(p3[0], p3[1], c3_out[0], c3_out[1]);
      ctx.lineTo(c0_in[0], c0_in[1]);
      ctx.quadraticCurveTo(p0[0], p0[1], c0_out[0], c0_out[1]);
      ctx.closePath();
      ctx.fillStyle = "rgba(0, 240, 208, 0.11)";
      ctx.fill();
      ctx.strokeStyle = "#00f0d0";
      ctx.lineWidth = 2.6;
      ctx.stroke();

      // 3. Draw 4 open-ring crosshair handles right at the sharp virtual corners so the card edges stay visible!
      pts.forEach(([x, y], i) => {
        const active = i === this.dragCornerIdx;
        ctx.beginPath();
        ctx.arc(x, y, handleR, 0, Math.PI * 2);
        ctx.fillStyle = active ? "rgba(255, 209, 102, 0.32)" : "rgba(0, 229, 192, 0.22)";
        ctx.fill();
        ctx.lineWidth = active ? 3 : 2.2;
        ctx.strokeStyle = active ? "#ffd166" : "#00f0d0";
        ctx.stroke();

        // Tiny crisp center dot marking exact virtual corner intersection
        ctx.beginPath();
        ctx.arc(x, y, 2.5, 0, Math.PI * 2);
        ctx.fillStyle = active ? "#ffd166" : "#ffffff";
        ctx.fill();
      });
    }

    // 3b. Draw draggable sub-pixel pupil crosshairs on the frozen 10-frame denoised card shot!
    if (this.cardLmPx && this.cardLmPx.length >= 478) {
      for (const pIdx of [468, 473]) {
        const rawPt = this.cardLmPx[pIdx];
        if (!rawPt) continue;
        const px = this._mx(rawPt[0]);
        const py = rawPt[1];
        const active = this.dragPupilLmIdx === pIdx;
        const gap = 3.2;
        const arm = active ? 13 : 9.5;
        ctx.save();
        // Crisp dark halo so crosshair stays razor-legible over bright catchlights & dark pupils
        ctx.strokeStyle = "rgba(0, 0, 0, 0.85)";
        ctx.lineWidth = active ? 3.4 : 2.8;
        ctx.beginPath();
        ctx.moveTo(px - arm, py); ctx.lineTo(px - gap, py);
        ctx.moveTo(px + gap, py); ctx.lineTo(px + arm, py);
        ctx.moveTo(px, py - arm); ctx.lineTo(px, py - gap);
        ctx.moveTo(px, py + gap); ctx.lineTo(px, py + arm);
        ctx.stroke();

        ctx.strokeStyle = active ? "#4ade80" : "#facc15";
        ctx.lineWidth = active ? 1.8 : 1.4;
        ctx.beginPath();
        ctx.moveTo(px - arm, py); ctx.lineTo(px - gap, py);
        ctx.moveTo(px + gap, py); ctx.lineTo(px + arm, py);
        ctx.moveTo(px, py - arm); ctx.lineTo(px, py - gap);
        ctx.moveTo(px, py + gap); ctx.lineTo(px, py + arm);
        ctx.stroke();

        // Faint open touch ring around eye crosshair
        ctx.beginPath();
        ctx.arc(px, py, active ? 12 : 8.5, 0, Math.PI * 2);
        ctx.strokeStyle = active ? "rgba(74, 222, 128, 0.85)" : "rgba(255, 209, 102, 0.50)";
        ctx.lineWidth = active ? 1.8 : 1.1;
        ctx.stroke();
        ctx.restore();
      }
    }

    // 4. 5x Mirrored Eye Magnifier Loupe while dragging either pupil crosshair (0 extra RAM!)
    if (this.dragPupilLmIdx >= 0 && this.cardLmPx && this.cardLmPx[this.dragPupilLmIdx]) {
      const [rawX, rawY] = this.cardLmPx[this.dragPupilLmIdx];
      const dispX = this._mx(rawX);
      const dispY = rawY;
      const zoom = 5.0;
      const lR = Math.max(64, Math.min(96, Math.round(Math.min(this.imgW, this.imgH) * 0.13)));
      const offset = lR + 28;
      let lx = Math.max(lR + 10, Math.min(this.imgW - lR - 10, dispX));
      let ly = dispY - offset;
      if (ly < lR + 10) ly = Math.min(this.imgH - lR - 10, dispY + offset);

      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = "#060c13";
      ctx.fillRect(lx - lR, ly - lR, lR * 2, lR * 2);

      ctx.save();
      ctx.translate(lx, ly);
      ctx.scale(-zoom, zoom);
      ctx.translate(-rawX, -rawY);
      ctx.drawImage(this.offCanvas, 0, 0);
      ctx.restore();

      // Ultra-fine open-center crosshair in screen space so the pupil center pixel stays 100% visible
      ctx.strokeStyle = "rgba(0, 0, 0, 0.7)";
      ctx.lineWidth = 2.6;
      ctx.beginPath();
      ctx.moveTo(lx - 26, ly); ctx.lineTo(lx - 4, ly);
      ctx.moveTo(lx + 4, ly); ctx.lineTo(lx + 26, ly);
      ctx.moveTo(lx, ly - 26); ctx.lineTo(lx, ly - 4);
      ctx.moveTo(lx, ly + 4); ctx.lineTo(lx, ly + 26);
      ctx.stroke();
      ctx.strokeStyle = "#4ade80";
      ctx.lineWidth = 1.3;
      ctx.beginPath();
      ctx.moveTo(lx - 26, ly); ctx.lineTo(lx - 4, ly);
      ctx.moveTo(lx + 4, ly); ctx.lineTo(lx + 26, ly);
      ctx.moveTo(lx, ly - 26); ctx.lineTo(lx, ly - 4);
      ctx.moveTo(lx, ly + 4); ctx.lineTo(lx, ly + 26);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#4ade80";
      ctx.stroke();
    }

    // 4b. 3x Mirrored Magnifier Loupe while dragging sphere rim/center (0 extra RAM!)
    if (isSph && this.dragSpherePart && this.sphereCircle) {
      const sc = this.sphereCircle;
      const rawX = this.dragSpherePart === "edge"
        ? sc.cx + sc.r * Math.cos(this.dragSphereAng)
        : sc.cx;
      const rawY = this.dragSpherePart === "edge"
        ? sc.cy + sc.r * Math.sin(this.dragSphereAng)
        : sc.cy;
      const dispX = this._mx(rawX);
      const dispY = rawY;
      const zoom = 3.0;
      const lR = Math.max(60, Math.min(94, Math.round(Math.min(this.imgW, this.imgH) * 0.125)));
      const offset = lR + handleR + 22;
      let lx = Math.max(lR + 10, Math.min(this.imgW - lR - 10, dispX));
      let ly = dispY - offset;
      if (ly < lR + 10) ly = Math.min(this.imgH - lR - 10, dispY + offset);

      ctx.save();
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = "#060c13";
      ctx.fillRect(lx - lR, ly - lR, lR * 2, lR * 2);

      ctx.save();
      ctx.translate(lx, ly);
      ctx.scale(-zoom, zoom);
      ctx.translate(-rawX, -rawY);
      ctx.drawImage(this.offCanvas, 0, 0);
      ctx.strokeStyle = "#00f0d0";
      ctx.lineWidth = 2.0 / zoom;
      ctx.beginPath();
      ctx.arc(sc.cx, sc.cy, sc.r, 0, Math.PI * 2);
      ctx.stroke();
      ctx.restore();

      ctx.strokeStyle = "rgba(255, 209, 102, 0.90)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(lx - 14, ly); ctx.lineTo(lx + 14, ly);
      ctx.moveTo(lx, ly - 14); ctx.lineTo(lx, ly + 14);
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#ffd166";
      ctx.stroke();
    }

    // 4c. 3x Mirrored Magnifier Loupe while dragging any card corner (0 extra RAM!)
    if (!isSph && pts && this.dragCornerIdx >= 0 && this.dragCornerIdx < 4) {
      const [rawX, rawY] = this.cardCorners[this.dragCornerIdx];
      const [dispX, dispY] = pts[this.dragCornerIdx];
      const zoom = 3.0;
      const lR = Math.max(58, Math.min(92, Math.round(Math.min(this.imgW, this.imgH) * 0.12)));
      const offset = lR + handleR + 18;
      let lx = Math.max(lR + 10, Math.min(this.imgW - lR - 10, dispX));
      let ly = dispY - offset;
      if (ly < lR + 10) ly = Math.min(this.imgH - lR - 10, dispY + offset);

      ctx.save();
      // Drop shadow & clipped circular loupe
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.clip();
      ctx.fillStyle = "#060c13";
      ctx.fillRect(lx - lR, ly - lR, lR * 2, lR * 2);

      // Draw 3x zoomed mirrored offCanvas image + zoomed ISO rounded card outline in exact raw space
      ctx.save();
      ctx.translate(lx, ly);
      ctx.scale(-zoom, zoom);
      ctx.translate(-rawX, -rawY);
      ctx.drawImage(this.offCanvas, 0, 0);
      // Keep the card interior obscured inside the 3x magnifier loupe too (outer ~4.5 mm edges stay razor-sharp!)
      this._drawBlurredCardInterior(ctx, this.cardCorners, this.cardCorners, false);

      // Zoomed sharp extension lines & ISO 3.18mm rounded card outline (in raw coords!)
      const [rp0, rp1, rp2, rp3] = this.cardCorners;
      const rc0_in  = lerp(rp0, rp3, CARD_R_FRAC_H);
      const rc0_out = lerp(rp0, rp1, CARD_R_FRAC_W);
      const rc1_in  = lerp(rp1, rp0, CARD_R_FRAC_W);
      const rc1_out = lerp(rp1, rp2, CARD_R_FRAC_H);
      const rc2_in  = lerp(rp2, rp1, CARD_R_FRAC_H);
      const rc2_out = lerp(rp2, rp3, CARD_R_FRAC_W);
      const rc3_in  = lerp(rp3, rp2, CARD_R_FRAC_W);
      const rc3_out = lerp(rp3, rp0, CARD_R_FRAC_H);

      ctx.strokeStyle = "rgba(255, 209, 102, 0.55)";
      ctx.lineWidth = 1.2 / zoom;
      ctx.setLineDash([4 / zoom, 4 / zoom]);
      ctx.beginPath();
      ctx.moveTo(rp0[0], rp0[1]);
      ctx.lineTo(rp1[0], rp1[1]);
      ctx.lineTo(rp2[0], rp2[1]);
      ctx.lineTo(rp3[0], rp3[1]);
      ctx.closePath();
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = "#00f0d0";
      ctx.lineWidth = 2.2 / zoom;
      ctx.beginPath();
      ctx.moveTo(rc0_out[0], rc0_out[1]);
      ctx.lineTo(rc1_in[0], rc1_in[1]);
      ctx.quadraticCurveTo(rp1[0], rp1[1], rc1_out[0], rc1_out[1]);
      ctx.lineTo(rc2_in[0], rc2_in[1]);
      ctx.quadraticCurveTo(rp2[0], rp2[1], rc2_out[0], rc2_out[1]);
      ctx.lineTo(rc3_in[0], rc3_in[1]);
      ctx.quadraticCurveTo(rp3[0], rp3[1], rc3_out[0], rc3_out[1]);
      ctx.lineTo(rc0_in[0], rc0_in[1]);
      ctx.quadraticCurveTo(rp0[0], rp0[1], rc0_out[0], rc0_out[1]);
      ctx.closePath();
      ctx.stroke();
      ctx.restore();

      // Crisp screen-space crosshair right at the virtual corner center
      ctx.strokeStyle = "rgba(255, 209, 102, 0.90)";
      ctx.lineWidth = 1.4;
      ctx.beginPath();
      ctx.moveTo(lx - 14, ly);
      ctx.lineTo(lx + 14, ly);
      ctx.moveTo(lx, ly - 14);
      ctx.lineTo(lx, ly + 14);
      ctx.stroke();
      ctx.restore();

      // Outer loupe bezel ring
      ctx.beginPath();
      ctx.arc(lx, ly, lR, 0, Math.PI * 2);
      ctx.lineWidth = 3;
      ctx.strokeStyle = "#ffd166";
      ctx.stroke();
    }
    ctx.restore();
  }

  _confirmCardAndStartPoses() {
    this.skipCardMode = false;
    const isSph = this._isSphereMode();
    this.confirmedGazeMode = this._resolveEffectiveGazeMode().mode;
    const consensus = this._computeCardShotsConsensus();

    // Build compact shot summaries (ZERO image buffers!) and pick cleanest inlier as primary
    this.confirmedCardShots = [];
    this.confirmedCardIpdSamples = [];
    this.extraCardQuads = [];
    const irisTilts = [];
    const irisConfs = [];
    const irisScales = [];
    for (const it of consensus.items) {
      if (!it || !it.shot) continue;
      const s = it.shot;
      const m = it.metrics;
      if (isSph && s.sphereCircle) {
        const sc = s.sphereCircle;
        const ir = s.sphereIris && s.sphereIris.detected ? s.sphereIris : null;
        if (ir && !it.excluded) {
          irisTilts.push(ir.tiltDeg);
          irisConfs.push(ir.confidence);
          if (Number.isFinite(ir.depthScaleRatio)) irisScales.push(ir.depthScaleRatio);
        }
        // Convert `[0, W-1]` `ImageData` sphere coordinates (`+0.5`) to `[0, W]` continuous canvas coordinates
        // matching `landmarks_2d` (`p.x * imgW`) and `webcam_reconstruct.py` (`cx = 0.5 * img_w`)!
        const sh = sc.manual ? 0.0 : 0.5;
        const rimCanvas =
          s.ballPose && Array.isArray(s.ballPose.rimPtsSub)
            ? s.ballPose.rimPtsSub.map((pt) => [Number((pt[0] + sh).toFixed(2)), Number((pt[1] + sh).toFixed(2))])
            : null;
        this.confirmedCardShots.push({
          idx: s.idx,
          label: s.id || s.label,
          ref_type: "sphere",
          sphere_circle_px: [Number((sc.cx + sh).toFixed(2)), Number((sc.cy + sh).toFixed(2)), Number(sc.r.toFixed(2))],
          sphere_dot_px:
            s.sphereDot && s.sphereDot.detected
              ? [Number((s.sphereDot.x + sh).toFixed(2)), Number((s.sphereDot.y + sh).toFixed(2))]
              : null,
          sphere_dot_tilt_deg: s.sphereDot && s.sphereDot.detected ? Number(s.sphereDot.tiltDeg.toFixed(2)) : null,
          sphere_rim_pts_px: rimCanvas,
          sphere_rim_weights: s.ballPose && Array.isArray(s.ballPose.rimWSub) ? s.ballPose.rimWSub : null,
          sphere_fisher_sigma_z_mm: s.ballPose && Number.isFinite(s.ballPose.fisherSigmaZMm) ? Number(s.ballPose.fisherSigmaZMm.toFixed(4)) : null,
          sphere_pinch_arc_deg: s.ballPose && Number.isFinite(s.ballPose.pinchArcDeg) ? Number(s.ballPose.pinchArcDeg) : 0,
          sphere_ball_math: s.ballPose ? s.ballPose.version : "legacy_circle",
          sphere_iris_tilt_deg: ir ? Number(ir.tiltDeg.toFixed(2)) : null,
          sphere_iris_roll_deg: ir ? Number(ir.rollDeg.toFixed(1)) : null,
          sphere_iris_confidence: ir ? Number(ir.confidence.toFixed(3)) : null,
          sphere_iris_scale_ratio: ir && Number.isFinite(ir.depthScaleRatio) ? Number(ir.depthScaleRatio.toFixed(4)) : null,
          sphere_diameter_mm: Number((s.sphereDiameterMm || this.sphereDiameterMm).toFixed(2)),
          landmarks_2d: s.lmPx.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
          excluded: !!it.excluded,
          est_far_ipd_mm: m.estIpdMm !== null ? Number(m.estIpdMm.toFixed(3)) : null,
        });
      } else if (s.corners) {
        this.confirmedCardShots.push({
          idx: s.idx,
          label: s.id || s.label,
          ref_type: "card",
          card_corners_px: s.corners.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
          landmarks_2d: s.lmPx.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
          excluded: !!it.excluded,
          est_far_ipd_mm: m.estIpdMm !== null ? Number(m.estIpdMm.toFixed(2)) : null,
        });
      }
      if (!it.excluded && m.estIpdMm !== null) {
        this.confirmedCardIpdSamples.push(Number(m.estIpdMm.toFixed(2)));
      }
    }

    this.lastIrisSummary = irisTilts.length
      ? {
          shotsDetected: irisTilts.length,
          irisTiltDeg: medianOf(irisTilts),
          irisConfidence: irisConfs.reduce((a, b) => a + b, 0) / irisConfs.length,
          irisScaleRatio: irisScales.length ? medianOf(irisScales) : null,
        }
      : null;

    const bestIdx = consensus.bestInlierIdx;
    const bestShot = bestIdx >= 0 ? this.cardShots[bestIdx] : null;
    if (bestShot) {
      if (isSph && bestShot.sphereCircle) {
        const sc = bestShot.sphereCircle;
        const sh = sc.manual ? 0.0 : 0.5;
        this.sphereCircle = {
          cx: Number((sc.cx + sh).toFixed(2)),
          cy: Number((sc.cy + sh).toFixed(2)),
          r: Number(sc.r.toFixed(2)),
          inlierFrac: sc.inlierFrac,
          arcDeg: sc.arcDeg,
        };
        this.cardCorners = null;
      } else if (bestShot.corners) {
        this.cardCorners = bestShot.corners.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]);
        this.sphereCircle = null;
        for (const it of consensus.items) {
          if (it && it.shot && !it.excluded && it.shot.idx !== bestIdx && it.shot.corners) {
            this.extraCardQuads.push(it.shot.corners.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]));
          }
        }
      }
      this.cardLmPx = bestShot.lmPx.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]);
    }

    // Strict RAM hygiene: immediately wipe EVERY shot.frozenImage and all canvas pixel buffers!
    for (let i = 0; i < this.cardShots.length; i++) {
      if (this.cardShots[i]) this.cardShots[i].frozenImage = null;
      this.cardShots[i] = null;
    }
    this.cardCornersBeforeSnap = null;
    this.sphereCircleBeforeSnap = null;
    this.cardPose = null;
    this._wipeCanvasBuffers();

    // v3 Head-Turn-First: if head-turn views are already captured, proceed directly to warm-started Step 3 Review!
    if (this.completedPosePasses.length > 0 || this.capturedViews.size >= 4) {
      this._finishAndReconstruct();
      return;
    }

    this._resetPoseState();
    this._setPhase("poses");
    this._setStatus(
      isSph
        ? "Set the calibration ball aside, relax your face, and follow the glowing arrows!"
        : "Remove the card, relax your face, and follow the glowing arrows!",
    );
  }

  _onHeadTurnComplete() {
    if (this.phase !== "poses") return;
    // Ensure current head-turn pass is snapshotted in completedPosePasses (survives ball-only retries!)
    if (this.completedPosePasses.length === 0 && this.capturedViews.size >= 4) {
      this.completedPosePasses.push([
        ...Array.from(this.capturedViews.values()),
        ...Array.from(this.bonusReturnViews.values()),
      ]);
    }
    if (this.skipCardMode) {
      this._finishAndReconstruct();
      return;
    }
    // Kick off scale-free GNM coarse shape solve in background Pyodide worker while user picks up the ball!
    const primaryViews = this.completedPosePasses[0];
    if (primaryViews && primaryViews.length >= 4 && typeof this.api?.solveWebcamCoarse === "function") {
      this._resetCoarseState();
      const jobId = this._coarseJobId;
      const coarsePayload = {
        img_w: this.imgW,
        img_h: this.imgH,
        device_label: this.deviceLabel,
        basis_model: this._selectedBasisModel(),
        gaze_mode: this._resolveEffectiveGazeMode().mode,
        views: primaryViews,
        previous_fits: this.previousFits,
        coarse_job_id: jobId,
      };
      this._coarsePromise = this.api
        .solveWebcamCoarse(coarsePayload)
        .then((res) => {
          if (jobId === this._coarseJobId && res?.coarse_state) {
            this._coarseState = res.coarse_state;
          }
          return res?.coarse_state || null;
        })
        .catch((err) => {
          console.warn("[WebcamScanner] background coarse solve skipped:", err);
          return null;
        });
    }

    this._resetCardCalibrationState();
    this.cardAutoArmed = false;
    this._setPhase("card_live");
    const step2Prompt = this._isThirdEyeMode()
      ? "Head turn complete! Step 2/2: Press flat base of Third Eye ball against forehead (tab up) & press Space."
      : this._isSphereMode()
        ? "Head turn complete! Step 2/2: Press 40 mm ball gently against forehead (dot forward) & press Space."
        : "Head turn complete! Step 2/2: Hold card flat against forehead & press Space.";
    this._setStatus(step2Prompt);
    // Restart live loop (which paused for the 350 ms green-ring completion flash)
    if (!this.rafId) this._startLoop();
  }

  _skipCardAndStartPoses() {
    const ipdEl = this._el("wcKnownIpd");
    const ipdVal = ipdEl ? parseFloat(ipdEl.value) : NaN;
    if (!Number.isFinite(ipdVal) || ipdVal < 48 || ipdVal > 80) {
      alert("To skip the forehead scale reference, please enter your known real IPD (48-80 mm) in the IPD box so your print comes out the right size.");
      ipdEl?.focus();
      return;
    }
    this.skipCardMode = true;
    this._wipeCanvasBuffers();
    this._resetCardCalibrationState();
    if (this.completedPosePasses.length > 0 || this.capturedViews.size >= 4) {
      this._finishAndReconstruct();
      return;
    }
    this._resetPoseState();
    this._setPhase("poses");
    this._setStatus("Using known IPD scale. Relax your face and follow the glowing arrows!");
  }

  _checkPoseAutoCapture(lmPx, pose, blend) {
    if (performance.now() < this._passTransitionUntil) return false;
    if (!this._isCenteredInLens(lmPx) || !this._isNeutralExpression(blend)) return false;
    const vel = this._motionVelocityPx();
    const resScale = Math.max(1.0, (this.imgW || 1280) / 1280);
    const maxVel = (IS_IOS_OR_MOBILE ? 7.2 : 4.2) * resScale;
    const reqHold = IS_IOS_OR_MOBILE ? 2 : 3;
    if (vel > maxVel) return false;

    const now = performance.now();
    let capturedPrimaryThisFrame = false;

    for (const target of POSE_TARGETS) {
      if (this.capturedViews.has(target.id)) continue;
      if (!this._isPoseUnlocked(target.id)) {
        this.poseHoldCounters.set(target.id, 0);
        continue;
      }
      if (target.check(pose.yawDeg, pose.pitchDeg)) {
        const c = (this.poseHoldCounters.get(target.id) || 0) + 1;
        this.poseHoldCounters.set(target.id, c);
        if (c >= reqHold) {
          this.poseHoldCounters.set(target.id, 0);
          capturedPrimaryThisFrame = true;
          // Snap crisp keyframe! Grab offscreen frame on-demand ONLY when a pose locks in.
          const avgLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
          const refineEyeView = Math.abs(pose.yawDeg) < 38.0 && avgLm.length >= 478 && areEyesOpen(avgLm);
          const needPixels = refineEyeView
            || (target.sil && this.segmenter)
            || target.rgb;
          if (needPixels) this._grabCurrentFrameToOffscreen();
          if (refineEyeView) {
            const viewImg = this.offCtx.getImageData(0, 0, this.imgW, this.imgH);
            const idxL = irisIndicesForSide(avgLm, "L")?.cIdx ?? 473;
            const idxR = irisIndicesForSide(avgLm, "R")?.cIdx ?? 468;
            const rL = refinePupilSubpixel(viewImg, avgLm, "L");
            const rR = refinePupilSubpixel(viewImg, avgLm, "R");
            if (rL) avgLm[idxL] = rL;
            if (rR) avgLm[idxR] = rR;
          }
          let sil = null;
          if (target.sil && this.segmenter) {
            sil = extractProfileSilhouette(this.segmenter, this.offCanvas, avgLm, this.imgW, this.imgH, pose.yawDeg);
          }
          let rgbB64 = null;
          if (target.rgb) {
            this.thumbCtx.drawImage(this.offCanvas, 0, 0, this.thumbCanvas.width, this.thumbCanvas.height);
            rgbB64 = this.thumbCanvas.toDataURL("image/jpeg", 0.82);
          }
          this.capturedViews.set(target.id, {
            pose_tag: target.id,
            landmarks_2d: avgLm.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
            silhouette_contour: sil,
            rgb_jpeg_b64: rgbB64,
          });
          this.poseCaptureTimes.set(target.id, now);
          const leftDoneNow = ["yaw_L25", "yaw_L50", "profile_L"].includes(target.id)
            && ["yaw_L25", "yaw_L50", "profile_L"].every((id) => this.capturedViews.has(id));
          const rightDoneNow = ["yaw_R25", "yaw_R50", "profile_R"].includes(target.id)
            && ["yaw_R25", "yaw_R50", "profile_R"].every((id) => this.capturedViews.has(id));
          if (leftDoneNow || rightDoneNow) {
            this._posePeripheralFlashStart = now;
            this._posePeripheralFlashUntil = now + 880;
          }
          this._renderPoseChips();

          // When a full 9/9 pass finishes, stash it and advance seamlessly to the next back-to-back pass!
          if (this.capturedViews.size >= POSE_TARGETS.length) {
            const passViews = [
              ...Array.from(this.capturedViews.values()),
              ...Array.from(this.bonusReturnViews.values()),
            ];
            this.completedPosePasses.push(passViews);
            const doneCount = this.completedPosePasses.length;
            if (doneCount < this.posePassTarget) {
              this._resetPoseState(false);
              this._passTransitionUntil = performance.now() + 950;
              this._passFlashText = `✓ PASS ${doneCount}/${this.posePassTarget} COMPLETE · STARTING PASS ${doneCount + 1}/${this.posePassTarget}`;
              this._renderPoseChips();
              return false;
            }
            this._renderPoseChips();
            return true;
          }
        }
        break;
      } else {
        const prevC = this.poseHoldCounters.get(target.id) || 0;
        this.poseHoldCounters.set(target.id, IS_IOS_OR_MOBILE ? Math.max(0, prevC - 1) : 0);
      }
    }

    // Silent double-pass return-sweep capture (yaw_L25_2, front_2, yaw_R25_2; rgb_jpeg_b64: null)
    const bonusMaxVel = IS_IOS_OR_MOBILE ? 5.5 : 3.2;
    const bonusReqHold = IS_IOS_OR_MOBILE ? 1 : 2;
    if (!capturedPrimaryThisFrame && vel <= bonusMaxVel && areEyesOpen(lmPx)) {
      for (const bt of BONUS_RETURN_TARGETS) {
        if (this.bonusReturnViews.has(bt.id)) continue;
        if (!this.capturedViews.has(bt.baseId)) continue;
        if (!bt.reqExtremes.some((extId) => this.capturedViews.has(extId))) continue;
        const firstT = this.poseCaptureTimes.get(bt.baseId) || 0;
        if (now - firstT < 900) continue;

        if (bt.check(pose.yawDeg, pose.pitchDeg)) {
          const bc = (this.bonusHoldCounters.get(bt.id) || 0) + 1;
          this.bonusHoldCounters.set(bt.id, bc);
          if (bc >= bonusReqHold) {
            this.bonusHoldCounters.set(bt.id, 0);
            const avgLm = this._averagedLandmarks().map((p) => [p[0], p[1]]);
            if (Math.abs(pose.yawDeg) < 38.0 && avgLm.length >= 478 && areEyesOpen(avgLm)) {
              this._grabCurrentFrameToOffscreen();
              const frontImg = this.offCtx.getImageData(0, 0, this.imgW, this.imgH);
              const idxL = irisIndicesForSide(avgLm, "L")?.cIdx ?? 473;
              const idxR = irisIndicesForSide(avgLm, "R")?.cIdx ?? 468;
              const rL = refinePupilSubpixel(frontImg, avgLm, "L");
              const rR = refinePupilSubpixel(frontImg, avgLm, "R");
              if (rL) avgLm[idxL] = rL;
              if (rR) avgLm[idxR] = rR;
            }
            this.bonusReturnViews.set(bt.id, {
              pose_tag: bt.id,
              landmarks_2d: avgLm.map((p) => [Number(p[0].toFixed(2)), Number(p[1].toFixed(2))]),
              silhouette_contour: null,
              rgb_jpeg_b64: null,
            });
          }
          break;
        } else {
          this.bonusHoldCounters.set(bt.id, 0);
        }
      }
    }

    return false;
  }

  _renderPoseChips() {
    const host = this._el("wcPoseChips");
    if (host) {
      host.innerHTML = POSE_TARGETS.map((t) => {
        const ok = this.capturedViews.has(t.id);
        const unlocked = this._isPoseUnlocked(t.id);
        const cls = ok ? "done" : (unlocked ? "" : "locked");
        const prefix = ok ? "✓ " : (unlocked ? "" : "🔒 ");
        return `<span class="wc-pose-chip ${cls}">${prefix}${t.short}</span>`;
      }).join("");
    }
    const coreDone = POSE_TARGETS.filter((t) => t.core && this.capturedViews.has(t.id)).length;
    const donePasses = this.completedPosePasses.length;
    const finishBtn = this._el("btnWcFinishSolve");
    if (finishBtn) {
      if (donePasses >= this.posePassTarget) {
        finishBtn.disabled = false;
        finishBtn.textContent = `Solve & Average (${donePasses}/${this.posePassTarget} passes)`;
      } else if (donePasses >= 1) {
        finishBtn.disabled = false;
        finishBtn.textContent = `Finish Early & Solve (${donePasses}/${this.posePassTarget} passes)`;
      } else {
        finishBtn.disabled = coreDone < 3 || this.capturedViews.size < 4;
        finishBtn.textContent =
          this.capturedViews.size >= POSE_TARGETS.length
            ? "Reconstruct 3D Face (9/9)"
            : `Finish Early (Pass 1: ${this.capturedViews.size}/${POSE_TARGETS.length})`;
      }
    }
  }

  _stopSolvingSpinner() {
    if (this._solveAnimId) {
      cancelAnimationFrame(this._solveAnimId);
      this._solveAnimId = 0;
    }
    if (this._solveFadeCanvas) {
      try {
        const fctx = this._solveFadeCanvas.getContext("2d");
        if (fctx) fctx.clearRect(0, 0, this._solveFadeCanvas.width, this._solveFadeCanvas.height);
      } catch (_) {}
      this._solveFadeCanvas = null;
    }
  }

  _startSolvingSpinner() {
    this._stopSolvingSpinner();
    if (!this.canvas || !this.ctx) return;

    const tStart = performance.now();
    let lastT = tStart;
    let rotOuter = 0;
    let rotInner = 0;
    const lerp = (a, b, t) => a + (b - a) * t;

    const frame = (now) => {
      if (this.phase !== "solving") {
        this._stopSolvingSpinner();
        return;
      }
      this._solveAnimId = requestAnimationFrame(frame);

      const dt = Math.min(0.05, Math.max(0.001, (now - lastT) / 1000));
      lastT = now;
      const elapsed = (now - tStart) / 1000;

      // Sync transparent canvas to current stage CSS box x DPR
      const rect = this.canvas.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const cw = Math.max(1, Math.round((rect.width || 640) * dpr));
      const ch = Math.max(1, Math.round((rect.height || 220) * dpr));
      if (this.canvas.width !== cw || this.canvas.height !== ch) {
        this.canvas.width = cw;
        this.canvas.height = ch;
      }
      const ctx = this.ctx;
      ctx.setTransform(1, 0, 0, 1, 0, 0);
      ctx.clearRect(0, 0, cw, ch);

      // 1. Gently fade the last mirrored frame into black over 0.70 s, then wipe from RAM
      if (this._solveFadeCanvas) {
        const fadeT = elapsed / 0.70;
        if (fadeT < 1.0) {
          const alpha = (1 - fadeT) * (1 - fadeT);
          ctx.save();
          ctx.globalAlpha = alpha;
          ctx.drawImage(this._solveFadeCanvas, 0, 0, cw, ch);
          ctx.restore();
        } else {
          try {
            const fctx = this._solveFadeCanvas.getContext("2d");
            if (fctx) fctx.clearRect(0, 0, this._solveFadeCanvas.width, this._solveFadeCanvas.height);
          } catch (_) {}
          this._solveFadeCanvas = null;
        }
      }

      // 2. Smoothly morph oval -> compact circle + converge & spin the 4 green quadrants!
      const u = Math.min(1, elapsed / 0.90);
      const ease = 1 - Math.pow(1 - u, 3);
      const spinRamp = ease * ease;
      rotOuter += dt * (1.45 * spinRamp);
      rotInner -= dt * (0.85 * spinRamp);

      const cx = cw * 0.5;
      const cy = ch * 0.5;
      const minDim = Math.min(cw, ch);

      // Start geometry matches Step 2 oval & arcs; end geometry is a sleek compact circular spinner
      const rx0 = minDim * 0.25;
      const ry0 = minDim * 0.34;
      const targetR = minDim * 0.205;
      const curRx = lerp(rx0, targetR, ease);
      const curRy = lerp(ry0, targetR, ease);

      const pulse = 0.5 + 0.5 * Math.sin(elapsed * 2.6);

      // Compute Third Eye open/close state first so the center glow breathes in exact sync with the eye!
      const eyeFadeIn = Math.max(0, Math.min(1, (ease - 0.30) / 0.70));
      let openAmt = 0;
      const eyeElapsed = Math.max(0, elapsed - 0.55);
      if (eyeElapsed < 0.85) {
        // Initial slow awakening: closed -> open
        const k = eyeElapsed / 0.85;
        openAmt = k * k * (3 - 2 * k);
      } else {
        // Calm, meditative ~4.8 s blink cycle
        const cyc = (eyeElapsed - 0.85) % 4.80;
        if (cyc < 2.45) {
          openAmt = 1.0; // serene open gaze
        } else if (cyc < 3.10) {
          // Slow smooth close
          const k = (cyc - 2.45) / 0.65;
          openAmt = 1.0 - k * k * (3 - 2 * k);
        } else if (cyc < 3.85) {
          openAmt = 0.0; // calm closed pause
        } else {
          // Slow smooth open
          const k = Math.min(1, (cyc - 3.85) / 0.95);
          openAmt = k * k * (3 - 2 * k);
        }
      }

      ctx.save();
      // Ambient radial halo in exact sync with the Third Eye opening & closing
      const glowStrength = (0.03 + 0.17 * openAmt) * ease;
      const glowR = targetR * (1.35 + 0.65 * openAmt);
      const grad = ctx.createRadialGradient(cx, cy, targetR * 0.12, cx, cy, glowR);
      grad.addColorStop(0, `rgba(0, 229, 168, ${glowStrength.toFixed(3)})`);
      grad.addColorStop(0.55, `rgba(110, 231, 210, ${(glowStrength * 0.35).toFixed(3)})`);
      grad.addColorStop(1, "rgba(0, 229, 168, 0)");
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(cx, cy, glowR, 0, Math.PI * 2);
      ctx.fill();

      // Central morphing oval -> circle
      ctx.strokeStyle = `rgba(0, 229, 168, ${(0.78 + 0.22 * pulse).toFixed(3)})`;
      ctx.lineWidth = Math.max(2.0, minDim * 0.011);
      ctx.beginPath();
      ctx.ellipse(cx, cy, curRx, curRy, 0, 0, Math.PI * 2);
      ctx.stroke();

      // 4 converging & spinning green quadrant arcs (Left, Right, Top, Bottom)
      const baseAngles = [0, Math.PI, -Math.PI / 2, Math.PI / 2];
      const startRadii = [
        rx0 + minDim * 0.055,
        rx0 + minDim * 0.055,
        ry0 + minDim * 0.045,
        ry0 + minDim * 0.045,
      ];
      const endRMain = targetR + minDim * 0.072;
      const endRInner = targetR + minDim * 0.036;
      const endROuter = targetR + minDim * 0.108;

      ctx.lineCap = "round";

      // Primary 4-quadrant spinning ring
      for (let i = 0; i < 4; i++) {
        const rQ = lerp(startRadii[i], endRMain, ease);
        const halfSpan = lerp(i < 2 ? 0.52 : 0.44, 0.46, ease);
        const ang = baseAngles[i] + rotOuter;
        ctx.beginPath();
        ctx.arc(cx, cy, rQ, ang - halfSpan, ang + halfSpan);
        ctx.lineWidth = Math.max(2.4, minDim * 0.015);
        ctx.strokeStyle = "#00e5a8";
        ctx.stroke();
      }

      // Counter-rotating inner & outer nested radar arcs (echoing Step 2's 3-tier depth rings!)
      for (let i = 0; i < 4; i++) {
        const angIn = baseAngles[i] + rotInner;
        const spanIn = lerp(0.36, 0.34, ease);
        ctx.beginPath();
        ctx.arc(cx, cy, lerp(startRadii[i] - minDim * 0.025, endRInner, ease), angIn - spanIn, angIn + spanIn);
        ctx.lineWidth = Math.max(1.6, minDim * 0.0095);
        ctx.strokeStyle = `rgba(110, 231, 210, ${(0.55 + 0.25 * pulse).toFixed(3)})`;
        ctx.stroke();

        const angOut = baseAngles[i] + rotOuter * 0.65;
        const spanOut = lerp(0.42, 0.28, ease);
        ctx.beginPath();
        ctx.arc(cx, cy, lerp(startRadii[i] + minDim * 0.028, endROuter, ease), angOut - spanOut, angOut + spanOut);
        ctx.lineWidth = Math.max(1.4, minDim * 0.008);
        ctx.strokeStyle = `rgba(0, 229, 168, ${(0.35 + 0.20 * (1 - pulse)).toFixed(3)})`;
        ctx.stroke();
      }

      // 3. Third Eye motif inside the circle: serene opening & closing eye with flatter closed arch
      if (eyeFadeIn > 0.01) {
        const eyeW = targetR * 0.60;
        const closedArchY = targetR * 0.24; // flatter downward arch when closed
        const openLidY = targetR * 0.64;    // clean almond opening when open
        const cornerY = cy;                 // eye corners stay locked in place while lids blink
        const topCtrlY = cy + lerp(closedArchY, -openLidY, openAmt);
        const botCtrlY = cy + lerp(closedArchY, openLidY * 0.88, openAmt);

        ctx.save();
        ctx.globalAlpha = eyeFadeIn;

        if (openAmt > 0.04) {
          // Almond eye silhouette filled softly + clipped concentric iris ring & dark pupil
          ctx.beginPath();
          ctx.moveTo(cx - eyeW, cornerY);
          ctx.quadraticCurveTo(cx, topCtrlY, cx + eyeW, cornerY);
          ctx.quadraticCurveTo(cx, botCtrlY, cx - eyeW, cornerY);
          ctx.closePath();

          ctx.fillStyle = `rgba(0, 229, 168, ${(0.14 * openAmt).toFixed(3)})`;
          ctx.fill();

          ctx.save();
          ctx.clip();
          const irisR = targetR * 0.25;
          // Bold glowing iris ring (matching reference icon)
          ctx.beginPath();
          ctx.arc(cx, cy, irisR, 0, Math.PI * 2);
          ctx.fillStyle = "#060c13";
          ctx.fill();
          ctx.lineWidth = Math.max(2.2, targetR * 0.13);
          ctx.strokeStyle = `rgba(110, 231, 210, ${(0.55 + 0.45 * openAmt).toFixed(3)})`;
          ctx.stroke();

          // Subtle inner pupil glint synced to eye openness
          ctx.beginPath();
          ctx.arc(cx, cy, Math.max(1.2, irisR * 0.24), 0, Math.PI * 2);
          ctx.fillStyle = `rgba(0, 229, 168, ${(0.75 * openAmt).toFixed(3)})`;
          ctx.fill();
          ctx.restore();

          // Crisp almond outline
          ctx.beginPath();
          ctx.moveTo(cx - eyeW, cornerY);
          ctx.quadraticCurveTo(cx, topCtrlY, cx + eyeW, cornerY);
          ctx.quadraticCurveTo(cx, botCtrlY, cx - eyeW, cornerY);
          ctx.closePath();
          ctx.lineWidth = Math.max(2.0, minDim * 0.011);
          ctx.lineJoin = "round";
          ctx.strokeStyle = "#00e5a8";
          ctx.stroke();
        } else {
          // Closed eye: sleek flatter downward arch
          ctx.beginPath();
          ctx.moveTo(cx - eyeW, cornerY);
          ctx.quadraticCurveTo(cx, cy + closedArchY, cx + eyeW, cornerY);
          ctx.lineWidth = Math.max(2.4, minDim * 0.013);
          ctx.lineCap = "round";
          ctx.strokeStyle = "#6ee7d2";
          ctx.stroke();
        }
        ctx.restore();
      }

      ctx.restore();
    };

    this._solveAnimId = requestAnimationFrame(frame);
  }

  async _finishAndReconstruct() {
    if (this.phase === "solving") return;
    if (this.rafId) {
      cancelAnimationFrame(this.rafId);
      this.rafId = 0;
    }
    // Capture a tiny transient mirrored snapshot for the 0.7s fade-to-black BEFORE stopping camera
    if (this.video && this.video.readyState >= 2 && this.imgW > 0 && this.imgH > 0) {
      try {
        const fc = document.createElement("canvas");
        fc.width = 480;
        fc.height = Math.max(180, Math.round((480 * this.imgH) / this.imgW));
        const fctx = fc.getContext("2d");
        if (fctx) {
          fctx.translate(fc.width, 0);
          fctx.scale(-1, 1);
          fctx.drawImage(this.video, 0, 0, fc.width, fc.height);
          this._solveFadeCanvas = fc;
        }
      } catch (_) {
        this._solveFadeCanvas = null;
      }
    }
    // Turn off webcam & wipe live pixel canvases immediately (privacy indicator LED turns off!)
    this._stopCamera();
    this._wipeCanvasBuffers();
    // On mobile/iOS Safari, immediately free ~45-65 MB of MediaPipe WASM/TFLite RAM BEFORE CAD solving starts!
    if (IS_IOS_OR_MOBILE) {
      this.landmarker = null;
      this.segmenter = null;
      await releaseMediaPipeMemory();
    }
    this._setPhase("solving");
    this._startSolvingSpinner();

    const progBar = this._el("wcSolveFill");
    const progTxt = this._el("wcSolveStage");
    const setProg = (stage, pct) => {
      if (progTxt) progTxt.textContent = stage;
      if (progBar) progBar.style.width = `${Math.max(4, Math.min(100, pct || 0))}%`;
    };
    setProg("Sending keyframes to local WASM solver...", 6);

    const ipdEl = this._el("wcKnownIpd");
    const ipdRaw = this.skipCardMode && ipdEl ? parseFloat(ipdEl.value) : NaN;
    const knownIpd = Number.isFinite(ipdRaw) && ipdRaw >= 48 && ipdRaw <= 80 ? ipdRaw : null;

    const basisModel = this._selectedBasisModel();
    const isSph = this._isSphereMode();
    const sphTop = !this.skipCardMode && isSph && this.sphereCircle
      ? [Number(this.sphereCircle.cx.toFixed(2)), Number(this.sphereCircle.cy.toFixed(2)), Number(this.sphereCircle.r.toFixed(2))]
      : null;

    // Collect all completed back-to-back head-turn passes (or current partial pass if user finished early on Pass 1)
    const passesToSolve = this.completedPosePasses.slice();
    if (passesToSolve.length === 0 && this.capturedViews.size >= 4) {
      passesToSolve.push([
        ...Array.from(this.capturedViews.values()),
        ...Array.from(this.bonusReturnViews.values()),
      ]);
    }
    const nPasses = Math.max(1, passesToSolve.length);

    const baseCardCal = {
      ref_type: this.skipCardMode ? "none" : (isSph ? "sphere" : "card"),
      sphere_diameter_mm: isSph ? Number(this.sphereDiameterMm.toFixed(2)) : null,
      sphere_circle_px: sphTop,
      card_corners_px: this.skipCardMode || isSph ? null : this.cardCorners,
      landmarks_2d: this.skipCardMode ? null : this.cardLmPx,
      extra_card_quads_px: this.skipCardMode || isSph ? [] : this.extraCardQuads,
      card_shots: this.skipCardMode ? [] : this.confirmedCardShots,
      gaze_mode: this.confirmedGazeMode || "screen",
      card_ipd_samples_mm: this.skipCardMode ? [] : this.confirmedCardIpdSamples,
      known_ipd_mm: knownIpd,
    };

    try {
      // If background coarse shape solve is still finishing (fast user), await it cleanly before finalize!
      if (this._coarsePromise && !this._coarseState) {
        setProg("Finishing background 3D shape coarse pass...", 14);
        await this._coarsePromise.catch(() => null);
      }
      let result = null;
      for (let pi = 0; pi < passesToSolve.length; pi++) {
        const passLabel = nPasses > 1 ? `Pass ${pi + 1}/${nPasses}: ` : "";
        const passProg = (stage, pct) => {
          const base = (pi / nPasses) * 100;
          const span = 100 / nPasses;
          setProg(`${passLabel}${stage}`, Math.round(base + (Math.max(0, Math.min(100, pct || 0)) / 100) * span));
        };
        const payload = {
          img_w: this.imgW,
          img_h: this.imgH,
          device_label: this.deviceLabel,
          basis_model: basisModel,
          card_calibration: baseCardCal,
          views: passesToSolve[pi],
          previous_fits: this.previousFits,
          coarse_state: pi === 0 && this._coarseState ? this._coarseState : null,
        };
        result = await this.api.reconstructWebcamScan(payload, passProg);
        if (result?.report?.webcam?.fit_params) {
          this.previousFits.push(result.report.webcam.fit_params);
        }
      }
      // Clear raw capture buffers from RAM immediately
      this._resetPoseState(true);
      this.cardCorners = null;
      this.sphereCircle = null;
      this.cardLmPx = null;
    this._latchedPersonalGeo = null;
      this.confirmedCardShots = [];
      this.confirmedCardIpdSamples = [];
      this.extraCardQuads = [];
      this.discardedFitsStack = [];
      this._fitsDirtySinceSolve = false;
      this.latestResult = result;
      // Stay inside the scanner modal so the user can review scale & average multiple scans before advancing!
      this._renderReviewPanel(result);
      this._setPhase("review");
    } catch (err) {
      console.error("[WebcamScanner] reconstruction failed:", err);
      alert(`Webcam 3D reconstruction failed: ${err.message || err}`);
      if (this.latestResult) {
        this._setPhase("review");
      } else {
        this.close();
      }
    }
  }
}
