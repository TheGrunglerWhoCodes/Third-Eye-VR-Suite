import { CADViewer3D } from "./viewer3d.js?v=20261230f";
import { StudioApiClient } from "./api_client.js?v=20261227g";
import { WebcamFaceScanner } from "./webcam_scanner.js?v=20261228j";

const $ = (id) => document.getElementById(id);
const api = new StudioApiClient();

function escapeHtml(val) {
  return String(val ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

const IS_MOBILE_OS = /iPad|iPhone|iPod|Android/i.test(navigator.userAgent || "")
  || (navigator.platform === "MacIntel" && (navigator.maxTouchPoints || 0) > 1);
const MAX_SCAN_FILES = IS_MOBILE_OS ? 10 : 25;
const MAX_SINGLE_SCAN_MB = IS_MOBILE_OS ? 75 : 250;
const MAX_SCAN_TOTAL_MB = IS_MOBILE_OS ? 250 : 1024;
const MAX_SCAN_TOTAL_LABEL = IS_MOBILE_OS ? "250 MB" : "1 GB";
const MAX_SINGLE_SCAN_BYTES = MAX_SINGLE_SCAN_MB * 1024 * 1024;
const MAX_SCAN_TOTAL_BYTES = MAX_SCAN_TOTAL_MB * 1024 * 1024;
const ALLOWED_SCAN_EXTS = new Set(["ply", "obj", "stl", "glb", "gltf"]);

const MAGNET_PRESETS = {
  "3x1": { d: 3.25, depth: 1.20 },
  "3x2": { d: 3.25, depth: 2.20 },
  "4x2": { d: 4.25, depth: 2.20 },
  "4x3_stack": { d: 4.25, depth: 6.20 },
  "4x2_stack": { d: 4.25, depth: 6.20 },
  "3_16_oem": { d: 5.00, depth: 7.80 },
  "5x2": { d: 5.30, depth: 2.20 },
  "5x3": { d: 5.30, depth: 3.20 },
  "6x2": { d: 6.30, depth: 2.20 },
  "6x3": { d: 6.30, depth: 3.20 },
  "7x2": { d: 7.30, depth: 2.25 },
};

// Boot-time headset profile defaults (hydrated directly from generator/headsets.py via /api/defaults once ready)
const HEADSET_UI = {
  steam_frame: {
    id: "steam_frame",
    name: "Valve Steam Frame",
    shortName: "Steam Frame",
    brand: "valve",
    family: "valve",
    zipPrefix: "Custom Frame",
    comingSoon: false,
    mountType: "magnetic",
    mountRigidity: "tpu_or_rigid",
    supportedModes: ["custom_1piece_tpu", "custom_face", "stock_spacer"],
    defaultMode: "custom_1piece_tpu",
    defaultEr: 12.5,
    erMin: 6.0,
    erMax: 25.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x2",
    defaultOpenNoseCutout: false,
    nominalIpd: 70.86,
    ipdClampMm: [58.0, 72.0],
    previewAsset: "valve/steam_frame_headset_preview.ply?v=3",
    cadCredit: "Reference headset geometry derived from Valve's official public Steam Frame CAD STEP release.",
    capabilities: {
      amvr_clearance: true,
      nose_flaps: true,
      nose_blocker: true,
      open_nose_cutout: false,
      mjf_hollow: true,
      custom_spacer: true,
      bsb1_ipd_plates: false,
      wide_forehead_carrier: false,
    },
    sceneLayers: [
      { id: "ref_headset", asset: "valve/steam_frame_headset_preview.ply?v=3", label: "Headset", color: [0.22, 0.25, 0.32], swatch: "#475569", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: ["ref_ets_L", "ref_ets_R"], role: "headset" },
      { id: "ref_nose_gasket", asset: "valve/head_strap/NG__02.stl", label: "Light Blocker", color: [0.145, 0.165, 0.212], swatch: "#a78bfa", alpha: 1.0, visible: true, role: "nose_blocker" },
      { id: "ref_nose_gasket_ext", asset: "valve/head_strap/NG__01.stl", label: null, color: [0.145, 0.165, 0.212], alpha: 1.0, visible: false, role: "nose_blocker_ext" },
      { id: "ref_lens_L", asset: "valve/core/ETS__05_preview.ply?v=2", label: "Lenses", swatch: "#e2e8f0", color: [1.0, 1.0, 1.0], alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_lens_R"], role: "lens" },
      { id: "ref_lens_R", asset: "valve/core/ETS__06_preview.ply?v=2", label: null, color: [1.0, 1.0, 1.0], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens" },
      { id: "ref_ets_L", asset: "valve/core/ETS__01_preview.ply?v=1", label: null, color: [0.22, 0.25, 0.32], alpha: 1.0, visible: true, ipd_slide: "L", role: "lens_housing" },
      { id: "ref_ets_R", asset: "valve/core/ETS__03_preview.ply?v=1", label: null, color: [0.22, 0.25, 0.32], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens_housing" },
    ],
    magnetOptions: [
      { value: "5x3", label: "Ø5×3 mm (standard)" },
      { value: "5x2", label: "Ø5×2 mm (slim)" },
      { value: "6x2", label: "Ø6×2 mm" },
      { value: "7x2", label: "Ø7×2 mm (Valve OEM)" },
      { value: "custom", label: "Custom Size..." },
    ],
  },
  valve_index: {
    id: "valve_index",
    name: "Valve Index",
    shortName: "Valve Index",
    brand: "valve",
    family: "valve",
    zipPrefix: "Custom Valve Index",
    comingSoon: false,
    experimental: true,
    mountType: "magnetic",
    mountRigidity: "rigid_preferred",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_1piece_tpu",
    previewAsset: "index/index_mounts_preview.ply?v=1",
    cadCredit: "Magnetic mount coordinates derived from Valve's official ValveSoftware/IndexHardware CAD (CC BY-NC-SA 4.0); parametric canted lens reference (Experimental: physically untested).",
    defaultOpenNoseCutout: true,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "index/index_mounts_preview.ply?v=1", label: "Magnet Mounts", color: [0.74, 0.78, 0.83], swatch: "#94a3b8", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_lens_L", asset: "index/index_lens_L_preview.ply?v=3", label: "Lenses", swatch: "#38bdf8", color: [0.64, 0.84, 0.96], alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_lens_R"], role: "lens" },
      { id: "ref_lens_R", asset: "index/index_lens_R_preview.ply?v=3", label: null, color: [0.64, 0.84, 0.96], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens" },
    ],
    defaultEr: 15.0,
    erMin: 8.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "4x3_stack",
    defaultSpacerMag: "4x2_stack",
    nominalIpd: 64.0,
    magnetOptions: [
      { value: "4x3_stack", label: "Ø4×3 mm ×2 stack (6 mm deep, Ø7 mm peg)" },
      { value: "3_16_oem", label: "Ø4.76 mm (3/16\") ×2-3 stack (7.8 mm Valve OEM)" },
      { value: "4x2_stack", label: "Ø4×2 mm ×3 stack (6 mm deep, Ø7 mm peg)" },
      { value: "custom", label: "Custom Size..." },
    ],
  },
  bsb1: {
    id: "bsb1",
    name: "Bigscreen Beyond 1",
    shortName: "Beyond 1",
    brand: "bsb",
    family: "bsb",
    zipPrefix: "Custom Beyond 1",
    comingSoon: false,
    mountType: "magnetic",
    mountRigidity: "tpu_or_rigid",
    supportedModes: ["custom_1piece_tpu", "custom_face", "bsb1_ipd_plates"],
    defaultMode: "custom_1piece_tpu",
    defaultEr: 11.5,
    erMin: 7.0,
    erMax: 22.0,
    spacerMin: 4.0,
    spacerDefault: 6.0,
    defaultMag: "3x2",
    defaultSpacerMag: "3x2",
    nominalIpd: 68.38,
    previewAsset: "bsb/bsb_headset_preview.ply?v=1",
    cadCredit: "Reference headset geometry & mating surfaces derived from Bigscreen VR Official CAD Data (CC BY 4.0).",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: true, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "bsb/bsb_headset_preview.ply?v=1", label: "Headset", color: [0.22, 0.25, 0.32], swatch: "#475569", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: ["ref_visor"], role: "headset" },
      { id: "ref_visor", asset: "bsb/bsb_visor_preview.ply?v=1", label: null, color: [0.07, 0.08, 0.10], alpha: 1.0, visible: true, outer_shell: true, role: "visor" },
      { id: "ref_lens_L", asset: "bsb/bsb1_optic_L_preview.ply?v=1", label: "Lenses", swatch: "#38bdf8", color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_lens_R"], role: "lens" },
      { id: "ref_lens_R", asset: "bsb/bsb1_optic_R_preview.ply?v=1", label: null, color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens" },
    ],
    magnetOptions: [
      { value: "3x2", label: "Ø3×2 mm (Bigscreen OEM)" },
      { value: "3x1", label: "Ø3×1 mm (slim)" },
      { value: "4x2", label: "Ø4×2 mm (strong)" },
      { value: "custom", label: "Custom Size..." },
    ],
  },
  bsb2: {
    id: "bsb2",
    name: "Bigscreen Beyond 2",
    shortName: "Beyond 2",
    brand: "bsb",
    family: "bsb",
    zipPrefix: "Custom Beyond 2",
    comingSoon: false,
    mountType: "magnetic",
    mountRigidity: "tpu_or_rigid",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_1piece_tpu",
    defaultEr: 12.0,
    erMin: 7.5,
    erMax: 22.0,
    spacerMin: 4.0,
    spacerDefault: 6.0,
    defaultMag: "3x2",
    defaultSpacerMag: "3x2",
    nominalIpd: 67.96,
    previewAsset: "bsb/bsb_headset_preview.ply?v=1",
    cadCredit: "Reference headset geometry & mating surfaces derived from Bigscreen VR Official CAD Data (CC BY 4.0).",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "bsb/bsb_headset_preview.ply?v=1", label: "Headset", color: [0.22, 0.25, 0.32], swatch: "#475569", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: ["ref_visor"], role: "headset" },
      { id: "ref_visor", asset: "bsb/bsb_visor_preview.ply?v=1", label: null, color: [0.38, 0.40, 0.44], alpha: 0.76, visible: true, outer_shell: true, role: "visor" },
      { id: "ref_lens_L", asset: "bsb/bsb2_optic_L_preview.ply?v=1", label: "Lenses", swatch: "#38bdf8", color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_lens_R"], role: "lens" },
      { id: "ref_lens_R", asset: "bsb/bsb2_optic_R_preview.ply?v=1", label: null, color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens" },
    ],
    magnetOptions: [
      { value: "3x2", label: "Ø3×2 mm (Bigscreen OEM)" },
      { value: "3x1", label: "Ø3×1 mm (slim)" },
      { value: "4x2", label: "Ø4×2 mm (strong)" },
      { value: "custom", label: "Custom Size..." },
    ],
  },
  bsb2e: {
    id: "bsb2e",
    name: "Bigscreen Beyond 2e",
    shortName: "Beyond 2e",
    brand: "bsb",
    family: "bsb",
    zipPrefix: "Custom Beyond 2e",
    comingSoon: false,
    mountType: "magnetic",
    mountRigidity: "tpu_or_rigid",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_1piece_tpu",
    defaultEr: 12.5,
    erMin: 8.0,
    erMax: 22.0,
    spacerMin: 4.0,
    spacerDefault: 6.0,
    defaultMag: "3x2",
    defaultSpacerMag: "3x2",
    nominalIpd: 67.96,
    previewAsset: "bsb/bsb_headset_preview.ply?v=1",
    cadCredit: "Reference headset geometry & mating surfaces derived from Bigscreen VR Official CAD Data (CC BY 4.0).",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "bsb/bsb_headset_preview.ply?v=1", label: "Headset", color: [0.22, 0.25, 0.32], swatch: "#475569", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: ["ref_visor"], role: "headset" },
      { id: "ref_visor", asset: "bsb/bsb_visor_preview.ply?v=1", label: null, color: [0.66, 0.16, 0.48], alpha: 0.78, visible: true, outer_shell: true, role: "visor" },
      { id: "ref_lens_L", asset: "bsb/bsb2_optic_L_preview.ply?v=1", label: "Lenses", swatch: "#38bdf8", color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_lens_R"], role: "lens" },
      { id: "ref_lens_R", asset: "bsb/bsb2_optic_R_preview.ply?v=1", label: null, color: [0.22, 0.74, 0.97], alpha: 1.0, visible: true, ipd_slide: "R", role: "lens" },
      { id: "ref_et_L", asset: "bsb/bsb2e_et_L_preview.ply?v=1", label: "Eye-Trackers", color: [0.94, 0.27, 0.27], swatch: "#ef4444", alpha: 1.0, visible: true, ipd_slide: "L", linked_ids: ["ref_et_R"], role: "eye_tracker" },
      { id: "ref_et_R", asset: "bsb/bsb2e_et_R_preview.ply?v=1", label: null, color: [0.94, 0.27, 0.27], alpha: 1.0, visible: true, ipd_slide: "R", role: "eye_tracker" },
    ],
    magnetOptions: [
      { value: "3x2", label: "Ø3×2 mm (Bigscreen OEM)" },
      { value: "3x1", label: "Ø3×1 mm (slim)" },
      { value: "4x2", label: "Ø4×2 mm (strong)" },
      { value: "custom", label: "Custom Size..." },
    ],
  },
  quest1: {
    id: "quest1",
    name: "Oculus Quest 1",
    shortName: "Quest 1",
    brand: "meta",
    family: "meta",
    zipPrefix: "Custom Quest 1",
    comingSoon: false,
    experimental: true,
    mountType: "clip",
    mountRigidity: "rigid_only",
    supportedModes: ["custom_face"],
    defaultMode: "custom_face",
    previewAsset: "quest1/quest1_clip_flange.stl?v=2",
    cadCredit: "Oculus Quest 1 parametric clip flange B-Rep preview (dimensional reference: giraycep Faceplate_Curved.stl). Full interface generator coming soon.",
    defaultOpenNoseCutout: true,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_clip_flange", asset: "quest1/quest1_clip_flange.stl?v=2", label: "Clip Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 1.0, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 15.0,
    erMin: 10.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x2",
    nominalIpd: 64.0,
    magnetOptions: [],
  },
  quest2: {
    id: "quest2",
    name: "Meta Quest 2",
    shortName: "Quest 2",
    brand: "meta",
    family: "meta",
    zipPrefix: "Custom Quest 2",
    comingSoon: false,
    experimental: true,
    mountType: "clip",
    mountRigidity: "rigid_only",
    supportedModes: ["custom_face"],
    defaultMode: "custom_face",
    previewAsset: "quest2/quest2_clip_flange.stl?v=2",
    cadCredit: "Meta Quest 2 parametric NURBS B-Rep clip flange preview (dimensional reference: Przemoc Quest2_facial_interface.stl). Full interface generator coming soon.",
    defaultOpenNoseCutout: true,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_clip_flange", asset: "quest2/quest2_clip_flange.stl?v=2", label: "Clip Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 1.0, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 15.0,
    erMin: 10.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x2",
    nominalIpd: 63.0,
    magnetOptions: [],
  },
  quest3: {
    id: "quest3",
    name: "Meta Quest 3",
    shortName: "Quest 3",
    brand: "meta",
    family: "meta",
    zipPrefix: "Custom Quest 3",
    comingSoon: false,
    experimental: true,
    mountType: "clip",
    mountRigidity: "rigid_only",
    supportedModes: ["custom_face"],
    defaultMode: "custom_face",
    previewAsset: "quest3/quest3_headset_preview.ply?v=16",
    cadCredit: "Meta Quest 3 reference preview mesh & physically test-fitted 2-piece magnetic clip-in carrier (test-print the included quick Clip Test Ring first to confirm filament tolerance).",
    defaultOpenNoseCutout: true,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: false, open_nose_only: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "quest3/quest3_headset_preview.ply?v=16", label: "Headset", color: [0.24, 0.28, 0.36], swatch: "#64748b", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_clip_flange", asset: "quest3/quest3_clip_flange.stl?v=10", label: "Clip Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 0.96, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 15.0,
    erMin: 8.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x2",
    defaultCushionMountType: "magnets",
    defaultCushionMag: "5x3",
    nominalIpd: 64.0,
    magnetOptions: [],
  },
  quest3s: {
    id: "quest3s",
    name: "Meta Quest 3S",
    shortName: "Quest 3S",
    brand: "meta",
    family: "meta",
    zipPrefix: "Custom Quest 3S",
    comingSoon: true,
    mountType: "clip",
    mountRigidity: "rigid_only",
    supportedModes: ["custom_face"],
    defaultMode: "custom_face",
    previewAsset: null,
    cadCredit: "Meta Quest 3S reference CAD and custom 2-piece rigid clip-in interface generator coming soon.",
    defaultOpenNoseCutout: true,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [],
    defaultEr: 15.0,
    erMin: 10.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x2",
    nominalIpd: 63.0,
    magnetOptions: [],
  },
  pico4: {
    id: "pico4",
    name: "Pico 4",
    shortName: "Pico 4",
    brand: "pico",
    family: "pico",
    zipPrefix: "Custom Pico 4",
    comingSoon: false,
    experimental: true,
    mountType: "magnetic",
    mountRigidity: "rigid_preferred",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_face",
    previewAsset: "pico4/pico4_bezel_preview.ply?v=1",
    cadCredit: "Clean-room parametric Pico 4 / 4 Pro / 4 Ultra magnetic mount flange and mating grid (4x 5x3 or 6x3 mm magnets + 2x 2.8 mm alignment pins). Experimental: test print fit before final casting.",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "pico4/pico4_bezel_preview.ply?v=1", label: "Headset Bezel", color: [0.24, 0.28, 0.36], swatch: "#64748b", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_clip_flange", asset: "pico4/pico4_mount_flange.stl?v=1", label: "Magnetic Mount Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 0.94, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 13.0,
    erMin: 9.0,
    erMax: 22.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x3",
    nominalIpd: 62.0,
    magnetOptions: [
      { value: "5x3", label: "Ø5x3 mm (standard)" },
      { value: "6x3", label: "Ø6x3 mm (strong)" },
    ],
  },
  pico4_pro: {
    id: "pico4_pro",
    name: "Pico 4 Pro / Enterprise",
    shortName: "Pico 4 Pro",
    brand: "pico",
    family: "pico",
    zipPrefix: "Custom Pico 4 Pro",
    comingSoon: false,
    experimental: true,
    mountType: "magnetic",
    mountRigidity: "rigid_preferred",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_face",
    previewAsset: "pico4/pico4_bezel_preview.ply?v=1",
    cadCredit: "Clean-room parametric Pico 4 Pro / Enterprise magnetic mount flange and mating grid (shared Pico 4 mount footprint, eye-tracking safe clearance). Experimental: test print fit before final casting.",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, eye_tracking_keepout: true, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "pico4/pico4_bezel_preview.ply?v=1", label: "Headset Bezel", color: [0.24, 0.28, 0.36], swatch: "#64748b", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_clip_flange", asset: "pico4/pico4_mount_flange.stl?v=1", label: "Magnetic Mount Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 0.94, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 13.5,
    erMin: 10.0,
    erMax: 22.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x3",
    nominalIpd: 62.0,
    magnetOptions: [
      { value: "5x3", label: "Ø5x3 mm (standard)" },
      { value: "6x3", label: "Ø6x3 mm (strong)" },
    ],
  },
  pico4_ultra: {
    id: "pico4_ultra",
    name: "Pico 4 Ultra",
    shortName: "Pico 4 Ultra",
    brand: "pico",
    family: "pico",
    zipPrefix: "Custom Pico 4 Ultra",
    comingSoon: false,
    experimental: true,
    mountType: "magnetic",
    mountRigidity: "rigid_preferred",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_face",
    previewAsset: "pico4/pico4_bezel_preview.ply?v=1",
    cadCredit: "Clean-room parametric Pico 4 Ultra magnetic mount flange and mating grid (shared Pico 4 facial interface footprint). Experimental: test print fit before final casting.",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "pico4/pico4_bezel_preview.ply?v=1", label: "Headset Bezel", color: [0.24, 0.28, 0.36], swatch: "#64748b", alpha: 1.0, visible: true, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_clip_flange", asset: "pico4/pico4_mount_flange.stl?v=1", label: "Magnetic Mount Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 0.94, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 13.0,
    erMin: 9.0,
    erMax: 22.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "5x3",
    defaultSpacerMag: "5x3",
    nominalIpd: 62.0,
    magnetOptions: [
      { value: "5x3", label: "Ø5x3 mm (standard)" },
      { value: "6x3", label: "Ø6x3 mm (strong)" },
    ],
  },
  pico_neo3: {
    id: "pico_neo3",
    name: "Pico Neo 3 Link / Pro",
    shortName: "Pico Neo 3",
    brand: "pico",
    family: "pico",
    zipPrefix: "Custom Pico Neo 3",
    comingSoon: false,
    experimental: true,
    mountType: "magnetic",
    mountRigidity: "rigid_preferred",
    supportedModes: ["custom_1piece_tpu", "custom_face"],
    defaultMode: "custom_face",
    previewAsset: "pico_neo3/pico_neo3_gasket_preview.ply?v=1",
    cadCredit: "Clean-room parametric Pico Neo 3 Link / Pro magnetic mount flange and mating grid (4x 4x2 or 5x2 mm magnets), derived from dubi's CC-BY reference (Thingiverse 5453290). Experimental: test print fit before final casting.",
    defaultOpenNoseCutout: false,
    capabilities: { amvr_clearance: false, nose_flaps: false, nose_blocker: false, open_nose_cutout: true, mjf_hollow: false, custom_spacer: false, bsb1_ipd_plates: false, wide_forehead_carrier: true },
    sceneLayers: [
      { id: "ref_headset", asset: "pico_neo3/pico_neo3_gasket_preview.ply?v=1", label: "Reference Gasket", color: [0.24, 0.28, 0.36], swatch: "#64748b", alpha: 0.45, visible: false, polygon_offset: true, linked_ids: [], role: "headset" },
      { id: "ref_clip_flange", asset: "pico_neo3/pico_neo3_mount_flange.stl?v=1", label: "Magnetic Mount Flange", color: [0.0, 0.77, 0.63], swatch: "#00c5a0", alpha: 0.94, visible: true, linked_ids: [], role: "clip_flange" },
    ],
    defaultEr: 14.0,
    erMin: 10.0,
    erMax: 24.0,
    spacerMin: 6.0,
    spacerDefault: 8.0,
    defaultMag: "4x2",
    defaultSpacerMag: "4x2",
    nominalIpd: 63.0,
    magnetOptions: [
      { value: "4x2", label: "Ø4x2 mm (standard)" },
      { value: "5x2", label: "Ø5x2 mm (strong)" },
    ],
  },
};

// Hold Meta, Pico & Valve Index as Coming Soon with preview meshes disabled for v2.5; mark BSB as experimental
for (const hs of Object.values(HEADSET_UI)) {
  if (hs.brand === "bsb") {
    hs.experimental = true;
  } else if (hs.brand === "meta" || hs.brand === "pico" || hs.id === "valve_index") {
    hs.comingSoon = true;
    hs.experimental = false;
    hs.previewAsset = null;
    hs.sceneLayers = [];
  }
}

function hydrateHeadsetsFromBackend(profiles) {
  if (!profiles || typeof profiles !== "object") return;
  for (const [hid, p] of Object.entries(profiles)) {
    if (!p || typeof p !== "object") continue;
    const prev = HEADSET_UI[hid] || {};
    const magPresets = p.magnet_presets && typeof p.magnet_presets === "object"
      ? Object.entries(p.magnet_presets).map(([k, v]) => ({ value: k, label: v.label || k })).concat(
          Object.keys(p.magnet_presets).length ? [{ value: "custom", label: "Custom Size..." }] : [],
        )
      : (prev.magnetOptions || []);
    HEADSET_UI[hid] = {
      ...prev,
      id: p.id || hid,
      name: p.name || prev.name || hid,
      shortName: p.short_name || prev.shortName || hid,
      brand: p.brand || prev.brand || (p.family === "steam_frame" ? "valve" : p.family) || "valve",
      family: p.brand || prev.family || "valve",
      zipPrefix: p.zip_prefix || prev.zipPrefix || hid,
      comingSoon: Boolean(p.coming_soon),
      experimental: Boolean(p.experimental ?? prev.experimental),
      mountType: p.mount_type || prev.mountType || "magnetic",
      mountRigidity: p.mount_rigidity || prev.mountRigidity || "tpu_or_rigid",
      supportedModes: Array.isArray(p.supported_modes) ? p.supported_modes : (prev.supportedModes || ["custom_1piece_tpu", "custom_face"]),
      defaultMode: p.default_mode || prev.defaultMode || "custom_1piece_tpu",
      defaultEr: Number(p.default_eye_relief_mm ?? prev.defaultEr ?? 15.0),
      erMin: Number(p.eye_relief_min_mm ?? prev.erMin ?? 6.0),
      erMax: Number(p.eye_relief_max_mm ?? prev.erMax ?? 25.0),
      spacerMin: Number(p.spacer_min_mm ?? prev.spacerMin ?? 2.0),
      spacerDefault: Number(p.default_spacer_dz_mm ?? prev.spacerDefault ?? 6.0),
      defaultMag: p.default_magnet_preset || prev.defaultMag || "5x3",
      defaultSpacerMag: p.default_spacer_magnet_preset || prev.defaultSpacerMag || "5x2",
      defaultCushionMountType: p.default_cushion_mount_type || prev.defaultCushionMountType || "pegs",
      defaultCushionMag: p.default_cushion_magnet_preset || prev.defaultCushionMag || (p.family === "bsb" ? "3x2" : "5x2"),
      defaultOpenNoseCutout: Boolean(p.default_open_nose_cutout ?? prev.defaultOpenNoseCutout ?? false),
      nominalIpd: Number(p.nominal_ipd_mm ?? prev.nominalIpd ?? 64.0),
      ipdClampMm: Array.isArray(p.solver?.ipd_clamp_mm) && p.solver.ipd_clamp_mm.length === 2
        ? [Number(p.solver.ipd_clamp_mm[0]), Number(p.solver.ipd_clamp_mm[1])]
        : (prev.ipdClampMm || [58.0, 72.0]),
      previewAsset: p.preview_asset !== undefined ? p.preview_asset : prev.previewAsset,
      cadCredit: p.cad_credit || prev.cadCredit || "",
      capabilities: { ...(prev.capabilities || {}), ...(p.capabilities || {}) },
      sceneLayers: Array.isArray(p.scene_layers) ? p.scene_layers : (prev.sceneLayers || []),
      magnetOptions: magPresets,
    };
  }
}

function getActiveHeadset() {
  return HEADSET_UI[state.headset] || HEADSET_UI.steam_frame;
}
function hsCap(capName, hs = null) {
  const h = hs || getActiveHeadset();
  return Boolean(h && h.capabilities && h.capabilities[capName]);
}
const PEG_PRESETS = {
  std:        { neck_d: 3.20, neck_len: 1.60, head_d: 4.60, head_len: 1.80, s_neck: 3.00, s_head: 4.60 },
  fdm_strong: { neck_d: 3.80, neck_len: 1.70, head_d: 5.40, head_len: 2.00, s_neck: 3.60, s_head: 5.40 },
  heavy:      { neck_d: 4.40, neck_len: 1.80, head_d: 6.20, head_len: 2.20, s_neck: 4.20, s_head: 6.20 },
};
const MATERIAL_PRESETS = {
  firm_tpu: { label: "Firm TPU (95A)", squeeze_mm: 0.00, temple_squeeze_mm: 0.00, flare_in_mm: 0.00, flare_out_mm: 1.50, edge_round_mm: 3.00, surface_smoothness: 0.60 },
  soft_tpu: { label: "Soft / Foam TPU", squeeze_mm: 0.25, temple_squeeze_mm: 0.25, flare_in_mm: 0.25, flare_out_mm: 1.60, edge_round_mm: 3.25, surface_smoothness: 0.65 },
  silicone: { label: "Silicone (00-30)", squeeze_mm: 0.50, temple_squeeze_mm: 0.50, flare_in_mm: 0.50, flare_out_mm: 1.75, edge_round_mm: 3.50, surface_smoothness: 0.70 },
};

const MODE_DESCRIPTIONS = {
  custom_1piece_tpu:
    "<b>Outputs:</b> 1 seamless watertight STL contoured to your face scan - print in Foaming TPU or 85A-95A TPU, drop in 6 magnets, and snap onto the headset.",
  custom_face:
    "<b>Outputs:</b> Rigid face-fitted FDM Carrier + custom silicone cushion made using the included 2-part ASA mold, plus an optional 1-piece Fit-Check STL.",
  stock_spacer:
    "<b>Outputs:</b> Default Steam Frame magnetic spacer with custom depth (no face scan needed) - snaps between the headset and Valve's <b>unmodified stock cushion</b>.",
  stock_2piece:
    "<b>Outputs:</b> Generic left-right symmetric Valve stock-shape Carrier + Silicone/TPU Cushions (+ optional 2-part ASA Mold) - zero face scan required.",
  bsb1_ipd_plates:
    "<b>Outputs:</b> Custom Left (OS) &amp; Right (OD) replacement internal optical IPD plates for refurbishing a Bigscreen Beyond 1 (+ SteamVR <code>lighthouse_console</code> calibration guide) - zero face scan required.",
};

const BSB1_MONO_PD_MIN = 26.5;
const BSB1_MONO_PD_MAX = 34.5;
const BSB1_NOMINAL_MONO_PD = 32.0;

const LANDMARK_MARKER_IDS = { pupil_L: "m_pL", pupil_R: "m_pR", nose_tip: "m_nose" };

const state = {
  headset: "steam_frame",
  lastValveHeadset: "steam_frame",
  lastBsbHeadset: "bsb2e",
  lastMetaHeadset: "quest3",
  lastPicoHeadset: "pico4",
  mode: "custom_1piece_tpu",
  lastCushionMode: "custom_1piece_tpu",
  modeForcedByHeadset: false,
  buildExtraSpacer: false,
  extraSpacerDz: 0.0,
  buildIpdPlates: false,
  ipdPlateMode: "symmetric",
  ipdPlateOffset: 0.0,
  ipdPlateUserEdited: false,
  printTarget: "fdm",
  pegMode: "pegged",
  cushionMountType: "pegs",
  spacerRearMount: "magnets",
  fitTolerance: "standard",
  meshQuality: "standard",
  view: "result",
  scanFiles: [],
  scanJobId: null,
  lastScanIsWebcam: false,
  landmarks: null,
  basePitchDeg: 0.0,
  sweetSpot: null,
  activePick: null,
  lastTransform: null,
  activeJobId: null,
  lastAudit: null,
  layerMeta: [],
  undoStack: [],
  redoStack: [],
  lastSnapshot: null,
  lastBuiltSnapshot: null,
  downloadAfterGenerate: false,
  restoringHistory: false,
  livePreviewDirty: false,
  livePreviewSeq: 0,
  livePreviewAbort: null,
  livePreviewTimer: null,
  noseBlockerType: "stock",
  openNoseCutout: false,
  snugnessPreset: "thin",
  auditOpSeq: 0,
  activeAuditOp: null,
  savedLiveCollapsed: null,
  savedAuditCollapsed: null,
};

let toastTimer = null;
function showToast(msg) {
  const el = $("toast");
  if (!el) return;
  el.textContent = msg;
  el.classList.add("show");
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => el.classList.remove("show"), 2600);
}

function takeSnapshot() {
  return JSON.stringify({
    cfg: buildConfigFromUI(),
    landmarks: state.landmarks ? structuredClone(state.landmarks) : null,
  });
}

function updateUndoButtons() {
  $("btnUndo").disabled = state.undoStack.length === 0;
  $("btnRedo").disabled = state.redoStack.length === 0;
}

function syncDownloadDirtyState() {
  const btn = $("btnDownloadZip");
  if (!btn || !state.activeJobId || !state.lastBuiltSnapshot) return;
  const isDirty = Boolean(state.livePreviewDirty) || (takeSnapshot() !== state.lastBuiltSnapshot);
  const hasConflicts = !!(state.lastAudit && state.lastAudit.overall_status !== "pass");
  btn.classList.toggle("stale", isDirty);
  btn.classList.toggle("has-conflicts", !isDirty && hasConflicts);
  if (isDirty) {
    btn.title = "Live preview changes pending - click Rebuild & Re-Check (or click here to regenerate & download ZIP)";
  } else if (hasConflicts) {
    btn.title = "3D audit has unresolved conflicts/warnings - click to review or export anyway";
  } else {
    btn.title = "Download latest generated ZIP bundle";
  }
  const auditDrawer = $("auditDrawer");
  if (auditDrawer) auditDrawer.classList.toggle("is-stale", isDirty);
  const staleNote = $("auditStaleNote");
  if (staleNote) staleNote.classList.toggle("hidden", !isDirty);
  const genBtn = $("btnGenerate");
  if (genBtn && state.activeJobId) {
    genBtn.classList.toggle("btn-generate-subdued", !isDirty);
    genBtn.textContent = isDirty ? "Rebuild & Re-Check" : "Re-Run 3D Audit";
  }
}

function commitHistory(label = "Change") {
  if (state.restoringHistory) return;
  const nowSnap = takeSnapshot();
  if (state.lastSnapshot && state.lastSnapshot !== nowSnap) {
    state.undoStack.push({ snap: state.lastSnapshot, label });
    if (state.undoStack.length > 60) state.undoStack.shift();
    state.redoStack = [];
  }
  state.lastSnapshot = nowSnap;
  updateUndoButtons();
  syncDownloadDirtyState();
}

function restoreSnapshot(snapJson) {
  state.restoringHistory = true;
  try {
    const parsed = JSON.parse(snapJson);
    applyConfigToUI(parsed.cfg);
    if (parsed.landmarks) {
      state.landmarks = structuredClone(parsed.landmarks);
      updateFaceTransformPreview();
    }
    state.lastSnapshot = takeSnapshot();
  } finally {
    state.restoringHistory = false;
  }
  updateUndoButtons();
  syncDownloadDirtyState();
  if (state.livePreviewDirty) scheduleLiveCushionPreview(true);
}

function doUndo() {
  if (!state.undoStack.length) return;
  const currentSnap = takeSnapshot();
  const entry = state.undoStack.pop();
  state.redoStack.push({ snap: currentSnap, label: entry.label });
  restoreSnapshot(entry.snap);
  showToast(`↩ Undid: ${entry.label}`);
}

function doRedo() {
  if (!state.redoStack.length) return;
  const currentSnap = takeSnapshot();
  const entry = state.redoStack.pop();
  state.undoStack.push({ snap: currentSnap, label: entry.label });
  restoreSnapshot(entry.snap);
  showToast(`↪ Redid: ${entry.label}`);
}

let viewer = null;
try {
  viewer = new CADViewer3D($("glCanvas"), {
    onPick: (hit) => {
      if (!state.activePick || !state.landmarks) return;
      const picked = state.activePick;
      state.landmarks[picked] = hit.local.map((v) => Math.round(v * 100) / 100);
      setPickMode(null);
      updateFaceTransformPreview({ solveSweetSpot: true }).then(() => {
        const mid = LANDMARK_MARKER_IDS[picked];
        if (mid) viewer.pulseMarker(mid, 1);
        if (state.snugnessPreset !== "off") runAutoSnugTight(false);
        commitHistory(`Move ${picked.replace("_", " ")}`);
      });
    },
  });
} catch (webglErr) {
  console.error("[TEVRS] WebGL initialization failed:", webglErr);
  const st = $("bootStage");
  const nt = $("bootNote");
  const retry = $("btnBootRetry");
  if (st) st.textContent = "3D Graphics (WebGL) Unavailable";
  if (nt) nt.textContent = "Please enable hardware acceleration in your browser settings or try Chrome, Edge, Firefox, or Safari.";
  if (retry) retry.classList.remove("hidden");
  throw webglErr;
}

// ------------------------------------------------------------ Layer UI helper
function setLayerGroupVisible(lm, visible) {
  if (!lm) return;
  viewer.setLayerVisible(lm.id, !!visible);
  if (Array.isArray(lm.linkedIds)) {
    for (const cid of lm.linkedIds) viewer.setLayerVisible(cid, !!visible);
  }
}

function renderLayerPanel() {
  const box = $("layerList");
  box.innerHTML = "";
  const xrayWrap = $("wrapXrayConflicts");
  const hasConflicts = state.layerMeta.some(
    (lm) => lm.isConflict || String(lm.id || "").startsWith("conflict_") || /collide|conflict/i.test(lm.label || ""),
  );
  if (xrayWrap) xrayWrap.classList.toggle("hidden", !hasConflicts);
  if (state.layerMeta.length === 0) {
    const hs = getActiveHeadset();
    const empty = document.createElement("div");
    empty.style.cssText = "color:var(--muted); font-size:11px; line-height:1.4;";
    empty.textContent = hs.comingSoon && !hs.previewAsset
      ? `${hs.name} 3D reference model coming soon.`
      : "No 3D layers loaded.";
    box.appendChild(empty);
    return;
  }
  const hasCushionGenerated = Boolean(state.activeJobId) || state.layerMeta.some((m) => String(m.id || "").startsWith("gen_"));
  const hasScanOrCushion = hasCushionGenerated || Boolean(state.scanJobId) || state.layerMeta.some((m) => m.id === "face");
  for (const lm of state.layerMeta) {
    // Keep Light Blocker folded into default headset view until a cushion has been generated
    if (lm.id === "ref_nose_gasket" && !hasCushionGenerated) continue;
    // Keep Lenses uncluttered until a face scan or cushion exists, then allow independent toggling
    if (lm.id === "ref_lens_L" && !hasScanOrCushion) continue;
    const row = document.createElement("div");
    row.className = "layer-item";
    const safeColor = /^#[0-9a-fA-F]{3,8}$/.test(lm.colorHex || "") ? lm.colorHex : "#94a3b8";
    row.innerHTML = `
      <label>
        <input type="checkbox" ${lm.visible ? "checked" : ""} />
        <span class="layer-swatch" style="background:${safeColor};"></span>
        <span>${escapeHtml(lm.label)}</span>
      </label>
    `;
    const chk = row.querySelector("input");
    chk.addEventListener("change", async () => {
      lm.visible = chk.checked;
      if (chk.checked && lm.lazyLoad && !viewer.layers.has(lm.id)) {
        const loader = lm.lazyLoad;
        lm.lazyLoad = null;
        try {
          await loader();
        } catch (err) {
          console.error(`Failed lazy-loading layer ${lm.id}:`, err);
          lm.visible = false;
          chk.checked = false;
          return;
        }
      }
      setLayerGroupVisible(lm, lm.visible);
      if (lm.id === "ref_headset" && !hasScanOrCushion) {
        const lensMeta = state.layerMeta.find((x) => x.id === "ref_lens_L");
        if (lensMeta) {
          lensMeta.visible = lm.visible;
          setLayerGroupVisible(lensMeta, lm.visible);
        }
      }
      if (lm.id === "ref_headset" || lm.id === "ref_nose_gasket") syncNoseBlockerVisibility();
      if (lm.id === "gen_extra_spacer") syncExtraSpacerPreviewShift();
    });
    box.appendChild(row);
  }
}

async function addSceneLayer(id, url, label, colorRGB, colorHex, opts = {}) {
  await viewer.loadLayer(id, url, { color: colorRGB, ...opts });
  const existing = state.layerMeta.find((x) => x.id === id);
  const vis = opts.visible !== false;
  const linkedIds = Array.isArray(opts.linkedIds) ? opts.linkedIds : [];
  if (existing) {
    existing.label = label; existing.colorHex = colorHex; existing.visible = vis; existing.lazyLoad = null; existing.linkedIds = linkedIds;
  } else {
    state.layerMeta.push({ id, label, colorHex, visible: vis, lazyLoad: null, linkedIds });
  }
  if (!opts.deferRender) renderLayerPanel();
}

function registerLazySceneLayer(id, label, colorHex, loaderFn) {
  const existing = state.layerMeta.find((x) => x.id === id);
  if (existing) {
    existing.label = label; existing.colorHex = colorHex; existing.visible = false; existing.lazyLoad = loaderFn;
  } else {
    state.layerMeta.push({ id, label, colorHex, visible: false, lazyLoad: loaderFn });
  }
}

function removeLayersByPrefix(prefix) {
  viewer.clearLayers(prefix);
  state.layerMeta = state.layerMeta.filter((x) => !x.id.startsWith(prefix));
  renderLayerPanel();
}

function computeBsb1IpdPlateTargets() {
  const mode = state.ipdPlateMode === "monocular" ? "monocular" : "symmetric";
  const offset = Math.max(-3.0, Math.min(2.0, Number(state.ipdPlateOffset) || 0.0));
  let rawR = 32.0;
  let rawL = 32.0;
  if (mode === "monocular") {
    rawR = Number($("ipdPlateOd")?.value) || 32.0;
    rawL = Number($("ipdPlateOs")?.value) || 32.0;
    rawR += 0.5 * offset;
    rawL += 0.5 * offset;
  } else {
    const farIpd = Number($("ipdPlateTargetIpd")?.value) || 64.0;
    rawR = 0.5 * (farIpd + offset);
    rawL = rawR;
  }
  const pdR = Math.max(BSB1_MONO_PD_MIN, Math.min(BSB1_MONO_PD_MAX, rawR));
  const pdL = Math.max(BSB1_MONO_PD_MIN, Math.min(BSB1_MONO_PD_MAX, rawL));
  const clamped = Math.abs(pdR - rawR) > 0.02 || Math.abs(pdL - rawL) > 0.02;
  return {
    mode,
    offset,
    pdR: Math.round(pdR * 100) / 100,
    pdL: Math.round(pdL * 100) / 100,
    total: Math.round((pdR + pdL) * 100) / 100,
    dxL: pdL - BSB1_NOMINAL_MONO_PD,
    dxR: -(pdR - BSB1_NOMINAL_MONO_PD),
    clamped,
  };
}

function updateBsb1IpdPlateSummaryUI() {
  const pill = $("ipdPlateSummaryPill");
  const t = computeBsb1IpdPlateTargets();
  if (pill) {
    pill.classList.toggle("clamped", t.clamped);
    const clampNote = t.clamped ? " • clamped to 26.5-34.5 mm/eye frame & boss limit" : "";
    pill.innerHTML = `Prints: <b>R${t.pdR.toFixed(1)}</b> / <b>L${t.pdL.toFixed(1)}</b> mm (Total <b>${t.total.toFixed(1)} mm</b>)${clampNote}`;
  }
  const hasScan = Boolean(state.lastTransform && Number.isFinite(Number(state.lastTransform.measured_ipd_mm)));
  if ($("btnSyncIpdFromScan")) $("btnSyncIpdFromScan").classList.toggle("hidden", !hasScan);
  if ($("btnSyncMonoFromScan")) $("btnSyncMonoFromScan").classList.toggle("hidden", !hasScan);
  if (state.headset === "bsb1" && (state.mode === "bsb1_ipd_plates" || state.buildIpdPlates)) {
    updateLensIpdPreview($("ipdAudit")?.value || t.total);
  }
  updateStepSummaryChips();
}

function syncBsb1IpdInputsFromScan(force = false) {
  const d = state.lastTransform;
  if (!d || !Number.isFinite(Number(d.measured_ipd_mm))) return;
  if (!force && state.ipdPlateUserEdited) return;
  const farIpd = Math.round(Number(d.measured_ipd_mm) * 10) / 10;
  if ($("ipdPlateTargetIpd")) $("ipdPlateTargetIpd").value = farIpd.toFixed(1);
  if (d.pd_right_mm != null && d.pd_left_mm != null) {
    if ($("ipdPlateOd")) $("ipdPlateOd").value = Number(d.pd_right_mm).toFixed(1);
    if ($("ipdPlateOs")) $("ipdPlateOs").value = Number(d.pd_left_mm).toFixed(1);
  } else {
    const half = (farIpd * 0.5).toFixed(1);
    if ($("ipdPlateOd")) $("ipdPlateOd").value = half;
    if ($("ipdPlateOs")) $("ipdPlateOs").value = half;
  }
  updateBsb1IpdPlateSummaryUI();
}

// Generic IPD lens slide driven by `hs.sceneLayers` (`ipd_slide: "L" | "R"`) and `hs.nominalIpd`
function updateLensIpdPreview(ipdMm) {
  const hs = getActiveHeadset();
  const layers = Array.isArray(hs.sceneLayers) ? hs.sceneLayers : [];
  const [ipdLo, ipdHi] = Array.isArray(hs.ipdClampMm) && hs.ipdClampMm.length === 2 ? hs.ipdClampMm : [58.0, 72.0];
  const ipd = Math.min(ipdHi, Math.max(ipdLo, Number(ipdMm) || 64.0));
  let dxL = 0.0;
  let dxR = 0.0;
  if (hsCap("bsb1_ipd_plates", hs) && (state.mode === "bsb1_ipd_plates" || state.buildIpdPlates)) {
    const t = computeBsb1IpdPlateTargets();
    dxL = t.dxL;
    dxR = t.dxR;
  } else {
    const nomHalf = 0.5 * (hs.nominalIpd || 68.0);
    const dx = Math.max(-8.0, Math.min(4.5, 0.5 * ipd - nomHalf));
    dxL = dx;
    dxR = -dx;
  }
  const tL = [[1,0,0,dxL],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  const tR = [[1,0,0,dxR],[0,1,0,0],[0,0,1,0],[0,0,0,1]];
  for (const spec of layers) {
    if (spec.ipd_slide === "L" && viewer.layers.has(spec.id)) viewer.setLayerTransform(spec.id, tL);
    else if (spec.ipd_slide === "R" && viewer.layers.has(spec.id)) viewer.setLayerTransform(spec.id, tR);
  }
}

function syncNoseBlockerVisibility(forceHide = false) {
  if (!hsCap("nose_blocker")) {
    if (viewer.layers.has("ref_nose_gasket")) viewer.setLayerVisible("ref_nose_gasket", false);
    if (viewer.layers.has("ref_nose_gasket_ext")) viewer.setLayerVisible("ref_nose_gasket_ext", false);
    return;
  }
  const hasCushion = Boolean(state.activeJobId) || state.layerMeta.some((m) => String(m.id || "").startsWith("gen_"));
  const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
  const ngMeta = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  const show = !forceHide && (hasCushion ? (ngMeta ? ngMeta.visible : true) : (hsMeta ? hsMeta.visible : true));
  const isExt = state.noseBlockerType === "extended";
  if (show && isExt && state.deferredRefSpecs?.ref_nose_gasket_ext && !viewer.layers.has("ref_nose_gasket_ext")) {
    const spec = state.deferredRefSpecs.ref_nose_gasket_ext;
    delete state.deferredRefSpecs.ref_nose_gasket_ext;
    viewer.loadLayer("ref_nose_gasket_ext", spec.url, { color: spec.color, ...spec.opts, visible: true })
      .then(() => syncNoseBlockerVisibility(false))
      .catch((err) => console.error("Failed lazy-loading extended nose blocker:", err));
  }
  // Darker slate-navy rubber (#252a36, ~66% of headset grey) on stock preview; purple highlight once cushion is generated
  const nbColor = hasCushion ? [0.46, 0.40, 0.62] : [0.145, 0.165, 0.212];
  const nbAlpha = hasCushion ? 0.88 : 1.0;
  // Subtle visual-only -0.85 mm Y nudge to eliminate nose-bridge z-fighting slivers against the headset shell
  const nbShift = [[1, 0, 0, 0], [0, 1, 0, -0.85], [0, 0, 1, 0], [0, 0, 0, 1]];
  for (const id of ["ref_nose_gasket", "ref_nose_gasket_ext"]) {
    if (!viewer.layers.has(id)) continue;
    viewer.setLayerColor(id, nbColor);
    viewer.setLayerAlpha(id, nbAlpha);
    viewer.setLayerTransform(id, nbShift);
  }
  if (viewer.layers.has("ref_nose_gasket")) viewer.setLayerVisible("ref_nose_gasket", show && !isExt);
  if (viewer.layers.has("ref_nose_gasket_ext")) viewer.setLayerVisible("ref_nose_gasket_ext", show && isExt);
}

function syncExtraSpacerPreviewShift() {
  const spMeta = state.layerMeta.find((x) => x.id === "gen_extra_spacer");
  const active = Boolean(spMeta && spMeta.visible && state.extraSpacerDz > 0 && state.view === "result");
  const dz = active ? -state.extraSpacerDz : 0.0;
  const shiftM = [[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, dz], [0, 0, 0, 1]];
  for (const id of ["gen_gasket_1piece_tpu", "gen_carrier_fdm", "gen_carrier_mjf", "gen_cushion", "gen_live_preview", "gen_fitring"]) {
    if (viewer.layers.has(id)) viewer.setLayerTransform(id, shiftM);
  }
  if (viewer.layers.has("face_preview") && state.lastTransform?.transform_4x4) {
    const m = state.lastTransform.transform_4x4.map((row) => row.slice());
    m[2][3] += dz;
    viewer.setLayerTransform("face_preview", m);
  }
}

function setNoseBlockerType(type) {
  state.noseBlockerType = type === "extended" ? "extended" : "stock";
  document.querySelectorAll("[data-nose-val]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-nose-val") === state.noseBlockerType);
  });
  const ngMeta = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  if (ngMeta) {
    ngMeta.label = state.noseBlockerType === "extended" ? "Extended Light Blocker" : "Light Blocker";
    renderLayerPanel();
  }
  syncNoseBlockerVisibility(state.view === "align" && !!state.activePick);
}

document.querySelectorAll("[data-nose-val]").forEach((btn) => {
  btn.addEventListener("click", () => setNoseBlockerType(btn.getAttribute("data-nose-val")));
});

function setOpenNoseCutout(isOpen, { silent = false } = {}) {
  const next = Boolean(isOpen);
  state.openNoseCutout = next;
  document.querySelectorAll("[data-open-nose-val]").forEach((btn) => {
    const want = btn.getAttribute("data-open-nose-val") === "open";
    btn.classList.toggle("active", want === next);
  });
  if (!silent) {
    commitHistory(next ? "Nose Cutout: Open Nose" : "Nose Cutout: Closed Arch");
    scheduleLiveCushionPreview(true);
  }
}

document.querySelectorAll("[data-open-nose-val]").forEach((btn) => {
  btn.addEventListener("click", () => {
    setOpenNoseCutout(btn.getAttribute("data-open-nose-val") === "open");
  });
});

const SNUGNESS_LABELS = { off: "Off", standard: "Std", thin: "Thin", ultra: "Ultra" };
function setSnugnessPreset(val, { silent = false } = {}) {
  const clean = ["off", "standard", "thin", "ultra"].includes(String(val || "").toLowerCase())
    ? String(val).toLowerCase()
    : "thin";
  state.snugnessPreset = clean;
  document.querySelectorAll("[data-snug-val]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-snug-val") === clean);
  });
  if (!silent && clean !== "off") {
    runAutoSnugTight(true).then(() => commitHistory(`Auto-Fit preset: ${SNUGNESS_LABELS[clean]}`));
  } else if (!silent) {
    commitHistory("Auto-Fit preset: Off");
  }
}

document.querySelectorAll("[data-snug-val]").forEach((btn) => {
  btn.addEventListener("click", () => setSnugnessPreset(btn.getAttribute("data-snug-val")));
});

function updateViewportComingSoonOverlay(hs) {
  const el = $("viewportComingSoon");
  const expWarn = $("sidebarExpWarn");
  const active = hs || getActiveHeadset();
  const isExpOnly = !!(active && !active.comingSoon && active.experimental);
  if (expWarn) {
    expWarn.classList.toggle("hidden", !isExpOnly);
  }
  if (!el) return;
  if (!active || !active.comingSoon) {
    el.classList.add("hidden");
    el.classList.remove("mode-card", "mode-pill", "is-experimental");
    return;
  }
  const titleEl = $("vcsTitle");
  const subEl = $("vcsSub");
  el.classList.remove("hidden");
  el.classList.remove("is-experimental");
  if (active.previewAsset) {
    el.classList.remove("mode-card");
    el.classList.add("mode-pill");
    if (titleEl) titleEl.textContent = `${active.name} • Interface Generation Coming Soon`;
  } else {
    el.classList.remove("mode-pill");
    el.classList.add("mode-card");
    if (titleEl) titleEl.textContent = `${active.name} • Coming Soon`;
    if (subEl) subEl.textContent = "3D headset reference model and custom facial interface generator are currently in development.";
  }
}

function syncHeadsetVisorLayer(visible = null, headsetAlpha = null) {
  const hs = getActiveHeadset();
  const visorSpecs = (hs.sceneLayers || []).filter((s) => s.role === "visor");
  if (!visorSpecs.length) return;
  const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
  const vis = visible !== null ? !!visible : (hsMeta ? hsMeta.visible : true);
  for (const spec of visorSpecs) {
    if (!viewer.layers.has(spec.id)) continue;
    viewer.setLayerVisible(spec.id, vis);
    if (headsetAlpha !== null) {
      const baseAlpha = spec.alpha ?? 1.0;
      viewer.setLayerAlpha(spec.id, Math.min(baseAlpha, Number(headsetAlpha)));
    }
  }
}

async function loadReferenceAssets(headsetId = null) {
  const hid = headsetId || state.headset || "steam_frame";
  const hs = HEADSET_UI[hid] || HEADSET_UI.steam_frame;
  // Remove previous headset ref_* layers cleanly before loading the active headset
  viewer.clearLayers("ref_");
  state.layerMeta = state.layerMeta.filter((m) => !m.id.startsWith("ref_"));
  state.deferredRefSpecs = {};
  updateViewportComingSoonOverlay(hs);

  try {
    const specs = Array.isArray(hs.sceneLayers) ? hs.sceneLayers : [];
    const order = {};
    let ordIdx = 0;
    const jobs = [];
    for (const spec of specs) {
      const url = api.headsetAssetUrl(spec.asset);
      const color = spec.color || [0.5, 0.55, 0.65];
      const opts = {
        alpha: spec.alpha ?? 1.0,
        visible: spec.visible !== false,
        outerShell: !!spec.outer_shell,
        polygonOffset: !!spec.polygon_offset,
        linkedIds: Array.isArray(spec.linked_ids) ? spec.linked_ids : [],
        deferRender: true,
      };
      if (spec.label) {
        order[spec.id] = ordIdx++;
        if (spec.visible === false) {
          // Defer downloading hidden reference layers until the user enables them
          registerLazySceneLayer(spec.id, spec.label, spec.swatch || "#64748b", async () => {
            await viewer.loadLayer(spec.id, url, { color, ...opts, visible: true });
          });
          const meta = state.layerMeta.find((m) => m.id === spec.id);
          if (meta) meta.linkedIds = opts.linkedIds;
        } else {
          jobs.push(addSceneLayer(spec.id, url, spec.label, color, spec.swatch || "#64748b", opts));
        }
      } else if (spec.visible === false) {
        state.deferredRefSpecs[spec.id] = { url, color, opts };
      } else {
        jobs.push(viewer.loadLayer(spec.id, url, { color, ...opts }));
      }
    }
    if (jobs.length) await Promise.all(jobs);
    state.layerMeta.sort((a, b) => (order[a.id] ?? 99) - (order[b.id] ?? 99));
    renderLayerPanel();
    if (hsCap("nose_blocker", hs)) syncNoseBlockerVisibility();
    updateLensIpdPreview($("ipdAudit").value);
    viewer.setCameraPreset("iso");
    viewer.requestRender();
  } catch (e) {
    console.error(`Failed to load ${hs.name} reference assets:`, e);
  }
}

function populateHeadsetMagnetSelect(selEl, options, defaultVal) {
  if (!selEl) return;
  selEl.innerHTML = "";
  for (const opt of options) {
    const o = document.createElement("option");
    o.value = opt.value;
    o.textContent = opt.label;
    selEl.appendChild(o);
  }
  selEl.value = defaultVal;
}

async function setHeadset(headsetId, { reloadAssets = true, resyncDefaults = true } = {}) {
  const hid = HEADSET_UI[headsetId] ? headsetId : "steam_frame";
  const changed = state.headset !== hid;
  state.headset = hid;
  const hs = getActiveHeadset();
  const activeFamily = hs.brand || hs.family || "valve";
  if (activeFamily === "bsb") state.lastBsbHeadset = hid;
  else if (activeFamily === "meta") state.lastMetaHeadset = hid;
  else if (activeFamily === "pico") state.lastPicoHeadset = hid;
  else state.lastValveHeadset = hid;

  document.querySelectorAll(".headset-family-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.family === activeFamily);
  });
  if ($("valveVariantSelector")) $("valveVariantSelector").classList.toggle("hidden", activeFamily !== "valve");
  if ($("bsbVariantSelector")) $("bsbVariantSelector").classList.toggle("hidden", activeFamily !== "bsb");
  if ($("metaVariantSelector")) $("metaVariantSelector").classList.toggle("hidden", activeFamily !== "meta");
  if ($("picoVariantSelector")) $("picoVariantSelector").classList.toggle("hidden", activeFamily !== "pico");
  document.querySelectorAll(".headset-variant-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.headset === hid);
  });

  // Apply declarative capability & supported-mode rules from headset profile (no per-headset hardcoding!)
  const hasNoseFlaps = !hs.comingSoon && hsCap("nose_flaps", hs);
  const isOpenNoseOnly = !hs.comingSoon && hsCap("open_nose_only", hs);
  const hasOpenNoseCutout = !hs.comingSoon && hsCap("open_nose_cutout", hs) && !isOpenNoseOnly;
  const hasAmvr = !hs.comingSoon && hsCap("amvr_clearance", hs);
  const hasCustomSpacer = !hs.comingSoon && hsCap("custom_spacer", hs);
  const hasIpdPlates = !hs.comingSoon && hsCap("bsb1_ipd_plates", hs);
  const supportedModes = Array.isArray(hs.supportedModes) && hs.supportedModes.length
    ? hs.supportedModes
    : ["custom_1piece_tpu", "custom_face"];
  const fallbackMode = hs.defaultMode || supportedModes[0] || "custom_face";

  if ($("wrapNoseFlapsRow")) $("wrapNoseFlapsRow").classList.toggle("hidden", !hasNoseFlaps);
  if ($("wrapOpenNoseRow")) $("wrapOpenNoseRow").classList.toggle("hidden", !hasOpenNoseCutout);
  if ($("wrapAmvrRow")) $("wrapAmvrRow").classList.toggle("hidden", !hasAmvr);
  if (!hasNoseFlaps && $("optNoseFlaps")) $("optNoseFlaps").checked = false;
  if (isOpenNoseOnly) {
    setOpenNoseCutout(true, { silent: true });
  } else if (!hasOpenNoseCutout) {
    setOpenNoseCutout(false, { silent: true });
  } else if (resyncDefaults) {
    setOpenNoseCutout(Boolean(hs.defaultOpenNoseCutout), { silent: true });
  }
  if (!hasAmvr && $("optAmvrClearance")) $("optAmvrClearance").checked = false;
  if (!hasCustomSpacer) state.buildExtraSpacer = false;
  if (!hasIpdPlates) state.buildIpdPlates = false;

  // Only switch away from the user's chosen cushion mode when a headset strictly REQUIRES it
  // (e.g. Quest rigid clip-in mounts require 2-piece). Preserve `lastCushionMode` so switching back restores it!
  let modeChanged = false;
  if (state.modeForcedByHeadset && supportedModes.includes(state.lastCushionMode)) {
    state.mode = state.lastCushionMode;
    state.modeForcedByHeadset = false;
    modeChanged = true;
  } else if (!supportedModes.includes(state.mode)) {
    const wasCushion = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
    state.mode = supportedModes.includes(state.lastCushionMode) ? state.lastCushionMode : fallbackMode;
    state.modeForcedByHeadset = wasCushion && (state.mode !== state.lastCushionMode);
    modeChanged = true;
  }
  if (modeChanged) {
    document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === state.mode));
    if ($("modeSummary")) $("modeSummary").innerHTML = MODE_DESCRIPTIONS[state.mode] || "";
  }

  // Update magnet preset dropdowns for magnetic headsets
  const isSpacer = state.mode === "stock_spacer";
  const defMag = isSpacer ? hs.defaultSpacerMag : hs.defaultMag;
  if (hs.mountType === "magnetic" && hs.magnetOptions && hs.magnetOptions.length) {
    populateHeadsetMagnetSelect($("magnetPreset"), hs.magnetOptions, defMag);
    populateHeadsetMagnetSelect($("rearMagnetPreset"), hs.magnetOptions, hs.defaultSpacerMag);
    if (MAGNET_PRESETS[defMag]) {
      $("magnetD").value = MAGNET_PRESETS[defMag].d.toFixed(2);
      $("magnetDepth").value = MAGNET_PRESETS[defMag].depth.toFixed(2);
    }
    if (MAGNET_PRESETS[hs.defaultSpacerMag]) {
      $("rearMagnetD").value = MAGNET_PRESETS[hs.defaultSpacerMag].d.toFixed(2);
      $("rearMagnetDepth").value = MAGNET_PRESETS[hs.defaultSpacerMag].depth.toFixed(2);
    }
  }
  if (resyncDefaults) {
    const defCmt = hs.defaultCushionMountType || "pegs";
    const defCmag = hs.defaultCushionMag || (hs.family === "bsb" ? "3x2" : "5x2");
    state.cushionMountType = defCmt === "magnets" ? "magnets" : (defCmt === "velcro" && hs.id === "steam_frame" ? "velcro" : "pegs");
    setSegmented("segCushionMountType", state.cushionMountType);
    state.spacerRearMount = "magnets";
    setSegmented("segSpacerRearMount", state.spacerRearMount);
    if ($("cushionMagnetPreset")) $("cushionMagnetPreset").value = defCmag;
    if (MAGNET_PRESETS[defCmag]) {
      if ($("cushionMagnetD")) $("cushionMagnetD").value = MAGNET_PRESETS[defCmag].d.toFixed(2);
      if ($("cushionMagnetDepth")) $("cushionMagnetDepth").value = MAGNET_PRESETS[defCmag].depth.toFixed(2);
    }
  }

  // Update Eye Relief & Spacer slider ranges / defaults
  const erEl = $("eyeRelief");
  if (erEl) {
    erEl.min = String(hs.erMin);
    erEl.max = String(hs.erMax);
    if (resyncDefaults) {
      erEl.value = String(hs.defaultEr);
      $("valEyeRelief").textContent = `${hs.defaultEr.toFixed(1)} mm`;
    }
  }
  const ipdEl = $("ipdAudit");
  if (ipdEl) {
    const [ipdLo, ipdHi] = Array.isArray(hs.ipdClampMm) && hs.ipdClampMm.length === 2 ? hs.ipdClampMm : [58.0, 72.0];
    ipdEl.min = ipdLo.toFixed(1);
    ipdEl.max = ipdHi.toFixed(1);
    const curIpd = Math.round(Math.min(ipdHi, Math.max(ipdLo, Number(ipdEl.value) || 64.0)) * 10) / 10;
    ipdEl.value = curIpd.toFixed(1);
    if ($("valIpdAudit")) $("valIpdAudit").textContent = `${curIpd.toFixed(1)} mm`;
  }
  const spEl = $("spacerDz");
  if (spEl) {
    spEl.min = String(hs.spacerMin);
    if (resyncDefaults && Number(spEl.value) < hs.spacerMin) {
      spEl.value = String(hs.spacerDefault);
      $("valSpacerDz").textContent = `${hs.spacerDefault.toFixed(1)} mm`;
    }
  }
  if ($("cadCredit")) {
    $("cadCredit").textContent = hs.cadCredit || `${hs.name} reference CAD.`;
  }

  // Clear previously generated meshes from another headset so scenes never mix
  if (changed && state.activeJobId) {
    viewer.clearLayers("gen_");
    viewer.clearLayers("conflict_");
    state.layerMeta = state.layerMeta.filter((m) => !m.id.startsWith("gen_") && !m.id.startsWith("conflict_"));
    state.activeJobId = null;
    state.lastAudit = null;
    if ($("btnDownloadZip")) $("btnDownloadZip").classList.add("hidden");
    renderLayerPanel();
  }

  updateViewportComingSoonOverlay(hs);
  syncConditionalControls();
  updateStepSummaryChips();
  if (reloadAssets) {
    await loadReferenceAssets(hid);
  }
  if (changed && state.landmarks && !hs.comingSoon) {
    await updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
  }
  if (changed) {
    showToast(hs.comingSoon ? `${hs.name} (Coming Soon)` : `Switched target headset to ${hs.name}`);
  }
}

document.querySelectorAll(".headset-family-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    const fam = btn.dataset.family;
    const targetId =
      fam === "bsb" ? (state.lastBsbHeadset || "bsb2e")
      : fam === "meta" ? (state.lastMetaHeadset || "quest3")
      : fam === "pico" ? (state.lastPicoHeadset || "pico4")
      : (state.lastValveHeadset || "steam_frame");
    setHeadset(targetId, { reloadAssets: true, resyncDefaults: true });
  });
});
document.querySelectorAll(".headset-variant-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    setHeadset(btn.dataset.headset, { reloadAssets: true, resyncDefaults: true });
  });
});

// ------------------------------------------------------------ Collapsible Step-by-Step Accordion
function getVisibleStepCards() {
  return Array.from(document.querySelectorAll("[data-step-card]")).filter((c) => !c.classList.contains("hidden"));
}

function openStepCard(targetCard) {
  const cards = Array.from(document.querySelectorAll("[data-step-card]"));
  for (const c of cards) {
    c.classList.toggle("step-open", c === targetCard);
  }
  // When opening Step 2 (Landmarks & IPD Check) before a generated mesh exists, hide headset shell so face + dots are unobstructed
  if (targetCard && targetCard.id === "secLandmarks" && state.scanJobId && !state.activeJobId) {
    const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
    const lensMeta = state.layerMeta.find((x) => x.id === "ref_lens_L");
    let changed = false;
    if (hsMeta && hsMeta.visible) {
      hsMeta.visible = false;
      setLayerGroupVisible(hsMeta, false);
      syncHeadsetVisorLayer(false);
      syncNoseBlockerVisibility(true);
      changed = true;
    }
    if (lensMeta && lensMeta.visible) {
      lensMeta.visible = false;
      setLayerGroupVisible(lensMeta, false);
      changed = true;
    }
    if (changed) renderLayerPanel();
    viewer.setCameraPreset("face");
  }
  // When opening Print Options & Hardware, pop the Steam Frame headset & Light Blocker back into view
  if (targetCard && (targetCard.id === "secAddons" || targetCard.id === "secHardware" || targetCard.id === "secGenerate")) {
    if (state.activePick) setPickMode(null);
    const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
    const lensMeta = state.layerMeta.find((x) => x.id === "ref_lens_L");
    let changed = false;
    if (hsMeta && !hsMeta.visible) {
      hsMeta.visible = true;
      setLayerGroupVisible(hsMeta, true);
      if (viewer.layers.has("ref_headset")) {
        viewer.setLayerAlpha("ref_headset", 1.0);
      }
      syncHeadsetVisorLayer(true, 1.0);
      changed = true;
    }
    if (lensMeta && !lensMeta.visible) {
      lensMeta.visible = true;
      setLayerGroupVisible(lensMeta, true);
      changed = true;
    }
    if (changed) renderLayerPanel();
    syncNoseBlockerVisibility(false);
  }
}

function advanceFromStep(card) {
  if (card.id === "secFaceScan" && !state.scanJobId) {
    showToast("Fuse your face scan first to continue (or click any step header to preview options)");
    return;
  }
  if (card.id === "secLandmarks") {
    if (!state.scanJobId) {
      showToast("Capture or upload a face scan in Step 1 first");
      openStepCard($("secFaceScan"));
      return;
    }
    if (!$("optLandmarksVerified")?.checked) {
      showToast("Verify your 3 landmark dots & IPD and check the confirmation box first");
      return;
    }
  }
  card.classList.add("step-done");
  const vis = getVisibleStepCards();
  const idx = vis.indexOf(card);
  if (idx >= 0 && idx + 1 < vis.length) {
    openStepCard(vis[idx + 1]);
    vis[idx + 1].scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else {
    card.classList.remove("step-open");
  }
  updateStepSummaryChips();
}

function updateStepSummaryChips() {
  const modeNames = {
    custom_1piece_tpu: "1-Piece TPU",
    custom_face: "Custom 2-Piece",
    stock_spacer: "Custom Spacer",
    stock_2piece: "Stock 2-Piece",
    bsb1_ipd_plates: "BSB 1 IPD Plates",
  };
  if ($("chipStepMode")) $("chipStepMode").textContent = modeNames[state.mode] || state.mode;

  const isSpacer = state.mode === "stock_spacer";
  const isIpdOnly = state.headset === "bsb1" && state.mode === "bsb1_ipd_plates";
  const skipScan = isSpacer || isIpdOnly;
  const isPhoto = !!$("optPhotogrammetryScale")?.checked;
  const scanChip = $("chipStepScan");
  if (scanChip) {
    scanChip.classList.toggle("muted", skipScan);
    if (isSpacer) {
      scanChip.textContent = "Skipped (Spacer)";
    } else if (isIpdOnly) {
      scanChip.textContent = "Skipped (IPD Plates)";
    } else if (state.scanJobId) {
      scanChip.textContent = isPhoto ? "Fused · Photogrammetry" : "Scan fused";
    } else if (state.scanFiles.length) {
      scanChip.textContent = `${state.scanFiles.length} file(s) selected`;
    } else {
      scanChip.textContent = isPhoto ? "Photogrammetry" : "No scan yet";
    }
  }

  const lmChip = $("chipStepLandmarks");
  if (lmChip) {
    const isVerified = !!$("optLandmarksVerified")?.checked;
    lmChip.classList.toggle("muted", skipScan);
    if (isSpacer) {
      lmChip.textContent = "Skipped (Spacer)";
      lmChip.classList.remove("warn");
    } else if (isIpdOnly) {
      lmChip.textContent = "Skipped (IPD Plates)";
      lmChip.classList.remove("warn");
    } else if (!state.scanJobId) {
      lmChip.textContent = "Scan first";
      lmChip.classList.remove("warn");
    } else if (isVerified && state.lastTransform) {
      lmChip.textContent = `Verified · ${Number(state.lastTransform.measured_ipd_mm).toFixed(1)} mm IPD`;
      lmChip.classList.remove("warn");
    } else if (isVerified) {
      lmChip.textContent = "Verified";
      lmChip.classList.remove("warn");
    } else {
      lmChip.textContent = isPhoto ? "⚠ Set Known IPD" : "⚠ Verify IPD";
      lmChip.classList.add("warn");
    }
  }

  if ($("chipStepHardware")) {
    const hs = getActiveHeadset();
    const isMag = hs.mountType === "magnetic";
    const mp = $("magnetPreset").value;
    const magLbl = isMag ? (mp === "custom" ? `Ø${Number($("magnetD").value).toFixed(1)}` : `Ø${mp}`) : "Rigid Clip";
    const is1Piece = state.mode === "custom_1piece_tpu";
    const spTag = (!isSpacer && state.buildExtraSpacer) ? ` + ${Number($("spacerDz").value).toFixed(1)} mm Spacer` : "";
    const ipdTag = (hsCap("bsb1_ipd_plates", hs) && !isIpdOnly && state.buildIpdPlates) ? " + IPD Plates" : "";
    if (isIpdOnly) {
      const t = computeBsb1IpdPlateTargets();
      $("chipStepHardware").textContent = t.mode === "monocular"
        ? `IPD Plates • R${t.pdR.toFixed(1)} / L${t.pdL.toFixed(1)}`
        : `IPD Plates • ${t.total.toFixed(1)} mm`;
    } else {
      $("chipStepHardware").textContent = isSpacer
        ? `Spacer ${Number($("spacerDz").value).toFixed(1)} mm • ${magLbl}`
        : is1Piece
          ? `1-Piece TPU${spTag}${ipdTag} • ${magLbl}`
          : `2-Piece${spTag}${ipdTag} • ${magLbl}`;
    }
  }
}

document.querySelectorAll("[data-step-card] .section-head").forEach((head) => {
  head.addEventListener("click", () => {
    const card = head.closest("[data-step-card]");
    const wasOpen = card.classList.contains("step-open");
    if (wasOpen) {
      card.classList.remove("step-open");
    } else {
      openStepCard(card);
    }
  });
});

document.querySelectorAll("[data-step-next]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const card = btn.closest("[data-step-card]");
    if (card) advanceFromStep(card);
  });
});

function renumberVisibleSteps() {
  let idx = 1;
  document.querySelectorAll("[data-step-card]").forEach((card) => {
    if (!card.classList.contains("hidden")) {
      const badge = card.querySelector(".step-num");
      if (badge) badge.textContent = String(idx++);
    }
  });
  // If the currently open step just got hidden (e.g., switching to Custom Spacer), keep Step 1 open
  const openCard = document.querySelector("[data-step-card].step-open");
  if (openCard && openCard.classList.contains("hidden")) {
    const vis = getVisibleStepCards();
    if (vis.length) openStepCard(vis[0]);
  }
  updateStepSummaryChips();
}

function syncConditionalControls() {
  const hs = getActiveHeadset();
  const isComingSoon = !!hs.comingSoon;
  const hasIpdPlates = !isComingSoon && hsCap("bsb1_ipd_plates", hs);
  const hasCustomSpacer = !isComingSoon && hsCap("custom_spacer", hs);
  const hasNoseFlaps = !isComingSoon && hsCap("nose_flaps", hs);
  const isMagnetic = hs.mountType === "magnetic";
  const supportedModes = Array.isArray(hs.supportedModes) ? hs.supportedModes : ["custom_1piece_tpu", "custom_face"];
  const is1Piece = state.mode === "custom_1piece_tpu";
  const allowVelcroCushion = hs.id === "steam_frame";
  if (!allowVelcroCushion && state.cushionMountType === "velcro") {
    state.cushionMountType = hs.defaultCushionMountType === "magnets" ? "magnets" : "pegs";
    setSegmented("segCushionMountType", state.cushionMountType);
  }
  const is2Piece = state.mode === "custom_face" || state.mode === "stock_2piece";
  const isVelcroMount = allowVelcroCushion && is2Piece && state.cushionMountType === "velcro";
  const isVelcroPad = isVelcroMount && !!$("optVelcroThirdParty")?.checked;
  const isCustom = (state.mode === "custom_face" && (!isVelcroPad || !!state.scanJobId)) || is1Piece;
  const isSpacer = hasCustomSpacer && state.mode === "stock_spacer";
  const isIpdOnly = hasIpdPlates && state.mode === "bsb1_ipd_plates";

  // Show only interface modes physically supported by the active headset:
  // rigid-clip headsets (Quest 1/2/3) show 2-Piece TPU vs Silicone 2-Piece side by side!
  const isRigidOnly = !supportedModes.includes("custom_1piece_tpu") && supportedModes.includes("custom_face");
  const buildMoldOn = !!$("optBuildMold")?.checked;
  document.querySelectorAll(".mode-btn").forEach((btn) => {
    const isRigidSil = btn.dataset.rigidOnly === "1";
    const visible = isRigidSil ? isRigidOnly : supportedModes.includes(btn.dataset.mode);
    btn.classList.toggle("hidden", !visible);
    if (btn.dataset.mode === "custom_face" && isRigidOnly) {
      btn.classList.toggle("active", state.mode === "custom_face" && ((btn.dataset.mold === "1") === buildMoldOn));
    } else {
      btn.classList.toggle("active", btn.dataset.mode === state.mode);
    }
  });
  if ($("velcroPadControls")) {
    $("velcroPadControls").classList.toggle("hidden", !isVelcroMount);
    if (isVelcroMount) {
      const hasScan = !!state.scanJobId;
      if ($("wrapVelcroAdapterDz")) $("wrapVelcroAdapterDz").classList.toggle("hidden", !isVelcroPad || hasScan);
      if ($("wrapVelcroPadThick")) $("wrapVelcroPadThick").classList.toggle("hidden", !isVelcroPad || !hasScan);
      if ($("velcroPadStatusNote")) {
        $("velcroPadStatusNote").innerHTML = !isVelcroPad
          ? "<b>Custom Velcro 2-piece:</b> smooth pegless Velcro mating faces on both the rigid carrier and your custom-printed TPU/silicone cushion."
          : hasScan
            ? "<b>Face-contoured 3rd-party carrier:</b> shaped to your face scan with a smooth rear Velcro face (skips printed cushion &amp; mold)."
            : "<b>Flat 3rd-party adapter (no scan needed):</b> solid rear Velcro face with 6× front magnets. Add a face scan in Step 1 anytime to contour it to your face.";
      }
    }
  }
  if ($("modeSummary") && state.mode === "custom_face") {
    $("modeSummary").innerHTML = buildMoldOn
      ? "<b>Outputs:</b> Rigid face-fitted Carrier + 2-part ASA silicone cast mold + optional Fit-Check STL."
      : "<b>Outputs:</b> Rigid face-fitted Carrier + direct-print <b>TPU Cushion</b> (no mold - fastest generation!).";
  }

  // Keep Steps 1 & 2 visible (muted when Spacer, standalone BSB1 IPD Plates, or no-scan 3rd-Party Pad is selected)
  $("secFaceScan").classList.toggle("step-optional", !isCustom && !isVelcroPad);
  if ($("secLandmarks")) $("secLandmarks").classList.toggle("step-optional", !isCustom);
  $("wrapCushionDepth").classList.toggle("hidden", !is2Piece);
  if ($("wrapNoseFlaps")) $("wrapNoseFlaps").classList.toggle("hidden", !hasNoseFlaps || state.mode !== "custom_1piece_tpu");
  if ($("btnSkipToSpacer")) $("btnSkipToSpacer").classList.toggle("hidden", !hasCustomSpacer || !!state.scanJobId);
  if ($("btnSkipToIpdPlates")) $("btnSkipToIpdPlates").classList.toggle("hidden", !hasIpdPlates || !!state.scanJobId);

  const ipdPlatesActive = hasIpdPlates && (isIpdOnly || (isCustom && !!state.buildIpdPlates));
  const ipdAcked = !!$("optIpdPlateRiskAck")?.checked;
  if ($("wrapIpdPlateRiskAck")) $("wrapIpdPlateRiskAck").classList.toggle("acked", ipdAcked);

  const genBtn = $("btnGenerate");
  if (genBtn) {
    if (isComingSoon) {
      genBtn.disabled = true;
      genBtn.classList.remove("needs-scan", "is-experimental");
      genBtn.classList.add("is-coming-soon");
      genBtn.textContent = `Coming Soon (${hs.shortName})`;
    } else {
      genBtn.disabled = !!state.activeAuditOp;
      genBtn.classList.remove("is-coming-soon");
      genBtn.classList.toggle("is-experimental", !!hs.experimental);
      const needsScan = isCustom && !state.scanJobId;
      const needsVerify = isCustom && !!state.scanJobId && !$("optLandmarksVerified")?.checked;
      const needsIpdAck = ipdPlatesActive && !ipdAcked;
      genBtn.classList.toggle("needs-scan", needsScan || needsVerify || needsIpdAck);
      genBtn.textContent = needsScan
        ? "Step 1: Prepare Face Scan →"
        : needsVerify
          ? "Step 2: Verify Landmarks & IPD →"
          : needsIpdAck
            ? "Step 3: Acknowledge IPD Plate Risk →"
            : isIpdOnly
              ? "Generate IPD Plates & Audit"
              : isVelcroPad
                ? (state.scanJobId ? "Generate Velcro Carrier & Audit" : "Generate Velcro Adapter & Audit")
                : "Generate & Run 3D Audit";
    }
  }

  // Hide cushion-only or magnet-only hardware fields based on mode & mountType
  if ($("wrapFrontMagnet")) $("wrapFrontMagnet").classList.toggle("hidden", isIpdOnly || !isMagnetic);
  if ($("wrapMeshQualityGroup")) $("wrapMeshQualityGroup").classList.toggle("hidden", isIpdOnly);
  if ($("wrapSlicerPrintGroup")) $("wrapSlicerPrintGroup").classList.toggle("hidden", isIpdOnly);

  const hasSpacer = hasCustomSpacer && (isSpacer || (isCustom && !!state.buildExtraSpacer));
  $("spacerControls").classList.toggle("hidden", !hasSpacer);
  if ($("hwTinkerWrap")) {
    $("hwTinkerWrap").style.display = "";
    $("hwTinkerWrap").style.flexDirection = "";
  }
  if ($("extrasGroup")) {
    $("extrasGroup").style.order = "";
  }
  const spDzEl = $("spacerDz");
  if (spDzEl && hs.id === "steam_frame") {
    const minDz = hs.spacerMin || 6.0;
    spDzEl.min = String(minDz);
    if (Number(spDzEl.value) < minDz) {
      spDzEl.value = String(minDz);
      if ($("valSpacerDz")) $("valSpacerDz").textContent = `${minDz.toFixed(1)} mm`;
    }
  }
  if ($("lblFrontMagnet")) {
    $("lblFrontMagnet").textContent = isSpacer ? "Front Magnet Size (6× seats, headset side)" : "Magnet Size (6× seats)";
  }
  const rearLbl = $("wrapRearMagnet")?.querySelector("label");
  if (rearLbl) {
    rearLbl.textContent = isSpacer
      ? "Rear Magnet Size (6× seats, interface side)"
      : "Spacer Magnet Size (12× seats, 6 front + 6 rear)";
  }
  $("wrapRearMagnet").classList.toggle("hidden", !hasSpacer || !isMagnetic);
  $("customRearMagnetWrap").classList.toggle("hidden", !hasSpacer || !isMagnetic || $("rearMagnetPreset").value !== "custom");
  const isPhoto = !!$("optPhotogrammetryScale")?.checked;
  if ($("wrapPhotogrammetryIpd")) {
    $("wrapPhotogrammetryIpd").classList.toggle("hidden", !isPhoto);
  }
  if ($("landmarkStdPrompt")) $("landmarkStdPrompt").classList.toggle("hidden", isPhoto);
  if ($("landmarkPhotoPrompt")) $("landmarkPhotoPrompt").classList.toggle("hidden", !isPhoto);
  if ($("lblIpdCheckStep")) {
    $("lblIpdCheckStep").textContent = isPhoto
      ? "2. Enter your Known IPD above & confirm scale"
      : "2. Confirm Detected IPD matches your face";
  }
  if ($("lblDetectedIpdTitle")) {
    $("lblDetectedIpdTitle").textContent = isPhoto ? "Calibrated IPD" : "Detected IPD";
  }
  if ($("lblDetectedIpdSub")) {
    $("lblDetectedIpdSub").textContent = isPhoto
      ? "Scan rescaled to match your entered Known IPD"
      : "Should match your real IPD within ~1-2 mm";
  }
  if ($("lblLandmarksVerified")) {
    $("lblLandmarksVerified").textContent = isPhoto
      ? "I placed all 3 landmark dots accurately on my face and entered my exact known IPD."
      : "I verified all 3 landmark dots on my face and confirmed the IPD looks right.";
  }

  $("customMagnetWrap").classList.toggle("hidden", isIpdOnly || !isMagnetic || $("magnetPreset").value !== "custom");
  if ($("wrapPrintTarget")) $("wrapPrintTarget").classList.toggle("hidden", is1Piece || !hsCap("mjf_hollow", hs));
  if ($("wrapMjfWall")) $("wrapMjfWall").classList.toggle("hidden", is1Piece || !hsCap("mjf_hollow", hs) || state.printTarget === "fdm");
  if ($("btnCushionMountVelcro")) {
    $("btnCushionMountVelcro").classList.toggle("hidden", !allowVelcroCushion);
  }
  const isCushMag = state.cushionMountType === "magnets";
  const showPegControls = is2Piece && (allowVelcroCushion || state.hwTinkerMode === "tinker" || hs.defaultCushionMountType === "magnets");
  const showDetailControls = state.hwTinkerMode === "tinker" || hs.defaultCushionMountType === "magnets";
  $("pegControls").classList.toggle("hidden", !showPegControls);
  $("pegOptionsWrap").classList.toggle("hidden", !showPegControls || !showDetailControls || isCushMag || isVelcroMount);
  $("customPegDimsWrap").classList.toggle("hidden", !showPegControls || !showDetailControls || isCushMag || isVelcroMount || $("pegPreset").value !== "custom");
  if ($("cushionMagnetWrap")) {
    $("cushionMagnetWrap").classList.toggle("hidden", !showPegControls || !isCushMag);
  }
  if ($("customCushionMagnetWrap")) {
    const cmpVal = $("cushionMagnetPreset") ? $("cushionMagnetPreset").value : "5x3";
    $("customCushionMagnetWrap").classList.toggle("hidden", !showPegControls || !isCushMag || cmpVal !== "custom");
  }

  const scanNextBtn = $("btnScanContinue");
  if (scanNextBtn) {
    scanNextBtn.disabled = !state.scanJobId;
    scanNextBtn.title = state.scanJobId
      ? "Continue to Landmarks & IPD Check"
      : "Fuse your face scan first to continue (you can still click any step header to inspect options)";
  }
  const lmVerified = !!$("optLandmarksVerified")?.checked;
  if ($("wrapLandmarksVerified")) {
    $("wrapLandmarksVerified").classList.toggle("verified", lmVerified);
  }
  const lmNextBtn = $("btnLandmarksContinue");
  if (lmNextBtn) {
    lmNextBtn.disabled = !state.scanJobId || !lmVerified;
    lmNextBtn.title = !state.scanJobId
      ? "Capture or upload your face scan in Step 1 first"
      : lmVerified
        ? "Continue to Print Options & Hardware"
        : "Verify your 3 landmarks and check the IPD confirmation box above to continue";
  }

  const mqNote = $("meshQualityNote");
  if (mqNote) {
    const isUltra = state.meshQuality === "ultra";
    mqNote.classList.toggle("warn", isUltra);
    mqNote.innerHTML = isUltra
      ? "⚠ <b>Lower-end hardware warning:</b> Ultra-Fine roughly doubles triangle density and uses ~2–3× more RAM &amp; build time in the browser. Use <b>Standard</b> or <b>Fast</b> if your device slows down."
      : "Tip: Use <b>Fast</b> on older laptops or mobile devices; <b>Ultra-Fine</b> uses ~2–3× more RAM &amp; build time.";
  }

  // Extras group (driven declaratively by hs.capabilities!)
  const showMold = state.mode === "stock_2piece";
  const showFitRing = state.mode === "custom_face";
  const showBrowText = !isSpacer && !isIpdOnly;
  const spacerOn = hasCustomSpacer && (isSpacer || (isCustom && !!state.buildExtraSpacer));
  const ipdPlatesOn = hasIpdPlates && (isIpdOnly || (isCustom && !!state.buildIpdPlates));
  $("wrapBuildMold").classList.toggle("hidden", !showMold);
  $("wrapFitRing").classList.toggle("hidden", !showFitRing);
  $("wrapBrowText").classList.toggle("hidden", !showBrowText);
  if ($("wrapCustomSpacer")) {
    $("wrapCustomSpacer").classList.toggle("hidden", !hasCustomSpacer);
    $("wrapCustomSpacer").classList.toggle("expanded", spacerOn);
  }
  if ($("optCustomSpacer")) $("optCustomSpacer").checked = spacerOn;
  if ($("wrapBsbIpdPlates")) {
    $("wrapBsbIpdPlates").classList.toggle("hidden", !hasIpdPlates);
    $("wrapBsbIpdPlates").classList.toggle("expanded", ipdPlatesOn);
  }
  if ($("optBsbIpdPlates")) $("optBsbIpdPlates").checked = ipdPlatesOn;
  if ($("bsbIpdPlateControls")) $("bsbIpdPlateControls").classList.toggle("hidden", !ipdPlatesOn);
  if ($("wrapIpdPlateSym")) $("wrapIpdPlateSym").classList.toggle("hidden", state.ipdPlateMode === "monocular");
  if ($("wrapIpdPlateMono")) $("wrapIpdPlateMono").classList.toggle("hidden", state.ipdPlateMode !== "monocular");
  if ($("descBsbIpdPlates")) {
    $("descBsbIpdPlates").textContent = state.scanJobId
      ? "Also generate custom Left & Right replacement internal IPD plates for your Bigscreen Beyond 1 - bundled into the same ZIP with SteamVR calibration instructions."
      : "Build standalone custom Left & Right replacement internal IPD plates for refurbishing a Bigscreen Beyond 1 (no face scan needed), or scan your face in Step 1 to bundle with a custom cushion.";
  }
  if ($("wrapInterfaceType")) {
    $("wrapInterfaceType").classList.toggle("is-overridden", isSpacer || isIpdOnly);
    $("wrapInterfaceType").classList.toggle("hidden", isSpacer || isIpdOnly);
  }
  const hwPrintDetails = $("hwPrintDetails");
  if (hwPrintDetails) {
    const shouldCollapse = isSpacer || isIpdOnly;
    hwPrintDetails.classList.toggle("is-collapsible", shouldCollapse);
    if (shouldCollapse) {
      hwPrintDetails.open = false;
    } else {
      hwPrintDetails.open = true;
    }
  }
  const silPresetBtn = document.querySelector('.preset-pill[data-mat-preset="silicone"]');
  if (silPresetBtn) {
    silPresetBtn.classList.toggle("hidden", state.mode === "custom_1piece_tpu");
  }
  if ($("modeSummary")) $("modeSummary").classList.add("hidden");
  if ($("hwTinkerWrap")) {
    $("hwTinkerWrap").classList.toggle("hidden", state.hwTinkerMode !== "tinker" && !isSpacer && !isIpdOnly);
  }
  document.querySelectorAll("#segHwTinkerMode .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === (state.hwTinkerMode || "default"));
  });
  if ($("descCustomSpacer")) {
    $("descCustomSpacer").textContent = state.scanJobId
      ? "Also generate a snap-in magnetic depth spacer (great for glasses or extra eye room) - stacks cleanly between the headset and your custom cushion."
      : "Build a standalone magnetic depth spacer for Valve's stock cushion (no face scan needed), or scan your face in Step 1 to bundle it with a custom cushion.";
  }
  $("extrasGroup").classList.toggle("hidden", false);
  if (hasIpdPlates && ipdPlatesOn) {
    updateBsb1IpdPlateSummaryUI();
  }

  renumberVisibleSteps();
}

function setSegmented(groupId, val) {
  document.querySelectorAll(`#${groupId} .seg-btn`).forEach((b) => {
    b.classList.toggle("active", b.dataset.val === val);
  });
}

function applyModeUI(mode, applyRecommendedToggles = true) {
  state.mode = mode;
  state.modeForcedByHeadset = false;
  if (mode === "custom_1piece_tpu" || mode === "custom_face") {
    state.lastCushionMode = mode;
  }
  document.querySelectorAll(".mode-btn").forEach((b) => b.classList.toggle("active", b.dataset.mode === mode));
  $("modeSummary").innerHTML = MODE_DESCRIPTIONS[mode] || "";

  const isSpacer = mode === "stock_spacer";

  if (applyRecommendedToggles) {
    const is1Piece = mode === "custom_1piece_tpu";
    const hs = getActiveHeadset();
    const mp = isSpacer ? hs.defaultSpacerMag : hs.defaultMag;
    $("magnetPreset").value = mp;
    $("magnetD").value = MAGNET_PRESETS[mp].d.toFixed(2);
    $("magnetDepth").value = MAGNET_PRESETS[mp].depth.toFixed(2);
    if (mode === "custom_1piece_tpu" || mode === "custom_face") {
      const sq = is1Piece ? 0.0 : 0.25;
      const tsq = is1Piece ? 0.0 : 0.25;
      const fin = is1Piece ? 0.0 : 0.50;
      const fout = is1Piece ? 1.50 : 1.75;
      $("squeezeMm").value = String(sq); $("valSqueeze").textContent = `${sq.toFixed(2)} mm`;
      $("templeSqueeze").value = String(tsq); $("valTempleSq").textContent = `${tsq.toFixed(2)} mm`;
      $("flareIn").value = String(fin); $("valFlareIn").textContent = `${fin.toFixed(2)} mm`;
      $("flareOut").value = String(fout); $("valFlareOut").textContent = `${fout.toFixed(2)} mm`;
    }
  }

  syncConditionalControls();
  updateLiveEditorVisibility();
  syncLiveControlLabels();
}

document.querySelectorAll(".mode-btn").forEach((b) => b.addEventListener("click", () => {
  if (!state.scanJobId && state.mode === "stock_spacer") {
    state.buildExtraSpacer = false;
  }
  if (!state.scanJobId && state.mode === "bsb1_ipd_plates") {
    state.buildIpdPlates = false;
  }
  if (b.dataset.mold !== undefined && $("optBuildMold")) {
    $("optBuildMold").checked = b.dataset.mold === "1";
  }
  applyModeUI(b.dataset.mode, true);
  commitHistory(`Switch mode to ${b.textContent.trim().split("\n")[0]}`);
}));
if ($("optBsbIpdPlates")) {
  $("optBsbIpdPlates").addEventListener("change", () => {
    const on = $("optBsbIpdPlates").checked;
    if (state.scanJobId) {
      state.buildIpdPlates = on;
      if (state.mode === "bsb1_ipd_plates") {
        applyModeUI(state.lastCushionMode || "custom_1piece_tpu", false);
      } else {
        syncConditionalControls();
      }
      updateLensIpdPreview($("ipdAudit")?.value || 64.0);
      commitHistory(on ? "Include BSB 1 IPD Plates with cushion" : "Remove BSB 1 IPD Plates");
    } else {
      state.buildIpdPlates = on;
      applyModeUI(on ? "bsb1_ipd_plates" : (state.lastCushionMode || "custom_1piece_tpu"), false);
      updateLensIpdPreview($("ipdAudit")?.value || 64.0);
      commitHistory(on ? "Enable standalone BSB 1 IPD Plates" : "Disable BSB 1 IPD Plates");
    }
  });
}
document.querySelectorAll("#segIpdPlateMode .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    const nextMode = b.dataset.val === "monocular" ? "monocular" : "symmetric";
    if (nextMode === "monocular" && state.ipdPlateMode !== "monocular" && !state.ipdPlateUserEdited) {
      if (state.lastTransform?.pd_right_mm != null && state.lastTransform?.pd_left_mm != null) {
        $("ipdPlateOd").value = Number(state.lastTransform.pd_right_mm).toFixed(1);
        $("ipdPlateOs").value = Number(state.lastTransform.pd_left_mm).toFixed(1);
      } else {
        const half = ((Number($("ipdPlateTargetIpd")?.value) || 64.0) * 0.5).toFixed(1);
        $("ipdPlateOd").value = half;
        $("ipdPlateOs").value = half;
      }
    } else if (nextMode === "symmetric" && state.ipdPlateMode !== "symmetric") {
      const sum = (Number($("ipdPlateOd")?.value) || 32.0) + (Number($("ipdPlateOs")?.value) || 32.0);
      if ($("ipdPlateTargetIpd")) $("ipdPlateTargetIpd").value = (Math.round(sum * 2) / 2).toFixed(1);
    }
    state.ipdPlateMode = nextMode;
    setSegmented("segIpdPlateMode", nextMode);
    syncConditionalControls();
    updateBsb1IpdPlateSummaryUI();
    commitHistory(`BSB 1 IPD mode → ${nextMode}`);
  });
});
document.querySelectorAll("#segIpdPlateOffset .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.ipdPlateOffset = Number(b.dataset.val) || 0.0;
    setSegmented("segIpdPlateOffset", String(b.dataset.val));
    updateBsb1IpdPlateSummaryUI();
    commitHistory(`BSB 1 IPD offset → ${state.ipdPlateOffset} mm`);
  });
});
for (const id of ["ipdPlateTargetIpd", "ipdPlateOd", "ipdPlateOs"]) {
  $(id)?.addEventListener("input", () => {
    state.ipdPlateUserEdited = true;
    updateBsb1IpdPlateSummaryUI();
  });
  $(id)?.addEventListener("change", () => {
    state.ipdPlateUserEdited = true;
    updateBsb1IpdPlateSummaryUI();
    commitHistory("Adjust BSB 1 IPD plate value");
  });
}
$("btnSyncIpdFromScan")?.addEventListener("click", () => {
  state.ipdPlateUserEdited = false;
  syncBsb1IpdInputsFromScan(true);
  commitHistory("Sync BSB 1 IPD from face scan");
  showToast("Synced Target IPD from face scan");
});
$("btnSyncMonoFromScan")?.addEventListener("click", () => {
  state.ipdPlateUserEdited = false;
  syncBsb1IpdInputsFromScan(true);
  commitHistory("Sync BSB 1 monocular OD/OS from face scan");
  showToast("Synced Monocular OD / OS from face scan");
});
$("ipdPlatePrintPreset")?.addEventListener("change", () => commitHistory("Change IPD plate print preset"));
$("optIpdPlateEmboss")?.addEventListener("change", () => commitHistory("Toggle IPD plate labels"));
$("optIpdPlateRiskAck")?.addEventListener("change", () => syncConditionalControls());
if ($("optCustomSpacer")) {
  $("optCustomSpacer").addEventListener("change", () => {
    const on = $("optCustomSpacer").checked;
    if (state.scanJobId) {
      // Face scan already present: keep custom cushion active and bundle a companion snap-in spacer!
      state.buildExtraSpacer = on;
      if (state.mode === "stock_spacer") {
        applyModeUI(state.lastCushionMode || "custom_1piece_tpu", false);
      } else {
        syncConditionalControls();
      }
      commitHistory(on ? "Include Custom Spacer with cushion" : "Remove Custom Spacer");
    } else {
      // No face scan yet: toggle standalone stock spacer mode
      state.buildExtraSpacer = false;
      applyModeUI(on ? "stock_spacer" : (state.lastCushionMode || "custom_1piece_tpu"), true);
      commitHistory(on ? "Enable Custom Spacer" : "Disable Custom Spacer");
    }
  });
}
["optBuildMold", "optFitRing", "optAmvrClearance", "optAutoOrient", "optFlatPrintFace"].forEach((id) => {
  const el = $(id);
  if (!el) return;
  el.addEventListener("change", () => {
    syncConditionalControls();
    commitHistory("Toggle option");
  });
});
$("pegCount").addEventListener("change", () => commitHistory("Change peg count"));
["magnetD", "magnetDepth", "rearMagnetD", "rearMagnetDepth", "cushionMagnetD", "cushionMagnetDepth", "pegNeckD", "pegHeadD", "pegNeckLen", "pegHeadLen", "browText"].forEach((id) => {
  const el = $(id);
  if (el) el.addEventListener("change", () => commitHistory("Edit value"));
});

document.querySelectorAll("#segPrintTarget .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.printTarget = b.dataset.val;
    setSegmented("segPrintTarget", state.printTarget);
    syncConditionalControls();
    commitHistory(`Print target → ${b.textContent}`);
  });
});
document.querySelectorAll("#segFitTolerance .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.fitTolerance = b.dataset.val;
    setSegmented("segFitTolerance", state.fitTolerance);
    commitHistory(`Fit tolerance → ${b.textContent}`);
  });
});
document.querySelectorAll("#segMeshQuality .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.meshQuality = b.dataset.val;
    setSegmented("segMeshQuality", state.meshQuality);
    syncConditionalControls();
    commitHistory(`Mesh quality → ${b.textContent}`);
  });
});
document.querySelectorAll("#segHwTinkerMode .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.hwTinkerMode = b.dataset.val === "tinker" ? "tinker" : "default";
    syncConditionalControls();
  });
});
document.querySelectorAll("#segPegMode .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.pegMode = b.dataset.val;
    setSegmented("segPegMode", state.pegMode);
    syncConditionalControls();
    commitHistory(`Attachment → ${b.textContent}`);
  });
});
document.querySelectorAll("#segCushionMountType .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    const v = b.dataset.val;
    state.cushionMountType = v === "magnets" ? "magnets" : (v === "velcro" ? "velcro" : "pegs");
    setSegmented("segCushionMountType", state.cushionMountType);
    syncConditionalControls();
    commitHistory(`Cushion attachment → ${b.textContent}`);
  });
});
document.querySelectorAll("#segSpacerRearMount .seg-btn").forEach((b) => {
  b.addEventListener("click", () => {
    state.spacerRearMount = b.dataset.val === "velcro" ? "velcro" : "magnets";
    setSegmented("segSpacerRearMount", state.spacerRearMount);
    syncConditionalControls();
    commitHistory(`Spacer rear mount → ${b.textContent}`);
  });
});

$("magnetPreset").addEventListener("change", () => {
  const p = MAGNET_PRESETS[$("magnetPreset").value];
  if (p) { $("magnetD").value = p.d.toFixed(2); $("magnetDepth").value = p.depth.toFixed(2); }
  syncConditionalControls();
  commitHistory("Change magnet size");
});
$("rearMagnetPreset").addEventListener("change", () => {
  const p = MAGNET_PRESETS[$("rearMagnetPreset").value];
  if (p) { $("rearMagnetD").value = p.d.toFixed(2); $("rearMagnetDepth").value = p.depth.toFixed(2); }
  syncConditionalControls();
  commitHistory("Change rear magnet size");
});
if ($("cushionMagnetPreset")) {
  $("cushionMagnetPreset").addEventListener("change", () => {
    const p = MAGNET_PRESETS[$("cushionMagnetPreset").value];
    if (p) {
      $("cushionMagnetD").value = p.d.toFixed(2);
      $("cushionMagnetDepth").value = p.depth.toFixed(2);
    }
    syncConditionalControls();
    commitHistory("Change cushion magnet size");
  });
}
$("pegPreset").addEventListener("change", () => {
  const p = PEG_PRESETS[$("pegPreset").value];
  if (p) {
    $("pegNeckD").value = p.neck_d.toFixed(2);
    $("pegNeckLen").value = p.neck_len.toFixed(2);
    $("pegHeadD").value = p.head_d.toFixed(2);
    $("pegHeadLen").value = p.head_len.toFixed(2);
  }
  syncConditionalControls();
  commitHistory("Change peg preset");
});

// Sliders live labels + clean 1-step Undo commit on release ('change')
const bindSlider = (id, valId, fmt, onChange = null) => {
  const el = $(id);
  const update = () => {
    $(valId).textContent = fmt(Number(el.value));
    if (onChange) onChange(Number(el.value));
  };
  el.addEventListener("input", update);
  el.addEventListener("change", () => commitHistory(`Adjust ${id}`));
  update();
};
let solvingTightFit = false;
async function runAutoSnugTight(showNotification = true) {
  if (!state.scanJobId || !state.landmarks) return;
  const preset = state.snugnessPreset || "off";
  if (preset === "off") return;
  if (solvingTightFit) return;
  solvingTightFit = true;
  const pill = $("liveStatusPill");
  if (pill) {
    pill.textContent = `Solving ${SNUGNESS_LABELS[preset] || "Thin"} Fit...`;
    pill.className = "live-status-text busy";
  }
  try {
    const res = await api.solveTightFit({
      scan_job_id: state.scanJobId,
      landmarks: state.landmarks,
      preset,
      config: buildConfigFromUI(),
    });
    if (res && Number.isFinite(Number(res.eye_relief_mm))) {
      const erStr = Number(res.eye_relief_mm).toFixed(1);
      $("eyeRelief").value = erStr;
      if ($("valEyeRelief")) $("valEyeRelief").textContent = `${erStr} mm`;
      if (Number.isFinite(Number(res.face_pitch_deg))) {
        const pStr = Number(res.face_pitch_deg).toFixed(1);
        $("facePitch").value = pStr;
        if ($("valFacePitch")) $("valFacePitch").textContent = `${pStr}°`;
      }
      if (Array.isArray(res.shift_xyz) && res.shift_xyz.length >= 2) {
        const sx = Number(res.shift_xyz[0]);
        const sy = Number(res.shift_xyz[1]);
        if (Number.isFinite(sx)) {
          $("shiftX").value = sx.toFixed(1);
          if ($("valShiftX")) $("valShiftX").textContent = `${sx.toFixed(1)} mm`;
        }
        if (Number.isFinite(sy)) {
          $("shiftY").value = sy.toFixed(1);
          if ($("valShiftY")) $("valShiftY").textContent = `${sy.toFixed(1)} mm`;
        }
      }
      await updateFaceTransformPreview();
      scheduleLiveCushionPreview(true);
      syncDownloadDirtyState();
      if (showNotification) {
        const parts = [`ER ${erStr} mm`];
        if (Number.isFinite(Number(res.face_pitch_deg)) && Math.abs(Number(res.face_pitch_deg)) >= 0.2) {
          parts.push(`Pitch ${Number(res.face_pitch_deg) > 0 ? "+" : ""}${Number(res.face_pitch_deg).toFixed(1)}°`);
        }
        if (Number.isFinite(Number(res.delta_y_mm)) && Math.abs(Number(res.delta_y_mm)) >= 0.2) {
          parts.push(`Y ${Number(res.delta_y_mm) > 0 ? "+" : ""}${Number(res.delta_y_mm).toFixed(1)} mm`);
        }
        if (Number.isFinite(Number(res.delta_x_mm)) && Math.abs(Number(res.delta_x_mm)) >= 0.2) {
          parts.push(`X ${Number(res.delta_x_mm) > 0 ? "+" : ""}${Number(res.delta_x_mm).toFixed(1)} mm`);
        }
        const lc = res.lens_clear_mm != null ? ` (+${Number(res.lens_clear_mm).toFixed(2)} mm clear)` : "";
        showToast(`Auto-Fit (${SNUGNESS_LABELS[preset] || preset}) → ${parts.join(", ")}${lc}`);
      }
    }
  } catch (err) {
    console.error("Auto-Fit solver failed:", err);
    if (showNotification) showToast(`Auto-Fit error: ${err.message}`);
  } finally {
    solvingTightFit = false;
  }
}

bindSlider("ipdAudit", "valIpdAudit", (v) => `${v.toFixed(1)} mm`, (v) => { updateLensIpdPreview(v); updateStepSummaryChips(); });
$("ipdAudit").addEventListener("change", () => { if (state.snugnessPreset !== "off") runAutoSnugTight(false); });
bindSlider("eyeRelief", "valEyeRelief", (v) => {
  const isAuto = state.snugnessPreset && state.snugnessPreset !== "off";
  return isAuto ? `Auto: ${v.toFixed(1)} mm` : `${v.toFixed(1)} mm`;
}, () => {
  if (!solvingTightFit && state.snugnessPreset !== "off") setSnugnessPreset("off", { silent: true });
  updateFaceTransformPreview();
  scheduleLiveCushionPreview();
});
bindSlider("facePitch", "valFacePitch", (v) => `${v.toFixed(1)}°`, () => {
  if (!solvingTightFit && state.snugnessPreset !== "off") setSnugnessPreset("off", { silent: true });
  updateFaceTransformPreview();
  scheduleLiveCushionPreview();
});
bindSlider("shiftX", "valShiftX", (v) => `${v.toFixed(1)} mm`, () => {
  if (!solvingTightFit && state.snugnessPreset !== "off") setSnugnessPreset("off", { silent: true });
  updateFaceTransformPreview();
  scheduleLiveCushionPreview();
});
bindSlider("shiftY", "valShiftY", (v) => `${v.toFixed(1)} mm`, () => {
  if (!solvingTightFit && state.snugnessPreset !== "off") setSnugnessPreset("off", { silent: true });
  updateFaceTransformPreview();
  scheduleLiveCushionPreview();
});
bindSlider("shiftZ", "valShiftZ", (v) => `${v.toFixed(1)} mm`, () => { updateFaceTransformPreview(); scheduleLiveCushionPreview(); });
if ($("optAmvrClearance")) {
  $("optAmvrClearance").addEventListener("change", () => {
    if (state.snugnessPreset !== "off") runAutoSnugTight(true);
  });
}
bindSlider("spacerDz", "valSpacerDz", (v) => `${v.toFixed(1)} mm`, () => updateStepSummaryChips());
bindSlider("cushionTarget", "valCushTarget", (v) => `${v.toFixed(1)} mm`, () => scheduleLiveCushionPreview());
if ($("mjfWallMm")) bindSlider("mjfWallMm", "valMjfWall", (v) => `${v.toFixed(1)} mm`);

// Live Cushion Tuner controls (single source of truth inside the floating tuner!)
const LIVE_COMFORT_SLIDERS = [
  { id: "surfaceSmoothness", valId: "valSmoothness", fmt: (v) => `${Math.round(v)}%` },
  { id: "symmetryBlend", valId: "valSymmetry", fmt: (v) => `${Math.round(v)}%` },
  { id: "squeezeMm", valId: "valSqueeze", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "templeSqueeze", valId: "valTempleSq", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "flareIn", valId: "valFlareIn", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "flareOut", valId: "valFlareOut", fmt: (v) => `${v.toFixed(2)} mm` },
  { id: "edgeRound", valId: "valEdgeRound", fmt: (v) => `${v.toFixed(2)} mm` },
];

function syncLiveControlLabels() {
  for (const s of LIVE_COMFORT_SLIDERS) {
    const el = $(s.id);
    if (el) $(s.valId).textContent = s.fmt(Number(el.value));
  }
  highlightMatchingMaterialPreset();
}

function setLiveTab(tab) {
  document.querySelectorAll("[data-live-tab]").forEach((b) => b.classList.toggle("active", b.dataset.liveTab === tab));
  $("livePaneCushion").classList.toggle("hidden", tab !== "cushion");
  $("livePanePosition").classList.toggle("hidden", tab !== "position");
}

document.querySelectorAll("[data-live-tab]").forEach((btn) => {
  btn.addEventListener("click", () => setLiveTab(btn.dataset.liveTab));
});

function highlightMatchingMaterialPreset() {
  const sq = Number($("squeezeMm").value);
  const tsq = Number($("templeSqueeze").value);
  const fin = Number($("flareIn").value);
  const fout = Number($("flareOut").value);
  const er = Number($("edgeRound").value);
  const sm = Number($("surfaceSmoothness").value) / 100.0;
  document.querySelectorAll("[data-mat-preset]").forEach((btn) => {
    const mp = MATERIAL_PRESETS[btn.dataset.matPreset];
    const match = mp
      && Math.abs(sq - mp.squeeze_mm) < 0.05
      && Math.abs(tsq - mp.temple_squeeze_mm) < 0.05
      && Math.abs(fin - mp.flare_in_mm) < 0.05
      && Math.abs(fout - mp.flare_out_mm) < 0.05
      && Math.abs(er - mp.edge_round_mm) < 0.05
      && Math.abs(sm - mp.surface_smoothness) < 0.03;
    btn.classList.toggle("active", !!match);
  });
}

function updateLiveEditorVisibility() {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  const hasRenderedResult = !!(state.activeJobId && state.lastAudit);
  const showTuner = isCustom && hasRenderedResult;
  const liveCard = $("liveEditorCard");
  const wasHidden = liveCard.classList.contains("hidden");
  liveCard.classList.toggle("hidden", !showTuner);
  $("auditDrawer").classList.toggle("hidden", !hasRenderedResult);
  if (showTuner && wasHidden) {
    openStepCard(null);
  }
  const pvExtras = $("layersPreviewExtras");
  if (pvExtras) {
    pvExtras.classList.toggle("hidden", !showTuner);
  }
  const nbWrap = $("wrapNoseBlockerPreview");
  if (nbWrap) {
    nbWrap.classList.toggle("hidden", !hsCap("nose_blocker"));
  }
}

function scheduleLiveCushionPreview(immediate = false) {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  if (!isCustom || !state.activeJobId || !state.lastAudit) return;
  if (state.restoringHistory) return;
  state.livePreviewDirty = true;
  $("btnApplyLive").classList.remove("hidden");
  syncDownloadDirtyState();
  clearTimeout(state.livePreviewTimer);
  const pill = $("liveStatusPill");
  pill.textContent = "Updating...";
  pill.className = "live-status-text busy";
  state.livePreviewTimer = setTimeout(() => runLiveCushionPreview(), immediate ? 10 : 85);
}

function updateLiveHairWarning(isWarn, pct) {
  const box = $("liveHairWarning");
  const pctEl = $("liveHairPct");
  if (!box) return;
  if (isWarn) {
    if (pctEl) pctEl.textContent = `~${Math.round(Number(pct) || 0)}%`;
    box.classList.remove("hidden");
  } else {
    box.classList.add("hidden");
  }
}

async function runLiveCushionPreview() {
  const isCustom = state.mode === "custom_1piece_tpu" || state.mode === "custom_face";
  if (!isCustom || (!state.scanJobId && !state.activeJobId)) return;
  const seq = ++state.livePreviewSeq;
  if (state.livePreviewAbort) state.livePreviewAbort.abort();
  const ctrl = new AbortController();
  state.livePreviewAbort = ctrl;
  const pill = $("liveStatusPill");
  try {
    const { stl: buf, elapsed_ms: ms, hair_warning, hair_coverage_pct } = await api.previewCushion({
      config: buildConfigFromUI(),
      scan_job_id: state.scanJobId,
      job_id: state.activeJobId,
      landmarks: state.landmarks,
    }, ctrl.signal);
    if (seq !== state.livePreviewSeq) return; // Superseded by a newer slider value
    updateLiveHairWarning(hair_warning, hair_coverage_pct);

    const is1Piece = state.mode === "custom_1piece_tpu";
    viewer.setLayerSTLBuffer("gen_live_preview", buf, {
      color: is1Piece ? [0.22, 0.78, 0.65] : [0.95, 0.65, 0.22],
      alpha: 0.94,
      visible: true,
    });
    syncExtraSpacerPreviewShift();
    syncNoseBlockerVisibility(false);
    // Temporarily hide stale generated cushion/gasket while live preview is active
    for (const lm of state.layerMeta) {
      if (lm.id === "gen_gasket_1piece_tpu" || lm.id === "gen_cushion") {
        viewer.setLayerVisible(lm.id, false);
      }
    }
    state.livePreviewDirty = true;
    $("btnApplyLive").classList.remove("hidden");
    syncDownloadDirtyState();
    pill.textContent = `Live · ${Math.round(Number(ms) || 0)} ms`;
    pill.className = "live-status-text dirty";
  } catch (err) {
    if (err.name === "AbortError") return;
    console.error("Live preview failed:", err);
    pill.textContent = "Preview err";
    pill.className = "live-status-text";
  }
}

for (const s of LIVE_COMFORT_SLIDERS) {
  const el = $(s.id);
  el.addEventListener("input", () => {
    $(s.valId).textContent = s.fmt(Number(el.value));
    highlightMatchingMaterialPreset();
    scheduleLiveCushionPreview();
  });
  el.addEventListener("change", () => commitHistory(`Adjust ${s.id}`));
}
syncLiveControlLabels();

$("optHairlineGuard").addEventListener("change", (e) => {
  commitHistory(e.target.checked ? "Enable Hairline Guard" : "Disable Hairline Guard");
  scheduleLiveCushionPreview(true);
});
if ($("optNoseFlaps")) {
  $("optNoseFlaps").addEventListener("change", (e) => {
    commitHistory(e.target.checked ? "Enable Integrated Light Blocker" : "Disable Integrated Light Blocker");
    scheduleLiveCushionPreview(true);
  });
}

document.querySelectorAll("[data-mat-preset]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const mp = MATERIAL_PRESETS[btn.dataset.matPreset];
    if (!mp) return;
    $("squeezeMm").value = String(mp.squeeze_mm);
    $("templeSqueeze").value = String(mp.temple_squeeze_mm);
    $("flareIn").value = String(mp.flare_in_mm);
    $("flareOut").value = String(mp.flare_out_mm);
    $("edgeRound").value = String(mp.edge_round_mm);
    $("surfaceSmoothness").value = String(Math.round(mp.surface_smoothness * 100));
    syncLiveControlLabels();
    commitHistory(`Preset: ${mp.label}`);
    showToast(`Applied ${mp.label} comfort preset`);
    scheduleLiveCushionPreview(true);
  });
});

$("liveEditorHeader").addEventListener("click", (e) => {
  if (e.target.closest("#btnApplyLive")) return;
  const collapsed = $("liveEditorBody").classList.toggle("collapsed");
  $("liveEditorHeader").setAttribute("aria-expanded", String(!collapsed));
  $("liveToggleLbl").textContent = collapsed ? "▲ Tune" : "▼ Hide";
  if (!collapsed && isMobileViewport() && $("auditBody") && !$("auditBody").classList.contains("collapsed")) {
    $("auditBody").classList.add("collapsed");
    $("auditHeader")?.setAttribute("aria-expanded", "false");
    if ($("auditToggleLbl")) $("auditToggleLbl").textContent = "▲ Details";
  }
});
$("liveEditorHeader").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("liveEditorHeader").click();
  }
});
if ($("btnResetShape")) {
  $("btnResetShape").addEventListener("click", () => {
    $("surfaceSmoothness").value = "60";
    $("symmetryBlend").value = "0";
    $("squeezeMm").value = "0.0";
    $("templeSqueeze").value = "0.0";
    $("flareIn").value = "0.0";
    $("flareOut").value = "1.5";
    $("edgeRound").value = "3.0";
    if ($("cushionTarget")) $("cushionTarget").value = "8.5";
    if ($("quickSnugSlider")) $("quickSnugSlider").value = "0.0";
    if ($("valQuickSnug")) $("valQuickSnug").textContent = "Normal";
    syncLiveControlLabels();
    commitHistory("Reset shape sliders to defaults");
    showToast("Reset shape sliders to defaults");
    scheduleLiveCushionPreview(true);
  });
}
$("btnApplyLive").addEventListener("click", (e) => {
  e.stopPropagation();
  runGenerate();
});

// ------------------------------------------------------------ Multi-Scan Upload & Fusion
const dz = $("dropzone");
const fileInput = $("scanFileInput");
// iOS/iPadOS & Android file pickers grey out .ply/.stl/.glb when an accept=".ply,..." filter is set
// because mobile OS UTType/MIME registries rarely map 3D mesh extensions. Only apply accept on desktop!
if (!IS_MOBILE_OS) {
  fileInput.setAttribute("accept", ".ply,.obj,.stl,.glb,.gltf");
} else {
  if ($("dropzoneLimitsLine")) {
    $("dropzoneLimitsLine").innerHTML =
      `Max upload (mobile): <b>up to ${MAX_SCAN_FILES} scans</b> (<b>${MAX_SCAN_TOTAL_LABEL}</b> total, <b>${MAX_SINGLE_SCAN_MB} MB</b>/file)<br><span style="color:#8fd9cc;">Need more? Open on desktop for up to 25 scans (1 GB total, 250 MB/file).</span>`;
  }
  if ($("welcomeLimitsLine")) {
    $("welcomeLimitsLine").innerHTML =
      `<strong style="font-weight:800; color:#ffffff;">Mobile upload limits:</strong> up to <strong style="font-weight:800; color:#ffffff;">${MAX_SCAN_FILES} scans</strong> (<strong style="font-weight:800; color:#ffffff;">${MAX_SINGLE_SCAN_MB} MB</strong> per file, <strong style="font-weight:800; color:#ffffff;">${MAX_SCAN_TOTAL_LABEL}</strong> total) in <code>.ply</code>, <code>.obj</code>, <code>.stl</code>, <code>.glb</code>, or <code>.gltf</code>.<br><span style="color:#8fd9cc; font-weight:600;">Tip: Open on desktop for higher limits (up to 25 scans, 250 MB/file, 1 GB total).</span>`;
  }
}
dz.addEventListener("dragover", (e) => { e.preventDefault(); dz.classList.add("dragover"); });
dz.addEventListener("dragleave", () => dz.classList.remove("dragover"));
dz.addEventListener("drop", (e) => {
  e.preventDefault();
  e.stopPropagation();
  dz.classList.remove("dragover");
  hideGlobalDropOverlay();
  setSelectedScans(Array.from(e.dataTransfer.files));
});
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files.length > 0) {
    setSelectedScans(Array.from(fileInput.files));
    fileInput.value = "";
  }
});

// Window-wide drag-and-drop: dropping face scan file(s) anywhere in the window loads them into Step 2
let globalDragDepth = 0;
function isUploadModalOpen() {
  const m = $("uploadScanModal");
  return !!(m && !m.classList.contains("hidden"));
}
function hasDraggedFiles(e) {
  const types = e.dataTransfer && e.dataTransfer.types;
  if (!types) return false;
  return Array.from(types).includes("Files");
}
function hideGlobalDropOverlay() {
  globalDragDepth = 0;
  if ($("globalDropOverlay")) $("globalDropOverlay").classList.remove("show");
  dz.classList.remove("dragover");
}
window.addEventListener("dragenter", (e) => {
  if (!isUploadModalOpen() || !hasDraggedFiles(e)) return;
  e.preventDefault();
  globalDragDepth++;
  if ($("globalDropOverlay")) $("globalDropOverlay").classList.add("show");
});
window.addEventListener("dragover", (e) => {
  if (!isUploadModalOpen() || !hasDraggedFiles(e)) return;
  e.preventDefault();
  if (e.dataTransfer) e.dataTransfer.dropEffect = "copy";
});
window.addEventListener("dragleave", (e) => {
  if (!isUploadModalOpen() || !hasDraggedFiles(e)) return;
  globalDragDepth = Math.max(0, globalDragDepth - 1);
  if (globalDragDepth === 0) hideGlobalDropOverlay();
});
window.addEventListener("drop", (e) => {
  if (!isUploadModalOpen() || !hasDraggedFiles(e)) return;
  e.preventDefault();
  hideGlobalDropOverlay();
  const files = Array.from((e.dataTransfer && e.dataTransfer.files) || []);
  if (!files.length) return;
  if ($("welcomeModal") && $("welcomeModal").classList.contains("show")) {
    closeWelcomeModal();
  }
  if (state.mode !== "custom_1piece_tpu" && state.mode !== "custom_face") {
    applyModeUI("custom_1piece_tpu");
  }
  if (isMobileViewport() && $("appLayout")?.dataset.mobileView === "viewer") {
    setMobileView("split");
  }
  if ($("secFaceScan")) {
    openStepCard($("secFaceScan"));
    $("secFaceScan").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  setSelectedScans(files);
  if (state.scanFiles.length > 0) {
    showToast(`Loaded ${state.scanFiles.length} face scan${state.scanFiles.length > 1 ? "s" : ""} - click Prepare Facial Scan(s)`);
  }
});
window.addEventListener("blur", hideGlobalDropOverlay);

function setUploadInlineError(msg) {
  const el = $("uploadInlineError");
  if (!el) {
    if (msg) showToast(msg);
    return;
  }
  el.textContent = msg || "";
  el.classList.toggle("hidden", !msg);
}

function setSelectedScans(files) {
  setUploadInlineError("");
  const valid = [];
  let totalBytes = 0;
  for (const f of files || []) {
    const ext = (f.name.split(".").pop() || "").toLowerCase();
    if (!ALLOWED_SCAN_EXTS.has(ext)) {
      setUploadInlineError(`Unsupported file "${f.name}". Please upload .ply, .obj, .stl, .glb, or .gltf face scans.`);
      return;
    }
    const sz = f.size || 0;
    const mobileTip = IS_MOBILE_OS ? " Open on desktop to upload larger scans (up to 250 MB/file, 1 GB total)." : "";
    if (sz > MAX_SINGLE_SCAN_BYTES) {
      setUploadInlineError(`"${f.name}" is ${(sz / (1024 * 1024)).toFixed(0)} MB (max ${MAX_SINGLE_SCAN_MB} MB per individual scan on ${IS_MOBILE_OS ? "mobile" : "desktop"}). Please decimate or export as binary .ply.${mobileTip}`);
      return;
    }
    totalBytes += sz;
    valid.push(f);
  }
  const mobileTip = IS_MOBILE_OS ? " Open on desktop to upload up to 25 scans (1 GB total)." : "";
  if (valid.length > MAX_SCAN_FILES) {
    setUploadInlineError(`Too many scan files (${valid.length}). Please select up to ${MAX_SCAN_FILES} scans at a time.${mobileTip}`);
    return;
  }
  if (totalBytes > MAX_SCAN_TOTAL_BYTES) {
    setUploadInlineError(`Selected scans total ${(totalBytes / (1024 * 1024)).toFixed(0)} MB (max ${MAX_SCAN_TOTAL_LABEL} total). Please select fewer scans.${mobileTip}`);
    return;
  }
  state.scanFiles = valid;
  $("scanFileList").textContent = valid.length
    ? `${valid.length} scan(s): ${valid.map((f) => f.name).join(", ")}`
    : "No scans selected (.ply / .obj / .stl / .glb)";
  $("btnFuseScans").disabled = valid.length === 0;
  updateStepSummaryChips();
}

function setProgress(show, stage, pct) {
  $("progressWrap").classList.toggle("show", show);
  $("progressStage").textContent = stage || "";
  $("progressPct").textContent = `${Math.round(pct || 0)}%`;
  $("progressFill").style.width = `${Math.max(0, Math.min(100, pct || 0))}%`;
}

const _setScannerGpuMode = (active) => {
  viewer.setPaused(!!active);
  const glEl = $("glCanvas");
  if (glEl) glEl.style.visibility = active ? "hidden" : "";
};

const webcamScanner = new WebcamFaceScanner(api, {
  onComplete: async ({ scan_job_id, report, all_fits }) => {
    _setScannerGpuMode(false);
    // Forehead card or entered IPD already outputs true millimeters -> keep photogrammetry override off unless uncalibrated
    const photoChk = $("optPhotogrammetryScale");
    if (photoChk && report?.webcam) {
      const calibrated = !!(report.webcam.card_used || report.webcam.known_ipd_mm);
      photoChk.checked = !calibrated;
    }
    if (Array.isArray(all_fits) && all_fits.length) {
      state.webcamFits = all_fits;
    } else if (report?.webcam?.fit_params) {
      if (!Array.isArray(state.webcamFits)) state.webcamFits = [];
      state.webcamFits.push(report.webcam.fit_params);
    }
    state.scanJobId = scan_job_id;
    await applyScanFusionResult(scan_job_id, report);
  },
  onClose: (reason) => {
    _setScannerGpuMode(false);
    if (reason) showToast(reason);
  },
});

$("btnOpenWebcamScanner")?.addEventListener("click", () => {
  state.webcamFits = [];
  _setScannerGpuMode(true);
  webcamScanner.open([]);
});

$("btnSkipToSpacer")?.addEventListener("click", () => {
  state.buildExtraSpacer = false;
  applyModeUI("stock_spacer", true);
  if ($("secHardware")) {
    openStepCard($("secHardware"));
    ($("wrapCustomSpacer") || $("secHardware")).scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  commitHistory("Switch mode to Custom Spacer");
  showToast("Custom Spacer selected - set your depth and click Generate");
});

$("btnSkipToIpdPlates")?.addEventListener("click", () => {
  state.buildIpdPlates = true;
  applyModeUI("bsb1_ipd_plates", false);
  if ($("secHardware")) {
    openStepCard($("secHardware"));
    ($("wrapBsbIpdPlates") || $("secHardware")).scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  updateBsb1IpdPlateSummaryUI();
  commitHistory("Switch mode to Custom BSB 1 IPD Plates");
  showToast("BSB 1 IPD Plates selected - enter Symmetric or Monocular OD/OS and click Generate");
});

$("btnAddWebcamScan")?.addEventListener("click", () => {
  const prev = Array.isArray(state.webcamFits) ? state.webcamFits : [];
  _setScannerGpuMode(true);
  webcamScanner.open(prev);
});

$("btnClearWebcamScans")?.addEventListener("click", () => {
  state.webcamFits = [];
  renderWebcamMultiScanChips(null);
  showToast("Cleared saved webcam scans - next scan starts fresh.");
});

function renderWebcamMultiScanChips(rep) {
  const box = $("wcMultiScanBox");
  const chips = $("wcMultiScanChips");
  const addBtn = $("btnAddWebcamScan");
  const clrBtn = $("btnClearWebcamScans");
  if (!box || !chips) return;
  const wc = rep?.webcam;
  if (!wc) {
    box.classList.add("hidden");
    return;
  }
  box.classList.remove("hidden");
  const fits = Array.isArray(state.webcamFits) ? state.webcamFits : [];
  const ms = wc.multi_scan;
  const outliers = new Set(ms?.outlier_indices || []);
  let html = fits.map((f, i) => {
    const cls = outliers.has(i) ? "wc-avg-chip outlier" : "wc-avg-chip";
    const tip = outliers.has(i) ? "Excluded outlier" : `${f.quality_grade || "ok"}`;
    return `<span class="${cls}" title="${escapeHtml(tip)}">Scan #${i + 1}: ${Number(f.solved_ipd_mm).toFixed(3)} mm</span>`;
  }).join("");
  if (ms && ms.count >= 2) {
    html += `<span class="wc-avg-chip avg">Avg: ${Number(ms.avg_ipd_mm).toFixed(3)} mm (Δ${Number(ms.ipd_spread_mm).toFixed(3)})</span>`;
  }
  chips.innerHTML = html;
  if (addBtn) {
    addBtn.textContent = fits.length >= 1
      ? `➕ Add Scan #${fits.length + 1} to Average`
      : "➕ Add Another Scan to Average";
  }
  if (clrBtn) {
    clrBtn.classList.toggle("hidden", fits.length < 2);
  }
}

function _solve3x3(A, b) {
  // Gaussian elimination with partial pivoting for tiny 3x3 symmetric SPD Newton step
  const M = [
    [A[0], A[1], A[2], b[0]],
    [A[3], A[4], A[5], b[1]],
    [A[6], A[7], A[8], b[2]],
  ];
  for (let col = 0; col < 3; col++) {
    let piv = col;
    let best = Math.abs(M[col][col]);
    for (let r = col + 1; r < 3; r++) {
      const a = Math.abs(M[r][col]);
      if (a > best) { best = a; piv = r; }
    }
    if (best < 1e-12) return null;
    if (piv !== col) { const tmp = M[col]; M[col] = M[piv]; M[piv] = tmp; }
    const diag = M[col][col];
    for (let r = col + 1; r < 3; r++) {
      const f = M[r][col] / diag;
      for (let c = col; c < 4; c++) M[r][c] -= f * M[col][c];
    }
  }
  const x = [0, 0, 0];
  for (let r = 2; r >= 0; r--) {
    let s = M[r][3];
    for (let c = r + 1; c < 3; c++) s -= M[r][c] * x[c];
    x[r] = s / M[r][r];
  }
  return x;
}

function _bakeSingleDotWeightsJS(vx, vy, vz, pt, radius, sigma, ownerArr, ownerId) {
  const n = vx.length;
  const px = pt[0], py = pt[1], pz = pt[2];
  const idx = [];
  const dSub = [];
  for (let i = 0; i < n; i++) {
    if (ownerArr[i] !== ownerId) continue;
    const d = Math.hypot(vx[i] - px, vy[i] - py, vz[i] - pz);
    if (d <= radius) { idx.push(i); dSub.push(d); }
  }
  if (idx.length < 12) {
    // Fallback to K nearest owned vertices
    const all = [];
    for (let i = 0; i < n; i++) {
      if (ownerArr[i] !== ownerId) continue;
      all.push([Math.hypot(vx[i] - px, vy[i] - py, vz[i] - pz), i]);
    }
    all.sort((a, b) => a[0] - b[0]);
    const take = Math.min(24, all.length);
    idx.length = 0;
    dSub.length = 0;
    for (let k = 0; k < take; k++) { idx.push(all[k][1]); dSub.push(all[k][0]); }
  }
  const m = idx.length;
  if (m === 0) return { idx: [], q: new Uint8Array(0) };

  const dx = new Float64Array(m), dy = new Float64Array(m), dz = new Float64Array(m);
  const w0 = new Float64Array(m);
  const sig = Math.max(sigma, 1e-6);
  const inv2s2 = 0.5 / (sig * sig);
  for (let j = 0; j < m; j++) {
    const vi = idx[j];
    dx[j] = vx[vi] - px;
    dy[j] = vy[vi] - py;
    dz[j] = vz[vi] - pz;
    w0[j] = Math.exp(-(dSub[j] * dSub[j]) * inv2s2) + 1e-6;
  }

  let l0 = 0, l1 = 0, l2 = 0;
  const ridge = 1e-6 * sig * sig;
  const maxStep = 4.0 / Math.max(sig, 1e-3);
  const lamCap = 30.0 / Math.max(sig, 1e-3);
  const w = new Float64Array(m);

  for (let it = 0; it < 20; it++) {
    let wsum = 0;
    for (let j = 0; j < m; j++) {
      const arg = Math.max(-30, Math.min(30, dx[j] * l0 + dy[j] * l1 + dz[j] * l2));
      w[j] = w0[j] * Math.exp(arg);
      wsum += w[j];
    }
    if (wsum <= 1e-12) break;
    let ex = 0, ey = 0, ez = 0;
    for (let j = 0; j < m; j++) {
      const wn = w[j] / wsum;
      ex += wn * dx[j]; ey += wn * dy[j]; ez += wn * dz[j];
    }
    if (Math.hypot(ex, ey, ez) < 1e-4 * Math.max(sig, 1.0)) break;
    const H = [ridge, 0, 0, 0, ridge, 0, 0, 0, ridge];
    for (let j = 0; j < m; j++) {
      const wn = w[j] / wsum;
      const cx = dx[j] - ex, cy = dy[j] - ey, cz = dz[j] - ez;
      H[0] += wn * cx * cx; H[1] += wn * cx * cy; H[2] += wn * cx * cz;
      H[3] += wn * cy * cx; H[4] += wn * cy * cy; H[5] += wn * cy * cz;
      H[6] += wn * cz * cx; H[7] += wn * cz * cy; H[8] += wn * cz * cz;
    }
    const step = _solve3x3(H, [-ex, -ey, -ez]);
    if (!step) break;
    let sn = Math.hypot(step[0], step[1], step[2]);
    let s0 = step[0], s1 = step[1], s2 = step[2];
    if (sn > maxStep) { const sc = maxStep / sn; s0 *= sc; s1 *= sc; s2 *= sc; }
    l0 = Math.max(-lamCap, Math.min(lamCap, l0 + s0));
    l1 = Math.max(-lamCap, Math.min(lamCap, l1 + s1));
    l2 = Math.max(-lamCap, Math.min(lamCap, l2 + s2));
  }

  let wmax = 0;
  let jMin = 0;
  for (let j = 0; j < m; j++) {
    if (dSub[j] < dSub[jMin]) jMin = j;
    const arg = Math.max(-30, Math.min(30, dx[j] * l0 + dy[j] * l1 + dz[j] * l2));
    w[j] = w0[j] * Math.exp(arg);
    if (w[j] > wmax) wmax = w[j];
  }
  const q = new Int32Array(m);
  let qsum = 0;
  if (wmax <= 1e-12) {
    q[jMin] = 255;
    qsum = 255;
  } else {
    for (let j = 0; j < m; j++) {
      q[j] = Math.max(0, Math.min(255, Math.round(255.0 * (w[j] / wmax))));
      qsum += q[j];
    }
    if (qsum === 0) {
      q[jMin] = 255;
      qsum = 255;
    }
  }

  const tol = 0.002 * Math.max(sig / 1.4, 1e-4);
  for (let it = 0; it < 36; it++) {
    let sx = 0, sy = 0, sz = 0;
    for (let j = 0; j < m; j++) { sx += q[j] * dx[j]; sy += q[j] * dy[j]; sz += q[j] * dz[j]; }
    const ex = sx / qsum, ey = sy / qsum, ez = sz / qsum;
    let bestE = Math.hypot(ex, ey, ez);
    if (bestE < tol) break;
    let bestJ = -1, bestDelta = 0;
    for (const delta of [1, -1]) {
      const nsum = qsum + delta;
      if (nsum <= 0) continue;
      for (let j = 0; j < m; j++) {
        if ((delta === 1 && q[j] >= 255) || (delta === -1 && q[j] <= 0)) continue;
        const nn = Math.hypot((sx + delta * dx[j]) / nsum, (sy + delta * dy[j]) / nsum, (sz + delta * dz[j]) / nsum);
        if (nn < bestE - 1e-6) { bestE = nn; bestJ = j; bestDelta = delta; }
      }
    }
    if (bestJ < 0) break;
    q[bestJ] += bestDelta;
    qsum += bestDelta;
  }

  let fsx = 0, fsy = 0, fsz = 0;
  for (let j = 0; j < m; j++) { fsx += q[j] * dx[j]; fsy += q[j] * dy[j]; fsz += q[j] * dz[j]; }
  const finalErr = Math.hypot(fsx / Math.max(qsum, 1), fsy / Math.max(qsum, 1), fsz / Math.max(qsum, 1));
  if (finalErr > dSub[jMin] + tol) {
    q.fill(0);
    q[jMin] = 255;
  }

  const qOut = new Uint8Array(m);
  for (let j = 0; j < m; j++) qOut[j] = q[j];
  return { idx, q: qOut };
}

function bakeLandmarkDotMapJS(vx, vy, vz, lm) {
  const n = vx.length;
  const lr = new Uint8Array(n);
  const lg = new Uint8Array(n);
  const lb = new Uint8Array(n);
  if (n === 0 || !lm || !lm.pupil_L || !lm.pupil_R || !lm.nose_tip) return { lr, lg, lb };
  const pL = lm.pupil_L.map(Number);
  const pR = lm.pupil_R.map(Number);
  const nt = lm.nose_tip.map(Number);
  const ipd = Math.hypot(pL[0] - pR[0], pL[1] - pR[1], pL[2] - pR[2]);
  if (!Number.isFinite(ipd) || ipd <= 1e-9) return { lr, lg, lb };

  const unitScale = ipd / 64.0;
  const radius = 5.0 * unitScale;
  const sigma = 1.4 * unitScale;

  // Voronoi ownership (0 = pupil_L, 1 = pupil_R, 2 = nose_tip)
  const owner = new Uint8Array(n);
  for (let i = 0; i < n; i++) {
    const x = vx[i], y = vy[i], z = vz[i];
    const dL = (x - pL[0]) ** 2 + (y - pL[1]) ** 2 + (z - pL[2]) ** 2;
    const dR = (x - pR[0]) ** 2 + (y - pR[1]) ** 2 + (z - pR[2]) ** 2;
    const dN = (x - nt[0]) ** 2 + (y - nt[1]) ** 2 + (z - nt[2]) ** 2;
    owner[i] = (dL < dR && dL < dN) ? 0 : (dR < dN ? 1 : 2);
  }

  // Cyan/Blue dot for pupil_L: (0, round(0.75 * q), q)
  const dLRes = _bakeSingleDotWeightsJS(vx, vy, vz, pL, radius, sigma, owner, 0);
  for (let k = 0; k < dLRes.idx.length; k++) {
    const vi = dLRes.idx[k], q = dLRes.q[k];
    lr[vi] = 0; lg[vi] = Math.round(0.75 * q); lb[vi] = q;
  }
  // Green dot for pupil_R: (0, q, 0)
  const dRRes = _bakeSingleDotWeightsJS(vx, vy, vz, pR, radius, sigma, owner, 1);
  for (let k = 0; k < dRRes.idx.length; k++) {
    const vi = dRRes.idx[k], q = dRRes.q[k];
    lr[vi] = 0; lg[vi] = q; lb[vi] = 0;
  }
  // Yellow dot for nose_tip: (q, q, 0)
  const dNRes = _bakeSingleDotWeightsJS(vx, vy, vz, nt, radius, sigma, owner, 2);
  for (let k = 0; k < dNRes.idx.length; k++) {
    const vi = dNRes.idx[k], q = dNRes.q[k];
    lr[vi] = q; lg[vi] = q; lb[vi] = 0;
  }
  return { lr, lg, lb };
}

function injectLandmarksIntoPlyBuffer(arrayBuf, lm) {
  if (!lm || !lm.pupil_L || !lm.pupil_R || !lm.nose_tip) return new Blob([arrayBuf], { type: "application/octet-stream" });
  const bytes = new Uint8Array(arrayBuf);
  const marker = "end_header";
  let headerEnd = -1;
  let headStr = "";
  const lim = Math.min(bytes.length, 16384);
  for (let i = 0; i < lim; i++) {
    headStr += String.fromCharCode(bytes[i]);
    if (headStr.endsWith(marker)) {
      headerEnd = i + 1;
      if (bytes[headerEnd] === 13) headerEnd++;
      if (bytes[headerEnd] === 10) headerEnd++;
      break;
    }
  }
  if (headerEnd < 0) return new Blob([arrayBuf], { type: "application/octet-stream" });

  const pL = lm.pupil_L.map(Number);
  const pR = lm.pupil_R.map(Number);
  const nt = lm.nose_tip.map(Number);
  const ipd = Math.hypot(pL[0] - pR[0], pL[1] - pR[1], pL[2] - pR[2]);
  const commentLine =
    `comment sfis_landmarks_v1 ` +
    `pupil_L=${pL[0].toFixed(3)},${pL[1].toFixed(3)},${pL[2].toFixed(3)} ` +
    `pupil_R=${pR[0].toFixed(3)},${pR[1].toFixed(3)},${pR[2].toFixed(3)} ` +
    `nose_tip=${nt[0].toFixed(3)},${nt[1].toFixed(3)},${nt[2].toFixed(3)} ` +
    `ipd_mm=${ipd.toFixed(2)}`;

  const rawLines = headStr.split(/\r?\n/).filter((ln) => ln.length > 0 && !ln.startsWith("comment sfis_landmarks_v1 "));
  const fmtIdx = rawLines.findIndex((ln) => ln.startsWith("format "));
  const isBinLE = fmtIdx >= 0 && rawLines[fmtIdx].includes("binary_little_endian");
  rawLines.splice(fmtIdx >= 0 ? fmtIdx + 1 : 1, 0, commentLine);

  // Parse vertex element layout to bake/update the hidden auxiliary dot map (`sfis_lm_r/g/b`)
  const typeSize = (t) => ({ char: 1, uchar: 1, int8: 1, uint8: 1, short: 2, ushort: 2, int16: 2, uint16: 2, int: 4, uint: 4, int32: 4, uint32: 4, float: 4, float32: 4, double: 8, float64: 8 }[t] || 0);
  let curElem = "";
  let nVerts = 0;
  let lastVertPropLine = -1;
  const vertProps = [];
  let stride = 0;
  let layoutOk = isBinLE;
  for (let i = 0; i < rawLines.length; i++) {
    const parts = rawLines[i].trim().split(/\s+/);
    if (parts[0] === "element") {
      curElem = parts[1];
      if (curElem === "vertex") nVerts = parseInt(parts[2], 10) || 0;
    } else if (parts[0] === "property" && curElem === "vertex") {
      if (parts[1] === "list") { layoutOk = false; break; }
      const sz = typeSize(parts[1]);
      if (!sz) { layoutOk = false; break; }
      vertProps.push({ type: parts[1], name: parts[2], offset: stride, size: sz });
      stride += sz;
      lastVertPropLine = i;
    }
  }

  const pX = vertProps.find((p) => p.name === "x");
  const pY = vertProps.find((p) => p.name === "y");
  const pZ = vertProps.find((p) => p.name === "z");
  const pLR = vertProps.find((p) => p.name === "sfis_lm_r");
  const pLG = vertProps.find((p) => p.name === "sfis_lm_g");
  const pLB = vertProps.find((p) => p.name === "sfis_lm_b");
  const vertBlockBytes = nVerts * stride;

  if (layoutOk && nVerts > 0 && pX && pY && pZ && headerEnd + vertBlockBytes <= bytes.length) {
    const dv = new DataView(arrayBuf, headerEnd, vertBlockBytes);
    const readCoord = (base, prop) => (prop.type === "double" || prop.type === "float64")
      ? dv.getFloat64(base + prop.offset, true)
      : dv.getFloat32(base + prop.offset, true);
    const vx = new Float64Array(nVerts);
    const vy = new Float64Array(nVerts);
    const vz = new Float64Array(nVerts);
    for (let i = 0; i < nVerts; i++) {
      const base = i * stride;
      vx[i] = readCoord(base, pX);
      vy[i] = readCoord(base, pY);
      vz[i] = readCoord(base, pZ);
    }
    const { lr, lg, lb } = bakeLandmarkDotMapJS(vx, vy, vz, lm);
    const hasExistingChannel = !!(pLR && pLG && pLB && pLR.size === 1 && pLG.size === 1 && pLB.size === 1);
    const tailBytes = bytes.subarray(headerEnd + vertBlockBytes);

    if (hasExistingChannel) {
      const newVerts = new Uint8Array(bytes.subarray(headerEnd, headerEnd + vertBlockBytes));
      for (let i = 0; i < nVerts; i++) {
        const base = i * stride;
        newVerts[base + pLR.offset] = lr[i];
        newVerts[base + pLG.offset] = lg[i];
        newVerts[base + pLB.offset] = lb[i];
      }
      const newHead = new TextEncoder().encode(rawLines.join("\n") + "\n");
      return new Blob([newHead, newVerts, tailBytes], { type: "application/octet-stream" });
    } else if (lastVertPropLine >= 0) {
      rawLines.splice(
        lastVertPropLine + 1,
        0,
        "property uchar sfis_lm_r",
        "property uchar sfis_lm_g",
        "property uchar sfis_lm_b",
      );
      const newStride = stride + 3;
      const newVerts = new Uint8Array(nVerts * newStride);
      const srcVerts = bytes.subarray(headerEnd, headerEnd + vertBlockBytes);
      for (let i = 0; i < nVerts; i++) {
        const srcBase = i * stride;
        const dstBase = i * newStride;
        newVerts.set(srcVerts.subarray(srcBase, srcBase + stride), dstBase);
        newVerts[dstBase + stride] = lr[i];
        newVerts[dstBase + stride + 1] = lg[i];
        newVerts[dstBase + stride + 2] = lb[i];
      }
      const newHead = new TextEncoder().encode(rawLines.join("\n") + "\n");
      return new Blob([newHead, newVerts, tailBytes], { type: "application/octet-stream" });
    }
  }

  const newHead = new TextEncoder().encode(rawLines.join("\n") + "\n");
  return new Blob([newHead, bytes.subarray(headerEnd)], { type: "application/octet-stream" });
}

$("btnDownloadFaceScan")?.addEventListener("click", async () => {
  if (!state.scanJobId) return;
  try {
    const url = await api.getScanFileUrl(state.scanJobId, "fused_face_native.ply");
    const resp = await fetch(url);
    const buf = await resp.arrayBuffer();
    const blob = injectLandmarksIntoPlyBuffer(buf, state.landmarks);
    const dlUrl = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = dlUrl;
    a.download = state.lastScanIsWebcam ? "steam_frame_webcam_face_scan.ply" : "steam_frame_fused_face_scan.ply";
    document.body.appendChild(a);
    a.click();
    a.remove();
    setTimeout(() => URL.revokeObjectURL(dlUrl), 3000);
    showToast("Downloaded face scan (.ply) with hidden pupil & nose landmark map embedded");
  } catch (err) {
    alert(`Could not download face scan: ${err.message}`);
  }
});

$("btnFuseScans").addEventListener("click", async () => {
  state.webcamFits = [];
  if (!state.scanFiles.length) return;
  const um = $("uploadScanModal");
  if (um) {
    um.classList.remove("show");
    um.classList.add("hidden");
  }
  $("btnFuseScans").disabled = true;
  setProgress(true, "Loading face scan(s)...", 5);
  try {
    const { scan_job_id, report } = await api.uploadAndFuseScans(
      state.scanFiles,
      {
        unit_mode: $("scanUnitMode").value,
        orientation: $("scanOrientation").value,
        fusion_method: $("scanFusionMethod").value,
      },
      (stage, pct) => setProgress(true, stage, pct),
    );
    state.scanJobId = scan_job_id;
    await applyScanFusionResult(scan_job_id, report);
  } catch (err) {
    alert(`Face scan fusion error: ${err.message}`);
    setProgress(false, "", 0);
  } finally {
    $("btnFuseScans").disabled = false;
  }
});

async function applyScanFusionResult(scanId, rep) {
  setProgress(false, "", 0);
  state.landmarks = structuredClone(rep.landmarks_auto);
  const ss = rep.sweet_spot_auto || null;
  state.sweetSpot = ss;
  state.basePitchDeg = ss && Number.isFinite(Number(ss.base_pitch_deg)) ? Number(ss.base_pitch_deg) : 0.0;
  $("facePitch").value = "0";
  if ($("valFacePitch")) $("valFacePitch").textContent = "0.0°";
  if (ss && Number.isFinite(Number(ss.recommended_eye_relief_mm))) {
    $("eyeRelief").value = Number(ss.recommended_eye_relief_mm).toFixed(1);
    if ($("valEyeRelief")) $("valEyeRelief").textContent = `${Number($("eyeRelief").value).toFixed(1)} mm`;
  }
  updateSweetSpotReadout(ss);
  if ($("scanAlignStatus")) $("scanAlignStatus").classList.remove("hidden");
  if ($("landmarksNeedScan")) $("landmarksNeedScan").classList.add("hidden");
  $("fusionStats").classList.remove("hidden");
  if ($("secLandmarks")) {
    // Only show Landmarks & IPD Check for uploaded 3D scan files; webcam scans already verify pupils & IPD!
    $("secLandmarks").classList.toggle("hidden", !!rep.webcam);
  }
  if ($("optLandmarksVerified")) $("optLandmarksVerified").checked = !!rep.webcam;
  if ($("secLandmarks")) $("secLandmarks").classList.toggle("step-done", !!rep.webcam);
  renumberVisibleSteps();
  if (rep.webcam) {
    const wc = rep.webcam;
    const ms = wc.multi_scan;
    const cardParts = [];
    if (wc.card_est_ipd_mm != null) cardParts.push(`Card Est ${wc.card_est_ipd_mm} mm`);
    if (wc.card_tilt_deg != null) cardParts.push(`tilt ${wc.card_tilt_deg}°`);
    if (wc.global_scale != null) cardParts.push(`scale ${wc.global_scale}×`);
    const cardSuffix = cardParts.length ? ` | ${cardParts.join(", ")}` : "";
    const avgPrefix = ms && ms.count >= 2
      ? `${ms.inliers}/${ms.count} scans avg (Δ${ms.ipd_spread_mm} mm) • `
      : "";
    $("statIcp").textContent = `${avgPrefix}Webcam 3D (${wc.n_views} views, HFOV ${wc.hfov_solved_deg}°, ${wc.landmark_rms_px}px RMS${cardSuffix})`;
    if (wc.warnings && wc.warnings.length) {
      showToast(`Webcam scan ready - note: ${wc.warnings[0]}`);
    } else if (ms && ms.count >= 2) {
      showToast(`Averaged ${ms.inliers}/${ms.count} webcam scans! IPD ${wc.solved_ipd_mm} mm (spread ${ms.ipd_spread_mm} mm)`);
    } else {
      showToast(`Webcam 3D scan complete! IPD ${wc.solved_ipd_mm} mm (Card Est ${wc.card_est_ipd_mm ?? "-"} mm, scale ${wc.global_scale ?? "-"}×)`);
    }
  } else if (rep.icp && rep.icp.length > 1) {
    const rmses = rep.icp.filter((x) => x.role === "aligned").map((x) => `${x.rmse_mm}mm`);
    $("statIcp").textContent = `${rep.icp.length} scans fused (RMSE ${rmses.join(", ")})`;
  } else {
    $("statIcp").textContent = `1 scan (${rep.scans[0].detected_unit}, ${rep.fused_tris.toLocaleString()} tris)`;
  }
  state.lastScanIsWebcam = !!rep.webcam;
  renderWebcamMultiScanChips(rep);
  if ($("btnDownloadFaceScan")) {
    $("btnDownloadFaceScan").classList.remove("hidden");
    $("btnDownloadFaceScan").textContent = rep.webcam
      ? "⬇ Download Webcam Face Scan (.ply)"
      : "⬇ Download Fused Face Scan (.ply)";
  }
  if (!rep.webcam && rep.landmarks_auto && (rep.landmarks_auto.source === "hidden_landmark_dot_map" || rep.landmarks_auto.source === "baked_ply_header")) {
    const pL = rep.landmarks_auto.pupil_L, pR = rep.landmarks_auto.pupil_R;
    const ipdEmb = Math.hypot(pL[0] - pR[0], pL[1] - pR[1], pL[2] - pR[2]);
    showToast(`Recovered embedded pupil & nose landmarks from scan (IPD ${ipdEmb.toFixed(1)} mm)`);
  }
  const faceUrl = await api.getScanFileUrl(scanId, "fused_face_preview.ply");
  await addSceneLayer("face_preview", faceUrl, "Fused Face Scan", [0.85, 0.74, 0.68], "#e2b8a3", { pickable: true, alpha: 1.0, format: "ply" });
  // If user had standalone Custom Spacer or BSB 1 IPD Plates selected before scanning, upgrade cleanly to bundled mode!
  if (state.mode === "stock_spacer") {
    state.buildExtraSpacer = true;
    applyModeUI(state.lastCushionMode || "custom_1piece_tpu", false);
  } else if (state.mode === "bsb1_ipd_plates") {
    state.buildIpdPlates = true;
    applyModeUI(state.lastCushionMode || "custom_1piece_tpu", false);
  }
  // Auto-hide the headset & lenses after face fusion so the face scan & landmark dots are unobstructed
  const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
  if (hsMeta) {
    hsMeta.visible = false;
    setLayerGroupVisible(hsMeta, false);
  } else if (viewer.layers.has("ref_headset")) {
    viewer.setLayerVisible("ref_headset", false);
  }
  syncHeadsetVisorLayer(false);
  syncNoseBlockerVisibility(true);
  renderLayerPanel();
  syncConditionalControls();
  setViewTab("align");
  await updateFaceTransformPreview();
  if (state.snugnessPreset && state.snugnessPreset !== "off") {
    await runAutoSnugTight(false);
  }
  updateLiveEditorVisibility();
  state.lastSnapshot = takeSnapshot();
  viewer.setCameraPreset("face");
  // Mark Step 1 done & advance: uploaded scans open Landmarks & IPD Check; webcam scans skip straight to Print Options!
  if ($("secFaceScan")) $("secFaceScan").classList.add("step-done");
  if ($("secLandmarks") && !$("secLandmarks").classList.contains("hidden")) {
    openStepCard($("secLandmarks"));
    $("secLandmarks").scrollIntoView({ behavior: "smooth", block: "nearest" });
  } else if ($("secFaceScan")) {
    advanceFromStep($("secFaceScan"));
  }
  updateStepSummaryChips();
}

async function pollScanFusion(scanId) {
  while (true) {
    const d = await api.getScanStatus(scanId);
    setProgress(true, d.stage, d.progress);
    if (d.status === "error") throw new Error(d.error || "Fusion failed");
    if (d.status === "done") {
      await applyScanFusionResult(scanId, d.report);
      break;
    }
    await new Promise((res) => setTimeout(res, 500));
  }
}

function setPickMode(which) {
  const wasPicking = !!state.activePick;
  state.activePick = which;
  viewer.pickEnabled = !!which;
  $("glCanvas").classList.toggle("picking", !!which);
  document.querySelectorAll(".btn-pick").forEach((b) => b.classList.toggle("active", b.dataset.pick === which));
  const banner = $("pickBanner");
  if (which) {
    if (isMobileViewport() && !wasPicking) {
      state.mobileViewBeforePick = $("appLayout")?.dataset.mobileView || "split";
      setMobileView("viewer");
      requestAnimationFrame(() => viewer.setCameraPreset("face"));
    }
    // Hide EVERY layer except the face scan while editing landmarks so nothing obstructs clicks!
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 1.0);
    for (const lm of state.layerMeta) {
      setLayerGroupVisible(lm, lm.id === "face_preview");
    }
    syncNoseBlockerVisibility(true);
    if (state.lastTransform) {
      viewer.setMarker("m_pL", state.lastTransform.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
      viewer.setMarker("m_pR", state.lastTransform.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
      viewer.setMarker("m_nose", state.lastTransform.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
    }
    const mid = LANDMARK_MARKER_IDS[which];
    if (mid) viewer.pulseMarker(mid, 3); // Breathe 3 times so it's unmistakable which dot you're editing!
    const names = { pupil_L: "Left Pupil (cyan)", pupil_R: "Right Pupil (green)", nose_tip: "Nose Tip (amber)" };
    banner.textContent = isMobileViewport()
      ? `Tap directly on the 3D face to set ${names[which]}`
      : `Click directly on the 3D face scan to set ${names[which]}`;
    banner.classList.add("show");
  } else {
    banner.classList.remove("show");
    // Restore layers cleanly once landmark editing ends!
    const hasGen = state.layerMeta.some((lm) => lm.id.startsWith("gen_") && lm.visible);
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", hasGen ? 0.45 : 1.0);
    for (const lm of state.layerMeta) setLayerGroupVisible(lm, lm.visible);
    syncNoseBlockerVisibility(false);
    if (isMobileViewport() && wasPicking && state.mobileViewBeforePick) {
      setMobileView(state.mobileViewBeforePick);
      state.mobileViewBeforePick = null;
    }
  }
}

document.querySelectorAll(".btn-pick").forEach((b) => {
  b.addEventListener("click", () => {
    const target = b.dataset.pick;
    setPickMode(state.activePick === target ? null : target);
  });
});

function updateSweetSpotReadout(ss) {
  const el = $("statSweetSpot");
  if (!el) return;
  if (!ss || !Number.isFinite(Number(ss.brow_depth_mm)) || !Number.isFinite(Number(ss.cheek_depth_mm))) {
    el.textContent = "Auto-leveled";
    return;
  }
  el.textContent = `${Number(ss.brow_depth_mm).toFixed(3)} / ${Number(ss.cheek_depth_mm).toFixed(3)} mm`;
}

async function updateFaceTransformPreview(opts = {}) {
  if (!state.landmarks) return;
  const usePhotoScale = !!($("optPhotogrammetryScale") && $("optPhotogrammetryScale").checked);
  const knownIpd = usePhotoScale ? Number($("knownIpdMm").value) : null;
  const solveSweetSpot = !!opts.solveSweetSpot;
  try {
    const d = await api.previewFaceTransform({
      headset: state.headset,
      scan_job_id: state.scanJobId || null,
      solve_sweet_spot: solveSweetSpot,
      base_pitch_deg: state.basePitchDeg,
      pupil_L: state.landmarks.pupil_L,
      pupil_R: state.landmarks.pupil_R,
      nose_tip: state.landmarks.nose_tip,
      eye_relief_mm: Number($("eyeRelief").value),
      face_pitch_deg: Number($("facePitch").value),
      shift_xyz: [Number($("shiftX").value), Number($("shiftY").value), Number($("shiftZ").value)],
      known_ipd_mm: knownIpd && Number.isFinite(knownIpd) && knownIpd >= 48 && knownIpd <= 82 ? knownIpd : null,
    });
    state.lastTransform = d;
    if (d.sweet_spot) {
      state.sweetSpot = d.sweet_spot;
      state.basePitchDeg = Number(d.sweet_spot.base_pitch_deg || 0.0);
      updateSweetSpotReadout(d.sweet_spot);
    } else if (d.base_pitch_deg != null) {
      state.basePitchDeg = Number(d.base_pitch_deg);
    }
    $("statIpd").textContent = `${d.measured_ipd_mm.toFixed(3)} mm`;
    if ($("lblDetectedIpdSub") && d.pd_left_mm != null && d.pd_right_mm != null) {
      $("lblDetectedIpdSub").textContent = `Monocular: L ${Number(d.pd_left_mm).toFixed(3)} / R ${Number(d.pd_right_mm).toFixed(3)} mm (far IPD)`;
    }
    $("statNose").textContent = `${d.nose_to_lens_plane_mm.toFixed(3)} mm`;
    if ($("statIpdScale")) {
      const sf = Number(d.ipd_scale_factor ?? 1.0);
      $("statIpdScale").textContent = `×${sf.toFixed(5)}`;
    }
    if ($("liveStatIpd")) {
      $("liveStatIpd").textContent = `${d.measured_ipd_mm.toFixed(3)} mm`;
      if (d.pd_left_mm != null && d.pd_right_mm != null) {
        $("liveStatIpd").title = `Monocular PD: Left ${Number(d.pd_left_mm).toFixed(3)} mm / Right ${Number(d.pd_right_mm).toFixed(3)} mm`;
      }
    }
    if ($("liveStatNose")) $("liveStatNose").textContent = `${d.nose_to_lens_plane_mm.toFixed(3)} mm`;
    const hsCur = getActiveHeadset();
    const [ipdLo, ipdHi] = Array.isArray(hsCur.ipdClampMm) && hsCur.ipdClampMm.length === 2 ? hsCur.ipdClampMm : [58.0, 72.0];
    const clampedIpd = Math.round(Math.min(ipdHi, Math.max(ipdLo, d.measured_ipd_mm)) * 10) / 10;
    $("ipdAudit").value = clampedIpd.toFixed(1);
    $("valIpdAudit").textContent = `${clampedIpd.toFixed(1)} mm`;
    syncBsb1IpdInputsFromScan(false);
    updateLensIpdPreview(clampedIpd);
    updateStepSummaryChips();
    viewer.setLayerTransform("face_preview", d.transform_4x4);
    syncExtraSpacerPreviewShift();
    viewer.setMarker("m_pL", d.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
    viewer.setMarker("m_pR", d.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
    viewer.setMarker("m_nose", d.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
  } catch (e) {
    console.error(e);
  }
}

// Bind 3rd-Party Velcro Pad checkbox & sliders
if ($("optVelcroThirdParty")) {
  $("optVelcroThirdParty").addEventListener("change", () => {
    syncConditionalControls();
    commitHistory("Toggle 3rd-party Velcro cushion");
  });
}
if ($("velcroAdapterDz")) {
  $("velcroAdapterDz").addEventListener("input", () => {
    if ($("valVelcroAdapterDz")) $("valVelcroAdapterDz").textContent = `${Number($("velcroAdapterDz").value).toFixed(1)} mm`;
  });
}
if ($("velcroPadThick")) {
  $("velcroPadThick").addEventListener("input", () => {
    if ($("valVelcroPadThick")) $("valVelcroPadThick").textContent = `${Number($("velcroPadThick").value).toFixed(1)} mm`;
  });
}

// ------------------------------------------------------------ Gather Config & Generate
function buildConfigFromUI() {
  const pegPreset = $("pegPreset").value;
  const pp = PEG_PRESETS[pegPreset] || PEG_PRESETS.std;
  const nd = Math.max(3.2, Number($("pegNeckD").value));
  const hd = Math.max(4.6, Number($("pegHeadD").value));
  const nl = Math.max(1.6, Number($("pegNeckLen").value));
  const hl = Math.max(1.8, Number($("pegHeadLen").value));
  const is1Piece = state.mode === "custom_1piece_tpu";
  const isVelcroMount = state.headset === "steam_frame" && state.mode === "custom_face" && state.cushionMountType === "velcro";
  const isVelcroPad = isVelcroMount && !!$("optVelcroThirdParty")?.checked;
  const effectiveMode = isVelcroPad ? (state.scanJobId ? "custom_face" : "stock_spacer") : state.mode;
  return {
    headset: state.headset,
    mode: effectiveMode,
    enable_amvr_clearance: !!$("optAmvrClearance")?.checked,
    print_target: "fdm",
    fit_tolerance: state.fitTolerance,
    mesh_quality: state.meshQuality,
    mjf_hollow_wall_mm: $("mjfWallMm") ? Number($("mjfWallMm").value) : 2.0,
    auto_orient_slicer: $("optAutoOrient").checked,
    flat_print_face: $("optFlatPrintFace").checked,
    ipd_mm: Number($("ipdAudit").value),
    photogrammetry_ipd_scale: !!($("optPhotogrammetryScale") && $("optPhotogrammetryScale").checked),
    photogrammetry_known_ipd_mm: Number($("knownIpdMm") ? $("knownIpdMm").value : 64.0),
    magnet_preset: $("magnetPreset").value,
    magnet_d: Number($("magnetD").value),
    magnet_depth: Number($("magnetDepth").value),
    rear_magnet_preset: $("rearMagnetPreset").value,
    rear_magnet_d: Number($("rearMagnetD").value),
    rear_magnet_depth: Number($("rearMagnetDepth").value),
    spacer_dz_mm: isVelcroPad && !state.scanJobId ? Number($("velcroAdapterDz")?.value || 4.5) : Number($("spacerDz").value),
    spacer_rear_mount: (isVelcroPad && !state.scanJobId) ? "velcro" : "magnets",
    cushion_mount_type: isVelcroMount ? "velcro" : (is1Piece ? "pegs" : (state.cushionMountType || "pegs")),
    velcro_third_party_cushion: isVelcroPad,
    cushion_magnet_preset: $("cushionMagnetPreset") ? $("cushionMagnetPreset").value : "5x2",
    cushion_magnet_d: $("cushionMagnetD") ? Number($("cushionMagnetD").value) : 5.30,
    cushion_magnet_depth: $("cushionMagnetDepth") ? Number($("cushionMagnetDepth").value) : 2.20,
    peg_mode: (is1Piece || isVelcroMount) ? "velcro_pegless" : "pegged",
    peg_preset: pegPreset,
    peg_count: Number($("pegCount").value),
    peg_neck_d: nd,
    peg_neck_len: nl,
    peg_head_d: hd,
    peg_head_len: hl,
    peg_socket_neck_d: pegPreset === "custom" ? Math.max(nd - 0.2, 1.8) : pp.s_neck,
    peg_socket_head_d: pegPreset === "custom" ? hd : pp.s_head,
    eye_relief_mm: Number($("eyeRelief").value),
    base_pitch_deg: state.basePitchDeg,
    face_pitch_deg: Number($("facePitch").value),
    shift_xyz: [Number($("shiftX").value), Number($("shiftY").value), Number($("shiftZ").value)],
    cushion_target_mm: (isVelcroPad && state.scanJobId) ? Number($("velcroPadThick")?.value || 10.0) : Number($("cushionTarget").value),
    edge_round_mm: Number($("edgeRound").value),
    squeeze_mm: Number($("squeezeMm").value),
    temple_squeeze_mm: Number($("templeSqueeze").value),
    flare_in_mm: Number($("flareIn").value),
    flare_out_mm: Number($("flareOut").value),
    surface_smoothness: Number($("surfaceSmoothness").value) / 100.0,
    symmetry_blend: Number($("symmetryBlend").value) / 100.0,
    hairline_guard: $("optHairlineGuard").checked,
    enable_nose_flaps: state.mode === "custom_1piece_tpu" && !!($("optNoseFlaps") && $("optNoseFlaps").checked),
    nose_blocker_type: state.noseBlockerType || "stock",
    open_nose_cutout: hsCap("open_nose_cutout") ? !!state.openNoseCutout : false,
    snugness_preset: state.snugnessPreset || "off",
    auto_snug_tight: (state.snugnessPreset || "off") !== "off",
    brow_text: $("browText").value.replace(/[^\x20-\x7E]/g, "").trim().slice(0, 18),
    build_mold: (state.mode === "custom_face" || state.mode === "stock_2piece") && !!$("optBuildMold")?.checked,
    build_fit_check_ring: state.mode === "custom_face" && $("optFitRing").checked,
    build_extra_spacer: hsCap("custom_spacer") && (state.mode === "custom_1piece_tpu" || state.mode === "custom_face") && !!state.buildExtraSpacer,
    build_ipd_plates: hsCap("bsb1_ipd_plates") && (state.mode === "bsb1_ipd_plates" || !!state.buildIpdPlates),
    ipd_plate_mode: state.ipdPlateMode || "symmetric",
    ipd_plate_target_ipd_mm: Number($("ipdPlateTargetIpd")?.value) || 64.0,
    ipd_plate_od_mm: Number($("ipdPlateOd")?.value) || 32.0,
    ipd_plate_os_mm: Number($("ipdPlateOs")?.value) || 32.0,
    ipd_plate_bsb_offset_mm: Number(state.ipdPlateOffset) || 0.0,
    ipd_plate_print_preset: $("ipdPlatePrintPreset")?.value || "fdm_fine",
    ipd_plate_emboss_labels: $("optIpdPlateEmboss") ? !!$("optIpdPlateEmboss").checked : true,
  };
}

function setAuditBusy(isBusy) {
  const liveCard = $("liveEditorCard");
  const auditDr = $("auditDrawer");
  const liveBody = $("liveEditorBody");
  const auditBody = $("auditBody");
  const btnCancel = $("btnCancelAudit");

  if (isBusy) {
    if (liveBody && state.savedLiveCollapsed === null) {
      state.savedLiveCollapsed = liveBody.classList.contains("collapsed");
      liveBody.classList.add("collapsed");
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = "▲ Tune";
    }
    if (auditBody && state.savedAuditCollapsed === null) {
      state.savedAuditCollapsed = auditBody.classList.contains("collapsed");
      auditBody.classList.add("collapsed");
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = "▲ Details";
    }
    if (liveCard) liveCard.classList.add("ui-busy-lock");
    if (auditDr) auditDr.classList.add("ui-busy-lock");
    if ($("btnGenerate")) $("btnGenerate").disabled = true;
    if ($("btnAutoFixAll")) $("btnAutoFixAll").disabled = true;
    if ($("btnApplyLive")) $("btnApplyLive").disabled = true;
    if (btnCancel) btnCancel.classList.remove("hidden");
  } else {
    if (liveCard) liveCard.classList.remove("ui-busy-lock");
    if (auditDr) auditDr.classList.remove("ui-busy-lock");
    if (liveBody && state.savedLiveCollapsed !== null) {
      liveBody.classList.toggle("collapsed", state.savedLiveCollapsed);
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = state.savedLiveCollapsed ? "▲ Tune" : "▼ Hide";
      state.savedLiveCollapsed = null;
    }
    if (auditBody && state.savedAuditCollapsed !== null) {
      auditBody.classList.toggle("collapsed", state.savedAuditCollapsed);
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = state.savedAuditCollapsed ? "▲ Details" : "▼ Hide";
      state.savedAuditCollapsed = null;
    }
    if ($("btnGenerate")) $("btnGenerate").disabled = !!getActiveHeadset().comingSoon;
    if ($("btnAutoFixAll")) $("btnAutoFixAll").disabled = false;
    if ($("btnApplyLive")) $("btnApplyLive").disabled = false;
    if (btnCancel) btnCancel.classList.add("hidden");
  }
}

function beginAuditOp(kind) {
  const op = { id: ++state.auditOpSeq, kind, cancelled: false };
  state.activeAuditOp = op;
  setAuditBusy(true);
  return op;
}

function endAuditOp(op) {
  if (state.activeAuditOp && state.activeAuditOp.id === op.id) {
    state.activeAuditOp = null;
    setAuditBusy(false);
    setProgress(false, "", 0);
  }
}

if ($("btnCancelAudit")) {
  $("btnCancelAudit").addEventListener("click", () => {
    if (!state.activeAuditOp) return;
    state.activeAuditOp.cancelled = true;
    state.downloadAfterGenerate = false;
    state.activeAuditOp = null;
    setProgress(false, "", 0);
    setAuditBusy(false);
    showToast("✕ Audit / Auto-Fix cancelled");
  });
}

async function runGenerate(existingOp = null) {
  const hs = getActiveHeadset();
  if (hs.comingSoon) {
    state.downloadAfterGenerate = false;
    showToast(`${hs.name} interface generation is coming soon.`);
    return;
  }
  const isVelcroNoScan = state.headset === "steam_frame" && state.mode === "custom_face" && state.cushionMountType === "velcro" && !!$("optVelcroThirdParty")?.checked && !state.scanJobId;
  const isCustomMode = (state.mode === "custom_face" && !isVelcroNoScan) || state.mode === "custom_1piece_tpu";
  if (isCustomMode && !state.scanJobId) {
    state.downloadAfterGenerate = false;
    openStepCard($("secFaceScan"));
    showToast("Capture or upload a face scan in Step 1 first (or pick Custom Spacer in Step 3).");
    return;
  }
  if (isCustomMode && !$("optLandmarksVerified")?.checked) {
    state.downloadAfterGenerate = false;
    openStepCard($("secLandmarks"));
    if ($("secLandmarks")) $("secLandmarks").scrollIntoView({ behavior: "smooth", block: "nearest" });
    showToast("Verify your 3 landmark dots & IPD in Step 2 and check the confirmation box first.");
    return;
  }
  const ipdPlatesSelected = state.headset === "bsb1" && (state.mode === "bsb1_ipd_plates" || !!state.buildIpdPlates);
  if (ipdPlatesSelected && !$("optIpdPlateRiskAck")?.checked) {
    state.downloadAfterGenerate = false;
    openStepCard($("secHardware"));
    if ($("wrapIpdPlateRiskAck")) $("wrapIpdPlateRiskAck").scrollIntoView({ behavior: "smooth", block: "nearest" });
    showToast("Please read and acknowledge the experimental / hardware-risk disclaimer in Step 3 first.");
    return;
  }
  const validOp = (existingOp && typeof existingOp.id === "number" && "cancelled" in existingOp) ? existingOp : null;
  const op = validOp || beginAuditOp("generate");
  if (isCustomMode && state.scanJobId && state.landmarks) {
    await updateFaceTransformPreview();
    if (op.cancelled) return;
  }
  const cfg = buildConfigFromUI();
  setProgress(true, "Starting parametric CAD & 3D collision audit...", 4);
  try {
    const { job_id, manifest, audit } = await api.generateInterface(
      {
        config: cfg,
        scan_job_id: state.scanJobId,
        landmarks: state.landmarks,
      },
      (stage, pct) => {
        if (op.cancelled) return;
        setProgress(true, stage, pct);
      },
    );
    if (op.cancelled) return;
    state.activeJobId = job_id;
    endAuditOp(op);
    await loadJobResultsInto3D(job_id, manifest, audit);
  } catch (err) {
    if (op.cancelled) return;
    state.downloadAfterGenerate = false;
    alert(`Generation error: ${err.message}`);
    endAuditOp(op);
  } finally {
    if (!op.cancelled) endAuditOp(op);
  }
}

$("btnGenerate").addEventListener("click", () => runGenerate());

async function loadJobResultsInto3D(jobId, manifest, audit) {
  state.activeJobId = jobId;
  state.livePreviewDirty = false;
  if (state.livePreviewAbort) state.livePreviewAbort.abort();
  $("btnApplyLive").classList.add("hidden");
  $("liveStatusPill").textContent = "Synced";
  $("liveStatusPill").className = "live-status-text";
  api.revokeJobBlobs();
  removeLayersByPrefix("gen_");
  removeLayersByPrefix("conflict_");
  viewer.clearMarkers();
  setPickMode(null);
  viewer.focusedConflictId = null;

  const jobUrl = (rel, mime = "application/octet-stream") => api.getJobFileUrl(jobId, rel, mime);
  const parts = manifest.parts || {};
  const cfg = manifest.config;
  const met = manifest.metrics || {};
  updateLiveHairWarning(!!met.hair_warning, met.hair_coverage_pct || 0);

  // Load generated meshes sequentially on mobile (prevents parallel STL parse RAM spikes in Safari)
  // and in parallel on desktop for snappy display; lazy-load hidden mold/fit-check layers.
  const taskFns = [];
  const primKey = ["gasket_1piece_tpu", "spacer_fdm", "spacer_mjf", "carrier_fdm", "carrier_mjf"].find((k) => parts[k]);
  if (primKey) {
    const primLabel =
      primKey === "gasket_1piece_tpu" ? "1-Piece TPU Gasket"
      : primKey.includes("spacer") ? "Magnetic Spacer"
      : "Carrier Frame";
    taskFns.push(async () => addSceneLayer(`gen_${primKey}`, await jobUrl(parts[primKey].file),
      primLabel,
      primKey === "gasket_1piece_tpu" ? [0.22, 0.78, 0.65] : [0.26, 0.72, 0.56],
      "#34d399", { alpha: 0.94, format: "stl", deferRender: true }));
  }
  if (parts.cushion_silicone) {
    taskFns.push(async () => addSceneLayer("gen_cushion", await jobUrl(parts.cushion_silicone.file),
      "Silicone Cushion", [0.95, 0.65, 0.22], "#f59e0b", { alpha: 0.88, format: "stl", deferRender: true }));
  }
  if (parts.cushion && !parts.cushion_silicone) {
    taskFns.push(async () => addSceneLayer("gen_cushion", await jobUrl(parts.cushion.file),
      "Silicone Cushion", [0.95, 0.65, 0.22], "#f59e0b", { alpha: 0.88, format: "stl", deferRender: true }));
  }
  if (parts.ipd_plate_L) {
    const pL = parts.ipd_plate_L;
    const lblL = pL.mono_pd_mm != null ? `BSB 1 IPD Plate L (${Number(pL.mono_pd_mm).toFixed(1)} mm)` : "BSB 1 IPD Plate (L)";
    taskFns.push(async () => {
      await addSceneLayer("gen_ipd_plate_L", await jobUrl(pL.file), lblL, [0.0, 0.9, 1.0], "#38bdf8", { alpha: 0.96, format: "stl", deferRender: true });
      if (pL.preview_transform_4x4) viewer.setLayerTransform("gen_ipd_plate_L", pL.preview_transform_4x4);
    });
  }
  if (parts.ipd_plate_R) {
    const pR = parts.ipd_plate_R;
    const lblR = pR.mono_pd_mm != null ? `BSB 1 IPD Plate R (${Number(pR.mono_pd_mm).toFixed(1)} mm)` : "BSB 1 IPD Plate (R)";
    taskFns.push(async () => {
      await addSceneLayer("gen_ipd_plate_R", await jobUrl(pR.file), lblR, [0.2, 0.95, 0.45], "#34d399", { alpha: 0.96, format: "stl", deferRender: true });
      if (pR.preview_transform_4x4) viewer.setLayerTransform("gen_ipd_plate_R", pR.preview_transform_4x4);
    });
  }
  state.extraSpacerDz = parts.extra_spacer_fdm ? Number(cfg.spacer_dz_mm || 8.0) : 0.0;
  if (parts.extra_spacer_fdm) {
    const dzLbl = Number(cfg.spacer_dz_mm || 8.0).toFixed(1);
    taskFns.push(async () => addSceneLayer("gen_extra_spacer", await jobUrl(parts.extra_spacer_fdm.file),
      `Magnetic Spacer (${dzLbl} mm)`, [0.51, 0.63, 0.76], "#81a1c1", { alpha: 0.92, format: "stl", deferRender: true }));
  }
  if (parts.fit_check_ring) {
    registerLazySceneLayer("gen_fitring", "1-Piece Fit-Check Ring", "#818cf8", async () => {
      await viewer.loadLayer("gen_fitring", await jobUrl(parts.fit_check_ring.file), { color: [0.58, 0.52, 0.94], alpha: 0.85, visible: true, format: "stl" });
      syncExtraSpacerPreviewShift();
    });
  }
  if (parts.mold_halfA) {
    registerLazySceneLayer("gen_moldA", "ASA Mold Half A", "#94a3b8", async () => {
      await viewer.loadLayer("gen_moldA", await jobUrl(parts.mold_halfA.file), { color: [0.64, 0.74, 0.84], alpha: 0.80, visible: true, format: "stl" });
    });
  }
  if (parts.mold_halfB) {
    registerLazySceneLayer("gen_moldB", "ASA Mold Half B", "#64748b", async () => {
      await viewer.loadLayer("gen_moldB", await jobUrl(parts.mold_halfB.file), { color: [0.47, 0.55, 0.69], alpha: 0.80, visible: true, format: "stl" });
    });
  }

  for (const c of audit.conflicts || []) {
    const cStl = c.stl_file || c.conflict_stl;
    if (!cStl) continue;
    const isErr = c.severity === "error";
    taskFns.push(async () => addSceneLayer(
      `conflict_${c.id}`,
      await jobUrl(cStl),
      `⚠ ${c.title.slice(0, 26)}`,
      isErr ? [1.0, 0.42, 0.06] : [1.0, 0.72, 0.14],
      isErr ? "#ff6b10" : "#fbbf24",
      { isConflict: true, conflictId: c.id, alpha: 0.95, emissive: 0.75, format: "stl", deferRender: true },
    ));
  }

  if ((cfg.mode === "custom_face" || cfg.mode === "custom_1piece_tpu") && !viewer.layers.has("face_preview")) {
    taskFns.push(async () => {
      try {
        await addSceneLayer("face_preview", await jobUrl("placed_face_preview.ply"), "Placed Face Scan", [0.85, 0.74, 0.68], "#e2b8a3", { alpha: 0.45, format: "ply", deferRender: true });
      } catch (_) {}
    });
  }
  if (isMobileViewport() || IS_MOBILE_OS) {
    for (const fn of taskFns) await fn();
  } else {
    await Promise.all(taskFns.map((fn) => fn()));
  }
  if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 0.45);
  // Restore headset & Light Blocker visibility in 3D Result view once the generated parts pop up
  const hsMetaRes = state.layerMeta.find((x) => x.id === "ref_headset");
  if (hsMetaRes) {
    hsMetaRes.visible = true;
    setLayerGroupVisible(hsMetaRes, true);
  }
  if (viewer.layers.has("ref_headset")) {
    const hsAlpha = cfg.mode === "bsb1_ipd_plates" ? 0.26 : 1.0;
    viewer.setLayerVisible("ref_headset", true);
    // In standalone IPD Plates mode, render the Beyond 1 shell translucent so both internal plates shine clearly!
    viewer.setLayerAlpha("ref_headset", hsAlpha);
    syncHeadsetVisorLayer(true, hsAlpha);
  }
  if (manifest.ipd_plates?.optic_shifts_mm) {
    const dxL = Number(manifest.ipd_plates.optic_shifts_mm.L_dx) || 0.0;
    const dxR = Number(manifest.ipd_plates.optic_shifts_mm.R_dx) || 0.0;
    viewer.setLayerTransform("ref_lens_L", [[1,0,0,dxL],[0,1,0,0],[0,0,1,0],[0,0,0,1]]);
    viewer.setLayerTransform("ref_lens_R", [[1,0,0,dxR],[0,1,0,0],[0,0,1,0],[0,0,0,1]]);
  }
  const ngMetaRes = state.layerMeta.find((x) => x.id === "ref_nose_gasket");
  if (ngMetaRes) ngMetaRes.visible = true;
  // Auto-hide reference Clip Flange once the generated carrier is displayed so they never z-fight
  const clipMetaRes = state.layerMeta.find((x) => x.id === "ref_clip_flange");
  if (clipMetaRes && (parts.carrier_fdm || parts.carrier_mjf || parts.gasket_1piece_tpu)) {
    clipMetaRes.visible = false;
    setLayerGroupVisible(clipMetaRes, false);
  }
  syncNoseBlockerVisibility(false);
  renderLayerPanel();

  renderAuditDrawer(jobId, audit);
  updateLiveEditorVisibility();
  const zipUrl = await jobUrl(audit.zip_bundle, "application/zip");
  const zipDownloadName = formatZipDownloadName();
  if ($("exportActions")) $("exportActions").classList.remove("hidden");
  $("btnDownloadZip").href = zipUrl;
  $("btnDownloadZip").setAttribute("download", zipDownloadName);
  $("btnDownloadZip").classList.remove("hidden");
  const slicesUrl = await jobUrl(audit.cross_sections_png, "image/png");
  const resolvedSlicesUrl = api.mode === "flask" ? `${slicesUrl}?t=${Date.now()}` : slicesUrl;
  $("slicesImg").src = resolvedSlicesUrl;
  if ($("btnSlicesFullSize")) $("btnSlicesFullSize").href = resolvedSlicesUrl;
  $("btnShowSlices").classList.remove("hidden");

  state.lastBuiltSnapshot = takeSnapshot();
  syncDownloadDirtyState();

  // Collapse completed setup steps to crisp summary chips once the 3D result is ready
  for (const c of getVisibleStepCards()) {
    if (!c.classList.contains("step-optional")) c.classList.add("step-done");
    c.classList.remove("step-open");
  }
  updateStepSummaryChips();

  setViewTab("result");

  // Default custom gasket/cushion builds directly to the eye-side ("back") view behind the head
  // so the face-to-cushion contact seal & Fit Heatmap are immediately clear!
  const resultCamPreset = (cfg.mode === "custom_face" || cfg.mode === "custom_1piece_tpu") ? "back" : "iso";

  // On mobile phones, collapse floating drawers & switch to full 3D view BEFORE framing camera
  // so setCameraPreset reads the full portrait aspect ratio and zooms out cleanly!
  if (isMobileViewport()) {
    if ($("liveEditorBody")) {
      $("liveEditorBody").classList.add("collapsed");
      if ($("liveToggleLbl")) $("liveToggleLbl").textContent = "▲ Tune";
    }
    if ($("auditBody") && audit.overall_status === "pass") {
      $("auditBody").classList.add("collapsed");
      if ($("auditToggleLbl")) $("auditToggleLbl").textContent = "▲ Details";
    }
    setMobileView("viewer");
    requestAnimationFrame(() => viewer.setCameraPreset(resultCamPreset));
  } else {
    viewer.setCameraPreset(resultCamPreset);
  }

  if (state.downloadAfterGenerate) {
    state.downloadAfterGenerate = false;
    openSlicingTipsModal();
  }
}

function inferAutofix(conflict) {
  if (conflict.autofix && conflict.autofix.patch) return conflict.autofix;
  // Smart fallback for pre-existing audit reports without stored autofix metadata
  const hs = getActiveHeadset();
  const erMax = hs.erMax || 25;
  const curEr = Number($("eyeRelief").value);
  const curDz = Number($("spacerDz").value);
  const upHalf = (v) => Math.ceil(v * 2) / 2;
  const d = conflict.min_clearance_mm ?? conflict.min_dist_mm ?? 0;
  if (
    conflict.id === "face_vs_lenses" ||
    conflict.id === "face_lens_collision" ||
    conflict.id === "face_et2e_collision" ||
    conflict.id === "face_nose_collision"
  ) {
    const er = Math.min(erMax, upHalf(curEr + Math.abs(d) + 2.2));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (
    conflict.id === "face_vs_lenses_tight" ||
    conflict.id === "face_lens_tight" ||
    conflict.id === "face_et2e_tight" ||
    conflict.id === "face_nose_tight"
  ) {
    const er = Math.min(erMax, upHalf(curEr + Math.max(1.0, 2.2 - d)));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "face_vs_amvr") {
    const er = Math.min(erMax, upHalf(curEr + Math.abs(d) + 1.5));
    return { label: `Auto-Fix (Eye Relief → ${er.toFixed(1)} mm)`, patch: { eye_relief_mm: er } };
  }
  if (conflict.id === "thin_forehead" || conflict.id === "brow_cheek_balance") {
    const er = Math.min(erMax, upHalf(curEr + 1.5));
    return { label: "Auto-Fix (Balance Pitch & Eye Relief)", patch: { face_pitch_deg: 0.0, eye_relief_mm: er } };
  }
  if (conflict.id === "amvr_rx_inserts") {
    if (state.mode === "stock_spacer") {
      const dz = Math.min(16, upHalf(Math.max(curDz + 1.0, 8.5)));
      return { label: `Auto-Fix (ΔZ→${dz}mm)`, patch: { spacer_dz_mm: dz } };
    }
    return { label: "Auto-Fix (Inner Flare→0)", patch: { flare_in_mm: 0.0 } };
  }
  if (conflict.id === "magnet_pocket_breach" || conflict.id === "spacer_stock_pull") {
    const dz = Math.min(16, upHalf(Math.max(curDz + 1.5, 8.5)));
    return { label: `Auto-Fix (ΔZ→${dz}mm, Ø5×2)`, patch: { spacer_dz_mm: dz, magnet_preset: "5x2", magnet_d: 5.3, magnet_depth: 2.2 } };
  }
  if (
    conflict.id === "valve_optics" ||
    conflict.id === "prox_window" ||
    conflict.id === "bsb_optics_collision" ||
    conflict.id === "bsb2e_et_collision" ||
    conflict.id === "bsb_proxy_collision"
  ) {
    const er = Math.min(erMax, upHalf(curEr + 1.5));
    return { label: `Auto-Fix (Flare→0, Relief→${er}mm)`, patch: { flare_in_mm: 0.0, eye_relief_mm: er } };
  }
  return null;
}

async function runVerifiedAutofix(jobId, conflictIds = null) {
  const op = beginAuditOp("autofix");
  setProgress(true, "⚡ Solving exact 3D collision-free Auto-Fix...", 8);
  showToast("⚡ Solving exact 3D collision-free fix...");
  try {
    const data = await api.autofixJob(jobId, conflictIds);
    if (op.cancelled) return;
    if (!data.patch || Object.keys(data.patch).length === 0) {
      endAuditOp(op);
      showToast("No automatic adjustment needed.");
      return;
    }
    applyConfigToUI(data.patch);
    if (state.scanJobId && state.landmarks) {
      await updateFaceTransformPreview();
      if (op.cancelled) return;
    }
    commitHistory(`Auto-Fix: ${data.summary}`);
    showToast(`⚡ ${data.summary}`);
    if (state.mode === "stock_spacer" || state.scanJobId) {
      await runGenerate(op);
    } else {
      endAuditOp(op);
      showToast(`⚡ Applied (${data.summary}) - click Generate`);
    }
  } catch (err) {
    if (op.cancelled) return;
    endAuditOp(op);
    alert(`Auto-Fix error: ${err.message}`);
  }
}

function renderAuditDrawer(jobId, audit) {
  state.lastAudit = audit;
  const badge = $("auditBadge");
  const st = audit.overall_status;
  const nConf = (audit.conflicts || []).length;
  if (st === "pass") {
    badge.innerHTML = `<span class="dot pass"></span><span>ALL CLEAR • 0 Collision Conflicts (${Number(audit.checks.length) || 0} Checks Passed)</span>`;
  } else if (st === "warn") {
    badge.innerHTML = `<span class="dot warn"></span><span>${Number(audit.warnings) || 0} Warning(s) Detected • Click to Inspect in 3D</span>`;
  } else {
    badge.innerHTML = `<span class="dot fail"></span><span>${Number(audit.errors) || 0} COLLISION CONFLICT(S) DETECTED • Shown in Orange!</span>`;
  }

  const fixableAll = (audit.conflicts || []).map((c) => inferAutofix(c)).filter(Boolean);
  $("btnAutoFixAll").classList.toggle("hidden", fixableAll.length < 2);

  const cBox = $("conflictsList");
  cBox.innerHTML = "";
  if (nConf > 0) {
    for (const c of audit.conflicts) {
      const card = document.createElement("div");
      card.className = `conflict-card ${c.severity === "warning" ? "warning" : ""}`;
      const clrVal = c.min_clearance_mm ?? c.min_dist_mm;
      const metric = c.volume_mm3 != null
        ? `${Number(c.volume_mm3).toFixed(1)} mm³`
        : `${Number(clrVal ?? 0).toFixed(1)} mm`;
      const fix = inferAutofix(c);
      const fixBtnLabel = fix?.label ? `⚡ ${fix.label.replace(/^Auto-Fix\s*/i, "")}` : "⚡ Auto-Fix";
      card.innerHTML = `
        <div class="conflict-title">
          <span>${c.severity === "error" ? "🟠" : "🟡"} ${escapeHtml(c.title)}</span>
          <span>${escapeHtml(metric)}</span>
        </div>
        <div class="conflict-desc">${escapeHtml(c.description)}</div>
        <div class="conflict-foot">
          <div class="conflict-fix">💡 ${escapeHtml(c.fix_hint)}</div>
          ${fix ? `<button type="button" class="btn-autofix" title="${escapeHtml(fix.label)}">${escapeHtml(fixBtnLabel)}</button>` : ""}
        </div>
      `;
      card.addEventListener("click", () => {
        document.querySelectorAll(".conflict-card").forEach((el) => el.classList.remove("selected"));
        card.classList.add("selected");
        viewer.focusedConflictId = c.id;
        viewer.requestRender();
        const focusPt = c.center || c.centroid;
        if (focusPt) viewer.focusOnPoint(focusPt, 85);
      });
      const fixBtn = card.querySelector(".btn-autofix");
      if (fixBtn) {
        fixBtn.addEventListener("click", (e) => {
          e.stopPropagation();
          runVerifiedAutofix(jobId, [c.id]);
        });
      }
      cBox.appendChild(card);
    }
  }

  const humanCheckLabel = (lbl) => {
    const s = String(lbl || "");
    if (/^Manifold:/i.test(s)) return "Printable, watertight mesh";
    if (/Bare Optics/i.test(s)) return "Clears the lenses";
    if (/AMVR/i.test(s)) return "Clears AMVR Rx inserts";
    if (/PROX_WINDOW|Proximity Sensor/i.test(s)) return "Doesn't block the wear sensor";
    if (/Brow vs\. Cheek/i.test(s)) return "Even pressure, brow vs. cheeks";
    if (/Hair/i.test(s)) return "No hair caught in the scan";
    if (/Straight-Pull/i.test(s)) return "Clean magnetic snap-in fit";
    if (/Magnet Pocket Separation/i.test(s)) return "Magnet pocket clearance";
    return s;
  };
  const chBox = $("checksList");
  chBox.innerHTML = "";
  const passedChecks = [];
  const otherChecks = [];
  for (const ch of audit.checks || []) {
    const safeStatus = ["pass", "warn", "fail"].includes(ch.status) ? ch.status : "warn";
    if (safeStatus === "pass") passedChecks.push(ch);
    else otherChecks.push({ ch, safeStatus });
  }
  const renderCheckRow = (ch, safeStatus) => {
    const row = document.createElement("div");
    row.className = "check-row";
    row.innerHTML = `
      <span>${escapeHtml(humanCheckLabel(ch.label))}</span>
      <span style="display:flex; align-items:center; gap:7px;">
        <span style="color:var(--muted);">${escapeHtml(ch.value ?? ch.metric ?? "")}</span>
        <span class="chk-tag ${safeStatus}">${escapeHtml(safeStatus.toUpperCase())}</span>
      </span>
    `;
    return row;
  };
  for (const { ch, safeStatus } of otherChecks) {
    chBox.appendChild(renderCheckRow(ch, safeStatus));
  }
  if (passedChecks.length > 0) {
    const det = document.createElement("details");
    det.className = "audit-passed-details";
    const sum = document.createElement("summary");
    sum.textContent = `✓ ${passedChecks.length} check${passedChecks.length === 1 ? "" : "s"} passed`;
    det.appendChild(sum);
    const listWrap = document.createElement("div");
    listWrap.className = "audit-passed-list";
    for (const ch of passedChecks) {
      listWrap.appendChild(renderCheckRow(ch, "pass"));
    }
    det.appendChild(listWrap);
    chBox.appendChild(det);
  }

  if (st === "pass") {
    $("auditBody").classList.add("collapsed");
    $("auditToggleLbl").textContent = "▲ Details";
  } else {
    $("auditBody").classList.remove("collapsed");
    $("auditToggleLbl").textContent = "▼ Hide";
  }
}

// ------------------------------------------------------------ Scene Focus, Camera & Config Import
function setViewTab(view) {
  state.view = view;
  if (view === "align") {
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 1.0);
    for (const lm of state.layerMeta) {
      if (lm.id.startsWith("gen_")) viewer.setLayerVisible(lm.id, false);
    }
    if (viewer.layers.has("ref_headset")) {
      const hsMeta = state.layerMeta.find((x) => x.id === "ref_headset");
      const showHs = hsMeta ? hsMeta.visible : false;
      viewer.setLayerVisible("ref_headset", showHs);
      viewer.setLayerAlpha("ref_headset", 0.20);
      syncHeadsetVisorLayer(showHs, 0.20);
    }
    syncNoseBlockerVisibility(true);
    if (state.lastTransform) {
      viewer.setMarker("m_pL", state.lastTransform.pupil_L_headset, [0.0, 0.9, 1.0], 1.45);
      viewer.setMarker("m_pR", state.lastTransform.pupil_R_headset, [0.2, 0.95, 0.45], 1.45);
      viewer.setMarker("m_nose", state.lastTransform.nose_tip_headset, [1.0, 0.72, 0.15], 1.65);
    }
  } else {
    setPickMode(null);
    viewer.clearMarkers();
    if (viewer.layers.has("face_preview")) viewer.setLayerAlpha("face_preview", 0.45);
    const hsAlpha = state.mode === "bsb1_ipd_plates" && state.activeJobId ? 0.26 : 1.0;
    if (viewer.layers.has("ref_headset")) viewer.setLayerAlpha("ref_headset", hsAlpha);
    for (const lm of state.layerMeta) setLayerGroupVisible(lm, lm.visible);
    syncHeadsetVisorLayer(null, hsAlpha);
    syncNoseBlockerVisibility(false);
    syncExtraSpacerPreviewShift();
  }
  updateLiveEditorVisibility();
}

function closeCamViewsDropdown() {
  const dd = $("camViewsDropdown");
  const btn = $("btnCamViews");
  if (dd) dd.classList.remove("open");
  if (btn) {
    btn.setAttribute("aria-expanded", "false");
    btn.textContent = "Views ▾";
  }
}
if ($("btnCamViews")) {
  $("btnCamViews").addEventListener("click", (e) => {
    e.stopPropagation();
    const dd = $("camViewsDropdown");
    if (!dd) return;
    const willOpen = !dd.classList.contains("open");
    dd.classList.toggle("open", willOpen);
    $("btnCamViews").setAttribute("aria-expanded", String(willOpen));
    $("btnCamViews").textContent = willOpen ? "Views ▴" : "Views ▾";
  });
  document.addEventListener("click", (e) => {
    const dd = $("camViewsDropdown");
    if (dd && dd.classList.contains("open") && !dd.contains(e.target)) {
      closeCamViewsDropdown();
    }
  });
}
document.querySelectorAll("[data-cam]").forEach((b) => b.addEventListener("click", (e) => {
  if (b.dataset.ripcordSuppress === "1") {
    b.dataset.ripcordSuppress = "0";
    e.preventDefault();
    return;
  }
  viewer.setCameraPreset(b.dataset.cam);
  closeCamViewsDropdown();
}));
$("chkXrayConflicts").addEventListener("change", (e) => { viewer.xrayConflicts = e.target.checked; viewer.requestRender(); });

$("auditHeader").addEventListener("click", (e) => {
  if (e.target.closest("#btnAutoFixAll")) return;
  const collapsed = $("auditBody").classList.toggle("collapsed");
  $("auditHeader").setAttribute("aria-expanded", String(!collapsed));
  $("auditToggleLbl").textContent = collapsed ? "▲ Details" : "▼ Hide";
  if (!collapsed && isMobileViewport() && $("liveEditorBody") && !$("liveEditorBody").classList.contains("collapsed")) {
    $("liveEditorBody").classList.add("collapsed");
    $("liveEditorHeader")?.setAttribute("aria-expanded", "false");
    if ($("liveToggleLbl")) $("liveToggleLbl").textContent = "▲ Tune";
  }
});
$("auditHeader").addEventListener("keydown", (e) => {
  if (e.key === "Enter" || e.key === " ") {
    e.preventDefault();
    $("auditHeader").click();
  }
});

$("btnAutoFixAll").addEventListener("click", (e) => {
  e.stopPropagation();
  if (!state.activeJobId) return;
  runVerifiedAutofix(state.activeJobId, null);
});

$("btnUndo").addEventListener("click", doUndo);
$("btnRedo").addEventListener("click", doRedo);
document.addEventListener("keydown", (e) => {
  const tag = (e.target && e.target.tagName) || "";
  if (tag === "INPUT" || tag === "TEXTAREA" || tag === "SELECT" || e.target?.isContentEditable) return;
  if ((e.ctrlKey || e.metaKey) && !e.altKey) {
    const k = e.key.toLowerCase();
    if (k === "z" && !e.shiftKey) { e.preventDefault(); doUndo(); }
    else if (k === "y" || (k === "z" && e.shiftKey)) { e.preventDefault(); doRedo(); }
  }
});

$("btnShowSlices").addEventListener("click", () => $("slicesModal").classList.add("show"));
$("btnCloseModal").addEventListener("click", () => $("slicesModal").classList.remove("show"));
$("slicesModal").addEventListener("click", (e) => { if (e.target === $("slicesModal")) $("slicesModal").classList.remove("show"); });

// Grey-out Download ZIP on any live edit & intercept clicks to offer 1-click Regenerate & Download
for (const container of [document.querySelector(".sidebar"), $("liveEditorCard")]) {
  if (!container) continue;
  const onEdit = () => {
    if (container === $("liveEditorCard") && state.activeJobId && state.lastAudit && !state.restoringHistory) {
      state.livePreviewDirty = true;
      $("btnApplyLive").classList.remove("hidden");
      const pill = $("liveStatusPill");
      if (pill && !pill.classList.contains("busy")) {
        pill.textContent = "Unsaved changes";
        pill.className = "live-status-text dirty";
      }
    }
    syncDownloadDirtyState();
  };
  container.addEventListener("input", onEdit);
  container.addEventListener("change", onEdit);
}
function formatZipDownloadName() {
  const d = new Date();
  const yyyy = d.getFullYear();
  const mm = String(d.getMonth() + 1).padStart(2, "0");
  const dd = String(d.getDate()).padStart(2, "0");
  const hs = getActiveHeadset();
  let kind = "Cushion";
  if (state.mode === "stock_spacer") kind = "Spacer";
  else if (state.mode === "bsb1_ipd_plates") kind = "IPD Plates";
  else if (hs.id === "bsb1" && state.buildIpdPlates) kind = "Cushion + IPD Plates";
  return `${hs.zipPrefix} ${kind} (${yyyy}-${mm}-${dd}).zip`;
}

function triggerZipFileDownload() {
  const btn = $("btnDownloadZip");
  if (!btn || !btn.href) return;
  const a = document.createElement("a");
  a.href = btn.href;
  a.download = btn.getAttribute("download") || formatZipDownloadName();
  document.body.appendChild(a);
  a.click();
  a.remove();
  showToast("⬇ Downloading ZIP bundle!");
}

function openSlicingTipsModal() {
  const modal = $("slicingTipsModal");
  if (modal) {
    modal.classList.add("show");
  } else {
    triggerZipFileDownload();
  }
}

$("btnDownloadZip").addEventListener("click", (e) => {
  e.preventDefault();
  const btn = $("btnDownloadZip");
  if (btn.classList.contains("stale")) {
    $("staleZipModal").classList.add("show");
  } else if (btn.classList.contains("has-conflicts")) {
    const audit = state.lastAudit || {};
    const confs = audit.conflicts || [];
    const errs = audit.errors || 0;
    const warns = audit.warnings || 0;
    const parts = [];
    if (errs) parts.push(`<b>${errs} collision error${errs > 1 ? "s" : ""}</b>`);
    if (warns) parts.push(`<b>${warns} warning${warns > 1 ? "s" : ""}</b>`);
    const listHtml = confs.length
      ? `<ul style="margin:6px 0 0; padding-left:18px; color:#fde68a;">${confs.map((c) => `<li>${escapeHtml(c.title)}</li>`).join("")}</ul>`
      : "";
    $("conflictZipSummary").innerHTML =
      `This build has ${parts.join(" and ") || "unresolved 3D audit issues"}. You can still export the ZIP as-is, or run Auto-Fix first.${listHtml}`;
    const fixable = confs.some((c) => !!inferAutofix(c));
    $("btnAutofixFromModal").classList.toggle("hidden", !fixable);
    $("conflictZipModal").classList.add("show");
  } else {
    openSlicingTipsModal();
  }
});
$("btnCancelStaleZip").addEventListener("click", () => $("staleZipModal").classList.remove("show"));
$("staleZipModal").addEventListener("click", (e) => {
  if (e.target === $("staleZipModal")) $("staleZipModal").classList.remove("show");
});
$("btnDownloadOldZip").addEventListener("click", () => {
  $("staleZipModal").classList.remove("show");
  openSlicingTipsModal();
});
$("btnRegenAndDownload").addEventListener("click", () => {
  $("staleZipModal").classList.remove("show");
  state.downloadAfterGenerate = true;
  runGenerate();
});
$("btnCancelConflictZip").addEventListener("click", () => $("conflictZipModal").classList.remove("show"));
$("conflictZipModal").addEventListener("click", (e) => {
  if (e.target === $("conflictZipModal")) $("conflictZipModal").classList.remove("show");
});
$("btnDownloadWithConflicts").addEventListener("click", () => {
  $("conflictZipModal").classList.remove("show");
  openSlicingTipsModal();
});
$("btnAutofixFromModal").addEventListener("click", () => {
  $("conflictZipModal").classList.remove("show");
  if (state.activeJobId) runVerifiedAutofix(state.activeJobId, null);
});
if ($("btnCloseSlicingTips")) {
  $("btnCloseSlicingTips").addEventListener("click", () => $("slicingTipsModal").classList.remove("show"));
}
if ($("btnConfirmDownloadZip")) {
  $("btnConfirmDownloadZip").addEventListener("click", () => {
    $("slicingTipsModal").classList.remove("show");
    triggerZipFileDownload();
  });
}

function applyConfigToUI(cfg) {
  if (cfg.mode) applyModeUI(cfg.mode, false);
  if (cfg.print_target) { state.printTarget = "fdm"; }
  if (cfg.fit_tolerance) { state.fitTolerance = cfg.fit_tolerance; setSegmented("segFitTolerance", cfg.fit_tolerance); }
  if (cfg.mesh_quality) { state.meshQuality = cfg.mesh_quality; setSegmented("segMeshQuality", cfg.mesh_quality); }
  if (cfg.mjf_hollow_wall_mm != null && $("mjfWallMm")) { $("mjfWallMm").value = cfg.mjf_hollow_wall_mm; $("mjfWallMm").dispatchEvent(new Event("input")); }
  if (cfg.auto_orient_slicer != null) $("optAutoOrient").checked = !!cfg.auto_orient_slicer;
  if (cfg.flat_print_face != null) $("optFlatPrintFace").checked = !!cfg.flat_print_face;
  if (cfg.magnet_preset) $("magnetPreset").value = cfg.magnet_preset;
  if (cfg.magnet_d != null) $("magnetD").value = cfg.magnet_d;
  if (cfg.magnet_depth != null) $("magnetDepth").value = cfg.magnet_depth;
  if (cfg.rear_magnet_preset) $("rearMagnetPreset").value = cfg.rear_magnet_preset;
  if (cfg.rear_magnet_d != null) $("rearMagnetD").value = cfg.rear_magnet_d;
  if (cfg.rear_magnet_depth != null) $("rearMagnetDepth").value = cfg.rear_magnet_depth;
  if (cfg.cushion_mount_type) {
    const cmtVal = String(cfg.cushion_mount_type).toLowerCase();
    state.cushionMountType = cmtVal === "magnets" ? "magnets" : (cmtVal === "velcro" ? "velcro" : "pegs");
    setSegmented("segCushionMountType", state.cushionMountType);
  }
  if (cfg.spacer_rear_mount) {
    state.spacerRearMount = String(cfg.spacer_rear_mount).toLowerCase() === "velcro" ? "velcro" : "magnets";
    setSegmented("segSpacerRearMount", state.spacerRearMount);
  }
  if (cfg.cushion_magnet_preset && $("cushionMagnetPreset")) $("cushionMagnetPreset").value = cfg.cushion_magnet_preset;
  if (cfg.cushion_magnet_d != null && $("cushionMagnetD")) $("cushionMagnetD").value = cfg.cushion_magnet_d;
  if (cfg.cushion_magnet_depth != null && $("cushionMagnetDepth")) $("cushionMagnetDepth").value = cfg.cushion_magnet_depth;
  if (cfg.peg_mode) { state.pegMode = "pegged"; }
  if (cfg.peg_preset) $("pegPreset").value = cfg.peg_preset;
  if (cfg.peg_count != null) $("pegCount").value = cfg.peg_count;
  if (cfg.peg_neck_d != null) $("pegNeckD").value = cfg.peg_neck_d;
  if (cfg.peg_head_d != null) $("pegHeadD").value = cfg.peg_head_d;
  if (cfg.ipd_mm != null) { $("ipdAudit").value = cfg.ipd_mm; $("ipdAudit").dispatchEvent(new Event("input")); }
  if (cfg.photogrammetry_ipd_scale != null && $("optPhotogrammetryScale")) {
    $("optPhotogrammetryScale").checked = !!cfg.photogrammetry_ipd_scale;
  }
  if (cfg.photogrammetry_known_ipd_mm != null && $("knownIpdMm")) {
    $("knownIpdMm").value = cfg.photogrammetry_known_ipd_mm;
  }
  if (cfg.spacer_dz_mm != null) { $("spacerDz").value = cfg.spacer_dz_mm; $("spacerDz").dispatchEvent(new Event("input")); }
  if (cfg.enable_amvr_clearance != null && $("optAmvrClearance")) $("optAmvrClearance").checked = cfg.enable_amvr_clearance;
  if (cfg.eye_relief_mm != null) { $("eyeRelief").value = cfg.eye_relief_mm; $("eyeRelief").dispatchEvent(new Event("input")); }
  if (cfg.base_pitch_deg != null) { state.basePitchDeg = Number(cfg.base_pitch_deg); }
  if (cfg.face_pitch_deg != null) { $("facePitch").value = cfg.face_pitch_deg; $("facePitch").dispatchEvent(new Event("input")); }
  if (cfg.shift_xyz && cfg.shift_xyz.length >= 3) {
    $("shiftX").value = cfg.shift_xyz[0]; $("shiftX").dispatchEvent(new Event("input"));
    $("shiftY").value = cfg.shift_xyz[1]; $("shiftY").dispatchEvent(new Event("input"));
    $("shiftZ").value = cfg.shift_xyz[2]; $("shiftZ").dispatchEvent(new Event("input"));
  }
  if (cfg.cushion_target_mm != null) { $("cushionTarget").value = cfg.cushion_target_mm; $("cushionTarget").dispatchEvent(new Event("input")); }
  if (cfg.edge_round_mm != null) $("edgeRound").value = cfg.edge_round_mm;
  if (cfg.squeeze_mm != null) $("squeezeMm").value = cfg.squeeze_mm;
  if (cfg.temple_squeeze_mm != null) $("templeSqueeze").value = cfg.temple_squeeze_mm;
  if (cfg.flare_in_mm != null) $("flareIn").value = cfg.flare_in_mm;
  if (cfg.flare_out_mm != null) $("flareOut").value = cfg.flare_out_mm;
  if (cfg.surface_smoothness != null) $("surfaceSmoothness").value = Math.round(Number(cfg.surface_smoothness) * 100);
  if (cfg.symmetry_blend != null) $("symmetryBlend").value = Math.round(Number(cfg.symmetry_blend) * 100);
  if (cfg.hairline_guard != null) $("optHairlineGuard").checked = !!cfg.hairline_guard;
  if (cfg.enable_nose_flaps != null && $("optNoseFlaps")) $("optNoseFlaps").checked = !!cfg.enable_nose_flaps;
  if (cfg.nose_blocker_type != null) setNoseBlockerType(cfg.nose_blocker_type);
  if (cfg.open_nose_cutout != null) setOpenNoseCutout(!!cfg.open_nose_cutout, { silent: true });
  if (cfg.snugness_preset != null) {
    setSnugnessPreset(cfg.snugness_preset, { silent: true });
  } else if (cfg.auto_snug_tight != null) {
    setSnugnessPreset(cfg.auto_snug_tight ? "standard" : "off", { silent: true });
  }
  syncLiveControlLabels();
  if (cfg.build_mold != null) $("optBuildMold").checked = cfg.build_mold;
  if (cfg.build_fit_check_ring != null) $("optFitRing").checked = cfg.build_fit_check_ring;
  if (cfg.build_extra_spacer != null) state.buildExtraSpacer = !!cfg.build_extra_spacer;
  if (cfg.build_ipd_plates != null) state.buildIpdPlates = !!cfg.build_ipd_plates;
  if (cfg.ipd_plate_mode) {
    state.ipdPlateMode = cfg.ipd_plate_mode === "monocular" ? "monocular" : "symmetric";
    setSegmented("segIpdPlateMode", state.ipdPlateMode);
  }
  if (cfg.ipd_plate_target_ipd_mm != null && $("ipdPlateTargetIpd")) {
    $("ipdPlateTargetIpd").value = Number(cfg.ipd_plate_target_ipd_mm).toFixed(1);
  }
  if (cfg.ipd_plate_od_mm != null && $("ipdPlateOd")) {
    $("ipdPlateOd").value = Number(cfg.ipd_plate_od_mm).toFixed(1);
  }
  if (cfg.ipd_plate_os_mm != null && $("ipdPlateOs")) {
    $("ipdPlateOs").value = Number(cfg.ipd_plate_os_mm).toFixed(1);
  }
  if (cfg.ipd_plate_bsb_offset_mm != null) {
    state.ipdPlateOffset = Number(cfg.ipd_plate_bsb_offset_mm) || 0.0;
    setSegmented("segIpdPlateOffset", String(state.ipdPlateOffset));
  }
  if (cfg.ipd_plate_print_preset && $("ipdPlatePrintPreset")) {
    $("ipdPlatePrintPreset").value = cfg.ipd_plate_print_preset;
  }
  if (cfg.ipd_plate_emboss_labels != null && $("optIpdPlateEmboss")) {
    $("optIpdPlateEmboss").checked = !!cfg.ipd_plate_emboss_labels;
  }
  if (cfg.brow_text != null) $("browText").value = cfg.brow_text;
  syncConditionalControls();
  updateLiveEditorVisibility();
  syncLiveControlLabels();
}

$("btnImportCfg").addEventListener("click", () => $("cfgFileInput").click());
$("cfgFileInput").addEventListener("change", async (e) => {
  const f = e.target.files[0];
  if (!f) return;
  if (f.size > 512 * 1024) {
    alert("Config JSON file is too large (max 512 KB).");
    e.target.value = "";
    return;
  }
  try {
    const parsed = JSON.parse(await f.text());
    if (!parsed || typeof parsed !== "object" || Array.isArray(parsed)) {
      throw new Error("Expected a JSON configuration object.");
    }
    applyConfigToUI(parsed);
    commitHistory("Load config.json");
    showToast("Loaded config.json");
  } catch (err) {
    alert(`Invalid config.json: ${err.message}`);
  }
});

if ($("btnResetPose")) {
  $("btnResetPose").addEventListener("click", async () => {
    const recEr = state.sweetSpot && Number.isFinite(Number(state.sweetSpot.recommended_eye_relief_mm))
      ? Number(state.sweetSpot.recommended_eye_relief_mm) : 12.5;
    $("eyeRelief").value = recEr.toFixed(1);
    $("facePitch").value = "0";
    $("shiftX").value = "0";
    $("shiftY").value = "0";
    $("shiftZ").value = "0";
    syncLiveControlLabels();
    await updateFaceTransformPreview({ solveSweetSpot: true });
    if (state.snugnessPreset && state.snugnessPreset !== "off") {
      await runAutoSnugTight(true);
    } else {
      scheduleLiveCushionPreview(true);
      showToast(`Reset to optical sweet spot (${recEr.toFixed(1)} mm relief, 0.0° pitch)`);
    }
    commitHistory("Reset face position to sweet spot");
  });
}

// Delayed sharp-corner hover tooltips for Live Cushion Tuner controls
(() => {
  const tipEl = $("uiTooltip");
  if (!tipEl) return;
  let timer = null;
  let activeTarget = null;

  const hideTip = () => {
    clearTimeout(timer);
    timer = null;
    activeTarget = null;
    tipEl.classList.remove("show");
  };

  const showTipFor = (target) => {
    const text = target.getAttribute("data-tip");
    if (!text) return;
    tipEl.textContent = text;
    // Measure off-screen position, then clamp cleanly inside the viewport
    tipEl.style.left = "0px";
    tipEl.style.top = "0px";
    const rect = target.getBoundingClientRect();
    const tw = tipEl.offsetWidth || 240;
    const th = tipEl.offsetHeight || 50;
    const pad = 8;
    let left = rect.left + (rect.width - tw) / 2;
    left = Math.max(pad, Math.min(window.innerWidth - tw - pad, left));
    let top = rect.top - th - 8;
    if (top < pad) top = rect.bottom + 8;
    tipEl.style.left = `${Math.round(left)}px`;
    tipEl.style.top = `${Math.round(top)}px`;
    tipEl.classList.add("show");
  };

  document.addEventListener("pointerover", (e) => {
    if (e.pointerType && e.pointerType !== "mouse") return;
    const el = e.target && e.target.closest ? e.target.closest("[data-tip]") : null;
    if (!el || el === activeTarget) return;
    hideTip();
    activeTarget = el;
    timer = setTimeout(() => {
      if (activeTarget === el) showTipFor(el);
    }, 420);
  });

  document.addEventListener("pointerout", (e) => {
    if (!activeTarget) return;
    const rel = e.relatedTarget;
    if (rel && activeTarget.contains(rel)) return;
    hideTip();
  });

  document.addEventListener("pointerdown", hideTip);
  window.addEventListener("scroll", hideTip, true);
})();

// Android / Photogrammetry Known-IPD Scale Calibration (beta)
if ($("optPhotogrammetryScale")) {
  $("optPhotogrammetryScale").addEventListener("change", () => {
    syncConditionalControls();
    updateStepSummaryChips();
    updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
    commitHistory($("optPhotogrammetryScale").checked ? "Enable Photogrammetry IPD Scale" : "Disable Photogrammetry IPD Scale");
  });
}
if ($("btnBackToScan")) {
  $("btnBackToScan").addEventListener("click", () => {
    openStepCard($("secFaceScan"));
  });
}
if ($("optLandmarksVerified")) {
  $("optLandmarksVerified").addEventListener("change", () => {
    syncConditionalControls();
    updateStepSummaryChips();
    if ($("optLandmarksVerified").checked && $("secLandmarks")) {
      $("secLandmarks").classList.add("step-done");
    } else if ($("secLandmarks")) {
      $("secLandmarks").classList.remove("step-done");
    }
  });
}
if ($("knownIpdMm")) {
  $("knownIpdMm").addEventListener("input", () => {
    const v = Number($("knownIpdMm").value);
    if (Number.isFinite(v) && v >= 48 && v <= 82) {
      updateFaceTransformPreview();
      scheduleLiveCushionPreview();
    }
  });
  $("knownIpdMm").addEventListener("change", () => {
    const v = Math.min(78, Math.max(50, Number($("knownIpdMm").value) || 64));
    $("knownIpdMm").value = v.toFixed(1);
    updateFaceTransformPreview({ solveSweetSpot: true });
    scheduleLiveCushionPreview(true);
    commitHistory(`Set Known IPD → ${v.toFixed(1)} mm`);
  });
}

// On-demand Studio Information & Features modal (no blocking auto-popup on load)
function openWelcomeModal() {
  const modal = $("welcomeModal");
  if (!modal) return;
  modal.classList.add("show");
}
function closeWelcomeModal() {
  const modal = $("welcomeModal");
  if (!modal) return;
  modal.classList.remove("show");
}
if ($("btnOpenStudioInfo")) $("btnOpenStudioInfo").addEventListener("click", openWelcomeModal);
if ($("btnOpenScanGuide")) $("btnOpenScanGuide").addEventListener("click", openWelcomeModal);
if ($("btnCloseWelcome")) $("btnCloseWelcome").addEventListener("click", closeWelcomeModal);
if ($("btnStartStudio")) $("btnStartStudio").addEventListener("click", closeWelcomeModal);
if ($("welcomeModal")) {
  $("welcomeModal").addEventListener("click", (e) => {
    if (e.target === $("welcomeModal")) closeWelcomeModal();
  });
}
document.addEventListener("keydown", (e) => {
  if (e.key !== "Escape") return;
  if ($("webcamScannerModal")?.classList.contains("show")) {
    $("btnWcClose")?.click();
    return;
  }
  for (const id of ["slicingTipsModal", "conflictZipModal", "staleZipModal", "slicesModal", "welcomeModal"]) {
    const m = $(id);
    if (m?.classList.contains("show")) {
      m.classList.remove("show");
      return;
    }
  }
});

// Init
if ($("btnBootRetry")) {
  $("btnBootRetry").addEventListener("click", () => window.location.reload());
}

api.onInitProgress(({ stage, pct, state: st, mode }) => {
  const badge = $("engineBadge");
  if (badge) {
    if (st === "ready") {
      badge.textContent = mode === "flask" ? "● Local Python" : "● 100% In-Browser";
      badge.title = stage;
    } else if (mode === "browser") {
      badge.textContent = "100% In-Browser";
    }
  }

  const overlay = $("bootOverlay");
  if (overlay) {
    const clampedPct = Math.max(2, Math.min(100, Math.round(pct || 0)));
    if ($("bootStage")) $("bootStage").textContent = stage;
    if ($("bootPct")) $("bootPct").textContent = `${clampedPct}%`;
    // Map 0..100% smoothly from build plate (90% top) up to top of Steam Frame logo (8% top)
    const topPct = 90.0 - (clampedPct / 100.0) * 82.0;
    const hotBottomPct = Math.max(0.0, 100.0 - topPct - 2.6);
    if ($("bootPrintFill")) $("bootPrintFill").style.clipPath = `inset(${topPct.toFixed(2)}% 0 0 0)`;
    if ($("bootPrintHot")) {
      $("bootPrintHot").style.clipPath = `inset(${topPct.toFixed(2)}% 0 ${hotBottomPct.toFixed(2)}% 0)`;
      $("bootPrintHot").style.opacity = clampedPct >= 100 ? "0" : "1";
    }
    if ($("bootPrintGantry")) {
      $("bootPrintGantry").style.top = `${topPct.toFixed(2)}%`;
      $("bootPrintGantry").style.opacity = clampedPct >= 100 ? "0" : "1";
    }
    if ($("bootBadge")) {
      $("bootBadge").innerHTML = mode === "flask" ? "100%<br>LOCAL!" : "100%<br>IN-BROWSER!";
    }
    if (st === "ready") {
      overlay.classList.remove("error");
      overlay.classList.add("done");
    } else if (st === "error") {
      overlay.classList.add("error");
      if ($("btnBootRetry")) $("btnBootRetry").classList.remove("hidden");
    }
  }
});

// Responsive Mobile Support (<= 900px)
function isMobileViewport() {
  return window.matchMedia && window.matchMedia("(max-width: 900px)").matches;
}

let wasMobileViewport = isMobileViewport();

function setMobileView(mode) {
  const layout = $("appLayout");
  if (!layout) return;
  const next = (mode === "setup" || mode === "viewer") ? mode : "split";
  layout.dataset.mobileView = next;
  document.querySelectorAll("[data-mobile-mode]").forEach((btn) => {
    btn.classList.toggle("active", btn.getAttribute("data-mobile-mode") === next);
  });
  // Always start Split view with 3D Scene Layers collapsed so the compact preview stays unobstructed
  if (next === "split" && isMobileViewport() && $("layersPanel")) {
    $("layersPanel").classList.add("mobile-collapsed");
  }
  if (next !== "setup") {
    requestAnimationFrame(() => viewer.requestRender());
  }
}

document.querySelectorAll("[data-mobile-mode]").forEach((btn) => {
  btn.addEventListener("click", () => setMobileView(btn.getAttribute("data-mobile-mode")));
});
if ($("btnMobileGuide")) {
  $("btnMobileGuide").addEventListener("click", () => openWelcomeModal());
}
if ($("btnFitHeatmap")) {
  $("btnFitHeatmap").addEventListener("click", (e) => {
    e.stopPropagation();
    const btn = $("btnFitHeatmap");
    const next = !btn.classList.contains("active");
    btn.classList.toggle("active", next);
    viewer.setFitHeatmap(next);
  });
}
// Upload 3D Scan modal launch/close wiring
if ($("btnOpenUploadModal") && $("uploadScanModal")) {
  const upModal = $("uploadScanModal");
  const openUploadModal = () => {
    upModal.classList.remove("hidden");
    upModal.classList.add("show");
  };
  const closeUploadModal = () => {
    upModal.classList.remove("show");
    upModal.classList.add("hidden");
    setUploadInlineError("");
  };
  $("btnOpenUploadModal").addEventListener("click", openUploadModal);
  $("btnCloseUploadModal")?.addEventListener("click", closeUploadModal);
  upModal.addEventListener("click", (e) => {
    if (e.target === upModal) closeUploadModal();
  });
  window.addEventListener("keydown", (e) => {
    if (e.key === "Escape" && upModal.classList.contains("show")) closeUploadModal();
  });
}

// Brand logo interaction hook
// Visuals stay synced to the audio clip length (~6.0s); clicking the eye once more stops both immediately.
// Quick Snugness surface slider (offsets Overall & Temple snugness smoothly around the active material preset)
const quickSnugEl = $("quickSnugSlider");
if (quickSnugEl) {
  let baseSq = 0.0;
  let baseTempleSq = 0.0;
  const syncQuickSnugLabel = (v) => {
    const lbl = $("valQuickSnug");
    if (!lbl) return;
    if (Math.abs(v) < 0.05) lbl.textContent = "Normal";
    else lbl.textContent = v > 0 ? `Snugger (+${v.toFixed(2)} mm)` : `Looser (${v.toFixed(2)} mm)`;
  };
  quickSnugEl.addEventListener("pointerdown", () => {
    const curOff = Number(quickSnugEl.value) || 0;
    baseSq = (Number($("squeezeMm")?.value) || 0) - curOff;
    baseTempleSq = (Number($("templeSqueeze")?.value) || 0) - curOff;
  });
  quickSnugEl.addEventListener("input", () => {
    const off = Number(quickSnugEl.value) || 0;
    syncQuickSnugLabel(off);
    const sqEl = $("squeezeMm");
    const tsEl = $("templeSqueeze");
    if (sqEl) {
      const nextSq = Math.max(-1.0, Math.min(2.5, baseSq + off));
      sqEl.value = String(nextSq);
      if ($("valSqueeze")) $("valSqueeze").textContent = `${nextSq.toFixed(2)} mm`;
    }
    if (tsEl) {
      const nextTs = Math.max(0.0, Math.min(3.0, baseTempleSq + off));
      tsEl.value = String(nextTs);
      if ($("valTempleSq")) $("valTempleSq").textContent = `${nextTs.toFixed(2)} mm`;
    }
    scheduleLiveCushionPreview();
  });
  quickSnugEl.addEventListener("change", () => commitHistory("Adjust Snugness"));
  document.querySelectorAll(".preset-pill[data-mat-preset]").forEach((pBtn) => {
    pBtn.addEventListener("click", () => {
      quickSnugEl.value = "0";
      syncQuickSnugLabel(0);
    });
  });
}

// Advanced Gear Toggle for Shape Sliders + Face Position
$("btnTunerAdvancedGear")?.addEventListener("click", (ev) => {
  ev.stopPropagation();
  const panel = $("tunerAdvancedPanel");
  const btn = $("btnTunerAdvancedGear");
  if (!panel || !btn) return;
  const willShow = panel.classList.contains("hidden");
  panel.classList.toggle("hidden", !willShow);
  btn.classList.toggle("active", willShow);
  btn.setAttribute("aria-expanded", String(willShow));
});

// "Let me break it" toggle: unlocks wide experimental ranges on cushion & face position sliders
{
  const SLIDER_LIMITS = [
    ["squeezeMm", -1.0, 2.5, -6.0, 8.0],
    ["templeSqueeze", 0.0, 3.0, -4.0, 8.0],
    ["flareIn", 0.0, 2.5, -1.5, 6.0],
    ["flareOut", 0.0, 4.0, -2.0, 10.0],
    ["edgeRound", 1.5, 4.0, 0.5, 7.0],
    ["cushionTarget", 5.0, 14.0, 2.0, 28.0],
    ["eyeRelief", 6.0, 25.0, 2.0, 40.0],
    ["facePitch", -12.0, 12.0, -30.0, 30.0],
    ["shiftX", -10.0, 10.0, -25.0, 25.0],
    ["shiftY", -10.0, 10.0, -25.0, 25.0],
    ["shiftZ", -8.0, 8.0, -20.0, 20.0],
  ];
  let limitsUnlocked = false;
  $("btnLetMeBreakIt")?.addEventListener("click", () => {
    limitsUnlocked = !limitsUnlocked;
    const btn = $("btnLetMeBreakIt");
    if (btn) {
      btn.classList.toggle("is-unlocked", limitsUnlocked);
      btn.setAttribute("aria-pressed", String(limitsUnlocked));
      btn.textContent = limitsUnlocked ? "Restore limits" : "Let me break it";
      btn.title = limitsUnlocked
        ? "Wide experimental slider ranges unlocked! Click to restore safe defaults."
        : "Unlock wide experimental ranges on all cushion and face position sliders";
    }
    for (const [id, safeMin, safeMax, wildMin, wildMax] of SLIDER_LIMITS) {
      const inp = $(id);
      if (!inp) continue;
      const nextMin = limitsUnlocked ? wildMin : safeMin;
      const nextMax = limitsUnlocked ? wildMax : safeMax;
      inp.min = String(nextMin);
      inp.max = String(nextMax);
      const cur = Number(inp.value);
      if (Number.isFinite(cur) && (cur < nextMin || cur > nextMax)) {
        inp.value = String(Math.max(nextMin, Math.min(nextMax, cur)));
        inp.dispatchEvent(new Event("input", { bubbles: true }));
      }
    }
  });
}

// Egg Hunter Registry (unlocks bottom-right 🥚 menu on first discovery, zero hints for unfound eggs!)
const EGG_CATALOG = [
  { id: "rainbow", label: "Rainbow Party", kind: "action" },
  { id: "third_eye_glow", label: "Third Eye Glow", kind: "toggle" },
  { id: "helicopter", label: "Iso-Fast Helicopter", kind: "action" },
  { id: "midas", label: "Midas Touch", kind: "toggle" },
  { id: "lock_guides", label: "Halloween Costumes", kind: "toggle" },
  { id: "christmas", label: "Christmas Lights", kind: "action" },
];
const EGG_STORAGE_KEY = "tevrs_found_eggs_v1";
const eggActions = new Map();
const eggStateGetters = new Map();
const foundEggs = new Set();
try {
  const saved = JSON.parse(localStorage.getItem(EGG_STORAGE_KEY) || "[]");
  if (Array.isArray(saved)) saved.forEach((id) => {
    if (EGG_CATALOG.some((e) => e.id === id)) foundEggs.add(id);
  });
} catch (_) {}

function renderEggHunterUI() {
  const btn = $("btnEggHunter");
  const countEl = $("eggHunterCount");
  const listEl = $("eggHunterList");
  if (btn) {
    btn.classList.toggle("hidden", foundEggs.size === 0);
    btn.classList.toggle("is-all-found", foundEggs.size >= EGG_CATALOG.length);
  }
  $("btnEggHunterReset")?.classList.toggle("hidden", foundEggs.size < EGG_CATALOG.length);
  if (countEl) countEl.textContent = `${foundEggs.size} / ${EGG_CATALOG.length}`;
  if (!listEl) return;
  listEl.innerHTML = "";
  for (const egg of EGG_CATALOG) {
    const unlocked = foundEggs.has(egg.id);
    const row = document.createElement("div");
    row.className = `egg-hunter-row${unlocked ? "" : " is-locked"}`;
    const nameSpan = document.createElement("span");
    nameSpan.className = "egg-hunter-name";
    nameSpan.textContent = unlocked ? egg.label : "???";
    row.appendChild(nameSpan);
    if (unlocked) {
      const playBtn = document.createElement("button");
      playBtn.type = "button";
      const isOn = eggStateGetters.has(egg.id) ? !!eggStateGetters.get(egg.id)() : false;
      playBtn.className = `egg-hunter-play${isOn ? " is-on" : ""}`;
      playBtn.textContent = egg.kind === "toggle" ? (isOn ? "On" : "Off") : (isOn ? "Stop" : "Play");
      playBtn.addEventListener("click", (ev) => {
        ev.stopPropagation();
        const fn = eggActions.get(egg.id);
        if (fn) fn();
        renderEggHunterUI();
      });
      row.appendChild(playBtn);
    }
    listEl.appendChild(row);
  }
}

function recordEggFound(id) {
  if (!EGG_CATALOG.some((e) => e.id === id)) return;
  const isNew = !foundEggs.has(id);
  foundEggs.add(id);
  if (isNew) {
    try { localStorage.setItem(EGG_STORAGE_KEY, JSON.stringify([...foundEggs])); } catch (_) {}
  }
  renderEggHunterUI();
  if (isNew) {
    const btn = $("btnEggHunter");
    if (btn) {
      btn.classList.remove("is-egg-blink");
      void btn.offsetWidth;
      btn.classList.add("is-egg-blink");
      setTimeout(() => btn.classList.remove("is-egg-blink"), 760);
    }
  }
}

// Seasonal theme controller
{
  let xmasActive = false;
  let xmasTimer = null;
  let xmasAudioCtx = null;
  const stopChristmasLights = () => {
    if (xmasTimer) { clearTimeout(xmasTimer); xmasTimer = null; }
    if (xmasAudioCtx) {
      try { xmasAudioCtx.close(); } catch (_) {}
      xmasAudioCtx = null;
    }
    xmasActive = false;
    document.body.classList.remove("is-christmas-lights");
    const floatingTree = $("xmasCornerTree");
    if (floatingTree) floatingTree.remove();
    const snowLayer = $("xmasSnowLayer");
    if (snowLayer) snowLayer.remove();
    renderEggHunterUI();
  };
  const playJingleBells10s = () => {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (xmasAudioCtx) { try { xmasAudioCtx.close(); } catch (_) {} }
      xmasAudioCtx = new Ctx();
      const ctx = xmasAudioCtx;
      const scheduleMelody = () => {
        if (xmasAudioCtx !== ctx || !xmasActive) return;
        const master = ctx.createGain();
        master.gain.value = 0.24;
        master.connect(ctx.destination);
        const F = { C5: 523.25, D5: 587.33, E5: 659.25, F5: 698.46, G5: 783.99, A5: 880.0 };
        const beat = 0.24;
        const seq = [
          ["E5", 1], ["E5", 1], ["E5", 2],
          ["E5", 1], ["E5", 1], ["E5", 2],
          ["E5", 1], ["G5", 1], ["C5", 1.5], ["D5", 0.5], ["E5", 4],
          ["F5", 1], ["F5", 1], ["F5", 1.5], ["F5", 0.5],
          ["F5", 1], ["E5", 1], ["E5", 1], ["E5", 0.5], ["E5", 0.5],
          ["E5", 1], ["D5", 1], ["D5", 1], ["E5", 1], ["D5", 2], ["G5", 2],
          ["E5", 1], ["E5", 1], ["E5", 2],
          ["E5", 1], ["G5", 1], ["C5", 1.5], ["D5", 0.5], ["E5", 4],
        ];
        let t = ctx.currentTime + 0.04;
        for (const [note, beats] of seq) {
          const dur = beats * beat;
          const osc = ctx.createOscillator();
          const overtone = ctx.createOscillator();
          const g = ctx.createGain();
          osc.type = "triangle";
          overtone.type = "sine";
          osc.frequency.setValueAtTime(F[note], t);
          overtone.frequency.setValueAtTime(F[note] * 2, t);
          g.gain.setValueAtTime(0.001, t);
          g.gain.linearRampToValueAtTime(0.55, t + 0.015);
          g.gain.exponentialRampToValueAtTime(0.001, t + Math.min(dur * 0.95, 0.85));
          const g2 = ctx.createGain();
          g2.gain.value = 0.22;
          osc.connect(g).connect(master);
          overtone.connect(g2).connect(g);
          osc.start(t);
          overtone.start(t);
          osc.stop(t + dur);
          overtone.stop(t + dur);
          t += dur;
        }
      };
      if (ctx.state === "suspended") {
        ctx.resume().then(scheduleMelody).catch(scheduleMelody);
      } else {
        scheduleMelody();
      }
    } catch (_) {}
  };
  const triggerChristmasLights = (forceStart = false) => {
    if (xmasActive && !forceStart) {
      stopChristmasLights();
      return;
    }
    if (xmasActive && forceStart) {
      stopChristmasLights();
    }
    recordEggFound("christmas");
    xmasActive = true;
    document.body.classList.add("is-christmas-lights");
    // Keep sparkling 🎄 visible in bottom-left for the full 10s even after modal closes
    if (!$("xmasCornerTree")) {
      const sp = document.createElement("span");
      sp.id = "xmasCornerTree";
      sp.className = "wc-ring-xmas-tree";
      sp.textContent = "🎄";
      document.body.appendChild(sp);
    }
    // Lightweight GPU-composited CSS snowfall (zero JS loop, auto-removed after 10.5s)
    if (!$("xmasSnowLayer")) {
      const snow = document.createElement("div");
      snow.id = "xmasSnowLayer";
      snow.className = "xmas-snow-layer";
      snow.setAttribute("aria-hidden", "true");
      const count = 38;
      for (let i = 0; i < count; i++) {
        const flake = document.createElement("span");
        flake.className = "xmas-snowflake";
        const size = (4 + Math.random() * 6).toFixed(1);
        const drift = ((Math.random() - 0.5) * 90).toFixed(1);
        flake.style.left = `${(Math.random() * 100).toFixed(2)}%`;
        flake.style.width = `${size}px`;
        flake.style.height = `${size}px`;
        flake.style.opacity = (0.45 + Math.random() * 0.48).toFixed(2);
        flake.style.setProperty("--snow-drift", `${drift}px`);
        flake.style.animationDuration = `${(3.2 + Math.random() * 3.4).toFixed(2)}s`;
        flake.style.animationDelay = `${(-Math.random() * 3.0).toFixed(2)}s`;
        snow.appendChild(flake);
      }
      document.body.appendChild(snow);
    }
    playJingleBells10s();
    if (xmasTimer) clearTimeout(xmasTimer);
    xmasTimer = setTimeout(stopChristmasLights, 10500);
    renderEggHunterUI();
  };
  eggActions.set("christmas", () => triggerChristmasLights(false));
  eggStateGetters.set("christmas", () => xmasActive);
  window.__tevrsTriggerChristmas = () => triggerChristmasLights(true);
}

window.__tevrsEggHunter = {
  recordFound: recordEggFound,
  register: (id, actionFn, isOnFn) => {
    if (actionFn) eggActions.set(id, actionFn);
    if (isOnFn) eggStateGetters.set(id, isOnFn);
    renderEggHunterUI();
  },
  refresh: renderEggHunterUI,
};

$("btnEggHunter")?.addEventListener("click", (ev) => {
  ev.stopPropagation();
  const panel = $("eggHunterPanel");
  if (!panel) return;
  const willShow = panel.classList.contains("hidden");
  panel.classList.toggle("hidden", !willShow);
  if (willShow) renderEggHunterUI();
});
$("btnEggHunterReset")?.addEventListener("click", (ev) => {
  ev.stopPropagation();
  foundEggs.clear();
  try { localStorage.removeItem(EGG_STORAGE_KEY); } catch (_) {}
  $("eggHunterPanel")?.classList.add("hidden");
  renderEggHunterUI();
});
document.addEventListener("click", (ev) => {
  const panel = $("eggHunterPanel");
  const btn = $("btnEggHunter");
  if (panel && !panel.classList.contains("hidden") && !panel.contains(ev.target) && ev.target !== btn) {
    panel.classList.add("hidden");
  }
});
renderEggHunterUI();

if ($("brandEyeLogo")) {
  const eyeLogo = $("brandEyeLogo");
  const vpWrap = document.querySelector(".viewport-wrap");
  let eyeClickTimes = [];
  let rainbowActive = false;
  let rainbowTimer = null;
  let rainbowAudioCtx = null;
  const stopRainbow = () => {
    if (rainbowTimer) {
      clearTimeout(rainbowTimer);
      rainbowTimer = null;
    }
    if (rainbowAudioCtx) {
      try { rainbowAudioCtx.close(); } catch (_) {}
      rainbowAudioCtx = null;
    }
    rainbowActive = false;
    eyeClickTimes = [];
    viewer.setRainbowNormal(false);
    viewer.setShadingMode(0);
    eyeLogo.classList.remove("is-rainbow");
    vpWrap?.classList.remove("is-rainbow");
    document.body.classList.remove("is-rainbow-party");
    renderEggHunterUI();
  };
  const playOriginalRainbowSynth = () => {
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (rainbowAudioCtx) { try { rainbowAudioCtx.close(); } catch (_) {} }
      rainbowAudioCtx = new Ctx();
      const ctx = rainbowAudioCtx;
      const startSynth = () => {
        if (rainbowAudioCtx !== ctx || !rainbowActive) return;
        const master = ctx.createGain();
        master.gain.value = 0.18;
        master.connect(ctx.destination);
        // Original sparkling Lydian synth arpeggio (100% procedural Web Audio, zero copyrighted samples)
        const arp = [
          261.63, 329.63, 392.0, 493.88, 587.33, 739.99, 783.99, 987.77,
          587.33, 739.99, 880.0, 1046.5, 880.0, 739.99, 659.25, 523.25,
          293.66, 369.99, 440.0, 554.37, 659.25, 880.0, 987.77, 1174.66,
          783.99, 987.77, 1174.66, 1318.51, 1174.66, 987.77, 880.0, 783.99,
          523.25, 659.25, 783.99, 1046.5, 1318.51, 1567.98, 1318.51, 1046.5,
        ];
        const step = 0.145;
        let t = ctx.currentTime + 0.03;
        for (let i = 0; i < arp.length; i++) {
          const osc = ctx.createOscillator();
          const g = ctx.createGain();
          osc.type = i % 2 === 0 ? "triangle" : "square";
          osc.frequency.setValueAtTime(arp[i], t);
          g.gain.setValueAtTime(0.001, t);
          g.gain.linearRampToValueAtTime(osc.type === "square" ? 0.22 : 0.45, t + 0.012);
          g.gain.exponentialRampToValueAtTime(0.001, t + step * 0.92);
          osc.connect(g).connect(master);
          osc.start(t);
          osc.stop(t + step);
          t += step;
        }
      };
      if (ctx.state === "suspended") {
        ctx.resume().then(startSynth).catch(startSynth);
      } else {
        startSynth();
      }
    } catch (_) {}
  };
  const triggerRainbow = () => {
    if (rainbowActive) {
      stopRainbow();
      return;
    }
    recordEggFound("rainbow");
    eyeClickTimes = [];
    rainbowActive = true;
    eyeLogo.classList.add("is-rainbow");
    vpWrap?.classList.add("is-rainbow");
    document.body.classList.add("is-rainbow-party");
    viewer.setRainbowNormal(true);
    if (rainbowTimer) clearTimeout(rainbowTimer);
    playOriginalRainbowSynth();
    rainbowTimer = setTimeout(stopRainbow, 6000);
    renderEggHunterUI();
  };
  eggActions.set("rainbow", triggerRainbow);
  eggStateGetters.set("rainbow", () => rainbowActive);
  eyeLogo.addEventListener("click", (e) => {
    e.stopPropagation();
    if (rainbowActive) return;
    const now = performance.now();
    eyeClickTimes = eyeClickTimes.filter((t) => now - t < 1800);
    eyeClickTimes.push(now);
    if (eyeClickTimes.length >= 3) {
      triggerRainbow();
    }
  });
}

// Info modal brand highlight hook
const infoBrandMarkEl = $("infoBrandMark");
if (infoBrandMarkEl) {
  let infoClickTimes = [];
  let thirdEyeGlowActive = false;
  let glowObserver = null;
  const wrapThirdEyeTextNodes = (root) => {
    if (!root) return;
    const walker = document.createTreeWalker(root, NodeFilter.SHOW_TEXT);
    const toWrap = [];
    let node;
    while ((node = walker.nextNode())) {
      const parent = node.parentElement;
      if (!parent) continue;
      const tag = parent.tagName;
      if (tag === "SCRIPT" || tag === "STYLE" || tag === "TEXTAREA" || tag === "INPUT" || tag === "TITLE") continue;
      if (parent.classList.contains("third-eye-glow-span") || parent.id === "infoBrandMark") continue;
      if (/third eye/i.test(node.nodeValue || "")) toWrap.push(node);
    }
    for (const tn of toWrap) {
      const text = tn.nodeValue;
      const frag = document.createDocumentFragment();
      let lastIdx = 0;
      const re = /third eye/gi;
      let m;
      while ((m = re.exec(text)) !== null) {
        if (m.index > lastIdx) frag.appendChild(document.createTextNode(text.slice(lastIdx, m.index)));
        const sp = document.createElement("span");
        sp.className = "third-eye-glow-span";
        sp.textContent = m[0];
        frag.appendChild(sp);
        lastIdx = m.index + m[0].length;
      }
      if (lastIdx < text.length) frag.appendChild(document.createTextNode(text.slice(lastIdx)));
      tn.parentNode?.replaceChild(frag, tn);
    }
  };
  const toggleThirdEyeGlow = () => {
    thirdEyeGlowActive = !thirdEyeGlowActive;
    document.body.classList.toggle("is-third-eye-glow", thirdEyeGlowActive);
    infoBrandMarkEl.classList.toggle("is-mark-active", thirdEyeGlowActive);
    if (thirdEyeGlowActive) {
      recordEggFound("third_eye_glow");
      wrapThirdEyeTextNodes(document.body);
      if (!glowObserver) {
        glowObserver = new MutationObserver((muts) => {
          if (!thirdEyeGlowActive) return;
          for (const mu of muts) {
            if (mu.type === "characterData" && mu.target?.parentElement) {
              wrapThirdEyeTextNodes(mu.target.parentElement);
            }
            for (const added of mu.addedNodes) {
              if (added.nodeType === 1) wrapThirdEyeTextNodes(added);
              else if (added.nodeType === 3 && added.parentElement) wrapThirdEyeTextNodes(added.parentElement);
            }
          }
        });
        glowObserver.observe(document.body, { childList: true, subtree: true, characterData: true });
      }
    }
    renderEggHunterUI();
  };
  eggActions.set("third_eye_glow", toggleThirdEyeGlow);
  eggStateGetters.set("third_eye_glow", () => thirdEyeGlowActive);
  infoBrandMarkEl.addEventListener("click", (e) => {
    e.stopPropagation();
    if (thirdEyeGlowActive) return;
    const now = performance.now();
    infoClickTimes = infoClickTimes.filter((t) => now - t < 1800);
    infoClickTimes.push(now);
    if (infoClickTimes.length >= 3) {
      infoClickTimes = [];
      toggleThirdEyeGlow();
    }
  });
}

// Camera view hold interaction
const isoRipcordBtn = document.querySelector('.cam-pad-center[data-cam="iso"]');
if (isoRipcordBtn) {
  let holdTimer = null;
  let isGrabbed = false;
  let originX = 0, originY = 0;
  let curDx = 0, curDy = 0;
  let lastTickDist = 0;
  let pullCount = 0;
  let pullResetTimer = null;
  let ripcordStartYaw = null;
  let ripcordStartTargetY = null;
  let engineRunning = false;
  let engineStopTimer = null;
  let engineRumbleTimer = null;
  let cordSvg = null, cordLine = null, cordSocket = null, cordHandleG = null;
  let audioCtx = null;
  let engineNodes = null;

  const ensureAudio = () => {
    const Ctx = window.AudioContext || window.webkitAudioContext;
    if (!Ctx) return null;
    if (!audioCtx) audioCtx = new Ctx();
    if (audioCtx.state === "suspended") audioCtx.resume().catch(() => {});
    return audioCtx;
  };

  const playRatchetTick = () => {
    const ctx = ensureAudio();
    if (!ctx) return;
    const now = ctx.currentTime;
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.type = "triangle";
    osc.frequency.setValueAtTime(520 + Math.random() * 140, now);
    osc.frequency.exponentialRampToValueAtTime(160, now + 0.022);
    gain.gain.setValueAtTime(0.04, now);
    gain.gain.exponentialRampToValueAtTime(0.001, now + 0.025);
    osc.connect(gain).connect(ctx.destination);
    osc.start(now);
    osc.stop(now + 0.028);
  };

  const makeOverdriveCurve = (drive = 22) => {
    const n = 256;
    const curve = new Float32Array(n);
    for (let i = 0; i < n; i++) {
      const x = (i * 2) / n - 1;
      curve[i] = Math.tanh(x * drive);
    }
    return curve;
  };

  const playRipcordSputter = (attempt) => {
    const ctx = ensureAudio();
    if (!ctx) return;
    const now = ctx.currentTime;
    // Snappy nylon recoil zip burst
    const zipDur = attempt === 1 ? 0.22 : 0.27;
    const buf = ctx.createBuffer(1, Math.floor(ctx.sampleRate * zipDur), ctx.sampleRate);
    const data = buf.getChannelData(0);
    for (let i = 0; i < data.length; i++) {
      data[i] = (Math.random() * 2 - 1) * (1 - i / data.length);
    }
    const noise = ctx.createBufferSource();
    noise.buffer = buf;
    const bp = ctx.createBiquadFilter();
    bp.type = "bandpass";
    bp.frequency.setValueAtTime(attempt === 1 ? 1500 : 1950, now);
    bp.frequency.exponentialRampToValueAtTime(380, now + zipDur);
    bp.Q.value = 3.0;
    const ng = ctx.createGain();
    ng.gain.setValueAtTime(attempt === 1 ? 0.10 : 0.13, now);
    ng.gain.exponentialRampToValueAtTime(0.001, now + zipDur);
    noise.connect(bp).connect(ng).connect(ctx.destination);
    noise.start(now);

    // Aggressive 2-stroke cylinder chugs with overdrive + exhaust pop (bigger ramp on pull 2!)
    const chugs = attempt === 1 ? 3 : 6;
    const shaper = ctx.createWaveShaper();
    shaper.curve = makeOverdriveCurve(attempt === 1 ? 14 : 26);
    const flt = ctx.createBiquadFilter();
    flt.type = "lowpass";
    flt.frequency.value = attempt === 1 ? 480 : 820;
    flt.Q.value = 2.6;
    const outGain = ctx.createGain();
    outGain.gain.value = 0.55;
    shaper.connect(flt).connect(outGain).connect(ctx.destination);

    let t = now + 0.06;
    for (let c = 0; c < chugs; c++) {
      const osc = ctx.createOscillator();
      const g = ctx.createGain();
      osc.type = "sawtooth";
      const baseHz = attempt === 1
        ? (50 + c * 4)
        : (56 + c * 9.5);
      const dur = attempt === 1 ? 0.095 : Math.max(0.055, 0.092 - c * 0.006);
      osc.frequency.setValueAtTime(baseHz, t);
      osc.frequency.exponentialRampToValueAtTime(Math.max(24, baseHz * (attempt === 1 ? 0.48 : 0.62)), t + dur);
      g.gain.setValueAtTime(0.001, t);
      g.gain.linearRampToValueAtTime(attempt === 1 ? 0.22 : 0.28, t + 0.012);
      g.gain.exponentialRampToValueAtTime(0.001, t + dur);
      osc.connect(g).connect(shaper);
      osc.start(t);
      osc.stop(t + dur + 0.01);
      t += attempt === 1 ? (0.115 + c * 0.02) : (0.092 - c * 0.004 + (c >= 4 ? 0.04 : 0));
    }
  };

  const stopLawnmowerEngine = (withShutdownSound = true) => {
    if (engineStopTimer) { clearTimeout(engineStopTimer); engineStopTimer = null; }
    if (engineRumbleTimer) { clearTimeout(engineRumbleTimer); engineRumbleTimer = null; }
    engineRunning = false;
    isoRipcordBtn.classList.remove("is-engine-running");
    isoRipcordBtn.textContent = "Iso";
    viewer.endHelicopterFlight();
    viewer.setSpinTarget(0, withShutdownSound ? ripcordStartYaw : null);
    if (withShutdownSound) {
      ripcordStartYaw = null;
      ripcordStartTargetY = null;
    }
    if (engineNodes) {
      const { ctx, osc1, osc2, subOsc, lfo, noiseSrc, master } = engineNodes;
      const now = ctx.currentTime;
      try {
        if (withShutdownSound) {
          osc1.frequency.cancelScheduledValues(now);
          osc2.frequency.cancelScheduledValues(now);
          subOsc.frequency.cancelScheduledValues(now);
          osc1.frequency.setValueAtTime(osc1.frequency.value, now);
          osc1.frequency.exponentialRampToValueAtTime(19, now + 0.72);
          osc2.frequency.setValueAtTime(osc2.frequency.value, now);
          osc2.frequency.exponentialRampToValueAtTime(38, now + 0.72);
          subOsc.frequency.setValueAtTime(subOsc.frequency.value, now);
          subOsc.frequency.exponentialRampToValueAtTime(15, now + 0.72);
          lfo.frequency.cancelScheduledValues(now);
          lfo.frequency.setValueAtTime(lfo.frequency.value, now);
          lfo.frequency.exponentialRampToValueAtTime(7, now + 0.72);
          master.gain.cancelScheduledValues(now);
          master.gain.setValueAtTime(master.gain.value, now);
          master.gain.exponentialRampToValueAtTime(0.0008, now + 0.76);
          osc1.stop(now + 0.78);
          osc2.stop(now + 0.78);
          subOsc.stop(now + 0.78);
          lfo.stop(now + 0.78);
          noiseSrc.stop(now + 0.78);
        } else {
          osc1.stop(now);
          osc2.stop(now);
          subOsc.stop(now);
          lfo.stop(now);
          noiseSrc.stop(now);
        }
      } catch (_) {}
      engineNodes = null;
    }
  };

  const startLawnmowerEngine = () => {
    stopLawnmowerEngine(false);
    engineRunning = true;
    isoRipcordBtn.classList.add("is-engine-running");
    isoRipcordBtn.textContent = "Fast";
    viewer.kickSpin(4.5);
    viewer.setSpinTarget(11.5);
    viewer.startHelicopterFlight(ripcordStartTargetY, ripcordStartYaw);

    const ctx = ensureAudio();
    if (ctx) {
      const now = ctx.currentTime;
      // Gritty 2-stroke lawnmower roar: sawtooth + square + sub-thump + exhaust crackle through overdrive!
      const osc1 = ctx.createOscillator();
      const osc2 = ctx.createOscillator();
      const subOsc = ctx.createOscillator();
      const lfo = ctx.createOscillator();
      const lfoGain = ctx.createGain();
      const shaper = ctx.createWaveShaper();
      const filt = ctx.createBiquadFilter();
      const master = ctx.createGain();

      // Looped exhaust crackle noise
      const nBuf = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
      const nData = nBuf.getChannelData(0);
      for (let i = 0; i < nData.length; i++) nData[i] = Math.random() * 2 - 1;
      const noiseSrc = ctx.createBufferSource();
      noiseSrc.buffer = nBuf;
      noiseSrc.loop = true;
      const noiseBp = ctx.createBiquadFilter();
      noiseBp.type = "bandpass";
      noiseBp.frequency.setValueAtTime(650, now);
      noiseBp.frequency.linearRampToValueAtTime(1450, now + 0.9);
      noiseBp.Q.value = 1.6;
      const noiseGain = ctx.createGain();
      noiseGain.gain.value = 0.22;

      shaper.curve = makeOverdriveCurve(28);
      osc1.type = "sawtooth";
      osc2.type = "square";
      subOsc.type = "triangle";

      // Hard ignition ramp -> full-throttle high-RPM scream -> slight mid-spin rev!
      osc1.frequency.setValueAtTime(42, now);
      osc1.frequency.exponentialRampToValueAtTime(118, now + 0.85);
      osc1.frequency.linearRampToValueAtTime(104, now + 1.6);
      osc1.frequency.linearRampToValueAtTime(126, now + 3.4);
      osc1.frequency.linearRampToValueAtTime(108, now + 5.2);

      osc2.frequency.setValueAtTime(84, now);
      osc2.frequency.exponentialRampToValueAtTime(236, now + 0.85);
      osc2.frequency.linearRampToValueAtTime(208, now + 1.6);
      osc2.frequency.linearRampToValueAtTime(252, now + 3.4);
      osc2.frequency.linearRampToValueAtTime(216, now + 5.2);

      subOsc.frequency.setValueAtTime(28, now);
      subOsc.frequency.exponentialRampToValueAtTime(59, now + 0.85);
      subOsc.frequency.linearRampToValueAtTime(54, now + 1.6);

      lfo.type = "sawtooth";
      lfo.frequency.setValueAtTime(18, now);
      lfo.frequency.exponentialRampToValueAtTime(42, now + 0.85);
      lfo.frequency.linearRampToValueAtTime(36, now + 1.6);
      lfoGain.gain.value = 0.046;

      filt.type = "lowpass";
      filt.frequency.setValueAtTime(520, now);
      filt.frequency.exponentialRampToValueAtTime(1650, now + 0.85);
      filt.frequency.linearRampToValueAtTime(1350, now + 1.6);
      filt.Q.value = 2.8;

      master.gain.setValueAtTime(0.001, now);
      master.gain.linearRampToValueAtTime(0.10, now + 0.08);
      master.gain.linearRampToValueAtTime(0.12, now + 2.0);
      master.gain.linearRampToValueAtTime(0.11, now + 3.4);

      const fadeOut = ctx.createGain();
      fadeOut.gain.setValueAtTime(1.0, now);
      fadeOut.gain.setValueAtTime(1.0, now + 3.6);
      fadeOut.gain.linearRampToValueAtTime(0.28, now + 5.4);
      fadeOut.gain.exponentialRampToValueAtTime(0.0008, now + 6.75);

      const osc2Gain = ctx.createGain();
      osc2Gain.gain.value = 0.45;
      const subGain = ctx.createGain();
      subGain.gain.value = 0.55;

      osc1.connect(shaper);
      osc2.connect(osc2Gain).connect(shaper);
      subOsc.connect(subGain).connect(shaper);
      noiseSrc.connect(noiseBp).connect(noiseGain).connect(shaper);
      shaper.connect(filt).connect(master).connect(fadeOut).connect(ctx.destination);
      lfo.connect(lfoGain).connect(master.gain);

      osc1.start(now);
      osc2.start(now);
      subOsc.start(now);
      lfo.start(now);
      noiseSrc.start(now);

      osc1.stop(now + 6.85);
      osc2.stop(now + 6.85);
      subOsc.stop(now + 6.85);
      lfo.stop(now + 6.85);
      noiseSrc.stop(now + 6.85);
      engineNodes = { ctx, osc1, osc2, subOsc, lfo, noiseSrc, master: fadeOut };
    }
    // Stop rumble once offscreen; release engineRunning lock after the quiet pause + pop-in return
    engineRumbleTimer = setTimeout(() => {
      engineRumbleTimer = null;
      isoRipcordBtn.classList.remove("is-engine-running");
      isoRipcordBtn.textContent = "Iso";
    }, 5600);
    engineStopTimer = setTimeout(() => {
      engineRunning = false;
      engineNodes = null;
      ripcordStartYaw = null;
      ripcordStartTargetY = null;
      engineStopTimer = null;
    }, 9050);
  };

  const ensureCordOverlay = () => {
    if (cordSvg) return;
    const ns = "http://www.w3.org/2000/svg";
    cordSvg = document.createElementNS(ns, "svg");
    cordSvg.setAttribute("class", "ripcord-overlay-svg");

    const defs = document.createElementNS(ns, "defs");
    const filt = document.createElementNS(ns, "filter");
    filt.setAttribute("id", "ripcordGlow");
    filt.setAttribute("x", "-40%");
    filt.setAttribute("y", "-40%");
    filt.setAttribute("width", "180%");
    filt.setAttribute("height", "180%");
    const feDrop = document.createElementNS(ns, "feDropShadow");
    feDrop.setAttribute("dx", "0");
    feDrop.setAttribute("dy", "0");
    feDrop.setAttribute("stdDeviation", "4");
    feDrop.setAttribute("flood-color", "#f59e0b");
    feDrop.setAttribute("flood-opacity", "0.7");
    filt.appendChild(feDrop);
    defs.appendChild(filt);
    cordSvg.appendChild(defs);

    cordSocket = document.createElementNS(ns, "circle");
    cordSocket.setAttribute("r", "5");
    cordSocket.setAttribute("fill", "#0b1520");
    cordSocket.setAttribute("stroke", "#f59e0b");
    cordSocket.setAttribute("stroke-width", "2");

    cordLine = document.createElementNS(ns, "line");
    cordLine.setAttribute("stroke", "#f59e0b");
    cordLine.setAttribute("stroke-width", "3");
    cordLine.setAttribute("stroke-dasharray", "6 3");
    cordLine.setAttribute("stroke-linecap", "round");

    // Top-layer floating Iso circle handle (never clipped by #layersPanel!)
    cordHandleG = document.createElementNS(ns, "g");
    cordHandleG.setAttribute("filter", "url(#ripcordGlow)");
    const handleCircle = document.createElementNS(ns, "circle");
    handleCircle.setAttribute("r", "20");
    handleCircle.setAttribute("fill", "#342010");
    handleCircle.setAttribute("stroke", "#f59e0b");
    handleCircle.setAttribute("stroke-width", "2");
    const handleText = document.createElementNS(ns, "text");
    handleText.setAttribute("text-anchor", "middle");
    handleText.setAttribute("dominant-baseline", "central");
    handleText.setAttribute("fill", "#fde68a");
    handleText.setAttribute("font-size", "11.5");
    handleText.setAttribute("font-weight", "700");
    handleText.setAttribute("font-family", "inherit");
    handleText.textContent = "Fast";
    cordHandleG.appendChild(handleCircle);
    cordHandleG.appendChild(handleText);

    cordSvg.appendChild(cordLine);
    cordSvg.appendChild(cordSocket);
    cordSvg.appendChild(cordHandleG);
    document.body.appendChild(cordSvg);
  };

  const removeCordOverlay = () => {
    if (cordSvg) {
      cordSvg.remove();
      cordSvg = null;
      cordLine = null;
      cordSocket = null;
      cordHandleG = null;
    }
  };

  const updateCordVisual = (dx, dy) => {
    curDx = dx;
    curDy = dy;
    const hx = originX + dx;
    const hy = originY + dy;
    if (cordLine && cordSocket && cordHandleG) {
      cordSocket.setAttribute("cx", String(originX));
      cordSocket.setAttribute("cy", String(originY));
      cordLine.setAttribute("x1", String(originX));
      cordLine.setAttribute("y1", String(originY));
      cordLine.setAttribute("x2", String(hx));
      cordLine.setAttribute("y2", String(hy));
      cordHandleG.setAttribute("transform", `translate(${hx.toFixed(1)}, ${hy.toFixed(1)})`);
    }
  };

  const cancelHold = () => {
    if (holdTimer) { clearTimeout(holdTimer); holdTimer = null; }
    isoRipcordBtn.classList.remove("is-cord-charging");
  };

  let pullCooldownUntil = 0;
  let lastPtrX = 0;
  let lastPtrY = 0;

  const onCordWindowMove = (e) => {
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;
    if (!isGrabbed) {
      // Cancel hold charge if user drags off the button before hold completes
      if (holdTimer && Math.hypot(e.clientX - originX, e.clientY - originY) > 28) {
        cancelHold();
        window.removeEventListener("pointermove", onCordWindowMove);
        window.removeEventListener("pointerup", finishPull);
        window.removeEventListener("pointercancel", finishPull);
      }
      return;
    }
    const dx = Math.max(-320, Math.min(320, e.clientX - originX));
    const dy = Math.max(-320, Math.min(320, e.clientY - originY));
    updateCordVisual(dx, dy);
    const dist = Math.hypot(dx, dy);
    if (Math.abs(dist - lastTickDist) >= 26) {
      lastTickDist = dist;
      playRatchetTick();
    }
  };

  isoRipcordBtn.addEventListener("pointerdown", (e) => {
    if (e.button !== 0 && e.pointerType === "mouse") return;
    if (engineRunning) {
      stopLawnmowerEngine(true);
      isoRipcordBtn.dataset.ripcordSuppress = "1";
      return;
    }
    if (performance.now() < pullCooldownUntil) {
      isoRipcordBtn.dataset.ripcordSuppress = "1";
      return;
    }
    cancelHold();
    const rect = isoRipcordBtn.getBoundingClientRect();
    originX = rect.left + rect.width / 2;
    originY = rect.top + rect.height / 2;
    lastPtrX = e.clientX;
    lastPtrY = e.clientY;
    curDx = 0;
    curDy = 0;
    lastTickDist = 0;
    isoRipcordBtn.classList.add("is-cord-charging");
    window.addEventListener("pointermove", onCordWindowMove);
    window.addEventListener("pointerup", finishPull);
    window.addEventListener("pointercancel", finishPull);
    holdTimer = setTimeout(() => {
      holdTimer = null;
      isGrabbed = true;
      isoRipcordBtn.dataset.ripcordSuppress = "1";
      isoRipcordBtn.classList.remove("is-cord-charging", "is-cord-recoil");
      isoRipcordBtn.classList.add("is-cord-grabbed");
      ensureCordOverlay();
      updateCordVisual(lastPtrX - originX, lastPtrY - originY);
      playRatchetTick();
    }, 950);
  });

  const finishPull = () => {
    window.removeEventListener("pointermove", onCordWindowMove);
    window.removeEventListener("pointerup", finishPull);
    window.removeEventListener("pointercancel", finishPull);
    cancelHold();
    if (!isGrabbed) return;
    isGrabbed = false;
    const pullDist = Math.hypot(curDx, curDy);
    removeCordOverlay();
    isoRipcordBtn.classList.remove("is-cord-grabbed");
    isoRipcordBtn.classList.add("is-cord-recoil");
    isoRipcordBtn.style.transform = "";
    setTimeout(() => isoRipcordBtn.classList.remove("is-cord-recoil"), 300);

    if (pullDist >= 60) {
      pullCooldownUntil = performance.now() + 480;
      if (pullCount === 0) {
        ripcordStartYaw = viewer.yaw;
        ripcordStartTargetY = viewer.target[1];
      }
      pullCount += 1;
      if (pullResetTimer) clearTimeout(pullResetTimer);
      pullResetTimer = setTimeout(() => { pullCount = 0; ripcordStartYaw = null; ripcordStartTargetY = null; }, 12000);
      if (pullCount < 3) {
        playRipcordSputter(pullCount);
        viewer.kickSpin(pullCount === 1 ? 3.0 : 6.2);
      } else {
        pullCount = 0;
        if (pullResetTimer) { clearTimeout(pullResetTimer); pullResetTimer = null; }
        recordEggFound("helicopter");
        playRipcordSputter(2);
        setTimeout(startLawnmowerEngine, 130);
      }
    }
  };

  eggActions.set("helicopter", () => {
    recordEggFound("helicopter");
    ripcordStartYaw = viewer.yaw;
    ripcordStartTargetY = viewer.target[1];
    startLawnmowerEngine();
  });
  eggStateGetters.set("helicopter", () => false);
}

// Setup note accent interaction
const midasSecretEl = $("setupNoteAccent");
if (midasSecretEl) {
  let midasActive = false;
  let midasAudioCtx = null;
  let lastChimeAt = 0;
  const playGoldChime = (freq = 1180) => {
    const nowMs = performance.now();
    if (nowMs - lastChimeAt < 90) return;
    lastChimeAt = nowMs;
    try {
      const Ctx = window.AudioContext || window.webkitAudioContext;
      if (!Ctx) return;
      if (!midasAudioCtx) midasAudioCtx = new Ctx();
      if (midasAudioCtx.state === "suspended") midasAudioCtx.resume().catch(() => {});
      const now = midasAudioCtx.currentTime;
      const osc = midasAudioCtx.createOscillator();
      const g = midasAudioCtx.createGain();
      osc.type = "sine";
      osc.frequency.setValueAtTime(freq, now);
      osc.frequency.exponentialRampToValueAtTime(freq * 1.48, now + 0.14);
      g.gain.setValueAtTime(0.035, now);
      g.gain.exponentialRampToValueAtTime(0.0008, now + 0.18);
      osc.connect(g).connect(midasAudioCtx.destination);
      osc.start(now);
      osc.stop(now + 0.19);
    } catch (_) {}
  };
  const toggleMidas = () => {
    midasActive = !midasActive;
    midasSecretEl.classList.toggle("is-midas-on", midasActive);
    if (midasActive) {
      recordEggFound("midas");
      playGoldChime(980);
    } else {
      document.querySelectorAll(".is-midas-gold").forEach((el) => el.classList.remove("is-midas-gold"));
      document.querySelectorAll(".is-midas-tint").forEach((el) => el.classList.remove("is-midas-tint"));
    }
    renderEggHunterUI();
  };
  eggActions.set("midas", toggleMidas);
  eggStateGetters.set("midas", () => midasActive);
  midasSecretEl.addEventListener("click", (e) => {
    e.stopPropagation();
    if (midasActive) return;
    toggleMidas();
  });
  document.addEventListener("click", (e) => {
    if (!midasActive) return;
    if (e.target === midasSecretEl || midasSecretEl.contains(e.target)) return;
    // Clicking the banner or eye hotspot tints the logo PNG gold instead of drawing a gold square!
    if (e.target.closest("#brandEyeLogo, .brand-banner-wrap") && !e.target.closest(".brand-info-btn")) {
      const bannerImg = document.querySelector(".brand-banner-img");
      if (bannerImg && !bannerImg.classList.contains("is-midas-tint")) {
        bannerImg.classList.add("is-midas-tint");
        playGoldChime(1320);
      }
      return;
    }
    // Avoid synthetic <label> -> <input> double-click firing a second chime on checkbox rows
    if (e.target.matches && e.target.matches('input[type="checkbox"]')) {
      const parentRow = e.target.closest(".toggle-row, .landmark-verify-check, .layer-item");
      if (parentRow && parentRow.classList.contains("is-midas-gold")) return;
    }
    const hit = e.target.closest(
      "button, a.btn, .toggle-row, .landmark-verify-check, .wc-setup-card, .wc-setup-stage, .section-head, .mode-btn, .headset-btn, .headset-sub-btn, .layer-item, .cam-pad-btn, .preset-pill, .seg-btn, .brand-info-btn, .step-num, .step-chip, .wc-tier-badge, .viewer-fps-corner, .viewport-soon-pill, .info-card, .scan-option-card, .mode-summary, .layers-panel, .live-editor, .audit-drawer, .section, .brand, .modal-card, input, select, summary",
    );
    if (hit && !hit.classList.contains("is-midas-gold")) {
      hit.classList.add("is-midas-gold");
      playGoldChime(1120 + Math.random() * 260);
    }
  }, true);
}

if ($("layersHeader") && $("layersPanel")) {
  const toggleLayers = () => {
    const collapsed = $("layersPanel").classList.toggle("mobile-collapsed");
    $("layersHeader").setAttribute("aria-expanded", String(!collapsed));
  };
  $("layersHeader").addEventListener("click", toggleLayers);
  $("layersHeader").addEventListener("keydown", (e) => {
    if (e.key === "Enter" || e.key === " ") {
      e.preventDefault();
      toggleLayers();
    }
  });
  if (isMobileViewport()) {
    $("layersPanel").classList.add("mobile-collapsed");
    $("layersHeader").setAttribute("aria-expanded", "false");
  }
}
function syncExportActionsPlacement() {
  const exp = $("exportActions");
  const topBar = document.querySelector(".top-bar");
  const bottomStack = document.querySelector(".bottom-left-stack");
  if (!exp || !topBar || !bottomStack) return;
  if (isMobileViewport()) {
    if (exp.parentElement !== bottomStack) bottomStack.appendChild(exp);
  } else {
    if (exp.parentElement !== topBar) topBar.appendChild(exp);
  }
}

syncExportActionsPlacement();

window.addEventListener("resize", () => {
  const nowMobile = isMobileViewport();
  if ($("layersPanel")) {
    if (!nowMobile) {
      $("layersPanel").classList.remove("mobile-collapsed");
    } else if (!wasMobileViewport) {
      // Crossing from desktop -> mobile (e.g. resizing window or toggling DevTools mobile view)
      $("layersPanel").classList.add("mobile-collapsed");
    }
  }
  wasMobileViewport = nowMobile;
  syncExportActionsPlacement();
  viewer.requestRender();
});

// Default to Fast mesh quality on mobile touch devices to avoid browser WASM RAM pressure
if (IS_MOBILE_OS || (isMobileViewport() && navigator.maxTouchPoints > 0)) {
  state.meshQuality = "fast";
  document.querySelectorAll("#segMeshQuality .seg-btn").forEach((b) => {
    b.classList.toggle("active", b.dataset.val === "fast");
  });
}

applyModeUI("custom_1piece_tpu", true);
state.lastSnapshot = takeSnapshot();
updateUndoButtons();
if ("serviceWorker" in navigator && location.protocol === "https:" && location.hostname !== "localhost" && location.hostname !== "127.0.0.1") {
  navigator.serviceWorker.register("./sw.js").catch(() => {});
}
api.detectAndInit().then(async ({ mode, defaults, readyPromise }) => {
  if (defaults && defaults.headsets) {
    hydrateHeadsetsFromBackend(defaults.headsets);
  }
  if (mode === "browser") {
    if ($("scanFusionMethod")) $("scanFusionMethod").value = "spherical";
    if ($("wrapFusionMethod")) $("wrapFusionMethod").classList.add("hidden");
    if ($("browserFusionNote")) $("browserFusionNote").classList.remove("hidden");
    if (readyPromise) {
      readyPromise.then(() => api.getDefaults().then((d) => {
        if (d && d.headsets) hydrateHeadsetsFromBackend(d.headsets);
      }).catch(() => {})).catch(() => {});
    }
  }
  await loadReferenceAssets();
  const params = new URLSearchParams(window.location.search);
  const scanId = params.get("scan");
  if (scanId && mode === "flask") {
    try {
      state.scanJobId = scanId;
      await pollScanFusion(scanId);
    } catch (e) {
      console.error("Failed to auto-load scan:", e);
    }
  }
  const jobId = params.get("job");
  if (jobId && mode === "flask") {
    try {
      const d = await api.getJob(jobId);
      if (d && d.status === "done" && d.manifest && d.audit) {
        applyConfigToUI(d.manifest.config);
        await loadJobResultsInto3D(jobId, d.manifest, d.audit);
      }
    } catch (e) {
      console.error("Failed to auto-load job:", e);
    }
  }
});
