<p align="center">
  <img src="generator/static/tevrs_banner.png" alt="Third Eye VR Suite" width="520" />
</p>

# Third Eye VR Suite (TEVRS) **(vibe-coded)**

**Live App:** https://thegrunglerwhocodes.github.io/Steam-Frame-Interface-Studio/

Sub-millimeter VR face scanning, powered by a 40 mm printed target. Most webcam scanners guess your scale from locking on your eyes. This tool doesn't: it locks onto *ours*. A known 40 mm 3D-printed forehead calibration sphere with a flat seating base and high-contrast target marks backed by a 96-ray physical Lambertian limb-edge model (solving surface shading falloff, background skin, and camera blur in closed form), a robust Gauss-Newton 3D perspective tangent-cone solver, outward-cast recovery, and contact-anchored forehead-to-pupil depth correction to measure true 3D depth and IPD in any room lighting.

No printer handy? You can still run a scan using a standard 40 mm ping-pong ball (with a Sharpie dot) or any gift, library, or transit card as a fallback, then generate your custom facial interface STL **100% locally in your browser** using **Pyodide + manifold-3d WebAssembly + WebGL2** (zero video frames or face scans ever leave your device).

<p align="center">
  <a href="generator/assets/webcam_scanner/calibration_ball_40mm_iris.stl" title="Download the support-free 40 mm Third Eye Tool STL">
    <img src="generator/static/third_eye_tool_icon.svg" alt="40 mm Third Eye Calibration Tool STL" width="210" />
  </a>
  <br />
  <a href="generator/assets/webcam_scanner/calibration_ball_40mm_iris.stl"><b>Download the 40 mm Third Eye Tool STL</b></a> (~15 min support-free print)
</p>

<p align="center">
  <img src="docs/ipd_accuracy_benchmark.png" alt="Estimated IPD Accuracy (Optimal Setup, 1,000 GNM Faces)" width="760" />
  <br />
  <sub><i>Optimal conditions with a blue PLA eye.</i></sub>
</p>

## Supported Headsets
- **Valve Steam Frame:** Full support (1-Piece TPU, Custom 2-Piece Carrier + Silicone Mold, Custom Magnetic Spacer, Live Fit Tuner, 3D Collision Audit).
- **Bigscreen Beyond 1 / 2 / 2e `(Experimental)`:** Custom facial interfaces + Beyond 1 fixed-IPD refurbishment optical plates (derived from Bigscreen's official CAD; physically untested - caliper-check prints before assembly).
- **Valve Index / Meta Quest / Pico:** Coming soon.

## Features
- **Built-In Webcam 3D Face Scanner:** No iPhone required. Print the support-free [40 mm Third Eye Tool STL](generator/assets/webcam_scanner/calibration_ball_40mm_iris.stl) (~15 min print) for `~0.3-0.7 mm` accuracy, use a 40 mm ping-pong ball with a dot (`~0.5-0.8 mm`), or fall back to any gift/library/transit card (`~1.2-1.6 mm`, card interior auto-blurred). Multi-pass Google GNM v4 reconstruction runs 100% in-browser RAM.
- **1-Piece TPU:** Single seamless print-ready STL contoured directly to your 3D face scan, with optional integrated flexible nose light-blocker flaps and flat top print-bed landing face.
- **Custom 2-Piece:** Rigid FDM carrier + custom silicone cushion with optional 2-part cast mold (pour vents + registration keys) and quick-print fit-check ring.
- **Custom Magnetic Spacer:** Standalone magnetic depth spacer (`2.0 - 10.0 mm`) for Valve's stock cushion (no face scan needed), or stacked with your custom cushion for glasses and extra eye relief.
- **Multi-Scan Fusion & Alignment:** Supports up to 25 iPhone Face ID / TrueDepth `.ply` / `.obj` / `.stl` / `.glb` / `.gltf` scans on desktop (up to 10 on mobile), automatic sweet-spot tilt balancing, landmark & IPD verification, and Android / Photogrammetry Known-IPD scale calibration `(untested)`.
- **Real-Time 3D Collision Audit & Live Cushion Tuner:** Checks face-to-lens clearance (including Valve's nasal eye-tracking modules), AMVR Prescription Insert V1 clearance, proximity sensor window, hairline/temple-hair guard, and 2D engineering cross-sections.

## Supporting this project

This tool is free and built out of a love for VR and tinkering with hardware to tailor it to individual people. One-size-fits-all is genuinely hard to design around, and this can help bridge the gap for those who might need it.

A few people have asked where they can donate. Thank you, genuinely.

Rather than donating to me, please consider donating whatever amount you were wanting to give to [Makers Making Change](https://www.makersmakingchange.com/). They connect volunteer makers with people who need affordable, open-source assistive gear (including 3D-printed and custom-built hardware). It captures the exact spirit behind this project, and helps more people (especially children) get access to the cool tech we keep making.

## Reference CAD & Open-Source Attribution
- **Valve Steam Frame Reference CAD:** Reference meshes in `generator/assets/valve_cad/` (headset preview, optics barrels, eye-tracking modules, proximity window, and facial interface mounting geometry) are derived from Valve's official published Steam Frame CAD release (Valve Corporation): https://gitlab.steamos.cloud/SteamHardware/SteamFrame
- **Bigscreen Beyond Official CAD (`CC BY 4.0`):** Reference meshes and mating surfaces in `generator/assets/bsb_cad/` are derived from Bigscreen VR's official CAD release (see bundled `generator/assets/bsb_cad/ATTRIBUTION.txt`).
- **Google GNM v4 (`Apache-2.0`):** Parametric facial shape basis in `generator/assets/webcam_scanner/gnm_face_basis.npz`, derived from **Google GNM v4** (*Generative aNthropometric Model*, Google LLC): https://github.com/google/GNM / https://google.github.io/GNM/ (see bundled `generator/assets/webcam_scanner/GNM_V4_APACHE_LICENSE.txt`).
- **Google MediaPipe Tasks Vision (`Apache-2.0`):** Self-hosted `face_landmarker.task` and `selfie_segmenter.tflite` models and `@mediapipe/tasks-vision` WASM runtime: https://github.com/google-ai-edge/mediapipe

*Independent community project - not affiliated with or endorsed by Valve Corporation or Bigscreen, Inc.*
