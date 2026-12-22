# Steam Frame Interface Studio **(vibe-coded)**

A **100% in-browser** custom printable facial interface generator for the **Valve Steam Frame**.

https://thegrunglerwhocodes.github.io/Steam-Frame-Interface-Studio/

Everything runs locally inside your browser using **Pyodide + manifold-3d WebAssembly + WebGL2** - **your 3D face scans never leave your device.**


## Features
- **Built-In Webcam 3D Face Scanner `(beta)`** - no iPhone required. Capture a metric-scaled 3D face mesh right in your browser using any standard webcam (or phone camera) + a standard gift/library card on your forehead (runs 100% locally in your browser - your scans never leave your device and clear when you close the tab).
- **1-Piece TPU** - single seamless print-ready STL contoured directly to your 3D face scan, with optional integrated flexible light-blocker flaps.
- **Custom 2-Piece** - rigid carrier (FDM) + custom silicone cushion with a 2-part cast mold and optional quick-print fit-check ring.
- **Custom Spacer** - magnetic depth spacer (`6.0 - 16.0 mm`) that works standalone with Valve's stock cushion (no face scan needed), or stacked with your custom cushion for glasses and extra eye relief.
- **Multi-Scan Fusion & Alignment** - supports up to 25 iPhone Face ID / TrueDepth `.ply` / `.obj` / `.stl` / `.glb` / `.gltf` scans on desktop (up to 10 on mobile), automatic sweet-spot tilt balancing, dedicated landmark & IPD verification, and Android / Photogrammetry Known-IPD scale calibration `(untested)`.
- **Real-Time 3D Collision Audit & Auto-Fix** - checks face-to-lens clearance (including Valve's nasal eye-tracking modules), AMVR Prescription Insert V1 clearance, proximity sensor window, hairline/temple-hair guard, and purple eye-highlighted 2D engineering cross-sections.


## Supporting this project

This tool is free and built out of a love for VR and tinkering with hardware to tailor it to individual people. One-size-fits-all is genuinely hard to design around, and this can help bridge the gap for those who might need it.

A few people have asked where they can donate. Thank you, genuinely.

Rather than donating to me, please consider donating whatever amount you were wanting to give to [Makers Making Change](https://www.makersmakingchange.com/). They connect volunteer makers with people who need affordable, open-source assistive gear (including 3D-printed and custom-built hardware). It captures the exact spirit behind this project, and helps more people (especially children) get access to the cool tech we keep making.


## Reference CAD & Open-Source Attribution
- **Valve Steam Frame Reference CAD:** Reference meshes in `generator/assets/valve_cad/` (headset preview, optics barrels, eye-tracking modules, proximity window, and facial interface mounting geometry) are derived from Valve's official published Steam Frame CAD release (Valve Corporation): https://gitlab.steamos.cloud/SteamHardware/SteamFrame
- **Google GNM v4 (`Apache-2.0`):** Default (**Beta**) parametric facial shape basis in `generator/assets/webcam_scanner/gnm_face_basis.npz`, derived from **Google GNM v4** (*Generative aNthropometric Model*, Google LLC): https://github.com/google/GNM / https://google.github.io/GNM/ (see bundled `generator/assets/webcam_scanner/GNM_V4_APACHE_LICENSE.txt`).
- **FLAME 2023 Open (`CC-BY-4.0`):** Optional (**Original**) fallback parametric facial shape basis in `generator/assets/webcam_scanner/flame_face_basis.npz` (lazy-loaded only when selected), derived from **FLAME 2023 Open** by Tianye Li, Timo Bolkart, Michael J. Black, Hao Li, and Javier Romero (*Max Planck Institute for Intelligent Systems*, SIGGRAPH Asia 2017): https://flame.is.tue.mpg.de/ (see bundled `generator/assets/webcam_scanner/FLAME2023_OPEN_LICENSE.txt`).
- **Google MediaPipe Tasks Vision (`Apache-2.0`):** Self-hosted `face_landmarker.task` and `selfie_segmenter.tflite` models and `@mediapipe/tasks-vision` WASM runtime: https://github.com/google-ai-edge/mediapipe
