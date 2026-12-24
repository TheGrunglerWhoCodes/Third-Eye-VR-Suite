"""Degrade Blender ground-truth ball renders into realistic webcam frames and crop ROIs for the JS benchmark.

    .venv/bin/python generator/third_eye_bench/prep_frames.py --renders outputs/third_eye_bench/renders \
        --out outputs/third_eye_bench/frames --variants 3

Per variant: exposure (dim rigs underexposed), optical blur, Poisson-ish sensor noise, 4:2:0 MJPEG compression.
Writes `<id>_v<k>.rgba` (raw RGBA8, ROI x ROI) + `frames.json` index with crop offsets and ground truth.
"""
from __future__ import annotations

import argparse
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter

ROI = 320


def degrade(img: Image.Image, rig: str, rng: np.random.Generator) -> Image.Image:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    gain = {"dim_monitor": rng.uniform(0.45, 0.75), "pink_rgb": rng.uniform(0.75, 1.0)}.get(rig, rng.uniform(0.85, 1.05))
    a = a * gain
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    blur = rng.uniform(0.35, 1.0)
    im = im.filter(ImageFilter.GaussianBlur(blur))
    a = np.asarray(im, dtype=np.float32)
    read = {"dim_monitor": 3.5}.get(rig, 1.8)
    shot = np.sqrt(np.maximum(a, 0) * 0.08)
    a = a + rng.normal(0, 1, a.shape) * np.sqrt(read**2 + shot**2)
    im = Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))
    buf = io.BytesIO()
    im.save(buf, "JPEG", quality=int(rng.integers(78, 93)), subsampling=2)
    buf.seek(0)
    return Image.open(buf).convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    repo = here.parent.parent
    ap.add_argument("--renders", default=str(repo / "outputs/third_eye_bench/renders"))
    ap.add_argument("--out", default=str(repo / "outputs/third_eye_bench/frames"))
    ap.add_argument("--variants", type=int, default=3)
    ap.add_argument("--seed", type=int, default=5)
    args = ap.parse_args()
    rdir, odir = Path(args.renders), Path(args.out)
    odir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    index = []
    for js in sorted(rdir.glob("te_*.json")):
        gt = json.loads(js.read_text())
        png = js.with_suffix(".png")
        if not png.exists():
            continue
        src = Image.open(png).convert("RGB")
        for k in range(args.variants):
            im = degrade(src, gt["rig"], rng)
            uc, vc = gt["center_px"]
            x0 = int(np.clip(round(uc - ROI / 2), 0, gt["img_w"] - ROI))
            y0 = int(np.clip(round(vc - ROI / 2), 0, gt["img_h"] - ROI))
            crop = np.asarray(im.crop((x0, y0, x0 + ROI, y0 + ROI)).convert("RGBA"), dtype=np.uint8)
            name = f"{gt['id']}_v{k}"
            (odir / f"{name}.rgba").write_bytes(crop.tobytes())
            index.append(dict(name=name, x0=x0, y0=y0, w=ROI, h=ROI, gt=gt, variant=k))
            if k == 0 and len(index) <= 12:
                Image.fromarray(crop[:, :, :3]).save(odir / f"{name}_preview.png")
    (odir / "frames.json").write_text(json.dumps(index))
    print("frames", len(index))


if __name__ == "__main__":
    main()
