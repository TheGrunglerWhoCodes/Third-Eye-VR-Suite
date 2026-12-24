"""Ground-truth Blender Cycles render set for the Third Eye (40 mm iris-ring ball) solver benchmark.

Run (headless, Blender 5.x):
    blender -b --factory-startup --python generator/third_eye_bench/render_ball_set.py -- \
        --out outputs/third_eye_bench/renders --n 96 --seed 7

Renders full 1280x720 frames (exact pixel registration) of a virtual webcam,
and writes `<id>.png` + `<id>.json` with exact ground truth in OpenCV camera coordinates
(x right, y down, z forward; pixel centers at integer coordinates, principal point (639.5, 359.5)).
"""
from __future__ import annotations

import json
import math
import random
import sys
from pathlib import Path

import bpy
import mathutils

HERE = Path(__file__).resolve().parent
REPO = HERE.parent.parent
STL = REPO / "generator" / "assets" / "webcam_scanner" / "calibration_ball_40mm_iris.stl"
BALL_CENTER_LOCAL = mathutils.Vector((0.0, 0.0, 19.93))  # mm (flat base at z=0, front pole z=39.93)
BALL_R = 20.0
W, H = 1280, 720
ROI = 256

LIGHT_RIGS = ["overhead", "side_window", "dim_monitor", "pink_rgb"]


def parse_args():
    argv = sys.argv[sys.argv.index("--") + 1:] if "--" in sys.argv else []
    a = {"out": str(REPO / "outputs" / "third_eye_bench" / "renders"), "n": 96, "seed": 7, "samples": 48}
    for i in range(0, len(argv) - 1, 2):
        k = argv[i].lstrip("-")
        a[k] = argv[i + 1]
    a["n"] = int(a["n"])
    a["seed"] = int(a["seed"])
    a["samples"] = int(a["samples"])
    return a


def mat_principled(name, rgb, rough=0.55, sss=0.0, emit=None):
    m = bpy.data.materials.new(name)
    m.use_nodes = True
    b = m.node_tree.nodes.get("Principled BSDF")
    b.inputs["Base Color"].default_value = (*rgb, 1.0)
    b.inputs["Roughness"].default_value = rough
    if sss > 0 and "Subsurface Weight" in b.inputs:
        b.inputs["Subsurface Weight"].default_value = sss
        b.inputs["Subsurface Radius"].default_value = (0.004, 0.002, 0.001)
    return m


def setup_scene(samples):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    sc = bpy.context.scene
    sc.render.engine = "CYCLES"
    sc.cycles.device = "CPU"
    sc.cycles.samples = samples
    sc.cycles.use_denoising = True
    sc.render.resolution_x = W
    sc.render.resolution_y = H
    sc.render.resolution_percentage = 100
    sc.render.use_border = False
    sc.render.image_settings.file_format = "PNG"
    sc.render.image_settings.color_mode = "RGB"
    sc.view_settings.view_transform = "Standard"
    sc.render.film_transparent = False
    world = bpy.data.worlds.new("W")
    world.use_nodes = True
    sc.world = world

    cam_data = bpy.data.cameras.new("Cam")
    cam_data.sensor_fit = "HORIZONTAL"
    cam_data.sensor_width = 36.0
    cam_data.clip_start = 0.01
    cam_data.clip_end = 20.0
    cam = bpy.data.objects.new("Cam", cam_data)
    sc.collection.objects.link(cam)
    cam.location = (0, 0, 0)
    cam.rotation_euler = (0, 0, 0)  # looks along -Z, image up = +Y
    sc.camera = cam

    bpy.ops.wm.stl_import(filepath=str(STL))
    ball = bpy.context.selected_objects[0]
    ball.name = "Ball"
    m_ball = mat_principled("PA12", (0.80, 0.80, 0.78), rough=0.62)
    m_dot = mat_principled("Dot", (0.025, 0.025, 0.03), rough=0.5)
    m_ring = mat_principled("RingInk", (0.05, 0.05, 0.06), rough=0.5)
    ball.data.materials.append(m_ball)
    ball.data.materials.append(m_dot)
    ball.data.materials.append(m_ring)
    ring_polys = []
    for p in ball.data.polygons:
        c = p.center - BALL_CENTER_LOCAL
        rr = c.length
        if c.z <= 0 or abs(p.center.y) > 30:
            continue
        pol = math.degrees(math.acos(max(-1.0, min(1.0, c.z / max(rr, 1e-9)))))
        if pol < 4.6 and p.center.z > 38.5:
            p.material_index = 1
        elif 23.0 <= pol <= 31.0 and rr < 19.97:
            ring_polys.append(p.index)
    bpy.ops.object.select_all(action="DESELECT")
    ball.select_set(True)
    bpy.context.view_layer.objects.active = ball
    bpy.ops.object.shade_smooth() if hasattr(bpy.ops.object, "shade_smooth") else None

    head = bpy.data.objects.new("Head", None)
    bpy.ops.mesh.primitive_uv_sphere_add(segments=96, ring_count=64, radius=1.0)
    skin = bpy.context.active_object
    skin.name = "Skin"
    skin.data.materials.append(mat_principled("Skin", (0.62, 0.43, 0.33), rough=0.48, sss=0.15))
    bpy.ops.object.shade_smooth()

    bpy.ops.mesh.primitive_plane_add(size=8.0)
    wall = bpy.context.active_object
    wall.name = "Wall"
    wall.location = (0, 0, -2.2)
    wall.data.materials.append(mat_principled("Wall", (0.20, 0.19, 0.20), rough=0.9))
    return sc, cam, ball, skin, ring_polys


def clear_lights():
    for o in list(bpy.data.objects):
        if o.type == "LIGHT":
            bpy.data.objects.remove(o, do_unlink=True)


def add_area(name, loc, target, power, size, rgb=(1, 1, 1)):
    ld = bpy.data.lights.new(name, type="AREA")
    ld.energy = power
    ld.size = size
    ld.color = rgb
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    d = mathutils.Vector(target) - mathutils.Vector(loc)
    lo.rotation_euler = d.to_track_quat("-Z", "Y").to_euler()
    return lo


def add_point(name, loc, power, rgb):
    ld = bpy.data.lights.new(name, type="POINT")
    ld.energy = power
    ld.color = rgb
    ld.shadow_soft_size = 0.05
    lo = bpy.data.objects.new(name, ld)
    bpy.context.scene.collection.objects.link(lo)
    lo.location = loc
    return lo


def set_lighting(rig, ctr, rng):
    clear_lights()
    w = bpy.context.scene.world.node_tree.nodes["Background"]
    cx, cy, cz = ctr
    if rig == "overhead":
        w.inputs["Strength"].default_value = 0.15
        add_area("Ov", (cx + rng.uniform(-0.2, 0.2), cy + 1.4, cz + 0.6), ctr, 38.0, 1.2)
        add_area("Fill", (0, -0.2, 0.3), ctr, 4.0, 0.6)
    elif rig == "side_window":
        w.inputs["Strength"].default_value = 0.12
        s = rng.choice([-1.0, 1.0])
        add_area("Win", (cx + s * 1.3, cy + 0.3, cz + 0.4), ctr, 45.0, 1.0, (1.0, 0.98, 0.94))
        add_area("Fill", (0, 0.0, 0.3), ctr, 2.0, 0.5)
    elif rig == "dim_monitor":
        w.inputs["Strength"].default_value = 0.03
        add_area("Mon", (0.0, -0.05, 0.12), ctr, 5.0, 0.55, (0.78, 0.86, 1.0))
    else:  # pink_rgb
        w.inputs["Strength"].default_value = 0.06
        add_point("Pink", (cx - 0.7, cy + 0.4, cz + 0.6), 90.0, (1.0, 0.35, 0.75))
        add_point("Cyan", (cx + 0.8, cy + 0.1, cz + 0.5), 60.0, (0.35, 0.8, 1.0))
        add_area("Mon", (0.0, -0.05, 0.15), ctr, 4.0, 0.5, (0.85, 0.9, 1.0))


def main():
    a = parse_args()
    out = Path(a["out"])
    out.mkdir(parents=True, exist_ok=True)
    rng = random.Random(a["seed"])
    sc, cam, ball, skin, ring_polys = setup_scene(a["samples"])

    for i in range(a["n"]):
        rig = LIGHT_RIGS[i % len(LIGHT_RIGS)]
        hfov = rng.choice([58.0, 66.0, 70.0, 78.0, 90.0])
        f_px = (W / 2.0) / math.tan(math.radians(hfov / 2.0))
        cam.data.lens = f_px * 36.0 / W
        z_fh = rng.uniform(360.0, 680.0)  # forehead contact depth (mm)
        # Off-axis placement: ball within central ~70% of frame
        u = rng.uniform(-0.30, 0.30) * W
        v = rng.uniform(-0.30, 0.12) * H
        tilt = rng.choice([rng.uniform(0, 8), rng.uniform(8, 15), rng.uniform(15, 26)])
        az = rng.uniform(0, 360) if rng.random() < 0.4 else rng.gauss(90.0, 25.0)  # mostly pitched (forehead slope)
        ring_ink = rng.random() < 0.25
        for pi in range(len(ball.data.polygons)):
            mi = ball.data.polygons[pi].material_index
            if mi == 2:
                ball.data.polygons[pi].material_index = 0
        if ring_ink:
            for pi in ring_polys:
                ball.data.polygons[pi].material_index = 2

        # OpenCV-frame unit view ray through (u, v) offset; contact depth z_fh
        ray = mathutils.Vector((u / f_px, v / f_px, 1.0))
        contact_cv = ray * (z_fh / ray.z)
        to_cam = (-contact_cv).normalized()  # direction from ball toward camera
        # Tilt the ball axis away from the camera direction by `tilt` at azimuth `az` (image-plane angle, cv frame)
        perp_x = mathutils.Vector((1, 0, 0)) - to_cam * to_cam.x
        perp_x.normalize()
        perp_y = to_cam.cross(perp_x).normalized()
        azr = math.radians(az)
        tdir = (perp_x * math.cos(azr) + perp_y * math.sin(azr)).normalized()
        n_cv = (to_cam * math.cos(math.radians(tilt)) + tdir * math.sin(math.radians(tilt))).normalized()
        center_cv = contact_cv + n_cv * BALL_CENTER_LOCAL.z
        # Convert cv (x r, y d, z f) -> Blender camera world (x r, y u, z back), mm -> m
        cv2bl = lambda vv: mathutils.Vector((vv.x, -vv.y, -vv.z))
        n_bl = cv2bl(n_cv)
        up_bl = mathutils.Vector((0, 1, 0))
        y_bl = (up_bl - n_bl * up_bl.dot(n_bl)).normalized()
        x_bl = y_bl.cross(n_bl).normalized()
        rot = mathutils.Matrix((x_bl, y_bl, n_bl)).transposed()  # columns: local x, y, z
        contact_bl = cv2bl(contact_cv) * 0.001
        ball.matrix_world = mathutils.Matrix.Translation(contact_bl) @ rot.to_4x4() @ mathutils.Matrix.Scale(0.001, 4)
        # Forehead proxy: 95 mm radius skin sphere tangent at the contact point, pushed back a hair
        head_r = 0.095
        skin.scale = (head_r, head_r, head_r)
        skin.location = contact_bl - n_bl * (head_r - 0.0004)
        center_bl = cv2bl(center_cv) * 0.001
        set_lighting(rig, tuple(center_bl), rng)

        # Ball center pixel for the ROI border
        uc = 639.5 + f_px * center_cv.x / center_cv.z
        vc = 359.5 + f_px * center_cv.y / center_cv.z
        x0 = int(round(uc - ROI / 2))
        y0 = int(round(vc - ROI / 2))
        x0 = max(0, min(W - ROI, x0))
        y0 = max(0, min(H - ROI, y0))
        # Full-frame render (exact pixel registration); roi_x0/roi_y0 are a hint for the harness
        rid = f"te_{i:03d}"
        sc.render.filepath = str(out / f"{rid}.png")
        bpy.ops.render.render(write_still=True)
        gt = dict(
            id=rid, rig=rig, hfov_deg=hfov, f_px=f_px, cx=639.5, cy=359.5, img_w=W, img_h=H,
            roi_x0=x0, roi_y0=y0, roi=ROI,
            ball_center_mm=[center_cv.x, center_cv.y, center_cv.z],
            ball_axis=[n_cv.x, n_cv.y, n_cv.z],
            contact_mm=[contact_cv.x, contact_cv.y, contact_cv.z],
            tilt_deg=tilt, az_deg=az, ring_ink=ring_ink, ball_r_mm=BALL_R,
            center_px=[uc, vc],
        )
        (out / f"{rid}.json").write_text(json.dumps(gt, indent=1))
        print("RENDERED", rid, rig, round(hfov), round(z_fh), round(tilt, 1), flush=True)


main()
