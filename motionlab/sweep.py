# PZA's Kenshi Motion Lab - 6-Angle Peak Turntable & Multi-Variant Parameter Sweep.
# Author: PZA. Licence: GPLv3 or later.
# Workflow inspired by k1ngofpentacles' Figure Bench for Meitou (https://github.com/k1ngofpentacles/meitou-figure-bench, GPLv3).
"""Visual QC tools inspired by Figure Bench's 6-angle drawing and variant picker:

1. `render_turntable_6view(...)`:
   Renders the peak strike frame from 6 yaw angles (FRONT, LEFT FRONT, LEFT,
   BEHIND LEFT, BEHIND, RIGHT FRONT) on one labeled 3x2 sheet so back/side
   clipping, shoulder cave-in, and blade alignment are immediately visible.

2. `run_sweep(...)`:
   Runs multiple Strike Director / Skill Tier variants in one pass (e.g.
   "base,clearance,thrust,thrust:s10,thrust:s90"), prints a compact 1-line fault
   and speed table per variant, and writes a side-by-side peak-frame comparison
   sheet (`sweep_compare.png`).
"""
import os
import numpy as np

from . import bake, gltf, mathx as mx, reference, render

TURNTABLE_VIEWS = (
    ("FRONT", 0.0),
    ("LEFT FRONT", 45.0),
    ("LEFT", 90.0),
    ("BEHIND LEFT", 135.0),
    ("BEHIND", 180.0),
    ("RIGHT FRONT", -45.0),
)


def detect_peak_strike_time(sk, clip_chans, length_s, samples=48):
    """Find the time (seconds) of peak right-hand speed for turntable / sweep inspection."""
    ts = np.linspace(0.0, max(float(length_s), 1e-3), max(6, int(samples)))
    ro = reference.roles(sk)
    bi_ha = ro.get("r_hand")
    if bi_ha is None:
        return 0.5 * float(length_s)
    pts = np.zeros((len(ts), 3), dtype=float)
    for i, t in enumerate(ts):
        W = sk.world(bake.sample_read_clip(sk, clip_chans, float(t)))
        pts[i] = W[bi_ha][:3, 3]
    spd = np.linalg.norm(np.diff(pts, axis=0), axis=1) / np.maximum(np.diff(ts), 1e-6)
    lo = max(0, int(0.15 * len(spd)))
    hi = max(lo + 1, int(0.92 * len(spd)))
    return float(ts[lo + int(np.argmax(spd[lo:hi]))])


def render_turntable_6view(model, sk, clip_chans, length_s, out_path, t_sample=None,
                           label=None, tile_size=(360, 320)):
    """Render a 6-angle (3x2) turntable sheet of `model` at `t_sample` (defaults to peak
    strike frame) using MotionLab's software 3D renderer.
    """
    from PIL import Image, ImageDraw

    t_s = detect_peak_strike_time(sk, clip_chans, length_s) if t_sample is None else float(t_sample)
    lo, hi = model.bounds()
    h = max(float(hi[1] - lo[1]), 0.3)
    centre = np.array([0.0, 0.50 * h, 0.0])
    dist = max(1.45 * float(np.linalg.norm(hi - lo)), 2.35 * h)

    r0 = sk.parents.index(-1)
    x0 = sk.world(bake.sample_read_clip(sk, clip_chans, 0.0))[r0][:3, 3]
    y_rest = float(sk.world_rest()[r0][1, 3])
    W = sk.world(bake.sample_read_clip(sk, clip_chans, t_s))
    P, _ = model.skin(W)
    d = W[r0][:3, 3] - x0
    dy = float(W[r0][1, 3]) - y_rest
    d[1] = 0.0
    lift = max(0.0, dy - 0.10 * h)
    P_centered = P - d - np.array([0.0, lift, 0.0])

    tw, th = int(tile_size[0]), int(tile_size[1])
    sheet = Image.new("RGB", (tw * 3, th * 2 + 28), (236, 234, 230))
    draw = ImageDraw.Draw(sheet)
    header = f"{label or model.name} | 6-Angle Turntable @ t={t_s:.2f}s / {float(length_s):.2f}s"
    draw.text((10, 6), header, fill=(30, 30, 34))

    for idx, (vname, yaw) in enumerate(TURNTABLE_VIEWS):
        cam = render.Camera(centre, yaw, 10.0, dist, size=(tw, th))
        R = render.Renderer(model, cam, ss=2)
        im = R.frame(P_centered, ground_y=-lift, ground_offset=(float(d[0]), float(d[2])))
        ImageDraw.Draw(im).text((8, 6), f"{vname} ({int(yaw):+d} deg)", fill=(30, 30, 34))
        sheet.paste(im, ((idx % 3) * tw, 28 + (idx // 3) * th))

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    sheet.save(out_path)
    return out_path, round(t_s, 3)


def parse_variant_spec(token):
    """Parse a short variant token like 'base', 'clearance', 'thrust', 'thrust:s10',
    'thrust:s90', 'slash:s90' into `(label, director, skill)`."""
    tok = token.strip().lower()
    director = "off"
    skill = None
    parts = [p.strip() for p in tok.split(":") if p.strip()]
    for p in parts:
        if p in ("base", "off", "raw"):
            director = "off"
        elif p in ("clearance", "thrust", "slash"):
            director = p
        elif p.startswith("s") and p[1:].isdigit():
            skill = int(p[1:])
        elif p.isdigit():
            skill = int(p)
        else:
            raise ValueError(f"Unknown sweep variant token {p!r} in {token!r} (use base|clearance|thrust|slash and optional :s10|:s50|:s90)")
    return tok, director, skill


def run_sweep(src_path, out_dir, variants="base,clearance,thrust,thrust:s10,thrust:s90", **auto_kwargs):
    """Run multiple Strike Director / Skill Tier variants on `src_path`, print a 1-line
    summary table, and write `<out_dir>/sweep_compare.png` + `sweep_report.json`.
    """
    import json
    from PIL import Image, ImageDraw
    from . import auto as auto_mod

    if isinstance(variants, str):
        v_list = [parse_variant_spec(v) for v in variants.split(",") if v.strip()]
    else:
        v_list = [parse_variant_spec(v) for v in variants]
    if not v_list:
        raise ValueError("give at least one sweep variant")

    os.makedirs(out_dir, exist_ok=True)
    # Ingest video once if input is .mp4/.mov so we don't repeat GPU capture per variant
    sweep_src = src_path
    if os.path.splitext(src_path)[1].lower() in (".mp4", ".mov", ".mkv", ".avi"):
        stem = auto_kwargs.get("name") or os.path.splitext(os.path.basename(src_path))[0]
        sweep_src, _ = auto_mod._ingest_to_ref_glb(
            src_path, out_dir, stem,
            moving_cam=bool(auto_kwargs.get("moving_cam", False)),
            strict_conf=bool(auto_kwargs.get("strict_conf", False)),
            capture=auto_kwargs.get("capture"),
        )

    rows = []
    tiles = []
    for label, director, skill in v_list:
        safe = label.replace(":", "_")
        sub_dir = os.path.join(out_dir, safe)
        kw = dict(auto_kwargs)
        kw["director"] = director
        kw["skill"] = skill
        kw["make_gif"] = False
        kw["cloud_mode"] = True
        kw["name"] = f"{auto_kwargs.get('name') or os.path.splitext(os.path.basename(src_path))[0]}_{safe}"
        rep = auto_mod.run_auto(sweep_src, sub_dir, **kw)

        anat_v = rep.get("anatomy", {}).get("violations_after", -1)
        lik_v = (rep.get("likeness") or {}).get("verdict", "-")
        sh_tw = rep.get("shoulder_twist") or {}
        max_tw = max((s.get("peak_after_deg", 0.0) for s in (sh_tw.get("sides") or {}).values()), default=0.0)
        sd_rep = rep.get("strike_director") or {}
        clr_m = (sd_rep.get("clearance") or {}).get("min_clearance_after_m")
        row = {
            "variant": label,
            "director": director,
            "skill": skill,
            "length_s": rep.get("length_s"),
            "anatomy_viols": anat_v,
            "likeness": lik_v,
            "max_shoulder_twist_deg": round(float(max_tw), 1),
            "min_blade_clr_cm": round(float(clr_m) * 100.0, 1) if clr_m is not None else None,
            "skeleton": (rep.get("outputs") or {}).get("skeleton"),
        }
        rows.append(row)
        print(
            f"[sweep] {label:14s} | len={row['length_s']:5.2f}s | anat={anat_v:3d} | "
            f"like={lik_v:4s} | sh_twist={row['max_shoulder_twist_deg']:4.1f}deg | "
            f"blade_clr={row['min_blade_clr_cm']}cm"
        )

        # Render peak-frame tile for side-by-side comparison sheet
        glb_p = (rep.get("outputs") or {}).get("armed_glb") or (rep.get("outputs") or {}).get("glb")
        if glb_p and os.path.isfile(glb_p):
            m = gltf.load_glb(glb_p)
            cn = next(iter(gltf.read_clips(glb_p).values()))
            t_pk = detect_peak_strike_time(m.skeleton, cn, float(rep.get("length_s") or 1.0))
            lo, hi = m.bounds()
            h = max(float(hi[1] - lo[1]), 0.3)
            centre = np.array([0.0, 0.50 * h, 0.0])
            dist = max(1.45 * float(np.linalg.norm(hi - lo)), 2.35 * h)
            r0 = m.skeleton.parents.index(-1)
            x0 = m.skeleton.world(bake.sample_read_clip(m.skeleton, cn, 0.0))[r0][:3, 3]
            y_rest = float(m.skeleton.world_rest()[r0][1, 3])
            W = m.skeleton.world(bake.sample_read_clip(m.skeleton, cn, t_pk))
            P, _ = m.skin(W)
            d = W[r0][:3, 3] - x0; dy = float(W[r0][1, 3]) - y_rest; d[1] = 0.0
            lift = max(0.0, dy - 0.10 * h)
            cam = render.Camera(centre, 38.0, 14.0, dist, size=(360, 320))
            im = render.Renderer(m, cam, ss=2).frame(P - d - np.array([0.0, lift, 0.0]), ground_y=-lift, ground_offset=(float(d[0]), float(d[2])))
            ImageDraw.Draw(im).text(
                (8, 6),
                f"{label} ({row['length_s']:.2f}s, anat={anat_v}, tw={row['max_shoulder_twist_deg']:.0f}d)",
                fill=(30, 30, 34),
            )
            tiles.append(im)

    sheet_path = None
    if tiles:
        tw, th = tiles[0].size
        cols = min(len(tiles), 4)
        nrows = (len(tiles) + cols - 1) // cols
        sheet = Image.new("RGB", (tw * cols, th * nrows), (236, 234, 230))
        for i, im in enumerate(tiles):
            sheet.paste(im, ((i % cols) * tw, (i // cols) * th))
        sheet_path = os.path.join(out_dir, "sweep_compare.png")
        sheet.save(sheet_path)
        print(f"[sweep] wrote side-by-side comparison: {sheet_path}")

    summary = {"input": os.path.basename(src_path), "variants": rows, "compare_sheet": sheet_path}
    rep_p = os.path.join(out_dir, "sweep_report.json")
    with open(rep_p, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
