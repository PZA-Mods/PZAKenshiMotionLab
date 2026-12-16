# PZA's Kenshi Motion Lab - Unified Automated Pipeline (`python -m motionlab auto`).
# Author: PZA. Licence: GPLv3 or later.
"""One-command end-to-end animation pipeline:
  Input (.mp4/.mov | .hkx | .glb | .move.json)
    -> Ingest (optional local GVHMR/HKX bridges, or direct curves.py / passes.py)
    -> Skinned Clearance (skinned_retarget.py)
    -> Kovar 5-Phase Analytical Footskate Cleanup (footskate.py)
    -> Optional AMOR Airborne Trajectory Optimization (amor.py)
    -> StableMotion Geodesic Pop / Freeze Masked Span Repair (anatomy_critic.py)
    -> Multi-Pass Log-Space Limb Smoothing (amor.smooth_clip_limbs)
    -> Layer 2 Recursive Anatomy Critic & Wrist/Elbow Repair (anatomy_critic.py)
    -> Export (.glb, Kenshi .skeleton, .gif, 6-frame contact_sheet.png, report.json)
"""
import copy
import json
import os
import subprocess
import sys
import numpy as np

from . import amor, anatomy_critic as ac, bake, curves, existing, footskate, gltf, kenshi_export, mathx as mx, motion, passes, skinned_retarget as sr
from .ogre import load as ogre_load

# Standard Kenshi relative race mesh/skeleton paths (resolved against --kenshi-dir or Steam default)
RACE_PRESETS = {
    "human_male":   (r"data\character\meshes\human\human_male.mesh",        r"data\character\meshes\male_skeleton\male_skeleton.skeleton"),
    "human_female": (r"data\character\meshes\human\human_female.mesh",      r"data\character\meshes\female_skeleton\female_skeleton.skeleton"),
    "shek_male":    (r"data\character\meshes\bone\bone_male.mesh",          r"data\character\meshes\male_skeleton\male_skeleton.skeleton"),
    "shek_female":  (r"data\character\meshes\bone\bone_female.mesh",        r"data\character\meshes\female_skeleton\female_skeleton.skeleton"),
    "hive_worker":  (r"data\character\meshes\stick_person\Stick_person.mesh", r"data\character\meshes\male_skeleton\male_skeleton.skeleton"),
    "skeleton":     (r"data\character\meshes\robot\robot.mesh",             r"data\character\meshes\male_skeleton\male_skeleton.skeleton"),
}

# Standard Kenshi relative weapon .mesh presets for preview rendering on Bip01 Prop2 (F183)
WEAPON_PRESETS = {
    "katana":      r"data\items\weapons\mesh\katana05_bare.mesh",
    "nodachi":     r"data\items\weapons\mesh\nodachi_bare.mesh",
    "falling_sun": r"data\items\weapons\mesh\heavy03.mesh",
    "plank":       r"data\items\weapons\mesh\flatTopper_bare.mesh",
    "sabre":       r"data\items\weapons\mesh\sabre02_bare.mesh",
    "polearm":     r"data\items\weapons\mesh\polearm01.mesh",
    "hacker":      r"data\items\weapons\mesh\hacker03_bare.mesh",
    "club":        r"data\items\weapons\mesh\club03.mesh",
}


def resolve_weapon_path(weapon, kenshi_dir=None):
    """Resolve a weapon preset name or explicit .mesh/.glb path for preview rendering."""
    if not weapon:
        return None
    if os.path.exists(weapon):
        return weapon
    key = weapon.strip().lower()
    if key not in WEAPON_PRESETS:
        raise ValueError(f"Unknown weapon preset or missing path {weapon!r} (presets: {', '.join(sorted(WEAPON_PRESETS))})")
    kdir = kenshi_dir or os.environ.get("KENSHI_DIR") or r"C:\Program Files (x86)\Steam\steamapps\common\Kenshi"
    w_path = os.path.join(kdir, WEAPON_PRESETS[key])
    if not os.path.exists(w_path):
        raise FileNotFoundError(f"Kenshi weapon mesh not found at {w_path} (pass explicit .mesh path or --kenshi-dir)")
    return w_path


def attach_weapon_to_model(base_model, weapon_path, socket_name="Bip01 Prop2"):
    """Return a copy of base_model with a weapon .mesh/.glb rigidly skinned to Bip01 Prop2
    using Kenshi's exact F183 convention (zero offset, zero rotation, blade +Y, edge +Z).
    Used for preview GIF / contact-sheet rendering only; never modifies base_model."""
    sk = base_model.skeleton
    if sk is None or socket_name not in sk.names:
        return base_model
    wm = ogre_load.load_mesh(weapon_path) if weapon_path.lower().endswith(".mesh") else gltf.load_glb(weapon_path)
    prop_idx = sk.names.index(socket_name)
    Wprop = sk.world_rest()[prop_idx]
    Rprop, tprop = Wprop[:3, :3], Wprop[:3, 3]

    wv = (wm.verts @ Rprop.T) + tprop
    wn = mx.norm(wm.normals @ Rprop.T)
    wt = wm.tris + len(base_model.verts)

    m = copy.copy(base_model)
    m.verts = np.vstack([base_model.verts, wv])
    m.normals = np.vstack([base_model.normals, wn])
    m.tris = np.vstack([base_model.tris, wt])
    if base_model.uvs is not None and wm.uvs is not None:
        m.uvs = np.vstack([base_model.uvs, wm.uvs])
    elif base_model.uvs is not None:
        m.uvs = np.vstack([base_model.uvs, np.zeros((len(wv), 2), dtype=base_model.uvs.dtype)])

    k = base_model.joints.shape[1]
    wj = np.zeros((len(wv), k), dtype=base_model.joints.dtype)
    ww = np.zeros((len(wv), k), dtype=base_model.weights.dtype)
    wj[:, 0] = prop_idx
    ww[:, 0] = 1.0
    m.joints = np.vstack([base_model.joints, wj])
    m.weights = np.vstack([base_model.weights, ww])
    return m


def resolve_race_paths(race="human_male", mesh=None, skeleton=None, kenshi_dir=None):
    """Resolve target (mesh_path, skel_path) from explicit paths or a Kenshi race preset."""
    if mesh:
        return mesh, skeleton
    if race not in RACE_PRESETS:
        raise ValueError(f"Unknown race preset {race!r} (valid: {', '.join(sorted(RACE_PRESETS))})")
    kdir = kenshi_dir or os.environ.get("KENSHI_DIR") or r"C:\Program Files (x86)\Steam\steamapps\common\Kenshi"
    rel_m, rel_s = RACE_PRESETS[race]
    m_path = os.path.join(kdir, rel_m)
    s_path = skeleton or os.path.join(kdir, rel_s)
    if not os.path.exists(m_path):
        raise FileNotFoundError(f"Kenshi race mesh not found at {m_path} (pass --mesh / --kenshi-dir)")
    return m_path, s_path


def _repo_root():
    return os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _ingest_to_ref_glb(src_path, out_dir, name, moving_cam=False, strict_conf=False):
    """Convert .mp4/.mov (via local GVHMR bridge) or .hkx (via local hkx_to_glb) to a skeleton-only .glb."""
    ext = os.path.splitext(src_path)[1].lower()
    root = _repo_root()

    if ext in (".mp4", ".mov", ".mkv", ".avi"):
        bridge = os.path.join(root, "out", "gvhmr_bridge", "video_to_kenshi.py")
        gvhmr_py = os.environ.get("MOTIONLAB_GVHMR_PY")
        if not gvhmr_py and os.path.exists(bridge):
            # Read GVHMR_PY from the local bridge script if present
            with open(bridge, "r", encoding="utf-8") as bf:
                for line in bf:
                    if line.startswith("GVHMR_ROOT ="):
                        groot = line.split("=", 1)[1].strip().strip('r"\'')
                        gvhmr_py = os.path.join(groot, ".venv", "Scripts", "python.exe")
                        break
        if not os.path.exists(bridge) or not gvhmr_py or not os.path.exists(gvhmr_py):
            raise FileNotFoundError("Local video-to-3D bridge not configured (set MOTIONLAB_GVHMR_PY or install out/gvhmr_bridge/video_to_kenshi.py)")
        # Run GVHMR inference + SMPL->GLB conversion via the local bridge helper
        code = f"""
import sys, os, json
sys.path.insert(0, os.path.dirname(r"{bridge}"))
import video_to_kenshi as vk
pt = vk.run_gvhmr_inference(r"{os.path.abspath(src_path)}", r"{os.path.abspath(out_dir)}", static_cam={repr(not moving_cam)})
rep = vk.check_vitpose_confidence(pt)
with open(os.path.join(r"{os.path.abspath(out_dir)}", "{name}_confidence.json"), "w") as f: json.dump(rep, f, indent=2)
if {repr(bool(strict_conf))} and rep.get("available") and not rep.get("passed"):
    sys.exit("ViTPose confidence gate failed: " + str(rep))
ref_glb = os.path.join(r"{os.path.abspath(out_dir)}", "{name}_ref.glb")
vk.smpl_pt_to_ref_glb(pt, ref_glb, fps=30.0)
"""
        r = subprocess.run([gvhmr_py, "-c", code])
        if r.returncode != 0:
            raise RuntimeError(f"GVHMR video ingest failed (exit {r.returncode})")
        return os.path.join(out_dir, f"{name}_ref.glb"), "video_gvhmr"

    if ext == ".hkx":
        hkx_dir = os.path.join(root, "out", "hkx_tools")
        hkx_py = os.path.join(hkx_dir, ".venv", "Scripts", "python.exe")
        hkx_tool = os.path.join(hkx_dir, "hkx_to_glb.py")
        skel_hkx = os.path.join(hkx_dir, "c0000_skeleton.hkx")
        if not os.path.exists(hkx_tool) or not os.path.exists(hkx_py):
            raise FileNotFoundError("Local HKX bridge not found (expected out/hkx_tools/hkx_to_glb.py)")
        ref_glb = os.path.join(out_dir, f"{name}_ref.glb")
        r = subprocess.run([hkx_py, hkx_tool, os.path.abspath(src_path), skel_hkx, ref_glb])
        if r.returncode != 0:
            raise RuntimeError(f"HKX conversion failed (exit {r.returncode})")
        return ref_glb, "hkx"

    return src_path, "direct"


def run_auto(src_path, out_dir, name=None, race="human_male", mesh=None, skeleton=None,
             kenshi_dir=None, fps=30, amor_window=None, clearance_m=0.035,
             moving_cam=False, strict_conf=False, mirror=False, make_gif=True,
             skip_footskate=False, skip_masked_spans=False, weapon=None):
    """Run the full automated MotionLab cleanup, smoothing, grading & export pipeline."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    clip_name = name or stem
    mesh_path, skel_path = resolve_race_paths(race=race, mesh=mesh, skeleton=skeleton, kenshi_dir=kenshi_dir)

    # Load target Kenshi body
    if mesh_path.lower().endswith(".mesh"):
        m = ogre_load.load_mesh(mesh_path, skeleton_path=skel_path)
    else:
        m = gltf.load_glb(mesh_path)
    if m.skeleton is None:
        raise ValueError(f"Target model has no skeleton: {mesh_path}")
    rm = existing.rigmap_from_skeleton(m)
    if rm is None:
        raise ValueError(f"Unrecognised skeleton in target: {mesh_path}")
    drv = motion.Driver(motion.Rig(m.skeleton, rm))

    report = {
        "name": clip_name,
        "input": os.path.basename(src_path),
        "target_race": race if not mesh else os.path.basename(mesh_path),
        "fps": int(fps),
    }

    # Stage 1: Ingest & synthesize/retarget
    if src_path.lower().endswith(".move.json") or src_path.lower().endswith(".json"):
        spec = passes.mirror_spec(src_path) if mirror else src_path
        clip, tel = passes.synthesize(drv, spec, fps=fps, name=clip_name)
        report["ingest"] = "movespec"
        report["synthesis"] = {
            "beats": tel["beats"],
            "hit_frames_s": tel["hit_frames_s"],
            "pelvis_jerk": round(tel["passes"]["pass4"]["pelvis_jerk"], 1),
        }
    else:
        ref_glb, mode = _ingest_to_ref_glb(src_path, out_dir, clip_name,
                                           moving_cam=moving_cam, strict_conf=strict_conf)
        report["ingest"] = mode
        cur = curves.extract(ref_glb, fps=fps)
        cd = curves.curve_clip(drv, cur, clip_name)
        clip = bake.bake(drv, cd, fps=fps)

    # Stage 2: Skinned torso/head clearance
    report["skinned_clearance"] = sr.refine_clip_skinned_clearance(clip, m, clearance_m=clearance_m)

    # Stage 3: Kovar 5-phase analytical footskate cleanup
    if not skip_footskate:
        report["footskate"] = footskate.cleanup_footskate(clip, m.skeleton)

    # Stage 4: Optional AMOR airborne trajectory optimization
    if amor_window:
        s_w = str(amor_window).strip().lower()
        t0, t1 = (0.0, float(clip.times[-1])) if s_w in ("auto", "all", "full") else [float(x) for x in s_w.split(":")]
        report["amor"] = amor.refine_clip_airborne(clip, m.skeleton, t0, t1)

    # Stage 5: StableMotion geodesic pop / freeze masked span repair
    if not skip_masked_spans:
        report["masked_spans"] = ac.repair_masked_spans(clip, m.skeleton)

    # Stage 6: Multi-pass log-space limb smoothing
    amor.smooth_clip_limbs(clip, m.skeleton, passes=2, sigma=1.0)

    # Stage 7: Layer 2 Recursive Anatomy Critic & Wrist/Elbow Repair
    anat = ac.repair_clip_recursive(clip, m.skeleton)
    report["anatomy"] = {
        "passed": anat["passed"],
        "passes_run": anat["passes_run"],
        "violations_before": anat["before"]["total_violations"],
        "violations_after": anat["after"]["total_violations"],
        "worst_excess_deg": anat["after"]["worst_excess_deg"],
    }

    # Overall PASS/FAIL gate
    report["frames"] = len(clip.times)
    report["length_s"] = round(float(clip.times[-1]), 3)
    report["passed"] = bool(anat["passed"])

    # Export GLB, Kenshi .skeleton, GIF, 6-frame contact sheet & report JSON
    glb_out = os.path.join(out_dir, f"{clip_name}_kenshi.glb")
    gltf.write_glb(glb_out, m, [clip])
    outputs = {"glb": glb_out}

    if skel_path and skel_path.lower().endswith(".skeleton") and os.path.exists(skel_path):
        skel_out = os.path.join(out_dir, f"{clip_name}.skeleton")
        with open(skel_path, "rb") as f:
            sb = f.read()
        anims, _ = kenshi_export.build(glb_out, skel_path, prefix="pza_")
        kenshi_export.write_skeleton(sb, anims, skel_out)
        outputs["skeleton"] = skel_out

    if make_gif:
        gif_out = os.path.join(out_dir, f"{clip_name}_kenshi.gif")
        cn = next(iter(gltf.read_clips(glb_out).values()))
        preview_m = m
        gif_label = clip_name
        w_path = resolve_weapon_path(weapon, kenshi_dir=kenshi_dir) if weapon else None
        if w_path:
            preview_m = attach_weapon_to_model(m, w_path)
            gif_label = f"{clip_name} [{os.path.splitext(os.path.basename(w_path))[0]}]"
            report["preview_weapon"] = os.path.basename(w_path)
        bake.gif_from_clip(preview_m, m.skeleton, cn, float(clip.times[-1]), gif_out, fps=fps, label=gif_label)
        outputs["gif"] = gif_out
        try:
            from PIL import Image
            im = Image.open(gif_out)
            n = getattr(im, "n_frames", 1)
            frs = []
            for k in [int(round(i * (n - 1) / 5)) for i in range(6)]:
                im.seek(k)
                frs.append(im.convert("RGB"))
            w, h = frs[0].size
            sheet = Image.new("RGB", (w * 3, h * 2))
            for idx, f_im in enumerate(frs):
                sheet.paste(f_im, ((idx % 3) * w, (idx // 3) * h))
            sheet_out = os.path.join(out_dir, f"{clip_name}_contact_sheet.png")
            sheet.save(sheet_out)
            outputs["contact_sheet"] = sheet_out
        except ImportError:
            pass

    report["outputs"] = outputs
    rep_out = os.path.join(out_dir, f"{clip_name}_report.json")
    with open(rep_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    outputs["report"] = rep_out

    status = "PASS" if report["passed"] else "WARN"
    print(f"[motionlab auto] {status} {clip_name} ({report['frames']} frames, {report['length_s']}s): "
          f"anatomy viols {report['anatomy']['violations_before']} -> {report['anatomy']['violations_after']}, "
          f"footskate={report.get('footskate', {}).get('max_slide_after_m', 0.0)}m")
    return report
