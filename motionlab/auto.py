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

from . import amor, anatomy_critic as ac, bake, curves, existing, footskate, gltf, grip as grip_hold, kenshi_export, mathx as mx, motion, passes, reference, skinned_retarget as sr, snaps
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
    "naginata":    r"data\items\weapons\mesh\polearm05.mesh",
    "hacker":      r"data\items\weapons\mesh\hacker03_bare.mesh",
    "cleaver":     r"data\items\weapons\mesh\hacker05_bare.mesh",
    "chopper":     r"data\items\weapons\mesh\chopper02_bare.mesh",
    "greataxe":    r"data\items\weapons\mesh\chopper01_bare.mesh",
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
    base_parts = list(base_model.parts) if base_model.parts else [{"material": None, "tri_start": 0, "tri_count": len(base_model.tris)}]
    m.parts = [dict(p) for p in base_parts] + [{"material": None, "tri_start": len(base_model.tris), "tri_count": len(wt)}]
    if base_model.uvs is not None and wm.uvs is not None:
        m.uvs = np.vstack([base_model.uvs, wm.uvs])
    elif base_model.uvs is not None:
        m.uvs = np.vstack([base_model.uvs, np.zeros((len(wv), 2), dtype=base_model.uvs.dtype)])

    extra = dict(base_model.extra_attrs or {})
    if "COLOR_0" in extra and extra["COLOR_0"].shape[1] >= 3:
        body_col = np.asarray(extra["COLOR_0"][:, :3], dtype=np.float32)
    else:
        body_col = np.ones((len(base_model.verts), 3), dtype=np.float32)
    weap_col = np.tile(np.array([[0.74, 0.80, 0.90]], dtype=np.float32), (len(wv), 1))
    extra["COLOR_0"] = np.vstack([body_col, weap_col])
    m.extra_attrs = extra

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


def _ingest_video_gemx(src_path, out_dir, name, moving_cam=False):
    """Video -> skeleton-only .glb through the local GEM-X bridge (out/gemx_bridge/gemx_to_ref.py, run by GEM-X's own Python).
    GEM-X is NVIDIA's capture model on the SOMA body: no SMPL body model is involved."""
    bridge = os.path.join(_repo_root(), "out", "gemx_bridge", "gemx_to_ref.py")
    py = os.environ.get("MOTIONLAB_GEMX_PY")
    if not py and os.path.exists(bridge):
        with open(bridge, "r", encoding="utf-8") as bf:
            for line in bf:
                if line.startswith("GEMX_ROOT ="):
                    py = os.path.join(line.split("=", 1)[1].strip().strip('r"\''), ".venv", "Scripts", "python.exe")
                    break
    if not os.path.exists(bridge) or not py or not os.path.exists(py):
        raise FileNotFoundError("Local GEM-X bridge not configured (set MOTIONLAB_GEMX_PY or install out/gemx_bridge/gemx_to_ref.py)")
    cap_dir = os.path.join(os.path.abspath(out_dir), name + "_gemx")
    ref_glb = os.path.join(os.path.abspath(out_dir), f"{name}_ref.glb")
    for args in (["capture", os.path.abspath(src_path), cap_dir] + (["--moving"] if moving_cam else []),
                 ["convert", os.path.join(cap_dir, "motion.pt"), ref_glb]):
        r = subprocess.run([py, "-I", bridge] + args)
        if r.returncode != 0:
            raise RuntimeError(f"GEM-X video ingest failed at '{args[0]}' (exit {r.returncode})")
    return ref_glb, "video_gemx"


def _ingest_to_ref_glb(src_path, out_dir, name, moving_cam=False, strict_conf=False, capture=None):
    """Convert .mp4/.mov (via a local capture bridge: GVHMR, or GEM-X with capture="gemx" / MOTIONLAB_CAPTURE=gemx)
    or .hkx (via local hkx_to_glb) to a skeleton-only .glb."""
    ext = os.path.splitext(src_path)[1].lower()
    root = _repo_root()

    if ext in (".mp4", ".mov", ".mkv", ".avi"):
        capture = (capture or os.environ.get("MOTIONLAB_CAPTURE") or "gvhmr").lower()
        if capture not in ("gvhmr", "gemx"):
            raise ValueError(f"unknown video capture tool '{capture}' (gvhmr or gemx)")
        if capture == "gemx":
            return _ingest_video_gemx(src_path, out_dir, name, moving_cam=moving_cam)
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

    if ext == ".bvh":
        from . import bvh
        ref_glb = os.path.join(out_dir, f"{name}_ref.glb")
        bvh.bvh_to_ref_glb(src_path, ref_glb, clip_name=name)
        return ref_glb, "bvh"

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


# how far the skin is from each joint (metres): what a body that is down rests on. FOOT_JOINT_CLEAR: a planted foot's
# lowest joint above the floor.
BODY_RADIUS = {"hips": 0.12, "spine": 0.11, "chest": 0.11, "head": 0.10, "l_thigh": 0.10, "r_thigh": 0.10, "l_knee": 0.06,
               "r_knee": 0.06, "l_shoulder": 0.06, "r_shoulder": 0.06, "l_elbow": 0.04, "r_elbow": 0.04, "l_hand": 0.03, "r_hand": 0.03}
FOOT_JOINT_CLEAR = 0.02


def _orient_and_ground_clip(clip, sk, auto_front=False, per_frame_ground=True, lock_stance_legs=False):
    """Ground a clip's standing foot height to the skeleton's rest-pose floor (eliminating
    GVHMR/camera-space vertical hover offsets in exported Kenshi .skeletons) and optionally
    rotate root 180 deg around Y if the subject starts facing -Z (so previews and in-game
    idles face +Z front 3/4 under the key light)."""
    from . import mathx as mx, reference

    roles_map = reference.roles(sk)
    n_bones = len(sk.names)
    T = len(clip.times)
    if T == 0 or 0 not in clip.tracks or "t" not in clip.tracks[0]:
        return {"grounded": False, "flipped_front": False}

    def _fk_frame(fi):
        W = [None] * n_bones
        for bi in range(n_bones):
            tr = clip.tracks.get(bi, {})
            t = tr["t"][fi] if "t" in tr else sk.rest_t[bi]
            q = tr["r"][fi] if "r" in tr else sk.rest_q[bi]
            s = tr["s"][fi] if "s" in tr else sk.rest_s[bi]
            M = mx.trs(t, q, s)
            p = sk.parents[bi]
            W[bi] = M if p < 0 else (W[p] @ M)
        return W

    # 1. Auto front-facing (+Z): check frame-0 shoulder line (L -> R crossed with +Y points forward)
    flipped = False
    if auto_front and "l_shoulder" in roles_map and "r_shoulder" in roles_map and "r" in clip.tracks[0]:
        W0 = _fk_frame(0)
        p_ls = W0[roles_map["l_shoulder"]][:3, 3]
        p_rs = W0[roles_map["r_shoulder"]][:3, 3]
        fwd = np.cross(p_ls - p_rs, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        fn = float(np.linalg.norm(fwd))
        side = snaps.path(clip, sk, roles_map["l_shoulder"]) - snaps.path(clip, sk, roles_map["r_shoulder"])
        faces = side[:, 0] / np.maximum(np.hypot(side[:, 0], side[:, 2]), 1e-9)       # +1 = to +Z, -1 = away
        turn = fn > 1e-5 and (fwd[2] / fn) < -0.35 and float(np.mean(faces < 0.0)) > 0.5      # it may only START turned away
        go = float(clip.tracks[0]["t"][-1][2] - clip.tracks[0]["t"][0][2])
        if auto_front == "travel" and abs(go) > 0.5 and abs(faces[-1]) > 0.35 and go * faces[-1] > 0:
            turn = go < 0              # a game move that goes somewhere and ends facing there: that way is its front
        if turn:
            q_flip = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float64)
            rt0 = sk.rest_t[0]
            tr0 = np.asarray(clip.tracks[0]["t"], dtype=np.float64).copy()
            tr0[:, 0] = 2.0 * rt0[0] - tr0[:, 0]
            tr0[:, 2] = 2.0 * rt0[2] - tr0[:, 2]
            clip.tracks[0]["t"] = tr0
            qr0 = np.asarray(clip.tracks[0]["r"], dtype=np.float64).copy()
            for k in range(T):
                qr0[k] = mx.q_mul(q_flip, qr0[k])
            clip.tracks[0]["r"] = qr0
            flipped = True

    # 2. Optional stance-leg lock (for standing upper-body idles: eliminates knee twitch / leg drift)
    legs_locked = False
    leg_roles = [r for r in ("l_thigh", "l_calf", "l_foot", "l_toe", "r_thigh", "r_calf", "r_foot", "r_toe")
                 if r in roles_map]
    if lock_stance_legs and leg_roles:
        for r in leg_roles:
            bi = roles_map[r]
            if bi in clip.tracks and "r" in clip.tracks[bi]:
                q_rest = np.asarray(sk.rest_q[bi], dtype=np.float64)
                qr = np.asarray(clip.tracks[bi]["r"], dtype=np.float64).copy()
                for k in range(T):
                    qk = qr[k]
                    if np.dot(qk, q_rest) < 0:
                        qk = -qk
                    qr[k] = mx.norm(0.88 * q_rest + 0.12 * qk)
                clip.tracks[bi]["r"] = qr
        tr0 = np.asarray(clip.tracks[0]["t"], dtype=np.float64).copy()
        tr0[:, 0] = sk.rest_t[0][0]
        tr0[:, 2] = sk.rest_t[0][2]
        clip.tracks[0]["t"] = tr0
        legs_locked = True

    # 3. Ground-level root Y normalization via exact FK lowest foot height:
    # - Always removes static vertical hover (p05 -> rest_foot_y)
    # - On grounded clips (per_frame_ground=True), pins every grounded frame (within 22cm of floor)
    #   to rest_foot_y with 5-frame smoothing so feet NEVER float or sink mid-clip!
    foot_roles = [r for r in ("l_foot", "r_foot", "l_toe", "r_toe") if r in roles_map]
    y_shift = 0.0
    max_float_after = 0.0
    body_down_frames = 0
    if foot_roles:
        W_rest = [None] * n_bones
        for bi in range(n_bones):
            M = mx.trs(sk.rest_t[bi], sk.rest_q[bi], sk.rest_s[bi])
            p = sk.parents[bi]
            W_rest[bi] = M if p < 0 else (W_rest[p] @ M)
        rest_foot_y = min(float(W_rest[roles_map[r]][1, 3]) for r in foot_roles)

        # A body that sits, lies or rolls rests on its hips, back or hands, not on its feet: the height of its lowest
        # body point (joint height less the flesh round it) is measured too, with the floor at the feet's rest height.
        body_roles = [(roles_map[r], rad) for r, rad in BODY_RADIUS.items() if r in roles_map]
        floor_y = rest_foot_y - FOOT_JOINT_CLEAR
        min_ys = np.empty(T, dtype=np.float64); body_low = np.full(T, np.inf); hips_y = np.zeros(T)
        for fi in range(T):
            W = _fk_frame(fi)
            min_ys[fi] = min(float(W[roles_map[r]][1, 3]) for r in foot_roles)
            if body_roles: body_low[fi] = min(float(W[bi][1, 3]) - rad for bi, rad in body_roles)
            if "hips" in roles_map: hips_y[fi] = float(W[roles_map["hips"]][1, 3])
        clip_floor_y = float(np.percentile(min_ys, 5))
        y_shift = clip_floor_y - rest_foot_y

        tr0 = np.asarray(clip.tracks[0]["t"], dtype=np.float64).copy()
        if per_frame_ground:
            raw_off = np.where((min_ys - clip_floor_y) < 0.22, min_ys - rest_foot_y, y_shift)
            if body_roles and "hips" in roles_map:
                body_off = body_low - floor_y                     # the drop that rests the lowest body point on the floor
                low_pt = np.minimum(body_low, min_ys - FOOT_JOINT_CLEAR)
                x = np.clip((0.65 - (hips_y - low_pt)) / 0.20, 0.0, 1.0); down = x * x * (3 - 2 * x)
                if T >= 9:
                    k9 = np.hanning(9); k9 /= k9.sum()
                    down = np.convolve(np.pad(down, 4, mode="edge"), k9, mode="valid")
                rest_off = np.minimum(body_off, min_ys - rest_foot_y)   # the drop that rests the lowest point of all, feet too
                raw_off = raw_off + down * (rest_off - raw_off)   # down: that point decides, not a foot in the air
                raw_off = np.minimum(raw_off, rest_off)           # and nothing is ever pulled under the floor
                body_down_frames = int((down > 0.5).sum())
            if T >= 5:
                kern = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
                pad = np.pad(raw_off, (2, 2), mode="edge")
                smooth_off = np.convolve(pad, kern, mode="valid")
            else:
                smooth_off = raw_off
            tr0[:, 1] -= smooth_off
            clip.tracks[0]["t"] = tr0
            rem = []
            for fi in range(0, T, max(1, T // 30)):
                W = _fk_frame(fi)
                rem.append(min(float(W[roles_map[r]][1, 3]) for r in foot_roles) - rest_foot_y)
            max_float_after = float(max(abs(v) for v in rem)) if rem else 0.0
        elif abs(y_shift) > 0.005:
            tr0[:, 1] -= y_shift
            clip.tracks[0]["t"] = tr0

    return {
        "grounded": bool(foot_roles),
        "per_frame_ground": bool(per_frame_ground and foot_roles),
        "legs_locked": legs_locked,
        "y_shift_removed_m": round(float(y_shift), 4),
        "max_foot_float_after_m": round(float(max_float_after), 4),
        "body_down_frames": body_down_frames,
        "flipped_front": flipped,
    }


LOOSE = 40.0      # degrees a handle may turn in the fist when a clip carries its own weapon


def _trim_clip(clip, t_start, t_end):
    """Slice a MotionLab Clip in-place to `[t_start, t_end]` seconds and re-zero time."""
    t0 = np.asarray(clip.times, dtype=np.float64)
    a = 0.0 if t_start is None else float(t_start)
    b = float(t0[-1]) if t_end is None else float(t_end)
    keep = (t0 >= a - 1e-6) & (t0 <= b + 1e-6)
    if int(keep.sum()) < 4:
        raise ValueError(f"Trim window [{a}, {b}] leaves fewer than 4 frames (clip length {t0[-1]:.2f}s)")
    clip.times = t0[keep] - t0[keep][0]
    for tr in clip.tracks.values():
        for k in list(tr.keys()):
            tr[k] = np.asarray(tr[k])[keep]


def render_contact_sheet_fast(model, sk, clip_chans, length_s, out_path=None, label=None, size=(420, 320)):
    """Render a 6-frame 3x2 contact sheet directly (without encoding all frames of a full GIF).
    Used in `--cloud` / serverless mode (~0.25s instead of multi-second GIF rendering).
    """
    from PIL import Image, ImageDraw
    from . import render

    lo, hi = model.bounds()
    h = max(float(hi[1] - lo[1]), 0.3)
    centre = np.array([0.0, 0.50 * h, 0.0])
    dist = max(1.45 * float(np.linalg.norm(hi - lo)), 2.35 * h)
    cam = render.Camera(centre, 38.0, 15.0, dist, size=size)
    R = render.Renderer(model, cam, ss=2)
    r0 = sk.parents.index(-1)
    x0 = sk.world(bake.sample_read_clip(sk, clip_chans, 0.0))[r0][:3, 3]
    y_rest = float(sk.world_rest()[r0][1, 3])
    sample_ts = np.linspace(0.0, max(float(length_s), 1e-3), 6)
    frames = []
    for idx, tt in enumerate(sample_ts):
        W = sk.world(bake.sample_read_clip(sk, clip_chans, float(tt)))
        P, N = model.skin(W)
        d = W[r0][:3, 3] - x0
        dy = float(W[r0][1, 3]) - y_rest
        d[1] = 0.0
        lift = max(0.0, dy - 0.1 * h)
        if float(np.abs(d).max()) > 1e-6 or lift > 0:
            P = P - d - np.array([0.0, lift, 0.0])
        im = R.frame(P, N, ground_y=-lift, ground_offset=(float(d[0]), float(d[2])))
        dr = ImageDraw.Draw(im)
        tag = f"#{idx + 1}  t={tt:.2f}s" if not label else f"{label}  |  t={tt:.2f}s"
        dr.text((10, 8), tag, fill=(38, 32, 26))
        frames.append(im)
    w, h_im = frames[0].size
    sheet = Image.new("RGB", (w * 3, h_im * 2))
    for idx, f_im in enumerate(frames):
        sheet.paste(f_im, ((idx % 3) * w, (idx // 3) * h_im))
    if out_path is None:
        import io
        buf = io.BytesIO()
        sheet.save(buf, format="PNG")
        return buf.getvalue()
    sheet.save(out_path)
    return out_path


def run_auto(src_path, out_dir, name=None, race="human_male", mesh=None, skeleton=None,
             kenshi_dir=None, fps=30, amor_window=None, clearance_m=0.035,
             moving_cam=False, strict_conf=False, capture=None, mirror=False, make_gif=True,
             skip_footskate=False, skip_masked_spans=False, weapon=None,
             blend_idle=0.0, idle_pose="idle_stand_relax", loop=False, grip=None,
             lock_stance_legs=False, two_hands="source", handle=None, own_weapon=False, smooth=2, pace=None, lead_edge=None,
             likeness="report", hinges=True, apply_balance=False, balance_strength=0.65,
             hip_footwork=None, hip_footwork_strength=0.60,
             director="off", director_window=None, blade_len=None, skill=None,
             turntable=False, check_armor=None,
             trim=None, cloud_mode=False, mesh_bytes=None, skel_bytes=None):
    """Run the full automated MotionLab cleanup, smoothing, grading & export pipeline.

    likeness: "report" (default) scores the written .skeleton against Kenshi's own clips and puts the result in the
    report; "strict" also raises LikenessFailed when a knee or elbow leaves its hinge; "off" skips it.
    hinges: put knees and elbows back on their one axis as the last step (hinge.py); hands, feet and weapon stay.
    lead_edge: None (default) lets a two-handed bladed sheet turn it on; False keeps it off whatever the sheet says;
    True, a number of degrees or (degrees, seconds) turns it on as described at the step itself.
    hip_footwork: the hip-pivot / lean / footwork pass (locomotion_physics.py). None (default) = on for a move sheet
    (.move.json: a move written here), off for anything brought over (a captured clip, a re-export, a get-up), which
    comes out as it went in. True / False turn it on / off whatever the input is.
    report["anatomy"] is always the grade of the clip as it is written; "violations_after_repair" keeps what the
    repair step alone had reached.
    cloud_mode: skips full-frame CPU GIF encoding and renders a fast 6-frame `contact_sheet.png` + WebGL `.glb`."""
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(src_path))[0]
    clip_name = name or stem
    if cloud_mode:
        make_gif = False

    # Load target Kenshi body (from in-memory byte blobs in serverless cloud mode, or disk paths locally)
    if mesh_bytes is not None:
        m = ogre_load.load_mesh(mesh_bytes, skeleton_path=skel_bytes, name=race or "cloud_body")
        mesh_path, skel_path = None, None
    else:
        mesh_path, skel_path = resolve_race_paths(race=race, mesh=mesh, skeleton=skeleton, kenshi_dir=kenshi_dir)
        if mesh_path.lower().endswith(".mesh"):
            m = ogre_load.load_mesh(mesh_path, skeleton_path=skel_path)
        else:
            m = gltf.load_glb(mesh_path)
    if m.skeleton is None:
        raise ValueError(f"Target model has no skeleton: {mesh_path or race}")
    grip_hold.seat(m.skeleton)   # the weapon bone's place is the game's hold, not its rest place at the wrist
    rm = existing.rigmap_from_skeleton(m)
    if rm is None:
        raise ValueError(f"Unrecognised skeleton in target: {mesh_path or race}")
    drv = motion.Driver(motion.Rig(m.skeleton, rm))

    report = {
        "name": clip_name,
        "input": os.path.basename(src_path),
        "target_race": race if not mesh else os.path.basename(mesh_path),
        "fps": int(fps),
    }

    # Stage 1: Ingest & synthesize/retarget
    held = None
    synth_spec = None
    synth_tel = None
    if src_path.lower().endswith(".move.json") or src_path.lower().endswith(".json"):
        synth_spec = passes.mirror_spec(src_path) if mirror else src_path
        spec_loaded = passes.load_spec(synth_spec)
        armed_grips = [b.get("grip", "none") for b in spec_loaded["beats"] if b.get("grip", "none") != "none"]
        is_pole_spec = (spec_loaded.get("weapon", {}).get("grip_sep", 0.1) >= 0.35) or ("pole" in str(weapon or clip_name).lower())
        is_blunt_spec = any(x in str(weapon or clip_name).lower() for x in ("club", "blunt"))
        if grip is None and armed_grips:
            if all(g == "2h" for g in armed_grips):
                grip = "2h"
                if two_hands == "source":
                    two_hands = "always"
                if handle is None:
                    handle = "pole" if is_pole_spec else "sword"
                if lead_edge is None and not is_blunt_spec:
                    lead_edge = True
            elif any(g == "2h" for g in armed_grips):
                grip = "2h"
                if handle is None:
                    handle = "pole" if is_pole_spec else "sword"
                if lead_edge is None and not is_blunt_spec:
                    lead_edge = True
        clip, synth_tel = passes.synthesize(drv, synth_spec, fps=fps, name=clip_name)
        report["ingest"] = "movespec"
        report["synthesis"] = {
            "beats": synth_tel["beats"],
            "hit_frames_s": synth_tel["hit_frames_s"],
            "pelvis_jerk": round(synth_tel["passes"]["pass4"]["pelvis_jerk"], 1),
        }
        if armed_grips and not any("left_hand_weapon" in w for w in synth_tel["warnings"]):
            from . import weapon_arm
            held = weapon_arm.held(clip, m.skeleton)
    else:
        ref_glb, mode = _ingest_to_ref_glb(src_path, out_dir, clip_name,
                                           moving_cam=moving_cam, strict_conf=strict_conf, capture=capture)
        report["ingest"] = mode
        cur = curves.extract(ref_glb, fps=fps)
        cd = curves.curve_clip(drv, cur, clip_name)
        clip = bake.bake(drv, cd, fps=fps)

    if trim is not None:
        if isinstance(trim, str):
            pts_t = trim.split(":")
            t_a = float(pts_t[0]) if pts_t[0].strip() else None
            t_b = float(pts_t[1]) if len(pts_t) > 1 and pts_t[1].strip() else None
        else:
            t_a, t_b = trim
        _trim_clip(clip, t_a, t_b)
        report["trim_s"] = [t_a, t_b]

    # Stage 2: Skinned torso/head clearance
    report["skinned_clearance"] = sr.refine_clip_skinned_clearance(clip, m, clearance_m=clearance_m)

    # Stage 3: Kovar 5-phase analytical footskate cleanup
    if not skip_footskate:
        report["footskate"] = footskate.cleanup_footskate(clip, m.skeleton)

    # Stage 4: Optional AMOR airborne trajectory optimization (`auto` detects true airborne flights!)
    has_active_amor = False
    if amor_window:
        s_w = str(amor_window).strip().lower()
        if s_w == "auto":
            report["amor"] = amor.refine_clip_airborne_auto(clip, m.skeleton)
            has_active_amor = report["amor"].get("flights_refined", 0) > 0
        else:
            t0, t1 = (0.0, float(clip.times[-1])) if s_w in ("all", "full") else [float(x) for x in s_w.split(":")]
            report["amor"] = amor.refine_clip_airborne(clip, m.skeleton, t0, t1)
            has_active_amor = True

    # Stage 5: StableMotion geodesic pop / freeze masked span repair
    if not skip_masked_spans:
        report["masked_spans"] = ac.repair_masked_spans(clip, m.skeleton)

    # Stage 6: Multi-pass log-space limb smoothing
    if smooth: amor.smooth_clip_limbs(clip, m.skeleton, passes=int(smooth), sigma=1.0)
    slid = False
    if own_weapon and held is None and "r_q_prop_w" in cur:
        from . import weapon_arm
        slid = weapon_arm.to_right_hand(cur) or own_weapon == "free"      # "free": a club has no edge to lead with
    if own_weapon and held is None and handle == "source":
        a = np.array(cur["l_on_prop"]); near = np.hypot(a[:, 0], a[:, 2]) < 0.16
        if not near.any(): raise ValueError("the clip never has its left hand on the weapon")
        best = float(np.median(a[near, 1])); handle = (best, best - 0.08, best + 0.08); report["left_hand_on_weapon_m"] = round(best, 2)
    own = None
    if own_weapon and held is None:
        from . import weapon_arm
        if "r_q_prop_w" not in cur: raise ValueError(f"{src_path} has no weapon bone to follow")
        own = weapon_arm.from_source(clip, m.skeleton, cur)
    elif held:      # a sheet: the right arm chosen again for the weapon where the sheet has it, inside its joint limits
        report["weapon_arm"] = weapon_arm.settle(clip, m.skeleton, target=held)
        if synth_spec is not None and two_hands != "always":
            report["offhand_arm"] = weapon_arm.settle_offhand(clip, m.skeleton)

    roles_ = reference.roles(m.skeleton)
    # Stage 7: Layer 2 Recursive Anatomy Critic & Wrist/Elbow Repair
    hands = {s: roles_[s + "_hand"] for s in "lr" if s + "_hand" in roles_}
    before = {s: snaps.jumps(clip, m.skeleton, b) for s, b in hands.items()}
    anat = ac.repair_clip_recursive(clip, m.skeleton)
    if len(hands) == 2:      # the repair turns single frames; no hand may jump more after it than before it
        report["arms_eased"] = snaps.ease_arms(clip, m.skeleton, before, lambda: ac.repair_clip_recursive(clip, m.skeleton),
                                               lambda: ac.grade_clip(clip, m.skeleton)["total_violations"])
        after = ac.grade_clip(clip, m.skeleton, margin_deg=5.0)
        anat = dict(anat, after=after, passed=after["passed"])
    if own:      # a clip that carries its own weapon: the right arm holds ours just as it holds that one. After the repair, which would
        held, edge_to, pole_to = own      # turn a high swing's shoulder back into its limits and take the blade along (95 degrees, measured)
        report["weapon_arm"] = weapon_arm.settle(clip, m.skeleton, target=held, edge_to=None if slid else edge_to, pole_to=pole_to, loose=LOOSE)
    report["anatomy"] = {
        "passed": anat["passed"],
        "passes_run": anat["passes_run"],
        "violations_before": anat["before"]["total_violations"],
        "violations_after": anat["after"]["total_violations"],
        "worst_excess_deg": anat["after"]["worst_excess_deg"],
    }

    # Stage 7.5: Auto front-facing (+Z) for GVHMR clips + per-frame FK foot-to-floor grounding
    # so exported Kenshi .skeletons never float above the ground plane and previews face the key light.
    is_gvhmr = (report.get("ingest") in ("video_gvhmr", "video_gemx")) or os.path.basename(src_path).lower().endswith("_ref.glb")
    report["grounding"] = _orient_and_ground_clip(
        clip, m.skeleton, auto_front="travel" if is_gvhmr and report.get("ingest") not in ("video_gvhmr", "video_gemx") else is_gvhmr,
        per_frame_ground=not has_active_amor,
        lock_stance_legs=bool(lock_stance_legs),
    )

    # Stage 7.55: Cascadeur-style Grounded ZMP Balance + Active Ragdoll Hip-Pivot / Footwork Physics
    from . import balance as bal_mod
    w_kind_hint = (pace.get("kind") if isinstance(pace, dict) else None) or weapon
    if hip_footwork is None:
        hip_footwork = synth_spec is not None
    if hip_footwork and not lock_stance_legs:
        from . import locomotion_physics as lp_mod
        lp_rep = lp_mod.refine_hip_and_footwork(
            clip, m.skeleton, weapon=w_kind_hint, strength=float(hip_footwork_strength), loop=True if loop else None
        )
        report["hip_footwork"] = lp_rep
        report["balance"] = lp_rep.get("balance") or bal_mod.grade_balance(clip, m.skeleton, weapon=w_kind_hint)
    elif apply_balance:
        from . import locomotion_physics as lp_mod
        report["balance"] = bal_mod.refine_clip_balance(
            clip, m.skeleton, strength=float(balance_strength), weapon=w_kind_hint,
            ends="wrap" if (loop or lp_mod.is_loop(clip, m.skeleton)) else "fade"      # a loop stays closed, a one-shot keeps its ends
        )
    else:
        report["balance"] = bal_mod.grade_balance(clip, m.skeleton, weapon=w_kind_hint)

    # Stage 7.6: Optional hand-grip / 2H off-hand IK lock + seamless idle blending / loop closure
    # Also always enforce the Bip01 Prop2 palm-lock quality gate when a preview weapon is attached.
    if two_hands == "always" and grip not in (None, "2h"):
        raise ValueError(f"--two-hands always needs --grip 2h, not {grip}")
    effective_grip = grip or ("2h" if two_hands == "always" else ("1h" if (weapon and not held and not own_weapon) else None))
    if effective_grip or (blend_idle and float(blend_idle) > 0.0) or loop:
        from . import polish
        if effective_grip:
            report["grip"] = polish.apply_hand_grip(clip, m.skeleton, grip=effective_grip, hands=two_hands, wrists=not held,
                                                    handle=handle or ("pole" if "polearm" in str(weapon).lower() else "sword"))
        if loop:
            report["loop"] = polish.close_loop(clip, m.skeleton)
        if blend_idle and float(blend_idle) > 0.0:
            report["idle_blend"] = polish.blend_to_idle(
                clip, m.skeleton, skel_path=skel_path, idle_name=idle_pose, blend_s=float(blend_idle)
            )

    if director and str(director).strip().lower() != "off":
        from . import strike_director as sd
        c_s, t_s = None, None
        if director_window:
            if isinstance(director_window, (list, tuple)) and len(director_window) == 2:
                c_s, t_s = float(director_window[0]), float(director_window[1])
            elif isinstance(director_window, str) and ":" in director_window:
                a_s, b_s = director_window.split(":", 1)
                c_s = float(a_s) if a_s.strip() else None
                t_s = float(b_s) if b_s.strip() else None
        blen = float(blade_len) if blade_len else sd.default_blade_length(weapon)
        report["strike_director"] = sd.apply_strike_director(
            clip, m.skeleton, intent=str(director), chamber_s=c_s, thrust_s=t_s, blade_len=blen
        )

    if lead_edge:      # a cut nobody recorded: the handle rolls in the fist so the edge goes first
        from . import weapon_arm
        # True: up to 75 degrees (a written move, whose grip is meant). A number: that many degrees at most; 180 for a move
        # captured from video, where nothing says how the handle sat in the fist.
        # A pair (degrees, seconds): only from that moment of the clip on (the blow, not the lift before it).
        if lead_edge is True: report["edge"] = weapon_arm.lead_edge(clip, m.skeleton)
        elif isinstance(lead_edge, (list, tuple)): report["edge"] = weapon_arm.lead_edge(clip, m.skeleton, most=float(lead_edge[0]), since=float(lead_edge[1]))
        else: report["edge"] = weapon_arm.lead_edge(clip, m.skeleton, most=float(lead_edge))

    if pace is not None:      # an attack for the game: its own clock (pace.retime takes the same words)
        from . import pace as pc
        report["pace"] = pc.retime(clip, m.skeleton, **pace)

    if skill is not None:     # skill-tier form & timing scaler (10=novice, 50=veteran, 90=master)
        from . import skill_tier
        report["skill_tier"] = skill_tier.apply_skill_tier(clip, m.skeleton, skill=int(skill), fps=fps)

    if hinges:      # last of all: no later step may turn a thigh, shin, upper arm or forearm
        from . import hinge
        report["hinges"] = hinge.repair_clip(clip, m.skeleton)
        # Keep the non-weapon left wrist inside its anatomical manifold if hinge unrolling shifted it
        if synth_spec is not None and two_hands != "always" and "l_hand" in roles_:
            from . import weapon_arm
            bi_lh = roles_["l_hand"]
            if bi_lh in clip.tracks and "r" in clip.tracks[bi_lh]:
                pri_r = ac.load_prior()["roles"]
                rest_lh = mx.q_to_m3(m.skeleton.rest_q[bi_lh])
                lim_lh = ac._role_bounds("l_hand", pri_r, 0.0)
                rels = np.array([mx.q_to_m3(mx.norm(q)) for q in clip.tracks[bi_lh]["r"]])
                clamped = weapon_arm._inside(rels, rest_lh, lim_lh)
                clip.tracks[bi_lh]["r"] = amor.unroll_quaternions(np.array([mx.m3_to_q(M) for M in clamped]))

    # The grade that counts is the one of the clip as it is written: every later step (grounding, footwork, grip,
    # pace, hinges) has run by now. What the repair step alone had reached stays beside it.
    from . import mesh_clearance as mc
    report["shoulder_twist"] = mc.check_and_clamp_shoulder_twist(clip, m.skeleton, max_twist_deg=75.0, clamp=False)
    if check_armor and os.path.exists(check_armor):
        from . import strike_director as sd
        am = ogre_load.load_mesh(check_armor, skeleton_path=skel_path) if check_armor.lower().endswith(".mesh") else gltf.load_glb(check_armor)
        blen_chk = float(blade_len) if blade_len else sd.default_blade_length(weapon)
        report["armor_clearance"] = mc.check_clip_mesh_clearance(clip, m.skeleton, am, blade_len=blen_chk)

    final_anat = ac.grade_clip(clip, m.skeleton, margin_deg=5.0)
    anat = dict(anat, after=final_anat, passed=final_anat["passed"])
    report["anatomy"]["violations_after_repair"] = report["anatomy"]["violations_after"]
    report["anatomy"]["passed"] = final_anat["passed"]
    report["anatomy"]["violations_after"] = final_anat["total_violations"]
    report["anatomy"]["worst_excess_deg"] = final_anat["worst_excess_deg"]

    # Automatic FCS Combat Technique Classification (+ closed-loop beat choreographer feedback for .move.json)
    from . import combat_eval
    eff_w_kind = (pace.get("kind") if isinstance(pace, dict) and pace.get("kind") else None) or weapon or (
        "unarmed" if not (held or own_weapon or grip in ("1h", "2h")) else "katana"
    )
    report["combat_technique"] = combat_eval.classify_combat_clip(clip, m.skeleton, weapon_kind=eff_w_kind)
    if synth_spec is not None:
        report["choreography"] = combat_eval.choreograph_feedback(
            synth_spec, clip, m.skeleton, synthesis_tel=synth_tel, weapon_kind=eff_w_kind
        )

    # Overall PASS/FAIL gate
    report["frames"] = len(clip.times)
    report["length_s"] = round(float(clip.times[-1]), 3)
    report["passed"] = bool(anat["passed"])

    # Export GLB, optional armed preview GLB, Kenshi .skeleton, GIF, 6-frame contact sheet & report JSON
    glb_out = os.path.join(out_dir, f"{clip_name}_kenshi.glb")
    gltf.write_glb(glb_out, m, [clip])
    outputs = {"glb": glb_out}

    w_path = resolve_weapon_path(weapon, kenshi_dir=kenshi_dir) if (weapon and not mesh_bytes) else None
    preview_m = m
    gif_label = clip_name
    if w_path:
        preview_m = attach_weapon_to_model(m, w_path)
        gif_label = f"{clip_name} [{os.path.splitext(os.path.basename(w_path))[0]}]"
        report["preview_weapon"] = os.path.basename(w_path)
        armed_glb_out = os.path.join(out_dir, f"{clip_name}_armed.glb")
        gltf.write_glb(armed_glb_out, preview_m, [clip])
        outputs["armed_glb"] = armed_glb_out

    sb = bytes(skel_bytes) if skel_bytes is not None else (
        open(skel_path, "rb").read() if (skel_path and skel_path.lower().endswith(".skeleton") and os.path.exists(skel_path)) else None
    )
    if sb is not None:
        skel_out = os.path.join(out_dir, f"{clip_name}.skeleton")
        anims, _ = kenshi_export.build(glb_out, sb, prefix="pza_", fps=60.0 if pace is not None else 30.0)
        kenshi_export.write_skeleton(sb, anims, skel_out)
        outputs["skeleton"] = skel_out
        if likeness != "off":
            # Does the written file move like Kenshi: hinges that stay hinges, postures and speeds Kenshi's clips reach
            from . import likeness as lk
            try:
                table = lk.load_prior()
                armed = bool(held or own_weapon or weapon or grip in ("1h", "2h"))
                res = next(iter(lk.score_file(skel_out, table, armed=armed).values()))
                report["likeness"] = lk.report(res, table)
            except lk.LikenessError as e:
                report["likeness"] = {"verdict": "not checked", "why": [str(e)]}

    if make_gif or cloud_mode or turntable:
        cn = next(iter(gltf.read_clips(glb_out).values()))
        if turntable:
            try:
                from . import sweep as sw_mod
                tt_out = os.path.join(out_dir, f"{clip_name}_turntable_6view.png")
                tt_p, tt_t = sw_mod.render_turntable_6view(preview_m, m.skeleton, cn, float(clip.times[-1]), tt_out, label=gif_label)
                outputs["turntable_6view"] = tt_p
                report["turntable_peak_s"] = tt_t
            except ImportError:
                pass
        if make_gif:
            gif_out = os.path.join(out_dir, f"{clip_name}_kenshi.gif")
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
        else:
            try:
                sheet_out = os.path.join(out_dir, f"{clip_name}_contact_sheet.png")
                render_contact_sheet_fast(preview_m, m.skeleton, cn, float(clip.times[-1]), sheet_out, label=gif_label)
                outputs["contact_sheet"] = sheet_out
            except ImportError:
                pass

    report["outputs"] = outputs
    rep_out = os.path.join(out_dir, f"{clip_name}_report.json")
    with open(rep_out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    outputs["report"] = rep_out

    lik = report.get("likeness")
    if lik:
        print(f"[motionlab auto] likeness {lik['verdict'].upper()}: " + "; ".join(lik["why"] or ["inside Kenshi's ranges"]))
        if likeness == "strict" and lik["verdict"] == "fail":
            from . import likeness as lk
            raise lk.LikenessFailed(f"{clip_name}: " + "; ".join(lik["why"]) + f" (files written, report {rep_out})")
    status = "PASS" if report["passed"] else "WARN"
    print(f"[motionlab auto] {status} {clip_name} ({report['frames']} frames, {report['length_s']}s): "
          f"anatomy viols {report['anatomy']['violations_before']} -> {report['anatomy']['violations_after']}, "
          f"footskate={report.get('footskate', {}).get('max_slide_after_m', 0.0)}m")
    return report


def run_auto_batch(src_path, out_dir, races="all", **kwargs):
    """Run `run_auto` across multiple Kenshi race bodies (with per-race skinned clearance!)
    and write `<out_dir>/batch_report.json`.
    """
    if isinstance(races, str):
        r_str = races.strip().lower()
        race_list = list(RACE_PRESETS.keys()) if r_str == "all" else [r.strip() for r in races.split(",") if r.strip()]
    else:
        race_list = list(races)
    os.makedirs(out_dir, exist_ok=True)
    # Optimization: if input is a video, ingest once into out_dir and reuse the ref GLB across all races
    batch_src = src_path
    if os.path.splitext(src_path)[1].lower() in (".mp4", ".mov", ".mkv", ".avi") and len(race_list) > 1:
        stem = kwargs.get("name") or os.path.splitext(os.path.basename(src_path))[0]
        batch_src, _ = _ingest_to_ref_glb(
            src_path, out_dir, stem,
            moving_cam=bool(kwargs.get("moving_cam", False)),
            strict_conf=bool(kwargs.get("strict_conf", False)),
            capture=kwargs.get("capture"),
        )
    results = {}
    for idx, rc in enumerate(race_list):
        sub_dir = os.path.join(out_dir, rc)
        kw = dict(kwargs)
        # Only generate GIF on the primary race unless explicitly asked, keeping 6-race bakes fast
        if idx > 0 and "make_gif" not in kwargs:
            kw["make_gif"] = False
            kw["cloud_mode"] = True
        results[rc] = run_auto(batch_src, sub_dir, race=rc, **kw)
    summary = {
        "input": os.path.basename(src_path),
        "races": race_list,
        "all_passed": all(r.get("passed", False) for r in results.values()),
        "results": results,
    }
    bp = os.path.join(out_dir, "batch_report.json")
    with open(bp, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary
