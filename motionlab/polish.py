"""motionlab.polish - Seamless idle entry/exit blending, loop closure, and hand-grip / 2H off-hand IK polish.

Author: PZA. Licence: GPLv3 or later.

Pure-numpy post-processing passes for Kenshi Bip01 clips:
  1. blend_to_idle(): C1 smoothstep slerp from/to a vanilla Kenshi idle pose (default `idle_stand_relax`)
     read directly from the target `.skeleton` file so clips enter and exit with zero pop in-game.
  2. close_loop(): Distribute start-to-end residual smoothly across the endpoints so cyclic clips
     (walks, idles) loop seamlessly with 0.0 deg seam error.
  3. apply_hand_grip(): Wrist alignment presets (`relaxed`, `fist`, `cig`, `1h`, `2h`) plus
     2-bone analytical off-hand IK pinning `Bip01 L Hand` to the 2H weapon hilt (`Bip01 Prop2`).
"""
import os
import numpy as np

from . import mathx as mx, reference
from .ogre import skeleton_read

UNITS = 10.0  # Kenshi / Ogre units per metre
GRIP_MODES = ("relaxed", "fist", "cig", "1h", "2h")


def _smoothstep(u):
    u = float(np.clip(u, 0.0, 1.0))
    return u * u * (3.0 - 2.0 * u)


def _quat_angle_deg(q1, q2):
    d = float(np.clip(abs(np.dot(mx.norm(q1), mx.norm(q2))), 0.0, 1.0))
    return float(np.degrees(2.0 * np.arccos(d)))


def sample_idle_pose_from_skeleton(skel_path, sk, idle_name="idle_stand_relax"):
    """Read frame 0 of `idle_name` from a Kenshi `.skeleton` file and return
    `{bone_idx: (t_local_m, q_local_xyzw)}` in `sk`'s local bone frame."""
    if not skel_path or not os.path.exists(skel_path):
        return None
    _, bones, _, anims = skeleton_read.read(skel_path)
    target_anim = None
    for a in anims:
        if a[0] == idle_name:
            target_anim = a
            break
    if target_anim is None:
        return None

    name_to_idx = {n: i for i, n in enumerate(sk.names)}
    handle_to_name = {h: b[0] for h, b in bones.items()}
    tracks = target_anim[2]

    pose = {}
    for h, (bname, bpos, bq, _) in bones.items():
        if bname not in name_to_idx:
            continue
        bi = name_to_idx[bname]
        bt = np.array(bpos, dtype=np.float64) / UNITS
        bq_n = mx.norm(np.array(bq, dtype=np.float64))
        ks = tracks.get(h)
        if ks:
            kq = mx.norm(np.array(ks[0][1], dtype=np.float64))
            kt = np.array(ks[0][2], dtype=np.float64) / UNITS
            q_loc = mx.norm(mx.q_mul(bq_n, kq))
            t_loc = bt + kt
        else:
            q_loc = bq_n
            t_loc = bt
        pose[bi] = (t_loc, q_loc)
    return pose


def blend_to_idle(clip, sk, skel_path=None, idle_name="idle_stand_relax", blend_s=0.30, idle_pose=None):
    """Smoothly blend the first and last `blend_s` seconds of `clip` from/to `idle_name`
    (frame 0 of Kenshi's `.skeleton`, or an explicit `idle_pose` dict `{bi: (t, q)}`).

    Guarantees C1 smoothstep entry/exit and 0.0 deg boundary seam against the game's idle pose.
    Modifies `clip.tracks` in place and returns a summary report dict.
    """
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 4 or blend_s <= 0.0:
        return {"skipped": "too_short_or_zero_blend"}

    if idle_pose is None:
        idle_pose = sample_idle_pose_from_skeleton(skel_path, sk, idle_name=idle_name)
    if not idle_pose:
        return {"skipped": f"idle_not_found:{idle_name}"}

    dur = float(ts[-1] - ts[0])
    eff_blend = min(float(blend_s), dur * 0.35)
    t_start = float(ts[0])
    t_end = float(ts[-1])

    in_idx = np.where((ts - t_start) <= eff_blend + 1e-9)[0]
    out_idx = np.where((t_end - ts) <= eff_blend + 1e-9)[0]

    bones_blended = 0
    max_start_err = 0.0
    max_end_err = 0.0

    for bi, tr in clip.tracks.items():
        if bi not in idle_pose:
            continue
        t_idle, q_idle = idle_pose[bi]
        did_bone = False

        if "r" in tr:
            qs = np.asarray(tr["r"], dtype=np.float64).copy()
            for fi in in_idx:
                w = _smoothstep((ts[fi] - t_start) / max(eff_blend, 1e-9))
                q_src = q_idle if np.dot(q_idle, qs[fi]) >= 0.0 else -q_idle
                qs[fi] = mx.q_slerp(q_src, qs[fi], w)
            for fi in out_idx:
                w = _smoothstep((t_end - ts[fi]) / max(eff_blend, 1e-9))
                q_dst = q_idle if np.dot(q_idle, qs[fi]) >= 0.0 else -q_idle
                qs[fi] = mx.q_slerp(q_dst, qs[fi], w)
            tr["r"] = qs
            max_start_err = max(max_start_err, _quat_angle_deg(qs[0], q_idle))
            max_end_err = max(max_end_err, _quat_angle_deg(qs[-1], q_idle))
            did_bone = True

        if "t" in tr and bi == 0:
            # Blend root Y smoothly to idle height while preserving horizontal travel (XZ) if any
            pos = np.asarray(tr["t"], dtype=np.float64).copy()
            for fi in in_idx:
                w = _smoothstep((ts[fi] - t_start) / max(eff_blend, 1e-9))
                pos[fi, 1] = (1.0 - w) * t_idle[1] + w * pos[fi, 1]
            for fi in out_idx:
                w = _smoothstep((t_end - ts[fi]) / max(eff_blend, 1e-9))
                pos[fi, 1] = (1.0 - w) * t_idle[1] + w * pos[fi, 1]
            tr["t"] = pos
            did_bone = True

        if did_bone:
            bones_blended += 1

    return {
        "idle_name": idle_name,
        "blend_s": round(eff_blend, 3),
        "blend_in_frames": int(len(in_idx)),
        "blend_out_frames": int(len(out_idx)),
        "bones_blended": bones_blended,
        "start_seam_deg": round(max_start_err, 3),
        "end_seam_deg": round(max_end_err, 3),
    }


def close_loop(clip, sk, window_frac=0.25, preserve_root_xz=True):
    """Make a clip loop seamlessly so frame -1 matches frame 0 with 0.0 deg rotational seam
    by distributing half the end-to-start log-space residual smoothly across the first/last
    `window_frac` of frames."""
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 6:
        return {"skipped": "too_short"}

    win = max(2, int(round(T * float(np.clip(window_frac, 0.05, 0.45)))))
    seam_before = 0.0
    seam_after = 0.0
    bones_closed = 0

    for bi, tr in clip.tracks.items():
        if "r" in tr:
            qs = np.asarray(tr["r"], dtype=np.float64).copy()
            q0 = mx.norm(qs[0])
            q1 = mx.norm(qs[-1])
            if np.dot(q0, q1) < 0.0:
                q1 = -q1
            seam_before = max(seam_before, _quat_angle_deg(q0, q1))
            # Delta taking q1 -> q0: q_mid = q1 * exp(0.5 * log(q1^-1 * q0))
            dq = mx.q_mul(mx.q_conj(q1), q0)
            if dq[3] < 0.0:
                dq = -dq
            rotvec = mx.q_log(dq)
            # Distribute +0.5*rotvec toward end, -0.5*rotvec toward start
            for k in range(win):
                w_start = _smoothstep(1.0 - k / float(win))
                qs[k] = mx.norm(mx.q_mul(qs[k], mx.q_exp(-0.5 * w_start * rotvec)))
                fi_end = T - 1 - k
                w_end = _smoothstep(1.0 - k / float(win))
                qs[fi_end] = mx.norm(mx.q_mul(qs[fi_end], mx.q_exp(0.5 * w_end * rotvec)))
            tr["r"] = qs
            seam_after = max(seam_after, _quat_angle_deg(qs[0], qs[-1]))
            bones_closed += 1

        if "t" in tr:
            pos = np.asarray(tr["t"], dtype=np.float64).copy()
            dt = pos[0] - pos[-1]
            if bi == 0 and preserve_root_xz:
                dt[0] = 0.0
                dt[2] = 0.0
            for k in range(win):
                w_s = _smoothstep(1.0 - k / float(win))
                pos[k] -= 0.5 * w_s * dt
                fi_e = T - 1 - k
                w_e = _smoothstep(1.0 - k / float(win))
                pos[fi_e] += 0.5 * w_e * dt
            tr["t"] = pos

    return {
        "bones_closed": bones_closed,
        "window_frames": win,
        "seam_deg_before": round(seam_before, 3),
        "seam_deg_after": round(seam_after, 3),
    }


def _solve_2bone_arm(p_sh, p_el, p_ha, target_ha, pole_hint):
    """2-bone analytical arm IK returning world rotation deltas (R_sh, R_el) to move
    hand `p_ha` to `target_ha` while preserving upper-arm and forearm bone lengths."""
    u = p_el - p_sh
    v = p_ha - p_el
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu < 1e-5 or lv < 1e-5:
        return np.eye(3), np.eye(3)

    d_vec = target_ha - p_sh
    d = float(np.linalg.norm(d_vec))
    d_clamped = float(np.clip(d, abs(lu - lv) + 1e-4, (lu + lv) * 0.999))
    d_dir = d_vec / max(d, 1e-9)

    # Project pole_hint orthogonal to d_dir
    bend = pole_hint - d_dir * float(np.dot(pole_hint, d_dir))
    if float(np.linalg.norm(bend)) < 1e-5:
        bend = np.cross(d_dir, np.array([0.0, 1.0, 0.0]))
        if float(np.linalg.norm(bend)) < 1e-5:
            bend = np.cross(d_dir, np.array([1.0, 0.0, 0.0]))
    bend = mx.norm(bend)

    cos_a = float(np.clip((lu * lu + d_clamped * d_clamped - lv * lv) / (2.0 * lu * d_clamped), -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    new_u = lu * (cos_a * d_dir + sin_a * bend)
    new_el = p_sh + new_u
    new_v = (p_sh + d_clamped * d_dir) - new_el

    R_sh = mx.q_to_m3(mx.q_between(u, new_u))
    R_el = mx.q_to_m3(mx.q_between(R_sh @ v, new_v))
    return R_sh, R_el


def _lock_weights(times, dist, reach, err, near_m):
    """How strongly the left hand is held on the handle, per frame (0..1): only where the handle is within the arm's reach
    and the move itself keeps the hand near it (a one-handed swing stays one-handed), eased over time so that the arm
    never snaps on or off the handle between two frames."""
    w = np.array([_smoothstep((0.98 * reach - d) / (0.10 * reach)) for d in dist])
    if near_m is not None: w *= np.array([1.0 - _smoothstep((e - near_m) / 0.20) for e in err])
    if len(w) < 3: return w
    dt = max(1e-3, float(np.median(np.diff(times)))); n = max(1, int(round(0.20 / dt))); s = 0.07 / dt
    k = np.exp(-0.5 * (np.arange(-n, n + 1) / s) ** 2); k /= k.sum()
    return np.convolve(np.pad(w, n, mode="edge"), k, mode="valid")


def lock_offhand(clip, sk, hilt_offset_m=-0.18, lock_weight=0.85, near_m=0.30):
    """Hold Bip01 L Hand on the weapon's handle by two-bone IK. near_m: only where the clip has the hand's wrist this near
    to its place on the handle already (metres, fading out over the next 20 cm); None = wherever the arm reaches."""
    roles_map = reference.roles(sk); T = len(clip.times); rep = {}
    l_sh = roles_map.get("l_shoulder")
    l_el = roles_map.get("l_elbow")
    l_ha = roles_map.get("l_hand")
    r_ha = roles_map.get("r_hand")
    prop2 = sk.names.index("Bip01 Prop2") if "Bip01 Prop2" in sk.names else r_ha
    if None not in (l_sh, l_el, l_ha, prop2) and all(b in clip.tracks and "r" in clip.tracks[b] for b in (l_sh, l_el)):
        n_bones = len(sk.names)
        # Exact vanilla Kenshi `combatstance` Bip01 L Hand transform in Bip01 Prop2 local space:
        # - Wrist sits ~8.4 cm behind the hilt (-Z_prop2) so the palm & curled fingers wrap
        #   around the handle at Z=0 (matching Bip01 R Hand at z=-0.078 m).
        # - L Hand orientation wraps palm around hilt with thumb toward blade (+Y_prop2 = -Y_LHand).
        R_LHAND_IN_PROP2 = np.array([
            [0.0,  0.0,  1.0],
            [0.0, -1.0,  0.0],
            [1.0,  0.0,  0.0],
        ], dtype=np.float64)
        ha_qs = (
            np.asarray(clip.tracks[l_ha]["r"], dtype=np.float64).copy()
            if (l_ha in clip.tracks and "r" in clip.tracks[l_ha])
            else np.tile(np.asarray(sk.rest_q[l_ha], dtype=np.float64), (T, 1))
        )
        sh_qs = np.asarray(clip.tracks[l_sh]["r"], dtype=np.float64).copy()
        el_qs = np.asarray(clip.tracks[l_el]["r"], dtype=np.float64).copy()
        errs_before = []
        errs_after = []
        frames_locked = 0

        def _fk(fi, sh_q_override=None, el_q_override=None):
            W = [None] * n_bones
            for bi in range(n_bones):
                tr = clip.tracks.get(bi, {})
                t = tr["t"][fi] if "t" in tr else sk.rest_t[bi]
                if bi == l_sh and sh_q_override is not None:
                    q = sh_q_override
                elif bi == l_el and el_q_override is not None:
                    q = el_q_override
                else:
                    q = tr["r"][fi] if "r" in tr else sk.rest_q[bi]
                s = tr["s"][fi] if "s" in tr else sk.rest_s[bi]
                M = mx.trs(t, q, s)
                p = sk.parents[bi]
                W[bi] = M if p < 0 else (W[p] @ M)
            return W

        geo = []
        for fi in range(T):
            W = _fk(fi); tg = W[prop2][:3, 3] + W[prop2][:3, :3] @ np.array([0.019, float(hilt_offset_m), -0.084])
            geo.append((np.linalg.norm(tg - W[l_sh][:3, 3]), np.linalg.norm(W[l_ha][:3, 3] - tg),
                        np.linalg.norm(W[l_el][:3, 3] - W[l_sh][:3, 3]) + np.linalg.norm(W[l_ha][:3, 3] - W[l_el][:3, 3])))
        geo = np.array(geo)
        weights = lock_weight * _lock_weights(clip.times, geo[:, 0], float(geo[0, 2]), geo[:, 1], near_m)

        for fi in range(T):
            lw = float(weights[fi])
            W = _fk(fi)
            p_sh = W[l_sh][:3, 3]
            p_el = W[l_el][:3, 3]
            p_ha = W[l_ha][:3, 3]
            # Hilt wrist target in Bip01 Prop2 local frame: palm wraps hilt at Z=0, wrist at Z=-0.084
            local_target = np.array([0.019, float(hilt_offset_m), -0.084], dtype=np.float64)
            target = W[prop2][:3, 3] + W[prop2][:3, :3] @ local_target
            err0 = float(np.linalg.norm(p_ha - target))
            errs_before.append(err0)

            if lw > 0.01:
                # Blend target with current hand pos using lw
                t_blend = (1.0 - lw) * p_ha + lw * target
                # Keep natural current elbow bend direction with gentle downward bias so elbow never chicken-wings above wrist
                pole = (p_el - 0.5 * (p_sh + p_ha)) + np.array([0.0, -0.15, 0.0], dtype=np.float64)
                R_sh, R_el = _solve_2bone_arm(p_sh, p_el, p_ha, t_blend, pole)
                R_sh_p = W[sk.parents[l_sh]][:3, :3] if sk.parents[l_sh] >= 0 else np.eye(3)
                new_sh_q = mx.norm(mx.m3_to_q(R_sh_p.T @ (R_sh @ W[l_sh][:3, :3])))
                if np.dot(new_sh_q, sh_qs[fi]) < 0.0:
                    new_sh_q = -new_sh_q
                # Recompute elbow parent world rot with updated shoulder
                W_mid = _fk(fi, sh_q_override=new_sh_q)
                R_el_p = W_mid[sk.parents[l_el]][:3, :3]
                new_el_q = mx.norm(mx.m3_to_q(R_el_p.T @ (R_el @ (R_sh @ W[l_el][:3, :3]))))
                if np.dot(new_el_q, el_qs[fi]) < 0.0:
                    new_el_q = -new_el_q
                sh_qs[fi] = new_sh_q
                el_qs[fi] = new_el_q
                W_after = _fk(fi, sh_q_override=new_sh_q, el_q_override=new_el_q)
                # Orient Bip01 L Hand so palm wraps cleanly around the katana hilt
                R_ha_target_world = W_after[prop2][:3, :3] @ R_LHAND_IN_PROP2
                R_ha_p = W_after[sk.parents[l_ha]][:3, :3]
                q_ha_target = mx.norm(mx.m3_to_q(R_ha_p.T @ R_ha_target_world))
                q_ha_cur = ha_qs[fi]
                if np.dot(q_ha_target, q_ha_cur) < 0.0:
                    q_ha_target = -q_ha_target
                ha_qs[fi] = mx.norm((1.0 - lw) * q_ha_cur + lw * q_ha_target)
                errs_after.append(float(np.linalg.norm(W_after[l_ha][:3, 3] - target)))
                frames_locked += 1
            else:
                errs_after.append(err0)

        clip.tracks[l_sh]["r"] = sh_qs
        clip.tracks[l_el]["r"] = el_qs
        clip.tracks.setdefault(l_ha, {})["r"] = ha_qs
        rep["offhand_2h_lock"] = {
            "frames_locked": frames_locked,
            "total_frames": T,
            "mean_hilt_err_before_m": round(float(np.mean(errs_before)), 4),
            "mean_hilt_err_after_m": round(float(np.mean(errs_after)), 4),
        }
    return rep.get("offhand_2h_lock")


def apply_hand_grip(clip, sk, grip="relaxed", hilt_offset_m=-0.18, lock_weight=0.85, near_m=0.30, hands="source", handle="sword", wrists=True):
    """Apply wrist-alignment hand-grip preset (`relaxed`, `fist`, `cig`, `1h`, `2h`).

    Because Kenshi's Bip01 skeleton has leaf Hand bones (no individual finger bones),
    clean hand appearance comes from anatomical wrist alignment + (for `2h`) pinning
    `Bip01 L Hand` onto the 2H weapon hilt along `Bip01 Prop2`'s handle axis.
    hands: with `2h`, "source" holds only where the move has the hand near the handle; "always" makes the whole move
    two-handed (two_hands.always, `handle` = "sword" or "pole").
    wrists: False leaves the wrists alone (a move whose wrists were chosen for the weapon: weapon_arm.settle).
    """
    grip = str(grip).strip().lower()
    if grip not in GRIP_MODES:
        raise ValueError(f"Unknown grip {grip!r}; choose from {GRIP_MODES}")

    roles_map = reference.roles(sk)
    T = len(clip.times)
    if T == 0:
        return {"skipped": "empty_clip"}

    # 1. Wrist stabilization / alignment per preset
    # Blend factor toward neutral rest wrist quaternion (removes GVHMR wrist flop or stiffens fist)
    wrist_blend = {
        "relaxed": (0.45, 0.45),  # (left, right) gentle damping of mocap wrist jitter
        "fist":    (0.85, 0.85),  # crisp aligned boxer/martial-arts wrists
        "cig":     (0.55, 0.25),  # left relaxed, right preserves mocap cig-to-mouth articulation
        "1h":      (0.50, 0.75),  # right wrist firm for 1H weapon grip
        "2h":      (0.75, 0.75),  # both wrists firm for 2H weapon grip
    }[grip]

    wrists_adjusted = []
    for (role, w_rest) in (("l_hand", wrist_blend[0]), ("r_hand", wrist_blend[1])):
        bi = roles_map.get(role)
        if not wrists or bi is None or bi not in clip.tracks or "r" not in clip.tracks[bi]:
            continue
        q_rest = mx.norm(sk.rest_q[bi])
        qs = np.asarray(clip.tracks[bi]["r"], dtype=np.float64).copy()
        for fi in range(T):
            q_target = q_rest if np.dot(q_rest, qs[fi]) >= 0.0 else -q_rest
            qs[fi] = mx.q_slerp(qs[fi], q_target, w_rest)
        clip.tracks[bi]["r"] = qs
        wrists_adjusted.append(sk.names[bi])

    # 0. Weapon-Grip Quality Gate: ensure Bip01 Prop2 stays rigidly locked to Bip01 R Hand's
    # hold (the skeleton's place for it after grip.seat, <5 deg deviation) so no foreign rig track ever twists
    # the weapon hilt sideways through the knuckles/wrist.
    prop2_idx = sk.names.index("Bip01 Prop2") if "Bip01 Prop2" in sk.names else -1
    prop2_max_dev_before = 0.0
    prop2_clamped = False
    if prop2_idx >= 0 and prop2_idx in clip.tracks and "r" in clip.tracks[prop2_idx]:
        q_p2_rest = mx.norm(np.asarray(sk.rest_q[prop2_idx], dtype=np.float64))
        p2_qs = np.asarray(clip.tracks[prop2_idx]["r"], dtype=np.float64)
        prop2_max_dev_before = max(_quat_angle_deg(p2_qs[k], q_p2_rest) for k in range(len(p2_qs)))
        if prop2_max_dev_before > (45.0 if getattr(clip, "loose_hold", False) else 5.0):      # loose: weapon_arm.settle turned the handle in the fist
            clip.tracks[prop2_idx]["r"] = np.tile(q_p2_rest, (len(p2_qs), 1))
            prop2_clamped = True

    rep = {
        "grip": grip,
        "wrists_adjusted": wrists_adjusted,
        "prop2_max_dev_before_deg": round(float(prop2_max_dev_before), 2),
        "prop2_palm_locked": not getattr(clip, "loose_hold", False),
        "prop2_clamped": prop2_clamped,
    }

    # 2. For `2h` grip: 2-bone analytical IK pinning Bip01 L Hand onto the 2H weapon hilt
    if grip == "2h" and hands == "always":
        from . import two_hands
        rep["two_hands"] = two_hands.always(clip, sk, handle)
    elif grip == "2h":
        lock = lock_offhand(clip, sk, hilt_offset_m, lock_weight, near_m)
        if lock: rep["offhand_2h_lock"] = lock

    return rep
