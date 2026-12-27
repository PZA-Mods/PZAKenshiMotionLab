# PZA's Kenshi Motion Lab - Combat Technique Classifier & Closed-Loop Agentic Fight Choreographer.
# Pure numpy; commercial-clean (zero external weights or datasets).
# Author: PZA. Licence: GPLv3 or later.
"""Automatic FCS combat technique classification and beat-by-beat `.move.json` choreography diagnostics.

1. `classify_combat_clip`: measures exact hit frame(s), blade speed, effective reach, cut direction
   (Kenshi FCS enum: 1=down, 2=left, 3=right, 4=thrust, 5=up), striking limb, and relocation flag.
2. `choreograph_feedback`: maps every physical fault (anatomy ROM excess, knee/elbow off-hinge,
   blade-to-head/torso proximity, 2H off-hand hilt miss, ZMP off-balance lean, soft impact stop)
   to the exact `.move.json` beat index with actionable repair suggestions for an iterative LLM/user loop.
"""
import numpy as np
from . import anatomy_critic as ac, balance, grip, hinge, mathx as mx, pace, passes, reference, two_hands as th

# Kenshi FCS CombatTechnique attack direction enum (from OwnCombat.cs)
DIR_DOWN = 1
DIR_LEFT = 2
DIR_RIGHT = 3
DIR_THRUST = 4
DIR_UP = 5

DIR_NAMES = {
    DIR_DOWN: "down",
    DIR_LEFT: "left",
    DIR_RIGHT: "right",
    DIR_THRUST: "thrust",
    DIR_UP: "up",
}

WEAPON_CATEGORIES = {
    "katana": ("katana", 100, 125),
    "nodachi": ("katana", 110, 135),
    "sabre": ("sabre", 100, 115),
    "hacker": ("hacker", 105, 125),
    "blunt": ("blunt", 105, 130),
    "club": ("blunt", 105, 130),
    "heavy": ("heavy", 120, 140),
    "plank": ("heavy", 125, 145),
    "falling_sun": ("heavy", 125, 145),
    "polearm": ("polearm", 105, 120),
    "unarmed": ("unarmed", 95, 110),
}


def _punches(P, ro, times, rise=0.18, full=0.78, gap=0.20):
    """Detect sequential unarmed punches -> [(frame_idx, limb_id), ...] (0=L arm, 1=R arm)."""
    out = []
    if len(times) < 4:
        return out
    dt = max(float(np.median(np.diff(times))), 1e-4)
    w = max(1, int(round(0.07 / dt)))
    for limb, s in enumerate("lr"):
        keys = [s + x for x in ("_shoulder", "_elbow", "_hand")]
        if any(k not in ro for k in keys):
            continue
        sh, el, ha = (P[ro[k]] for k in keys)
        arm = max(float(np.linalg.norm(el[0] - sh[0]) + np.linalg.norm(ha[0] - el[0])), 1e-4)
        r = np.linalg.norm(ha - sh, axis=1) / arm
        r = np.convolve(np.pad(r, 1, mode="edge"), np.ones(3) / 3.0, mode="valid")
        last = -(10 ** 9)
        low = float(r[0])
        for i in range(1, len(r) - 1):
            low = min(low, float(r[i]))
            if r[i] < r[max(0, i - w):i + w + 1].max() - 1e-9 or r[i] < full or r[i] - low < rise:
                continue
            if (i - last) * dt < gap:
                low = float(r[i])
                continue
            out.append((i, limb))
            last = i
            low = float(r[i])
    return sorted(out)


def classify_combat_clip(clip, sk, weapon_kind="katana", is_heavy=False, is_dodge=False, kenshi_name=None):
    """Measure exact FCS CombatTechnique metadata directly from a baked MotionLab Clip."""
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    length_s = float(ts[-1]) if T else 0.0
    kn = kenshi_name or (clip.name if clip.name.startswith("pza_") else f"pza_{clip.name}")
    if T < 4:
        return {"clip": kn, "length": round(length_s, 3), "error": "clip_too_short"}

    R, P = th.world(clip, sk)
    ro = reference.roles(sk)
    hip = P[ro["hips"]] if "hips" in ro else np.zeros((T, 3))
    travel_z = float(hip[-1, 2] - hip[0, 2])
    travel_xz = float(np.hypot(hip[-1, 0] - hip[0, 0], travel_z))

    if is_dodge:
        return {
            "clip": kn,
            "dodge": True,
            "length": round(length_s, 3),
            "travel": round(travel_z, 3),
            "travel_distance_m": round(travel_xz, 3),
            "relocates": travel_xz > 0.05,
        }

    w_key = (weapon_kind or "katana").strip().lower()
    cat, p_light, p_heavy = WEAPON_CATEGORIES.get(w_key, ("katana", 100, 125))
    armed = cat != "unarmed" and (grip.PROP in sk.names)

    a = max(1, int(0.15 * T))
    b = max(a + 2, min(T - 1, int(0.88 * T)))

    if armed:
        limb = 4
        p_idx = sk.names.index(grip.PROP)
        blade_len = pace.LENGTH.get(cat, 0.95)
        tip = P[p_idx] + R[p_idx][:, :, 1] * blade_len
        rel_vel = np.gradient(tip - hip * np.array([1.0, 0.0, 1.0]), ts, axis=0)
        spd = np.linalg.norm(rel_vel, axis=1)
        peak = a + int(np.argmax(spd[a:b]))
        win = slice(max(a, peak - 2), min(b, peak + 5))
        # Determine cut direction at peak speed in pelvis-relative world frame (+X=left, +Y=up, +Z=forward)
        v_peak = rel_vel[peak]
        blade_fwd = R[p_idx][peak, :, 1]
        v_norm = v_peak / max(float(np.linalg.norm(v_peak)), 1e-6)
        # Thrust if velocity aligns strongly with blade axis & forward +Z
        if abs(float(np.dot(v_norm, blade_fwd))) > 0.72 and v_norm[2] > 0.45:
            way = DIR_THRUST
            hit_idx = a + int(np.argmax(tip[a:b, 2]))
        else:
            ax = int(np.argmax(np.abs(v_peak)))
            if ax == 0:
                way = DIR_LEFT if v_peak[0] > 0 else DIR_RIGHT
            elif ax == 1:
                way = DIR_UP if v_peak[1] > 0 else DIR_DOWN
            else:
                way = DIR_THRUST
            hit_idx = win.start + int(np.argmax(tip[win, 2]))
        reach_m = max(0.45, float(tip[hit_idx, 2] - hip[0, 2]))
        peak_speed = float(spd[peak])
        hits_list = None
    else:
        # Unarmed humanoid OR procedural creature (bite / sting / claw_strike / serpent strike)
        has_hands = ("l_hand" in ro and "r_hand" in ro)
        if not has_hands:
            # Creature skeleton: find head, claw tips, or stinger tail tip
            cand_indices = []
            for idx_b, bnm in enumerate(sk.names):
                low_nm = bnm.lower()
                if low_nm in ("head", "bip01 head") or low_nm.startswith(("arm_", "abdomen_")):
                    cand_indices.append(idx_b)
            if not cand_indices:
                cand_indices = [len(sk.names) - 1]
            # Pick the bone that lunges farthest forward (+Z) or fastest relative to root
            root_p = P[0]
            best_bi = max(cand_indices, key=lambda bi: float(np.ptp(P[bi][:, 2] - root_p[:, 2])))
            pt = P[best_bi]
            spd = np.linalg.norm(np.gradient(pt - root_p * np.array([1.0, 0.0, 1.0]), ts, axis=0), axis=1)
            hit_idx = a + int(np.argmax(pt[a:b, 2])) if b > a else int(np.argmax(pt[:, 2]))
            peak_speed = float(spd.max())
            reach_m = max(0.25, float(pt[hit_idx, 2] - root_p[0, 2]))
            return {
                "clip": kn,
                "cat": "creature",
                "striker_bone": sk.names[best_bi],
                "limb": 4,
                "direction": DIR_THRUST,
                "direction_name": "strike",
                "length": round(length_s, 3),
                "hit": round(float(np.clip(hit_idx / max(T - 1, 1), 0.05, 0.95)), 3),
                "hit_time_s": round(float(ts[hit_idx]), 3),
                "reach": round(reach_m, 2),
                "attack_distance": round(reach_m * 10.0, 1),
                "travel": round(float(root_p[-1, 2] - root_p[0, 2]), 3),
                "travel_distance_m": round(float(np.hypot(root_p[-1, 0] - root_p[0, 0], root_p[-1, 2] - root_p[0, 2])), 3),
                "relocates": float(np.hypot(root_p[-1, 0] - root_p[0, 0], root_p[-1, 2] - root_p[0, 2])) > 0.05,
                "peak_speed_m_s": round(peak_speed, 2),
                "power": 100,
                "minSkill": 0,
            }
        # Unarmed humanoid: check kicks vs punches
        foot_ext = {
            2: float((P[ro["l_foot"]] - hip)[:, 2].max()) if "l_foot" in ro else -1.0,
            3: float((P[ro["r_foot"]] - hip)[:, 2].max()) if "r_foot" in ro else -1.0,
        }
        hand_ext = {
            0: float((P[ro["l_hand"]] - hip)[:, 2].max()) if "l_hand" in ro else -1.0,
            1: float((P[ro["r_hand"]] - hip)[:, 2].max()) if "r_hand" in ro else -1.0,
        }
        foot_lift = {
            2: float((P[ro["l_foot"]][:, 1] - np.percentile(P[ro["l_foot"]][:, 1], 5)).max()) if "l_foot" in ro else 0.0,
            3: float((P[ro["r_foot"]][:, 1] - np.percentile(P[ro["r_foot"]][:, 1], 5)).max()) if "r_foot" in ro else 0.0,
        }
        best_foot = max((2, 3), key=lambda k: foot_ext[k])
        if foot_lift[best_foot] > 0.45 and foot_ext[best_foot] > max(hand_ext.values()):
            limb = best_foot
            pt = P[ro["l_foot" if limb == 2 else "r_foot"]]
            hit_idx = int(np.argmax((pt - hip)[:, 2]))
            hits_list = None
        else:
            blows = _punches(P, ro, ts)
            if blows:
                hit_idx, limb = blows[0]
                hits_list = [{"limb": int(l), "at": round(float(idx) / max(T - 1, 1), 3)} for idx, l in blows] if len(blows) > 1 else None
            else:
                limb = max((0, 1), key=lambda k: hand_ext[k])
                pt_h = P[ro["l_hand" if limb == 0 else "r_hand"]]
                hit_idx = int(np.argmax((pt_h - hip)[:, 2]))
                hits_list = None
            pt = P[ro["l_hand" if limb == 0 else "r_hand"]]
        spd = np.linalg.norm(np.gradient(pt - hip * np.array([1.0, 0.0, 1.0]), ts, axis=0), axis=1)
        peak_speed = float(spd.max())
        reach_m = max(0.4, float(pt[hit_idx, 2] - hip[0, 2]))
        way = DIR_THRUST

    hit_frac = round(float(np.clip(hit_idx / max(T - 1, 1), 0.05, 0.95)), 3)
    power = p_heavy if is_heavy else p_light
    res = {
        "clip": kn,
        "cat": cat,
        "limb": int(limb),
        "direction": int(way),
        "direction_name": DIR_NAMES[way],
        "length": round(length_s, 3),
        "hit": hit_frac,
        "hit_time_s": round(float(ts[hit_idx]), 3),
        "hesitate_point": round(hit_frac * 0.5, 3),
        "stop_frame": round(min(1.0, hit_frac + 0.12), 3),
        "reach": round(reach_m, 2),
        "attack_distance": round(reach_m * 10.0, 1),
        "travel": round(travel_z, 3),
        "travel_distance_m": round(travel_xz, 3),
        "relocates": travel_xz > 0.05,
        "peak_speed_m_s": round(peak_speed, 2),
        "power": int(power),
        "minSkill": 10 if is_heavy else 0,
    }
    if hits_list:
        res["hits"] = hits_list
    return res


def choreograph_feedback(spec_or_path, clip, sk, synthesis_tel=None, weapon_kind="katana"):
    """Closed-loop agentic fight choreographer grader: evaluates a synthesized `.move.json` clip
    beat-by-beat and emits exact actionable repair prescriptions when any physical gate warns/fails.
    """
    sp = passes.load_spec(spec_or_path)
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    R, P = th.world(clip, sk)
    ro = reference.roles(sk)
    prior = ac.load_prior()
    prior_roles = prior.get("roles", {})
    axes = ac._bone_axes(sk)
    bal = balance.compute_com_and_zmp(clip, sk, weapon_kg=balance.resolve_weapon_mass(weapon=weapon_kind))
    hinges_tbl = hinge.hinges_from_table()

    # Precompute blade-to-head and blade-to-chest distances if Prop2 exists
    blade_head_d = np.full(T, 9.9)
    blade_chest_d = np.full(T, 9.9)
    if grip.PROP in sk.names:
        pi = sk.names.index(grip.PROP)
        b0 = P[pi]
        b_dir = R[pi][:, :, 1]
        b_len = pace.LENGTH.get(weapon_kind, 0.95)
        for target_role, arr_out in (("head", blade_head_d), ("chest", blade_chest_d)):
            if target_role in ro:
                pt = P[ro[target_role]]
                # Closest point along segment [b0 + 0.15*b_dir, b0 + b_len*b_dir]
                a_seg = b0 + 0.15 * b_dir
                ab = (b_len - 0.15) * b_dir
                L2 = np.maximum(np.sum(ab * ab, axis=1), 1e-9)
                u = np.clip(np.sum((pt - a_seg) * ab, axis=1) / L2, 0.0, 1.0)
                closest = a_seg + u[:, None] * ab
                arr_out[:] = np.linalg.norm(pt - closest, axis=1)

    beat_reports = []
    prescriptions = []
    total_issues = 0

    for bi_idx, beat in enumerate(sp["beats"]):
        bt = float(beat["t"])
        fi = int(np.argmin(np.abs(ts - bt)))
        tag = beat.get("tag", "pose")
        b_issues = []

        # 1. Check joint ROM excess around this beat (+/- 1 frame window)
        f_lo, f_hi = max(0, fi - 1), min(T, fi + 2)
        for role_nm in ("r_hand", "l_hand", "r_shoulder", "l_shoulder", "spine", "chest", "l_thigh", "r_thigh"):
            if role_nm not in ro or role_nm not in prior_roles:
                continue
            bone_i = ro[role_nm]
            tr_b = clip.tracks.get(bone_i, {})
            if "r" not in tr_b:
                continue
            tw_lo, tw_hi, sw_max, tot_max, _ = ac._role_bounds(role_nm, prior_roles, margin_deg=5.0)
            worst_ex = 0.0
            kind_ex = ""
            for f_check in range(f_lo, f_hi):
                dq = mx.q_mul(mx.q_conj(sk.rest_q[bone_i]), tr_b["r"][f_check])
                _, _, tw_r, sw_r = ac.swing_twist_decompose(dq, axes[bone_i])
                tw_d = float(np.degrees(tw_r))
                sw_d = float(np.degrees(sw_r))
                tot_d = float(np.degrees(np.linalg.norm(mx.q_log(dq))))
                for ex, lbl in (
                    (sw_d - sw_max, "swing"),
                    (tw_d - tw_hi, "+twist"),
                    (tw_lo - tw_d, "-twist"),
                    (tot_d - tot_max, "total"),
                ):
                    if ex > worst_ex:
                        worst_ex = ex
                        kind_ex = lbl
            if worst_ex > 2.0:
                fix = (
                    "adjust blade_dir closer to forearm travel or move hand target 0.08 forward"
                    if "hand" in role_nm
                    else "reduce extreme reach or add chest yaw toward the swing"
                )
                msg = f"Beat {bi_idx} (t={bt:.2f}s, {tag}): {role_nm} +{worst_ex:.1f} deg over {kind_ex} cap -> {fix}"
                b_issues.append(msg)

        # 2. Check knee/elbow 1-DOF hinge error
        for h_role, (h_ax, _, _) in hinges_tbl.items():
            if h_role in ro:
                off_deg, _ = hinge.off_axis(clip, sk, ro[h_role], h_ax)
                if float(off_deg[fi]) > 1.5:
                    b_issues.append(
                        f"Beat {bi_idx} (t={bt:.2f}s, {tag}): {h_role} {off_deg[fi]:.1f} deg off hinge axis -> run hinge repair"
                    )

        # 3. Blade-to-head / torso clearance
        if beat.get("grip", "none") != "none":
            hd_cm = float(blade_head_d[fi]) * 100.0
            ch_cm = float(blade_chest_d[fi]) * 100.0
            if hd_cm < 11.0:
                b_issues.append(
                    f"Beat {bi_idx} (t={bt:.2f}s, {tag}): blade passes {hd_cm:.1f} cm from head (<11 cm safe clearance) -> push r_hand outward/forward or tilt blade_dir away from head"
                )
            if ch_cm < 13.0:
                b_issues.append(
                    f"Beat {bi_idx} (t={bt:.2f}s, {tag}): blade passes {ch_cm:.1f} cm from chest (<13 cm safe clearance) -> widen hand X or increase forward Z"
                )

        # 4. ZMP / CoM balance check: strict ZMP on quasi-static stances (start/guard/hold/end),
        # CoM support check during dynamic lunge/spin acceleration beats (windup/chamber/spin)
        if bal is not None and bal["grounded"][fi] and tag not in ("impact",):
            horiz_a = float(np.linalg.norm(bal["acc"][fi, [0, 2]]))
            is_dynamic = tag in ("windup", "chamber", "spin", "draw") or horiz_a >= 2.0
            err_m = float(bal["com_outside_m"][fi]) if is_dynamic else float(bal["zmp_outside_m"][fi])
            lim_m = 0.14 if is_dynamic else 0.12
            if err_m > lim_m:
                kind_b = "CoM" if is_dynamic else "ZMP"
                b_issues.append(
                    f"Beat {bi_idx} (t={bt:.2f}s, {tag}): {kind_b} {err_m * 100:.1f} cm outside foot support -> widen stance foot step or shift pelvis closer to planted foot"
                )

        total_issues += len(b_issues)
        prescriptions.extend(b_issues)
        beat_reports.append({
            "beat": bi_idx,
            "t": bt,
            "tag": tag,
            "frame": fi,
            "blade_head_cm": round(float(blade_head_d[fi]) * 100.0, 1),
            "blade_chest_cm": round(float(blade_chest_d[fi]) * 100.0, 1),
            "zmp_outside_cm": round(float(bal["zmp_outside_m"][fi]) * 100.0, 1) if bal is not None else 0.0,
            "status": "green" if not b_issues else "revise",
            "issues": b_issues,
        })

    if synthesis_tel and synthesis_tel.get("grip_miss_m", 0.0) > 0.035:
        gm = float(synthesis_tel["grip_miss_m"]) * 100.0
        msg = f"Global 2H grip: off-hand misses hilt by {gm:.1f} cm at peak reach -> pull weapon hand 0.06 closer to chest or add chest yaw on 2h beats"
        prescriptions.append(msg)
        total_issues += 1

    technique = classify_combat_clip(clip, sk, weapon_kind=weapon_kind)
    return {
        "move": sp["name"],
        "all_green": total_issues == 0,
        "issue_count": total_issues,
        "prescriptions": prescriptions,
        "beats": beat_reports,
        "technique": technique,
    }
