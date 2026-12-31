# PZA's Kenshi Motion Lab - Strike Director & Blade-to-Body Self-Clearance.
# Author: PZA. Licence: GPLv3 or later.
"""Post-capture / post-synthesis combat direction and blade self-stab guard.

Video pose capture tracks the fighter's skeleton, not the weapon blade, and 30 fps
smoothing compresses the anticipation pull-back and snap of a martial-arts thrust.
This module layers two biomechanically clean refinements on top of any armed clip:

  1. Strike Director (`intent="thrust"` or `"slash"`):
     - Outboard chest-height chamber pull-back before impact (keeps elbow & hilt
       clear of the torso, coat, and raised knees).
     - Aggressive forward strike snap via 2-bone analytical arm IK.
     - Natural stab wrist + hilt alignment (`intent="thrust"`): splits blade-to-thrust
       rotation across `Bip01 R Hand` (ulnar deviation) and `Bip01 Prop2` (palm grip
       pivot) so the blade tip aims straight along the thrust line instead of 45 deg up.

  2. Blade-to-Body & Cloth Self-Clearance Guard (`blade_clearance_pass`):
     - Samples points along the blade segment (`Bip01 Prop2` +Y, Kenshi F183) against
       cloth-aware capsules for torso, thighs, and shins.
     - Uses a two-part solver:
         (a) outward wrist/blade deflection (a small 15-25 deg outward turn swings
             a 1 m blade tip 30-45 cm clear without awkward shoulder heave), plus
         (b) 2-bone arm IK outboard push when the hilt itself is close to the body.
"""
import numpy as np

from . import amor, mathx as mx, reference

UP = np.array([0.0, 1.0, 0.0], dtype=float)
Q_ID = np.array([0.0, 0.0, 0.0, 1.0], dtype=float)

# Default blade lengths (metres) by weapon preset for self-clearance sampling
WEAPON_BLADE_LEN = {
    "katana": 1.00,
    "sabre": 1.05,
    "nodachi": 1.35,
    "falling_sun": 1.45,
    "plank": 1.45,
    "polearm": 1.65,
    "naginata": 1.65,
    "hacker": 1.05,
    "cleaver": 1.10,
    "chopper": 1.05,
    "greataxe": 1.25,
    "club": 0.95,
}


def default_blade_length(weapon=None):
    """Return a sensible blade length (m) for a weapon preset name."""
    if not weapon:
        return 1.05
    return float(WEAPON_BLADE_LEN.get(str(weapon).strip().lower(), 1.05))


def _smoothstep(x):
    x = float(np.clip(x, 0.0, 1.0))
    return x * x * (3.0 - 2.0 * x)


def _bell(t, t0, t_peak, t1):
    if t <= t0 or t >= t1:
        return 0.0
    if t < t_peak:
        return _smoothstep((t - t0) / max(t_peak - t0, 1e-6))
    return 1.0 - _smoothstep((t - t_peak) / max(t1 - t_peak, 1e-6))


def _point_seg_closest(p, a, b):
    ab = b - a
    L2 = float(np.dot(ab, ab))
    if L2 < 1e-9:
        return a
    u = float(np.clip(np.dot(p - a, ab) / L2, 0.0, 1.0))
    return a + u * ab


def _solve_arm_2bone(sh, el, ha, target_ha, pole_hint=None):
    """Analytical 2-bone arm IK keeping the elbow in its natural bend plane."""
    l1 = float(np.linalg.norm(el - sh))
    l2 = float(np.linalg.norm(ha - el))
    d_vec = target_ha - sh
    d = float(np.linalg.norm(d_vec))
    max_r = (l1 + l2) * 0.992
    min_r = abs(l1 - l2) + 0.02
    if d < 1e-6:
        return el, ha
    d_clamped = float(np.clip(d, min_r, max_r))
    u = d_vec / d
    ha_new = sh + u * d_clamped

    cur_v = el - sh
    if pole_hint is not None:
        cur_v = 0.6 * cur_v + 0.4 * pole_hint * l1
    pole = cur_v - u * float(np.dot(cur_v, u))
    pn = float(np.linalg.norm(pole))
    if pn < 1e-4:
        pole = np.cross(u, UP)
        pn = float(np.linalg.norm(pole))
    pole = pole / max(pn, 1e-6)

    cos_a = float(np.clip((l1 * l1 + d_clamped * d_clamped - l2 * l2) / max(2.0 * l1 * d_clamped, 1e-9), -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    el_new = sh + u * (l1 * cos_a) + pole * (l1 * sin_a)
    return el_new, ha_new


def _rotate_bone_toward(W, q_local, sk, b_idx, cur_vec, dst_vec, weight=1.0):
    """Rotate bone `b_idx` in world space from `cur_vec` toward `dst_vec` scaled by `weight`."""
    cur_u = mx.norm(cur_vec)
    dst_u = mx.norm(dst_vec)
    dq_w = mx.q_between(cur_u, dst_u)
    if weight < 1.0:
        dq_w = mx.q_slerp(Q_ID, dq_w, float(weight))
    p = sk.parents[b_idx]
    R_p = W[p][:3, :3] if p >= 0 else np.eye(3)
    q_p = mx.m3_to_q(R_p)
    q_w = mx.q_mul(q_p, q_local[b_idx])
    q_w_new = mx.norm(mx.q_mul(dq_w, q_w))
    q_local[b_idx] = mx.norm(mx.q_mul(mx.q_conj(q_p), q_w_new))


def _resolve_indices(sk):
    """Resolve right-arm, weapon prop, and body-capsule bone indices on a Kenshi or Bip01 skeleton."""
    ro = reference.roles(sk)
    need = ("r_shoulder", "l_shoulder", "r_elbow", "r_hand", "hips", "chest",
            "l_thigh", "l_knee", "l_foot", "r_thigh", "r_knee", "r_foot")
    if any(k not in ro for k in need):
        return None
    prop = None
    for cand in ("Bip01 Prop2", "Prop2", "weapon_r", "r_weapon"):
        if cand in sk.names:
            prop = sk.names.index(cand)
            break
    if prop is None:
        return None
    return {
        "r_sh": ro["r_shoulder"],
        "l_sh": ro["l_shoulder"],
        "r_el": ro["r_elbow"],
        "r_ha": ro["r_hand"],
        "prop": prop,
        "pel": ro["hips"],
        "chest": ro["chest"],
        "l_th": ro["l_thigh"],
        "l_kn": ro["l_knee"],
        "l_ft": ro["l_foot"],
        "r_th": ro["r_thigh"],
        "r_kn": ro["r_knee"],
        "r_ft": ro["r_foot"],
    }


def _extract_arrays(clip, sk):
    T = len(clip.times)
    n = len(sk)
    Q = np.zeros((T, n, 4), dtype=float)
    Tr = np.zeros((T, n, 3), dtype=float)
    Sc = np.zeros((T, n, 3), dtype=float)
    for bi in range(n):
        tr = clip.tracks.get(bi, {})
        Q[:, bi] = np.asarray(tr["r"], dtype=float) if "r" in tr else np.tile(sk.rest_q[bi], (T, 1))
        Tr[:, bi] = np.asarray(tr["t"], dtype=float) if "t" in tr else np.tile(sk.rest_t[bi], (T, 1))
        Sc[:, bi] = np.asarray(tr["s"], dtype=float) if "s" in tr else np.tile(sk.rest_s[bi], (T, 1))
    return Q, Tr, Sc


def _frame_world(sk, q_loc, t_loc, s_loc):
    return sk.world([mx.trs(t_loc[i], q_loc[i], s_loc[i]) for i in range(len(sk))])


def _write_back_bones(clip, Q, bone_indices):
    for bi in bone_indices:
        qs = amor.unroll_quaternions(Q[:, bi])
        if bi not in clip.tracks:
            clip.tracks[bi] = {"r": qs}
        else:
            clip.tracks[bi]["r"] = qs


def _blade_penetration(W, idx, blade_len=1.05, cloth_margin=0.06):
    """Inspect 9 sample points along the blade (+Y of Bip01 Prop2) against cloth-aware
    torso, thigh, and shin capsules.

    Returns `(min_clearance_m, worst_s_m, push_vec, desired_blade_dir_or_None)`.
    """
    hilt = W[idx["prop"]][:3, 3]
    bdir = mx.norm(W[idx["prop"]][:3, 1])
    right_dir = mx.norm(W[idx["r_sh"]][:3, 3] - W[idx["l_sh"]][:3, 3])
    # Cloth-aware radii: torso 0.18 m, thighs 0.19 m (accounts for Dustcoat/robe skirts), shins 0.12 m
    capsules = [
        (W[idx["pel"]][:3, 3], W[idx["chest"]][:3, 3], 0.18),
        (W[idx["l_th"]][:3, 3], W[idx["l_kn"]][:3, 3], 0.19),
        (W[idx["l_kn"]][:3, 3], W[idx["l_ft"]][:3, 3], 0.12),
        (W[idx["r_th"]][:3, 3], W[idx["r_kn"]][:3, 3], 0.19),
        (W[idx["r_kn"]][:3, 3], W[idx["r_ft"]][:3, 3], 0.12),
    ]
    min_clr = 9.9
    worst_pen = 0.0
    worst_s = 0.0
    best_push = np.zeros(3)
    best_aim = None

    for s in np.linspace(0.08, max(float(blade_len), 0.30), 9):
        p = hilt + s * bdir
        for a, b, rad in capsules:
            c = _point_seg_closest(p, a, b)
            diff = p - c
            dist = float(np.linalg.norm(diff))
            clr = dist - rad
            if clr < min_clr:
                min_clr = clr
            pen = (rad + cloth_margin) - dist
            if pen > worst_pen:
                worst_pen = pen
                worst_s = float(s)
                raw_dir = diff / max(dist, 1e-4)
                out_dir = mx.norm(0.65 * right_dir + 0.35 * UP)
                if float(np.dot(raw_dir, right_dir)) > 0.0:
                    push_dir = mx.norm(0.55 * raw_dir + 0.45 * out_dir)
                else:
                    push_dir = out_dir
                best_push = push_dir * pen
                # Desired deflected point for this blade station -> smooth wrist/blade outward pivot
                target_pt = p + push_dir * (pen + 0.02)
                best_aim = mx.norm(target_pt - hilt)

    return min_clr, worst_s, best_push, best_aim


def _detect_strike_window(times, sk, Q, Tr, Sc, idx):
    """Auto-detect `(t_chamber, t_thrust)` from peak right-hand forward extension / speed."""
    T = len(times)
    length = float(times[-1])
    if T < 6 or length <= 0.1:
        return 0.35 * length, 0.65 * length
    hand_p = np.zeros((T, 3), dtype=float)
    pel_p = np.zeros((T, 3), dtype=float)
    for fi in range(T):
        W = _frame_world(sk, Q[fi], Tr[fi], Sc[fi])
        hand_p[fi] = W[idx["r_ha"]][:3, 3]
        pel_p[fi] = W[idx["pel"]][:3, 3]
    # Measure hand reach from pelvis; peak thrust occurs near max reach / velocity in middle-late clip
    rel = np.linalg.norm(hand_p - pel_p, axis=1)
    lo_i = max(1, int(0.25 * T))
    hi_i = max(lo_i + 1, int(0.92 * T))
    peak_i = lo_i + int(np.argmax(rel[lo_i:hi_i]))
    t_thrust = float(times[peak_i])
    t_chamber = max(0.10 * length, t_thrust - min(0.70, 0.25 * length))
    return t_chamber, t_thrust


def blade_clearance_pass(clip, sk, blade_len=1.05, cloth_margin=0.06, smooth_iters=2):
    """Ensure the weapon blade (+Y of `Bip01 Prop2`) never clips the fighter's own torso,
    thighs, shins, or loose coat skirt. Modifies `clip` in-place and returns diagnostics.
    """
    idx = _resolve_indices(sk)
    if idx is None:
        return {"applied": False, "reason": "skeleton missing right arm or Bip01 Prop2"}

    Q, Tr, Sc = _extract_arrays(clip, sk)
    T = len(clip.times)
    min_before = 9.9
    min_after = 9.9
    frames_adjusted = 0

    for fi in range(T):
        q_loc, t_loc, s_loc = Q[fi], Tr[fi], Sc[fi]
        W = _frame_world(sk, q_loc, t_loc, s_loc)
        clr0, _, _, _ = _blade_penetration(W, idx, blade_len=blade_len, cloth_margin=cloth_margin)
        min_before = min(min_before, clr0)
        adjusted = False

        for _ in range(5):
            W = _frame_world(sk, q_loc, t_loc, s_loc)
            clr, worst_s, push, aim = _blade_penetration(W, idx, blade_len=blade_len, cloth_margin=cloth_margin)
            if float(np.linalg.norm(push)) < 0.005:
                break
            adjusted = True
            right_dir = mx.norm(W[idx["r_sh"]][:3, 3] - W[idx["l_sh"]][:3, 3])

            # 1. If the outer blade (s > 0.28m) is grazing the leg/coat, deflect wrist + prop outward first
            #    (a small 15-25 deg outward pivot moves a 1m blade tip 30-45cm clear cleanly).
            if worst_s > 0.25 and aim is not None:
                bdir = mx.norm(W[idx["prop"]][:3, 1])
                _rotate_bone_toward(W, q_loc, sk, idx["r_ha"], bdir, aim, weight=0.45)
                W = _frame_world(sk, q_loc, t_loc, s_loc)
                _rotate_bone_toward(W, q_loc, sk, idx["prop"], mx.norm(W[idx["prop"]][:3, 1]), aim, weight=0.85)
                W = _frame_world(sk, q_loc, t_loc, s_loc)
                _, _, push, _ = _blade_penetration(W, idx, blade_len=blade_len, cloth_margin=cloth_margin)
                if float(np.linalg.norm(push)) < 0.005:
                    break

            # 2. Push hand outboard via 2-bone arm IK if hilt/base is still close to hip/torso
            sh = W[idx["r_sh"]][:3, 3]
            el = W[idx["r_el"]][:3, 3]
            ha = W[idx["r_ha"]][:3, 3]
            el_new, ha_new = _solve_arm_2bone(sh, el, ha, ha + push, pole_hint=right_dir)
            _rotate_bone_toward(W, q_loc, sk, idx["r_sh"], el - sh, el_new - sh, weight=1.0)
            W = _frame_world(sk, q_loc, t_loc, s_loc)
            _rotate_bone_toward(W, q_loc, sk, idx["r_el"], W[idx["r_ha"]][:3, 3] - W[idx["r_el"]][:3, 3],
                                ha_new - W[idx["r_el"]][:3, 3], weight=1.0)

        if adjusted:
            frames_adjusted += 1

    # Smooth adjusted right-arm + prop tracks so clearance transitions never pop
    for _ in range(int(smooth_iters)):
        for bi in (idx["r_sh"], idx["r_el"], idx["r_ha"], idx["prop"]):
            qs = Q[:, bi].copy()
            for fi in range(1, T - 1):
                q_mid = mx.q_slerp(qs[fi - 1], qs[fi + 1], 0.5)
                Q[fi, bi] = mx.q_slerp(qs[fi], q_mid, 0.35)

    for fi in range(T):
        W = _frame_world(sk, Q[fi], Tr[fi], Sc[fi])
        clr_f, _, _, _ = _blade_penetration(W, idx, blade_len=blade_len, cloth_margin=cloth_margin)
        min_after = min(min_after, clr_f)

    _write_back_bones(clip, Q, (idx["r_sh"], idx["r_el"], idx["r_ha"], idx["prop"]))
    return {
        "applied": True,
        "frames_adjusted": frames_adjusted,
        "blade_len_m": round(float(blade_len), 3),
        "min_clearance_before_m": round(float(min_before), 4),
        "min_clearance_after_m": round(float(min_after), 4),
    }


def apply_strike_director(clip, sk, intent="thrust", chamber_s=None, thrust_s=None,
                          blade_len=1.05, cloth_margin=0.06, chamber_pull_m=0.18,
                          thrust_drive_m=0.18):
    """Apply Strike Director (`intent="thrust" | "slash" | "clearance"`) + Blade Self-Clearance.

    Modifies `clip` in-place and returns a structured telemetry dict.
    """
    intent_k = (intent or "off").strip().lower()
    if intent_k == "off":
        return {"applied": False, "intent": "off"}
    if intent_k not in ("clearance", "thrust", "slash"):
        raise ValueError(f"Unknown strike director intent {intent!r} (valid: off, clearance, thrust, slash)")

    idx = _resolve_indices(sk)
    if idx is None:
        return {"applied": False, "intent": intent_k, "reason": "skeleton missing right arm or Bip01 Prop2"}

    if intent_k == "clearance":
        rep = blade_clearance_pass(clip, sk, blade_len=blade_len, cloth_margin=cloth_margin)
        rep["intent"] = "clearance"
        return rep

    Q, Tr, Sc = _extract_arrays(clip, sk)
    times = np.asarray(clip.times, dtype=float)
    T = len(times)
    length = float(times[-1]) if T else 0.0

    auto_c, auto_t = _detect_strike_window(times, sk, Q, Tr, Sc, idx)
    t_chamber = auto_c if chamber_s is None else float(chamber_s)
    t_thrust = auto_t if thrust_s is None else float(thrust_s)
    if t_thrust <= t_chamber + 0.15:
        t_chamber = max(0.05, t_thrust - 0.55)

    # Measure strike axis at peak thrust frame
    fi_peak = int(np.clip(np.searchsorted(times, t_thrust), 0, T - 1))
    W_peak = _frame_world(sk, Q[fi_peak], Tr[fi_peak], Sc[fi_peak])
    fore_peak = mx.norm(W_peak[idx["r_ha"]][:3, 3] - W_peak[idx["r_el"]][:3, 3])
    blade_before_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(mx.norm(W_peak[idx["prop"]][:3, 1]), fore_peak), -1.0, 1.0))))
    thrust_dir = mx.norm(np.array([fore_peak[0], float(np.clip(fore_peak[1], -0.20, 0.15)), fore_peak[2]]))

    c_start = max(0.0, t_chamber - 0.65)
    c_end = min(length, t_chamber + 0.35)
    th_start = max(0.0, t_thrust - 0.45)
    th_end = min(length, t_thrust + 0.80)
    stab_in0 = max(0.0, t_thrust - 0.65)
    stab_in1 = max(stab_in0 + 0.15, t_thrust - 0.25)
    stab_out0 = min(length, t_thrust + 0.65)
    stab_out1 = min(length, stab_out0 + 0.35)

    for fi in range(T):
        t = float(times[fi])
        w_chamber = _bell(t, c_start, t_chamber, c_end)
        w_thrust = _bell(t, th_start, t_thrust, th_end)
        if intent_k == "thrust":
            if t < stab_in0:
                w_stab = 0.0
            elif t < stab_in1:
                w_stab = _smoothstep((t - stab_in0) / max(stab_in1 - stab_in0, 1e-6))
            elif t <= stab_out0:
                w_stab = 1.0
            elif t < stab_out1:
                w_stab = 1.0 - _smoothstep((t - stab_out0) / max(stab_out1 - stab_out0, 1e-6))
            else:
                w_stab = 0.0
        else:
            w_stab = 0.0

        q_loc, t_loc, s_loc = Q[fi], Tr[fi], Sc[fi]
        W = _frame_world(sk, q_loc, t_loc, s_loc)
        right_dir = mx.norm(W[idx["r_sh"]][:3, 3] - W[idx["l_sh"]][:3, 3])

        if w_chamber > 1e-4 or w_thrust > 1e-4:
            sh = W[idx["r_sh"]][:3, 3]
            el = W[idx["r_el"]][:3, 3]
            ha = W[idx["r_ha"]][:3, 3]
            delta = (
                (-float(chamber_pull_m) * w_chamber + float(thrust_drive_m) * w_thrust) * thrust_dir
                + (0.16 * w_chamber + 0.12 * w_thrust) * right_dir
                + (0.18 * w_chamber + 0.12 * w_thrust) * UP
            )
            el_new, ha_new = _solve_arm_2bone(sh, el, ha, ha + delta, pole_hint=right_dir)
            _rotate_bone_toward(W, q_loc, sk, idx["r_sh"], el - sh, el_new - sh, weight=1.0)
            W = _frame_world(sk, q_loc, t_loc, s_loc)
            _rotate_bone_toward(W, q_loc, sk, idx["r_el"], W[idx["r_ha"]][:3, 3] - W[idx["r_el"]][:3, 3],
                                ha_new - W[idx["r_el"]][:3, 3], weight=1.0)

        if w_stab > 1e-4:
            W = _frame_world(sk, q_loc, t_loc, s_loc)
            fore_now = mx.norm(W[idx["r_ha"]][:3, 3] - W[idx["r_el"]][:3, 3])
            aim = mx.norm(0.45 * fore_now + 0.55 * thrust_dir)
            blade_now = mx.norm(W[idx["prop"]][:3, 1])
            _rotate_bone_toward(W, q_loc, sk, idx["r_ha"], blade_now, aim, weight=0.55 * w_stab)
            W = _frame_world(sk, q_loc, t_loc, s_loc)
            _rotate_bone_toward(W, q_loc, sk, idx["prop"], mx.norm(W[idx["prop"]][:3, 1]), aim, weight=1.0 * w_stab)

    _write_back_bones(clip, Q, (idx["r_sh"], idx["r_el"], idx["r_ha"], idx["prop"]))

    # Always finish with the cloth-aware blade self-stab clearance guard + shoulder twist cave-in guard
    clr_rep = blade_clearance_pass(clip, sk, blade_len=blade_len, cloth_margin=cloth_margin, smooth_iters=2)
    from . import mesh_clearance as mc
    tw_rep = mc.check_and_clamp_shoulder_twist(clip, sk, max_twist_deg=75.0, clamp=True)

    Q_fin, Tr_fin, Sc_fin = _extract_arrays(clip, sk)
    W_fin = _frame_world(sk, Q_fin[fi_peak], Tr_fin[fi_peak], Sc_fin[fi_peak])
    fore_fin = mx.norm(W_fin[idx["r_ha"]][:3, 3] - W_fin[idx["r_el"]][:3, 3])
    blade_after_deg = float(np.degrees(np.arccos(np.clip(
        np.dot(mx.norm(W_fin[idx["prop"]][:3, 1]), fore_fin), -1.0, 1.0))))

    return {
        "applied": True,
        "intent": intent_k,
        "chamber_s": round(t_chamber, 3),
        "thrust_s": round(t_thrust, 3),
        "blade_to_forearm_before_deg": round(blade_before_deg, 1),
        "blade_to_forearm_after_deg": round(blade_after_deg, 1),
        "clearance": clr_rep,
        "shoulder_twist": tw_rep,
    }
