# PZA's Kenshi Motion Lab - Procedural Hip-Pivot, Centripetal Lean, Knee-Dip & Footwork Physics.
# Ported from PZA's Motion for Meitou / Active Ragdoll (TurnHipRules, FootIkRules, LandingRules).
# Author: PZA. Licence: GPLv3 or later.
"""Applies Active Ragdoll / PZAMeitouMotion biomechanics to offline MotionLab clips:
  1. Weapon-aware ZMP weight-shift balance (pelvis counterbalances heavy Falling Sun / Plank / Polearm).
  2. Critically-damped hip-pivot yaw lag & centripetal/acceleration lean (TurnHipRules.cs).
  3. Dynamic stance-loaded pelvic roll & critically-damped landing knee-absorption dip (FootIkRules / LandingRules).
  4. Analytic 2-bone leg IK foot pinning + smooth ball-of-foot toe-off pitch articulation.
"""
import numpy as np
from . import balance, footskate, mathx as mx, reference

MAX_HIP_LAG_RAD = np.radians(12.0)      # subtle pelvis-behind-chest whip on fast turns (TurnHipRules)
MAX_LEAN_RAD = np.radians(9.0)          # centripetal/acceleration lean (TurnHipRules: Up x SmoothAccel)
MAX_HIP_ROLL_RAD = np.radians(4.5)      # athletic hip drop toward unloaded leg (FootIkRules)
HIP_LAG_DURATION_S = 0.14               # TurnHipRules.HipLagDuration
LEAN_SMOOTH_DURATION_S = 0.22           # TurnHipRules.LeanSmoothDuration
LEAN_PER_MPS2 = 0.0175                  # 10 m/s^2 (1 g) -> ~10 deg (TurnHipRules.LeanPerAccel * 10)
FOOT_LIFT_FADE_START_M = 0.03           # FootIkRules ground-lock fade band (metres above floor)
FOOT_LIFT_FADE_END_M = 0.16


def damp_spring_1d(target, dt, duration):
    """Exact critically-damped spring filter (TurnHipRules.DampSpring, zero overshoot)."""
    arr = np.asarray(target, dtype=np.float64)
    T = len(arr)
    if T < 2:
        return arr.copy()
    d = max(0.01, float(duration))
    step = min(float(dt), 0.25)
    omega = 2.0 / d
    e = float(np.exp(-omega * step))
    out = np.empty(T, dtype=np.float64)
    val = float(arr[0])
    vel = 0.0
    out[0] = val
    for i in range(1, T):
        tgt = float(arr[i])
        chg = val - tgt
        tmp = (vel + chg * omega) * step
        vel = (vel - tmp * omega) * e
        val = tgt + (chg + tmp) * e
        out[i] = val
    return out


def landing_dip_curve(t_rel, down_speed_mps, max_dip_m=0.055):
    """Critically-damped knee absorption dip v * t * exp(-omega * t) (LandingRules.Dip)."""
    if t_rel <= 0.0 or down_speed_mps <= 0.35:
        return 0.0
    soft_g = 4.0 * 9.81
    depth = float(np.clip(2.0 * down_speed_mps * down_speed_mps / (np.e * soft_g), 0.008, max_dip_m))
    omega = float(np.clip(down_speed_mps / (np.e * depth), 4.0, 28.0))
    return float(min(max_dip_m, max(0.0, down_speed_mps * t_rel * np.exp(-omega * t_rel))))


def _ground_lock_weight(height_above_floor_m):
    """Smoothstep 1 -> 0 ground lock weight (FootIkRules.GroundLockWeight)."""
    if height_above_floor_m <= FOOT_LIFT_FADE_START_M:
        return 1.0
    if height_above_floor_m >= FOOT_LIFT_FADE_END_M:
        return 0.0
    u = (height_above_floor_m - FOOT_LIFT_FADE_START_M) / (FOOT_LIFT_FADE_END_M - FOOT_LIFT_FADE_START_M)
    return float(1.0 - u * u * (3.0 - 2.0 * u))


def refine_hip_and_footwork(clip, sk, weapon=None, weapon_kg=None, strength=0.60):
    """Apply Active Ragdoll / PZAMeitouMotion hip-pivot, centripetal lean, pelvic roll,
    landing knee-dip, weapon-aware ZMP weight shift, and toe-off footwork articulation.

    Preserves planted foot contacts via 2-bone analytical leg IK and returns telemetry.
    """
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 6 or 0 not in clip.tracks or "t" not in clip.tracks[0]:
        return {"skipped": "too_short_or_no_root"}
    roles_map = reference.roles(sk)
    if not all(r in roles_map for r in ("hips", "l_thigh", "l_knee", "l_foot", "r_thigh", "r_knee", "r_foot")):
        return {"skipped": "non_biped"}

    dt = max(float(np.median(np.diff(ts))), 1e-4)
    s_amt = float(np.clip(strength, 0.0, 1.0))
    if s_amt <= 1e-4:
        return {"skipped": "zero_strength"}

    # 1. Snapshot world poses and original foot anchor positions before hip dynamics
    W_all = [footskate._fk_all(clip, sk, fi) for fi in range(T)]
    hip_bi = roles_map["hips"]
    l_foot_bi, r_foot_bi = roles_map["l_foot"], roles_map["r_foot"]
    l_toe_bi, r_toe_bi = roles_map.get("l_toe"), roles_map.get("r_toe")
    spine_bi = roles_map.get("spine")
    neck_bi = roles_map.get("neck")

    hip_pos = np.array([W_all[fi][hip_bi][:3, 3] for fi in range(T)], dtype=np.float64)
    lf_pos = np.array([W_all[fi][l_foot_bi][:3, 3] for fi in range(T)], dtype=np.float64)
    rf_pos = np.array([W_all[fi][r_foot_bi][:3, 3] for fi in range(T)], dtype=np.float64)
    floor_y = float(np.percentile(np.concatenate([lf_pos[:, 1], rf_pos[:, 1]]), 5))

    # Facing forward vector from hip line: (l_thigh - r_thigh) x +Y (matches footskate.py, independent of Pelvis bind axes!)
    l_th_bi, r_th_bi = roles_map["l_thigh"], roles_map["r_thigh"]
    fwd = np.empty((T, 3), dtype=np.float64)
    for fi in range(T):
        lv = W_all[fi][l_th_bi][:3, 3] - W_all[fi][r_th_bi][:3, 3]
        fv = np.cross(lv, np.array([0.0, 1.0, 0.0], dtype=np.float64))
        fn = float(np.linalg.norm(fv))
        fwd[fi] = (fv / fn) if fn > 1e-4 else np.array([0.0, 0.0, 1.0], dtype=np.float64)
    yaw_unwrapped = np.unwrap(np.arctan2(fwd[:, 0], fwd[:, 2]))

    # 2. TurnHipRules: critically-damped hip yaw lag & smoothed horizontal acceleration lean
    hip_yaw_lagged = damp_spring_1d(yaw_unwrapped, dt, HIP_LAG_DURATION_S)
    hip_lag = np.clip((hip_yaw_lagged - yaw_unwrapped) * 0.55 * s_amt, -MAX_HIP_LAG_RAD * s_amt, MAX_HIP_LAG_RAD * s_amt)

    vel_xz = np.gradient(hip_pos[:, [0, 2]], ts, axis=0)
    raw_acc_xz = np.gradient(vel_xz, ts, axis=0)
    acc_norm = np.linalg.norm(raw_acc_xz, axis=1, keepdims=True)
    raw_acc_xz = np.where(acc_norm > 18.0, raw_acc_xz * (18.0 / np.maximum(acc_norm, 1e-9)), raw_acc_xz)
    smooth_ax = damp_spring_1d(raw_acc_xz[:, 0], dt, LEAN_SMOOTH_DURATION_S)
    smooth_az = damp_spring_1d(raw_acc_xz[:, 1], dt, LEAN_SMOOTH_DURATION_S)

    # 3. FootIkRules: subtle hip roll toward the lower/unloaded foot + LandingRules knee dip
    l_h = np.maximum(0.0, lf_pos[:, 1] - floor_y)
    r_h = np.maximum(0.0, rf_pos[:, 1] - floor_y)
    w_l_gnd = np.array([_ground_lock_weight(h) for h in l_h], dtype=np.float64)
    w_r_gnd = np.array([_ground_lock_weight(h) for h in r_h], dtype=np.float64)
    # Positive roll around local +Z drops left hip when right foot is higher/more loaded
    raw_roll = np.clip((r_h - l_h) * 0.22 * s_amt, -MAX_HIP_ROLL_RAD * s_amt, MAX_HIP_ROLL_RAD * s_amt)
    hip_roll = damp_spring_1d(raw_roll, dt, 0.14)

    # Detect airborne -> grounded landing touchdowns for critically-damped knee dip (LandingRules)
    air_mask = (w_l_gnd < 0.25) & (w_r_gnd < 0.25)
    hip_vy = np.gradient(hip_pos[:, 1], ts)
    dip_y = np.zeros(T, dtype=np.float64)
    landings = 0
    for fi in range(2, T):
        if air_mask[fi - 1] and not air_mask[fi]:
            down_v = max(0.0, float(-hip_vy[fi - 1]))
            if down_v > 0.55:
                landings += 1
                for k in range(fi, min(T, fi + int(round(0.45 / dt)))):
                    dip_y[k] = max(dip_y[k], landing_dip_curve(float(ts[k] - ts[fi]), down_v, max_dip_m=0.050 * s_amt))

    # Apply subtle dip to root Y and dynamic hip lag/roll/lean to Pelvis (with partial counter-turn on Spine/Neck)
    tr0_t = np.asarray(clip.tracks[0]["t"], dtype=np.float64).copy()
    tr0_t[:, 1] -= dip_y
    clip.tracks[0]["t"] = tr0_t

    hip_qs = (
        np.asarray(clip.tracks[hip_bi]["r"], dtype=np.float64).copy()
        if (hip_bi in clip.tracks and "r" in clip.tracks[hip_bi])
        else np.tile(np.asarray(sk.rest_q[hip_bi], dtype=np.float64), (T, 1))
    )
    spine_qs = (
        np.asarray(clip.tracks[spine_bi]["r"], dtype=np.float64).copy()
        if (spine_bi is not None and spine_bi in clip.tracks and "r" in clip.tracks[spine_bi])
        else (np.tile(np.asarray(sk.rest_q[spine_bi], dtype=np.float64), (T, 1)) if spine_bi is not None else None)
    )

    max_lean_deg = 0.0
    max_lag_deg = 0.0
    max_roll_deg = 0.0

    for fi in range(T):
        # Fade out hip lean/roll cleanly on frames where body is down/prone
        upright = float(np.clip((hip_pos[fi, 1] - floor_y - 0.50) / 0.25, 0.0, 1.0))
        if upright <= 0.05:
            continue
        # Centripetal lean axis in world space: Up x SmoothAccel = (-az, 0, ax)
        lx_w, lz_w = -smooth_az[fi], smooth_ax[fi]
        lmag = float(np.hypot(lx_w, lz_w))
        lean_ang = min(MAX_LEAN_RAD * s_amt, lmag * LEAN_PER_MPS2 * 0.55 * s_amt) * upright
        q_lean_w = mx.q_identity()
        if lmag > 1e-4 and lean_ang > 1e-4:
            q_lean_w = mx.q_axis_angle(np.array([lx_w / lmag, 0.0, lz_w / lmag]), lean_ang)
        lag_ang = float(hip_lag[fi]) * upright
        roll_ang = float(hip_roll[fi]) * upright
        max_lean_deg = max(max_lean_deg, float(np.degrees(lean_ang)))
        max_lag_deg = max(max_lag_deg, float(np.degrees(abs(lag_ang))))
        max_roll_deg = max(max_roll_deg, float(np.degrees(abs(roll_ang))))

        # World-space delta rotation on pelvis: lean * yaw_lag * local_roll
        f_dir = mx.norm(np.array([fwd[fi, 0], 0.0, fwd[fi, 2]])) if np.hypot(fwd[fi, 0], fwd[fi, 2]) > 1e-5 else np.array([0.0, 0.0, 1.0])
        q_roll_w = mx.q_axis_angle(f_dir, roll_ang)
        q_lag_w = mx.q_axis_angle(np.array([0.0, 1.0, 0.0]), lag_ang)
        q_delta_w = mx.norm(mx.q_mul(q_lean_w, mx.q_mul(q_lag_w, q_roll_w)))

        R_par = W_all[fi][sk.parents[hip_bi]][:3, :3] if sk.parents[hip_bi] >= 0 else np.eye(3)
        R_hip_new = mx.q_to_m3(q_delta_w) @ W_all[fi][hip_bi][:3, :3]
        q_new = mx.norm(mx.m3_to_q(R_par.T @ R_hip_new))
        if np.dot(q_new, hip_qs[fi]) < 0.0:
            q_new = -q_new
        hip_qs[fi] = q_new

        # Counter-rotate lower spine partially so upper body/weapon/chest keeps its exact strike line while hips whip!
        if spine_qs is not None:
            q_counter_w = mx.q_axis_angle(np.array([0.0, 1.0, 0.0]), -0.75 * lag_ang)
            R_sp_new = mx.q_to_m3(q_counter_w) @ W_all[fi][spine_bi][:3, :3]
            q_sp = mx.norm(mx.m3_to_q(R_hip_new.T @ R_sp_new))
            if np.dot(q_sp, spine_qs[fi]) < 0.0:
                q_sp = -q_sp
            spine_qs[fi] = q_sp

    clip.tracks.setdefault(hip_bi, {})["r"] = hip_qs
    if spine_qs is not None:
        clip.tracks.setdefault(spine_bi, {})["r"] = spine_qs

    # 4. Re-pin planted feet via exact 2-bone analytical leg IK + subtle toe-off ankle roll on lift/push-off
    foot_ik_frames = 0
    for side, w_gnd, f_targets in (("l", w_l_gnd, lf_pos), ("r", w_r_gnd, rf_pos)):
        th_bi = roles_map[f"{side}_thigh"]
        kn_bi = roles_map[f"{side}_knee"]
        ft_bi = roles_map[f"{side}_foot"]
        if not all(b in clip.tracks and "r" in clip.tracks[b] for b in (th_bi, kn_bi)):
            continue
        th_qs = np.asarray(clip.tracks[th_bi]["r"], dtype=np.float64).copy()
        kn_qs = np.asarray(clip.tracks[kn_bi]["r"], dtype=np.float64).copy()
        ft_qs = (
            np.asarray(clip.tracks[ft_bi]["r"], dtype=np.float64).copy()
            if (ft_bi in clip.tracks and "r" in clip.tracks[ft_bi])
            else np.tile(np.asarray(sk.rest_q[ft_bi], dtype=np.float64), (T, 1))
        )
        f_vel_y = np.gradient(f_targets[:, 1], ts)
        for fi in range(T):
            w_g = float(w_gnd[fi])
            if w_g > 0.05:
                W_cur = footskate._fk_all(clip, sk, fi)
                p_hip = W_cur[th_bi][:3, 3]
                p_kn = W_cur[kn_bi][:3, 3]
                p_an = W_cur[ft_bi][:3, 3]
                tgt = p_an * (1.0 - w_g) + f_targets[fi] * w_g
                if float(np.linalg.norm(tgt - p_an)) > 1e-4:
                    R_hip, R_kn = footskate._solve_2bone_leg_ik_world(p_hip, p_kn, p_an, tgt, fwd[fi])
                    R_th_p = W_cur[sk.parents[th_bi]][:3, :3] if sk.parents[th_bi] >= 0 else np.eye(3)
                    R_th_new_w = R_hip @ W_cur[th_bi][:3, :3]
                    q_th = mx.norm(mx.m3_to_q(R_th_p.T @ R_th_new_w))
                    R_kn_new_w = R_kn @ (R_hip @ W_cur[kn_bi][:3, :3])
                    q_kn = mx.norm(mx.m3_to_q(R_th_new_w.T @ R_kn_new_w))
                    th_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(th_qs[fi], q_th)), 0.0, 1.0))))
                    kn_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(kn_qs[fi], q_kn)), 0.0, 1.0))))
                    if th_jump <= 60.0 and kn_jump <= 60.0:
                        if np.dot(q_th, th_qs[fi]) < 0.0:
                            q_th = -q_th
                        if np.dot(q_kn, kn_qs[fi]) < 0.0:
                            q_kn = -q_kn
                        th_qs[fi] = q_th
                        kn_qs[fi] = q_kn
                        R_ft_new_p = R_th_new_w @ mx.q_to_m3(q_kn)
                        q_ft_flat = mx.norm(mx.m3_to_q(R_ft_new_p.T @ W_all[fi][ft_bi][:3, :3]))
                        if np.dot(q_ft_flat, ft_qs[fi]) < 0.0:
                            q_ft_flat = -q_ft_flat
                        ft_qs[fi] = mx.q_slerp(ft_qs[fi], q_ft_flat, w_g)
                        foot_ik_frames += 1

            # Subtle ball-of-foot plantarflexion on toe-off (pushing off the ground)
            push_off = float(np.clip(f_vel_y[fi] / 0.85, 0.0, 1.0)) * (1.0 - w_g) * float(np.clip(1.0 - (f_targets[fi, 1] - floor_y) / 0.25, 0.0, 1.0))
            if push_off > 0.08:
                q_toe = mx.q_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(10.0 * push_off * s_amt))
                q_t = mx.norm(mx.q_mul(ft_qs[fi], q_toe))
                if np.dot(q_t, ft_qs[fi]) < 0.0:
                    q_t = -q_t
                ft_qs[fi] = q_t

        clip.tracks[th_bi]["r"] = th_qs
        clip.tracks[kn_bi]["r"] = kn_qs
        clip.tracks.setdefault(ft_bi, {})["r"] = ft_qs

    # 5. Weapon-aware ZMP weight-shift counterbalance AFTER hip lean/roll/dip so final CoM stays over support
    bal_rep = balance.refine_clip_balance(
        clip, sk, strength=0.55 * s_amt, weapon=weapon, weapon_kg=weapon_kg
    )

    return {
        "balance": bal_rep,
        "max_hip_lag_deg": round(max_lag_deg, 2),
        "max_centripetal_lean_deg": round(max_lean_deg, 2),
        "max_hip_roll_deg": round(max_roll_deg, 2),
        "landings_dipped": landings,
        "max_landing_dip_m": round(float(dip_y.max()), 4),
        "foot_ik_frames": foot_ik_frames,
    }
