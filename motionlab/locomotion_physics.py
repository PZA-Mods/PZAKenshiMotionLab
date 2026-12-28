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
MAX_LEAN_RAD = np.radians(9.0)          # centripetal/acceleration lean (TurnHipRules: Cross(UnitY, SmoothAccel))
MAX_HIP_ROLL_RAD = np.radians(4.5)      # athletic hip drop toward unloaded leg (FootIkRules)
HIP_LAG_DURATION_S = 0.14               # TurnHipRules.HipLagDuration
LEAN_SMOOTH_DURATION_S = 0.22           # TurnHipRules.LeanSmoothDuration
LEAN_PER_MPS2 = 0.0175                  # 10 m/s^2 (1 g) -> ~10 deg (TurnHipRules.LeanPerAccel * 10)
FOOT_LIFT_FADE_START_M = 0.03           # FootIkRules ground-lock fade band (metres above floor)
FOOT_LIFT_FADE_END_M = 0.16
END_FADE_S = 0.20                       # a one-shot's changes fade to nothing over this long at both ends
LOOP_SEAM_DEG = 0.5                     # first and last frame this close in every bone: the clip is a loop
LOOP_SEAM_M = 0.002


def damp_spring_1d(target, dt, duration, wrap=False):
    """Exact critically-damped spring filter (TurnHipRules.DampSpring, zero overshoot).

    wrap: the samples are one cycle of a loop whose last sample is its first again (plus a whole number of turns
    for an angle). The spring then runs round the loop until it has settled, so the result closes as the input
    does: out[-1] - out[0] == target[-1] - target[0]. Without it the spring starts at rest on the first sample."""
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

    def advance(tgt):
        nonlocal val, vel
        chg = val - tgt
        tmp = (vel + chg * omega) * step
        vel = (vel - tmp * omega) * e
        val = tgt + (chg + tmp) * e

    turn = float(arr[-1] - arr[0]) if wrap else 0.0
    if wrap:
        cycles = max(2, int(np.ceil(6.0 * d / max(step * (T - 1), 1e-9))))   # six time constants of warm-up
        for _ in range(cycles):
            for i in range(1, T):
                advance(float(arr[i]))
            val -= turn                                                      # the next cycle starts where this one did
    out[0] = val
    for i in range(1, T):
        advance(float(arr[i]))
        out[i] = val
    if wrap:
        out[-1] = out[0] + turn
    return out


def is_loop(clip, sk=None):
    """True when the clip's last frame is its first again: every rotation within LOOP_SEAM_DEG, every height within
    LOOP_SEAM_M (the root may have travelled along the ground)."""
    for tr in clip.tracks.values():
        if "r" in tr:
            a, b = np.asarray(tr["r"][0], float), np.asarray(tr["r"][-1], float)
            d = abs(float(np.dot(a, b))) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-12)
            if np.degrees(2.0 * np.arccos(min(1.0, d))) > LOOP_SEAM_DEG:
                return False
        if "t" in tr and abs(float(tr["t"][0][1] - tr["t"][-1][1])) > LOOP_SEAM_M:
            return False
    return True


def end_fade(ts, fade_s=END_FADE_S):
    """Weights 0 at the first and last frame rising smoothly to 1 inside the clip (a quarter of the clip at most)."""
    ts = np.asarray(ts, dtype=np.float64)
    span = float(ts[-1] - ts[0])
    f = max(1e-6, min(float(fade_s), 0.25 * span))
    u = np.clip(np.minimum(ts - ts[0], ts[-1] - ts) / f, 0.0, 1.0)
    return u * u * (3.0 - 2.0 * u)


def _gradient(arr, ts, wrap=False):
    """d/dt along axis 0. wrap: the last sample is the first one again (plus whatever the loop travels), so the ends
    get the same centred difference as every other frame and the result closes."""
    arr = np.asarray(arr, dtype=np.float64)
    if not wrap or len(arr) < 4:
        return np.gradient(arr, ts, axis=0)
    go = arr[-1] - arr[0]
    period = float(ts[-1] - ts[0])
    ext = np.concatenate([arr[-3:-1] - go, arr, arr[1:3] + go], axis=0)
    ets = np.concatenate([ts[-3:-1] - period, ts, ts[1:3] + period])
    return np.gradient(ext, ets, axis=0)[2:-2]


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


def refine_hip_and_footwork(clip, sk, weapon=None, weapon_kg=None, strength=0.60, loop=None):
    """Apply Active Ragdoll / PZAMeitouMotion hip-pivot, centripetal lean, pelvic roll,
    landing knee-dip, weapon-aware ZMP weight shift, and toe-off footwork articulation.

    Preserves planted foot contacts via 2-bone analytical leg IK and returns telemetry.

    loop: True = the clip is a loop (its last frame is its first): every filter runs round the loop, so the seam
    stays closed. False = a one-shot: every change fades to nothing at both ends, so the first and last frame stay
    as they were given. None (default) = a loop if is_loop() says so.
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
    wrap = bool(is_loop(clip, sk) if loop is None else loop)
    env = np.ones(T, dtype=np.float64) if wrap else end_fade(ts)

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
    hip_yaw_lagged = damp_spring_1d(yaw_unwrapped, dt, HIP_LAG_DURATION_S, wrap=wrap)
    hip_lag = np.clip((hip_yaw_lagged - yaw_unwrapped) * 0.55 * s_amt, -MAX_HIP_LAG_RAD * s_amt, MAX_HIP_LAG_RAD * s_amt)

    vel_xz = _gradient(hip_pos[:, [0, 2]], ts, wrap)
    raw_acc_xz = np.gradient(vel_xz, ts, axis=0)
    if wrap and T >= 4:                       # a loop's velocity closes, so its acceleration is taken round the seam
        period = float(ts[-1] - ts[0])
        ext = np.concatenate([vel_xz[-3:-1], vel_xz, vel_xz[1:3]], axis=0)
        raw_acc_xz = np.gradient(ext, np.concatenate([ts[-3:-1] - period, ts, ts[1:3] + period]), axis=0)[2:-2]
    acc_norm = np.linalg.norm(raw_acc_xz, axis=1, keepdims=True)
    raw_acc_xz = np.where(acc_norm > 18.0, raw_acc_xz * (18.0 / np.maximum(acc_norm, 1e-9)), raw_acc_xz)
    smooth_ax = damp_spring_1d(raw_acc_xz[:, 0], dt, LEAN_SMOOTH_DURATION_S, wrap=wrap)
    smooth_az = damp_spring_1d(raw_acc_xz[:, 1], dt, LEAN_SMOOTH_DURATION_S, wrap=wrap)

    # 3. FootIkRules: subtle hip roll toward the lower/unloaded foot + LandingRules knee dip
    l_h = np.maximum(0.0, lf_pos[:, 1] - floor_y)
    r_h = np.maximum(0.0, rf_pos[:, 1] - floor_y)
    w_l_gnd = np.array([_ground_lock_weight(h) for h in l_h], dtype=np.float64)
    w_r_gnd = np.array([_ground_lock_weight(h) for h in r_h], dtype=np.float64)
    # Positive roll around local +Z drops left hip when right foot is higher/more loaded
    raw_roll = np.clip((r_h - l_h) * 0.22 * s_amt, -MAX_HIP_ROLL_RAD * s_amt, MAX_HIP_ROLL_RAD * s_amt)
    hip_roll = damp_spring_1d(raw_roll, dt, 0.14, wrap=wrap)

    # Detect airborne -> grounded landing touchdowns for critically-damped knee dip (LandingRules)
    air_mask = (w_l_gnd < 0.25) & (w_r_gnd < 0.25)
    hip_vy = _gradient(hip_pos[:, 1], ts, wrap)
    dip_y = np.zeros(T, dtype=np.float64)
    landings = 0
    for fi in range(2, T):
        if air_mask[fi - 1] and not air_mask[fi]:
            down_v = max(0.0, float(-hip_vy[fi - 1]))
            if down_v > 0.55:
                landings += 1
                n_dip = int(round(0.45 / dt))
                for j in range(n_dip):
                    k = fi + j
                    if k >= T:
                        if not wrap:
                            break
                        k = (k - (T - 1)) % (T - 1)       # a loop's landing settles on into its first frames
                    dip_y[k] = max(dip_y[k], landing_dip_curve(float(j * dt), down_v, max_dip_m=0.050 * s_amt))
    if wrap:
        dip_y[-1] = dip_y[0]
    dip_y *= env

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
        # Fade out hip lean/roll cleanly on frames where body is down/prone, lying or upside down (a roll), and at
        # both ends of a one-shot
        upright = float(np.clip((hip_pos[fi, 1] - floor_y - 0.50) / 0.25, 0.0, 1.0)) * balance._torso_upright(W_all[fi], roles_map) * float(env[fi])
        if upright <= 0.05:
            continue
        # Centripetal lean axis in world space, as TurnHipRules.BuildOutput: Cross(UnitY, SmoothAccel) = (az, 0, -ax).
        # A turn about it by a positive angle tips the top of the body toward the acceleration (into the turn).
        lx_w, lz_w = smooth_az[fi], -smooth_ax[fi]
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

        # The spine keeps the world turn it had, so chest and weapon stay on their strike line while the hips whip
        # and roll under them; only the lean goes on up, as the whole body leans.
        if spine_qs is not None:
            R_sp_new = mx.q_to_m3(q_lean_w) @ W_all[fi][spine_bi][:3, :3]
            q_sp = mx.norm(mx.m3_to_q(R_hip_new.T @ R_sp_new))
            if np.dot(q_sp, spine_qs[fi]) < 0.0:
                q_sp = -q_sp
            spine_qs[fi] = q_sp

    if wrap:
        hip_qs[-1] = hip_qs[0]
        if spine_qs is not None:
            spine_qs[-1] = spine_qs[0]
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
        f_vel_y = _gradient(f_targets[:, 1], ts, wrap)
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
            push_off = float(np.clip(f_vel_y[fi] / 0.85, 0.0, 1.0)) * (1.0 - w_g) * float(np.clip(1.0 - (f_targets[fi, 1] - floor_y) / 0.25, 0.0, 1.0)) * float(env[fi])
            if push_off > 0.08:
                q_toe = mx.q_axis_angle(np.array([0.0, 0.0, 1.0]), np.radians(10.0 * push_off * s_amt))
                q_t = mx.norm(mx.q_mul(ft_qs[fi], q_toe))
                if np.dot(q_t, ft_qs[fi]) < 0.0:
                    q_t = -q_t
                ft_qs[fi] = q_t

        if wrap:
            th_qs[-1], kn_qs[-1], ft_qs[-1] = th_qs[0], kn_qs[0], ft_qs[0]
        clip.tracks[th_bi]["r"] = th_qs
        clip.tracks[kn_bi]["r"] = kn_qs
        clip.tracks.setdefault(ft_bi, {})["r"] = ft_qs

    # 5. Weapon-aware ZMP weight-shift counterbalance AFTER hip lean/roll/dip so final CoM stays over support
    bal_rep = balance.refine_clip_balance(
        clip, sk, strength=0.55 * s_amt, weapon=weapon, weapon_kg=weapon_kg, ends="wrap" if wrap else "fade"
    )

    return {
        "loop": wrap,
        "balance": bal_rep,
        "max_hip_lag_deg": round(max_lag_deg, 2),
        "max_centripetal_lean_deg": round(max_lean_deg, 2),
        "max_hip_roll_deg": round(max_roll_deg, 2),
        "landings_dipped": landings,
        "max_landing_dip_m": round(float(dip_y.max()), 4),
        "foot_ik_frames": foot_ik_frames,
    }
