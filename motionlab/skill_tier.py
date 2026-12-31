# PZA's Kenshi Motion Lab - Skill-Tier Combat Form & Timing Scaler (--skill 10|50|90).
# Author: PZA. Licence: GPLv3 or later.
"""Derive Novice (10), Veteran (50), and Master (90) combat animation variants from a
single captured or synthesized clip.

Instead of a naive uniform speed multiplier, `apply_skill_tier` models three biomechanical
differences between rookie and master fighters:
  1. Phase-aware retiming:
     - Skill 10 (Rookie): telegraphed wind-up (~1.22x) + long clumsy recovery (~1.26x).
     - Skill 50 (Veteran): neutral baseline (exact no-op).
     - Skill 90 (Master): tight explosive wind-up (~0.84x) + crisp recovery (~0.88x).
  2. Post-strike torso composure vs recovery wobble:
     - Rookies carry underdamped follow-through sway on spine/chest/weapon wrist after peak
       impact (fading cleanly to 0 at clip boundaries so seams stay intact).
     - Masters dampen upper-body jitter/wobble on spine/chest/head by ~30% while keeping
       peak strike velocity sharp.
  3. FCS `minSkill` recommendation (`0` for rookie, `30` for veteran, `60` for master).
"""
import numpy as np

from . import amor, mathx as mx, reference

X_AXIS = np.array([1.0, 0.0, 0.0], dtype=float)
Y_AXIS = np.array([0.0, 1.0, 0.0], dtype=float)
Z_AXIS = np.array([0.0, 0.0, 1.0], dtype=float)


def _resample_clip(clip, new_times, src_times_for_new):
    """Resample every bone track in `clip` at `src_times_for_new` and replace `clip.times`."""
    t_old = np.asarray(clip.times, dtype=float)
    t_src = np.clip(np.asarray(src_times_for_new, dtype=float), t_old[0], t_old[-1])
    T_new = len(new_times)
    for bi, tr in clip.tracks.items():
        if "r" in tr:
            q_old = np.asarray(tr["r"], dtype=float)
            q_new = np.zeros((T_new, 4), dtype=float)
            for i, ts in enumerate(t_src):
                k = int(np.clip(np.searchsorted(t_old, ts) - 1, 0, len(t_old) - 2))
                denom = max(t_old[k + 1] - t_old[k], 1e-9)
                u = float(np.clip((ts - t_old[k]) / denom, 0.0, 1.0))
                q_new[i] = mx.q_slerp(q_old[k], q_old[k + 1], u)
            tr["r"] = amor.unroll_quaternions(q_new)
        for key in ("t", "s"):
            if key in tr:
                v_old = np.asarray(tr[key], dtype=float)
                tr[key] = np.column_stack([np.interp(t_src, t_old, v_old[:, c]) for c in range(3)])
    clip.times = np.asarray(new_times, dtype=float)


def _detect_peak_time(clip, sk):
    """Locate the primary strike impact time (seconds) from peak right-hand speed."""
    times = np.asarray(clip.times, dtype=float)
    T = len(times)
    if T < 5:
        return 0.5 * float(times[-1]) if T else 0.0
    ro = reference.roles(sk)
    bi_ha = ro.get("r_hand")
    if bi_ha is None:
        return 0.5 * float(times[-1])
    n = len(sk)
    Q = [np.asarray(clip.tracks[b]["r"], dtype=float) if (b in clip.tracks and "r" in clip.tracks[b]) else np.tile(sk.rest_q[b], (T, 1)) for b in range(n)]
    Tr = [np.asarray(clip.tracks[b]["t"], dtype=float) if (b in clip.tracks and "t" in clip.tracks[b]) else np.tile(sk.rest_t[b], (T, 1)) for b in range(n)]
    Sc = [np.asarray(clip.tracks[b]["s"], dtype=float) if (b in clip.tracks and "s" in clip.tracks[b]) else np.tile(sk.rest_s[b], (T, 1)) for b in range(n)]
    pos = np.zeros((T, 3), dtype=float)
    for fi in range(T):
        W = sk.world([mx.trs(Tr[b][fi], Q[b][fi], Sc[b][fi]) for b in range(n)])
        pos[fi] = W[bi_ha][:3, 3]
    dt = np.maximum(np.diff(times), 1e-6)
    spd = np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt
    lo = max(0, int(0.15 * len(spd)))
    hi = max(lo + 1, int(0.90 * len(spd)))
    peak_i = lo + int(np.argmax(spd[lo:hi]))
    return float(times[peak_i])


def _peak_hand_speed(clip, sk):
    times = np.asarray(clip.times, dtype=float)
    T = len(times)
    ro = reference.roles(sk)
    bi_ha = ro.get("r_hand")
    if T < 3 or bi_ha is None:
        return 0.0
    n = len(sk)
    Q = [np.asarray(clip.tracks[b]["r"], dtype=float) if (b in clip.tracks and "r" in clip.tracks[b]) else np.tile(sk.rest_q[b], (T, 1)) for b in range(n)]
    Tr = [np.asarray(clip.tracks[b]["t"], dtype=float) if (b in clip.tracks and "t" in clip.tracks[b]) else np.tile(sk.rest_t[b], (T, 1)) for b in range(n)]
    Sc = [np.asarray(clip.tracks[b]["s"], dtype=float) if (b in clip.tracks and "s" in clip.tracks[b]) else np.tile(sk.rest_s[b], (T, 1)) for b in range(n)]
    pos = np.zeros((T, 3), dtype=float)
    for fi in range(T):
        W = sk.world([mx.trs(Tr[b][fi], Q[b][fi], Sc[b][fi]) for b in range(n)])
        pos[fi] = W[bi_ha][:3, 3]
    dt = np.maximum(np.diff(times), 1e-6)
    return float(np.max(np.linalg.norm(np.diff(pos, axis=0), axis=1) / dt))


def apply_skill_tier(clip, sk, skill=50, fps=None):
    """Apply Kenshi skill-tier (`0..100`, typical tiers `10`, `50`, `90`) retiming and
    upper-body composure/wobble shaping to `clip` in-place.

    Returns a telemetry dict with before/after duration, peak hand speed, and FCS `minSkill`.
    """
    sk_val = int(round(float(skill)))
    if sk_val < 0 or sk_val > 100:
        raise ValueError(f"skill must be in 0..100, got {skill!r}")

    times = np.asarray(clip.times, dtype=float)
    T = len(times)
    len_before = float(times[-1]) if T else 0.0
    spd_before = _peak_hand_speed(clip, sk)
    min_skill_hint = 0 if sk_val <= 25 else (30 if sk_val <= 65 else 60)

    # Neutral veteran tier (50): exact no-op
    if sk_val == 50 or T < 5 or len_before <= 1e-3:
        return {
            "applied": False if sk_val == 50 else True,
            "skill": sk_val,
            "tier": "veteran" if sk_val == 50 else ("novice" if sk_val < 50 else "master"),
            "min_skill_hint": min_skill_hint,
            "length_before_s": round(len_before, 3),
            "length_after_s": round(len_before, 3),
            "peak_hand_speed_before_mps": round(spd_before, 3),
            "peak_hand_speed_after_mps": round(spd_before, 3),
            "wobble_deg": 0.0,
        }

    # u = -1.0 at skill 10 (rookie), 0.0 at skill 50 (veteran), +1.0 at skill 90 (master)
    u = float(np.clip((sk_val - 50.0) / 40.0, -1.25, 1.25))
    fps_eff = float(fps) if fps else float(round((T - 1) / max(len_before, 1e-6)))
    fps_eff = max(fps_eff, 15.0)

    t_peak = _detect_peak_time(clip, sk)
    # 1. Phase-aware retiming: rookies telegraph longer & recover slower; masters snap faster
    wind_scale = 1.0 - 0.19 * u       # 1.19 at skill 10, 0.81 at skill 90
    rec_scale = 1.0 - 0.17 * u        # 1.17 at skill 10, 0.83 at skill 90
    new_peak = t_peak * wind_scale
    new_tail = (len_before - t_peak) * rec_scale
    len_after = max(0.20, new_peak + new_tail)

    n_new = max(5, int(round(len_after * fps_eff)) + 1)
    new_times = np.linspace(0.0, len_after, n_new)
    src_times = np.where(
        new_times <= new_peak,
        new_times / max(wind_scale, 1e-6),
        t_peak + (new_times - new_peak) / max(rec_scale, 1e-6),
    )
    _resample_clip(clip, new_times, src_times)

    # 2. Upper-body composure (master smoothing) vs post-strike recovery wobble (rookie)
    ro = reference.roles(sk)
    wobble_deg = 0.0
    if u < 0.0:
        # Rookie follow-through overshoot & damped sway after impact peak (fades to 0 at ends)
        rookie_amt = -u  # 1.0 at skill 10
        wobble_deg = round(6.5 * rookie_amt, 2)
        env = np.zeros(n_new, dtype=float)
        for fi, t in enumerate(new_times):
            if t > new_peak and t < len_after:
                dt_p = t - new_peak
                tail_frac = (len_after - t) / max(len_after - new_peak, 1e-6)
                # Smoothly ramp in over 0.12s after impact, decay exponentially, zero at end
                ramp_in = min(1.0, dt_p / 0.12)
                ramp_out = min(1.0, tail_frac / 0.22)
                env[fi] = ramp_in * ramp_out * float(np.exp(-2.6 * dt_p))
        # Damped sway oscillation on spine, chest, and weapon wrist
        sway_pitch = np.radians(6.5 * rookie_amt) * env * np.sin(2.0 * np.pi * 1.45 * np.maximum(0.0, new_times - new_peak))
        sway_roll = np.radians(4.5 * rookie_amt) * env * np.cos(2.0 * np.pi * 1.15 * np.maximum(0.0, new_times - new_peak))
        for role_nm, scale in (("spine", 0.45), ("chest", 0.55), ("r_hand", 0.65)):
            bi = ro.get(role_nm)
            if bi is None or bi not in clip.tracks or "r" not in clip.tracks[bi]:
                continue
            qs = np.asarray(clip.tracks[bi]["r"], dtype=float).copy()
            for fi in range(n_new):
                if env[fi] < 1e-4:
                    continue
                dq = mx.q_mul(
                    mx.q_axis_angle(X_AXIS, float(sway_pitch[fi] * scale)),
                    mx.q_axis_angle(Z_AXIS, float(sway_roll[fi] * scale)),
                )
                qs[fi] = mx.norm(mx.q_mul(qs[fi], dq))
            clip.tracks[bi]["r"] = amor.unroll_quaternions(qs)
    elif u > 0.0:
        # Master composure: gently damp wasted upper-body jitter on spine/chest/head
        alpha = float(np.clip(0.32 * u, 0.0, 0.40))
        for role_nm in ("spine", "chest", "head"):
            bi = ro.get(role_nm)
            if bi is None or bi not in clip.tracks or "r" not in clip.tracks[bi]:
                continue
            qs = np.asarray(clip.tracks[bi]["r"], dtype=float).copy()
            for _ in range(2):
                prev = qs.copy()
                for fi in range(1, n_new - 1):
                    q_mid = mx.q_slerp(prev[fi - 1], prev[fi + 1], 0.5)
                    qs[fi] = mx.q_slerp(prev[fi], q_mid, alpha)
            clip.tracks[bi]["r"] = amor.unroll_quaternions(qs)

    spd_after = _peak_hand_speed(clip, sk)
    return {
        "applied": True,
        "skill": sk_val,
        "tier": "novice" if sk_val < 35 else ("master" if sk_val > 65 else "veteran"),
        "min_skill_hint": min_skill_hint,
        "length_before_s": round(len_before, 3),
        "length_after_s": round(len_after, 3),
        "peak_hand_speed_before_mps": round(spd_before, 3),
        "peak_hand_speed_after_mps": round(spd_after, 3),
        "wobble_deg": wobble_deg,
    }
