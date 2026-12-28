# PZA's Kenshi Motion Lab - Kovar et al. (SIGGRAPH SCA 2002) 5-Phase Analytical Footskate Cleanup.
# Pure numpy; works on any biped clip (GVHMR, HKX, Mixamo, curves, passes, moves) and any Kenshi race.
# Author: PZA. Licence: GPLv3 or later.
"""Five-phase analytical footskate cleanup with root reach-sphere projection and cosine blending.

Phases (Kovar, Schreiner & Gleicher, SCA 2002):
  1. Footplant detection (height + horizontal velocity thresholds with gap closing).
  2. Locked ankle targets with cosine-ramped boundary transitions (no IK on/off pops).
  3. Root projection into the intersection of active leg-reach spheres (with small slack
     to prevent knee hyperextension pops) + temporal smoothing of root corrections.
  4. Analytical 2-bone leg IK (thigh -> knee -> ankle) preserving 1-DOF knee hinge plane
     (0 deg axial knee twist per Kenshi's vanilla anatomy prior).
  5. Verification of planted foot slide before vs. after cleanup.
"""
import numpy as np
from . import mathx as mx


def _fk_all(clip, sk, fi):
    """Forward kinematics returning list of (4, 4) world matrices at frame fi."""
    n = len(sk.names)
    W = [None] * n
    for bi in range(n):
        tr = clip.tracks.get(bi, {})
        t = tr['t'][fi] if 't' in tr else sk.rest_t[bi]
        q = tr['r'][fi] if 'r' in tr else sk.rest_q[bi]
        s = tr['s'][fi] if 's' in tr else sk.rest_s[bi]
        M = mx.trs(t, q, s)
        p = sk.parents[bi]
        W[bi] = M if p < 0 else (W[p] @ M)
    return W


def _median3(a):
    """3-frame median filter on 1D float array (suppresses single-frame GEM-X/SOMA-X video jitter)."""
    if len(a) < 3:
        return a.copy()
    p = np.pad(a, (1, 1), mode='edge')
    return np.median(np.stack([p[:-2], p[1:-1], p[2:]], axis=1), axis=1)


def _detect_plant_intervals(foot_pos, ankle_y, dt, height_margin=0.055, vel_thresh=0.35, min_len=3,
                            toe_pos=None, toe_floor_y=None):
    """Phase 1: detect contiguous footplant intervals [(i0, i1), ...] from world foot/toe positions (T, 3).

    Uses 3-frame median-filtered horizontal speed plus optional SOMA-X / Bip01 toe-ball contact so
    single-frame video shake and heel-rise push-offs do not shatter stance plant intervals.
    """
    T = len(foot_pos)
    if T < min_len:
        return []
    xz_vel = np.zeros(T, dtype=np.float64)
    if T >= 2:
        dv = np.linalg.norm(np.diff(foot_pos[:, [0, 2]], axis=0), axis=1) / max(dt, 1e-6)
        xz_vel[:-1] = dv
        xz_vel[-1] = dv[-1]
    vel_med = _median3(xz_vel)
    in_contact = (foot_pos[:, 1] <= ankle_y + float(height_margin)) & (vel_med <= float(vel_thresh))

    if toe_pos is not None and toe_floor_y is not None and len(toe_pos) == T:
        t_vel = np.zeros(T, dtype=np.float64)
        if T >= 2:
            tdv = np.linalg.norm(np.diff(toe_pos[:, [0, 2]], axis=0), axis=1) / max(dt, 1e-6)
            t_vel[:-1] = tdv
            t_vel[-1] = tdv[-1]
        t_vel_med = _median3(t_vel)
        # Toe-ball contact while heel rises slightly (up to 1.65x height_margin)
        toe_down = ((toe_pos[:, 1] <= float(toe_floor_y) + float(height_margin) * 0.85)
                    & (foot_pos[:, 1] <= ankle_y + float(height_margin) * 1.65)
                    & (np.minimum(vel_med, t_vel_med) <= float(vel_thresh) * 1.15))
        in_contact = in_contact | toe_down

    # Morphological closing: bridge 1- and 2-frame video pose flickers inside a plant
    for gap in (1, 2):
        for t in range(gap, T - gap):
            if in_contact[t - 1] and in_contact[t + gap]:
                in_contact[t:t + gap] = True

    intervals = []
    t = 0
    while t < T:
        if in_contact[t]:
            i0 = t
            while t < T and in_contact[t]:
                t += 1
            if (t - i0) >= int(min_len):
                intervals.append((i0, t))
        else:
            t += 1
    return intervals


def _solve_2bone_leg_ik_world(p_hip, p_knee, p_foot, target_foot, fwd_hint):
    """Analytical 2-bone leg IK moving p_foot to target_foot while keeping knee bent forward."""
    u = p_knee - p_hip
    v = p_foot - p_knee
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu < 1e-5 or lv < 1e-5:
        return np.eye(3), np.eye(3)

    d_vec = target_foot - p_hip
    d = float(np.linalg.norm(d_vec))
    d_clamped = float(np.clip(d, abs(lu - lv) + 1e-4, (lu + lv) * 0.996))
    d_dir = d_vec / max(d, 1e-9)

    # Knee bend direction: preserve the leg's actual current bend plane (prevents 1-frame knee
    # snaps at plant boundaries on wide crouches/stances). Only fall back to fwd_hint when the
    # leg is nearly straight or bent strictly backward.
    hint = np.asarray(fwd_hint, dtype=np.float64)
    hint_perp = hint - d_dir * float(np.dot(hint, d_dir))
    hint_ok = float(np.linalg.norm(hint_perp)) > 1e-4
    hint_dir = mx.norm(hint_perp) if hint_ok else np.array([0.0, 0.0, 1.0])

    cur_off = (p_knee - p_hip) - d_dir * float(np.dot(p_knee - p_hip, d_dir))
    cur_norm = float(np.linalg.norm(cur_off))
    if cur_norm > 0.03 * lu:
        cur_dir = cur_off / cur_norm
        # Keep the real knee plane unless it's severely inverted against body forward
        if hint_ok and float(np.dot(cur_dir, hint_dir)) < -0.35:
            bend_dir = hint_dir
        else:
            bend_dir = cur_dir
    else:
        bend_dir = hint_dir

    cos_a = float(np.clip((lu * lu + d_clamped * d_clamped - lv * lv) / (2.0 * lu * d_clamped), -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    new_u = lu * (cos_a * d_dir + sin_a * bend_dir)
    new_knee = p_hip + new_u
    new_v = (p_hip + d_clamped * d_dir) - new_knee

    R_hip = mx.q_to_m3(mx.q_between(u, new_u))
    v_after = R_hip @ v
    R_knee = mx.q_to_m3(mx.q_between(v_after, new_v))
    return R_hip, R_knee


HEEL_RAISE_START_M = 0.012     # an ankle this far above its floor height with the toe still down begins to count as a heel raise
HEEL_RAISE_FULL_M = 0.035      # and from here on its height is kept in full


def _cosine_ramp(u):
    u = float(np.clip(u, 0.0, 1.0))
    return 0.5 - 0.5 * np.cos(np.pi * u)


def cleanup_footskate(clip, sk, height_margin=0.055, vel_thresh=0.35, min_plant_frames=3,
                      blend_frames=4, reach_slack=0.992):
    """Apply Kovar et al. (2002) 5-phase analytical footskate cleanup to a MotionLab Clip in-place.

    Returns report dict with plant intervals and planted slide (m) before vs. after.
    """
    from . import anatomy_critic as ac, reference

    roles_map = reference.roles(sk)
    leg_chains = [
        ('l', roles_map.get('l_thigh'), roles_map.get('l_knee'), roles_map.get('l_foot'), roles_map.get('l_toe')),
        ('r', roles_map.get('r_thigh'), roles_map.get('r_knee'), roles_map.get('r_foot'), roles_map.get('r_toe')),
    ]
    leg_chains = [(sd, th, kn, ft, toe) for (sd, th, kn, ft, toe) in leg_chains if None not in (th, kn, ft)]
    if not leg_chains:
        return {'skipped': 'no_legs'}

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 4:
        return {'skipped': 'too_short'}
    dt = float(np.median(np.diff(ts)))

    # Identify root bone that holds root translation
    t_bones = [bi for bi, tr in clip.tracks.items() if 't' in tr]
    root_i = roles_map.get('hips', None)
    if root_i not in t_bones:
        roots = [i for i, p in enumerate(sk.parents) if p < 0 and i in t_bones]
        root_i = roots[0] if roots else (t_bones[0] if t_bones else (root_i if root_i is not None else 0))

    # Rest-pose ankle height and leg lengths
    W_rest = [None] * len(sk.names)
    for bi in range(len(sk.names)):
        M = mx.trs(sk.rest_t[bi], sk.rest_q[bi], sk.rest_s[bi])
        p = sk.parents[bi]
        W_rest[bi] = M if p < 0 else (W_rest[p] @ M)

    ankle_y = {}
    leg_max_reach = {}
    for sd, th, kn, ft, _ in leg_chains:
        ankle_y[sd] = float(W_rest[ft][1, 3])
        lu = float(np.linalg.norm(W_rest[kn][:3, 3] - W_rest[th][:3, 3]))
        lv = float(np.linalg.norm(W_rest[ft][:3, 3] - W_rest[kn][:3, 3]))
        leg_max_reach[sd] = (lu + lv) * float(reach_slack)

    # Sample original FK
    W_all = [_fk_all(clip, sk, fi) for fi in range(T)]
    foot_pos = {sd: np.array([W_all[fi][ft][:3, 3] for fi in range(T)]) for sd, _, _, ft, _ in leg_chains}
    toe_pos = {sd: (np.array([W_all[fi][toe][:3, 3] for fi in range(T)]) if toe is not None else None)
               for sd, _, _, _, toe in leg_chains}

    # Phase 1: detect plant intervals & measure slide before
    intervals = {}
    slides_before = []
    floor_y_map = {}
    toe_floor_map = {}
    for sd, _, _, _, _ in leg_chains:
        # Use clip's own 5th-percentile lowest foot height so offset rigs/clips still detect ground plants
        floor_y = float(np.percentile(foot_pos[sd][:, 1], 5))
        floor_y_map[sd] = floor_y
        tp = toe_pos[sd]
        tf_y = float(np.percentile(tp[:, 1], 5)) if tp is not None else None
        toe_floor_map[sd] = tf_y
        ivs = _detect_plant_intervals(foot_pos[sd], floor_y, dt,
                                      height_margin=height_margin, vel_thresh=vel_thresh,
                                      min_len=min_plant_frames, toe_pos=tp, toe_floor_y=tf_y)
        intervals[sd] = ivs
        for i0, i1 in ivs:
            xz = foot_pos[sd][i0:i1, [0, 2]]
            mid = np.mean(xz, axis=0)
            slides_before.append(float(np.max(np.linalg.norm(xz - mid[None, :], axis=1))))

    if not any(intervals.values()):
        return {'plant_intervals': 0, 'max_slide_before_m': 0.0, 'max_slide_after_m': 0.0}

    # Phase 2: build locked ankle target trajectories with cosine-blended transitions
    foot_target = {sd: foot_pos[sd].copy() for sd, _, _, _, _ in leg_chains}
    plant_weight = {sd: np.zeros(T, dtype=np.float64) for sd, _, _, _, _ in leg_chains}

    for sd, _, _, _, _ in leg_chains:
        floor_y = floor_y_map[sd]
        tp = toe_pos[sd]
        tf_y = toe_floor_map[sd]
        for i0, i1 in intervals[sd]:
            fp = foot_pos[sd][i0:i1]
            # A heel raise: the ankle is up while the toe stays on the floor (a push-off, a tiptoe, a pivot on the ball).
            # Its height is the motion, not jitter, so it is kept, and the toe is what stays in place.
            if tp is not None and tf_y is not None:
                up = np.clip((fp[:, 1] - floor_y - HEEL_RAISE_START_M) / (HEEL_RAISE_FULL_M - HEEL_RAISE_START_M), 0.0, 1.0)
                heel = up * up * (3.0 - 2.0 * up) * (tp[i0:i1, 1] <= tf_y + float(height_margin) * 0.85)
            else:
                heel = np.zeros(i1 - i0, dtype=np.float64)
            # Robust median XZ center resists boundary swing frames on noisy SOMA-X / GEM-X captures
            flat = heel < 0.5
            c_xz = np.median(fp[flat][:, [0, 2]] if flat.any() else fp[:, [0, 2]], axis=0)
            lock = np.column_stack([np.full(i1 - i0, c_xz[0]), np.full(i1 - i0, floor_y), np.full(i1 - i0, c_xz[1])])
            if heel.any():
                t_xz = np.median(tp[i0:i1][:, [0, 2]], axis=0)                 # where the toe is planted
                pivot = fp.copy()
                pivot[:, [0, 2]] += t_xz[None, :] - tp[i0:i1][:, [0, 2]]       # the ankle moved by what puts the toe back there
                lock = lock * (1.0 - heel[:, None]) + pivot * heel[:, None]
            foot_target[sd][i0:i1] = lock
            plant_weight[sd][i0:i1] = 1.0
            # Blend smoothly before i0 and after i1
            bf = int(blend_frames)
            for k in range(1, bf + 1):
                w = _cosine_ramp(1.0 - float(k) / float(bf + 1))
                if i0 - k >= 0 and plant_weight[sd][i0 - k] < w:
                    plant_weight[sd][i0 - k] = w
                    delta = lock[0] - foot_pos[sd][i0]
                    foot_target[sd][i0 - k] = foot_pos[sd][i0 - k] + w * delta
                if i1 - 1 + k < T and plant_weight[sd][i1 - 1 + k] < w:
                    plant_weight[sd][i1 - 1 + k] = w
                    delta = lock[-1] - foot_pos[sd][i1 - 1]
                    foot_target[sd][i1 - 1 + k] = foot_pos[sd][i1 - 1 + k] + w * delta

    # Phase 3: project root into leg-reach sphere intersection (prevents rigid hyperextension pops)
    root_shifts = np.zeros((T, 3), dtype=np.float64)
    for fi in range(T):
        shift = np.zeros(3, dtype=np.float64)
        for _it in range(3):
            for sd, th, _, _, _ in leg_chains:
                if plant_weight[sd][fi] < 0.05:
                    continue
                p_hip = W_all[fi][th][:3, 3] + shift
                p_tgt = foot_target[sd][fi]
                diff = p_tgt - p_hip
                dist = float(np.linalg.norm(diff))
                lim = leg_max_reach[sd]
                if dist > lim and dist > 1e-6:
                    shift += (diff / dist) * (dist - lim) * plant_weight[sd][fi]
        root_shifts[fi] = shift

    # Smooth root shifts temporally so root never pops
    if T >= 5 and np.max(np.abs(root_shifts)) > 1e-5:
        kern = np.array([0.1, 0.2, 0.4, 0.2, 0.1])
        for c in range(3):
            root_shifts[:, c] = np.convolve(np.pad(root_shifts[:, c], 2, mode='edge'), kern, mode='valid')
        tr_root = clip.tracks.setdefault(root_i, {})
        if 't' not in tr_root:
            tr_root['t'] = np.broadcast_to(np.asarray(sk.rest_t[root_i], float), (T, 3)).copy()
        for fi in range(T):
            p_root = sk.parents[root_i]
            R_par = np.eye(3) if p_root < 0 else W_all[fi][p_root][:3, :3]
            tr_root['t'][fi] = tr_root['t'][fi] + R_par.T @ root_shifts[fi]

    # Phase 4: analytical 2-bone leg IK with 1-DOF knee hinge lock + world foot facing preservation
    for sd, th, kn, ft, _ in leg_chains:
        for bi in (th, kn, ft):
            tr = clip.tracks.setdefault(bi, {})
            if 'r' not in tr:
                tr['r'] = np.broadcast_to(np.asarray(sk.rest_q[bi], float), (T, 4)).copy()

    l_th = roles_map.get('l_thigh')
    r_th = roles_map.get('r_thigh')
    for fi in range(T):
        W = _fk_all(clip, sk, fi)
        # Body forward direction for knee sagittal plane
        if l_th is not None and r_th is not None:
            left_v = W[l_th][:3, 3] - W[r_th][:3, 3]
            fwd = np.cross(left_v, [0.0, 1.0, 0.0])
            fwd = mx.norm(fwd) if float(np.linalg.norm(fwd)) > 1e-4 else np.array([0.0, 0.0, 1.0])
        else:
            fwd = np.array([0.0, 0.0, 1.0])

        for sd, th, kn, ft, _ in leg_chains:
            w = float(plant_weight[sd][fi])
            if w < 1e-4:
                continue
            p_hip = W[th][:3, 3]
            p_kn = W[kn][:3, 3]
            p_ft = W[ft][:3, 3]
            R_ft_world_old = W[ft][:3, :3].copy()
            tgt = p_ft * (1.0 - w) + foot_target[sd][fi] * w
            R_th_d, R_kn_d = _solve_2bone_leg_ik_world(p_hip, p_kn, p_ft, tgt, fwd)

            p_th_par = sk.parents[th]
            R_par_th = np.eye(3) if p_th_par < 0 else W[p_th_par][:3, :3]
            R_th_new_w = R_th_d @ W[th][:3, :3]
            q_th_new = mx.m3_to_q(R_par_th.T @ R_th_new_w)

            R_kn_new_w = R_kn_d @ (R_th_d @ W[kn][:3, :3])
            q_kn_loc = mx.m3_to_q(R_th_new_w.T @ R_kn_new_w)
            # Strip any axial twist from 1-DOF knee hinge (Kenshi knees have 0 deg twist)
            shin_ax = mx.norm(sk.rest_t[ft]) if np.linalg.norm(sk.rest_t[ft]) > 1e-4 else np.array([1.0, 0.0, 0.0])
            dq_kn = mx.q_mul(mx.q_conj(sk.rest_q[kn]), q_kn_loc)
            qs_kn, _, _, _ = ac.swing_twist_decompose(dq_kn, shin_ax)
            q_kn_new = mx.q_mul(sk.rest_q[kn], qs_kn)
            R_kn_final_w = R_th_new_w @ mx.q_to_m3(q_kn_new)
            # Counter-rotate foot so locking the ankle never pitches toes through the ground
            q_ft_keep = mx.m3_to_q(R_kn_final_w.T @ R_ft_world_old)

            # Jump guard: reject degenerate IK flips (> 65 deg delta from pre-IK pose)
            q_th_old = clip.tracks[th]['r'][fi]
            q_kn_old = clip.tracks[kn]['r'][fi]
            q_ft_old = clip.tracks[ft]['r'][fi]
            th_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(q_th_old, q_th_new)), 0.0, 1.0))))
            kn_jump = float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(q_kn_old, q_kn_new)), 0.0, 1.0))))
            if th_jump <= 65.0 and kn_jump <= 65.0:
                if np.dot(q_th_new, q_th_old) < 0.0:
                    q_th_new = -q_th_new
                if np.dot(q_kn_new, q_kn_old) < 0.0:
                    q_kn_new = -q_kn_new
                q_ft_new = mx.q_slerp(q_ft_old, q_ft_keep, w)
                if np.dot(q_ft_new, q_ft_old) < 0.0:
                    q_ft_new = -q_ft_new
                clip.tracks[th]['r'][fi] = q_th_new
                clip.tracks[kn]['r'][fi] = q_kn_new
                clip.tracks[ft]['r'][fi] = q_ft_new

    # Enforce quaternion sign continuity on modified leg tracks
    for sd, th, kn, ft, _ in leg_chains:
        for bi in (th, kn, ft):
            qs = clip.tracks[bi]['r']
            for i in range(1, len(qs)):
                if float(np.dot(qs[i], qs[i - 1])) < 0.0:
                    qs[i] = -qs[i]

    # Phase 5: measure residual slide after cleanup
    W_after = [_fk_all(clip, sk, fi) for fi in range(T)]
    slides_after = []
    for sd, _, _, ft, _ in leg_chains:
        fp_after = np.array([W_after[fi][ft][:3, 3] for fi in range(T)])
        for i0, i1 in intervals[sd]:
            xz = fp_after[i0:i1, [0, 2]]
            mid = np.mean(xz, axis=0)
            slides_after.append(float(np.max(np.linalg.norm(xz - mid[None, :], axis=1))))

    return {
        'plant_intervals': sum(len(v) for v in intervals.values()),
        'max_slide_before_m': round(float(max(slides_before)) if slides_before else 0.0, 4),
        'max_slide_after_m': round(float(max(slides_after)) if slides_after else 0.0, 4),
        'mean_slide_before_m': round(float(np.mean(slides_before)) if slides_before else 0.0, 4),
        'mean_slide_after_m': round(float(np.mean(slides_after)) if slides_after else 0.0, 4),
        'max_root_shift_m': round(float(np.max(np.linalg.norm(root_shifts, axis=1))), 4),
    }
