# PZA's Kenshi Motion Lab - MOCHI: Human-Object & Weapon/Prop Interaction Enhancement
# (inspired by Lee, Choi & Won, SNU, SIGGRAPH 2026). Pure numpy.
# Author: PZA. Licence: GPLv3 or later.
"""Object-centric wrist/palm contact optimization & sparse-keyframe interaction authoring.

Tailored for Kenshi's Bip01 rigs (which have wrist/hand bones without finger articulation):
  1. Object 6DoF trajectory cleanup (Sec. 3.1): detects acceleration spikes and smoothly
     fills/interpolates outlier object poses.
  2. Automatic Contact Phase Detection (Sec. 3.2.1): 8 cm wrist-to-object threshold +
     sliding-window smoothing + object-motion consistency (splits pre-contact / contact /
     post-contact phases).
  3. Object-Centric Grasp Alignment with Cylindrical Forearm Bound (Sec. 3.2.2, Eq. 5-6):
     robust inlier wrist averaging in object space -> forearm cylinder bound -> constant
     surface-aligned wrist lock during contact with smooth pre/post transitions.
  4. Clip-level Arm IK Refinement & Sparse-Keyframe Interaction Authoring: locks 1H/2H
     hands onto weapon hilts, carried props, or shared multi-character objects without drift.
"""
import numpy as np
from . import mathx as mx


def clean_object_trajectory(obj_pos, obj_rot, dt=1.0 / 30.0, accel_sigma=3.5):
    """MOCHI Sec. 3.1: detect abrupt acceleration spikes in object 6DoF trajectory and interpolate."""
    pos = np.asarray(obj_pos, dtype=np.float64).copy()
    rot = np.asarray(obj_rot, dtype=np.float64).copy()  # (T, 3, 3)
    T = len(pos)
    if T < 4:
        return pos, rot, {'outliers_fixed': 0}

    acc = np.linalg.norm((pos[2:] - 2.0 * pos[1:-1] + pos[:-2]) / (dt * dt), axis=1)
    med = float(np.median(acc))
    mad = float(np.median(np.abs(acc - med))) + 1e-6
    thresh = med + float(accel_sigma) * 1.4826 * mad
    bad = np.zeros(T, dtype=bool)
    bad[1:-1] = acc > max(thresh, 25.0)

    n_bad = int(np.sum(bad))
    if n_bad == 0 or n_bad >= T - 2:
        return pos, rot, {'outliers_fixed': 0}

    good_idx = np.where(~bad)[0]
    for c in range(3):
        pos[bad, c] = np.interp(np.where(bad)[0], good_idx, pos[good_idx, c])

    # SLERP rotations across outlier gaps
    qs = np.array([mx.m3_to_q(R) for R in rot])
    for i in np.where(bad)[0]:
        prev_candidates = good_idx[good_idx < i]
        next_candidates = good_idx[good_idx > i]
        if len(prev_candidates) and len(next_candidates):
            ia = int(prev_candidates[-1])
            ib = int(next_candidates[0])
            u = float(i - ia) / float(ib - ia)
            rot[i] = mx.q_to_m3(mx.q_slerp(qs[ia], qs[ib], u))

    return pos, rot, {'outliers_fixed': n_bad}


def world_to_object(pts_world, obj_pos, obj_rot):
    """Transform (T, 3) world points into object-local coordinates."""
    diff = np.asarray(pts_world, float) - np.asarray(obj_pos, float)
    return np.einsum('tji,tj->ti', np.asarray(obj_rot, float), diff)


def object_to_world(pts_obj, obj_pos, obj_rot):
    """Transform (T, 3) object-local points into world coordinates."""
    return np.einsum('tij,tj->ti', np.asarray(obj_rot, float), np.asarray(pts_obj, float)) + np.asarray(obj_pos, float)


def detect_contact_phases(hand_pos_world, obj_pos, obj_rot, obj_surface_local,
                          thresh_m=0.08, window=6, dt=1.0 / 30.0):
    """MOCHI Sec. 3.2.1: detect contact boolean mask (T,) using 8 cm threshold + sliding window.

    Returns (contact_mask, min_dists_m).
    """
    hand_obj = world_to_object(hand_pos_world, obj_pos, obj_rot)  # (T, 3)
    surf = np.asarray(obj_surface_local, dtype=np.float64)        # (M, 3)
    T = len(hand_obj)
    dists = np.empty(T, dtype=np.float64)
    for t in range(T):
        dists[t] = float(np.min(np.linalg.norm(surf - hand_obj[t][None, :], axis=1)))

    raw = (dists <= float(thresh_m)).astype(np.float64)
    if T >= window and window >= 2:
        k = np.ones(window, dtype=np.float64) / float(window)
        sm = np.convolve(np.pad(raw, (window // 2, window - 1 - window // 2), mode='edge'), k, mode='valid')[:T]
        mask = sm >= 0.5
    else:
        mask = raw >= 0.5

    # Ensure object-moving frames keep contact if hand is within 1.5x threshold
    if T >= 3:
        obj_spd = np.linalg.norm(np.diff(obj_pos, axis=0), axis=1) / max(dt, 1e-6)
        moving = np.zeros(T, dtype=bool)
        moving[:-1] = obj_spd > 0.08
        moving[-1] = moving[-2]
        mask = mask | (moving & (dists <= 1.5 * float(thresh_m)))

    return mask, dists


def optimize_wrist_grasp(hand_pos_obj, elbow_pos_obj, obj_surface_local, contact_mask,
                         cyl_radius=0.09, standoff_m=0.015):
    """MOCHI Sec. 3.2.2 (Eq. 5-6): find stable constant object-space wrist grasp p_grasp_obj.

    1. Removes outlier contact frames via robust distance (> 80% quantile from median wrist).
    2. Constructs the forearm cylindrical bound from aligned inlier elbow-to-wrist vectors.
    3. Projects/aligns the optimal wrist point onto the object surface (+ standoff along
       surface-to-elbow direction so the palm touches without penetrating) clamped inside C.
    Returns (p_grasp_obj, info_dict).
    """
    idx = np.where(contact_mask)[0]
    if len(idx) == 0:
        return None, {'contact_frames': 0}

    w_pts = hand_pos_obj[idx]
    e_pts = elbow_pos_obj[idx]
    med_w = np.median(w_pts, axis=0)
    d_w = np.linalg.norm(w_pts - med_w[None, :], axis=1)
    # Keep 80% inliers (MOCHI Sec. 3.2.2 Mahalanobis/robust 80% confidence)
    cut = float(np.percentile(d_w, 80)) + 1e-6
    inliers = d_w <= cut
    w_in = w_pts[inliers]
    e_in = e_pts[inliers]

    w_mean = np.mean(w_in, axis=0)
    forearm_dir = mx.norm(np.mean(e_in - w_in, axis=0))

    # Nearest object surface point to w_mean
    surf = np.asarray(obj_surface_local, dtype=np.float64)
    d_surf = np.linalg.norm(surf - w_mean[None, :], axis=1)
    nearest_pt = surf[int(np.argmin(d_surf))]

    # Place wrist at nearest surface point + small palm standoff toward forearm direction
    p_cand = nearest_pt + forearm_dir * float(standoff_m)

    # Enforce MOCHI cylindrical forearm bound C centered at w_mean with axis forearm_dir
    rel = p_cand - w_mean
    ax_proj = float(np.dot(rel, forearm_dir)) * forearm_dir
    rad_vec = rel - ax_proj
    rad_len = float(np.linalg.norm(rad_vec))
    if rad_len > cyl_radius:
        rad_vec *= cyl_radius / rad_len
    p_grasp = w_mean + ax_proj + rad_vec

    # Measure contact drift before vs after
    drift_before = float(np.sqrt(np.mean(np.sum((w_pts - w_mean[None, :]) ** 2, axis=1))))
    dist_after = float(np.min(np.linalg.norm(surf - p_grasp[None, :], axis=1)))
    return p_grasp, {
        'contact_frames': int(len(idx)),
        'inlier_frames': int(np.sum(inliers)),
        'wrist_drift_before_m': round(drift_before, 4),
        'surface_dist_after_m': round(dist_after, 4),
    }


def author_from_sparse_keyframes(key_times, key_positions, key_rotations, fps=30.0):
    """MOCHI sparse-keyframe authoring: smooth minimum-jerk + SLERP object trajectory from sparse keyframes.

    key_times: (K,) ascending times in seconds
    key_positions: (K, 3)
    key_rotations: (K, 3, 3)
    Returns (times, obj_pos (T, 3), obj_rot (T, 3, 3)).
    """
    kt = np.asarray(key_times, dtype=np.float64)
    kp = np.asarray(key_positions, dtype=np.float64)
    kr = np.asarray(key_rotations, dtype=np.float64)
    kq = np.array([mx.m3_to_q(R) for R in kr])

    length = float(kt[-1] - kt[0])
    n = max(2, int(round(length * float(fps))) + 1)
    ts = np.linspace(float(kt[0]), float(kt[-1]), n)
    pos = np.empty((n, 3), dtype=np.float64)
    rot = np.empty((n, 3, 3), dtype=np.float64)

    for i, t in enumerate(ts):
        seg = int(np.searchsorted(kt, t, side='right')) - 1
        seg = max(0, min(seg, len(kt) - 2))
        dt_seg = max(kt[seg + 1] - kt[seg], 1e-9)
        u = float(np.clip((t - kt[seg]) / dt_seg, 0.0, 1.0))
        # Minimum-jerk quintic ease: 10u^3 - 15u^4 + 6u^5
        s = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
        pos[i] = (1.0 - s) * kp[seg] + s * kp[seg + 1]
        rot[i] = mx.q_to_m3(mx.q_slerp(kq[seg], kq[seg + 1], s))

    return ts, pos, rot


def refine_clip_object_interaction(clip, sk, obj_pos, obj_rot, obj_surface_local,
                                   hands=('r', 'l'), thresh_m=0.08, blend_frames=4):
    """Full two-stage MOCHI refinement on a MotionLab Clip + 6DoF object trajectory.

    1. Cleans object trajectory jitter.
    2. Detects contact phases for each requested hand ('r', 'l').
    3. Optimizes stable object-space wrist grasp pose p_grasp_obj with cylindrical bound.
    4. Refines shoulder & elbow tracks via 2-bone analytical IK so hands stay locked on the
       object during contact with smooth pre/post-contact blends.
    Returns report dict.
    """
    from . import reference, skinned_retarget as sr

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    dt = float(np.median(np.diff(ts))) if T >= 2 else 1.0 / 30.0
    roles_map = reference.roles(sk)
    n_bones = len(sk.names)

    obj_p, obj_R, clean_rep = clean_object_trajectory(obj_pos, obj_rot, dt=dt)

    def _fk(fi):
        W = [None] * n_bones
        for bi in range(n_bones):
            tr = clip.tracks.get(bi, {})
            t = tr['t'][fi] if 't' in tr else sk.rest_t[bi]
            q = tr['r'][fi] if 'r' in tr else sk.rest_q[bi]
            s = tr['s'][fi] if 's' in tr else sk.rest_s[bi]
            M = mx.trs(t, q, s)
            p = sk.parents[bi]
            W[bi] = M if p < 0 else (W[p] @ M)
        return W

    # Pre-sample world positions of arms
    W_all = [_fk(fi) for fi in range(T)]
    hand_reports = {}

    for sd in hands:
        sh = roles_map.get(f'{sd}_shoulder')
        el = roles_map.get(f'{sd}_elbow')
        ha = roles_map.get(f'{sd}_hand')
        if None in (sh, el, ha):
            continue

        p_ha_w = np.array([W_all[fi][ha][:3, 3] for fi in range(T)])
        p_el_w = np.array([W_all[fi][el][:3, 3] for fi in range(T)])

        mask, dists_before = detect_contact_phases(p_ha_w, obj_p, obj_R, obj_surface_local,
                                                   thresh_m=thresh_m, dt=dt)
        if not np.any(mask):
            hand_reports[sd] = {'contact_frames': 0}
            continue

        hand_obj = world_to_object(p_ha_w, obj_p, obj_R)
        elbow_obj = world_to_object(p_el_w, obj_p, obj_R)
        p_grasp_obj, g_rep = optimize_wrist_grasp(hand_obj, elbow_obj, obj_surface_local, mask)
        if p_grasp_obj is None:
            hand_reports[sd] = g_rep
            continue

        # Target world wrist trajectory during contact + smooth blend over pre/post transitions
        p_lock_w = object_to_world(np.broadcast_to(p_grasp_obj, (T, 3)), obj_p, obj_R)
        # Build smooth weight w(t) in [0, 1] from contact mask
        w_blend = mask.astype(np.float64)
        if blend_frames > 0 and T >= 3:
            k_len = 2 * int(blend_frames) + 1
            kern = np.hanning(k_len + 2)[1:-1]
            kern /= np.sum(kern)
            sm = np.convolve(np.pad(w_blend, blend_frames, mode='edge'), kern, mode='valid')[:T]
            w_blend = np.maximum(w_blend, sm)

        for bi in (sh, el):
            tr = clip.tracks.setdefault(bi, {})
            if 'r' not in tr:
                tr['r'] = np.broadcast_to(np.asarray(sk.rest_q[bi], float), (T, 4)).copy()

        chest_bi = roles_map.get('chest', roles_map.get('hips'))
        for fi in range(T):
            wb = float(w_blend[fi])
            if wb < 1e-4:
                continue
            W = _fk(fi)
            p_sh = W[sh][:3, 3]
            p_el = W[el][:3, 3]
            p_ha = W[ha][:3, 3]
            tgt_ha = (1.0 - wb) * p_ha + wb * p_lock_w[fi]
            torso_c = W[chest_bi][:3, 3] if chest_bi is not None else None
            R_sh_d, R_el_d = sr._solve_2bone_ik_world(p_sh, p_el, p_ha, tgt_ha, torso_center=torso_c)

            p_sh_par = sk.parents[sh]
            R_par_sh = np.eye(3) if p_sh_par < 0 else W[p_sh_par][:3, :3]
            R_sh_new_w = R_sh_d @ W[sh][:3, :3]
            clip.tracks[sh]['r'][fi] = mx.m3_to_q(R_par_sh.T @ R_sh_new_w)
            R_el_new_w = R_el_d @ (R_sh_d @ W[el][:3, :3])
            clip.tracks[el]['r'][fi] = mx.m3_to_q(R_sh_new_w.T @ R_el_new_w)

        # Measure residual contact error after IK
        p_ha_after = np.array([_fk(fi)[ha][:3, 3] for fi in range(T)])
        err_before = float(np.mean(np.linalg.norm(p_ha_w[mask] - p_lock_w[mask], axis=1)))
        err_after = float(np.mean(np.linalg.norm(p_ha_after[mask] - p_lock_w[mask], axis=1)))
        g_rep['grasp_err_before_m'] = round(err_before, 4)
        g_rep['grasp_err_after_m'] = round(err_after, 4)
        hand_reports[sd] = g_rep

    return {
        'object_cleanup': clean_rep,
        'hands': hand_reports,
    }
