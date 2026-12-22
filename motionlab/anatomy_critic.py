# PZA's Kenshi Motion Lab - Layer 2: Anatomical Critic & Recursive Self-Repair Loop.
# Uses Layer 1 Learned Kenshi Anatomy Prior (motionlab/data/kenshi_anatomy_prior.json).
# Author: PZA. Licence: GPLv3 or later.
"""Strict anatomical grader and recursive swing-twist repair loop.

Detects and permanently repairs:
  - Backwards / over-twisted hands (wrist twist/swing exceeding Kenshi's empirical ROM)
  - Illegal elbow/knee axial twist (Kenshi elbows & knees are pure 1-DOF hinges: 0 deg twist)
  - Out-of-manifold shoulder, spine, neck, and limb rotations

Recursive loop: Grade -> Decompose & Redistribute (wrist excess -> shoulder roll; elbow
twist -> shoulder roll) -> Clamp onto Learned Kenshi Manifold -> Temporal Smooth -> Re-Grade
until violations == 0 or convergence.
"""
import json
import os
import numpy as np
from . import mathx as mx

PRIOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "kenshi_anatomy_prior.json")

# Conservative anatomical wrist caps (tighter than raw p99 so hands never look twisted/backwards)
WRIST_SWING_CAP_DEG = 72.0
WRIST_TOTAL_CAP_DEG = 85.0
HINGE_TWIST_TOL_DEG = 5.0


def load_prior(path=PRIOR_PATH):
    """Load the learned Kenshi anatomy prior JSON."""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def swing_twist_decompose(dq, axis):
    """Decompose unit delta quaternion dq = q_swing * q_twist around unit axis.

    Returns (q_swing, q_twist, twist_signed_rad, swing_rad).
    """
    q = np.asarray(dq, dtype=np.float64)
    n = np.linalg.norm(q)
    if n < 1e-12:
        ident = mx.q_identity()
        return ident, ident, 0.0, 0.0
    q = q / n
    if q[3] < 0.0:
        q = -q
    ax = mx.norm(axis)
    proj = float(np.dot(q[:3], ax)) * ax
    qt = np.array([proj[0], proj[1], proj[2], q[3]], dtype=np.float64)
    nt = np.linalg.norm(qt)
    qt = mx.q_identity() if nt < 1e-12 else (qt / nt)
    qs = mx.q_mul(q, mx.q_conj(qt))
    if qs[3] < 0.0:
        qs = -qs
    tw_vec = mx.q_log(qt)
    sw_vec = mx.q_log(qs)
    tw_signed = float(np.dot(tw_vec, ax))
    sw_mag = float(np.linalg.norm(sw_vec))
    return qs, qt, tw_signed, sw_mag


def _bone_axes(sk):
    """Compute each bone's longitudinal unit axis in its own local frame (pointing to primary child)."""
    n_b = len(sk.names)
    children = [[] for _ in range(n_b)]
    for i, p in enumerate(sk.parents):
        if 0 <= p < n_b:
            children[p].append(i)
    axes = []
    for i in range(n_b):
        vecs = [np.asarray(sk.rest_t[c], float) for c in children[i]
                if np.linalg.norm(sk.rest_t[c]) > 1e-4]
        if vecs:
            axes.append(mx.norm(vecs[0]))
        else:
            # Leaf bone (e.g. hand with no fingers): align with parent's direction into this bone
            rt = np.asarray(sk.rest_t[i], float)
            axes.append(mx.norm(rt) if np.linalg.norm(rt) > 1e-4 else np.array([1.0, 0.0, 0.0]))
    return axes


def _role_bounds(role, prior_roles, margin_deg=5.0):
    """Return (tw_min_deg, tw_max_deg, sw_max_deg, tot_max_deg, is_hinge) for a role."""
    d = prior_roles.get(role)
    if d is None:
        return -90.0, 90.0, 120.0, 135.0, False
    is_hinge = float(d.get("hinge_dominance", 0.0)) >= 0.98 and float(d.get("twist_abs_p99_deg", 99.0)) <= 2.0
    if is_hinge:
        tw_min, tw_max = -HINGE_TWIST_TOL_DEG, HINGE_TWIST_TOL_DEG
    else:
        tw_min = float(d["twist_p01_deg"]) - margin_deg
        tw_max = float(d["twist_p99_deg"]) + margin_deg
    sw_max = float(d["swing_p99_deg"]) + margin_deg
    tot_max = float(d["total_p99_deg"]) + margin_deg
    if role in ("l_hand", "r_hand"):
        sw_max = min(sw_max, WRIST_SWING_CAP_DEG)
        tot_max = min(tot_max, WRIST_TOTAL_CAP_DEG)
    return tw_min, tw_max, sw_max, tot_max, is_hinge


def grade_clip(clip, sk, prior=None, margin_deg=5.0):
    """Grade every frame and anatomical role of a MotionLab Clip against the Kenshi Anatomy Prior.

    Returns scorecard dict with 'passed', 'total_violations', 'worst_frames', and 'per_role'.
    """
    from . import reference
    if prior is None:
        prior = load_prior()
    prior_roles = prior.get("roles", {})
    roles_map = reference.roles(sk)
    axes = _bone_axes(sk)
    T = len(clip.times)

    per_role = {}
    violations = []

    for role, bi in roles_map.items():
        if role not in prior_roles:
            continue
        tr = clip.tracks.get(bi, {})
        if "r" not in tr:
            continue
        q_track = tr["r"]
        q_rest = np.asarray(sk.rest_q[bi], dtype=np.float64)
        q_rest_inv = mx.q_conj(q_rest)
        ax = axes[bi]
        tw_min, tw_max, sw_max, tot_max, is_hinge = _role_bounds(role, prior_roles, margin_deg=margin_deg)

        max_tw = 0.0
        max_sw = 0.0
        max_tot = 0.0
        role_viols = 0
        for fi in range(T):
            dq = mx.q_mul(q_rest_inv, q_track[fi])
            _, _, tw_r, sw_r = swing_twist_decompose(dq, ax)
            tw_d = float(np.rad2deg(tw_r))
            sw_d = float(np.rad2deg(sw_r))
            tot_d = float(np.rad2deg(np.linalg.norm(mx.q_log(dq))))
            max_tw = max(max_tw, abs(tw_d))
            max_sw = max(max_sw, sw_d)
            max_tot = max(max_tot, tot_d)

            excess_tw = max(tw_min - tw_d, tw_d - tw_max, 0.0)
            excess_sw = max(sw_d - sw_max, 0.0)
            excess_tot = max(tot_d - tot_max, 0.0)
            if excess_tw > 0.0 or excess_sw > 0.0 or excess_tot > 0.0:
                role_viols += 1
                worst_ex = max(excess_tw, excess_sw, excess_tot)
                kind = "hinge_twist" if (is_hinge and excess_tw > 0.0) else (
                    "twist" if excess_tw >= max(excess_sw, excess_tot) else (
                        "swing" if excess_sw >= excess_tot else "total"
                    )
                )
                violations.append({
                    "frame": int(fi), "role": role, "kind": kind,
                    "excess_deg": round(worst_ex, 1),
                    "twist_deg": round(tw_d, 1), "swing_deg": round(sw_d, 1), "total_deg": round(tot_d, 1),
                })

        per_role[role] = {
            "violations": role_viols,
            "max_abs_twist_deg": round(max_tw, 1),
            "max_swing_deg": round(max_sw, 1),
            "max_total_deg": round(max_tot, 1),
            "bounds": {
                "twist": [round(tw_min, 1), round(tw_max, 1)],
                "swing": round(sw_max, 1),
                "total": round(tot_max, 1),
                "hinge": is_hinge,
            },
        }

    violations.sort(key=lambda v: -v["excess_deg"])
    return {
        "passed": len(violations) == 0,
        "total_violations": len(violations),
        "worst_excess_deg": violations[0]["excess_deg"] if violations else 0.0,
        "worst_frames": violations[:8],
        "per_role": per_role,
    }


def _smooth_track_q(q_arr, sigma=1.2):
    """Tangent-space Gaussian smoothing of a (T, 4) quaternion track."""
    T = len(q_arr)
    if T < 3 or sigma <= 0.0:
        return q_arr
    # Unroll first
    qs = np.asarray(q_arr, dtype=np.float64).copy()
    for t in range(1, T):
        if float(np.dot(qs[t], qs[t - 1])) < 0.0:
            qs[t] = -qs[t]
    rad = max(1, int(round(2.5 * sigma)))
    kx = np.arange(-rad, rad + 1, dtype=np.float64)
    kern = np.exp(-0.5 * (kx / sigma) ** 2)
    kern /= np.sum(kern)
    out = qs.copy()
    for t in range(T):
        q0_inv = mx.q_conj(qs[t])
        acc = np.zeros(3, dtype=np.float64)
        for k_i, w in enumerate(kern):
            idx = int(np.clip(t + k_i - rad, 0, T - 1))
            acc += w * mx.q_log(mx.q_mul(q0_inv, qs[idx]))
        q_new = mx.q_mul(qs[t], mx.q_exp(acc))
        out[t] = q_new / max(np.linalg.norm(q_new), 1e-12)
    return out


def repair_clip_recursive(clip, sk, prior=None, max_passes=6, margin_deg=3.0, smooth_sigma=1.0):
    """Layer 2 Recursive Self-Repair Loop: Grade -> Redistribute & Clamp -> Smooth -> Re-Grade.

    Modifies `clip` in-place and returns a structured convergence report.
    """
    from . import reference
    if prior is None:
        prior = load_prior()
    prior_roles = prior.get("roles", {})
    roles_map = reference.roles(sk)
    axes = _bone_axes(sk)
    T = len(clip.times)

    before = grade_clip(clip, sk, prior=prior, margin_deg=5.0)
    history = [{"pass": 0, "violations": before["total_violations"], "worst_excess_deg": before["worst_excess_deg"]}]

    if before["passed"]:
        return {"before": before, "after": before, "passes_run": 0, "history": history, "passed": True}

    # Ensure shoulder/elbow/hand tracks exist if we redistribute twist upstream
    for sd in ("l", "r"):
        for rname in (f"{sd}_shoulder", f"{sd}_elbow", f"{sd}_hand"):
            bi = roles_map.get(rname)
            if bi is not None and bi in clip.tracks and "r" not in clip.tracks[bi]:
                clip.tracks[bi]["r"] = np.broadcast_to(np.asarray(sk.rest_q[bi], float), (T, 4)).copy()

    passes_run = 0
    for p_idx in range(1, max_passes + 1):
        passes_run = p_idx
        touched_bones = set()

        # Step A & B: Arm chain twist redistribution (hand & elbow illegal twist -> shoulder roll)
        for sd in ("l", "r"):
            sh = roles_map.get(f"{sd}_shoulder")
            el = roles_map.get(f"{sd}_elbow")
            ha = roles_map.get(f"{sd}_hand")
            extra_sh_twist = np.zeros(T, dtype=np.float64)

            # 1. Strip ALL illegal axial twist from 1-DOF elbow hinge
            if el is not None and el in clip.tracks and "r" in clip.tracks[el]:
                q_rest_el = np.asarray(sk.rest_q[el], float)
                q_rest_el_inv = mx.q_conj(q_rest_el)
                ax_el = axes[el]
                _, _, sw_max_el, _, _ = _role_bounds(f"{sd}_elbow", prior_roles, margin_deg=margin_deg)
                sw_max_rad = np.deg2rad(sw_max_el)
                for fi in range(T):
                    dq = mx.q_mul(q_rest_el_inv, clip.tracks[el]["r"][fi])
                    qs, _, tw_r, sw_r = swing_twist_decompose(dq, ax_el)
                    if abs(tw_r) > np.deg2rad(1.0) or sw_r > sw_max_rad:
                        extra_sh_twist[fi] += tw_r
                        if sw_r > sw_max_rad:
                            sw_v = mx.q_log(qs)
                            qs = mx.q_exp(sw_v * (sw_max_rad / max(sw_r, 1e-9)))
                        clip.tracks[el]["r"][fi] = mx.q_mul(q_rest_el, qs)
                        touched_bones.add(el)

            # 2. Clamp hand/wrist twist + swing + total to anatomical manifold, redistributing excess twist
            if ha is not None and ha in clip.tracks and "r" in clip.tracks[ha]:
                q_rest_ha = np.asarray(sk.rest_q[ha], float)
                q_rest_ha_inv = mx.q_conj(q_rest_ha)
                ax_ha = axes[ha]
                tw_min_d, tw_max_d, sw_max_d, tot_max_d, _ = _role_bounds(f"{sd}_hand", prior_roles, margin_deg=0.0)
                tw_min_r, tw_max_r = np.deg2rad(tw_min_d), np.deg2rad(tw_max_d)
                sw_max_r, tot_max_r = np.deg2rad(sw_max_d), np.deg2rad(tot_max_d)
                for fi in range(T):
                    dq = mx.q_mul(q_rest_ha_inv, clip.tracks[ha]["r"][fi])
                    qs, _, tw_r, sw_r = swing_twist_decompose(dq, ax_ha)
                    tot_r = float(np.linalg.norm(mx.q_log(dq)))
                    if tw_r < tw_min_r or tw_r > tw_max_r or sw_r > sw_max_r or tot_r > tot_max_r:
                        tw_clamped = float(np.clip(tw_r, tw_min_r, tw_max_r))
                        extra_sh_twist[fi] += (tw_r - tw_clamped) * 0.65
                        if sw_r > sw_max_r:
                            sw_v = mx.q_log(qs)
                            qs = mx.q_exp(sw_v * (sw_max_r / max(sw_r, 1e-9)))
                        qt_new = mx.q_axis_angle(ax_ha, tw_clamped)
                        dq_new = mx.q_mul(qs, qt_new)
                        tot_new = float(np.linalg.norm(mx.q_log(dq_new)))
                        if tot_new > tot_max_r:
                            dq_new = mx.q_exp(mx.q_log(dq_new) * (tot_max_r / max(tot_new, 1e-9)))
                        clip.tracks[ha]["r"][fi] = mx.q_mul(q_rest_ha, dq_new)
                        touched_bones.add(ha)

            # 3. Absorb redistributed twist into shoulder humeral roll (clamped to shoulder ROM)
            if sh is not None and sh in clip.tracks and "r" in clip.tracks[sh] and np.any(np.abs(extra_sh_twist) > 1e-4):
                q_rest_sh = np.asarray(sk.rest_q[sh], float)
                q_rest_sh_inv = mx.q_conj(q_rest_sh)
                ax_sh = axes[sh]
                tw_min_d, tw_max_d, sw_max_d, tot_max_d, _ = _role_bounds(f"{sd}_shoulder", prior_roles, margin_deg=margin_deg)
                tw_min_r, tw_max_r = np.deg2rad(tw_min_d), np.deg2rad(tw_max_d)
                for fi in range(T):
                    if abs(extra_sh_twist[fi]) < 1e-4:
                        continue
                    dq = mx.q_mul(q_rest_sh_inv, clip.tracks[sh]["r"][fi])
                    qs, _, tw_r, _ = swing_twist_decompose(dq, ax_sh)
                    tw_new = float(np.clip(tw_r + extra_sh_twist[fi], tw_min_r, tw_max_r))
                    clip.tracks[sh]["r"][fi] = mx.q_mul(q_rest_sh, mx.q_mul(qs, mx.q_axis_angle(ax_sh, tw_new)))
                    touched_bones.add(sh)

        # Step C: General manifold clamp on all remaining roles (knees, spine, shoulders, feet, etc.)
        for role, bi in roles_map.items():
            if role not in prior_roles or bi not in clip.tracks or "r" not in clip.tracks[bi]:
                continue
            q_rest = np.asarray(sk.rest_q[bi], float)
            q_rest_inv = mx.q_conj(q_rest)
            ax = axes[bi]
            tw_min_d, tw_max_d, sw_max_d, tot_max_d, is_hinge = _role_bounds(role, prior_roles, margin_deg=0.0)
            tw_min_r, tw_max_r = np.deg2rad(tw_min_d), np.deg2rad(tw_max_d)
            sw_max_r, tot_max_r = np.deg2rad(sw_max_d), np.deg2rad(tot_max_d)
            for fi in range(T):
                dq = mx.q_mul(q_rest_inv, clip.tracks[bi]["r"][fi])
                qs, _, tw_r, sw_r = swing_twist_decompose(dq, ax)
                tot_r = float(np.linalg.norm(mx.q_log(dq)))
                if tw_r < tw_min_r or tw_r > tw_max_r or sw_r > sw_max_r or tot_r > tot_max_r:
                    tw_new = 0.0 if is_hinge else float(np.clip(tw_r, tw_min_r, tw_max_r))
                    if sw_r > sw_max_r:
                        qs = mx.q_exp(mx.q_log(qs) * (sw_max_r / max(sw_r, 1e-9)))
                    dq_new = mx.q_mul(qs, mx.q_axis_angle(ax, tw_new))
                    tot_new = float(np.linalg.norm(mx.q_log(dq_new)))
                    if tot_new > tot_max_r:
                        dq_new = mx.q_exp(mx.q_log(dq_new) * (tot_max_r / max(tot_new, 1e-9)))
                    clip.tracks[bi]["r"][fi] = mx.q_mul(q_rest, dq_new)
                    touched_bones.add(bi)

        # Step D: Temporal smoothing on repaired channels (lighter on later passes so bounds hold)
        if smooth_sigma > 0.0 and p_idx < max_passes:
            sig = smooth_sigma * (0.65 ** (p_idx - 1))
            for bi in touched_bones:
                clip.tracks[bi]["r"] = _smooth_track_q(clip.tracks[bi]["r"], sigma=sig)

        cur = grade_clip(clip, sk, prior=prior, margin_deg=5.0)
        history.append({"pass": p_idx, "violations": cur["total_violations"], "worst_excess_deg": cur["worst_excess_deg"]})
        if cur["passed"]:
            break

    after = grade_clip(clip, sk, prior=prior, margin_deg=5.0)
    return {
        "before": before,
        "after": after,
        "passes_run": passes_run,
        "history": history,
        "passed": after["passed"],
    }


def frame_quality_indicator(clip, sk, impact_frames=None, pop_rad=0.35,
                            pos_pop_m=0.18, frozen_eps=1e-4):
    """StableMotion-inspired per-frame quality indicator (pure numpy, no ML).

    Detects localized corruption spans without erasing coherent fast spins/rolls or crisp impacts:
      - angular_pop: discontinuous geodesic midpoint deviation ||log(slerp(q[t-1],q[t+1],0.5)^* q[t])||
                     (0 on a smooth fast 360-deg roll, huge on a genuine 1-frame snap/pop!)
      - pos_pop: discontinuous midpoint deviation ||p[t] - 0.5*(p[t-1]+p[t+1])||
      - frozen: interior stuck frames (near-zero motion while neighbours move)
    Returns dict with 'bad_mask' (T,), 'spans' [(i0, i1), ...], and per-category counts.
    """
    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 4:
        return {"bad_mask": np.zeros(T, dtype=bool), "spans": [], "counts": {}}
    dt = float(np.median(np.diff(ts)))

    protected = set(int(f) for f in (impact_frames or ()))
    for f in list(protected):
        protected.add(f - 1)
        protected.add(f + 1)

    ang_pop = np.zeros(T, dtype=bool)
    pos_pop = np.zeros(T, dtype=bool)
    frozen = np.zeros(T, dtype=bool)

    # 1. Per-bone geodesic midpoint deviation (zero on constant-velocity rolls, spikes on pops)
    frame_motion = np.zeros(T - 1, dtype=np.float64)
    for bi, tr in clip.tracks.items():
        if "r" in tr and len(tr["r"]) == T:
            qs = tr["r"]
            w_mag = np.empty(T - 1, dtype=np.float64)
            for t in range(T - 1):
                w_mag[t] = float(np.linalg.norm(mx.q_log(mx.q_mul(mx.q_conj(qs[t]), qs[t + 1])))) / max(dt, 1e-6)
            frame_motion = np.maximum(frame_motion, w_mag)

            mid_dev = np.zeros(T - 2, dtype=np.float64)
            for t in range(1, T - 1):
                q_mid = mx.q_slerp(qs[t - 1], qs[t + 1], 0.5)
                mid_dev[t - 1] = float(np.linalg.norm(mx.q_log(mx.q_mul(mx.q_conj(q_mid), qs[t]))))
            med = float(np.median(mid_dev))
            mad = float(np.median(np.abs(mid_dev - med))) + 1e-6
            thr = max(float(pop_rad), med + 6.0 * 1.4826 * mad)
            for t in range(1, T - 1):
                if t not in protected and mid_dev[t - 1] > thr:
                    ang_pop[t] = True

        if "t" in tr and len(tr["t"]) == T:
            p = tr["t"]
            p_dev = np.linalg.norm(p[1:-1] - 0.5 * (p[:-2] + p[2:]), axis=1)
            med_p = float(np.median(p_dev))
            mad_p = float(np.median(np.abs(p_dev - med_p))) + 1e-6
            thr_p = max(float(pos_pop_m), med_p + 6.0 * 1.4826 * mad_p)
            for t in range(1, T - 1):
                if t not in protected and p_dev[t - 1] > thr_p:
                    pos_pop[t] = True

    # 2. Frozen interior frames (stuck mid-action while clip is moving)
    active_clip = float(np.percentile(frame_motion, 75)) > 0.25 if len(frame_motion) else False
    if active_clip:
        for t in range(1, T - 1):
            if t not in protected and frame_motion[t - 1] < frozen_eps and frame_motion[t] < frozen_eps:
                lo = max(0, t - 3); hi = min(T - 2, t + 2)
                if float(np.max(frame_motion[lo:hi + 1])) > 0.35:
                    frozen[t] = True

    bad_mask = ang_pop | pos_pop | frozen
    spans = []
    t = 0
    while t < T:
        if bad_mask[t]:
            i0 = t
            while t < T and bad_mask[t]:
                t += 1
            spans.append((i0, t))
        else:
            t += 1

    return {
        "bad_mask": bad_mask,
        "spans": spans,
        "counts": {
            "angular_pop": int(np.sum(ang_pop)),
            "pos_pop": int(np.sum(pos_pop)),
            "frozen": int(np.sum(frozen)),
            "total_bad_frames": int(np.sum(bad_mask)),
        },
    }


def repair_masked_spans(clip, sk, impact_frames=None, max_span_frames=4, limb_snap_deg=55.0):
    """StableMotion-inspired localized span repair: ONLY inpaint short flagged bad spans (<= max_span_frames)
    via SLERP/lerp between clean anchor frames, plus per-bone non-root limb IK-singularity snap removal
    (> limb_snap_deg in a single frame), leaving fast 360-deg root rolls and all good frames untouched.

    Returns report dict with spans repaired and before/after quality indicator counts.
    """
    T = len(clip.times)
    from . import snaps
    before = frame_quality_indicator(clip, sk, impact_frames=impact_frames)
    spans = before["spans"]
    repaired_spans = []
    undone = 0

    for i0, i1 in spans:
        if i0 <= 0 or i1 >= T or (i1 - i0) > int(max_span_frames):
            continue
        ia = i0 - 1
        ib = i1
        gap = ib - ia
        was = snaps.worst(clip, sk, i0, i1)
        kept = {bi: {k: np.array(v[i0:i1]) for k, v in tr.items() if k in "rt" and len(v) == T} for bi, tr in clip.tracks.items()}
        for bi, tr in clip.tracks.items():
            if "r" in tr and len(tr["r"]) == T:
                qa, qb = tr["r"][ia], tr["r"][ib]
                for fi in range(i0, i1):
                    u = float(fi - ia) / float(gap)
                    tr["r"][fi] = mx.q_slerp(qa, qb, u)
            if "t" in tr and len(tr["t"]) == T:
                pa, pb = tr["t"][ia], tr["t"][ib]
                for fi in range(i0, i1):
                    u = float(fi - ia) / float(gap)
                    tr["t"][fi] = (1.0 - u) * pa + u * pb
        if snaps.worse(was, snaps.worst(clip, sk, i0, i1)):      # a fast roll is not a pop: the hands jump more with it "repaired"
            for bi, old in kept.items():
                for k, v in old.items():
                    clip.tracks[bi][k][i0:i1] = v
            undone += 1
            continue
        repaired_spans.append([int(i0), int(i1)])

    # Per-bone non-root limb IK-singularity snap removal (catches 1..6 frame knee/elbow flips)
    limb_snaps_fixed = 0
    if limb_snap_deg and limb_snap_deg > 0.0 and T >= 4:
        from . import reference
        roles_map = reference.roles(sk)
        root_skip = {bi for bi, tr in clip.tracks.items() if "t" in tr}
        if "hips" in roles_map:
            root_skip.add(roles_map["hips"])
        for i, p in enumerate(sk.parents):
            if p < 0:
                root_skip.add(i)
        for bi, tr in clip.tracks.items():
            if bi in root_skip or "r" not in tr or len(tr["r"]) != T:
                continue
            qs = tr["r"]
            dots = np.clip(np.abs(np.sum(qs[:-1] * qs[1:], axis=1)), 0.0, 1.0)
            steps = np.degrees(2.0 * np.arccos(dots))
            bad = np.zeros(T, dtype=bool)
            for t in range(1, T - 1):
                if steps[t - 1] > limb_snap_deg or steps[t] > limb_snap_deg:
                    bad[t] = True
            for t in range(1, T - 1):
                if bad[t - 1] and bad[t + 1]:
                    bad[t] = True
            t = 1
            while t < T - 1:
                if bad[t]:
                    i0 = t
                    while t < T - 1 and bad[t]:
                        t += 1
                    i1 = t
                    if (i1 - i0) <= 20 and i0 > 0 and i1 < T:
                        qa, qb = qs[i0 - 1], qs[i1]
                        if float(np.dot(qa, qb)) < 0.0:
                            qb = -qb
                        span = i1 - i0 + 1
                        was = snaps.worst(clip, sk, i0, i1, bi); kept = np.array(qs[i0:i1])
                        for k in range(i0, i1):
                            u = float(k - (i0 - 1)) / float(span)
                            qs[k] = mx.q_slerp(qa, qb, u)
                        if len(was) and snaps.worse(was, snaps.worst(clip, sk, i0, i1, bi)):
                            qs[i0:i1] = kept
                            undone += 1
                        else:
                            limb_snaps_fixed += (i1 - i0)
                else:
                    t += 1

    after = frame_quality_indicator(clip, sk, impact_frames=impact_frames)
    return {
        "before": before["counts"],
        "after": after["counts"],
        "repaired_spans": repaired_spans,
        "limb_snaps_fixed": int(limb_snaps_fixed),
        "undone": int(undone),
    }
