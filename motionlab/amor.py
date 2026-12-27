# PZA's Kenshi Motion Lab - AMOR: Airborne Motion Reconstruction via Homotopy-Aware
# Trajectory Optimization (inspired by Kim & Won, SIGGRAPH 2026). Pure numpy.
# Author: PZA. Licence: GPLv3 or later.
"""Physics-aware airborne trajectory refinement for MotionLab.

Implements the three-stage AMOR framework in pure numpy (no scipy/torch):
  1. Body-frame center-of-mass c_body(t) and inertia tensor I_body(t) from anatomical
     limb segments (Winter 2009 mass fractions + capsule inertia + parallel axis theorem).
  2. Consensus segment identification & homotopy-aware gap-filling across all 6 discrete
     classes H = {short, long} x {-4pi, 0, +4pi} initialized with quintic Hermite splines
     in tangent space, optimized with damped Gauss-Newton (Levenberg-Marquardt).
  3. Full-body airborne refinement: parabolic CoM fitting (exact gravity) + root
     translation extraction tau(t) = c(t) - R(q_t) c_body(t) + global angular momentum
     conservation L_t = I_t omega_t = const.
"""
import numpy as np
from . import mathx as mx

# Anatomical biped segment definitions: (proximal_role, distal_role, mass_fraction, radius_ratio)
# Mass fractions sum to 1.0 (Winter 2009 / Dempster anthropometric table).
ANTHRO_SEGMENTS = [
    ('hips',       'chest',      0.497, 0.28),
    ('neck',       'head',       0.081, 0.45),
    ('l_shoulder', 'l_elbow',    0.028, 0.16),
    ('l_elbow',    'l_hand',     0.022, 0.14),
    ('r_shoulder', 'r_elbow',    0.028, 0.16),
    ('r_elbow',    'r_hand',     0.022, 0.14),
    ('l_thigh',    'l_knee',     0.100, 0.20),
    ('l_knee',     'l_foot',     0.0465, 0.15),
    ('l_foot',     'l_toe',      0.0145, 0.22),
    ('r_thigh',    'r_knee',     0.100, 0.20),
    ('r_knee',     'r_foot',     0.0465, 0.15),
    ('r_foot',     'r_toe',      0.0145, 0.22),
]

HOMOTOPY_WRAPS = (-4.0 * np.pi, 0.0, 4.0 * np.pi)


def _cylinder_inertia(mass, length, radius, axis):
    """3x3 inertia tensor of a solid cylinder of mass m, length L, radius r aligned with unit axis."""
    L = max(float(length), 1e-3)
    r = max(float(radius), 1e-3)
    i_ax = 0.5 * mass * r * r
    i_perp = mass * (3.0 * r * r + L * L) / 12.0
    a = mx.norm(axis)
    outer = np.outer(a, a)
    return i_perp * (np.eye(3) - outer) + i_ax * outer


def compute_body_inertia(role_pos_body, total_mass=1.0):
    """Compute body-frame CoM c_body (T, 3) and inertia tensor I_body (T, 3, 3) about c_body.

    role_pos_body: dict {role_name: ndarray (T, 3)} in the root/pelvis local frame.
    Works with any subset of ANTHRO_SEGMENTS present in role_pos_body.
    """
    any_arr = next(iter(role_pos_body.values()))
    T = len(any_arr)
    segs = [(p, d, m, rr) for (p, d, m, rr) in ANTHRO_SEGMENTS
            if p in role_pos_body and d in role_pos_body]
    if not segs:
        # Fallback: single rigid sphere of radius 0.25m at origin
        c_body = np.zeros((T, 3), dtype=np.float64)
        I_body = np.broadcast_to(np.eye(3) * (0.4 * total_mass * 0.25 * 0.25), (T, 3, 3)).copy()
        return c_body, I_body

    m_sum = sum(m for _, _, m, _ in segs)
    scale = total_mass / max(m_sum, 1e-9)

    c_body = np.zeros((T, 3), dtype=np.float64)
    seg_coms = []
    seg_vecs = []
    seg_masses = []
    seg_rr = []
    for p, d, m, rr in segs:
        mp = m * scale
        pa = np.asarray(role_pos_body[p], dtype=np.float64)
        pb = np.asarray(role_pos_body[d], dtype=np.float64)
        mid = 0.5 * (pa + pb)
        c_body += mp * mid
        seg_coms.append(mid)
        seg_vecs.append(pb - pa)
        seg_masses.append(mp)
        seg_rr.append(rr)
    c_body /= total_mass

    I_body = np.zeros((T, 3, 3), dtype=np.float64)
    eye3 = np.eye(3)
    for mid, vec, mp, rr in zip(seg_coms, seg_vecs, seg_masses, seg_rr):
        d = mid - c_body  # (T, 3)
        for t in range(T):
            L = float(np.linalg.norm(vec[t]))
            ax = vec[t] / L if L > 1e-6 else np.array([0.0, 1.0, 0.0])
            I_loc = _cylinder_inertia(mp, max(L, 0.05), max(L * rr, 0.03), ax)
            dt_v = d[t]
            # Parallel axis theorem: I_loc + m (||d||^2 I - d d^T)
            I_body[t] += I_loc + mp * (float(np.dot(dt_v, dt_v)) * eye3 - np.outer(dt_v, dt_v))

    return c_body, I_body


def unroll_quaternions(qs):
    """Enforce q_t . q_{t-1} >= 0 along a (T, 4) quaternion sequence."""
    out = np.asarray(qs, dtype=np.float64).copy()
    for t in range(len(out)):
        n = np.linalg.norm(out[t])
        if n > 1e-12:
            out[t] /= n
        else:
            out[t] = mx.q_identity()
        if t > 0 and float(np.dot(out[t], out[t - 1])) < 0.0:
            out[t] = -out[t]
    return out


def q_log_signed(q):
    """Rotation vector of unit quaternion WITHOUT flipping w < 0 (preserves homotopy sign)."""
    q = np.asarray(q, dtype=np.float64)
    q = q / max(np.linalg.norm(q), 1e-12)
    v = q[:3]
    s = float(np.linalg.norm(v))
    if s < 1e-12:
        if q[3] >= 0.0:
            return np.zeros(3)
        return np.array([2.0 * np.pi, 0.0, 0.0])
    ang = 2.0 * np.arctan2(s, q[3])
    return v / s * ang


def angular_velocity(qs, dt=1.0):
    """World-frame angular velocity omega_t = 2 log(q_t * q_{t-1}^*) / dt for t=1..T-1 (returns (T-1, 3))."""
    T = len(qs)
    omega = np.zeros((max(T - 1, 0), 3), dtype=np.float64)
    inv_dt = 1.0 / max(float(dt), 1e-9)
    for t in range(1, T):
        dq = mx.q_mul(qs[t], mx.q_conj(qs[t - 1]))
        omega[t - 1] = mx.q_log(dq) * inv_dt
    return omega


def world_inertia(qs, I_body):
    """World-frame inertia tensors I_t = R(q_t) I_body[t] R(q_t)^T, shape (T, 3, 3)."""
    T = len(qs)
    I_w = np.empty((T, 3, 3), dtype=np.float64)
    for t in range(T):
        R = mx.q_to_m3(qs[t])
        I_w[t] = R @ I_body[t] @ R.T
    return I_w


def angular_momentum(qs, I_body, dt=1.0):
    """World-frame angular momentum L_t = I_t @ omega_t for t=1..T-1, shape (T-1, 3)."""
    omega = angular_velocity(qs, dt)
    I_w = world_inertia(qs, I_body)
    # Pair omega[t-1] (transition t-1 -> t) with midpoint inertia 0.5*(I_w[t-1] + I_w[t])
    L = np.empty_like(omega)
    for k in range(len(omega)):
        I_mid = 0.5 * (I_w[k] + I_w[k + 1])
        L[k] = I_mid @ omega[k]
    return L


def quintic_hermite_gap(q_start, q_end, w_start, w_end, n_gap, flip_end=False, wrap_k=0.0, dt=1.0):
    """AMOR Eq. 9-13: quintic Hermite spline in tangent space across a gap of n_gap interior frames.

    Returns ndarray of shape (n_gap, 4) unit quaternions for the interior gap frames.
    flip_end=False -> short homotopy class (q_start . q_end >= 0);
    flip_end=True  -> long homotopy class (q_start . q_end < 0, odd multiples of 2*pi).
    wrap_k in {-4*pi, 0, +4*pi} -> wrapping number within the homotopy class.
    """
    qa = np.asarray(q_start, dtype=np.float64)
    qa = qa / max(np.linalg.norm(qa), 1e-12)
    qb = np.asarray(q_end, dtype=np.float64)
    qb = qb / max(np.linalg.norm(qb), 1e-12)
    dot = float(np.dot(qa, qb))
    if not flip_end and dot < 0.0:
        qb = -qb
    elif flip_end and dot >= 0.0:
        qb = -qb

    dq = mx.q_mul(qb, mx.q_conj(qa))
    phi_base = q_log_signed(dq)
    psi = float(np.linalg.norm(phi_base))
    if psi > 1e-8:
        n_hat = phi_base / psi
    else:
        w_avg = 0.5 * (np.asarray(w_start, float) + np.asarray(w_end, float))
        wn = float(np.linalg.norm(w_avg))
        n_hat = w_avg / wn if wn > 1e-8 else np.array([1.0, 0.0, 0.0])
    phi = (psi + float(wrap_k)) * n_hat

    # Duration of gap: n_gap + 1 intervals of dt
    T_gap = (n_gap + 1) * float(dt)
    v0 = np.asarray(w_start, dtype=np.float64) * T_gap
    v1 = np.asarray(w_end, dtype=np.float64) * T_gap

    # Quintic Hermite on u in [0, 1] with f(0)=0, f'(0)=v0, f''(0)=0, f(1)=phi, f'(1)=v1, f''(1)=0
    # f(u) = v0*u + c3*u^3 + c4*u^4 + c5*u^5
    c3 = 10.0 * phi - 6.0 * v0 - 4.0 * v1
    c4 = -15.0 * phi + 8.0 * v0 + 7.0 * v1
    c5 = 6.0 * phi - 3.0 * v0 - 3.0 * v1

    out = np.empty((n_gap, 4), dtype=np.float64)
    for i in range(n_gap):
        u = float(i + 1) / float(n_gap + 1)
        u2 = u * u
        u3 = u2 * u
        Phi = v0 * u + c3 * u3 + c4 * (u3 * u) + c5 * (u3 * u2)
        q = mx.q_mul(mx.q_exp(Phi), qa)
        out[i] = q / max(np.linalg.norm(q), 1e-12)
    return out


def _lm_optimize_rotations(q_init, residual_fn, max_iter=35, lam0=1e-2, tol=1e-6):
    """Damped Gauss-Newton (Levenberg-Marquardt) on SO(3)^T in tangent space delta in R^{3T}.

    residual_fn(qs) -> 1D residual vector r. Updates qs <- exp(delta) * qs.
    """
    qs = unroll_quaternions(q_init)
    T = len(qs)
    n_var = 3 * T
    r = residual_fn(qs)
    cost = 0.5 * float(np.dot(r, r))
    lam = float(lam0)
    eps = 1e-5

    for _ in range(max_iter):
        # Finite-difference Jacobian J (m, 3T) in tangent space
        m = len(r)
        J = np.empty((m, n_var), dtype=np.float64)
        for t in range(T):
            qt = qs[t]
            for a in range(3):
                dv = np.zeros(3)
                dv[a] = eps
                q_pert = qs.copy()
                q_pert[t] = mx.q_mul(mx.q_exp(dv), qt)
                r_pert = residual_fn(q_pert)
                J[:, 3 * t + a] = (r_pert - r) / eps

        A = J.T @ J
        g = J.T @ r
        if float(np.linalg.norm(g, ord=np.inf)) < tol:
            break

        diag = np.maximum(np.diag(A), 1e-6)
        accepted = False
        for _try in range(6):
            H = A + lam * np.diag(diag)
            try:
                step = -np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                lam *= 10.0
                continue
            q_new = qs.copy()
            for t in range(T):
                q_new[t] = mx.q_mul(mx.q_exp(step[3 * t:3 * t + 3]), qs[t])
                q_new[t] /= max(np.linalg.norm(q_new[t]), 1e-12)
            r_new = residual_fn(q_new)
            cost_new = 0.5 * float(np.dot(r_new, r_new))
            if cost_new < cost:
                improvement = (cost - cost_new) / max(cost, 1e-12)
                qs, r, cost = q_new, r_new, cost_new
                lam = max(lam * 0.3, 1e-6)
                accepted = True
                if improvement < tol:
                    return qs, cost
                break
            lam *= 5.0
        if not accepted:
            break
    return qs, cost


def optimize_segment(q_seg, I_body_seg, dt=1.0, lam_seg=0.01, max_iter=25):
    """AMOR Stage 2 Eq. 7: smooth angular momentum on a single segment while staying near q_seg."""
    q_ref = unroll_quaternions(q_seg)
    if len(q_ref) < 3:
        return q_ref
    w_reg = np.sqrt(max(float(lam_seg), 1e-9))

    def res(qs):
        L = angular_momentum(qs, I_body_seg, dt)
        r_mom = (L[1:] - L[:-1]).ravel()
        r_reg = np.empty((len(qs), 3), dtype=np.float64)
        for t in range(len(qs)):
            r_reg[t] = w_reg * mx.q_log(mx.q_mul(qs[t], mx.q_conj(q_ref[t])))
        return np.concatenate([r_mom, r_reg.ravel()])

    q_opt, _ = _lm_optimize_rotations(q_ref, res, max_iter=max_iter)
    return q_opt


def identify_smooth_segments(q_init, I_body, dt=1.0, top_p=0.10, min_duration=3,
                             lam_seg=0.01, dev_thresh_rad=0.22):
    """AMOR Stage 2.1: iteratively split at angular velocity peaks and identify smooth segments.

    Returns list of dicts: {'start': i0, 'end': i1 (exclusive), 'q_opt': (len, 4), 'L_mean': (3,)}.
    """
    qs = unroll_quaternions(q_init)
    T = len(qs)
    if T < min_duration:
        return [{'start': 0, 'end': T, 'q_opt': qs.copy(),
                 'L_mean': np.mean(angular_momentum(qs, I_body, dt), axis=0) if T >= 2 else np.zeros(3)}]

    omega = angular_velocity(qs, dt)
    w_mag = np.linalg.norm(omega, axis=1)
    n_splits = max(1, int(round(len(w_mag) * top_p)))
    # Only split at genuine spikes (> median + 2.5*MAD) so clean clips stay intact
    med = float(np.median(w_mag))
    mad = float(np.median(np.abs(w_mag - med))) + 1e-6
    spike_idx = [int(i + 1) for i in np.argsort(-w_mag)[:n_splits]
                 if w_mag[i] > med + 2.5 * mad]
    cuts = sorted(set([0] + [c for c in spike_idx if 0 < c < T] + [T]))
    pending = [(cuts[k], cuts[k + 1]) for k in range(len(cuts) - 1)]

    smooth = []
    while pending:
        a, b = pending.pop(0)
        if b - a < min_duration:
            continue
        q_sub = qs[a:b]
        I_sub = I_body[a:b]
        q_opt = optimize_segment(q_sub, I_sub, dt=dt, lam_seg=lam_seg)
        # Measure max angular deviation from initial estimate
        devs = [float(np.linalg.norm(mx.q_log(mx.q_mul(q_opt[k], mx.q_conj(q_sub[k])))))
                for k in range(b - a)]
        if max(devs) <= dev_thresh_rad:
            L_sub = angular_momentum(q_opt, I_sub, dt)
            L_sub_std = float(np.sqrt(np.mean(np.sum((L_sub - np.mean(L_sub, axis=0)) ** 2, axis=1)))) if len(L_sub) else 0.0
            smooth.append({
                'start': a, 'end': b, 'q_opt': q_opt,
                'L_mean': np.mean(L_sub, axis=0) if len(L_sub) else np.zeros(3),
                'L_std': L_sub_std,
            })
        elif (b - a) >= 2 * min_duration:
            # Split noisy segment at highest angular velocity frame inside [a, b)
            sub_w = w_mag[a:b - 1]
            sp = a + int(np.argmax(sub_w)) + 1
            if sp <= a or sp >= b:
                sp = (a + b) // 2
            pending.append((a, sp))
            pending.append((sp, b))
        # else: noisy segment too short to split further -> discard as outlier gap

    smooth.sort(key=lambda s: s['start'])
    return smooth


def connect_segments_homotopy(seg_a, seg_c, I_body_full, dt=1.0,
                              lam_smooth=0.5, lam_reg=0.5, max_iter=25):
    """AMOR Stage 2.2 Eq. 14: test all 6 homotopy candidates connecting seg_a and seg_c.

    Returns best dict {'q_traj', 'L_std', 'L_mean', 'flip_end', 'wrap_k', 'cost'} or None.
    """
    a0, a1 = seg_a['start'], seg_a['end']
    c0, c1 = seg_c['start'], seg_c['end']
    n_gap = c0 - a1
    if n_gap < 0:
        return None
    qa = seg_a['q_opt']
    qc = seg_c['q_opt']
    I_sub = I_body_full[a0:c1]

    wa = angular_velocity(qa, dt)
    wc = angular_velocity(qc, dt)
    w_start = wa[-1] if len(wa) else np.zeros(3)
    w_end = wc[0] if len(wc) else np.zeros(3)

    La = angular_momentum(qa, I_body_full[a0:a1], dt)
    Lc = angular_momentum(qc, I_body_full[c0:c1], dt)
    L_star = np.mean(np.vstack([La, Lc]), axis=0) if (len(La) + len(Lc)) else np.zeros(3)

    len_a = a1 - a0
    len_c = c1 - c0
    w_sm = np.sqrt(max(float(lam_smooth), 1e-9))
    w_rg = np.sqrt(max(float(lam_reg), 1e-9))

    best = None
    for flip_end in (False, True):
        for wrap_k in HOMOTOPY_WRAPS:
            if n_gap > 0:
                q_gap = quintic_hermite_gap(qa[-1], qc[0], w_start, w_end, n_gap,
                                            flip_end=flip_end, wrap_k=wrap_k, dt=dt)
                qc_aligned = -qc if (flip_end != (float(np.dot(qa[-1], qc[0])) < 0.0)) else qc
                q_init = np.vstack([qa, q_gap, qc_aligned])
            else:
                q_init = np.vstack([qa, qc])
                if flip_end or wrap_k != 0.0:
                    continue

            def res(qs):
                L = angular_momentum(qs, I_sub, dt)
                w = angular_velocity(qs, dt)
                r_mom = (L - L_star[None, :]).ravel()
                r_sm = (w_sm * (w[1:] - w[:-1])).ravel() if len(w) > 1 else np.zeros(0)
                r_reg_list = []
                for k in range(len_a):
                    r_reg_list.append(w_rg * mx.q_log(mx.q_mul(qs[k], mx.q_conj(qa[k]))))
                for k in range(len_c):
                    idx = len_a + n_gap + k
                    r_reg_list.append(w_rg * mx.q_log(mx.q_mul(qs[idx], mx.q_conj(qc[k]))))
                r_reg = np.concatenate(r_reg_list) if r_reg_list else np.zeros(0)
                return np.concatenate([r_mom, r_sm, r_reg])

            q_opt, cost = _lm_optimize_rotations(q_init, res, max_iter=max_iter)
            L_opt = angular_momentum(q_opt, I_sub, dt)
            L_std = float(np.sqrt(np.mean(np.sum((L_opt - L_star[None, :]) ** 2, axis=1))))
            cand = {
                'q_traj': q_opt,
                'L_std': L_std,
                'L_mean': np.mean(L_opt, axis=0),
                'flip_end': flip_end,
                'wrap_k': wrap_k,
                'cost': cost,
            }
            if best is None or cand['cost'] < best['cost']:
                best = cand
    return best


def fit_parabolic_com(tau_init, qs, c_body, dt=1.0, gravity=(0.0, -9.81, 0.0),
                      known_gravity=True, lam_g=0.1, mask=None):
    """AMOR Stage 3 Eq. 19: fit parabolic CoM c'(t) = c0 + v0*t + 0.5*g*t^2 and extract root tau(t).

    If known_gravity=True (standard 3D/Kenshi space with gravity=(0,-9.81,0)), fits 6 DOF (c0, v0)
    so the CoM obeys exact Newtonian free-fall. Otherwise fits 9 DOF (c0, v0, g) with lam_g ||g||^2.
    Returns (tau_fit, c_com_fit, params_dict).
    """
    T = len(qs)
    ts = np.arange(T, dtype=np.float64) * float(dt)
    # Observed world CoM: c_obs(t) = tau_init(t) + R(q_t) c_body(t)
    offset = np.empty((T, 3), dtype=np.float64)
    for t in range(T):
        offset[t] = mx.q_to_m3(qs[t]) @ c_body[t]
    c_obs = np.asarray(tau_init, dtype=np.float64) + offset

    w = np.ones(T, dtype=np.float64) if mask is None else np.asarray(mask, dtype=np.float64)
    if np.sum(w > 0) < 2:
        w = np.ones(T, dtype=np.float64)

    g_vec = np.asarray(gravity, dtype=np.float64)
    if known_gravity:
        # y(t) = c_obs(t) - 0.5 * g * t^2 = c0 + v0 * t
        y = c_obs - 0.5 * (ts[:, None] ** 2) * g_vec[None, :]
        A = np.column_stack([np.ones(T), ts])
        Aw = A * w[:, None]
        yw = y * w[:, None]
        sol, _, _, _ = np.linalg.lstsq(Aw, yw, rcond=None)
        c0, v0 = sol[0], sol[1]
        g_fit = g_vec.copy()
    else:
        # 9-DOF fit with ridge regularization on g
        A = np.column_stack([np.ones(T), ts, 0.5 * ts * ts])
        Aw = A * w[:, None]
        AtA = Aw.T @ Aw
        AtA[2, 2] += float(lam_g)
        Aty = Aw.T @ (c_obs * w[:, None])
        sol = np.linalg.solve(AtA, Aty)
        c0, v0, g_fit = sol[0], sol[1], sol[2]

    c_fit = c0[None, :] + ts[:, None] * v0[None, :] + 0.5 * (ts[:, None] ** 2) * g_fit[None, :]
    tau_fit = c_fit - offset
    return tau_fit, c_fit, {'c0': c0, 'v0': v0, 'g': g_fit}


def refine_airborne_trajectory(q_init, tau_init, c_body, I_body, dt=1.0,
                               gravity=(0.0, -9.81, 0.0), known_gravity=True,
                               lam_seg=0.005, lam_smooth=0.1, max_iter=35):
    """Full AMOR Stage 2 + Stage 3 refinement of an airborne root trajectory (q_init, tau_init).

    Returns (q_star, tau_star, report_dict).
    """
    q0 = unroll_quaternions(q_init)
    tau0 = np.asarray(tau_init, dtype=np.float64)
    T = len(q0)
    if T < 3:
        return q0.copy(), tau0.copy(), {'frames': T, 'segments': 0, 'L_std_before': 0.0, 'L_std_after': 0.0}

    L_before = angular_momentum(q0, I_body, dt)
    L_std_before = float(np.sqrt(np.mean(np.sum((L_before - np.mean(L_before, axis=0)) ** 2, axis=1))))

    # Stage 2: segment identification + homotopy-aware gap filling
    segs = identify_smooth_segments(q0, I_body, dt=dt)
    q_stage2 = q0.copy()
    consensus_mask = np.zeros(T, dtype=bool)
    homotopy_choices = []

    if len(segs) == 1:
        s = segs[0]
        q_stage2[s['start']:s['end']] = s['q_opt']
        consensus_mask[s['start']:s['end']] = True
    elif len(segs) >= 2:
        # Pairwise homotopy-aware consensus graph (AMOR Sec. 5.2):
        # find longest temporally-ordered chain of mutually consistent segments (by total inlier frames).
        n_s = len(segs)
        edges = {}
        for i in range(n_s):
            for j in range(i + 1, n_s):
                conn = connect_segments_homotopy(segs[i], segs[j], I_body, dt=dt)
                if conn is not None and conn['L_std'] < 0.35:
                    edges[(i, j)] = conn

        # DP for best path maximizing total covered smooth frames, tie-breaking by lowest L_std sum
        dp = [(segs[i]['end'] - segs[i]['start'], 0.0, [i]) for i in range(n_s)]
        for j in range(n_s):
            best_score = dp[j]
            for i in range(j):
                if (i, j) not in edges:
                    continue
                frames_i, err_i, path_i = dp[i]
                cand = (frames_i + (segs[j]['end'] - segs[j]['start']),
                        err_i + edges[(i, j)]['L_std'],
                        path_i + [j])
                if cand[0] > best_score[0] or (cand[0] == best_score[0] and cand[1] < best_score[1]):
                    best_score = cand
            dp[j] = best_score

        best_path = max(dp, key=lambda x: (x[0], -x[1]))[2]
        chosen_segs = [segs[i] for i in best_path]
        for s in chosen_segs:
            q_stage2[s['start']:s['end']] = s['q_opt']
            consensus_mask[s['start']:s['end']] = True
        for k in range(len(best_path) - 1):
            ia, ic = best_path[k], best_path[k + 1]
            sa, sc = segs[ia], segs[ic]
            conn = edges[(ia, ic)]
            q_stage2[sa['start']:sc['end']] = conn['q_traj']
            homotopy_choices.append({
                'gap': (sa['end'], sc['start']),
                'flip_end': conn['flip_end'],
                'wrap_k_pi': round(conn['wrap_k'] / np.pi, 1),
                'L_std': round(conn['L_std'], 5),
            })
    else:
        consensus_mask[:] = True

    # Stage 3: global angular momentum conservation anchored on consensus frames (Eq. 20)
    q_anchor = unroll_quaternions(q_stage2)
    w_seg = np.sqrt(max(float(lam_seg), 1e-9))
    w_sm = np.sqrt(max(float(lam_smooth), 1e-9))
    cons_idx = np.where(consensus_mask)[0]

    def res_stage3(qs):
        L = angular_momentum(qs, I_body, dt)
        r_mom = (L[1:] - L[:-1]).ravel()
        w = angular_velocity(qs, dt)
        r_sm = (w_sm * (w[1:] - w[:-1])).ravel() if len(w) > 1 else np.zeros(0)
        r_anc = np.empty((len(cons_idx), 3), dtype=np.float64)
        for j, idx in enumerate(cons_idx):
            r_anc[j] = w_seg * mx.q_log(mx.q_mul(qs[idx], mx.q_conj(q_anchor[idx])))
        return np.concatenate([r_mom, r_sm, r_anc.ravel()])

    q_star, final_cost = _lm_optimize_rotations(q_anchor, res_stage3, max_iter=max_iter)

    # Fit exact parabolic CoM trajectory and extract root translation tau*(t) = c'(t) - R(q*_t) c_body(t)
    tau_star, c_fit, para = fit_parabolic_com(
        tau0, q_star, c_body, dt=dt, gravity=gravity,
        known_gravity=known_gravity, mask=consensus_mask.astype(np.float64),
    )

    L_after = angular_momentum(q_star, I_body, dt)
    L_std_after = float(np.sqrt(np.mean(np.sum((L_after - np.mean(L_after, axis=0)) ** 2, axis=1))))

    # Measure CoM acceleration residual against gravity
    if T >= 3:
        c_acc = (c_fit[2:] - 2.0 * c_fit[1:-1] + c_fit[:-2]) / (dt * dt)
        g_err = float(np.max(np.linalg.norm(c_acc - para['g'][None, :], axis=1)))
    else:
        g_err = 0.0

    report = {
        'frames': T,
        'dt': float(dt),
        'segments': len(segs),
        'consensus_ratio': round(float(np.mean(consensus_mask)), 3),
        'homotopy_choices': homotopy_choices,
        'L_std_before': round(L_std_before, 5),
        'L_std_after': round(L_std_after, 5),
        'L_mean': [round(float(x), 4) for x in np.mean(L_after, axis=0)],
        'com_v0': [round(float(x), 3) for x in para['v0']],
        'com_g_err': round(g_err, 6),
        'final_cost': round(float(final_cost), 6),
    }
    return q_star, tau_star, report


def detect_airborne_windows(clip, sk, height_margin=0.075, min_air_s=0.14):
    """Automatically detect true airborne intervals [(start_s, end_s), ...] where all feet/toes
    and body ground-support joints are clear of the floor for at least `min_air_s` seconds.
    """
    from . import footskate, reference

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 4:
        return []
    roles_map = reference.roles(sk)
    foot_roles = [r for r in ('l_foot', 'r_foot', 'l_toe', 'r_toe') if r in roles_map]
    if not foot_roles:
        return []
    body_ground_roles = [r for r in ('hips', 'l_knee', 'r_knee', 'l_hand', 'r_hand') if r in roles_map]

    W_all = [footskate._fk_all(clip, sk, fi) for fi in range(T)]
    foot_ys = {r: np.array([W_all[fi][roles_map[r]][1, 3] for fi in range(T)]) for r in foot_roles}
    role_floor = {r: float(np.percentile(foot_ys[r], 5)) for r in foot_roles}
    global_floor = min(role_floor.values())

    is_air = np.ones(T, dtype=bool)
    for r in foot_roles:
        is_air &= foot_ys[r] > (role_floor[r] + float(height_margin))
    for r in body_ground_roles:
        by = np.array([W_all[fi][roles_map[r]][1, 3] for fi in range(T)])
        is_air &= by > (global_floor + 0.14)

    # Close 1-frame contact flickers
    for t in range(1, T - 1):
        if not is_air[t - 1] and not is_air[t + 1]:
            is_air[t] = False

    windows = []
    t = 0
    while t < T:
        if is_air[t]:
            i0 = t
            while t < T and is_air[t]:
                t += 1
            dur = float(ts[t - 1] - ts[i0])
            if (t - i0) >= 4 and dur >= float(min_air_s):
                windows.append((round(float(ts[i0]), 4), round(float(ts[t - 1]), 4)))
        else:
            t += 1
    return windows


def refine_clip_airborne_auto(clip, sk, min_air_s=0.14, blend_frames=3, gravity=(0.0, -9.81, 0.0),
                              known_gravity=True, lam_seg=0.005):
    """Detect every true airborne window in `clip` and apply AMOR ballistic CoM + angular-momentum
    refinement with cosine C1 boundary blending at takeoff and touchdown. Leaves grounded clips untouched.
    """
    windows = detect_airborne_windows(clip, sk, min_air_s=min_air_s)
    if not windows:
        return {'mode': 'auto', 'flights_refined': 0, 'windows': [], 'note': 'grounded clip (no airborne flights detected)'}

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    per_flight = []
    for (t0, t1) in windows:
        # Snapshot pre-AMOR tracks for cosine feathering at takeoff/landing boundaries
        snap_tracks = {bi: {k: np.asarray(v, float).copy() for k, v in tr.items()} for bi, tr in clip.tracks.items()}
        rep = refine_clip_airborne(clip, sk, t0, t1, gravity=gravity, known_gravity=known_gravity, lam_seg=lam_seg)
        if 'root_bone' in rep and rep['root_bone'] in sk.names and blend_frames > 0:
            ri = sk.names.index(rep['root_bone'])
            i0 = int(np.searchsorted(ts, t0, side='left'))
            i1 = int(np.searchsorted(ts, t1, side='right'))
            bf = min(int(blend_frames), max(1, (i1 - i0) // 3))
            old_r = snap_tracks.get(ri, {}).get('r')
            old_t = snap_tracks.get(ri, {}).get('t')
            new_r = clip.tracks[ri].get('r')
            new_t = clip.tracks[ri].get('t')
            for k in range(bf):
                w = 0.5 - 0.5 * float(np.cos(np.pi * float(k + 1) / float(bf + 1)))
                for idx in (i0 + k, i1 - 1 - k):
                    if 0 <= idx < T:
                        if old_t is not None and new_t is not None:
                            new_t[idx] = (1.0 - w) * old_t[idx] + w * new_t[idx]
                        if old_r is not None and new_r is not None:
                            new_r[idx] = mx.q_slerp(old_r[idx], new_r[idx], w)
            if new_r is not None:
                clip.tracks[ri]['r'] = unroll_quaternions(new_r)
        per_flight.append(rep)
    return {
        'mode': 'auto',
        'flights_refined': len(per_flight),
        'windows': [list(w) for w in windows],
        'flights': per_flight,
    }


def refine_clip_airborne(clip, sk, air_start_s, air_end_s, gravity=(0.0, -9.81, 0.0),
                         known_gravity=True, lam_seg=0.005):
    """Refine the airborne interval [air_start_s, air_end_s] of a MotionLab Clip in-place.

    Computes body-frame inertia from the skeleton's baked world/local poses, applies AMOR
    homotopy-aware angular momentum conservation + parabolic CoM fitting to the root bone
    over the airborne window, and blends smoothly at the boundary frames.
    Returns report dict.
    """
    from . import reference

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    if T < 4:
        return {'skipped': 'too_short'}
    dt = float(np.median(np.diff(ts)))

    # Find root bone that carries root translation (prefer hips/pelvis if it has a 't' track, else first root with 't')
    roles_map = reference.roles(sk)
    t_bones = [bi for bi, tr in clip.tracks.items() if 't' in tr]
    root_i = roles_map.get('hips', None)
    if root_i not in t_bones:
        roots = [i for i, p in enumerate(sk.parents) if p < 0 and i in t_bones]
        root_i = roots[0] if roots else (t_bones[0] if t_bones else (root_i if root_i is not None else 0))

    i0 = int(np.searchsorted(ts, air_start_s, side='left'))
    i1 = int(np.searchsorted(ts, air_end_s, side='right'))
    i0 = max(0, min(i0, T - 3))
    i1 = max(i0 + 3, min(i1, T))

    n_bones = len(sk.names)

    def _bone_trs(fi, bi):
        tr = clip.tracks.get(bi, {})
        t = tr['t'][fi] if 't' in tr else sk.rest_t[bi]
        q = tr['r'][fi] if 'r' in tr else sk.rest_q[bi]
        s = tr['s'][fi] if 's' in tr else sk.rest_s[bi]
        return t, q, s

    # Extract root world T, Q over [i0, i1) and body-frame role positions for inertia tensor
    q_init = np.zeros((i1 - i0, 4), dtype=np.float64)
    tau_init = np.zeros((i1 - i0, 3), dtype=np.float64)
    parent_W = []
    role_pos_body = {r: np.zeros((i1 - i0, 3), dtype=np.float64) for r in roles_map}

    for k, fi in enumerate(range(i0, i1)):
        W = [None] * n_bones
        for bi in range(n_bones):
            t, q, s = _bone_trs(fi, bi)
            M = mx.trs(t, q, s)
            p = sk.parents[bi]
            W[bi] = M if p < 0 else (W[p] @ M)
        p_root = sk.parents[root_i]
        Wp = np.eye(4) if p_root < 0 else W[p_root]
        parent_W.append(Wp)
        R_root = W[root_i][:3, :3]
        t_root = W[root_i][:3, 3]
        q_init[k] = mx.m3_to_q(R_root)
        tau_init[k] = t_root
        R_inv = R_root.T
        for r, bi in roles_map.items():
            role_pos_body[r][k] = R_inv @ (W[bi][:3, 3] - t_root)

    c_body, I_body = compute_body_inertia(role_pos_body)
    q_star, tau_star, report = refine_airborne_trajectory(
        q_init, tau_init, c_body, I_body, dt=dt,
        gravity=gravity, known_gravity=known_gravity, lam_seg=lam_seg,
    )

    # Write refined root back into clip.tracks[root_i] in parent-local space
    tr_root = clip.tracks.setdefault(root_i, {})
    if 'r' not in tr_root:
        tr_root['r'] = np.broadcast_to(np.asarray(sk.rest_q[root_i], float), (T, 4)).copy()
    if 't' not in tr_root:
        tr_root['t'] = np.broadcast_to(np.asarray(sk.rest_t[root_i], float), (T, 3)).copy()
    for k, fi in enumerate(range(i0, i1)):
        Wp = parent_W[k]
        Rp = Wp[:3, :3]
        tp = Wp[:3, 3]
        q_loc = mx.m3_to_q(Rp.T @ mx.q_to_m3(q_star[k]))
        t_loc = Rp.T @ (tau_star[k] - tp)
        tr_root['r'][fi] = q_loc
        tr_root['t'][fi] = t_loc
    # Keep quaternion sign continuity across the whole track
    tr_root['r'] = unroll_quaternions(tr_root['r'])

    report['air_window_s'] = [round(float(ts[i0]), 3), round(float(ts[i1 - 1]), 3)]
    report['root_bone'] = sk.names[root_i]
    return report


def smooth_clip_limbs(clip, sk, passes=2, sigma=1.15, impact_guard_deg=10.0):
    """Apply multi-pass Gaussian log-space quaternion smoothing to non-root bone rotations.

    Pins the first and last frames so idle/gait boundaries stay exact, and leaves root
    translation/rotation untouched (preserving AMOR ballistic trajectory).
    When `impact_guard_deg > 0`, applies velocity-gated (bilateral) attenuation so fast
    kinetic slash/kick impacts keep their full whip while slow wind-up/recovery jitter is
    smoothed cleanly.
    """
    from . import reference

    T = len(clip.times)
    if T < 5 or passes <= 0 or sigma <= 0.0:
        return
    roles_map = reference.roles(sk)
    t_bones = {bi for bi, tr in clip.tracks.items() if 't' in tr}
    skip = set(t_bones)
    if 'hips' in roles_map:
        skip.add(roles_map['hips'])
    for i, p in enumerate(sk.parents):
        if p < 0:
            skip.add(i)

    rad = max(1, int(np.ceil(2.5 * sigma)))
    offsets = np.arange(-rad, rad + 1, dtype=np.int64)
    w = np.exp(-0.5 * (offsets / float(sigma)) ** 2)
    w /= np.sum(w)
    guard = float(impact_guard_deg) if impact_guard_deg else 0.0

    for bi, tr in clip.tracks.items():
        if bi in skip or 'r' not in tr:
            continue
        qs = unroll_quaternions(np.asarray(tr['r'], dtype=np.float64))
        for _ in range(int(passes)):
            # Compute per-frame angular step (deg) for impact-preserving velocity gate
            if guard > 0.0:
                dots = np.clip(np.abs(np.sum(qs[:-1] * qs[1:], axis=1)), 0.0, 1.0)
                step_deg = np.degrees(2.0 * np.arccos(dots))
            out = qs.copy()
            for t in range(1, T - 1):
                q0 = qs[t]
                q0_inv = np.array([-q0[0], -q0[1], -q0[2], q0[3]], dtype=np.float64)
                acc = np.zeros(3, dtype=np.float64)
                for off, wi in zip(offsets, w):
                    idx = int(np.clip(t + off, 0, T - 1))
                    dq = mx.q_mul(q0_inv, qs[idx])
                    if dq[3] < 0.0:
                        dq = -dq
                    acc += wi * mx.q_log(dq)
                if guard > 0.0:
                    spd = max(float(step_deg[t - 1]), float(step_deg[t]))
                    gate = float(np.exp(-((spd / guard) ** 2)))
                    acc *= gate
                out[t] = mx.norm(mx.q_mul(q0, mx.q_exp(acc)))
            qs = unroll_quaternions(out)
        tr['r'] = qs
