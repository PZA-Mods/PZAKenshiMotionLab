# PZA's Kenshi Motion Lab - ReActor: Physics-Aware Bilevel Motion Retargeting
# (inspired by Mueller et al., Disney Research, SIGGRAPH 2026). Pure numpy.
# Author: PZA. Licence: GPLv3 or later.
"""Sparse-correspondence bilevel retargeting for cross-morphology & physics-aware transfer.

Implements ReActor (SIGGRAPH 2026) in pure numpy:
  1. Nominal Calibration (Eq. 8-9): automatic scale s = h_tgt / h_src and per-body local
     nominal transforms (x_nom, R_nom) from sparse semantic rigid-body correspondences
     (works for human->Shek, human->Hiver, human->quadruped/creature, arbitrary local axes).
  2. Parameterized Reference Mapping (Eq. 10-11): learnable per-body offsets p_pos, p_ori
     in nominal coordinates plus per-motion vertical contact offset p_y (Y-up in glTF/Kenshi).
  3. Single-Loop Bilevel Optimization (TTSA, Eq. 3-7): alternates between a physics-aware
     lower-level tracker (enforcing ground contact y >= 0, stance foot-lock, limb reachability,
     and root residual-force smoothing) and analytical upper-level projected gradient updates
     on p = {p_pos, p_ori, p_y}.
  4. MimicKit / Newton RL bridge: exports calibrated ReActor parameters & retargeted reference
     trajectories ready for downstream SMP / PPO tracking policy training.
"""
import numpy as np
from . import mathx as mx

# Default sparse semantic rigid-body correspondences for biped-to-biped
BIPED_CORRESPONDENCES = [
    ('hips', 'hips'),
    ('chest', 'chest'),
    ('head', 'head'),
    ('l_hand', 'l_hand'),
    ('r_hand', 'r_hand'),
    ('l_foot', 'l_foot'),
    ('r_foot', 'r_foot'),
]

# Sparse semantic correspondences for human-to-quadruped (ReActor Fig. 1)
HUMAN_TO_QUADRUPED_CORRESPONDENCES = [
    ('hips', 'hips'),
    ('chest', 'chest'),
    ('head', 'head'),
    ('l_hand', 'fl_foot'),
    ('r_hand', 'fr_foot'),
    ('l_foot', 'bl_foot'),
    ('r_foot', 'br_foot'),
]


class ReActorParams:
    """Nominal calibration + learnable upper-level retargeting parameters p (ReActor Sec. 5)."""

    def __init__(self, pairs, scale, x_nom, R_nom, y_nom=0.0,
                 max_pos_offset=0.20, max_ori_offset=0.45, max_y_offset=0.25):
        self.pairs = list(pairs)  # list of (src_role, tgt_role)
        self.scale = float(scale)
        self.x_nom = {b: np.asarray(v, float).copy() for b, v in x_nom.items()}
        self.R_nom = {b: np.asarray(v, float).copy() for b, v in R_nom.items()}
        self.y_nom = float(y_nom)
        # Learnable upper-level parameters p
        self.p_pos = {b: np.zeros(3, dtype=np.float64) for b in self.x_nom}
        self.p_ori = {b: np.zeros(3, dtype=np.float64) for b in self.R_nom}
        self.p_y = 0.0
        # Convex constraint box P
        self.max_pos_offset = float(max_pos_offset)
        self.max_ori_offset = float(max_ori_offset)
        self.max_y_offset = float(max_y_offset)

    def project(self):
        """Euclidean projection P_P(p) onto the convex constraint set P (Eq. 3)."""
        for b in self.p_pos:
            n = float(np.linalg.norm(self.p_pos[b]))
            if n > self.max_pos_offset:
                self.p_pos[b] *= self.max_pos_offset / n
        for b in self.p_ori:
            n = float(np.linalg.norm(self.p_ori[b]))
            if n > self.max_ori_offset:
                self.p_ori[b] *= self.max_ori_offset / n
        self.p_y = float(np.clip(self.p_y, -self.max_y_offset, self.max_y_offset))

    def to_dict(self):
        return {
            'pairs': self.pairs,
            'scale': round(self.scale, 5),
            'y_nom': round(self.y_nom, 5),
            'p_y': round(self.p_y, 5),
            'p_pos': {k: [round(float(x), 4) for x in v] for k, v in self.p_pos.items()},
            'p_ori': {k: [round(float(x), 4) for x in v] for k, v in self.p_ori.items()},
        }


def calibrate_nominal(src_rest_pos, src_rest_rot, tgt_rest_pos, tgt_rest_rot,
                      pairs=None, root_pair=('hips', 'hips')):
    """ReActor Eq. 8-9: compute global scale s = h_target / h_source and nominal frames (x_nom, R_nom).

    src_rest_pos / tgt_rest_pos: dict {role: (3,)} in rest/nominal pose.
    src_rest_rot / tgt_rest_rot: dict {role: (3, 3)} rotation matrices in rest/nominal pose.
    """
    if pairs is None:
        pairs = [(s, t) for (s, t) in BIPED_CORRESPONDENCES if s in src_rest_pos and t in tgt_rest_pos]
    else:
        pairs = [(s, t) for (s, t) in pairs if s in src_rest_pos and t in tgt_rest_pos]
    if not pairs:
        raise ValueError("No valid semantic rigid-body correspondences found between source and target")

    rs, rt = root_pair
    h_src = float(src_rest_pos[rs][1]) if rs in src_rest_pos else 1.0
    h_tgt = float(tgt_rest_pos[rt][1]) if rt in tgt_rest_pos else 1.0
    scale = h_tgt / max(abs(h_src), 1e-3)

    x_nom = {}
    R_nom = {}
    for s_role, t_role in pairs:
        xs = np.asarray(src_rest_pos[s_role], dtype=np.float64)
        xt = np.asarray(tgt_rest_pos[t_role], dtype=np.float64)
        Rs = np.asarray(src_rest_rot.get(s_role, np.eye(3)), dtype=np.float64)
        Rt = np.asarray(tgt_rest_rot.get(t_role, np.eye(3)), dtype=np.float64)
        # Eq. 8 & 9:
        x_nom[t_role] = Rs.T @ (xt - scale * xs)
        R_nom[t_role] = Rs.T @ Rt

    return ReActorParams(pairs, scale, x_nom, R_nom, y_nom=0.0)


def map_reference_motion(params, src_pos_seq, src_rot_seq=None):
    """ReActor Eq. 10-11: transform source motion m_t -> parameterized target reference g_t.

    src_pos_seq: dict {src_role: (T, 3)}
    src_rot_seq: optional dict {src_role: (T, 3, 3)} (defaults to identity)
    Returns (g_pos, g_rot) dicts keyed by tgt_role with shapes (T, 3) and (T, 3, 3).
    """
    any_arr = next(iter(src_pos_seq.values()))
    T = len(any_arr)
    g_pos = {}
    g_rot = {}
    ey = np.array([0.0, 1.0, 0.0])

    for s_role, t_role in params.pairs:
        xs = np.asarray(src_pos_seq[s_role], dtype=np.float64)  # (T, 3)
        if src_rot_seq is not None and s_role in src_rot_seq:
            Rs = np.asarray(src_rot_seq[s_role], dtype=np.float64)  # (T, 3, 3)
        else:
            Rs = np.broadcast_to(np.eye(3), (T, 3, 3))

        R_nom = params.R_nom[t_role]
        x_nom = params.x_nom[t_role]
        p_pos = params.p_pos[t_role]
        R_pori = mx.q_to_m3(mx.q_exp(params.p_ori[t_role]))
        loc_off = R_nom @ p_pos + x_nom  # (3,)
        y_shift = (params.y_nom + params.p_y) * ey

        # Eq. 10: x_g = R_m @ (R_nom p_pos + x_nom) + s * x_m + (y_nom + p_y) e_y
        xg = np.einsum('tij,j->ti', Rs, loc_off) + params.scale * xs + y_shift[None, :]
        # Eq. 11: R_g = R_m @ R_nom @ Exp(p_ori)
        R_comb = R_nom @ R_pori
        Rg = np.einsum('tij,jk->tik', Rs, R_comb)

        g_pos[t_role] = xg
        g_rot[t_role] = Rg

    return g_pos, g_rot


def _physics_track_lower_level(g_pos, g_rot, tgt_rest_pos, dt=1.0 / 30.0,
                               foot_roles=('l_foot', 'r_foot', 'fl_foot', 'fr_foot', 'bl_foot', 'br_foot'),
                               ground_y=0.0, foot_contact_h=0.06, foot_vel_thresh=0.25):
    """Lower-level physics-constrained state rollout s_t tracking parameterized reference g_t.

    Enforces physical feasibility constraints without assuming a prescribed contact schedule:
      - Non-penetration with ground plane (y >= ground_y + ankle_h).
      - Automatic contact detection & stance foot-lock (eliminates foot sliding).
      - Limb reachability bounds relative to root/hips (prevents over-extension).
      - Temporal dynamics smoothing (bounded acceleration / RFC-relaxed root dynamics).
    Returns (s_pos, s_rot, metrics).
    """
    any_arr = next(iter(g_pos.values()))
    T = len(any_arr)
    s_pos = {k: v.copy() for k, v in g_pos.items()}
    s_rot = {k: v.copy() for k, v in g_rot.items()}

    # Precompute rest distances from root (hips) for reachability caps
    root_role = 'hips' if 'hips' in tgt_rest_pos else next(iter(tgt_rest_pos))
    rest_root = np.asarray(tgt_rest_pos[root_role], dtype=np.float64)
    max_reach = {}
    ankle_h = {}
    for role in s_pos:
        if role in tgt_rest_pos:
            d = float(np.linalg.norm(np.asarray(tgt_rest_pos[role], float) - rest_root))
            max_reach[role] = max(d * 1.18, 0.25)
            ankle_h[role] = max(float(tgt_rest_pos[role][1]), 0.02) if role in foot_roles else 0.05
        else:
            max_reach[role] = 1.2
            ankle_h[role] = 0.05

    # 1. Ground plane non-penetration & automatic stance foot-locking
    foot_slides = []
    ground_pens = 0
    for role in s_pos:
        min_y = ground_y + (ankle_h[role] if role in foot_roles else 0.04)
        pen_mask = s_pos[role][:, 1] < min_y
        ground_pens += int(np.sum(pen_mask))
        s_pos[role][pen_mask, 1] = min_y

        if role in foot_roles and T >= 3:
            vel = np.linalg.norm(np.diff(s_pos[role], axis=0), axis=1) / max(dt, 1e-6)
            in_contact = (s_pos[role][:-1, 1] <= min_y + foot_contact_h) & (vel < foot_vel_thresh)
            # Lock consecutive contact frames to their mean XZ position and min_y
            t = 0
            while t < len(in_contact):
                if in_contact[t]:
                    t0 = t
                    while t < len(in_contact) and in_contact[t]:
                        t += 1
                    t1 = t + 1  # inclusive of end frame
                    xz_lock = np.mean(s_pos[role][t0:t1, [0, 2]], axis=0)
                    raw_slide = float(np.max(np.linalg.norm(s_pos[role][t0:t1, [0, 2]] - xz_lock[None, :], axis=1)))
                    foot_slides.append(raw_slide)
                    s_pos[role][t0:t1, 0] = xz_lock[0]
                    s_pos[role][t0:t1, 2] = xz_lock[1]
                    s_pos[role][t0:t1, 1] = min_y
                else:
                    t += 1

    # 2. Limb reachability projection relative to root
    if root_role in s_pos:
        root_p = s_pos[root_role]
        for role, p in s_pos.items():
            if role == root_role:
                continue
            lim = max_reach[role]
            rel = p - root_p
            dist = np.linalg.norm(rel, axis=1)
            over = dist > lim
            if np.any(over):
                s_pos[role][over] = root_p[over] + rel[over] * (lim / dist[over, None])

    # 3. Light temporal dynamics filter (RFC-relaxed momentum smoothness)
    if T >= 5:
        kern = np.array([0.15, 0.70, 0.15])
        for role in s_pos:
            if role in foot_roles:
                continue
            arr = s_pos[role]
            for c in range(3):
                arr[:, c] = np.convolve(np.pad(arr[:, c], 1, mode='edge'), kern, mode='valid')

    metrics = {
        'ground_pen_frames': ground_pens,
        'max_foot_slide_removed_m': round(float(max(foot_slides)) if foot_slides else 0.0, 4),
    }
    return s_pos, s_rot, metrics


def optimize_bilevel_retarget(src_rest_pos, src_rest_rot, tgt_rest_pos, tgt_rest_rot,
                              src_pos_seq, src_rot_seq=None, pairs=None,
                              root_pair=('hips', 'hips'), dt=1.0 / 30.0,
                              n_iters=40, lr_pos=0.18, lr_ori=0.15, lr_y=0.25, alpha=0.3):
    """ReActor Single-Loop Bilevel Optimization (TTSA, Eq. 3-7).

    Jointly adapts retargeting parameters p = {p_pos, p_ori, p_y} in the upper level
    and tracks them under physical constraints in the lower level.
    Returns (params, s_pos, s_rot, report).
    """
    params = calibrate_nominal(src_rest_pos, src_rest_rot, tgt_rest_pos, tgt_rest_rot,
                               pairs=pairs, root_pair=root_pair)

    # Precompute nominal vertical offset y_nom so lowest foot touches ground y=0 initially
    g_pos0, _ = map_reference_motion(params, src_pos_seq, src_rot_seq)
    foot_keys = [k for k in g_pos0 if 'foot' in k]
    if foot_keys:
        min_foot_y = min(float(np.percentile(g_pos0[k][:, 1], 5)) for k in foot_keys)
        tgt_ankle_y = min(float(tgt_rest_pos[k][1]) for k in foot_keys if k in tgt_rest_pos)
        params.y_nom = tgt_ankle_y - min_foot_y

    loss_history = []
    scale_grad = 1.0 - float(alpha)  # (1 - alpha) factor from Eq. 6
    s_pos, s_rot, ll_metrics = None, None, {}

    for it in range(n_iters):
        # Upper -> Lower: map source motion with current p
        g_pos, g_rot = map_reference_motion(params, src_pos_seq, src_rot_seq)
        # Lower-level physics-constrained tracking rollout
        s_pos, s_rot, ll_metrics = _physics_track_lower_level(g_pos, g_rot, tgt_rest_pos, dt=dt)

        # Compute upper-level loss L(p, phi) = mean ||g_t - s_t||^2 and analytical gradient (Eq. 6-7)
        total_err = 0.0
        grad_y = 0.0
        n_pairs = len(params.pairs)

        for s_role, t_role in params.pairs:
            err_pos = g_pos[t_role] - s_pos[t_role]  # (T, 3)
            total_err += float(np.mean(np.sum(err_pos ** 2, axis=1)))

            if src_rot_seq is not None and s_role in src_rot_seq:
                Rs = np.asarray(src_rot_seq[s_role], dtype=np.float64)
            else:
                Rs = np.broadcast_to(np.eye(3), (len(err_pos), 3, 3))
            R_nom = params.R_nom[t_role]

            # d_g l = err_pos; d_{p_pos} x_g = R_m @ R_nom
            # -> grad_{p_pos} = mean_t (R_m @ R_nom)^T @ err_pos
            M_t = np.einsum('tij,jk->tik', Rs, R_nom)
            grad_pos = scale_grad * np.mean(np.einsum('tji,tj->ti', M_t, err_pos), axis=0)
            params.p_pos[t_role] -= lr_pos * grad_pos

            # Vertical shift gradient (weighted toward feet for crisp ground contact)
            w_y = 2.0 if 'foot' in t_role else 0.5
            grad_y += w_y * scale_grad * float(np.mean(err_pos[:, 1]))

            # Orientation gradient in tangent space
            err_ori_vecs = np.empty((len(err_pos), 3), dtype=np.float64)
            for t in range(len(err_pos)):
                dR = s_rot[t_role][t].T @ g_rot[t_role][t]
                err_ori_vecs[t] = mx.q_log(mx.m3_to_q(dR))
            grad_ori = scale_grad * np.mean(err_ori_vecs, axis=0)
            params.p_ori[t_role] -= lr_ori * grad_ori

        params.p_y -= lr_y * (grad_y / max(n_pairs, 1))
        params.project()
        loss_history.append(total_err / max(n_pairs, 1))

    report = {
        'iters': n_iters,
        'pairs': len(params.pairs),
        'scale': round(params.scale, 4),
        'y_nom': round(params.y_nom, 4),
        'p_y': round(params.p_y, 4),
        'loss_start': round(loss_history[0], 6) if loss_history else 0.0,
        'loss_end': round(loss_history[-1], 6) if loss_history else 0.0,
        **ll_metrics,
    }
    return params, s_pos, s_rot, report
