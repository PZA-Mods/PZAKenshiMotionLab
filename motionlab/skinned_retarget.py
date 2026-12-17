# PZA's Kenshi Motion Lab - Geometry-Aware Skinned Motion Retargeting with Spatially
# Adaptive Interaction Guidance (inspired by Choi et al., SIGGRAPH 2026). Pure numpy.
# Author: PZA. Licence: GPLv3 or later.
"""Spatially adaptive surface anchors & proximity-guided retargeting refinement.

Fixes proportion-driven arm/torso clipping and lost self-contacts when transferring
animations across different body shapes (human -> bulky Shek, thin Hiver, extreme sliders,
or Meshy creatures) in pure numpy:
  1. Bone-indexed surface anchor extraction from rest-pose skinned mesh (V_r, weights).
  2. Pairwise proximity representation (D_dist, tangent-frame D_dir, exponential W_dist
     with d_min=5% H, d_max=15% H per Choi et al. Eq. 4-6).
  3. Adaptive anchor repositioning + differentiable Soft Projection onto k-NN mesh vertices
     to ensure every interaction target is kinematically reachable on the target body.
  4. Clip-level interaction & clearance refinement via analytical 2-bone arm IK + temporal
     smoothing, eliminating limb-torso interpenetration while preserving self-contact.
"""
import numpy as np
from . import mathx as mx

# Default body-surface anchor roles (torso/head) and effector limb roles
BODY_ANCHOR_ROLES = ('hips', 'spine', 'chest', 'neck', 'head')
LIMB_EFFECTOR_ROLES = ('l_hand', 'r_hand', 'l_elbow', 'r_elbow')


def soft_project_to_mesh(points, verts, k=8, tau=0.02):
    """Differentiable Soft Projection (Choi et al. Sec. 3.2.2) of query points onto k-NN mesh vertices.

    points: (M, 3), verts: (N_V, 3). Returns projected points (M, 3) and nearest normals proxy.
    """
    pts = np.asarray(points, dtype=np.float64)
    V = np.asarray(verts, dtype=np.float64)
    if len(V) == 0 or len(pts) == 0:
        return pts.copy()
    kk = min(int(k), len(V))
    out = np.empty_like(pts)
    inv_tau = 1.0 / max(float(tau), 1e-6)
    for i, p in enumerate(pts):
        d2 = np.sum((V - p[None, :]) ** 2, axis=1)
        idx = np.argpartition(d2, kk - 1)[:kk] if kk < len(V) else np.arange(len(V))
        d2_k = d2[idx]
        # Numerically stable softmax(-d2 / tau)
        logits = -(d2_k - np.min(d2_k)) * inv_tau
        w = np.exp(np.clip(logits, -50.0, 0.0))
        w /= max(float(np.sum(w)), 1e-12)
        out[i] = w @ V[idx]
    return out


def extract_surface_anchors(verts, sk, roles_map, n_radial=8, bone_weights=None):
    """Extract canonical bone-indexed surface anchors A_r (N_A, 3), outward normals N_r (N_A, 3),
    tangent frames T_r (N_A, 3, 3), and bone indices for a rest-pose mesh + skeleton.

    Uses radial ray/sector sampling around each body/limb bone so corresponding anchor indices
    represent identical semantic regions across different topologies and body proportions.
    """
    V = np.asarray(verts, dtype=np.float64)
    n_bones = len(sk.names)
    # Rest-pose world bone positions
    W = [None] * n_bones
    for bi in range(n_bones):
        M = mx.trs(sk.rest_t[bi], sk.rest_q[bi], sk.rest_s[bi])
        p = sk.parents[bi]
        W[bi] = M if p < 0 else (W[p] @ M)
    bone_pos = np.array([W[bi][:3, 3] for bi in range(n_bones)], dtype=np.float64)

    # Compute character height H from mesh Y bounds
    y_min = float(np.min(V[:, 1])) if len(V) else 0.0
    y_max = float(np.max(V[:, 1])) if len(V) else 1.75
    height = max(y_max - y_min, 0.2)

    # Radial directions in horizontal XZ plane (0=front +Z, pi/2=left +X, pi=back -Z, ...)
    angles = np.linspace(0.0, 2.0 * np.pi, n_radial, endpoint=False)
    radial_dirs = np.column_stack([np.sin(angles), np.zeros(n_radial), np.cos(angles)])

    anchors = []
    normals = []
    tangents = []
    anchor_bones = []
    anchor_roles = []
    radii = {}

    for role in BODY_ANCHOR_ROLES:
        if role not in roles_map:
            continue
        bi = roles_map[role]
        origin = bone_pos[bi]
        # Tight per-role vertical slab so neck/head do not absorb shoulder/upper-chest vertices
        if role == 'neck':
            slab_h = 0.03 * height
            max_core = 0.08 * height
            cap_rad = 0.055 * height
        elif role == 'head':
            slab_h = 0.05 * height
            max_core = 0.11 * height
            cap_rad = 0.070 * height
        else:
            slab_h = 0.07 * height
            max_core = 0.26 * height
            cap_rad = 0.22 * height
        mask = np.abs(V[:, 1] - origin[1]) <= slab_h
        if np.sum(mask) < 6:
            # Widen slab if sparse
            order = np.argsort(np.abs(V[:, 1] - origin[1]))[:max(16, min(64, len(V)))]
            V_slab = V[order]
        else:
            V_slab = V[mask]

        rel = V_slab - origin[None, :]
        rel_xz = rel.copy()
        rel_xz[:, 1] = 0.0
        r_xz = np.linalg.norm(rel_xz, axis=1)
        role_r = []
        for d in radial_dirs:
            # Find vertices in this angular sector (cos > 0.7) and take outer surface envelope
            proj = rel_xz @ d
            cos_a = proj / np.maximum(r_xz, 1e-6)
            in_sec = cos_a > 0.72
            if np.any(in_sec):
                # 85th percentile radius avoids outlier vertices (e.g. outstretched arms in T-pose)
                sec_r = r_xz[in_sec]
                core = sec_r[sec_r < max_core]
                rad = float(np.percentile(core, 85)) if len(core) else float(np.percentile(sec_r, 50))
            else:
                rad = 0.045 * height if role == 'neck' else (0.06 * height if role == 'head' else 0.08 * height)
            rad = float(np.clip(rad, 0.03 * height, cap_rad))
            role_r.append(rad)
            pt = origin + d * rad
            # Soft-project onto mesh slab for tight surface conformance
            pt_proj = soft_project_to_mesh(pt[None, :], V_slab, k=6, tau=0.004)[0]
            # Keep radial distance at least rad so torso clearance is conservative
            v_out = pt_proj - origin
            v_out[1] = 0.0
            if np.linalg.norm(v_out) < rad * 0.85:
                pt_proj = pt
            n_out = mx.norm(d)
            up = np.array([0.0, 1.0, 0.0])
            bitan = mx.norm(np.cross(up, n_out))
            T_mat = np.column_stack([bitan, up, n_out])

            anchors.append(pt_proj)
            normals.append(n_out)
            tangents.append(T_mat)
            anchor_bones.append(bi)
            anchor_roles.append(role)
        radii[role] = float(np.mean(role_r))

    # Add limb effector anchors (1 per effector role)
    for role in LIMB_EFFECTOR_ROLES:
        if role not in roles_map:
            continue
        bi = roles_map[role]
        origin = bone_pos[bi]
        anchors.append(origin.copy())
        normals.append(np.array([0.0, 0.0, 1.0]))
        tangents.append(np.eye(3))
        anchor_bones.append(bi)
        anchor_roles.append(role)

    # Compute local offset in each anchor's parent bone frame for LBS / rigid deformation
    local_offsets = []
    local_normals = []
    for pt, nm, bi in zip(anchors, normals, anchor_bones):
        Rb = W[bi][:3, :3]
        tb = W[bi][:3, 3]
        local_offsets.append(Rb.T @ (pt - tb))
        local_normals.append(Rb.T @ nm)

    return {
        'anchors_rest': np.array(anchors, dtype=np.float64),
        'normals_rest': np.array(normals, dtype=np.float64),
        'tangents_rest': np.array(tangents, dtype=np.float64),
        'bone_indices': np.array(anchor_bones, dtype=np.int64),
        'roles': anchor_roles,
        'local_offsets': np.array(local_offsets, dtype=np.float64),
        'local_normals': np.array(local_normals, dtype=np.float64),
        'height': height,
        'body_radii': radii,
    }


def deform_anchors(anchor_data, W_bones):
    """Transform rest-pose anchors and normals into world space given bone world matrices W_bones (N_B, 4, 4)."""
    n_a = len(anchor_data['bone_indices'])
    A_d = np.empty((n_a, 3), dtype=np.float64)
    N_d = np.empty((n_a, 3), dtype=np.float64)
    T_d = np.empty((n_a, 3, 3), dtype=np.float64)
    up = np.array([0.0, 1.0, 0.0])
    for i in range(n_a):
        bi = int(anchor_data['bone_indices'][i])
        R = W_bones[bi][:3, :3]
        t = W_bones[bi][:3, 3]
        A_d[i] = R @ anchor_data['local_offsets'][i] + t
        n = mx.norm(R @ anchor_data['local_normals'][i])
        N_d[i] = n
        u = up if abs(float(np.dot(n, up))) < 0.95 else np.array([1.0, 0.0, 0.0])
        b = mx.norm(np.cross(u, n))
        T_d[i] = np.column_stack([b, np.cross(n, b), n])
    return A_d, N_d, T_d


def compute_proximity(A_d, T_d, height, alpha=3.0):
    """Choi et al. Eq. 4-6: pairwise distance D_dist, tangent-frame direction D_dir, and weight W_dist.

    d_min = 5% height, d_max = 15% height.
    """
    A = np.asarray(A_d, dtype=np.float64)
    diff = A[None, :, :] - A[:, None, :]  # (N_A, N_A, 3): j - i
    D_dist = np.linalg.norm(diff, axis=-1)
    d_min = 0.05 * float(height)
    d_max = 0.15 * float(height)
    denom = max(d_max - d_min, 1e-6)
    W_dist = np.exp(-float(alpha) * np.maximum(D_dist - d_min, 0.0) / denom)
    np.fill_diagonal(W_dist, 0.0)

    # Tangent-frame relative directions D_dir[i, j] = T_d[i]^T (A[j] - A[i])
    N_A = len(A)
    D_dir = np.empty((N_A, N_A, 3), dtype=np.float64)
    for i in range(N_A):
        D_dir[i] = diff[i] @ T_d[i]
    return D_dist, D_dir, W_dist


def adapt_target_anchors(src_anchors_d, tgt_anchor_data, tgt_verts, shoulder_pos, arm_reach,
                         body_count, max_slide_ratio=0.35):
    """Spatially Adaptive Anchor Repositioning + Soft Projection (Choi et al. Sec. 3.2).

    Slides any target body anchor that is kinematically unreachable from the target shoulder
    toward the reachable sphere of radius 0.95 * arm_reach, then soft-projects it back onto
    the target rest mesh V_r so it stays strictly on the character's surface.
    Returns adapted rest-pose anchors (N_A, 3) and displacement metrics.
    """
    A_tgt = tgt_anchor_data['anchors_rest'].copy()
    max_reach = 0.95 * float(arm_reach)
    max_slide = float(max_slide_ratio) * float(tgt_anchor_data['height'])
    sh = np.asarray(shoulder_pos, dtype=np.float64)

    moved = 0
    shifts = []
    for i in range(min(body_count, len(A_tgt))):
        v = A_tgt[i] - sh
        dist = float(np.linalg.norm(v))
        if dist > max_reach and dist > 1e-6:
            # Pull toward reachable sphere, capped by max_slide so semantic region is preserved
            pull = min(dist - max_reach, max_slide)
            A_tgt[i] = A_tgt[i] - (v / dist) * pull
            moved += 1
            shifts.append(pull)

    if moved > 0 and len(tgt_verts) > 0:
        A_tgt[:body_count] = soft_project_to_mesh(A_tgt[:body_count], tgt_verts, k=8, tau=0.005)

    return A_tgt, {
        'anchors_adapted': moved,
        'max_shift_m': round(float(max(shifts)) if shifts else 0.0, 4),
    }


def _solve_2bone_ik_world(p_sh, p_el, p_ha, target_ha, torso_center=None):
    """Compute minimal world-space delta rotations (R_sh_delta, R_el_delta) moving p_ha to target_ha
    while preserving upper-arm and forearm bone lengths and keeping elbow bent away from torso."""
    u = p_el - p_sh
    v = p_ha - p_el
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu < 1e-5 or lv < 1e-5:
        return np.eye(3), np.eye(3)

    d_vec = target_ha - p_sh
    d = float(np.linalg.norm(d_vec))
    d_clamped = float(np.clip(d, abs(lu - lv) + 1e-4, (lu + lv) * 0.999))
    d_dir = d_vec / max(d, 1e-9)

    # Prefer bending elbow away from torso_center when provided
    if torso_center is not None:
        out_hint = (p_sh + 0.5 * d_vec) - np.asarray(torso_center, dtype=np.float64)
        out_hint[1] = 0.0
        if float(np.linalg.norm(out_hint)) < 1e-5:
            out_hint = p_sh - np.asarray(torso_center, dtype=np.float64)
        bend_dir = out_hint - d_dir * float(np.dot(out_hint, d_dir))
        if float(np.linalg.norm(bend_dir)) < 1e-5:
            bend_dir = np.cross(d_dir, [0.0, 1.0, 0.0])
        bend_dir = mx.norm(bend_dir)
    else:
        plane_n = np.cross(u, v)
        if float(np.linalg.norm(plane_n)) < 1e-5:
            plane_n = np.cross(d_dir, [0.0, 1.0, 0.0])
            if float(np.linalg.norm(plane_n)) < 1e-5:
                plane_n = np.cross(d_dir, [1.0, 0.0, 0.0])
        plane_n = mx.norm(plane_n)
        bend_dir = mx.norm(np.cross(plane_n, d_dir))
        if float(np.dot(bend_dir, p_el - p_sh)) < 0.0:
            bend_dir = -bend_dir

    # Law of cosines for shoulder angle alpha
    cos_a = float(np.clip((lu * lu + d_clamped * d_clamped - lv * lv) / (2.0 * lu * d_clamped), -1.0, 1.0))
    sin_a = float(np.sqrt(max(0.0, 1.0 - cos_a * cos_a)))
    new_u = lu * (cos_a * d_dir + sin_a * bend_dir)
    new_el = p_sh + new_u
    new_v = (p_sh + d_clamped * d_dir) - new_el

    q_sh = mx.q_between(u, new_u)
    R_sh = mx.q_to_m3(q_sh)
    v_after_sh = R_sh @ v
    q_el = mx.q_between(v_after_sh, new_v)
    R_el = mx.q_to_m3(q_el)
    return R_sh, R_el


def refine_clip_skinned_clearance(clip, model, clearance_m=0.035, smooth_sigma=1.5):
    """Geometry-aware skinned clearance & self-contact refinement on a target Model + Clip.

    Measures torso/head surface envelopes directly from `model.verts` (adapting automatically
    to bulky Shek, thin Hivers, extreme body sliders, etc.), detects hand/elbow interpenetration
    with the deformed torso/head surface anchors, computes temporally smooth push-out targets,
    and updates shoulder + elbow rotations via 2-bone analytical IK.
    Returns report dict with penetration counts and depths before/after.
    """
    from . import reference

    sk = model.skeleton
    roles_map = reference.roles(sk)
    if not roles_map:
        return {'skipped': 'no_roles'}

    anchor_data = extract_surface_anchors(model.verts, sk, roles_map, n_radial=8)
    body_indices = [i for i, r in enumerate(anchor_data['roles']) if r in BODY_ANCHOR_ROLES]
    if not body_indices:
        return {'skipped': 'no_body_anchors'}

    ts = np.asarray(clip.times, dtype=np.float64)
    T = len(ts)
    n_bones = len(sk.names)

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

    def _spine_axis(W):
        """Unit vector along the character's current deformed spine (handles crouches, rolls & flips)."""
        hi = roles_map.get('hips')
        ch = roles_map.get('chest', roles_map.get('spine'))
        if hi is not None and ch is not None:
            v = W[ch][:3, 3] - W[hi][:3, 3]
            n = float(np.linalg.norm(v))
            if n > 1e-4:
                return v / n
        return np.array([0.0, 1.0, 0.0], dtype=np.float64)

    def _measure_penetration(W, pt, sh_pos=None):
        """Signed penetration depth > 0 if pt is inside any torso/head bone cylinder envelope
        oriented along the character's deformed spine axis (so flips & crouches work cleanly)."""
        max_pen = 0.0
        best_push = np.zeros(3)
        sp_ax = _spine_axis(W)
        for role in BODY_ANCHOR_ROLES:
            if role not in roles_map:
                continue
            bi = roles_map[role]
            center = W[bi][:3, 3]
            rel = pt - center
            axial = float(np.dot(rel, sp_ax))
            # Tight per-role axial half-height so the chest cylinder does not extend into neck/face
            # and self-contact gestures (neck slap, smoking, saluting) can reach skin surface.
            ax_lim = (0.04 * anchor_data['height'] if role == 'neck'
                      else (0.065 * anchor_data['height'] if role == 'head'
                            else 0.09 * anchor_data['height']))
            if abs(axial) > ax_lim:
                continue
            role_clear = 0.0 if role in ('neck', 'head') else float(clearance_m)
            rad = anchor_data['body_radii'].get(role, 0.12) + role_clear
            rel_rad = rel - axial * sp_ax
            dist_rad = float(np.linalg.norm(rel_rad))
            if dist_rad < rad:
                pen = rad - dist_rad
                if pen > max_pen:
                    max_pen = pen
                    sh_rad = ((sh_pos - center) - float(np.dot(sh_pos - center, sp_ax)) * sp_ax) if sh_pos is not None else None
                    if dist_rad < 0.35 * rad or (sh_rad is not None and float(np.dot(rel_rad, sh_rad)) < 0.0):
                        if sh_rad is not None and float(np.linalg.norm(sh_rad)) > 1e-5:
                            out_dir = mx.norm(sh_rad)
                        else:
                            out_dir = mx.norm(np.array([0.0, 0.0, 1.0]) - float(sp_ax[2]) * sp_ax)
                        best_push = (center + axial * sp_ax + out_dir * (rad + 0.01)) - pt
                    else:
                        out_dir = rel_rad / dist_rad
                        best_push = out_dir * (pen + 0.005)
        return max_pen, best_push

    arm_chains = [
        ('l', roles_map.get('l_shoulder'), roles_map.get('l_elbow'), roles_map.get('l_hand')),
        ('r', roles_map.get('r_shoulder'), roles_map.get('r_elbow'), roles_map.get('r_hand')),
    ]
    arm_chains = [(sd, sh, el, ha) for (sd, sh, el, ha) in arm_chains if None not in (sh, el, ha)]

    # Pass 1: measure penetrations and raw push-out offsets per frame
    pen_before = 0
    max_pen_before = 0.0
    pushes = {sd: np.zeros((T, 3), dtype=np.float64) for (sd, _, _, _) in arm_chains}

    for fi in range(T):
        W = _fk(fi)
        for sd, sh, el, ha in arm_chains:
            p_sh = W[sh][:3, 3]
            p_ha = W[ha][:3, 3]
            p_el = W[el][:3, 3]
            pen_h, push_h = _measure_penetration(W, p_ha, p_sh)
            pen_e, push_e = _measure_penetration(W, p_el, p_sh)
            pen = max(pen_h, pen_e)
            if pen > 1e-4:
                pen_before += 1
                max_pen_before = max(max_pen_before, pen)
                pushes[sd][fi] = push_h if pen_h >= pen_e else push_e

    # Temporal Gaussian smoothing of push vectors to avoid pops
    if smooth_sigma > 0.0 and T >= 3:
        rad_k = max(1, int(round(2.5 * smooth_sigma)))
        kx = np.arange(-rad_k, rad_k + 1, dtype=np.float64)
        kern = np.exp(-0.5 * (kx / smooth_sigma) ** 2)
        kern /= np.sum(kern)
        for sd in pushes:
            for c in range(3):
                sm = np.convolve(np.pad(pushes[sd][:, c], rad_k, mode='edge'), kern, mode='valid')
                # Keep at least the raw push magnitude where penetration actually occurs
                raw = pushes[sd][:, c]
                pushes[sd][:, c] = np.where(np.abs(raw) > np.abs(sm), raw, sm)

    # Pass 2: apply 2-bone analytical IK (with elbow swivel clearance check)
    for sd, sh, el, ha in arm_chains:
        for bi in (sh, el):
            tr = clip.tracks.setdefault(bi, {})
            if 'r' not in tr:
                tr['r'] = np.broadcast_to(np.asarray(sk.rest_q[bi], float), (T, 4)).copy()

    for _it in range(2):
        for fi in range(T):
            W = _fk(fi)
            for sd, sh, el, ha in arm_chains:
                p_sh = W[sh][:3, 3]
                p_el = W[el][:3, 3]
                p_ha = W[ha][:3, 3]
                if _it == 0:
                    push = pushes[sd][fi]
                else:
                    pen_h, push_h = _measure_penetration(W, p_ha, p_sh)
                    pen_e, push_e = _measure_penetration(W, p_el, p_sh)
                    push = push_h if pen_h >= pen_e else push_e * 1.4
                if float(np.linalg.norm(push)) < 1e-4:
                    continue
                old_pen = max(_measure_penetration(W, p_ha, p_sh)[0], _measure_penetration(W, p_el, p_sh)[0])
                old_q_sh = clip.tracks[sh]['r'][fi].copy()
                old_q_el = clip.tracks[el]['r'][fi].copy()

                chest_bi = roles_map.get('chest', roles_map.get('spine', roles_map.get('hips')))
                torso_c = W[chest_bi][:3, 3] if chest_bi is not None else np.zeros(3)
                tgt_ha = p_ha + push
                pen_t, push_t = _measure_penetration(W, tgt_ha, p_sh)
                if pen_t > 1e-4:
                    tgt_ha = tgt_ha + push_t
                R_sh_d, R_el_d = _solve_2bone_ik_world(p_sh, p_el, p_ha, tgt_ha, torso_center=torso_c)

                p_sh_par = sk.parents[sh]
                R_par_sh = np.eye(3) if p_sh_par < 0 else W[p_sh_par][:3, :3]
                R_sh_new_w = R_sh_d @ W[sh][:3, :3]
                clip.tracks[sh]['r'][fi] = mx.m3_to_q(R_par_sh.T @ R_sh_new_w)

                R_el_new_w = R_el_d @ (R_sh_d @ W[el][:3, :3])
                q_el_loc = mx.m3_to_q(R_sh_new_w.T @ R_el_new_w)
                # Strip any axial twist from 1-DOF elbow hinge (Kenshi elbows have 0 deg twist)
                from . import anatomy_critic as _ac
                fa_ax = mx.norm(sk.rest_t[ha]) if np.linalg.norm(sk.rest_t[ha]) > 1e-4 else np.array([1.0, 0.0, 0.0])
                dq_el = mx.q_mul(mx.q_conj(sk.rest_q[el]), q_el_loc)
                qs_el, _, _, _ = _ac.swing_twist_decompose(dq_el, fa_ax)
                clip.tracks[el]['r'][fi] = mx.q_mul(sk.rest_q[el], qs_el)

                # Rollback guard: never accept a clearance step that worsens penetration
                W_chk = _fk(fi)
                new_pen = max(_measure_penetration(W_chk, W_chk[ha][:3, 3], W_chk[sh][:3, 3])[0],
                              _measure_penetration(W_chk, W_chk[el][:3, 3], W_chk[sh][:3, 3])[0])
                if new_pen > old_pen + 1e-4:
                    clip.tracks[sh]['r'][fi] = old_q_sh
                    clip.tracks[el]['r'][fi] = old_q_el

    # Pass 3: re-measure penetration after refinement
    pen_after = 0
    max_pen_after = 0.0
    for fi in range(T):
        W = _fk(fi)
        for sd, sh, el, ha in arm_chains:
            pen_h, _ = _measure_penetration(W, W[ha][:3, 3])
            pen_e, _ = _measure_penetration(W, W[el][:3, 3])
            pen = max(pen_h, pen_e)
            if pen > 1e-4:
                pen_after += 1
                max_pen_after = max(max_pen_after, pen)

    return {
        'height_m': round(anchor_data['height'], 3),
        'body_radii': {k: round(v, 3) for k, v in anchor_data['body_radii'].items()},
        'anchors_total': len(anchor_data['anchors_rest']),
        'pen_frames_before': pen_before,
        'pen_frames_after': pen_after,
        'max_pen_before_m': round(max_pen_before, 4),
        'max_pen_after_m': round(max_pen_after, 4),
    }
