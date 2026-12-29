# PZA's Kenshi Motion Lab - drive a body from a REFERENCE CLIP's own curves (retargeting).
#
# A reference .glb (a skeleton-only clip, e.g. a Mixamo download converted by tools/fbx_to_glb.py with your own
# account) is read frame by frame into body curves that do not depend on its bone set or size:
#   pelvis path (relative to its standing height), the turn of the pelvis, chest and head (against its rest pose),
#   each foot's place and turn, each hand's place relative to its shoulder (in arm lengths), and which way the
#   knees and elbows point.
# Those curves then drive OUR body's own skeleton through the same driver as every other clip (leg / arm solvers,
# spine spread, the floor / knee / hand rules), scaled to our body. Nothing of the reference is stored by this
# code: run it on files you are allowed to use, and keep what it makes where their licence allows.
# Author: PZA. GPLv3.
import numpy as np
from . import mathx as mx
from .motion import ClipDef
from .reference import load_reference, roles

UP = np.array([0.0, 1.0, 0.0])


def _frame(x, y):
    """Rotation matrix whose X axis is x and Y axis is y (y made perpendicular)."""
    x = mx.norm(np.asarray(x, float)); y = np.asarray(y, float) - x * float(np.dot(x, y)); y = mx.norm(y)
    z = np.cross(x, y)
    return np.stack([x, y, z], axis=1)


def _foot_frame(side, toe):
    """A foot's frame: Y runs from ankle to toe EXACTLY, X is the pelvis's sideways axis made square to it.
    (The other way round, with the pelvis axis kept and the toe line squared to it, drops the foot's turn: every
    foot then points straight ahead of the pelvis while the knee still points where the source's knee did.)
    When the toe line runs along the pelvis's sideways axis the frame leans on the up axis instead."""
    y = mx.norm(np.asarray(toe, float)); x = np.asarray(side, float) - y * float(np.dot(side, y))
    if np.linalg.norm(x) < 0.2: x = np.cross(y, UP) if abs(float(np.dot(y, UP))) < 0.9 else np.cross(y, np.array([0.0, 0.0, 1.0]))
    x = mx.norm(x)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def _q(Rm):
    return mx.norm(mx.m3_to_q(Rm))


def _hint(a, b, c):
    """Which way the middle joint b points away from the line a-c (unit), or None when the limb is straight."""
    d = mx.norm(c - a); v = (b - a) - d * float(np.dot(b - a, d)); n = np.linalg.norm(v)
    return v / n if n > 1e-4 else None


def _ortho_rot(M):
    """Extract orthonormal 3x3 rotation matrix from a 4x4 transform."""
    R = np.asarray(M[:3, :3], dtype=float)
    n = np.linalg.norm(R, axis=0)
    n = np.where(n > 1e-9, n, 1.0)
    R = R / n
    U, _, Vt = np.linalg.svd(R)
    Q = U @ Vt
    if np.linalg.det(Q) < 0:
        U[:, -1] *= -1
        Q = U @ Vt
    return Q


def extract(path, fps=30, clip=None, upright=False):
    """Body curves of a reference clip, sampled at fps. Facing is turned to +Z, distances are relative to its
    standing pelvis height (H) or arm length. clip: the clip's name in a file holding many. upright: the whole pose is
    turned so the pelvis stands upright on average (a prone swim or glide becomes the same limb motion standing; for a
    game that leans the body itself, as a flight's pitch does), with the pelvis at standing height."""
    sk, clip, length = load_reference(path, clip)
    if not (np.isfinite(length) and 0 < length <= 600): raise ValueError('reference clip length %r s is not usable' % length)
    R = roles(sk)
    need = ('hips', 'spine', 'chest', 'neck', 'head', 'l_thigh', 'l_knee', 'l_foot', 'l_toe', 'r_thigh', 'r_knee',
            'r_foot', 'r_toe', 'l_shoulder', 'l_elbow', 'l_hand', 'r_shoulder', 'r_elbow', 'r_hand')
    miss = [n for n in need if n not in R]
    if miss: raise ValueError('reference has no bone for: %s' % ', '.join(miss))
    from .bake import sample_read_clip
    Wr = sk.world_rest()
    P = lambda W, r: W[R[r]][:3, 3]
    # facing at rest -> +Z
    fwd = mx.norm(np.cross(P(Wr, 'l_thigh') - P(Wr, 'r_thigh'), UP)); yaw = np.arctan2(fwd[0], fwd[2])
    Ay = mx.q_to_m3(mx.q_axis_angle(UP, -yaw))
    al = lambda v: Ay @ v
    Rw = lambda W, r: Ay @ _ortho_rot(W[R[r]])
    ground = min(P(Wr, 'l_toe')[1], P(Wr, 'r_toe')[1], P(Wr, 'l_foot')[1], P(Wr, 'r_foot')[1])
    H = float(P(Wr, 'hips')[1] - ground)
    leg_len = 0.5 * sum(
        float(np.linalg.norm(P(Wr, s + '_knee') - P(Wr, s + '_thigh')) +
              np.linalg.norm(P(Wr, s + '_foot') - P(Wr, s + '_knee')))
        for s in 'lr'
    )
    reach = {s: float(np.linalg.norm(P(Wr, s + '_elbow') - P(Wr, s + '_shoulder')) +
                      np.linalg.norm(P(Wr, s + '_hand') - P(Wr, s + '_elbow'))) for s in 'lr'}
    # Pelvis: its place against the first spine bone shows how it is turned, but only when that bone hangs off it. Some game rigs
    # hang both off a root instead, and there the two stay above each other while the body rolls: take the pelvis bone's own turn.
    up = R['spine']
    while up >= 0 and up != R['hips']: up = sk.parents[up]
    own_turn = up < 0
    pel_rest = _frame(al(P(Wr, 'l_thigh') - P(Wr, 'r_thigh')), al(P(Wr, 'spine') - P(Wr, 'hips'))); hips_rest = Rw(Wr, 'hips')
    def frames(W):
        g = {r: al(P(W, r)) for r in R}
        pel = Rw(W, 'hips') @ hips_rest.T @ pel_rest if own_turn else _frame(g['l_thigh'] - g['r_thigh'], g['spine'] - g['hips'])
        chest = _frame(g['l_shoulder'] - g['r_shoulder'], g['neck'] - g['chest'])
        head = Rw(W, 'head')
        feet = {s: _foot_frame(pel[:, 0], g[s + '_toe'] - g[s + '_foot']) for s in 'lr'}
        arms = {}
        for s in 'lr':
            arms[s] = {
                'clav': Rw(W, s + '_clavicle') if (s + '_clavicle') in R else chest,
                'upper': Rw(W, s + '_shoulder'),
                'fore': Rw(W, s + '_elbow'),
                'hand': Rw(W, s + '_hand'),
            }
        return g, pel, chest, head, feet, arms
    g0, pel0, chest0, head0, feet0, arms0 = frames(Wr)
    # Guard against mid-stride rest poses (e.g. Bandai Namco BVH frame 0 with one foot lifted):
    # if L/R ankle heights differ by >4% of H, use flat forward +Z foot rest frames and symmetric ankle/stance.
    ank_l = float(g0['l_foot'][1] - ground) / H
    ank_r = float(g0['r_foot'][1] - ground) / H
    mid_stride_rest = abs(ank_l - ank_r) > 0.04
    if mid_stride_rest:
        # Use the grounded foot's rest frame (preserves the natural ankle-to-toe downward pitch
        # so flat-on-floor stance maps to 0 deg pitch instead of pitching toes -30 deg downward!)
        g_side = 'r' if ank_r <= ank_l else 'l'
        feet0 = {'l': feet0[g_side], 'r': feet0[g_side]}
    W0 = sk.world(sample_read_clip(sk, clip, 0.0)); o = al(P(W0, 'hips')); o[1] = 0.0
    ts = np.arange(0.0, length + 1e-9, 1.0 / fps)
    cur = {k: [] for k in ('pelvis', 'q_pel', 'q_chest', 'q_head')}
    for s in 'lr':
        for k in ('foot', 'q_foot', 'knee', 'hand', 'elbow', 'hand_y',
                  'q_clav', 'q_upper', 'q_fore', 'q_hand'):
            cur[s + '_' + k] = []
    has_r_weapon = 'r_weapon' in R
    if has_r_weapon:
        cur['r_q_prop_w'] = []; cur['r_prop_off'] = []; cur['l_on_prop'] = []
    for t in ts:
        W = sk.world(sample_read_clip(sk, clip, float(t)))
        g, pel, chest, head, feet, arms = frames(W)
        p = g['hips'] - o; p[1] = g['hips'][1] - ground
        cur['pelvis'].append(p / H)
        cur['q_pel'].append(_q(pel @ pel0.T)); cur['q_chest'].append(_q(chest @ chest0.T)); cur['q_head'].append(_q(head @ head0.T))
        if has_r_weapon:
            Q = Rw(W, 'r_weapon'); cur['r_q_prop_w'].append(_q(Q)); cur['r_prop_off'].append((g['r_weapon'] - g['r_hand']) / reach['r'])
            cur['l_on_prop'].append(Q.T @ (g['l_hand'] - g['r_weapon']))       # the left wrist as the weapon sees it (metres of the reference)
        for s in 'lr':
            f = g[s + '_foot'] - o; f[1] = g[s + '_foot'][1] - ground
            cur[s + '_foot'].append(f / H)
            cur[s + '_q_foot'].append(_q(feet[s] @ feet0[s].T))
            cur[s + '_knee'].append(_hint(g[s + '_thigh'], g[s + '_knee'], g[s + '_foot']))
            cur[s + '_hand'].append((g[s + '_hand'] - g[s + '_shoulder']) / reach[s])
            cur[s + '_hand_y'].append((g[s + '_hand'][1] - ground) / H)
            cur[s + '_elbow'].append(_hint(g[s + '_shoulder'], g[s + '_elbow'], g[s + '_hand']))
            cur[s + '_q_clav'].append(_q(arms[s]['clav'] @ arms0[s]['clav'].T))
            cur[s + '_q_upper'].append(_q(arms[s]['upper'] @ arms0[s]['upper'].T))
            cur[s + '_q_fore'].append(_q(arms[s]['fore'] @ arms0[s]['fore'].T))
            cur[s + '_q_hand'].append(_q(arms[s]['hand'] @ arms0[s]['hand'].T))
    arm_rest_dir = {
        s: {
            'upper': mx.norm(g0[s + '_elbow'] - g0[s + '_shoulder']),
            'fore': mx.norm(g0[s + '_hand'] - g0[s + '_elbow']),
        }
        for s in 'lr'
    }
    if mid_stride_rest:
        ank_sym = min(ank_l, ank_r)
        ankle_map = {'l': ank_sym, 'r': ank_sym}
        half_x = 0.5 * (abs(float(g0['l_foot'][0] - g0['hips'][0])) + abs(float(g0['r_foot'][0] - g0['hips'][0])))
        foot_rest_map = {
            'l': np.array([+half_x, (ground + ank_sym * H) - float(g0['hips'][1]), 0.0]) / H,
            'r': np.array([-half_x, (ground + ank_sym * H) - float(g0['hips'][1]), 0.0]) / H,
        }
    else:
        ankle_map = {'l': ank_l, 'r': ank_r}
        foot_rest_map = {s: (g0[s + '_foot'] - g0['hips']) / H for s in 'lr'}
    out = {'t': ts, 'length': float(ts[-1]), 'H': H, 'leg_ratio': leg_len / max(H, 1e-6),
           'reach_r': reach['r'],
           'ankle': ankle_map,
           'foot_rest': foot_rest_map,
           'arm_rest_dir': arm_rest_dir}
    for k, v in cur.items():
        if k.endswith('_knee') or k.endswith('_elbow'):         # straight limb: keep the last known bend side
            last = None; vv = []
            for x in v:
                last = x if x is not None else last; vv.append(last)
            first = next((x for x in vv if x is not None), np.array([0.0, 0.0, 1.0]))
            v = [x if x is not None else first for x in vv]
        out[k] = np.array(v, float)
    if upright: _upright(out)
    for k, v in out.items():
        if isinstance(v, np.ndarray) and not np.isfinite(v).all(): raise ValueError('reference has broken numbers in %s' % k)
    if not (np.isfinite(H) and H > 1e-3): raise ValueError('reference standing height %r is not usable' % H)
    # quaternion sign continuity (so interpolation never takes the long way round)
    for k in [k for k in out if k.startswith('q_') or '_q_' in k]:
        q = out[k]
        for i in range(1, len(q)):
            if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    return out


def _upright(out):
    """Turn a clip's whole pose about the pelvis so the pelvis's mean up axis is vertical (in place). Positions are turned
    about the pelvis, directions and turns by the same rotation; the pelvis is set to standing height, keeping its bob."""
    ups = np.array([mx.q_to_m3(q)[:, 1] for q in out['q_pel']])
    u = mx.norm(ups.mean(0))
    ax = np.cross(u, UP); s = np.linalg.norm(ax); c = float(np.dot(u, UP))
    if s < 1e-6: return
    Rc = mx.q_axis_angle(ax / s, float(np.arctan2(s, c))); M = mx.q_to_m3(Rc)
    pel = out['pelvis'].copy()
    for k in ('q_pel', 'q_chest', 'q_head', 'l_q_foot', 'r_q_foot',
              'l_q_clav', 'l_q_upper', 'l_q_fore', 'l_q_hand',
              'r_q_clav', 'r_q_upper', 'r_q_fore', 'r_q_hand', 'r_q_prop_w'):
        if k in out:
            out[k] = np.array([mx.norm(mx.q_mul(Rc, q)) for q in out[k]])
    if 'r_prop_off' in out:
        out['r_prop_off'] = np.array([M @ v for v in out['r_prop_off']])
    for s_ in 'lr':
        out[s_ + '_foot'] = np.array([pel[i] + M @ (out[s_ + '_foot'][i] - pel[i]) for i in range(len(pel))])
        for k in ('_hand', '_knee', '_elbow'):
            out[s_ + k] = np.array([M @ v for v in out[s_ + k]])
    # the pelvis at standing height (1.0 H), keeping its bob; the feet move with it
    dy = 1.0 - float(pel[:, 1].mean())
    out['pelvis'] = pel + np.array([0.0, dy, 0.0])
    for s_ in 'lr': out[s_ + '_foot'] = out[s_ + '_foot'] + np.array([0.0, dy, 0.0])


def _at(cur, key, t):
    ts = cur['t']; v = cur[key]
    if t <= ts[0]: return v[0]
    if t >= ts[-1]: return v[-1]
    k = int(np.searchsorted(ts, t) - 1); u = (t - ts[k]) / (ts[k + 1] - ts[k])
    if key.startswith('q_') or '_q_' in key: return mx.q_slerp(v[k], v[k + 1], u)
    return v[k] * (1 - u) + v[k + 1] * u


def curve_clip(drv, cur, name, note='retargeted from a reference clip'):
    """A ClipDef that drives drv's body (a biped: Bip01 people) by the curves from extract()."""
    if drv.plan != 'biped' or len(drv.legs) < 2: raise ValueError('reference clips drive biped rigs (people) only')
    r = drv.rig; root = r.b(drv.map['root'])
    P0 = r.Wrest[root][:3, 3].copy()
    # standing height measured the same way as the reference's: pelvis above the lowest foot / toe joint at rest
    feet_bones = [r.b(e['foot']) for e, c in drv.legs if e.get('foot') in r.idx]
    feet_bones += [k for k in range(r.n) if r.parents[k] in feet_bones]
    g0 = min(float(r.Wrest[k][1, 3]) for k in feet_bones) if feet_bones else 0.0
    Hu = float(P0[1]) - g0
    # Match reference leg-length ratio to target skeleton leg length so 2-bone leg IK never
    # hyper-extends (0-deg locked knee + snap) when ref actor has longer legs/stride than Bip01.
    leg_len_u = 0.5 * sum(
        float(np.linalg.norm(r.Wrest[c[1]][:3, 3] - r.Wrest[c[0]][:3, 3]) +
              np.linalg.norm(drv.rest_tip[e['name']] - r.Wrest[c[1]][:3, 3]))
        for e, c in drv.legs if len(c) >= 2
    )
    u_leg_ratio = leg_len_u / max(Hu, 1e-6)
    ref_leg_ratio = float(cur.get('leg_ratio', u_leg_ratio))
    leg_scale = min(1.0, (u_leg_ratio / max(ref_leg_ratio, 1e-6)) * 0.99) if ref_leg_ratio > u_leg_ratio else 1.0
    H_stride = Hu * leg_scale
    # Keep pelvis at upright standing height (only gentle 2% cushion so knees don't lock straight at 0 deg)
    H_vert = Hu * min(1.0, max(0.975, leg_scale))
    side = lambda e: e['side'].lower()
    ankle = {e['name']: float(drv.rest_tip[e['name']][1]) for e, c in drv.legs}

    # Precompute rest-pose arm alignment offsets (handles T-pose vs A-pose references cleanly)
    use_arm_rot = ('l_q_upper' in cur and 'r_q_upper' in cur and 'arm_rest_dir' in cur)
    arm_offsets = {}
    if use_arm_rot:
        for e, ch in drv.arms:
            s = side(e)
            if len(ch) >= 2 and s in cur['arm_rest_dir']:
                p_sh = r.Wrest[ch[0]][:3, 3]
                p_el = r.Wrest[ch[1]][:3, 3]
                ha_b = r.b(e['hand']) if e.get('hand') in r.idx else -1
                p_ha = r.Wrest[ha_b][:3, 3] if ha_b >= 0 else (p_el + r.Wrest[ch[1]][:3, :3] @ (r.dir_local[ch[1]] * r.length[ch[1]]))
                tgt_u = mx.norm(p_el - p_sh)
                tgt_f = mx.norm(p_ha - p_el)
                ref_u = cur['arm_rest_dir'][s]['upper']
                ref_f = cur['arm_rest_dir'][s]['fore']
                q_off_u = mx.q_between(tgt_u, ref_u)
                q_off_f = mx.q_between(mx.q_rotate(q_off_u, tgt_f), ref_f)
                arm_offsets[e['side']] = (q_off_u, mx.norm(mx.q_mul(q_off_f, q_off_u)))

    # Chest against pelvis as a rotation vector that follows on from frame to frame. In a tight roll the two are half a turn apart,
    # and "the short way round" would flip every spine bone from one side to the other within a frame.
    turn = [mx.q_log(mx.q_mul(mx.q_conj(a), b)) for a, b in zip(cur['q_pel'], cur['q_chest'])]
    for k in range(1, len(turn)):
        v = turn[k]; a = float(np.linalg.norm(v))
        if a > 1e-6:
            turn[k] = min((u for u in (v, v * (1.0 - 2.0 * np.pi / a)) if np.linalg.norm(u) < 1.2 * np.pi),      # never wound up
                          key=lambda u: float(np.linalg.norm(u - turn[k - 1])))
    turn = np.array(turn)

    def fn(t, T):
        p = _at(cur, 'pelvis', t)
        qp = _at(cur, 'q_pel', t); qc = _at(cur, 'q_chest', t); qh = _at(cur, 'q_head', t)
        sp = {'root_offset': (p[0] * H_stride, g0 + p[1] * H_vert - P0[1], p[2] * H_stride), 'root_rot': qp,
              'body_vec': np.array([np.interp(t, cur['t'], turn[:, i]) for i in range(3)]),
              'body_rot': mx.norm(mx.q_mul(mx.q_conj(qp), qc)), 'head_rot': mx.norm(mx.q_mul(mx.q_conj(qc), qh)),
              'knee_floor': 0.035 * Hu, 'body_floor': 0.03 * Hu, 'feet': {'_stance': set()},
              'leg_bend': {}, 'foot_delta': {}, 'hand_floor': 0.03 * Hu}
        for e, c in drv.legs:
            s = side(e); f = _at(cur, s + '_foot', t)
            # our own foot spacing at rest, plus the reference foot's movement away from ITS rest place
            ours = drv.rest_tip[e['name']] - P0; ref = cur['foot_rest'][s]
            sp['feet'][e['name']] = np.array([P0[0] + ours[0] + (f[0] - ref[0]) * H_stride,
                                              ankle[e['name']] + (f[1] - cur['ankle'][s]) * H_vert,
                                              P0[2] + ours[2] + (f[2] - ref[2]) * H_stride])
            sp['leg_bend'][e['name']] = _at(cur, s + '_knee', t)
            sp['foot_delta'][e['name']] = _at(cur, s + '_q_foot', t)
        if use_arm_rot:
            ar = {}
            for e, c in drv.arms:
                s = side(e); sd = e['side']
                q_off_u, q_off_fu = arm_offsets.get(sd, (mx.q_identity(), mx.q_identity()))
                d_clav = _at(cur, s + '_q_clav', t)
                d_upper = mx.norm(mx.q_mul(_at(cur, s + '_q_upper', t), q_off_u))
                d_fore = mx.norm(mx.q_mul(_at(cur, s + '_q_fore', t), q_off_fu))
                d_hand = mx.norm(mx.q_mul(_at(cur, s + '_q_hand', t), q_off_fu))
                ar[sd + '_clav'] = mx.norm(mx.q_mul(mx.q_conj(qc), d_clav))
                ar[sd + '_upper'] = mx.norm(mx.q_mul(mx.q_conj(d_clav), d_upper))
                ar[sd + '_fore'] = mx.norm(mx.q_mul(mx.q_conj(d_upper), d_fore))
                ar[sd + '_hand'] = mx.norm(mx.q_mul(mx.q_conj(d_fore), d_hand))
            if 'r_q_prop_w' in cur:
                ar['R_prop_w'] = _at(cur, 'r_q_prop_w', t)
            sp['arm_rel'] = ar
        else:
            sp['hands_rel'] = {}
            sp['arm_bend'] = {}
            for e, c in drv.arms:
                s = side(e)
                sp['hands_rel'][e['side']] = _at(cur, s + '_hand', t)
                sp['arm_bend'][e['side']] = _at(cur, s + '_elbow', t)
        return sp
    return ClipDef(name, cur['length'], fn, False, 0.0, note)
