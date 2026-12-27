# PZA's Kenshi Motion Lab - the right arm of a move written as a sheet. Author: PZA. GPLv3 or later.
#
# A sheet says where the weapon hand goes and where the blade points. That leaves two things open: how the weapon is turned
# about its own length, and which way the elbow swings. Left to chance the wrist ends up folded backwards, and the joint-limit
# repair then has to swing the blade away (measured: up to 125 degrees off the sheet). Here both are chosen for the whole clip
# at once: the wrist and shoulder stay inside their limits, the elbow stays out of the body, the edge leads while the blade is
# fast, and nothing jumps. Where the sheet asks for more than a wrist can do (a blade in line with a straight arm), the blade lags behind by
# as little as it takes; the numbers say how much.
import numpy as np
from . import anatomy_critic as ac, grip, mathx as mx, two_hands as th

TURNS, SWINGS = 48, 24                  # the angles tried: about the handle, and of the elbow about the shoulder - wrist line
ROLE = {'r_shoulder': ('Bip01 R Clavicle', 'Bip01 R UpperArm'), 'r_hand': ('Bip01 R Forearm', 'Bip01 R Hand')}
SPARE = 6.0                             # degrees kept free before a limit
EDGE_AT = 5.0                           # m/s at a point 0.8 m up the blade: from half of this on the edge begins to lead


def _outside(rel, rest, b):
    """Degrees a joint is past its limits, and how far it is from rest. rel (..., 3, 3): child in its parent."""
    D = th._tr(rest) @ rel; tw, sure = th._twist(D); tw = np.degrees(tw)
    sw = np.degrees(np.arccos(np.clip(D[..., 0, 0], -1, 1))); tot = np.degrees(np.arccos(np.clip((np.trace(D, axis1=-2, axis2=-1) - 1) / 2, -1, 1)))
    o = th._over; return sure * (o(tw, b[1] - SPARE) + o(b[0] + SPARE, tw)) + o(sw, b[2] - SPARE) + o(tot, b[3] - SPARE), tot


def _inside(rel, rest, b):
    """rel with its joint brought back inside the limits (n, 3, 3)."""
    out = []
    for D in th._tr(rest) @ rel:
        qs, _, tw, sw = ac.swing_twist_decompose(mx.m3_to_q(D), np.array([1.0, 0, 0])); lo, hi, sm, tm = (np.radians(x) for x in b[:4]); e = np.radians(SPARE / 2)
        if sw > sm - e: qs = mx.q_exp(mx.q_log(qs) * ((sm - e) / sw))
        q = mx.q_mul(qs, mx.q_axis_angle([1, 0, 0], float(np.clip(tw, lo + e, hi - e)))); v = mx.q_log(q); n = float(np.linalg.norm(v))
        out.append(mx.q_to_m3(mx.q_exp(v * min(1.0, (tm - e) / max(n, 1e-9)))))
    return rest @ np.array(out)


def _path(C, wrap, k):
    """The cheapest way through the grid costs C (T, A, B); a step costs k * steps^2 on each axis. wrap: is the axis a circle."""
    T, A, B = C.shape
    def step(n, w, kk):
        d = np.abs(np.arange(n)[:, None] - np.arange(n)); d = np.minimum(d, n - d) if w else d; return kk * d.astype(float) ** 2
    SA, SB = step(A, wrap[0], k[0]), step(B, wrap[1], k[1]); V = C[0]; back = []
    for t in range(1, T):
        x = V[:, None, :] + SA[:, :, None]; ia = x.argmin(0); x = x.min(0)                         # over the old turn, then the old swing
        y = x[:, :, None] + SB[None]; ib = y.argmin(1); back.append((ia, ib)); V = y.min(1) + C[t]
    a, b = np.unravel_index(int(V.argmin()), V.shape); out = [(a, b)]
    for ia, ib in reversed(back): b = ib[a, b]; a = ia[a, b]; out.append((a, b))
    return np.array(out[::-1])


def _smooth(a, n=2):
    for _ in range(n):
        p = np.pad(a, [(1, 1)] + [(0, 0)] * (a.ndim - 1), mode='edge'); a = .25 * p[:-2] + .5 * p[1:-1] + .25 * p[2:]
    return a


def held(clip, sk):
    """Where the weapon is in every frame: (turn (T,3,3), place (T,3))."""
    R, P = th.world(clip, sk); p = sk.names.index(grip.PROP); return R[p].copy(), P[p].copy()


def to_right_hand(cur, blade=1, far=.2):
    """Some sets hang the weapon on the left hand or on the middle of a shaft. Ours always starts at the right hand: slide the reference's weapon
    along its own length until it does, in place. True when it had to (the hand is then free to turn on the shaft)."""
    o = np.asarray(cur['r_prop_off']); y = np.array([mx.q_to_m3(mx.norm(q))[:, blade] for q in cur['r_q_prop_w']]); a = (o * y).sum(1)
    if float(np.median(np.linalg.norm(o, axis=1))) * cur['reach_r'] < far: return False
    cur['r_prop_off'] = o - y * a[:, None]; L = np.array(cur['l_on_prop']); L[:, blade] += a * cur['reach_r']; cur['l_on_prop'] = L
    return True


def from_source(clip, sk, cur, blade=1, edge=0):
    """The weapon of the reference clip itself, as settle() wants it: (target, edge direction, elbow direction). blade, edge: which axes
    of the reference's weapon bone run along the blade and to its cutting edge (FromSoftware people: +Y and +X)."""
    M = np.array([mx.q_to_m3(mx.norm(q)) for q in cur['r_q_prop_w']]); T = len(clip.times)
    if len(M) != T: raise ValueError(f'the clip has {T} frames, its reference {len(M)}')
    R, P = th.world(clip, sk); i = {n: sk.names.index(n) for n in th.NAMES}; sh, el, ha = (P[i['Bip01 R ' + b]] for b in ('UpperArm', 'Forearm', 'Hand'))
    arm = float(np.linalg.norm(sk.rest_t[i['Bip01 R Forearm']]) + np.linalg.norm(sk.rest_t[i['Bip01 R Hand']]))
    y, z = M[:, :, blade], M[:, :, edge]; W = np.stack([np.cross(y, z), y, z], -1)
    return (W, ha + np.asarray(cur['r_prop_off']) * arm), z, np.asarray(cur['r_elbow'])


def settle(clip, sk, edge=5.0, target=None, edge_to=None, pole_to=None, loose=0.0):
    """Choose the right arm of a weapon clip, in place. edge: how much the cutting edge matters; target: held() of the clip as the
    sheet made it, when other passes have moved the arm since. edge_to, pole_to: where the edge and the elbow point in a clip that
    knows both (from_source); without them they are chosen. loose: how far (degrees) the handle may turn in the fist where the wrist
    alone cannot point the blade, as in a thrust at full reach (the weapon bone then has a track of its own). Returns numbers, or None for a body without these bones."""
    if any(n not in sk.names for n in th.NAMES) or len(clip.times) < 4: return None
    R, P = th.world(clip, sk); i = {n: sk.names.index(n) for n in th.NAMES}; T = len(clip.times); dt = float(np.median(np.diff(clip.times)))
    W, w = target or (R[i[grip.PROP]], P[i[grip.PROP]]); d = W[:, :, 1]; sh = P[i['Bip01 R UpperArm']]; K = R[i['Bip01 R Clavicle']]; C = R[i['Bip01 Spine2']]
    HB, ht = mx.q_to_m3(sk.rest_q[i[grip.PROP]]), np.asarray(sk.rest_t[i[grip.PROP]], float)
    rest = {k: mx.q_to_m3(sk.rest_q[i[c]]) for k, (_, c) in ROLE.items()}; pri = ac.load_prior()['roles']; lim = {k: ac._role_bounds(k, pri, 0.0) for k in ROLE}
    lu, lf = (float(np.linalg.norm(sk.rest_t[i['Bip01 R ' + b]])) for b in ('Forearm', 'Hand'))
    pv, nk = P[i['Bip01 Pelvis']], P[i['Bip01 Neck']]; up = nk - pv; up /= np.linalg.norm(up, axis=1, keepdims=True)
    out = th._unit(sh - P[i['Bip01 L UpperArm']]); zr = -R[i['Bip01 R UpperArm']][:, :, 2]
    v = np.gradient(w + .8 * d, dt, axis=0) if T > 2 else np.zeros_like(w); v -= d * (v * d).sum(-1, keepdims=True); fast = np.linalg.norm(v, axis=1)
    lead = edge * np.clip(fast / EDGE_AT - .5, 0, 1); cut = th._unit(v)
    like = np.cross(d, np.cross(up, d)); like = th._unit(like)                                       # a start for the turn: edge up
    if edge_to is not None: like = th._unit(edge_to - d * (edge_to * d).sum(-1, keepdims=True))
    def arm(turn, swing):                                                                              # (T, ...) angles
        s = (slice(None),) + (None,) * (turn.ndim - 1); dd, ll = np.broadcast_to(d[s], turn.shape + (3,)), np.broadcast_to(like[s], turn.shape + (3,))
        z = th._ap(th.rot(dd * turn[..., None]), ll); Wn = np.stack([np.cross(dd, z), dd, z], -1); H = Wn @ HB.T
        rh = w[s] - th._ap(H, ht); ax = th._unit(rh - sh[s]); pole = .9 * out[s] - .75 * up[s] + .25 * zr[s] if pole_to is None else pole_to[s]
        pole = pole - ax * (pole * ax).sum(-1, keepdims=True); pole = th._ap(th.rot(ax * swing[..., None]), th._unit(pole))
        el, rh2 = th._elbow(np.broadcast_to(sh[s], rh.shape), rh, lu, lf, pole); U, F = th._limb(sh[s], el, rh2, -pole)
        return z, H, el, rh, rh2, U, F
    tg = np.arange(TURNS) * 2 * np.pi / TURNS; sg = np.radians(np.linspace(-100, 100, SWINGS)); A = np.broadcast_to(tg[None, :, None], (T, TURNS, SWINGS)); B = np.broadcast_to(sg[None, None], A.shape)
    z, H, el, rh, rh2, U, F = arm(A, B); s3 = (slice(None), None, None)
    bad, far = _outside(th._tr(F) @ H, rest['r_hand'], lim['r_hand']); bad2, far2 = _outside(th._tr(K[s3]) @ U, rest['r_shoulder'], lim['r_shoulder'])
    q = el - pv[s3]; off = np.linalg.norm(q - up[s3] * (q * up[s3]).sum(-1, keepdims=True), axis=-1); mid = .5 * (el + rh2) - pv[s3]
    off2 = np.linalg.norm(mid - up[s3] * (mid * up[s3]).sum(-1, keepdims=True), axis=-1)
    cost = (bad / 5) ** 2 + (bad2 / 6) ** 2 + (far / 70) ** 2 + (th._over(.20, off) / .03) ** 2 + (th._over(.17, off2) / .03) ** 2 + (B / 1.4) ** 2
    cost = cost + (np.linalg.norm(rh - rh2, axis=-1) / .03) ** 2 + 3.0 * lead[s3] * (1 - (z * cut[s3]).sum(-1))
    if edge_to is not None: cost = cost + 8.0 * (1 - np.cos(A)) - 3.0 * lead[s3] * (1 - (z * cut[s3]).sum(-1))
    if pole_to is not None: cost = cost + (B / .6) ** 2
    way = _path(cost, (True, False), (.15, .15)); turn = _smooth(np.unwrap(tg[way[:, 0]])); swing = _smooth(sg[way[:, 1]])
    z, H, el, rh, rh2, U, F = arm(turn, swing); H = F @ _inside(th._tr(F) @ H, rest['r_hand'], lim['r_hand']); Q = th._quats(H, np.array([0., 0, 0, 1]))
    H = np.array([mx.q_to_m3(mx.norm(x)) for x in _smooth(Q, 1)]); Wn = H @ HB; z = Wn[:, :, 2]; tilt = np.degrees(np.arccos(np.clip((Wn[:, :, 1] * d).sum(-1), -1, 1)))
    new = {'Bip01 R UpperArm': U, 'Bip01 R Forearm': F, 'Bip01 R Hand': H}
    for n, M in new.items():
        p = sk.names[sk.parents[i[n]]]; Pm = new.get(p, R[sk.parents[i[n]]]); old = clip.tracks.setdefault(i[n], {})
        old['r'] = th._quats(th._tr(Pm) @ M, np.asarray(old['r'][0] if 'r' in old else sk.rest_q[i[n]]))
    clip.tracks.pop(i[grip.PROP], None)                                                                # the hold comes from grip.seat
    clip.loose_hold = bool(loose) and tilt.max() > 3
    if clip.loose_hold:                                                                                # Wn turned towards d about the palm
        y = Wn[:, :, 1]; ax = np.cross(y, d); ax = ax / np.maximum(np.linalg.norm(ax, axis=1, keepdims=True), 1e-9)
        a = _smooth(np.radians(np.minimum(tilt, loose)), 1); Wn = th.rot(ax * a[:, None]) @ Wn; z = Wn[:, :, 2]
        clip.tracks[i[grip.PROP]] = dict(r=th._quats(th._tr(H) @ Wn, np.asarray(sk.rest_q[i[grip.PROP]])), t=np.tile(ht, (T, 1)))
        tilt = np.degrees(np.arccos(np.clip((Wn[:, :, 1] * d).sum(-1), -1, 1)))
    b2, _ = _outside(th._tr(K) @ U, rest['r_shoulder'], lim['r_shoulder']); hot = fast > .6 * fast.max()
    return {'blade_tilted_deg': [round(float(np.median(tilt)), 1), round(float(tilt.max()), 1), round(float(clip.times[int(tilt.argmax())]), 2)], 'shoulder_past_limit_max_deg': round(float(th._over(b2, SPARE).max()), 1),
            'hand_misses_its_place_max_m': round(float(np.linalg.norm(rh - rh2, axis=1).max()), 3),
            'edge_off_the_cut_deg': round(float(np.degrees(np.arccos(np.clip((z * cut).sum(-1)[hot], -1, 1))).mean()), 1)}


def settle_offhand(clip, sk):
    """Settle the LEFT arm (`Bip01 L Clavicle`, `UpperArm`, `Forearm`, `Hand`) of a mixed `1h`/`2h` synthesized
    `.move.json` combat clip onto Kenshi's exact 1-DOF elbow hinge (`th._limb`) inside `l_shoulder` and `l_hand`
    anatomical ROM bounds. On `2h` frames, places the left palm at `-0.18 m` along `Bip01 Prop2` (`+0.50 m` on
    polearms) with the `-8.4 cm` `th.PALM` wrist-behind-hilt offset (`HOLD_L`) and open-elbow chest clearance
    (`>= 0.20 m`), matching `two_hands.always`."""
    if any(n not in sk.names for n in th.NAMES) or len(clip.times) < 4:
        return None
    R, P = th.world(clip, sk)
    i = {n: sk.names.index(n) for n in th.NAMES}
    T = len(clip.times)
    lc = P[i['Bip01 L Clavicle']]
    ls0 = P[i['Bip01 L UpperArm']]
    lh_raw = P[i['Bip01 L Hand']]
    K0 = R[i['Bip01 L Clavicle']]
    C2 = R[i['Bip01 Spine2']]
    Wn, w = R[i[grip.PROP]], P[i[grip.PROP]]
    lu, lf = (float(np.linalg.norm(sk.rest_t[i['Bip01 L ' + b]])) for b in ('Forearm', 'Hand'))
    pri = ac.load_prior()['roles']
    rest_sh = mx.q_to_m3(sk.rest_q[i['Bip01 L UpperArm']])
    rest_ha = mx.q_to_m3(sk.rest_q[i['Bip01 L Hand']])
    lim_sh = ac._role_bounds('l_shoulder', pri, 0.0)
    lim_ha = ac._role_bounds('l_hand', pri, 0.0)
    pv, nk = P[i['Bip01 Pelvis']], P[i['Bip01 Neck']]
    up = th._unit(nk - pv)

    # Detect 2H beats accurately from clip.frame_specs['weapon']['grip_w'] (when present) or hilt proximity
    d_blade = Wn[:, :, 1]
    along_h = ((lh_raw - w) * d_blade).sum(-1)
    fspecs = getattr(clip, 'frame_specs', None)
    if fspecs and len(fspecs) == T and any('weapon' in fs for fs in fspecs):
        w_raw = np.array([
            1.0 if (fs.get('weapon') or {}).get('grip') == '2h'
            else float((fs.get('weapon') or {}).get('grip_w', 0.0))
            for fs in fspecs
        ], dtype=float)
        on_hilt = w_raw > 0.5
        w_h = _smooth(np.clip(w_raw, 0.0, 1.0), 1)
    else:
        perp_d = np.linalg.norm((lh_raw - w) - d_blade * along_h[:, None], axis=-1)
        on_hilt = (perp_d < 0.22) & (along_h < 0.08) & (along_h > -0.38)
        w_h = _smooth(on_hilt.astype(float), 2)

    hilt_along = 0.50 if (on_hilt.any() and float(np.median(along_h[on_hilt])) > 0.18) else -0.18
    palm_target = w + d_blade * hilt_along

    # Gentle left-clavicle protraction toward the hilt on 2H frames when reach requires it
    max_reach = 0.965 * (lu + lf)
    K = K0.copy()
    ls = ls0.copy()
    clav_vec = ls0 - lc
    clav_len = np.maximum(np.linalg.norm(clav_vec, axis=-1, keepdims=True), 1e-6)
    for fi in range(T):
        if w_h[fi] > 0.02:
            need_dir = th._unit(palm_target[fi] - lc[fi])
            cur_dir = clav_vec[fi] / float(clav_len[fi, 0])
            q_pro = mx.q_between(cur_dir, need_dir)
            ang = 2.0 * float(np.arccos(np.clip(abs(q_pro[3]), 0.0, 1.0)))
            max_ang = np.radians(16.0) * float(w_h[fi])
            if ang > 1e-4:
                q_use = mx.q_slerp(np.array([0.0, 0.0, 0.0, 1.0]), q_pro, min(1.0, max_ang / ang))
                R_pro = mx.q_to_m3(mx.norm(q_use))
                K[fi] = R_pro @ K0[fi]
                ls[fi] = lc[fi] + R_pro @ clav_vec[fi]

    out_l = th._unit(ls - P[i['Bip01 R UpperArm']])
    sg = np.radians(np.linspace(-105, 105, 35))
    tg = np.arange(24) * (2 * np.pi / 24)
    A = np.broadcast_to(tg[None, :, None], (T, len(tg), len(sg)))
    B = np.broadcast_to(sg[None, None, :], A.shape)
    s3 = (slice(None), None, None)

    # Candidate left hand orientation & palm-offset wrist target (`palm - H @ th.PALM` on 2H frames)
    z0 = np.zeros(A.shape)
    H_hilt = Wn[s3] @ th.rot(np.stack([z0, A, z0], -1)) @ th.HOLD_L
    lh_hilt = palm_target[s3] - th._ap(H_hilt, th.PALM)
    lh_free = np.broadcast_to(lh_raw[s3], lh_hilt.shape)
    lh_cand = lh_free * (1.0 - w_h[:, None, None, None]) + lh_hilt * w_h[:, None, None, None]

    ax = th._unit(lh_cand - ls[s3])
    pole0 = 0.85 * out_l[s3] - 0.72 * up[s3]
    pole0 = th._unit(pole0 - ax * (pole0 * ax).sum(-1, keepdims=True))
    pole = th._ap(th.rot(ax * B[..., None]), pole0)
    el, lh2 = th._elbow(np.broadcast_to(ls[s3], lh_cand.shape), lh_cand, lu, lf, pole)
    LU, LF = th._limb(np.broadcast_to(ls[s3], el.shape), el, lh2, -pole)

    # On 1H free frames, apply natural forearm neutral twist (`TWIST_L`) before bind wrist so palm faces inward cleanly
    R_tw_l = th.rot(np.array([th.TWIST_L * 0.65, 0.0, 0.0]))
    H_free = (LF @ R_tw_l) @ rest_ha
    LH_cand = np.where(on_hilt[:, None, None, None, None], H_hilt, H_free)

    bad_sh, far_sh = _outside(th._tr(K[s3]) @ LU, rest_sh, lim_sh)
    bad_ha, far_ha = _outside(th._tr(LF) @ LH_cand, rest_ha, lim_ha)
    q_el = el - pv[s3]
    off_el = np.linalg.norm(q_el - up[s3] * (q_el * up[s3]).sum(-1, keepdims=True), axis=-1)
    mid = 0.5 * (el + lh2) - pv[s3]
    off_mid = np.linalg.norm(mid - up[s3] * (mid * up[s3]).sum(-1, keepdims=True), axis=-1)
    miss_h = np.linalg.norm(lh2 - lh_cand, axis=-1) * w_h[:, None, None]

    cost = ((bad_sh / 5.0) ** 2 + (bad_ha / 5.0) ** 2 + (far_sh / 85.0) ** 2 + (far_ha / 75.0) ** 2
            + (th._over(0.20, off_el) / 0.028) ** 2 + (th._over(0.19, off_mid) / 0.028) ** 2
            + (miss_h / 0.025) ** 2 + (B / 1.5) ** 2)
    way = _path(cost, (True, False), (0.12, 0.15))
    turn_opt = _smooth(np.unwrap(tg[way[:, 0]]))
    swing_opt = _smooth(sg[way[:, 1]])

    z1 = np.zeros(T)
    H1_hilt = Wn @ th.rot(np.stack([z1, turn_opt, z1], -1)) @ th.HOLD_L
    lh1_target = lh_raw * (1.0 - w_h[:, None]) + (palm_target - th._ap(H1_hilt, th.PALM)) * w_h[:, None]

    ax1 = th._unit(lh1_target - ls)
    pole1 = 0.85 * out_l - 0.72 * up
    pole1 = th._unit(pole1 - ax1 * (pole1 * ax1).sum(-1, keepdims=True))
    pole1 = th._ap(th.rot(ax1 * swing_opt[:, None]), pole1)
    el1, lh1 = th._elbow(ls, lh1_target, lu, lf, pole1)
    LU1, LF1 = th._limb(ls, el1, lh1, -pole1)
    LU1 = K @ _inside(th._tr(K) @ LU1, rest_sh, lim_sh)
    el_clamped = ls + LU1[:, :, 0] * lu
    LU1, LF1 = th._limb(ls, el_clamped, lh1, -pole1)

    H1_free = (LF1 @ R_tw_l) @ rest_ha
    LH1 = np.empty_like(H1_free)
    for fi in range(T):
        qh = mx.q_slerp(mx.m3_to_q(H1_free[fi]), mx.m3_to_q(H1_hilt[fi]), float(w_h[fi]))
        LH1[fi] = mx.q_to_m3(mx.norm(qh))
    LH1 = LF1 @ _inside(th._tr(LF1) @ LH1, rest_ha, lim_ha)
    Q_lh = th._quats(LH1, np.array([0.0, 0.0, 0.0, 1.0]))
    LH1 = np.array([mx.q_to_m3(mx.norm(x)) for x in _smooth(Q_lh, 1)])
    LH1 = LF1 @ _inside(th._tr(LF1) @ LH1, rest_ha, lim_ha)

    new = {'Bip01 L Clavicle': K, 'Bip01 L UpperArm': LU1, 'Bip01 L Forearm': LF1, 'Bip01 L Hand': LH1}
    for n, M in new.items():
        p = sk.names[sk.parents[i[n]]]
        Pm = new.get(p, R[sk.parents[i[n]]])
        old = clip.tracks.setdefault(i[n], {})
        old['r'] = th._quats(th._tr(Pm) @ M, np.asarray(old['r'][0] if 'r' in old else sk.rest_q[i[n]]))
    return {'two_hand_frames': int(on_hilt.sum()), 'frames': T, 'hilt_along_m': hilt_along}


def lead_edge(clip, sk, most=75.0, ease=.12, since=None):
    """Roll the handle in the fist, in place, so that the cutting edge goes first while the blade is fast. The arm, the hand and the line of
    the blade stay as they are: only the weapon bone turns, about its own length, at most `most` degrees, and eases in and out around the
    cut (`ease`: seconds). For a blade with an edge and a move that nobody recorded; never for a thrust or a club. Returns numbers."""
    if grip.PROP not in sk.names or len(clip.times) < 4: return None
    p = sk.names.index(grip.PROP); R, P = th.world(clip, sk); W = R[p]; d, z = W[:, :, 1], W[:, :, 2]; dt = float(np.median(np.diff(clip.times))); T = len(W)
    v = np.gradient(P[p] + .8 * d, dt, axis=0); v -= d * (v * d).sum(-1, keepdims=True); fast = np.linalg.norm(v, axis=1); hot = fast > .6 * fast.max()
    need = np.unwrap(np.arctan2((np.cross(z, v) * d).sum(-1), (z * v).sum(-1))); k = int(fast.argmax()); need -= 2 * np.pi * np.round(need[k] / (2 * np.pi))      # the short way round at the cut
    off = lambda a: np.degrees(np.abs((need - a + np.pi) % (2 * np.pi) - np.pi)); was = off(0.0)[hot].mean()
    if fast.max() < EDGE_AT: return {'edge_off_before_deg': round(float(was), 1), 'edge_off_the_cut_deg': round(float(was), 1), 'rolled_max_deg': 0.0}
    w = np.clip(fast / fast.max() / .5 - .6, 0, 1); n = np.arange(T)[:, None] - np.arange(T)
    if since is not None:      # only the blow counts, not a fast lift before it (the edge would have to lead the other way there, and the two fight)
        w = w * (np.asarray(clip.times) >= float(since)); hot = hot & (np.asarray(clip.times) >= float(since))
    G = np.exp(-.5 * (n * dt / ease) ** 2); g = np.exp(-.5 * (n * dt / (ease / 4)) ** 2)
    near = (g @ (w * need)) / np.maximum(g @ w, 1e-9); wide = (G @ (w * need)) / np.maximum(G @ w, 1e-9); m = np.clip(g @ w / g.sum(1), 0, 1); hold = np.clip(1.6 * (G @ w) / G.sum(1), 0, 1)
    a = np.clip(m * near + (1 - m) * wide, -np.radians(most), np.radians(most)) * hold; a = _smooth(a, 1); Wn = th.rot(d * a[:, None]) @ W
    H = R[sk.parents[p]]; tr = clip.tracks.setdefault(p, {}); tr['r'] = th._quats(th._tr(H) @ Wn, np.asarray(sk.rest_q[p])); tr.setdefault('t', np.tile(np.asarray(sk.rest_t[p], float), (T, 1))); clip.loose_hold = True
    return {'edge_off_before_deg': round(float(was), 1), 'edge_off_the_cut_deg': round(float(off(a)[hot].mean()), 1), 'rolled_max_deg': round(float(np.degrees(np.abs(a).max())), 1),
            'roll_step_max_deg': round(float(np.degrees(np.abs(np.diff(a)).max())), 1)}
