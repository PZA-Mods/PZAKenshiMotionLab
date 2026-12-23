# PZA's Kenshi Motion Lab - put a one-handed weapon move into two hands. Author: PZA. GPLv3 or later.
#
#   python -m motionlab auto <input> -o <out> --grip 2h --two-hands always [--handle sword|pole]
#
# polish.lock_offhand only holds the left hand on a handle it is near already. In a one-handed move the left wrist is
# 0.6-1.0 m away and the arm is often too short, so this pass moves more of the body: it turns the chest, brings the left
# shoulder forward and lets the weapon give way a little, all as small as the reach allows and smooth over time, solved for
# the whole clip at once. Everything below the waist stays as it was, so the feet do too.
#
# How the game's own two-handed clips hold a weapon (measured 2026-12-22 on the male skeleton): the left palm sits 0.15-0.18 m
# behind the right one on swords and 0.49-0.54 m ahead of it on polearms, and it may close round the handle from any side
# (13 degrees in `combatstance`, 140 in `guard hi`, -176 in `guard6`). Elbows are pure hinges; the hand takes the twist.
import numpy as np
from . import grip, mathx as mx

SPINE = ('Bip01 Spine', 'Bip01 Spine1', 'Bip01 Spine2')
NAMES = SPINE + ('Bip01 Pelvis', 'Bip01 Neck', 'Bip01 Head') + tuple(
    f'Bip01 {s} {b}' for s in 'LR' for b in ('Clavicle', 'UpperArm', 'Forearm', 'Hand', 'Foot', 'Toe0')) + (grip.PROP,)
# where the left palm goes along the handle (m from the weapon bone, + towards the blade): (best, nearest, farthest)
HANDLES = {'sword': (-0.18, -0.25, -0.13), 'pole': (0.50, 0.24, 0.62)}
PALM = np.array([0.084, 0.0, -0.019])                                   # the left palm in the left hand's frame
HOLD_L = np.array([[0.0, 0.0, 1.0], [0.0, -1.0, 0.0], [1.0, 0.0, 0.0]])  # the left hand in the weapon's frame
TWIST_L = -np.pi / 2                                                    # the left hand's twist on its forearm at rest
SHOULDER_TWIST = {'L': (-1.6, 1.4), 'R': (-1.4, 1.6)}                    # upper arm on its collar bone, from rest (the game's clips)
STRAIGHT, FOLD_M = 0.975, 0.22                                          # an arm's longest use of its length, its shortest reach
HELD_M = 0.03                                                           # a palm this near its place holds the handle
# unknowns per frame: chest turn 3, left collar bone 3, weapon shift 3, weapon turn 3, left hand round the handle, its
# place along it, left and right elbow swing. (size that costs one unit, limit)
CHEST, COLLAR, SHIFT, TURN, ROUND, ALONG, SWING, SWING_R = slice(0, 3), slice(3, 6), slice(6, 9), slice(9, 12), 12, 13, 14, 15
SIZE = np.array([.45] * 3 + [.30] * 3 + [.10] * 3 + [.22] * 3 + [2.5, .08, .9, .6])
LIMIT = np.array([.70] * 3 + [.40] * 3 + [.22] * 3 + [.45] * 3 + [np.inf, np.inf, 1.4, 1.2])
N = 16


def rot(v):
    """Rotation matrices of rotation vectors (..., 3)."""
    a = np.linalg.norm(v, axis=-1)[..., None, None]; K = np.zeros(v.shape[:-1] + (3, 3))
    K[..., 0, 1], K[..., 0, 2], K[..., 1, 2] = -v[..., 2], v[..., 1], -v[..., 0]; K = K - np.swapaxes(K, -1, -2)
    s = np.where(a > 1e-6, np.sin(a) / np.maximum(a, 1e-12), 1.0); c = np.where(a > 1e-6, (1 - np.cos(a)) / np.maximum(a, 1e-12) ** 2, 0.5)
    return np.eye(3) + s * K + c * K @ K


def _unit(v): return v / np.maximum(np.linalg.norm(v, axis=-1, keepdims=True), 1e-9)
def _ap(M, v): return np.einsum('...ij,...j->...i', M, v)
def _tr(M): return np.swapaxes(M, -1, -2)
def _over(x, lim): return np.maximum(0.0, x - lim)


def _elbow(sh, ha, lu, lf, pole):
    """Where the elbow goes for an arm from sh to ha that bends towards pole; a hand out of reach is left short."""
    d = ha - sh; n = np.linalg.norm(d, axis=-1, keepdims=True); x = d / np.maximum(n, 1e-9)
    n = np.clip(n, abs(lu - lf) + 1e-3, (lu + lf) * 0.9995); b = _unit(pole - x * (pole * x).sum(-1, keepdims=True))
    c = np.clip((lu * lu + n * n - lf * lf) / (2 * lu * n), -1, 1)
    return sh + lu * (c * x + np.sqrt(1 - c * c) * b), sh + x * n


def _limb(sh, el, ha, spare):
    """Upper arm and forearm of a Kenshi arm: x along the bone, and the elbow bends only about y."""
    u, f = _unit(el - sh), _unit(ha - el); y = np.cross(f, u); n = np.linalg.norm(y, axis=-1, keepdims=True)
    y = _unit(np.where(n < 1e-4, np.cross(spare, u), y)); return np.stack([u, y, np.cross(u, y)], -1), np.stack([f, y, np.cross(f, y)], -1)


def _twist(M):
    """Turn about x of a rotation, and how well it is defined (0 when the bone points the other way)."""
    a = np.arctan2(M[..., 2, 1] - M[..., 1, 2], M[..., 1, 1] + M[..., 2, 2]); return a, np.sqrt(np.maximum(0, (1 + M[..., 0, 0]) / 2))


def world(clip, sk):
    """World turn (T,3,3) and place (T,3) of every bone."""
    T = len(clip.times); R, P = [], []
    for b in range(len(sk.names)):
        tr = clip.tracks.get(b, {}); q = np.asarray(tr['r']) if 'r' in tr else np.tile(sk.rest_q[b], (T, 1))
        t = np.asarray(tr['t']) if 't' in tr else np.tile(sk.rest_t[b], (T, 1)); M = np.array([mx.q_to_m3(mx.norm(x)) for x in q]); p = sk.parents[b]
        R.append(M if p < 0 else R[p] @ M); P.append(t if p < 0 else P[p] + _ap(R[p], t))
    return R, P


class _Body:
    """The clip as it came, and what the unknowns make of it."""

    def __init__(self, clip, sk, handle):
        R, P = world(clip, sk); self.i = {n: sk.names.index(n) for n in NAMES}; g = lambda n: (R[self.i[n]], P[self.i[n]])
        self.R, self.P, self.handle, self.T = R, P, handle, len(clip.times)
        self.dt = float(np.median(np.diff(clip.times))) if self.T > 1 else 1 / 30
        self.lu, self.lf = (float(np.linalg.norm(sk.rest_t[self.i['Bip01 L ' + b]])) for b in ('Forearm', 'Hand'))
        self.len = STRAIGHT * (self.lu + self.lf); self.hold = (sk.rest_q[self.i[grip.PROP]], sk.rest_t[self.i[grip.PROP]])
        self.W, self.w = g(grip.PROP); self.RH, self.rh = g('Bip01 R Hand'); _, self.rs = g('Bip01 R UpperArm'); _, self.re = g('Bip01 R Forearm')
        self.keep = _tr(self.W) @ self.RH; self.keep_t = _ap(_tr(self.W), self.rh - self.w)      # the right hand on the weapon
        self.bend0 = self._bend(_unit(self.rh - self.re), self.RH); self.sp = [P[self.i[n]] for n in SPINE]; self.nk = P[self.i['Bip01 Neck']]
        _, self.lc = g('Bip01 L Clavicle'); _, self.ls = g('Bip01 L UpperArm'); self.hd = P[self.i['Bip01 Head']]; self.pv = P[self.i['Bip01 Pelvis']]
        self.C2 = R[self.i[SPINE[2]]]; self.zr = -g('Bip01 R UpperArm')[0][:, :, 2]              # the side the right elbow points to
        self.collar = {s: (R[self.i[f'Bip01 {s} Clavicle']], mx.q_to_m3(sk.rest_q[self.i[f'Bip01 {s} UpperArm']])) for s in 'LR'}
        W = sk.world_rest(); toes = sum(W[sk.names.index(f'Bip01 {s} Toe0')][:3, 3] - W[sk.names.index(f'Bip01 {s} Foot')][:3, 3] for s in 'LR')
        self.front = _ap(self.C2, W[self.i[SPINE[2]]][:3, :3].T @ _unit(toes * [1, 0, 1]))                          # where the chest faces
        o = self.pose(np.zeros((self.T, N))); self.rtw0 = np.abs(self._shoulder(o, 'R')[0]); self.dir0 = None; self.dir0 = self.dirs(o)
        self.dir0[:, :6] = 0

    @staticmethod
    def _bend(fore, H): return np.arccos(np.clip((fore * H[..., :, 0]).sum(-1), -1, 1))

    def pose(self, x):
        o = {}; a = x[..., CHEST] / 3; r = np.eye(3); base = [self.sp[0]]; turns = []          # each spine bone turns a third
        pts = {'rs': self.rs, 'lc': self.lc, 'ls': self.ls, 'nk': self.nk, 'hd': self.hd, 're': self.re}; q = rot(a); r = None
        for k in range(3):
            r = q if r is None else q @ r; turns.append(r)
            if k < 2: base.append(base[k] + _ap(r, self.sp[k + 1] - self.sp[k]))
        C = turns[2]; o['turns'] = turns; o['C'] = C; mv = lambda p: base[2] + _ap(C, p - self.sp[2])
        for k, v in pts.items(): o[k] = mv(v)
        K = rot(x[..., COLLAR]); o['K'] = K @ C; o['ls'] = o['lc'] + _ap(K, o['ls'] - o['lc'])
        o['w'] = self.w + x[..., SHIFT]; o['W'] = rot(x[..., TURN]) @ self.W
        o['RH'] = o['W'] @ self.keep; o['rh'] = o['w'] + _ap(o['W'], self.keep_t)
        ax = _unit(o['rh'] - o['rs']); pole = _ap(rot(ax * x[..., SWING_R, None]), _ap(C, self.zr))
        o['re2'], o['rh2'] = _elbow(o['rs'], o['rh'], self.lu, self.lf, pole); o['RU'], o['RF'] = _limb(o['rs'], o['re2'], o['rh2'], -pole)
        z = np.zeros(x.shape[:-1]); H = o['W'] @ rot(np.stack([z, x[..., ROUND], z], -1)) @ HOLD_L
        o['palm'] = o['w'] + o['W'][..., :, 1] * x[..., ALONG, None]; o['LH'] = H; o['lh'] = o['palm'] - _ap(H, PALM)
        C2 = C @ self.C2; up, left = C2[..., :, 0], C2[..., :, 1]; side = np.sign((left * (o['ls'] - o['rs'])).sum(-1))[..., None]
        ax = _unit(o['lh'] - o['ls'])
        pole = -0.75 * up + 0.65 * left * side; pole = _unit(pole - ax * (pole * ax).sum(-1, keepdims=True))
        o['le'], o['lh2'] = _elbow(o['ls'], o['lh'], self.lu, self.lf, _ap(rot(ax * x[..., SWING, None]), pole))
        o['LU'], o['LF'] = _limb(o['ls'], o['le'], o['lh2'], -pole); o['fore'] = o['LF'][..., :, 0]
        rel = _tr(o['LF']) @ H; tw = _twist(rel)[0] - TWIST_L; o['twist'] = (tw + np.pi) % (2 * np.pi) - np.pi
        o['bend'] = self._bend(o['fore'], H); o['rbend'] = self._bend(_unit(o['rh2'] - o['re2']), o['RH'])
        return o

    def _shoulder(self, o, s):
        K, rest = self.collar[s]; K = (o['K'] if s == 'L' else o['C']) @ K; return _twist(rest.T @ _tr(K) @ o['LU' if s == 'L' else 'RU'])

    def dirs(self, o):
        """What the eye follows: where the arms' bones point and how they are rolled (the right arm: against the move as it came)."""
        d = np.concatenate([o['LU'][..., :, 0], o['LU'][..., :, 1], o['RU'][..., :, 0], o['RU'][..., :, 1]], -1); return d if self.dir0 is None else d - self.dir0

    def miss(self, x):
        """What is wrong with each frame, one unit per 'noticeable'."""
        o = self.pose(x); best, lo, hi = self.handle; n = np.linalg.norm; r = []
        reach = n(o['lh'] - o['ls'], axis=-1); rr = n(o['rh'] - o['rs'], axis=-1)
        r += [_over(reach, self.len) / .008, _over(rr, np.maximum(self.len, n(self.rh - self.rs, axis=-1) * .999)) / .008, _over(FOLD_M, reach) / .02, _over(FOLD_M, rr) / .02]
        r += [_over(o['bend'], .75) / .15, _over(np.abs(o['twist']), 1.35) / .2, _over(o['rbend'], np.maximum(.8, self.bend0)) / .15]
        for s in 'LR':
            t, sure = self._shoulder(o, s); lo_t, hi_t = SHOULDER_TWIST[s]; r += [sure * (_over(t, hi_t) + _over(lo_t, t)) / .3]
        up = o['nk'] - self.pv; L2 = (up * up).sum(-1)
        def off(p):                                                        # how far a point is from the line pelvis - neck
            u = np.clip(((p - self.pv) * up).sum(-1) / L2, 0, 1)[..., None]; return n(p - self.pv - up * u, axis=-1)
        r += [_over(.20, off(o['lh'])) / .03, _over(.19, off(.5 * (o['lh2'] + o['le']))) / .03, _over(.19, off(o['le'])) / .03, _over(.20, off(o['palm'])) / .03]
        front = _ap(o['C'], self.front); mid = .5 * (o['rs'] + o['ls'])                          # the left arm stays before the body
        r += [_over(m, ((p - mid) * front).sum(-1)) / .02 for m, p in ((.12, o['palm']), (.03, .5 * (o['lh2'] + o['le'])))]
        r += [_over(np.minimum(.19, off(a)), off(o[k])) / .03 for a, k in ((self.rh, 'rh'), (self.re, 're2'))]
        r += [_over(.19, n(p - o['hd'] - .08 * _unit(up), axis=-1)) / .03 for p in (o['lh'], .5 * (o['lh2'] + o['le']), o['palm'])]
        r += [_over(lo, x[..., ALONG]) / .01, _over(x[..., ALONG], hi) / .01]
        s = x.copy(); s[..., ALONG] -= best; r = np.stack(r, -1)
        lim = _over(np.abs(np.where(np.isfinite(LIMIT), s, 0)), LIMIT) / (.1 * SIZE)
        return np.concatenate([r, s / SIZE, lim], -1), self.dirs(o)


def _solve(b, x, rounds=14):
    """Least squares over all frames together (block-tridiagonal Gauss-Newton): misses, plus how fast and how suddenly the
    unknowns change."""
    T = b.T; v = 1 / (SIZE * 4.0); a = 1 / (SIZE * 40.0)
    D1 = np.diff(np.eye(T), axis=0) / b.dt * b.dt ** .5; D2 = np.diff(np.eye(T), 2, axis=0) / b.dt ** 2 * b.dt ** .5
    S1, S2 = D1.T @ D1, D2.T @ D2; lam = 1e-3
    e1, e2 = .10, .0045                                                    # direction change per second, and per second again
    SE = S1 * e1 ** 2 + S2 * e2 ** 2
    def cost(x):
        r, e = b.miss(x); return ((e * (SE @ e)).sum()) + b.dt * (r * r).sum() + ((D1 @ x * v) ** 2).sum() + ((D2 @ x * a) ** 2).sum()
    c = cost(x)
    for _ in range(rounds):
        r, e = b.miss(x); J = np.empty(r.shape + (N,)); E = np.empty(e.shape + (N,)); h = 1e-4
        for k in range(N): y = x.copy(); y[:, k] += h; r2, e2_ = b.miss(y); J[..., k] = (r2 - r) / h; E[..., k] = (e2_ - e) / h
        A = b.dt * np.einsum('tik,til->tkl', J, J); g = b.dt * np.einsum('tik,ti->tk', J, r) + (S1 @ x) * v ** 2 + (S2 @ x) * a ** 2 + np.einsum('tik,ti->tk', E, SE @ e)
        M = np.zeros((T, N, T, N)); t = np.arange(T); M[t, :, t, :] += A; k = np.arange(N)
        for d in range(-2, 3):
            i = t[max(0, -d):T - max(0, d)]; M[i[:, None], k, i[:, None] + d, k] += S1[i, i + d][:, None] * v ** 2 + S2[i, i + d][:, None] * a ** 2
            M[i, :, i + d, :] += SE[i, i + d][:, None, None] * np.einsum('tik,til->tkl', E[i], E[i + d])
        M = M.reshape(T * N, T * N); step = 0
        for _try in range(4):
            dx = _band_solve(M, g.reshape(-1), lam, 2 * N).reshape(T, N); c2 = cost(x - dx)
            if c2 < c: x = x - dx; step = c - c2; c = c2; lam = max(lam / 5, 1e-6); break
            lam *= 10
        if step < 1e-4 * c: break
    return x, c


def _band_solve(M, g, lam, n):
    """Solve (M + lam diag M) x = g for a matrix whose entries stay within one n-sized block of the diagonal."""
    K = len(g); cut = list(range(0, K, n)) + [K]; L = []; y = []
    for i in range(len(cut) - 1):
        s = slice(cut[i], cut[i + 1]); D = M[s, s] + lam * np.diag(np.diag(M[s, s])); r = g[s].copy()
        if i: o = slice(cut[i - 1], cut[i]); E = M[s, o]; Z = np.linalg.solve(L[-1], np.column_stack([E.T, y[-1]])); D = D - E @ Z[:, :-1]; r -= E @ Z[:, -1]
        L.append(D); y.append(r)
    x = np.zeros(K)
    for i in reversed(range(len(L))):
        s = slice(cut[i], cut[i + 1]); r = y[i]
        if i + 1 < len(L): o = slice(cut[i + 1], cut[i + 2]); r = r - M[s, o] @ x[o]
        x[s] = np.linalg.solve(L[i], r)
    return x


def _quats(M, like):
    q = np.array([mx.norm(mx.m3_to_q(m)) for m in M]); s = 1.0 if np.dot(q[0], like) >= 0 else -1.0; q[0] *= s
    for i in range(1, len(q)):
        if np.dot(q[i], q[i - 1]) < 0: q[i] = -q[i]
    return q


def always(clip, sk, handle='sword'):
    """Turn the move into a two-handed one, in place. Returns what it had to move, or None for a body without these bones."""
    if any(n not in sk.names for n in NAMES) or len(clip.times) < 4: return None
    if not isinstance(handle, str): h = tuple(float(x) for x in handle)      # (best, nearest, furthest) place of the left palm up the weapon
    elif handle in HANDLES: h = HANDLES[handle]
    else: raise ValueError(f'unknown handle {handle!r} (sword or pole)')
    b = _Body(clip, sk, h); starts = []
    for turn in np.radians([0, 60, 120, 180, -120, -60]):                    # from which side the hand closes round the handle
        x = np.zeros((b.T, N)); x[:, ROUND] = turn; x[:, ALONG] = b.handle[0]; starts.append(_solve(b, x, 4)[::-1])
    x, c = min((_solve(b, x) for _, x in sorted(starts, key=lambda s: s[0])[:2]), key=lambda s: s[1]); o = b.pose(x); R = b.R; i = b.i; new = {}
    for k, n in enumerate(SPINE): new[n] = o['turns'][k] @ R[i[n]]
    new['Bip01 L Clavicle'] = o['K'] @ R[i['Bip01 L Clavicle']]; new['Bip01 R Clavicle'] = o['C'] @ R[i['Bip01 R Clavicle']]
    # the head keeps looking where it looked: the neck takes half of the chest's turn back, the head the rest of 80%
    new['Bip01 Neck'] = rot(.55 * x[:, CHEST]) @ R[i['Bip01 Neck']]; new['Bip01 Head'] = rot(.2 * x[:, CHEST]) @ R[i['Bip01 Head']]
    new['Bip01 L UpperArm'], new['Bip01 L Forearm'], new['Bip01 L Hand'] = o['LU'], o['LF'], o['LH']
    new['Bip01 R UpperArm'], new['Bip01 R Forearm'], new['Bip01 R Hand'] = o['RU'], o['RF'], o['RH']
    for n, M in new.items():
        p = sk.names[sk.parents[i[n]]]; P = new.get(p, R[sk.parents[i[n]]]); old = clip.tracks.setdefault(i[n], {}); like = old['r'][0] if 'r' in old else sk.rest_q[i[n]]
        old['r'] = _quats(_tr(P) @ M, np.asarray(like))
    if not getattr(clip, 'loose_hold', False): clip.tracks.pop(i[grip.PROP], None)                                    # the hold itself comes from grip.seat
    R2, P2 = world(clip, sk); L, W = i['Bip01 L Hand'], i[grip.PROP]; palm = P2[L] + _ap(R2[L], PALM)
    gap = np.linalg.norm(palm - P2[W] - R2[W][:, :, 1] * x[:, ALONG, None], axis=1); tip = lambda R, P: P[W] + R[W][:, :, 1]
    deg = lambda s: float(np.degrees(np.linalg.norm(x[:, s], axis=1).max())); move = np.linalg.norm(tip(R2, P2) - tip(b.R, b.P), axis=1)
    return {'handle': handle, 'palm_from_weapon_bone_m': [round(float(v), 2) for v in (x[:, ALONG].min(), x[:, ALONG].max())],
            'held_share': round(float((gap < HELD_M).mean()), 3), 'palm_gap_m': [round(float(np.median(gap)), 3), round(float(gap.max()), 3)],
            'chest_turn_max_deg': round(deg(CHEST), 1), 'collar_turn_max_deg': round(deg(COLLAR), 1), 'weapon_turn_max_deg': round(deg(TURN), 1),
            'weapon_shift_max_m': round(float(np.linalg.norm(x[:, SHIFT], axis=1).max()), 3),
            'point_1m_up_the_blade_moved_m': [round(float(np.median(move)), 3), round(float(move.max()), 3)],
            'left_wrist_bend_max_deg': round(float(np.degrees(o['bend'].max())), 1), 'left_hand_twist_max_deg': round(float(np.degrees(np.abs(o['twist']).max())), 1),
            'cost': round(float(c), 2)}
