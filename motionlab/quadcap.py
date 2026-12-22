# PZA's Kenshi Motion Lab - four-legged motion from side-on video tracks onto a Bip01 animal rig. Author: PZA. GPLv3.
"""Side-view point tracks (pixels) -> a solved clip on a Kenshi four-legged skeleton (dog-like: front legs under the neck).

The solve is planar: every bone turns about the animal's left-right axis, so the depth the camera cannot see keeps the
rig's own rest value. Tracks per frame: R rump, W withers, S skull base, N nose, J jaw tip, paws HN HF FN FF (hind / front,
near / far side), optional hocks HNh HFh and wrists FNw FFw. `planted` lists the frame ranges in which a paw is down.
"""
import numpy as np
from . import mathx as mx

FPS = 24.0
FRONT_FLEX = (np.radians(6), np.radians(150)); KNEE_FLEX = (np.radians(12), np.radians(150)); HOCK_FLEX = (np.radians(8), np.radians(140))


def gauss(a, sigma):
    a = np.asarray(a, float)
    if sigma <= 0: return a.copy()
    r = int(3 * sigma + 1); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    p = np.concatenate([np.repeat(a[:1], r, 0), a, np.repeat(a[-1:], r, 0)])
    return np.apply_along_axis(lambda c: np.convolve(c, k, 'valid'), 0, p)


def rot(v, th):
    """(y, z) turned by th about +X (positive = nose down)."""
    c, s = np.cos(th), np.sin(th)
    return np.stack([v[..., 0] * c - v[..., 1] * s, v[..., 0] * s + v[..., 1] * c], -1)


def wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def elev(d): return np.arctan2(d[..., 0], d[..., 1])       # (y, z) -> angle above the horizon ahead


class Rig:
    def __init__(self, model):
        sk = model.skeleton; self.sk = sk; self.W0 = sk.world_rest()
        self.ix = {n.replace('Bip01 ', ''): i for i, n in enumerate(sk.names)}; self.order = sk.order()
        self.p = self.W0[:, :3, 3]
        self.floor = float(model.verts[:, 1].min())
        yz = lambda n: self.p[self.ix[n]][1:]
        self.yz = yz
        V = model.verts; dom = model.joints[np.arange(len(V)), model.weights.argmax(1)]
        def top(z, w=.05):
            s = V[np.abs(V[:, 2] - z) < w]; return s[s[:, 1].argmax()][1:]
        self.R, self.Wt, self.S = top(-0.65), top(0.45), top(0.75)
        self.N = V[dom == self.ix['Head']]; self.N = self.N[self.N[:, 2].argmax()][1:]


def _tracks(rig, c):
    """Pixels -> metres in the model's side plane (y up from the floor, z ahead)."""
    T = {k: np.array(v, float) for k, v in c['tracks'].items()}
    F = np.arange(c['start'], c['end'] + 1); S = c['px_per_m']; n = len(F)
    if c['pan'] == 'rock': pan = -2.1 * (F - c['start'])
    elif c['pan'] == 'camera': pan = np.zeros(n)            # the tracks come steadied (tools/quad_flow.py)
    else: pan = gauss(T[c['pan']][:, 0], 1.0)
    span = T['S'] - T['R']
    if c['yaw'] == 'length':                                # the back's true length is known: what is missing is turn
        cs = np.clip(np.abs(span[:, 0]) / np.sqrt(np.maximum(c['trunk_px'] ** 2 - span[:, 1] ** 2, 1)), .4, 1)
        cs = gauss(cs, 1.5)
    else: cs = np.full(n, np.cos(np.radians(c['yaw'])))
    sn = np.sqrt(1 - cs ** 2)
    gr = {}
    for k in ('HN', 'HF', 'FN', 'FF'):                      # floor line of each paw's own lane, from its planted frames
        on = np.zeros(n, bool)
        for a, b in c['planted'][k]: on |= (F >= a) & (F <= b)
        if c['pan'] in ('rock', 'camera'): base = np.zeros(n)
        else: base = gauss(T['HN'][:, 1], 1.0)
        gr[k] = (base + np.interp(F, F[on], (T[k][:, 1] - base)[on]), on)
    hind = (gr['HN'][0] + gr['HF'][0]) / 2; fore = (gr['FN'][0] + gr['FF'][0]) / 2
    floor = {'R': hind, 'W': fore, 'S': fore, 'N': fore, 'J': fore}
    lat = {'HN': .42, 'HF': -.42, 'FN': .39, 'FF': -.39}
    out = {}
    for k, v in T.items():
        lane = k[:2] if k[0] in 'HF' else None
        g = gr[lane][0] if lane else floor[k]
        z = c['dir'] * (v[:, 0] - pan) / S
        if lane: z = z + lat[lane] * sn
        out[k] = np.stack([(g - v[:, 1]) / S, z / cs], 1)
    hind_rest = np.mean([rig.yz('%s Toe0Nub' % s)[1] for s in 'LR'])       # the hind feet start where the rig stands
    z0 = hind_rest - np.mean([out[k][gr[k][1]][0, 1] for k in ('HN', 'HF')])
    for k in out: out[k][:, 1] += z0
    return out, {k: v[1] for k, v in gr.items()}, np.degrees(np.arccos(cs))


def _chain(p0, segs, phi0, target, want, w_want, joint=None, limits=(), prev=None):
    """Planar chain: segment vectors `segs` (rest) turned by theta each. Gauss-Newton on tip + soft wishes."""
    th = np.array(want if prev is None else prev, float); segs = np.asarray(segs)
    def res(t):
        pts = p0 + np.cumsum(np.array([rot(s, a) for s, a in zip(segs, t)]), 0)
        r = list(60 * (pts[-1] - target)) + list(np.asarray(w_want) * wrap(t - want))
        if prev is not None: r += list(1.2 * (t - prev))
        if joint is not None: r += list(12 * (pts[joint[0]] - joint[1]))
        for i, j, sg, lo, hi in limits:                     # flex between two segments stays inside the joint's range
            f = sg * wrap((phi0[j] - t[j]) - (phi0[i] - t[i]))
            r.append(25 * (max(0, lo - f) + max(0, f - hi)))
        return np.array(r)
    r = res(th); lam = 1e-2
    for _ in range(40):
        J = np.stack([(res(th + 1e-5 * e) - r) / 1e-5 for e in np.eye(len(th))], 1)
        d = np.linalg.solve(J.T @ J + lam * np.eye(len(th)), -J.T @ r); d = np.clip(d, -.4, .4)
        rn = res(th + d)
        if rn @ rn < r @ r:
            th, r, lam = th + d, rn, lam * .4
            if np.abs(d).max() < 1e-5: break
        else: lam *= 6
    pts = p0 + np.cumsum(np.array([rot(s, a) for s, a in zip(segs, th)]), 0)
    return th, float(np.linalg.norm(pts[-1] - target))


def _smooth01(u): u = np.clip(u, 0, 1); return u * u * u * (u * (6 * u - 15) + 10)


def solve(model, c, pre=5, post=10):
    """Solved again until every planted paw stands where the rig's leg can reach it."""
    pull = {}
    for _ in range(8):
        sol = _solve(model, c, pre, post, pull)
        if not sol['short'] and not sol['off']: break
        for k, v in sol['off'].items(): pull.setdefault(k, set()).update(v)
        for lg, d in sol['short'].items():
            for i, dz in d.items(): pull.setdefault(lg, {}); pull[lg][i] = pull[lg].get(i, 0) + dz * 1.05
    return sol


def _solve(model, c, pre, post, pull):
    """-> dict(world [n, bones, 4, 4], fps, report...). Starts and ends in the rig's own rest stance (as Kenshi's attacks do)."""
    rig = Rig(model); X, on, yaw = _tracks(rig, c); ix = rig.ix; n = len(X['R'])
    sm = {k: gauss(v, .8) for k, v in X.items()}
    # ---- body angles; the video animal stands with another back line than the rig, so the back is taken relative to its stance
    base_rw, base_ws = c.get('stance_deg', (-5.0, -5.0))
    d = lambda a, b: elev(sm[b] - sm[a])
    rest = lambda a, b: elev(b - a)
    spine = -(d('R', 'W') - np.radians(base_rw)); neck = -(d('W', 'S') - np.radians(base_ws))
    neck = np.clip(neck, spine - .7, spine + .9)
    head = -wrap(d('S', 'N') - rest(rig.S, rig.N))
    ax = sm['N'] - sm['S']; L = np.linalg.norm(ax, axis=1, keepdims=True); e = ax / L
    down = np.stack([-np.abs(e[:, 1]), np.sign(e[:, 1]) * e[:, 0]], 1); hinge = sm['S'] + .35 * ax + .22 * L * down
    gape = wrap(elev(sm['N'] - hinge) - elev(sm['J'] - hinge)); gape = np.clip(gape - np.percentile(gape, 3), 0, np.radians(60))
    chest = .6 * spine + .4 * neck; mid = .8 * spine + .2 * chest
    # ---- where the hips are: the rump and withers marks, kept as offsets from the animal's own standing height
    dy = c.get('height_shift', .10)
    def body(i):
        hip = rig.yz('Pelvis'); th = {'Spine': spine[i], 'Spine1': mid[i], 'Spine2': chest[i], 'Neck': neck[i], 'Head': head[i]}
        P = {'Spine': hip + rot(rig.yz('Spine') - hip, spine[i])}
        for a, b in (('Spine', 'Spine1'), ('Spine1', 'Spine2'), ('Spine2', 'Neck'), ('Neck', 'Head')):
            P[b] = P[a] + rot(rig.yz(b) - rig.yz(a), th[a])
        r = P['Spine'] + rot(rig.R - rig.yz('Spine'), spine[i]); w = P['Spine2'] + rot(rig.Wt - rig.yz('Spine2'), chest[i])
        s = P['Neck'] + rot(rig.S - rig.yz('Neck'), neck[i])
        tr = sm['R'][i] + [rig.floor + dy, 0]; tw = sm['W'][i] + [rig.floor + dy, 0]
        return th, P, ((tr - r) + (tw - w)) / 2, (r, w, s)
    shift = gauss(np.array([body(i)[2] for i in range(n)]), .7)
    # ---- paws: planted = locked where it stands
    near, far = ('R', 'L') if c['near'] == 'R' else ('L', 'R')
    legs = {'H' + near: 'HN', 'H' + far: 'HF', 'F' + near: 'FN', 'F' + far: 'FF'}
    N = pre + n + post; fr = np.clip(np.arange(N) - pre, 0, n - 1)
    ease = np.ones(N); ease[:pre] = _smooth01(np.arange(pre) / pre); ease[pre + n:] = 1 - _smooth01((np.arange(post) + 1) / post)
    end_z = 0.0
    paws = {}
    for lg, k in legs.items():
        tip = sm[k].copy(); tip[:, 0] = np.maximum(tip[:, 0], 0)
        q = on[k] & ~np.isin(np.arange(n), list(pull.get('off' + lg, ()))); i = 0
        while i < n:
            if q[i]:
                j = i
                while j + 1 < n and q[j + 1]: j += 1
                z = np.median(tip[i:j + 1, 1])
                p_ = [v for f, v in pull.get(lg, {}).items() if i <= f <= j]
                if p_: z += max(p_, key=abs)
                tip[i:j + 1] = [0, z]; i = j + 1
            else: i += 1
        raw = gauss(np.maximum(sm[k], [0, -np.inf]), .7); i = 0
        while i < n:                                         # the path in the air is bent to leave and meet the planted spots
            if q[i]: i += 1; continue
            j = i
            while j + 1 < n and not q[j + 1]: j += 1
            seg = raw[i:j + 1].copy(); L = j - i + 2; f = np.arange(1, L) / L
            a = tip[i - 1] - raw[i - 1] if i else np.zeros(2); b = tip[j + 1] - raw[j + 1] if j + 1 < n else np.zeros(2)
            m_ = min(.5, 8 / L)
            seg += np.outer(1 - _smooth01(f / m_), a) + np.outer(_smooth01((f - 1 + m_) / m_), b)
            seg[:, 0] = np.maximum(seg[:, 0], .004); tip[i:j + 1] = seg; i = j + 1
        air_ = gauss(tip, .8); tip = np.where(q[:, None], tip, air_)
        paws[lg] = (tip, q)
    rest_tip = lambda lg: rig.yz(('%s Finger0Nub' if lg[0] == 'F' else '%s Toe0Nub') % lg[1])
    end_z = float(np.mean([paws[l][0][-1, 1] - rest_tip(l)[1] for l in paws if l[0] == 'H']))
    # ---- frames
    Wd = []; prev = {}; short = {}; off = {}; miss = {l: [] for l in paws}; px = []
    ear = {}
    for t in range(N):
        i = fr[t]; e_ = ease[t]; th, P, _, lm = body(i); sh = shift[i]
        back = 0.0 if t < pre else end_z
        A = {b: v * e_ for b, v in th.items()}
        hip = rig.yz('Pelvis') + e_ * sh + (1 - e_) * np.array([0, back])
        Pp = {'Bip01': hip, 'Pelvis': hip, 'Spine': hip + rot(rig.yz('Spine') - rig.yz('Pelvis'), A['Spine'])}
        for a, b in (('Spine', 'Spine1'), ('Spine1', 'Spine2'), ('Spine2', 'Neck'), ('Neck', 'Head')):
            Pp[b] = Pp[a] + rot(rig.yz(b) - rig.yz(a), A[a])
        ang = {'Bip01': A['Spine'], 'Pelvis': A['Spine'], **A}
        ang['Ponytail1'] = A['Head'] + gape[i] * e_
        for lg, (tip, q) in paws.items():
            s = lg[1]; front = lg[0] == 'F'; r0 = rest_tip(lg)
            tg = tip[i] + [r0[0], 0]
            if t < pre or t >= pre + n:                     # small steps, diagonal pairs one after the other
                u = 1 - ease[t] if t >= pre + n else ease[t]
                k_ = (t - pre - n + 1) / post if t >= pre + n else t / pre
                first = lg in ('H' + near, 'F' + far); u = _smooth01((k_ - (0 if first else .35)) / .65)
                A0, B0 = (r0, tip[0] + [r0[0], 0]) if t < pre else (tip[-1] + [r0[0], 0], r0 + [0, end_z])
                tg = A0 + (B0 - A0) * u; tg = tg + [np.sin(np.pi * u) * min(.09, .35 * abs(B0[1] - A0[1])), 0]
            J = [s + ' ' + x for x in (('Clavicle', 'UpperArm', 'Forearm', 'Hand') if front else ('Thigh', 'Calf', 'Foot', 'Toe0'))]
            nub = s + (' Finger0Nub' if front else ' Toe0Nub'); segs = [rig.yz(J[a + 1]) - rig.yz(J[a]) for a in range(3)]
            phi0 = [np.arctan2(v[1], -v[0]) for v in segs]; pawv = r0 - rig.yz(J[3])
            h = max(tg[0] - r0[0], 0); air = _smooth01(h / .25)
            base = Pp['Spine2'] + rot(rig.yz(J[0]) - rig.yz('Spine2'), A['Spine2']) if front else Pp['Spine'] + rot(rig.yz(J[0]) - rig.yz('Spine'), A['Spine'])
            jn = None; lane = legs[lg]
            paw = 0.0
            if front:
                want_dir = np.arctan2(tg[1] - base[1], -(tg[0] - base[0])); r_dir = np.arctan2((r0 - rig.yz(J[0]))[1], -(r0 - rig.yz(J[0]))[0])
                sw = -wrap(want_dir - r_dir)
                if lane + 'w' in sm and air > 0:             # paw's own angle, measured wrist -> toes
                    paw = air * -wrap(elev(sm[lane][i] - sm[lane + 'w'][i]) - elev(pawv))
                    paw = float(np.clip(paw, sw - .5, sw + 1.3))
                want = [.55 * sw + .15 * A['Spine2'], sw, sw]; ww = [3.0, .8, .8]
                lim = [(1, 2, 1, *FRONT_FLEX)]
            else:
                want_dir = np.arctan2(tg[1] - base[1], -(tg[0] - base[0])); r_dir = np.arctan2((r0 - rig.yz(J[0]))[1], -(r0 - rig.yz(J[0]))[0])
                sw = -wrap(want_dir - r_dir); paw = air * .7
                want = [sw + .2 * A['Spine'], sw, sw]; ww = [1.2, .8, .8]
                lim = [(0, 1, -1, *KNEE_FLEX), (1, 2, 1, *HOCK_FLEX)]
            reach = .965 * sum(np.linalg.norm(v) for v in segs); down_ = h < 1e-6 and pre <= t < pre + n
            tj = tg - rot(pawv, paw)
            if h < 1e-6 and np.linalg.norm(tj - base) > .93 * reach:      # out of reach on a flat paw: roll up onto the toes
                for r_ in np.radians(np.arange(0, 66, 2.0)):
                    tj = tg - rot(pawv, r_); paw = float(r_)
                    if np.linalg.norm(tj - base) <= .93 * reach: break
            if 'p' + lg in prev:                # the roll itself moves smoothly, always about the toes
                paw = prev['p' + lg] + float(np.clip(paw - prev['p' + lg], -.35, .35)); tj = tg - rot(pawv, paw)
            prev['p' + lg] = paw
            far_ = np.linalg.norm(tj - base)
            if h < 1e-6 and far_ > reach:                    # still out of reach: noted, and planted nearer in the next pass
                dz = np.sqrt(max(reach ** 2 - (base[0] - tj[0]) ** 2, 0)); z_ = base[1] + np.clip(tj[1] - base[1], -dz, dz)
                if down_ and base[0] - tj[0] > reach - .01: off.setdefault('off' + lg, set()).add(int(i))   # shoulder too high: it lifts
                elif down_: short.setdefault(lg, {})[int(i)] = z_ - tj[1]
                tj = np.array([tj[0], z_])
            elif h >= 1e-6 and far_ > .9 * reach:            # in the air the target is eased in, never snapped straight
                soft = .9 * reach; tj = base + (tj - base) * (soft + (reach - soft) * np.tanh((far_ - soft) / (reach - soft))) / far_
            sol, m = _chain(base, segs, phi0, tj, np.array(want), ww, jn, lim, prev.get(lg)); prev[lg] = sol; miss[lg].append(m)
            pts = base + np.vstack([[0, 0], np.cumsum([rot(v, a) for v, a in zip(segs, sol)], 0)])
            for a in range(3): Pp[J[a]] = pts[a]; ang[J[a]] = sol[a]
            Pp[J[3]] = pts[3]; ang[J[3]] = paw
            for b in ((s + ' Finger0',) if front else (s + ' Toe01',)): ang[b] = paw
        # ears hang: a damped pendulum per bone, driven by how the head moves
        for side in ('left', 'right'):
            par = 'Head'
            for b in ('ear_%s1' % side, 'ear_%s2' % side):
                Pp[b] = Pp[par] + rot(rig.yz(b) - rig.yz(par), ang[par])
                st = ear.setdefault(b, [0.0, 0.0, Pp[b].copy(), np.zeros(2)])
                v = (Pp[b] - st[2]) * FPS if t else np.zeros(2); acc = np.clip((v - st[3]) * FPS, -60, 60) if t > 1 else np.zeros(2)
                pull = -np.arctan2(-acc[1] * .5, 9.8 + max(acc[0] * .5, -6))
                for _ in range(8):
                    st[1] += (90 * wrap(pull - st[0]) - 9 * st[1]) / FPS / 8; st[0] += st[1] / FPS / 8
                st[2], st[3] = Pp[b].copy(), v
                ang[b] = float(np.clip(st[0], ang['Head'] - 1.0, ang['Head'] + 1.0)) * e_ + (1 - e_) * 0; par = b
        W = [None] * len(rig.sk)
        for b in rig.order:
            nm = rig.sk.names[b].replace('Bip01 ', ''); pb = rig.sk.parents[b]
            a = ang.get(nm); D = np.eye(4)
            if a is None: D[:3, :3] = W[pb][:3, :3] @ rig.W0[pb][:3, :3].T; a_known = False
            else: D[:3, :3] = mx.q_to_m3(mx.q_axis_angle([1, 0, 0], a))
            M = np.eye(4); M[:3, :3] = D[:3, :3] @ rig.W0[b][:3, :3]
            if nm in Pp: M[:3, 3] = [rig.p[b][0], *Pp[nm]]
            else:
                Dp = W[pb][:3, :3] @ rig.W0[pb][:3, :3].T; M[:3, 3] = W[pb][:3, 3] + Dp @ (rig.p[b] - rig.p[pb])
            W[b] = M
        Wd.append(W)
    return dict(world=np.array(Wd), fps=FPS, pre=pre, n=n, travel=end_z, yaw=yaw, miss={k: np.array(v) for k, v in miss.items()},
                paws=paws, legs=legs, short=short, off=off, deg={k: np.degrees(v) for k, v in dict(spine=spine, neck=neck, head=head, gape=gape).items()},
                tracks=sm, rig=rig)


def tracks_for_kenshi(sol, skel_path):
    """-> {handle: [(time, key q xyzw, key t in Kenshi units)]}, keys relative to the bind pose (what Ogre plays)."""
    from .kenshi_export import bind_pose, UNITS
    bind = bind_pose(skel_path); sk = sol['rig'].sk; out = {}
    for b, nm in enumerate(sk.names):
        h, bt, bq, _ = bind[nm]; keys = []; last = None
        for f, W in enumerate(sol['world']):
            L = W[b] if sk.parents[b] < 0 else np.linalg.inv(W[sk.parents[b]]) @ W[b]
            q = mx.norm(mx.q_mul(mx.q_conj(bq), mx.m3_to_q(L[:3, :3])))
            if (last is not None and q @ last < 0) or (last is None and q[3] < 0): q = -q
            last = q; keys.append((f / sol['fps'], tuple(map(float, q)), tuple(float(x) for x in (L[:3, 3] - bt) * UNITS)))
        out[h] = keys
    return out
