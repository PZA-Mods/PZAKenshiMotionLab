# PZA's Kenshi Motion Lab - the time of an attack. Author: PZA. GPLv3 or later.
#
# A fight clip from another game is made for that game's clock: the blow lands early, a pose is held after it, and a walk back to
# the guard fills the rest, while the swing itself is so fast that two or three keys carry it. Kenshi plays one clip per blow, at the
# speed the record names, and its own attacks (measured 2026-12-23) land at 0.4-0.8 of 1-1.7 s with the blade at 20-25 m/s.
# Here a clip gets a new clock: fast parts are stretched until blade, hands and hips stay near the game's own speed, still parts are
# drawn together, the rest after the blow is cut to a set length, and the keys are laid out again on a smooth curve. The path of
# every bone stays as it was, so feet that stand still stand still.
import numpy as np
from . import grip, mathx as mx, reference, two_hands as th

LENGTH = dict(katana=1.0, sabre=.95, hacker=.85, blunt=.75, heavy=1.35, polearm=1.7)      # metres of blade past the hand
BLADE, HAND, FOOT, HIPS = 24.0, 9.0, 11.0, 5.5                                            # m/s: the fastest a clip may move them
CALM = .6                                                                                 # the way back to the guard goes at this share of those
# What makes a weapon heavy is not a slow swing (that looks like a swing under water) but where the time goes: a long way up, a blow that
# gains speed until it lands, a dead stop with the body still under it, and a slow lift back. blade: m/s at the blow; hold: seconds of rest after it.
FEEL = dict(heavy=dict(before=1.05, after=1.15, blade=32.0, hold=.22, hand=13.0), polearm=dict(before=.9, after=.95, blade=30.0, hold=.12, hand=12.0), blunt=dict(before=.95, after=1.0, blade=24.0, hold=.16, hand=12.0))
QUIET, STRETCH = .45, 3.6                                                                 # shortest and longest second, in seconds
AIR = 1.2                                                                                 # and the longest one with both feet off the ground


def _gauss(a, s):
    r = max(1, int(3 * s)); k = np.exp(-.5 * (np.arange(-r, r + 1) / s) ** 2); return np.convolve(np.pad(a, r, mode='edge'), k / k.sum(), 'valid')


def speeds(clip, sk, kind=None):
    """What strikes: {'blade'|'l_hand'|...: m/s per frame}, hands, feet and hips of the clip."""
    R, P = th.world(clip, sk); ro = reference.roles(sk); t = clip.times; g = lambda p: np.linalg.norm(np.gradient(p, t, axis=0), axis=1)
    o = {k: g(P[ro[k]]) for k in ('l_hand', 'r_hand', 'l_foot', 'r_foot', 'hips')}
    if kind in LENGTH: p = sk.names.index(grip.PROP); o['blade'] = g(P[p] + R[p][:, :, 1] * LENGTH[kind])
    return o


def _between(clip, sk, kind=None):
    """The same between two frames, along the arc a turning blade makes and not the chord (a swing can turn 100 degrees in one frame)."""
    R, P = th.world(clip, sk); ro = reference.roles(sk); dt = np.diff(clip.times); o = {k: np.linalg.norm(np.diff(P[ro[k]], axis=0), axis=1) / dt for k in ('l_hand', 'r_hand', 'l_foot', 'r_foot', 'hips')}
    if kind in LENGTH:
        p = sk.names.index(grip.PROP); d = R[p][:, :, 1]; tip = P[p] + d * LENGTH[kind]; a = np.arccos(np.clip((d[1:] * d[:-1]).sum(-1), -1, 1))
        o['blade'] = np.linalg.norm(np.diff(tip, axis=0), axis=1) / dt * np.maximum(1, (a / 2) / np.maximum(np.sin(a / 2), 1e-6))
    return o


def airborne(clip, sk, over=.22):
    """Per frame: both feet more than over metres above where they stand in this clip."""
    ro = reference.roles(sk); P = th.world(clip, sk)[1]; a = np.stack([P[ro[k]][:, 1] for k in ('l_foot', 'r_foot')]); low = np.percentile(a, 10, axis=1)
    return (a > low[:, None] + over).all(0)


def strikes(clip, sk, kind=None, share=.6, apart=.25):
    """When blows land, best guess: where the striking part is fastest. A second peak counts from share of the first on, apart seconds away."""
    o = speeds(clip, sk, kind); t = clip.times
    v = o['blade'] if 'blade' in o else np.max([o[k] for k in ('l_hand', 'r_hand', 'l_foot', 'r_foot')], 0)
    v = _gauss(v, 1.0); v[:2] = v[-2:] = 0; top = v.max(); out = []
    for i in sorted((i for i in range(1, len(v) - 1) if v[i] >= v[i - 1] and v[i] > v[i + 1] and v[i] > share * top), key=lambda i: -v[i]):
        if all(abs(t[i] - t[j]) > apart for j in out): out.append(i)
    return [float(t[i]) for i in sorted(out)]


def _spline(t, y, q):
    """Cubic through every key (Catmull-Rom on uneven times), y (n, k)."""
    m = np.gradient(y, t, axis=0); k = np.clip(np.searchsorted(t, q, 'right') - 1, 0, len(t) - 2); h = (t[k + 1] - t[k])[:, None]; u = (q - t[k])[:, None] / h
    return (2 * u ** 3 - 3 * u ** 2 + 1) * y[k] + (u ** 3 - 2 * u ** 2 + u) * h * m[k] + (3 * u ** 2 - 2 * u ** 3) * y[k + 1] + (u ** 3 - u ** 2) * h * m[k + 1]


def retime(clip, sk, kind=None, part=None, before=None, after=None, hold=None, fps=60, blade=None, hand=None, foot=FOOT, hips=HIPS, blows=None):
    """Give the clip its new clock, in place. part: (from, to) seconds of the clip to keep; before, after: seconds up to the first blow and
    past the last one it is drawn together to, where the speeds allow it. blows: which moments (seconds of the source) are blows, where the fastest
    moment is not (a wind-up, a turn). Time in the air keeps its own speed: a slowed jump floats. Returns {'hits': [...], 'length': ...} in the new time."""
    g = FEEL.get(kind, {}); before, after, hold, blade, hand = (w if w is not None else g.get(n, d) for n, w, d in (('before', before, .75), ('after', after, .8), ('hold', hold, 0.0), ('blade', blade, BLADE), ('hand', hand, HAND)))
    t0 = clip.times
    if part:
        a, b = part; keep = (t0 >= a - 1e-6) & (t0 <= b + 1e-6)
        if keep.sum() < 6: raise ValueError(f'nothing left of the clip between {a} and {b} s')
        clip.times = t0[keep] - t0[keep][0]
        for tr in clip.tracks.values():
            for k in tr: tr[k] = np.asarray(tr[k])[keep]
    t = clip.times; dt = np.diff(t); hit = strikes(clip, sk, kind) if blows is None else [b - (part[0] if part else 0) for b in blows]; o = _between(clip, sk, kind)
    need = np.max([o['hips'] / hips] + [o[k] / hand for k in ('l_hand', 'r_hand')] + [o[k] / foot for k in ('l_foot', 'r_foot')] + ([o['blade'] / blade] if 'blade' in o else []), 0)
    m = .5 * (t[1:] + t[:-1]); need = np.where(m > hit[-1] + .12, need / CALM, need); need = np.minimum(STRETCH, np.maximum(need, np.minimum(np.r_[need[1:], 0], np.r_[0, need[:-1]])))
    # One swing is stretched by one number. Slowing only its fastest frames would take the acceleration out of it.
    v = o['blade'] if 'blade' in o else np.max([o[k] for k in ('l_hand', 'r_hand', 'l_foot', 'r_foot')], 0); one = need.copy(); rest = np.zeros(len(m))
    for h in hit:
        k = int(np.argmin(np.abs(m - h))); a = b = k; top = v[max(0, k - 2):k + 3].max()
        while a > 0 and v[a - 1] > .15 * top and h - m[a - 1] < .4: a -= 1
        while b < len(m) - 1 and v[b + 1] > .15 * top and m[b + 1] - h < .3: b += 1
        one[a:b + 1] = np.maximum(one[a:b + 1], need[a:b + 1].max())
        if hold and b + 1 < len(m):                                    # the still moment right after the blow
            c = min(len(m), b + 1 + max(3, int(round(.10 / dt[0])))); rest[b + 1:c] = hold / max(dt[b + 1:c].sum(), 1e-6)
    need = one; rest = np.minimum(rest, STRETCH); up = airborne(clip, sk); up = up[1:] & up[:-1]; soft = _gauss(up.astype(float), 2.0)
    def clock(fa, fb):                                                 # new seconds per old second: never under need, quiet parts shortened
        f = np.where(m < hit[0] - .12, fa, np.where(m > hit[-1] + .12, fb, 1.0)); s = np.maximum(np.maximum(f, need), rest); s = s + (np.clip(s, 1.0, AIR) - s) * np.where(up, 1.0, soft)
        wide = np.maximum(s, np.maximum(np.r_[s[1:], s[-1]], np.r_[s[0], s[:-1]])); return np.where(up, s, np.maximum(_gauss(wide, 1.5), s))
    def fit(side, goal):
        lo, hi = QUIET, 1.0
        for _ in range(12):
            f = .5 * (lo + hi); s = clock(*((f, 1.0) if side == 0 else (1.0, f))) * dt; w = m < hit[0] if side == 0 else m > hit[-1]
            if s[w].sum() > goal: hi = f
            else: lo = f
        return .5 * (lo + hi)
    s = clock(fit(0, before), fit(1, after)); T = np.concatenate([[0], np.cumsum(s * dt)]); at = lambda x: float(np.interp(x, t, T))
    n = max(6, int(round(T[-1] * fps))); q = np.linspace(0, T[-1], n + 1)
    for tr in clip.tracks.values():
        for k in tr:
            y = np.asarray(tr[k], float)
            if k == 'r':
                y = y.copy()
                for i in range(1, len(y)):
                    if np.dot(y[i], y[i - 1]) < 0: y[i] = -y[i]
            y = _spline(T, y, q); tr[k] = y / np.linalg.norm(y, axis=1, keepdims=True) if k == 'r' else y
    clip.times = q; new = [at(x) for x in hit]; v = speeds(clip, sk, kind)
    return {'hits': [round(x, 3) for x in new], 'hits_moved_from': [round(x, 2) for x in hit], 'length': round(float(q[-1]), 3), 'was': round(float(t0[-1]), 3),
            'fastest': {k: round(float(x.max()), 1) for k, x in v.items()}, 'stretch_max': round(float(s.max()), 2), 'quiet_min': round(float(s.min()), 2)}
