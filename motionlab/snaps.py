# PZA's Kenshi Motion Lab - one-frame jumps of hands and feet: measure them, and never let a repair make them.
# Author: PZA. Licence: GPLv3 or later.
"""A repair works on one bone at a time, in that bone's own frame; what the eye sees is the hand. These helpers follow the
hands and feet through the world, so a repair that makes a hand jump can be undone (`worse`) or eased (`ease_arms`)."""
import numpy as np

from . import mathx as mx

ENDS = ("l_hand", "r_hand", "l_foot", "r_foot")
FLOOR_M = 0.30     # a change of the step below this (metres per frame, per frame) is never called a jump: fast swings have it


def _mul(a, b):
    ax, ay, az, aw = a.T; bx, by, bz, bw = b.T
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], 1)


def _rot(q, v):
    u = q[:, :3]; return v + 2.0 * np.cross(u, np.cross(u, v) + q[:, 3:] * v)


def path(clip, sk, bone, i0=0, i1=None):
    """World place of a bone in frames i0..i1 (bones that scale are not followed: people have none)."""
    i1 = len(clip.times) if i1 is None else i1; n = i1 - i0
    p = np.zeros((n, 3)); b = bone
    while b >= 0:
        tr = clip.tracks.get(b, {})
        t = np.asarray(tr["t"][i0:i1], float) if "t" in tr else np.tile(np.asarray(sk.rest_t[b], float), (n, 1))
        q = np.asarray(tr["r"][i0:i1], float) if "r" in tr else np.tile(np.asarray(sk.rest_q[b], float), (n, 1))
        p = t + _rot(q, p); b = sk.parents[b]
    return p


def jumps(clip, sk, bone, i0=0, i1=None):
    """How much the bone's step changes at each frame (metres per frame, per frame); 0 at both ends."""
    p = path(clip, sk, bone, i0, i1); a = np.zeros(len(p))
    if len(p) > 2: a[1:-1] = np.linalg.norm(np.diff(p, 2, axis=0), axis=1)
    return a


def ends(sk):
    from . import reference
    r = reference.roles(sk); return [r[k] for k in ENDS if k in r]


def _below(sk, bone, end):
    while end >= 0:
        if end == bone: return True
        end = sk.parents[end]
    return False


def worst(clip, sk, i0, i1, bone=None):
    """The biggest jump per hand / foot around frames i0..i1 (only those hanging off `bone`, when given)."""
    a, b = max(0, i0 - 3), min(len(clip.times), i1 + 3)
    return np.array([jumps(clip, sk, e, a, b).max() for e in ends(sk) if bone is None or _below(sk, bone, e)])


def worse(before, after):
    return bool(after.max() > max(FLOOR_M, 1.1 * before.max()))      # the worst one counts: a repair may cost a foot a little


def _blur(q, w, sigma):
    """Rotations averaged over neighbouring frames, as much as w (0..1) says; the first and last frame stay."""
    T = len(q); s = np.sign(np.sum(q[1:] * q[:-1], axis=1)); s[s == 0] = 1.0; q = q * np.concatenate([[1.0], np.cumprod(s)])[:, None]
    r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    m = np.stack([np.convolve(np.pad(q[:, i], r, mode="edge"), k, mode="valid") for i in range(4)], 1)
    w = w.copy(); w[0] = w[-1] = 0.0; m = q + (m - q) * w[:, None]
    return m / np.linalg.norm(m, axis=1, keepdims=True)


def _blur_limb(q, rest, axis, w, sigma):
    """_blur, but the turn about the bone's own length is averaged as an angle: from -108 to +80 degrees a shoulder goes
    through 0, never the shorter way over 180, which no shoulder can do (and the joint-limit repair would undo)."""
    from . import anatomy_critic as ac
    inv = mx.q_conj(rest); D = [ac.swing_twist_decompose(mx.q_mul(inv, x), axis) for x in q]
    s = _blur(np.array([d[0] for d in D]), w, sigma); tw = np.array([d[2] for d in D])
    r = int(np.ceil(3 * sigma)); k = np.exp(-0.5 * (np.arange(-r, r + 1) / sigma) ** 2); k /= k.sum()
    v = w.copy(); v[0] = v[-1] = 0.0; tw = tw + (np.convolve(np.pad(tw, r, mode="edge"), k, mode="valid") - tw) * v
    return np.array([mx.norm(mx.q_mul(rest, mx.q_mul(a, mx.q_axis_angle(axis, float(b))))) for a, b in zip(s, tw)])


def ease_arms(clip, sk, before, repair, violations, rounds=5):
    """After the joint-limit repair: where a hand jumps more than it did `before` (jumps() per hand), ease that arm there and
    run `repair` again. Keeps the best round that breaks no more joint limits than now. Returns a small report."""
    from . import anatomy_critic as ac, reference
    axes = ac._bone_axes(sk); roles = reference.roles(sk); arms = {s: [roles[k] for k in (s + "_clavicle", s + "_shoulder", s + "_elbow", s + "_hand") if k in roles] for s in "lr"}
    copy = lambda: {b: {k: np.array(v) for k, v in tr.items()} for b, tr in clip.tracks.items()}
    def state(): return {s: jumps(clip, sk, a[-1]) for s, a in arms.items() if a}
    def score(j): return max(float((x - np.maximum(FLOOR_M, 1.1 * before[s])).max()) for s, x in j.items())
    now = state(); first = {s: round(float(x.max()), 3) for s, x in now.items()}; best = (score(now), copy()); limit = violations(); used = 0
    for i in range(rounds):
        if best[0] <= 0: break
        for s, x in now.items():
            bad = x > np.maximum(FLOOR_M, 1.1 * before[s])
            if not bad.any(): continue
            w = np.convolve(np.pad(bad.astype(float), 6), np.ones(7 + 2 * i), mode="same")[6:-6].clip(0, 1)
            w = np.convolve(np.pad(w, 6, mode="edge"), np.array([1, 2, 3, 2, 1]) / 9.0, mode="same")[6:-6]
            for b in arms[s]:
                if "r" in clip.tracks.get(b, {}): clip.tracks[b]["r"] = _blur_limb(np.asarray(clip.tracks[b]["r"], float), np.asarray(sk.rest_q[b], float), axes[b], w, 1.0 + 0.5 * i)
        repair(); now = state(); c = score(now)
        if c < best[0] and violations() <= limit: best = (c, copy()); used = i + 1
    clip.tracks.clear(); clip.tracks.update(best[1])
    return {"rounds": used, "hand_jump_before_m": first, "hand_jump_after_m": {s: round(float(x.max()), 3) for s, x in state().items()}}
