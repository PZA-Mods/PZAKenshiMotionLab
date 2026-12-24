# PZA's Kenshi Motion Lab - knees and elbows are hinges: put them back on their one axis without moving the limb.
# Author: PZA. Licence: GPLv3 or later.
"""Hinge repair.

Kenshi's knees and elbows turn about one axis only (0.00 degrees off it in every frame of the game's own clips).
A leg solved by IK or copied from another rig has hip, knee and ankle in the right places but may get there with
the thigh rolled about its own length, so the knee bends about some other axis: on the body the kneecap points to
the side while the leg bends forward.

For each limb (thigh / shin / foot, upper arm / forearm / hand) and each frame this keeps the three joints where
they are and
  1. rolls the upper bone about its own length until the hinge axis is square to the plane the limb bends in,
  2. makes the lower bone a pure bend about the hinge axis,
  3. gives the end bone (foot, hand) back the facing it had in the world, so a held weapon does not move.
Of the two rolls that fit, the one that bends the way Kenshi bends that joint is taken. Where the limb is nearly
straight the plane is not defined: there the roll is carried across from the bent frames on either side.

Knee over toes (`knees='toes'`). The steps above keep the knee where the solve put it, so a knee that points one
way over a foot that points another leaves its twist in the ankle. A real shin turns little against the thigh, so
this first swings the knee sideways about the line from hip to ankle until it points where the toes point, give or
take `KNEE_FREE` degrees. Hip, ankle and the foot's facing do not move: only the knee does, by a few centimetres.
It lets go where the direction means nothing: a straight leg, toes in line with the leg, a knee facing backwards.

The hinge axes and the side each joint bends to come from the likeness table (measured from Kenshi's clips), or
from `hinges=` for another rig.
"""
import numpy as np

LIMBS = (('l_thigh', 'l_knee', 'l_foot'), ('r_thigh', 'r_knee', 'r_foot'),
         ('l_shoulder', 'l_elbow', 'l_hand'), ('r_shoulder', 'r_elbow', 'r_hand'))
KNEE_FREE = 20.0                # degrees the knee may point away from the toes before it is swung back
BENT, STRAIGHT = 0.25, 0.08     # sine of the bend: above BENT the roll is exact, under STRAIGHT it is all carried across


def _mul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _conj(q): return q * np.array([-1.0, -1.0, -1.0, 1.0])


def _rot(q, v):
    u = q[..., :3]; return v + 2.0 * np.cross(u, np.cross(u, v) + q[..., 3:] * v)


def _aa(axis, ang):
    """Turn of `ang` (T,) radians about the unit `axis` (3,) or (T, 3)."""
    ang = np.asarray(ang, float); ax = np.broadcast_to(np.asarray(axis, float), ang.shape + (3,))
    return np.concatenate([ax * np.sin(ang / 2)[..., None], np.cos(ang / 2)[..., None]], -1)


def _unit(q):
    return q / np.maximum(np.linalg.norm(q, axis=-1, keepdims=True), 1e-12)


def _track(clip, sk, b):
    tr = clip.tracks.get(b, {}); n = len(clip.times)
    return _unit(np.array(tr['r'], float)) if 'r' in tr else np.tile(np.asarray(sk.rest_q[b], float), (n, 1))


def _world_q(clip, sk, b):
    """World turn (T, 4) of bone b."""
    q = _track(clip, sk, b); p = sk.parents[b]
    while p >= 0:
        q = _mul(_track(clip, sk, p), q); p = sk.parents[p]
    return q


def _world_p(clip, sk, b):
    n = len(clip.times); pos = np.zeros((n, 3))
    while b >= 0:
        tr = clip.tracks.get(b, {})
        t = np.asarray(tr['t'], float) if 't' in tr else np.tile(np.asarray(sk.rest_t[b], float), (n, 1))
        pos = t + _rot(_track(clip, sk, b), pos); b = sk.parents[b]
    return pos


def _wrap(a): return (a + np.pi) % (2 * np.pi) - np.pi


def hinges_from_table(table=None):
    """{'l_knee': (axis, lo_deg, hi_deg), ...} from the likeness table, or {} when there is none."""
    from . import likeness as lk
    try: table = table or lk.load_prior()
    except lk.LikenessError: return {}
    return {r: (np.array(table['axes'][r], float), float(table['bend'][r][0]), float(table['bend'][r][1]))
            for r in table.get('hinges', ()) if r in table.get('bend', {}) and r in table.get('axes', {})}


def off_axis(clip, sk, bone, axis):
    """Degrees of bone's swing (from its rest turn) that is not about `axis`, per frame; and its signed bend about it."""
    d = _mul(np.broadcast_to(_conj(np.asarray(sk.rest_q[bone], float)), (len(clip.times), 4)), _track(clip, sk, bone))
    d = np.where(d[:, 3:4] < 0, -d, d); s = np.linalg.norm(d[:, :3], axis=1, keepdims=True)
    v = np.where(s > 1e-9, d[:, :3] / np.maximum(s, 1e-9) * 2 * np.arctan2(s, d[:, 3:4]), 2 * d[:, :3])
    return np.degrees(np.linalg.norm(v - np.outer(v @ axis, axis), axis=1)), np.degrees(v @ axis)


def _smooth(x, a, b):
    s = np.clip((x - a) / (b - a), 0, 1); return s * s * (3 - 2 * s)


def knees_over_toes(clip, sk, roles=None, free_deg=KNEE_FREE):
    """Swing each knee about its hip-ankle line until it points within `free_deg` of where the toes point.
    Hip, ankle and the foot's facing stay; returns per knee how far it swung and moved."""
    from . import reference
    roles = roles or reference.roles(sk); n = len(clip.times); out = {}
    for side in 'lr':
        need = [side + '_thigh', side + '_knee', side + '_foot', side + '_toe']
        if any(r not in roles for r in need): continue
        A, B, C, D = (roles[r] for r in need)
        if sk.parents[B] != A or sk.parents[C] != B: continue
        pA, pB, pC, pD = (_world_p(clip, sk, b) for b in (A, B, C, D))
        leg = pC - pA; L = np.linalg.norm(leg, axis=1, keepdims=True); ax = leg / np.maximum(L, 1e-9)
        perp = lambda v: v - np.sum(v * ax, 1, keepdims=True) * ax
        k = perp(pB - pA); kr = np.linalg.norm(k, axis=1); toe = pD - pC; toe /= np.maximum(np.linalg.norm(toe, axis=1, keepdims=True), 1e-9)
        t = perp(toe); tr = np.linalg.norm(t, axis=1)
        e = k / np.maximum(kr, 1e-9)[:, None]; p = t / np.maximum(tr, 1e-9)[:, None]
        diff = np.arctan2(np.sum(np.cross(e, p) * ax, 1), np.sum(e * p, 1))      # from the knee's side to the toes' side
        free = np.radians(free_deg); swing = diff - np.clip(diff, -free, free)
        reach = float(np.linalg.norm(sk.rest_t[B]) + np.linalg.norm(sk.rest_t[C]))
        w = (_smooth(kr / max(reach, 1e-9), 0.03, 0.10)             # a straight leg has no side to point to
             * _smooth(tr, 0.25, 0.55)                               # toes in line with the leg say nothing
             * (1 - _smooth(np.abs(diff), np.radians(100), np.radians(140))))      # a knee facing backwards: not ours to judge
        swing = swing * w
        QA = _world_q(clip, sk, A); QC = _world_q(clip, sk, C); qA = _track(clip, sk, A); qB = _track(clip, sk, B)
        S = np.concatenate([ax * np.sin(swing / 2)[:, None], np.cos(swing / 2)[:, None]], 1)      # about the hip-ankle line, in the world
        qA2 = _unit(_mul(qA, _mul(_conj(QA), _mul(S, QA)))); QB2 = _mul(_mul(S, QA), qB)
        clip.tracks.setdefault(A, {})['r'] = qA2; clip.tracks.setdefault(C, {})['r'] = _unit(_mul(_conj(QB2), QC))
        pB2 = _world_p(clip, sk, B); pC2 = _world_p(clip, sk, C)
        out[side + '_knee'] = {'swing_max_deg': round(float(np.degrees(np.abs(swing).max())), 1),
                               'swing_median_deg': round(float(np.degrees(np.median(np.abs(swing)))), 1),
                               'frames_swung': int((np.abs(swing) > np.radians(1)).sum()), 'frames': n,
                               'knee_moved_max_m': round(float(np.linalg.norm(pB2 - pB, axis=1).max()), 4),
                               'ankle_moved_max_m': round(float(np.linalg.norm(pC2 - pC, axis=1).max()), 5)}
    return out


def repair_clip(clip, sk, hinges=None, roles=None, knees='keep'):
    """Put every knee and elbow of `clip` back on its hinge, in place. Returns a report per limb:
    worst degrees off the hinge before and after, the widest roll given to the upper bone, how far the end joint
    moved (it moves only where a nearly straight limb had its roll carried across), frames carried.
    knees='toes' first swings each knee to point where its toes point (`knees_over_toes`); its report is under
    'knees_over_toes'."""
    from . import reference
    hinges = hinges_from_table() if hinges is None else hinges
    if not hinges: return {'skipped': 'no hinge axes (no likeness table)'}
    roles = roles or reference.roles(sk); n = len(clip.times); out = {}
    if knees == 'toes': out['knees_over_toes'] = knees_over_toes(clip, sk, roles)
    elif knees != 'keep': raise ValueError("knees must be 'keep' or 'toes'")
    for ra, rb, rc in LIMBS:
        if rb not in hinges or any(r not in roles for r in (ra, rb, rc)): continue
        A, B, C = roles[ra], roles[rb], roles[rc]
        if sk.parents[B] != A or sk.parents[C] != B: continue
        h, lo, hi = hinges[rb]; h = np.asarray(h, float) / np.linalg.norm(h)
        tb = np.asarray(sk.rest_t[B], float); tc = np.asarray(sk.rest_t[C], float)
        if np.linalg.norm(tb) < 1e-6 or np.linalg.norm(tc) < 1e-6: continue
        tb = tb / np.linalg.norm(tb); c = tc / np.linalg.norm(tc); restB = np.asarray(sk.rest_q[B], float)
        before, _ = off_axis(clip, sk, B, h)
        qA, qB = _track(clip, sk, A), _track(clip, sk, B)
        QA = _world_q(clip, sk, A); QC = _world_q(clip, sk, C); end0 = _world_p(clip, sk, C)
        # everything in the upper bone's own frame: its length runs along tb, the limb's lower half points along v
        v = _rot(qB, np.broadcast_to(c, (n, 3)))
        a = _rot(restB, h)                                         # the hinge axis as the upper bone carries it
        k = float(h @ c)                                           # what (axis . lower bone) must be: fixed by the rig
        a_par = float(a @ tb); a_perp = a - a_par * tb
        Ac = v @ a_perp; Bc = v @ np.cross(tb, a_perp); K = k - a_par * (v @ tb)
        size = np.hypot(Ac, Bc)                                    # about the sine of the bend
        base = np.arctan2(Bc, Ac); spread = np.arccos(np.clip(K / np.maximum(size, 1e-9), -1, 1))
        c_perp = c - k * h

        def bend_for(delta):
            w = _rot(_conj(restB), _rot(_conj(_aa(tb, delta)), v))      # the lower bone's direction, in its rest frame
            w_perp = w - np.outer(w @ h, h)
            return np.arctan2(np.cross(np.broadcast_to(c_perp, (n, 3)), w_perp) @ h, w_perp @ c_perp)
        cand = [_wrap(base + spread), _wrap(base - spread)]
        # the two fits bend to opposite sides: take the one inside the range Kenshi bends this joint in
        bad = [np.maximum(lo - np.degrees(bend_for(d)), np.degrees(bend_for(d)) - hi).clip(0) for d in cand]
        first = (bad[0] < bad[1]) | ((bad[0] == bad[1]) & (np.abs(cand[0]) <= np.abs(cand[1])))
        exact = np.where(first, cand[0], cand[1])
        good = size >= BENT
        if good.any():
            idx = np.nonzero(good)[0]; un = np.unwrap(exact[idx]); fill = np.interp(np.arange(n), idx, un)
        else:
            fill = np.zeros(n)                                      # never bent: leave the roll, just flatten the bend
        s = np.clip((size - STRAIGHT) / (BENT - STRAIGHT), 0, 1); s = s * s * (3 - 2 * s)
        delta = fill + s * _wrap(exact - fill)
        # write it back
        qA2 = _unit(_mul(qA, _aa(tb, delta)))
        qB2 = _unit(_mul(np.broadcast_to(restB, (n, 4)), _aa(h, bend_for(delta))))
        QB2 = _mul(_mul(QA, _aa(tb, delta)), qB2)
        qC2 = _unit(_mul(_conj(QB2), QC))
        for b, q in ((A, qA2), (B, qB2), (C, qC2)):
            tr = clip.tracks.setdefault(b, {}); tr['r'] = q
        after, bend = off_axis(clip, sk, B, h); end1 = _world_p(clip, sk, C)
        out[rb] = {'off_axis_before_deg': round(float(before.max()), 1), 'off_axis_after_deg': round(float(after.max()), 2),
                   'roll_max_deg': round(float(np.degrees(np.abs(_wrap(delta)).max())), 1),
                   'roll_median_deg': round(float(np.degrees(np.median(np.abs(_wrap(delta))))), 1),
                   'end_moved_max_m': round(float(np.linalg.norm(end1 - end0, axis=1).max()), 4),
                   'frames_carried': int((size < BENT).sum()), 'frames': n,
                   'bend_deg': [round(float(bend.min()), 1), round(float(bend.max()), 1)]}
    return out
