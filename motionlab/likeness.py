# PZA's Kenshi Motion Lab - "does this move like Kenshi": a statistical score fitted on Kenshi's own clips.
# Author: PZA. Licence: GPLv3 or later.
"""Kenshi-likeness score.

`fit()` measures a set of reference clips (Kenshi's own `.skeleton` animations) into a small table of numbers:
for each channel the range its frames stay in, and for the whole pose a principal-component model of which joint
angles go together. `score()` marks every frame and channel of another clip that leaves those ranges and sums
the marks into one number per clip. No clip, key or pose is stored: only percentiles, one mean and one basis.

Channels (all per frame, sampled at 25 per second, Kenshi's own key rate):
  joint  : swing and twist of 19 joints from the bind pose, their turning speed and turning acceleration
  point  : speed and acceleration of hands, feet and head against the pelvis; the pelvis through the world
  ground : how far the lowest foot is under or over the floor
  weapon : the blade's angle to the forearm, its turning speed, how close it comes to head and spine,
           how far Prop2 sits from its bind seat in the hand
  pose   : how unusual the combination of all joint angles is (distance inside the principal components, and
           what the components cannot explain)

A mark's size is the excess over the bound divided by the channel's own spread, so marks of different channels
can be added. The clip's score is the mean per frame of the summed marks (each capped), per group and in total.
"""
import json
import os
import numpy as np
from .ogre import skeleton_read

FORMAT = 'pza_kenshi_likeness_v1'
PRIOR_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'data', 'kenshi_likeness_prior.json')
FPS = 25.0
UNITS = 10.0                 # Kenshi units per metre
MIN_FRAMES = 6               # shorter clips are single poses: they count for angles, not for speeds
CAP = 4.0                    # one mark never counts for more than this many spreads
BLADE_M = 0.9                # the length of blade the body-distance channels look along (a katana)
PCA_KEEP = 0.98              # share of the pose variance the principal components keep

JOINTS = {
    'Bip01 Spine': 'spine', 'Bip01 Spine1': 'spine1', 'Bip01 Spine2': 'chest', 'Bip01 Neck': 'neck',
    'Bip01 Head': 'head', 'Bip01 L Clavicle': 'l_clavicle', 'Bip01 R Clavicle': 'r_clavicle',
    'Bip01 L UpperArm': 'l_shoulder', 'Bip01 R UpperArm': 'r_shoulder', 'Bip01 L Forearm': 'l_elbow',
    'Bip01 R Forearm': 'r_elbow', 'Bip01 L Hand': 'l_hand', 'Bip01 R Hand': 'r_hand',
    'Bip01 L Thigh': 'l_thigh', 'Bip01 R Thigh': 'r_thigh', 'Bip01 L Calf': 'l_knee', 'Bip01 R Calf': 'r_knee',
    'Bip01 L Foot': 'l_foot', 'Bip01 R Foot': 'r_foot',
}
POINTS = {'Bip01 L Hand': 'l_hand', 'Bip01 R Hand': 'r_hand', 'Bip01 L Foot': 'l_foot', 'Bip01 R Foot': 'r_foot',
          'Bip01 Head': 'head'}
NEED = ('Bip01', 'Bip01 Pelvis', 'Bip01 L Foot', 'Bip01 R Foot', 'Bip01 R Hand', 'Bip01 R Forearm', 'Bip01 Head',
        'Bip01 Neck')


class LikenessError(ValueError):
    pass


class LikenessFailed(RuntimeError):
    """A bake asked to be strict and its clip leaves a hinge."""


# ------------------------------------------------------------------ quaternions, many at once (x, y, z, w)
def _qn(q):
    q = np.asarray(q, float)
    n = np.linalg.norm(q, axis=-1, keepdims=True)
    return np.where(n > 1e-12, q / np.maximum(n, 1e-12), np.array([0.0, 0.0, 0.0, 1.0]))


def _qmul(a, b):
    ax, ay, az, aw = np.moveaxis(a, -1, 0); bx, by, bz, bw = np.moveaxis(b, -1, 0)
    return np.stack([aw * bx + ax * bw + ay * bz - az * by, aw * by - ax * bz + ay * bw + az * bx,
                     aw * bz + ax * by - ay * bx + az * bw, aw * bw - ax * bx - ay * by - az * bz], -1)


def _qconj(q):
    return q * np.array([-1.0, -1.0, -1.0, 1.0])


def _qmat(q):
    x, y, z, w = np.moveaxis(q, -1, 0)
    return np.stack([np.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
                     np.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
                     np.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1)], -2)


def _qlog(q):
    """Rotation vector (radians) of unit quaternions, shortest way round."""
    q = np.where(q[..., 3:4] < 0, -q, q)
    v = q[..., :3]; s = np.linalg.norm(v, axis=-1, keepdims=True); w = q[..., 3:4]
    ang = 2.0 * np.arctan2(s, w)
    return np.where(s > 1e-9, v / np.maximum(s, 1e-9) * ang, 2.0 * v)


def _slerp(a, b, u):
    d = np.sum(a * b, -1, keepdims=True)
    b = np.where(d < 0, -b, b); d = np.abs(d).clip(0, 1)
    th = np.arccos(d); s = np.sin(th)
    wa = np.where(s > 1e-6, np.sin((1 - u) * th) / np.maximum(s, 1e-6), 1 - u)
    wb = np.where(s > 1e-6, np.sin(u * th) / np.maximum(s, 1e-6), u)
    return _qn(wa * a + wb * b)


# ------------------------------------------------------------------ reading
class Rig:
    """The bones of one `.skeleton` file: names, parents (index, -1 for the root), bind translation (m) and turn."""

    def __init__(self, bones, parents):
        hs = sorted(bones); ix = {h: i for i, h in enumerate(hs)}
        self.handles = hs
        self.names = [bones[h][0] for h in hs]
        self.parents = [ix[parents[h]] if h in parents and parents[h] in ix else -1 for h in hs]
        self.bind_t = np.array([bones[h][1] for h in hs], float) / UNITS
        self.bind_q = _qn(np.array([bones[h][2] for h in hs], float))
        self.index = {n: i for i, n in enumerate(self.names)}
        missing = [n for n in NEED if n not in self.index]
        if missing:
            raise LikenessError('not a Kenshi biped skeleton: no %s' % ', '.join(missing))
        order, seen = [], set()

        def visit(i, depth=0):
            if i in seen: return
            if depth > len(hs): raise LikenessError('the bone parents form a loop')
            if self.parents[i] >= 0: visit(self.parents[i], depth + 1)
            seen.add(i); order.append(i)
        for i in range(len(hs)): visit(i)
        self.order = order
        kids = [[] for _ in hs]
        for i, p in enumerate(self.parents):
            if p >= 0: kids[p].append(i)
        ax = []
        for i in range(len(hs)):
            v = None
            for c in kids[i]:      # the bone's long axis points at its first real child, never at a held-item socket
                if 'Prop' in self.names[c] or np.linalg.norm(self.bind_t[c]) < 1e-4: continue
                v = self.bind_t[c]; break
            if v is None: v = np.array([1.0, 0.0, 0.0])      # 3ds Max bipeds run along local X
            ax.append(v / np.linalg.norm(v))
        self.axis = np.array(ax)
        # body size: pelvis height in the bind pose, so other races compare with the human the table was made on
        W = self.bind_world()
        self.height = float(max(W[self.index['Bip01 Pelvis']][1], 1e-3))

    def bind_world(self):
        R = [None] * len(self.names); P = [None] * len(self.names)
        for i in self.order:
            Rl = _qmat(self.bind_q[i]); p = self.parents[i]
            if p < 0: R[i], P[i] = Rl, self.bind_t[i]
            else: R[i], P[i] = R[p] @ Rl, P[p] + R[p] @ self.bind_t[i]
        return np.array(P)


def read(path):
    """(Rig, [(name, length_s, tracks)]) of a `.skeleton` file that holds its bones."""
    try:
        _, bones, parents, anims = skeleton_read.read(path)
    except (AssertionError, ValueError, IndexError, UnicodeDecodeError, OSError) as e:
        raise LikenessError('cannot read %s: %s' % (path, e))
    except Exception as e:      # struct.error and friends from a cut-off file
        raise LikenessError('cannot read %s: %s' % (path, e))
    if not bones:
        raise LikenessError('%s holds no bones (a keys-only file: score the file that has the skeleton)' % path)
    return Rig(bones, parents), anims


def sample(rig, tracks, length, fps=FPS, max_frames=20000):
    """Local turn (T, B, 4) and translation (T, B, 3) of every bone at `fps`, Ogre's way (bind + key, slerp)."""
    length = float(length)
    if not np.isfinite(length) or length < 0: raise LikenessError('bad clip length')
    T = int(round(length * fps)) + 1
    if T > max_frames: raise LikenessError('clip too long (%d frames)' % T)
    ts = np.minimum(np.arange(T) / fps, length)
    B = len(rig.names)
    q = np.broadcast_to(rig.bind_q, (T, B, 4)).copy(); t = np.broadcast_to(rig.bind_t, (T, B, 3)).copy()
    for i, h in enumerate(rig.handles):
        keys = tracks.get(h)
        if not keys: continue
        kt = np.array([k[0] for k in keys], float); kq = np.array([k[1] for k in keys], float)
        kp = np.array([k[2] for k in keys], float) / UNITS
        if not (np.all(np.isfinite(kt)) and np.all(np.isfinite(kq)) and np.all(np.isfinite(kp))):
            raise LikenessError('a key of %s is not a number' % rig.names[i])
        kq = _qn(kq)
        o = np.argsort(kt, kind='stable'); kt, kq, kp = kt[o], kq[o], kp[o]
        j = np.clip(np.searchsorted(kt, ts, side='right') - 1, 0, len(kt) - 1); j2 = np.minimum(j + 1, len(kt) - 1)
        u = np.where(j2 > j, (ts - kt[j]) / np.maximum(kt[j2] - kt[j], 1e-9), 0.0).clip(0, 1)[:, None]
        q[:, i] = _qmul(np.broadcast_to(rig.bind_q[i], (T, 4)), _slerp(kq[j], kq[j2], u))
        t[:, i] = rig.bind_t[i] + kp[j] * (1 - u) + kp[j2] * u
    return q, t


def world(rig, q, t):
    """World turn matrices (T, B, 3, 3) and places (T, B, 3)."""
    T, B = q.shape[:2]
    R = np.zeros((T, B, 3, 3)); P = np.zeros((T, B, 3)); M = _qmat(q)
    for i in rig.order:
        p = rig.parents[i]
        if p < 0: R[:, i], P[:, i] = M[:, i], t[:, i]
        else:
            R[:, i] = R[:, p] @ M[:, i]
            P[:, i] = P[:, p] + np.einsum('tij,tj->ti', R[:, p], t[:, i])
    return R, P


# ------------------------------------------------------------------ channels
def _ddt(x, fps):
    """Central difference along time; a clip of one frame gives zeros."""
    if len(x) < 2: return np.zeros_like(x)
    return np.gradient(x, 1.0 / fps, axis=0)


def _seg_point(a, b, p):
    ab = b - a; u = (np.sum((p - a) * ab, -1) / np.maximum(np.sum(ab * ab, -1), 1e-12)).clip(0, 1)
    return np.linalg.norm(a + ab * u[:, None] - p, axis=-1)


def _seg_seg(a, b, c, d, n=9):
    """Closest distance between segments a-b and c-d per frame (sampled along the first: exact enough at 10 cm)."""
    best = np.full(len(a), np.inf)
    for u in np.linspace(0, 1, n):
        best = np.minimum(best, _seg_point(c, d, a + (b - a) * u))
    return best


def channels(rig, tracks, length, fps=FPS):
    """{'chan': {name: (T,) array}, 'pose': (T, 4 * joints) array, 'frames': T, 'moving': bool}.

    Lengths are divided by the body's bind pelvis height, so a Shek or a Hive worker is measured like a human."""
    q, t = sample(rig, tracks, length, fps)
    R, P = world(rig, q, t)
    T = len(q); H = rig.height; ix = rig.index
    moving = T >= MIN_FRAMES
    ch = {}; pose = []; roles = []
    for bone, role in JOINTS.items():
        if bone not in ix: continue
        i = ix[bone]; roles.append(role)
        d = _qmul(np.broadcast_to(_qconj(rig.bind_q[i]), (T, 4)), q[:, i]); d = np.where(d[:, 3:4] < 0, -d, d)
        ax = rig.axis[i]
        proj = np.sum(d[:, :3] * ax, -1, keepdims=True) * ax
        tw = _qn(np.concatenate([proj, d[:, 3:4]], -1))
        sw = _qmul(d, _qconj(tw))
        twv = np.sum(_qlog(tw) * ax, -1); swv = _qlog(sw)
        ch['joint/%s/twist' % role] = np.degrees(twv)
        ch['joint/%s/swing' % role] = np.degrees(np.linalg.norm(swv, axis=-1))
        pose.append(np.concatenate([swv, twv[:, None]], -1))
        if moving:
            step = _qlog(_qmul(_qconj(q[:-1, i]), q[1:, i])) * fps            # turning velocity between frames
            sp = np.linalg.norm(step, axis=-1)
            ch['joint/%s/speed' % role] = np.degrees(np.concatenate([sp[:1], np.maximum(sp[:-1], sp[1:]), sp[-1:]]))
            ac = np.linalg.norm(np.diff(step, axis=0), axis=-1) * fps
            ch['joint/%s/accel' % role] = np.degrees(np.concatenate([ac[:1], ac, ac[-1:]]))
    pel = P[:, ix['Bip01 Pelvis']]
    if moving:
        for bone, role in POINTS.items():
            if bone not in ix: continue
            rel = (P[:, ix[bone]] - pel) / H
            v = _ddt(rel, fps); a = _ddt(v, fps)
            ch['point/%s/speed' % role] = np.linalg.norm(v, axis=-1)
            ch['point/%s/accel' % role] = np.linalg.norm(a, axis=-1)
        v = _ddt(pel / H, fps); a = _ddt(v, fps)
        ch['point/pelvis/speed'] = np.linalg.norm(v, axis=-1)
        ch['point/pelvis/accel'] = np.linalg.norm(a, axis=-1)
    feet = [ix[n] for n in ('Bip01 L Foot', 'Bip01 R Foot', 'Bip01 L Toe0', 'Bip01 R Toe0') if n in ix]
    ch['ground/lowest_foot'] = P[:, feet, 1].min(axis=1) / H
    if 'Bip01 Prop2' in ix:
        pr = ix['Bip01 Prop2']; hand = ix['Bip01 R Hand']; elbow = ix['Bip01 R Forearm']
        blade = R[:, pr][:, :, 1]                                   # weapon meshes run along the socket's +Y
        fore = P[:, hand] - P[:, elbow]; fore /= np.maximum(np.linalg.norm(fore, axis=-1, keepdims=True), 1e-9)
        ch['weapon/blade_to_forearm'] = np.degrees(np.arccos(np.sum(blade * fore, -1).clip(-1, 1)))
        grip = P[:, pr]; tip = grip + blade * BLADE_M * H
        ch['weapon/blade_to_head'] = _seg_point(grip, tip, P[:, ix['Bip01 Head']]) / H
        ch['weapon/blade_to_spine'] = _seg_seg(grip, tip, pel, P[:, ix['Bip01 Neck']]) / H
        seat = _qmul(np.broadcast_to(_qconj(rig.bind_q[pr]), (T, 4)), q[:, pr])
        ch['weapon/seat_turn'] = np.degrees(np.linalg.norm(_qlog(seat), axis=-1))
        ch['weapon/seat_shift'] = np.linalg.norm(t[:, pr] - rig.bind_t[pr], axis=-1) / H
        if moving:
            w = np.linalg.norm(_ddt(blade, fps), axis=-1)
            ch['weapon/blade_speed'] = np.degrees(w)
            ch['weapon/blade_accel'] = np.degrees(np.abs(_ddt(w, fps)))
    for k, x in ch.items():
        if not np.all(np.isfinite(x)): raise LikenessError('channel %s is not a number' % k)
    return {'chan': ch, 'pose': np.concatenate(pose, -1) if pose else np.zeros((T, 0)), 'roles': roles, 'frames': T,
            'moving': moving}


# which side of the range can be left: both, only the top ('hi') or only the bottom ('lo')
def _side(name):
    if name.endswith('/twist') or name in ('ground/lowest_foot', 'weapon/blade_to_forearm'): return 'both'
    if name in ('weapon/blade_to_head', 'weapon/blade_to_spine'): return 'lo'
    return 'hi'


# ------------------------------------------------------------------ fitting
PCTS = (0.5, 1.0, 2.0, 5.0, 10.0, 25.0, 50.0, 75.0, 90.0, 95.0, 98.0, 99.0, 99.5)
TAIL = 0.05                  # a frame costs nothing while it is among the middle of Kenshi's frames; marks start in
                             # the outer 5 % on a side that counts
SD_FLOOR = 0.05              # radians: a joint Kenshi never turns (elbow twist) is not judged finer than 3 degrees


def _dead(name):
    """How far from Kenshi's middle a channel may sit before it is looked at at all (hinges are exactly 0 there)."""
    last = name.rsplit('/', 1)[-1]
    if last == 'off_axis': return 5.0      # degrees; the anatomy critic allows a hinge the same
    if last in ('twist', 'swing', 'blade_to_forearm', 'seat_turn'): return 3.0      # degrees
    if name.startswith(('ground/', 'weapon/blade_to_', 'weapon/seat_shift')): return 0.01      # body heights
    return 0.0


def _row(x, name):
    q = np.percentile(x, PCTS)
    dead = _dead(name)
    return {'q': [round(float(v), 5) for v in q], 'spread': max(round(float(max(q[-1] - q[0], dead)), 5), 1e-4),
            'dead': dead, 'side': _side(name), 'frames': int(len(x))}


def fit(measured, pca_keep=PCA_KEEP, source=None):
    """The table of numbers from a list of `channels()` results. Every clip counts frame by frame.

    Per channel: 13 percentiles of all reference frames. For the pose: mean, spread and principal components."""
    if not measured: raise LikenessError('no reference clips')
    names = sorted({k for m in measured for k in m['chan']})
    table = {}
    for k in names:
        x = np.concatenate([m['chan'][k] for m in measured if k in m['chan']])
        if len(x) >= 50: table[k] = _row(x, k)
    X = np.concatenate([m['pose'] for m in measured])
    prior = {'format': FORMAT, 'fps': FPS, 'source_clips': len(measured), 'source_frames': int(len(X)),
             'percentiles': list(PCTS), 'channels': table}
    if source: prior['source'] = source
    roles = measured[0].get('roles') or []
    if roles and X.shape[1] == 4 * len(roles):
        # the axis each joint mostly swings about. Kenshi's knees and elbows swing about nothing else: true hinges
        axes = {}
        for j, role in enumerate(roles):
            S = X[:, 4 * j:4 * j + 3]
            axes[role] = [round(float(v), 5) for v in np.linalg.svd(S, full_matrices=False)[2][0]]
        prior['axes'] = axes
        for k, x in _off_axis(X, roles, axes).items():
            row = _row(x, k)
            if row['q'][-1] <= row['dead']: table[k] = row      # only a true hinge has an axis to leave
        prior['hinges'] = sorted(k.split('/')[1] for k in table if k.endswith('/off_axis'))
        # how far each hinge bends about its axis, signed (degrees): the repair in hinge.py picks the bend's side by it
        prior['bend'] = {}
        for role in prior['hinges']:
            j = roles.index(role); b = np.degrees(X[:, 4 * j:4 * j + 3] @ np.array(axes[role]))
            prior['bend'][role] = [round(float(v), 2) for v in np.percentile(b, [PCTS[0], PCTS[-1]])]
    if X.shape[1] and len(X) > 10 * X.shape[1]:
        mean = X.mean(0); sd = X.std(0)
        used = [int(i) for i in np.nonzero(sd >= SD_FLOOR / 5)[0]]      # a hinge's two dead directions are judged by
        mean, sd, X = mean[used], np.maximum(sd[used], SD_FLOOR), X[:, used]      # its off_axis channel, not here
        Z = (X - mean) / sd
        w, V = np.linalg.eigh(np.cov(Z.T)); o = np.argsort(-w); w, V = w[o], V[:, o]
        k = int(np.searchsorted(np.cumsum(w) / w.sum(), pca_keep) + 1)
        prior['pose'] = {'used': used, 'mean': [round(float(v), 5) for v in mean], 'sd': [round(float(v), 5) for v in sd],
                         'basis': [[round(float(v), 5) for v in row] for row in V[:, :k].T],
                         'var': [round(float(v), 6) for v in w[:k]]}
        inside, outside = _pose_odd(X, dict(prior['pose'], used=list(range(len(used)))))
        table['pose/inside'] = _row(inside, 'pose/inside'); table['pose/outside'] = _row(outside, 'pose/outside')
    return prior


def _off_axis(X, roles, axes):
    """Per joint: the part of its swing (degrees) that is not about the axis Kenshi swings that joint about."""
    out = {}
    for j, role in enumerate(roles):
        if role not in axes: continue
        S = X[:, 4 * j:4 * j + 3]; ax = np.array(axes[role], float)
        out['joint/%s/off_axis' % role] = np.degrees(np.linalg.norm(S - np.outer(S @ ax, ax), axis=1))
    return out


def _pose_odd(X, pp):
    Z = (np.asarray(X, float)[:, pp['used']] - np.array(pp['mean'])) / np.array(pp['sd'])
    V = np.array(pp['basis']); var = np.maximum(np.array(pp['var']), 1e-9)
    c = Z @ V.T
    inside = np.sqrt(np.sum(c * c / var, -1) / len(var))          # how far along the usual combinations
    outside = np.sqrt(np.sum((Z - c @ V) ** 2, -1) / Z.shape[1])  # what the usual combinations cannot explain
    return inside, outside


def load_prior(path=None):
    path = path or PRIOR_PATH
    if not os.path.exists(path):
        raise LikenessError('no likeness table at %s: build it with tools/build_likeness_prior.py' % path)
    with open(path, 'r', encoding='utf-8') as f:
        try: p = json.load(f)
        except ValueError as e: raise LikenessError('likeness table is not JSON: %s' % e)
    return check_prior(p)


def check_prior(p):
    """The table, or LikenessError: whatever is wrong with it, nothing else gets out."""
    try:
        p = _check(p)
        fps = float(p.get('fps', FPS))
        if not (np.isfinite(fps) and 1 <= fps <= 240): raise LikenessError('likeness table: bad fps')
        if not all(isinstance(k, str) for k in p['channels']): raise LikenessError('likeness table: bad channel name')
    except LikenessError:
        raise
    except (KeyError, TypeError, ValueError, IndexError, AttributeError, OverflowError) as e:
        raise LikenessError('likeness table is broken: %s: %s' % (type(e).__name__, e))
    return p


BIG = 1e9      # no honest number in a table is larger


def _nums(v, shape=None, lo=-BIG, hi=BIG):
    """`v` as a float array if it is all plain numbers inside [lo, hi] (and of `shape`), else LikenessError."""
    def plain(x):
        if isinstance(x, (list, tuple)): return all(plain(y) for y in x)
        return isinstance(x, (int, float)) and not isinstance(x, bool)
    if not plain(v): raise LikenessError('likeness table: not a number')
    a = np.array(v, float)
    if not np.all(np.isfinite(a)) or (a.size and (a.min() < lo or a.max() > hi)) or (shape is not None and a.shape != shape):
        raise LikenessError('likeness table: a number out of range')
    return a


def _check(p):
    if not isinstance(p, dict) or p.get('format') != FORMAT or not isinstance(p.get('channels'), dict):
        raise LikenessError('not a %s table' % FORMAT)
    pc = _nums(p.get('percentiles'), lo=1e-6, hi=100 - 1e-6); n = len(pc)
    if pc.ndim != 1 or n < 3 or np.any(np.diff(pc) <= 0): raise LikenessError('likeness table: bad percentile list')
    for k, c in p['channels'].items():
        try:
            q = _nums(c['q'], (n,)); _nums(c['spread'], (), 1e-9); _nums(c['dead'], (), 0, 1e3)
            ok = bool(np.all(np.diff(q) >= 0)) and c['side'] in ('lo', 'hi', 'both')
        except (KeyError, TypeError, ValueError, LikenessError):
            ok = False
        if not ok: raise LikenessError('likeness table: bad channel %r' % k)
    ax = p.get('axes', {})
    if not isinstance(ax, dict): raise LikenessError('likeness table: bad axes')
    for v in ax.values(): _nums(v, (3,), -1.001, 1.001)
    bend = p.get('bend', {})
    if not isinstance(bend, dict): raise LikenessError('likeness table: bad bend ranges')
    for k, v in bend.items():
        if k not in ax or np.diff(_nums(v, (2,), -360, 360))[0] < 0: raise LikenessError('likeness table: bad bend range')
    pp = p.get('pose')
    if pp is not None:
        try:
            m = len(pp['mean']); V = _nums(pp['basis']); _nums(pp['mean'], (m,)); _nums(pp['sd'], (m,), 1e-6); _nums(pp['var'], (len(V),), 0)
            used = _nums(pp['used'], (m,), 0, 4096)
            ok = m > 0 and V.ndim == 2 and V.shape[1] == m and bool(np.all(used == np.round(used)))
            pp['used'] = [int(i) for i in used]
        except (KeyError, TypeError, ValueError, IndexError, LikenessError):
            ok = False
        if not ok: raise LikenessError('likeness table: bad pose model')
    lim = p.get('limits')
    if lim is not None:
        try:
            for g in GROUPS: _nums(lim[g], (), 0)
        except (KeyError, TypeError, ValueError, LikenessError):
            raise LikenessError('likeness table: bad limits')
    return p


# ------------------------------------------------------------------ scoring
GROUPS = ('hinge', 'posture', 'motion')


def group(name, table=None):
    """hinge  : a knee or elbow swinging about anything but its one axis (Kenshi never does: its range there is 0)
    motion : speeds and accelerations, and where hands, feet and head go against the pelvis
    posture: everything else (joint angles, the pose as a whole, the weapon against the body, feet and floor)"""
    if name.endswith('/off_axis') and table is not None and name in table and table[name]['q'][-1] <= table[name]['dead']:
        return 'hinge'
    if name.endswith(('/speed', '/accel')) or name.startswith('point/') or name in ('weapon/blade_speed', 'weapon/blade_accel'):
        return 'motion'
    return 'posture'


def _mark(x, c, pcts):
    """How far into Kenshi's rare end each frame of one channel sits.

    Inside the middle of Kenshi's frames: 0. In the outer `TAIL` share: ln(TAIL / share left beyond it), which
    reaches ln(10) at the last percentile. Past the last percentile: that, plus the distance beyond it in spreads."""
    q = np.array(c['q'], float); p = np.array(pcts, float) / 100.0; mid = float(np.interp(0.5, p, q))
    d = np.asarray(x, float) - mid
    x = mid + np.sign(d) * np.maximum(np.abs(d) - c['dead'], 0.0)
    qs = q + np.arange(len(q)) * 1e-9 * max(c['spread'], 1e-6)      # strictly rising, so np.interp can invert it
    out = np.zeros(len(x))
    if c['side'] in ('hi', 'both'):
        left = 1.0 - np.interp(x, qs, p); soft = np.log(TAIL / np.maximum(left, 1.0 - p[-1])).clip(0)
        out = np.maximum(out, np.where(x > np.interp(1.0 - TAIL, p, q), soft, 0.0) + (x - q[-1]).clip(0) / c['spread'])
    if c['side'] in ('lo', 'both'):
        left = np.interp(x, qs, p); soft = np.log(TAIL / np.maximum(left, p[0])).clip(0)
        out = np.maximum(out, np.where(x < np.interp(TAIL, p, q), soft, 0.0) + (q[0] - x).clip(0) / c['spread'])
    return np.minimum(out, CAP)


def score(measured, prior, armed=True, top=8):
    """Marks of one `channels()` result against the table.

    Returns {'score', 'by_group', 'frames', 'frames_out', 'worst': [...], 'marks': {channel: (T,) mark}}.
    `score` is the mean per frame of the summed marks: a clip made of Kenshi's everyday frames scores near 0, one
    that lives at Kenshi's extremes or beyond scores high. 'out' counts only frames past Kenshi's last percentile.
    `armed=False` leaves the weapon channels out (an empty hand still carries Prop2)."""
    T = measured['frames']; table = prior['channels']; chan = dict(measured['chan']); pcts = prior['percentiles']
    X = measured['pose']
    if prior.get('axes') and X.shape[1] == 4 * len(measured.get('roles', ())):
        chan.update(_off_axis(X, measured['roles'], prior['axes']))
    if prior.get('pose') is not None and X.shape[1] > max(prior['pose']['used']):
        chan['pose/inside'], chan['pose/outside'] = _pose_odd(X, prior['pose'])
    edge = float(np.log(TAIL / min(pcts[0] / 100.0, 1.0 - pcts[-1] / 100.0))) + 1e-6
    marks = {}
    for k, x in chan.items():
        c = table.get(k)
        if c is None or (not armed and k.startswith('weapon/')): continue
        marks[k] = _mark(x, c, pcts)
    by_group = {g: 0.0 for g in GROUPS}; per_frame = np.zeros(T); out_frame = np.zeros(T, bool); rows = []
    for k, e in marks.items():
        g = group(k, table); by_group[g] += float(e.sum()) / T; per_frame += e; out = e > edge; out_frame |= out
        if e.max() > 0:
            f = int(e.argmax()); c = table[k]
            rows.append({'channel': k, 'frames_marked': int((e > 0).sum()), 'frames_out': int(out.sum()),
                         'worst_frame': f, 'worst_time_s': round(f / prior.get('fps', FPS), 3),
                         'value': round(float(chan[k][f]), 3),
                         'kenshi': [c['q'][0] if c['side'] != 'hi' else None, c['q'][-1] if c['side'] != 'lo' else None],
                         'mark': round(float(e.max()), 2), 'sum': round(float(e.sum()), 2)})
    rows.sort(key=lambda r: -r['sum'])
    return {'score': round(float(per_frame.mean()), 4), 'by_group': {g: round(v, 4) for g, v in by_group.items()},
            'frames': T, 'frames_out': int(out_frame.sum()),
            'worst_frame': int(per_frame.argmax()), 'worst': rows[:top], 'channels_marked': len(rows),
            'per_frame': per_frame, 'marks': marks}


def score_file(path, prior=None, clip=None, armed=True, top=8):
    """Score the clips of a `.skeleton` file. Returns {clip name: score dict}; `clip` picks one by name."""
    prior = prior or load_prior()
    rig, anims = read(path)
    out = {}
    for name, length, tracks in anims:
        if clip and name != clip: continue
        out[name] = score(channels(rig, tracks, length, prior.get('fps', FPS)), prior, armed=armed, top=top)
    if clip and not out: raise LikenessError('no clip %r in %s' % (clip, path))
    return out


def set_limits(prior, held_out, pct=95.0):
    """Store the limits in the table: per group, the score `pct` % of Kenshi's own clips stay under when each is
    scored by a table fitted WITHOUT it (`held_out`: such score dicts). Without that the table has no verdict."""
    prior['limits'] = {g: round(float(np.percentile([r['by_group'][g] for r in held_out], pct)), 4) for g in GROUPS}
    prior['limits_from'] = {'clips': len(held_out), 'percentile': pct}
    return prior


def verdict(result, prior):
    """('fail' | 'look' | 'pass', [reasons]).

    fail: a knee or elbow leaves its hinge. Kenshi's never do, so this is a fault of the bake, not a matter of taste.
    look: the posture group is past what 95 % of Kenshi's own clips reach. Checked against 120 moves judged by
          eye it marked half the moves dropped for a bodily fault and one in eight of the kept ones: a reason to
          look at the frames it names, never a reason to drop a move unseen.
    The motion group never changes the verdict: a good blow is fast, and the moves people preferred score higher."""
    lim = prior.get('limits')
    if not lim: return 'pass', ['the table has no limits (build it with tools/build_likeness_prior.py)']
    by = result['by_group']; why = []; v = 'pass'
    if by['posture'] > lim['posture']:
        v = 'look'; why.append('posture %.2f is past the limit %.2f' % (by['posture'], lim['posture']))
    if by['hinge'] > lim['hinge']:
        v = 'fail'; why.insert(0, 'a knee or elbow leaves its hinge (%.2f, limit %.2f)' % (by['hinge'], lim['hinge']))
    if by['motion'] > lim['motion']: why.append('note: faster than Kenshi moves (%.2f, limit %.2f)' % (by['motion'], lim['motion']))
    return v, why


def report(result, prior):
    """The score dict for a report file: no per-frame arrays, with the verdict and its reasons."""
    v, why = verdict(result, prior); out = public(result); out['verdict'] = v; out['why'] = why
    out['limits'] = prior.get('limits'); return out


def text(name, rep):
    """A few lines a person can read."""
    L = ["%s: %s  (hinge %.2f, posture %.2f, motion %.2f; %d frames, %d of them past Kenshi's last percentile)"
         % (name, rep['verdict'].upper(), rep['by_group']['hinge'], rep['by_group']['posture'], rep['by_group']['motion'],
            rep['frames'], rep['frames_out'])]
    L += ['  ' + w for w in rep['why']]
    for r in rep['worst']:
        k = r['kenshi']; rng = ('%s to %s' % (k[0], k[1]) if None not in k else ('up to %s' % k[1] if k[0] is None else 'not under %s' % k[0]))
        L.append('  %-28s %4d frames, worst at %.2f s: %s (Kenshi: %s)' % (r['channel'], r['frames_marked'], r['worst_time_s'], r['value'], rng))
    return '\n'.join(L)


def public(result):
    """The score dict without its per-frame arrays, ready for JSON."""
    return {k: v for k, v in result.items() if k not in ('per_frame', 'marks')}
