# A one-handed move made two-handed (--two-hands always): the left palm holds the handle, legs and elbows stay sound.
# A made-up body with Kenshi's bone names and arm axes, no game files. Author: PZA. GPLv3.
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from motionlab import grip, mathx as mx, polish, two_hands as th
from motionlab.bake import Clip
from motionlab.model import Skeleton


def ok(c, what):
    print(('PASS ' if c else 'FAIL ') + what)
    if not c: sys.exit(1)


def body():
    """World frames as rows (name, parent, place, x axis, z axis): x runs along the bone, z faces forward on the arms."""
    up, fwd, down, left = np.eye(3)[1], np.eye(3)[2], -np.eye(3)[1], np.eye(3)[0]
    B = [('Bip01', None, (0, 1, 0), up, fwd), ('Bip01 Pelvis', 'Bip01', (0, 1, 0), up, fwd), ('Bip01 Spine', 'Bip01 Pelvis', (0, 1.02, 0), up, fwd),
         ('Bip01 Spine1', 'Bip01 Spine', (0, 1.16, 0), up, fwd), ('Bip01 Spine2', 'Bip01 Spine1', (0, 1.32, 0), up, fwd),
         ('Bip01 Neck', 'Bip01 Spine2', (0, 1.62, 0), up, fwd), ('Bip01 Head', 'Bip01 Neck', (0, 1.75, 0), up, fwd)]
    for s, d in (('L', 1), ('R', -1)):
        x = .185 * d
        B += [(f'Bip01 {s} Thigh', 'Bip01 Pelvis', (.1 * d, 1, 0), down, fwd), (f'Bip01 {s} Calf', f'Bip01 {s} Thigh', (.1 * d, .55, 0), down, fwd),
              (f'Bip01 {s} Foot', f'Bip01 {s} Calf', (.1 * d, .09, 0), down, fwd), (f'Bip01 {s} Toe0', f'Bip01 {s} Foot', (.1 * d, .02, .18), fwd, up),
              (f'Bip01 {s} Clavicle', 'Bip01 Spine2', (.02 * d, 1.53, 0), left * d, fwd), (f'Bip01 {s} UpperArm', f'Bip01 {s} Clavicle', (x, 1.53, 0), down, fwd),
              (f'Bip01 {s} Forearm', f'Bip01 {s} UpperArm', (x, 1.245, 0), down, fwd), (f'Bip01 {s} Hand', f'Bip01 {s} Forearm', (x, .921, 0), down, left * d)]
    sk = Skeleton(); sk.names = [b[0] for b in B] + [grip.PROP]; W = [mx.trs(b[2], mx.m3_to_q(np.stack([b[3], np.cross(b[4], b[3]), b[4]], 1))) for b in B]
    sk.parents = [sk.names.index(b[1]) if b[1] else -1 for b in B] + [sk.names.index(grip.HAND)]; t, q = [], []
    for i, M in enumerate(W): L = M if sk.parents[i] < 0 else np.linalg.inv(W[sk.parents[i]]) @ M; t.append(L[:3, 3]); q.append(mx.m3_to_q(L[:3, :3]))
    sk.rest_t, sk.rest_q, sk.rest_s = np.array(t + [grip.HOLD_T]), np.array(q + [grip.HOLD_Q]), np.ones((len(t) + 1, 3)); return sk


def swing(sk, T=50):
    """A cut with the right arm, from beside the head down across the body; the left arm hangs, swinging a little."""
    u = np.linspace(0, 1, T); s = u * u * (3 - 2 * u); turn = lambda ax, a: np.array([mx.q_axis_angle(np.array(ax, float), v) for v in a]); tr = {}
    for n in sk.names:
        i = sk.names.index(n)
        if n != grip.PROP: tr[i] = {'r': np.tile(sk.rest_q[i], (T, 1)), 't': np.tile(sk.rest_t[i], (T, 1))}
    def add(n, q): i = sk.names.index(n); tr[i]['r'] = np.array([mx.norm(mx.q_mul(sk.rest_q[i], v)) for v in q])
    add('Bip01 R UpperArm', turn((0, 1, 0), -(2.0 - 1.2 * s))); add('Bip01 R Forearm', turn((0, 1, 0), -(1.5 - 1.0 * s)))
    add('Bip01 L UpperArm', turn((0, 1, 0), .3 * np.sin(6 * u))); add('Bip01 L Thigh', turn((0, 1, 0), -.4 * s)); return Clip('cut', np.arange(T) / 30, tr)


def gap(c, sk, lo, hi):
    """How far the left palm is from the stretch of handle where it belongs."""
    R, P = th.world(c, sk); L, W = sk.names.index('Bip01 L Hand'), sk.names.index(grip.PROP); d = P[L] + th._ap(R[L], th.PALM) - P[W]; a = R[W][:, :, 1]
    return np.linalg.norm(d - a * np.clip((d * a).sum(1), lo, hi)[:, None], axis=1), P[W] + a


sk = body(); src = swing(sk)
for handle in ('sword', 'pole'):
    _, lo, hi = th.HANDLES[handle]; before, tip0 = gap(src, sk, lo, hi); c = copy.deepcopy(src)
    rep = polish.apply_hand_grip(c, sk, grip='2h', hands='always', handle=handle)['two_hands']; after, tip = gap(c, sk, lo - .02, hi + .02)
    ok(np.median(before) > .4, f'{handle}: the move is one-handed to begin with ({np.median(before):.2f} m)')
    ok(after.max() < .04 and rep['held_share'] > .95, f'{handle}: the left palm is on the handle in every frame (worst {after.max() * 100:.1f} cm)')
    ok(np.linalg.norm(tip - tip0, axis=1).max() < .7 and rep['weapon_shift_max_m'] < .25, f'{handle}: the cut keeps its path ({np.linalg.norm(tip - tip0, axis=1).max():.2f} m at most, 1 m up the blade)')
    ok(all(np.array_equal(c.tracks[i][k], src.tracks[i][k]) for i, n in enumerate(sk.names) if any(w in n for w in ('Pelvis', 'Thigh', 'Calf', 'Foot', 'Toe')) or n == 'Bip01' for k in 'rt'), f'{handle}: legs and hips are untouched')
    R, _ = th.world(c, sk); bend = [np.abs((R[sk.names.index(f'Bip01 {s} Forearm')][:, :, 0] * R[sk.names.index(f'Bip01 {s} UpperArm')][:, :, 1]).sum(1)).max() for s in 'LR']
    ok(max(bend) < 1e-3, f'{handle}: the elbows are hinges')
    jump = max(np.degrees(2 * np.arccos(np.clip(np.abs((q[1:] * q[:-1]).sum(1)), 0, 1))).max() for q in (c.tracks[sk.names.index(f'Bip01 {s} {b}')]['r'] for s in 'LR' for b in ('UpperArm', 'Forearm', 'Hand')))
    ok(jump < 25, f'{handle}: no arm bone jumps between two frames (worst {jump:.0f} degrees)')
c = copy.deepcopy(src); rep = polish.apply_hand_grip(c, sk, grip='2h'); after, _ = gap(c, sk, -.25, -.13)
ok('two_hands' not in rep and np.median(after) > .3, 'the default leaves a one-handed move one-handed')
try: th.always(c, sk, 'axe'); ok(False, 'an unknown handle is refused')
except ValueError: ok(True, 'an unknown handle is refused')
