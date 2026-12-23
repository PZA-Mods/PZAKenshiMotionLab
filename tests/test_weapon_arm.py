# The right arm of a sheet move: a wrist folded the wrong way is put right and the blade stays where the sheet points it.
# A made-up body with Kenshi's bone names, no game files. Author: PZA. GPLv3.
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_two_hands import body, ok, swing
from motionlab import grip, mathx as mx, polish, reference, two_hands as th, weapon_arm as wa

sk = body(); src = swing(sk); want = wa.held(src, sk); hand = sk.names.index('Bip01 R Hand')
bad = copy.deepcopy(src); q = mx.q_axis_angle(np.array([0, 0, 1.0]), np.radians(100)); bad.tracks[hand]['r'] = np.array([mx.norm(mx.q_mul(v, q)) for v in bad.tracks[hand]['r']])
off = lambda c: np.degrees(np.arccos(np.clip((wa.held(c, sk)[0][:, :, 1] * want[0][:, :, 1]).sum(1), -1, 1)))
def wrist(c):
    R, _ = th.world(c, sk); rel = th._tr(R[sk.names.index('Bip01 R Forearm')]) @ R[hand]
    return wa._outside(rel, mx.q_to_m3(sk.rest_q[hand]), wa.ac._role_bounds('r_hand', wa.ac.load_prior()['roles'], 0.0))[0]
ok(wrist(bad).max() > 10 and off(bad).max() > 60, f'the broken clip: wrist {wrist(bad).max():.0f} deg past its limit, blade {off(bad).max():.0f} deg off')
c = copy.deepcopy(bad); r = wa.settle(c, sk, target=want)
ok(wrist(c).max() < wa.SPARE, f'the wrist is inside its limits ({wrist(c).max():.1f})')
ok(np.median(off(c)) < 6 and off(c).max() < 30, f'the blade points where the sheet says (median {np.median(off(c)):.1f}, worst {off(c).max():.1f} deg)')
ok(np.linalg.norm(wa.held(c, sk)[1] - want[1], axis=1).max() < .08, 'the grip is where the sheet says')
ok(np.linalg.norm(np.diff(wa.held(c, sk)[1], 2, axis=0), axis=1).max() < .04, 'the hand does not jump')
ok(all(np.array_equal(c.tracks[i][k], bad.tracks[i][k]) for i, n in enumerate(sk.names) if i in bad.tracks and not any(w in n for w in ('R UpperArm', 'R Forearm', 'R Hand', grip.PROP)) for k in 'rt'), 'only the right arm moved')
a, b = copy.deepcopy(c), copy.deepcopy(c); polish.apply_hand_grip(a, sk, grip='2h', hands='source', wrists=False); polish.apply_hand_grip(b, sk, grip='2h', hands='source')
ok(np.abs(off(a) - off(c)).max() < 1 and np.abs(off(b) - off(c)).max() > 1, 'the grip step leaves chosen wrists alone, and still eases the others')
import motionlab.reference as rf
nm = ['root', 'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head'] + [f'{x}_{s}' for s in 'lr' for x in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot', 'ball')]
t = rf.RIGS['unreal']; ok(all(v in nm for v in t.values() if isinstance(v, str)), 'the Unreal-style rig table names real bones')
