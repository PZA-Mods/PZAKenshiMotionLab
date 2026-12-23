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
# a thrust at full reach: the wrist alone cannot point the blade along the arm, a handle that turns in the fist can
R, P = th.world(src, sk); fore = P[hand] - P[sk.names.index('Bip01 R Forearm')]; fore /= np.linalg.norm(fore, axis=1, keepdims=True); up = np.cross(np.cross(fore, [0, 1.0, 0]), fore); up /= np.linalg.norm(up, axis=1, keepdims=True)
aim = (np.stack([np.cross(fore, up), fore, up], -1), want[1]); far = lambda c: np.degrees(np.arccos(np.clip((wa.held(c, sk)[0][:, :, 1] * fore).sum(1), -1, 1))); a, b = copy.deepcopy(src), copy.deepcopy(src)
wa.settle(a, sk, target=aim); wa.settle(b, sk, target=aim, loose=40.0); ok(far(a).max() > 25 and far(b).max() < far(a).max() - 15, f'a loose fist points the blade ({far(a).max():.0f} -> {far(b).max():.0f} deg off)')
ok(b.loose_hold and grip.PROP in [sk.names[k] for k in b.tracks] and not a.loose_hold, 'the turn in the fist has a track of its own, and only when asked for')
gone = far(b); polish.apply_hand_grip(b, sk, grip='2h', hands='source', wrists=False); ok(np.abs(far(b) - gone).max() < 1, 'the grip step leaves it alone')
# a cut that lands with the flat: the handle rolls in the fist, everything else stays
c = copy.deepcopy(src); c.times = c.times / 4; W, w = wa.held(c, sk); v = np.gradient(w + .8 * W[:, :, 1], c.times, axis=0); v -= W[:, :, 1] * (v * W[:, :, 1]).sum(1, keepdims=True); v /= np.linalg.norm(v, axis=1, keepdims=True); at = int(np.linalg.norm(np.gradient(w + .8 * W[:, :, 1], c.times, axis=0), axis=1).argmax())
pr = sk.names.index(grip.PROP); H = th.world(c, sk)[0][hand]; edge = lambda c: np.degrees(np.arccos(np.clip((wa.held(c, sk)[0][at, :, 2] * v[at]).sum(), -1, 1)))
y = W[:, :, 1]; z = np.cross(v, y); Z = np.cos(np.radians(60)) * v + np.sin(np.radians(60)) * z; F = np.stack([np.cross(y, Z), y, Z], -1); c.tracks[pr] = dict(r=th._quats(th._tr(H) @ F, np.asarray(sk.rest_q[pr])), t=np.tile(np.asarray(sk.rest_t[pr], float), (len(y), 1)))
a = copy.deepcopy(c); r = wa.lead_edge(a, sk); fast = r['edge_off_before_deg'] != r['edge_off_the_cut_deg']; ok(edge(c) > 55 and edge(a) < 15 and fast, f'the edge goes first ({edge(c):.0f} -> {edge(a):.0f} deg off, rolled {r["rolled_max_deg"]:.0f})')
ok(np.abs(wa.held(a, sk)[0][:, :, 1] - y).max() < 1e-6 and np.abs(wa.held(a, sk)[1] - w).max() < 1e-9, 'the line of the blade and the grip stay')
a = copy.deepcopy(c); r = wa.lead_edge(a, sk, most=20.0); ok(r['rolled_max_deg'] <= 20.01, 'the roll keeps to its limit'); ok(r['roll_step_max_deg'] < 15, f"and does not jump ({r['roll_step_max_deg']})")
import motionlab.reference as rf
nm = ['root', 'pelvis', 'spine_01', 'spine_02', 'spine_03', 'neck_01', 'head'] + [f'{x}_{s}' for s in 'lr' for x in ('clavicle', 'upperarm', 'lowerarm', 'hand', 'thigh', 'calf', 'foot', 'ball')]
t = rf.RIGS['unreal']; ok(all(v in nm for v in t.values() if isinstance(v, str)), 'the Unreal-style rig table names real bones')
