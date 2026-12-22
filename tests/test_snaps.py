# No repair may make a hand jump, and a rolling body must keep its pelvis under its chest. A made-up body, no game files.
# Author: PZA. GPLv3.   python tests/test_snaps.py
import copy, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')); sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np
from synthetic import make_biped
from motionlab import anatomy_critic as ac, bake, curves, existing, gltf, mathx as mx, motion, reference, snaps

fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c: fails.append(msg)

TO = {'Bip01 Pelvis': 'Hips', 'Bip01 Spine': 'Spine', 'Bip01 Spine1': 'Spine1', 'Bip01 Spine2': 'Spine2', 'Bip01 Neck': 'Neck', 'Bip01 Head': 'Head'}
for s, S in (('L', 'Left'), ('R', 'Right')):
    for a, b in (('Thigh', 'UpLeg'), ('Calf', 'Leg'), ('Foot', 'Foot'), ('Toe0', 'ToeBase'), ('Clavicle', 'Shoulder'), ('UpperArm', 'Arm'), ('Forearm', 'ForeArm'), ('Hand', 'Hand')):
        TO['Bip01 %s %s' % (s, a)] = S + b
m = make_biped(); sk = m.skeleton; drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(m))); ro = reference.roles(sk); d = tempfile.mkdtemp()
src = {c.name: c for c in motion.standard_clips(drv)}; ang = lambda a, b: np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(1)), 0, 1)))

# 1. A game rig: the first spine bone hangs off its own root and always stands straight above the pelvis, while both turn in a roll
clip = bake.bake(drv, src['roll_forward'], fps=30); T = len(clip.times); names = ['mixamorig:' + TO.get(n, n.replace(' ', '_')) for n in sk.names]
ref = copy.deepcopy(m); ref.skeleton.names = names; p = os.path.join(d, 'a.glb'); gltf.write_glb(p, ref, [clip]); plain = curves.extract(p, fps=30)
hip, sp = ro['hips'], ro['spine']; W = []
for f in range(T):
    w = []
    for b in range(len(sk.names)):
        tr = clip.tracks.get(b, {}); M = mx.trs(tr['t'][f] if 't' in tr else sk.rest_t[b], tr['r'][f] if 'r' in tr else sk.rest_q[b], sk.rest_s[b]); w.append(M if sk.parents[b] < 0 else w[sk.parents[b]] @ M)
    W.append(w)
rest = sk.world_rest(); lift = np.array([0, rest[sp][1, 3] - rest[hip][1, 3], 0]); g = copy.deepcopy(ref); g.skeleton.parents = list(sk.parents); g.skeleton.parents[sp] = -1
g.skeleton.rest_t = np.array(sk.rest_t, float); g.skeleton.rest_q = np.array(sk.rest_q, float); g.skeleton.rest_t[sp] = rest[hip][:3, 3] + lift; g.skeleton.rest_q[sp] = mx.m3_to_q(rest[sp][:3, :3])
c2 = copy.deepcopy(clip); c2.tracks[sp] = {'t': np.array([w[hip][:3, 3] + lift for w in W]), 'r': np.array([mx.m3_to_q(w[sp][:3, :3]) for w in W])}
p = os.path.join(d, 'b.glb'); gltf.write_glb(p, g, [c2]); game = curves.extract(p, fps=30)
e = ang(plain['q_pel'], game['q_pel']); up = min(mx.q_rotate(q, np.array([0, 1.0, 0]))[1] for q in game['q_pel'])
ok(up < -.5, 'game rig: the pelvis goes upside down in a roll (up %.2f)' % up)
ok(e.max() < 12, 'game rig: the pelvis turns as on a plain rig (worst %.1f deg apart)' % e.max())

# 2. The back never flips from one side to the other when chest and pelvis pass half a turn
cur = copy.deepcopy(plain); n = len(cur['t']); a = np.radians(np.concatenate([np.linspace(0, 200, n // 2), np.linspace(200, 0, n - n // 2)]))
cur['q_pel'] = np.tile(mx.q_identity(), (n, 1)); cur['q_chest'] = np.array([mx.q_axis_angle(np.array([1.0, 0, 0]), v) for v in a])
b = bake.bake(drv, curves.curve_clip(drv, cur, 'fold'), fps=30).tracks[ro['chest']]['r']; s = ang(b[1:], b[:-1]).max()
ok(s < 25, 'the back folds past half a turn without a flip (biggest step %.0f deg)' % s)

# 3. The one-frame repair undoes itself where it makes a hand jump more. In the made-up clip the shoulders take back a fast turn of the whole body
def still():
    c = bake.Clip('x', np.arange(24) / 30, {i: {'r': np.tile(sk.rest_q[i], (24, 1)).astype(float)} for i in range(len(sk.names))})
    c.tracks[0]['t'] = np.tile(sk.rest_t[0], (24, 1)).astype(float); return c
c = still(); hand = ro["l_hand"]; sh = ro["l_shoulder"]; turn = np.radians(np.concatenate([np.zeros(8), np.linspace(0, 360, 7), np.full(9, 360)]))   # a full spin
for f in range(24):
    q = mx.q_axis_angle(np.array([0, 1.0, 0]), turn[f]); c.tracks[0]['r'][f] = mx.norm(mx.q_mul(q, sk.rest_q[0]))
    for k, out in ((ro['l_shoulder'], 1), (ro['r_shoulder'], -1)):      # both arms out to the sides, and staying there
        pr = mx.m3_to_q(rest[sk.parents[k]][:3, :3]); w = mx.q_mul(mx.q_conj(q), mx.q_axis_angle(np.array([0, 0, 1.0]), out * 1.4 * np.sign(rest[ro['l_shoulder']][0, 3])))
        c.tracks[k]['r'][f] = mx.norm(mx.q_mul(mx.q_mul(mx.q_mul(mx.q_conj(pr), w), pr), sk.rest_q[k]))
j0 = max(snaps.jumps(c, sk, ro[k]).max() for k in ('l_hand', 'r_hand')); r = ac.repair_masked_spans(c, sk); j1 = max(snaps.jumps(c, sk, ro[k]).max() for k in ('l_hand', 'r_hand'))
ok(j1 <= max(1.1 * j0, snaps.FLOOR_M) + 1e-6, 'the one-frame repair makes no hand jump (%.2f -> %.2f m, %d undone)' % (j0, j1, r['undone']))
ok(r['undone'] > 0, 'the check had something to undo')

# 4. A shoulder that must get from -100 to +75 degrees of twist does it through 0, over several frames
c = still(); ax = ac._bone_axes(sk)[sh]; el = ro['l_elbow']; eax = ac._bone_axes(sk)[el]; side = np.cross(eax, [0, 0, 1.0]); side = side / np.linalg.norm(side) if np.linalg.norm(side) > .1 else np.array([0, 1.0, 0])
for f in range(24):
    c.tracks[sh]['r'][f] = mx.q_mul(sk.rest_q[sh], mx.q_axis_angle(ax, np.radians(-100 if f < 12 else 75))); c.tracks[el]['r'][f] = mx.q_mul(sk.rest_q[el], mx.q_axis_angle(side, np.radians(80)))
was = snaps.jumps(c, sk, hand).max(); rep = snaps.ease_arms(c, sk, {s: np.zeros(24) for s in 'lr'}, lambda: None, lambda: 0); now = snaps.jumps(c, sk, hand).max()
tw = [np.degrees(ac.swing_twist_decompose(mx.q_mul(mx.q_conj(sk.rest_q[sh]), q), ax)[2]) for q in c.tracks[sh]['r']]
ok(was > snaps.FLOOR_M and now < max(.6 * was, snaps.FLOOR_M), 'the hand is eased (%.2f -> %.2f m per frame, per frame)' % (was, now))
ok(min(tw) > -101 and max(tw) < 76, 'the shoulder stays between where it was and where it goes (%.0f to %.0f deg)' % (min(tw), max(tw)))
# 5. Which way is front: a move that goes somewhere and ends facing there goes to +Z; a step back stays a step back
from motionlab import auto
def walk(z, turns):
    c = still(); y = np.radians(np.interp(np.arange(24), [0, 12, 23], turns)); c.tracks[0]['t'][:, 2] += np.linspace(0, z, 24)
    c.tracks[0]['r'] = np.array([mx.norm(mx.q_mul(mx.q_axis_angle(np.array([0, 1.0, 0]), v), sk.rest_q[0])) for v in y]); return c
for what, z, turns, flip in (('an attack that starts wound up, back to the target', 1.2, (180, 0, 0), False), ('an attack made towards -Z', -1.2, (0, 180, 180), True),
                             ('a step back', -1.2, (0, 0, 0), False), ('a clip that faces away and stays there', 0, (180, 180, 180), True)):
    c = walk(z, turns); r = auto._orient_and_ground_clip(c, sk, auto_front='travel', per_frame_ground=False); ok(r['flipped_front'] == flip, 'front: ' + what)
print('\n%d failed' % len(fails) if fails else '\nall passed'); sys.exit(1 if fails else 0)
