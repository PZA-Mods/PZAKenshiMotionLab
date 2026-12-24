# Knees and elbows are hinges: the repair puts them back on their axis and moves nothing else.
# A made-up leg, no game files.   Author: PZA. GPLv3.   python tests/test_hinge.py
import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from motionlab import bake, hinge, mathx as mx
from motionlab.model import Skeleton

fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c: fails.append(msg)

def leg():
    """hips > thigh > shin > foot; hips and thigh have rest turns that are not the identity (as real rigs have)."""
    sk = Skeleton(); r = np.random.RandomState(4)
    def q(): return mx.norm(np.append(r.normal(size=3) * .3, 1.0))
    for name, par, t in (('hips', -1, (0, 1, 0)), ('thigh', 0, (0.1, 0, 0)), ('shin', 1, (0, -0.45, 0.02)), ('foot', 2, (0.01, -0.45, 0))):
        sk.names.append(name); sk.parents.append(par); sk.rest_t.append(np.array(t, float)); sk.rest_s.append(np.ones(3))
        sk.rest_q.append(q() if par < 1 else mx.q_axis_angle(np.array([1.0, 0, 0]), 0.05))      # the leg hangs nearly straight at rest
    return sk
sk = leg(); ROLES = {'l_thigh': 1, 'l_knee': 2, 'l_foot': 3}; H = np.array([1.0, 0, 0]); HINGES = {'l_knee': (H, 0.0, 150.0)}
aa = lambda ax, deg: np.array([mx.q_axis_angle(np.asarray(ax, float), np.radians(d)) for d in np.atleast_1d(deg)])
mul = lambda a, b: np.array([mx.q_mul(x, y) for x, y in zip(a, b)])
def clean(n=60, bend=None):
    """A leg that swings at the hip and bends at the knee about H only."""
    t = np.arange(n) / 30.0; bend = 20 + 60 * (0.5 - 0.5 * np.cos(4 * t)) if bend is None else bend
    c = bake.Clip('leg', t, {}); r = np.random.RandomState(1)
    c.tracks[1] = {'r': mul(np.tile(sk.rest_q[1], (n, 1)), aa(r.normal(size=3), 30 * np.sin(3 * t)))}
    c.tracks[2] = {'r': mul(np.tile(sk.rest_q[2], (n, 1)), aa(H, bend))}
    c.tracks[3] = {'r': mul(np.tile(sk.rest_q[3], (n, 1)), aa((0, 0, 1), 15 * np.sin(5 * t)))}
    return c
def spoil(c, roll):
    """Roll the thigh about its own length and turn the shin back: every joint stays where it was, the knee is off its hinge."""
    n = len(c.times); tb = mx.norm(sk.rest_t[2]); d = aa(tb, roll)
    c.tracks[1]['r'] = mul(c.tracks[1]['r'], d); c.tracks[2]['r'] = mul(np.array([mx.q_conj(x) for x in d]), c.tracks[2]['r']); return c
def places(c): return {b: hinge._world_p(c, sk, b) for b in (2, 3)}, hinge._world_q(c, sk, 3)
turn = lambda a, b: np.degrees(2 * np.arccos(np.clip(np.abs((a * b).sum(1)), 0, 1)))

# 1. a clean leg is left alone
c = clean(); a0 = {b: c.tracks[b]['r'].copy() for b in (1, 2, 3)}; rep = hinge.repair_clip(c, sk, hinges=HINGES, roles=ROLES)['l_knee']
ok(rep['off_axis_before_deg'] < 0.01 and max(turn(a0[b], c.tracks[b]['r']).max() for b in (1, 2, 3)) < 0.01, 'a leg that is already a hinge is not changed (%.3f deg)' % max(turn(a0[b], c.tracks[b]['r']).max() for b in (1, 2, 3)))
# 2. a rolled thigh comes back, and knee, ankle and the foot's facing do not move
n = 60; roll = 35 * np.sin(np.arange(n) / 7.0) + 20; c = spoil(clean(), roll); P0, F0 = places(c); off0, _ = hinge.off_axis(c, sk, 2, H)
rep = hinge.repair_clip(c, sk, hinges=HINGES, roles=ROLES)['l_knee']; P1, F1 = places(c); off1, bend = hinge.off_axis(c, sk, 2, H)
ok(off0.max() > 20 and off1.max() < 0.01, 'the knee is back on its hinge (%.1f -> %.4f deg off)' % (off0.max(), off1.max()))
ok(max(np.linalg.norm(P1[b] - P0[b], axis=1).max() for b in (2, 3)) < 1e-6, 'knee and ankle stay where they were (%.1e m)' % max(np.linalg.norm(P1[b] - P0[b], axis=1).max() for b in (2, 3)))
ok(turn(F0, F1).max() < 1e-3, "the foot keeps its facing (%.1e deg)" % turn(F0, F1).max())
ok(turn(a0[1], c.tracks[1]['r']).max() < 0.01 and turn(a0[2], c.tracks[2]['r']).max() < 0.01, 'thigh and shin are the clean ones again (%.4f deg)' % turn(a0[1], c.tracks[1]['r']).max())
ok(bend.min() > 0 and rep['roll_max_deg'] > 30, 'the knee bends to its own side only (%.0f to %.0f deg); the report gives the roll (%.0f deg)' % (bend.min(), bend.max(), rep['roll_max_deg']))
# 3. a roll of more than a quarter turn: the wrong-side answer (knee bending backwards) is never taken
c = spoil(clean(), np.full(n, 140.0)); P0, F0 = places(c); hinge.repair_clip(c, sk, hinges=HINGES, roles=ROLES); P1, F1 = places(c); _, bend = hinge.off_axis(c, sk, 2, H)
ok(bend.min() > 0 and np.linalg.norm(P1[3] - P0[3], axis=1).max() < 1e-6, 'a thigh rolled 140 degrees: still the forward bend (%.0f to %.0f deg), ankle in place' % (bend.min(), bend.max()))
# 4. a leg that goes straight in the middle: the roll is carried across, nothing jumps, the ankle moves little
b = np.concatenate([np.linspace(60, 0, 20), np.zeros(10), np.linspace(0, 60, 30)]); c = spoil(clean(bend=b), np.full(n, 30.0)); P0, F0 = places(c)
rep = hinge.repair_clip(c, sk, hinges=HINGES, roles=ROLES)['l_knee']; P1, F1 = places(c); off1, _ = hinge.off_axis(c, sk, 2, H)
step = turn(c.tracks[1]['r'][1:], c.tracks[1]['r'][:-1]).max(); moved = np.linalg.norm(P1[3] - P0[3], axis=1).max()
ok(off1.max() < 0.01 and rep['frames_carried'] >= 10, 'straight frames: on the hinge, %d frames carried' % rep['frames_carried'])
ok(moved < 0.02 and step < 8, 'the ankle moves under 2 cm there (%.3f m) and the thigh never jumps (%.1f deg a frame at most)' % (moved, step))
# 5. a leg that never bends, a rig without the limb, no table
c = spoil(clean(bend=np.zeros(n)), np.full(n, 25.0)); rep = hinge.repair_clip(c, sk, hinges=HINGES, roles=ROLES)['l_knee']; off1, _ = hinge.off_axis(c, sk, 2, H)
ok(off1.max() < 0.01 and np.all(np.isfinite(c.tracks[1]['r'])), 'a leg that never bends still ends on its hinge, with real numbers')
ok(hinge.repair_clip(clean(), sk, hinges=HINGES, roles={'l_thigh': 1}) == {} and 'skipped' in hinge.repair_clip(clean(), sk, hinges={}, roles=ROLES), 'a rig without the limb is left alone; no axes means skipped, said so')
# 7. the foot's frame, as read from a reference clip, keeps where the toes point (it used to drop the sideways part)
from motionlab import curves
side = np.array([1.0, 0, 0]); head = lambda v: np.degrees(np.arctan2(v[0], v[2]))
for turn_deg in (0, 30, 60, -45):
    a = np.radians(turn_deg); toe = np.array([np.sin(a), -0.3, np.cos(a)]); F = curves._foot_frame(side, toe)
    ok(abs(head(F[:, 1]) - turn_deg) < 1e-6 and abs(np.linalg.det(F) - 1) < 1e-9 and abs(F[:, 1] @ toe / np.linalg.norm(toe) - 1) < 1e-9, 'a foot turned %d degrees keeps its turn and its pitch' % turn_deg)
F = curves._foot_frame(side, np.array([1.0, 0, 0])); ok(np.all(np.isfinite(F)) and abs(np.linalg.det(F) - 1) < 1e-9, 'toes straight along the pelvis side axis still give a real frame')
# 6. with the table that ships: Kenshi's four hinges and the side each bends to
hk = hinge.hinges_from_table()
if hk: ok(sorted(hk) == ['l_elbow', 'l_knee', 'r_elbow', 'r_knee'] and all(abs(np.linalg.norm(v[0]) - 1) < 1e-3 and v[1] < v[2] for v in hk.values()), "the shipped table gives Kenshi's four hinges")
print('\n%d failed' % len(fails) if fails else '\nall passed'); sys.exit(1 if fails else 0)
