# The weapon bone never leaves an export at its rest place by the wrist. Author: PZA. GPLv3.
import os, sys, tempfile
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from motionlab import grip, mathx as mx

BIND = {'Bip01 R Hand': (5, np.zeros(3), mx.q_identity(), 4),
        'Bip01 Prop2': (6, np.array([0.0, 0.0, -0.028]), mx.norm(np.array([0.0, 0.0, -0.7, 0.7])), 5)}


def ok(c, what):
    print(('PASS ' if c else 'FAIL ') + what)
    if not c: sys.exit(1)


def place(tr):
    _, bt, bq, _ = BIND['Bip01 Prop2']
    return [(bt + np.array(k[2]) / 10, mx.q_mul(bq, np.array(k[1]))) for k in tr[6]]


hand = [(0.0, (0, 0, 0, 1), (0, 0, 0))]
for name, tr in (('no weapon track', {5: hand}), ('weapon track at rest', {5: hand, 6: list(hand)}),
                 ('weapon only turned at the wrist', {5: hand, 6: [(0.0, (0, 0.7071, 0, 0.7071), (0, 0, 0))]})):
    ok(grip.fix_tracks(1.0, tr, BIND, 10.0), name + ': corrected')
    ok(all(np.allclose(t, grip.HOLD_T, atol=1e-6) and grip.angle(q, grip.HOLD_Q) < 0.1 for t, q in place(tr)), name + ': ends in the hold')
    ok(not grip.fix_tracks(1.0, tr, BIND, 10.0), name + ': a second run changes nothing')
moved = {5: hand, 6: [(0.0, (0, 0, 0, 1), (0, 0, 0)), (1.0, (0, 0, 0, 1), (0.9, 0, 0))]}
ok(not grip.fix_tracks(1.0, moved, BIND, 10.0), 'a clip with its own weapon movement is left alone')
ok(not grip.fix_tracks(1.0, {4: hand}, BIND, 10.0), 'a clip that does not move the hand is left alone')


class Sk: pass


sk = Sk(); sk.names = ['Bip01 R Hand', 'Bip01 Prop2']; sk.parents = [-1, 0]
sk.rest_t = [np.zeros(3), np.array([0, 0, -0.028])]; sk.rest_q = [mx.q_identity()] * 2
ok(grip.seat(sk) and np.allclose(sk.rest_t[1], grip.HOLD_T), 'a Kenshi skeleton is seated')
