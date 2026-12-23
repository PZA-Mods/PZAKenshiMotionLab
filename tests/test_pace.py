# The clock of an attack: the blow keeps its speed limit, a jump keeps its time, the weapon starts at the right hand.
# A made-up body with Kenshi's bone names, no game files. Author: PZA. GPLv3.
import copy, os, sys
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_two_hands import body, ok, swing
from motionlab import pace, weapon_arm as wa

sk = body(); src = swing(sk)
c = copy.deepcopy(src); r = pace.retime(c, sk, 'heavy')
ok(np.all(np.diff(c.times) > 0) and all(len(v[k]) == len(c.times) for v in c.tracks.values() for k in v), 'keys and times fit together')
ok(all(np.isfinite(v[k]).all() for v in c.tracks.values() for k in v), 'no broken numbers')
ok(0 < r['hits'][0] < r['length'], f"the blow lies inside the clip ({r['hits']} of {r['length']} s)")
ok(r['fastest']['blade'] < pace.FEEL['heavy']['blade'] * 1.15, f"the blade keeps its limit ({r['fastest']['blade']} m/s)")
b = copy.deepcopy(src); mid = float(src.times[len(src.times) // 2]); q = pace.retime(b, sk, 'heavy', blows=[mid]); ok(len(q['hits']) == 1 and abs(q['hits_moved_from'][0] - mid) < .01, 'a named blow is used')
cur = dict(r_prop_off=np.tile([0, 1.0, 0], (4, 1)), r_q_prop_w=np.tile([0, 0, 0, 1.0], (4, 1)), l_on_prop=np.zeros((4, 3)), reach_r=.6)
import motionlab.mathx as mx
ok(np.allclose(mx.q_to_m3(np.array([0, 0, 0, 1.0])), np.eye(3)), 'quaternion order x, y, z, w')
ok(wa.to_right_hand(cur) and np.allclose(cur['r_prop_off'], 0) and np.allclose(cur['l_on_prop'][:, 1], .6), 'a weapon hung elsewhere slides along itself to the right hand')
ok(not wa.to_right_hand(cur), 'and stays when it is there')
