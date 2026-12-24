# The Kenshi-likeness score: learns ranges and hinges from reference clips, marks the frame and joint that leave them.
# A made-up body and made-up clips, no game files.   Author: PZA. GPLv3.   python tests/test_likeness.py
import copy, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
import numpy as np
from motionlab import likeness as lk

fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c: fails.append(msg)

J = [('Bip01', None, (0, 10, 0)), ('Bip01 Pelvis', 'Bip01', (0, 0, 0)), ('Bip01 Spine', 'Bip01 Pelvis', (0, 1, 0)), ('Bip01 Spine1', 'Bip01 Spine', (0, 1.5, 0)),
     ('Bip01 Spine2', 'Bip01 Spine1', (0, 1.5, 0)), ('Bip01 Neck', 'Bip01 Spine2', (0, 1.5, 0)), ('Bip01 Head', 'Bip01 Neck', (0, 1, 0)), ('Bip01 HeadNub', 'Bip01 Head', (0, 1.5, 0))]
for s, x in (('L', 1.0), ('R', -1.0)):
    J += [(f'Bip01 {s} Thigh', 'Bip01 Pelvis', (x, 0, 0)), (f'Bip01 {s} Calf', f'Bip01 {s} Thigh', (0, -4.6, 0)), (f'Bip01 {s} Foot', f'Bip01 {s} Calf', (0, -4.6, 0)),
          (f'Bip01 {s} Toe0', f'Bip01 {s} Foot', (0, -0.8, 1.5)), (f'Bip01 {s} Clavicle', 'Bip01 Neck', (x, 0, 0)), (f'Bip01 {s} UpperArm', f'Bip01 {s} Clavicle', (1.5 * x, 0, 0)),
          (f'Bip01 {s} Forearm', f'Bip01 {s} UpperArm', (0, -3, 0)), (f'Bip01 {s} Hand', f'Bip01 {s} Forearm', (0, -3, 0)),
          (f'Bip01 Prop{2 if s == "R" else 1}', f'Bip01 {s} Hand', (0.3 * x, -0.5, 0))]
H = {n: i for i, (n, _, _) in enumerate(J)}
def rig(scale=1.0):
    return lk.Rig({i: (n, tuple(scale * v for v in p), (0, 0, 0, 1), (1, 1, 1)) for i, (n, _, p) in enumerate(J)}, {i: H[par] for i, (_, par, _) in enumerate(J) if par})
def aa(axis, deg):
    a = np.radians(deg) / 2; ax = np.asarray(axis, float); return tuple(ax / np.linalg.norm(ax) * np.sin(a)) + (float(np.cos(a)),)
HINGE = {'Calf': (1, 0, 0), 'Forearm': (1, 0, 0)}
def clip(seed, n=50, speed=1.0, scale=1.0, knee_off=None, blade_in=False):
    """A slow made-up move: every joint sways, knees and elbows bend about X only. 25 keys a second."""
    r = np.random.RandomState(seed); tr = {}; t = np.arange(n) / 25.0
    for i, (name, _, _) in enumerate(J):
        part = name.split()[-1]; f = r.uniform(.3, .9) * speed; ph = r.uniform(0, 6.28); keys = []
        if part in HINGE: ax = np.array(HINGE[part], float); amp = r.uniform(20, 60)
        elif 'Prop' in name or 'Nub' in name or name == 'Bip01': ax = np.array([0, 0, 1.0]); amp = 0.0
        else: ax = r.normal(size=3); amp = r.uniform(5, 20)
        for k in range(n):
            ang = amp * (.5 + .5 * np.sin(6.28 * f * t[k] + ph)) if part in HINGE else amp * np.sin(6.28 * f * t[k] + ph); q = aa(ax, ang)
            if knee_off and name == 'Bip01 L Calf' and knee_off[0] <= k < knee_off[1]: q = aa((0, 0, 1), 20)
            if blade_in and name == 'Bip01 Prop2': q = aa((0, 0, 1), -100 * min(1, k / 10))      # the blade swings in across the body
            keys.append((float(t[k]), q, (0, 0, 0), (1, 1, 1)))
        tr[i] = keys
    return tr, float(t[-1])
R = rig(); ch = lambda *a, **k: lk.channels(k.pop('rig', R), *clip(*a, **k))
ref = [ch(s) for s in range(40)]

# 1. the table: learned, valid, survives JSON, finds the hinges by itself
held = []
for k in range(4):
    part = lk.fit([m for i, m in enumerate(ref) if i % 4 != k]); held += [lk.score(m, part) for i, m in enumerate(ref) if i % 4 == k]
P = lk.set_limits(lk.fit(ref, source='made up'), held); lk.check_prior(P); P2 = lk.check_prior(json.loads(json.dumps(P)))
ok(P['hinges'] == ['l_elbow', 'l_knee', 'r_elbow', 'r_knee'], 'knees and elbows are found to be hinges, nothing else (%s)' % P['hinges'])
ok(P['limits']['hinge'] == 0.0, 'the reference never leaves a hinge, so the hinge limit is 0')
a = lk.score(ch(100), P); b = lk.score(ch(100), P2)
ok(a['score'] == b['score'], 'a table read back from JSON scores the same')
ok('basis' in P['pose'] and all(k in P for k in ('axes', 'percentiles', 'channels')) and not any(k in P for k in ('clips', 'keys', 'frames_data')), 'the table holds statistics only')
# 2. a new clip of the same kind passes
v = [lk.verdict(lk.score(ch(s), P), P)[0] for s in range(100, 120)]
ok('fail' not in v and v.count('pass') >= 16, 'new clips of the same kind: none fails, most pass (%d pass, %d look)' % (v.count('pass'), v.count('look')))
# 3. a knee that leaves its hinge for ten frames: fail, and it says which knee and when
r = lk.score(ch(101, knee_off=(20, 30)), P); vd, why = lk.verdict(r, P); m = r['marks']['joint/l_knee/off_axis']
ok(vd == 'fail' and 'hinge' in why[0], 'a knee bent sideways fails (%s)' % why[0])
ok(set(np.nonzero(m)[0]) == set(range(20, 30)) and float(r['marks']['joint/r_knee/off_axis'].max()) == 0, 'exactly its ten frames are marked, on the left knee only')
ok(r['worst'][0]['channel'] == 'joint/l_knee/off_axis' or any(w['channel'] == 'joint/l_knee/off_axis' and 20 <= w['worst_frame'] < 30 for w in r['worst']), 'the report names the knee and a frame inside the fault')
rep = lk.report(r, P); json.dumps(rep); ok(rep['verdict'] == 'fail' and 'marks' not in rep and 'l_knee' in lk.text('x', rep), 'the report is JSON and readable')
# 4. the same move three times as fast: motion marks, no fail, the verdict does not change for speed alone
slow = lk.score(ch(102), P); fast = lk.score(ch(102, speed=3.0), P)
ok(fast['by_group']['motion'] > slow['by_group']['motion'] + 1 and fast['by_group']['hinge'] == 0 and lk.verdict(fast, P)[0] != 'fail', 'speed raises the motion group only (%.1f -> %.1f) and never fails a clip' % (slow['by_group']['motion'], fast['by_group']['motion']))
# 5. a bigger body is measured like the small one
big = lk.score(ch(103, rig=rig(1.4)), P); small = lk.score(ch(103), P)
ok(abs(big['score'] - small['score']) < 1e-6, 'a body 1.4 times the size scores the same (%.4f, %.4f)' % (big['score'], small['score']))
# 6. the blade swung in across the body is marked on the weapon channels; unarmed leaves them out
r = lk.score(ch(104, blade_in=True), P); wk = [k for k, e in r['marks'].items() if k.startswith('weapon/') and e.max() > 0]
ok(len(wk) > 0, 'a blade turned in across the body is marked (%s)' % ', '.join(wk))
r2 = lk.score(ch(104, blade_in=True), P, armed=False); ok(not any(k.startswith('weapon/') for k in r2['marks']), 'unarmed: no weapon channel is judged')
# 7. one-frame clips, and what must be refused
one = lk.channels(R, {i: k[:1] for i, k in clip(105)[0].items()}, 0.0); ok(one['frames'] == 1 and not one['moving'] and lk.score(one, P)['by_group']['motion'] == 0, 'a single pose is judged for angles, not speeds')
def refused(f, what):
    try: f()
    except lk.LikenessError: ok(True, 'refused: ' + what); return
    except Exception as e: ok(False, 'refused with the wrong error (%s): %s' % (type(e).__name__, what)); return
    ok(False, 'not refused: ' + what)
bad = copy.deepcopy(P); bad['channels']['ground/lowest_foot']['q'][3] = float('nan'); refused(lambda: lk.check_prior(bad), 'a table with a number that is not one')
bad = copy.deepcopy(P); bad['channels']['ground/lowest_foot']['q'][3] = 1e9; refused(lambda: lk.check_prior(bad), 'a table whose percentiles go down')
bad = copy.deepcopy(P); bad['pose']['basis'][0] = bad['pose']['basis'][0][:-1]; refused(lambda: lk.check_prior(bad), 'a table with a broken pose model')
bad = copy.deepcopy(P); bad['limits'] = {'hinge': -1}; refused(lambda: lk.check_prior(bad), 'a table with bad limits')
refused(lambda: lk.check_prior({'format': 'something else'}), 'another file')
tr, L = clip(106); tr[H['Bip01 L Calf']][5] = (0.2, (float('nan'), 0, 0, 1), (0, 0, 0), (1, 1, 1)); refused(lambda: lk.channels(R, tr, L), 'a clip with a key that is not a number')
refused(lambda: lk.channels(R, *clip(106)[:1], 1e9), 'a clip a year long')
refused(lambda: lk.Rig({0: ('Bone', (0, 0, 0), (0, 0, 0, 1), (1, 1, 1))}, {}), 'a skeleton that is not a Kenshi biped')
refused(lambda: lk.read(os.path.abspath(__file__)), 'a file that is not a .skeleton')
# 8. the table that ships
if os.path.exists(lk.PRIOR_PATH):
    T = lk.load_prior(); ok(T['hinges'] == ['l_elbow', 'l_knee', 'r_elbow', 'r_knee'] and T['limits']['hinge'] == 0.0 and T['source_clips'] >= 300, "the shipped table: Kenshi's knees and elbows are hinges (%d clips)" % T['source_clips'])
    txt = open(lk.PRIOR_PATH, encoding='utf-8').read(); ok(len(txt) < 80000 and 'Bip01' not in txt and '"keys"' not in txt, 'the shipped table is small and holds no bone tracks (%d bytes)' % len(txt))
print('\n%d failed' % len(fails) if fails else '\nall passed'); sys.exit(1 if fails else 0)
