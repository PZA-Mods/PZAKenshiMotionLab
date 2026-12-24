# Fuzz the likeness table reader and the clip sampler: broken tables and broken keys may only raise LikenessError,
# and whatever is accepted must score to finite numbers. A made-up body, no game files.
# Author: PZA. GPLv3.   python tests/fuzz/fuzz_likeness.py [rounds] [seed]
import copy, json, os, random, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', '..'))
import numpy as np
from motionlab import likeness as lk

J = [('Bip01', None, (0, 10, 0)), ('Bip01 Pelvis', 'Bip01', (0, 0, 0)), ('Bip01 Spine', 'Bip01 Pelvis', (0, 1, 0)), ('Bip01 Neck', 'Bip01 Spine', (0, 4, 0)), ('Bip01 Head', 'Bip01 Neck', (0, 1, 0))]
for s, x in (('L', 1.0), ('R', -1.0)):
    J += [(f'Bip01 {s} Thigh', 'Bip01 Pelvis', (x, 0, 0)), (f'Bip01 {s} Calf', f'Bip01 {s} Thigh', (0, -4.6, 0)), (f'Bip01 {s} Foot', f'Bip01 {s} Calf', (0, -4.6, 0)),
          (f'Bip01 {s} UpperArm', 'Bip01 Neck', (2 * x, 0, 0)), (f'Bip01 {s} Forearm', f'Bip01 {s} UpperArm', (0, -3, 0)), (f'Bip01 {s} Hand', f'Bip01 {s} Forearm', (0, -3, 0))]
J.append(('Bip01 Prop2', 'Bip01 R Hand', (-0.3, -0.5, 0))); H = {n: i for i, (n, _, _) in enumerate(J)}
RIG = lk.Rig({i: (n, p, (0, 0, 0, 1), (1, 1, 1)) for i, (n, _, p) in enumerate(J)}, {i: H[par] for i, (_, par, _) in enumerate(J) if par})
def clip(r, n=30):
    tr = {}
    for i in range(len(J)):
        ax = r.normal(size=3); ax /= np.linalg.norm(ax); amp = r.uniform(0, .5); f = r.uniform(.2, 1)
        tr[i] = [(k / 25.0, tuple(ax * np.sin(amp * np.sin(f * k) / 2)) + (float(np.cos(amp * np.sin(f * k) / 2)),), (0, 0, 0), (1, 1, 1)) for k in range(n)]
    return tr, (n - 1) / 25.0
r0 = np.random.RandomState(1); REF = [lk.channels(RIG, *clip(r0)) for _ in range(40)]
BASE = lk.set_limits(lk.fit(REF), [lk.score(m, lk.fit(REF)) for m in REF]); lk.check_prior(BASE)
JUNK = [None, 'x', -1, 0, 1e308, float('nan'), float('inf'), [], {}, [1, 2], True]

def mutate(obj, rnd, depth=0):
    if isinstance(obj, dict) and obj and rnd.random() < .8:
        k = rnd.choice(list(obj)); c = rnd.random()
        if c < .15: del obj[k]
        elif c < .35: obj[k] = rnd.choice(JUNK)
        else: obj[k] = mutate(obj[k], rnd, depth + 1)
        return obj
    if isinstance(obj, list) and obj and rnd.random() < .8:
        i = rnd.randrange(len(obj)); c = rnd.random()
        if c < .15: del obj[i]
        elif c < .35: obj[i] = rnd.choice(JUNK)
        elif c < .45: obj.append(rnd.choice(JUNK))
        else: obj[i] = mutate(obj[i], rnd, depth + 1)
        return obj
    if isinstance(obj, (int, float)) and not isinstance(obj, bool): return rnd.choice([obj * -1, obj * 1e6, obj + rnd.uniform(-1, 1), float('nan'), 0])
    return rnd.choice(JUNK)

def main(rounds=600, seed=3):
    rnd = random.Random(seed); r = np.random.RandomState(seed); refused = scored = 0
    for it in range(rounds):
        try:
            if it % 2 == 0:      # a broken table
                t = json.loads(json.dumps(mutate(copy.deepcopy(BASE), rnd), allow_nan=True)); lk.check_prior(t)
                res = lk.score(REF[it % len(REF)], t); lk.verdict(res, t)
            else:                # broken keys
                tr, L = clip(r); b = rnd.randrange(len(J)); k = rnd.randrange(len(tr[b])); t_, q, p, s = tr[b][k]; c = rnd.random()
                if c < .3: tr[b][k] = (t_, tuple(rnd.choice([float('nan'), float('inf'), 0.0, 1e30]) for _ in range(4)), p, s)
                elif c < .5: tr[b][k] = (rnd.choice([float('nan'), -5.0, 1e9]), q, p, s)
                elif c < .7: tr[b][k] = (t_, q, (rnd.choice([float('inf'), 1e30, float('nan')]), 0, 0), s)
                elif c < .8: tr[b] = []
                elif c < .9: L = rnd.choice([float('nan'), -1.0, 1e9, 0.0])
                else: tr[b] = list(reversed(tr[b]))
                res = lk.score(lk.channels(RIG, tr, L), BASE)
            vals = [res['score']] + list(res['by_group'].values())
            if not all(np.isfinite(v) for v in vals): print('FAIL round %d: a score that is not a number %s' % (it, vals)); return 1
            scored += 1
        except lk.LikenessError:
            refused += 1
        except Exception as e:
            print('FAIL round %d: %s: %s' % (it, type(e).__name__, e)); return 1
    print('fuzz_likeness: %d rounds, %d refused cleanly, %d scored to finite numbers' % (rounds, refused, scored)); return 0

if __name__ == '__main__':
    a = sys.argv[1:]; sys.exit(main(int(a[0]) if a else 600, int(a[1]) if len(a) > 1 else 3))
