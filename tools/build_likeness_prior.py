"""Build the Kenshi-likeness table (motionlab/data/kenshi_likeness_prior.json) from Kenshi's own animations.

Numbers only: per channel 13 percentiles over all frames, per joint the axis it swings about, and for the pose a
mean, a spread and principal components. No clip, key or pose of the game is stored. The limits come from a five-fold
check: every clip is scored by a table fitted without it.
Author: PZA. Licence: GPLv3 or later.   python tools/build_likeness_prior.py [--kenshi-dir DIR] [-o table.json]
"""
import argparse, json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path: sys.path.insert(0, ROOT)
from motionlab import likeness as lk

STEAM = r'C:\Program Files (x86)\Steam\steamapps\common\Kenshi'
SKELS = (r'data\character\meshes\male_skeleton\male_skeleton.skeleton', r'data\character\meshes\female_skeleton\female_skeleton.skeleton')


def build(paths, out_path, folds=5, seed=7):
    measured = []
    for p in paths:
        rig, anims = lk.read(p)
        for name, length, tracks in anims: measured.append(lk.channels(rig, tracks, length))
    idx = np.random.RandomState(seed).permutation(len(measured)); held = []
    for k in range(folds):
        test = set(int(i) for i in idx[k::folds]); part = lk.fit([m for i, m in enumerate(measured) if i not in test])
        held += [lk.score(measured[i], part) for i in sorted(test) if measured[i]['moving']]
    prior = lk.set_limits(lk.fit(measured, source="Kenshi's own male and female animations"), held)
    lk.check_prior(prior)
    with open(out_path, 'w', encoding='utf-8', newline='\n') as f: json.dump(prior, f, separators=(',', ':'))
    print('wrote %s: %d clips, %d frames, %d channels, %d pose components, limits %s (from %d clips held out)'
          % (out_path, prior['source_clips'], prior['source_frames'], len(prior['channels']), len(prior['pose']['var']), prior['limits'], len(held)))
    hinges = sorted(k.split('/')[1] for k in prior['channels'] if lk.group(k, prior['channels']) == 'hinge')
    print('hinges (joints Kenshi swings about one axis only):', ', '.join(hinges))
    return prior


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--kenshi-dir', default=os.environ.get('KENSHI_DIR', STEAM)); ap.add_argument('-o', '--out', default=lk.PRIOR_PATH)
    a = ap.parse_args(); paths = [os.path.join(a.kenshi_dir, s) for s in SKELS]; missing = [p for p in paths if not os.path.exists(p)]
    if missing: sys.exit('not found: ' + ', '.join(missing))
    build(paths, a.out)
