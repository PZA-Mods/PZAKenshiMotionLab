# PZA's Kenshi Motion Lab - how a weapon sits in the hand. Author: PZA. GPLv3.
#
#   python -m motionlab.grip <clips.skeleton> [-o <out.skeleton>] [--check]
#
# Kenshi draws the held weapon on Bip01 Prop2, a child of the right hand. The bone's REST place is not a grip: it lies 2.8 cm
# from the wrist with the blade along the forearm. Every weapon clip of the game moves it 7-10 cm out into the palm and
# turns it, so the blade crosses the palm. A clip that leaves Prop2 at rest shows the sword growing out of the wrist with
# an open hand beside it. The numbers below are the game's own hold in its clip `sword ready`, the one whose handle runs
# closest to the middle of the palm (0.9 cm; measured 2026-12-22 with PZA's Fight Sandbox, --grip).
import argparse, struct, sys
import numpy as np
from . import mathx as mx

HAND, PROP = 'Bip01 R Hand', 'Bip01 Prop2'
HOLD_T = np.array([0.1007, 0.0197, -0.0292])          # metres, in the hand's frame
HOLD_Q = mx.norm(np.array([0.0715, 0.5473, -0.0107, 0.8338]))   # x y z w
AT_REST_M = 0.02                                      # nearer than this to the rest place is no grip, however it is turned


def angle(a, b):
    return float(np.degrees(2 * np.arccos(min(1.0, abs(float(np.dot(mx.norm(a), mx.norm(b))))))))


def at_rest(T, rest_t):
    """Do these local places (n,3 metres) never leave the bone's rest place?"""
    return float(np.linalg.norm(np.atleast_2d(T) - rest_t, axis=1).max()) < AT_REST_M


def seat(sk):
    """Give the skeleton's weapon bone the game's hold as its place when nothing moves it. True when it is a Kenshi
    people skeleton. The bone carries no skin, so the body does not change; the exporter still writes keys against the
    bind pose of the game's own file."""
    if PROP not in sk.names or HAND not in sk.names: return False
    p = sk.names.index(PROP)
    if sk.parents[p] != sk.names.index(HAND) or float(np.linalg.norm(sk.rest_t[p])) > 0.12: return False
    sk.rest_t[p], sk.rest_q[p] = HOLD_T.copy(), HOLD_Q.copy()
    return True


def key(bind_t, bind_q, units):
    """(rotation xyzw, translation) of the keyframe that puts the bone into the hold (Ogre: relative to the bind pose)."""
    q = mx.norm(mx.q_mul(mx.q_conj(bind_q), HOLD_Q))
    return tuple(float(x) for x in (q if q[3] >= 0 else -q)), tuple(float(x) for x in (HOLD_T - bind_t) * units)


def fix_tracks(length, tracks, bind, units):
    """Put the hold into one clip's tracks ({handle: [(time, q, t)]}) when its weapon bone is missing or never leaves the
    rest place. True when it did. bind: kenshi_export.bind_pose."""
    if PROP not in bind or HAND not in bind or bind[PROP][3] != bind[HAND][0]: return False
    if bind[HAND][0] not in tracks: return False      # a clip that does not move the hand leaves the weapon to other clips
    h, bt, bq, _ = bind[PROP]; keys = tracks.get(h)
    if keys and not at_rest(np.array([bt + np.array(k[2]) / units for k in keys]), bt):
        return False
    q, t = key(bt, bq, units)
    tracks[h] = [(0.0, q, t), (float(length), q, t)]
    return True


def main(argv=None):
    from . import kenshi_export as ke
    from .ogre import skeleton_read
    ap = argparse.ArgumentParser(description="Put the game's own weapon hold into clips that leave the weapon bone at rest.")
    ap.add_argument('skeleton'); ap.add_argument('-o', '--out'); ap.add_argument('--check', action='store_true', help='only name the clips')
    a = ap.parse_args(argv)
    bind = ke.bind_pose(a.skeleton); anims = []; wrong = []
    for an in skeleton_read.read(a.skeleton)[3]:
        name, length = an[0], an[1]; tracks = {h: [(k[0], tuple(k[1]), tuple(k[2])) for k in ks] for h, ks in an[2].items()}
        if fix_tracks(length, tracks, bind, ke.UNITS): wrong.append(name)
        anims.append((name, length, tracks))
    print(f'{len(wrong)} of {len(anims)} clips leave the weapon at the wrist' + (': ' + ', '.join(wrong) if wrong else ''))
    if a.check: return 1 if wrong else 0
    if not a.out: ap.error('-o is needed to write the corrected file')
    with open(a.skeleton, 'rb') as f: data = f.read()
    ke.write_skeleton(data, anims, a.out)
    return 0


if __name__ == '__main__': sys.exit(main())
