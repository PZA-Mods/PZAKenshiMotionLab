# The clip-only .skeleton: bone chunks as Ogre writes them (stored length without the name). Author: PZA.
import os, struct, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..'))
from motionlab import kenshi_export as ke
bones = {'Bip01': (0, None, None, None), 'Bip01 Pelvis': (1, None, None, 0)}
d = ke.keys_only_prefix(bones)
p = d.index(b'\n') + 1; seen = {}
while p < len(d):                                   # read as the game does: name, handle, place, turn, and a scale only over 36
    cid, n = struct.unpack_from('<HI', d, p); p += 6
    if cid == ke.BONE:
        e = d.index(b'\n', p); name = d[p:e].decode(); h = struct.unpack_from('<H', d, e + 1)[0]; p = e + 1 + 30 + (12 if n > 36 else 0); seen[name] = h
    elif cid == ke.BONE_PARENT: assert struct.unpack_from('<HH', d, p) == (1, 0); p += 4
    else: raise SystemExit('FAIL: lost its place at %d (chunk %#x)' % (p, cid))
assert seen == {'Bip01': 0, 'Bip01 Pelvis': 1}, seen
assert ke.skeleton_prefix(d) == d
print('PASS keys-only prefix')
