# PZA's Kenshi Motion Lab - unit tests for skill_tier.py (--skill 10|50|90).
# Author: PZA. GPLv3.   python tests/test_skill_tier.py   (no game files required)
import copy
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from synthetic import make_biped
from motionlab import bake, existing, motion, skill_tier as st

fails = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


m = make_biped()
sk = m.skeleton
drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(m)))
src_def = [c for c in motion.standard_clips(drv) if c.name == "walk"][0]
base_clip = bake.bake(drv, src_def, fps=30)
base_len = float(base_clip.times[-1])

# 1. Skill 50 (Veteran) is an exact neutral no-op
c50 = copy.deepcopy(base_clip)
r50 = st.apply_skill_tier(c50, sk, skill=50)
ok(not r50["applied"] and abs(float(c50.times[-1]) - base_len) < 1e-6,
   f"skill 50 is neutral no-op (len={c50.times[-1]:.3f}s)")

# 2. Skill 10 (Novice) slows cycle (>1.12x) and adds measurable post-strike wobble
c10 = copy.deepcopy(base_clip)
r10 = st.apply_skill_tier(c10, sk, skill=10)
ok(r10["applied"] and r10["tier"] == "novice" and r10["min_skill_hint"] == 0, "skill 10 tagged novice (min_skill=0)")
ok(r10["length_after_s"] > base_len * 1.12 and r10["wobble_deg"] >= 5.0,
   f"skill 10 slows cycle ({base_len:.2f}s -> {r10['length_after_s']:.2f}s, wobble={r10['wobble_deg']} deg)")

# 3. Skill 90 (Master) tightens cycle (<0.88x) and increases peak hand speed
c90 = copy.deepcopy(base_clip)
r90 = st.apply_skill_tier(c90, sk, skill=90)
ok(r90["applied"] and r90["tier"] == "master" and r90["min_skill_hint"] == 60, "skill 90 tagged master (min_skill=60)")
ok(r90["length_after_s"] < base_len * 0.88,
   f"skill 90 tightens cycle ({base_len:.2f}s -> {r90['length_after_s']:.2f}s)")
ok(r90["peak_hand_speed_after_mps"] > r10["peak_hand_speed_after_mps"],
   f"master peak hand speed ({r90['peak_hand_speed_after_mps']:.2f} m/s) > novice ({r10['peak_hand_speed_after_mps']:.2f} m/s)")

# 4. All tracks remain finite with unit quaternions
for label, cl in (("10", c10), ("90", c90)):
    bad = False
    for tr in cl.tracks.values():
        if "r" in tr:
            norms = np.linalg.norm(tr["r"], axis=1)
            if not np.isfinite(norms).all() or float(np.max(np.abs(norms - 1.0))) > 1e-3:
                bad = True
    ok(not bad, f"skill {label}: all quaternions finite and unit-length")

# 5. Out-of-range skill values rejected
try:
    st.apply_skill_tier(copy.deepcopy(base_clip), sk, skill=150)
    ok(False, "skill 150 refused")
except ValueError:
    ok(True, "skill 150 refused with ValueError")

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
