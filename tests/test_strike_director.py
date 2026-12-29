# PZA's Kenshi Motion Lab - unit tests for strike_director.py (Strike Director & Blade Clearance).
# Author: PZA. GPLv3.   python tests/test_strike_director.py   (no game files required)
import os
import sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from synthetic import make_biped
from motionlab import bake, existing, mathx as mx, motion, strike_director as sd

fails = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def _add_prop2(m):
    """Attach a synthetic Bip01 Prop2 weapon socket to Bip01 R Hand on the test biped."""
    sk = m.skeleton
    if "Bip01 Prop2" in sk.names:
        return m
    r_hand = sk.names.index("Bip01 R Hand")
    sk.names.append("Bip01 Prop2")
    sk.parents.append(r_hand)
    sk.rest_t.append(np.array([0.0, -0.04, 0.0], dtype=float))
    sk.rest_q.append(np.array([0.0, 0.0, 0.0, 1.0], dtype=float))
    sk.rest_s.append(np.array([1.0, 1.0, 1.0], dtype=float))
    return m


m = _add_prop2(make_biped())
sk = m.skeleton
drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(m)))
idle_def = [c for c in motion.standard_clips(drv) if c.name == "idle"][0]

# 1. Blade self-stab clearance guard resolves an inward-pointing blade grazing the thigh/coat
clip1 = bake.bake(drv, idle_def, fps=30)
idx = sd._resolve_indices(sk)
ok(idx is not None, "resolved right-arm and Bip01 Prop2 bone indices")

# Deliberately aim Prop2 inward toward the right thigh on frames 10..40
Q, Tr, Sc = sd._extract_arrays(clip1, sk)
for fi in range(10, 41):
    W = sd._frame_world(sk, Q[fi], Tr[fi], Sc[fi])
    hilt = W[idx["prop"]][:3, 3]
    knee = W[idx["r_kn"]][:3, 3]
    sd._rotate_bone_toward(W, Q[fi], sk, idx["prop"], mx.norm(W[idx["prop"]][:3, 1]), mx.norm(knee - hilt), weight=1.0)
sd._write_back_bones(clip1, Q, (idx["prop"],))

rep_clr = sd.blade_clearance_pass(clip1, sk, blade_len=1.05, cloth_margin=0.06)
ok(rep_clr["applied"] and rep_clr["frames_adjusted"] >= 20,
   f"clearance guard detected and adjusted penetrating frames ({rep_clr['frames_adjusted']})")
ok(rep_clr["min_clearance_before_m"] < 0.0 and rep_clr["min_clearance_after_m"] > rep_clr["min_clearance_before_m"] + 0.08,
   f"clearance improved from {rep_clr['min_clearance_before_m']:+.3f} m to {rep_clr['min_clearance_after_m']:+.3f} m")

# 2. Thrust director aligns blade straight along the thrust line and maintains positive clearance
clip2 = bake.bake(drv, idle_def, fps=30)
# Point forearm forward (+Z) and Prop2 perpendicular (+Y) so before angle is ~90 deg
Q2, Tr2, Sc2 = sd._extract_arrays(clip2, sk)
for fi in range(len(clip2.times)):
    W = sd._frame_world(sk, Q2[fi], Tr2[fi], Sc2[fi])
    el = W[idx["r_el"]][:3, 3]
    ha = W[idx["r_ha"]][:3, 3]
    sd._rotate_bone_toward(W, Q2[fi], sk, idx["r_el"], ha - el, np.array([0.0, 0.0, 1.0]), weight=1.0)
    W = sd._frame_world(sk, Q2[fi], Tr2[fi], Sc2[fi])
    sd._rotate_bone_toward(W, Q2[fi], sk, idx["prop"], mx.norm(W[idx["prop"]][:3, 1]), np.array([0.0, 1.0, 0.0]), weight=1.0)
sd._write_back_bones(clip2, Q2, (idx["r_el"], idx["prop"]))

rep_th = sd.apply_strike_director(clip2, sk, intent="thrust", chamber_s=0.8, thrust_s=1.5, blade_len=1.05)
ok(rep_th["applied"] and rep_th["intent"] == "thrust", "thrust director ran cleanly")
ok(rep_th["blade_to_forearm_before_deg"] > 60.0 and rep_th["blade_to_forearm_after_deg"] < 15.0,
   f"thrust director aligned blade ({rep_th['blade_to_forearm_before_deg']} deg -> {rep_th['blade_to_forearm_after_deg']} deg)")
ok(rep_th["clearance"]["min_clearance_after_m"] > -0.02,
   f"thrust director preserved blade clearance ({rep_th['clearance']['min_clearance_after_m']:+.3f} m)")

# 3. intent='off' is a clean no-op
rep_off = sd.apply_strike_director(clip2, sk, intent="off")
ok(not rep_off["applied"] and rep_off["intent"] == "off", "intent='off' is a clean no-op")

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
