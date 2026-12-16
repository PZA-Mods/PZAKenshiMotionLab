# Unit tests for motionlab.footskate (Kovar et al. 2002 5-phase analytical footskate cleanup).
# Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import bake, footskate, mathx as mx, model


def _make_biped_legs_skel():
    sk = model.Skeleton()
    bones = [
        ("Hips",         -1, [0.0, 0.95, 0.0]),
        ("LeftUpLeg",     0, [0.10, -0.05, 0.0]),
        ("LeftLeg",       1, [0.0, -0.42, 0.0]),
        ("LeftFoot",      2, [0.0, -0.40, 0.0]),
        ("RightUpLeg",    0, [-0.10, -0.05, 0.0]),
        ("RightLeg",      4, [0.0, -0.42, 0.0]),
        ("RightFoot",     5, [0.0, -0.40, 0.0]),
    ]
    for nm, par, t in bones:
        sk.names.append(nm)
        sk.parents.append(par)
        sk.rest_t.append(np.array(t, float))
        sk.rest_q.append(mx.q_identity())
        sk.rest_s.append(np.ones(3))
    return sk


def test_kovar_eliminates_footskate():
    """Plant a 6 cm horizontal skate during stance; Kovar 5-phase cleanup must lock feet to < 5 mm."""
    sk = _make_biped_legs_skel()
    T = 30
    ts = np.linspace(0.0, 1.0, T)
    hips = sk.names.index("Hips")
    # Root drifts forward 6 cm slowly during stance (causing both feet to skate along the floor!)
    t_hips = np.column_stack([np.zeros(T), np.full(T, 0.92), np.linspace(0.0, 0.08, T)])
    clip = bake.Clip("skating_stance", ts, {hips: {"t": t_hips}}, loop=False)

    rep = footskate.cleanup_footskate(clip, sk, height_margin=0.06, vel_thresh=0.35)
    print("Footskate report:", rep)
    assert rep["plant_intervals"] >= 2, f"Expected both feet planted: {rep}"
    assert rep["max_slide_before_m"] > 0.03, f"Expected initial skate > 3cm: {rep}"
    assert rep["max_slide_after_m"] < 0.005, f"Expected skate locked < 5mm: {rep}"
    print(f"PASS test_kovar_eliminates_footskate: slide {rep['max_slide_before_m']}m -> {rep['max_slide_after_m']}m")


if __name__ == "__main__":
    test_kovar_eliminates_footskate()
    print("ALL FOOTSKATE TESTS PASSED")
