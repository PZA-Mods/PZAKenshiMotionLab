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


def test_heel_raise_is_kept():
    """A 7 cm heel raise with the toe on the floor (a push-off, a tiptoe) is the motion, not skate: the ankle keeps
    its height, the toe stays where it is planted, and a flat planted foot is still locked."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import synthetic
    from motionlab import reference
    bip = synthetic.make_biped(props=True); sk = bip.skeleton; ro = reference.roles(sk)
    T = 61
    ts = np.arange(T) / 30.0
    tracks = {b: {"r": np.tile(np.asarray(sk.rest_q[b], float), (T, 1))} for b in range(len(sk.names))}
    tracks[0]["t"] = np.tile(np.asarray(sk.rest_t[0], float), (T, 1))
    clip = bake.Clip("heel_raise", ts, tracks, loop=False)
    W0 = sk.world_rest()
    lt, lk, lf, ltoe, rf = ro["l_thigh"], ro["l_knee"], ro["l_foot"], ro["l_toe"], ro["r_foot"]
    raise_m = 0.07 * np.sin(np.pi * np.clip((ts - 0.5) / 1.0, 0.0, 1.0)) ** 2
    for fi in range(T):          # the left ankle goes up, its foot pitches about the toe, the toe stays
        W = footskate._fk_all(clip, sk, fi)
        tgt = W0[lf][:3, 3] + np.array([0.0, raise_m[fi], 0.0])
        Rh, Rk = footskate._solve_2bone_leg_ik_world(W[lt][:3, 3], W[lk][:3, 3], W[lf][:3, 3], tgt, np.array([0.0, 0.0, 1.0]))
        Rth = Rh @ W[lt][:3, :3]
        clip.tracks[lt]["r"][fi] = mx.m3_to_q(W[sk.parents[lt]][:3, :3].T @ Rth)
        Rkn = Rk @ (Rh @ W[lk][:3, :3])
        clip.tracks[lk]["r"][fi] = mx.m3_to_q(Rth.T @ Rkn)
        Rf = mx.q_to_m3(mx.q_between(W0[ltoe][:3, 3] - W0[lf][:3, 3], W0[ltoe][:3, 3] - tgt)) @ W0[lf][:3, :3]
        clip.tracks[lf]["r"][fi] = mx.m3_to_q(Rkn.T @ Rf)

    def heights(c, bi):
        return np.array([footskate._fk_all(c, sk, fi)[bi][1, 3] for fi in range(T)])

    before = heights(clip, lf) - W0[lf][1, 3]
    assert before.max() > 0.065, f"the test clip should raise the heel 7 cm, has {before.max():.3f}"
    toe_before = np.array([footskate._fk_all(clip, sk, fi)[ltoe][:3, 3] for fi in range(T)])
    rep = footskate.cleanup_footskate(clip, sk)
    assert rep["plant_intervals"] >= 2, f"both feet should count as planted: {rep}"
    after = heights(clip, lf) - W0[lf][1, 3]
    assert after.max() > 0.060, f"the heel raise was flattened: {before.max() * 100:.1f} cm -> {after.max() * 100:.1f} cm"
    assert np.abs(after - before).max() < 0.02, f"the heel's path changed by {np.abs(after - before).max() * 100:.1f} cm"      # the first 3.5 cm ease in
    toe_after = np.array([footskate._fk_all(clip, sk, fi)[ltoe][:3, 3] for fi in range(T)])
    slide = float(np.linalg.norm((toe_after - toe_after[0])[:, [0, 2]], axis=1).max())
    assert slide <= float(np.linalg.norm((toe_before - toe_before[0])[:, [0, 2]], axis=1).max()) + 0.005, f"the planted toe slides {slide * 100:.1f} cm"
    flat = heights(clip, rf) - W0[rf][1, 3]
    assert np.abs(flat).max() < 0.005, f"the flat right foot left the floor: {np.abs(flat).max() * 100:.1f} cm"
    print(f"PASS test_heel_raise_is_kept: {before.max() * 100:.1f} cm before, {after.max() * 100:.1f} cm after, toe slide {slide * 1000:.1f} mm")


if __name__ == "__main__":
    test_kovar_eliminates_footskate()
    test_heel_raise_is_kept()
    print("ALL FOOTSKATE TESTS PASSED")
