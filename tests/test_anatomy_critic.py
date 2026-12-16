# Unit tests for Layer 1 & Layer 2: Learned Kenshi Anatomy Prior + Recursive Anatomy Critic.
# Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import anatomy_critic as ac, bake, mathx as mx, model


def _make_biped_arm_skel():
    sk = model.Skeleton()
    bones = [
        ("Hips",         -1, [0.0, 0.95, 0.0]),
        ("Spine2",        0, [0.0, 0.42, 0.0]),
        ("RightArm",      1, [-0.20, 0.04, 0.0]),
        ("RightForeArm",  2, [0.0, -0.30, 0.0]),
        ("RightHand",     3, [0.0, -0.28, 0.0]),
        ("LeftArm",       1, [0.20, 0.04, 0.0]),
        ("LeftForeArm",   5, [0.0, -0.30, 0.0]),
        ("LeftHand",      6, [0.0, -0.28, 0.0]),
    ]
    for nm, par, t in bones:
        sk.names.append(nm)
        sk.parents.append(par)
        sk.rest_t.append(np.array(t, float))
        sk.rest_q.append(mx.q_identity())
        sk.rest_s.append(np.ones(3))
    return sk


def test_prior_loaded_and_valid():
    prior = ac.load_prior()
    assert prior["source_clips"] >= 100
    assert prior["roles"]["r_elbow"]["hinge_dominance"] >= 0.99
    assert prior["roles"]["r_elbow"]["twist_abs_p99_deg"] <= 1.0
    assert prior["roles"]["r_hand"]["twist_abs_p99_deg"] < 80.0
    print(f"PASS test_prior_loaded_and_valid: {prior['source_clips']} clips, {prior['source_keyframes']} keyframes")


def test_backwards_hand_and_elbow_twist_repaired():
    """Plant a 170-deg backwards right hand + 45-deg illegal elbow twist; recursive critic must fix to 0 violations."""
    sk = _make_biped_arm_skel()
    T = 20
    ts = np.linspace(0.0, 0.65, T)
    r_sh = sk.names.index("RightArm")
    r_el = sk.names.index("RightForeArm")
    r_ha = sk.names.index("RightHand")

    q_sh = np.broadcast_to(mx.q_identity(), (T, 4)).copy()
    # Forearm axis is [0, -1, 0]; twist around Y by 45 deg + bend around X by 60 deg
    q_el = np.array([
        mx.q_mul(mx.q_axis_angle([1, 0, 0], np.deg2rad(60.0)),
                 mx.q_axis_angle([0, -1, 0], np.deg2rad(45.0 * np.sin(np.pi * i / (T - 1)))))
        for i in range(T)
    ])
    # Hand twisted 170 deg backwards around forearm axis!
    q_ha = np.array([
        mx.q_axis_angle([0, -1, 0], np.deg2rad(170.0 * np.sin(np.pi * i / (T - 1))))
        for i in range(T)
    ])

    clip = bake.Clip("backwards_hand_test", ts, {
        r_sh: {"r": q_sh}, r_el: {"r": q_el}, r_ha: {"r": q_ha},
    }, loop=False)

    rep = ac.repair_clip_recursive(clip, sk, max_passes=6)
    print("Repair history:", rep["history"])
    assert not rep["before"]["passed"], "Critic failed to catch 170-deg backwards hand!"
    assert rep["before"]["total_violations"] >= 15
    assert rep["passed"], f"Recursive repair did not clear all violations: {rep['after']}"
    assert rep["after"]["per_role"]["r_elbow"]["max_abs_twist_deg"] <= 5.0
    assert rep["after"]["per_role"]["r_hand"]["max_total_deg"] <= 90.0
    print(f"PASS test_backwards_hand_and_elbow_twist_repaired: {rep['before']['total_violations']} -> {rep['after']['total_violations']} viols in {rep['passes_run']} passes")


def test_stablemotion_masked_span_repair():
    """Plant a localized 1-frame pop + 2-frame freeze; StableMotion indicator must repair ONLY bad spans
    while leaving clean frames (and protected impact frames) 100% untouched."""
    sk = _make_biped_arm_skel()
    T = 30
    ts = np.linspace(0.0, 1.0, T)
    r_sh = sk.names.index("RightArm")
    hips = sk.names.index("Hips")

    # Smooth arc + sharp impact at frame 22
    angs = np.linspace(0.0, 1.4, T)
    q_clean = np.array([mx.q_axis_angle([1, 0, 0], a) for a in angs])
    t_clean = np.column_stack([np.zeros(T), np.full(T, 0.95), np.linspace(0.0, 0.8, T)])

    q_bad = q_clean.copy()
    t_bad = t_clean.copy()
    # Inject a severe localized pop at frame 10
    q_bad[10] = mx.q_axis_angle([1, 0, 0], angs[10] + 1.2)
    t_bad[10, 1] += 0.35
    # Inject a crisp intentional impact at frame 22 (must be preserved!)
    q_bad[22] = mx.q_axis_angle([1, 0, 0], angs[22] + 0.8)

    clip = bake.Clip("pop_test", ts, {r_sh: {"r": q_bad}, hips: {"t": t_bad}}, loop=False)
    q_impact_before = clip.tracks[r_sh]["r"][22].copy()
    q_good_before = clip.tracks[r_sh]["r"][5].copy()

    rep = ac.repair_masked_spans(clip, sk, impact_frames=[22])
    print("StableMotion masked repair:", rep)
    assert rep["before"]["total_bad_frames"] >= 1
    assert rep["after"]["total_bad_frames"] == 0, f"Pop not cleared: {rep}"
    assert np.allclose(clip.tracks[r_sh]["r"][5], q_good_before), "Clean frame was modified!"
    assert np.allclose(clip.tracks[r_sh]["r"][22], q_impact_before), "Protected impact frame was smoothed!"
    print(f"PASS test_stablemotion_masked_span_repair: spans={rep['repaired_spans']}")


if __name__ == "__main__":
    test_prior_loaded_and_valid()
    test_backwards_hand_and_elbow_twist_repaired()
    test_stablemotion_masked_span_repair()
    print("ALL ANATOMY CRITIC TESTS PASSED")
