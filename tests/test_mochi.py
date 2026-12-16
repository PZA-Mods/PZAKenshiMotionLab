# Unit tests for motionlab.mochi (MOCHI object/weapon interaction enhancement). Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import bake, mathx as mx, mochi, model


def _make_simple_biped():
    sk = model.Skeleton()
    bones = [
        ('Hips',          -1, [0.0, 0.95, 0.0]),
        ('Spine2',         0, [0.0, 0.42, 0.0]),
        ('RightArm',       1, [-0.20, 0.04, 0.0]),
        ('RightForeArm',   2, [0.0, -0.30, 0.0]),
        ('RightHand',      3, [0.0, -0.28, 0.0]),
        ('LeftArm',        1, [0.20, 0.04, 0.0]),
        ('LeftForeArm',    5, [0.0, -0.30, 0.0]),
        ('LeftHand',       6, [0.0, -0.28, 0.0]),
    ]
    for nm, par, t in bones:
        sk.names.append(nm)
        sk.parents.append(par)
        sk.rest_t.append(np.array(t, float))
        sk.rest_q.append(mx.q_identity())
        sk.rest_s.append(np.ones(3))
    return sk


def test_sparse_keyframe_and_object_cleanup():
    ts, pos, rot = mochi.author_from_sparse_keyframes(
        [0.0, 0.5, 1.0],
        [[0.0, 0.8, 0.35], [0.0, 1.15, 0.42], [0.15, 1.05, 0.40]],
        [np.eye(3), mx.q_to_m3(mx.q_axis_angle([0, 1, 0], 0.5)), mx.q_to_m3(mx.q_axis_angle([0, 1, 0], 1.0))],
        fps=30.0,
    )
    assert len(ts) == 31
    # Inject a huge jitter spike at frame 15
    pos_noisy = pos.copy()
    pos_noisy[15] += np.array([0.4, -0.3, 0.25])
    pos_clean, rot_clean, rep = mochi.clean_object_trajectory(pos_noisy, rot, dt=1.0 / 30.0)
    assert rep['outliers_fixed'] >= 1, f"Expected spike detected: {rep}"
    assert np.linalg.norm(pos_clean[15] - pos[15]) < 0.05, "Spike not smoothly repaired!"
    print(f"PASS test_sparse_keyframe_and_object_cleanup: fixed={rep['outliers_fixed']}, err={np.linalg.norm(pos_clean[15] - pos[15]):.4f}m")


def test_two_hand_crate_carry_lock():
    sk = _make_simple_biped()
    T = 30
    ts = np.linspace(0.0, 1.0, T)
    # Crate moving smoothly in front of character: surface points on left/right handles
    obj_pos = np.column_stack([np.zeros(T), 1.02 + 0.08 * np.sin(np.pi * ts), np.full(T, 0.36)])
    obj_rot = np.broadcast_to(np.eye(3), (T, 3, 3)).copy()
    # Crate surface handles at x = +-0.18
    surf = np.array([
        [-0.18, 0.0, 0.0], [0.18, 0.0, 0.0],
        [-0.18, 0.03, 0.0], [0.18, 0.03, 0.0],
    ], dtype=np.float64)

    # Pose arms reaching forward toward crate with noisy wrist drift!
    rng = np.random.default_rng(7)
    r_sh = sk.names.index('RightArm')
    l_sh = sk.names.index('LeftArm')
    r_el = sk.names.index('RightForeArm')
    l_el = sk.names.index('LeftForeArm')
    q_rsh = np.array([mx.q_axis_angle([1, 0, 0], -0.45 + rng.normal(0, 0.10)) for _ in range(T)])
    q_lsh = np.array([mx.q_axis_angle([1, 0, 0], -0.45 + rng.normal(0, 0.10)) for _ in range(T)])
    q_rel = np.array([mx.q_axis_angle([1, 0, 0], -0.95 + rng.normal(0, 0.08)) for _ in range(T)])
    q_lel = np.array([mx.q_axis_angle([1, 0, 0], -0.95 + rng.normal(0, 0.08)) for _ in range(T)])

    clip = bake.Clip('crate_carry', ts, {
        r_sh: {'r': q_rsh}, l_sh: {'r': q_lsh},
        r_el: {'r': q_rel}, l_el: {'r': q_lel},
    }, loop=False)

    rep = mochi.refine_clip_object_interaction(clip, sk, obj_pos, obj_rot, surf, hands=('r', 'l'), thresh_m=0.14)
    print("MOCHI crate carry report:", rep)
    for sd in ('r', 'l'):
        hr = rep['hands'][sd]
        assert hr['contact_frames'] >= 20, f"Expected sustained contact on {sd}: {hr}"
        assert hr['grasp_err_after_m'] < 0.01, f"Expected sub-1cm wrist lock on {sd}: {hr}"
        assert hr['grasp_err_after_m'] < 0.25 * hr['grasp_err_before_m']
    print(f"PASS test_two_hand_crate_carry_lock: R {rep['hands']['r']['grasp_err_before_m']}m -> {rep['hands']['r']['grasp_err_after_m']}m")


if __name__ == '__main__':
    test_sparse_keyframe_and_object_cleanup()
    test_two_hand_crate_carry_lock()
    print("ALL MOCHI TESTS PASSED")
