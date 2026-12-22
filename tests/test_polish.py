"""Unit tests for motionlab.polish (blend_to_idle, close_loop, apply_hand_grip + 2H off-hand IK).
Author: PZA. Licence: GPLv3 or later.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motionlab import mathx as mx, polish
from motionlab.bake import Clip
from motionlab.model import Skeleton


def _make_biped_skeleton():
    names = [
        "Bip01", "Bip01 Pelvis", "Bip01 Spine", "Bip01 Spine1",
        "Bip01 L Clavicle", "Bip01 L UpperArm", "Bip01 L Forearm", "Bip01 L Hand",
        "Bip01 R Clavicle", "Bip01 R UpperArm", "Bip01 R Forearm", "Bip01 R Hand",
        "Bip01 Prop2",
    ]
    parents = [-1, 0, 1, 2, 3, 4, 5, 6, 3, 8, 9, 10, 11]
    rest_t = np.array([
        [0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0],
        [0.0, 0.2, 0.0],
        [0.0, 0.2, 0.0],
        [0.05, 0.05, 0.0],
        [0.15, 0.0, 0.0],
        [0.0, -0.30, 0.0],
        [0.0, -0.28, 0.0],
        [-0.05, 0.05, 0.0],
        [-0.15, 0.0, 0.0],
        [0.0, -0.30, 0.0],
        [0.0, -0.28, 0.0],
        [0.0, 0.0, 0.0],
    ], dtype=np.float64)
    rest_q = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (len(names), 1))
    rest_s = np.ones((len(names), 3), dtype=np.float64)
    sk = Skeleton()
    sk.names = names
    sk.parents = parents
    sk.rest_t = rest_t
    sk.rest_q = rest_q
    sk.rest_s = rest_s
    return sk


def _make_test_clip(sk, T=60):
    ts = np.arange(T, dtype=np.float64) / 30.0
    tracks = {}
    for bi in range(len(sk.names)):
        ang = np.linspace(0.25, 0.95, T) if bi in (5, 6, 7, 9, 10, 11) else np.zeros(T)
        qs = np.array([mx.q_exp(np.array([1.0, 0.0, 0.0]) * a) for a in ang], dtype=np.float64)
        d = {"r": qs}
        if bi == 0:
            tr = np.tile(sk.rest_t[0], (T, 1))
            tr[:, 1] += np.linspace(0.05, -0.05, T)
            d["t"] = tr
        tracks[bi] = d
    return Clip(name="test_clip", times=ts, tracks=tracks)


def test_blend_to_idle():
    sk = _make_biped_skeleton()
    clip = _make_test_clip(sk, T=60)
    idle_pose = {bi: (sk.rest_t[bi].copy(), sk.rest_q[bi].copy()) for bi in range(len(sk.names))}
    rep = polish.blend_to_idle(clip, sk, idle_name="mock_idle", blend_s=0.35, idle_pose=idle_pose)
    assert rep["bones_blended"] == len(sk.names), rep
    assert rep["start_seam_deg"] < 1e-4, rep
    assert rep["end_seam_deg"] < 1e-4, rep
    # Mid-clip frame should remain close to original non-zero rotation
    mid_ang = polish._quat_angle_deg(clip.tracks[5]["r"][30], sk.rest_q[5])
    assert mid_ang > 25.0, f"Mid-clip motion was crushed: {mid_ang}"
    print(f"PASS test_blend_to_idle: start={rep['start_seam_deg']} deg, end={rep['end_seam_deg']} deg, mid={mid_ang:.1f} deg")


def test_close_loop():
    sk = _make_biped_skeleton()
    clip = _make_test_clip(sk, T=60)
    rep = polish.close_loop(clip, sk, window_frac=0.25)
    assert rep["seam_deg_before"] > 30.0, rep
    assert rep["seam_deg_after"] < 1e-4, rep
    assert abs(clip.tracks[0]["t"][0, 1] - clip.tracks[0]["t"][-1, 1]) < 1e-6
    print(f"PASS test_close_loop: seam {rep['seam_deg_before']} -> {rep['seam_deg_after']} deg")


def test_hand_grips_and_2h_lock():
    sk = _make_biped_skeleton()
    # Test fist preset reduces wrist deviation from rest
    clip = _make_test_clip(sk, T=30)
    before_deg = polish._quat_angle_deg(clip.tracks[11]["r"][15], sk.rest_q[11])
    rep_fist = polish.apply_hand_grip(clip, sk, grip="fist")
    after_deg = polish._quat_angle_deg(clip.tracks[11]["r"][15], sk.rest_q[11])
    assert after_deg < before_deg * 0.25, f"Fist wrist alignment did not tighten: {before_deg} -> {after_deg}"
    print(f"PASS test_hand_grip_fist: wrist dev {before_deg:.1f} -> {after_deg:.1f} deg")

    # Test 2h off-hand hilt lock pulls Bip01 L Hand close to Bip01 Prop2 hilt
    clip2 = _make_test_clip(sk, T=30)
    # Position right forearm across torso so hilt is well within left arm reach (~0.40m < 0.58m)
    clip2.tracks[9]["r"] = np.tile(np.array([0.0, 0.0, 0.0, 1.0]), (30, 1))
    clip2.tracks[10]["r"] = np.tile(mx.q_exp(np.array([0.0, 0.0, 1.0]) * 1.1), (30, 1))
    rep_2h = polish.apply_hand_grip(clip2, sk, grip="2h", hilt_offset_m=-0.12, lock_weight=0.95, near_m=None)
    lk = rep_2h["offhand_2h_lock"]
    assert lk["frames_locked"] == 30, lk
    assert lk["mean_hilt_err_after_m"] < lk["mean_hilt_err_before_m"] * 0.25, lk
    print(f"PASS test_hand_grip_2h: hilt err {lk['mean_hilt_err_before_m']:.3f}m -> {lk['mean_hilt_err_after_m']:.3f}m ({lk['frames_locked']}/30 frames locked)")


def test_offhand_lock_fades():
    times = np.arange(60) / 30.0
    dist = np.where((np.arange(60) // 6) % 2 == 0, 0.40, 0.80)      # the handle jumps in and out of a 0.6 m arm's reach
    w = polish._lock_weights(times, dist, 0.6, np.zeros(60), None)
    assert np.abs(np.diff(w)).max() < 0.25, w
    far = polish._lock_weights(times, np.full(60, 0.40), 0.6, np.full(60, 0.80), 0.30)
    assert far.max() < 1e-6, "a one-handed move must stay one-handed"
    near = polish._lock_weights(times, np.full(60, 0.40), 0.6, np.full(60, 0.10), 0.30)
    assert near.min() > 0.999
    print("PASS test_offhand_lock_fades")


if __name__ == "__main__":
    test_blend_to_idle()
    test_close_loop()
    test_offhand_lock_fades()
    test_hand_grips_and_2h_lock()
    print("ALL POLISH TESTS PASSED")
