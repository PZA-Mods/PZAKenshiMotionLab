# PZA's Kenshi Motion Lab - Unit tests for Active Ragdoll / PZAMeitouMotion hip-pivot,
# centripetal lean, pelvic roll, critically-damped landing dip & ZMP footwork physics.
# Standalone (no game files required): uses synthetic.make_biped().
# Author: PZA. Licence: GPLv3 or later.
import os
import sys
import tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import synthetic
from motionlab import (
    anatomy_critic as ac,
    auto,
    balance,
    existing,
    footskate,
    gltf,
    hinge,
    locomotion_physics as lp,
    motion,
    passes,
    reference,
)


def test_spring_and_landing_primitives():
    # 1. Critically-damped spring: zero overshoot on step, smooth lag behind ramp
    dt = 1.0 / 60.0
    step_in = np.concatenate([np.zeros(5), np.ones(120)])
    out = lp.damp_spring_1d(step_in, dt, duration=0.14)
    assert float(out.max()) <= 1.0001, f"critically damped spring overshot: {out.max()}"
    assert abs(float(out[-1]) - 1.0) < 1e-3, f"spring failed to settle: {out[-1]}"
    assert 0.05 < float(out[10]) < 0.90, f"spring should rise smoothly, got {out[10]}"

    ramp = np.linspace(0.0, 2.0, 90)
    lagged = lp.damp_spring_1d(ramp, dt, duration=0.14)
    assert float(np.mean(ramp[15:] - lagged[15:])) > 0.05, "spring should lag behind constant ramp"

    # 2. LandingRules critically-damped knee dip: zero below threshold, bounded by max_dip_m, decays smoothly
    assert lp.landing_dip_curve(0.0, 3.0) == 0.0
    assert lp.landing_dip_curve(0.05, 0.20) == 0.0
    ts = np.linspace(0.0, 0.50, 100)
    dips = [lp.landing_dip_curve(float(t), 2.8, max_dip_m=0.05) for t in ts]
    assert 0.015 <= max(dips) <= 0.0501, f"unexpected landing dip peak: {max(dips)}"
    assert dips[-1] < 0.25 * max(dips), f"landing dip failed to settle: peak={max(dips)}, end={dips[-1]}"

    # 3. FootIkRules ground-lock smoothstep fade
    assert lp._ground_lock_weight(0.0) == 1.0
    assert lp._ground_lock_weight(lp.FOOT_LIFT_FADE_START_M) == 1.0
    assert lp._ground_lock_weight(lp.FOOT_LIFT_FADE_END_M) == 0.0
    mid = lp._ground_lock_weight(0.5 * (lp.FOOT_LIFT_FADE_START_M + lp.FOOT_LIFT_FADE_END_M))
    assert abs(mid - 0.5) < 1e-6, f"expected smoothstep midpoint 0.5, got {mid}"
    print("PASS damp_spring_1d, landing_dip_curve, and _ground_lock_weight primitives")


def test_combat_hip_pivot_zmp_and_leg_ik():
    bip = synthetic.make_biped(props=True)
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    spec = os.path.join(ROOT, "motionlab", "data", "specs", "katana_combo_3hit.move.json")
    clip, _ = passes.synthesize(drv, spec, fps=30, name="katana_combo_3hit")

    b_before = balance.grade_balance(clip, bip.skeleton, weapon="falling_sun")
    rep = lp.refine_hip_and_footwork(clip, bip.skeleton, weapon="falling_sun", strength=0.65)
    b_after = balance.grade_balance(clip, bip.skeleton, weapon="falling_sun")

    assert "skipped" not in rep, f"unexpected skip: {rep}"
    assert rep["max_hip_lag_deg"] > 1.5, f"expected hip-pivot lag on 360 spin, got {rep['max_hip_lag_deg']}"
    assert rep["max_centripetal_lean_deg"] > 0.2, f"expected centripetal lean, got {rep['max_centripetal_lean_deg']}"
    assert rep["foot_ik_frames"] > 20, f"expected planted-foot leg IK frames, got {rep['foot_ik_frames']}"
    assert b_after["mean_zmp_outside_m"] < b_before["mean_zmp_outside_m"], (
        f"ZMP balance did not improve: {b_before['mean_zmp_outside_m']} -> {b_after['mean_zmp_outside_m']}"
    )

    # Verify zero 180-deg candy-wrapper thigh flips
    roles_map = reference.roles(bip.skeleton)
    for role in ("l_thigh", "r_thigh"):
        bi = roles_map[role]
        qs = clip.tracks[bi]["r"]
        q0 = bip.skeleton.rest_q[bi]
        twists = [abs(np.degrees(ac.swing_twist_decompose(q, np.array([1.0, 0.0, 0.0]))[2])) for q in qs]
        assert max(twists) < 135.0, f"{role} extreme twist detected: {max(twists):.1f} deg"

    print(
        f"PASS combat hip-pivot & ZMP: zmp_out {b_before['mean_zmp_outside_m']:.3f}->{b_after['mean_zmp_outside_m']:.3f}m, "
        f"lag={rep['max_hip_lag_deg']:.1f}deg, lean={rep['max_centripetal_lean_deg']:.1f}deg, ik_frames={rep['foot_ik_frames']}"
    )


def test_airborne_landing_dip_and_non_biped_skip():
    bip = synthetic.make_biped(props=True)
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    spec = os.path.join(ROOT, "motionlab", "data", "specs", "overhead_slam.move.json")
    clip, _ = passes.synthesize(drv, spec, fps=30, name="leap_test")

    # Inject a parabolic hop in the middle of the clip to exercise LandingRules touchdown dip
    T = len(clip.times)
    tr0 = clip.tracks[0]["t"].copy()
    hop_i0, hop_i1 = T // 4, T // 2
    for fi in range(hop_i0, hop_i1):
        u = (fi - hop_i0) / float(max(1, hop_i1 - hop_i0 - 1))
        tr0[fi, 1] += 0.45 * 4.0 * u * (1.0 - u)
    clip.tracks[0]["t"] = tr0

    rep = lp.refine_hip_and_footwork(clip, bip.skeleton, weapon="katana", strength=0.70)
    assert rep["landings_dipped"] >= 1, f"expected landing touchdown dip, got {rep}"
    assert rep["max_landing_dip_m"] >= 0.008, f"expected >= 8 mm knee dip, got {rep['max_landing_dip_m']}"
    print(f"PASS airborne landing dip: landings={rep['landings_dipped']}, max_dip={rep['max_landing_dip_m']*100:.1f} cm")

    # Non-biped creature skeleton must skip cleanly
    from motionlab.model import Skeleton
    sk_c = Skeleton()
    sk_c.names = ["root", "body", "head", "leg_L1_01", "leg_R1_01"]
    sk_c.parents = [-1, 0, 1, 1, 1]
    dummy_clip = type("C", (), {"times": np.linspace(0, 1, 10), "tracks": {0: {"t": np.zeros((10, 3))}}})()
    skip_rep = lp.refine_hip_and_footwork(dummy_clip, sk_c)
    assert skip_rep.get("skipped") == "non_biped", f"expected non_biped skip, got {skip_rep}"
    print("PASS non-biped creature skeleton skips cleanly")


def test_auto_default_enables_hip_footwork():
    bip = synthetic.make_biped(props=True)
    with tempfile.TemporaryDirectory(prefix="ml_lp_auto_") as td:
        body_glb = os.path.join(td, "bip.glb")
        gltf.write_glb(body_glb, bip)
        spec = os.path.join(ROOT, "motionlab", "data", "specs", "overhead_slam.move.json")
        rep = auto.run_auto(spec, os.path.join(td, "out"), mesh=body_glb, make_gif=False, likeness="off")
        assert "hip_footwork" in rep and "skipped" not in rep["hip_footwork"], f"auto.run_auto should enable hip_footwork by default: {rep.get('hip_footwork')}"
        rep_off = auto.run_auto(spec, os.path.join(td, "out_off"), mesh=body_glb, make_gif=False, likeness="off", hip_footwork=False)
        assert "hip_footwork" not in rep_off, "hip_footwork=False should omit hip_footwork pass"
    print("PASS auto.run_auto enables hip_footwork by default (and respects hip_footwork=False)")


if __name__ == "__main__":
    test_spring_and_landing_primitives()
    test_combat_hip_pivot_zmp_and_leg_ik()
    test_airborne_landing_dip_and_non_biped_skip()
    test_auto_default_enables_hip_footwork()
    print("\nall passed")
