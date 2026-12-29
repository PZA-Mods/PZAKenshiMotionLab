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
    bake,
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


def _ang(a, b):
    a = np.asarray(a, float); b = np.asarray(b, float)
    return float(np.degrees(2.0 * np.arccos(np.clip(abs(np.dot(a, b)) / (np.linalg.norm(a) * np.linalg.norm(b)), 0.0, 1.0))))


def _rest_clip(sk, T=61, fps=30):
    """The body standing still in its rest pose."""
    ts = np.arange(T) / float(fps)
    tracks = {b: {"r": np.tile(np.asarray(sk.rest_q[b], float), (T, 1))} for b in range(len(sk.names))}
    tracks[0]["t"] = np.tile(np.asarray(sk.rest_t[0], float), (T, 1))
    return bake.Clip("rest", ts, tracks, loop=False)


def _world_rot(clip, sk, bi, fi):
    return footskate._fk_all(clip, sk, fi)[bi][:3, :3]


def test_lean_goes_toward_the_acceleration():
    """Review A. TurnHipRules.BuildOutput leans about Cross(UnitY, accel): the top of the body tips TOWARD the
    acceleration, and the body above the hips leans with them. Checked for four directions, by sign."""
    import copy
    bip = synthetic.make_biped(props=True); sk = bip.skeleton; ro = reference.roles(sk)
    up = np.array([0.0, 1.0, 0.0])
    for ax, az in ((1.0, 0.0), (-1.0, 0.0), (0.0, 1.0), (0.0, -1.0)):
        clip = _rest_clip(sk); ts = clip.times
        clip.tracks[0]["t"][:, 0] += 0.5 * 4.0 * ax * ts ** 2        # 4 m/s^2, constant
        clip.tracks[0]["t"][:, 2] += 0.5 * 4.0 * az * ts ** 2
        before = copy.deepcopy(clip)
        rep = lp.refine_hip_and_footwork(clip, sk, strength=1.0)
        assert rep["max_centripetal_lean_deg"] > 1.0, f"expected a lean, got {rep}"
        fi = len(ts) // 2
        for role in ("hips", "spine", "chest", "head"):
            if role not in ro:
                continue
            tip = (_world_rot(clip, sk, ro[role], fi) @ _world_rot(before, sk, ro[role], fi).T) @ up
            toward = float(tip[0] * ax + tip[2] * az)
            assert toward > 0.02, f"{role} must lean toward the acceleration ({ax}, {az}); its up moved {toward:+.4f} along it"
            assert abs(float(tip[0] * az - tip[2] * ax)) < 0.005, f"{role} leans sideways to the acceleration: {tip}"
    print("PASS the lean tips hips, spine, chest and head toward the acceleration (4 directions)")


def test_chest_keeps_its_line_while_the_hips_lag():
    """Review B. A turn on the spot makes the hips lag; chest and spine keep the world turn they were given."""
    import copy
    bip = synthetic.make_biped(props=True); sk = bip.skeleton; ro = reference.roles(sk)
    clip = _rest_clip(sk, T=91)
    yaw = np.radians(120.0) * np.clip((clip.times - 0.5) / 0.6, 0.0, 1.0)
    q0 = np.asarray(sk.rest_q[0], float)
    from motionlab import mathx as mx
    clip.tracks[0]["r"] = np.array([mx.q_mul(mx.q_axis_angle(np.array([0.0, 1.0, 0.0]), y), q0) for y in yaw])
    before = copy.deepcopy(clip)
    rep = lp.refine_hip_and_footwork(clip, sk, strength=1.0)
    assert rep["max_hip_lag_deg"] > 5.0, f"expected the hips to lag in a fast turn, got {rep}"
    T = len(clip.times)
    hips_off = max(_ang(mx.m3_to_q(_world_rot(clip, sk, ro["hips"], f)), mx.m3_to_q(_world_rot(before, sk, ro["hips"], f))) for f in range(T))
    assert hips_off > 5.0, f"the hips did not turn against the body ({hips_off:.2f} deg)"
    for role in ("spine", "chest"):
        if role not in ro:
            continue
        off = max(_ang(mx.m3_to_q(_world_rot(clip, sk, ro[role], f)), mx.m3_to_q(_world_rot(before, sk, ro[role], f))) for f in range(T))
        assert off < 0.5, f"{role} left its line by {off:.2f} deg while the hips lagged {rep['max_hip_lag_deg']} deg"
    print(f"PASS chest and spine keep their line (hips lag {rep['max_hip_lag_deg']:.1f} deg)")


def test_loops_stay_closed_and_one_shots_keep_their_ends():
    """Review C. A loop's last frame is still its first after the pass; a one-shot's first and last frame are as given."""
    import copy
    bip = synthetic.make_biped(props=True); sk = bip.skeleton
    drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(bip)))
    src = {c.name: c for c in motion.standard_clips(drv)}
    for name in ("walk", "run"):
        clip = bake.bake(drv, src[name], fps=30)
        assert lp.is_loop(clip, sk), f"{name} should be recognised as a loop"
        rep = lp.refine_hip_and_footwork(clip, sk, strength=0.60)
        assert rep.get("loop") is True and rep["max_hip_lag_deg"] + rep["max_hip_roll_deg"] > 0.5, f"{name}: the pass did nothing: {rep}"
        seam = max(_ang(tr["r"][0], tr["r"][-1]) for tr in clip.tracks.values() if "r" in tr)
        seam_y = max(abs(float(tr["t"][0][1] - tr["t"][-1][1])) for tr in clip.tracks.values() if "t" in tr)
        assert seam < 0.05, f"{name}: the loop opened by {seam:.2f} deg at its seam"
        assert seam_y < 1e-4, f"{name}: the loop opened by {seam_y * 100:.2f} cm at its seam"
        print(f"PASS {name} loop stays closed (seam {seam:.3f} deg)")
    # the spring itself: round a loop it ends where it began, and it starts settled, not at rest on the first sample
    wave = np.sin(np.linspace(0.0, 2.0 * np.pi, 31))
    out = lp.damp_spring_1d(wave, 1.0 / 30.0, 0.14, wrap=True)
    assert abs(out[-1] - out[0]) < 1e-9 and abs(out[0] - wave[0]) > 0.05, f"wrapped spring: {out[0]} .. {out[-1]}"
    assert abs((out[1] - out[0]) - (out[-1] - out[-2])) < 0.06, "wrapped spring: the slope jumps at the seam"      # one step of a sine's own curvature is 0.044

    spec = os.path.join(ROOT, "motionlab", "data", "specs", "katana_combo_3hit.move.json")
    clip, _ = passes.synthesize(drv, spec, fps=30, name="katana_combo_3hit")
    before = copy.deepcopy(clip)
    rep = lp.refine_hip_and_footwork(clip, sk, weapon="katana", strength=0.60)
    assert rep.get("loop") is False
    mid = max(_ang(clip.tracks[k]["r"][len(clip.times) // 2], before.tracks[k]["r"][len(clip.times) // 2]) for k in before.tracks if "r" in before.tracks[k])
    for fi in (0, -1):
        d_rot = max(_ang(clip.tracks[k]["r"][fi], before.tracks[k]["r"][fi]) for k in before.tracks if "r" in before.tracks[k])
        d_pos = max(float(np.linalg.norm(clip.tracks[k]["t"][fi] - before.tracks[k]["t"][fi])) for k in before.tracks if "t" in before.tracks[k])
        assert d_rot < 0.05 and d_pos < 1e-4, f"one-shot frame {fi} changed by {d_rot:.2f} deg / {d_pos * 100:.2f} cm"
    assert rep["max_hip_lag_deg"] > 1.0, f"the pass should still act inside the clip: {rep}"
    print("PASS a one-shot keeps its first and last frame")


def test_rolls_never_flip_a_leg():
    """Review D. A roll, a get-up or a knockdown through the balance pass and through the whole hip pass: no thigh
    or shin may turn further in one frame than it did before, and the shift stays off while the torso is not upright."""
    import copy
    bip = synthetic.make_biped(props=True); sk = bip.skeleton; ro = reference.roles(sk)
    drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(bip)))
    src = {c.name: c for c in motion.standard_clips(drv)}

    def worst(c, role):
        q = c.tracks[ro[role]]["r"]
        return max(_ang(q[i], q[i - 1]) for i in range(1, len(q)))

    with tempfile.TemporaryDirectory(prefix="ml_lp_roll_") as td:
        body_glb = os.path.join(td, "bip.glb")
        gltf.write_glb(body_glb, bip)
        written = []
        real_write = gltf.write_glb

        def keep(path, model, clips=(), *a, **k):
            if clips:
                written.append(clips[0])
            return real_write(path, model, clips, *a, **k)

        for name in ("dodge_roll_left", "roll_forward", "getup_back"):
            clip = bake.bake(drv, src[name], fps=30)
            src_glb = os.path.join(td, name + ".glb")
            gltf.write_glb(src_glb, bip, [clip])
            got = {}
            gltf.write_glb = keep
            try:
                for hf in (False, True):
                    del written[:]
                    auto.run_auto(src_glb, os.path.join(td, f"{name}_{hf}"), mesh=body_glb, make_gif=False, likeness="off", hip_footwork=hf)
                    got[hf] = copy.deepcopy(written[0])
            finally:
                gltf.write_glb = real_write
            for role in ("l_thigh", "r_thigh", "l_knee", "r_knee"):
                a, b = worst(got[False], role), worst(got[True], role)
                assert b <= a + 20.0 and b < 90.0, f"{name}: {role} turns {b:.0f} deg in one frame with the hip pass ({a:.0f} without)"
        print("PASS rolls and get-ups keep their legs through the hip pass (no one-frame flip)")

    # the guard itself: a solve that would flip the leg is refused and counted
    clip = bake.bake(drv, src["dodge_roll_left"], fps=30)
    rep = balance.refine_clip_balance(clip, sk, strength=0.65)
    assert "leg_solves_refused" in rep, f"balance report should count refused leg solves: {rep}"
    W = footskate._fk_all(clip, sk, 0)
    assert balance._torso_upright(W, ro) > 0.99, "a standing torso must count as upright"
    Wd = [m.copy() for m in W]
    top = next(ro[r] for r in ("chest", "neck", "head", "spine") if r in ro)
    Wd[top][:3, 3] = Wd[ro["hips"]][:3, 3] + np.array([0.0, -0.3, 0.1])
    assert balance._torso_upright(Wd, ro) == 0.0, "an upside-down torso must not count as upright"
    # a four-legged body is level at rest: that is its upright, and only tipping over ends it
    quad = synthetic.make_quadruped().skeleton; rq = reference.roles(quad); Wq = quad.world_rest()
    assert balance._torso_upright(Wq, rq, Wq) > 0.99, "a standing animal must count as upright, or it never gets the balance pass"
    from motionlab import mathx as mx
    for axis, deg, want in (([0, 1, 0], 120, 1.0), ([0, 0, 1], 90, 0.0), ([1, 0, 0], 180, 0.0)):
        M = np.eye(4); M[:3, :3] = mx.q_to_m3(mx.q_axis_angle(np.array(axis, float), np.radians(deg)))
        got = balance._torso_upright([M @ w for w in Wq], rq, Wq)
        assert abs(got - want) < 0.01, f"animal turned {deg} deg about {axis}: upright {got:.2f}, expected {want}"
    print("PASS the balance pass refuses leg flips and knows an upright torso")


def test_auto_hip_pass_default_and_report_of_the_written_clip():
    """Review E, G, H. E: the hip pass is on for a move sheet, off for a clip that is brought over. G: report["anatomy"] is the grade of the clip as
    written. H: lead_edge=False stays off on a two-handed sheet; left alone (None) the sheet turns it on."""
    bip = synthetic.make_biped(props=True); sk = bip.skeleton
    drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(bip)))
    with tempfile.TemporaryDirectory(prefix="ml_lp_auto_") as td:
        body_glb = os.path.join(td, "bip.glb")
        gltf.write_glb(body_glb, bip)
        spec = os.path.join(ROOT, "motionlab", "data", "specs", "overhead_slam.move.json")
        rep = auto.run_auto(spec, os.path.join(td, "out"), mesh=body_glb, make_gif=False, likeness="off")
        assert "hip_footwork" in rep and "skipped" not in rep["hip_footwork"], f"a move sheet should get the hip pass by default: {rep.get('hip_footwork')}"
        rep_no = auto.run_auto(spec, os.path.join(td, "out_off"), mesh=body_glb, make_gif=False, likeness="off", hip_footwork=False)
        assert "hip_footwork" not in rep_no, "hip_footwork=False must keep the pass off on a move sheet too"
        print("PASS a move sheet gets the hip pass by default, hip_footwork=False keeps it off")

        # G: grade what is written ourselves and compare with the report
        written = []
        real_write = gltf.write_glb

        def keep(path, model, clips=(), *a, **k):
            if clips:
                written.append(clips[0])
            return real_write(path, model, clips, *a, **k)

        src = {c.name: c for c in motion.standard_clips(drv)}
        clip = bake.bake(drv, src["roll_forward"], fps=30)
        src_glb = os.path.join(td, "roll_forward.glb")
        gltf.write_glb(src_glb, bip, [clip])
        gltf.write_glb = keep
        try:
            rep_roll = auto.run_auto(src_glb, os.path.join(td, "roll"), mesh=body_glb, make_gif=False, likeness="off")
        finally:
            gltf.write_glb = real_write
        grade = ac.grade_clip(written[0], sk, margin_deg=5.0)
        an = rep_roll["anatomy"]
        assert an["violations_after"] == grade["total_violations"], f"report says {an['violations_after']} anatomy faults, the written clip has {grade['total_violations']}"
        assert an["passed"] == grade["passed"] and rep_roll["passed"] == grade["passed"], f"report passed={an['passed']}, the written clip passed={grade['passed']}"
        assert "violations_after_repair" in an
        assert "hip_footwork" not in rep_roll, "a clip that is brought over must not get the hip pass unless asked"
        print(f"PASS the report grades the clip as written ({grade['total_violations']} faults, passed={grade['passed']})")

        # H
        two_h = os.path.join(ROOT, "motionlab", "data", "specs", "katana_combo_3hit.move.json")
        rep_off = auto.run_auto(two_h, os.path.join(td, "edge_off"), mesh=body_glb, make_gif=False, likeness="off", lead_edge=False)
        assert "edge" not in rep_off, "lead_edge=False was overruled on a two-handed sheet"
        rep_auto = auto.run_auto(two_h, os.path.join(td, "edge_auto"), mesh=body_glb, make_gif=False, likeness="off")
        assert "edge" in rep_auto, "a two-handed bladed sheet should still turn lead_edge on when nothing is said"
        print("PASS lead_edge=False stays off on a two-handed sheet; unset, the sheet turns it on")


def test_shipped_sheets_keep_their_poses():
    """Review, small: a shipped sheet's name keeps meaning the same poses; the reworked poses have names of their own."""
    import json
    first = {"katana_combo_3hit": [-0.04, 0.12, 0.3], "overhead_slam": [-0.2, -0.02, 0.14]}
    for name, hand in first.items():
        for n in (name, name + "_natural"):
            spec = json.load(open(os.path.join(ROOT, "motionlab", "data", "specs", n + ".move.json"), encoding="utf-8"))
            assert spec["name"] == n
            same = spec["beats"][0]["hand_rel"]["R"] == hand
            assert same == (n == name), f"{n}: first beat's right hand is {spec['beats'][0]['hand_rel']['R']}"
    print("PASS the shipped sheets keep their poses, the reworked ones are *_natural")


def test_weapon_mass_names():
    """Review, small: empty hands weigh nothing, and every weapon preset has a mass of its own (not the 2.0 kg fallback)."""
    for name in ("unarmed", "Unarmed", "none", "fists"):
        assert balance.resolve_weapon_mass(weapon=name) == 0.0, f"{name} should weigh nothing"
    for name in auto.WEAPON_PRESETS:
        assert any(k in name for k in balance.WEAPON_MASS_KG), f"weapon preset {name} has no mass of its own"
    assert balance.resolve_weapon_mass(weapon="naginata") == balance.WEAPON_MASS_KG["polearm"]
    print("PASS weapon masses: empty hands 0 kg, every preset named")


if __name__ == "__main__":
    test_spring_and_landing_primitives()
    test_combat_hip_pivot_zmp_and_leg_ik()
    test_airborne_landing_dip_and_non_biped_skip()
    test_lean_goes_toward_the_acceleration()
    test_chest_keeps_its_line_while_the_hips_lag()
    test_loops_stay_closed_and_one_shots_keep_their_ends()
    test_rolls_never_flip_a_leg()
    test_auto_hip_pass_default_and_report_of_the_written_clip()
    test_weapon_mass_names()
    test_shipped_sheets_keep_their_poses()
    print("\nall passed")
