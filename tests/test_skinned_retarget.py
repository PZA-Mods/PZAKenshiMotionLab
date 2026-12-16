# Unit tests for motionlab.skinned_retarget (Spatially Adaptive Interaction Guidance). Author: PZA. GPLv3.
import os
import sys
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from motionlab import bake, mathx as mx, model, skinned_retarget as sr


def _make_bulky_biped(torso_radius=0.28):
    """Build a synthetic bulky biped (like a Shek) with a wide cylindrical torso mesh + Mixamo-named skeleton."""
    sk = model.Skeleton()
    bones = [
        ('Hips',          -1, [0.0, 0.95, 0.0]),
        ('Spine',          0, [0.0, 0.15, 0.0]),
        ('Spine2',         1, [0.0, 0.25, 0.0]),
        ('Neck',           2, [0.0, 0.15, 0.0]),
        ('Head',           3, [0.0, 0.15, 0.0]),
        ('LeftArm',        2, [torso_radius + 0.04, 0.05, 0.0]),
        ('LeftForeArm',    5, [0.0, -0.30, 0.0]),
        ('LeftHand',       6, [0.0, -0.28, 0.0]),
        ('RightArm',       2, [-(torso_radius + 0.04), 0.05, 0.0]),
        ('RightForeArm',   8, [0.0, -0.30, 0.0]),
        ('RightHand',      9, [0.0, -0.28, 0.0]),
    ]
    for nm, par, t in bones:
        sk.names.append(nm)
        sk.parents.append(par)
        sk.rest_t.append(np.array(t, float))
        sk.rest_q.append(mx.q_identity())
        sk.rest_s.append(np.ones(3))

    # Build cylindrical torso mesh of radius `torso_radius` from y=0.85 to y=1.55
    verts = []
    for y in np.linspace(0.0, 1.75, 24):
        r = torso_radius if 0.85 <= y <= 1.50 else 0.11
        for ang in np.linspace(0.0, 2.0 * np.pi, 16, endpoint=False):
            verts.append([r * np.sin(ang), y, r * np.cos(ang)])
    m = model.Model()
    m.verts = np.array(verts, dtype=np.float64)
    m.skeleton = sk
    return m


def test_anchors_and_soft_projection():
    m = _make_bulky_biped(torso_radius=0.30)
    from motionlab import reference
    roles_map = reference.roles(m.skeleton)
    ad = sr.extract_surface_anchors(m.verts, m.skeleton, roles_map, n_radial=8)
    assert ad['body_radii']['chest'] >= 0.25, f"Expected bulky chest radius >= 0.25, got {ad['body_radii']}"
    # Test soft projection onto mesh
    query = np.array([[0.6, 1.35, 0.0], [0.0, 1.35, 0.6]])
    proj = sr.soft_project_to_mesh(query, m.verts, k=6, tau=0.005)
    assert np.all(np.linalg.norm(proj[:, [0, 2]], axis=1) <= 0.32), f"Soft projection stayed off mesh: {proj}"
    # Test adaptive anchor repositioning for short arm reach
    adapted, rep = sr.adapt_target_anchors(
        ad['anchors_rest'], ad, m.verts,
        shoulder_pos=np.array([0.34, 1.40, 0.0]), arm_reach=0.40, body_count=40
    )
    assert rep['anchors_adapted'] > 0, f"Expected unreachable anchors to be adapted: {rep}"
    print(f"PASS test_anchors_and_soft_projection: chest_r={ad['body_radii']['chest']:.3f}, adapted={rep}")


def test_clip_clearance_refinement():
    m = _make_bulky_biped(torso_radius=0.28)
    T = 15
    times = np.linspace(0.0, 0.5, T)
    # Create a clip where the right arm swings straight INTO the bulky chest!
    r_sh_idx = m.skeleton.names.index('RightArm')
    tracks = {}
    q_sh = np.zeros((T, 4))
    for fi in range(T):
        # Swing right arm inward (+X toward torso center) and forward
        ang = np.sin(np.pi * fi / (T - 1)) * 1.15
        q_sh[fi] = mx.q_axis_angle([0.0, 0.0, 1.0], ang)
    tracks[r_sh_idx] = {'r': q_sh}
    clip = bake.Clip('clip_into_chest', times, tracks, loop=False)

    rep = sr.refine_clip_skinned_clearance(clip, m, clearance_m=0.03)
    print("Clearance report:", rep)
    assert rep['pen_frames_before'] > 5, f"Expected initial torso clipping: {rep}"
    assert rep['max_pen_after_m'] < 0.25 * rep['max_pen_before_m'], f"Expected clipping eliminated: {rep}"
    print(f"PASS test_clip_clearance_refinement: pen {rep['max_pen_before_m']}m -> {rep['max_pen_after_m']}m")


if __name__ == '__main__':
    test_anchors_and_soft_projection()
    test_clip_clearance_refinement()
    print("ALL SKINNED RETARGET TESTS PASSED")
