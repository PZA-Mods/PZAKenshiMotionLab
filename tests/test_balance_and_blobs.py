# Tests for Cascadeur-class ZMP balance, multi-flight AMOR auto-detection, and serverless blob I/O.
# Author: PZA. Licence: GPLv3 or later.
import os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motionlab import amor, asset_export, bake, balance, existing, gltf, kenshi_export as ke, motion
from tests.synthetic import make_biped, make_hexapod


def test_blob_io():
    hex_m = make_hexapod()
    glb_bytes = gltf.write_glb_bytes(hex_m)
    assert isinstance(glb_bytes, bytes) and glb_bytes[:4] == b'glTF'
    loaded = gltf.load_glb(glb_bytes)
    assert len(loaded.verts) == len(hex_m.verts)

    bip = make_biped()
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    clips = {c.name: c for c in motion.standard_clips(drv)}
    c_walk = bake.bake(drv, clips['walk'], fps=30)
    rigged_bytes = gltf.write_glb_bytes(bip, [c_walk])
    blobs, manifest = asset_export.export_asset_blobs(rigged_bytes, name='blob_biped')
    assert 'blob_biped.mesh' in blobs and 'blob_biped.skeleton' in blobs
    assert 'blob_biped_d.dds' in blobs and manifest['mesh']['vertices'] == len(bip.verts)
    print('PASS test_blob_io')


def test_zmp_balance_and_weapon_counterweight():
    bip = make_biped()
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    clips = {c.name: c for c in motion.standard_clips(drv)}
    c_idle = bake.bake(drv, clips['idle'], fps=30)

    # Inject an unsupported 42-deg forward torso lean + extended arms while feet stay planted
    from motionlab import mathx as mx, reference
    ro = reference.roles(bip.skeleton)
    for role_nm, deg in (('spine', 38.0), ('chest', 28.0), ('l_thigh', 24.0), ('r_thigh', 24.0)):
        if role_nm in ro:
            bi = ro[role_nm]
            dq = mx.q_axis_angle([1.0, 0.0, 0.0], np.radians(deg))
            tr_b = c_idle.tracks.setdefault(bi, {})
            base_q = tr_b.get('r', np.tile(bip.skeleton.rest_q[bi], (len(c_idle.times), 1)))
            tr_b['r'] = np.array([mx.q_mul(q, dq) for q in base_q])
    from motionlab import footskate
    footskate.cleanup_footskate(c_idle, bip.skeleton)

    before = balance.grade_balance(c_idle, bip.skeleton, weapon='falling_sun')
    assert before['max_zmp_outside_m'] > 0.08, f'expected off-balance ZMP, got {before}'
    rep = balance.refine_clip_balance(c_idle, bip.skeleton, strength=0.85, weapon='falling_sun', max_shift_m=0.22)
    assert rep['zmp_outside_after_m'] < rep['zmp_outside_before_m'], f'expected ZMP improvement: {rep}'
    assert rep['max_pelvis_shift_m'] > 0.02
    print('PASS test_zmp_balance_and_weapon_counterweight:', rep)


def test_amor_auto_windows():
    bip = make_biped()
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    clips = {c.name: c for c in motion.standard_clips(drv)}

    # Grounded idle clip: auto AMOR must detect 0 flights and leave it untouched
    c_idle = bake.bake(drv, clips['idle'], fps=30)
    t_before = c_idle.tracks[0]['t'].copy()
    rep_idle = amor.refine_clip_airborne_auto(c_idle, bip.skeleton)
    assert rep_idle['flights_refined'] == 0
    assert np.allclose(t_before, c_idle.tracks[0]['t'])

    # Jump clip: auto AMOR must detect the airborne flight window and refine only that flight
    c_jump = bake.bake(drv, clips['jump_up'], fps=30)
    t0_start = c_jump.tracks[0]['t'][0].copy()
    rep_jump = amor.refine_clip_airborne_auto(c_jump, bip.skeleton)
    assert rep_jump['flights_refined'] >= 1, f'expected airborne flight on jump_up: {rep_jump}'
    # Grounded frame 0 must stay untouched!
    assert np.allclose(t0_start, c_jump.tracks[0]['t'][0], atol=1e-4)
    print('PASS test_amor_auto_windows:', rep_jump['windows'])


if __name__ == '__main__':
    test_blob_io()
    test_zmp_balance_and_weapon_counterweight()
    test_amor_auto_windows()
    print('ALL BALANCE & BLOB TESTS PASSED')
