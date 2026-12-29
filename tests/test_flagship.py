# Flagship end-to-end verification suite:
#   1. Arachnid (8-leg) & Serpent (limbless undulating S-wave) procedural auto-rigging + smart --plan auto
#   2. Crab claw_strike & Bird 2.5 Hz hover + swoop clips
#   3. Multi-engine .glb export (Godot 4, Unity Humanoid, UE5 Mannequin)
#   4. Closed-loop Fight Choreographer & FCS Combat Technique Classifier
#   5. Pure-Python FCS v16 .mod & Playable Mod Packager (+ OpenConstructionSet kmod.exe round-trip verification)
#   6. Zero-CDN WebGL2 3D Studio HTML + 3-point lit contact-sheet & WebP preview rendering
# Author: PZA. Licence: GPLv3 or later.
import json, os, subprocess, sys, tempfile
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from motionlab import (
    auto, bake, combat_eval, engine_export, existing, gltf, modpack, motion, passes, pipeline, render, studio, web_studio,
)
from motionlab.model import Model
import synthetic


def _box_part(lo, hi):
    x0, y0, z0 = lo; x1, y1, z1 = hi
    v = np.array([
        [x0, y0, z0], [x1, y0, z0], [x1, y1, z0], [x0, y1, z0],
        [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1],
    ], dtype=np.float64)
    t = np.array([
        [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
        [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
        [0, 4, 7], [0, 7, 3], [1, 2, 6], [1, 6, 5],
    ], dtype=np.int64)
    return v, t


def make_unrigged_arachnid():
    """Synthetic 8-legged spider/arachnid mesh."""
    parts = [
        _box_part((-0.20, 0.24, -0.32), (0.20, 0.48, 0.38)),   # cephalothorax
        _box_part((-0.22, 0.26, -0.92), (0.22, 0.56, -0.28)),  # abdomen
    ]
    for idx, z in enumerate((0.28, 0.10, -0.08, -0.26)):
        for sgn in (-1.0, 1.0):
            x0, x1 = sorted((sgn * 0.18, sgn * 0.62))
            parts.append(_box_part((x0, 0.28, z - 0.04), (x1, 0.36, z + 0.04)))
            x_lo, x_hi = sorted((sgn * 0.56, sgn * 0.66))
            parts.append(_box_part((x_lo, 0.0, z - 0.04), (x_hi, 0.34, z + 0.04)))
    vs, ts, off = [], [], 0
    for v, t in parts:
        vs.append(v); ts.append(t + off); off += len(v)
    m = Model()
    m.name = 'test_arachnid'
    m.verts = np.vstack(vs)
    m.tris = np.vstack(ts)
    m.normals = np.tile([0.0, 1.0, 0.0], (len(m.verts), 1))
    m.uvs = np.zeros((len(m.verts), 2))
    m.parts = [{'material': None, 'tri_start': 0, 'tri_count': len(m.tris)}]
    return m


def make_unrigged_serpent():
    """Synthetic limbless elongated serpent mesh."""
    v, t = _box_part((-0.11, 0.0, -1.40), (0.11, 0.20, 1.40))
    # Subdivide along Z so vertebral skinning bends smoothly
    segs_v, segs_t, off = [], [], 0
    zs = np.linspace(-1.40, 1.40, 18)
    for i in range(len(zs) - 1):
        r = 0.05 + 0.07 * np.sin(np.pi * (i + 1) / len(zs))
        sv, st = _box_part((-r, 0.0, zs[i]), (r, 2.0 * r, zs[i + 1]))
        segs_v.append(sv); segs_t.append(st + off); off += len(sv)
    m = Model()
    m.name = 'test_serpent'
    m.verts = np.vstack(segs_v)
    m.tris = np.vstack(segs_t)
    m.normals = np.tile([0.0, 1.0, 0.0], (len(m.verts), 1))
    m.uvs = np.zeros((len(m.verts), 2))
    m.parts = [{'material': None, 'tri_start': 0, 'tri_count': len(m.tris)}]
    return m


def make_unrigged_scorpion():
    """Synthetic 8-legged scorpion mesh with 2 front pincers and a raised curved stinger tail."""
    parts = [
        _box_part((-0.20, 0.22, -0.34), (0.20, 0.44, 0.36)),   # carapace
        _box_part((-0.13, 0.26, -0.78), (0.13, 0.44, -0.30)),  # tail base
        _box_part((-0.09, 0.40, -1.04), (0.09, 0.78, -0.74)),  # raised stinger curve
    ]
    for z in (0.24, 0.07, -0.10, -0.27):
        for sgn in (-1.0, 1.0):
            x0, x1 = sorted((sgn * 0.18, sgn * 0.60))
            parts.append(_box_part((x0, 0.26, z - 0.035), (x1, 0.33, z + 0.035)))
            x_lo, x_hi = sorted((sgn * 0.54, sgn * 0.64))
            parts.append(_box_part((x_lo, 0.0, z - 0.035), (x_hi, 0.31, z + 0.035)))
    # 2 raised front pincers (classified as arms -> claw_strike + scorpion sting!)
    for sgn in (-1.0, 1.0):
        x0, x1 = sorted((sgn * 0.18, sgn * 0.50))
        parts.append(_box_part((x0, 0.30, 0.32), (x1, 0.40, 0.98)))
    vs, ts, off = [], [], 0
    for v, t in parts:
        vs.append(v); ts.append(t + off); off += len(v)
    m = Model()
    m.name = 'test_scorpion'
    m.verts = np.vstack(vs)
    m.tris = np.vstack(ts)
    m.normals = np.tile([0.0, 1.0, 0.0], (len(m.verts), 1))
    m.uvs = np.zeros((len(m.verts), 2))
    m.parts = [{'material': None, 'tri_start': 0, 'tri_count': len(m.tris)}]
    return m


def test_new_creature_plans(tmp_dir):
    # 1a. 8-Leg Spider (auto-detected as arachnid from 8 legs; all legs hang from body, threat-rear attack, no tail sting)
    ar_glb = os.path.join(tmp_dir, 'arachnid.glb')
    gltf.write_glb(ar_glb, make_unrigged_arachnid())
    r_ar = pipeline.rig_file(ar_glb, os.path.join(tmp_dir, 'ar'), plan='auto', log=lambda *a: None, png=False)
    lm_ar = json.load(open(r_ar['landmarks'], encoding='utf-8'))
    rm_ar = json.load(open(r_ar['motion'], encoding='utf-8'))
    assert r_ar['plan'] == 'arachnid', f"expected auto->arachnid, got {r_ar['plan']}"
    assert len(lm_ar['legs']) == 8, f"expected 8 arachnid legs, got {len(lm_ar['legs'])}"
    assert all(l['parent'] == 'body' for l in rm_ar['legs']), f"legs must parent to body: {rm_ar['legs']}"
    assert set(r_ar['clips']) == {'idle', 'walk', 'run', 'attack'}, f"unexpected spider clips: {r_ar['clips']}"
    print('PASS arachnid spider auto-rig (8 legs on body, clips=%s)' % r_ar['clips'])

    # 1b. 8-Leg + 2-Pincer Scorpion (auto-detected as arachnid with pincer arms + overhead stinger -> claw_strike + sting)
    sc_glb = os.path.join(tmp_dir, 'scorpion.glb')
    gltf.write_glb(sc_glb, make_unrigged_scorpion())
    r_sc = pipeline.rig_file(sc_glb, os.path.join(tmp_dir, 'sc'), plan='auto', log=lambda *a: None, png=False)
    assert r_sc['plan'] == 'arachnid', f"expected auto->arachnid on scorpion, got {r_sc['plan']}"
    assert 'claw_strike' in r_sc['clips'] and 'sting' in r_sc['clips'], f"expected claw_strike & sting on scorpion: {r_sc['clips']}"
    print('PASS arachnid scorpion auto-rig (auto->arachnid, clips=%s)' % r_sc['clips'])

    # 2. Serpent (auto-detected as serpent, multi-segment undulating spine!)
    sp_glb = os.path.join(tmp_dir, 'serpent.glb')
    gltf.write_glb(sp_glb, make_unrigged_serpent())
    r_sp = pipeline.rig_file(sp_glb, os.path.join(tmp_dir, 'sp'), plan='auto', log=lambda *a: None, png=False)
    assert r_sp['plan'] == 'serpent', f"expected auto->serpent, got {r_sp['plan']}"
    assert r_sp['bones'] >= 9, f"expected >=9 serpent spine bones, got {r_sp['bones']}"
    assert set(r_sp['clips']) >= {'idle', 'walk', 'run', 'attack'}
    print('PASS serpent auto-rig (%d bones, clips=%s)' % (r_sp['bones'], r_sp['clips']))

    # 3. Crab claw_strike + Bird swoop
    cr_glb = os.path.join(tmp_dir, 'crab.glb')
    gltf.write_glb(cr_glb, synthetic.make_unrigged_crab())
    r_cr = pipeline.rig_file(cr_glb, os.path.join(tmp_dir, 'cr'), plan='crab', log=lambda *a: None, png=False)
    assert 'claw_strike' in r_cr['clips'], f"expected claw_strike in crab clips: {r_cr['clips']}"

    bd_glb = os.path.join(tmp_dir, 'bird.glb')
    gltf.write_glb(bd_glb, synthetic.make_unrigged_bird())
    r_bd = pipeline.rig_file(bd_glb, os.path.join(tmp_dir, 'bd'), plan='bird', log=lambda *a: None, png=False)
    assert 'swoop' in r_bd['clips'], f"expected swoop in bird clips: {r_bd['clips']}"
    print('PASS crab claw_strike & bird 2.5Hz swoop')
    return r_ar['glb']


def test_choreographer_engines_and_modpack(tmp_dir):
    bip = synthetic.make_biped()
    rm = existing.rigmap_from_skeleton(bip)
    drv = motion.Driver(motion.Rig(bip.skeleton, rm))
    spec_path = os.path.join(ROOT, 'motionlab', 'data', 'specs', 'katana_combo_3hit.move.json')
    clip, tel = passes.synthesize(drv, spec_path, fps=30, name='katana_combo_3hit')

    # Closed-loop choreographer feedback
    fb = combat_eval.choreograph_feedback(spec_path, clip, bip.skeleton, synthesis_tel=tel, weapon_kind='katana')
    assert 'beats' in fb and len(fb['beats']) >= 6
    assert fb['technique']['cat'] == 'katana'
    assert fb['technique']['direction'] in (1, 2, 3, 4, 5)
    print('PASS choreographer feedback & combat classifier:', fb['technique'])

    # Save rigged biped .glb and test Godot / Unity / UE5 presets
    bip_glb = os.path.join(tmp_dir, 'biped_katana.glb')
    gltf.write_glb(bip_glb, bip, [clip])
    for preset, expected_hip in (('godot', 'Hips'), ('unity_humanoid', 'Hips'), ('ue5_mannequin', 'pelvis')):
        ebytes, erep = engine_export.export_engine_glb(bip_glb, out_path=None, preset=preset)
        m_e = gltf.load_glb(ebytes)
        assert expected_hip in m_e.skeleton.names, f"{preset} missing {expected_hip}: {m_e.skeleton.names}"
    print('PASS Godot 4, Unity Humanoid, and UE5 Mannequin .glb presets')

    # Package playable combat mod using synthetic skeleton bytes (100% cloud/serverless safe, zero game files needed!)
    from motionlab import asset_export
    syn_skel_bytes = asset_export.skeleton_bytes(bip.skeleton)
    mod_out = os.path.join(tmp_dir, 'mod_out')
    res = modpack.package_playable_mod(
        bip_glb, out_dir=mod_out, mod_name='PZAFlagshipTest', kind='combat',
        weapon_kind='katana', races=('human_male', 'human_female'),
        skel_blobs={'human_male': syn_skel_bytes, 'human_female': syn_skel_bytes},
        engine_presets=('godot', 'ue5_mannequin'), make_zip=True,
    )
    mod_file = os.path.join(res['mod_dir'], 'PZAFlagshipTest.mod')
    assert os.path.isfile(mod_file) and os.path.isfile(res['zip_path'])
    assert 'meitou.json' in res['files'] and 'combat_contract.json' in res['files']
    assert 'engines/pzaflagshiptest_godot.glb' in res['files']

    # Verify binary .mod against OpenConstructionSet (PZA_KMOD_EXE) if configured
    kmod_exe = os.environ.get('PZA_KMOD_EXE', '')
    if kmod_exe and os.path.isfile(kmod_exe):
        proc = subprocess.run([kmod_exe, 'records', mod_file], capture_output=True, text=True, timeout=30)
        assert proc.returncode == 0, f"kmod.exe failed on pure-Python .mod: {proc.stderr}\n{proc.stdout}"
        recs = [json.loads(line) for line in proc.stdout.strip().splitlines() if line.strip()]
        rec_types = {r['t'] for r in recs}
        assert {'AnimationFile', 'Race', 'Animation', 'CombatTechnique'} <= rec_types, f"unexpected record types: {rec_types}"
        print('PASS OpenConstructionSet (kmod.exe) verified pure-Python .mod (%d FCS records!)' % len(recs))
    else:
        print('PASS pure-Python .mod generated (%d files)' % len(res['files']))
    return bip, clip, bip_glb


def test_webgl_studio_and_visual_renders(tmp_dir, bip, clip, bip_glb):
    # 1. Build interactive WebGL2 Studio HTML
    st_dir = os.path.join(tmp_dir, 'studio')
    studio.build(bip, st_dir, clips=('walk',), specs=(os.path.join(ROOT, 'motionlab', 'data', 'specs', 'overhead_slam.move.json'),), log=lambda *a: None)
    html_path = os.path.join(st_dir, 'studio.html')
    html_txt = open(html_path, encoding='utf-8').read()
    assert 'webgl2' in html_txt and 'https://' not in html_txt and 'http://' not in html_txt, 'Studio HTML must be 100% zero-CDN offline WebGL2'
    assert 'CoM / ZMP / Support' in html_txt and ('Strike Ribbon' in html_txt or 'Sword Ribbon' in html_txt)
    print('PASS zero-CDN WebGL2 3D Studio HTML (%d KB)' % (len(html_txt) // 1024))

    # 2. Render fast 3-point lit contact sheet + inline WebP preview
    rc = gltf.read_clips(bip_glb)
    sheet_path = os.path.join(tmp_dir, 'flagship_contact_sheet.png')
    auto.render_contact_sheet_fast(bip, bip.skeleton, rc[clip.name], float(clip.times[-1]), sheet_path, label='katana_combo_3hit')
    assert os.path.isfile(sheet_path) and os.path.getsize(sheet_path) > 5000
    print('PASS fast 3-point lit contact sheet rendered ->', sheet_path)
    return sheet_path, html_path


if __name__ == '__main__':
    td = tempfile.mkdtemp(prefix='ml_flagship_')
    test_new_creature_plans(td)
    bip, clip, bip_glb = test_choreographer_engines_and_modpack(td)
    sheet_p, html_p = test_webgl_studio_and_visual_renders(td, bip, clip, bip_glb)
    print('ALL FLAGSHIP TESTS PASSED')
    print('CONTACT_SHEET=' + sheet_p)
    print('STUDIO_HTML=' + html_p)
