# PZA's Kenshi Motion Lab - auto-rig body plans: quadruped, biped, crab, bird (+ auto). Author: PZA. GPLv3.
#   python tests/test_plans.py     (no game files, no Pillow required)
import json, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, os.path.dirname(__file__))
from synthetic import make_unrigged_quadruped, make_unrigged_biped, make_unrigged_crab, make_unrigged_bird
from motionlab import asset_export as ae, gltf, pipeline

fails = []
def ok(c, msg):
    print(('PASS ' if c else 'FAIL ') + msg)
    if not c:
        fails.append(msg)


d = tempfile.mkdtemp()

# 1. Quadruped
q_src = os.path.join(d, 'quad.glb')
gltf.write_glb(q_src, make_unrigged_quadruped())
rq = pipeline.rig_file(q_src, os.path.join(d, 'q'), plan='quadruped', log=lambda *a: None, png=False, clips='idle,walk,run,attack')
lmq = json.load(open(rq['landmarks'], encoding='utf-8'))
ok(rq['plan'] == 'quadruped' and len(lmq['legs']) == 4, 'quadruped: 4 legs found (%d)' % len(lmq['legs']))
ok(len(lmq['wings']) == 0, 'quadruped: 0 wings')
ok(set(rq['clips']) == {'idle', 'walk', 'run', 'attack'}, 'quadruped clips: %s' % rq['clips'])

# 2. Biped (also test plan='auto' picking biped for upright proportions)
b_src = os.path.join(d, 'biped.glb')
gltf.write_glb(b_src, make_unrigged_biped())
rb = pipeline.rig_file(b_src, os.path.join(d, 'b'), plan='auto', log=lambda *a: None, png=False, clips='idle,walk,run')
lmb = json.load(open(rb['landmarks'], encoding='utf-8'))
ok(rb['plan'] == 'biped' and len(lmb['legs']) == 2, 'biped (auto): 2 legs found (%d)' % len(lmb['legs']))
ok(len(lmb.get('arms', [])) == 2, 'biped (auto): 2 arms found (%d)' % len(lmb.get('arms', [])))
ok(set(rb['clips']) == {'idle', 'walk', 'run'}, 'biped clips: %s' % rb['clips'])

# 3. Crab (claws classified as arms, NOT wings/antennae)
c_src = os.path.join(d, 'crab.glb')
gltf.write_glb(c_src, make_unrigged_crab())
rc = pipeline.rig_file(c_src, os.path.join(d, 'c'), plan='crab', log=lambda *a: None, png=False, clips='idle,walk,run,attack')
lmc = json.load(open(rc['landmarks'], encoding='utf-8'))
ok(rc['plan'] == 'crab' and len(lmc['legs']) >= 4, 'crab: >=4 walking legs found (%d)' % len(lmc['legs']))
ok(len(lmc.get('arms', [])) == 2 and len(lmc['wings']) == 0 and len(lmc['antennae']) == 0,
   'crab: 2 claws as arms, 0 wings, 0 antennae (got arms=%d wings=%d ants=%d)' % (
       len(lmc.get('arms', [])), len(lmc['wings']), len(lmc['antennae'])))

# 4. Bird (2 legs, 2 wings -> flight clips)
f_src = os.path.join(d, 'bird.glb')
gltf.write_glb(f_src, make_unrigged_bird())
rf = pipeline.rig_file(f_src, os.path.join(d, 'f'), plan='bird', log=lambda *a: None, png=False, clips='idle,walk,hover,takeoff,land')
lmf = json.load(open(rf['landmarks'], encoding='utf-8'))
ok(rf['plan'] == 'bird' and len(lmf['legs']) == 2 and len(lmf['wings']) == 2,
   'bird: 2 legs and 2 wings (got legs=%d wings=%d)' % (len(lmf['legs']), len(lmf['wings'])))
ok('hover' in rf['clips'] and 'takeoff' in rf['clips'], 'bird has flight clips: %s' % rf['clips'])

# 5. Direct Kenshi asset export works on one of the new plans (quadruped)
exp = ae.export_asset(rq['glb'], os.path.join(d, 'exp_q'), name='wild_hound', log=lambda *a: None)
ok(os.path.isfile(exp['mesh']['path']) and os.path.isfile(exp['skeleton']['path']), 'quadruped exports directly to Kenshi .mesh + .skeleton')

# 6. plan='auto': fixed cases. The limbs are counted before the proportions decide.
import numpy as np
import synthetic
from motionlab import autorig
for label, m, want in (('hexapod', synthetic.make_hexapod(), 'insect'), ('hexapod turned 40 deg', synthetic.make_hexapod(40.0), 'insect'),
                       ('four-legged animal', make_unrigged_quadruped(), 'quadruped'), ('crab', make_unrigged_crab(), 'crab'),
                       ('bird', make_unrigged_bird(), 'bird'), ('upright body', make_unrigged_biped(), 'biped')):
    got = autorig._guess_plan(m.verts, m.tris)
    ok(got == want, 'auto: %s is %s (got %s)' % (label, want, got))

# a long thin body WITH legs is not a serpent (it would lose its legs): rounded parts, then boxes only
def _box(lo, hi):
    lo = np.array(lo, float); hi = np.array(hi, float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])])
    T = np.array([(0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5), (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6), (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3)])
    return V, T
parts = [synthetic._ellipsoid(np.array([0, 0.5, 0.0]), np.array([0.2, 0.18, 1.6]))]
for sx in (1, -1):
    for z in (1.0, -1.0):
        parts.append(synthetic._tube([np.array([sx * 0.15, 0.45, z]), np.array([sx * 0.22, 0.2, z]), np.array([sx * 0.22, 0.0, z])], 0.05))
long_round = synthetic._assemble(parts, 'long_round')
long_boxes = synthetic._assemble([_box((-0.2, 0.3, -1.6), (0.2, 0.65, 1.6))] + [_box((sx * 0.2 - 0.06, 0.0, z - 0.06), (sx * 0.2 + 0.06, 0.35, z + 0.06))
                                                                               for sx in (1, -1) for z in (1.2, -1.2)], 'long_boxes')
for label, m in (('long body on 4 legs', long_round), ('long body on 4 legs, boxes only', long_boxes)):
    got = autorig._guess_plan(m.verts, m.tris)
    c = autorig.limb_census(m.verts, m.tris)
    ok(got == 'quadruped' and len(c['feet']) == 4, 'auto: %s keeps its legs (quadruped, got %s with %d feet)' % (label, got, len(c['feet'])))
legless = synthetic._assemble([_box((-0.15, 0.0, -1.6), (0.15, 0.3, 1.6))], 'legless')
ok(autorig._guess_plan(legless.verts, legless.tris) == 'serpent', 'auto: a long body without legs is still a serpent')

# the hexapod through the whole auto-rig, as the Blender add-on runs it by default
h_src = os.path.join(d, 'hexapod.glb')
gltf.write_glb(h_src, synthetic.make_hexapod())
rh = pipeline.rig_file(h_src, os.path.join(d, 'h'), plan='auto', log=lambda *a: None, png=False)
lmh = json.load(open(rh['landmarks'], encoding='utf-8'))
ok(rh['plan'] == 'insect' and len(lmh['legs']) == 6 and len(lmh['wings']) == 2 and len(lmh['antennae']) == 2,
   'hexapod (auto): insect with 6 legs, 2 wings, 2 antennae (got %s, %d legs, %d wings, %d antennae)' % (
       rh['plan'], len(lmh['legs']), len(lmh['wings']), len(lmh['antennae'])))
ok({'hover', 'takeoff', 'land', 'sting'} <= set(rh['clips']) and len(rh['clips']) == 8, 'hexapod (auto): 8 clips with the flight ones and the sting: %s' % rh['clips'])

# files that are not ours and never in the repository: checked when they are on this PC, skipped when not
here = os.path.dirname(os.path.abspath(__file__))
bee = next((p for p in (os.environ.get('MOTIONLAB_BEE_GLB') or '', os.path.join(here, '..', 'out', 'bee', 'Combat_Bee_rigged.glb'),
                        os.path.join(here, '..', '..', 'PZAKenshiMotionLab', 'out', 'bee', 'Combat_Bee_rigged.glb')) if p and os.path.isfile(p)), None)
if bee:
    mb = gltf.load_glb(bee)
    got = autorig._guess_plan(mb.verts, mb.tris)
    ok(got == 'insect', 'auto: the Combat Bee is an insect (got %s)' % got)
else:
    print('SKIP the Combat Bee (file not on this PC; set MOTIONLAB_BEE_GLB)')
kdir = os.path.join(os.environ.get('KENSHI_DIR') or r'C:\Program Files (x86)\Steam\steamapps\common\Kenshi', 'data', 'animal', 'meshes')
GAME_ANIMALS = {'dog': 'quadruped', 'goat': 'quadruped', 'bull': 'quadruped', 'pack_beast': 'quadruped', 'elephant_turtle': 'quadruped',
                'Mammal_beak': 'quadruped', 'land_bat': 'quadruped', 'frog_gorilla': 'quadruped', 'swamp_duck': 'quadruped',
                'Crab': 'crab', 'robot_worker': 'insect'}
if os.path.isdir(kdir):
    from motionlab.ogre import load as ogre_load
    for name, want in GAME_ANIMALS.items():
        pth = os.path.join(kdir, name + '.mesh')
        if not os.path.isfile(pth):
            print('SKIP game animal %s (no file)' % name); continue
        ma = ogre_load.load_mesh(pth)
        got = autorig._guess_plan(ma.verts, ma.tris)
        ok(got == want, 'auto: the game\'s %s is a %s (got %s)' % (name, want, got))
else:
    print('SKIP the game\'s animals (Kenshi not found; set KENSHI_DIR)')

print('\n%d failed' % len(fails) if fails else '\nall passed')
sys.exit(1 if fails else 0)
