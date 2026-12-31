# PZA's Kenshi Motion Lab - unit tests for mesh_clearance.py and sweep.py.
# Author: PZA. GPLv3.   python tests/test_figure_upgrades.py   (no game files required)
import copy
import os
import sys
import tempfile
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))

from synthetic import make_biped
from motionlab import bake, existing, gltf, mathx as mx, mesh_clearance as mc, motion, sweep

fails = []


def ok(cond, msg):
    print(("PASS " if cond else "FAIL ") + msg)
    if not cond:
        fails.append(msg)


def _box_mesh(lo, hi):
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    V = np.array([[x, y, z] for x in (lo[0], hi[0]) for y in (lo[1], hi[1]) for z in (lo[2], hi[2])], dtype=float)
    T = np.array([
        (0, 1, 3), (0, 3, 2), (4, 6, 7), (4, 7, 5),
        (0, 4, 5), (0, 5, 1), (2, 3, 7), (2, 7, 6),
        (0, 2, 6), (0, 6, 4), (1, 5, 7), (1, 7, 3),
    ], dtype=int)
    return V, T


# 1. Exact winding-number signed mesh depth (cm)
V, T = _box_mesh((-0.20, -0.20, -0.20), (0.20, 0.20, 0.20))
pts = np.array([
    [0.0, 0.0, 0.0],     # deep inside: +20 cm
    [0.15, 0.0, 0.0],    # 5 cm inside: +5 cm
    [0.30, 0.0, 0.0],    # 10 cm outside: -10 cm
], dtype=float)
d = mc.signed_mesh_depth_cm(pts, V, T)
ok(abs(d[0] - 20.0) < 0.2 and abs(d[1] - 5.0) < 0.2 and abs(d[2] + 10.0) < 0.2,
   f"winding-number signed depth accurate (got {np.round(d, 2)} cm, want [20, 5, -10])")

# 2. Upper-arm axial twist guard (shoulder cave-in prevention)
m = make_biped()
sk = m.skeleton
drv = motion.Driver(motion.Rig(sk, existing.rigmap_from_skeleton(m)))
idle_def = [c for c in motion.standard_clips(drv) if c.name == "idle"][0]
clip = bake.bake(drv, idle_def, fps=30)

bi_rsh = sk.names.index("Bip01 R UpperArm")
bi_rel = sk.names.index("Bip01 R Forearm")
bone_ax = mx.norm(np.asarray(sk.rest_t[bi_rel], dtype=float))
q_rest = mx.norm(np.asarray(sk.rest_q[bi_rsh], dtype=float))

# Record elbow world position before injecting 120-deg axial twist
W_before = sk.world([mx.trs(sk.rest_t[b], clip.tracks[b]["r"][10] if b in clip.tracks and "r" in clip.tracks[b] else sk.rest_q[b], sk.rest_s[b]) for b in range(len(sk))])
el_before = W_before[bi_rel][:3, 3].copy()

# Inject a severe 120-degree shoulder cave-in twist on frames 5..20
q_bad = mx.q_axis_angle(bone_ax, float(np.radians(120.0)))
for fi in range(5, 21):
    clip.tracks[bi_rsh]["r"][fi] = mx.norm(mx.q_mul(q_rest, q_bad))

rep = mc.check_and_clamp_shoulder_twist(clip, sk, max_twist_deg=75.0, clamp=True)
r_side = rep["sides"]["r"]
ok(r_side["peak_before_deg"] > 110.0 and r_side["peak_after_deg"] <= 75.5 and rep["passed"],
   f"shoulder twist clamped ({r_side['peak_before_deg']} deg -> {r_side['peak_after_deg']} deg, frames={r_side['frames_clamped']})")

# 3. Sweep variant parser
ok(sweep.parse_variant_spec("base") == ("base", "off", None), "parse 'base'")
ok(sweep.parse_variant_spec("thrust:s90") == ("thrust:s90", "thrust", 90), "parse 'thrust:s90'")
ok(sweep.parse_variant_spec("clearance:s10") == ("clearance:s10", "clearance", 10), "parse 'clearance:s10'")

# 4. 6-angle turntable renderer produces a valid PNG
tmp = tempfile.mkdtemp(prefix="ml_tt_")
glb_p = os.path.join(tmp, "idle.glb")
gltf.write_glb(glb_p, m, [clip])
cn = next(iter(gltf.read_clips(glb_p).values()))
tt_p = os.path.join(tmp, "turntable.png")
out_p, t_s = sweep.render_turntable_6view(m, sk, cn, float(clip.times[-1]), tt_p, label="test_biped", tile_size=(180, 160))
ok(os.path.isfile(out_p) and os.path.getsize(out_p) > 2000, f"6-angle turntable rendered ({os.path.getsize(out_p)} B @ t={t_s}s)")

print("\n%d failed" % len(fails) if fails else "\nall passed")
sys.exit(1 if fails else 0)
