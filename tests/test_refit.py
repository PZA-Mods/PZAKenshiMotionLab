"""Tests for motionlab.refit (LoBoFit + Planar-DAT garment refitting)."""
import os
import sys
import tempfile
import unittest
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from motionlab import refit
from motionlab.model import Skeleton

KENSHI_ARMOUR = r"C:\Program Files (x86)\Steam\steamapps\common\Kenshi\data\items\armour\meshes\Assassin2.mesh"


class TestLoBoFit(unittest.TestCase):
    def _make_two_bone_skel(self, scale_y=1.0):
        sk = Skeleton()
        b0 = sk.add("Bip01", -1, np.array([0.0, 0.0, 0.0]))
        b1 = sk.add("Bip01 Spine", b0, np.array([0.0, 0.5 * scale_y, 0.0]))
        sk.add("Bip01 Head", b1, np.array([0.0, 1.0 * scale_y, 0.0]))
        return sk

    def test_lobomap_equivariance_and_scaling(self):
        sk_s = self._make_two_bone_skel(1.0)
        sk_t = self._make_two_bone_skel(1.25)
        f_s = refit.build_local_bone_frames(sk_s)
        f_t = refit.build_local_bone_frames(sk_t)
        # Orthonormality check
        for name, (o, R, lb) in f_s.items():
            self.assertTrue(np.allclose(R.T @ R, np.eye(3), atol=1e-6), f"Frame {name} not orthonormal")
            self.assertGreater(lb, 0.0)
        V_src = np.array([[0.15, 0.25, 0.10], [-0.15, 0.75, 0.05]], dtype=np.float64)
        joints = np.array([[0], [1]], dtype=np.int32)
        weights = np.array([[1.0], [1.0]], dtype=np.float64)
        V_out = refit.lobomap_transfer(V_src, f_s, f_t, sk_s, joints, weights)
        # 1.25x skeleton scale should map vertices cleanly by 1.25x
        self.assertTrue(np.allclose(V_out, V_src * 1.25, atol=1e-5))

    def test_planar_dat_truncates_normal_keeps_tangent(self):
        V_col = np.array([[0.0, 0.0, 0.0]], dtype=np.float64)
        N_col = np.array([[0.0, 0.0, 1.0]], dtype=np.float64)
        V_prev = np.array([[0.0, 0.0, 0.02]], dtype=np.float64)
        # Candidate moves +0.10 tangentially in X and -0.05 into the collider (-Z)
        V_cand = np.array([[0.10, 0.0, -0.03]], dtype=np.float64)
        V_out, n_clamped = refit.planar_dat_project(V_prev, V_cand, V_col, N_col, None, eps=0.01)
        self.assertEqual(n_clamped, 1)
        self.assertAlmostEqual(float(V_out[0, 0]), 0.10, places=6)  # tangential slide preserved 100%
        self.assertAlmostEqual(float(V_out[0, 2]), 0.01, places=6)  # normal clamped exactly to eps

    @unittest.skipUnless(os.path.exists(KENSHI_ARMOUR), "Kenshi install not present")
    def test_real_kenshi_garment_refit_races(self):
        with tempfile.TemporaryDirectory() as td:
            for tgt in ("shek_male", "human_female", "hive_worker"):
                out_glb = os.path.join(td, f"assassin_{tgt}.glb")
                out_m, rep = refit.refit_garment(
                    KENSHI_ARMOUR, out_glb,
                    src_race="human_male", tgt_race=tgt,
                    eps_m=0.008, iters=8,
                )
                m = rep["metrics"]
                # >= 99.9% penetration-free across 12k+ vert real Kenshi game meshes
                self.assertLessEqual(m["pen_verts_after"], max(5, int(0.001 * m["verts"])), f"{tgt} too many penetrations: {m}")
                self.assertGreaterEqual(m["worst_clearance_after_m"], -0.008)
                self.assertTrue(os.path.exists(out_glb))


if __name__ == "__main__":
    unittest.main()
