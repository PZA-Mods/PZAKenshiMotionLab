# PZA's Kenshi Motion Lab - Tests for 8-Region HairGPT-style hair card generator. Author: PZA. GPLv3.
import os
import tempfile
import unittest
import numpy as np

from motionlab import hair, refit


class TestHairGenerator(unittest.TestCase):
    def test_bishop_frames_orthonormal(self):
        t = np.linspace(0.0, 1.0, 12)
        pts = np.stack([0.05 * np.sin(3.0 * t), -0.3 * t, -0.08 * t ** 2], axis=1)
        T, Nb, Bb = hair._bishop_frames(pts)
        self.assertEqual(T.shape, (12, 3))
        for i in range(12):
            self.assertAlmostEqual(float(np.linalg.norm(T[i])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(Nb[i])), 1.0, places=5)
            self.assertAlmostEqual(float(np.linalg.norm(Bb[i])), 1.0, places=5)
            self.assertAlmostEqual(float(np.dot(T[i], Nb[i])), 0.0, places=5)
            self.assertAlmostEqual(float(np.dot(T[i], Bb[i])), 0.0, places=5)
            self.assertAlmostEqual(float(np.dot(Nb[i], Bb[i])), 0.0, places=5)

    def test_generate_atlas_rgba_and_normal(self):
        with tempfile.TemporaryDirectory() as td:
            rgba_p = os.path.join(td, "atlas.png")
            nrm_p = os.path.join(td, "normal.png")
            alb, alp = hair.generate_hair_card_atlas(rgba_p, nrm_p, size=128)
            self.assertTrue(os.path.isfile(rgba_p))
            self.assertTrue(os.path.isfile(nrm_p))
            self.assertEqual(alb.shape, (128, 128, 3))
            self.assertGreater(float(alp.max()), 0.7)
            self.assertLess(float(alp[-1].mean()), 0.35)  # feathered tips

    def test_real_kenshi_8region_hair_generation(self):
        try:
            mp, sp = refit.resolve_race_paths(race="human_male")
        except FileNotFoundError:
            self.skipTest("Kenshi install not found")
        with tempfile.TemporaryDirectory() as td:
            out_glb = os.path.join(td, "ronin.glb")
            prev = os.path.join(td, "ronin_prev.png")
            m, meta = hair.generate_hair(out_glb, preset="ronin_ponytail", race="human_male", preview_png=prev)
            self.assertTrue(os.path.isfile(out_glb))
            self.assertTrue(os.path.isfile(prev))
            self.assertTrue(os.path.isfile(meta["atlas_png"]))
            self.assertTrue(os.path.isfile(meta["normal_png"]))
            self.assertGreater(meta["tris"], 500)
            self.assertGreater(meta["leaf_physics_chains"], 0)
            # All 8 semantic regions should have produced strands on ronin_ponytail
            for reg in hair.SCALP_REGIONS:
                self.assertIn(reg, meta["region_strand_counts"])
            # Skin weights normalized to 1.0
            wsum = np.sum(m.weights, axis=1)
            self.assertTrue(np.allclose(wsum, 1.0, atol=1e-4))

    def test_regressions_no_zipper_and_f77_binormal(self):
        from motionlab import asset_export
        # F77: Kenshi Character/armour shader requires BINORMAL (60-byte vertex stride)
        self.assertEqual(asset_export.VERTEX_SIZE, 60)
        # Every preset must keep scalp under-cap enabled (prevents bald parting seams)
        for name, cfg in hair.HAIR_PRESETS.items():
            g = cfg.get("global", {})
            self.assertTrue(g.get("scalp_cap", True), f"{name} disabled scalp_cap")
        # Atlas root rows must be opaque dark hair (no pale/white root fringe for Kenshi Character shader)
        with tempfile.TemporaryDirectory() as td:
            alb, alp = hair.generate_hair_card_atlas(os.path.join(td, "a.png"), size=128, base_rgb=(16, 17, 20))
            self.assertGreater(float(alp[:8].mean()), 0.90)
            self.assertLess(float(alb[:8].max()), 0.25)


if __name__ == "__main__":
    unittest.main()
