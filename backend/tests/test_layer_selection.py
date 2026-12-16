"""Injection layers come from the model's depth, not from a hard-coded list."""

import unittest

from app.steering.layer_budget import (
    MAX_LAYERS,
    layer_budget,
    recommended_injection_layers,
    select_injection_layers,
)


class RecommendedInjectionLayerTests(unittest.TestCase):
    def test_phi3_depth_recommends_the_five_mid_band_layers(self):
        self.assertEqual(recommended_injection_layers(32), [11, 13, 16, 19, 21])

    def test_budget_keeps_all_five_for_a_32_layer_model(self):
        kept, notes = select_injection_layers(recommended_injection_layers(32), 32)
        self.assertEqual(kept, [11, 13, 16, 19, 21])
        self.assertEqual(notes, [])

    def test_small_model_is_trimmed_to_its_own_budget(self):
        kept, notes = select_injection_layers(recommended_injection_layers(12), 12)
        self.assertEqual(len(kept), layer_budget(12))
        self.assertLessEqual(len(kept), MAX_LAYERS)
        self.assertTrue(notes)

    def test_recommendation_scales_with_depth_and_stays_in_range(self):
        for depth in (1, 8, 12, 24, 32, 48):
            layers = recommended_injection_layers(depth)
            self.assertTrue(layers)
            self.assertEqual(layers, sorted(set(layers)))
            self.assertTrue(all(0 <= l < depth for l in layers))

    def test_unknown_depth_yields_no_recommendation(self):
        self.assertEqual(recommended_injection_layers(0), [])


if __name__ == "__main__":
    unittest.main()
