"""Paired evoked-response correction (PR #1) and moved homeostatic regulators."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from tiny_models import build_tiny_model, tiny_inputs  # noqa: E402

from src.awakening.homeostasis import AutonomousHomeostaticHook  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import ComaHook, induce_coma  # noqa: E402
from src.metrics.evoked import (  # noqa: E402
    Impulse,
    intact_hidden_states,
    jitter_noise_matrix,
    paired_evoked_response,
    unpaired_evoked_response,
)


class TestPairedEvokedResponse(unittest.TestCase):
    def setUp(self):
        self.model = build_tiny_model("gpt2")
        self.inputs = tiny_inputs()
        self.zero = Impulse(layer=0, token=3, amplitude=0.0, seed=1)
        self.pulse = Impulse(layer=0, token=3, amplitude=5.0, seed=1)

    def test_zero_impulse_is_exactly_zero_under_damping(self):
        with induce_coma(self.model, [2, 3], kind="residual", alpha=0.2):
            evoked = paired_evoked_response(self.model, self.inputs, self.zero)
        self.assertEqual(float(np.abs(evoked).max()), 0.0)

    def test_unpaired_contrast_leaks_lesion_effect(self):
        intact = intact_hidden_states(self.model, self.inputs)
        with induce_coma(self.model, [2, 3], kind="residual", alpha=0.2):
            legacy = unpaired_evoked_response(self.model, self.inputs, self.zero, intact)
        self.assertGreater(float(legacy.max()), 0.0)

    def test_common_random_numbers_for_stochastic_hooks(self):
        spec = resolve_architecture(self.model)
        hooks = [ComaHook(damping_factor=0.5, noise_std=0.3) for _ in range(2)]
        for h, layer in zip(hooks, (2, 3)):
            h.register(spec.blocks[layer])
        try:
            evoked = paired_evoked_response(self.model, self.inputs, self.zero)
        finally:
            for h in hooks:
                h.remove()
        self.assertEqual(float(np.abs(evoked).max()), 0.0)

    def test_pulse_propagates_causally(self):
        evoked = paired_evoked_response(self.model, self.inputs, self.pulse)
        self.assertEqual(float(evoked[:, :3].max()), 0.0)   # tokens before the pulse are untouched
        self.assertGreater(float(evoked[0, 3]), 0.0)   # the pulsed block output itself
        self.assertGreater(float(evoked[-1, 3:].max()), 0.0)

    def test_impulse_token_is_clamped_to_sequence(self):
        seq_len = self.inputs["input_ids"].shape[1]
        out_of_range = Impulse(layer=0, token=999, amplitude=5.0, seed=1)
        clamped = Impulse(layer=0, token=seq_len - 1, amplitude=5.0, seed=1)
        far = paired_evoked_response(self.model, self.inputs, out_of_range)
        last = paired_evoked_response(self.model, self.inputs, clamped)
        np.testing.assert_array_equal(far, last)
        self.assertGreater(float(far[0, seq_len - 1]), 0.0)

    def test_without_lesion_paired_equals_unpaired(self):
        intact = intact_hidden_states(self.model, self.inputs)
        paired = paired_evoked_response(self.model, self.inputs, self.pulse)
        legacy = unpaired_evoked_response(self.model, self.inputs, self.pulse, intact)
        self.assertTrue(np.allclose(paired, legacy, atol=1e-5))

    def test_rng_state_is_restored(self):
        torch.manual_seed(123)
        expected = torch.rand(3)
        torch.manual_seed(123)
        paired_evoked_response(self.model, self.inputs, self.pulse, rng_seed=7)
        self.assertTrue(torch.equal(expected, torch.rand(3)))

    def test_jitter_noise_is_positive_and_shaped(self):
        noise = jitter_noise_matrix(self.model, self.inputs)
        self.assertEqual(noise.shape, (4, 10))
        self.assertGreater(float(noise.mean()), 0.0)


class TestAutonomousRegulatorCancelsScalarLesion(unittest.TestCase):
    """Documents the confound: a norm regulator after ComaHook on the same block erases alpha."""

    def test_output_is_independent_of_alpha(self):
        model, inputs = build_tiny_model("qwen2"), tiny_inputs()
        spec = resolve_architecture(model)
        outs = []
        for alpha in (0.5, 0.05):
            tracker = {"online_tok_growth": 1.1}
            coma = ComaHook(damping_factor=alpha)
            reg = AutonomousHomeostaticHook(layer_idx=2, total_layers=4, upstream_tracker=tracker)
            coma.register(spec.blocks[2])
            reg.register(spec.blocks[2])
            try:
                with torch.no_grad():
                    outs.append(model(**inputs).logits.float())
            finally:
                reg.remove()
                coma.remove()
        self.assertTrue(torch.allclose(outs[0], outs[1], atol=1e-4))


if __name__ == "__main__":
    unittest.main()
