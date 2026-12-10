"""Pillar 2-3-5 additions: ignition metric, stochastic resonance, recurrence, tFUS."""

import os
import sys
import unittest

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.awakening.recurrence import recurrent_feedback  # noqa: E402
from src.awakening.resonance import StochasticResonanceHook  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.coma.stimulation import TFUSHook  # noqa: E402
from src.metrics.ignition import attention_ignition, participation  # noqa: E402
from tests.tiny_models import CharTokenizer, build_tiny_model  # noqa: E402

TEXTS = ["the quick brown fox", "heads or tails", "wake up now"]


def logits(model, text="hello there friend"):
    with torch.no_grad():
        return model(**CharTokenizer()(text)).logits


class TestIgnition(unittest.TestCase):
    def test_participation_bounds(self):
        self.assertAlmostEqual(participation(np.ones(12)), 1.0)
        self.assertAlmostEqual(participation(np.eye(1, 12).ravel()), 1 / 12)

    def test_head_ablation_lowers_participation(self):
        for family in ("gpt2", "qwen2", "gpt_neox"):
            model = build_tiny_model(family)
            spec = resolve_architecture(model)
            intact = attention_ignition(model, CharTokenizer(), TEXTS)
            self.assertTrue(0 < intact["participation_mean"] <= 1)
            with induce_coma(model, range(spec.n_layers), kind="heads", alpha=0.0, heads=[0, 1]):
                ablated = attention_ignition(model, CharTokenizer(), TEXTS)
            self.assertLess(ablated["participation_mean"], intact["participation_mean"])
            self.assertLess(ablated["total_write_mean"], intact["total_write_mean"])

    def test_head_writes_sum_to_projection_output(self):
        """Per-head writes are an exact decomposition of the projection output (minus bias)."""
        from src.metrics.ignition import _projection_matrix
        model = build_tiny_model("gpt2")
        spec = resolve_architecture(model)
        proj = spec.attn_out_projs[0]
        z = torch.randn(1, 5, spec.n_heads * spec.head_dim)
        w = _projection_matrix(proj)
        heads = z[0].reshape(5, spec.n_heads, spec.head_dim)
        writes = torch.einsum("thk,hkd->thd", heads, w.reshape(spec.n_heads, spec.head_dim, -1))
        with torch.no_grad():
            full = proj(z)[0] - proj.bias
        self.assertTrue(torch.allclose(writes.sum(1), full, atol=1e-5))


class TestResonance(unittest.TestCase):
    def test_zero_amplitude_is_identity_and_prng_reproducible(self):
        model = build_tiny_model("qwen2")
        spec = resolve_architecture(model)
        base = logits(model)
        hook = StochasticResonanceHook(0.0)
        hook.register(spec.blocks[2])
        self.assertTrue(torch.equal(logits(model), base))
        hook.remove()
        outs = []
        for _ in range(2):
            torch.manual_seed(11)
            hook = StochasticResonanceHook(0.5, every_k=2, source="prng", seed=3)
            hook.register(spec.blocks[2])
            outs.append(logits(model))
            hook.remove()
        self.assertTrue(torch.equal(outs[0], outs[1]))
        self.assertFalse(torch.allclose(outs[0], base))

    def test_paired_response_uses_common_noise(self):
        from src.metrics.evoked import Impulse, paired_evoked_response
        model = build_tiny_model("gpt2")
        spec = resolve_architecture(model)
        hook = StochasticResonanceHook(0.5, seed=5)
        hook.register(spec.blocks[2])
        response = paired_evoked_response(model, CharTokenizer()("abcdefgh"), Impulse(0, 3, 0.0))
        hook.remove()
        self.assertEqual(float(response.max()), 0.0)

    def test_os_entropy_replays_exactly(self):
        model = build_tiny_model("gpt2")
        spec = resolve_architecture(model)
        live = StochasticResonanceHook(0.5, source="os_entropy")
        live.register(spec.blocks[1])
        a = logits(model)
        live.remove()
        replay = StochasticResonanceHook(0.5, source="replay", replay_seeds=live.seeds_used)
        replay.register(spec.blocks[1])
        b = logits(model)
        replay.remove()
        self.assertTrue(torch.equal(a, b))

    def test_noise_only_on_every_kth_token(self):
        model = build_tiny_model("gpt2")
        spec = resolve_architecture(model)
        hook = StochasticResonanceHook(1.0, every_k=3, seed=1)
        x = torch.randn(1, 7, spec.d_model)
        y = hook(None, None, x)
        changed = (y - x).abs().sum(-1)[0] > 0
        self.assertEqual(changed.tolist(), [True, False, False, True, False, False, True])


class TestRecurrence(unittest.TestCase):
    def test_zero_beta_is_identity_and_feedback_changes_output(self):
        for family in ("gpt2", "qwen2", "gpt_neox"):
            model = build_tiny_model(family)
            base = logits(model)
            with recurrent_feedback(model, source=3, target=1, beta=0.0, passes=2):
                self.assertTrue(torch.allclose(logits(model), base, atol=1e-6), family)
            with recurrent_feedback(model, source=3, target=1, beta=0.5, passes=2) as st:
                fb = logits(model)
            self.assertFalse(torch.allclose(fb, base, atol=1e-4), family)
            self.assertEqual(st["n_outer_calls"], 1)
            self.assertTrue(torch.equal(logits(model), base), "hooks not removed")

    def test_causal_and_validation(self):
        model = build_tiny_model("qwen2")
        with recurrent_feedback(model, source=3, target=0, beta=1.0, passes=2):
            short = logits(model, "abcdef")
            long = logits(model, "abcdefghij")
        self.assertTrue(torch.allclose(short[0], long[0, :6], atol=1e-5))
        with self.assertRaises(ValueError):
            with recurrent_feedback(model, source=1, target=2, beta=1.0):
                pass


class TestTFUS(unittest.TestCase):
    def test_focal_and_pulsed(self):
        d = np.arange(1, 9, dtype=np.float32)
        hook = TFUSHook(d, amplitude=1.0, k_focal=2, duty=0.5, period=4)
        self.assertEqual(int((hook.unit != 0).sum()), 2)
        self.assertEqual(hook.waveform(8, "cpu").tolist(), [1, 1, 0, 0, 1, 1, 0, 0])
        with self.assertRaises(ValueError):
            TFUSHook(d, 1.0, k_focal=0)


if __name__ == "__main__":
    unittest.main()
