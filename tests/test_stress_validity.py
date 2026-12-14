"""Pillar 1 stress conditions (src/coma/stress.py) and validity criteria (src/coma/validity.py)."""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.coma.stress import burst_schedule, fit_lowrank_bases, induce_stress  # noqa: E402
from src.coma.validity import check_validity, intact_validity_reference  # noqa: E402
from tests.tiny_models import CharTokenizer, build_tiny_model  # noqa: E402

TEXTS = ["the quick brown fox jumps", "a coin lands heads or tails", "sleep and wake again",
         "integrated information theory"]
FAMILIES = ("gpt2", "gpt_neox", "qwen2", "llama")


def logits(model, text="hello world again"):
    with torch.no_grad():
        return model(**CharTokenizer()(text)).logits


class TestStressConditions(unittest.TestCase):
    def test_identity_levels_leave_outputs_unchanged(self):
        for family in FAMILIES:
            model = build_tiny_model(family)
            spec = resolve_architecture(model)
            layers = range(spec.n_layers // 2, spec.n_layers)
            base = logits(model)
            for kind, level in (("athalamic", 1.0), ("axonal", 0.0), ("burst", 0.0)):
                with induce_stress(model, layers, kind, level, burst_sigma=0.0):
                    self.assertTrue(torch.allclose(logits(model), base, atol=1e-5), (family, kind))
            bases = fit_lowrank_bases(model, CharTokenizer(), TEXTS * 4, layers, max_rank=spec.d_model)
            with induce_stress(model, layers, "lowrank", spec.d_model, bases=bases):
                self.assertTrue(torch.allclose(logits(model), base, atol=1e-4), (family, "lowrank full rank"))

    def test_lesion_levels_change_outputs_and_are_removed(self):
        for family in FAMILIES:
            model = build_tiny_model(family)
            spec = resolve_architecture(model)
            layers = range(spec.n_layers // 2, spec.n_layers)
            base = logits(model)
            bases = fit_lowrank_bases(model, CharTokenizer(), TEXTS, layers, max_rank=4)
            for kind, level in (("athalamic", 8.0), ("axonal", 0.5), ("burst", 0.5), ("lowrank", 1)):
                with induce_stress(model, layers, kind, level, bases=bases):
                    self.assertFalse(torch.allclose(logits(model), base, atol=1e-4), (family, kind))
                self.assertTrue(torch.equal(logits(model), base), (family, kind, "hooks not removed"))

    def test_burst_schedule(self):
        s = burst_schedule(16, 0.25, 8)
        self.assertEqual(s.tolist(), [True, True] + [False] * 6 + [True, True] + [False] * 6)
        self.assertFalse(burst_schedule(8, 0.0, 8).any())
        self.assertTrue(burst_schedule(8, 1.0, 8).all())

    def test_burst_suppression_silences_blocks_on_suppressed_tokens(self):
        model = build_tiny_model("gpt2")
        spec = resolve_architecture(model)
        with induce_stress(model, range(spec.n_layers), "burst", 1.0, burst_sigma=0.0):
            silenced = logits(model)
        with induce_coma(model, range(spec.n_layers), kind="update", alpha=0.0):
            no_updates = logits(model)
        self.assertTrue(torch.allclose(silenced, no_updates, atol=1e-5))

    def test_unknown_kind_and_bad_rank(self):
        model = build_tiny_model("gpt2")
        with self.assertRaises(ValueError):
            with induce_stress(model, [3], "nope", 1.0):
                pass
        with self.assertRaises(ValueError):
            with induce_stress(model, [3], "lowrank", 2):
                pass


class TestValidity(unittest.TestCase):
    def test_criteria(self):
        model = build_tiny_model("gpt2")
        tok = CharTokenizer()
        spec = resolve_architecture(model)
        ref = intact_validity_reference(model, tok, TEXTS, pulse_layer=0)
        layers = range(1, spec.n_layers)
        mild = check_validity(model, tok, TEXTS, lambda: induce_stress(model, layers, "athalamic", 1.0), ref)
        self.assertTrue(mild["valid_coma_spectrum"])
        self.assertAlmostEqual(mild["afference"]["output_js_ratio"], 1.0, places=5)
        # zero residual on every lesioned block: the output no longer depends on the input
        dead = check_validity(model, tok, TEXTS, lambda: induce_coma(model, layers, kind="residual", alpha=0.0), ref)
        self.assertTrue(dead["reversibility"]["pass"])
        self.assertFalse(dead["afference"]["pass"])
        self.assertFalse(dead["measurability"]["pass"])
        self.assertFalse(dead["valid_coma_spectrum"])

    def test_weight_change_fails_reversibility(self):
        model = build_tiny_model("gpt2")
        tok = CharTokenizer()
        ref = intact_validity_reference(model, tok, TEXTS, pulse_layer=0)

        class Destructive:
            def __enter__(self):
                with torch.no_grad():
                    next(model.parameters()).mul_(0.5)

            def __exit__(self, *exc):
                return False
        res = check_validity(model, tok, TEXTS, Destructive, ref)
        self.assertFalse(res["reversibility"]["pass"])


if __name__ == "__main__":
    unittest.main()
