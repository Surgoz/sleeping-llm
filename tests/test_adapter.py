"""Architecture adapter and generic lesion hooks on tiny random models of 8 families."""

import os
import sys
import unittest

import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from tiny_models import FAMILIES, HEADS, HIDDEN, LAYERS, build_tiny_model, tiny_inputs  # noqa: E402

from src.coma.adapter import get_sublayer_modules, resolve_architecture  # noqa: E402
from src.coma.hooks import LESION_KINDS, induce_coma  # noqa: E402


def _logits(model, inputs):
    with torch.no_grad():
        return model(**inputs).logits.float()


class TestAdapter(unittest.TestCase):
    def test_resolve_all_families(self):
        for family in FAMILIES:
            with self.subTest(family=family):
                spec = resolve_architecture(build_tiny_model(family))
                self.assertEqual(spec.n_layers, LAYERS)
                self.assertEqual(spec.d_model, HIDDEN)
                self.assertEqual(spec.n_heads, HEADS)
                self.assertEqual(spec.head_dim, HIDDEN // HEADS)
                self.assertIsNotNone(spec.final_norm)
                self.assertEqual(len(spec.attn_out_projs), LAYERS)

    def test_backward_compatible_accessor(self):
        blocks, attn, mlp = get_sublayer_modules(build_tiny_model("qwen2"))
        self.assertEqual((len(blocks), len(attn), len(mlp)), (LAYERS, LAYERS, LAYERS))

    def test_unsupported_model_raises(self):
        with self.assertRaises(ValueError):
            resolve_architecture(torch.nn.Linear(2, 2))


class TestLesionHooks(unittest.TestCase):
    def test_identity_settings_leave_output_unchanged(self):
        identity_alpha = {"residual": 1.0, "update": 1.0, "attention": 1.0, "heads": 1.0, "noise": 0.0}
        for family in FAMILIES:
            model, inputs = build_tiny_model(family), tiny_inputs()
            ref = _logits(model, inputs)
            for kind, alpha in identity_alpha.items():
                if family == "opt" and kind == "update":
                    continue
                with self.subTest(family=family, kind=kind):
                    with induce_coma(model, [1, 2], kind=kind, alpha=alpha):
                        out = _logits(model, inputs)
                    self.assertTrue(torch.allclose(ref, out, atol=1e-5))

    def test_lesions_change_output_and_are_removed(self):
        for family in FAMILIES:
            model, inputs = build_tiny_model(family), tiny_inputs()
            ref = _logits(model, inputs)
            kinds = [k for k in LESION_KINDS if not (family == "opt" and k in ("update", "mlp"))]
            for kind in kinds:
                with self.subTest(family=family, kind=kind):
                    alpha = 0.5 if kind == "noise" else 0.05
                    with induce_coma(model, [1, 2], kind=kind, alpha=alpha, bits=2):
                        out = _logits(model, inputs)
                    self.assertFalse(torch.allclose(ref, out, atol=1e-5))
                    self.assertTrue(torch.allclose(ref, _logits(model, inputs), atol=1e-6))

    def test_single_head_ablation_differs_from_full_attention_ablation(self):
        model, inputs = build_tiny_model("llama"), tiny_inputs()
        with induce_coma(model, [1], kind="heads", alpha=0.0, heads=[0]):
            one = _logits(model, inputs)
        with induce_coma(model, [1], kind="heads", alpha=0.0):
            all_heads = _logits(model, inputs)
        with induce_coma(model, [1], kind="attention", alpha=0.0):
            attn_off = _logits(model, inputs)
        self.assertFalse(torch.allclose(one, all_heads, atol=1e-5))
        # Without attention output bias, zeroing every head equals zeroing the attention output.
        self.assertTrue(torch.allclose(all_heads, attn_off, atol=1e-5))

    def test_opt_rejects_update_damping_without_mlp_module(self):
        model = build_tiny_model("opt")
        with self.assertRaises(ValueError):
            with induce_coma(model, [0], kind="mlp", alpha=0.1):
                pass

    def test_unknown_kind_raises(self):
        with self.assertRaises(ValueError):
            with induce_coma(build_tiny_model("gpt2"), [0], kind="bogus"):
                pass


if __name__ == "__main__":
    unittest.main()
