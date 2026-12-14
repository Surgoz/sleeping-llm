"""Batched multiple-choice scoring must equal one-continuation-at-a-time scoring."""

import os
import sys
import unittest

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.insert(0, os.path.dirname(__file__))

from tiny_models import build_tiny_model  # noqa: E402

from src.coma.hooks import induce_coma  # noqa: E402
from src.metrics.benchmarks import batched_continuation_logprobs, continuation_logprob  # noqa: E402


class _CharTokenizer:
    """Minimal character tokenizer (vocab 64) so the test needs no download."""

    pad_token_id = 0

    def __call__(self, text, return_tensors=None):
        import torch
        ids = torch.tensor([[1 + (ord(c) % 63) for c in text]])
        return type("Enc", (), {"input_ids": ids})()


class TestBatchedScoring(unittest.TestCase):
    def test_batched_equals_sequential(self):
        tok = _CharTokenizer()
        context, choices = "the cat sat on", [" the mat", " a very long carpet indeed", " x"]
        for family in ("gpt2", "qwen2", "gpt_neox", "llama"):
            model = build_tiny_model(family)
            for lesion in (None, "residual", "heads"):
                with self.subTest(family=family, lesion=lesion):
                    if lesion is None:
                        seq = [continuation_logprob(model, tok, context, c)["logprob"] for c in choices]
                        bat = batched_continuation_logprobs(model, tok, context, choices)
                    else:
                        with induce_coma(model, [2, 3], kind=lesion, alpha=0.3):
                            seq = [continuation_logprob(model, tok, context, c)["logprob"] for c in choices]
                            bat = batched_continuation_logprobs(model, tok, context, choices)
                    self.assertTrue(np.allclose(seq, bat, atol=1e-4), (seq, bat))


if __name__ == "__main__":
    unittest.main()
