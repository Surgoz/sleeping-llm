import unittest
import torch
import torch.nn as nn
from src.coma.hooks import ComaHook


class TestComaHook(unittest.TestCase):

    def test_coma_hook_damping(self):
        linear = nn.Linear(10, 10, bias=False)
        nn.init.eye_(linear.weight)

        hook = ComaHook(damping_factor=0.25)
        hook.register(linear)

        x = torch.ones(1, 5, 10)
        out = linear(x)
        self.assertTrue(torch.allclose(out, torch.ones(1, 5, 10) * 0.25))

        hook.remove()
        out_unhooked = linear(x)
        self.assertTrue(torch.allclose(out_unhooked, torch.ones(1, 5, 10)))

    def test_tuple_output_compatibility(self):
        class DummyLayer(nn.Module):
            def forward(self, x):
                return (x * 2.0, "extra_info")

        layer = DummyLayer()
        hook = ComaHook(damping_factor=0.5)
        hook.register(layer)

        x = torch.ones(2, 4)
        out, extra = layer(x)
        self.assertTrue(torch.allclose(out, torch.ones(2, 4)))
        self.assertEqual(extra, "extra_info")
        hook.remove()

    def test_get_sublayer_modules_architectures(self):
        from src.coma.hooks import get_sublayer_modules

        # 1. Mock Qwen / LLaMA model
        class MockQwenLayer(nn.Module):
            def __init__(self):
                super().__init__()
                self.self_attn = nn.Identity()
                self.mlp = nn.Identity()

        class MockQwenModel(nn.Module):
            def __init__(self):
                super().__init__()
                class Sub(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.layers = nn.ModuleList([MockQwenLayer() for _ in range(4)])
                self.model = Sub()

        qwen = MockQwenModel()
        blocks, attns, mlps = get_sublayer_modules(qwen)
        self.assertEqual(len(blocks), 4)
        self.assertEqual(len(attns), 4)
        self.assertEqual(len(mlps), 4)

        # 2. Mock GPT-2 model
        class MockGPT2Layer(nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = nn.Identity()
                self.mlp = nn.Identity()

        class MockGPT2Model(nn.Module):
            def __init__(self):
                super().__init__()
                class Sub(nn.Module):
                    def __init__(self):
                        super().__init__()
                        self.h = nn.ModuleList([MockGPT2Layer() for _ in range(3)])
                self.transformer = Sub()

        gpt2 = MockGPT2Model()
        b_gpt2, a_gpt2, m_gpt2 = get_sublayer_modules(gpt2)
        self.assertEqual(len(b_gpt2), 3)

        # 3. Unsupported architecture raises ValueError
        with self.assertRaises(ValueError):
            get_sublayer_modules(nn.Linear(10, 10))

    def test_norm_preserving_coma_hook(self):
        from src.coma.hooks import NormPreservingComaHook

        linear = nn.Linear(16, 16, bias=False)
        nn.init.eye_(linear.weight)

        hook = NormPreservingComaHook(alpha=0.1, seed=123)
        hook.register(linear)

        x = torch.arange(1, 33, dtype=torch.float32).view(1, 2, 16)
        orig_norms = torch.norm(x, p=2, dim=-1)

        out = linear(x)
        out_norms = torch.norm(out, p=2, dim=-1)

        # Norm must be strictly preserved
        self.assertTrue(torch.allclose(orig_norms, out_norms, atol=1e-5))
        # Direction must be altered when alpha < 1.0 on non-uniform input
        self.assertFalse(torch.allclose(x, out))
        hook.remove()

    def test_blind_homeostatic_norm_hook(self):
        from src.coma.hooks import ComaHook, BlindHomeostaticNormHook

        linear = nn.Linear(8, 8, bias=False)
        nn.init.eye_(linear.weight)

        coma = ComaHook(damping_factor=0.05)
        homeo = BlindHomeostaticNormHook(growth_factor=1.15)
        coma.register(linear)
        homeo.register(linear)

        x = torch.randn(1, 4, 8)
        in_norms = torch.norm(x, p=2, dim=-1)
        out = linear(x)
        out_norms = torch.norm(out, p=2, dim=-1)

        self.assertTrue(torch.allclose(out_norms, in_norms * 1.15, atol=1e-4))
        # Direction must match original x despite 0.05x damping
        cos_sim = torch.nn.functional.cosine_similarity(x, out, dim=-1)
        self.assertTrue(torch.allclose(cos_sim, torch.ones_like(cos_sim), atol=1e-5))

        homeo.remove()
        coma.remove()

    def test_calibrated_homeostatic_hook_sink_and_tokens(self):
        from src.coma.hooks import ComaHook, CalibratedHomeostaticHook

        class DummyTupleBlock(nn.Module):
            def forward(self, x):
                return (x * 2.5, "kv_cache")

        block = DummyTupleBlock()
        # Simulate Layer 21 in Qwen2.5-0.5B: ComaHook(0.05) + Sink cancellation (g_sink=0.043, g_tok=1.20)
        coma = ComaHook(damping_factor=0.05)
        calibrated = CalibratedHomeostaticHook(g_sink=0.043, g_tok=1.20)
        coma.register(block)
        calibrated.register(block)

        x = torch.randn(1, 5, 16)
        in_norms = torch.norm(x, p=2, dim=-1)
        out, cache = block(x)
        out_norms = torch.norm(out, p=2, dim=-1)

        self.assertEqual(cache, "kv_cache")
        # pos=0 must be scaled by g_sink (0.043)
        self.assertTrue(torch.allclose(out_norms[:, 0], in_norms[:, 0] * 0.043, atol=1e-4))
        # pos>=1 must be scaled by g_tok (1.20)
        self.assertTrue(torch.allclose(out_norms[:, 1:], in_norms[:, 1:] * 1.20, atol=1e-4))
        # Cosine similarity must be 1.0 across all positions
        cos_sim = torch.nn.functional.cosine_similarity(x, out, dim=-1)
        self.assertTrue(torch.allclose(cos_sim, torch.ones_like(cos_sim), atol=1e-5))

        calibrated.remove()
        coma.remove()

    def test_internal_residual_bypass_bridge(self):
        from src.coma.hooks import InternalResidualBypassBridge

        block_src = nn.Identity()
        block_dst = nn.Linear(4, 4, bias=False)
        nn.init.zeros_(block_dst.weight)

        bridge = InternalResidualBypassBridge(beta_damaged=1.0, beta_skip=0.5)
        bridge.register(block_src, block_dst)

        x = torch.ones(1, 3, 4) * 4.0
        _ = block_src(x)
        out = block_dst(x)

        # Since block_dst outputs 0, bridged output must equal 0.5 * x = 2.0
        self.assertTrue(torch.allclose(out, torch.ones(1, 3, 4) * 2.0))
        bridge.remove()


if __name__ == "__main__":
    unittest.main()
