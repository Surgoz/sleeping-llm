"""
Coma induction (lesion) hooks for any HuggingFace causal LM.

Lesion types
------------
- ComaHook / ResidualDampingHook ('residual'): block output * alpha (+ optional noise).
  Scales the whole residual carrier ("Type A" in experiments 05-07).
- SublayerDampingHook ('update'): attention and/or MLP output * alpha, skip path
  untouched ("Type B").
- AttentionHeadClampHook ('heads'): scales selected heads' contributions at the
  attention output projection (0.0 = head ablation). Head-level "attention clamping".
- NormPreservingComaHook ('scramble'): mixes the state with a feature permutation and
  restores the original per-token norm (direction lesion with norm intact, "Type C").
- RelativeDirectionalNoiseHook ('noise'): Gaussian noise proportional to the token norm.
- UniformActivationQuantizationHook ('quant'): per-token symmetric quantization.

`induce_coma(model, layers, kind, ...)` applies any of them through the architecture
adapter and guarantees removal (context manager).

Homeostatic regulators live in `src.awakening.homeostasis`; they are re-exported here
for backward compatibility with experiments 08-16.
"""

import math
from contextlib import contextmanager
from typing import Iterable, Iterator, List, Optional, Sequence

import torch

from src.coma.adapter import ArchitectureSpec, get_sublayer_modules, resolve_architecture  # noqa: F401
from src.awakening.homeostasis import (  # noqa: F401  (re-exports)
    AdaptiveAutonomousHomeostaticHook,
    AlternativeBaselineHook,
    AutonomousHomeostaticHook,
    BlindHomeostaticNormHook,
    CalibratedHomeostaticHook,
    InternalResidualBypassBridge,
    TunableBaselineHook,
    attach_upstream_growth_estimator,
    calibrate_layer_norm_ratios,
)


def _split_output(output_tensor):
    if isinstance(output_tensor, tuple):
        return output_tensor[0], output_tensor[1:]
    return output_tensor, None


def _join_output(hidden, rest):
    return (hidden,) + rest if rest is not None else hidden


class _ForwardHook:
    """register/remove for a forward hook on one module."""

    hook_handle = None

    def register(self, layer_module):
        self.hook_handle = layer_module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


class ComaHook(_ForwardHook):
    """
    Residual damping: h_out <- alpha * h_out (+ N(0, noise_std^2)).
    Simulates a global gain loss of the residual carrier.
    """

    def __init__(self, damping_factor: float = 0.0, noise_std: float = 0.0):
        self.damping_factor = damping_factor
        self.noise_std = noise_std
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        hidden, rest = _split_output(output_tensor)
        modified = hidden * self.damping_factor
        if self.noise_std > 0.0:
            modified = modified + torch.randn_like(modified) * self.noise_std
        return _join_output(modified, rest)


ResidualDampingHook = ComaHook


class SublayerDampingHook(_ForwardHook):
    """Update damping: scales the output of an attention or MLP submodule by alpha."""

    def __init__(self, alpha: float = 0.0):
        self.alpha = alpha
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        hidden, rest = _split_output(output_tensor)
        return _join_output(hidden * self.alpha, rest)


class AttentionHeadClampHook:
    """
    Scales per-head contributions entering the attention output projection.

    The input of o_proj / c_proj / dense is the concatenation of head outputs
    [batch, seq, n_heads * head_dim]; scaling slice h scales head h's write to the
    residual stream. scale=0.0 ablates the head, scale=1.0 is the identity.
    """

    def __init__(self, n_heads: int, head_dim: int, heads: Optional[Sequence[int]] = None, scale: float = 0.0):
        self.n_heads = n_heads
        self.head_dim = head_dim
        self.heads = list(range(n_heads)) if heads is None else list(heads)
        self.scale = scale
        self.hook_handle = None

    def __call__(self, module, args):
        x = args[0]
        expected = self.n_heads * self.head_dim
        if x.shape[-1] != expected:
            raise ValueError(f"Attention output projection input has width {x.shape[-1]}, expected {expected}")
        shaped = x.reshape(*x.shape[:-1], self.n_heads, self.head_dim)
        factors = torch.ones(self.n_heads, dtype=x.dtype, device=x.device)
        factors[self.heads] = self.scale
        clamped = (shaped * factors[:, None]).reshape(x.shape)
        return (clamped,) + tuple(args[1:])

    def register(self, out_proj_module):
        self.hook_handle = out_proj_module.register_forward_pre_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


class NormPreservingComaHook(_ForwardHook):
    """
    Direction lesion with norm preserved: mixes h with a fixed feature permutation
    (alpha * h + (1 - alpha) * h[perm]) and rescales to the original token L2 norm.
    """

    def __init__(self, alpha: float = 0.05, seed: int = 42):
        self.alpha = alpha
        self.seed = seed
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        h, rest = _split_output(output_tensor)
        h_f32 = h.float()
        orig_norm = torch.norm(h_f32, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        g = torch.Generator(device=h.device)
        g.manual_seed(self.seed)
        perm = torch.randperm(h_f32.shape[-1], generator=g, device=h.device)
        mixed = self.alpha * h_f32 + (1.0 - self.alpha) * h_f32[..., perm]
        mixed_norm = torch.norm(mixed, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        return _join_output(((mixed / mixed_norm) * orig_norm).to(h.dtype), rest)


class RelativeDirectionalNoiseHook(_ForwardHook):
    """Adds noise with E||noise|| ~= sigma_rel * ||h|| per token (seeded, from experiment 09)."""

    def __init__(self, sigma_rel: float = 0.0, seed: int = 42):
        self.sigma_rel = sigma_rel
        self.seed = seed
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        if self.sigma_rel <= 0.0:
            return output_tensor
        h, rest = _split_output(output_tensor)
        h_f32 = h.float()
        tok_norm = torch.norm(h_f32, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        g = torch.Generator(device=h.device)
        g.manual_seed(self.seed)
        noise = torch.randn(h_f32.shape, generator=g, device=h.device, dtype=torch.float32)
        scaled = noise * (self.sigma_rel * tok_norm / math.sqrt(h_f32.shape[-1]))
        return _join_output((h_f32 + scaled).to(h.dtype), rest)


class UniformActivationQuantizationHook(_ForwardHook):
    """Per-token symmetric uniform quantization to `bits` (from experiment 09)."""

    def __init__(self, bits: int = 8):
        self.bits = bits
        self.hook_handle = None

    def __call__(self, module, input_tensor, output_tensor):
        if self.bits >= 16:
            return output_tensor
        h, rest = _split_output(output_tensor)
        h_f32 = h.float()
        qmax = max(1, (2 ** (self.bits - 1)) - 1)
        scale = torch.amax(torch.abs(h_f32), dim=-1, keepdim=True).clamp(min=1e-8) / float(qmax)
        q = torch.clamp(torch.round(h_f32 / scale), -float(qmax), float(qmax))
        return _join_output((q * scale).to(h.dtype), rest)


LESION_KINDS = ("residual", "update", "attention", "mlp", "heads", "scramble", "noise", "quant")


def _build_lesion_hooks(spec: ArchitectureSpec, layer: int, kind: str, alpha: float,
                        heads: Optional[Sequence[int]], seed: int, bits: int):
    """Returns a list of (hook, module) pairs for one layer."""
    block = spec.blocks[layer]
    if kind == "residual":
        return [(ComaHook(damping_factor=alpha), block)]
    if kind == "scramble":
        return [(NormPreservingComaHook(alpha=alpha, seed=seed + layer), block)]
    if kind == "noise":
        return [(RelativeDirectionalNoiseHook(sigma_rel=alpha, seed=seed + layer), block)]
    if kind == "quant":
        return [(UniformActivationQuantizationHook(bits=bits), block)]
    if kind in ("update", "attention", "mlp"):
        pairs = []
        if kind in ("update", "attention"):
            pairs.append((SublayerDampingHook(alpha), spec.attn_modules[layer]))
        if kind in ("update", "mlp"):
            mlp = spec.mlp_modules[layer]
            if mlp is None:
                raise ValueError(f"Layer {layer} has no separable MLP module in family {spec.family}")
            pairs.append((SublayerDampingHook(alpha), mlp))
        return pairs
    if kind == "heads":
        if spec.attn_out_projs[layer] is None or spec.n_heads == 0:
            raise ValueError(f"Layer {layer} exposes no attention output projection; head lesions unavailable")
        clamp = AttentionHeadClampHook(spec.n_heads, spec.head_dim, heads=heads, scale=alpha)
        return [(clamp, spec.attn_out_projs[layer])]
    raise ValueError(f"Unknown lesion kind '{kind}'. Expected one of {LESION_KINDS}")


@contextmanager
def induce_coma(
    model,
    layers: Iterable[int],
    kind: str = "residual",
    alpha: float = 0.05,
    heads: Optional[Sequence[int]] = None,
    seed: int = 42,
    bits: int = 4,
) -> Iterator[List]:
    """
    Context manager that lesions `layers` of any supported HF model and always
    removes the hooks on exit.

    alpha means: damping factor ('residual', 'update', 'attention', 'mlp'),
    head scale ('heads'), mixing weight of the true state ('scramble'),
    relative noise level ('noise'). `bits` is used by 'quant'.
    """
    spec = resolve_architecture(model)
    hooks = []
    try:
        for layer in layers:
            for hook, module in _build_lesion_hooks(spec, layer, kind, alpha, heads, seed, bits):
                hook.register(module)
                hooks.append(hook)
        yield hooks
    finally:
        for hook in reversed(hooks):
            hook.remove()
