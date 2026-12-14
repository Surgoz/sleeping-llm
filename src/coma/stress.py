"""
Pillar 1: the four candidate stress conditions of brain/theories/experimental_stress_parameters.md.

Each condition is a reversible forward hook on the decoder blocks given to `induce_stress`;
weights are never modified. The biological names are analogies; the operational definition
below is what the code does, and the choices that the theory note leaves open are stated.

A. "a-thalamic" (sensory flooding / gating failure)
   The input of the attention sub-layer is multiplied by `gain` (> 1). The pre-attention
   normalisation keeps that input at unit scale; multiplying it undoes that dampening, so
   queries/keys/values are flooded and the attention softmax saturates.
B. "low-resource" (hypometabolism)
   - 'lowrank': each block output is projected onto the top-`rank` principal components of
     intact activations at that block (mean kept): h <- mu + (h - mu) U_r U_r^T. The basis is
     fitted on intact calibration text with `fit_lowrank_bases`. Position 0 is left untouched
     because its state is a fixed attention sink whose norm would dominate the fit.
   - 'quant' (activation quantization) and 'residual' (energy attenuation) already exist in
     src/coma/hooks.py and are used for the other two mechanisms the note lists.
C. "diffuse axonal" (shearing of long-range tracts)
   A fixed random fraction `p` of residual-stream dimensions stops being carried through the
   block: out <- out - m * in, where m is a 0/1 mask (seeded per layer) and `in` is the block
   input. Those dimensions keep only the block's own update.
D. "pharmacological" (burst suppression)
   Tokens alternate between suppression and burst with period `period`: in the first
   round(suppression_ratio * period) tokens of each cycle the block's update is clamped to zero
   (out <- in); in the remaining tokens the block runs normally plus seeded relative noise of
   level `burst_sigma` (as RelativeDirectionalNoiseHook).
"""

import math
from contextlib import contextmanager
from typing import Dict, Iterable, Iterator, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.coma.adapter import ArchitectureSpec, resolve_architecture

STRESS_KINDS = ("athalamic", "lowrank", "axonal", "burst")


def _split(output):
    if isinstance(output, tuple):
        return output[0], output[1:]
    return output, None


def _join(hidden, rest):
    return (hidden,) + tuple(rest) if rest is not None else hidden


def _block_input(args, kwargs):
    if args:
        return args[0]
    if "hidden_states" in kwargs:
        return kwargs["hidden_states"]
    raise ValueError("cannot find the block input (no positional args and no 'hidden_states' kwarg)")


class _Hook:
    handle = None

    def remove(self):
        if self.handle is not None:
            self.handle.remove()
            self.handle = None


class AThalamicGainHook(_Hook):
    """Forward pre-hook on an attention module: multiplies its hidden-state input by `gain`."""

    def __init__(self, gain: float):
        if gain <= 0:
            raise ValueError("gain must be > 0")
        self.gain = gain

    def __call__(self, module, args, kwargs):
        if args:
            return (args[0] * self.gain,) + tuple(args[1:]), kwargs
        if "hidden_states" in kwargs:
            return args, {**kwargs, "hidden_states": kwargs["hidden_states"] * self.gain}
        raise ValueError("attention module called without a hidden-state input")

    def register(self, module):
        self.handle = module.register_forward_pre_hook(self, with_kwargs=True)
        return self.handle


class LowRankHook(_Hook):
    """Forward hook on a block: keeps the block output inside a rank-r affine subspace."""

    def __init__(self, mean: np.ndarray, basis: np.ndarray):
        # basis: [rank, d_model], orthonormal rows
        self.mean = torch.as_tensor(mean, dtype=torch.float32)
        self.basis = torch.as_tensor(basis, dtype=torch.float32)

    def __call__(self, module, args, output):
        h, rest = _split(output)
        mean, basis = self.mean.to(h.device), self.basis.to(h.device)
        x = h.float()
        body = x[:, 1:] - mean
        projected = mean + (body @ basis.T) @ basis
        out = torch.cat([x[:, :1], projected], dim=1).to(h.dtype)
        return _join(out, rest)

    def register(self, module):
        self.handle = module.register_forward_hook(self)
        return self.handle


class AxonalShearHook(_Hook):
    """Forward hook on a block: a fixed fraction of dimensions is not carried through the residual."""

    def __init__(self, d_model: int, fraction: float, seed: int):
        if not 0.0 <= fraction <= 1.0:
            raise ValueError("fraction must be in [0, 1]")
        rng = np.random.default_rng(seed)
        mask = np.zeros(d_model, dtype=np.float32)
        mask[rng.choice(d_model, int(round(fraction * d_model)), replace=False)] = 1.0
        self.mask = torch.as_tensor(mask)

    def __call__(self, module, args, kwargs, output):
        h, rest = _split(output)
        inp = _block_input(args, kwargs)
        mask = self.mask.to(h.device)
        return _join((h.float() - mask * inp.float()).to(h.dtype), rest)

    def register(self, module):
        self.handle = module.register_forward_hook(self, with_kwargs=True)
        return self.handle


def burst_schedule(n_tokens: int, suppression_ratio: float, period: int) -> torch.Tensor:
    """Boolean [n_tokens]: True where the token is in the suppression phase of its cycle."""
    if period < 1 or not 0.0 <= suppression_ratio <= 1.0:
        raise ValueError("period must be >= 1 and suppression_ratio in [0, 1]")
    n_suppressed = int(round(suppression_ratio * period))
    return (torch.arange(n_tokens) % period) < n_suppressed


class BurstSuppressionHook(_Hook):
    """Forward hook on a block: update clamped to zero on suppressed tokens, noisy bursts elsewhere."""

    def __init__(self, suppression_ratio: float, period: int, burst_sigma: float, seed: int):
        self.suppression_ratio = suppression_ratio
        self.period = period
        self.burst_sigma = burst_sigma
        self.seed = seed

    def __call__(self, module, args, kwargs, output):
        h, rest = _split(output)
        inp = _block_input(args, kwargs).float()
        x = h.float()
        suppressed = burst_schedule(x.shape[1], self.suppression_ratio, self.period).to(x.device)
        if self.burst_sigma > 0:
            gen = torch.Generator(device=x.device).manual_seed(self.seed)
            noise = torch.randn(x.shape, generator=gen, device=x.device, dtype=torch.float32)
            tok_norm = torch.norm(x, dim=-1, keepdim=True)
            x = x + noise * (self.burst_sigma * tok_norm / math.sqrt(x.shape[-1]))
        out = torch.where(suppressed[None, :, None], inp, x)
        return _join(out.to(h.dtype), rest)

    def register(self, module):
        self.handle = module.register_forward_hook(self, with_kwargs=True)
        return self.handle


def fit_lowrank_bases(model, tokenizer, texts: Sequence[str], layers: Iterable[int],
                      max_rank: int) -> Dict[int, Tuple[np.ndarray, np.ndarray]]:
    """Per layer: (mean, top-`max_rank` principal axes) of intact block outputs, position 0 excluded."""
    from src.metrics.evoked import capture_block_outputs  # local import: avoids a cycle at import time

    layers = list(layers)
    pooled = {l: [] for l in layers}
    device = next(model.parameters()).device
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        for l in layers:
            pooled[l].append(store[l][1:])
    bases = {}
    for l in layers:
        x = np.concatenate(pooled[l]).astype(np.float64)
        mean = x.mean(0)
        _, _, vt = np.linalg.svd(x - mean, full_matrices=False)
        bases[l] = (mean.astype(np.float32), vt[:max_rank].astype(np.float32))
    return bases


def _build(spec: ArchitectureSpec, layer: int, kind: str, level: float, seed: int,
           bases: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]], period: int, burst_sigma: float):
    block = spec.blocks[layer]
    if kind == "athalamic":
        return AThalamicGainHook(level), spec.attn_modules[layer]
    if kind == "lowrank":
        if bases is None or layer not in bases:
            raise ValueError("lowrank needs bases from fit_lowrank_bases for every lesioned layer")
        mean, axes = bases[layer]
        rank = int(level)
        if not 1 <= rank <= axes.shape[0]:
            raise ValueError(f"rank {rank} outside 1..{axes.shape[0]} (fitted max rank)")
        return LowRankHook(mean, axes[:rank]), block
    if kind == "axonal":
        return AxonalShearHook(spec.d_model, level, seed + layer), block
    if kind == "burst":
        return BurstSuppressionHook(level, period, burst_sigma, seed + layer), block
    raise ValueError(f"unknown stress kind {kind!r}; expected one of {STRESS_KINDS}")


@contextmanager
def induce_stress(model, layers: Iterable[int], kind: str, level: float, seed: int = 42,
                  bases: Optional[Dict[int, Tuple[np.ndarray, np.ndarray]]] = None,
                  period: int = 8, burst_sigma: float = 0.5) -> Iterator[List[_Hook]]:
    """
    Applies one stress condition to `layers` and always removes the hooks on exit.

    level: attention gain ('athalamic'), rank ('lowrank'), fraction of sheared dimensions
    ('axonal'), suppression ratio ('burst').
    """
    spec = resolve_architecture(model)
    hooks = []
    try:
        for layer in layers:
            hook, module = _build(spec, layer, kind, level, seed, bases, period, burst_sigma)
            hook.register(module)
            hooks.append(hook)
        yield hooks
    finally:
        for hook in reversed(hooks):
            hook.remove()
