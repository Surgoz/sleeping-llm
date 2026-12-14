"""
Paired perturbational (evoked) responses for transformer PCI.

Correction credited to PR #1 (Haoyang Su, github.com/epilefelipe/sleeping-llm/pull/1):
experiments 03/04 computed  H(lesion, pulse) - H(intact, no pulse), which equals
  [H(lesion, pulse) - H(lesion, no pulse)]  +  [H(lesion, no pulse) - H(intact, no pulse)].
The second term is the effect of the lesion itself, so even a zero-amplitude pulse
produced a non-zero "evoked response" and PCI. The evoked response must be measured
against an unpulsed pass under the SAME active hooks:  H(lesion, pulse) - H(lesion, no pulse).

This module implements that paired contrast. Stochastic hooks get common random
numbers (the global torch RNG is reseeded identically before both passes), the
impulse direction comes from its own generator, and the caller's RNG state is
restored afterwards. `unpaired_evoked_response` keeps the legacy contrast only so
the bug can be reproduced (experiments/17_paired_pci_reproduction.py).

Measurement note: with transformers >= 5, `output_hidden_states` records each block's
output BEFORE user forward hooks on that block run, so a lesioned or pulsed layer
appears unmodified in `hidden_states` (downstream layers do see the change). States
here are therefore captured with our own forward hooks, registered after the lesion
and pulse hooks, i.e. the residual stream actually passed to the next block.
"""

from contextlib import contextmanager
from dataclasses import dataclass
from typing import Iterator, Optional, Tuple

import numpy as np
import torch

from src.coma.adapter import resolve_architecture
from src.metrics.pci import compute_casali_pci


@dataclass(frozen=True)
class Impulse:
    """Focal in-silico 'TMS' pulse: added to block `layer` output at token `token`."""

    layer: int
    token: int
    amplitude: float
    seed: int = 0


@contextmanager
def capture_block_outputs(model) -> Iterator[list]:
    """
    Records the output of every decoder block as actually passed downstream
    (after any previously registered hooks). Yields a list filled on forward:
    one [tokens, d_model] float32 array per block (batch element 0).
    """
    spec = resolve_architecture(model)
    store = [None] * spec.n_layers

    def make(idx):
        def hook(module, inp, out):
            hidden = out[0] if isinstance(out, tuple) else out
            store[idx] = hidden[0].detach().float().cpu().numpy()
        return hook

    handles = [block.register_forward_hook(make(i)) for i, block in enumerate(spec.blocks)]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def impulse_direction(d_model: int, seed: int, device) -> torch.Tensor:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    v = torch.randn(d_model, generator=gen, dtype=torch.float32)
    return (v / torch.norm(v)).to(device)


@contextmanager
def apply_impulse(model, impulse: Optional[Impulse]) -> Iterator[None]:
    """Registers the pulse hook (if any) and always removes it."""
    if impulse is None or impulse.amplitude == 0.0:
        yield
        return
    spec = resolve_architecture(model)
    device = next(model.parameters()).device
    direction = impulse_direction(spec.d_model, impulse.seed, device) * impulse.amplitude

    def hook(module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        pulsed = hidden.clone()
        t = min(impulse.token, pulsed.shape[1] - 1)
        pulsed[:, t, :] = (pulsed[:, t, :].float() + direction).to(pulsed.dtype)
        return (pulsed,) + tuple(out[1:]) if isinstance(out, tuple) else pulsed

    handle = spec.blocks[impulse.layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def _run(model, inputs, impulse: Optional[Impulse], rng_seed: int, inputs_embeds=None) -> np.ndarray:
    torch.manual_seed(rng_seed)  # common random numbers for stochastic hooks
    with apply_impulse(model, impulse), capture_block_outputs(model) as store, torch.no_grad():
        if inputs_embeds is not None:
            model(inputs_embeds=inputs_embeds, attention_mask=inputs.get("attention_mask"))
        else:
            model(**inputs)
    return np.stack(store).astype(np.float32)


@contextmanager
def _preserve_rng() -> Iterator[None]:
    cpu_state = torch.get_rng_state()
    cuda_states = torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None
    try:
        yield
    finally:
        torch.set_rng_state(cpu_state)
        if cuda_states is not None:
            torch.cuda.set_rng_state_all(cuda_states)


def paired_evoked_response(model, inputs, impulse: Impulse, rng_seed: int = 0) -> np.ndarray:
    """
    Evoked response under whatever hooks are currently active:
    ||H(state, pulse) - H(state, no pulse)|| per (layer, token). Shape [layers, tokens].
    """
    with _preserve_rng():
        base = _run(model, inputs, None, rng_seed)
        pulsed = _run(model, inputs, impulse, rng_seed)
    return np.linalg.norm(pulsed - base, axis=-1)


def paired_evoked_responses(model, inputs, impulses, rng_seed: int = 0) -> list:
    """Same as paired_evoked_response for several pulses, sharing one unpulsed pass."""
    with _preserve_rng():
        base = _run(model, inputs, None, rng_seed)
        return [np.linalg.norm(_run(model, inputs, imp, rng_seed) - base, axis=-1) for imp in impulses]


def unpaired_evoked_response(model, inputs, impulse: Impulse, intact_hidden: np.ndarray,
                             rng_seed: int = 0) -> np.ndarray:
    """LEGACY (buggy) contrast of experiments 03/04: H(state, pulse) - H(intact, no pulse)."""
    with _preserve_rng():
        pulsed = _run(model, inputs, impulse, rng_seed)
    return np.linalg.norm(pulsed - intact_hidden, axis=-1)


def intact_hidden_states(model, inputs) -> np.ndarray:
    """Hidden states with no impulse (call with no lesion hooks active to get the intact model)."""
    with _preserve_rng():
        return _run(model, inputs, None, 0)


def jitter_noise_matrix(model, inputs, jitter_rel: float = 0.01, seed: int = 999,
                        rng_seed: int = 0) -> np.ndarray:
    """
    Reference 'pre-stimulus' variability: ||H(embeds + jitter) - H(embeds)|| under the
    currently active hooks, with jitter std = jitter_rel * mean embedding norm
    (same convention as experiment 04; a computational convention, not physiology).
    """
    emb = model.get_input_embeddings()(inputs["input_ids"]).detach()
    std = max(1e-4, jitter_rel * emb.float().norm(dim=-1).mean().item())
    gen = torch.Generator(device="cpu").manual_seed(seed)
    jitter = (torch.randn(emb.shape, generator=gen) * std).to(emb.device, emb.dtype)
    with _preserve_rng():
        clean = _run(model, inputs, None, rng_seed, inputs_embeds=emb)
        noisy = _run(model, inputs, None, rng_seed, inputs_embeds=emb + jitter)
    return np.linalg.norm(noisy - clean, axis=-1)


def paired_pci(model, inputs, impulse: Impulse, noise_matrix: np.ndarray,
               rng_seed: int = 0, significance_percentile: float = 99.0) -> Tuple[float, np.ndarray]:
    """Casali-style PCI on the paired evoked response, thresholded by `noise_matrix`."""
    evoked = paired_evoked_response(model, inputs, impulse, rng_seed=rng_seed)
    pci = compute_casali_pci(evoked, baseline_noise=noise_matrix,
                             significance_percentile=significance_percentile)
    return pci, evoked

# ---------------------------------------------------------------------------
# Contribution from PR #1 (Haoyang Su), kept for experiments/06_paired_response_controls.py
# and tests/test_paired_response.py. Equivalent paired contrast to
# `paired_evoked_response`, but built on Hugging Face `output_hidden_states`.
# NOTE: with transformers >= 5, output_hidden_states records a block's output before
# user forward hooks on that block run (see module docstring); prefer
# paired_evoked_response for new code.
# ---------------------------------------------------------------------------

def paired_trajectories(model, inputs, target_layer, token_index, amplitude, seed):
    """Return unpulsed and pulsed states with all existing hooks held fixed.

    Inputs have batch size one. The model must be in evaluation mode on one
    device. Stochastic intervention hooks use common random numbers in the two
    passes; the impulse has its own generator and does not consume that stream.
    Returned arrays follow Hugging Face's hidden_states[1:] convention, including
    any final normalization applied to the last state.
    """
    device = inputs['input_ids'].device
    devices = [device.index] if device.type == 'cuda' else []
    generator = torch.Generator(device=device).manual_seed(seed + 1)

    def pulse(module, args, output):
        hidden = output[0] if isinstance(output, tuple) else output
        changed = hidden.clone()
        direction = torch.randn(hidden.shape[-1], generator=generator, device=device)
        direction = direction / direction.norm() * amplitude
        changed[:, token_index, :] += direction.to(hidden.dtype)
        return (changed,) + output[1:] if isinstance(output, tuple) else changed

    trajectories = []
    with torch.random.fork_rng(devices=devices), torch.inference_mode():
        for pulsed in [False, True]:
            torch.random.default_generator.manual_seed(seed)
            for index in devices:
                torch.cuda.default_generators[index].manual_seed(seed)
            handle = target_layer.register_forward_hook(pulse) if pulsed else None
            try:
                result = model(**inputs, output_hidden_states=True, use_cache=False)
                trajectories.append(np.stack([
                    state[0].float().cpu().numpy() for state in result.hidden_states[1:]
                ]))
            finally:
                if handle is not None:
                    handle.remove()
    return tuple(trajectories)

