"""
Steering and patching methods for lesioned models (pillar 4, "in-silico DBS").

- mean_block_outputs / diff_in_means: v_l = E[h_l | intact] - E[h_l | lesioned]
  (a real difference of means; experiments 03-06 used the intact mean alone).
- caa_vectors: Contrastive Activation Addition (Rimsky et al., 2024) adapted to free text:
  inside the lesioned model, mean over completion tokens of
  h(prompt + coherent continuation) - h(prompt + degenerate continuation).
- AdditiveSteeringHook: adds c * v_l to block l output (single- or multi-layer).
- GPT2ResidSAE: loader for the public GPT-2 small residual SAEs (jbloom, SAELens format)
  and sae_diff_vector: difference of means in SAE feature space, top-k features decoded.
- PatchingHook: replaces block outputs at chosen positions with cached states
  (dynamic causal patching; which positions are patched decides whether it is an oracle).

All activations are read with capture hooks (post-lesion), not output_hidden_states
(see src/metrics/evoked.py for the transformers >= 5 caveat).
"""

import glob
import json
import os
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from src.coma.adapter import resolve_architecture
from src.metrics.evoked import capture_block_outputs


def _token_states(model, tokenizer, text: str) -> List[np.ndarray]:
    ids = tokenizer(text, return_tensors="pt").input_ids.to(next(model.parameters()).device)
    with capture_block_outputs(model) as store, torch.no_grad():
        model(input_ids=ids)
    return list(store)


def token_states(model, tokenizer, texts: Sequence[str], layers: Sequence[int],
                 skip_first_token: bool = True) -> Dict[int, np.ndarray]:
    """Block outputs of every token of `texts`, concatenated per layer: {layer: [n_tokens, d]}."""
    start = 1 if skip_first_token else 0
    per_layer = {l: [] for l in layers}
    for text in texts:
        states = _token_states(model, tokenizer, text)
        for l in layers:
            per_layer[l].append(states[l][start:])
    return {l: np.concatenate(v).astype(np.float32) for l, v in per_layer.items()}


def mean_block_outputs(model, tokenizer, texts: Sequence[str], layers: Sequence[int],
                       skip_first_token: bool = True) -> Dict[int, np.ndarray]:
    """Mean block output per layer over all tokens of `texts` (pos 0 sink excluded by default)."""
    states = token_states(model, tokenizer, texts, layers, skip_first_token)
    return {l: v.astype(np.float64).mean(0).astype(np.float32) for l, v in states.items()}


def diff_in_means(intact_means: Dict[int, np.ndarray], lesioned_means: Dict[int, np.ndarray]) -> Dict[int, np.ndarray]:
    return {l: intact_means[l] - lesioned_means[l] for l in intact_means}


def caa_vectors(model, tokenizer, pairs: Sequence[Dict[str, str]], layers: Sequence[int]) -> Dict[int, np.ndarray]:
    """
    pairs: dicts with 'prompt', 'positive' and 'negative' continuations. Call with the lesion
    active. Returns mean over pairs of mean-over-completion-tokens (positive - negative).
    """
    acc = {l: [] for l in layers}
    for pair in pairs:
        p_len = tokenizer(pair["prompt"], return_tensors="pt").input_ids.shape[1]
        pos = _token_states(model, tokenizer, pair["prompt"] + pair["positive"])
        neg = _token_states(model, tokenizer, pair["prompt"] + pair["negative"])
        for l in layers:
            acc[l].append(pos[l][p_len:].mean(0) - neg[l][p_len:].mean(0))
    return {l: np.mean(acc[l], axis=0).astype(np.float32) for l in layers}


class AdditiveSteeringHook:
    """h_l <- h_l + coeff * v_l on every position (registered after lesion hooks)."""

    def __init__(self, vector: np.ndarray, coeff: float = 1.0):
        self.vector = torch.tensor(vector, dtype=torch.float32)
        self.coeff = coeff
        self.hook_handle = None

    def __call__(self, module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        steered = (hidden.float() + self.coeff * self.vector.to(hidden.device)).to(hidden.dtype)
        return (steered,) + tuple(out[1:]) if isinstance(out, tuple) else steered

    def register(self, module):
        self.hook_handle = module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


class PatchingHook:
    """Replaces block output at positions [0, n_positions) with cached states (batch 1)."""

    def __init__(self, cached: np.ndarray, n_positions: Optional[int] = None):
        self.cached = torch.tensor(cached, dtype=torch.float32)
        self.n_positions = cached.shape[0] if n_positions is None else n_positions
        self.hook_handle = None

    def __call__(self, module, inp, out):
        hidden = out[0] if isinstance(out, tuple) else out
        patched = hidden.clone()
        n = min(self.n_positions, patched.shape[1], self.cached.shape[0])
        patched[0, :n] = self.cached[:n].to(patched.device, patched.dtype)
        return (patched,) + tuple(out[1:]) if isinstance(out, tuple) else patched

    def register(self, module):
        self.hook_handle = module.register_forward_hook(self)
        return self.hook_handle

    def remove(self):
        if self.hook_handle is not None:
            self.hook_handle.remove()
            self.hook_handle = None


def attach_hooks(model, hooks_by_layer: Dict[int, object]) -> List[object]:
    spec = resolve_architecture(model)
    attached = []
    for layer, hook in hooks_by_layer.items():
        hook.register(spec.blocks[layer])
        attached.append(hook)
    return attached


def detach_hooks(hooks: Sequence[object]) -> None:
    for hook in reversed(list(hooks)):
        hook.remove()


class GPT2ResidSAE:
    """
    Public GPT-2 small SAE (jbloom/GPT2-Small-SAEs-Reformatted, hook_resid_pre of block L,
    i.e. the output of block L-1). Trained on TransformerLens activations, whose residual
    stream is mean-centred over d_model (center_writing_weights); HF activations are
    therefore centred before encoding. Reconstruction quality is measured, not assumed.
    """

    REPO = "jbloom/GPT2-Small-SAEs-Reformatted"

    def __init__(self, hook_layer: int, cache_dir: Optional[str] = None):
        from safetensors.torch import load_file
        root = cache_dir or os.path.expanduser("~/.cache/huggingface/hub")
        pattern = os.path.join(root, "models--jbloom--GPT2-Small-SAEs-Reformatted", "snapshots", "*",
                               f"blocks.{hook_layer}.hook_resid_pre")
        matches = glob.glob(pattern)
        if not matches:
            from huggingface_hub import snapshot_download
            snapshot_download(self.REPO, allow_patterns=[f"blocks.{hook_layer}.hook_resid_pre/*"])
            matches = glob.glob(pattern)
        folder = matches[0]
        weights = load_file(os.path.join(folder, "sae_weights.safetensors"))
        with open(os.path.join(folder, "cfg.json")) as fh:
            self.cfg = json.load(fh)
        self.hook_layer = hook_layer
        self.W_enc, self.b_enc = weights["W_enc"], weights["b_enc"]
        self.W_dec, self.b_dec = weights["W_dec"], weights["b_dec"]

    @staticmethod
    def centre(x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=-1, keepdim=True)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return torch.relu((self.centre(x) - self.b_dec) @ self.W_enc + self.b_enc)

    def decode(self, f: torch.Tensor) -> torch.Tensor:
        return f @ self.W_dec + self.b_dec

    def explained_variance(self, x: torch.Tensor) -> float:
        xc = self.centre(x)
        resid = xc - self.decode(self.encode(x))
        return float(1.0 - resid.pow(2).sum() / (xc - xc.mean(0)).pow(2).sum())


def sae_diff_vector(sae: GPT2ResidSAE, intact_states: np.ndarray, lesioned_states: np.ndarray,
                    top_k: int = 32) -> Dict[str, object]:
    """Top-k features by |mean activation difference|; steering vector = sum diff_k * W_dec[k]."""
    f_int = sae.encode(torch.tensor(intact_states)).mean(0)
    f_les = sae.encode(torch.tensor(lesioned_states)).mean(0)
    diff = f_int - f_les
    idx = torch.topk(diff.abs(), k=top_k).indices
    vector = (diff[idx, None] * sae.W_dec[idx]).sum(0)
    return {"vector": vector.numpy().astype(np.float32), "features": idx.tolist(),
            "feature_diffs": diff[idx].tolist()}
