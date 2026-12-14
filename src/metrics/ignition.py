"""
Pillar 2: "global attention ignition" (foundational whitepaper, section 5, criterion 2):
the participation of attention heads across all layers.

For every head h of every block l, its write to the residual stream is z_h W_O[h], where z_h is
the head's slice of the attention output projection's input and W_O[h] the matching rows of the
projection. a_{l,h} = mean over tokens (position 0 excluded: attention sink) of ||z_h W_O[h]||.

  participation = (sum a)^2 / (N * sum a^2)   in (0, 1]
      1 when every one of the N heads writes equally ("global ignition"), 1/N when one head does all;
  total_write = sum a   (overall attention write; compare with the intact model).

This is a descriptive measure of how distributed attention output is, chosen to match the
whitepaper's wording; it is not a validated marker of consciousness or of GNWT ignition.
"""

from contextlib import contextmanager
from typing import Dict, Iterator, List

import numpy as np
import torch

from src.coma.adapter import resolve_architecture


def _projection_matrix(module) -> torch.Tensor:
    """[in_features, out_features] matrix W such that module(x) = x @ W + b."""
    weight = module.weight
    if module.__class__.__name__ == "Conv1D":   # GPT-2 stores [in, out]
        return weight
    return weight.T                                # nn.Linear stores [out, in]


@contextmanager
def record_head_writes(model) -> Iterator[List[np.ndarray]]:
    """Yields a list filled on forward with one [n_heads] array of mean head-write norms per block."""
    spec = resolve_architecture(model)
    if spec.n_heads == 0 or any(p is None for p in spec.attn_out_projs):
        raise ValueError(f"family {spec.family} exposes no per-head attention output")
    store: List[np.ndarray] = [None] * spec.n_layers

    def make(idx, module):
        w = _projection_matrix(module)

        def hook(mod, args):
            z = args[0][0, 1:].float()                                     # [T-1, H*hd], batch element 0
            heads = z.reshape(z.shape[0], spec.n_heads, spec.head_dim)
            w_heads = w.float().reshape(spec.n_heads, spec.head_dim, -1)    # [H, hd, d]
            writes = torch.einsum("thk,hkd->thd", heads, w_heads)
            store[idx] = torch.linalg.vector_norm(writes, dim=-1).mean(0).cpu().numpy()
        return hook

    handles = [proj.register_forward_pre_hook(make(i, proj)) for i, proj in enumerate(spec.attn_out_projs)]
    try:
        yield store
    finally:
        for h in handles:
            h.remove()


def participation(head_writes: np.ndarray) -> float:
    a = np.asarray(head_writes, dtype=np.float64).ravel()
    if not np.all(np.isfinite(a)) or np.sum(a ** 2) == 0:
        return float("nan")
    return float(np.sum(a) ** 2 / (a.size * np.sum(a ** 2)))


def attention_ignition(model, tokenizer, texts) -> Dict[str, object]:
    """Per-prompt participation and total head write, plus their means, over `texts`."""
    device = next(model.parameters()).device
    parts, totals = [], []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").to(device)
        with record_head_writes(model) as store, torch.no_grad():
            model(**ids)
        writes = np.stack(store)
        parts.append(participation(writes))
        totals.append(float(writes.sum()))
    return {"participation_per_prompt": parts, "total_write_per_prompt": totals,
            "participation_mean": float(np.mean(parts)), "total_write_mean": float(np.mean(totals))}
