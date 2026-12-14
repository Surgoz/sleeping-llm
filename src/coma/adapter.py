"""
Architecture adapter for HuggingFace causal language models.

Resolves, by attribute probing, the modules that the coma / recovery hooks need:
decoder blocks, attention and MLP submodules, the attention output projection
(where per-head contributions are still separable), the final norm and the
embedding layer. Hooks in `src.coma.hooks` and `src.awakening` only talk to the
returned `ArchitectureSpec`, so supporting a new family means adding one entry
to `_BLOCK_PATHS` / `_*_NAMES` below instead of rewriting experiment code.

Verified with tiny randomly initialised models in `tests/test_adapter.py` for:
GPT-2, GPT-NeoX (Pythia), Llama, Qwen2, Mistral, Gemma, Gemma-2 and OPT.
"""

from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import torch.nn as nn

# (dotted path to the ModuleList of decoder blocks, family label)
_BLOCK_PATHS: Sequence[Tuple[str, str]] = (
    ("model.layers", "llama-like"),            # Llama, Qwen2, Mistral, Gemma, Gemma2, Phi3, OLMo
    ("transformer.h", "gpt2-like"),            # GPT-2, GPT-J, Falcon
    ("gpt_neox.layers", "gpt-neox"),           # Pythia / GPT-NeoX
    ("model.decoder.layers", "opt-like"),      # OPT
)
_ATTN_NAMES = ("self_attn", "attn", "attention", "self_attention")
_MLP_NAMES = ("mlp", "feed_forward")
_ATTN_OUT_NAMES = ("o_proj", "c_proj", "dense", "out_proj")
_FINAL_NORM_PATHS = (
    "model.norm",
    "transformer.ln_f",
    "gpt_neox.final_layer_norm",
    "model.decoder.final_layer_norm",
)


def _get_path(root: nn.Module, dotted: str) -> Optional[nn.Module]:
    obj = root
    for part in dotted.split("."):
        if not hasattr(obj, part):
            return None
        obj = getattr(obj, part)
    return obj


def _first_attr(module: nn.Module, names: Sequence[str]) -> Optional[nn.Module]:
    for name in names:
        if hasattr(module, name):
            return getattr(module, name)
    return None


@dataclass(frozen=True)
class ArchitectureSpec:
    """Read-only description of where the hookable parts of a model live."""

    family: str
    blocks: nn.ModuleList
    attn_modules: List[nn.Module]
    mlp_modules: List[Optional[nn.Module]]
    attn_out_projs: List[Optional[nn.Module]]
    final_norm: Optional[nn.Module]
    embedding: Optional[nn.Module]
    n_layers: int
    d_model: int
    n_heads: int
    head_dim: int


def _config_value(config, names: Sequence[str]) -> Optional[int]:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return int(value)
    return None


def resolve_architecture(model: nn.Module) -> ArchitectureSpec:
    """Returns the `ArchitectureSpec` of a HuggingFace causal LM, or raises ValueError."""
    blocks, family = None, None
    for path, label in _BLOCK_PATHS:
        candidate = _get_path(model, path)
        if isinstance(candidate, nn.ModuleList) and len(candidate) > 0:
            blocks, family = candidate, label
            break
    if blocks is None:
        raise ValueError(f"Unsupported model architecture: {type(model).__name__}")

    attn_modules, mlp_modules, out_projs = [], [], []
    for i, block in enumerate(blocks):
        attn = _first_attr(block, _ATTN_NAMES)
        if attn is None:
            raise ValueError(f"Block {i} of {type(model).__name__} has no attention submodule")
        out_proj = _first_attr(attn, _ATTN_OUT_NAMES)  # None -> head-level lesions unavailable
        attn_modules.append(attn)
        mlp_modules.append(_first_attr(block, _MLP_NAMES))  # OPT keeps fc1/fc2 inline -> None
        out_projs.append(out_proj)

    final_norm = None
    for path in _FINAL_NORM_PATHS:
        final_norm = _get_path(model, path)
        if final_norm is not None:
            break

    config = getattr(model, "config", None)
    d_model = _config_value(config, ("hidden_size", "n_embd", "d_model")) or 0
    n_heads = _config_value(config, ("num_attention_heads", "n_head")) or 0
    head_dim = _config_value(config, ("head_dim",))
    if head_dim is None:
        head_dim = d_model // n_heads if n_heads else 0

    return ArchitectureSpec(
        family=family,
        blocks=blocks,
        attn_modules=attn_modules,
        mlp_modules=mlp_modules,
        attn_out_projs=out_projs,
        final_norm=final_norm,
        embedding=model.get_input_embeddings() if hasattr(model, "get_input_embeddings") else None,
        n_layers=len(blocks),
        d_model=d_model,
        n_heads=n_heads,
        head_dim=head_dim,
    )


def get_sublayer_modules(model):
    """
    Backward-compatible accessor used by experiments 05-16.

    Returns:
        tuple: (blocks, attn_modules, mlp_modules)
    """
    spec = resolve_architecture(model)
    return spec.blocks, spec.attn_modules, spec.mlp_modules
