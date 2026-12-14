"""
Pillar 3: artificial recurrence injection (foundational whitepaper, section 4.4): "feedback channels
connecting deep-layer activations to shallow layers".

A transformer step is feed-forward, so recurrence is emulated with repeated passes over the same
input. In pass k + 1 the output of the `target` (shallow) block is
    h_target <- h_target + beta * (||h_target|| / ||f||) * f
where f is the output of the `source` (deep) block at the same token in pass k (norm-matched per
token, so beta is a relative strength). With `passes` = K there are K feedback passes before the
pass whose output is returned. The feedback at token t comes from token t only, so causality holds.

KV caches are not supported (each extra pass would append to the cache); generation with this
context must use use_cache=False. A forward call that carries a non-empty cache raises.
"""

from contextlib import contextmanager
from typing import Iterator

import torch

from src.coma.adapter import resolve_architecture


def _hidden(out):
    return out[0] if isinstance(out, tuple) else out


def _has_cache(kwargs) -> bool:
    cache = kwargs.get("past_key_values")
    if cache is None:
        return False
    get_len = getattr(cache, "get_seq_length", None)
    return bool(get_len() > 0) if callable(get_len) else True


@contextmanager
def recurrent_feedback(model, source: int, target: int, beta: float, passes: int = 1) -> Iterator[dict]:
    """Applies deep-to-shallow feedback on every forward of `model` inside the context."""
    if passes < 1 or beta < 0:
        raise ValueError("passes must be >= 1 and beta >= 0")
    if source <= target:
        raise ValueError("feedback must go from a deeper block (source) to a shallower one (target)")
    spec = resolve_architecture(model)
    state = {"inner": False, "captured": None, "feedback": None, "n_outer_calls": 0}

    def capture(module, inp, out):
        state["captured"] = _hidden(out).detach().float()

    def inject(module, inp, out):
        fb = state["feedback"]
        if fb is None:
            return out
        h = _hidden(out)
        x = h.float()
        if fb.shape != x.shape:
            raise RuntimeError(f"feedback shape {tuple(fb.shape)} != block output {tuple(x.shape)}")
        scale = torch.norm(x, dim=-1, keepdim=True) / torch.norm(fb, dim=-1, keepdim=True).clamp(min=1e-8)
        mixed = (x + beta * scale * fb).to(h.dtype)
        return (mixed,) + tuple(out[1:]) if isinstance(out, tuple) else mixed

    def pre_forward(module, args, kwargs):
        if state["inner"]:
            return None
        if _has_cache(kwargs):
            raise RuntimeError("recurrent_feedback does not support KV caches; call generate(use_cache=False)")
        state["inner"] = True
        state["feedback"] = None
        try:
            with torch.no_grad():
                for _ in range(passes):
                    model(*args, **kwargs)
                    state["feedback"] = state["captured"]
        finally:
            state["inner"] = False
        state["n_outer_calls"] += 1
        return None

    handles = [spec.blocks[source].register_forward_hook(capture),
               spec.blocks[target].register_forward_hook(inject),
               model.register_forward_pre_hook(pre_forward, with_kwargs=True)]
    try:
        yield state
    finally:
        for h in handles:
            h.remove()
        state["feedback"] = None
