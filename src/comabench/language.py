"""Teacher-forced language metrics and bootstrap confidence intervals."""

from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def continuation_metrics(model, tokenizer, prompt: str, continuation: str) -> Dict[str, float]:
    """NLL (nats/token), top-1 and top-5 accuracy of `continuation` given `prompt`."""
    device = next(model.parameters()).device
    p_ids = tokenizer(prompt, return_tensors="pt").input_ids
    full = tokenizer(prompt + continuation, return_tensors="pt").input_ids.to(device)
    p_len = p_ids.shape[1]
    with torch.no_grad():
        logits = model(input_ids=full).logits.float()
    shift = logits[0, p_len - 1:-1]
    target = full[0, p_len:]
    nll = F.cross_entropy(shift, target).item()
    top1 = (shift.argmax(-1) == target).float().mean().item()
    top5 = (shift.topk(5, dim=-1).indices == target[:, None]).any(-1).float().mean().item()
    return {"nll": nll, "top1": top1, "top5": top5, "n_tokens": int(target.numel())}


def battery_metrics(model, tokenizer, battery: Sequence[Dict[str, str]]) -> Dict[str, object]:
    rows = [continuation_metrics(model, tokenizer, item["prompt"], item["continuation"]) for item in battery]
    out: Dict[str, object] = {"per_item": rows}
    for key in ("nll", "top1", "top5"):
        vals = [r[key] for r in rows]
        out[f"{key}_mean"] = float(np.mean(vals))
        out[f"{key}_ci95"] = bootstrap_ci([r[key] for r in rows])
    return out


def bootstrap_ci(values: List[float], n_boot: int = 2000, seed: int = 0) -> List[float]:
    """Percentile bootstrap 95% CI of the mean over items."""
    arr = np.asarray(values, dtype=np.float64)
    if arr.size < 2:
        v = float(arr[0]) if arr.size else float("nan")
        return [v, v]
    rng = np.random.default_rng(seed)
    means = arr[rng.integers(0, arr.size, size=(n_boot, arr.size))].mean(axis=1)
    return [float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]


def greedy_sample(model, tokenizer, prompt: str, max_new_tokens: int = 20) -> str:
    device = next(model.parameters()).device
    ids = tokenizer(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0, ids.input_ids.shape[1]:], skip_special_tokens=True)
