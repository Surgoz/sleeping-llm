"""
Pillar 1: the three limiting constraints of brain/theories/experimental_stress_parameters.md, as checks.

A lesion enters the "valid coma spectrum" of the theory note only if:
 1. Reversibility (viability floor): removing the intervention restores the intact model
    without reloading weights. Checked as: weights unchanged (checksum) and logits after the
    context exits identical to logits before it was entered.
 2. Afference preservation (input gate): the input still reaches and shapes the output.
    Checked as: the dispersion of last-token final states across different prompts, and the
    mean pairwise Jensen-Shannon divergence of their next-token distributions, relative to the
    intact model. A ratio near 0 means every input produces the same output.
 3. Perturbational measurability (non-zero metric space): a pulse injected upstream produces a
    finite, non-zero evoked response at the last block (paired contrast, src/metrics/evoked.py).
Whether every logit is finite is reported as well ("not dead": no NaN or inf).

The thresholds that turn ratios into pass/fail are parameters, reported with the result;
the theory note does not fix them.
"""

from contextlib import AbstractContextManager
from typing import Callable, Dict, Sequence

import numpy as np
import torch

from src.coma.adapter import resolve_architecture
from src.metrics.evoked import Impulse, capture_block_outputs, paired_evoked_response

AFFERENCE_MIN_RATIO = 0.1          # lesioned / intact input dependence below this fails criterion 2
MEASURABILITY_MIN_RELATIVE = 1e-6  # evoked response / intact evoked response below this fails criterion 3


def weights_checksum(model) -> float:
    """Sum of |w| over all parameters, in float64; any in-place weight change moves it."""
    total = 0.0
    with torch.no_grad():
        for p in model.parameters():
            for chunk in p.detach().reshape(-1).split(1 << 22):   # chunks: a float64 copy of a 1.5B embedding OOMs
                total += float(chunk.double().abs().sum())
    return total


def _last_token_outputs(model, tokenizer, texts: Sequence[str]):
    device = next(model.parameters()).device
    states, probs, finite = [], [], True
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            logits = model(**ids).logits[0, -1].float()
        finite &= bool(torch.isfinite(logits).all())
        states.append(store[-1][-1])
        probs.append(torch.softmax(logits, -1).cpu().numpy().astype(np.float64))
    return np.stack(states), np.stack(probs), finite


def _mean_pairwise_cosine_distance(x: np.ndarray) -> float:
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    sim = x @ x.T
    iu = np.triu_indices(len(x), 1)
    return float(np.mean(1.0 - sim[iu]))


def _js(p: np.ndarray, q: np.ndarray) -> float:
    m = 0.5 * (p + q)

    def kl(a, b):
        mask = a > 0
        return float(np.sum(a[mask] * (np.log(a[mask]) - np.log(np.maximum(b[mask], 1e-300)))))
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def _mean_pairwise_js(probs: np.ndarray) -> float:
    n = len(probs)
    return float(np.mean([_js(probs[i], probs[j]) for i in range(n) for j in range(i + 1, n)]))


def input_dependence(model, tokenizer, texts: Sequence[str]) -> Dict[str, float]:
    states, probs, finite = _last_token_outputs(model, tokenizer, texts)
    return {"state_dispersion": _mean_pairwise_cosine_distance(states),
            "output_js": _mean_pairwise_js(probs) if finite else float("nan"), "finite": finite}


def _evoked_last_block(model, tokenizer, text: str, pulse_layer: int, amplitude: float) -> float:
    device = next(model.parameters()).device
    ids = tokenizer(text, return_tensors="pt").to(device)
    n_tok = ids["input_ids"].shape[1]
    response = paired_evoked_response(model, ids, Impulse(pulse_layer, max(1, n_tok // 3), amplitude, seed=7))
    return float(np.max(response[-1]))


def check_validity(model, tokenizer, texts: Sequence[str], lesion: Callable[[], AbstractContextManager],
                   intact_reference: Dict[str, object]) -> Dict[str, object]:
    """
    Runs the three criteria for the lesion produced by `lesion()` (a fresh context manager per call).
    `intact_reference` comes from `intact_validity_reference` on the same model and texts.
    """
    spec = resolve_architecture(model)
    probe = texts[0]
    device = next(model.parameters()).device
    probe_ids = tokenizer(probe, return_tensors="pt").to(device)
    with torch.no_grad():
        before = model(**probe_ids).logits.float()
    checksum_before = weights_checksum(model)

    with lesion():
        dep = input_dependence(model, tokenizer, texts)
        evoked = [_evoked_last_block(model, tokenizer, t, intact_reference["pulse_layer"],
                                     intact_reference["amplitudes"][i]) for i, t in enumerate(texts)]

    with torch.no_grad():
        after = model(**probe_ids).logits.float()
    max_diff = float((after - before).abs().max())
    weights_same = weights_checksum(model) == checksum_before

    ref = intact_reference["input_dependence"]
    disp_ratio = dep["state_dispersion"] / ref["state_dispersion"]
    js_ratio = dep["output_js"] / ref["output_js"] if np.isfinite(dep["output_js"]) else float("nan")
    evoked_rel = float(np.mean(evoked) / np.mean(intact_reference["evoked"]))
    afference_ok = bool(np.isfinite(js_ratio) and min(disp_ratio, js_ratio) >= AFFERENCE_MIN_RATIO)
    measurable_ok = bool(np.isfinite(evoked_rel) and evoked_rel >= MEASURABILITY_MIN_RELATIVE)
    reversible_ok = bool(weights_same and max_diff == 0.0)
    return {
        "reversibility": {"weights_unchanged": weights_same, "max_abs_logit_diff_after_removal": max_diff,
                          "pass": reversible_ok},
        "afference": {"state_dispersion_ratio": disp_ratio, "output_js_ratio": js_ratio,
                      "min_ratio_required": AFFERENCE_MIN_RATIO, "pass": afference_ok},
        "measurability": {"evoked_last_block_relative_to_intact": evoked_rel,
                          "min_relative_required": MEASURABILITY_MIN_RELATIVE, "pass": measurable_ok},
        "finite_outputs": dep["finite"],
        "valid_coma_spectrum": bool(reversible_ok and afference_ok and measurable_ok and dep["finite"]),
        "spec_layers": spec.n_layers,
    }


def intact_validity_reference(model, tokenizer, texts: Sequence[str], pulse_layer: int,
                              amplitude_scale: float = 2.5) -> Dict[str, object]:
    """Intact input dependence and evoked responses; pulse amplitude = scale x mean token norm at the pulse layer."""
    device = next(model.parameters()).device
    amplitudes = []
    for text in texts:
        ids = tokenizer(text, return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        amplitudes.append(amplitude_scale * float(np.linalg.norm(store[pulse_layer], axis=-1).mean()))
    evoked = [_evoked_last_block(model, tokenizer, t, pulse_layer, amplitudes[i]) for i, t in enumerate(texts)]
    return {"pulse_layer": pulse_layer, "amplitudes": amplitudes, "evoked": evoked,
            "input_dependence": input_dependence(model, tokenizer, texts)}
