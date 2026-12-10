"""
Experiment 17: Reproduction of PR #1 (paired perturbational responses) on GPT-2 and Qwen2.5-0.5B.

Protocol copied from experiment 04 (3 prompts x 10 damping levels x 3 seeds, damping on the
latter half of the blocks, pulse after block 3 at token max(3, T // 3), amplitude 2.5x the
mean intact norm at block 3). For every cell we measure:

  legacy_zero / legacy_pulse : experiment 04's own code (`measure_evoked_response`), i.e.
                               H(lesion, pulse) - H(intact)   [the contrast PR #1 flags]
  paired_zero / paired_pulse : H(lesion, pulse) - H(lesion, no pulse)   [src/metrics/evoked.py]

Paired pulse PCI is thresholded two ways: with the intact model's jitter noise (PR #1
convention, isolates the subtraction fix) and with jitter noise measured under the same
lesion (scale-matched). Raw (unclipped) PCI is stored to expose saturation above 1.

Usage: python experiments/17_paired_pci_reproduction.py [--models gpt2 Qwen/Qwen2.5-0.5B]
"""

import argparse
import importlib
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: E402

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.language import continuation_metrics  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.evoked import (  # noqa: E402
    Impulse,
    capture_block_outputs,
    jitter_noise_matrix,
    paired_evoked_response,
)
from src.metrics.pci import compute_casali_pci  # noqa: E402

exp04 = importlib.import_module("experiments.04_rigorous_comabench_suite")

PULSE_LAYER = 3
AMPLITUDE_FACTOR = 2.5
MODEL_DTYPES = {"gpt2": torch.float32, "EleutherAI/pythia-160m": torch.float32}


def intact_block3_norm(model, inputs) -> float:
    with capture_block_outputs(model) as store, torch.no_grad():
        model(**inputs)
    return float(np.linalg.norm(store[PULSE_LAYER], axis=-1).mean())


def pci_pair(evoked: np.ndarray, noise: np.ndarray):
    return (compute_casali_pci(evoked, baseline_noise=noise),
            compute_casali_pci(evoked, baseline_noise=noise, clip=False))


def run_cell(model, tokenizer, item, lesion_layers, alpha, seeds, intact_noise, amp, t_stim):
    inputs = tokenizer(item["prompt"], return_tensors="pt").to(next(model.parameters()).device)
    legacy_noise, _ = exp04.extract_empirical_baseline_noise(model, inputs)
    with torch.no_grad():
        intact_out = model(**inputs, output_hidden_states=True)
    legacy_base = np.array([h.squeeze(0).float().cpu().numpy() for h in intact_out.hidden_states[1:]],
                           dtype=np.float32)
    rows = []
    with induce_coma(model, lesion_layers, kind="residual", alpha=alpha):
        state_noise = jitter_noise_matrix(model, inputs)
        lang = continuation_metrics(model, tokenizer, item["prompt"], item["continuation"])
        for seed in seeds:
            leg_zero, _ = exp04.measure_evoked_response(model, inputs, legacy_base, PULSE_LAYER, t_stim, 0.0, seed)
            leg_pulse, _ = exp04.measure_evoked_response(model, inputs, legacy_base, PULSE_LAYER, t_stim, amp, seed)
            par_zero = paired_evoked_response(model, inputs, Impulse(PULSE_LAYER, t_stim, 0.0, seed), rng_seed=seed)
            par_pulse = paired_evoked_response(model, inputs, Impulse(PULSE_LAYER, t_stim, amp, seed), rng_seed=seed)
            rows.append({
                "seed": seed,
                "legacy_zero_max_response": float(leg_zero.max()),
                "legacy_zero_pci": compute_casali_pci(leg_zero, baseline_noise=legacy_noise),
                "legacy_pulse_pci": compute_casali_pci(leg_pulse, baseline_noise=legacy_noise),
                "paired_zero_max_response": float(par_zero.max()),
                "paired_zero_pci": compute_casali_pci(par_zero, baseline_noise=intact_noise),
                "paired_pulse_pci_intact_threshold": pci_pair(par_pulse, intact_noise),
                "paired_pulse_pci_state_threshold": pci_pair(par_pulse, state_noise),
                "paired_pulse_total_response": float(par_pulse.sum()),
            })
    return {"alpha": alpha, "prompt_id": item["id"], "language": lang, "seeds": rows}


def summarize(cells):
    by_alpha = {}
    for cell in cells:
        by_alpha.setdefault(cell["alpha"], []).append(cell)
    summary = []
    for alpha, group in by_alpha.items():
        seeds = [r for c in group for r in c["seeds"]]
        def mean(key, idx=None):
            vals = [r[key] if idx is None else r[key][idx] for r in seeds]
            return float(np.mean(vals))
        summary.append({
            "alpha": alpha,
            "n_measurements": len(seeds),
            "legacy_zero_pci_mean": mean("legacy_zero_pci"),
            "legacy_zero_nonzero_fraction": float(np.mean([r["legacy_zero_max_response"] > 0 for r in seeds])),
            "legacy_pulse_pci_mean": mean("legacy_pulse_pci"),
            "paired_zero_max_response": float(max(r["paired_zero_max_response"] for r in seeds)),
            "paired_zero_pci_mean": mean("paired_zero_pci"),
            "paired_pulse_pci_intact_threshold_mean": mean("paired_pulse_pci_intact_threshold", 0),
            "paired_pulse_pci_intact_threshold_raw_mean": mean("paired_pulse_pci_intact_threshold", 1),
            "paired_pulse_pci_state_threshold_mean": mean("paired_pulse_pci_state_threshold", 0),
            "paired_pulse_pci_state_threshold_raw_mean": mean("paired_pulse_pci_state_threshold", 1),
            "nll_mean": float(np.mean([c["language"]["nll"] for c in group])),
            "top1_mean": float(np.mean([c["language"]["top1"] for c in group])),
        })
    return summary


def run_model(model_id: str):
    dtype = MODEL_DTYPES.get(model_id, torch.float16)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cpu":
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    spec = resolve_architecture(model)
    lesion_layers = list(range(spec.n_layers // 2, spec.n_layers))
    cells = []
    for item in exp04.PROMPT_BATTERY:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        t_stim = max(3, inputs.input_ids.shape[1] // 3)
        amp = AMPLITUDE_FACTOR * intact_block3_norm(model, inputs)
        intact_noise = jitter_noise_matrix(model, inputs)
        for alpha in exp04.ALPHA_SWEEP:
            cells.append(run_cell(model, tokenizer, item, lesion_layers, alpha, exp04.SEEDS,
                                  intact_noise, amp, t_stim))
    info = {"model_id": model_id, "dtype": str(dtype), "device": device, "n_layers": spec.n_layers,
            "lesion_layers": lesion_layers}
    del model
    torch.cuda.empty_cache()
    return {"model": info, "summary": summarize(cells), "cells": cells}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B"])
    args = parser.parse_args()
    record = new_run("EXP-17 paired PCI reproduction of PR #1", __file__, {
        "models": args.models, "prompts": [p["id"] for p in exp04.PROMPT_BATTERY],
        "alphas": exp04.ALPHA_SWEEP, "seeds": exp04.SEEDS, "pulse_layer": PULSE_LAYER,
        "amplitude_factor": AMPLITUDE_FACTOR, "lesion": "residual damping, latter half of blocks",
        "jitter_rel": 0.01, "significance_percentile": 99.0,
    })
    t0 = time.time()
    for model_id in args.models:
        print(f"[EXP-17] {model_id}", flush=True)
        record["results"][model_id] = run_model(model_id)
        for row in record["results"][model_id]["summary"]:
            print(f"  a={row['alpha']:<4} legacy0={row['legacy_zero_pci_mean']:.3f} "
                  f"paired0={row['paired_zero_pci_mean']:.3f} (max|r|={row['paired_zero_max_response']:.2e}) "
                  f"pulse_intactθ={row['paired_pulse_pci_intact_threshold_mean']:.3f} "
                  f"pulse_stateθ={row['paired_pulse_pci_state_threshold_mean']:.3f} "
                  f"raw={row['paired_pulse_pci_state_threshold_raw_mean']:.3f} NLL={row['nll_mean']:.2f}",
                  flush=True)
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp17_paired_pci"))


if __name__ == "__main__":
    main()
