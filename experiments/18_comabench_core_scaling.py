"""
Experiment 18: model-agnostic ComaBench core, used for scaling (any HF causal LM).

For one model, lesions the latter half of the decoder blocks with several lesion kinds and
measures, with and without the autonomous homeostatic regulator of experiment 10:
  - teacher-forced NLL / top-1 / top-5 on the 20-prompt battery of experiment 10 (bootstrap CI)
  - paired PCI (src/metrics/evoked.py, PR #1 correction) on the 3 prompts of experiment 04
  - a greedy sample

Lesion kinds (src/coma/hooks.py): residual damping (alpha 0.7 / 0.3 / 0.05), norm-preserving
direction scramble, relative noise, and ablation of half of the attention heads. The
regulator question is whether recovery survives lesions that are NOT a pure rescaling.

Usage:
  python experiments/18_comabench_core_scaling.py --model Qwen/Qwen2.5-1.5B
  python experiments/18_comabench_core_scaling.py --model Qwen/Qwen2.5-3B --prefer cpu
"""

import argparse
import importlib
import os
import sys
import time
from contextlib import ExitStack, contextmanager

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.awakening.homeostasis import AutonomousHomeostaticHook, attach_upstream_growth_estimator  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.language import battery_metrics, greedy_sample  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.evoked import Impulse, capture_block_outputs, jitter_noise_matrix, paired_evoked_response  # noqa: E402
from src.metrics.pci import compute_casali_pci  # noqa: E402

exp04 = importlib.import_module("experiments.04_rigorous_comabench_suite")
exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")

BATTERY = exp10.SEEN_BATTERY + exp10.UNSEEN_OOD_BATTERY
PCI_PROMPTS = exp04.PROMPT_BATTERY
SAMPLE_PROMPT = BATTERY[0]["prompt"]
HEAD_SEED = 1234
LESIONS = [
    ("intact", None, None),
    ("residual_a0.70", "residual", 0.70),
    ("residual_a0.30", "residual", 0.30),
    ("residual_a0.05", "residual", 0.05),
    ("scramble_a0.05", "scramble", 0.05),
    ("noise_s1.0", "noise", 1.0),
    ("heads_half_ablated", "heads", 0.0),
]


def half_heads(n_heads: int):
    rng = np.random.default_rng(HEAD_SEED)
    return sorted(rng.choice(n_heads, size=n_heads // 2, replace=False).tolist())


@contextmanager
def condition(model, spec, kind, alpha, regulate: bool):
    """Lesion (optional) + autonomous regulator (optional); regulator registered after the lesion."""
    lesion_layers = list(range(spec.n_layers // 2, spec.n_layers))
    with ExitStack() as stack:
        if kind is not None:
            heads = half_heads(spec.n_heads) if kind == "heads" else None
            stack.enter_context(induce_coma(model, lesion_layers, kind=kind, alpha=alpha, heads=heads))
        if regulate:
            obs_start, obs_end = spec.n_layers // 4, spec.n_layers // 2
            tracker, handles = attach_upstream_growth_estimator(spec.blocks, obs_start, obs_end, sharpening=1.05)
            regs = [AutonomousHomeostaticHook(i, spec.n_layers, tracker) for i in lesion_layers]
            for reg, i in zip(regs, lesion_layers):
                reg.register(spec.blocks[i])
            stack.callback(lambda: [h.remove() for h in handles])
            stack.callback(lambda: [r.remove() for r in regs])
        yield lesion_layers


def pci_inputs(model, tokenizer, spec):
    """Per prompt: inputs, pulse spec and intact-model jitter threshold (computed with no hooks)."""
    device = next(model.parameters()).device
    pulse_layer = max(1, spec.n_layers // 4)
    prepared = []
    for item in PCI_PROMPTS:
        inputs = tokenizer(item["prompt"], return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**inputs)
        amp = 2.5 * float(np.linalg.norm(store[pulse_layer], axis=-1).mean())
        t_stim = max(3, inputs["input_ids"].shape[1] // 3)
        prepared.append((inputs, Impulse(pulse_layer, t_stim, amp, seed=42), jitter_noise_matrix(model, inputs)))
    return prepared


def measure(model, tokenizer, prepared):
    lang = battery_metrics(model, tokenizer, BATTERY)
    pcis, raws, totals = [], [], []
    for inputs, impulse, noise in prepared:
        evoked = paired_evoked_response(model, inputs, impulse, rng_seed=0)
        pcis.append(compute_casali_pci(evoked, baseline_noise=noise))
        raws.append(compute_casali_pci(evoked, baseline_noise=noise, clip=False))
        totals.append(float(evoked.sum()))
    return {
        "nll_mean": lang["nll_mean"], "nll_ci95": lang["nll_ci95"],
        "top1_mean": lang["top1_mean"], "top1_ci95": lang["top1_ci95"],
        "top5_mean": lang["top5_mean"],
        "per_item_nll": [r["nll"] for r in lang["per_item"]],
        "paired_pci_mean": float(np.mean(pcis)), "paired_pci_per_prompt": pcis,
        "paired_pci_raw_per_prompt": raws, "evoked_total_per_prompt": totals,
        "greedy_sample": greedy_sample(model, tokenizer, SAMPLE_PROMPT, max_new_tokens=20),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="GPU dtype; bfloat16 avoids fp16 overflow and is faster on the GTX 1650")
    args = parser.parse_args()

    t0 = time.time()
    model, tokenizer, info = load_model(args.model, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
    spec = resolve_architecture(model)
    record = new_run("EXP-18 ComaBench core (lesion kinds x autonomous regulator)", __file__, {
        "model_id": args.model, "load": info.__dict__, "n_layers": spec.n_layers,
        "lesion_layers": list(range(spec.n_layers // 2, spec.n_layers)),
        "lesions": LESIONS, "ablated_heads": half_heads(spec.n_heads), "head_seed": HEAD_SEED,
        "regulator": "AutonomousHomeostaticHook, upstream estimator on [n/4, n/2), sharpening 1.05",
        "battery": "experiment 10 SEEN + UNSEEN_OOD (20 prompts)",
        "pci": "paired evoked response, pulse after block n//4, amplitude 2.5x intact norm, "
               "intact-model jitter threshold (p99), impulse seed 42",
    })
    prepared = pci_inputs(model, tokenizer, spec)
    for name, kind, alpha in LESIONS:
        for regulate in (False, True):
            key = f"{name}{'+regulator' if regulate else ''}"
            with condition(model, spec, kind, alpha, regulate):
                res = measure(model, tokenizer, prepared)
            record["results"][key] = res
            print(f"  {key:<34} NLL={res['nll_mean']:6.2f} top1={res['top1_mean']*100:5.1f}% "
                  f"PCI={res['paired_pci_mean']:.3f} | {res['greedy_sample'][:40]!r}", flush=True)
    record["duration_seconds"] = round(time.time() - t0, 1)
    safe = args.model.replace("/", "__")
    print("saved", save_run(record, f"exp18_core_{safe}"))
    del model
    free_memory()


if __name__ == "__main__":
    main()
