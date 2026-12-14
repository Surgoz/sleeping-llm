"""
Experiment 21: do the metrics discriminate lesioned from intact models?

Per model and condition (intact; residual damping 0.70 / 0.30 / 0.05; direction scramble
0.05; relative noise 1.0; half of the attention heads ablated -- all on the latter half of
the blocks), measures:

Behaviour (same seeded items in every condition):
  LAMBADA (300), HellaSwag (300), ARC-Easy (300), WikiText-2 perplexity (32 x 256 tokens).
Latent dynamics on the 20-prompt battery of experiment 10 (prompt + continuation):
  - Phi_WMS (src/metrics/integration.py) on the top-6 intact PCs of three layers:
    n/4 (upstream of the lesion, control), 3n/4 and n-1; 95% CI by bootstrap over prompts.
  - susceptibility chi of the fraction of units with |z| > 2 (z from intact per-unit stats).
Perturbation (paired evoked responses, src/metrics/evoked.py), pulse after block n/4:
  - PCI per prompt (pulse at token max(3, T // 3)),
  - downstream branching ratio sigma,
  - avalanche sizes along depth, one pulse at every other token, and a power-law fit.
Discrimination: AUC of each per-prompt metric, intact vs every lesion (0.5 = no separation).

Usage: python experiments/21_metrics_benchmarks_phi_criticality.py --model gpt2
"""

import argparse
import importlib
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.language import bootstrap_ci  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.benchmarks import load_benchmarks, run_benchmarks  # noqa: E402
from src.metrics.criticality import (  # noqa: E402
    avalanche_sizes,
    compute_layer_branching_ratios,
    compute_susceptibility,
    discrimination_auc,
    fit_avalanche_power_law,
)
from src.metrics.evoked import Impulse, capture_block_outputs, jitter_noise_matrix, paired_evoked_responses  # noqa: E402
from src.metrics.integration import PCAProjector, phi_wms  # noqa: E402
from src.metrics.pci import binarize_spatiotemporal_response, compute_casali_pci  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
BATTERY = exp10.SEEN_BATTERY + exp10.UNSEEN_OOD_BATTERY
HEAD_SEED = 1234
N_ITEMS, ITEM_SEED, PCA_K = 300, 0, 6
CONDITIONS = [("intact", None, None), ("residual_a0.70", "residual", 0.70), ("residual_a0.30", "residual", 0.30),
              ("residual_a0.05", "residual", 0.05), ("scramble_a0.05", "scramble", 0.05),
              ("noise_s1.0", "noise", 1.0), ("heads_half_ablated", "heads", 0.0)]


def capture_all(model, tokenizer, text):
    ids = tokenizer(text, return_tensors="pt").to(next(model.parameters()).device)
    with capture_block_outputs(model) as store, torch.no_grad():
        model(**ids)
    return ids, list(store)


def latent_metrics(model, tokenizer, spec, intact_ref):
    """intact_ref: per-layer PCA projectors, unit stats, and per-prompt jitter noise (intact)."""
    phi_layers = intact_ref["phi_layers"]
    per_layer_traj = {l: [] for l in phi_layers}
    chis, pcis, sigmas, aval = [], [], [], []
    pulse_layer = intact_ref["pulse_layer"]
    for p_idx, item in enumerate(BATTERY):
        ids, states = capture_all(model, tokenizer, item["prompt"] + item["continuation"])
        for l in phi_layers:
            per_layer_traj[l].append(intact_ref["projectors"][l](states[l][1:]))
        mu, sd = intact_ref["unit_stats"]
        z = (states[intact_ref["chi_layer"]][1:] - mu) / sd
        active = (np.abs(z) > 2.0).mean(axis=1)
        chis.append(compute_susceptibility(active, z.shape[1]))
        noise = intact_ref["noise"][p_idx]
        n_tok = ids["input_ids"].shape[1]
        amp = intact_ref["amplitudes"][p_idx]
        t_pci = min(n_tok - 1, max(3, n_tok // 3) | 1)   # odd token nearest T // 3 (pulses use odd tokens)
        pulse_tokens = list(range(1, n_tok, 2))
        responses = paired_evoked_responses(model, ids, [Impulse(pulse_layer, t, amp, seed=42 + t) for t in pulse_tokens])
        for t, evoked in zip(pulse_tokens, responses):
            raster, _ = binarize_spatiotemporal_response(evoked, noise, 99.0)
            sizes = avalanche_sizes(raster[pulse_layer:], axis=0)
            aval.extend(sizes.tolist())
            if t == t_pci:
                pcis.append(compute_casali_pci(evoked, baseline_noise=noise))
                norms = np.linalg.norm(evoked[pulse_layer:], axis=1)
                sigmas.append(float(np.mean(compute_layer_branching_ratios(norms))))
    phi = {}
    for l in phi_layers:
        res = phi_wms(per_layer_traj[l])
        rng = np.random.default_rng(0)
        boots = [phi_wms([per_layer_traj[l][i] for i in rng.integers(0, len(BATTERY), len(BATTERY))])["phi_wms"]
                 for _ in range(200)]
        res["ci95_bootstrap_prompts"] = [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))]
        phi[l] = res
    return {"phi_wms": phi, "susceptibility_per_prompt": chis, "pci_per_prompt": pcis,
            "branching_sigma_per_prompt": sigmas, "avalanche_fit": fit_avalanche_power_law(np.array(aval)),
            "avalanche_sizes": aval}


def intact_reference(model, tokenizer, spec):
    phi_layers = sorted({spec.n_layers // 4, (3 * spec.n_layers) // 4, spec.n_layers - 1})
    pulse_layer = spec.n_layers // 4
    states_by_layer = {l: [] for l in phi_layers}
    noises, amps = [], []
    for item in BATTERY:
        ids, states = capture_all(model, tokenizer, item["prompt"] + item["continuation"])
        for l in phi_layers:
            states_by_layer[l].append(states[l][1:])
        noises.append(jitter_noise_matrix(model, ids))
        amps.append(2.5 * float(np.linalg.norm(states[pulse_layer], axis=-1).mean()))
    chi_layer = (3 * spec.n_layers) // 4
    pooled = np.concatenate(states_by_layer[chi_layer])
    return {"phi_layers": phi_layers, "pulse_layer": pulse_layer, "chi_layer": chi_layer,
            "projectors": {l: PCAProjector(np.concatenate(v), k=PCA_K) for l, v in states_by_layer.items()},
            "unit_stats": (pooled.mean(0), pooled.std(0) + 1e-6), "noise": noises, "amplitudes": amps}


def condition_context(model, spec, kind, alpha):
    if kind is None:
        return torch.no_grad()
    heads = None
    if kind == "heads":
        heads = sorted(np.random.default_rng(HEAD_SEED).choice(spec.n_heads, spec.n_heads // 2, replace=False).tolist())
    return induce_coma(model, range(spec.n_layers // 2, spec.n_layers), kind=kind, alpha=alpha, heads=heads)


def discrimination(results):
    keys = ["pci_per_prompt", "susceptibility_per_prompt", "branching_sigma_per_prompt"]
    ref = results["intact"]["latent"]
    out = {}
    for name, res in results.items():
        if name == "intact":
            continue
        out[name] = {k: discrimination_auc(np.array(ref[k]), np.array(res["latent"][k])) for k in keys}
        out[name]["avalanche_size"] = discrimination_auc(np.array(ref["avalanche_sizes"]),
                                                         np.array(res["latent"]["avalanche_sizes"]))
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="bfloat16 avoids the fp16 overflow of the noise lesion and is faster on the GTX 1650")
    parser.add_argument("--n-items", type=int, default=N_ITEMS, help="items per benchmark (smoke tests only)")
    parser.add_argument("--no-save", action="store_true", help="smoke test: do not write a results file")
    parser.add_argument("--conditions", nargs="+", default=None,
                        help="subset of condition names (e.g. intact noise_s1.0 for an fp32 rerun of an fp16 overflow); "
                             "'intact' latent metrics are always computed because the reference and AUCs need them; "
                             "intact benchmarks only run if 'intact' is listed")
    args = parser.parse_args()
    known = [c[0] for c in CONDITIONS]
    if args.conditions:
        unknown = sorted(set(args.conditions) - set(known))
        if unknown:
            parser.error(f"unknown conditions {unknown}; choose from {known}")
    selected = [c for c in CONDITIONS if not args.conditions or c[0] in args.conditions or c[0] == "intact"]
    t0 = time.time()
    data = load_benchmarks(args.n_items, ITEM_SEED, n_wikitext_windows=32 if args.n_items >= N_ITEMS else 2)
    model, tokenizer, info = load_model(args.model, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
    spec = resolve_architecture(model)
    record = new_run("EXP-21 behavioural benchmarks, Phi_WMS and criticality discrimination", __file__, {
        "model_id": args.model, "load": info.__dict__, "conditions": selected, "n_items_per_benchmark": args.n_items,
        "item_seed": ITEM_SEED, "pca_k": PCA_K, "head_seed": HEAD_SEED,
        "mc_scoring": "batched right-padded continuations, logits only at continuation positions (logits_to_keep; src/metrics/benchmarks.py::batched_continuation_logprobs)",
        "lesion_layers": list(range(spec.n_layers // 2, spec.n_layers)),
    })
    ref = intact_reference(model, tokenizer, spec)
    record["config"].update({"phi_layers": ref["phi_layers"], "pulse_layer": ref["pulse_layer"],
                             "susceptibility_layer": ref["chi_layer"]})
    results = {}
    for name, kind, alpha in selected:
        # In a subset run the intact condition is only the latent reference; its benchmarks are skipped
        # unless requested, so a one-lesion job costs one benchmark pass, not two.
        skip_bench = bool(args.conditions) and name == "intact" and "intact" not in args.conditions
        with condition_context(model, spec, kind, alpha):
            bench = None if skip_bench else run_benchmarks(model, tokenizer, data)
            latent = latent_metrics(model, tokenizer, spec, ref)
        results[name] = {"benchmarks": bench, "latent": latent}
        phis = {l: round(v["phi_wms"], 3) for l, v in latent["phi_wms"].items()}
        btxt = "benchmarks skipped (latent reference only)" if bench is None else (
            f"LAMBADA={bench['lambada']['accuracy']:.3f} HS={bench['hellaswag']['accuracy_norm']:.3f} "
            f"ARC={bench['arc_easy']['accuracy_norm']:.3f} PPL={bench['wikitext']['perplexity']:.1f}")
        print(f"{args.model} {name:<20} {btxt} Phi={phis} chi={np.mean(latent['susceptibility_per_prompt']):.2f} "
              f"PCI={np.mean(latent['pci_per_prompt']):.3f} sigma={np.mean(latent['branching_sigma_per_prompt']):.2f} "
              f"tau={latent['avalanche_fit']['tau']:.2f}", flush=True)
    record["results"] = {"conditions": results, "auc_vs_intact": discrimination(results)}
    record["duration_seconds"] = round(time.time() - t0, 1)
    if not args.no_save:
        print("saved", save_run(record, f"exp21_metrics_{args.model.replace('/', '__')}"))
    del model
    free_memory()


if __name__ == "__main__":
    main()
