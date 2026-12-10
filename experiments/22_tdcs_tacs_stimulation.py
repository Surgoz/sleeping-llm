"""
Experiment 22: tDCS / tACS analogues as residual-stream stimulation of lesioned models (pillar 5).

Conditions (latter half of blocks): intact, residual damping 0.30, direction scramble 0.05,
half of the attention heads ablated. Stimulation (src/coma/stimulation.py) at the first
lesioned block ("single site") or at every lesioned block ("distributed"), along
  - random unit directions (seeds 0, 1, 2)
  - the intact-minus-lesioned mean direction at that block ("informed", fitted on TRAIN)
with tDCS amplitudes {0.05, 0.2, 0.5} x polarity {+1, -1} and tACS amplitudes {0.05, 0.2, 0.5}
x frequency {1/2, 1/4, 1/8 cycles per token}. Amplitude is relative to the mean token norm.

The full grid is scored on TRAIN (experiment 10 SEEN battery); for each (protocol,
direction family, site) the best TRAIN setting is evaluated once on TEST (UNSEEN_OOD).
Sham = no stimulation. This is a computational analogy, not a model of current flow.

Usage: python experiments/22_tdcs_tacs_stimulation.py [--models gpt2 Qwen/Qwen2.5-0.5B]
"""

import argparse
import importlib
import itertools
import os
import sys
import time
from contextlib import ExitStack

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.awakening.steering_methods import mean_block_outputs  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.coma.stimulation import TACSHook, TDCSHook, random_direction  # noqa: E402
from src.comabench.language import battery_metrics  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
TRAIN, TEST = exp10.SEEN_BATTERY, exp10.UNSEEN_OOD_BATTERY
HEAD_SEED = 1234
CONDITIONS = [("intact", None, None), ("residual_a0.30", "residual", 0.30),
              ("scramble_a0.05", "scramble", 0.05), ("heads_half_ablated", "heads", 0.0)]
AMPLITUDES = [0.05, 0.2, 0.5]
POLARITIES = [1, -1]
FREQUENCIES = [0.5, 0.25, 0.125]
RANDOM_SEEDS = [0, 1, 2]


def lesion(model, spec, kind, alpha):
    if kind is None:
        return ExitStack()
    heads = None
    if kind == "heads":
        heads = sorted(np.random.default_rng(HEAD_SEED).choice(spec.n_heads, spec.n_heads // 2, replace=False).tolist())
    return induce_coma(model, range(spec.n_layers // 2, spec.n_layers), kind=kind, alpha=alpha, heads=heads)


def protocols():
    for amp, pol in itertools.product(AMPLITUDES, POLARITIES):
        yield {"protocol": "tDCS", "amplitude": amp, "polarity": pol}
    for amp, f in itertools.product(AMPLITUDES, FREQUENCIES):
        yield {"protocol": "tACS", "amplitude": amp, "cycles_per_token": f}


def make_hook(p, direction):
    if p["protocol"] == "tDCS":
        return TDCSHook(direction, p["amplitude"], p["polarity"])
    return TACSHook(direction, p["amplitude"], p["cycles_per_token"])


def score(model, tokenizer, battery, layers, p, directions):
    hooks = []
    try:
        for l in layers:
            h = make_hook(p, directions[l])
            h.register(resolve_architecture(model).blocks[l])
            hooks.append(h)
        res = battery_metrics(model, tokenizer, battery)
    finally:
        for h in hooks:
            h.remove()
    return {k: res[k] for k in ("nll_mean", "nll_ci95", "top1_mean", "top1_ci95", "top5_mean")}


def run_model(model_id, prefer="auto", gpu_dtype="float16"):
    model, tokenizer, info = load_model(model_id, prefer=prefer, gpu_dtype=gpu_dtype)
    spec = resolve_architecture(model)
    lesion_layers = list(range(spec.n_layers // 2, spec.n_layers))
    sites = {"single_site": [lesion_layers[0]], "distributed": lesion_layers}
    train_texts = [i["prompt"] + i["continuation"] for i in TRAIN]
    intact_means = mean_block_outputs(model, tokenizer, train_texts, lesion_layers)
    out = {"load": info.__dict__, "conditions": {}}
    for name, kind, alpha in CONDITIONS:
        with lesion(model, spec, kind, alpha):
            sham_train = battery_metrics(model, tokenizer, TRAIN)["nll_mean"]
            sham_test = score(model, tokenizer, TEST, [], {"protocol": "tDCS", "amplitude": 0, "polarity": 1}, {})
            les_means = mean_block_outputs(model, tokenizer, train_texts, lesion_layers)
            families = {f"random_seed{s}": {l: random_direction(spec.d_model, s * 1000 + l) for l in lesion_layers}
                        for s in RANDOM_SEEDS}
            informed = {l: intact_means[l] - les_means[l] for l in lesion_layers}
            if all(np.linalg.norm(v) > 1e-6 for v in informed.values()):
                families["informed_intact_minus_lesioned"] = informed
            grid, best_test = [], {}
            for (fam, dirs), (site, layers) in itertools.product(families.items(), sites.items()):
                for p in protocols():
                    tr = score(model, tokenizer, TRAIN, layers, p, dirs)
                    grid.append({"direction": fam, "site": site, **p, "train_nll": tr["nll_mean"],
                                 "train_top1": tr["top1_mean"]})
            for proto in ("tDCS", "tACS"):
                for fam_group in ("random", "informed"):
                    for site in sites:
                        cands = [g for g in grid if g["protocol"] == proto and g["site"] == site
                                 and g["direction"].startswith(fam_group)]
                        if not cands:
                            continue
                        best = min(cands, key=lambda g: g["train_nll"])
                        p = {k: best[k] for k in ("protocol", "amplitude", "polarity", "cycles_per_token") if k in best}
                        test = score(model, tokenizer, TEST, sites[site], p, families[best["direction"]])
                        best_test[f"{proto}_{fam_group}_{site}"] = {"chosen": best, "test": test}
        out["conditions"][name] = {"sham_train_nll": sham_train, "sham_test": sham_test,
                                   "train_grid": grid, "best_on_train_evaluated_on_test": best_test}
        line = " ".join(f"{k}={v['test']['nll_mean']:.2f}/{v['test']['top1_mean']*100:.0f}%" for k, v in best_test.items())
        print(f"{model_id} {name:<20} sham={sham_test['nll_mean']:.2f}/{sham_test['top1_mean']*100:.0f}% | {line}",
              flush=True)
    del model
    free_memory()
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B"])
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="GPU dtype; bfloat16 avoids fp16 overflow and is faster on the GTX 1650")
    args = parser.parse_args()
    record = new_run("EXP-22 tDCS/tACS analogues on lesioned models", __file__, {
        "models": args.models, "conditions": CONDITIONS, "amplitudes_rel_token_norm": AMPLITUDES,
        "polarities": POLARITIES, "tacs_cycles_per_token": FREQUENCIES, "random_seeds": RANDOM_SEEDS,
        "head_seed": HEAD_SEED, "selection": "best TRAIN NLL per (protocol, direction family, site), evaluated once on TEST",
    })
    t0 = time.time()
    for model_id in args.models:
        record["results"][model_id] = run_model(model_id, args.prefer, args.gpu_dtype)
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp22_stimulation"))


if __name__ == "__main__":
    main()
