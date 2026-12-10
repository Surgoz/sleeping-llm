"""
Experiment 25: the awakening scorecard of the foundational whitepaper (section 5) applied to every
awakening intervention of pillars 3, 4 and 5, on lesions from pillar 1.

Lesions (latter half of the blocks): residual 0.30, direction scramble 0.05, half of the heads
ablated (as experiments 18-23), and two stress conditions of experiment 24 fixed in advance:
a-thalamic gain 4 and diffuse axonal shear 0.5.

Interventions, each registered after the lesion:
  sham        : none
  regulator   : the autonomous homeostatic regulator of experiments 10/18
  resonance   : stochastic noise at the lesioned blocks (pillar 3, whitepaper 4.2), amplitude x
                frequency grid, PRNG source (src/awakening/resonance.py)
  recurrence  : deep-to-shallow feedback, block n-1 -> block n/4 (pillar 3, whitepaper 4.4),
                strength x number of passes (src/awakening/recurrence.py)
  steering    : intact-minus-lesioned diff-in-means at every lesioned block (pillar 4), coefficient grid
  tfus        : focal pulsed stimulation along the diff-in-means direction at block 3n/4 (pillar 5)
Every grid is scored on TRAIN (experiment 10 SEEN battery, NLL); the best setting is evaluated
once on TEST.

Scorecard on TEST (whitepaper section 5):
  1. PCI restoration: paired PCI per prompt (pulse after block n/4, token T//3, intact jitter
     threshold), and its difference from intact;
  2. global attention ignition: head-write participation (src/metrics/ignition.py);
  3. task recovery: UNSEEN_OOD battery NLL / top-1, ARC-Challenge, MMLU (zero-shot), GSM8K (4-shot)
     (src/metrics/reasoning.py); plus Phi_WMS at block 3n/4 (pillar 2). GSM8K is not run for the
     recurrence intervention (no KV cache possible; hours per condition on this GPU).
For the chosen resonance setting the PRNG source is also compared with an OS-entropy source
(LavaRand test, brain/theories/chaotic_entropy_and_lavarand.md) on the TEST battery, 5 runs each.

Usage: python experiments/25_awakening_scorecard.py --model Qwen/Qwen2.5-0.5B --lesions intact residual_a0.30
"""

import argparse
import importlib
import itertools
import os
import sys
import time
from contextlib import ExitStack, contextmanager

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.awakening.homeostasis import AutonomousHomeostaticHook, attach_upstream_growth_estimator  # noqa: E402
from src.awakening.recurrence import recurrent_feedback  # noqa: E402
from src.awakening.resonance import StochasticResonanceHook  # noqa: E402
from src.awakening.steering_methods import AdditiveSteeringHook, diff_in_means, mean_block_outputs  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.coma.stimulation import TFUSHook  # noqa: E402
from src.coma.stress import induce_stress  # noqa: E402
from src.comabench.language import battery_metrics  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.evoked import Impulse, capture_block_outputs, jitter_noise_matrix, paired_evoked_response  # noqa: E402
from src.metrics.ignition import attention_ignition  # noqa: E402
from src.metrics.integration import PCAProjector, phi_wms  # noqa: E402
from src.metrics.pci import compute_casali_pci  # noqa: E402
from src.metrics.reasoning import load_reasoning, run_reasoning  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
TRAIN, TEST = exp10.SEEN_BATTERY, exp10.UNSEEN_OOD_BATTERY
HEAD_SEED = 1234
LESIONS = {
    "intact": None,
    "residual_a0.30": ("coma", "residual", 0.30),
    "scramble_a0.05": ("coma", "scramble", 0.05),
    "heads_half_ablated": ("coma", "heads", 0.0),
    "athalamic_g4": ("stress", "athalamic", 4.0),
    "axonal_p0.5": ("stress", "axonal", 0.5),
}
INTERVENTIONS = ("sham", "regulator", "resonance", "recurrence", "steering", "tfus")
GRIDS = {
    "resonance": [{"amplitude": a, "every_k": k} for a, k in itertools.product((0.05, 0.1, 0.3, 1.0), (1, 4))],
    "recurrence": [{"beta": b, "passes": p} for b, p in itertools.product((0.1, 0.3, 1.0), (1, 2))],
    "steering": [{"coeff": c} for c in (0.5, 1.0, 2.0, 4.0)],
    "tfus": [{"amplitude": a, "k_focal": k} for a, k in itertools.product((0.2, 0.5), (16, 64))],
}
LAVARAND_RUNS = 5
PCA_K = 6


def texts(battery):
    return [it["prompt"] + it["continuation"] for it in battery]


def half_heads(n_heads):
    return sorted(np.random.default_rng(HEAD_SEED).choice(n_heads, n_heads // 2, replace=False).tolist())


@contextmanager
def lesion_context(model, spec, name):
    layers = list(range(spec.n_layers // 2, spec.n_layers))
    entry = LESIONS[name]
    if entry is None:
        yield layers
        return
    family, kind, level = entry
    if family == "coma":
        heads = half_heads(spec.n_heads) if kind == "heads" else None
        with induce_coma(model, layers, kind=kind, alpha=level, heads=heads):
            yield layers
    else:
        with induce_stress(model, layers, kind, level):
            yield layers


@contextmanager
def intervention_context(model, spec, name, setting, vectors):
    """Registers the intervention's hooks (after the lesion's) and always removes them."""
    layers = list(range(spec.n_layers // 2, spec.n_layers))
    with ExitStack() as stack:
        hooks = []
        if name == "regulator":
            tracker, handles = attach_upstream_growth_estimator(spec.blocks, spec.n_layers // 4, spec.n_layers // 2,
                                                                sharpening=1.05)
            stack.callback(lambda: [h.remove() for h in handles])
            for i in layers:
                hooks.append((AutonomousHomeostaticHook(i, spec.n_layers, tracker), spec.blocks[i]))
        elif name == "resonance":
            for i in layers:
                hooks.append((StochasticResonanceHook(setting["amplitude"], setting["every_k"],
                                                      setting.get("source", "prng"), seed=setting.get("seed", 0) + 1000 * i),
                              spec.blocks[i]))
        elif name == "recurrence":
            stack.enter_context(recurrent_feedback(model, spec.n_layers - 1, spec.n_layers // 4,
                                                   setting["beta"], setting["passes"]))
        elif name == "steering":
            for i in layers:
                hooks.append((AdditiveSteeringHook(vectors[i], setting["coeff"]), spec.blocks[i]))
        elif name == "tfus":
            site = (3 * spec.n_layers) // 4
            hooks.append((TFUSHook(vectors[site], setting["amplitude"], setting["k_focal"]), spec.blocks[site]))
        elif name != "sham":
            raise ValueError(name)
        for hook, module in hooks:
            hook.register(module)
            stack.callback(hook.remove)
        yield [h for h, _ in hooks]


def latent_reference(model, tokenizer, spec):
    device = next(model.parameters()).device
    phi_layer, pulse_layer = (3 * spec.n_layers) // 4, spec.n_layers // 4
    states, prepared = [], []
    for text in texts(TRAIN + TEST):
        ids = tokenizer(text, return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        states.append(store[phi_layer][1:])
    for text in texts(TEST):
        ids = tokenizer(text, return_tensors="pt").to(device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        amp = 2.5 * float(np.linalg.norm(store[pulse_layer], axis=-1).mean())
        n_tok = ids["input_ids"].shape[1]
        prepared.append((ids, Impulse(pulse_layer, max(3, n_tok // 3), amp, seed=42), jitter_noise_matrix(model, ids)))
    return {"projector": PCAProjector(np.concatenate(states), k=PCA_K), "phi_layer": phi_layer,
            "pulse_layer": pulse_layer, "prepared": prepared}


def latent(model, tokenizer, ref):
    pcis, trajs = [], []
    for (ids, impulse, noise), text in zip(ref["prepared"], texts(TEST)):
        pcis.append(compute_casali_pci(paired_evoked_response(model, ids, impulse), baseline_noise=noise))
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        trajs.append(ref["projector"](store[ref["phi_layer"]][1:]))
    ign = attention_ignition(model, tokenizer, texts(TEST))
    return {"pci_per_prompt": pcis, "pci_mean": float(np.mean(pcis)), "phi_wms": phi_wms(trajs)["phi_wms"],
            "ignition_participation": ign["participation_mean"], "ignition_total_write": ign["total_write_mean"]}


GSM8K_SKIPPED = {"accuracy": None, "note": "not run: recurrence needs full-sequence passes without a KV cache; "
                                           "a 40-item GSM8K pass took hours on the GTX 1650 (27 Nov probe)"}


def scorecard(model, tokenizer, data, ref, recurrent):
    lang = battery_metrics(model, tokenizer, TEST)
    task_data = {k: v for k, v in data.items() if not (recurrent and k.startswith("gsm8k"))}
    tasks = run_reasoning(model, tokenizer, task_data)
    if recurrent and "gsm8k" in data:
        tasks["gsm8k"] = GSM8K_SKIPPED
    return {"battery": {"nll_mean": lang["nll_mean"], "top1_mean": lang["top1_mean"], "nll_ci95": lang["nll_ci95"],
                        "top1_ci95": lang["top1_ci95"]},
            "tasks": tasks, "latent": latent(model, tokenizer, ref)}


def checkpoint(record, path):
    """Partial results after every condition (experiments/logs, git-ignored), so a stopped job loses one condition."""
    import json
    from src.comabench.records import _to_jsonable
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(_to_jsonable(record), fh)


def select_on_train(model, tokenizer, spec, lesion, name, vectors):
    if name not in GRIDS:
        return {}, []
    scores = []
    for setting in GRIDS[name]:
        with lesion_context(model, spec, lesion), intervention_context(model, spec, name, setting, vectors):
            nll = battery_metrics(model, tokenizer, TRAIN)["nll_mean"]
        scores.append({"setting": setting, "train_nll": nll})
    finite = [s for s in scores if np.isfinite(s["train_nll"])]
    return (min(finite, key=lambda s: s["train_nll"])["setting"] if finite else GRIDS[name][0]), scores


def lavarand(model, tokenizer, spec, lesion, setting):
    out = {}
    for source in ("prng", "os_entropy"):
        runs = []
        for r in range(LAVARAND_RUNS):
            s = {**setting, "source": source, "seed": 10_000 * (r + 1)}
            with lesion_context(model, spec, lesion), intervention_context(model, spec, "resonance", s, None) as hooks:
                lang = battery_metrics(model, tokenizer, TEST)
            runs.append({"nll_mean": lang["nll_mean"], "top1_mean": lang["top1_mean"],
                         "seeds_used_first_layer": hooks[0].seeds_used})
        out[source] = runs
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    parser.add_argument("--lesions", nargs="+", default=list(LESIONS), choices=list(LESIONS))
    parser.add_argument("--interventions", nargs="+", default=list(INTERVENTIONS), choices=list(INTERVENTIONS))
    parser.add_argument("--n-arc", type=int, default=200)
    parser.add_argument("--n-mmlu", type=int, default=200)
    parser.add_argument("--n-gsm8k", type=int, default=40)
    parser.add_argument("--no-save", action="store_true", help="smoke test: do not write a results file")
    args = parser.parse_args()
    t0 = time.time()
    torch.manual_seed(0)   # resonance noise draws its per-pass seed from torch's global generator
    data = load_reasoning(args.n_arc, args.n_mmlu, args.n_gsm8k, seed=0)
    model, tokenizer, info = load_model(args.model, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
    spec = resolve_architecture(model)
    layers = list(range(spec.n_layers // 2, spec.n_layers))
    record = new_run("EXP-25 awakening scorecard (pillars 1-5)", __file__, {
        "model_id": args.model, "load": info.__dict__, "lesions": {k: LESIONS[k] for k in args.lesions},
        "interventions": args.interventions, "grids": GRIDS, "lesion_layers": layers,
        "recurrence": {"source_block": spec.n_layers - 1, "target_block": spec.n_layers // 4},
        "tfus_site": (3 * spec.n_layers) // 4, "head_seed": HEAD_SEED, "pca_k": PCA_K,
        "n_items": {"arc_challenge": args.n_arc, "mmlu": args.n_mmlu, "gsm8k": args.n_gsm8k},
        "selection": "lowest TRAIN (experiment 10 SEEN) NLL per intervention; evaluated once on TEST",
    })
    ckpt = os.path.join(os.path.dirname(__file__), "logs", f"exp25_checkpoint_{record['run_uuid']}.json")
    os.makedirs(os.path.dirname(ckpt), exist_ok=True)
    ref = latent_reference(model, tokenizer, spec)
    intact_means = mean_block_outputs(model, tokenizer, texts(TRAIN), layers)
    for lesion in args.lesions:
        record["results"][lesion] = {}
        with lesion_context(model, spec, lesion):
            vectors = diff_in_means(intact_means, mean_block_outputs(model, tokenizer, texts(TRAIN), layers))
        names = ["sham"] if lesion == "intact" else args.interventions
        for name in names:
            setting, grid = select_on_train(model, tokenizer, spec, lesion, name, vectors)
            with lesion_context(model, spec, lesion), intervention_context(model, spec, name, setting, vectors):
                card = scorecard(model, tokenizer, data, ref, recurrent=(name == "recurrence"))
            entry = {"chosen": setting, "train_grid": grid, "test": card}
            if name == "resonance":
                entry["lavarand"] = lavarand(model, tokenizer, spec, lesion, setting)
            record["results"][lesion][name] = entry
            checkpoint(record, ckpt)
            t = card["tasks"]
            gsm = t.get("gsm8k", {}).get("accuracy")
            print(f"{lesion:<20} {name:<11} {str(setting):<36} top1={card['battery']['top1_mean']:.3f} "
                  f"ARC-C={t['arc_challenge']['accuracy_norm']:.3f} MMLU={t['mmlu']['accuracy']:.3f} "
                  f"GSM8K={'n/a' if gsm is None else f'{gsm:.3f}'} "
                  f"PCI={card['latent']['pci_mean']:.3f} ign={card['latent']['ignition_participation']:.3f} "
                  f"Phi={card['latent']['phi_wms']:.3f}  [{(time.time() - t0) / 60:.1f} min]", flush=True)
    record["duration_seconds"] = round(time.time() - t0, 1)
    tag = "_".join(args.lesions) if len(args.lesions) < len(LESIONS) else "all"
    if not args.no_save:
        print("saved", save_run(record, f"exp25_awakening_{args.model.replace('/', '__')}_{tag}"))
    del model
    free_memory()


if __name__ == "__main__":
    main()
