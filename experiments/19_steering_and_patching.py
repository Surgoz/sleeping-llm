"""
Experiment 19: steering ("in-silico DBS") and dynamic causal patching on lesioned models.

Vectors and coefficients are fit on experiment 10's SEEN battery (10 prompts) and evaluated
once on its UNSEEN_OOD battery (10 prompts). Lesions on the latter half of the blocks:
residual damping alpha=0.30, alpha=0.05, and norm-preserving direction scramble alpha=0.05.

Steering methods (src/awakening/steering_methods.py), each at three placements
(single layer before the lesion, single last lesioned layer, all lesioned layers):
  - dim : difference of means  E[h | intact] - E[h | lesioned]  (properly subtracted)
  - caa : contrastive activation addition, coherent vs the lesioned model's own greedy output
  - random : random direction with the norm of the dim vector (sham control)
  - sae : GPT-2 only, public jbloom residual SAEs (blocks 5 and 7 outputs), top-32 features
Patching:
  - prompt_only_boundary / prompt_only_all : intact states of the PROMPT positions only
    (needs the healthy model on the same input; continuation positions stay lesioned)
  - full_oracle : all positions, all lesioned layers -> reproduces the intact model by
    construction (sanity check, not a recovery result)

Usage: python experiments/19_steering_and_patching.py [--models gpt2 Qwen/Qwen2.5-0.5B]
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

from src.awakening.steering_methods import (  # noqa: E402
    AdditiveSteeringHook,
    GPT2ResidSAE,
    PatchingHook,
    attach_hooks,
    caa_vectors,
    detach_hooks,
    diff_in_means,
    mean_block_outputs,
    sae_diff_vector,
    token_states,
)
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.language import bootstrap_ci, continuation_metrics, greedy_sample  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.evoked import capture_block_outputs  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
TRAIN, TEST = exp10.SEEN_BATTERY, exp10.UNSEEN_OOD_BATTERY
LESIONS = [("residual_a0.30", "residual", 0.30), ("residual_a0.05", "residual", 0.05),
           ("scramble_a0.05", "scramble", 0.05)]
COEFFS = {"dim": [0.5, 1.0, 2.0, 4.0], "caa": [1.0, 2.0, 4.0, 8.0], "random": [1.0],
          "sae": [0.5, 1.0, 2.0, 4.0]}
RANDOM_SEED = 7
SAE_HOOK_LAYERS = {5: 6, 7: 8}   # GPT-2 block output index -> SAE hook_resid_pre index


def evaluate(model, tokenizer, battery, hooks_for_item=None):
    rows = []
    for item in battery:
        hooks = attach_hooks(model, hooks_for_item(item)) if hooks_for_item else []
        try:
            rows.append(continuation_metrics(model, tokenizer, item["prompt"], item["continuation"]))
        finally:
            detach_hooks(hooks)
    return {"nll_mean": float(np.mean([r["nll"] for r in rows])),
            "nll_ci95": bootstrap_ci([r["nll"] for r in rows]),
            "top1_mean": float(np.mean([r["top1"] for r in rows])),
            "top5_mean": float(np.mean([r["top5"] for r in rows]))}


def sample_with(model, tokenizer, hooks_by_layer):
    hooks = attach_hooks(model, hooks_by_layer) if hooks_by_layer else []
    try:
        return greedy_sample(model, tokenizer, TEST[0]["prompt"], max_new_tokens=20)
    finally:
        detach_hooks(hooks)


def placements(spec):
    first, last = spec.n_layers // 2, spec.n_layers - 1
    return {"single_before_lesion": [first - 1], "single_last_layer": [last],
            "multi_all_lesioned": list(range(first, spec.n_layers))}


def fit_and_test(model, tokenizer, vectors, layers, coeffs):
    """Pick the coefficient with the lowest TRAIN NLL, then evaluate TEST once."""
    sweep = []
    for c in coeffs:
        res = evaluate(model, tokenizer, TRAIN,
                       lambda item: {l: AdditiveSteeringHook(vectors[l], c) for l in layers})
        sweep.append({"coeff": c, "train_nll": res["nll_mean"]})
    best = min(sweep, key=lambda r: r["train_nll"])["coeff"]
    hooks = lambda item: {l: AdditiveSteeringHook(vectors[l], best) for l in layers}  # noqa: E731
    test = evaluate(model, tokenizer, TEST, hooks)
    test["sample"] = sample_with(model, tokenizer, hooks(None))
    return {"train_sweep": sweep, "chosen_coeff": best, "test": test,
            "vector_norms": {l: float(np.linalg.norm(vectors[l])) for l in layers}}


def random_like(vectors, seed):
    rng = np.random.default_rng(seed)
    out = {}
    for l, v in vectors.items():
        r = rng.standard_normal(v.shape).astype(np.float32)
        out[l] = r / np.linalg.norm(r) * np.linalg.norm(v)
    return out


def lesioned_greedy_texts(model, tokenizer, battery):
    texts = []
    for item in battery:
        n_tok = len(tokenizer(item["continuation"]).input_ids)
        texts.append(greedy_sample(model, tokenizer, item["prompt"], max_new_tokens=max(4, n_tok)))
    return texts


def intact_prompt_states(model, tokenizer, item):
    ids = tokenizer(item["prompt"], return_tensors="pt").input_ids.to(next(model.parameters()).device)
    with capture_block_outputs(model) as store, torch.no_grad():
        model(input_ids=ids)
    return list(store), ids.shape[1]


def intact_full_states(model, tokenizer, item):
    ids = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").input_ids
    with capture_block_outputs(model) as store, torch.no_grad():
        model(input_ids=ids.to(next(model.parameters()).device))
    return list(store)


def run_model(model_id, gpu_dtype="float16"):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    # GPT-2 stays fp32: the public SAEs were trained on fp32 activations.
    dtype = torch.float32 if (model_id == "gpt2" or device == "cpu") else getattr(torch, gpu_dtype)
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype).to(device).eval()
    spec = resolve_architecture(model)
    places = placements(spec)
    all_layers = sorted({l for ls in places.values() for l in ls} | set(SAE_HOOK_LAYERS if model_id == "gpt2" else []))
    lesion_layers = places["multi_all_lesioned"]

    train_texts = [i["prompt"] + i["continuation"] for i in TRAIN]
    intact_means = mean_block_outputs(model, tokenizer, train_texts, all_layers)
    intact_eval = evaluate(model, tokenizer, TEST)
    out = {"intact_test": intact_eval, "placements": places, "lesions": {}}
    intact_states = {i["id"]: intact_prompt_states(model, tokenizer, i) for i in TEST}
    intact_full = {i["id"]: intact_full_states(model, tokenizer, i) for i in TEST}

    saes, intact_sae_states = {}, {}
    if model_id == "gpt2":
        saes = {block_idx: GPT2ResidSAE(hook_idx) for block_idx, hook_idx in SAE_HOOK_LAYERS.items()}
        intact_sae_states = token_states(model, tokenizer, train_texts, list(saes))
        out["sae_explained_variance_intact_train"] = {
            b: saes[b].explained_variance(torch.tensor(intact_sae_states[b])) for b in saes}

    for name, kind, alpha in LESIONS:
        print(f"[EXP-19] {model_id} {name}", flush=True)
        res = {}
        with induce_coma(model, lesion_layers, kind=kind, alpha=alpha):
            res["lesioned_test"] = evaluate(model, tokenizer, TEST)
            res["lesioned_test"]["sample"] = sample_with(model, tokenizer, {})
            les_means = mean_block_outputs(model, tokenizer, train_texts, all_layers)
            dim = diff_in_means(intact_means, les_means)
            negatives = lesioned_greedy_texts(model, tokenizer, TRAIN)
            pairs = [{"prompt": i["prompt"], "positive": i["continuation"], "negative": neg}
                     for i, neg in zip(TRAIN, negatives)]
            caa = caa_vectors(model, tokenizer, pairs, all_layers)
            rnd = random_like(dim, RANDOM_SEED)
            for method, vecs in (("dim", dim), ("caa", caa), ("random", rnd)):
                for pname, layers in places.items():
                    res[f"steer_{method}_{pname}"] = fit_and_test(model, tokenizer, vecs, layers, COEFFS[method])
            if saes:
                res.update(sae_steering(model, tokenizer, saes, train_texts, intact_sae_states))
            # Dynamic causal patching on the TEST prompts
            def prompt_patch(layers):
                return lambda item: {l: PatchingHook(intact_states[item["id"]][0][l], intact_states[item["id"]][1])
                                     for l in layers}
            res["patch_prompt_only_boundary"] = evaluate(model, tokenizer, TEST, prompt_patch([lesion_layers[0]]))
            res["patch_prompt_only_all_lesioned"] = evaluate(model, tokenizer, TEST, prompt_patch(lesion_layers))
            res["patch_full_oracle_all_lesioned"] = evaluate(
                model, tokenizer, TEST, lambda item: {l: PatchingHook(intact_full[item["id"]][l]) for l in lesion_layers})
        for key, val in res.items():
            test = val.get("test", val) if isinstance(val, dict) else None
            if isinstance(test, dict) and "nll_mean" in test:
                print(f"   {key:<44} NLL={test['nll_mean']:6.2f} top1={test['top1_mean']*100:5.1f}%", flush=True)
        out["lesions"][name] = res
    del model
    torch.cuda.empty_cache()
    return out


def sae_steering(model, tokenizer, saes, train_texts, intact_sae_states):
    """SAE-feature steering (GPT-2): top-32 differential features at blocks 5 and 7 (call inside lesion)."""
    les_states = token_states(model, tokenizer, train_texts, list(saes))
    vecs, info = {}, {}
    for block_idx, sae in saes.items():
        d = sae_diff_vector(sae, intact_sae_states[block_idx], les_states[block_idx], top_k=32)
        vecs[block_idx] = d["vector"]
        info[block_idx] = {"features": d["features"], "feature_diffs": d["feature_diffs"],
                           "explained_variance_lesioned_train":
                               sae.explained_variance(torch.tensor(les_states[block_idx]))}
    out = {"sae_features": info}
    blocks = sorted(saes)
    sae_places = {"single_before_lesion": [blocks[0]], "single_inside_lesion": [blocks[1]],
                  "multi_both": blocks}
    for pname, layers in sae_places.items():
        out[f"steer_sae_{pname}"] = fit_and_test(model, tokenizer, vecs, layers, COEFFS["sae"])
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="GPU dtype; bfloat16 avoids fp16 overflow and is faster on the GTX 1650")
    args = parser.parse_args()
    record = new_run("EXP-19 steering (dim / caa / random / sae) and dynamic causal patching", __file__, {
        "models": args.models, "train": [i["id"] for i in TRAIN], "test": [i["id"] for i in TEST],
        "lesions": LESIONS, "coeff_grids": COEFFS, "random_seed": RANDOM_SEED,
        "sae": "jbloom/GPT2-Small-SAEs-Reformatted hook_resid_pre 6 and 8 (= outputs of blocks 5 and 7), top-32",
        "coefficient_selection": "lowest mean NLL on TRAIN, evaluated once on TEST",
        "dtype": {m: ("float32" if m == "gpt2" or not torch.cuda.is_available() else args.gpu_dtype) for m in args.models},
    })
    t0 = time.time()
    for model_id in args.models:
        record["results"][model_id] = run_model(model_id, args.gpu_dtype)
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp19_steering"))


if __name__ == "__main__":
    main()
