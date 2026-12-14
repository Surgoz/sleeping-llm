"""
Experiment 24 (pillar 1): the four stress conditions of brain/theories/experimental_stress_parameters.md,
swept in severity, each checked against the note's three validity criteria.

Lesioned blocks: the latter half (as in experiments 18-23). Function: teacher-forced NLL / top-1 on
experiment 10's UNSEEN_OOD battery (10 items); validity checks use the same 10 texts. Low-rank bases
are fitted on FIT_WINDOWS windows of FIT_TOKENS tokens of WikiText-2 *train* (the battery is too short
to support ranks up to 512), so the rank restriction is never fitted on the test items.

Conditions (src/coma/stress.py; residual and quant from src/coma/hooks.py):
  A  a-thalamic attention-input gain      2, 4, 8, 16, 32
  B  low-resource: rank                    512 ... 1;  activation bits 4, 3, 2;  residual 0.70, 0.30
  C  diffuse axonal: sheared fraction      0.05 ... 0.9
  D  burst suppression: suppression ratio  0.25, 0.5, 0.75 (period 8, burst noise 0.5) and 0.5 without noise
Validity (src/coma/validity.py): reversibility, afference preservation, perturbational measurability.
Boundaries asked by the note, from the sweeps: the lowest rank, highest sheared fraction and highest
gain that keep top-1 >= RETAINED x intact top-1 (a threshold chosen here, reported with the result).

Usage: python experiments/24_stress_conditions_validity.py --model gpt2 [--gpu-dtype float16]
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
from src.coma.stress import fit_lowrank_bases, induce_stress  # noqa: E402
from src.coma.validity import (  # noqa: E402
    AFFERENCE_MIN_RATIO,
    MEASURABILITY_MIN_RELATIVE,
    check_validity,
    intact_validity_reference,
)
from src.comabench.language import battery_metrics, greedy_sample  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
TEST = exp10.UNSEEN_OOD_BATTERY
MAX_RANK = 512
FIT_WINDOWS, FIT_TOKENS = 16, 128
RETAINED = 0.5
BURST_PERIOD, BURST_SIGMA = 8, 0.5
SAMPLE_PROMPT = "The capital of France is"

CONDITIONS = (
    [("A_athalamic", "athalamic", g, {}) for g in (2.0, 4.0, 8.0, 16.0, 32.0)]
    + [("B_lowrank", "lowrank", r, {}) for r in (512, 256, 128, 64, 32, 16, 8, 4, 2, 1)]
    + [("B_quant_bits", "quant", b, {}) for b in (4, 3, 2)]
    + [("B_energy_residual", "residual", a, {}) for a in (0.70, 0.30)]
    + [("C_axonal", "axonal", p, {}) for p in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9)]
    + [("D_burst", "burst", s, {"burst_sigma": BURST_SIGMA}) for s in (0.25, 0.5, 0.75)]
    + [("D_burst_no_noise", "burst", 0.5, {"burst_sigma": 0.0})]
)


def texts(battery):
    return [item["prompt"] + item["continuation"] for item in battery]


def fit_texts(tokenizer):
    """FIT_WINDOWS consecutive windows of FIT_TOKENS tokens from the start of WikiText-2 train."""
    from datasets import load_dataset
    train = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    text = "\n".join(t for t in train["text"][:2000] if t.strip())
    ids = tokenizer(text).input_ids[: FIT_WINDOWS * FIT_TOKENS]
    if len(ids) < FIT_WINDOWS * FIT_TOKENS:
        raise SystemExit("not enough WikiText-2 train text for the low-rank fit")
    return [tokenizer.decode(ids[i * FIT_TOKENS:(i + 1) * FIT_TOKENS]) for i in range(FIT_WINDOWS)]


def make_lesion(model, layers, kind, level, extra, bases):
    if kind in ("residual", "quant"):
        return lambda: induce_coma(model, layers, kind=kind, alpha=level, bits=int(level))
    return lambda: induce_stress(model, layers, kind, level, bases=bases, period=BURST_PERIOD,
                                 burst_sigma=extra.get("burst_sigma", BURST_SIGMA))


def function_metrics(model, tokenizer):
    lang = battery_metrics(model, tokenizer, TEST)
    return {"nll_mean": lang["nll_mean"], "nll_ci95": lang["nll_ci95"], "top1_mean": lang["top1_mean"],
            "top1_ci95": lang["top1_ci95"], "per_item_top1": [r["top1"] for r in lang["per_item"]],
            "greedy_sample": greedy_sample(model, tokenizer, SAMPLE_PROMPT, max_new_tokens=16)}


def boundary(rows, family, intact_top1, worse_when):
    """Most severe level of `family` that keeps top-1 >= RETAINED x intact, scanning from mild to severe."""
    swept = [r for r in rows if r["family"] == family]
    swept.sort(key=lambda r: r["level"], reverse=(worse_when == "lower"))
    kept = None
    for r in swept:
        if r["function"]["top1_mean"] >= RETAINED * intact_top1:
            kept = r["level"]
        else:
            break
    return {"family": family, "most_severe_level_retaining_function": kept,
            "severity_increases_when_level_is": worse_when,
            "retained_threshold": f"top-1 >= {RETAINED} x intact top-1"}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()
    t0 = time.time()
    model, tokenizer, info = load_model(args.model, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
    spec = resolve_architecture(model)
    layers = list(range(spec.n_layers // 2, spec.n_layers))
    max_rank = min(MAX_RANK, spec.d_model)
    record = new_run("EXP-24 stress conditions and validity criteria (pillar 1)", __file__, {
        "model_id": args.model, "load": info.__dict__, "lesion_layers": layers,
        "conditions": [[f, k, lvl, extra] for f, k, lvl, extra in CONDITIONS if not (k == "lowrank" and lvl > max_rank)],
        "function_battery": "experiment 10 UNSEEN_OOD (10 items)",
        "lowrank_fit": f"WikiText-2 train, {FIT_WINDOWS} windows x {FIT_TOKENS} tokens",
        "burst_period": BURST_PERIOD, "retained_threshold": RETAINED,
        "afference_min_ratio": AFFERENCE_MIN_RATIO, "measurability_min_relative": MEASURABILITY_MIN_RELATIVE,
        "pulse_layer": spec.n_layers // 4,
    })
    bases = fit_lowrank_bases(model, tokenizer, fit_texts(tokenizer), layers, max_rank)
    ref = intact_validity_reference(model, tokenizer, texts(TEST), spec.n_layers // 4)
    intact = function_metrics(model, tokenizer)
    record["results"]["intact"] = {"function": intact, "validity_reference": ref}
    print(f"{args.model} intact top1={intact['top1_mean']:.3f} NLL={intact['nll_mean']:.2f}", flush=True)
    rows = []
    for family, kind, level, extra in CONDITIONS:
        if kind == "lowrank" and level > max_rank:
            continue
        lesion = make_lesion(model, layers, kind, level, extra, bases)
        with lesion(), torch.no_grad():
            func = function_metrics(model, tokenizer)
        validity = check_validity(model, tokenizer, texts(TEST), lesion, ref)
        row = {"family": family, "kind": kind, "level": level, "extra": extra, "function": func, "validity": validity}
        rows.append(row)
        print(f"  {family:<18} {level:<6} top1={func['top1_mean']:.3f} NLL={func['nll_mean']:7.2f} "
              f"valid={validity['valid_coma_spectrum']} (rev={validity['reversibility']['pass']} "
              f"aff={validity['afference']['pass']}:{validity['afference']['output_js_ratio']:.3f} "
              f"meas={validity['measurability']['pass']}) | {func['greedy_sample'][:30]!r}", flush=True)
    record["results"]["conditions"] = rows
    record["results"]["boundaries"] = [boundary(rows, "B_lowrank", intact["top1_mean"], "lower"),
                                       boundary(rows, "C_axonal", intact["top1_mean"], "higher"),
                                       boundary(rows, "A_athalamic", intact["top1_mean"], "higher"),
                                       boundary(rows, "D_burst", intact["top1_mean"], "higher")]
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("boundaries:", record["results"]["boundaries"])
    print("saved", save_run(record, f"exp24_stress_{args.model.replace('/', '__')}"))
    del model
    free_memory()


if __name__ == "__main__":
    main()
