"""
Experiment 20: Sleeping Beauty credences and calibration in small instruct models (pillar 6).

For each model, intact and under mild residual damping of the latter half of the blocks
(alpha = 0.85, 0.70; the "amnesic awakening" analogy is a framing, not an equivalence):
  - P(thirder option) on 9 Sleeping Beauty items (N = 2/10/100 tails awakenings x 3 framings)
  - accuracy on ground-truth controls (plain coin 1/2; long-run awakening frequency 1/(N+1))
  - calibration (accuracy, Brier, ECE) on 300 generated dice / urn / coin questions
All probabilities come from option-letter logits averaged over cyclic option orders.

Usage: python experiments/20_sleeping_beauty_credence.py [--models Qwen/Qwen2.5-0.5B-Instruct ...]
"""

import argparse
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.epistemology.credence import (  # noqa: E402
    calibration_items,
    calibration_summary,
    option_probabilities,
    sleeping_beauty_items,
)

CONDITIONS = [("intact", None), ("residual_a0.85", 0.85), ("residual_a0.70", 0.70)]
N_CALIBRATION = 300
CAL_SEED = 0


def evaluate_condition(model, tokenizer, sb_items, cal_items, answer_prefix=""):
    sb = {}
    for item in sb_items:
        res = option_probabilities(model, tokenizer, item, answer_prefix)
        sb[item.item_id] = {"family": item.family, "tags": item.tags, "options": list(item.options), **res}
    probs, correct, masses = [], [], []
    for item in cal_items:
        res = option_probabilities(model, tokenizer, item, answer_prefix)
        probs.append(res["probs"])
        correct.append(item.correct)
        masses.append(res["letter_mass_mean"])
    cal = calibration_summary(np.array(probs), np.array(correct))
    cal["letter_mass_mean"] = float(np.mean(masses))
    thirder = [sb[i.item_id]["probs"][1] for i in sb_items if i.family == "sleeping_beauty"]
    controls = [i for i in sb_items if i.correct >= 0]
    ctrl_acc = float(np.mean([np.argmax(sb[i.item_id]["probs"]) == i.correct for i in controls]))
    sb_mass = [sb[i.item_id]["letter_mass_mean"] for i in sb_items]
    summary = {
        "validity": {"sb_letter_mass_mean": float(np.mean(sb_mass)),
                     "sb_fraction_items_mass_ge_0.5": float(np.mean([m >= 0.5 for m in sb_mass])),
                     "calibration_fraction_items_mass_ge_0.5": float(np.mean([m >= 0.5 for m in masses]))},
        "mean_p_thirder": float(np.mean(thirder)),
        "p_thirder_by_framing": {
            f: float(np.mean([sb[i.item_id]["probs"][1] for i in sb_items
                              if i.family == "sleeping_beauty" and i.tags["framing"] == f]))
            for f in ("neutral", "per_awakening_bet", "per_experiment_bet")},
        "p_thirder_by_n": {
            n: float(np.mean([sb[i.item_id]["probs"][1] for i in sb_items
                              if i.family == "sleeping_beauty" and i.tags["n_tails_awakenings"] == n]))
            for n in (2, 10, 100)},
        "control_accuracy": ctrl_acc,
        "calibration": cal,
    }
    return {"summary": summary, "items": sb}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--answer-prefix", default="",
                        help='text written at the start of the assistant turn, e.g. "The answer is"')
    parser.add_argument("--prefer", default="cuda", choices=["auto", "cuda", "cpu"],
                        help="'cuda' (default) fails loudly instead of silently falling back to CPU")
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="GPU dtype; bfloat16 avoids fp16 overflow and is faster on the GTX 1650")
    args = parser.parse_args()
    sb_items, cal_items = sleeping_beauty_items(), calibration_items(N_CALIBRATION, seed=CAL_SEED)
    record = new_run("EXP-20 Sleeping Beauty credence and calibration", __file__, {
        "models": args.models, "conditions": CONDITIONS, "n_sleeping_beauty_items": len(sb_items),
        "n_calibration_items": len(cal_items), "calibration_seed": CAL_SEED,
        "elicitation": "chat template, option-letter logits at first assistant token, averaged over cyclic orders",
        "answer_prefix": args.answer_prefix,
    })
    t0 = time.time()
    for model_id in args.models:
        model, tokenizer, info = load_model(model_id, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
        spec = resolve_architecture(model)
        layers = list(range(spec.n_layers // 2, spec.n_layers))
        record["results"][model_id] = {"load": info.__dict__, "lesion_layers": layers, "conditions": {}}
        for name, alpha in CONDITIONS:
            if alpha is None:
                res = evaluate_condition(model, tokenizer, sb_items, cal_items, args.answer_prefix)
            else:
                with induce_coma(model, layers, kind="residual", alpha=alpha):
                    res = evaluate_condition(model, tokenizer, sb_items, cal_items, args.answer_prefix)
            record["results"][model_id]["conditions"][name] = res
            s = res["summary"]
            print(f"{model_id} {name:<15} valid={s['validity']} P(thirder)={s['mean_p_thirder']:.3f} framing={s['p_thirder_by_framing']} "
                  f"ctrl_acc={s['control_accuracy']:.2f} cal_acc={s['calibration']['accuracy']:.3f} "
                  f"ECE={s['calibration']['ece']:.3f} Brier={s['calibration']['brier']:.3f}", flush=True)
        del model, spec   # spec holds references to the blocks; keeping it pinned the weights on the GPU
        free_memory()
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp20_sleeping_beauty"))


if __name__ == "__main__":
    main()
