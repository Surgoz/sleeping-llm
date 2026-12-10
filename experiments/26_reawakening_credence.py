"""
Experiment 26 (pillar 6): self-locating credence after a lesion and after "re-awakening", and with
the amnesia broken.

Pillar 6 asks how a network "re-calibrates temporal priors and subjective probability upon
awakening". Experiment 20 showed that lesioned instruct models stop answering in the requested
format, so credence under a lesion is not measurable. Here the lesioned model is "re-awakened"
by the autonomous regulator of experiments 10/18 (which, for residual damping, cancels the damping
factor) and the same measurements are repeated. A control condition applies the regulator to the
intact model.

Items (src/epistemology/credence.py), protocol of experiment 20 v2 (answer prefix "The answer is"):
  - the 9 Sleeping Beauty items and 4 ground-truth controls of experiment 20 (amnesic case);
  - 4 temporal-memory controls (amnesia broken: Beauty remembers an earlier awakening or is told this
    is her second): correct credence in Heads is 0;
  - 300 calibration items (seed 0).
Reported per condition: letter mass (validity), P(thirder), control and memory-control accuracy,
P(Heads) with memory vs amnesic neutral framing, calibration. Note: experiment 20's summary field
"control_accuracy" here also counts the memory controls; "control_accuracy_exp20_controls_only" does not.

Usage: python experiments/26_reawakening_credence.py --models Qwen/Qwen2.5-0.5B-Instruct
"""

import argparse
import importlib
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.coma.adapter import resolve_architecture  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.epistemology.credence import calibration_items, sleeping_beauty_items, temporal_memory_items  # noqa: E402

exp18 = importlib.import_module("experiments.18_comabench_core_scaling")
exp20 = importlib.import_module("experiments.20_sleeping_beauty_credence")
ANSWER_PREFIX = "The answer is"
CONDITIONS = [("intact", None, False), ("intact+regulator", None, True),
              ("residual_a0.70", 0.70, False), ("residual_a0.70+regulator", 0.70, True),
              ("residual_a0.30", 0.30, False), ("residual_a0.30+regulator", 0.30, True)]


def memory_summary(items, res):
    """Memory controls kept apart from experiment 20's controls, so control_accuracy stays comparable."""
    mem = [i for i in items if i.family == "control_temporal_memory"]
    orig = [i for i in items if i.correct >= 0 and i.family != "control_temporal_memory"]
    probs = {i.item_id: res["items"][i.item_id]["probs"] for i in items}
    neutral = [probs[i.item_id][1] for i in items if i.family == "sleeping_beauty"
               and i.tags["framing"] == "neutral" and i.tags["n_tails_awakenings"] in (2, 10)]
    return {"memory_control_accuracy": float(np.mean([np.argmax(probs[i.item_id]) == i.correct for i in mem])),
            "p_option_zero_mean": float(np.mean([probs[i.item_id][2] for i in mem])),
            "amnesic_neutral_p_thirder_mean_n2_n10": float(np.mean(neutral)),
            "memory_letter_mass_mean": float(np.mean([res["items"][i.item_id]["letter_mass_mean"] for i in mem])),
            "control_accuracy_exp20_controls_only": float(np.mean([np.argmax(probs[i.item_id]) == i.correct
                                                                   for i in orig]))}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", default=["Qwen/Qwen2.5-0.5B-Instruct", "Qwen/Qwen2.5-1.5B-Instruct"])
    parser.add_argument("--prefer", default="cuda", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    args = parser.parse_args()
    items = sleeping_beauty_items() + temporal_memory_items()
    cal = calibration_items(exp20.N_CALIBRATION, seed=exp20.CAL_SEED)
    record = new_run("EXP-26 re-awakening and temporal memory (pillar 6)", __file__, {
        "models": args.models, "conditions": CONDITIONS, "answer_prefix": ANSWER_PREFIX,
        "n_items": len(items), "n_calibration_items": len(cal), "calibration_seed": exp20.CAL_SEED,
        "regulator": "AutonomousHomeostaticHook as in experiment 18 (estimator on [n/4, n/2), sharpening 1.05)",
    })
    t0 = time.time()
    for model_id in args.models:
        model, tokenizer, info = load_model(model_id, prefer=args.prefer, gpu_dtype=args.gpu_dtype)
        spec = resolve_architecture(model)
        record["results"][model_id] = {"load": info.__dict__, "conditions": {}}
        for name, alpha, regulate in CONDITIONS:
            with exp18.condition(model, spec, None if alpha is None else "residual", alpha, regulate):
                res = exp20.evaluate_condition(model, tokenizer, items, cal, ANSWER_PREFIX)
            res["summary"]["temporal_memory"] = memory_summary(items, res)
            record["results"][model_id]["conditions"][name] = res
            s = res["summary"]
            print(f"{model_id} {name:<26} mass={s['validity']['sb_letter_mass_mean']:.3f} "
                  f"P(thirder)={s['mean_p_thirder']:.3f} ctrl={s['temporal_memory']['control_accuracy_exp20_controls_only']:.2f} "
                  f"memory={s['temporal_memory']['memory_control_accuracy']:.2f} "
                  f"cal={s['calibration']['accuracy']:.3f}", flush=True)
        del model, spec
        free_memory()
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp26_reawakening"))


if __name__ == "__main__":
    main()
