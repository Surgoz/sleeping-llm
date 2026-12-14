"""
Experiment 23: same metrics on human EEG (propofol sedation) and on lesioned transformers.

EEG: Chennu et al. (2016) resting-state high-density EEG, 20 healthy volunteers at four
levels (1 baseline, 2 mild, 3 moderate sedation, 4 recovery), CC BY 2.0 UK,
doi:10.17863/CAM.68959. Download separately (see docs/CLINICAL_PIPELINE.md) and pass
--eeg-dir. This is sedation in healthy people, NOT a disorders-of-consciousness cohort:
no open hd-EEG dataset of UWS/MCS patients was found (documented blocker).

Metrics (src/clinical/eeg.py): Lempel-Ziv complexity (Schartner), spectral slope,
participation ratio, Phi_WMS. EEG: 1-40 Hz, 2-s segments (first 10 per recording).
Model: block output at layer 3n/4, top-64 intact PCs, one "segment" per prompt
(experiment 10's 20-prompt battery), conditions as in experiment 21.

Comparison: paired effect size d_z of (altered - reference) per metric, EEG baseline ->
moderate sedation across subjects, and model intact -> each lesion across prompts. Only
the direction of change is comparable; the units and the substrates are not.

Usage: python experiments/23_eeg_comparison_propofol.py --eeg-dir ~/sleeping-llm-data/chennu2016_propofol/Sedation-RestingState
"""

import argparse
import importlib
import json
import os
import sys
import time
import uuid

import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from scipy import io as sio  # noqa: E402

from src.clinical.eeg import activation_metrics, eeg_metrics, load_eeglab_set, paired_effect  # noqa: E402
from src.coma.adapter import resolve_architecture  # noqa: E402
from src.coma.hooks import induce_coma  # noqa: E402
from src.comabench.models import free_memory, load_model  # noqa: E402
from src.comabench.records import new_run, save_run  # noqa: E402
from src.metrics.evoked import capture_block_outputs  # noqa: E402
from src.metrics.integration import PCAProjector  # noqa: E402

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
BATTERY = exp10.SEEN_BATTERY + exp10.UNSEEN_OOD_BATTERY
METRICS = ("lzc", "spectral_slope", "participation_ratio")
LEVELS = {1: "baseline", 2: "mild", 3: "moderate", 4: "recovery"}
HEAD_SEED = 1234
N_SEGMENTS = 10
CONDITIONS = [("residual_a0.70", "residual", 0.70), ("residual_a0.30", "residual", 0.30),
              ("scramble_a0.05", "scramble", 0.05), ("noise_s1.0", "noise", 1.0),
              ("heads_half_ablated", "heads", 0.0)]


def subject_id(name: str) -> str:
    return name.split("-")[0]


def eeg_part(eeg_dir: str):
    info = sio.loadmat(os.path.join(eeg_dir, "datainfo.mat"), squeeze_me=True)["datainfo"]
    rows = []
    for row in info:
        name, level = str(row[0]), int(row[1])
        rec = load_eeglab_set(os.path.join(eeg_dir, name + ".set"), label=name)
        m = eeg_metrics(rec, n_segments=N_SEGMENTS)
        rows.append({"file": name, "subject": subject_id(name), "level": level, "level_name": LEVELS[level],
                     "datainfo_col3": float(row[2]), "n_channels": rec.data.shape[0], "srate": rec.srate, **m})
        print(f"  EEG {name:<36} {LEVELS[level]:<9} LZc={m['lzc']:.3f} slope={m['spectral_slope']:.2f} "
              f"PR={m['participation_ratio']:.1f} Phi={m['phi_wms']:.3f}", flush=True)
    effects = {}
    for target in (2, 3, 4):
        effects[f"baseline_to_{LEVELS[target]}"] = {}
        for metric in METRICS + ("phi_wms",):
            ref, alt = [], []
            for subj in sorted({r["subject"] for r in rows}):
                a = [r[metric] for r in rows if r["subject"] == subj and r["level"] == 1]
                b = [r[metric] for r in rows if r["subject"] == subj and r["level"] == target]
                if a and b:
                    ref.append(a[0])
                    alt.append(b[0])
            effects[f"baseline_to_{LEVELS[target]}"][metric] = paired_effect(ref, alt)
    return {"recordings": rows, "paired_effects": effects}


def layer_states(model, tokenizer, layer):
    out = []
    for item in BATTERY:
        ids = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(next(model.parameters()).device)
        with capture_block_outputs(model) as store, torch.no_grad():
            model(**ids)
        out.append(store[layer][1:])
    return out


def model_part(model_id, prefer="auto", gpu_dtype="float16"):
    model, tokenizer, info = load_model(model_id, prefer=prefer, gpu_dtype=gpu_dtype)
    spec = resolve_architecture(model)
    layer = (3 * spec.n_layers) // 4
    intact = layer_states(model, tokenizer, layer)
    projector = PCAProjector(np.concatenate(intact), k=64)
    results = {"intact": activation_metrics(intact, projector)}
    for name, kind, alpha in CONDITIONS:
        heads = None
        if kind == "heads":
            heads = sorted(np.random.default_rng(HEAD_SEED).choice(spec.n_heads, spec.n_heads // 2, replace=False).tolist())
        with induce_coma(model, range(spec.n_layers // 2, spec.n_layers), kind=kind, alpha=alpha, heads=heads):
            results[name] = activation_metrics(layer_states(model, tokenizer, layer), projector)
    effects = {name: {m: paired_effect(results["intact"]["per_prompt"][m], results[name]["per_prompt"][m])
                      for m in METRICS} for name, _, _ in CONDITIONS}
    for name, _, _ in CONDITIONS:
        print(f"  {model_id} {name:<20} " + " ".join(f"{m}: d_z={effects[name][m]['d_z']:+.2f}" for m in METRICS)
              + f" Phi {results['intact']['phi_wms']:.3f}->{results[name]['phi_wms']:.3f}", flush=True)
    del model
    free_memory()
    return {"load": info.__dict__, "layer": layer, "metrics": results, "paired_effects_vs_intact": effects}


def agreement(eeg, models):
    """Sign agreement between EEG baseline->moderate and model intact->lesion, per metric."""
    ref = eeg["paired_effects"]["baseline_to_moderate"]
    table = {}
    for model_id, res in models.items():
        for cond, effects in res["paired_effects_vs_intact"].items():
            table[f"{model_id}|{cond}"] = {m: {"eeg_sign": ref[m]["sign"], "model_sign": effects[m]["sign"],
                                              "same_direction": bool(ref[m]["sign"] == effects[m]["sign"])}
                                           for m in METRICS}
    return table


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--eeg-dir", required=True)
    parser.add_argument("--models", nargs="+", default=["gpt2", "Qwen/Qwen2.5-0.5B", "Qwen/Qwen2.5-1.5B"])
    parser.add_argument("--part", default="all", choices=["all", "eeg"],
                        help="'eeg': compute and save only the EEG part (CPU only)")
    parser.add_argument("--eeg-run", default=None,
                        help="reuse the EEG results of a saved run file (run_exp23_eeg_part_*.json)")
    parser.add_argument("--prefer", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--gpu-dtype", default="float16", choices=["float16", "bfloat16", "float32"],
                        help="GPU dtype; bfloat16 avoids fp16 overflow and is faster on the GTX 1650")
    args = parser.parse_args()
    record = new_run("EXP-23 shared metrics on propofol EEG and lesioned transformers", __file__, {
        "eeg_dataset": "Chennu et al. 2016, doi:10.17863/CAM.68959, CC BY 2.0 UK", "eeg_band_hz": [1, 40],
        "eeg_segment_seconds": 2.0, "eeg_segments_per_recording": N_SEGMENTS, "models": args.models,
        "eeg_lzc": "32 evenly spaced channels, 2x decimation (125 Hz) after 1-40 Hz band-pass",
        "model_layer": "3n/4", "model_units": "top-64 intact PCs", "conditions": CONDITIONS, "head_seed": HEAD_SEED,
    })
    t0 = time.time()
    if args.eeg_run:
        with open(args.eeg_run) as fh:
            prior = json.load(fh)
        eeg = prior["results"]["eeg"]
        record["config"]["eeg_results_from"] = {"file": os.path.basename(args.eeg_run), "run_uuid": prior["run_uuid"]}
    else:
        eeg = eeg_part(os.path.expanduser(args.eeg_dir))
        eeg_record = dict(record, experiment=record["experiment"] + " (EEG part only)", results={"eeg": eeg},
                          run_uuid=str(uuid.uuid4()))
        eeg_record["duration_seconds"] = round(time.time() - t0, 1)
        print("saved EEG part", save_run(eeg_record, "exp23_eeg_part"), flush=True)
    if args.part == "eeg":
        return
    models = {m: model_part(m, args.prefer, args.gpu_dtype) for m in args.models}
    record["results"] = {"eeg": eeg, "models": models, "direction_agreement": agreement(eeg, models)}
    record["duration_seconds"] = round(time.time() - t0, 1)
    print("saved", save_run(record, "exp23_eeg_comparison"))


if __name__ == "__main__":
    main()
