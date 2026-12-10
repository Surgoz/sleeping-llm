"""
Experiment 11: Cross-Architecture Autonomous Recovery (Zero Intact Calibration),
Lesion-Depth Generalization, and Hyperparameter-Swept Alternative Baselines.

Directly addresses the final peer-review recommendations:
  1. Cross-Architecture Autonomous Recovery (4 models, 3 families: Pythia-70M,
     Pythia-160M, GPT-2, Qwen2.5-0.5B) on both Seen (M=10) and Unseen (M=10) prompts
     without ANY prior calibration on an intact execution.
  2. Lesion-Depth Shift Generalization on Qwen2.5-0.5B:
     Tests whether `AutonomousHomeostaticHook` (estimating token growth online from
     upstream layers) generalizes when the lesion window shifts across depths:
       - Mid-Early Lesion: L6..L15 (estimated from L1..L5)
       - Mid-Late Lesion:  L9..L20 (estimated from L3..L8)
       - Deep Lesion:      L12..L23 (estimated from L6..L11)
       - Terminal Lesion:  L16..L23 (estimated from L10..L15)
  3. Hyperparameter-Tuned Alternative Baselines (Fair Budget Comparison):
     Sweeps hyperparameter grids for:
       - RMSNorm Rescaling: target RMS in {1.0, 5.0, 10.0, 25.0, 50.0}
       - Activation Clipping + Rescaling: clip threshold in {2.0, 5.0, 15.0, 50.0, 150.0}
       - Fixed Per-Layer Gain: multiplier in {2.0, 5.0, 10.0, 15.0, 20.0, 22.5}
     Reports the BEST achievable NLL and Top-1 across the entire grid for each baseline.
"""

import os
import sys
import json
import time
import uuid
import importlib
from datetime import datetime
import numpy as np
import torch

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.coma.hooks import (
    ComaHook,
    get_sublayer_modules,
    CalibratedHomeostaticHook,
    calibrate_layer_norm_ratios,
    AdaptiveAutonomousHomeostaticHook,
    TunableBaselineHook,
    attach_upstream_growth_estimator,
)

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
SEEN_BATTERY = exp10.SEEN_BATTERY
UNSEEN_OOD_BATTERY = exp10.UNSEEN_OOD_BATTERY
ALL_20_PROMPTS = SEEN_BATTERY + UNSEEN_OOD_BATTERY
evaluate_custom_battery = exp10.evaluate_custom_battery


def run_experiment_11():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 100)
    print("🚀 Experiment 11: Cross-Architecture Autonomous Recovery, Depth Shift & Tuned Baselines")
    print(f"Run UUID:  {run_uuid}")
    print(f"Timestamp: {now.isoformat()}")
    print("=" * 100)

    results = {
        "experiment": "11_cross_arch_autonomous_and_tuned_baselines",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "part1_cross_architecture_autonomous_recovery_20_prompts": {},
        "part2_lesion_depth_shift_generalization": {},
        "part3_hyperparameter_tuned_baselines": {},
    }

    # =========================================================================
    # PART 1: Cross-Architecture Autonomous Recovery Across All 4 Models (20 Prompts)
    # =========================================================================
    print("\n[Part 1] Evaluating Autonomous Recovery (Zero Intact Calibration) Across 4 Models on All 20 Prompts...")
    model_specs = [
        {"id": "EleutherAI/pythia-70m",  "dtype": torch.float32, "family": "Pythia (Parallel RoPE LN)"},
        {"id": "EleutherAI/pythia-160m", "dtype": torch.float32, "family": "Pythia (Parallel RoPE LN)"},
        {"id": "gpt2",                   "dtype": torch.float32, "family": "GPT-2 (Serial AbsPos LN)"},
        {"id": "Qwen/Qwen2.5-0.5B",      "dtype": torch.float16, "family": "Qwen2.5 (Serial GQA SwiGLU RMSNorm)"},
    ]

    cross_auto_results = {}
    for spec in model_specs:
        mid = spec["id"]
        tok = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        mdl = AutoModelForCausalLM.from_pretrained(
            mid,
            torch_dtype=spec["dtype"],
            low_cpu_mem_usage=True,
            local_files_only=True,
        ).to(device)
        mdl.eval()

        blocks, _, _ = get_sublayer_modules(mdl)
        n_layers = len(blocks)
        half = n_layers // 2
        late_indices = list(range(half, n_layers))
        obs_start = max(1, half // 2)
        obs_end = half

        # 1. Intact on 20 prompts
        ev_intact = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)

        # 2. Coma (alpha=0.05) on 20 prompts
        c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
        for h, idx in zip(c_hooks, late_indices):
            h.register(blocks[idx])
        ev_coma = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)

        # 3. Calibrated Homeostatic Hook (with 1-sentence prior calibration)
        sink_r, tok_r = calibrate_layer_norm_ratios(mdl, tok, blocks, 0, n_layers, device)
        # Wait: calibrate_layer_norm_ratios must run on intact model! Remove coma hooks temporarily
        for h in c_hooks:
            h.remove()
        sink_r, tok_r = calibrate_layer_norm_ratios(mdl, tok, blocks, 0, n_layers, device)
        for h, idx in zip(c_hooks, late_indices):
            h.register(blocks[idx])

        cal_hooks = [CalibratedHomeostaticHook(g_sink=sink_r[idx], g_tok=tok_r[idx]) for idx in late_indices]
        for ch, idx in zip(cal_hooks, late_indices):
            ch.register(blocks[idx])
        ev_cal = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)
        for ch in cal_hooks:
            ch.remove()

        # 4. Autonomous Homeostatic Hook (ZERO prior intact calibration)
        tracker, obs_handles = attach_upstream_growth_estimator(blocks, obs_start, obs_end)
        auto_hooks = [AdaptiveAutonomousHomeostaticHook(upstream_tracker=tracker) for _ in late_indices]
        for ah, idx in zip(auto_hooks, late_indices):
            ah.register(blocks[idx])
        ev_auto = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)

        for ah in auto_hooks:
            ah.remove()
        for oh in obs_handles:
            oh.remove()
        for h in c_hooks:
            h.remove()

        auto_rec_pct = round(
            100.0 * (ev_coma["nll_mean"] - ev_auto["nll_mean"]) /
            max(1e-6, (ev_coma["nll_mean"] - ev_intact["nll_mean"])),
            2
        )

        cross_auto_results[mid] = {
            "family": spec["family"],
            "n_layers": n_layers,
            "lesion_layers": f"L{half}-L{n_layers-1}",
            "upstream_estimation_layers": f"L{obs_start}-L{obs_end-1}",
            "estimated_online_growth": round(tracker.get("online_tok_growth", 1.0), 4),
            "intact_20_prompts": ev_intact,
            "coma_20_prompts": ev_coma,
            "calibrated_20_prompts": ev_cal,
            "autonomous_20_prompts": ev_auto,
            "autonomous_relative_nll_recovery_pct": auto_rec_pct,
        }

        print(
            f"  * {mid:<24} ({n_layers:>2}L) | "
            f"Intact NLL={ev_intact['nll_mean']:>5.2f} (Top1={ev_intact['top1_mean']*100:>4.1f}%) | "
            f"Coma={ev_coma['nll_mean']:>5.2f} | "
            f"Calibrated={ev_cal['nll_mean']:>5.2f} (Top1={ev_cal['top1_mean']*100:>4.1f}%) | "
            f"Autonomous={ev_auto['nll_mean']:>5.2f} (Top1={ev_auto['top1_mean']*100:>4.1f}%, {auto_rec_pct:>5.1f}% NLL rec)"
        )

        if mid != "Qwen/Qwen2.5-0.5B":
            del mdl
            torch.cuda.empty_cache()
        else:
            qwen_mdl = mdl
            qwen_tok = tok

    results["part1_cross_architecture_autonomous_recovery_20_prompts"] = cross_auto_results

    # =========================================================================
    # PART 2: Lesion-Depth Shift Generalization on Qwen2.5-0.5B (20 Prompts)
    # =========================================================================
    print("\n[Part 2] Evaluating Autonomous Recovery Under Shifted Lesion Depths on Qwen2.5-0.5B...")
    qwen_blocks, _, _ = get_sublayer_modules(qwen_mdl)
    depth_windows = [
        {"name": "Mid_Early_L6_L15",  "lesion": list(range(6, 16)),  "obs": (1, 6)},
        {"name": "Mid_Late_L9_L20",   "lesion": list(range(9, 21)),  "obs": (3, 9)},
        {"name": "Deep_Half_L12_L23", "lesion": list(range(12, 24)), "obs": (6, 12)},
        {"name": "Terminal_L16_L23",  "lesion": list(range(16, 24)), "obs": (10, 16)},
    ]
    depth_shift_results = {}

    for win in depth_windows:
        l_idxs = win["lesion"]
        o_start, o_end = win["obs"]

        c_hooks = [ComaHook(damping_factor=0.05) for _ in l_idxs]
        for h, idx in zip(c_hooks, l_idxs):
            h.register(qwen_blocks[idx])
        ev_coma = evaluate_custom_battery(qwen_mdl, qwen_tok, ALL_20_PROMPTS, device)

        tracker, obs_handles = attach_upstream_growth_estimator(qwen_blocks, o_start, o_end)
        auto_hooks = [AdaptiveAutonomousHomeostaticHook(upstream_tracker=tracker) for _ in l_idxs]
        for ah, idx in zip(auto_hooks, l_idxs):
            ah.register(qwen_blocks[idx])
        ev_auto = evaluate_custom_battery(qwen_mdl, qwen_tok, ALL_20_PROMPTS, device)

        for ah in auto_hooks:
            ah.remove()
        for oh in obs_handles:
            oh.remove()
        for h in c_hooks:
            h.remove()

        depth_shift_results[win["name"]] = {
            "lesion_layers": f"L{l_idxs[0]}-L{l_idxs[-1]}",
            "upstream_obs_layers": f"L{o_start}-L{o_end-1}",
            "coma": ev_coma,
            "autonomous_recovery": ev_auto,
        }
        print(
            f"  * {win['name']:<20} (Lesion L{l_idxs[0]:>2}-L{l_idxs[-1]:<2}, Est L{o_start}-L{o_end-1}) | "
            f"Coma NLL={ev_coma['nll_mean']:>6.2f} (Top1={ev_coma['top1_mean']*100:>4.1f}%) -> "
            f"Autonomous NLL={ev_auto['nll_mean']:>5.2f} (Top1={ev_auto['top1_mean']*100:>4.1f}%, Top5={ev_auto['top5_mean']*100:>4.1f}%)"
        )

    results["part2_lesion_depth_shift_generalization"] = depth_shift_results

    # =========================================================================
    # PART 3: Hyperparameter-Swept Alternative Baselines (Fair Budget Control)
    # =========================================================================
    print("\n[Part 3] Hyperparameter Grid Search for Alternative Baselines on Qwen2.5-0.5B (L12-L23, alpha=0.05)...")
    late_indices = list(range(12, 24))

    grids = {
        "rmsnorm_target": [1.0, 5.0, 10.0, 25.0, 50.0],
        "clip_and_rescale": [2.0, 5.0, 15.0, 50.0, 150.0],
        "fixed_gain": [2.0, 5.0, 10.0, 15.0, 20.0, 22.5],
    }

    tuned_baselines = {}
    for fam, vals in grids.items():
        best_ev = None
        best_p = None
        all_runs = {}
        for p_val in vals:
            c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
            b_hooks = [TunableBaselineHook(fam, p_val) for _ in late_indices]
            for ch, bh, idx in zip(c_hooks, b_hooks, late_indices):
                ch.register(qwen_blocks[idx])
                bh.register(qwen_blocks[idx])
            ev = evaluate_custom_battery(qwen_mdl, qwen_tok, ALL_20_PROMPTS, device)
            for bh, ch in zip(b_hooks, c_hooks):
                bh.remove()
                ch.remove()
            all_runs[str(p_val)] = ev
            if best_ev is None or ev["nll_mean"] < best_ev["nll_mean"]:
                best_ev = ev
                best_p = p_val
        tuned_baselines[fam] = {
            "best_hyperparameter": best_p,
            "best_result": best_ev,
            "grid_results": all_runs,
        }
        print(
            f"  * Best {fam:<18} (param={best_p:<5}) | "
            f"NLL: {best_ev['nll_mean']:>6.2f} | "
            f"Top-1: {best_ev['top1_mean']*100:>5.1f}% | Top-5: {best_ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {best_ev['gen_bigram_rep_mean']*100:>5.1f}%"
        )

    results["part3_hyperparameter_tuned_baselines"] = tuned_baselines
    results["duration_seconds"] = round(time.time() - start_time, 2)

    out_path = f"experiments/results/run_exp11_autonomous_cross_arch_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print(f"✅ Experiment 11 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 100)


if __name__ == "__main__":
    run_experiment_11()
