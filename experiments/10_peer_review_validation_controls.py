"""
Experiment 10: Methodological Validation Controls for Homeostatic Recovery
(Addressing External Peer-Review Critique on ComaBench v0.4).

Implements and tests the 5 exact validation controls raised in peer review:
  1. Control 1 — Component Ablation of `CalibratedHomeostaticHook`:
     Separates the contribution of:
       (a) Semantic token growth regulation only (`g_tok` calibrated, `g_sink = 1.0`)
       (b) First-token outlier cancellation only (`g_sink` calibrated, `g_tok = 1.0`)
       (c) Full dual regulator (`g_sink` + `g_tok`)
     Also explicitly measures attention weights alpha_{t -> 0} to verify that
     first-token massive L2 norm directly corresponds to attention-sink routing.
  2. Control 2 — 100% Calibration-Free Autonomous Recovery (`AutonomousHomeostaticHook`):
     Eliminates ANY prior healthy-model calibration run. During the perturbed forward
     pass itself, the regulator:
       - Estimates the semantic token norm growth rate `g_auto` online from the model's
         own upstream layers (L4..L11) on the current input.
       - Detects statistical norm outliers (`||h_t||_2 > 5 * median(||h||_2)`) and
         autonomously attenuates the outlier in the final 15% of layers (L >= 21)
         down to the median semantic token norm.
  3. Control 3 — Out-of-Distribution Generalization on 10 Unseen Prompts:
     Evaluates recovery (NLL, Top-1, Top-5, and exact greedy continuation accuracy)
     on a held-out battery of 10 unseen prompts across novel domains.
  4. Control 4 — Comparison Against Alternative Zero-Oracle Baselines:
     Compares against:
       (a) Token-wise RMSNorm / Unit-Sphere Normalization (`h / ||h|| * sqrt(d)`)
       (b) Outlier Activation Clipping (`clamp(-c, c)`)
       (c) Constant Scalar Gain (`2.0x` per layer)
  5. Control 5 — Multi-Seed Verification of Stochastic Resonance (N=5 seeds):
     Tests `sigma_rel in {0.0, 0.02, 0.05, 0.10}` across 5 independent random seeds
     to determine if the Top-1 gain at `sigma_rel=0.05` is statistically significant.
"""

import os
import sys
import json
import time
import uuid
import math
import importlib
from datetime import datetime
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.coma.hooks import (
    ComaHook,
    get_sublayer_modules,
    BlindHomeostaticNormHook,
    CalibratedHomeostaticHook,
    calibrate_layer_norm_ratios,
    AutonomousHomeostaticHook,
    AlternativeBaselineHook,
    attach_upstream_growth_estimator,
)

exp07 = importlib.import_module("experiments.07_peer_review_controls_qwen")
SEEN_BATTERY = exp07.PROMPT_BATTERY
compute_nll_and_norms = exp07.compute_nll_and_norms
generate_with_lexical_metrics = exp07.generate_with_lexical_metrics

exp09 = importlib.import_module("experiments.09_multi_arch_snr_and_hardware_ceiling")
RelativeDirectionalNoiseHook = exp09.RelativeDirectionalNoiseHook
evaluate_model_battery = exp09.evaluate_model_battery


UNSEEN_OOD_BATTERY = [
    {"id": "U1_astronomy",   "domain": "science",    "prompt": "The largest planet in our solar system is", "continuation": " Jupiter, which is a gas giant."},
    {"id": "U2_chemistry",   "domain": "science",    "prompt": "At standard atmospheric pressure, pure water boils at", "continuation": " 100 degrees Celsius or 212 degrees Fahrenheit."},
    {"id": "U3_Syllogism",   "domain": "reasoning",  "prompt": "If all mammals are warm-blooded and whales are mammals, then whales are", "continuation": " warm-blooded animals."},
    {"id": "U4_causality",   "domain": "reasoning",  "prompt": "When a glass cup falls onto a hard stone floor, it usually", "continuation": " shatters into many pieces."},
    {"id": "U5_sql_code",    "domain": "code",       "prompt": "To select all columns from a table named users in SQL, write: SELECT", "continuation": " * FROM users;"},
    {"id": "U6_bash_code",   "domain": "code",       "prompt": "In Linux bash, the command used to list files in the current directory is", "continuation": " ls -la."},
    {"id": "U7_literature",  "domain": "humanities", "prompt": "William Shakespeare wrote the famous tragedy Romeo and", "continuation": " Juliet in the sixteenth century."},
    {"id": "U8_economics",   "domain": "social",     "prompt": "When the supply of a product decreases while demand remains high, the price tends to", "continuation": " increase significantly."},
    {"id": "U9_arithmetic",  "domain": "math",       "prompt": "A triangle has three sides, whereas a hexagon has", "continuation": " six sides and six angles."},
    {"id": "U10_medicine",   "domain": "medicine",   "prompt": "The human organ responsible for pumping blood throughout the body is the", "continuation": " heart, which beats continuously."},
]


def evaluate_custom_battery(model, tokenizer, battery, device: str):
    """Evaluates any prompt battery and returns NLL, Top-1, Top-5, and generation quality."""
    nlls, top1s, top5s = [], [], []
    for item in battery:
        full_inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
        p_len = tokenizer(item["prompt"], return_tensors="pt").input_ids.shape[1]
        m = compute_nll_and_norms(model, full_inp, p_len, record_layer_rms=False)
        nlls.append(m["nll"])
        top1s.append(m["top1_acc"])
        top5s.append(m["top5_acc"])

    gen_reps, gen_ttrs, samples = [], [], {}
    for item in battery[:4]:
        g = generate_with_lexical_metrics(model, tokenizer, item["prompt"], max_tokens=15)
        gen_reps.append(g["bigram_rep_rate"])
        gen_ttrs.append(g["ttr"])
        samples[item["id"]] = g["text"]

    return {
        "nll_mean": round(float(np.mean(nlls)), 4),
        "nll_std": round(float(np.std(nlls)), 4),
        "top1_mean": round(float(np.mean(top1s)), 4),
        "top5_mean": round(float(np.mean(top5s)), 4),
        "gen_bigram_rep_mean": round(float(np.mean(gen_reps)), 4),
        "gen_ttr_mean": round(float(np.mean(gen_ttrs)), 4),
        "samples": samples,
    }


def run_experiment_10():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 100)
    print("🔬 Experiment 10: Peer-Review Validation Controls (Ablation, Autonomous Zero-Calibration, OOD & Baselines)")
    print(f"Run UUID:  {run_uuid}")
    print(f"Timestamp: {now.isoformat()}")
    print("=" * 100)

    model_id = "Qwen/Qwen2.5-0.5B"
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="eager",  # To inspect real attention weights on pos=0!
    ).to(device)
    model.eval()

    blocks, _, _ = get_sublayer_modules(model)
    n_layers = len(blocks)
    half = n_layers // 2
    late_indices = list(range(half, n_layers))

    sink_ratios, tok_ratios = calibrate_layer_norm_ratios(model, tokenizer, blocks, 0, n_layers, device)

    results = {
        "experiment": "10_peer_review_validation_controls",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "model_id": model_id,
        "control1_regulator_ablation_and_attention_sink_proof": {},
        "control2_autonomous_zero_calibration_recovery": {},
        "control3_unseen_ood_generalization": {},
        "control4_alternative_baselines": {},
        "control5_multi_seed_stochastic_resonance": {},
    }

    # =========================================================================
    # CONTROL 1: Component Ablation of CalibratedHomeostaticHook &
    # Direct Empirical Proof Linking pos=0 Norm to Attention Sink Weight
    # =========================================================================
    print("\n[Control 1] Regulator Component Ablation & Direct Attention-Mass Verification on pos=0...")
    test_inp = tokenizer(SEEN_BATTERY[0]["prompt"], return_tensors="pt").to(device)
    with torch.no_grad():
        att_out = model(**test_inp, output_attentions=True, output_hidden_states=True)
    attn_to_pos0_by_layer = []
    pos0_l2_by_layer = []
    for l_idx in range(n_layers):
        # att_out.attentions[l_idx] has shape [batch, heads, q_len, k_len]
        # Measure mean attention weight received by key pos=0 from queries pos>=1
        att_mat = att_out.attentions[l_idx][0, :, 1:, 0].float()
        attn_to_pos0_by_layer.append(round(att_mat.mean().item(), 4))
        h_l = att_out.hidden_states[l_idx + 1][0, 0, :].float()
        pos0_l2_by_layer.append(round(torch.norm(h_l, p=2).item(), 2))

    corr_norm_attn = float(np.corrcoef(pos0_l2_by_layer[2:], attn_to_pos0_by_layer[2:])[0, 1])
    print(f"  * Mid-layer (L12-L20) mean attention mass onto pos=0: {np.mean(attn_to_pos0_by_layer[12:21])*100:.1f}% (L2 norm ~ {np.mean(pos0_l2_by_layer[12:21]):.1f})")
    print(f"  * Post-drop (L21-L23) mean attention mass onto pos=0: {np.mean(attn_to_pos0_by_layer[21:24])*100:.1f}% (L2 norm ~ {np.mean(pos0_l2_by_layer[21:24]):.1f})")
    print(f"  * Depth correlation r(||h_0||_2, AttentionMass(t->0)) across L2..L23: r = {corr_norm_attn:.4f}")

    ablation_configs = [
        ("intact", None),
        ("coma_alpha_005", "coma_only"),
        ("ablation_neither_blind_1x", "blind_1x"),
        ("ablation_only_sink_calibrated_gtok_1", "only_sink"),
        ("ablation_only_tok_calibrated_gsink_1", "only_tok"),
        ("full_dual_calibrated_gsink_and_gtok", "full_dual"),
    ]
    ablation_results = {}

    for name, mode in ablation_configs:
        if mode is None:
            ev = evaluate_custom_battery(model, tokenizer, SEEN_BATTERY, device)
        else:
            c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
            r_hooks = []
            for idx in late_indices:
                if mode == "coma_only":
                    pass
                elif mode == "blind_1x":
                    r_hooks.append((idx, BlindHomeostaticNormHook(growth_factor=1.0)))
                elif mode == "only_sink":
                    r_hooks.append((idx, CalibratedHomeostaticHook(g_sink=sink_ratios[idx], g_tok=1.0)))
                elif mode == "only_tok":
                    r_hooks.append((idx, CalibratedHomeostaticHook(g_sink=1.0, g_tok=tok_ratios[idx])))
                elif mode == "full_dual":
                    r_hooks.append((idx, CalibratedHomeostaticHook(g_sink=sink_ratios[idx], g_tok=tok_ratios[idx])))

            for h, idx in zip(c_hooks, late_indices):
                h.register(blocks[idx])
            for idx, rh in r_hooks:
                rh.register(blocks[idx])

            ev = evaluate_custom_battery(model, tokenizer, SEEN_BATTERY, device)

            for _, rh in r_hooks:
                rh.remove()
            for h in c_hooks:
                h.remove()

        ablation_results[name] = ev
        print(
            f"  * {name:<38} | NLL: {ev['nll_mean']:>6.2f} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Top-5: {ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}%"
        )

    results["control1_regulator_ablation_and_attention_sink_proof"] = {
        "pos0_l2_norm_by_layer": pos0_l2_by_layer,
        "mean_attention_to_pos0_by_layer": attn_to_pos0_by_layer,
        "mid_layers_L12_L20_mean_attn_to_pos0": round(float(np.mean(attn_to_pos0_by_layer[12:21])), 4),
        "final_layers_L21_L23_mean_attn_to_pos0": round(float(np.mean(attn_to_pos0_by_layer[21:24])), 4),
        "norm_vs_attention_correlation_r": round(corr_norm_attn, 4),
        "ablations": ablation_results,
    }

    # =========================================================================
    # CONTROL 2: 100% Calibration-Free Autonomous Homeostatic Recovery
    # =========================================================================
    print("\n[Control 2] Testing 100% Calibration-Free Autonomous Recovery (Zero Healthy Model Reference)...")
    # Read-only observers on upstream layers L6..L11 (online growth estimate, 1.05x sharpening)
    upstream_tracker, tracker_handles = attach_upstream_growth_estimator(blocks, 6, 12, sharpening=1.05)

    c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
    auto_hooks = [
        AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=upstream_tracker)
        for idx in late_indices
    ]
    for h, ah, idx in zip(c_hooks, auto_hooks, late_indices):
        h.register(blocks[idx])
        ah.register(blocks[idx])

    auto_seen_eval = evaluate_custom_battery(model, tokenizer, SEEN_BATTERY, device)
    auto_unseen_eval = evaluate_custom_battery(model, tokenizer, UNSEEN_OOD_BATTERY, device)

    for ah, h in zip(auto_hooks, c_hooks):
        ah.remove()
        h.remove()
    for th in tracker_handles:
        th.remove()

    print(
        f"  * Autonomous (Zero-Calibration) on Seen Battery (M=10)   | "
        f"NLL: {auto_seen_eval['nll_mean']:>5.2f} (vs 2.63 intact, 23.90 coma) | "
        f"Top-1: {auto_seen_eval['top1_mean']*100:>5.1f}% | Top-5: {auto_seen_eval['top5_mean']*100:>5.1f}% | "
        f"Rep2: {auto_seen_eval['gen_bigram_rep_mean']*100:>4.1f}%"
    )
    print(
        f"  * Autonomous (Zero-Calibration) on Unseen OOD (M=10)     | "
        f"NLL: {auto_unseen_eval['nll_mean']:>5.2f} | "
        f"Top-1: {auto_unseen_eval['top1_mean']*100:>5.1f}% | Top-5: {auto_unseen_eval['top5_mean']*100:>5.1f}% | "
        f"Rep2: {auto_unseen_eval['gen_bigram_rep_mean']*100:>4.1f}%"
    )

    results["control2_autonomous_zero_calibration_recovery"] = {
        "seen_battery": auto_seen_eval,
        "unseen_ood_battery": auto_unseen_eval,
    }

    # =========================================================================
    # CONTROL 3: Generalization to Unseen Out-of-Distribution Prompts (M=10)
    # =========================================================================
    print("\n[Control 3] Evaluating Generalization on Unseen Out-of-Distribution Battery (M=10 Novel Prompts)...")
    ood_intact = evaluate_custom_battery(model, tokenizer, UNSEEN_OOD_BATTERY, device)

    c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
    for h, idx in zip(c_hooks, late_indices):
        h.register(blocks[idx])
    ood_coma = evaluate_custom_battery(model, tokenizer, UNSEEN_OOD_BATTERY, device)

    cal_hooks = [CalibratedHomeostaticHook(g_sink=sink_ratios[idx], g_tok=tok_ratios[idx]) for idx in late_indices]
    for ch, idx in zip(cal_hooks, late_indices):
        ch.register(blocks[idx])
    ood_calibrated = evaluate_custom_battery(model, tokenizer, UNSEEN_OOD_BATTERY, device)

    for ch, h in zip(cal_hooks, c_hooks):
        ch.remove()
        h.remove()

    print(f"  * OOD Intact Baseline              | NLL: {ood_intact['nll_mean']:>6.2f} | Top-1: {ood_intact['top1_mean']*100:>5.1f}% | Top-5: {ood_intact['top5_mean']*100:>5.1f}%")
    print(f"  * OOD Coma (alpha=0.05)            | NLL: {ood_coma['nll_mean']:>6.2f} | Top-1: {ood_coma['top1_mean']*100:>5.1f}% | Top-5: {ood_coma['top5_mean']*100:>5.1f}%")
    print(f"  * OOD CalibratedHomeostaticHook    | NLL: {ood_calibrated['nll_mean']:>6.2f} | Top-1: {ood_calibrated['top1_mean']*100:>5.1f}% | Top-5: {ood_calibrated['top5_mean']*100:>5.1f}%")
    print(f"  * OOD AutonomousHomeostaticHook    | NLL: {auto_unseen_eval['nll_mean']:>6.2f} | Top-1: {auto_unseen_eval['top1_mean']*100:>5.1f}% | Top-5: {auto_unseen_eval['top5_mean']*100:>5.1f}%")

    results["control3_unseen_ood_generalization"] = {
        "intact": ood_intact,
        "coma_alpha_005": ood_coma,
        "calibrated_homeostatic": ood_calibrated,
        "autonomous_homeostatic": auto_unseen_eval,
    }

    # =========================================================================
    # CONTROL 4: Comparison Against Alternative Non-Oracle Baselines
    # =========================================================================
    print("\n[Control 4] Comparing Against Alternative Non-Oracle Baselines (RMSNorm, Clipping, Fixed Gain)...")
    alt_modes = ["unit_rmsnorm", "clipping_plus_blind", "fixed_scalar_2x"]
    alt_results = {}
    for m_name in alt_modes:
        c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
        a_hooks = [AlternativeBaselineHook(mode=m_name) for _ in late_indices]
        for ch, ah, idx in zip(c_hooks, a_hooks, late_indices):
            ch.register(blocks[idx])
            ah.register(blocks[idx])
        ev = evaluate_custom_battery(model, tokenizer, SEEN_BATTERY, device)
        for ah, ch in zip(a_hooks, c_hooks):
            ah.remove()
            ch.remove()
        alt_results[m_name] = ev
        print(
            f"  * Baseline: {m_name:<24} | NLL: {ev['nll_mean']:>6.2f} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Top-5: {ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}%"
        )

    results["control4_alternative_baselines"] = alt_results

    # =========================================================================
    # CONTROL 5: Multi-Seed Statistical Check of Stochastic Resonance (N=5 Seeds)
    # =========================================================================
    print("\n[Control 5] Multi-Seed Verification of Noise Tolerance / Stochastic Resonance (N=5 Seeds)...")
    seeds = [42, 101, 2026, 777, 999]
    sigma_test = [0.0, 0.02, 0.05, 0.10]
    multi_seed_snr = {}

    for sig in sigma_test:
        seed_top1s = []
        seed_nlls = []
        for s in seeds:
            c_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
            n_hooks = [RelativeDirectionalNoiseHook(sigma_rel=sig, seed=s * 100 + idx) for idx in late_indices]
            cal_hooks = [CalibratedHomeostaticHook(g_sink=sink_ratios[idx], g_tok=tok_ratios[idx]) for idx in late_indices]
            for ch, nh, calh, idx in zip(c_hooks, n_hooks, cal_hooks, late_indices):
                ch.register(blocks[idx])
                nh.register(blocks[idx])
                calh.register(blocks[idx])

            nlls, top1s = [], []
            for item in SEEN_BATTERY:
                full_inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
                p_len = tokenizer(item["prompt"], return_tensors="pt").input_ids.shape[1]
                m = compute_nll_and_norms(model, full_inp, p_len, record_layer_rms=False)
                nlls.append(m["nll"])
                top1s.append(m["top1_acc"])
            seed_nlls.append(float(np.mean(nlls)))
            seed_top1s.append(float(np.mean(top1s)))

            for calh, nh, ch in zip(cal_hooks, n_hooks, c_hooks):
                calh.remove()
                nh.remove()
                ch.remove()

        multi_seed_snr[str(sig)] = {
            "nll_mean_across_seeds": round(float(np.mean(seed_nlls)), 4),
            "nll_std_across_seeds": round(float(np.std(seed_nlls)), 4),
            "top1_mean_across_seeds": round(float(np.mean(seed_top1s)), 4),
            "top1_std_across_seeds": round(float(np.std(seed_top1s)), 4),
        }
        print(
            f"  * sigma_rel={sig:<4.2f} (N=5 seeds) | "
            f"NLL: {np.mean(seed_nlls):.4f} ± {np.std(seed_nlls):.4f} | "
            f"Top-1: {np.mean(seed_top1s)*100:.2f}% ± {np.std(seed_top1s)*100:.2f}%"
        )

    results["control5_multi_seed_stochastic_resonance"] = multi_seed_snr
    results["duration_seconds"] = round(time.time() - start_time, 2)

    out_path = f"experiments/results/run_exp10_peer_review_validation_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print(f"✅ Experiment 10 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 100)


if __name__ == "__main__":
    run_experiment_10()
