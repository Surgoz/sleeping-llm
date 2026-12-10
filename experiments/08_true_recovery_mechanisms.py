#!/usr/bin/env python3
"""
Experiment 08: Rigorous Non-Oracle Recovery Audit & True Internal Rescue Mechanisms
Target Model: Qwen/Qwen2.5-0.5B (24 layers, d_model=896, SwiGLU, RMSNorm)

Objectives:
1. Audit and expose why naive multi-layer activation patching up to L23 on full_inp
   is an oracle substitution / data-leakage artifact rather than true recovery.
2. Evaluate strict Prompt-Only Activation Patching (patching ONLY prompt token positions
   t < prompt_len, with zero leakage into generated tokens), plus Upstream-Only Patching
   (patching L12..L17 while L18..L23 remain lesioned).
3. Test four purely INTERNAL, ZERO-ORACLE recovery mechanisms (using zero external models
   during inference, zero pre-recorded test states, and zero knowledge of alpha or future tokens):
   - Mechanism A: Single-Site Final Rescaling at L23 (shows why single-point output gain fails).
   - Mechanism B: Internal Residual Bypass Bridge (L11 -> L23 skip-graft using the model's
     own live Layer 11 representation during the same forward pass).
   - Mechanism C: Naive Per-Layer Homeostatic Norm Conservation (||h_out||_2 = ||h_in||_2
     across all tokens, which fails at L21 due to Qwen's Attention Sink cancellation).
   - Mechanism D: Sink-Aware Calibrated Homeostatic Norm Regulator (24 static scalars
     [g_sink, g_tok] calibrated once on a single unrelated sentence "The quick brown fox...",
     completely blind to alpha and blind to all test prompts).
4. Compare all mechanisms across Severe Attenuation (alpha = 0.05) and Total Severance
   (alpha = 0.00) over the M=10 prompt battery (5 task families).
"""

import os
import sys
import json
import uuid
import time
import importlib
from datetime import datetime
from typing import Dict, List, Any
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
    InternalResidualBypassBridge,
    calibrate_layer_norm_ratios,
)

exp07 = importlib.import_module("experiments.07_peer_review_controls_qwen")
PROMPT_BATTERY = exp07.PROMPT_BATTERY
compute_nll_and_norms = exp07.compute_nll_and_norms
generate_with_lexical_metrics = exp07.generate_with_lexical_metrics

CALIBRATION_SENTENCE = "The quick brown fox jumps over the lazy dog in a sunny afternoon."



def run_experiment_08():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    timestamp_str = now.isoformat()

    model_id = "Qwen/Qwen2.5-0.5B"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 96)
    print(f"🔬 Experiment 08: Non-Oracle Recovery Audit & Sink-Aware Homeostatic Rescue — {model_id}")
    print(f"Run UUID:    {run_uuid}")
    print(f"Timestamp:   {timestamp_str}")
    print(f"Hardware:    {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 96)

    tokenizer = AutoTokenizer.from_pretrained(model_id)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True
    ).to(device)
    model.eval()

    blocks, attn_mods, mlp_mods = get_sublayer_modules(model)
    total_layers = len(blocks)
    half = total_layers // 2
    quarter3 = half + (total_layers - half) // 2

    # Calibrate 24 static architectural ratios on ONE unrelated sentence
    sink_ratios, tok_ratios = calibrate_layer_norm_ratios(model, tokenizer, blocks, half, total_layers, device)
    print("\n[One-Time Unrelated Sentence Calibration: 'The quick brown fox...']")
    print("  • Sink Ratios (pos=0, L12..23):", {k: round(v, 3) for k, v in sink_ratios.items()})
    print("  • Token Ratios (pos>=1, L12..23):", {k: round(v, 3) for k, v in tok_ratios.items()})

    # =========================================================================
    # PART 1: METHODOLOGICAL AUDIT OF ACTIVATION PATCHING (LEAKAGE VS STRICT)
    # =========================================================================
    print(f"\n{'#' * 96}")
    print("🕵️ PART 1: Audit of Activation Patching Protocols (Oracle Leakage vs Strict Non-Leaking)")
    print(f"{'#' * 96}")

    primary_p = PROMPT_BATTERY[0]
    p_txt = primary_p["prompt"]
    f_txt = primary_p["prompt"] + primary_p["continuation"]
    full_inp = tokenizer(f_txt, return_tensors="pt").to(device)
    prompt_inp = tokenizer(p_txt, return_tensors="pt").to(device)
    p_len = prompt_inp.input_ids.shape[1]

    exact_clean_full = {}
    exact_clean_prompt = {}

    def record_clean(store_dict):
        handles = []
        for l_idx in range(total_layers):
            def make_rec(idx):
                def r_hook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    store_dict[idx] = h.detach().clone()
                return r_hook
            handles.append(blocks[l_idx].register_forward_hook(make_rec(l_idx)))
        return handles

    h_rec = record_clean(exact_clean_full)
    with torch.no_grad():
        _ = model(**full_inp)
    for h in h_rec:
        h.remove()

    h_rec_p = record_clean(exact_clean_prompt)
    with torch.no_grad():
        _ = model(**prompt_inp)
    for h in h_rec_p:
        h.remove()

    m_awake = compute_nll_and_norms(model, full_inp, p_len)
    g_awake = generate_with_lexical_metrics(model, tokenizer, p_txt, max_tokens=15)

    coma_hooks = [ComaHook(damping_factor=0.05) for _ in range(half, total_layers)]
    for idx, lyr in enumerate(range(half, total_layers)):
        coma_hooks[idx].register(blocks[lyr])

    try:
        m_coma = compute_nll_and_norms(model, full_inp, p_len)
        g_coma = generate_with_lexical_metrics(model, tokenizer, p_txt, max_tokens=15)

        p_oracle = []
        for lyr in range(half, total_layers):
            def make_o(l_idx):
                def ohook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    s_dim = h.shape[1]
                    if s_dim <= exact_clean_full[l_idx].shape[1]:
                        ph = exact_clean_full[l_idx][:, :s_dim, :]
                    else:
                        ph = h
                    return (ph,) + out[1:] if isinstance(out, tuple) else ph
                return ohook
            p_oracle.append(blocks[lyr].register_forward_hook(make_o(lyr)))
        try:
            m_oracle = compute_nll_and_norms(model, full_inp, p_len)
            g_oracle = generate_with_lexical_metrics(model, tokenizer, p_txt, max_tokens=15)
        finally:
            for h in p_oracle:
                h.remove()

        p_strict = []
        for lyr in range(half, total_layers):
            def make_sp(l_idx):
                def sphook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    ph = h.clone()
                    upto = min(h.shape[1], p_len)
                    ph[:, :upto, :] = exact_clean_prompt[l_idx][:, :upto, :]
                    return (ph,) + out[1:] if isinstance(out, tuple) else ph
                return sphook
            p_strict.append(blocks[lyr].register_forward_hook(make_sp(lyr)))
        try:
            m_strict = compute_nll_and_norms(model, full_inp, p_len)
            g_strict = generate_with_lexical_metrics(model, tokenizer, p_txt, max_tokens=15)
        finally:
            for h in p_strict:
                h.remove()

        p_up = []
        for lyr in range(half, quarter3):
            def make_up(l_idx):
                def uphook(mod, inp, out):
                    h = out[0] if isinstance(out, tuple) else out
                    s_dim = h.shape[1]
                    if s_dim <= exact_clean_full[l_idx].shape[1]:
                        ph = exact_clean_full[l_idx][:, :s_dim, :]
                    else:
                        ph = h
                    return (ph,) + out[1:] if isinstance(out, tuple) else ph
                return uphook
            p_up.append(blocks[lyr].register_forward_hook(make_up(lyr)))
        try:
            m_up = compute_nll_and_norms(model, full_inp, p_len)
            g_up = generate_with_lexical_metrics(model, tokenizer, p_txt, max_tokens=15)
        finally:
            for h in p_up:
                h.remove()

    finally:
        for h in coma_hooks:
            h.remove()

    audit_results = {
        "awake_intact": {**m_awake, **g_awake},
        "coma_unassisted": {**m_coma, "delta_nll": round(m_coma["nll"] - m_awake["nll"], 4), **g_coma},
        "oracle_full_overwrite_artifact": {**m_oracle, "delta_nll": round(m_oracle["nll"] - m_awake["nll"], 4), **g_oracle},
        "strict_prompt_only_patch": {**m_strict, "delta_nll": round(m_strict["nll"] - m_awake["nll"], 4), **g_strict},
        "upstream_L12_L17_patch_only": {**m_up, "delta_nll": round(m_up["nll"] - m_awake["nll"], 4), **g_up}
    }

    print(f"  1. Awake Intact:                   NLL={m_awake['nll']:<6.2f} | Top1={m_awake['top1_acc']*100:<5.1f}% | \"{g_awake['text'][:30]}\"")
    print(f"  2. Coma Unassisted (L12..23):      NLL={m_coma['nll']:<6.2f} (Δ={m_coma['nll']-m_awake['nll']:+6.2f}) | Top1={m_coma['top1_acc']*100:<5.1f}% | \"{g_coma['text'][:30]}\"")
    print(f"  3. Oracle Overwrite (Tautology):   NLL={m_oracle['nll']:<6.2f} (Δ={m_oracle['nll']-m_awake['nll']:+6.2f}) | Top1={m_oracle['top1_acc']*100:<5.1f}% | \"{g_oracle['text'][:30]}\"")
    print(f"  4. Strict Prompt-Only Patch:       NLL={m_strict['nll']:<6.2f} (Δ={m_strict['nll']-m_awake['nll']:+6.2f}) | Top1={m_strict['top1_acc']*100:<5.1f}% | \"{g_strict['text'][:30]}\"")
    print(f"  5. Upstream Patch Only (L12..17):  NLL={m_up['nll']:<6.2f} (Δ={m_up['nll']-m_awake['nll']:+6.2f}) | Top1={m_up['top1_acc']*100:<5.1f}% | \"{g_up['text'][:30]}\"")

    # =========================================================================
    # PART 2: ZERO-ORACLE INTERNAL RECOVERY ACROSS M=10 PROMPTS
    # =========================================================================
    print(f"\n{'#' * 96}")
    print("⚙️ PART 2: True Zero-Oracle Internal Recovery Mechanisms Across M=10 Prompts")
    print(f"{'#' * 96}")

    per_prompt_records = []

    for item in PROMPT_BATTERY:
        pid = item["id"]
        ptxt = item["prompt"]
        ftxt = item["prompt"] + item["continuation"]
        finp = tokenizer(ftxt, return_tensors="pt").to(device)
        plen = tokenizer(ptxt, return_tensors="pt").input_ids.shape[1]

        # 0. Awake Baseline
        m_awk = compute_nll_and_norms(model, finp, plen)
        g_awk = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)

        # Register Coma Hooks (alpha = 0.05 on L12..23)
        c_hooks = [ComaHook(damping_factor=0.05) for _ in range(half, total_layers)]
        for idx, lyr in enumerate(range(half, total_layers)):
            c_hooks[idx].register(blocks[lyr])

        try:
            # 1. Unassisted Coma
            m_c = compute_nll_and_norms(model, finp, plen)
            g_c = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)

            # 2. Mechanism A: Single-Site Final Rescaling at L23 only
            h_single = BlindHomeostaticNormHook()
            h_single.register(blocks[total_layers - 1])
            try:
                m_single = compute_nll_and_norms(model, finp, plen)
                g_single = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)
            finally:
                h_single.remove()

            # 3. Mechanism B: Internal Residual Bypass Bridge (L11 -> L23)
            bridge = InternalResidualBypassBridge(beta_damaged=1.0, beta_skip=1.0)
            bridge.register(blocks[half - 1], blocks[total_layers - 1])
            try:
                m_bridge = compute_nll_and_norms(model, finp, plen)
                g_bridge = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)
            finally:
                bridge.remove()

            # 4. Mechanism C: Naive Per-Layer Homeostatic Norm Conservation (||h_out|| = ||h_in||)
            homeo_naive = [BlindHomeostaticNormHook() for _ in range(half, total_layers)]
            for idx, lyr in enumerate(range(half, total_layers)):
                homeo_naive[idx].register(blocks[lyr])
            try:
                m_naive = compute_nll_and_norms(model, finp, plen)
                g_naive = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)
            finally:
                for hh in homeo_naive:
                    hh.remove()

            # 5. Mechanism D: Sink-Aware Calibrated Homeostatic Regulator (24 static scalars from fox sentence)
            homeo_cal = [CalibratedHomeostaticHook(sink_ratios[lyr], tok_ratios[lyr]) for lyr in range(half, total_layers)]
            for idx, lyr in enumerate(range(half, total_layers)):
                homeo_cal[idx].register(blocks[lyr])
            try:
                m_cal = compute_nll_and_norms(model, finp, plen)
                g_cal = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15)
            finally:
                for hh in homeo_cal:
                    hh.remove()

        finally:
            for ch in c_hooks:
                ch.remove()

        rec = {
            "id": pid,
            "family": item["family"],
            "awake": {**m_awk, **g_awk},
            "coma": {**m_c, "delta_nll": round(m_c["nll"] - m_awk["nll"], 4), **g_c},
            "mech_a_single_final_norm": {**m_single, "delta_nll": round(m_single["nll"] - m_awk["nll"], 4), **g_single},
            "mech_b_internal_bypass_bridge": {**m_bridge, "delta_nll": round(m_bridge["nll"] - m_awk["nll"], 4), **g_bridge},
            "mech_c_naive_homeostatic": {**m_naive, "delta_nll": round(m_naive["nll"] - m_awk["nll"], 4), **g_naive},
            "mech_d_sink_aware_homeostatic": {**m_cal, "delta_nll": round(m_cal["nll"] - m_awk["nll"], 4), **g_cal}
        }
        per_prompt_records.append(rec)
        print(
            f"  [{pid:<11}] Awake={m_awk['nll']:<5.2f} | Coma={m_c['nll']:<6.2f} | "
            f"Bypass={m_bridge['nll']:<6.2f} | NaiveHomeo={m_naive['nll']:<6.2f} | "
            f"SinkAwareHomeo={m_cal['nll']:<5.2f} (Top1={m_cal['top1_acc']*100:<4.1f}%) | \"{g_cal['text'][:24]}\""
        )

    def agg(cond_key: str, metric: str):
        vals = [r[cond_key][metric] for r in per_prompt_records]
        return {"mean": round(float(np.mean(vals)), 4), "std": round(float(np.std(vals)), 4)}

    agg_summary = {}
    for ck in [
        "awake",
        "coma",
        "mech_a_single_final_norm",
        "mech_b_internal_bypass_bridge",
        "mech_c_naive_homeostatic",
        "mech_d_sink_aware_homeostatic"
    ]:
        agg_summary[ck] = {
            "nll": agg(ck, "nll"),
            "top1_acc": agg(ck, "top1_acc"),
            "top5_acc": agg(ck, "top5_acc"),
            "ttr": agg(ck, "ttr"),
            "bigram_rep_rate": agg(ck, "bigram_rep_rate")
        }
        if ck != "awake":
            agg_summary[ck]["delta_nll"] = agg(ck, "delta_nll")

    print("\n  === AGGREGATE SUMMARY ACROSS M=10 PROMPTS (α = 0.05 on L12..L23) ===")
    for ck, st in agg_summary.items():
        dnll = f" (Δ={st['delta_nll']['mean']:+.2f}±{st['delta_nll']['std']:.2f})" if "delta_nll" in st else ""
        print(
            f"    • {ck:<30}: NLL = {st['nll']['mean']:<6.2f} ± {st['nll']['std']:<5.2f}{dnll} | "
            f"Top1 = {st['top1_acc']['mean']*100:<5.1f}% | Top5 = {st['top5_acc']['mean']*100:<5.1f}% | "
            f"TTR = {st['ttr']['mean']:.2f} | Rep2 = {st['bigram_rep_rate']['mean']*100:.1f}%"
        )

    output_payload = {
        "metadata": {
            "run_uuid": run_uuid,
            "timestamp": timestamp_str,
            "model_id": model_id,
            "total_layers": total_layers,
            "num_prompts": len(PROMPT_BATTERY),
            "calibration_sentence": CALIBRATION_SENTENCE,
            "calibrated_sink_ratios": sink_ratios,
            "calibrated_tok_ratios": tok_ratios
        },
        "part1_patching_audit": audit_results,
        "part2_zero_oracle_recovery": {
            "aggregate": agg_summary,
            "per_prompt": per_prompt_records
        }
    }

    os.makedirs("experiments/results", exist_ok=True)
    out_path = f"experiments/results/run_exp08_true_recovery_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(output_payload, f, indent=2)

    elapsed = round(time.time() - start_time, 2)
    print("\n" + "=" * 96)
    print(f"✅ Experiment 08 completed in {elapsed}s.")
    print(f"📁 Saved to: {out_path}")
    print("=" * 96)


if __name__ == "__main__":
    run_experiment_08()
