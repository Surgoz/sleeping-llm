#!/usr/bin/env python3
"""
Experiment 07: Comprehensive Peer-Review Controls & Statistical Generalization Suite
Target Model: Qwen/Qwen2.5-0.5B (24 layers, d_model=896, SwiGLU, RMSNorm)

Directly addresses all methodological controls required for workshop publication:
1. Control 1 (Norm-Preserving vs Scale Damping & Layer-wise RMS Telemetry):
   - Separates loss of directional information from activation norm shifts by introducing
     an exact L2/RMS norm-preserving perturbation control alongside Type A and Type B damping.
   - Records layer-by-layer hidden state RMS norms across all 24 layers.
2. Control 2 (Anatomical Specificity: Random Layer Subsets & Attention vs MLP Ablation):
   - Compares Early (L0-11) and Late (L12-23) lesions against N=5 Random 12-layer subsets.
   - Dissociates Attention-Only vs MLP-Only (SwiGLU) damping in late layers.
3. Control 3 (Multi-Task Prompt Battery [M=10 Prompts, 5 Families] & Multi-Seed [S=5 Seeds]):
   - Evaluates NLL, Delta NLL, Top-1/Top-5 Accuracy, Lexical Diversity (TTR), Bigram Repetition,
     and Causal Rescue across 10 diverse prompts and 5 random seeds with mean ± std statistics.
"""

import os
import sys
import json
import uuid
import time
import random
from datetime import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.coma.hooks import ComaHook, NormPreservingComaHook, get_sublayer_modules
from src.awakening.steering import SteeringVector, ActivationSteeringHook

# 10 Prompts spanning 5 distinct task families
PROMPT_BATTERY = [
    {
        "id": "neuro_1",
        "family": "Neuroscience",
        "prompt": "The human brain in a conscious state is characterized by complex information integration and",
        "continuation": " differentiated neural dynamics that enable subjective awareness and unified perception."
    },
    {
        "id": "neuro_2",
        "family": "Neuroscience",
        "prompt": "During general anesthesia, thalamocortical connectivity undergoes a pronounced functional breakdown that",
        "continuation": " disrupts long-range cortical broadcasting while preserving local sensory processing."
    },
    {
        "id": "physics_1",
        "family": "Physics",
        "prompt": "In theoretical physics, dynamical systems poised near the edge of chaos maximize computational",
        "continuation": " storage and long-range information transmission across distributed interacting networks."
    },
    {
        "id": "physics_2",
        "family": "Physics",
        "prompt": "According to the second law of thermodynamics, the total entropy of an isolated system always",
        "continuation": " increases over time and approaches a maximum value at thermodynamic equilibrium."
    },
    {
        "id": "cs_math_1",
        "family": "CS & Mathematics",
        "prompt": "In algorithmic information theory, Kolmogorov complexity measures the shortest computer program that",
        "continuation": " can generate a given string and halt without additional external input."
    },
    {
        "id": "cs_math_2",
        "family": "CS & Mathematics",
        "prompt": "A binary search algorithm finds the position of a target value within a sorted array by",
        "continuation": " repeatedly dividing the search interval in half until the target element is located."
    },
    {
        "id": "reasoning_1",
        "family": "Causal Reasoning",
        "prompt": "If all mammals are warm-blooded vertebrates and every whale is a marine mammal, then it logically follows that",
        "continuation": " all whales are warm-blooded vertebrates that regulate their internal body temperature."
    },
    {
        "id": "reasoning_2",
        "family": "Causal Reasoning",
        "prompt": "When atmospheric greenhouse gas concentrations rise significantly, infrared radiation is trapped near the surface, which causes",
        "continuation": " average global temperatures to increase and alters long-term climate patterns."
    },
    {
        "id": "history_1",
        "family": "Encyclopedic & History",
        "prompt": "The invention of the movable-type printing press in the fifteenth century revolutionized European society by",
        "continuation": " enabling the rapid dissemination of scientific knowledge and literacy across the continent."
    },
    {
        "id": "history_2",
        "family": "Encyclopedic & History",
        "prompt": "Photosynthesis is the biochemical process used by plants and autotrophic organisms to convert",
        "continuation": " light energy into chemical energy stored in glucose molecules while releasing oxygen."
    }
]

SEEDS = [42, 101, 2026, 777, 999]


def compute_nll_and_norms(model, full_inputs, prompt_len: int, record_layer_rms: bool = False) -> Dict[str, Any]:
    """Computes teacher-forced NLL, Top-1/Top-5 Acc, Logit Entropy, and optional per-layer RMS norms."""
    with torch.no_grad():
        out = model(**full_inputs, output_hidden_states=record_layer_rms)
        logits = out.logits.float()

    input_ids = full_inputs.input_ids
    shift_logits = logits[:, prompt_len - 1 : -1, :].contiguous()
    shift_targets = input_ids[:, prompt_len:].contiguous()

    nll = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_targets.view(-1)).item()
    ppl = float(np.exp(nll)) if nll < 25.0 else float("inf")

    preds = torch.argmax(shift_logits, dim=-1)
    acc_top1 = (preds == shift_targets).float().mean().item()

    top5_preds = torch.topk(shift_logits, k=5, dim=-1).indices
    expanded_targets = shift_targets.unsqueeze(-1).expand_as(top5_preds)
    acc_top5 = (top5_preds == expanded_targets).any(dim=-1).float().mean().item()

    probs = F.softmax(shift_logits, dim=-1)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    entropy_bits = (-torch.sum(probs * log_probs, dim=-1) / np.log(2)).mean().item()

    top2_vals = torch.topk(shift_logits, k=2, dim=-1).values
    margin = (top2_vals[..., 0] - top2_vals[..., 1]).mean().item()

    res = {
        "nll": round(nll, 4),
        "ppl": round(min(ppl, 1e8), 2),
        "top1_acc": round(acc_top1, 4),
        "top5_acc": round(acc_top5, 4),
        "entropy_bits": round(entropy_bits, 4),
        "top_margin": round(margin, 4)
    }

    if record_layer_rms and out.hidden_states is not None:
        layer_rms = []
        for l_idx in range(1, len(out.hidden_states)):
            hs = out.hidden_states[l_idx].float()
            rms = torch.sqrt(torch.mean(hs ** 2, dim=-1)).mean().item()
            layer_rms.append(round(rms, 4))
        res["layer_rms_profile"] = layer_rms
        res["final_layer_rms"] = layer_rms[-1]

    return res


def generate_with_lexical_metrics(
    model,
    tokenizer,
    prompt_text: str,
    max_tokens: int = 16,
    decoding_mode: str = "greedy",
    temperature: float = 0.7,
    seed: int = 42
) -> Dict[str, Any]:
    """Generates continuation and computes lexical diversity (TTR) and bigram repetition rate."""
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    torch.manual_seed(seed)
    current_ids = input_ids.clone()
    tok_list = []
    entropies = []
    margins = []

    with torch.no_grad():
        for _ in range(max_tokens):
            out = model(current_ids, use_cache=False)
            next_logits = out.logits[:, -1, :].float()

            probs = F.softmax(next_logits, dim=-1)
            log_probs = F.log_softmax(next_logits, dim=-1)
            ent = (-torch.sum(probs * log_probs, dim=-1) / np.log(2)).item()
            entropies.append(ent)

            top2_v, top2_i = torch.topk(next_logits, k=2, dim=-1)
            margins.append((top2_v[0, 0] - top2_v[0, 1]).item())

            if decoding_mode == "greedy":
                next_tok = top2_i[0, 0].view(1, 1)
            else:
                scaled = next_logits / max(temperature, 1e-5)
                s_probs = F.softmax(scaled, dim=-1)
                next_tok = torch.multinomial(s_probs, num_samples=1)

            tok_list.append(int(next_tok.item()))
            current_ids = torch.cat([current_ids, next_tok], dim=-1)

    text = tokenizer.decode(tok_list)
    ttr = len(set(tok_list)) / len(tok_list) if tok_list else 1.0

    # Bigram repetition rate
    if len(tok_list) >= 2:
        bigrams = [(tok_list[i], tok_list[i + 1]) for i in range(len(tok_list) - 1)]
        bigram_rep = 1.0 - (len(set(bigrams)) / len(bigrams))
    else:
        bigram_rep = 0.0

    return {
        "text": text,
        "ttr": round(ttr, 4),
        "bigram_rep_rate": round(bigram_rep, 4),
        "mean_gen_entropy_bits": round(float(np.mean(entropies)), 4),
        "mean_gen_margin": round(float(np.mean(margins)), 4)
    }


def run_experiment_07():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    timestamp_str = now.isoformat()

    model_id = "Qwen/Qwen2.5-0.5B"
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 90)
    print(f"🔬 Experiment 07: Peer-Review Controls & Multi-Task Statistical Suite — {model_id}")
    print(f"Run UUID:    {run_uuid}")
    print(f"Timestamp:   {timestamp_str}")
    print(f"Hardware:    {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 90)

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

    primary_p = PROMPT_BATTERY[0]
    p_inp = tokenizer(primary_p["prompt"] + primary_p["continuation"], return_tensors="pt").to(device)
    p_len = tokenizer(primary_p["prompt"], return_tensors="pt").input_ids.shape[1]

    awake_base = compute_nll_and_norms(model, p_inp, p_len, record_layer_rms=True)
    base_nll = awake_base["nll"]

    results: Dict[str, Any] = {
        "metadata": {
            "run_uuid": run_uuid,
            "timestamp": timestamp_str,
            "model_id": model_id,
            "total_layers": total_layers,
            "num_prompts": len(PROMPT_BATTERY),
            "seeds": SEEDS,
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
        }
    }

    # =========================================================================
    # CONTROL 1: NORM-PRESERVING PERTURBATION VS SCALE ATTENUATION & LAYER RMS
    # =========================================================================
    print(f"\n{'#' * 90}")
    print("🧪 CONTROL 1: Norm-Preserving Directional Scramble vs Scale Damping & Layer RMS Profile")
    print(f"{'#' * 90}")

    control1_records = []
    for alpha in [1.0, 0.20, 0.05]:
        # 1A. State Scale Damping (Type A)
        hooks_a = [ComaHook(damping_factor=alpha) for _ in range(half, total_layers)]
        for idx, lyr in enumerate(range(half, total_layers)):
            hooks_a[idx].register(blocks[lyr])
        try:
            m_a = compute_nll_and_norms(model, p_inp, p_len, record_layer_rms=True)
            g_a = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_a:
                h.remove()

        # 1B. Update Branch Damping (Type B)
        hooks_b = []
        for lyr in range(half, total_layers):
            ha = ComaHook(damping_factor=alpha)
            hm = ComaHook(damping_factor=alpha)
            ha.register(attn_mods[lyr])
            hm.register(mlp_mods[lyr])
            hooks_b.extend([ha, hm])
        try:
            m_b = compute_nll_and_norms(model, p_inp, p_len, record_layer_rms=True)
            g_b = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_b:
                h.remove()

        # 1C. Exact L2/RMS Norm-Preserving Directional Perturbation
        hooks_np = [NormPreservingComaHook(alpha=alpha, seed=42 + lyr) for lyr in range(half, total_layers)]
        for idx, lyr in enumerate(range(half, total_layers)):
            hooks_np[idx].register(blocks[lyr])
        try:
            m_np = compute_nll_and_norms(model, p_inp, p_len, record_layer_rms=True)
            g_np = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_np:
                h.remove()

        rec = {
            "alpha": alpha,
            "type_a_scale_state": {**m_a, "delta_nll": round(m_a["nll"] - base_nll, 4), **g_a},
            "type_b_scale_update": {**m_b, "delta_nll": round(m_b["nll"] - base_nll, 4), **g_b},
            "type_c_norm_preserved": {**m_np, "delta_nll": round(m_np["nll"] - base_nll, 4), **g_np}
        }
        control1_records.append(rec)

        print(f"\n  [Intensity α = {alpha:.2f}]")
        print(f"    • Type A (State Scale):     NLL={m_a['nll']:<6.2f} (Δ={m_a['nll']-base_nll:+6.2f}) | Final RMS={m_a['final_layer_rms']:<6.3f} | TTR={g_a['ttr']:.2f} | \"{g_a['text'][:28]}\"")
        print(f"    • Type B (Update Scale):    NLL={m_b['nll']:<6.2f} (Δ={m_b['nll']-base_nll:+6.2f}) | Final RMS={m_b['final_layer_rms']:<6.3f} | TTR={g_b['ttr']:.2f} | \"{g_b['text'][:28]}\"")
        print(f"    • Type C (Norm-Preserved):  NLL={m_np['nll']:<6.2f} (Δ={m_np['nll']-base_nll:+6.2f}) | Final RMS={m_np['final_layer_rms']:<6.3f} | TTR={g_np['ttr']:.2f} | \"{g_np['text'][:28]}\"")

    results["control_1_norm_and_scale"] = control1_records

    # =========================================================================
    # CONTROL 2: RANDOM LAYER SUBSETS (N=5) & ATTENTION-ONLY VS MLP-ONLY ABLATION
    # =========================================================================
    print(f"\n{'#' * 90}")
    print("🧠 CONTROL 2: Anatomical Specificity — Random 12-Layer Subsets & Attn vs MLP Dissociation")
    print(f"{'#' * 90}")

    control2_records: Dict[str, Any] = {}

    for alpha in [0.20, 0.05]:
        print(f"\n  [Lesion Intensity α = {alpha:.2f}]")

        # 2A. Early 12 Layers (L0..11)
        hooks_early = [ComaHook(damping_factor=alpha) for _ in range(0, half)]
        for i, h in enumerate(hooks_early):
            h.register(blocks[i])
        try:
            m_early = compute_nll_and_norms(model, p_inp, p_len)
            g_early = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_early:
                h.remove()

        # 2B. Late 12 Layers (L12..23)
        hooks_late = [ComaHook(damping_factor=alpha) for _ in range(half, total_layers)]
        for i, h in enumerate(hooks_late):
            h.register(blocks[half + i])
        try:
            m_late = compute_nll_and_norms(model, p_inp, p_len)
            g_late = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_late:
                h.remove()

        # 2C. Random 12-Layer Subsets across N=5 seeds
        rand_draws = []
        for r_seed in SEEDS:
            rng = random.Random(r_seed)
            sampled_layers = sorted(rng.sample(range(total_layers), half))
            hooks_r = [ComaHook(damping_factor=alpha) for _ in sampled_layers]
            for idx, l_idx in enumerate(sampled_layers):
                hooks_r[idx].register(blocks[l_idx])
            try:
                m_r = compute_nll_and_norms(model, p_inp, p_len)
                g_r = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
            finally:
                for h in hooks_r:
                    h.remove()
            rand_draws.append({
                "seed": r_seed,
                "layers": sampled_layers,
                "nll": m_r["nll"],
                "delta_nll": round(m_r["nll"] - base_nll, 4),
                "top1_acc": m_r["top1_acc"],
                "ttr": g_r["ttr"],
                "text": g_r["text"]
            })

        rand_nlls = [d["nll"] for d in rand_draws]
        rand_deltas = [d["delta_nll"] for d in rand_draws]

        # 2D. Attention-Only Damping in Late Layers (L12..23)
        hooks_attn = [ComaHook(damping_factor=alpha) for _ in range(half, total_layers)]
        for i, h in enumerate(hooks_attn):
            h.register(attn_mods[half + i])
        try:
            m_attn = compute_nll_and_norms(model, p_inp, p_len)
            g_attn = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_attn:
                h.remove()

        # 2E. MLP-Only (SwiGLU) Damping in Late Layers (L12..23)
        hooks_mlp = [ComaHook(damping_factor=alpha) for _ in range(half, total_layers)]
        for i, h in enumerate(hooks_mlp):
            h.register(mlp_mods[half + i])
        try:
            m_mlp = compute_nll_and_norms(model, p_inp, p_len)
            g_mlp = generate_with_lexical_metrics(model, tokenizer, primary_p["prompt"], max_tokens=15)
        finally:
            for h in hooks_mlp:
                h.remove()

        control2_records[f"alpha_{alpha}"] = {
            "early_12": {**m_early, "delta_nll": round(m_early["nll"] - base_nll, 4), **g_early},
            "late_12": {**m_late, "delta_nll": round(m_late["nll"] - base_nll, 4), **g_late},
            "random_12_summary": {
                "mean_nll": round(float(np.mean(rand_nlls)), 4),
                "std_nll": round(float(np.std(rand_nlls)), 4),
                "mean_delta_nll": round(float(np.mean(rand_deltas)), 4),
                "draws": rand_draws
            },
            "late_attn_only": {**m_attn, "delta_nll": round(m_attn["nll"] - base_nll, 4), **g_attn},
            "late_mlp_only": {**m_mlp, "delta_nll": round(m_mlp["nll"] - base_nll, 4), **g_mlp}
        }

        print(f"    • Early 12 (L0..11):        NLL={m_early['nll']:<6.2f} (Δ={m_early['nll']-base_nll:+6.2f}) | TTR={g_early['ttr']:.2f} | \"{g_early['text'][:25]}\"")
        print(f"    • Late 12 (L12..23):        NLL={m_late['nll']:<6.2f} (Δ={m_late['nll']-base_nll:+6.2f}) | TTR={g_late['ttr']:.2f} | \"{g_late['text'][:25]}\"")
        print(f"    • Random 12 (N=5 draws):    NLL={np.mean(rand_nlls):<6.2f} ± {np.std(rand_nlls):.2f} (Δ={np.mean(rand_deltas):+6.2f})")
        print(f"    • Late Attention-Only:      NLL={m_attn['nll']:<6.2f} (Δ={m_attn['nll']-base_nll:+6.2f}) | TTR={g_attn['ttr']:.2f} | \"{g_attn['text'][:25]}\"")
        print(f"    • Late MLP-Only (SwiGLU):   NLL={m_mlp['nll']:<6.2f} (Δ={m_mlp['nll']-base_nll:+6.2f}) | TTR={g_mlp['ttr']:.2f} | \"{g_mlp['text'][:25]}\"")

    results["control_2_anatomical_and_sublayer"] = control2_records

    # =========================================================================
    # CONTROL 3: MULTI-TASK PROMPT BATTERY (M=10 PROMPTS) & MULTI-SEED SAMPLING
    # =========================================================================
    print(f"\n{'#' * 90}")
    print("📊 CONTROL 3: Multi-Task Prompt Battery (M=10 Prompts across 5 Families) & Multi-Seed Stats")
    print(f"{'#' * 90}")

    prompt_evals = []

    for item in PROMPT_BATTERY:
        pid = item["id"]
        fam = item["family"]
        ptxt = item["prompt"]
        ftxt = item["prompt"] + item["continuation"]
        finp = tokenizer(ftxt, return_tensors="pt").to(device)
        plen = tokenizer(ptxt, return_tensors="pt").input_ids.shape[1]

        # 1. Awake Clean
        with torch.no_grad():
            clean_out = model(**finp, output_hidden_states=True)
        clean_states = [clean_out.hidden_states[l + 1].clone() for l in range(total_layers)]
        m_awk = compute_nll_and_norms(model, finp, plen)
        g_awk = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="greedy")

        # 2. Update Damping (Type B, alpha=0.20)
        hb_list = []
        for lyr in range(half, total_layers):
            ha = ComaHook(damping_factor=0.20)
            hm = ComaHook(damping_factor=0.20)
            ha.register(attn_mods[lyr])
            hm.register(mlp_mods[lyr])
            hb_list.extend([ha, hm])
        try:
            m_up = compute_nll_and_norms(model, finp, plen)
            g_up = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="greedy")
        finally:
            for h in hb_list:
                h.remove()

        # 3. State Coma (Type A, alpha=0.05) + Rescue Conditions
        hc_list = [ComaHook(damping_factor=0.05) for _ in range(half, total_layers)]
        for idx, lyr in enumerate(range(half, total_layers)):
            hc_list[idx].register(blocks[lyr])
        try:
            m_coma = compute_nll_and_norms(model, finp, plen)
            g_coma = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="greedy")

            # Multi-seed stochastic sampling under Coma (T=0.7 across N=5 seeds)
            seed_ttrs = []
            seed_reps = []
            for s in SEEDS:
                gs = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="sampling", temperature=0.7, seed=s)
                seed_ttrs.append(gs["ttr"])
                seed_reps.append(gs["bigram_rep_rate"])

            # Static Steering at L11
            mean_l11 = clean_states[half - 1].squeeze(0).mean(dim=0).cpu().numpy()
            svec = SteeringVector(vector=mean_l11, layer_idx=half - 1, multiplier=1.5)
            shk = ActivationSteeringHook(svec, chaotic_alpha=0.0)
            shk.register(blocks[half - 1])
            try:
                m_steer = compute_nll_and_norms(model, finp, plen)
                g_steer = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="greedy")
            finally:
                shk.remove()

            # Dynamic Causal Patching across L12..23
            p_handles = []
            for lyr in range(half, total_layers):
                def make_p(l_idx):
                    def phook(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        s_dim = h.shape[1]
                        if s_dim <= clean_states[l_idx].shape[1]:
                            ph = clean_states[l_idx][:, :s_dim, :].to(h.device)
                        else:
                            ph = h
                        return (ph,) + out[1:] if isinstance(out, tuple) else ph
                    return phook
                p_handles.append(blocks[lyr].register_forward_hook(make_p(lyr)))
            try:
                m_patch = compute_nll_and_norms(model, finp, plen)
                g_patch = generate_with_lexical_metrics(model, tokenizer, ptxt, max_tokens=15, decoding_mode="greedy")
            finally:
                for ph in p_handles:
                    ph.remove()

        finally:
            for h in hc_list:
                h.remove()

        p_rec = {
            "id": pid,
            "family": fam,
            "awake": {**m_awk, **g_awk},
            "type_b_update_020": {**m_up, "delta_nll": round(m_up["nll"] - m_awk["nll"], 4), **g_up},
            "type_a_coma_005": {
                **m_coma,
                "delta_nll": round(m_coma["nll"] - m_awk["nll"], 4),
                **g_coma,
                "sampling_t07_mean_ttr": round(float(np.mean(seed_ttrs)), 4),
                "sampling_t07_mean_bigram_rep": round(float(np.mean(seed_reps)), 4)
            },
            "static_steer_l11": {**m_steer, "delta_nll": round(m_steer["nll"] - m_awk["nll"], 4), **g_steer},
            "dynamic_patch_all": {**m_patch, "delta_nll": round(m_patch["nll"] - m_awk["nll"], 4), **g_patch}
        }
        prompt_evals.append(p_rec)
        print(f"  [{pid:<11} | {fam:<22}] Awake NLL={m_awk['nll']:<5.2f} | TypeB(0.2)={m_up['nll']:<5.2f} | Coma={m_coma['nll']:<6.2f} | Steer={m_steer['nll']:<6.2f} | Patch={m_patch['nll']:<5.2f}")

    # Aggregate statistics across all 10 prompts
    def agg_stat(key_cond: str, metric_name: str) -> Dict[str, float]:
        vals = [pe[key_cond][metric_name] for pe in prompt_evals]
        return {
            "mean": round(float(np.mean(vals)), 4),
            "std": round(float(np.std(vals)), 4),
            "min": round(float(np.min(vals)), 4),
            "max": round(float(np.max(vals)), 4)
        }

    summary_stats = {}
    for cond in ["awake", "type_b_update_020", "type_a_coma_005", "static_steer_l11", "dynamic_patch_all"]:
        summary_stats[cond] = {
            "nll": agg_stat(cond, "nll"),
            "top1_acc": agg_stat(cond, "top1_acc"),
            "ttr": agg_stat(cond, "ttr"),
            "bigram_rep_rate": agg_stat(cond, "bigram_rep_rate")
        }
        if cond != "awake":
            summary_stats[cond]["delta_nll"] = agg_stat(cond, "delta_nll")

    print("\n  === AGGREGATE SUMMARY ACROSS M=10 PROMPTS (MEAN ± STD) ===")
    for cond, st in summary_stats.items():
        dnll_str = f" (Δ={st['delta_nll']['mean']:+.2f}±{st['delta_nll']['std']:.2f})" if "delta_nll" in st else ""
        print(f"    • {cond:<20}: NLL = {st['nll']['mean']:<6.2f} ± {st['nll']['std']:<5.2f}{dnll_str} | Top1 = {st['top1_acc']['mean']*100:<5.1f}% | TTR = {st['ttr']['mean']:.2f} | Rep2 = {st['bigram_rep_rate']['mean']*100:.1f}%")

    results["control_3_multitask_battery"] = {
        "aggregate_summary": summary_stats,
        "per_prompt_results": prompt_evals
    }

    os.makedirs("experiments/results", exist_ok=True)
    out_file = f"experiments/results/run_exp07_controls_qwen05b_{run_uuid}.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)

    elapsed = round(time.time() - start_time, 2)
    print("\n" + "=" * 90)
    print(f"✅ Experiment 07 completed in {elapsed}s.")
    print(f"📁 Saved to: {out_file}")
    print("=" * 90)


if __name__ == "__main__":
    run_experiment_07()
