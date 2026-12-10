#!/usr/bin/env python3
"""
Experiment 06: Cross-Architecture Scaling & Mechanistic Resilience Benchmark
Target Model: Qwen/Qwen2.5-0.5B (24 layers, d_model=896, SwiGLU, RMSNorm)

Empirical validation addressing peer review for modern transformer scaling:
1. Fine-grained alpha-sweep (dose-response curve) on late layers (L12-23).
2. Anatomical double dissociation: Early (L0-11) vs. Late (L12-23) vs. Shallow (L0-5) vs. Deep (L18-23).
3. Intervention Type A (Full State Damping) vs. Intervention Type B (Update Branch Damping).
4. Attractor Dynamics: Logit entropy, Top-1 margin, dominant token identification under greedy and stochastic sampling (T=0.7, T=1.2).
5. Causal Rescue: Dynamic activation patching across severed layers vs single-layer patch vs static representation steering across 3 distinct domain prompts (Neurological, Physical, Algorithmic).
"""

import os
import sys
import json
import uuid
import time
import argparse
from datetime import datetime
from typing import Dict, List, Any, Tuple
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from transformers import AutoModelForCausalLM, AutoTokenizer
from src.coma.hooks import ComaHook, get_sublayer_modules
from src.awakening.steering import SteeringVector, ActivationSteeringHook

# Benchmarking Prompts
PROMPTS = {
    "neuro_train": {
        "domain": "Cognitive Neuroscience",
        "prompt": "The human brain in a conscious state is characterized by complex information integration and",
        "continuation": " differentiated neural dynamics that enable subjective awareness and unified perception."
    },
    "physics_unseen": {
        "domain": "Theoretical Physics",
        "prompt": "In theoretical physics, dynamical systems poised near the edge of chaos maximize computational",
        "continuation": " storage and long-range information transmission across distributed interacting networks."
    },
    "math_formal": {
        "domain": "Algorithmic Information",
        "prompt": "In algorithmic information theory, Kolmogorov complexity measures the shortest computer program that",
        "continuation": " can generate a given string and halt without additional external input."
    }
}


def compute_nll_metrics(model, full_inputs, prompt_len: int) -> Dict[str, float]:
    """Computes bounded teacher-forced NLL, Delta NLL, Top-1 / Top-5 Accuracy, and Logit Entropy in float32."""
    with torch.no_grad():
        out = model(**full_inputs)
        logits = out.logits.float()  # Ensure float32 to prevent fp16 underflow/overflow

    input_ids = full_inputs.input_ids
    shift_logits = logits[:, prompt_len - 1 : -1, :].contiguous()
    shift_targets = input_ids[:, prompt_len:].contiguous()

    # NLL / Cross Entropy
    nll = F.cross_entropy(shift_logits.view(-1, shift_logits.size(-1)), shift_targets.view(-1)).item()
    ppl = float(np.exp(nll)) if nll < 25.0 else float("inf")

    # Top-1 Accuracy
    preds = torch.argmax(shift_logits, dim=-1)
    acc_top1 = (preds == shift_targets).float().mean().item()

    # Top-5 Accuracy
    top5_preds = torch.topk(shift_logits, k=5, dim=-1).indices
    expanded_targets = shift_targets.unsqueeze(-1).expand_as(top5_preds)
    acc_top5 = (top5_preds == expanded_targets).any(dim=-1).float().mean().item()

    # Logit Entropy
    probs = F.softmax(shift_logits, dim=-1)
    log_probs = F.log_softmax(shift_logits, dim=-1)
    entropy_bits = (-torch.sum(probs * log_probs, dim=-1) / np.log(2)).mean().item()

    # Mean Top-1 vs Top-2 Margin
    top2_vals = torch.topk(shift_logits, k=2, dim=-1).values
    margin = (top2_vals[..., 0] - top2_vals[..., 1]).mean().item()

    return {
        "nll": round(nll, 4),
        "ppl": round(min(ppl, 1e8), 2),
        "top1_acc": round(acc_top1, 4),
        "top5_acc": round(acc_top5, 4),
        "mean_logit_entropy_bits": round(entropy_bits, 4),
        "mean_top_margin": round(margin, 4)
    }


def track_generation_dynamics(
    model,
    tokenizer,
    prompt_text: str,
    max_tokens: int = 20,
    decoding_mode: str = "greedy",
    temperature: float = 1.0,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Step-by-step tracking of logit entropy, top-1 margin, top token identity,
    and dominant attractor tokens during autoregressive generation.
    """
    device = next(model.parameters()).device
    input_ids = tokenizer(prompt_text, return_tensors="pt").input_ids.to(device)

    # Pre-identify common punctuation tokens for tracking
    hyphen_ids = tokenizer.encode("-")
    hyphen_id = hyphen_ids[-1] if len(hyphen_ids) > 0 else 0

    torch.manual_seed(seed)
    current_ids = input_ids.clone()
    step_records = []
    generated_tokens = []

    with torch.no_grad():
        for step in range(max_tokens):
            out = model(current_ids, use_cache=False)
            next_logits = out.logits[:, -1, :].float()

            # 1. Shannon Entropy (bits)
            probs = F.softmax(next_logits, dim=-1)
            log_probs = F.log_softmax(next_logits, dim=-1)
            entropy_bits = (-torch.sum(probs * log_probs, dim=-1) / np.log(2)).item()

            # 2. Margin between top-1 and top-2
            top2_vals, top2_indices = torch.topk(next_logits, k=2, dim=-1)
            margin = (top2_vals[0, 0] - top2_vals[0, 1]).item()

            # 3. Top-1 token info
            top1_id = top2_indices[0, 0].item()
            top1_prob = probs[0, top1_id].item()
            top1_tok = tokenizer.decode([top1_id])

            # 4. Hyphen token stats
            hyphen_prob = probs[0, hyphen_id].item() if hyphen_id < probs.shape[-1] else 0.0

            # Select next token
            if decoding_mode == "greedy":
                next_token = top2_indices[0, 0].view(1, 1)
            else:
                scaled_logits = next_logits / max(temperature, 1e-5)
                sample_probs = F.softmax(scaled_logits, dim=-1)
                next_token = torch.multinomial(sample_probs, num_samples=1)

            tok_str = tokenizer.decode(next_token[0])
            generated_tokens.append(tok_str)

            step_records.append({
                "step": step + 1,
                "token": tok_str,
                "top1_tok": top1_tok,
                "top1_prob": round(top1_prob, 5),
                "entropy_bits": round(entropy_bits, 3),
                "margin": round(margin, 3),
                "hyphen_prob": round(hyphen_prob, 5)
            })

            current_ids = torch.cat([current_ids, next_token], dim=-1)

    return {
        "text": "".join(generated_tokens),
        "steps": step_records
    }


def run_scaling_benchmark(
    model_id: str = "Qwen/Qwen2.5-0.5B",
    device: str = "cuda" if torch.cuda.is_available() else "cpu",
    output_dir: str = "experiments/results"
):
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    timestamp_str = now.isoformat()

    print("=" * 88)
    print(f"🚀 Experiment 06: Cross-Architecture Scaling Benchmark — {model_id}")
    print(f"Run UUID:    {run_uuid}")
    print(f"Timestamp:   {timestamp_str}")
    print(f"Device:      {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 88)

    print(f"\n[1/6] Loading Tokenizer & Model: {model_id} (torch.float16)...")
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
    d_model = model.config.hidden_size if hasattr(model.config, "hidden_size") else 896

    print(f"Loaded successfully: {total_layers} layers, hidden_dim={d_model}, submodules={len(attn_mods)} attn / {len(mlp_mods)} mlp.")

    # Prepare inputs for primary prompt (Cognitive Neuroscience)
    p_primary = PROMPTS["neuro_train"]
    t_prompt = p_primary["prompt"]
    t_full = p_primary["prompt"] + p_primary["continuation"]
    train_full_inp = tokenizer(t_full, return_tensors="pt").to(device)
    train_prompt_len = tokenizer(t_prompt, return_tensors="pt").input_ids.shape[1]

    # Baseline Awake Evaluation
    awake_metrics = compute_nll_metrics(model, train_full_inp, train_prompt_len)
    base_nll = awake_metrics["nll"]
    awake_gen = track_generation_dynamics(model, tokenizer, t_prompt, max_tokens=15, decoding_mode="greedy")["text"]
    print(f"\n[Awake Intact Model] NLL = {base_nll:.4f} | PPL = {awake_metrics['ppl']} | Top1 = {awake_metrics['top1_acc']*100:.1f}% | Top5 = {awake_metrics['top5_acc']*100:.1f}%")
    print(f"  Continuation: \"{awake_gen}\"")

    results_data: Dict[str, Any] = {
        "metadata": {
            "run_uuid": run_uuid,
            "timestamp": timestamp_str,
            "model_id": model_id,
            "total_layers": total_layers,
            "hidden_size": d_model,
            "device": str(device),
            "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
            "torch_version": torch.__version__,
            "dtype": "float16" if device == "cuda" else "float32"
        },
        "baseline_awake": {
            **awake_metrics,
            "sample_continuation": awake_gen
        }
    }

    # -------------------------------------------------------------------------
    # PART 1: FINE-GRAINED ALPHA SWEEP ON LATE LAYERS (L12-23)
    # -------------------------------------------------------------------------
    print(f"\n{'#' * 88}")
    print(f"🔬 PART 1: Dose-Response Curve (Fine-Grained α-Sweep on Late Layers L{half}..L{total_layers-1})")
    print(f"{'#' * 88}")

    alpha_sweep_levels = [1.0, 0.90, 0.80, 0.70, 0.60, 0.50, 0.40, 0.30, 0.20, 0.10, 0.05, 0.0]
    alpha_sweep_results = []

    for alpha in alpha_sweep_levels:
        hooks = [ComaHook(damping_factor=alpha) for _ in range(total_layers - half)]
        for i, h in enumerate(hooks):
            h.register(blocks[half + i])
        try:
            m = compute_nll_metrics(model, train_full_inp, train_prompt_len)
            sample_txt = track_generation_dynamics(model, tokenizer, t_prompt, max_tokens=15, decoding_mode="greedy")["text"]
        finally:
            for h in hooks:
                h.remove()

        delta_nll = round(m["nll"] - base_nll, 4)
        record = {
            "alpha": alpha,
            "nll": m["nll"],
            "delta_nll": delta_nll,
            "top1_acc": m["top1_acc"],
            "top5_acc": m["top5_acc"],
            "entropy_bits": m["mean_logit_entropy_bits"],
            "top_margin": m["mean_top_margin"],
            "sample_text": sample_txt
        }
        alpha_sweep_results.append(record)
        print(f"  α = {alpha:<4.2f} | NLL = {m['nll']:<6.2f} (Δ={delta_nll:+6.2f}) | Top1 = {m['top1_acc']*100:<5.1f}% | Top Margin = {m['mean_top_margin']:<5.2f} | \"{sample_txt[:30]}\"")

    results_data["alpha_sweep"] = alpha_sweep_results

    # -------------------------------------------------------------------------
    # PART 2: ANATOMICAL DOUBLE DISSOCIATION
    # -------------------------------------------------------------------------
    print(f"\n{'#' * 88}")
    print("🧠 PART 2: Anatomical Double Dissociation (Layer Region Lesions)")
    print(f"{'#' * 88}")

    quarter = total_layers // 4
    regions = [
        {"name": "Early Layers", "layers": list(range(0, half)), "descr": f"L0..L{half-1} (Early 50%)"},
        {"name": "Late Layers", "layers": list(range(half, total_layers)), "descr": f"L{half}..L{total_layers-1} (Late 50%)"},
        {"name": "Shallow Layers", "layers": list(range(0, quarter)), "descr": f"L0..L{quarter-1} (First 25%)"},
        {"name": "Mid Layers", "layers": list(range(quarter, total_layers - quarter)), "descr": f"L{quarter}..L{total_layers-quarter-1} (Middle 50%)"},
        {"name": "Deep/Final Layers", "layers": list(range(total_layers - quarter, total_layers)), "descr": f"L{total_layers-quarter}..L{total_layers-1} (Final 25%)"}
    ]

    anatomical_results = []
    test_alphas = [0.05, 0.30]

    for test_alpha in test_alphas:
        print(f"\n  Testing Lesion Intensity α = {test_alpha}:")
        for reg in regions:
            lyrs = reg["layers"]
            hooks = [ComaHook(damping_factor=test_alpha) for _ in lyrs]
            for idx, lyr_idx in enumerate(lyrs):
                hooks[idx].register(blocks[lyr_idx])
            try:
                m = compute_nll_metrics(model, train_full_inp, train_prompt_len)
                sample_txt = track_generation_dynamics(model, tokenizer, t_prompt, max_tokens=15, decoding_mode="greedy")["text"]
            finally:
                for h in hooks:
                    h.remove()

            delta_nll = round(m["nll"] - base_nll, 4)
            rec = {
                "alpha": test_alpha,
                "region_name": reg["name"],
                "description": reg["descr"],
                "num_layers": len(lyrs),
                "layer_indices": lyrs,
                "nll": m["nll"],
                "delta_nll": delta_nll,
                "top1_acc": m["top1_acc"],
                "sample_text": sample_txt
            }
            anatomical_results.append(rec)
            print(f"    • {reg['name']:<18} ({reg['descr']:<22}) -> NLL={m['nll']:<6.2f} (Δ={delta_nll:+6.2f}) | Top1={m['top1_acc']*100:<5.1f}% | \"{sample_txt[:25]}\"")

    results_data["anatomical_dissociation"] = anatomical_results

    # -------------------------------------------------------------------------
    # PART 3: INTERVENTION TYPE A (STATE) VS INTERVENTION TYPE B (UPDATE BRANCH)
    # -------------------------------------------------------------------------
    print(f"\n{'#' * 88}")
    print("⚖️ PART 3: Intervention Type A (State Damping) vs Type B (Update Branch Damping)")
    print(f"{'#' * 88}")

    intervention_levels = [1.0, 0.70, 0.50, 0.20, 0.05, 0.0]
    intervention_results = []

    for alpha in intervention_levels:
        # Intervention A: State Damping on blocks[half..total_layers]
        hooks_a = [ComaHook(damping_factor=alpha) for _ in range(total_layers - half)]
        for i, h in enumerate(hooks_a):
            h.register(blocks[half + i])
        try:
            m_a = compute_nll_metrics(model, train_full_inp, train_prompt_len)
            sample_a = track_generation_dynamics(model, tokenizer, t_prompt, max_tokens=15, decoding_mode="greedy")["text"]
        finally:
            for h in hooks_a:
                h.remove()

        # Intervention B: Update Branch Damping on attn & mlp sublayers of blocks[half..total_layers]
        hooks_b = []
        for i in range(half, total_layers):
            h_attn = ComaHook(damping_factor=alpha)
            h_attn.register(attn_mods[i])
            h_mlp = ComaHook(damping_factor=alpha)
            h_mlp.register(mlp_mods[i])
            hooks_b.extend([h_attn, h_mlp])
        try:
            m_b = compute_nll_metrics(model, train_full_inp, train_prompt_len)
            sample_b = track_generation_dynamics(model, tokenizer, t_prompt, max_tokens=15, decoding_mode="greedy")["text"]
        finally:
            for h in hooks_b:
                h.remove()

        delta_a = round(m_a["nll"] - base_nll, 4)
        delta_b = round(m_b["nll"] - base_nll, 4)

        rec = {
            "alpha": alpha,
            "type_a_state": {"nll": m_a["nll"], "delta_nll": delta_a, "top1": m_a["top1_acc"], "text": sample_a},
            "type_b_update": {"nll": m_b["nll"], "delta_nll": delta_b, "top1": m_b["top1_acc"], "text": sample_b}
        }
        intervention_results.append(rec)
        print(f"  α = {alpha:<4.2f} | Type A: NLL={m_a['nll']:<6.2f} (Δ={delta_a:+6.2f}) Top1={m_a['top1_acc']*100:<4.1f}% | \"{sample_a[:22]}\"")
        print(f"         | Type B: NLL={m_b['nll']:<6.2f} (Δ={delta_b:+6.2f}) Top1={m_b['top1_acc']*100:<4.1f}% | \"{sample_b[:22]}\"")

    results_data["intervention_comparison"] = intervention_results

    # -------------------------------------------------------------------------
    # PART 4: ATTRACTOR DYNAMICS & SAMPLING BEHAVIOR UNDER SEVERE LESION
    # -------------------------------------------------------------------------
    print(f"\n{'#' * 88}")
    print("🌀 PART 4: Attractor Dynamics & Decoding Sampling (Type A Lesion α=0.05)")
    print(f"{'#' * 88}")

    hooks_coma = [ComaHook(damping_factor=0.05) for _ in range(total_layers - half)]
    for i, h in enumerate(hooks_coma):
        h.register(blocks[half + i])

    attractor_results = {}
    try:
        modes = [
            {"mode": "greedy", "temp": 0.0, "label": "Greedy (T=0.0)"},
            {"mode": "sampling", "temp": 0.7, "label": "Sampling (T=0.7)"},
            {"mode": "sampling", "temp": 1.2, "label": "High Temp (T=1.2)"}
        ]

        for m_info in modes:
            gen_data = track_generation_dynamics(
                model, tokenizer, t_prompt, max_tokens=15,
                decoding_mode=m_info["mode"], temperature=m_info["temp"], seed=42
            )
            attractor_results[m_info["label"]] = gen_data
            mean_ent = np.mean([s["entropy_bits"] for s in gen_data["steps"]])
            mean_margin = np.mean([s["margin"] for s in gen_data["steps"]])
            tokens_generated = [s["token"] for s in gen_data["steps"]]

            # Compute repetition statistics
            unique_ratio = len(set(tokens_generated)) / len(tokens_generated) if tokens_generated else 1.0

            print(f"\n  [{m_info['label']}] Generated: \"{gen_data['text']}\"")
            print(f"    • Mean Entropy: {mean_ent:.2f} bits | Top Margin: {mean_margin:.2f} | Unique Token Ratio: {unique_ratio:.2f}")
            first_steps = [f"{s['token']} (p1={s['top1_prob']:.2f})" for s in gen_data['steps'][:5]]
            print(f"    • First 5 steps: {first_steps}")

    finally:
        for h in hooks_coma:
            h.remove()

    results_data["attractor_dynamics"] = attractor_results

    # -------------------------------------------------------------------------
    # PART 5: CAUSAL RESCUE ACROSS DOMAINS (DYNAMIC PATCHING VS STEERING)
    # -------------------------------------------------------------------------
    print(f"\n{'#' * 88}")
    print("💉 PART 5: Causal Rescue Protocol Across 3 Distinct Knowledge Domains")
    print(f"{'#' * 88}")

    rescue_results = {}

    for p_key, p_val in PROMPTS.items():
        domain_name = p_val["domain"]
        p_txt = p_val["prompt"]
        f_txt = p_val["prompt"] + p_val["continuation"]
        full_inp = tokenizer(f_txt, return_tensors="pt").to(device)
        p_len = tokenizer(p_txt, return_tensors="pt").input_ids.shape[1]

        print(f"\n  Domain: [{domain_name}] ({p_key})")

        # 1. Awake clean pass to extract ground-truth hidden states
        with torch.no_grad():
            clean_out = model(**full_inp, output_hidden_states=True)
        # hidden_states[1..total_layers] are post-block outputs
        clean_states = [clean_out.hidden_states[l + 1].clone() for l in range(total_layers)]
        awake_m = compute_nll_metrics(model, full_inp, p_len)
        awake_text = track_generation_dynamics(model, tokenizer, p_txt, max_tokens=15, decoding_mode="greedy")["text"]

        # 2. Coma unassisted (alpha=0.05 on late layers)
        hooks_c = [ComaHook(damping_factor=0.05) for _ in range(total_layers - half)]
        for i, h in enumerate(hooks_c):
            h.register(blocks[half + i])
        try:
            coma_m = compute_nll_metrics(model, full_inp, p_len)
            text_coma = track_generation_dynamics(model, tokenizer, p_txt, max_tokens=15, decoding_mode="greedy")["text"]

            # 3. Static Steering Vector (Layer 11 - last intact layer)
            mean_awake_boundary = clean_states[half - 1].squeeze(0).mean(dim=0).cpu().numpy()
            svec = SteeringVector(vector=mean_awake_boundary, layer_idx=half - 1, multiplier=1.5)
            shk = ActivationSteeringHook(svec, chaotic_alpha=0.0)
            shk.register(blocks[half - 1])
            try:
                steer_m = compute_nll_metrics(model, full_inp, p_len)
                text_steer = track_generation_dynamics(model, tokenizer, p_txt, max_tokens=15, decoding_mode="greedy")["text"]
            finally:
                shk.remove()

            # 4. Single-Layer Causal Patch (Layer half restored with clean dynamic activations)
            def patch_boundary_hook(module, inp, out):
                h = out[0] if isinstance(out, tuple) else out
                seq_dim = h.shape[1]
                if seq_dim <= clean_states[half].shape[1]:
                    patched_h = clean_states[half][:, :seq_dim, :].to(h.device)
                else:
                    patched_h = h
                if isinstance(out, tuple):
                    return (patched_h,) + out[1:]
                return patched_h

            h_patch_boundary = blocks[half].register_forward_hook(patch_boundary_hook)
            try:
                patch1_m = compute_nll_metrics(model, full_inp, p_len)
                text_patch1 = track_generation_dynamics(model, tokenizer, p_txt, max_tokens=15, decoding_mode="greedy")["text"]
            finally:
                h_patch_boundary.remove()

            # 5. Full Causal Patching across all severed layers
            patch_handles = []
            for lyr in range(half, total_layers):
                def make_patch(l_idx):
                    def p_hook(mod, inp, out):
                        h = out[0] if isinstance(out, tuple) else out
                        seq_dim = h.shape[1]
                        if seq_dim <= clean_states[l_idx].shape[1]:
                            ph = clean_states[l_idx][:, :seq_dim, :].to(h.device)
                        else:
                            ph = h
                        return (ph,) + out[1:] if isinstance(out, tuple) else ph
                    return p_hook
                hnd = blocks[lyr].register_forward_hook(make_patch(lyr))
                patch_handles.append(hnd)
            try:
                fullpatch_m = compute_nll_metrics(model, full_inp, p_len)
                text_fullpatch = track_generation_dynamics(model, tokenizer, p_txt, max_tokens=15, decoding_mode="greedy")["text"]
            finally:
                for ph in patch_handles:
                    ph.remove()

        finally:
            for h in hooks_c:
                h.remove()

        domain_record = {
            "domain": domain_name,
            "prompt": p_txt,
            "awake": {**awake_m, "delta_nll": 0.0, "text": awake_text},
            "coma": {**coma_m, "delta_nll": round(coma_m["nll"] - awake_m["nll"], 4), "text": text_coma},
            "static_steer": {**steer_m, "delta_nll": round(steer_m["nll"] - awake_m["nll"], 4), "text": text_steer},
            "causal_patch_boundary": {**patch1_m, "delta_nll": round(patch1_m["nll"] - awake_m["nll"], 4), "text": text_patch1},
            "causal_patch_all_severed": {**fullpatch_m, "delta_nll": round(fullpatch_m["nll"] - awake_m["nll"], 4), "text": text_fullpatch}
        }
        rescue_results[p_key] = domain_record

        print(f"    • Awake Intact:              NLL={awake_m['nll']:<6.2f} | Top1={awake_m['top1_acc']*100:<5.1f}% | \"{awake_text[:28]}\"")
        print(f"    • Coma (L{half}..L{total_layers-1}):       NLL={coma_m['nll']:<6.2f} (Δ={coma_m['nll']-awake_m['nll']:+6.2f}) | Top1={coma_m['top1_acc']*100:<5.1f}% | \"{text_coma[:28]}\"")
        print(f"    • Static Steering (L{half-1}):     NLL={steer_m['nll']:<6.2f} (Δ={steer_m['nll']-awake_m['nll']:+6.2f}) | Top1={steer_m['top1_acc']*100:<5.1f}% | \"{text_steer[:28]}\"")
        print(f"    • Boundary Patch (L{half}):       NLL={patch1_m['nll']:<6.2f} (Δ={patch1_m['nll']-awake_m['nll']:+6.2f}) | Top1={patch1_m['top1_acc']*100:<5.1f}% | \"{text_patch1[:28]}\"")
        print(f"    • Full Causal Patch (All):   NLL={fullpatch_m['nll']:<6.2f} (Δ={fullpatch_m['nll']-awake_m['nll']:+6.2f}) | Top1={fullpatch_m['top1_acc']*100:<5.1f}% | \"{text_fullpatch[:28]}\"")

    results_data["causal_rescue"] = rescue_results

    # Save to JSON
    os.makedirs(output_dir, exist_ok=True)
    out_file = os.path.join(output_dir, f"run_qwen05b_scaling_{run_uuid}.json")
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(results_data, f, indent=2)

    elapsed = round(time.time() - start_time, 2)
    print("\n" + "=" * 88)
    print(f"✅ Experiment 06 completed in {elapsed}s.")
    print(f"📁 Results saved to: {out_file}")
    print("=" * 88)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 06: Qwen2.5-0.5B Scaling Benchmark")
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen2.5-0.5B")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_dir", type=str, default="experiments/results")
    args = parser.parse_args()

    run_scaling_benchmark(model_id=args.model_id, device=args.device, output_dir=args.output_dir)
