"""
Experiment 13: Causal Integration and Scale-Invariant Perturbational Complexity
in Project Sleeping LLM.

Scientific Question:
Do the internal representational properties observed across states reflect a true
causal capacity to propagate, transform, and integrate perturbations across layers
and tokens, or are they merely passive geometric similarities? And can two states
with equally abolished linguistic output (0% Top-1 accuracy) be sharply discriminated
by their internal causal perturbation propagation and complexity?

Methodological Advances Addressing Peer Review:
  1. Scale-Invariant Directional Evoked Response (`Delta u_hat`):
     Measures causal perturbation responses on the unit hypersphere:
       u_hat(l, t) = h(l, t) / ||h(l, t)||_2
       Delta u_hat(l, t) = || u_hat_pert(l, t) - u_hat_base(l, t) ||_2
     Because unit vectors have norm 1.0 under any scalar multiplication or RMSNorm,
     this metric is 100% immune to scale inflation or normalization artifacts.
  2. Multi-Site Causal Perturbation Transmission (`L_stim -> L_target`):
     Injects a localized directional impulse at Layer 12 (the entry of the deep zone)
     on token position t_stim = 1, and measures:
       - Causal Reach to Layer 21 (`Transmission(L12 -> L21)`): directional response
         amplitude surviving at Layer 21 across downstream tokens (`t > t_stim`).
       - Cross-Token Causal Broadcast (`Broadcast(t_1 -> t_{>1})`): how strongly the
         perturbation on token 1 is routed via self-attention to subsequent tokens
         at Layer 21 (true inter-token causal integration).
       - Scale-Invariant Spatiotemporal Perturbational Complexity (`PCI_dir`):
         Casali LZ76 complexity of the 2D (Layers L12..L21 x Channels) unit-sphere
         directional evoked response matrix `u_hat_pert - u_hat_base`.
  3. Causal Sublayer Blockade Test (Active Computation vs. Passive Freezing):
     Zeroes out the additive updates (Attention + MLP) in intermediate layers L14..L18
     and measures the causal counterfactual change `Delta_blockade` at Layer 21.
     Separates active multi-layer feature integration from passive identity pass-through.

Evaluates 6 states on Qwen/Qwen2.5-0.5B across the M=20 prompt battery:
  1. Intact Awake
  2. Deep Coma (Type A, alpha=0.05 on L12..L23)
  3. Autonomous Homeostatic Recovery (L12..L23)
  4. Covert Internal Integration (L12..L21 autonomously restored, L22..L23 damped -> 0% Top-1)
  5. Norm-Preserving Directional Scramble (Type C on L12..L23 -> 0% Top-1)
  6. Passive Identity Freeze Control (Sublayers L12..L21 muted to 5% update, skip intact)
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
    NormPreservingComaHook,
    get_sublayer_modules,
    attach_upstream_growth_estimator,
)
from src.metrics.pci import compute_casali_pci
from src.metrics.criticality import compute_participation_ratio

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
SEEN_BATTERY = exp10.SEEN_BATTERY
UNSEEN_OOD_BATTERY = exp10.UNSEEN_OOD_BATTERY
ALL_20_PROMPTS = SEEN_BATTERY + UNSEEN_OOD_BATTERY
AutonomousHomeostaticHook = exp10.AutonomousHomeostaticHook
evaluate_custom_battery = exp10.evaluate_custom_battery

exp12 = importlib.import_module("experiments.12_functional_recovery_vs_information_integration")
linear_cka = exp12.linear_cka


def attach_upstream_growth_estimator_with_sharpening(blocks, obs_start: int, obs_end: int):
    """Upstream growth estimator with the 1.05x sharpening used in experiments 10 and 13-16."""
    return attach_upstream_growth_estimator(blocks, obs_start, obs_end, sharpening=1.05)


def evaluate_causal_integration_and_pci(model, tokenizer, blocks, attn_mods, mlp_mods, prompts, device: str):
    """
    Executes three causal tests on layers L12..L21 for each prompt:
      1. Localized Impulse at L12, token pos=1 -> measures:
         - Scale-invariant directional transmission to L21 (`causal_reach_L21`)
         - Cross-token causal broadcast at L21 (`cross_token_broadcast_L21`: response on tokens t >= 2
           caused by perturbing ONLY token t = 1 at Layer 12!)
         - Scale-invariant directional PCI (`pci_dir_L12_L21`) on unit-normalized activations
      2. Counterfactual Sublayer Blockade of L14..L18 -> measures how much L21 unit direction
         changes when intermediate computations L14..L18 are severed (`counterfactual_computation_effect`)
      3. Geometric & Dynamical controls:
         - Active Transformation Rate across L12..L21: `1 - cos(h_l, h_{l+1})`
         - Stepwise Cosine Coherence: `cos(h_l, h_{l+1})`
         - Linear CKA(L11, L21)
         - Participation Ratio (PR) across L12..L21
    """
    causal_reach_list = []
    cross_tok_broadcast_list = []
    pci_dir_list = []
    counterfactual_block_list = []
    active_transform_list = []
    cos_coh_list = []
    cka_list = []
    pr_list = []

    stim_layer = 12
    target_layer = 21

    for item in prompts:
        inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)

        def capture_unit_states(perturb_l12_tok1: bool = False, block_mid_sublayers: bool = False):
            unit_states = {}
            raw_states = {}
            handles = []

            if perturb_l12_tok1:
                def stim_hook(mod, i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    rest = o[1:] if isinstance(o, tuple) else None
                    h_f = h.float().clone()
                    # Perturb ONLY token index 1 at Layer 12 with an orthogonal directional rotation
                    tok1_norm = torch.norm(h_f[:, 1:2, :], p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    g = torch.Generator(device=h.device)
                    g.manual_seed(2026)
                    rand_dir = torch.randn(h_f[:, 1:2, :].shape, generator=g, device=h.device, dtype=torch.float32)
                    rand_dir = rand_dir / torch.norm(rand_dir, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    # Mix 50% original direction + 50% orthogonal impulse, strictly preserving token-1 norm
                    mixed = 0.5 * h_f[:, 1:2, :] + 0.5 * rand_dir * tok1_norm
                    mixed = (mixed / torch.norm(mixed, p=2, dim=-1, keepdim=True).clamp(min=1e-8)) * tok1_norm
                    h_f[:, 1:2, :] = mixed
                    hm = h_f.to(h.dtype)
                    return (hm,) + rest if rest is not None else hm
                handles.append(blocks[stim_layer].register_forward_hook(stim_hook))

            if block_mid_sublayers:
                # Sever additive updates of Attention & MLP in layers L14..L18
                for m_idx in range(14, 19):
                    def zero_sub(mod, i, o):
                        if isinstance(o, tuple):
                            return (torch.zeros_like(o[0]),) + o[1:]
                        return torch.zeros_like(o)
                    handles.append(attn_mods[m_idx].register_forward_hook(zero_sub))
                    handles.append(mlp_mods[m_idx].register_forward_hook(zero_sub))

            for l_idx in range(11, 22):
                def make_rec(idx):
                    def rec(mod, i, o):
                        h = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
                        raw_states[idx] = h
                        u = h / torch.norm(h, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                        unit_states[idx] = u
                    return rec
                handles.append(blocks[l_idx].register_forward_hook(make_rec(l_idx)))

            with torch.no_grad():
                model(**inp)
            for h in handles:
                h.remove()
            return unit_states, raw_states

        u_base, r_base = capture_unit_states(perturb_l12_tok1=False, block_mid_sublayers=False)
        u_pert, _ = capture_unit_states(perturb_l12_tok1=True, block_mid_sublayers=False)
        u_block, _ = capture_unit_states(perturb_l12_tok1=False, block_mid_sublayers=True)

        # 1. Causal Reach at Layer 21 on the stimulated token (t=1)
        delta_u_L21_tok1 = torch.norm(u_pert[target_layer][0, 1, :] - u_base[target_layer][0, 1, :], p=2).item()
        causal_reach_list.append(delta_u_L21_tok1)

        # 2. Cross-Token Causal Broadcast at Layer 21 (effect on downstream tokens t >= 2 from stimulating ONLY t=1 at L12)
        delta_u_L21_downstream = torch.norm(
            u_pert[target_layer][0, 2:, :] - u_base[target_layer][0, 2:, :], p=2, dim=-1
        ).mean().item()
        cross_tok_broadcast_list.append(delta_u_L21_downstream)

        # 3. Scale-Invariant Spatiotemporal PCI (`pci_dir`) across L12..L21 on downstream tokens
        # Stack directional difference [10 layers (L12..L21), d_model] averaged over tokens t >= 1
        evoked_dir_matrix = torch.stack(
            [(u_pert[l_idx][0, 1:, :] - u_base[l_idx][0, 1:, :]).abs().mean(dim=0) for l_idx in range(12, 22)],
            dim=0
        ).numpy()
        rng = np.random.default_rng(42)
        # Fixed scale-invariant threshold on unit sphere (e.g., noise floor std = 0.002 on unit vector)
        unit_noise_floor = rng.normal(0.0, 0.002, size=evoked_dir_matrix.shape)
        pci_dir = compute_casali_pci(evoked_dir_matrix, baseline_noise=unit_noise_floor, significance_percentile=99.0)
        pci_dir_list.append(pci_dir)

        # 4. Counterfactual Sublayer Blockade Impact at Layer 21
        blockade_impact = torch.norm(
            u_block[target_layer][0, 1:, :] - u_base[target_layer][0, 1:, :], p=2, dim=-1
        ).mean().item()
        counterfactual_block_list.append(blockade_impact)

        # 5. Geometric & Dynamical controls across L12..L21
        cos_steps = []
        for l_idx in range(12, 21):
            c = F.cosine_similarity(r_base[l_idx][0, 1:, :], r_base[l_idx + 1][0, 1:, :], dim=-1).mean().item()
            cos_steps.append(c)
        mean_cos = float(np.mean(cos_steps))
        cos_coh_list.append(mean_cos)
        active_transform_list.append(1.0 - mean_cos)

        cka_val = linear_cka(r_base[11][0, 1:, :].numpy(), r_base[21][0, 1:, :].numpy())
        cka_list.append(cka_val)

        late_concat = torch.cat([r_base[l_idx][0, 1:, :] for l_idx in range(12, 22)], dim=0).numpy()
        pr_list.append(compute_participation_ratio(late_concat))

    return {
        "causal_reach_L12_to_L21": round(float(np.mean(causal_reach_list)), 4),
        "cross_token_broadcast_L21": round(float(np.mean(cross_tok_broadcast_list)), 4),
        "pci_directional": round(float(np.mean(pci_dir_list)), 4),
        "counterfactual_sublayer_blockade_impact": round(float(np.mean(counterfactual_block_list)), 4),
        "stepwise_cosine_coherence": round(float(np.mean(cos_coh_list)), 4),
        "active_transformation_rate": round(float(np.mean(active_transform_list)), 4),
        "inter_layer_cka_L11_L21": round(float(np.mean(cka_list)), 4),
        "participation_ratio": round(float(np.mean(pr_list)), 2),
    }


def run_experiment_13():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 108)
    print("🔬 Experiment 13: Causal Integration, Cross-Token Broadcast & Scale-Invariant Perturbational Complexity")
    print(f"Run UUID:  {run_uuid}")
    print(f"Timestamp: {now.isoformat()}")
    print("=" * 108)

    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
    ).to(device)
    mdl.eval()

    blocks, attn_mods, mlp_mods = get_sublayer_modules(mdl)
    n_layers = len(blocks)
    late_indices = list(range(12, 24))
    eval_prompts = SEEN_BATTERY[:5] + UNSEEN_OOD_BATTERY[:5]  # 10 balanced prompts across all domains

    states = [
        ("1_intact_awake", "Intact Awake Baseline"),
        ("2_deep_coma_type_a", "Deep Coma (Type A, alpha=0.05 on L12-L23)"),
        ("3_autonomous_homeostatic", "Autonomous Homeostatic Recovery (L12-L23)"),
        ("4_covert_integration_cmd", "Covert Integration / Readout Blockade (L12-L21 Rescued, L22-L23 Damped)"),
        ("5_directional_scramble_type_c", "Norm-Preserving Directional Scramble (Type C on L12-L23)"),
        ("6_passive_identity_freeze", "Passive Identity Skip-Through Control (Sublayers L12-L21 damped to 0.02)"),
    ]

    results = {
        "experiment": "13_causal_integration_and_perturbational_complexity",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "model_id": model_id,
        "states": {},
    }

    print(
        f"\n{'State':<32} | {'NLL':>5} {'Top1':>5} | "
        f"{'Reach21':>7} {'Broadcast':>9} {'PCI_dir':>7} {'BlockImp':>8} | "
        f"{'CosCoh':>6} {'ActTrf':>6} {'CKA':>5} {'PR':>5}"
    )
    print("-" * 108)

    for s_key, s_desc in states:
        active_hooks = []
        obs_handles = []

        if s_key == "1_intact_awake":
            pass
        elif s_key == "2_deep_coma_type_a":
            for idx in late_indices:
                h = ComaHook(damping_factor=0.05)
                h.register(blocks[idx])
                active_hooks.append(h)
        elif s_key == "3_autonomous_homeostatic":
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif s_key == "4_covert_integration_cmd":
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in range(12, 22):
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif s_key == "5_directional_scramble_type_c":
            for idx in late_indices:
                nh = NormPreservingComaHook(alpha=0.05, seed=42 + idx)
                nh.register(blocks[idx])
                active_hooks.append(nh)
        elif s_key == "6_passive_identity_freeze":
            for idx in range(12, 22):
                ha = ComaHook(damping_factor=0.02)
                hm = ComaHook(damping_factor=0.02)
                ha.register(attn_mods[idx])
                hm.register(mlp_mods[idx])
                active_hooks.extend([ha, hm])

        func_m = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)
        caus_m = evaluate_causal_integration_and_pci(mdl, tok, blocks, attn_mods, mlp_mods, eval_prompts, device)

        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        results["states"][s_key] = {
            "description": s_desc,
            "functional": func_m,
            "causal_and_geometric": caus_m,
        }

        print(
            f"{s_key:<32} | "
            f"{func_m['nll_mean']:>5.2f} {func_m['top1_mean']*100:>4.1f}% | "
            f"{caus_m['causal_reach_L12_to_L21']:>7.4f} "
            f"{caus_m['cross_token_broadcast_L21']:>9.4f} "
            f"{caus_m['pci_directional']:>7.4f} "
            f"{caus_m['counterfactual_sublayer_blockade_impact']:>8.4f} | "
            f"{caus_m['stepwise_cosine_coherence']:>6.3f} "
            f"{caus_m['active_transformation_rate']:>6.3f} "
            f"{caus_m['inter_layer_cka_L11_L21']:>5.3f} "
            f"{caus_m['participation_ratio']:>5.1f}"
        )

    results["duration_seconds"] = round(time.time() - start_time, 2)
    out_path = f"experiments/results/run_exp13_causal_integration_pci_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 108)
    print(f"✅ Experiment 13 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 108)


if __name__ == "__main__":
    run_experiment_13()
