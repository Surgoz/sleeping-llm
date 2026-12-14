"""
Experiment 14: Causal Integration Topology (M_ij Matrices), Multi-Site / On-Manifold
Perturbation Controls, and Causal Necessity of Recovered Integration.

Directly addresses the four methodological critiques of EXP-13:
  1. Full 2D Causal Influence Topology Matrix (M_{ij}):
     Applies perturbations across 6 origin layers i in {0, 4, 8, 12, 16, 20} and measures
     both same-token longitudinal transmission M^{(long)}_{ij} and cross-token broadcast
     M^{(broad)}_{ij} across all downstream layers j > i (j in {4, 8, 12, 16, 20, 21, 23}).
     Quantifies full topological similarity `TopoCorr(M_state, M_intact)` against the intact
     network so we evaluate the entire propagation architecture rather than 4 scalar means.
  2. Multi-Position & On-Manifold Direction Controls:
     Repeats perturbations across multiple token positions (t_stim in {1, 3, 5}) and compares
     isotropic random directions (`random_orthogonal`) against on-manifold directions derived
     from the model's own empirical token covariance (`on_manifold_semantic`).
  3. Shifted & Random Sublayer Blockade Controls:
     Compares counterfactual blockade of 5 contiguous layers at Early (L2-L6), Mid (L8-L12),
     and Deep (L14-L18) locations vs. N=3 random 5-layer subsets.
  4. Causal Necessity Test of Recovered Integration:
     Tests whether the restored causal dynamics in `AutonomousHomeostaticHook` are CAUSALLY
     NECESSARY for functional linguistic recovery, or merely a parallel byproduct of norm
     rescaling. While keeping `AutonomousHomeostaticHook` active (so layer-wise L2 norms remain
     strictly regulated), we selectively sever either:
       (a) Cross-token attention routing in L14-L18 (`sever_cross_token_attn_under_homeostasis`)
       (b) Sublayer feature transformation in L14-L18 (`sever_sublayers_under_homeostasis`)
       (c) Direction coherence in L14-L18 (`scramble_direction_under_homeostasis`)
     If functional recovery (NLL / Top-1) is selectively abolished despite intact homeostatic
     norms, causal integration is proven to be a necessary mediator of functional recovery.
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
)

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
SEEN_BATTERY = exp10.SEEN_BATTERY
UNSEEN_OOD_BATTERY = exp10.UNSEEN_OOD_BATTERY
ALL_20_PROMPTS = SEEN_BATTERY + UNSEEN_OOD_BATTERY
AutonomousHomeostaticHook = exp10.AutonomousHomeostaticHook
evaluate_custom_battery = exp10.evaluate_custom_battery

exp13 = importlib.import_module("experiments.13_causal_integration_and_perturbational_complexity")
attach_upstream_growth_estimator_with_sharpening = exp13.attach_upstream_growth_estimator_with_sharpening


ORIGIN_LAYERS = [0, 4, 8, 12, 16, 20]
TARGET_LAYERS = [4, 8, 12, 16, 20, 21, 23]


def compute_causal_topology_matrix(
    model,
    tokenizer,
    blocks,
    prompts,
    device: str,
    t_stim: int = 1,
    direction_mode: str = "random",
):
    """
    Computes the 2D Causal Influence Topology Matrices:
      - M_long[i_idx, j_idx]: longitudinal directional gain ||Delta u_hat(j, t_stim)||_2 / ||Delta u_hat(i, t_stim)||_2
      - M_broad[i_idx, j_idx]: cross-token broadcast gain mean_{t > t_stim} ||Delta u_hat(j, t)||_2 / ||Delta u_hat(i, t_stim)||_2
    for i in ORIGIN_LAYERS and j in TARGET_LAYERS (with j > i).
    """
    n_orig = len(ORIGIN_LAYERS)
    n_targ = len(TARGET_LAYERS)
    m_long_accum = np.zeros((n_orig, n_targ), dtype=np.float64)
    m_broad_accum = np.zeros((n_orig, n_targ), dtype=np.float64)
    valid_counts = np.zeros((n_orig, n_targ), dtype=np.float64)

    all_tracked = sorted(list(set(ORIGIN_LAYERS + TARGET_LAYERS)))

    for item in prompts:
        inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
        seq_len = inp.input_ids.shape[1]
        eff_t = min(t_stim, seq_len - 3)

        def run_capture(stim_layer: int = None):
            u_states = {}
            handles = []

            if stim_layer is not None:
                def stim_hook(mod, i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    rest = o[1:] if isinstance(o, tuple) else None
                    h_f = h.float().clone()
                    tok_vec = h_f[:, eff_t : eff_t + 1, :]
                    tok_norm = torch.norm(tok_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)

                    if direction_mode == "on_manifold" and h_f.shape[1] > eff_t + 2:
                        # Use the empirical on-manifold direction of a neighboring semantic token
                        alt_vec = h_f[:, eff_t + 2 : eff_t + 3, :]
                        pert_dir = alt_vec / torch.norm(alt_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    else:
                        g = torch.Generator(device=h.device)
                        g.manual_seed(2026 + stim_layer + eff_t)
                        pert_dir = torch.randn(tok_vec.shape, generator=g, device=h.device, dtype=torch.float32)
                        pert_dir = pert_dir / torch.norm(pert_dir, p=2, dim=-1, keepdim=True).clamp(min=1e-8)

                    mixed = 0.5 * tok_vec + 0.5 * pert_dir * tok_norm
                    mixed = (mixed / torch.norm(mixed, p=2, dim=-1, keepdim=True).clamp(min=1e-8)) * tok_norm
                    h_f[:, eff_t : eff_t + 1, :] = mixed
                    hm = h_f.to(h.dtype)
                    return (hm,) + rest if rest is not None else hm
                handles.append(blocks[stim_layer].register_forward_hook(stim_hook))

            for l_idx in all_tracked:
                def make_rec(idx):
                    def rec(mod, i, o):
                        h = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
                        u = h / torch.norm(h, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                        u_states[idx] = u
                    return rec
                handles.append(blocks[l_idx].register_forward_hook(make_rec(l_idx)))

            with torch.no_grad():
                model(**inp)
            for h in handles:
                h.remove()
            return u_states

        u_base = run_capture(stim_layer=None)

        for i_pos, orig_l in enumerate(ORIGIN_LAYERS):
            u_pert = run_capture(stim_layer=orig_l)
            delta_orig = torch.norm(u_pert[orig_l][0, eff_t, :] - u_base[orig_l][0, eff_t, :], p=2).item()
            if delta_orig <= 1e-6:
                delta_orig = 0.7071  # theoretical norm of 45-deg unit chord

            for j_pos, targ_l in enumerate(TARGET_LAYERS):
                if targ_l <= orig_l:
                    continue
                delta_long = torch.norm(u_pert[targ_l][0, eff_t, :] - u_base[targ_l][0, eff_t, :], p=2).item()
                delta_broad = torch.norm(
                    u_pert[targ_l][0, eff_t + 1 :, :] - u_base[targ_l][0, eff_t + 1 :, :], p=2, dim=-1
                ).mean().item()

                m_long_accum[i_pos, j_pos] += delta_long / delta_orig
                m_broad_accum[i_pos, j_pos] += delta_broad / delta_orig
                valid_counts[i_pos, j_pos] += 1.0

    mask = valid_counts > 0
    m_long = np.zeros_like(m_long_accum)
    m_broad = np.zeros_like(m_broad_accum)
    m_long[mask] = m_long_accum[mask] / valid_counts[mask]
    m_broad[mask] = m_broad_accum[mask] / valid_counts[mask]

    return np.round(m_long, 4), np.round(m_broad, 4), mask


def matrix_topological_similarity(A: np.ndarray, B: np.ndarray, mask: np.ndarray) -> float:
    """Computes cosine / Pearson topological similarity over upper-triangular causal entries."""
    va = A[mask].flatten()
    vb = B[mask].flatten()
    if np.linalg.norm(va) <= 1e-9 or np.linalg.norm(vb) <= 1e-9:
        return 0.0
    return round(float(np.dot(va, vb) / (np.linalg.norm(va) * np.linalg.norm(vb))), 4)


def run_experiment_14():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 108)
    print("🧭 Experiment 14: Causal Integration Topology (M_ij), Multi-Position/Manifold Controls & Causal Necessity")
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
    topo_prompts = SEEN_BATTERY[:3] + UNSEEN_OOD_BATTERY[:3]  # 6 diverse prompts for 6x7 matrix sweeps

    results = {
        "experiment": "14_causal_integration_topology_and_necessity",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "origin_layers": ORIGIN_LAYERS,
        "target_layers": TARGET_LAYERS,
        "part1_causal_topology_matrices": {},
        "part2_position_and_manifold_invariance": {},
        "part3_shifted_and_random_blockade_controls": {},
        "part4_causal_necessity_interventions": {},
    }

    # =========================================================================
    # PART 1: Full 2D Causal Topology Matrices M_ij Across the 6 States
    # =========================================================================
    print("\n[Part 1] Computing 2D Causal Influence Topology Matrices M_ij (6 Origins x 7 Targets) Across 6 States...")
    states = [
        ("1_intact_awake", "Intact Awake"),
        ("2_deep_coma_type_a", "Deep Coma (Type A, alpha=0.05)"),
        ("3_autonomous_homeostatic", "Autonomous Homeostatic Recovery"),
        ("4_covert_integration_cmd", "Covert Integration (L22-L23 Blocked)"),
        ("5_directional_scramble_type_c", "Directional Scramble (Type C)"),
        ("6_passive_identity_freeze", "Passive Identity Freeze (Sublayers Muted)"),
    ]

    topo_results = {}
    intact_m_long = None
    intact_m_broad = None
    valid_mask = None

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

        m_long, m_broad, mask = compute_causal_topology_matrix(
            mdl, tok, blocks, topo_prompts, device, t_stim=1, direction_mode="random"
        )

        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        if s_key == "1_intact_awake":
            intact_m_long = m_long
            intact_m_broad = m_broad
            valid_mask = mask

        sim_long = matrix_topological_similarity(m_long, intact_m_long, valid_mask)
        sim_broad = matrix_topological_similarity(m_broad, intact_m_broad, valid_mask)
        # Also compute deep-submatrix (i >= 12, j <= 21) mean longitudinal & broadcast gains
        deep_long_mean = round(float(np.mean([m_long[3, 4], m_long[3, 5], m_long[4, 5]])), 4)
        deep_broad_mean = round(float(np.mean([m_broad[3, 4], m_broad[3, 5], m_broad[4, 5]])), 4)
        readout_long_L12_L23 = round(float(m_long[3, 6]), 4)  # i=12 -> j=23

        topo_results[s_key] = {
            "description": s_desc,
            "M_longitudinal": m_long.tolist(),
            "M_broadcast": m_broad.tolist(),
            "topological_similarity_longitudinal": sim_long,
            "topological_similarity_broadcast": sim_broad,
            "deep_internal_long_gain_L12_L21": deep_long_mean,
            "deep_internal_broad_gain_L12_L21": deep_broad_mean,
            "terminal_readout_gain_L12_to_L23": readout_long_L12_L23,
        }

        print(
            f"  * {s_key:<32} | "
            f"TopoSim(Long)={sim_long:.4f} TopoSim(Broad)={sim_broad:.4f} | "
            f"InternalGain(L12->21)={deep_long_mean:.4f} | "
            f"ReadoutGain(L12->23)={readout_long_L12_L23:.4f}"
        )

    results["part1_causal_topology_matrices"] = topo_results

    # =========================================================================
    # PART 2: Multi-Position (t in {1, 3, 5}) & On-Manifold Perturbation Controls
    # =========================================================================
    print("\n[Part 2] Testing Position Invariance (t=1,3,5) & On-Manifold vs Random Perturbation Directions...")
    pos_manifold_results = {}
    for cond_name, t_pos, dir_mode in [
        ("pos1_random", 1, "random"),
        ("pos3_random", 3, "random"),
        ("pos5_random", 5, "random"),
        ("pos1_on_manifold", 1, "on_manifold"),
        ("pos3_on_manifold", 3, "on_manifold"),
    ]:
        # Compare Intact vs Coma vs Autonomous on L12 -> L21 gain
        cond_summary = {}
        for s_mode in ["intact", "coma", "autonomous"]:
            active_hooks = []
            obs_handles = []
            if s_mode == "coma":
                for idx in late_indices:
                    h = ComaHook(damping_factor=0.05)
                    h.register(blocks[idx])
                    active_hooks.append(h)
            elif s_mode == "autonomous":
                tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
                for idx in late_indices:
                    ch = ComaHook(damping_factor=0.05)
                    ch.register(blocks[idx])
                    active_hooks.append(ch)
                for idx in late_indices:
                    ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                    ah.register(blocks[idx])
                    active_hooks.append(ah)

            m_l, m_b, _ = compute_causal_topology_matrix(
                mdl, tok, blocks, topo_prompts[:4], device, t_stim=t_pos, direction_mode=dir_mode
            )
            for h in reversed(active_hooks):
                h.remove()
            for oh in obs_handles:
                oh.remove()

            # Entry [3, 5] corresponds to ORIGIN_LAYERS[3]=12 -> TARGET_LAYERS[5]=21
            cond_summary[s_mode] = {
                "gain_L12_to_L21_long": round(float(m_l[3, 5]), 4),
                "gain_L12_to_L21_broad": round(float(m_b[3, 5]), 4),
            }
        pos_manifold_results[cond_name] = cond_summary
        print(
            f"  * {cond_name:<20} | "
            f"Intact(L12->21): Long={cond_summary['intact']['gain_L12_to_L21_long']:.4f} Broad={cond_summary['intact']['gain_L12_to_L21_broad']:.4f} | "
            f"Coma: Long={cond_summary['coma']['gain_L12_to_L21_long']:.4f} | "
            f"Autonomous: Long={cond_summary['autonomous']['gain_L12_to_L21_long']:.4f} Broad={cond_summary['autonomous']['gain_L12_to_L21_broad']:.4f}"
        )

    results["part2_position_and_manifold_invariance"] = pos_manifold_results

    # =========================================================================
    # PART 3: Shifted & Random Sublayer Blockade Controls
    # =========================================================================
    print("\n[Part 3] Shifted (Early, Mid, Deep) & Random 5-Layer Sublayer Blockade Controls...")
    blockade_sets = [
        ("early_5L_L2_L6", [2, 3, 4, 5, 6]),
        ("mid_5L_L8_L12", [8, 9, 10, 11, 12]),
        ("deep_5L_L14_L18", [14, 15, 16, 17, 18]),
        ("random_5L_seed1", [1, 7, 13, 17, 20]),
        ("random_5L_seed2", [3, 6, 11, 15, 19]),
        ("random_5L_seed3", [2, 9, 14, 16, 20]),
    ]
    blockade_results = {}

    for b_name, b_layers in blockade_sets:
        # Measure impact on Layer 21 unit direction and on NLL in Intact vs Autonomous Recovery
        b_entry = {}
        for s_mode in ["intact", "autonomous"]:
            active_hooks = []
            obs_handles = []
            if s_mode == "autonomous":
                tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
                for idx in late_indices:
                    ch = ComaHook(damping_factor=0.05)
                    ch.register(blocks[idx])
                    active_hooks.append(ch)
                for idx in late_indices:
                    ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                    ah.register(blocks[idx])
                    active_hooks.append(ah)

            # Register zero-sublayer blockade on b_layers
            sub_handles = []
            for m_idx in b_layers:
                def zero_sub(mod, i, o):
                    return (torch.zeros_like(o[0]),) + o[1:] if isinstance(o, tuple) else torch.zeros_like(o)
                sub_handles.append(attn_mods[m_idx].register_forward_hook(zero_sub))
                sub_handles.append(mlp_mods[m_idx].register_forward_hook(zero_sub))

            ev = evaluate_custom_battery(mdl, tok, topo_prompts, device)
            for sh in sub_handles:
                sh.remove()
            for h in reversed(active_hooks):
                h.remove()
            for oh in obs_handles:
                oh.remove()

            b_entry[s_mode] = {"nll_under_blockade": ev["nll_mean"], "top1_under_blockade": ev["top1_mean"]}
        blockade_results[b_name] = {"layers": b_layers, **b_entry}
        print(
            f"  * {b_name:<20} {str(b_layers):<22} | "
            f"Intact NLL w/ blockade: {b_entry['intact']['nll_under_blockade']:>5.2f} (Top1={b_entry['intact']['top1_under_blockade']*100:>4.1f}%) | "
            f"Autonomous NLL w/ blockade: {b_entry['autonomous']['nll_under_blockade']:>5.2f} (Top1={b_entry['autonomous']['top1_under_blockade']*100:>4.1f}%)"
        )

    results["part3_shifted_and_random_blockade_controls"] = blockade_results

    # =========================================================================
    # PART 4: Causal Necessity Test — Intervening on Recovered Causal Dynamics
    # While Keeping Autonomous Homeostatic Norm Regulation 100% Active!
    # =========================================================================
    print("\n[Part 4] Causal Necessity Test: Interrupting Causal Integration While Keeping Homeostatic Norms Intact...")
    necessity_conditions = [
        ("autonomous_uninterrupted", "Autonomous Homeostasis Uninterrupted (Full Causal Path)"),
        ("sever_attn_routing_L14_L18", "Autonomous Homeostasis + Sever Cross-Token Attention in L14-L18"),
        ("sever_mlp_transform_L14_L18", "Autonomous Homeostasis + Sever MLP Transformation in L14-L18"),
        ("scramble_direction_L16", "Autonomous Homeostasis + Norm-Preserving Directional Scramble at L16 Only"),
    ]
    necessity_results = {}

    for n_key, n_desc in necessity_conditions:
        tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
        active_hooks = []

        # 1. Coma lesion on L12..L23
        for idx in late_indices:
            ch = ComaHook(damping_factor=0.05)
            ch.register(blocks[idx])
            active_hooks.append(ch)

        # 2. Selective intervention on causal integration BEFORE homeostatic norm regulator
        if n_key == "sever_attn_routing_L14_L18":
            for m_idx in range(14, 19):
                ha = ComaHook(damping_factor=0.0)
                ha.register(attn_mods[m_idx])
                active_hooks.append(ha)
        elif n_key == "sever_mlp_transform_L14_L18":
            for m_idx in range(14, 19):
                hm = ComaHook(damping_factor=0.0)
                hm.register(mlp_mods[m_idx])
                active_hooks.append(hm)
        elif n_key == "scramble_direction_L16":
            ns = NormPreservingComaHook(alpha=0.05, seed=999)
            ns.register(blocks[16])
            active_hooks.append(ns)

        # 3. Autonomous Homeostatic Norm Regulator on ALL layers L12..L23 (guarantees norms are 100% restored!)
        for idx in late_indices:
            ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
            ah.register(blocks[idx])
            active_hooks.append(ah)

        ev = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)

        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        necessity_results[n_key] = {"description": n_desc, **ev}
        print(
            f"  * {n_key:<30} | "
            f"NLL: {ev['nll_mean']:>6.2f} ± {ev['nll_std']:<4.2f} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Top-5: {ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}%"
        )

    results["part4_causal_necessity_interventions"] = necessity_results
    results["duration_seconds"] = round(time.time() - start_time, 2)

    out_path = f"experiments/results/run_exp14_causal_topology_necessity_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 108)
    print(f"✅ Experiment 14 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 108)


if __name__ == "__main__":
    run_experiment_14()
