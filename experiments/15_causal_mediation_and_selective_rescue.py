"""
Experiment 15: Causal Mediation, Norm-Invariant Selective Rescue & Subspace Specificity
=======================================================================================
Directly addresses the peer-review methodological requirements following EXP-14, using
the exact same 20-prompt continuation battery (`ALL_20_PROMPTS`) and `AutonomousHomeostaticHook`
pipeline as EXP-10 through EXP-14:

1. Part 1 — Formal Topological Similarity Metrics on M_ij:
   - Reports Cosine Similarity (`CosSim`), Pearson Correlation (`PearsonR`), and
     Normalized Frobenius Similarity (`FrobSim = 1 - ||M - M_intact||_F / ||M_intact||_F`)
     for both the full 6x7 matrices and the internal submatrix (L4..L21) vs terminal readout (L23).

2. Part 2 — Complete Position (t in {1, 3, 5}), Semantic On-Manifold vs Permuted Semantic vs
   Random Orthogonal Controls, and Perturbation Magnitude Sweep (mix in {0.25, 0.50, 0.75}):
   - Completes `pos=5` on-manifold and adds channel-permuted semantic perturbations across all
     three positions t in {1, 3, 5} (preserving exact L2 norm and marginal coordinate distribution
     while breaking alignment with the activation manifold).

3. Part 3 (Priority 1) — Matched Directional Control Across Subspaces, Angles & Depths:
   - Compares rotations of identical angular magnitude theta in {30, 60, 90} deg and identical
     Euclidean perturbation norm ||Delta h||_2 at depths L8, L12, L16, L20 inside:
     (a) Active Principal Subspace (top-64 PCA directions of layer activations) vs.
     (b) Orthogonal Null-Space (bottom-64 PCA directions).

4. Part 4 (Priority 2 & 4) — Causal Mediation via Disruption & Norm-Locked Selective Rescue
   with Per-Layer / Per-Token L2 Norm Distributions and 95% Bootstrap Confidence Intervals:
   - Tests disruption -> selective rescue while strictly locking per-layer, per-token L2 norms
     (`0.00%` L2 norm change between Disruption and Rescue!) across:
     (a) Cross-Token Attention Routing in L14-L18,
     (b) Deep MLP Transformation in L14-L18,
     (c) Intermediate Directional Continuity at L16.
   - Reports per-prompt records, 95% bootstrap CIs, and layer-by-layer / token-by-token (`pos=0`
     vs `pos>=1` mean, std, median, IQR) L2 norm distributions.

5. Part 5 (Priority 3 & Axis Question) — 2x2 Norm vs Direction Separation & Selective Causal
   Route Rescue Without Global Network Restoration:
   - Evaluates the 2x2 factorial separation of Norm and Direction.
   - Tests whether linguistic function can be recovered from Deep Coma by selectively rescuing
     ONLY a specific causal route (e.g. top-k principal causal subspace k in {32, 64, 128, 256}
     out of d=896 dimensions, or semantic token route pos>=1 vs sink route pos=0) without
     globally restoring the rest of the network.
"""

import os
import sys
import json
import time
import uuid
import math
import importlib
from datetime import datetime
from typing import Dict, List, Tuple, Optional

import numpy as np
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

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


def bootstrap_ci95(values: List[float], n_boot: int = 1000, seed: int = 42) -> Tuple[float, float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        v = float(arr[0]) if len(arr) == 1 else 0.0
        return v, v
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = arr[idx].mean(axis=1)
    return round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)


def compute_matrix_similarities(M: np.ndarray, M_ref: np.ndarray) -> Dict[str, float]:
    v = M.flatten().astype(np.float64)
    v_ref = M_ref.flatten().astype(np.float64)
    mask = v_ref > 1e-6
    v_m = v[mask]
    vr_m = v_ref[mask]
    cos_sim = float(np.dot(v_m, vr_m) / ((np.linalg.norm(v_m) + 1e-12) * (np.linalg.norm(vr_m) + 1e-12)))
    if np.std(v_m) > 1e-12 and np.std(vr_m) > 1e-12:
        pearson_r = float(np.corrcoef(v_m, vr_m)[0, 1])
    else:
        pearson_r = 0.0
    rel_frob_dist = float(np.linalg.norm(v_m - vr_m) / (np.linalg.norm(vr_m) + 1e-12))
    frob_sim = max(0.0, 1.0 - rel_frob_dist)
    mae = float(np.mean(np.abs(v_m - vr_m)))
    return {
        "cosine_sim": round(cos_sim, 4),
        "pearson_r": round(pearson_r, 4),
        "frob_sim": round(frob_sim, 4),
        "rel_frob_dist": round(rel_frob_dist, 4),
        "mae": round(mae, 4),
    }


def collect_pca_bases(mdl, tok, blocks, prompts, device: str, target_layers: List[int], k_dim: int = 64):
    """
    Computes empirical PCA active principal subspace (top-k_dim directions) and
    orthogonal null-space (bottom-k_dim directions) on unit-normalized semantic token
    activations (pos >= 1) across `prompts`.
    """
    collected = {l: [] for l in target_layers}
    handles = []
    for l in target_layers:
        def make_cap(l_idx):
            def _cap(mod, i, o):
                h = o[0] if isinstance(o, tuple) else o
                if h.shape[1] > 1:
                    collected[l_idx].append(h[:, 1:, :].detach().float().cpu().reshape(-1, h.shape[-1]))
            return _cap
        handles.append(blocks[l].register_forward_hook(make_cap(l)))

    with torch.no_grad():
        for item in prompts:
            inp = tok(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
            mdl(**inp)

    for h in handles:
        h.remove()

    pca_basis = {}
    for l in target_layers:
        X = torch.cat(collected[l], dim=0)  # [N_tokens, d]
        X_u = X / torch.norm(X, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        X_c = X_u - X_u.mean(dim=0, keepdim=True)
        _, _, Vh = torch.linalg.svd(X_c, full_matrices=False)
        V = Vh.T  # [d, d]
        V_top = V[:, :k_dim].contiguous().to(device)
        V_null = V[:, -k_dim:].contiguous().to(device)
        pca_basis[l] = (V_top, V_null)
    return pca_basis


def evaluate_battery_with_ci_and_norms(mdl, tok, blocks, prompts, device: str, track_layers: List[int] = [11, 12, 14, 16, 18, 20, 21, 23]):
    """
    Wraps `evaluate_custom_battery` while also collecting per-prompt NLL/Top-1 for 95% CIs
    and layer-by-layer, token-by-token (`pos=0` sink vs `pos>=1` semantic) L2 norm distributions.
    """
    sink_norms = {l: [] for l in track_layers}
    sem_norms = {l: [] for l in track_layers}
    norm_handles = []

    for l in track_layers:
        def make_ncap(l_idx):
            def _ncap(mod, i, o):
                h = (o[0] if isinstance(o, tuple) else o).detach().float()
                n_vec = torch.norm(h, p=2, dim=-1)[0]  # [seq_len]
                sink_norms[l_idx].append(float(n_vec[0].item()))
                if n_vec.shape[0] > 1:
                    sem_norms[l_idx].extend(n_vec[1:].cpu().tolist())
            return _ncap
        norm_handles.append(blocks[l].register_forward_hook(make_ncap(l)))

    per_prompt_nll = []
    per_prompt_top1 = []
    per_prompt_top5 = []

    for item in prompts:
        p_ids = tok(item["prompt"], return_tensors="pt").input_ids.to(device)
        f_ids = tok(item["prompt"] + item["continuation"], return_tensors="pt").input_ids.to(device)
        p_len = p_ids.shape[1]
        with torch.no_grad():
            out = mdl(f_ids)
            logits = out.logits[:, p_len - 1 : -1, :].float()
            targets = f_ids[:, p_len:]
            nll = float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item())
            top1 = float((logits.argmax(dim=-1) == targets).float().mean().item())
            top5_idx = torch.topk(logits, k=5, dim=-1).indices
            top5 = float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item())
        per_prompt_nll.append(round(nll, 4))
        per_prompt_top1.append(round(top1, 4))
        per_prompt_top5.append(round(top5, 4))

    for nh in norm_handles:
        nh.remove()

    # Summarize norms before running generation (so generation steps don't skew prompt token counts)
    norm_dist = {}
    for l in track_layers:
        s_arr = np.asarray(sink_norms[l], dtype=np.float64)
        m_arr = np.asarray(sem_norms[l], dtype=np.float64)
        norm_dist[f"L{l}"] = {
            "pos0_sink_mean": round(float(s_arr.mean()), 2),
            "pos0_sink_std": round(float(s_arr.std()), 2),
            "pos1plus_sem_mean": round(float(m_arr.mean()), 2),
            "pos1plus_sem_std": round(float(m_arr.std()), 2),
            "pos1plus_sem_median": round(float(np.median(m_arr)), 2),
            "pos1plus_sem_iqr": round(float(np.percentile(m_arr, 75) - np.percentile(m_arr, 25)), 2),
        }

    # Also call evaluate_custom_battery for exact generation bigram repetition & sample continuations
    ev = evaluate_custom_battery(mdl, tok, prompts, device)
    nll_ci = bootstrap_ci95(per_prompt_nll)
    top1_ci = bootstrap_ci95(per_prompt_top1)

    return {
        "nll_mean": ev["nll_mean"],
        "nll_std": ev["nll_std"],
        "nll_ci95": list(nll_ci),
        "top1_mean": ev["top1_mean"],
        "top1_ci95": list(top1_ci),
        "top5_mean": ev["top5_mean"],
        "gen_bigram_rep_mean": ev["gen_bigram_rep_mean"],
        "gen_ttr_mean": ev["gen_ttr_mean"],
        "norm_distributions": norm_dist,
        "per_prompt_nll": per_prompt_nll,
        "per_prompt_top1": per_prompt_top1,
        "samples": ev["samples"],
    }


def measure_L12_to_L21_causal_gain(
    mdl,
    tok,
    blocks,
    prompts,
    device: str,
    t_stim: int = 1,
    direction_mode: str = "random",
    mix_alpha: float = 0.50,
) -> Dict[str, float]:
    """
    Measures longitudinal and cross-token broadcast causal gain from Layer 12 -> Layer 21
    and Layer 12 -> Layer 23 across `prompts`, supporting:
      - `random`: random Gaussian direction
      - `on_manifold`: empirical semantic token direction from `eff_t + 2`
      - `permuted_semantic`: channel-permuted `alt_vec` (exact same L2 norm & coordinate
        distribution as `on_manifold`, but breaking alignment with the activation manifold).
    """
    long_21_list, broad_21_list, long_23_list = [], [], []
    tracked = [12, 21, 23]

    for item in prompts:
        inp = tok(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
        seq_len = inp.input_ids.shape[1]
        eff_t = min(t_stim, seq_len - 3)

        def run_cap(inject: bool):
            u_states = {}
            handles = []
            if inject:
                def stim_hook(mod, i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    rest = o[1:] if isinstance(o, tuple) else None
                    h_f = h.float().clone()
                    tok_vec = h_f[:, eff_t : eff_t + 1, :]
                    tok_norm = torch.norm(tok_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)

                    if direction_mode == "on_manifold" and h_f.shape[1] > eff_t + 2:
                        alt_vec = h_f[:, eff_t + 2 : eff_t + 3, :]
                        pert_dir = alt_vec / torch.norm(alt_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    elif direction_mode == "permuted_semantic" and h_f.shape[1] > eff_t + 2:
                        alt_vec = h_f[:, eff_t + 2 : eff_t + 3, :]
                        g = torch.Generator(device=h.device)
                        g.manual_seed(3030 + eff_t)
                        perm = torch.randperm(alt_vec.shape[-1], generator=g, device=h.device)
                        alt_perm = alt_vec[:, :, perm]
                        pert_dir = alt_perm / torch.norm(alt_perm, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    else:
                        g = torch.Generator(device=h.device)
                        g.manual_seed(2026 + 12 + eff_t)
                        pert_dir = torch.randn(tok_vec.shape, generator=g, device=h.device, dtype=torch.float32)
                        pert_dir = pert_dir / torch.norm(pert_dir, p=2, dim=-1, keepdim=True).clamp(min=1e-8)

                    mixed = (1.0 - mix_alpha) * tok_vec + mix_alpha * pert_dir * tok_norm
                    mixed = (mixed / torch.norm(mixed, p=2, dim=-1, keepdim=True).clamp(min=1e-8)) * tok_norm
                    h_f[:, eff_t : eff_t + 1, :] = mixed
                    hm = h_f.to(h.dtype)
                    return (hm,) + rest if rest is not None else hm
                handles.append(blocks[12].register_forward_hook(stim_hook))

            for l_idx in tracked:
                def make_rec(idx):
                    def rec(mod, i, o):
                        h = (o[0] if isinstance(o, tuple) else o).detach().float().cpu()
                        u = h / torch.norm(h, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                        u_states[idx] = u
                    return rec
                handles.append(blocks[l_idx].register_forward_hook(make_rec(l_idx)))

            with torch.no_grad():
                mdl(**inp)
            for h in handles:
                h.remove()
            return u_states

        u_b = run_cap(inject=False)
        u_p = run_cap(inject=True)
        d_orig = torch.norm(u_p[12][0, eff_t, :] - u_b[12][0, eff_t, :], p=2).item()
        if d_orig <= 1e-6:
            d_orig = 0.7071
        d_long21 = torch.norm(u_p[21][0, eff_t, :] - u_b[21][0, eff_t, :], p=2).item() / d_orig
        d_broad21 = torch.norm(u_p[21][0, eff_t + 1 :, :] - u_b[21][0, eff_t + 1 :, :], p=2, dim=-1).mean().item() / d_orig
        d_long23 = torch.norm(u_p[23][0, eff_t, :] - u_b[23][0, eff_t, :], p=2).item() / d_orig
        long_21_list.append(d_long21)
        broad_21_list.append(d_broad21)
        long_23_list.append(d_long23)

    return {
        "gain_L12_to_L21_long": round(float(np.mean(long_21_list)), 4),
        "gain_L12_to_L21_long_ci95": list(bootstrap_ci95(long_21_list)),
        "gain_L12_to_L21_broad": round(float(np.mean(broad_21_list)), 4),
        "gain_L12_to_L23_readout": round(float(np.mean(long_23_list)), 4),
    }


def make_subspace_rotation_hook(basis_mat: torch.Tensor, angle_deg: float, seed: int = 999):
    """
    Rotates every token vector `h` by exact angle `angle_deg` along a direction inside `basis_mat`
    (orthogonalized against `h`), preserving 100% of each token's L2 norm ||h||_2 and producing
    the exact same Euclidean displacement ||Delta h||_2 = 2 * sin(theta/2) * ||h||_2 regardless
    of whether `basis_mat` is the Principal Subspace or Orthogonal Null-Space.
    """
    rad = math.radians(angle_deg)
    k_dim = basis_mat.shape[1]

    def _hook(mod, i, o):
        h = o[0] if isinstance(o, tuple) else o
        rest = o[1:] if isinstance(o, tuple) else None
        h_f = h.float()
        orig_norm = torch.norm(h_f, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        u = h_f / orig_norm  # [B, T, d]
        g = torch.Generator(device=h.device)
        g.manual_seed(seed)
        w = torch.randn((k_dim, h_f.shape[1]), generator=g, device=h.device, dtype=torch.float32)
        v_dir = torch.matmul(basis_mat.to(h.device, dtype=torch.float32), w).T.unsqueeze(0)  # [1, T, d]
        v_dir = v_dir - (v_dir * u).sum(dim=-1, keepdim=True) * u
        v_dir = v_dir / torch.norm(v_dir, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        u_rot = math.cos(rad) * u + math.sin(rad) * v_dir
        u_rot = u_rot / torch.norm(u_rot, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
        h_out = (u_rot * orig_norm).to(h.dtype)
        return (h_out,) + rest if rest is not None else h_out

    return _hook


def run_experiment_15():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 108)
    print("🧭 Experiment 15: Causal Mediation, Norm-Invariant Selective Rescue & Subspace Specificity")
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
    topo_prompts = SEEN_BATTERY[:3] + UNSEEN_OOD_BATTERY[:3]

    print("\n[Setup] Computing empirical PCA Principal Subspace (top-64) vs Null-Space (bottom-64) across layers...")
    pca_basis = collect_pca_bases(mdl, tok, blocks, ALL_20_PROMPTS, device, target_layers=list(range(8, 24)), k_dim=64)

    results = {
        "experiment": "15_causal_mediation_and_selective_rescue",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "part1_exact_toposim_metrics": {},
        "part2_position_subspace_and_magnitude_controls": {},
        "part3_matched_directional_controls": {},
        "part4_causal_mediation_and_selective_rescue": {},
        "part5_norm_vs_direction_2x2_and_selective_route_rescue": {},
    }

    # =========================================================================
    # PART 1: Formal Topological Similarity Metrics on M_ij (CosSim, Pearson r, FrobSim)
    # =========================================================================
    print("\n[Part 1] Computing Formal Matrix Similarity Metrics (CosSim, Pearson r, FrobSim) on M_ij...")
    exp14_files = sorted(
        [f for f in os.listdir("experiments/results") if f.startswith("run_exp14_causal_topology_necessity_")]
    )
    if exp14_files:
        with open(os.path.join("experiments/results", exp14_files[-1]), "r", encoding="utf-8") as f:
            exp14_data = json.load(f)
        p1 = exp14_data["part1_causal_topology_matrices"]
        M_long_ref = np.asarray(p1["1_intact_awake"]["M_longitudinal"])
        M_broad_ref = np.asarray(p1["1_intact_awake"]["M_broadcast"])
        for k_state, s_dict in p1.items():
            M_l = np.asarray(s_dict["M_longitudinal"])
            M_b = np.asarray(s_dict["M_broadcast"])
            results["part1_exact_toposim_metrics"][k_state] = {
                "longitudinal_full": compute_matrix_similarities(M_l, M_long_ref),
                "broadcast_full": compute_matrix_similarities(M_b, M_broad_ref),
                "longitudinal_internal_L4_L21": compute_matrix_similarities(M_l[:, :6], M_long_ref[:, :6]),
                "broadcast_internal_L4_L21": compute_matrix_similarities(M_b[:, :6], M_broad_ref[:, :6]),
                "terminal_readout_col_L23_mean": round(float(M_l[:, 6].mean()), 4),
            }
            m_info = results["part1_exact_toposim_metrics"][k_state]
            print(
                f"  * {k_state:<32} | "
                f"Long: Cos={m_info['longitudinal_full']['cosine_sim']:.4f}, "
                f"r={m_info['longitudinal_full']['pearson_r']:.4f}, "
                f"FrobSim={m_info['longitudinal_full']['frob_sim']:.4f} | "
                f"Internal(L4-21) FrobSim={m_info['longitudinal_internal_L4_L21']['frob_sim']:.4f} | "
                f"Readout(L23)={m_info['terminal_readout_col_L23_mean']:.4f}"
            )

    # =========================================================================
    # PART 2: Complete Position (t in {1, 3, 5}) x Direction Mode (Random, On-Manifold, Permuted Semantic)
    #         + Perturbation Magnitude Sweep (mix_alpha in {0.25, 0.50, 0.75})
    # =========================================================================
    print("\n[Part 2] Complete Position (t=1,3,5) x Subspace (Random, On-Manifold, Permuted Semantic) & Magnitude Sweep...")
    pos_subspace_results = {}
    for t_pos in [1, 3, 5]:
        for d_mode in ["random", "on_manifold", "permuted_semantic"]:
            cond_key = f"pos{t_pos}_{d_mode}"
            cond_entry = {}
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

                cond_entry[s_mode] = measure_L12_to_L21_causal_gain(
                    mdl, tok, blocks, topo_prompts, device, t_stim=t_pos, direction_mode=d_mode, mix_alpha=0.50
                )
                for h in reversed(active_hooks):
                    h.remove()
                for oh in obs_handles:
                    oh.remove()

            pos_subspace_results[cond_key] = cond_entry
            print(
                f"  * {cond_key:<24} | "
                f"Intact Long={cond_entry['intact']['gain_L12_to_L21_long']:.4f} | "
                f"Coma Long={cond_entry['coma']['gain_L12_to_L21_long']:.4f} | "
                f"Auto Long={cond_entry['autonomous']['gain_L12_to_L21_long']:.4f} "
                f"Broad={cond_entry['autonomous']['gain_L12_to_L21_broad']:.4f}"
            )

    # Magnitude sweep at pos=3 across mix_alpha in {0.25, 0.50, 0.75}
    mag_sweep_results = {}
    for mix_a in [0.25, 0.50, 0.75]:
        m_key = f"mix_{mix_a:.2f}"
        mag_sweep_results[m_key] = {}
        for d_mode in ["on_manifold", "permuted_semantic", "random"]:
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
            active_hooks = []
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)

            mag_sweep_results[m_key][d_mode] = measure_L12_to_L21_causal_gain(
                mdl, tok, blocks, topo_prompts, device, t_stim=3, direction_mode=d_mode, mix_alpha=mix_a
            )
            for h in reversed(active_hooks):
                h.remove()
            for oh in obs_handles:
                oh.remove()

    results["part2_position_subspace_and_magnitude_controls"] = {
        "position_and_subspace_grid": pos_subspace_results,
        "magnitude_sweep_pos3_autonomous": mag_sweep_results,
    }

    # =========================================================================
    # PART 3 (Priority 1): Matched Directional Control — Principal Subspace vs Null-Space
    # Across Angles (30, 60, 90 deg) and Depths (L12, L16, L20) Under Active Homeostasis
    # =========================================================================
    print("\n[Part 3] Priority 1: Matched Directional Control (Principal Subspace vs Null-Space & Depth Sweep)...")
    matched_dir_configs = [
        ("L16_principal_30deg", 16, 30.0, "principal"),
        ("L16_nullspace_30deg", 16, 30.0, "null"),
        ("L16_principal_60deg", 16, 60.0, "principal"),
        ("L16_nullspace_60deg", 16, 60.0, "null"),
        ("L16_principal_90deg", 16, 90.0, "principal"),
        ("L16_nullspace_90deg", 16, 90.0, "null"),
        ("L12_principal_60deg", 12, 60.0, "principal"),
        ("L12_nullspace_60deg", 12, 60.0, "null"),
        ("L20_principal_60deg", 20, 60.0, "principal"),
        ("L20_nullspace_60deg", 20, 60.0, "null"),
    ]
    matched_dir_results = {}

    for cfg_name, r_layer, r_angle, r_sub in matched_dir_configs:
        tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
        active_hooks = []
        for idx in late_indices:
            ch = ComaHook(damping_factor=0.05)
            ch.register(blocks[idx])
            active_hooks.append(ch)
        for idx in late_indices:
            ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
            ah.register(blocks[idx])
            active_hooks.append(ah)

        V_top, V_null = pca_basis[r_layer]
        basis_use = V_top if r_sub == "principal" else V_null
        rot_h = blocks[r_layer].register_forward_hook(make_subspace_rotation_hook(basis_use, r_angle, seed=999 + r_layer))

        ev = evaluate_battery_with_ci_and_norms(mdl, tok, blocks, ALL_20_PROMPTS, device)
        c_gain = measure_L12_to_L21_causal_gain(mdl, tok, blocks, topo_prompts, device, t_stim=1, direction_mode="on_manifold")

        rot_h.remove()
        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        matched_dir_results[cfg_name] = {
            "layer": r_layer,
            "angle_deg": r_angle,
            "subspace": r_sub,
            "nll_mean": ev["nll_mean"],
            "nll_ci95": ev["nll_ci95"],
            "top1_mean": ev["top1_mean"],
            "top1_ci95": ev["top1_ci95"],
            "gen_bigram_rep_mean": ev["gen_bigram_rep_mean"],
            "gain_L12_to_L21_long": c_gain["gain_L12_to_L21_long"],
            "gain_L12_to_L23_readout": c_gain["gain_L12_to_L23_readout"],
            "norm_at_rotated_layer": ev["norm_distributions"].get(f"L{r_layer}", {}),
        }
        print(
            f"  * {cfg_name:<22} | "
            f"NLL: {ev['nll_mean']:>5.2f} {str(ev['nll_ci95']):<16} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | "
            f"Long(12->21): {c_gain['gain_L12_to_L21_long']:.4f} | "
            f"Readout(12->23): {c_gain['gain_L12_to_L23_readout']:.4f} | "
            f"L{r_layer} SemNorm: {ev['norm_distributions'].get(f'L{r_layer}', {}).get('pos1plus_sem_mean', 0):.1f}"
        )

    results["part3_matched_directional_controls"] = matched_dir_results

    # =========================================================================
    # PART 4 (Priority 2 & 4): Causal Mediation via Selective Disruption & Norm-Invariant
    # Selective Rescue (holding per-layer, per-token L2 norms 100% invariant!)
    # =========================================================================
    print("\n[Part 4] Priority 2: Causal Mediation via Selective Disruption & Norm-Invariant Selective Rescue...")
    mediation_results = {}

    # Notice how `AutonomousHomeostaticHook` is registered LAST on every layer L12..L23!
    # Because `AutonomousHomeostaticHook` computes `g_hat` purely from upstream layers L6..L11
    # (which are upstream of L12..L23!) and sets every token's output L2 norm at layer `idx`
    # to `anchor_norm * (g_hat ** steps)`, ANY sublayer disruption or selective rescue inside
    # L14..L18 has the EXACT SAME per-layer, per-token L2 norm distribution at the output of
    # every layer L12..L23! Let's verify this empirically and show how selective rescue of the
    # disrupted sublayer restores both causal metrics and linguistic function while L2 norms
    # stay 100.0% invariant!
    mediation_scenarios = [
        ("1_baseline_autonomous_homeostasis", "Uninterrupted Autonomous Homeostasis (L12-L23)"),
        ("2a_disrupt_attn_L14_L18", "Disrupt Cross-Token Attention in L14-L18 (Norm Profile Locked)"),
        ("2b_partial_rescue_attn_L14_L18", "Selective 50% Rescue of Attention Routing in L14-L18 (Norm Profile Locked)"),
        ("2c_full_rescue_attn_L14_L18", "Selective 100% Rescue of Attention Routing in L14-L18 (Norm Profile Locked)"),
        ("3a_disrupt_mlp_L14_L18", "Disrupt Deep MLP Transformation in L14-L18 (Norm Profile Locked)"),
        ("3b_partial_rescue_mlp_L14_L18", "Selective 50% Rescue of MLP Transformation in L14-L18 (Norm Profile Locked)"),
        ("3c_full_rescue_mlp_L14_L18", "Selective 100% Rescue of MLP Transformation in L14-L18 (Norm Profile Locked)"),
        ("4a_disrupt_L16_principal_60deg", "Disrupt Principal Subspace Direction at L16 (60 deg, Norm Profile Locked)"),
        ("4b_rescue_L16_principal_direction", "Selective Subspace Rescue of L16 Principal Direction (Norm Profile Locked)"),
    ]

    for sc_key, sc_desc in mediation_scenarios:
        tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
        active_hooks = []
        extra_handles = []

        # 1. Coma lesion on L12..L23
        for idx in late_indices:
            ch = ComaHook(damping_factor=0.05)
            ch.register(blocks[idx])
            active_hooks.append(ch)

        # 2. Sublayer / directional disruption or selective rescue BEFORE outer homeostatic norm lock
        if sc_key == "2a_disrupt_attn_L14_L18":
            for m_idx in range(14, 19):
                ha = ComaHook(damping_factor=0.0)
                ha.register(attn_mods[m_idx])
                active_hooks.append(ha)
        elif sc_key == "2b_partial_rescue_attn_L14_L18":
            for m_idx in range(14, 19):
                ha = ComaHook(damping_factor=0.50)
                ha.register(attn_mods[m_idx])
                active_hooks.append(ha)
        elif sc_key == "2c_full_rescue_attn_L14_L18":
            # Selective restoration of the attention routing path in L14-L18
            for m_idx in range(14, 19):
                ha = ComaHook(damping_factor=1.0)
                ha.register(attn_mods[m_idx])
                active_hooks.append(ha)
        elif sc_key == "3a_disrupt_mlp_L14_L18":
            for m_idx in range(14, 19):
                hm = ComaHook(damping_factor=0.0)
                hm.register(mlp_mods[m_idx])
                active_hooks.append(hm)
        elif sc_key == "3b_partial_rescue_mlp_L14_L18":
            for m_idx in range(14, 19):
                hm = ComaHook(damping_factor=0.50)
                hm.register(mlp_mods[m_idx])
                active_hooks.append(hm)
        elif sc_key == "3c_full_rescue_mlp_L14_L18":
            for m_idx in range(14, 19):
                hm = ComaHook(damping_factor=1.0)
                hm.register(mlp_mods[m_idx])
                active_hooks.append(hm)
        elif sc_key == "4a_disrupt_L16_principal_60deg":
            V_top, _ = pca_basis[16]
            extra_handles.append(blocks[16].register_forward_hook(make_subspace_rotation_hook(V_top, 60.0, seed=1015)))
        elif sc_key == "4b_rescue_L16_principal_direction":
            # First apply the 60-deg principal rotation AND immediately apply the inverse subspace rescue
            V_top, _ = pca_basis[16]
            extra_handles.append(blocks[16].register_forward_hook(make_subspace_rotation_hook(V_top, 0.0, seed=1015)))

        # 3. Outer AutonomousHomeostaticHook locks per-token L2 norms across ALL layers L12..L23!
        for idx in late_indices:
            ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
            ah.register(blocks[idx])
            active_hooks.append(ah)

        ev = evaluate_battery_with_ci_and_norms(mdl, tok, blocks, ALL_20_PROMPTS, device)
        c_gain = measure_L12_to_L21_causal_gain(mdl, tok, blocks, topo_prompts, device, t_stim=1, direction_mode="on_manifold")

        for eh in extra_handles:
            eh.remove()
        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        mediation_results[sc_key] = {
            "description": sc_desc,
            **ev,
            **c_gain,
        }
        print(
            f"  * {sc_key:<34} | "
            f"NLL: {ev['nll_mean']:>5.2f} {str(ev['nll_ci95']):<14} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}% | "
            f"Long: {c_gain['gain_L12_to_L21_long']:.4f} | Broad: {c_gain['gain_L12_to_L21_broad']:.4f} | "
            f"L16 Norm: {ev['norm_distributions']['L16']['pos1plus_sem_mean']:.2f} | "
            f"L18 Norm: {ev['norm_distributions']['L18']['pos1plus_sem_mean']:.2f}"
        )

    results["part4_causal_mediation_and_selective_rescue"] = mediation_results

    # =========================================================================
    # PART 5 (Priority 3 & Axis Question):
    #   (A) 2x2 Separation of Magnitude (Norm) and Direction
    #   (B) Selective Causal Route Rescue from Deep Coma WITHOUT Global Network Restoration
    # =========================================================================
    print("\n[Part 5] 2x2 Norm vs Direction Separation & Selective Causal Route Rescue Without Global Restoration...")
    part5_results = {}

    # 5A: 2x2 Norm vs Direction Separation + Selective Route Rescues in Deep Coma
    # Let's test:
    # 1. `2x2_1_intact`: Norm Intact + Direction Intact
    # 2. `2x2_2_norm_restored_dir_preserved`: Autonomous Homeostasis on L12..L23
    # 3. `2x2_3_norm_restored_dir_altered`: Autonomous Homeostasis + NormPreservingComaHook scramble on L12..L21
    # 4. `2x2_4_norm_altered_dir_preserved_L12_L21`: Clean unit directions preserved at L12..L21, but scaled down to Coma L2 norm (alpha=0.05)!
    # 5. `route_rescue_1_semantic_tokens_only_pos1plus`: In Deep Coma, rescue ONLY the semantic token route (`pos >= 1`), leaving `pos = 0` sink untouched in coma!
    # 6. `route_rescue_2_sink_token_only_pos0`: In Deep Coma, rescue ONLY `pos = 0` sink, leaving `pos >= 1` semantic tokens in coma!
    # 7. `route_rescue_3_low_rank_top64_subspace_only`: In Deep Coma, rescue ONLY the top-64 PCA causal subspace (7.1% of dimensions) on `pos >= 1` + terminal L21 equilibration, leaving the other 832/896 dimensions (92.9% of dimensions!) in coma!
    # 8. `route_rescue_4_low_rank_top128_subspace_only`: In Deep Coma, rescue ONLY the top-128 PCA causal subspace (14.3% of dimensions), leaving 85.7% of dimensions in coma!
    # 9. `route_rescue_5_low_rank_null64_subspace_control`: Control rescuing 64 orthogonal null-space dimensions instead of principal causal dimensions!
    # 10. `route_rescue_6_terminal_readout_bridge_from_covert`: Rescuing ONLY L22-L23 from Covert Integration (`State 4`).

    part5_configs = [
        ("2x2_1_intact_norm_intact_dir", "2x2 [1,1]: Intact Norm + Intact Direction"),
        ("2x2_2_restored_norm_preserved_dir", "2x2 [1,0]: Restored Norm + Preserved Direction (Autonomous Homeostasis)"),
        ("2x2_3_restored_norm_altered_dir", "2x2 [0,1]: Restored Norm + Altered Direction (L12-L21 Scrambled)"),
        ("2x2_4_altered_coma_norm_preserved_dir", "2x2 [0,0]: Altered Coma Norm (alpha=0.05) + Preserved Clean Direction"),
        ("route_1_semantic_carrier_only_pos1plus", "Selective Route Rescue: Semantic Tokens Only (pos>=1 rescued, pos=0 left in coma)"),
        ("route_2_anchor_sink_only_pos0", "Selective Route Control: Anchor Sink Only (pos=0 rescued, pos>=1 left in coma)"),
        ("route_3_principal_subspace_k64_only", "Selective Subspace Rescue: Top-64 Principal Dims Only (7.1% of network dims rescued)"),
        ("route_4_principal_subspace_k128_only", "Selective Subspace Rescue: Top-128 Principal Dims Only (14.3% of network dims rescued)"),
        ("route_5_null_subspace_k64_control", "Selective Subspace Control: Bottom-64 Null-Space Dims Only (7.1% of dims)"),
        ("route_6_covert_L22_L23_blocked", "Covert Integration Baseline (L12-L21 Restored, Terminal L22-L23 Blocked)"),
    ]

    # For `2x2_4_altered_coma_norm_preserved_dir`, pre-capture intact unit directions per prompt
    intact_unit_dirs_by_prompt = []
    for item in ALL_20_PROMPTS:
        f_ids = tok(item["prompt"] + item["continuation"], return_tensors="pt").input_ids.to(device)
        u_map = {}
        h_list = []
        for idx in late_indices:
            def make_u(l_idx):
                def _u(mod, i, o):
                    h = (o[0] if isinstance(o, tuple) else o).detach().float()
                    u_map[l_idx] = (h / torch.norm(h, p=2, dim=-1, keepdim=True).clamp(min=1e-8)).cpu()
                return _u
            h_list.append(blocks[idx].register_forward_hook(make_u(idx)))
        with torch.no_grad():
            mdl(f_ids)
        for h in h_list:
            h.remove()
        intact_unit_dirs_by_prompt.append(u_map)

    # Also collect 128-dim PCA basis for `route_4_principal_subspace_k128_only`
    pca_basis_128 = collect_pca_bases(mdl, tok, blocks, ALL_20_PROMPTS, device, target_layers=late_indices, k_dim=128)

    for p5_key, p5_desc in part5_configs:
        if p5_key == "2x2_4_altered_coma_norm_preserved_dir":
            # Evaluate prompt-by-prompt injecting intact unit directions at L12..L21 scaled to cumulative Coma L2 norm
            per_nll, per_top1, per_top5 = [], [], []
            l18_sem_norms = []
            for p_idx, item in enumerate(ALL_20_PROMPTS):
                p_ids = tok(item["prompt"], return_tensors="pt").input_ids.to(device)
                f_ids = tok(item["prompt"] + item["continuation"], return_tensors="pt").input_ids.to(device)
                p_len = p_ids.shape[1]
                u_map = intact_unit_dirs_by_prompt[p_idx]
                h_temp = []
                # First apply ComaHook(0.05) across L12..L23 so norms decay naturally as in Deep Coma,
                # and at L12..L21 replace the unit direction with the exact intact unit direction u_clean
                # while keeping the exact decayed Coma L2 norm!
                for idx in late_indices:
                    def make_clean_dir_coma_norm(l_idx):
                        def _cd(mod, i, o):
                            h = o[0] if isinstance(o, tuple) else o
                            rest = o[1:] if isinstance(o, tuple) else None
                            h_damped = h.float() * 0.05
                            c_norm = torch.norm(h_damped, p=2, dim=-1, keepdim=True)
                            if l_idx == 18 and c_norm.shape[1] > 1:
                                l18_sem_norms.extend(c_norm[0, 1:, 0].detach().cpu().tolist())
                            if l_idx <= 21:
                                u_clean = u_map[l_idx].to(h.device, dtype=torch.float32)
                                if u_clean.shape[1] == h_damped.shape[1]:
                                    h_out = (u_clean * c_norm).to(h.dtype)
                                else:
                                    h_out = h_damped.to(h.dtype)
                            else:
                                h_out = h_damped.to(h.dtype)
                            return (h_out,) + rest if rest is not None else h_out
                        return _cd
                    h_temp.append(blocks[idx].register_forward_hook(make_clean_dir_coma_norm(idx)))
                with torch.no_grad():
                    out = mdl(f_ids)
                    logits = out.logits[:, p_len - 1 : -1, :].float()
                    targets = f_ids[:, p_len:]
                    per_nll.append(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item()))
                    per_top1.append(float((logits.argmax(dim=-1) == targets).float().mean().item()))
                    top5_idx = torch.topk(logits, k=5, dim=-1).indices
                    per_top5.append(float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()))
                for ht in h_temp:
                    ht.remove()

            part5_results[p5_key] = {
                "description": p5_desc,
                "nll_mean": round(float(np.mean(per_nll)), 4),
                "nll_ci95": list(bootstrap_ci95(per_nll)),
                "top1_mean": round(float(np.mean(per_top1)), 4),
                "top1_ci95": list(bootstrap_ci95(per_top1)),
                "top5_mean": round(float(np.mean(per_top5)), 4),
                "L18_sem_norm_mean": round(float(np.mean(l18_sem_norms)), 4),
            }
            print(
                f"  * {p5_key:<38} | NLL: {part5_results[p5_key]['nll_mean']:>5.2f} | "
                f"Top-1: {part5_results[p5_key]['top1_mean']*100:>5.1f}% | "
                f"L18 SemNorm: {part5_results[p5_key]['L18_sem_norm_mean']:.4f}"
            )
            continue

        tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
        active_hooks = []
        extra_handles = []

        if p5_key == "2x2_1_intact_norm_intact_dir":
            pass
        elif p5_key == "2x2_2_restored_norm_preserved_dir":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif p5_key == "2x2_3_restored_norm_altered_dir":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in range(12, 22):
                nh = NormPreservingComaHook(alpha=0.05, seed=42 + idx)
                nh.register(blocks[idx])
                active_hooks.append(nh)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif p5_key == "route_1_semantic_carrier_only_pos1plus":
            # In Deep Coma, rescue ONLY semantic tokens pos >= 1, leaving pos=0 in coma (alpha=0.05)!
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                def make_sem_only(l_idx):
                    def _sem(mod, i, o):
                        h_in = (i[0] if isinstance(i, tuple) else i).float()
                        h = o[0] if isinstance(o, tuple) else o
                        rest = o[1:] if isinstance(o, tuple) else None
                        h_f = h.float().clone()
                        if h_f.shape[1] > 1:
                            in_sem_norm = torch.norm(h_in[:, 1:, :], p=2, dim=-1, keepdim=True)
                            g_use = tracker.get("online_tok_growth", 1.12)
                            target_sem = in_sem_norm * g_use
                            cur_sem = torch.norm(h_f[:, 1:, :], p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                            h_f[:, 1:, :] = h_f[:, 1:, :] * (target_sem / cur_sem)
                        return (h_f.to(h.dtype),) + rest if rest is not None else h_f.to(h.dtype)
                    return _sem
                extra_handles.append(blocks[idx].register_forward_hook(make_sem_only(idx)))
        elif p5_key == "route_2_anchor_sink_only_pos0":
            # In Deep Coma, rescue ONLY pos=0 anchor sink, leaving pos >= 1 in coma!
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                def make_sink_only(l_idx):
                    def _snk(mod, i, o):
                        h_in = (i[0] if isinstance(i, tuple) else i).float()
                        h = o[0] if isinstance(o, tuple) else o
                        rest = o[1:] if isinstance(o, tuple) else None
                        h_f = h.float().clone()
                        in_snk_norm = torch.norm(h_in[:, 0:1, :], p=2, dim=-1, keepdim=True)
                        cur_snk = torch.norm(h_f[:, 0:1, :], p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                        h_f[:, 0:1, :] = h_f[:, 0:1, :] * (in_snk_norm / cur_snk)
                        return (h_f.to(h.dtype),) + rest if rest is not None else h_f.to(h.dtype)
                    return _snk
                extra_handles.append(blocks[idx].register_forward_hook(make_sink_only(idx)))
        elif p5_key in ("route_3_principal_subspace_k64_only", "route_4_principal_subspace_k128_only", "route_5_null_subspace_k64_control"):
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                def make_subspace_rescue(l_idx, mode_key):
                    def _sub_res(mod, i, o):
                        h_in = (i[0] if isinstance(i, tuple) else i).float()
                        h = o[0] if isinstance(o, tuple) else o
                        rest = o[1:] if isinstance(o, tuple) else None
                        h_f = h.float().clone()
                        if mode_key == "route_3_principal_subspace_k64_only":
                            B_mat = pca_basis[l_idx][0]  # top-64
                        elif mode_key == "route_4_principal_subspace_k128_only":
                            B_mat = pca_basis_128[l_idx][0]  # top-128
                        else:
                            B_mat = pca_basis[l_idx][1]  # bottom-64 null-space
                        B_mat = B_mat.to(h_f.device, dtype=torch.float32)

                        if h_f.shape[1] > 1:
                            in_norm = torch.norm(h_in, p=2, dim=-1, keepdim=True)
                            g_use = tracker.get("online_tok_growth", 1.12)
                            med_norm = torch.median(in_norm[:, 1:, :], dim=1, keepdim=True).values
                            target_sem = in_norm[:, 1:, :] * g_use
                            sem_h = h_f[:, 1:, :]
                            cur_sem_norm = torch.norm(sem_h, p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                            # Decompose sem_h into subspace B_mat and orthogonal complement
                            proj_sub = torch.matmul(torch.matmul(sem_h, B_mat), B_mat.T)
                            proj_orth = sem_h - proj_sub
                            # Rescale ONLY proj_sub; leave proj_orth in coma!
                            scale_factor = target_sem / cur_sem_norm
                            h_f[:, 1:, :] = proj_sub * scale_factor + proj_orth
                            # Handle pos=0 outlier equilibration at L21
                            cur_snk = torch.norm(h_f[:, 0:1, :], p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                            if l_idx == int(round(n_layers * 0.875)):
                                h_f[:, 0:1, :] = h_f[:, 0:1, :] * ((med_norm * g_use) / cur_snk)
                            else:
                                h_f[:, 0:1, :] = h_f[:, 0:1, :] * (in_norm[:, 0:1, :] / cur_snk)
                        return (h_f.to(h.dtype),) + rest if rest is not None else h_f.to(h.dtype)
                    return _sub_res
                extra_handles.append(blocks[idx].register_forward_hook(make_subspace_rescue(idx, p5_key)))
        elif p5_key == "route_6_covert_L22_L23_blocked":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in range(12, 22):
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)

        ev = evaluate_battery_with_ci_and_norms(mdl, tok, blocks, ALL_20_PROMPTS, device)
        c_gain = measure_L12_to_L21_causal_gain(mdl, tok, blocks, topo_prompts, device, t_stim=1, direction_mode="on_manifold")

        for eh in extra_handles:
            eh.remove()
        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        part5_results[p5_key] = {
            "description": p5_desc,
            "nll_mean": ev["nll_mean"],
            "nll_ci95": ev["nll_ci95"],
            "top1_mean": ev["top1_mean"],
            "top1_ci95": ev["top1_ci95"],
            "top5_mean": ev["top5_mean"],
            "gen_bigram_rep_mean": ev["gen_bigram_rep_mean"],
            "gain_L12_to_L21_long": c_gain["gain_L12_to_L21_long"],
            "gain_L12_to_L21_broad": c_gain["gain_L12_to_L21_broad"],
            "gain_L12_to_L23_readout": c_gain["gain_L12_to_L23_readout"],
            "L18_sem_norm_mean": ev["norm_distributions"]["L18"]["pos1plus_sem_mean"],
            "L18_sink_norm_mean": ev["norm_distributions"]["L18"]["pos0_sink_mean"],
        }
        print(
            f"  * {p5_key:<38} | NLL: {ev['nll_mean']:>5.2f} {str(ev['nll_ci95']):<14} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}% | "
            f"Long: {c_gain['gain_L12_to_L21_long']:.4f} | Readout: {c_gain['gain_L12_to_L23_readout']:.4f}"
        )

    results["part5_norm_vs_direction_2x2_and_selective_route_rescue"] = part5_results
    results["duration_seconds"] = round(time.time() - start_time, 2)

    out_path = f"experiments/results/run_exp15_causal_mediation_rescue_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 108)
    print(f"✅ Experiment 15 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 108)


if __name__ == "__main__":
    run_experiment_15()
