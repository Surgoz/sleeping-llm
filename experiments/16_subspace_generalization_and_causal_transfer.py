"""
Experiment 16: Subspace Generalization, Out-of-Sample Causal Transfer & 2x2 Interaction
=======================================================================================
Directly implements the EXP-16 design and the 5 methodological consolidations from the
peer review of EXP-15:

1. Zero-Leakage Subspace Identification & Frozen Out-of-Sample Transfer:
   - Identifies the low-rank (k=128 out of d=896 hidden space dimensions, 14.3% of hidden
     state dimensions) causal subspace strictly on the Development Split (`SEEN_BATTERY`,
     M_dev = 10 prompts), FREEZES its basis matrices B_l in R^{896 x 128} across layers,
     and evaluates rescue strictly on the held-out `UNSEEN_OOD_BATTERY` (M_test = 10 prompts)
     with zero re-computation.
   - Also tests a Cross-Corpus Subspace (`EXTERNAL_CORPUS_SUBSPACE`, k=128) identified on
     10 everyday/narrative/code sentences sharing zero scientific vocabulary or templates
     with the test set, to test whether the privileged low-rank subspace is an intrinsic
     architectural property of Qwen2.5-0.5B rather than prompt-template overfitting.

2. Five Matched 128-Dimensional Subspace Comparisons (Exact Same Restored L2 Norm):
   - (a) Frozen Dev-Set Causal Cone Subspace (k=128, uncentered SVD on Dev prompts)
   - (b) Frozen External-Corpus Causal Cone Subspace (k=128, everyday/code sentences)
   - (c) Frozen Mean-Centered Covariance Subspace (k=128, omitting common cone axis mu_l)
   - (d) Random Orthonormal Subspace (k=128, Haar-random QR across N=3 seeds)
   - (e) Orthogonal Null-Space (k=128, bottom-128 singular vectors of Dev set)
   - (f) Pathological Scrambled-State Subspace (k=128, top-128 SVD extracted from Type C
         Directional Scramble state).

3. Transfer Across Perturbation Depths & Distributions (Using Frozen Dev Subspace):
   - Regimes tested on held-out `UNSEEN_OOD_BATTERY`:
     (i)   Standard Deep Coma (L12..L23, uniform alpha = 0.05)
     (ii)  Shifted Mid-Deep Lesion (L8..L19, uniform alpha = 0.05)
     (iii) Distributed Graded Attenuation (L10..L23, alpha_l varying smoothly in [0.03, 0.12])
     (iv)  Noisy Multiplicative-Additive Perturbation (L12..L23, alpha = 0.05 + Gaussian noise).

4. Explicit 4-Cell 2x2 Factorial Design (Magnitude x Direction) + Interaction Effect:
   - Factor A (Magnitude / L2 Norm): 0 = Collapsed Coma Norm (alpha=0.05), 1 = Restored Norm
   - Factor B (Direction): 0 = Scrambled Direction (Type C), 1 = Preserved Clean Direction
   - Evaluates all 4 cells ([0,0], [0,1], [1,0], [1,1]) + Intact Reference, and computes the
     formal 2x2 interaction contrast:
       Delta_int = (Y_{1,1} - Y_{1,0}) - (Y_{0,1} - Y_{0,0})
     with both standard prompt-bootstrap and domain-clustered bootstrap 95% CIs.

5. Full Metric Battery on Held-Out Evaluation Set:
   - Functional: NLL, Top-1, Top-5, Bigram Repetition (Rep2)
   - Causal / Dynamical: Reach (L12->L21 longitudinal), Broadcast (cross-token), PCI_dir,
     and Terminal Readout Gain (L12->L23).
"""

import os
import sys
import json
import time
import uuid
import math
import importlib
from datetime import datetime
from typing import Dict, List, Tuple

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
SEEN_BATTERY = exp10.SEEN_BATTERY          # 10 Development prompts
UNSEEN_OOD_BATTERY = exp10.UNSEEN_OOD_BATTERY  # 10 Held-Out Unseen OOD prompts
ALL_20_PROMPTS = SEEN_BATTERY + UNSEEN_OOD_BATTERY
AutonomousHomeostaticHook = exp10.AutonomousHomeostaticHook
evaluate_custom_battery = exp10.evaluate_custom_battery

exp13 = importlib.import_module("experiments.13_causal_integration_and_perturbational_complexity")
attach_upstream_growth_estimator_with_sharpening = exp13.attach_upstream_growth_estimator_with_sharpening


# Completely unrelated everyday, narrative, culinary, sports, and programming sentences
# to test whether the k=128 subspace is an intrinsic property of the model's residual cone
# rather than specific to scientific prompt templates.
EXTERNAL_UNRELATED_CORPUS = [
    {"id": "ext_1", "prompt": "Yesterday morning the baker opened the small wooden window and smelled fresh", "continuation": " cinnamon bread cooling on the iron rack."},
    {"id": "ext_2", "prompt": "To sort a linked list in Python without allocating extra memory, you can", "continuation": " use an iterative merge sort pointer algorithm."},
    {"id": "ext_3", "prompt": "The goalkeeper dived toward the left corner of the stadium net just as", "continuation": " the striker kicked the wet leather ball."},
    {"id": "ext_4", "prompt": "When roasting garlic in olive oil, keep the oven temperature moderate so", "continuation": " the cloves turn golden and sweet instead of bitter."},
    {"id": "ext_5", "prompt": "Heavy rain flooded the cobblestone streets of the old harbor town while", "continuation": " fishermen secured their wooden boats to the pier."},
    {"id": "ext_6", "prompt": "In a relational database, a composite index on customer_id and created_at speeds", "continuation": " up range queries that filter by both columns."},
    {"id": "ext_7", "prompt": "The acoustic guitar strings sounded slightly flat after the cold flight, so", "continuation": " she tuned the sixth string using a digital clip tuner."},
    {"id": "ext_8", "prompt": "Before planting tomatoes in early spring, mix compost and crushed eggshells into", "continuation": " the garden soil to provide calcium and drainage."},
    {"id": "ext_9", "prompt": "The mountain train crossed the stone viaduct above the misty valley and", "continuation": " entered the long dark tunnel through the granite ridge."},
    {"id": "ext_10", "prompt": "During the chess endgame, advancing the passed pawn on the queenside forced", "continuation": " the opponent rook to abandon the seventh rank."},
]


def bootstrap_ci95_and_clustered(values: List[float], cluster_ids: List[str], n_boot: int = 1000, seed: int = 42) -> Dict[str, List[float]]:
    """
    Computes both standard item-level bootstrap 95% CI and domain/category cluster-bootstrap
    95% CI (resampling prompt categories with replacement) to account for within-domain correlation.
    """
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) <= 1:
        v = round(float(arr[0]), 4) if len(arr) == 1 else 0.0
        return {"ci95_standard": [v, v], "ci95_clustered": [v, v]}

    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    std_means = arr[idx].mean(axis=1)
    ci_std = [round(float(np.percentile(std_means, 2.5)), 4), round(float(np.percentile(std_means, 97.5)), 4)]

    # Cluster bootstrap by domain prefix (e.g. 'neuro', 'physics', 'ai', 'coma', 'ood')
    unique_clusters = sorted(list(set(cluster_ids)))
    cluster_to_vals = {c: [values[i] for i, cid in enumerate(cluster_ids) if cid == c] for c in unique_clusters}
    n_c = len(unique_clusters)
    clust_means = []
    for _ in range(n_boot):
        sampled_c = rng.choice(unique_clusters, size=n_c, replace=True)
        flat_vals = []
        for c in sampled_c:
            flat_vals.extend(cluster_to_vals[c])
        clust_means.append(np.mean(flat_vals))
    ci_clust = [round(float(np.percentile(clust_means, 2.5)), 4), round(float(np.percentile(clust_means, 97.5)), 4)]
    return {"ci95_standard": ci_std, "ci95_clustered": ci_clust}


def extract_subspace_bases(
    mdl,
    tok,
    blocks,
    prompts: List[Dict],
    device: str,
    target_layers: List[int],
    k_dim: int = 128,
    pre_hooks: List = None,
) -> Dict[int, Dict[str, torch.Tensor]]:
    """
    Extracts frozen 128-dimensional orthonormal bases B_l in R^{896 x 128} at each layer `l`
    using ONLY the provided `prompts` (e.g. SEEN_BATTERY dev set or EXTERNAL_UNRELATED_CORPUS):
      - `uncentered_top`: top-k right singular vectors of unit-normalized semantic tokens X_u
      - `centered_top`: top-k right singular vectors of mean-centered (X_u - mean(X_u))
      - `null_space`: bottom-k right singular vectors from full 896x896 SVD of X_u
      - `mean_axis`: unit vector of E[X_u] (1-dim cone center)
      - `var_explained_uncentered`: fraction of total second-moment energy captured by `uncentered_top`.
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

    bases = {}
    for l in target_layers:
        X = torch.cat(collected[l], dim=0)  # [N_tokens, d]
        X_u = X / torch.norm(X, p=2, dim=-1, keepdim=True).clamp(min=1e-8)

        # 1. Full 896x896 Uncentered SVD
        _, S_unc, Vh_unc = torch.linalg.svd(X_u, full_matrices=True)
        V_unc = Vh_unc.T  # [896, 896]
        energy_unc = (S_unc ** 2) / ((S_unc ** 2).sum() + 1e-12)
        var_exp_k = float(energy_unc[: min(k_dim, len(energy_unc))].sum().item())

        # 2. Mean-Centered SVD
        mean_vec = X_u.mean(dim=0, keepdim=True)
        mean_axis = (mean_vec / torch.norm(mean_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)).T  # [896, 1]
        X_c = X_u - mean_vec
        _, S_cen, Vh_cen = torch.linalg.svd(X_c, full_matrices=True)
        V_cen = Vh_cen.T  # [896, 896]

        # Cosine alignment of top-1 uncentered singular vector with the mean cone axis
        align_top1_mean = float(torch.abs(torch.matmul(V_unc[:, 0:1].T, mean_axis)).item())

        bases[l] = {
            "uncentered_top": V_unc[:, :k_dim].contiguous().to(device),
            "centered_top": V_cen[:, :k_dim].contiguous().to(device),
            "null_space": V_unc[:, -k_dim:].contiguous().to(device),
            "mean_axis": mean_axis.contiguous().to(device),
            "var_explained_uncentered": round(var_exp_k, 4),
            "top1_alignment_with_mean_axis": round(align_top1_mean, 4),
        }
    return bases


def make_random_orthonormal_bases(d_model: int, k_dim: int, target_layers: List[int], seed: int, device: str) -> Dict[int, torch.Tensor]:
    """Generates Haar-random orthonormal matrices Q_l in R^{d_model x k_dim} via QR decomposition."""
    rand_bases = {}
    for l in target_layers:
        g = torch.Generator(device="cpu")
        g.manual_seed(seed * 1000 + l)
        G = torch.randn((d_model, k_dim), generator=g, dtype=torch.float32)
        Q, _ = torch.linalg.qr(G, mode="reduced")  # [d_model, k_dim] with Q^T Q = I_k
        rand_bases[l] = Q.contiguous().to(device)
    return rand_bases


def measure_causal_battery_on_prompts(
    mdl,
    tok,
    blocks,
    prompts: List[Dict],
    device: str,
    origin_layer: int = 12,
    target_layer: int = 21,
    t_stim: int = 1,
) -> Dict[str, float]:
    """
    Measures longitudinal Reach (L12->L21), cross-token Broadcast (L12->L21),
    Terminal Readout Gain (L12->L23), and scale-invariant directional PCI_dir across L12..L21.
    """
    reach_list, broad_list, readout_list, pci_list = [], [], [], []
    tracked = list(range(origin_layer, target_layer + 1)) + [len(blocks) - 1]
    tracked = sorted(list(set(tracked)))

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
                    if h_f.shape[1] > eff_t + 2:
                        alt_vec = h_f[:, eff_t + 2 : eff_t + 3, :]
                        pert_dir = alt_vec / torch.norm(alt_vec, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    else:
                        g = torch.Generator(device=h.device)
                        g.manual_seed(2026 + origin_layer + eff_t)
                        pert_dir = torch.randn(tok_vec.shape, generator=g, device=h.device, dtype=torch.float32)
                        pert_dir = pert_dir / torch.norm(pert_dir, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                    mixed = 0.5 * tok_vec + 0.5 * pert_dir * tok_norm
                    mixed = (mixed / torch.norm(mixed, p=2, dim=-1, keepdim=True).clamp(min=1e-8)) * tok_norm
                    h_f[:, eff_t : eff_t + 1, :] = mixed
                    hm = h_f.to(h.dtype)
                    return (hm,) + rest if rest is not None else hm
                handles.append(blocks[origin_layer].register_forward_hook(stim_hook))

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

        d_orig = torch.norm(u_p[origin_layer][0, eff_t, :] - u_b[origin_layer][0, eff_t, :], p=2).item()
        if d_orig <= 1e-6:
            d_orig = 0.7071

        d_long = torch.norm(u_p[target_layer][0, eff_t, :] - u_b[target_layer][0, eff_t, :], p=2).item() / d_orig
        d_broad = torch.norm(u_p[target_layer][0, eff_t + 1 :, :] - u_b[target_layer][0, eff_t + 1 :, :], p=2, dim=-1).mean().item() / d_orig
        d_readout = torch.norm(u_p[len(blocks) - 1][0, eff_t, :] - u_b[len(blocks) - 1][0, eff_t, :], p=2).item() / d_orig

        # Compute directional PCI_dir over L12..L21
        rows = []
        for l_idx in range(origin_layer, target_layer + 1):
            s_vec = torch.norm(u_p[l_idx][0, eff_t:, :] - u_b[l_idx][0, eff_t:, :], p=2, dim=-1).numpy() / d_orig
            rows.append(s_vec)
        R = np.stack(rows, axis=0)
        b_mat = (R > 0.15).astype(np.int32).flatten()
        if b_mat.mean() <= 0.01 or b_mat.mean() >= 0.99:
            pci_val = 0.0
        else:
            s_str = "".join(str(x) for x in b_mat)
            words = set()
            w = ""
            for ch in s_str:
                w += ch
                if w not in words:
                    words.add(w)
                    w = ""
            n = len(s_str)
            p1 = float(b_mat.mean())
            h_ent = -p1 * math.log2(p1) - (1.0 - p1) * math.log2(1.0 - p1)
            pci_val = min(1.0, (len(words) * math.log2(n) / n) / max(h_ent, 1e-4))

        reach_list.append(d_long)
        broad_list.append(d_broad)
        readout_list.append(d_readout)
        pci_list.append(pci_val)

    return {
        "reach_L12_L21": round(float(np.mean(reach_list)), 4),
        "broadcast_L12_L21": round(float(np.mean(broad_list)), 4),
        "readout_L12_L23": round(float(np.mean(readout_list)), 4),
        "pci_dir": round(float(np.mean(pci_list)), 4),
    }


def evaluate_full_condition(mdl, tok, blocks, prompts: List[Dict], device: str) -> Dict:
    """Evaluates NLL, Top-1, Top-5, Rep2, per-prompt arrays, standard CIs, and domain-clustered CIs."""
    per_nll, per_top1, per_top5 = [], [], []
    cluster_ids = [item.get("id", f"p_{i}").split("_")[0] for i, item in enumerate(prompts)]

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
        per_nll.append(round(nll, 4))
        per_top1.append(round(top1, 4))
        per_top5.append(round(top5, 4))

    ev = evaluate_custom_battery(mdl, tok, prompts, device)
    c_metrics = measure_causal_battery_on_prompts(mdl, tok, blocks, prompts[:6], device)
    nll_cis = bootstrap_ci95_and_clustered(per_nll, cluster_ids)
    top1_cis = bootstrap_ci95_and_clustered(per_top1, cluster_ids)

    return {
        "nll_mean": ev["nll_mean"],
        "nll_std": ev["nll_std"],
        "nll_ci95_standard": nll_cis["ci95_standard"],
        "nll_ci95_clustered": nll_cis["ci95_clustered"],
        "top1_mean": ev["top1_mean"],
        "top1_ci95_standard": top1_cis["ci95_standard"],
        "top1_ci95_clustered": top1_cis["ci95_clustered"],
        "top5_mean": ev["top5_mean"],
        "gen_bigram_rep_mean": ev["gen_bigram_rep_mean"],
        "gen_ttr_mean": ev["gen_ttr_mean"],
        **c_metrics,
        "per_prompt_nll": per_nll,
        "per_prompt_top1": per_top1,
    }


def attach_frozen_subspace_rescue_hooks(
    blocks,
    lesion_layers: List[int],
    basis_map: Dict[int, torch.Tensor],
    tracker: dict,
    total_layers: int,
):
    """
    Attaches a frozen subspace rescue hook on `lesion_layers`:
    Decomposes the perturbed semantic hidden state h_sem into:
      proj_sub = (h_sem @ B_l) @ B_l^T   (where B_l in R^{896 x k} is FROZEN)
      proj_orth = h_sem - proj_sub
    Rescales ONLY `proj_sub` to the online homeostatic target norm `in_norm * g_auto`,
    leaving the remaining (896 - k) orthogonal dimensions untouched in their perturbed state!
    """
    handles = []
    eq_layer = int(round(total_layers * 0.875))

    for l_idx in lesion_layers:
        B_frozen = basis_map[l_idx]  # [896, k] frozen tensor

        def make_hook(idx, B_mat):
            def _hook(mod, i, o):
                h_in = (i[0] if isinstance(i, tuple) else i).float()
                h = o[0] if isinstance(o, tuple) else o
                rest = o[1:] if isinstance(o, tuple) else None
                h_f = h.float().clone()
                if h_f.shape[1] > 1:
                    in_norm = torch.norm(h_in, p=2, dim=-1, keepdim=True)
                    g_use = tracker.get("online_tok_growth", 1.12)
                    med_norm = torch.median(in_norm[:, 1:, :], dim=1, keepdim=True).values
                    target_sem = in_norm[:, 1:, :] * g_use
                    sem_h = h_f[:, 1:, :]
                    proj_sub = torch.matmul(torch.matmul(sem_h, B_mat), B_mat.T)
                    proj_orth = sem_h - proj_sub
                    p_norm = torch.norm(proj_sub, p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                    h_f[:, 1:, :] = proj_sub * (target_sem / p_norm) + proj_orth

                    cur_snk = torch.norm(h_f[:, 0:1, :], p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                    if idx == eq_layer:
                        h_f[:, 0:1, :] = h_f[:, 0:1, :] * ((med_norm * g_use) / cur_snk)
                    else:
                        h_f[:, 0:1, :] = h_f[:, 0:1, :] * (in_norm[:, 0:1, :] / cur_snk)
                return (h_f.to(h.dtype),) + rest if rest is not None else h_f.to(h.dtype)
            return _hook

        handles.append(blocks[l_idx].register_forward_hook(make_hook(l_idx, B_frozen)))
    return handles


def run_experiment_16():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 108)
    print("🧭 Experiment 16: Subspace Generalization, Out-of-Sample Causal Transfer & 2x2 Interaction")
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
    all_target_layers = list(range(8, 24))
    late_indices = list(range(12, 24))

    # =========================================================================
    # STEP 1: IDENTIFY & FREEZE SUBSPACES (k=128) WITHOUT TOUCHING TEST SET
    # =========================================================================
    print("\n[Part 1] Identifying & Freezing k=128 Subspaces on Dev Set (SEEN_BATTERY) vs External Unrelated Corpus...")
    dev_bases_info = extract_subspace_bases(mdl, tok, blocks, SEEN_BATTERY, device, all_target_layers, k_dim=128)
    ext_bases_info = extract_subspace_bases(mdl, tok, blocks, EXTERNAL_UNRELATED_CORPUS, device, all_target_layers, k_dim=128)

    # Also extract pathological k=128 subspace from Type C Directional Scramble state on Dev Set
    scram_hooks = []
    for idx in all_target_layers:
        nh = NormPreservingComaHook(alpha=0.05, seed=700 + idx)
        nh.register(blocks[idx])
        scram_hooks.append(nh)
    scram_bases_info = extract_subspace_bases(mdl, tok, blocks, SEEN_BATTERY, device, all_target_layers, k_dim=128)
    for nh in reversed(scram_hooks):
        nh.remove()

    # Compute subspace principal-angle / Grassmannian overlap between Dev Set and External Unrelated Corpus
    subspace_geometry_summary = {}
    for l in [12, 16, 18, 21, 23]:
        B_dev = dev_bases_info[l]["uncentered_top"]  # [896, 128]
        B_ext = ext_bases_info[l]["uncentered_top"]  # [896, 128]
        # Grassmannian overlap: ||B_dev^T B_ext||_F^2 / k
        overlap = float((torch.norm(torch.matmul(B_dev.T, B_ext), p="fro") ** 2).item() / 128.0)
        mean_cos = float(torch.abs(torch.matmul(dev_bases_info[l]["mean_axis"].T, ext_bases_info[l]["mean_axis"])).item())
        subspace_geometry_summary[f"L{l}"] = {
            "dev_var_explained_k128": dev_bases_info[l]["var_explained_uncentered"],
            "ext_var_explained_k128": ext_bases_info[l]["var_explained_uncentered"],
            "dev_top1_mean_axis_cos": dev_bases_info[l]["top1_alignment_with_mean_axis"],
            "dev_vs_external_mean_axis_cos": round(mean_cos, 4),
            "dev_vs_external_grassmann_overlap_k128": round(overlap, 4),
        }
        print(
            f"  * Layer {l:2d} | Dev VarExp(k=128)={dev_bases_info[l]['var_explained_uncentered']:.3f} | "
            f"Top1-MeanAxis Cos={dev_bases_info[l]['top1_alignment_with_mean_axis']:.4f} | "
            f"Dev vs External Mean-Cone Cos={mean_cos:.4f} | Grassmann Overlap={overlap:.4f}"
        )

    # =========================================================================
    # STEP 2: OUT-OF-SAMPLE SUBSPACE TRANSFER ON HELD-OUT `UNSEEN_OOD_BATTERY`
    # =========================================================================
    print("\n[Part 2] Evaluating Frozen Subspace Transfer (k=128) on Held-Out UNSEEN_OOD_BATTERY (M_test=10)...")
    dev_uncentered_map = {l: dev_bases_info[l]["uncentered_top"] for l in all_target_layers}
    ext_uncentered_map = {l: ext_bases_info[l]["uncentered_top"] for l in all_target_layers}
    dev_centered_map = {l: dev_bases_info[l]["centered_top"] for l in all_target_layers}
    dev_null_map = {l: dev_bases_info[l]["null_space"] for l in all_target_layers}
    scram_uncentered_map = {l: scram_bases_info[l]["uncentered_top"] for l in all_target_layers}
    rand_map_seed1 = make_random_orthonormal_bases(896, 128, all_target_layers, seed=101, device=device)
    rand_map_seed2 = make_random_orthonormal_bases(896, 128, all_target_layers, seed=202, device=device)
    rand_map_seed3 = make_random_orthonormal_bases(896, 128, all_target_layers, seed=303, device=device)

    transfer_conditions = [
        ("1_intact_heldout", "Intact Awake Baseline (Held-Out OOD)", None),
        ("2_deep_coma_heldout", "Deep Coma Baseline (alpha=0.05, Held-Out OOD)", None),
        ("3_full_autonomous_heldout", "Full-Rank Autonomous Homeostasis (896/896 dims, Held-Out OOD)", None),
        ("4_frozen_dev_subspace_k128", "Frozen Dev-Set Causal Cone Subspace (128/896 dims = 14.3%, Zero Leakage)", dev_uncentered_map),
        ("5_frozen_external_corpus_k128", "Frozen External-Corpus Subspace (128/896 dims from Everyday/Code Text)", ext_uncentered_map),
        ("6_frozen_centered_cov_k128", "Control: Frozen Mean-Centered PCA (128/896 dims, Cone Axis Omitted)", dev_centered_map),
        ("7_frozen_null_space_k128", "Control: Frozen Orthogonal Null-Space (128/896 dims, Matched L2 Norm)", dev_null_map),
        ("8_frozen_scrambled_state_k128", "Control: Frozen Pathological Scramble-State Subspace (128/896 dims)", scram_uncentered_map),
        ("9a_random_orthonormal_k128_s1", "Control: Random Orthonormal Subspace k=128 (Seed 1, Matched L2 Norm)", rand_map_seed1),
        ("9b_random_orthonormal_k128_s2", "Control: Random Orthonormal Subspace k=128 (Seed 2, Matched L2 Norm)", rand_map_seed2),
        ("9c_random_orthonormal_k128_s3", "Control: Random Orthonormal Subspace k=128 (Seed 3, Matched L2 Norm)", rand_map_seed3),
    ]

    part2_heldout_transfer = {}
    for c_key, c_desc, b_map in transfer_conditions:
        active_hooks = []
        obs_handles = []
        sub_handles = []

        if c_key == "1_intact_heldout":
            pass
        elif c_key == "2_deep_coma_heldout":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
        elif c_key == "3_full_autonomous_heldout":
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        else:
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            sub_handles = attach_frozen_subspace_rescue_hooks(blocks, late_indices, b_map, tracker, n_layers)

        res = evaluate_full_condition(mdl, tok, blocks, UNSEEN_OOD_BATTERY, device)

        for sh in sub_handles:
            sh.remove()
        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        part2_heldout_transfer[c_key] = {"description": c_desc, **res}
        print(
            f"  * {c_key:<32} | NLL: {res['nll_mean']:>5.2f} {str(res['nll_ci95_standard']):<16} | "
            f"Top-1: {res['top1_mean']*100:>5.1f}% | Top-5: {res['top5_mean']*100:>5.1f}% | "
            f"Reach: {res['reach_L12_L21']:.4f} | Broad: {res['broadcast_L12_L21']:.4f} | PCI_dir: {res['pci_dir']:.4f}"
        )

    # =========================================================================
    # STEP 3: TRANSFER ACROSS PERTURBATION DEPTHS & DISTRIBUTIONS (FROZEN DEV k=128)
    # =========================================================================
    print("\n[Part 3] Testing Frozen Dev Subspace (k=128) Across Shifted Depths & Perturbation Distributions...")
    part3_perturbation_transfer = {}

    perturbation_regimes = [
        ("regime1_shifted_mid_L8_L19", list(range(8, 20)), "uniform_005"),
        ("regime2_distributed_graded_L10_L23", list(range(10, 24)), "graded_003_to_012"),
        ("regime3_noisy_attenuation_L12_L23", list(range(12, 24)), "noisy_005_plus_gauss"),
    ]

    for reg_name, reg_layers, reg_mode in perturbation_regimes:
        part3_perturbation_transfer[reg_name] = {}
        l_start = min(reg_layers)
        ref_start = max(1, l_start - 6)

        for arm in ["coma_unrescued", "frozen_dev_k128_rescue", "frozen_null_k128_control"]:
            tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, ref_start, l_start)
            pert_handles = []
            sub_handles = []

            for i_pos, l_idx in enumerate(reg_layers):
                if reg_mode == "uniform_005":
                    alpha_l = 0.05
                    noise_std = 0.0
                elif reg_mode == "graded_003_to_012":
                    # Smooth V-shaped / graded attenuation across depth
                    alpha_l = 0.03 + 0.09 * (i_pos / max(1, len(reg_layers) - 1))
                    noise_std = 0.0
                else:
                    alpha_l = 0.05
                    noise_std = 0.008  # Additive perturbation relative to damped scale

                def make_pert(a_val, n_std, seed_l):
                    def _p(mod, i, o):
                        h = o[0] if isinstance(o, tuple) else o
                        rest = o[1:] if isinstance(o, tuple) else None
                        h_f = h.float() * a_val
                        if n_std > 0.0:
                            g = torch.Generator(device=h.device)
                            g.manual_seed(seed_l)
                            noise = torch.randn(h_f.shape, generator=g, device=h.device, dtype=torch.float32)
                            h_norm = torch.norm(h_f, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                            noise = noise / torch.norm(noise, p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                            h_f = h_f + n_std * h_norm * noise
                        return (h_f.to(h.dtype),) + rest if rest is not None else h_f.to(h.dtype)
                    return _p
                pert_handles.append(blocks[l_idx].register_forward_hook(make_pert(alpha_l, noise_std, 5000 + l_idx)))

            if arm == "frozen_dev_k128_rescue":
                sub_handles = attach_frozen_subspace_rescue_hooks(blocks, reg_layers, dev_uncentered_map, tracker, n_layers)
            elif arm == "frozen_null_k128_control":
                sub_handles = attach_frozen_subspace_rescue_hooks(blocks, reg_layers, dev_null_map, tracker, n_layers)

            res = evaluate_full_condition(mdl, tok, blocks, UNSEEN_OOD_BATTERY, device)

            for sh in sub_handles:
                sh.remove()
            for ph in pert_handles:
                ph.remove()
            for oh in obs_handles:
                oh.remove()

            part3_perturbation_transfer[reg_name][arm] = res
            print(
                f"  * {reg_name:<34} | {arm:<24} | "
                f"NLL: {res['nll_mean']:>5.2f} | Top-1: {res['top1_mean']*100:>5.1f}% | "
                f"Reach: {res['reach_L12_L21']:.4f} | PCI_dir: {res['pci_dir']:.4f}"
            )

    # =========================================================================
    # STEP 4: COMPLETE 4-CELL 2x2 FACTORIAL DESIGN + FORMAL INTERACTION TERM
    # =========================================================================
    print("\n[Part 4] Evaluating Complete 4-Cell 2x2 Factorial Design (Magnitude x Direction) Across ALL_20_PROMPTS...")
    # Pre-capture intact unit directions for Cell [Norm=0, Dir=1]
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

    factorial_cells = {}

    # Cell [0, 0]: Norm = 0 (Collapsed Coma Norm, alpha=0.05) | Direction = 0 (Scrambled Direction L12..L21)
    # Cell [0, 1]: Norm = 0 (Collapsed Coma Norm, alpha=0.05) | Direction = 1 (Preserved Clean Direction L12..L21)
    # Cell [1, 0]: Norm = 1 (Restored Homeostatic Norm)       | Direction = 0 (Scrambled Direction L12..L21)
    # Cell [1, 1]: Norm = 1 (Restored Homeostatic Norm)       | Direction = 1 (Preserved Direction: Autonomous Homeostasis)
    # Plus Reference: Intact Model

    for cell_key, cell_desc in [
        ("cell_00_norm0_dir0", "Factor A=0 (Collapsed Coma Norm) | Factor B=0 (Altered/Scrambled Direction)"),
        ("cell_01_norm0_dir1", "Factor A=0 (Collapsed Coma Norm) | Factor B=1 (Preserved Clean Direction L12-L21)"),
        ("cell_10_norm1_dir0", "Factor A=1 (Restored Homeostatic Norm) | Factor B=0 (Altered/Scrambled Direction)"),
        ("cell_11_norm1_dir1", "Factor A=1 (Restored Homeostatic Norm) | Factor B=1 (Preserved Direction)"),
        ("ref_intact", "Intact Reference (Unperturbed Norm & Direction)"),
    ]:
        if cell_key == "cell_01_norm0_dir1":
            per_nll, per_top1, per_top5 = [], [], []
            cluster_ids = [item.get("id", f"p_{i}").split("_")[0] for i, item in enumerate(ALL_20_PROMPTS)]
            for p_idx, item in enumerate(ALL_20_PROMPTS):
                p_ids = tok(item["prompt"], return_tensors="pt").input_ids.to(device)
                f_ids = tok(item["prompt"] + item["continuation"], return_tensors="pt").input_ids.to(device)
                p_len = p_ids.shape[1]
                u_map = intact_unit_dirs_by_prompt[p_idx]
                h_temp = []
                for idx in late_indices:
                    def make_cd(l_idx):
                        def _cd(mod, i, o):
                            h = o[0] if isinstance(o, tuple) else o
                            rest = o[1:] if isinstance(o, tuple) else None
                            h_damped = h.float() * 0.05
                            c_norm = torch.norm(h_damped, p=2, dim=-1, keepdim=True)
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
                    h_temp.append(blocks[idx].register_forward_hook(make_cd(idx)))
                with torch.no_grad():
                    out = mdl(f_ids)
                    logits = out.logits[:, p_len - 1 : -1, :].float()
                    targets = f_ids[:, p_len:]
                    per_nll.append(round(float(F.cross_entropy(logits.reshape(-1, logits.size(-1)), targets.reshape(-1)).item()), 4))
                    per_top1.append(round(float((logits.argmax(dim=-1) == targets).float().mean().item()), 4))
                    top5_idx = torch.topk(logits, k=5, dim=-1).indices
                    per_top5.append(round(float((top5_idx == targets.unsqueeze(-1)).any(dim=-1).float().mean().item()), 4))
                for ht in h_temp:
                    ht.remove()
            nll_cis = bootstrap_ci95_and_clustered(per_nll, cluster_ids)
            top1_cis = bootstrap_ci95_and_clustered(per_top1, cluster_ids)
            factorial_cells[cell_key] = {
                "description": cell_desc,
                "norm_factor": 0,
                "dir_factor": 1,
                "nll_mean": round(float(np.mean(per_nll)), 4),
                "nll_ci95_standard": nll_cis["ci95_standard"],
                "nll_ci95_clustered": nll_cis["ci95_clustered"],
                "top1_mean": round(float(np.mean(per_top1)), 4),
                "top1_ci95_standard": top1_cis["ci95_standard"],
                "top1_ci95_clustered": top1_cis["ci95_clustered"],
                "top5_mean": round(float(np.mean(per_top5)), 4),
                "per_prompt_nll": per_nll,
                "per_prompt_top1": per_top1,
            }
            print(
                f"  * {cell_key:<22} | NLL: {factorial_cells[cell_key]['nll_mean']:>5.2f} | "
                f"Top-1: {factorial_cells[cell_key]['top1_mean']*100:>5.1f}%"
            )
            continue

        tracker, obs_handles = attach_upstream_growth_estimator_with_sharpening(blocks, 6, 12)
        active_hooks = []

        if cell_key == "cell_00_norm0_dir0":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in range(12, 22):
                nh = NormPreservingComaHook(alpha=0.05, seed=42 + idx)
                nh.register(blocks[idx])
                active_hooks.append(nh)
        elif cell_key == "cell_10_norm1_dir0":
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
        elif cell_key == "cell_11_norm1_dir1":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif cell_key == "ref_intact":
            pass

        ev = evaluate_full_condition(mdl, tok, blocks, ALL_20_PROMPTS, device)
        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        factorial_cells[cell_key] = {
            "description": cell_desc,
            "norm_factor": 1 if "norm1" in cell_key or "intact" in cell_key else 0,
            "dir_factor": 1 if "dir1" in cell_key or "intact" in cell_key else 0,
            **ev,
        }
        print(
            f"  * {cell_key:<22} | NLL: {ev['nll_mean']:>5.2f} {str(ev['nll_ci95_standard']):<16} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Clustered CI: {str(ev['top1_ci95_clustered'])}"
        )

    # Compute formal per-prompt 2x2 interaction contrast:
    # Interaction(Y) = (Y_{1,1} - Y_{1,0}) - (Y_{0,1} - Y_{0,0})
    cluster_ids_all = [item.get("id", f"p_{i}").split("_")[0] for i, item in enumerate(ALL_20_PROMPTS)]
    nll_00 = np.asarray(factorial_cells["cell_00_norm0_dir0"]["per_prompt_nll"])
    nll_01 = np.asarray(factorial_cells["cell_01_norm0_dir1"]["per_prompt_nll"])
    nll_10 = np.asarray(factorial_cells["cell_10_norm1_dir0"]["per_prompt_nll"])
    nll_11 = np.asarray(factorial_cells["cell_11_norm1_dir1"]["per_prompt_nll"])
    nll_inter_vec = ((nll_11 - nll_10) - (nll_01 - nll_00)).tolist()

    t1_00 = np.asarray(factorial_cells["cell_00_norm0_dir0"]["per_prompt_top1"])
    t1_01 = np.asarray(factorial_cells["cell_01_norm0_dir1"]["per_prompt_top1"])
    t1_10 = np.asarray(factorial_cells["cell_10_norm1_dir0"]["per_prompt_top1"])
    t1_11 = np.asarray(factorial_cells["cell_11_norm1_dir1"]["per_prompt_top1"])
    t1_inter_vec = ((t1_11 - t1_10) - (t1_01 - t1_00)).tolist()

    interaction_summary = {
        "nll_interaction_mean": round(float(np.mean(nll_inter_vec)), 4),
        "nll_interaction_ci95": bootstrap_ci95_and_clustered(nll_inter_vec, cluster_ids_all),
        "top1_interaction_mean": round(float(np.mean(t1_inter_vec)), 4),
        "top1_interaction_ci95": bootstrap_ci95_and_clustered(t1_inter_vec, cluster_ids_all),
        "main_effect_norm_at_dir0_top1": round(float(np.mean(t1_10 - t1_00)), 4),
        "main_effect_dir_at_norm0_top1": round(float(np.mean(t1_01 - t1_00)), 4),
        "joint_synergy_at_norm1_dir1_top1": round(float(np.mean(t1_11 - t1_00)), 4),
    }
    print(
        f"  * 2x2 Interaction Contrast | Delta_NLL = {interaction_summary['nll_interaction_mean']:.2f} "
        f"{interaction_summary['nll_interaction_ci95']['ci95_standard']} | "
        f"Delta_Top1 = +{interaction_summary['top1_interaction_mean']*100:.1f} pp "
        f"{interaction_summary['top1_interaction_ci95']['ci95_standard']}"
    )

    results = {
        "experiment": "16_subspace_generalization_and_causal_transfer",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "part1_subspace_identification_and_geometry": subspace_geometry_summary,
        "part2_heldout_subspace_transfer": part2_heldout_transfer,
        "part3_perturbation_depth_and_distribution_transfer": part3_perturbation_transfer,
        "part4_complete_2x2_factorial_and_interaction": {
            "cells": factorial_cells,
            "interaction_contrast": interaction_summary,
        },
        "duration_seconds": round(time.time() - start_time, 2),
    }

    out_path = f"experiments/results/run_exp16_subspace_transfer_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 108)
    print(f"✅ Experiment 16 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 108)


if __name__ == "__main__":
    run_experiment_16()
