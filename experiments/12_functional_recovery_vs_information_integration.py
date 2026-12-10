"""
Experiment 12: Functional Recovery vs. Information Integration in Project Sleeping LLM.

Scientific Question:
Does the recovery of a Transformer's functional linguistic capacity (NLL, Top-1, TTR)
coincide with the recovery of its internal information integration and dynamical
complexity properties (Casali PCI, Inter-Layer CKA Integration, Participation Ratio,
Attention Entropy, and Perturbational Branching Criticality), or can they dissociate?

Evaluates 6 distinct dynamical regimes across the M=20 prompt battery on Qwen2.5-0.5B
and cross-validates the 3 core states (Intact, Coma, Autonomous Recovery) across all
4 models (Pythia-70M, Pythia-160M, GPT-2, Qwen2.5-0.5B):

  1. Intact Awake Baseline
  2. Deep Coma (Type A attenuation, alpha=0.05 on L12..L23)
  3. Autonomous Homeostatic Recovery (Full: upstream growth estimation + terminal outlier equilibration)
  4. Covert Integration / Readout Bottleneck ("In-Silico Cognitive-Motor Dissociation"):
     Internal trajectory L12..L20 is homeostatically restored, but terminal readout L22..L23
     remains attenuated -> Tests whether internal PCI & integration recover even when
     external linguistic output (NLL/Top-1) remains impaired!
  5. Superficial Unit-RMSNorm Compensation:
     Forces flat RMS=1 across L12..L23 -> Tests whether partial NLL reduction occurs
     without restoring true dynamical criticality and natural norm hierarchy.
  6. Norm-Preserving Directional Scramble (Type C, `NormPreservingComaHook`):
     Preserves L2 energy while scrambling feature directions -> Tests high-energy
     unintegrated state vs. low-energy comatose state.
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
    CalibratedHomeostaticHook,
    calibrate_layer_norm_ratios,
)
from src.metrics.pci import compute_evoked_response, compute_casali_pci
from src.metrics.criticality import (
    compute_layer_branching_ratios,
    compute_criticality_index,
    classify_dynamical_regime,
    compute_participation_ratio,
)

exp10 = importlib.import_module("experiments.10_peer_review_validation_controls")
SEEN_BATTERY = exp10.SEEN_BATTERY
UNSEEN_OOD_BATTERY = exp10.UNSEEN_OOD_BATTERY
ALL_20_PROMPTS = SEEN_BATTERY + UNSEEN_OOD_BATTERY
AutonomousHomeostaticHook = exp10.AutonomousHomeostaticHook
AlternativeBaselineHook = exp10.AlternativeBaselineHook
evaluate_custom_battery = exp10.evaluate_custom_battery

exp11 = importlib.import_module("experiments.11_cross_arch_autonomous_and_tuned_baselines")
AdaptiveAutonomousHomeostaticHook = exp11.AdaptiveAutonomousHomeostaticHook
attach_upstream_growth_estimator = exp11.attach_upstream_growth_estimator


def linear_cka(X: np.ndarray, Y: np.ndarray) -> float:
    """
    Computes Linear Centered Kernel Alignment (CKA) between two activation matrices
    X, Y of shape (n_tokens, d_model) to quantify inter-layer representation integration.
    """
    X = X - np.mean(X, axis=0, keepdims=True)
    Y = Y - np.mean(Y, axis=0, keepdims=True)
    dot_xy = np.linalg.norm(X.T @ Y, ord="fro") ** 2
    norm_x = np.linalg.norm(X.T @ X, ord="fro")
    norm_y = np.linalg.norm(Y.T @ Y, ord="fro")
    if norm_x * norm_y <= 1e-12:
        return 0.0
    return float(dot_xy / (norm_x * norm_y))


def compute_information_integration_suite(model, tokenizer, blocks, prompts, device: str):
    """
    Computes the 5 core Sleeping LLM internal dynamical metrics across a prompt set:
      1. Casali Spatiotemporal PCI (Perturbational Complexity Index)
      2. Perturbational Branching Ratio (sigma) & Criticality Index (kappa, stability)
      3. Inter-Layer Information Integration:
         - Early-to-Late CKA Coupling: CKA(H_{N/2 - 1}, H_{N - 2})
         - Stepwise Trajectory Coherence: mean cosine similarity cos(h_l, h_{l+1}) on semantic tokens
      4. Effective Dimensionality: Participation Ratio (PR) across layers & tokens
      5. Attention Routing Entropy (H_attn in bits) across late layers
    """
    pcis = []
    sigmas = []
    kappas = []
    stabilities = []
    prs = []
    early_late_ckas = []
    stepwise_coherences = []
    attn_entropies = []

    n_layers = len(blocks)
    half = n_layers // 2

    for item in prompts:
        inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)

        def run_pass(inject_pulse: bool = False, need_attn: bool = False):
            layer_states = []
            handles = []
            if inject_pulse:
                def pulse_hook(mod, i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    rest = o[1:] if isinstance(o, tuple) else None
                    g = torch.Generator(device=h.device)
                    g.manual_seed(777)
                    # Standardized perturbation scaled to 10% of layer-0 activation norm
                    h_f = h.float()
                    n0 = torch.norm(h_f, p=2, dim=-1, keepdim=True).clamp(min=1e-6)
                    p = torch.randn(h_f.shape, generator=g, device=h.device, dtype=torch.float32)
                    p = p * (0.15 * n0 / math.sqrt(h_f.shape[-1]))
                    hm = (h_f + p).to(h.dtype)
                    return (hm,) + rest if rest is not None else hm
                handles.append(blocks[0].register_forward_hook(pulse_hook))

            for b in blocks:
                def rec_hook(mod, i, o):
                    h = o[0] if isinstance(o, tuple) else o
                    layer_states.append(h.detach().float().cpu())
                handles.append(b.register_forward_hook(rec_hook))

            with torch.no_grad():
                out = model(**inp, output_attentions=need_attn)
            for h in handles:
                h.remove()
            return layer_states, out.attentions if need_attn else None

        base_states, attentions = run_pass(inject_pulse=False, need_attn=True)
        pert_states, _ = run_pass(inject_pulse=True, need_attn=False)

        # 1. Casali PCI & Criticality on relative evoked response across layers
        # Normalize each layer's evoked delta by its baseline L2 norm so PCI & branching
        # measure true dynamical propagation rather than raw unnormalized scale inflation!
        base_last = torch.stack([s[0, -1, :] for s in base_states], dim=0).numpy()  # (L, D)
        pert_last = torch.stack([s[0, -1, :] for s in pert_states], dim=0).numpy()  # (L, D)
        base_layer_norms = np.linalg.norm(base_last, ord=2, axis=-1, keepdims=True) + 1e-8
        rel_evoked = (pert_last - base_last) / base_layer_norms  # Relative evoked response

        rng = np.random.default_rng(42)
        noise_floor = rng.normal(0.0, 0.005, size=rel_evoked.shape)
        pci_val = compute_casali_pci(rel_evoked, baseline_noise=noise_floor, significance_percentile=95.0)
        pcis.append(pci_val)

        evoked_norms = np.linalg.norm(rel_evoked, ord=2, axis=-1)
        b_ratios = compute_layer_branching_ratios(evoked_norms[half - 1:])
        kappa, mean_sigma, stability = compute_criticality_index(b_ratios)
        sigmas.append(mean_sigma)
        kappas.append(kappa)
        stabilities.append(stability)

        # 2. Participation Ratio (Effective Dimensionality of late-layer semantic trajectory)
        late_sem = torch.cat([s[0, 1:, :] for s in base_states[half:]], dim=0).numpy()
        prs.append(compute_participation_ratio(late_sem))

        # 3. Inter-Layer Integration: Linear CKA between pre-lesion (L_{half-1}) and deep readout (L_{N-2})
        h_early = base_states[half - 1][0, 1:, :].numpy()
        h_deep = base_states[n_layers - 2][0, 1:, :].numpy()
        early_late_ckas.append(linear_cka(h_early, h_deep))

        # Stepwise directional coherence across late layers (cos(h_l, h_{l+1}))
        cos_steps = []
        for l_idx in range(half, n_layers - 1):
            a = base_states[l_idx][0, 1:, :]
            b = base_states[l_idx + 1][0, 1:, :]
            c = F.cosine_similarity(a, b, dim=-1).mean().item()
            cos_steps.append(c)
        stepwise_coherences.append(float(np.mean(cos_steps)))

        # 4. Late-Layer Attention Routing Entropy (bits)
        if attentions is not None:
            layer_ents = []
            for l_idx in range(half, n_layers):
                # attentions[l_idx]: [1, heads, q_len, k_len]
                att_p = attentions[l_idx][0, :, 1:, :].float().clamp(min=1e-9)
                ent = (-torch.sum(att_p * torch.log2(att_p), dim=-1)).mean().item()
                layer_ents.append(ent)
            attn_entropies.append(float(np.mean(layer_ents)))

    return {
        "pci_mean": round(float(np.mean(pcis)), 4),
        "pci_std": round(float(np.std(pcis)), 4),
        "branching_sigma_mean": round(float(np.mean(sigmas)), 4),
        "criticality_kappa_mean": round(float(np.mean(kappas)), 4),
        "criticality_stability_mean": round(float(np.mean(stabilities)), 4),
        "participation_ratio_mean": round(float(np.mean(prs)), 4),
        "inter_layer_cka_mean": round(float(np.mean(early_late_ckas)), 4),
        "stepwise_cosine_coherence_mean": round(float(np.mean(stepwise_coherences)), 4),
        "late_attention_entropy_bits_mean": round(float(np.mean(attn_entropies)), 4) if attn_entropies else 0.0,
    }


def run_experiment_12():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()
    device = "cuda" if torch.cuda.is_available() else "cpu"

    print("=" * 105)
    print("🧠 Experiment 12 (Sleeping LLM Core): Functional Recovery vs. Information Integration & Dissociations")
    print(f"Run UUID:  {run_uuid}")
    print(f"Timestamp: {now.isoformat()}")
    print("=" * 105)

    results = {
        "experiment": "12_functional_recovery_vs_information_integration",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "part1_six_dynamical_regimes_qwen25": {},
        "part2_cross_architecture_integration_rebound": {},
        "part3_dissociation_analysis": {},
    }

    # =========================================================================
    # PART 1: Six Dynamical Regimes on Qwen/Qwen2.5-0.5B
    # Comparing Functional Output (NLL, Top-1) vs. Internal Integration (PCI, CKA, PR, Entropy, Criticality)
    # =========================================================================
    model_id = "Qwen/Qwen2.5-0.5B"
    tok = AutoTokenizer.from_pretrained(model_id, local_files_only=True)
    mdl = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        local_files_only=True,
        attn_implementation="eager",
    ).to(device)
    mdl.eval()

    blocks, _, _ = get_sublayer_modules(mdl)
    n_layers = len(blocks)
    half = n_layers // 2
    late_indices = list(range(half, n_layers))

    # Use 8 representative prompts across domains for deep spatiotemporal + attention matrix suite
    eval_prompts = SEEN_BATTERY[:4] + UNSEEN_OOD_BATTERY[:4]

    print(f"\n[Part 1] Evaluating 6 Dynamical States on {model_id} (Functional Output vs. Information Integration)...")

    regimes = [
        ("1_intact_awake", "Awake Baseline (Unperturbed)"),
        ("2_deep_coma_type_a", "Deep Coma (Type A, alpha=0.05 on L12-L23)"),
        ("3_autonomous_homeostatic_full", "Autonomous Homeostatic Recovery (Zero Prior Calibration)"),
        ("4_covert_integration_cmd", "Covert Integration / Readout Bottleneck (L12-L21 Rescued, L22-L23 Damped)"),
        ("5_unit_rmsnorm_flat", "Flat Unit-RMSNorm Compensation (Forced RMS=10 on L12-L23)"),
        ("6_norm_preserving_scramble_type_c", "Norm-Preserving Directional Scramble (Type C Delirium)"),
    ]

    qwen_regime_results = {}

    for r_key, r_desc in regimes:
        active_hooks = []
        obs_handles = []

        if r_key == "1_intact_awake":
            pass
        elif r_key == "2_deep_coma_type_a":
            for idx in late_indices:
                h = ComaHook(damping_factor=0.05)
                h.register(blocks[idx])
                active_hooks.append(h)
        elif r_key == "3_autonomous_homeostatic_full":
            tracker, obs_handles = attach_upstream_growth_estimator(blocks, 6, 12)
            # Apply 1.05x sharpening boost as in Exp 10 AutonomousHomeostaticHook
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif r_key == "4_covert_integration_cmd":
            # All L12..L23 are lesioned (alpha=0.05), autonomous homeostasis rescues L12..L21,
            # but terminal readout layers L22..L23 remain unrescued (simulating a motor/verbal output block!)
            tracker, obs_handles = attach_upstream_growth_estimator(blocks, 6, 12)
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in range(12, 22):
                ah = AutonomousHomeostaticHook(layer_idx=idx, total_layers=n_layers, upstream_tracker=tracker)
                ah.register(blocks[idx])
                active_hooks.append(ah)
        elif r_key == "5_unit_rmsnorm_flat":
            for idx in late_indices:
                ch = ComaHook(damping_factor=0.05)
                ch.register(blocks[idx])
                active_hooks.append(ch)
            for idx in late_indices:
                bh = AlternativeBaselineHook(mode="unit_rmsnorm")
                bh.register(blocks[idx])
                active_hooks.append(bh)
        elif r_key == "6_norm_preserving_scramble_type_c":
            for idx in late_indices:
                nh = NormPreservingComaHook(alpha=0.05, seed=42 + idx)
                nh.register(blocks[idx])
                active_hooks.append(nh)

        func_metrics = evaluate_custom_battery(mdl, tok, ALL_20_PROMPTS, device)
        integ_metrics = compute_information_integration_suite(mdl, tok, blocks, eval_prompts, device)

        for h in reversed(active_hooks):
            h.remove()
        for oh in obs_handles:
            oh.remove()

        qwen_regime_results[r_key] = {
            "description": r_desc,
            "functional": func_metrics,
            "integration": integ_metrics,
        }

        print(
            f"  * {r_key:<34} | "
            f"NLL={func_metrics['nll_mean']:>5.2f} Top1={func_metrics['top1_mean']*100:>4.1f}% | "
            f"PCI={integ_metrics['pci_mean']:.3f} | "
            f"CKA={integ_metrics['inter_layer_cka_mean']:.3f} | "
            f"CosCoh={integ_metrics['stepwise_cosine_coherence_mean']:.3f} | "
            f"PR={integ_metrics['participation_ratio_mean']:>5.2f} | "
            f"H_attn={integ_metrics['late_attention_entropy_bits_mean']:.2f}b | "
            f"kappa={integ_metrics['criticality_kappa_mean']:.3f}"
        )

    results["part1_six_dynamical_regimes_qwen25"] = qwen_regime_results
    del mdl
    torch.cuda.empty_cache()

    # =========================================================================
    # PART 2: Cross-Architecture Verification (3 Families: Pythia, GPT-2, Qwen2.5)
    # =========================================================================
    print("\n[Part 2] Cross-Architecture Integration vs. Function Across 3 Families (Pythia-70M, Pythia-160M, GPT-2)...")
    other_models = [
        {"id": "EleutherAI/pythia-70m",  "dtype": torch.float32},
        {"id": "EleutherAI/pythia-160m", "dtype": torch.float32},
        {"id": "gpt2",                   "dtype": torch.float32},
    ]
    cross_integ = {}

    for spec in other_models:
        mid = spec["id"]
        t_m = AutoTokenizer.from_pretrained(mid, local_files_only=True)
        if t_m.pad_token is None:
            t_m.pad_token = t_m.eos_token
        m_m = AutoModelForCausalLM.from_pretrained(
            mid,
            torch_dtype=spec["dtype"],
            low_cpu_mem_usage=True,
            local_files_only=True,
            attn_implementation="eager",
        ).to(device)
        m_m.eval()

        b_m, _, _ = get_sublayer_modules(m_m)
        n_l = len(b_m)
        h_l = n_l // 2
        late_l = list(range(h_l, n_l))
        obs_s = max(1, h_l // 2)

        # 1. Intact
        f_int = evaluate_custom_battery(m_m, t_m, eval_prompts, device)
        i_int = compute_information_integration_suite(m_m, t_m, b_m, eval_prompts, device)

        # 2. Coma
        c_h = [ComaHook(damping_factor=0.05) for _ in late_l]
        for h, idx in zip(c_h, late_l):
            h.register(b_m[idx])
        f_com = evaluate_custom_battery(m_m, t_m, eval_prompts, device)
        i_com = compute_information_integration_suite(m_m, t_m, b_m, eval_prompts, device)

        # 3. Autonomous Recovery
        trk, o_h = attach_upstream_growth_estimator(b_m, obs_s, h_l)
        a_h = [AdaptiveAutonomousHomeostaticHook(upstream_tracker=trk) for _ in late_l]
        for ah, idx in zip(a_h, late_l):
            ah.register(b_m[idx])
        f_aut = evaluate_custom_battery(m_m, t_m, eval_prompts, device)
        i_aut = compute_information_integration_suite(m_m, t_m, b_m, eval_prompts, device)

        for ah in a_h:
            ah.remove()
        for oh in o_h:
            oh.remove()
        for h in c_h:
            h.remove()

        cross_integ[mid] = {
            "intact": {"functional": f_int, "integration": i_int},
            "coma": {"functional": f_com, "integration": i_com},
            "autonomous_recovery": {"functional": f_aut, "integration": i_aut},
        }
        print(
            f"  * {mid:<22} | "
            f"Intact: NLL={f_int['nll_mean']:.2f} PCI={i_int['pci_mean']:.3f} CKA={i_int['inter_layer_cka_mean']:.3f} Cos={i_int['stepwise_cosine_coherence_mean']:.3f} | "
            f"Coma: NLL={f_com['nll_mean']:.2f} PCI={i_com['pci_mean']:.3f} CKA={i_com['inter_layer_cka_mean']:.3f} Cos={i_com['stepwise_cosine_coherence_mean']:.3f} | "
            f"Auto: NLL={f_aut['nll_mean']:.2f} PCI={i_aut['pci_mean']:.3f} CKA={i_aut['inter_layer_cka_mean']:.3f} Cos={i_aut['stepwise_cosine_coherence_mean']:.3f}"
        )

        del m_m
        torch.cuda.empty_cache()

    results["part2_cross_architecture_integration_rebound"] = cross_integ
    results["duration_seconds"] = round(time.time() - start_time, 2)

    out_path = f"experiments/results/run_exp12_integration_vs_function_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 105)
    print(f"✅ Experiment 12 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 105)


if __name__ == "__main__":
    run_experiment_12()
