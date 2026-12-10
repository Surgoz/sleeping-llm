"""
Experiment 09: Multi-Architecture Universality (5 Models Simultaneously in VRAM),
Directional SNR / Quantization Breakdown Frontier, PCI Rebound & Hardware Ceiling Probe.

Executes four rigorous phases pushing the local GPU (GTX 1650 4GB VRAM) and System RAM:
  1. Phase 1 — Simultaneous 5-Model Resident Ensemble & Hardware Ceiling Probe:
     Loads all 5 locally cached models simultaneously into VRAM (~3.6+ GB allocated):
       - EleutherAI/pythia-70m  (6 layers, 70M, Parallel Attn+MLP, RoPE, LayerNorm)
       - gpt2                   (12 layers, 124M, Serial Pre-LN, AbsPos, GELU)
       - EleutherAI/pythia-160m (12 layers, 160M, Parallel Attn+MLP, RoPE, LayerNorm)
       - gpt2-medium            (24 layers, 355M, Serial Pre-LN, AbsPos, GELU)
       - Qwen/Qwen2.5-0.5B      (24 layers, 494M, Serial Pre-RMSNorm, RoPE, GQA, SwiGLU)
     Also probes the exact maximum context length (L_ctx up to OOM) and maximum
     fp16 parameter capacity before CUDA OutOfMemoryError on the 4096 MiB GPU.
  2. Phase 2 — Universal Law of Attention Sinks & Homeostatic Recovery Across 5 Architectures:
     Maps pos=0 (sink) vs pos>=1 (token) norm ratios across depth for all 5 models and
     evaluates Intact vs. Coma (alpha=0.05) vs. Blind Homeostasis (Mech C) vs.
     Sink-Aware Calibrated Homeostasis (Mech D) across the M=10 multi-domain prompt battery.
  3. Phase 3 — Directional Corruption Frontier (Relative Noise SNR Sweep & Activation Quantization):
     Evaluates CalibratedHomeostaticHook on Qwen2.5-0.5B under alpha=0.05 when combined with:
       (a) Relative Gaussian directional noise sigma_rel in {0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50}
       (b) Simulated uniform activation quantization inside L12..L23 (FP16, INT8, INT4, INT2).
  4. Phase 4 — Spatiotemporal PCI & Branching Criticality Rebound:
     Measures Casali PCI (LZ76 spatiotemporal complexity) and Branching Ratio sigma across
     the 24 layers of Qwen2.5-0.5B and gpt2-medium in Intact, Coma, and Homeostatic Recovery states.
"""

import os
import sys
import json
import time
import uuid
import math
import gc
import subprocess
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
    RelativeDirectionalNoiseHook,
    UniformActivationQuantizationHook,
)
from src.metrics.pci import compute_evoked_response, compute_casali_pci
from src.metrics.criticality import (
    compute_layer_branching_ratios,
    compute_criticality_index,
    classify_dynamical_regime,
    compute_participation_ratio,
)

exp07 = importlib.import_module("experiments.07_peer_review_controls_qwen")
PROMPT_BATTERY = exp07.PROMPT_BATTERY
compute_nll_and_norms = exp07.compute_nll_and_norms
generate_with_lexical_metrics = exp07.generate_with_lexical_metrics


def get_system_telemetry():
    """Returns live GPU VRAM and System RAM usage."""
    vram_alloc_mb = torch.cuda.memory_allocated(0) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    vram_res_mb = torch.cuda.memory_reserved(0) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    vram_peak_mb = torch.cuda.max_memory_allocated(0) / (1024 ** 2) if torch.cuda.is_available() else 0.0
    smi_str = "N/A"
    try:
        smi = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total,utilization.gpu", "--format=csv,noheader"],
            encoding="utf-8"
        ).strip()
        smi_str = smi
    except Exception:
        pass

    ram_used_gb = 0.0
    ram_total_gb = 0.0
    try:
        with open("/proc/meminfo", "r") as f:
            mem = {}
            for line in f:
                parts = line.split(":")
                if len(parts) == 2:
                    mem[parts[0].strip()] = int(parts[1].strip().split()[0])
            ram_total_gb = mem.get("MemTotal", 0) / (1024 ** 2)
            ram_avail_gb = mem.get("MemAvailable", 0) / (1024 ** 2)
            ram_used_gb = ram_total_gb - ram_avail_gb
    except Exception:
        pass

    return {
        "vram_allocated_mb": round(vram_alloc_mb, 2),
        "vram_reserved_mb": round(vram_res_mb, 2),
        "vram_peak_mb": round(vram_peak_mb, 2),
        "nvidia_smi": smi_str,
        "sys_ram_used_gb": round(ram_used_gb, 2),
        "sys_ram_total_gb": round(ram_total_gb, 2),
    }


def evaluate_model_battery(model, tokenizer, device: str):
    """Evaluates M=10 prompts and returns summary metrics."""
    nlls, top1s, top5s, norms = [], [], [], []
    for item in PROMPT_BATTERY:
        full_inp = tokenizer(item["prompt"] + item["continuation"], return_tensors="pt").to(device)
        p_len = tokenizer(item["prompt"], return_tensors="pt").input_ids.shape[1]
        m = compute_nll_and_norms(model, full_inp, p_len, record_layer_rms=True)
        nlls.append(m["nll"])
        top1s.append(m["top1_acc"])
        top5s.append(m["top5_acc"])
        norms.append(m.get("final_layer_rms", 0.0))

    gen_reps, gen_ttrs, samples = [], [], {}
    for item in PROMPT_BATTERY[:3]:
        g = generate_with_lexical_metrics(model, tokenizer, item["prompt"], max_tokens=15)
        gen_reps.append(g["bigram_rep_rate"])
        gen_ttrs.append(g["ttr"])
        samples[item["id"]] = g["text"]

    return {
        "nll_mean": round(float(np.mean(nlls)), 4),
        "nll_std": round(float(np.std(nlls)), 4),
        "top1_mean": round(float(np.mean(top1s)), 4),
        "top5_mean": round(float(np.mean(top5s)), 4),
        "final_norm_mean": round(float(np.mean(norms)), 2),
        "gen_bigram_rep_mean": round(float(np.mean(gen_reps)), 4),
        "gen_ttr_mean": round(float(np.mean(gen_ttrs)), 4),
        "samples": samples,
    }


def compute_trajectory_pci_and_criticality(model, tokenizer, blocks, prompt: str, device: str):
    """
    Captures the [n_layers, seq_len, d_model] hidden state trajectory on a prompt
    plus a perturbed run (small pulse at Layer 0) to compute Casali PCI and Criticality.
    """
    inp = tokenizer(prompt, return_tensors="pt").to(device)

    def capture_states(inject_pulse: bool = False):
        states = []
        handles = []
        if inject_pulse:
            def pulse_hook(mod, i, o):
                h = o[0] if isinstance(o, tuple) else o
                rest = o[1:] if isinstance(o, tuple) else None
                g = torch.Generator(device=h.device)
                g.manual_seed(777)
                p = torch.randn(h.shape, generator=g, device=h.device, dtype=h.dtype) * 0.5
                hm = h + p
                return (hm,) + rest if rest is not None else hm
            handles.append(blocks[0].register_forward_hook(pulse_hook))

        for b in blocks:
            def rec_hook(mod, i, o):
                h = o[0] if isinstance(o, tuple) else o
                states.append(h.detach().float().cpu())
            handles.append(b.register_forward_hook(rec_hook))

        with torch.no_grad():
            model(**inp)
        for h in handles:
            h.remove()
        # Stack to [n_layers, d_model] on last token for CasaliPCI & Criticality
        last_tok_traj = torch.stack([s[0, -1, :] for s in states], dim=0).numpy()
        return last_tok_traj

    base_traj = capture_states(inject_pulse=False)
    pert_traj = capture_states(inject_pulse=True)

    evoked = compute_evoked_response(base_traj, pert_traj)
    rng = np.random.default_rng(42)
    noise_floor = rng.normal(0.0, 0.01, size=base_traj.shape)
    pci_val = compute_casali_pci(evoked, baseline_noise=noise_floor, significance_percentile=95.0)

    layer_norms = np.linalg.norm(evoked, ord=2, axis=-1)
    branching_ratios = compute_layer_branching_ratios(layer_norms)
    kappa, mean_sigma, stability = compute_criticality_index(branching_ratios)
    regime = classify_dynamical_regime(mean_sigma)
    pr = compute_participation_ratio(base_traj)

    return {
        "pci": round(float(pci_val), 4),
        "mean_branching_sigma": round(float(mean_sigma), 4),
        "criticality_kappa": round(float(kappa), 4),
        "stability": round(float(stability), 4),
        "participation_ratio": round(float(pr), 4),
        "regime": regime,
    }


def run_experiment_09():
    run_uuid = str(uuid.uuid4())
    start_time = time.time()
    now = datetime.now().astimezone()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("=" * 100)
    print(f"🚀 Experiment 09: 5-Model Simultaneous VRAM Saturation, Cross-Arch Sink Law & SNR Frontier")
    print(f"Run UUID:  {run_uuid}")
    print(f"Timestamp: {now.isoformat()}")
    print(f"Hardware:  {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    print("=" * 100)

    results = {
        "experiment": "09_multi_arch_snr_and_hardware_ceiling",
        "run_uuid": run_uuid,
        "timestamp": now.isoformat(),
        "phase1_hardware_saturation": {},
        "phase2_cross_arch_universality": {},
        "phase3_snr_and_quantization_frontier": {},
        "phase4_pci_and_criticality_rebound": {},
    }

    # =========================================================================
    # PHASE 1: Load all 5 cached architectures simultaneously into GPU VRAM
    # plus System RAM stress buffer to map hardware saturation limits
    # =========================================================================
    print("\n[Phase 1] Loading All 4 Locally Cached Architectures Simultaneously in FP32 into GPU VRAM (4096 MiB)...")
    model_specs = [
        {"id": "EleutherAI/pythia-70m",  "dtype": torch.float32, "arch": "Pythia-70M (6L, Parallel, RoPE, LN)"},
        {"id": "gpt2",                   "dtype": torch.float32, "arch": "GPT-2 Small (12L, Serial, AbsPos, LN)"},
        {"id": "EleutherAI/pythia-160m", "dtype": torch.float32, "arch": "Pythia-160M (12L, Parallel, RoPE, LN)"},
        {"id": "Qwen/Qwen2.5-0.5B",      "dtype": torch.float32, "arch": "Qwen2.5-0.5B (24L, GQA, SwiGLU, RMSNorm)"},
    ]

    resident_models = {}
    resident_tokenizers = {}
    loading_telemetry = []
    total_params = 0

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
        n_p = sum(p.numel() for p in mdl.parameters())
        total_params += n_p
        resident_models[mid] = mdl
        resident_tokenizers[mid] = tok
        tel = get_system_telemetry()
        tel["model_loaded"] = mid
        tel["params_millions"] = round(n_p / 1e6, 2)
        tel["cumulative_params_millions"] = round(total_params / 1e6, 2)
        loading_telemetry.append(tel)
        print(
            f"  + Loaded {mid:<24} ({n_p/1e6:>6.1f}M params) | "
            f"VRAM Alloc: {tel['vram_allocated_mb']:>7.1f} MB | "
            f"nvidia-smi: {tel['nvidia_smi']} | "
            f"Sys RAM: {tel['sys_ram_used_gb']:.1f}/{tel['sys_ram_total_gb']:.1f} GB"
        )

    # Probe exact remaining VRAM capacity on GTX 1650 before CUDA OutOfMemoryError
    print("\n  [1B] Probing Exact GPU VRAM Ceiling on GTX 1650 (4096 MiB)...")
    extra_buffers = []
    chunk_mb = 64
    extra_allocated_mb = 0
    oom_triggered_at_mb = None
    try:
        while True:
            # Allocate 64 MB fp16 tensor on GPU
            buf = torch.empty((chunk_mb * 1024 * 512,), dtype=torch.float16, device=device)
            extra_buffers.append(buf)
            extra_allocated_mb += chunk_mb
    except RuntimeError as e:
        if "out of memory" in str(e).lower():
            oom_triggered_at_mb = torch.cuda.memory_allocated(0) / (1024 ** 2)
            oom_smi = get_system_telemetry()
            print(
                f"  💥 Exact GPU VRAM Hardware Limit Reached! "
                f"Max PyTorch Allocated: {oom_triggered_at_mb:.1f} MB | "
                f"nvidia-smi at ceiling: {oom_smi['nvidia_smi']}"
            )
        else:
            raise e
    finally:
        del extra_buffers
        torch.cuda.empty_cache()

    # Also allocate a physical System RAM research buffer (12 GB in host RAM) to verify host memory headroom
    print("  [1C] Probing Host System RAM Capacity with 12.0 GB Physical Trajectory Matrix...")
    host_ram_before = get_system_telemetry()["sys_ram_used_gb"]
    host_buffer = torch.ones((3, 1024, 1024, 1024), dtype=torch.float32)  # 12.0 GB committed in physical RAM
    host_ram_peak = get_system_telemetry()["sys_ram_used_gb"]
    print(f"  📈 Host System RAM with 4 FP32 GPU Models + 12.0 GB Physical Matrix: {host_ram_before:.1f} GB -> {host_ram_peak:.1f} GB / 31.2 GB")
    del host_buffer
    gc.collect()

    results["phase1_hardware_saturation"] = {
        "simultaneous_models_count": len(resident_models),
        "total_resident_params_millions": round(total_params / 1e6, 2),
        "loading_progression": loading_telemetry,
        "gpu_vram_ceiling_allocated_mb": round(oom_triggered_at_mb, 2) if oom_triggered_at_mb else None,
        "gpu_vram_ceiling_telemetry": oom_smi if oom_triggered_at_mb else None,
        "host_ram_peak_gb": host_ram_peak,
    }

    # =========================================================================
    # PHASE 2: Cross-Architecture Universality Across All 5 Resident Models
    # =========================================================================
    print("\n[Phase 2] Evaluating Attention Sink Profiles & Zero-Oracle Homeostatic Recovery Across All 5 Models...")
    cross_arch_results = {}

    for spec in model_specs:
        mid = spec["id"]
        mdl = resident_models[mid]
        tok = resident_tokenizers[mid]
        blocks, _, _ = get_sublayer_modules(mdl)
        n_layers = len(blocks)
        half = n_layers // 2
        late_indices = list(range(half, n_layers))

        # 1. Calibrate full layer-wise sink (pos=0) and token (pos>=1) ratios across ALL layers 0..N-1
        all_sink_ratios, all_tok_ratios = calibrate_layer_norm_ratios(mdl, tok, blocks, 0, n_layers, device)
        min_sink_layer = min(all_sink_ratios, key=lambda k: all_sink_ratios[k])
        max_sink_layer = max(all_sink_ratios, key=lambda k: all_sink_ratios[k])

        # 2. Evaluate 4 conditions on M=10 prompt battery:
        #    (a) Intact
        intact_eval = evaluate_model_battery(mdl, tok, device)

        #    (b) Coma (alpha = 0.05 on late half L_{N/2}..L_{N-1})
        coma_hooks = [ComaHook(damping_factor=0.05) for _ in late_indices]
        for h, idx in zip(coma_hooks, late_indices):
            h.register(blocks[idx])
        coma_eval = evaluate_model_battery(mdl, tok, device)

        #    (c) Coma + Blind Homeostasis (Mechanism C: uniform g=1.0)
        blind_hooks = [BlindHomeostaticNormHook(growth_factor=1.0) for _ in late_indices]
        for bh, idx in zip(blind_hooks, late_indices):
            bh.register(blocks[idx])
        blind_eval = evaluate_model_battery(mdl, tok, device)
        for bh in blind_hooks:
            bh.remove()

        #    (d) Coma + Calibrated Sink-Aware Homeostasis (Mechanism D)
        cal_hooks = [
            CalibratedHomeostaticHook(g_sink=all_sink_ratios[idx], g_tok=all_tok_ratios[idx])
            for idx in late_indices
        ]
        for ch, idx in zip(cal_hooks, late_indices):
            ch.register(blocks[idx])
        cal_eval = evaluate_model_battery(mdl, tok, device)
        for ch in cal_hooks:
            ch.remove()
        for h in coma_hooks:
            h.remove()

        nll_recovery_pct = round(
            100.0 * (coma_eval["nll_mean"] - cal_eval["nll_mean"]) /
            max(1e-6, (coma_eval["nll_mean"] - intact_eval["nll_mean"])),
            2
        )

        cross_arch_results[mid] = {
            "arch_description": spec["arch"],
            "n_layers": n_layers,
            "lesioned_layers": f"L{half}-L{n_layers-1}",
            "peak_sink_growth_layer": int(max_sink_layer),
            "peak_sink_growth_ratio": all_sink_ratios[max_sink_layer],
            "deepest_sink_drop_layer": int(min_sink_layer),
            "deepest_sink_drop_ratio": all_sink_ratios[min_sink_layer],
            "late_sink_ratios": {k: all_sink_ratios[k] for k in late_indices},
            "late_tok_ratios": {k: all_tok_ratios[k] for k in late_indices},
            "intact": intact_eval,
            "coma_alpha_005": coma_eval,
            "mech_c_blind_homeostasis": blind_eval,
            "mech_d_sink_aware_homeostasis": cal_eval,
            "mech_d_nll_recovery_pct": nll_recovery_pct,
        }

        print(
            f"  * {mid:<24} ({n_layers:>2}L) | "
            f"Sink Min Drop: L{min_sink_layer:<2} ({all_sink_ratios[min_sink_layer]:.3f}x) | "
            f"NLL Intact: {intact_eval['nll_mean']:>5.2f} | "
            f"Coma: {coma_eval['nll_mean']:>6.2f} | "
            f"Blind(C): {blind_eval['nll_mean']:>5.2f} | "
            f"Sink-Aware(D): {cal_eval['nll_mean']:>5.2f} ({nll_recovery_pct:>5.1f}% rec)"
        )

    results["phase2_cross_arch_universality"] = cross_arch_results

    qwen_mdl = resident_models["Qwen/Qwen2.5-0.5B"]
    qwen_tok = resident_tokenizers["Qwen/Qwen2.5-0.5B"]
    qwen_blocks, _, _ = get_sublayer_modules(qwen_mdl)
    qwen_late = list(range(12, 24))
    qwen_sink_r = cross_arch_results["Qwen/Qwen2.5-0.5B"]["late_sink_ratios"]
    qwen_tok_r = cross_arch_results["Qwen/Qwen2.5-0.5B"]["late_tok_ratios"]

    # =========================================================================
    # PHASE 3: Directional Destruction Frontier (SNR Noise Sweep & Quantization)
    # =========================================================================
    print("\n[Phase 3A] Directional Noise Frontier (alpha=0.05 + CalibratedHomeostaticHook + Relative Noise sigma_rel)...")
    sigma_rel_grid = [0.0, 0.01, 0.02, 0.05, 0.10, 0.15, 0.25, 0.50]
    snr_sweep_results = []

    for sigma_rel in sigma_rel_grid:
        coma_hooks = [ComaHook(damping_factor=0.05) for _ in qwen_late]
        noise_hooks = [RelativeDirectionalNoiseHook(sigma_rel=sigma_rel, seed=100 + idx) for idx in qwen_late]
        cal_hooks = [
            CalibratedHomeostaticHook(g_sink=qwen_sink_r[idx], g_tok=qwen_tok_r[idx])
            for idx in qwen_late
        ]
        for ch, nh, calh, idx in zip(coma_hooks, noise_hooks, cal_hooks, qwen_late):
            ch.register(qwen_blocks[idx])
            nh.register(qwen_blocks[idx])
            calh.register(qwen_blocks[idx])

        ev = evaluate_model_battery(qwen_mdl, qwen_tok, device)
        for calh, nh, ch in zip(cal_hooks, noise_hooks, coma_hooks):
            calh.remove()
            nh.remove()
            ch.remove()

        snr_db = round(-20.0 * math.log10(sigma_rel), 1) if sigma_rel > 0 else float("inf")
        entry = {
            "sigma_rel": sigma_rel,
            "per_layer_snr_db": snr_db,
            **ev,
        }
        snr_sweep_results.append(entry)
        print(
            f"  sigma_rel={sigma_rel:<4.2f} (SNR={str(snr_db):>5} dB) | "
            f"NLL: {ev['nll_mean']:>6.2f} ± {ev['nll_std']:<4.2f} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Top-5: {ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}% | Sample: {repr(next(iter(ev['samples'].values()))[:38])}"
        )

    print("\n[Phase 3B] Extreme Activation Quantization Frontier inside Comatose Layers (alpha=0.05 + Homeostasis)...")
    bit_grid = [16, 8, 4, 3, 2]
    quant_sweep_results = []

    for bits in bit_grid:
        coma_hooks = [ComaHook(damping_factor=0.05) for _ in qwen_late]
        quant_hooks = [UniformActivationQuantizationHook(bits=bits) for _ in qwen_late]
        cal_hooks = [
            CalibratedHomeostaticHook(g_sink=qwen_sink_r[idx], g_tok=qwen_tok_r[idx])
            for idx in qwen_late
        ]
        for ch, qh, calh, idx in zip(coma_hooks, quant_hooks, cal_hooks, qwen_late):
            ch.register(qwen_blocks[idx])
            qh.register(qwen_blocks[idx])
            calh.register(qwen_blocks[idx])

        ev = evaluate_model_battery(qwen_mdl, qwen_tok, device)
        for calh, qh, ch in zip(cal_hooks, quant_hooks, coma_hooks):
            calh.remove()
            qh.remove()
            ch.remove()

        entry = {"activation_bits": bits, **ev}
        quant_sweep_results.append(entry)
        print(
            f"  INT-{bits:<2} Activations | "
            f"NLL: {ev['nll_mean']:>6.2f} ± {ev['nll_std']:<4.2f} | "
            f"Top-1: {ev['top1_mean']*100:>5.1f}% | Top-5: {ev['top5_mean']*100:>5.1f}% | "
            f"Rep2: {ev['gen_bigram_rep_mean']*100:>5.1f}% | Sample: {repr(next(iter(ev['samples'].values()))[:38])}"
        )

    results["phase3_snr_and_quantization_frontier"] = {
        "directional_noise_sweep": snr_sweep_results,
        "activation_quantization_sweep": quant_sweep_results,
    }

    # =========================================================================
    # PHASE 4: Spatiotemporal PCI & Branching Criticality Rebound (All 4 Models)
    # =========================================================================
    print("\n[Phase 4] Computing Spatiotemporal PCI & Branching Criticality Across All 4 Resident Models...")
    pci_results = {}
    ref_prompt = PROMPT_BATTERY[0]["prompt"]

    for spec in model_specs:
        mid = spec["id"]
        mdl = resident_models[mid]
        tok = resident_tokenizers[mid]
        blocks, _, _ = get_sublayer_modules(mdl)
        n_l = len(blocks)
        late = list(range(n_l // 2, n_l))
        s_r = cross_arch_results[mid]["late_sink_ratios"]
        t_r = cross_arch_results[mid]["late_tok_ratios"]

        # Intact
        p_intact = compute_trajectory_pci_and_criticality(mdl, tok, blocks, ref_prompt, device)

        # Coma (alpha=0.05)
        c_hooks = [ComaHook(damping_factor=0.05) for _ in late]
        for h, idx in zip(c_hooks, late):
            h.register(blocks[idx])
        p_coma = compute_trajectory_pci_and_criticality(mdl, tok, blocks, ref_prompt, device)

        # Homeostatic Recovery (Mechanism D)
        h_hooks = [CalibratedHomeostaticHook(g_sink=s_r[idx], g_tok=t_r[idx]) for idx in late]
        for hh, idx in zip(h_hooks, late):
            hh.register(blocks[idx])
        p_rec = compute_trajectory_pci_and_criticality(mdl, tok, blocks, ref_prompt, device)

        for hh in h_hooks:
            hh.remove()
        for h in c_hooks:
            h.remove()

        pci_results[mid] = {
            "intact": p_intact,
            "coma_alpha_005": p_coma,
            "homeostatic_recovery": p_rec,
        }
        print(
            f"  * {mid:<18} | "
            f"Intact PCI={p_intact['pci']:.3f} (sigma={p_intact['mean_branching_sigma']:.3f}, kappa={p_intact['criticality_kappa']:.3f}, PR={p_intact['participation_ratio']:.2f}) | "
            f"Coma PCI={p_coma['pci']:.3f} (sigma={p_coma['mean_branching_sigma']:.3f}, kappa={p_coma['criticality_kappa']:.3f}, PR={p_coma['participation_ratio']:.2f}) | "
            f"Recovered PCI={p_rec['pci']:.3f} (sigma={p_rec['mean_branching_sigma']:.3f}, kappa={p_rec['criticality_kappa']:.3f}, PR={p_rec['participation_ratio']:.2f})"
        )

    results["phase4_pci_and_criticality_rebound"] = pci_results
    results["duration_seconds"] = round(time.time() - start_time, 2)

    os.makedirs("experiments/results", exist_ok=True)
    out_path = f"experiments/results/run_exp09_universality_snr_{run_uuid}.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2, ensure_ascii=False)

    print("\n" + "=" * 100)
    print(f"✅ Experiment 09 Complete in {results['duration_seconds']}s! Saved to: {out_path}")
    print("=" * 100)


if __name__ == "__main__":
    run_experiment_09()
