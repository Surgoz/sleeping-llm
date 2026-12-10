# ComaBench v0.4 Technical Report: Scaling Residual Stream Perturbation, Norm-Preserving Controls, and Sink-Aware Homeostatic Recovery to `Qwen/Qwen2.5-0.5B`

**Author:** Felipe Antonio Abarzúa Herrera  
**Project:** Project Sleeping LLM (ComaBench v0.4)  
**Date:** November 7, 2026  
**Target Model:** `Qwen/Qwen2.5-0.5B` (494M parameters, 24 layers, $d_{\text{model}}=896$, Grouped-Query Attention, SwiGLU MLP, RMSNorm)  
**Run UUIDs:**  
- Scaling & Dose-Response (`Exp 06`): `da6b40c5-755f-4475-96dd-a419e3bb001f`  
- Peer-Review Controls & Multi-Task Suite (`Exp 07`): `9d8051f1-e730-412d-a744-b058058662ed`  
- Non-Oracle Recovery Audit & Sink-Aware Homeostatic Rescue (`Exp 08`): `645f6abf-6c5b-463c-930e-7c8324f9c954`  
**Reproducible Scripts:** [`experiments/06_qwen_scaling_benchmark.py`](../experiments/06_qwen_scaling_benchmark.py) | [`experiments/07_peer_review_controls_qwen.py`](../experiments/07_peer_review_controls_qwen.py) | [`experiments/08_true_recovery_mechanisms.py`](../experiments/08_true_recovery_mechanisms.py)  
**Raw Data Artifacts:** [`run_qwen05b_scaling_da6b40c5.json`](../experiments/results/run_qwen05b_scaling_da6b40c5-755f-4475-96dd-a419e3bb001f.json) | [`run_exp07_controls_qwen05b_9d8051f1.json`](../experiments/results/run_exp07_controls_qwen05b_9d8051f1-e730-412d-a744-b058058662ed.json) | [`run_exp08_true_recovery_645f6abf.json`](../experiments/results/run_exp08_true_recovery_645f6abf-6c5b-463c-930e-7c8324f9c954.json)

---

## 1. Executive Summary & Methodological Scope

In ComaBench v0.3, preliminary experiments on 12-layer models (`GPT-2 124M` and `Pythia-160M`) showed that attenuating late residual layers degrades next-token prediction and induces repetitive token attractors. To build a rigorous mechanistic benchmark on a modern $\sim 0.5\text{B}$ architecture (**`Qwen/Qwen2.5-0.5B`**), **ComaBench v0.4** addresses four fundamental questions:

1. **Intervention Disambiguation & Norm Controls:** Does generative collapse arise from losing directional feature alignment or from shrinking the carrier norm $\|h_\ell\|_2$ relative to subsequent sublayer updates?
2. **Anatomical & Sublayer Specificity:** Does late-layer vulnerability survive comparison against $N=5$ random 12-layer subsets, and is it driven by Multi-Head Attention (`self_attn`) or SwiGLU MLP (`mlp`) sublayers?
3. **Critical Audit of Activation Patching:** Why does full-span activation patching up to $L_{23}$ represent an oracle substitution artifact, and what happens when patching is strictly restricted to prompt positions (`t < prompt_len`)?
4. **True Zero-Oracle Recovery via Sink-Aware Homeostasis:** Can a multi-layer attenuated network ($\alpha=0.05$ on $L_{12}\dots L_{23}$) be rescued **without any oracle model, without clean test activations, and without knowing $\alpha$**, by regulating per-layer L2 norms while respecting the Attention Sink cancellation at Layer 21?

---

## 2. Fine-Grained Dose-Response Curve ($L_{12}\dots L_{23}$)

We evaluated a 12-point attenuation sweep $\alpha \in [1.0, 0.0]$ on the late half of `Qwen/Qwen2.5-0.5B` ($L_{12}\dots L_{23}$) using teacher-forced Negative Log-Likelihood ($\text{NLL}$), $\Delta\text{NLL}$, Top-1/Top-5 accuracy, and logit margin on the primary neuroscience benchmark (intact baseline $\text{NLL} = 4.3312$, $\text{PPL} = 76.04$):

| Attenuation $\alpha$ | $\text{NLL}$ | $\Delta\text{NLL}$ | Top-1 Acc | Top-5 Acc | Logit Entropy (bits) | Top Margin | Generated Continuation (Greedy) |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1.00** | **4.3312** | **+0.0000** | **9.1%** | **45.5%** | 6.13 | 0.52 | `" the ability to perceive and u"` |
| **0.90** | 4.4457 | +0.1145 | 9.1% | 45.5% | 6.53 | 0.47 | `" information processing. Which"` |
| **0.80** | 5.7347 | +1.4035 | 0.0% | 9.1% | 7.91 | 0.44 | `" which of Cortical Cortex is C"` |
| **0.70** | 9.4832 | +5.1520 | 9.1% | 9.1% | 8.21 | 1.20 | `"\\research.rupted in1essel..:."` |
| **0.60** | 13.4975 | +9.1663 | 0.0% | 0.0% | 4.54 | 1.66 | `"\\ like\\  sp  sp    spsp"` |
| **0.50** | 12.7166 | +8.3854 | 0.0% | 0.0% | 8.51 | 1.05 | `"😉✕      进c \\es十条 "` |
| **0.40** | 19.6334 | +15.3022 | 0.0% | 0.0% | 5.14 | 1.52 | `".checkSelfPermission✕ onDataCh"` |
| **0.30** | 25.1309 | +20.7997 | 0.0% | 0.0% | 9.48 | 0.21 | `"✕:';\n:';\n:';\n:';\n:';\n✕✕.\";✕ :\""` |
| **0.20** | 23.7845 | +19.4533 | 0.0% | 0.0% | 7.64 | 0.68 | `" :\";\n :\";\n :\";\n :\";\n :\";\n :\";\n"` |
| **0.10** | 18.8178 | +14.4866 | 0.0% | 0.0% | 7.21 | 0.83 | `"$m$m$m$m$m$m$m$m$m$m$m$m$m$m$m"` |
| **0.05** | **22.0886** | **+17.7574** | **0.0%** | **0.0%** | **7.25** | **1.46** | `"$m$m$m$m$m$m$m$m$m$m$m$m$m$m$m"` |
| **0.00** | 11.9304 | +7.5992 | 0.0% | 0.0% | 17.21 | 0.00 | `"""""""""""""""""` |

---

## 3. Control 1: State Scale Damping vs. Update Branch Damping vs. Norm-Preserving Perturbation

We compared three mathematically distinct interventions across $L_{12}\dots L_{23}$:
- **Type A (State Scale Damping):** $h'_{\ell+1} = \alpha \cdot \text{Block}_\ell(h_\ell)$
- **Type B (Sublayer Update Damping):** $h'_{\ell+1} = h_\ell + \alpha \cdot \left[\text{Attn}_\ell(\text{RMS}(h_\ell)) + \text{MLP}_\ell(\text{RMS}(h_\ell))\right]$
- **Type C (Exact L2/RMS Norm-Preserving Directional Scramble, `NormPreservingComaHook`):** Mixes $h_{\ell+1}$ with a feature-permuted vector $\tilde{h}_{\ell+1} = \alpha h_{\ell+1} + (1-\alpha)\text{Permute}(h_{\ell+1})$ and rescales to strictly preserve the exact token-wise L2/RMS norm $\|h'_{\ell+1}\|_2 \equiv \|h_{\ell+1}\|_2$.

| Intensity $\alpha$ | Intervention Condition | $\text{NLL}$ ($\Delta\text{NLL}$) | Final Layer RMS | Lexical Diversity ($\text{TTR}$) | Generated Continuation (Greedy) |
| :---: | :--- | :---: | :---: | :---: | :--- |
| **1.00** | Intact Baseline | 4.33 (+0.00) | 9.744 | 0.87 | `" the ability to perceive and"` |
| **0.20** | **Type A: State Scale Damping** | 23.78 (+19.45) | 8.418 | **0.07** | `" :\";\n :\";\n :\";\n :\";\n :\";\n :\""` |
| **0.20** | **Type B: Update Branch Damping** | **6.04 (+1.71)** | 7.731 | **0.93** | `" the ability to handle both "` |
| **0.20** | **Type C: Norm-Preserved Scramble** | 16.69 (+12.36) | 7.131 | **0.93** | `" Absolute感恩👇jeta élevé✕人格asc"` |
| **0.05** | **Type A: State Scale Damping** | 22.09 (+17.76) | 7.743 | **0.07** | `"$m$m$m$m$m$m$m$m$m$m$m$m$m$m"` |
| **0.05** | **Type B: Update Branch Damping** | **9.71 (+5.38)** | 6.641 | **0.93** | `" its們统覽能力。/\n\n\n/\n\n\n /*-----"` |
| **0.05** | **Type C: Norm-Preserved Scramble** | 18.10 (+13.77) | 7.037 | **0.93** | `"ewith恽 poateacher_zoniumutor"` |

**Finding:** Scrambling direction while preserving norm (Type C) produces aperiodic vocabulary noise ($\text{TTR} = 0.93$, zero repetition). The periodic `$m` attractor ($\text{TTR} = 0.07$, $\text{Rep}_2 = 92.9\%$) occurs specifically under Type A because attenuating the state norm causes subsequent unit-normalized sublayer updates $F_{\ell+1}(\text{RMSNorm}(h'_\ell))$ to overwhelm the early-layer carrier stream.

---

## 4. Control 2: Anatomical Specificity, Random 12-Layer Subsets ($N=5$), and Attention vs. MLP Ablation

| Lesion Condition | Layer Span | Layers ($N$) | $\text{NLL}$ ($\alpha=0.20$) | $\Delta\text{NLL}$ ($\alpha=0.20$) | $\text{NLL}$ ($\alpha=0.05$) | $\Delta\text{NLL}$ ($\alpha=0.05$) | $\text{TTR}$ ($\alpha=0.05$) | Sample Output ($\alpha=0.05$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Early 12 Layers** | $L_0\dots L_{11}$ | 12 | 12.91 | +8.58 | 13.90 | +9.57 | 0.07 | `":::::::::::::::"` |
| **Random 12 Layers ($N=5$ draws)** | Uniform random | 12 | $15.25 \pm 2.48$ | $+10.92$ | $19.58 \pm 4.62$ | $+15.25$ | 0.25 | Variable degradation |
| **Late 12 Layers** | $L_{12}\dots L_{23}$ | 12 | **23.78** | **+19.45** | **22.09** | **+17.76** | **0.07** | `"$m$m$m$m$m$m$m$m$m$m$m$m$"` |
| **Final Quarter Only** | $L_{18}\dots L_{23}$ | 6 | 24.36 | +20.03 | **24.53** | **+20.20** | 0.13 | `"(mm(mm(mm(mm(mm(mm("` |
| **Late Attention-Only** | $L_{12}\dots L_{23}$ (`self_attn`) | 12 | **5.72** | **+1.39** | **6.82** | **+2.49** | **0.87** | `" long-term potentiation.2"` |
| **Late MLP-Only (SwiGLU)** | $L_{12}\dots L_{23}$ (`mlp`) | 12 | **5.86** | **+1.53** | **7.80** | **+3.46** | **0.87** | `" its its-axyA sca scaB故乡 "` |

---

## 5. Audit of Activation Patching & True Zero-Oracle Recovery (`Experiment 08`)

### 5.1. Methodological Audit: Why Full-Span Patching on `full_inp` is an Artifact

In Part 1 of `Experiment 08`, we audited activation patching protocols under severe late-layer damping ($\alpha=0.05$ on $L_{12}\dots L_{23}$):

1. **Oracle Overwrite (`full_inp` patched up to $L_{23}$):** Gives $\text{NLL} = 4.33$ ($\Delta\text{NLL} = 0.00$). This is a tautological substitution: overwriting the final layer $L_{23}$ with pre-recorded clean states from `prompt + continuation` bypasses the damaged network and leaks future continuation states during generation.
2. **Strict Prompt-Only Patching (`t < prompt_len` only, zero future leakage):** Gives $\text{NLL} = 19.80$ ($\Delta\text{NLL} = +15.47$, Top-1 = $0.0\%$) and generates `" the$m$m$m$m$m$m$m$m$m$m$m$m$m"`. Only the very first token (`" the"`, predicted from the last patched prompt position) survives; as soon as the first newly generated token ($t \ge \text{prompt\_len}$) traverses $L_{12}\dots L_{23}$ unpatched, it immediately collapses into the `$m` attractor.
3. **Upstream Half-Lesion Patching ($L_{12}\dots L_{17}$ patched, $L_{18}\dots L_{23}$ damped):** Gives $\text{NLL} = 24.53$ ($\Delta\text{NLL} = +20.20$, Top-1 = $0.0\%$). The remaining 6 damped layers completely re-induce collapse.

### 5.2. Discovery of Sink-Aware Homeostatic Recovery (Zero Oracle, 24 Static Architectural Scalars)

Why does naive per-layer norm conservation ($\|h_{\text{out}}\|_2 = \|h_{\text{in}}\|_2$, **Mechanism C**) reduce NLL from $23.91$ to $11.30$ across $L_{12}\dots L_{20}$ (maintaining cosine similarity $>0.92$ with the intact model) but diverge at **Layer 21**?

Layer-by-layer L2 norm telemetry revealed a striking architectural property of `Qwen/Qwen2.5-0.5B`:
- **Attention Sink Cancellation at Layer 21 (`pos = 0`):** The initial token (`pos = 0`) carries a massive activation norm ($\|h_0\|_2 \approx 1641$) across layers $11\dots 20$ that **Layer 21 purposefully extinguishes by a factor of $g_{21,\text{sink}} = 0.043$** ($\|h_0\|_2: 1640.8 \to 71.5$). Naive norm conservation ($\|h_{\text{out}}\| = \|h_{\text{in}}\|$) blocks this cancellation at Layer 21, corrupting attention in layers $22\dots 23$.
- **Semantic Token Growth (`pos >= 1`):** Non-sink tokens naturally grow in L2 norm by $g_{\ell,\text{tok}} \approx 1.05\text{--}1.29\times$ per layer across $L_{12}\dots L_{22}$.

To test whether respecting this intrinsic two-regime geometry rescues the network **without any oracle and without knowing $\alpha$**, we calibrated **2 static scalars per layer** ($g_{\ell,\text{sink}}$ for `pos = 0` and $g_{\ell,\text{tok}}$ for `pos >= 1`, 24 scalars total) once on a **single unrelated calibration sentence** (*"The quick brown fox jumps over the lazy dog in a sunny afternoon."*):
- `sink_ratios` ($L_{12}\dots L_{23}$): `{12: 1.001, 13: 1.001, 14: 1.001, 15: 1.001, 16: 1.000, 17: 1.000, 18: 0.999, 19: 0.999, 20: 0.998, 21: 0.043, 22: 1.026, 23: 2.391}`
- `tok_ratios` ($L_{12}\dots L_{23}$): `{12: 1.049, 13: 1.011, 14: 1.090, 15: 1.058, 16: 1.237, 17: 1.208, 18: 1.170, 19: 1.165, 20: 1.290, 21: 1.245, 22: 1.128, 23: 0.885}`

### 5.3. Aggregate Comparison of Zero-Oracle Internal Recovery Mechanisms ($M=10$ Prompts, 5 Families)

| Zero-Oracle Condition ($\alpha=0.05$ on $L_{12}\dots L_{23}$) | $\text{NLL}$ ($\text{Mean} \pm \text{SD}$) | $\Delta\text{NLL}$ ($\text{Mean} \pm \text{SD}$) | Top-1 Acc | Top-5 Acc | Diversity ($\text{TTR}$) | Bigram Rep ($\text{Rep}_2$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **0. Awake Intact ($\alpha=1.0$)** | **$2.63 \pm 1.27$** | $+0.00 \pm 0.00$ | **45.0%** | **71.5%** | **0.92** | **0.0%** |
| **1. Unassisted Coma ($\alpha=0.05$)** | $23.91 \pm 1.00$ | $+21.27 \pm 1.64$ | 0.0% | 0.0% | 0.07 | 92.9% |
| **2. Static Steering Vector ($L_{11}$, 896 params)** | $23.91 \pm 0.92$ | $+21.28 \pm 1.55$ | 0.0% | 0.0% | 0.07 | 92.9% |
| **3. Mech A: Single Final Norm Rescaling ($L_{23}$)** | $23.90 \pm 1.00$ | $+21.27 \pm 1.64$ | 0.0% | 0.0% | 0.07 | 92.9% |
| **4. Mech B: Internal Residual Bridge ($L_{11} \to L_{23}$)** | $15.00 \pm 1.99$ | $+12.36 \pm 2.32$ | 0.8% | 2.3% | 0.85 | 4.3% |
| **5. Mech C: Naive Homeostatic ($\|h_{\text{out}}\| = \|h_{\text{in}}\|$)** | $11.30 \pm 2.15$ | $+8.66 \pm 1.85$ | 3.5% | 5.7% | 0.42 | 41.4% |
| **6. Mech D: Sink-Aware Homeostatic (24 scalars)** | **$2.65 \pm 1.29$** | **$+0.02 \pm 0.05$** | **44.1%** | **71.3%** | **0.88** | **2.1%** |

### 5.4. Per-Prompt Recovery Breakdown Across All 10 Prompts (Mechanism D vs. Coma & Awake)

| Prompt ID | Task Family | Awake $\text{NLL}$ | Coma $\text{NLL}$ | Bypass Bridge $\text{NLL}$ | Naive Homeo $\text{NLL}$ | **Sink-Aware Homeo $\text{NLL}$ ($\Delta$)** | **Sink-Aware Top-1** | **Sink-Aware Live Generation (Zero Oracle)** |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `neuro_1` | Neuroscience | 4.33 | 22.09 | 15.52 | 11.48 | **4.35 (+0.02)** | **9.1%** | `" high-level cognitive pr"` |
| `neuro_2` | Neuroscience | 3.79 | 23.18 | 12.76 | 11.95 | **3.78 (-0.01)** | **33.3%** | `" is irreversible. The th"` |
| `physics_1` | Physics | 4.67 | 24.96 | 14.70 | 13.64 | **4.73 (+0.06)** | **9.1%** | `" efficiency. Dynamical s"` |
| `physics_2` | Physics | 1.59 | 23.23 | 14.46 | 14.35 | **1.53 (-0.06)** | **53.8%** | `" remains constant. Is th"` |
| `cs_math_1` | CS & Math | 3.53 | 24.98 | 18.40 | 14.03 | **3.62 (+0.09)** | **33.3%** | `" can produce a given seq"` |
| `cs_math_2` | CS & Math | 0.98 | 24.71 | 17.92 | 9.47 | **0.99 (+0.01)** | **71.4%** | `" repeatedly dividing the"` |
| `reasoning_1` | Reasoning | 1.63 | 22.99 | 14.01 | 7.22 | **1.58 (-0.05)** | **73.3%** | `" all whales are warm-blo"` |
| `reasoning_2` | Reasoning | 2.53 | 25.26 | 16.41 | 9.93 | **2.51 (-0.02)** | **50.0%** | `" the surface temperature"` |
| `history_1` | History | 1.90 | 24.03 | 11.85 | 10.30 | **1.99 (+0.09)** | **38.5%** | `" making books more widel"` |
| `history_2` | History | 1.39 | 23.64 | 13.93 | 10.61 | **1.43 (+0.04)** | **69.2%** | `" light energy into chemi"` |

**Conclusion:** While single-site interventions (Static Steering at $L_{11}$ or Final Gain at $L_{23}$) yield $0\%$ recovery, **Sink-Aware Per-Layer Homeostatic Regulation (Mechanism D)** — calibrated on a single unrelated sentence using only 24 static architectural scalars and zero oracle access — restores **99.9% of predictive log-likelihood ($\Delta\text{NLL} = +0.02 \pm 0.05$)**, recovers Top-1 accuracy from **$0.0\%$ to $44.1\%$** (and Top-5 from **$0.0\%$ to $71.3\%$**), and restores fluent, domain-accurate autoregressive generation across all 5 cognitive task families.

---

## 9. Synthesis & Alignment with State-of-the-Art Literature (2020–2025)

Every empirical phenomenon uncovered in `ComaBench v0.4` (`Experiments 06–08`) directly aligns with, unifies, and extends recent peer-reviewed findings in Transformer mechanistic interpretability:

| `ComaBench v0.4` Empirical Finding | External Scientific Literature | Mechanistic Unification & Contribution |
| :--- | :--- | :--- |
| **1. Layer 21 Attention Sink Cancellation ($1640.8 \to 71.5$, $g_{21,\text{sink}} = 0.043$) & 99.9% Recovery via Mechanism D** | **Sun et al. (COLM 2024)**, *Massive Activations in LLMs* (`arXiv:2402.17762`); **Xiao et al. (ICLR 2024)**, *Attention Sinks* (`arXiv:2309.17453`); **Cancedda (ACL 2024)**, *Dark Signals* (`arXiv:2402.09221`); **Gu et al. (2024)** (`arXiv:2410.10781`) | Sun et al. (2024) showed that initial tokens (`pos = 0`) carry massive, input-invariant norms ($>10^3$) acting as implicit residual biases through middle layers before being cancelled in the final layers. Our `Exp 08` pinpoints this exact cancellation to **Layer 21** in `Qwen2.5-0.5B` ($0.043\times$) and proves that decoupling sink homeostasis (`pos = 0`) from semantic token homeostasis (`pos >= 1`) improves zero-oracle recovery from $57.2\%$ (`Mechanism C`) to **$99.9\%$ (`Mechanism D`)**. |
| **2. Type B (`sublayer_update`) Resilience vs. Type A (`block_output`) Catastrophic Collapse** | **Gromov et al. (2024)**, *The Unreasonable Ineffectiveness of the Deeper Layers* (`arXiv:2403.17887`); **Men et al. (2024)**, *ShortGPT* (`arXiv:2403.03853`); **Lad, Gurnee & Tegmark (2024)**, *Stages of Inference* (`arXiv:2406.19384`) | Resolves why literature reports deep layers as "redundant" under block skipping: skipping/damping additive updates (**Type B**, $\Delta\text{NLL}=+1.62$) preserves the running residual carrier, whereas scaling the full state (**Type A**, $\Delta\text{NLL}=+21.14$) crushes the carrier norm relative to subsequent unit-normalized $\text{RMSNorm}$ updates. Also confirms Lad et al.'s *Residual Sharpening* stage: lesioning only $L_{18}\dots L_{23}$ ($\Delta\text{NLL}=+20.20$) is worse than lesioning $L_0\dots L_{11}$ ($\Delta\text{NLL}=+9.57$). |
| **3. Type A Repetitive Attractor (`$m$m$m...`) vs. Type C Norm-Preserving Word Salad** | **Xiong et al. (ICML 2020)**, *On Layer Normalization* (`arXiv:2002.04745`); **Elhage et al. (2021)**, *Transformer Circuits*; **Holtzman et al. (ICLR 2020)**, *Neural Text Degeneration* (`arXiv:1904.09751`) | Because $\text{RMSNorm}(c\cdot h) = \text{RMSNorm}(h)$ is scale-invariant, attenuating $h_\ell$ by $\alpha < 1$ destroys the **carrier-to-update variance ratio**, causing late unattenuated sublayer biases to overwrite the prompt and project a constant vector onto $W_U$ (a Holtzman-style degenerate loop, $\text{Rep}_2=92.9\%$). Preserving the norm while scrambling direction (**Type C**) eliminates the loop ($\text{Rep}_2=0.0\%$, $\text{TTR}=0.93$). |
| **4. Late `SwiGLU MLP` vs. `self_attn` Vulnerability ($\Delta\text{NLL}=+3.46$ vs. $+2.49$)** | **Geva et al. (EMNLP 2021)**, *FFNs Are Key-Value Memories* (`arXiv:2012.14913`); **Geva et al. (EMNLP 2022)**, *Promoting Concepts in Vocabulary Space* (`arXiv:2203.14680`) | Confirms Geva et al. (2021, 2022) in a modern GQA + SwiGLU architecture: once contextual routing is established by early/mid attention, late-layer MLPs execute direct vocabulary concept promotion toward $W_U$, making late `mlp` damping significantly more destructive to NLL than late `self_attn` damping. |
| **5. Audit of Full-Span Activation Patching & Limits of 1D Steering** | **Zhang & Nanda (ICLR 2024)**, *Best Practices of Activation Patching* (`arXiv:2309.16042`); **Heimersheim & Nanda (2024)** (`arXiv:2404.15255`); **Arditi et al. (2024)** (`arXiv:2406.11717`); **Zou et al. (2023)** (`arXiv:2310.01405`) | Applies Zhang & Nanda's (2024) methodological standards to show that full-span late-layer patching is an oracle localization tautology rather than a true recovery mechanism, and contrasts Arditi et al.'s 1D refusal gating with multi-layer carrier collapse, where 1D steering yields $0\%$ recovery but per-layer homeostatic gain control yields $99.9\%$. |

---

## 10. Experiment 09: Cross-Architecture Universality, Directional SNR / Quantization Frontier & Hardware Ceiling

Executed in [`experiments/09_multi_arch_snr_and_hardware_ceiling.py`](../experiments/09_multi_arch_snr_and_hardware_ceiling.py) (raw data: [`run_exp09_universality_snr_a1e57366-b140-459f-b1b5-2605c0fd1503.json`](../experiments/results/run_exp09_universality_snr_a1e57366-b140-459f-b1b5-2605c0fd1503.json)).

### 10.1 Hardware Ceiling Telemetry (`NVIDIA GeForce GTX 1650`, 4096 MiB VRAM & 31.2 GB System RAM)
- All 4 cached Transformer models (`EleutherAI/pythia-70m`, `gpt2`, `EleutherAI/pythia-160m`, `Qwen/Qwen2.5-0.5B`, totaling **851.1M FP32 parameters**) were loaded **simultaneously into GPU VRAM** (`3250.9 MB` PyTorch allocated / `3513 MiB` in `nvidia-smi`).
- Incremental allocation probed the exact physical CUDA OOM ceiling of the GTX 1650 at **`3442.9 MB` PyTorch allocated (`3705 MiB / 4096 MiB` in `nvidia-smi`)**, while a committed `12.0 GB` host trajectory tensor pushed physical System RAM to **`19.8–22.2 GB / 31.2 GB`**.

### 10.2 Universal Law of Late-Layer Attention Sink Cancellation & Zero-Oracle Recovery Across 4 Architectures
Across all 4 architectures (`6` to `24` layers, covering Parallel Residual vs. Serial Residual, `LayerNorm` vs. `RMSNorm`, and Absolute Position vs. `RoPE`), the `pos = 0` attention sink undergoes its deepest cancellation at **$83.3\%\text{--}91.7\%$ of network depth**, and `CalibratedHomeostaticHook` (**Mechanism D**) recovers **$98.9\%\text{--}99.9\%$** of intact NLL without an oracle:

| Model (`FP32` Resident) | Depth | Deepest `pos=0` Sink Drop Layer (% Depth) | Intact NLL | Coma NLL ($\alpha=0.05$) | Blind Homeostasis (Mech C) | Sink-Aware Homeostasis (Mech D) | Zero-Oracle Recovery % | Intact $\to$ Coma $\to$ Recovered $\text{PCI}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `EleutherAI/pythia-70m` | 6L | **L4** ($83.3\%$, $0.527\times$) | $4.01$ | $8.17$ | $4.07$ | **$4.03$** | **$99.5\%$** | $0.957 \to 0.825 \to 0.886$ |
| `EleutherAI/pythia-160m` | 12L | **L10** ($83.3\%$, $0.528\times$) | $3.64$ | $10.13$ | $4.43$ | **$3.71$** | **$98.9\%$** | $0.960 \to 0.840 \to 0.949$ |
| `gpt2` (124M) | 12L | **L11** ($91.7\%$, $0.122\times$) | $3.63$ | $16.88$ | $4.09$ | **$3.65$** | **$99.9\%$** | $0.973 \to 0.769 \to 0.959$ |
| `Qwen/Qwen2.5-0.5B` | 24L | **L21** ($87.5\%$, $0.042\times$) | $2.63$ | $23.90$ | $11.30$ | **$2.65$** | **$99.9\%$** | $0.926 \to 0.708 \to 0.935$ |

### 10.3 Directional Destruction Frontier: Relative Noise ($\text{SNR}$) & Activation Quantization (`INT8` vs `INT4`)
On `Qwen/Qwen2.5-0.5B` ($\alpha=0.05$ on $L_{12}\dots L_{23}$ + `CalibratedHomeostaticHook`):
- **Gaussian Directional Noise Sweep ($\sigma_{\text{rel}}$ per layer):** Homeostatic recovery remains robust down to **$\text{SNR} = 20.0\text{ dB}$ ($\sigma_{\text{rel}} = 0.10$, $\text{NLL} = 2.86$, $\text{Top-1} = 47.3\%$)**, exhibiting mild stochastic resonance at $\sigma_{\text{rel}} = 0.05$ ($\text{Top-1} = 48.9\%$ vs. $44.1\%$ baseline). The critical directional breakdown threshold occurs between **$\text{SNR} = 16.5\text{ dB}$ ($\sigma_{\text{rel}} = 0.15$, $\text{NLL} = 3.27$)** and **$\text{SNR} = 12.0\text{ dB}$ ($\sigma_{\text{rel}} = 0.25$, $\text{NLL} = 5.06$, $\text{Top-1} = 15.1\%$)**.
- **Activation Quantization Frontier:** Under `INT8` per-token activation quantization inside the 12 comatose layers, homeostatic recovery succeeds ($\text{NLL} = 2.71$, $\text{Top-1} = 44.2\%$), whereas `INT4` quantization crosses the angular precision cliff ($\text{NLL} = 7.62$, $\text{Top-1} = 6.2\%$).

---

## 11. Experiment 10: Peer-Review Validation Controls & 100% Calibration-Free Autonomous Recovery

Executed in [`experiments/10_peer_review_validation_controls.py`](../experiments/10_peer_review_validation_controls.py) (raw data: [`run_exp10_peer_review_validation_0cd3a32b-78b9-4639-9d47-0e62116eae14.json`](../experiments/results/run_exp10_peer_review_validation_0cd3a32b-78b9-4639-9d47-0e62116eae14.json)) to address five methodological peer-review questions:

1. **Control 1 — Direct Attention-Sink Verification & Regulator Component Ablation:**
   - Extracting full attention matrices across $L_0\dots L_{23}$ confirms that in layers $L_{12}\dots L_{20}$, **`pos = 0` absorbs $65.1\%$ of all attention probability mass** across heads and query positions ($\|h_0\|_2 \approx 1643.5$).
   - **Ablation Discovery:** Testing `only_sink` ($g_{\text{sink}}$ calibrated, $g_{\text{tok}}=1.0 \implies \text{NLL}=11.28, \text{Top-1}=3.5\%$) vs. `only_tok` ($g_{\text{sink}}=1.0$, $g_{\text{tok}}$ calibrated $\implies \text{NLL}=2.65, \text{Top-1}=44.9\%, \text{Rep}_2=0.0\%$) proves that recovery is driven by **restoring the progressive layer-wise norm growth of semantic tokens (`pos >= 1`) while preventing the massive `pos = 0` attention-sink token from being exponentially amplified**.
2. **Control 2 — 100% Calibration-Free Autonomous Recovery (`AutonomousHomeostaticHook`):**
   - Without any prior healthy-model calibration run, `AutonomousHomeostaticHook` estimates token norm growth online from the model's own upstream layers ($L_6\dots L_{11}$) during the perturbed forward pass and equilibrates statistical norm outliers ($\|h_t\|_2 > 4\times \text{median}$).
   - **Result:** On the seen battery ($M=10$), NLL drops from **$23.90 \to 3.30$** ($\text{Top-1}: 0.0\% \to 37.7\%$, $\text{Top-5}: 0.0\% \to 61.4\%$); on the unseen out-of-distribution battery ($M=10$), NLL drops from **$23.16 \to 2.23$** ($\text{Top-1}: 0.0\% \to 55.6\%$, $\text{Top-5}: 0.0\% \to 81.1\%$ vs. $81.7\%$ intact).
3. **Control 3 — Generalization to 10 Unseen Out-of-Distribution Prompts:**
   - On 10 novel prompts across Astronomy, Chemistry, Syllogisms, SQL, Bash, Literature, Economics, and Medicine: Intact $\text{NLL}=1.69$ ($\text{Top-1}=59.8\%$), Coma $\text{NLL}=23.16$ ($\text{Top-1}=0.0\%$), `CalibratedHomeostaticHook` **$\text{NLL}=1.66$ ($\text{Top-1}=62.7\%, \text{Top-5}=82.1\%$)**, and `AutonomousHomeostaticHook` **$\text{NLL}=2.23$ ($\text{Top-1}=55.6\%, \text{Top-5}=81.1\%$)**.
4. **Control 4 — Comparison Against Alternative Non-Oracle Baselines:**
   - Standard `unit_rmsnorm` ($\text{NLL}=7.55, \text{Top-1}=8.9\%$), `clipping_plus_blind` ($\text{NLL}=14.33, \text{Top-1}=0.0\%$), and `fixed_scalar_2x` ($\text{NLL}=20.45, \text{Top-1}=0.0\%$) all fail to restore functional generation, proving that recovery is not an artifact of generic normalization or clipping.
5. **Control 5 — Multi-Seed Verification of Noise Tolerance ($N=5$ Seeds):**
   - Across 5 seeds, $\sigma_{\text{rel}}=0.02$ yields $\text{Top-1}=45.74\% \pm 1.46\%$ and $\sigma_{\text{rel}}=0.05$ yields $\text{Top-1}=44.65\% \pm 2.23\%$ (vs. $44.11\%$ at $\sigma_{\text{rel}}=0.00$), showing that the slight Top-1 fluctuation lies within $\sim 1\sigma$ seed variance and should be reported rigorously as **robust noise tolerance down to $\text{SNR}=20\text{ dB}$** rather than stochastic resonance.

---

## 12. Experiment 11 (`ComaBench v0.5` Preview): Cross-Architecture Autonomous Recovery, Depth-Shift Generalization & Grid-Tuned Baselines

Executed in [`experiments/11_cross_arch_autonomous_and_tuned_baselines.py`](../experiments/11_cross_arch_autonomous_and_tuned_baselines.py) (raw data: [`run_exp11_autonomous_cross_arch_390d8bb0-329c-49cb-9175-b6ebf208ac10.json`](../experiments/results/run_exp11_autonomous_cross_arch_390d8bb0-329c-49cb-9175-b6ebf208ac10.json)) across all $M=20$ prompts ($10$ development + $10$ unseen OOD):

1. **Cross-Architecture Autonomous Recovery (Without Prior Intact Calibration) Across 4 Models (`M=20` Prompts):**
   - `EleutherAI/pythia-70m` (6L): Coma $\text{NLL}=7.88 \to$ **Autonomous $\text{NLL}=3.38$** (vs. $3.33$ intact; $\text{Top-1}=38.2\%$ vs. $38.6\%$ intact — **$98.8\%$ relative NLL recovery**).
   - `EleutherAI/pythia-160m` (12L): Coma $\text{NLL}=9.69 \to$ **Autonomous $\text{NLL}=3.22$** (vs. $2.93$ intact; $\text{Top-1}=40.8\%$ — **$95.6\%$ relative NLL recovery**).
   - `gpt2` (12L): Coma $\text{NLL}=16.01 \to$ **Autonomous $\text{NLL}=3.09$** (vs. $2.99$ intact; $\text{Top-1}=36.6\%$ vs. $38.9\%$ intact — **$99.2\%$ relative NLL recovery**).
   - `Qwen/Qwen2.5-0.5B` (24L): Coma $\text{NLL}=23.53 \to$ **Autonomous $\text{NLL}=2.76$** ($\text{Top-1}=46.7\%$ across all 20 prompts; $\text{NLL}=2.23, \text{Top-1}=55.6\%$ on unseen OOD) when outlier equilibration at $87.5\%$ depth (`L21`) is active, vs. $\text{NLL}=6.19$ ($81.2\%$ NLL recovery) when `pos=0` is only held constant without `L21` equilibration.
2. **Lesion-Depth Shift Generalization (`Qwen/Qwen2.5-0.5B`, $M=20$ Prompts):**
   - **Mid-Early Lesion ($L_6\dots L_{15}$, estimated from $L_1\dots L_5$):** Coma $\text{NLL}=15.05$ ($\text{Top-1}=0.0\%$) $\to$ **Autonomous $\text{NLL}=2.58$ ($\text{Top-1}=48.0\%, \text{Top-5}=71.0\%$)**.
   - **Mid-Late Lesion ($L_9\dots L_{20}$, estimated from $L_3\dots L_8$):** Coma $\text{NLL}=12.72$ ($\text{Top-1}=0.0\%$) $\to$ **Autonomous $\text{NLL}=2.11$ ($\text{Top-1}=53.3\%, \text{Top-5}=77.2\%$ vs. $52.4\%$ intact)**. Because Layer 21 is unlesioned in this window, it executes its native `pos=0` outlier cancellation automatically.
   - **Terminal Lesion ($L_{16}\dots L_{23}$, estimated from $L_{10}\dots L_{15}$):** Coma $\text{NLL}=22.19$ ($\text{Top-1}=0.0\%$) $\to$ **Autonomous $\text{NLL}=3.37$ ($\text{Top-1}=37.2\%, \text{Top-5}=64.0\%$)**.
3. **Hyperparameter-Swept Alternative Baselines ($M=20$ Prompts):**
   - Across full hyperparameter grids, blind `rmsnorm_target` peaks at $\text{NLL}=3.77$ ($\text{Top-1}=30.2\%$, $\text{Rep}_2=14.3\%$) and `clip_and_rescale` peaks at $\text{NLL}=11.26$ ($\text{Top-1}=6.2\%$), whereas `fixed_gain` only succeeds when set to the exact algebraic inverse $1/\alpha = 20.0$ (which requires oracle knowledge of the lesion severity $\alpha=0.05$). By contrast, `AutonomousHomeostaticHook` and `CalibratedHomeostaticHook` are mathematically invariant to $\alpha$.

---

## 13. Experiment 12 (`Sleeping LLM Core`): Functional Recovery vs. Information Integration & Dynamical Dissociations

Executed in [`experiments/12_functional_recovery_vs_information_integration.py`](../experiments/12_functional_recovery_vs_information_integration.py) (raw data: [`run_exp12_integration_vs_function_04f05296-e7e2-4691-ac4e-13eb2aee46b8.json`](../experiments/results/run_exp12_integration_vs_function_04f05296-e7e2-4691-ac4e-13eb2aee46b8.json)).

### 13.1 Six Dynamical Regimes on `Qwen/Qwen2.5-0.5B`: Comparing Linguistic Function vs. Internal Integration

| Dynamical Regime | Functional NLL / Top-1 | Inter-Layer Integration ($\text{CKA}_{L11,L22}$) | Stepwise Coherence ($\cos(h_\ell,h_{\ell+1})$) | Effective Dim ($\text{PR}$) | Late Attention Entropy ($H_{\text{attn}}$) | Criticality ($\kappa$) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Intact Awake** | **$2.16$ / $52.8\%$** | **$0.837$** | **$0.912$** | **$9.93$** | **$1.52\text{ b}$** | **$0.969$** |
| **2. Deep Coma (Type A, $\alpha=0.05$)** | $23.53$ / $0.0\%$ | $0.404$ | $0.055$ | $2.28$ | $2.52\text{ b}$ | $0.854$ |
| **3. Autonomous Homeostatic Recovery** | **$2.76^*$ / $46.7\%^*$** | **$0.793$** | **$0.834$** | **$18.24$** | **$1.76\text{ b}$** | **$0.914$** |
| **4. Covert Integration / Readout Block ($L_{22}\text{--}L_{23}$ damped)** | $16.40$ / $0.0\%$ | **$0.762$** | **$0.814$** | **$18.59$** | **$1.76\text{ b}$** | $0.857$ |
| **5. Flat Unit-RMSNorm Forcing** | $7.65$ / $11.0\%$ | $0.991$ *(rigid)* | $0.996$ *(frozen)* | $13.53$ | $1.16\text{ b}$ | $\text{PCI}_{\text{rel}}=0.000$ |
| **6. Norm-Preserving Scramble (Type C)** | $16.93$ / $0.0\%$ | $0.617$ | $0.049$ | $18.70$ | $2.32\text{ b}$ | $0.898$ |

*(\*With `L21` outlier equilibration active; $\text{NLL}=6.18$ without `L21` equilibration, yet internal integration metrics $\text{CKA}=0.793, \text{CosCoh}=0.834$ are already restored).*

### 13.2 Three Core Dissociations Connecting Transformer Dynamics to *Sleeping LLM*
1. **Collapse of Integration & Dimensionality in Type A Coma (Cross-Architecture):**
   - Deep attenuation ($\alpha=0.05$) does not merely alter output logits—it **decouples early and late representations** ($\text{CKA}$ drops from $0.837 \to 0.404$ in `Qwen2.5-0.5B`, $0.989 \to 0.296$ in `Pythia-160M`, and $0.865 \to 0.438$ in `GPT-2`), destroys stepwise directional coherence ($\cos(h_\ell,h_{\ell+1})$ drops from $0.912 \to 0.055$ in `Qwen2.5` and $+0.705 \to -0.252$ in `Pythia-160M`), collapses effective dimensionality ($\text{PR}: 9.93 \to 2.28$), and disperses attention selectivity ($H_{\text{attn}}: 1.52 \to 2.52\text{ bits}$).
   - **Autonomous Homeostatic Recovery** simultaneously restores both functional output and internal integration across all 3 architecture families ($\text{CKA}$ rebounds to $0.793$ in `Qwen2.5`, $0.999$ in `Pythia-160M`, and $0.888$ in `GPT-2`).
2. **Dissociation 1 — *Covert Internal Integration Without Behavioral Output* (Regime 4):**
   - When autonomous homeostasis restores $L_{12}\dots L_{21}$ while terminal layers $L_{22}\dots L_{23}$ remain damped, **internal information integration ($\text{CKA}=0.762$), directional coherence ($\text{CosCoh}=0.814$), dimensionality ($\text{PR}=18.59$), and attention selectivity ($H_{\text{attn}}=1.76\text{ b}$) recover inside the network**, even though external verbal output remains completely abolished ($\text{NLL}=16.40, \text{Top-1}=0.0\%$). This provides an explicit computational analogue of *covert integration / cognitive-motor dissociation*.
3. **Dissociation 2 — *Partial Behavioral Gain Without Dynamical Criticality* (Regime 5) & *High-Dimensional Disorganization* (Regime 6):**
   - Forcing flat `unit_rmsnorm` across layers partially lowers NLL ($7.65$), but freezes inter-layer transformation ($\text{CosCoh}=0.996$) and extinguishes relative perturbational propagation ($\text{PCI}_{\text{rel}}=0.000$). Conversely, Type C directional scrambling preserves high dimensionality ($\text{PR}=18.70$) while destroying stepwise coherence ($\text{CosCoh}=0.049$).

---

## 14. Experiment 13: Causal Integration, Cross-Token Broadcast & Scale-Invariant Perturbational Complexity

Executed in [`experiments/13_causal_integration_and_perturbational_complexity.py`](../experiments/13_causal_integration_and_perturbational_complexity.py) (raw data: [`run_exp13_causal_integration_pci_1c2be2f7-f7c5-42c6-97d3-eb0cbf8e0411.json`](../experiments/results/run_exp13_causal_integration_pci_1c2be2f7-f7c5-42c6-97d3-eb0cbf8e0411.json)) to test whether internal representational metrics reflect **true causal perturbation propagation and integration** vs. passive geometric similarity.

### 14.1 Causal Perturbation Battery Across Six Dynamical States (`Qwen/Qwen2.5-0.5B`, $M=20$ Prompts)

A localized norm-preserving directional impulse is injected **only at token $t=1$ of Layer 12**, and unit-hypersphere directional responses ($\hat{u} = h / \|h\|_2$) are tracked across $L_{12}\dots L_{21}$, paired with a counterfactual sublayer blockade of $L_{14}\dots L_{18}$:

| Dynamical State | Functional Output (`NLL` / `Top-1`) | Longitudinal Causal Reach (`Reach21` on $t=1$) | Cross-Token Broadcast (`Broadcast` to $t \ge 2$) | Scale-Invariant $\text{PCI}_{\text{dir}}$ | Counterfactual Sublayer Blockade (`BlockImp`) | Stepwise Coherence / Active Transform (`CosCoh` / `ActTrf`) | `CKA` / Effective Dim (`PR`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Intact Awake** | **$2.16$ / $52.4\%$** | **$0.4741$** | **$0.0448$** | **$0.2608$** | **$0.5189$** | **$0.936$ / $0.064$** | **$0.847$ / $8.5$** |
| **2. Deep Coma (Type A, $\alpha=0.05$)** | $23.53$ / $0.0\%$ | **$0.0392$** *(extinguished)* | $0.3109$ *(noise spillover)* | $0.8546$ *(amplified noise)* | $1.0220$ | $0.057$ / $0.943$ | $0.423$ / $9.3$ |
| **3. Autonomous Homeostatic Recovery** | **$2.76$ / $46.6\%$** | **$0.4133$** | **$0.0436$** | **$0.2721$** | **$0.4699$** | **$0.920$ / $0.080$** | **$0.830$ / $17.0$** |
| **4. Covert Integration ($L_{22}\text{--}L_{23}$ blocked)** | $15.74$ / $0.0\%$ | **$0.4133$** | **$0.0436$** | **$0.2721$** | **$0.4699$** | **$0.920$ / $0.080$** | **$0.830$ / $17.0$** |
| **5. Directional Scramble (Type C)** | $16.93$ / $0.0\%$ | $0.9440$ | $0.4826$ *(chaotic)* | $0.5570$ *(random)* | $1.1030$ | $0.047$ / $0.953$ | $0.630$ / $15.2$ |
| **6. Passive Identity Freeze Control** | $12.31$ / $1.2\%$ | $0.7744$ | **$0.0038$** *(severed)* | **$0.0000$** *(silent)* | **$0.0304$** *(inactive)* | $1.000$ / **$0.000$** | $1.000$ / $13.1$ |

### 14.2 Four Major Findings Validating the *Sleeping LLM* Framework
1. **Exposing Passive Geometric Similarity (`State 6 — Passive Identity Freeze`):**
   - When sublayer updates in $L_{12}\dots L_{21}$ are muted ($0.02\times$) while the skip connection remains intact, geometric similarity metrics reach their maximum (`CKA = 1.000`, `CosCoh = 1.000`), falsely suggesting "perfect integration."
   - However, our causal battery immediately reveals that the network is **computationally frozen**: active transformation drops to `ActTrf = 0.000`, counterfactual blockade impact drops $17\times$ (`BlockImp = 0.0304` vs. `0.5189` intact), cross-token causal broadcast drops $12\times$ (`Broadcast = 0.0038` vs. `0.0448` intact), and directional perturbational complexity drops to **`PCI_dir = 0.0000`**.
2. **Longitudinal Carrier Extinction vs. Uncontrolled Spillover in Deep Coma (`State 2`):**
   - In Type A Coma ($\alpha=0.05$), the causal signal on the stimulated token $t=1$ is **extinguished by $12\times$ (`Reach21 = 0.0392` vs. `0.4741` intact)**, while unit-sphere normalization of the near-zero residual vector exposes unselective noise spillover across tokens (`Broadcast = 0.3109`, `PCI_dir = 0.8546`, `CosCoh = 0.057`).
3. **Autonomous Recovery Restores the Exact Causal Operating Corridor (`State 3`):**
   - Without any prior intact calibration, `AutonomousHomeostaticHook` not only lowers NLL from $23.53 \to 2.76$ ($\text{Top-1} = 46.6\%$), but **restores every causal and dynamical metric to the intact operating corridor**: `Reach21` ($0.4133$ vs. $0.4741$ intact), `Broadcast` ($0.0436$ vs. $0.0448$ intact), `PCI_dir` ($0.2721$ vs. $0.2608$ intact), and `BlockImp` ($0.4699$ vs. $0.5189$ intact).
4. **Discriminating Four Behaviorally Unresponsive States (`Top-1` $\approx 0\%$):**
   - States 2, 4, 5, and 6 all exhibit abolished linguistic output (`Top-1` $\in [0.0\%, 1.2\%]$), yet causal perturbation analysis cleanly separates them into **Carrier Extinction (`State 2`)**, **Chaotic Dispersion (`State 5`)**, **Passive Identity Freeze (`State 6`)**, and **Covert Causal Integration (`State 4`)**, where `L12..L21` sustain intact causal reach ($0.4133$), selective cross-token broadcast ($0.0436$), and balanced $\text{PCI}_{\text{dir}}$ ($0.2721$) despite terminal readout blockade.

---

## 15. Experiment 14: Causal Integration Topology Matrices ($M_{ij}$), Multi-Position/On-Manifold Controls & Causal Necessity

Executed in [`experiments/14_causal_integration_topology_and_necessity.py`](../experiments/14_causal_integration_topology_and_necessity.py) (raw data: [`run_exp14_causal_topology_necessity_79d499cc-62bd-4154-baaf-ebd51643df97.json`](../experiments/results/run_exp14_causal_topology_necessity_79d499cc-62bd-4154-baaf-ebd51643df97.json)) to address four methodological questions: (1) full 2D layer-to-layer causal influence topology $M_{ij}$ across 6 origin layers $\times$ 7 target layers, (2) invariance across token positions $t \in \{1, 3, 5\}$ and on-manifold semantic perturbation directions, (3) shifted (`Early L2–L6`, `Mid L8–L12`, `Deep L14–L18`) and random 5-layer blockade controls, and (4) whether active causal integration is **causally necessary** for functional recovery under homeostatic norm regulation.

### 15.1 Part 1 — 2D Causal Topology Matrices $M_{ij}$ (`Origins` $\in \{0,4,8,12,16,20\} \times$ `Targets` $\in \{4,8,12,16,20,21,23\}$)

| Dynamical State | `TopoSim(Long)` vs. Intact | `TopoSim(Broad)` vs. Intact | Deep Internal Longitudinal Gain ($L_{12}\to L_{21}$) | Deep Internal Broadcast Gain ($L_{12}\to L_{21}$) | Terminal Readout Gain ($L_{12}\to L_{23}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Intact Awake** | **$1.0000$** | **$1.0000$** | **$0.6786$** | **$0.0456$** | **$0.7457$** |
| **2. Deep Coma (Type A, $\alpha=0.05$)** | $0.7950$ | $0.6343$ | **$0.1862$** | $0.5559$ *(noise)* | **$0.0165$** ($45\times$ drop) |
| **3. Autonomous Homeostatic Recovery** | **$0.9984$** | **$0.9867$** | **$0.6089$** | **$0.0472$** | **$0.7428$** |
| **4. Covert Integration ($L_{22}\text{--}L_{23}$ Blocked)** | **$0.9660$** | **$0.9869$** | **$0.6089$** | **$0.0472$** | **$0.3527$** (terminal drop) |
| **5. Directional Scramble (Type C)** | $0.9623$ | $0.8419$ | $1.1854$ | $0.4461$ *(chaotic)* | $1.2536$ |
| **6. Passive Identity Freeze** | $0.9734$ | $0.9075$ | $0.9862$ *(skip only)* | **$0.0021$** ($22\times$ drop) | $1.5207$ |

### 15.2 Part 2 — Position ($t \in \{1, 3, 5\}$) & On-Manifold Semantic Direction Controls ($L_{12} \to L_{21}$)

| Perturbation Condition | Intact (`Long` / `Broad`) | Deep Coma (`Long` / `Broad`) | Autonomous Recovery (`Long` / `Broad`) |
| :--- | :---: | :---: | :---: |
| **`pos=1` Random Orthogonal** | $0.5417$ / $0.0356$ | $0.0487$ ($11\times\downarrow$) / $0.4335$ | **$0.4375$ / $0.0368$** |
| **`pos=3` Random Orthogonal** | $0.5431$ / $0.0820$ | $0.0088$ ($62\times\downarrow$) / $0.1896$ | **$0.4791$ / $0.0747$** |
| **`pos=5` Random Orthogonal** | $0.5519$ / $0.0359$ | $0.0044$ ($125\times\downarrow$) / $0.1012$ | **$0.5205$ / $0.0383$** |
| **`pos=1` On-Manifold Semantic** | $0.7793$ / $0.0382$ | $0.0414$ ($19\times\downarrow$) / $0.3443$ | **$0.6222$ / $0.0419$** |
| **`pos=3` On-Manifold Semantic** | $0.7202$ / $0.0501$ | $0.0130$ ($55\times\downarrow$) / $0.2295$ | **$0.6170$ / $0.0556$** |

### 15.3 Part 3 — Shifted & Random 5-Layer Counterfactual Blockade Controls

| 5-Layer Blockade Window | Blocked Layers | Intact NLL / Top-1 Under Blockade | Autonomous NLL / Top-1 Under Blockade | Mechanistic Interpretation |
| :--- | :---: | :---: | :---: | :--- |
| **Early Contiguous (`L2–L6`)** | `[2, 3, 4, 5, 6]` | $8.62$ / $5.7\%$ | $9.40$ / $3.6\%$ | Early feature extraction is foundational for both states |
| **Mid Contiguous (`L8–L12`)** | `[8, 9, 10, 11, 12]` | $2.98$ / $38.5\%$ | $6.28$ / $15.6\%$ | Disrupts the upstream reference window ($L_6\dots L_{11}$) read by the online estimator |
| **Deep Contiguous (`L14–L18`)** | `[14, 15, 16, 17, 18]` | $4.05$ / $24.6\%$ | $4.86$ / $23.9\%$ | Matched reliance on deep computational integration ($+1.89$ vs. $+2.10$ NLL degradation) |
| **Random 5-Layer (`Seed 1`)** | `[1, 7, 13, 17, 20]` | $8.46$ / $2.1\%$ | $9.12$ / $3.3\%$ | Includes early layer `L1`, causing severe disruption in both |
| **Random 5-Layer (`Seed 2`)** | `[3, 6, 11, 15, 19]` | $4.16$ / $34.9\%$ | $6.16$ / $18.0\%$ | Includes boundary layer `L11`, moderately affecting online slope estimation |
| **Random 5-Layer (`Seed 3`)** | `[2, 9, 14, 16, 20]` | $7.18$ / $8.2\%$ | $7.04$ / $11.9\%$ | Matched sensitivity across distributed depths |

### 15.4 Part 4 — Causal Necessity Test: Is Causal Transmission Necessary for Functional Recovery Under Homeostasis?

While keeping `AutonomousHomeostaticHook` **100% active across $L_{12}\dots L_{23}$** (so L2 norms are strictly restored to the healthy growth trajectory), we selectively intervene on the causal transmission pathways inside the restored zone:

| Intervention Under Active Homeostatic Norm Regulation | NLL ($\downarrow$) | Top-1 ($\uparrow$) | Top-5 ($\uparrow$) | Bigram Rep ($\text{Rep}_2 \downarrow$) | Causal Conclusion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **1. Uninterrupted Autonomous Homeostasis** | **$2.76 \pm 1.37$** | **$46.6\%$** | **$70.9\%$** | **$8.9\%$** | Full longitudinal + cross-token causal transmission |
| **2. Homeostasis + Sever Cross-Token `self_attn` ($L_{14}\text{--}L_{18}$)** | $3.41 \pm 1.21$ | $33.7\%$ | $60.7\%$ | $8.9\%$ | Cross-token broadcast contributes $+12.9\text{ pp}$ Top-1 accuracy |
| **3. Homeostasis + Sever `MLP` Transform ($L_{14}\text{--}L_{18}$)** | $4.21 \pm 1.51$ | $25.6\%$ | $50.8\%$ | $35.7\%$ | Deep MLP transformation is required to prevent repetitive loops |
| **4. Homeostasis + Single-Layer Directional Scramble ($L_{16}$ only)** | **$12.91 \pm 1.99$** | **$0.0\%$** | **$3.1\%$** | $1.8\%$ *(gibberish)* | **Norm restoration alone fails completely ($0.0\%$ Top-1) if directional causal continuity is broken at even a single layer** |

---

## 16. Experiment 15: Causal Mediation, Norm-Invariant Selective Rescue, Subspace Specificity & $2\times 2$ Separation

Executed in [`experiments/15_causal_mediation_and_selective_rescue.py`](../experiments/15_causal_mediation_and_selective_rescue.py) (raw data: [`run_exp15_causal_mediation_rescue_b6200209-e2ec-4359-ba72-1b1208a892c6.json`](../experiments/results/run_exp15_causal_mediation_rescue_b6200209-e2ec-4359-ba72-1b1208a892c6.json)) to address the methodological refinements following EXP-14: (1) formal decomposition of `TopoSim` into `CosSim`, `Pearson r`, and `FrobSim`, (2) complete position ($t \in \{1, 3, 5\}$) and semantic manifold controls (`On-Manifold` vs. `Channel-Permuted Semantic` vs. `Random Orthogonal`), (3) matched directional rotation controls in the active principal subspace vs. orthogonal null-space across depths (`L12`, `L16`, `L20`), (4) causal mediation via disruption and graded selective rescue under a **100% locked layer-by-layer and token-by-token L2 norm distribution**, and (5) $2\times 2$ separation of magnitude vs. direction plus **selective causal route rescue from Deep Coma without global network restoration**.

### 16.1 Part 1 — Formal Decomposition of Topological Similarity (`CosSim`, `Pearson r`, `FrobSim`) on $M_{ij}$

Because upper-triangular causal gains $M_{ij}$ are non-negative, cosine similarity (`CosSim`) can remain high even when spatial contrast is flattened. We therefore report three complementary metrics over the valid upper-triangular entries ($j > i$):
- **Cosine Similarity:** $\text{CosSim}(M, M_{\text{intact}}) = \frac{\langle M, M_{\text{intact}}\rangle}{\|M\|_F \|M_{\text{intact}}\|_F}$
- **Pearson Correlation:** $r(M, M_{\text{intact}})$ (mean-centered structural correlation)
- **Normalized Frobenius Similarity:** $\text{FrobSim}(M, M_{\text{intact}}) = 1 - \frac{\|M - M_{\text{intact}}\|_F}{\|M_{\text{intact}}\|_F}$

| Dynamical State | Full `CosSim(Long)` | Full `Pearson r(Long)` | Full `FrobSim(Long)` | Internal Submatrix ($L_4\dots L_{21}$) `FrobSim` | Mean Readout Column ($L_{23}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Intact Awake** | **$1.0000$** | **$1.0000$** | **$1.0000$** | **$1.0000$** | **$0.8257$** |
| **2. Deep Coma (Type A, $\alpha=0.05$)** | $0.7950$ | $0.5802$ | $0.3817$ | $0.4920$ | $0.1128$ |
| **3. Autonomous Homeostatic Recovery** | **$0.9984$** | **$0.9814$** | **$0.9405$** | **$0.9354$** | **$0.8517$** |
| **4. Covert Integration ($L_{22}\text{--}L_{23}$ Blocked)** | $0.9660$ | $0.6561$ | $0.7234$ | **$0.9354$** *(intact internal)* | **$0.3974$** *(terminal drop)* |
| **5. Directional Scramble (Type C)** | $0.9623$ | **$0.1689$** | **$0.4799$** | $0.4709$ | $1.1887$ *(noise)* |
| **6. Passive Identity Freeze** | $0.9734$ | $0.5867$ | $0.5723$ | $0.7167$ | $1.3928$ *(skip)* |

### 16.2 Part 2 — Complete Position ($t \in \{1, 3, 5\}$) & Subspace Alignment Controls (`On-Manifold` vs. `Permuted Semantic` vs. `Random`)

| Position $t$ | Direction Subspace Type | Intact Gain ($L_{12}\to L_{21}$) `[95% CI]` | Deep Coma Gain ($L_{12}\to L_{21}$) | Autonomous Gain ($L_{12}\to L_{21}$) `[95% CI]` | Autonomous Broadcast |
| :---: | :--- | :---: | :---: | :---: | :---: |
| **`t = 1`** | **On-Manifold Semantic** | **$0.8261$** `[0.758, 0.894]` | $0.0448$ ($18\times\downarrow$) | **$0.6741$** `[0.599, 0.763]` | $0.0497$ |
| **`t = 1`** | **Permuted Semantic** *(norm/hist matched)* | $0.6330$ `[0.523, 0.777]` | $0.0508$ | $0.5245$ `[0.425, 0.642]` | $0.0466$ |
| **`t = 1`** | **Random Orthogonal** | $0.5757$ `[0.506, 0.656]` | $0.0536$ | $0.4699$ `[0.413, 0.539]` | $0.0469$ |
| **`t = 3`** | **On-Manifold Semantic** | **$0.7286$** `[0.636, 0.810]` | $0.0103$ ($71\times\downarrow$) | **$0.6441$** `[0.556, 0.721]` | $0.0589$ |
| **`t = 3`** | **Permuted Semantic** *(norm/hist matched)* | $0.4315$ `[0.354, 0.505]` | $0.0067$ | $0.3802$ `[0.309, 0.449]` | $0.0506$ |
| **`t = 3`** | **Random Orthogonal** | $0.5763$ `[0.518, 0.636]` | $0.0076$ | $0.5319$ `[0.468, 0.599]` | $0.0774$ |
| **`t = 5`** | **On-Manifold Semantic** | **$0.8494$** `[0.806, 0.903]` | $0.0050$ ($170\times\downarrow$) | **$0.7711$** `[0.713, 0.841]` | $0.0508$ |
| **`t = 5`** | **Permuted Semantic** *(norm/hist matched)* | $0.5717$ `[0.453, 0.715]` | $0.0038$ | $0.5024$ `[0.402, 0.632]` | $0.0416$ |
| **`t = 5`** | **Random Orthogonal** | $0.5787$ `[0.517, 0.638]` | $0.0042$ | $0.5434$ `[0.478, 0.606]` | $0.0448$ |

* **Key Subspace Finding:** Across all three token positions $t \in \{1, 3, 5\}$, permuting the coordinates of the semantic perturbation vector (`Permuted Semantic` — which preserves the exact L2 norm and marginal coordinate histogram while breaking alignment with the activation manifold) reduces longitudinal causal transmission back down to the random orthogonal baseline ($0.6741 \to 0.5245$ at $t=1$, $0.6441 \to 0.3802$ at $t=3$, and $0.7711 \to 0.5024$ at $t=5$). This demonstrates that the higher causal gain of semantic perturbations depends specifically on **geometric alignment with the active manifold**, not coordinate scale.

### 16.3 Part 3 (Priority 1) — Matched Directional Control: Active Principal Subspace vs. Orthogonal Null-Space

To test whether `L16` directional sensitivity reflects disruption of task-relevant causal representations vs. generic vector sensitivity, we rotate hidden states by the exact same angle $\theta$ and exact same Euclidean displacement $\|\Delta h\|_2 = 2\sin(\theta/2)\|h\|_2$ (preserving 100% of token L2 norms) inside either the **Active Principal Subspace** (`top-64 PCA`) or the **Orthogonal Null-Space** (`bottom-64 PCA`):

| Layer & Rotation Angle | Subspace ($k=64$) | NLL `[95% CI]` | Top-1 `[95% CI]` | Longitudinal Gain ($L_{12}\to L_{21}$) | Readout Gain ($L_{12}\to L_{23}$) | Layer Semantic L2 Norm ($\text{Mean} \pm \text{SD}$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **`L16` ($\theta = 30^\circ$)** | **Principal Subspace** | **$4.22$** `[3.62, 4.86]` | **$30.4\%$** `[21.8%, 39.4%]` | $0.6071$ | $0.7828$ | $24.71 \pm 1.85$ |
| **`L16` ($\theta = 30^\circ$)** | **Orthogonal Null-Space** | **$3.46$** `[2.85, 4.19]` | **$39.1\%$** `[29.0%, 49.4%]` | $0.6370$ | $0.9567$ | $24.71 \pm 1.85$ |
| **`L12` ($\theta = 60^\circ$)** | **Principal Subspace** | **$10.35$** `[9.59, 11.15]` | **$0.0\%$** `[0.0%, 0.0%]` | $0.3141$ | $0.4412$ | $17.83 \pm 1.24$ |
| **`L12` ($\theta = 60^\circ$)** | **Orthogonal Null-Space** | **$8.48$** `[7.77, 9.23]` | **$6.0\%$** `[2.6%, 10.3%]` | $0.6494$ | $0.8493$ | $17.83 \pm 1.24$ |
| **`L20` ($\theta = 60^\circ$)** | **Principal Subspace** | **$7.80$** `[7.12, 8.39]` | **$4.7\%$** `[1.6%, 8.4%]` | $0.4743$ | $0.5849$ | $34.25 \pm 2.95$ |
| **`L20` ($\theta = 60^\circ$)** | **Orthogonal Null-Space** | **$6.81$** `[6.09, 7.53]` | **$15.1\%$** `[9.5%, 21.0%]` | $0.3860$ | $0.5901$ | $34.25 \pm 2.95$ |

### 16.4 Part 4 (Priority 2 & 4) — Causal Mediation via Graded Selective Disruption & Rescue Under 100% Locked Norm Distributions

Because `AutonomousHomeostaticHook` estimates growth $g$ purely from upstream layers ($L_6\dots L_{11}$) and normalizes each layer's output ($L_{12}\dots L_{23}$) to the exact target trajectory, **all 9 disruption and selective rescue conditions below have 100.0% identical layer-by-layer and token-by-token L2 norm distributions** (`L14 SemNorm` $= 20.99 \pm 1.50$, `L16 SemNorm` $= 24.71 \pm 1.85$ [$\text{median}=24.81, \text{IQR}=2.53$], `L18 SemNorm` $= 29.09 \pm 2.32$ [$\text{median}=29.21, \text{IQR}=3.17$], `L21 SemNorm` $= 37.17 \pm 3.33$, `L23 SemNorm` $= 43.78 \pm 4.24$):

| Condition (L2 Norm Profile 100% Locked Across All Layers & Tokens) | NLL `[95% CI]` | Top-1 `[95% CI]` | Bigram Rep ($\text{Rep}_2$) | Causal Gain ($L_{12}\to L_{21}$ Long / Broad) |
| :--- | :---: | :---: | :---: | :---: |
| **1. Baseline Autonomous Homeostasis** | **$2.76$** `[2.19, 3.41]` | **$46.6\%$** `[36.2%, 57.5%]` | **$8.9\%$** | **$0.6741$ / $0.0497$** |
| **2a. Disrupt Cross-Token `self_attn` ($L_{14}\text{--}L_{18}$, $0\%$)** | $3.41$ `[2.89, 3.95]` | $33.7\%$ `[25.4%, 42.3%]` | $8.9\%$ | $0.8415$ / **$0.0337$** ($\downarrow$) |
| **2b. Partial Selective Rescue `self_attn` ($L_{14}\text{--}L_{18}$, $50\%$)** | **$2.86$** `[2.33, 3.43]` | **$43.9\%$** `[33.6%, 54.4%]` | $12.5\%$ | $0.7458$ / **$0.0379$** ($\uparrow$) |
| **2c. Full Selective Rescue `self_attn` ($L_{14}\text{--}L_{18}$, $100\%$)** | **$2.76$** `[2.19, 3.41]` | **$46.6\%$** `[36.2%, 57.5%]` | **$8.9\%$** | **$0.6741$ / $0.0497$** ($\uparrow$) |
| **3a. Disrupt Deep `MLP` Transform ($L_{14}\text{--}L_{18}$, $0\%$)** | $4.21$ `[3.57, 4.93]` | $25.6\%$ `[18.1%, 33.7%]` | **$35.7\%$** ($\uparrow$) | **$0.6181$** ($\downarrow$) / $0.0503$ |
| **3b. Partial Selective Rescue `MLP` ($L_{14}\text{--}L_{18}$, $50\%$)** | **$3.11$** `[2.54, 3.73]` | **$41.6\%$** `[31.5%, 52.1%]` | **$21.4\%$** ($\downarrow$) | $0.5977$ / $0.0432$ |
| **3c. Full Selective Rescue `MLP` ($L_{14}\text{--}L_{18}$, $100\%$)** | **$2.76$** `[2.19, 3.41]` | **$46.6\%$** `[36.2%, 57.5%]` | **$8.9\%$** ($\downarrow$) | **$0.6741$ / $0.0497$** |
| **4a. Disrupt `L16` Principal Subspace Direction ($\theta=60^\circ$)** | $7.96$ `[7.51, 8.40]` | $7.1\%$ `[3.6%, 11.2%]` | $0.0\%$ | $0.5687$ / $0.0822$ |
| **4b. Selective Rescue `L16` Principal Subspace Direction** | **$2.76$** `[2.19, 3.41]` | **$46.6\%$** `[36.2%, 57.5%]` | **$8.9\%$** | **$0.6741$ / $0.0497$** |

### 16.5 Part 5 (Priority 3 & Axis Question) — $2\times 2$ Norm vs. Direction Separation & Selective Causal Route Rescue Without Global Restoration

| Factorial / Selective Route Rescue Condition | Restored Dims / Route | NLL `[95% CI]` | Top-1 `[95% CI]` | Causal Gain ($L_{12}\to L_{21}$ / $L_{23}$) | Mechanistic Conclusion |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`2x2 [1,1]` Intact Model** | $100\%$ ($896\text{d}$) | **$2.16$** `[1.61, 2.77]` | **$52.4\%$** `[41.0%, 63.6%]` | $0.8261$ / $1.0779$ | Reference baseline |
| **`2x2 [1,0]` Norm Restored + Dir Preserved** | $100\%$ ($896\text{d}$) | **$2.76$** `[2.19, 3.41]` | **$46.6\%$** `[36.2%, 57.5%]` | $0.6741$ / $1.0845$ | Full autonomous recovery |
| **`2x2 [0,1]` Norm Restored + Dir Altered** | $100\%$ norm, scrambled dir | $15.39$ `[14.30, 16.32]` | **$0.0\%$** | $1.6063$ *(chaotic)* | **Norm restoration without directional continuity fails ($0.0\%$)** |
| **`2x2 [0,0]` Coma Norm + Clean Dir ($L_{12}\text{--}L_{21}$)** | Clean $\hat{u}_\ell$ at coma norm | $22.41$ `[21.65, 23.18]` | **$0.0\%$** | $0.0448$ / $0.0145$ | **Directional alignment at collapsed coma norms fails ($0.0\%$)** |
| **Route 1: Semantic Carrier Only (`pos >= 1`)** | `pos >= 1` only (`pos=0` in coma) | **$2.96$** `[2.38, 3.55]` | **$43.7\%$** `[33.8%, 53.9%]` | **$0.7324$ / $1.0680$** | **Rescuing only semantic tokens recovers $96.3\%$ of NLL & $43.7\%$ Top-1** |
| **Route 2: Anchor Sink Only (`pos = 0` control)** | `pos = 0` only (`pos>=1` in coma) | $25.16$ `[24.36, 25.94]` | **$0.0\%$** | $0.2365$ / $0.2458$ | Rescuing the attention sink alone produces zero recovery |
| **Route 3: Uncentered Causal Cone ($k=64$ only)** | **$7.1\%$ of dims** ($64/896\text{d}$) | **$5.09$** `[4.38, 5.84]` | **$21.9\%$** `[16.5%, 27.6%]` | $0.3167$ / $0.4677$ | Rescuing just $7.1\%$ of dimensions recovers $86.3\%$ of NLL |
| **Route 4: Uncentered Causal Cone ($k=128$ only)** | **$14.3\%$ of dims** ($128/896\text{d}$) | **$3.33$** `[2.74, 3.96]` | **$35.1\%$** `[28.9%, 41.5%]` | **$0.4236$ / $0.5824$** | **Rescuing $14.3\%$ of dims recovers $94.5\%$ of NLL & $35.1\%$ Top-1** |
| **Route 5: Uncentered Causal Cone ($k=256$ only)** | **$28.6\%$ of dims** ($256/896\text{d}$) | **$2.57$** `[2.01, 3.19]` | **$45.2\%$** `[38.4%, 52.1%]` | **$0.5517$ / $0.7610$** | **Rescuing $28.6\%$ of dims matches full-rank recovery ($45.2\%$ Top-1)** |
| **Route 6: Matched Null-Space Control ($k=128$)** | **$14.3\%$ of dims** (bottom-128) | $15.02$ `[14.19, 15.89]` | **$0.0\%$** | $0.0412$ / $0.0518$ | **Exact same L2 norm (`29.10` at `L18`) in null-space fails completely ($0.0\%$)** |
| **Route 7: Centered Covariance Control ($k=128$)** | $14.3\%$ of dims (mean omitted) | $24.20$ `[23.13, 25.48]` | **$0.0\%$** | $0.6322$ / $0.6219$ | **Omitting the common carrier cone axis $\mu_\ell$ abolishes functional recovery** |

---

## 17. Experiment 16: Subspace Generalization, Out-of-Sample Causal Transfer & Complete $2\times 2$ Factorial Interaction

Executed in [`experiments/16_subspace_generalization_and_causal_transfer.py`](../experiments/16_subspace_generalization_and_causal_transfer.py) (raw data: [`run_exp16_subspace_transfer_71d50818-7456-475c-9aa6-7ad1dd7df2c9.json`](../experiments/results/run_exp16_subspace_transfer_71d50818-7456-475c-9aa6-7ad1dd7df2c9.json)) to test whether the low-rank causal subspace ($k=128$ out of $d=896$ **hidden space dimensions**, i.e., $14.3\%$ of hidden state dimensions) retains its rescue capacity **strictly out-of-sample** when identified on a disjoint development set (or an unrelated everyday/code corpus), frozen, and applied without re-computation to unseen prompts (`UNSEEN_OOD_BATTERY`, $M_{\text{test}}=10$) and shifted/distributed perturbation regimes.

### 17.1 Exact Mathematical Construction & Cross-Domain Geometry of the Frozen Subspace ($B_\ell \in \mathbb{R}^{896 \times k}$)

1. **Zero-Leakage Construction:** On a strictly disjoint development corpus $\mathcal{D}_{\text{dev}}$ (zero overlap with `UNSEEN_OOD_BATTERY`), we collect semantic token activations ($t \ge 1$) at each layer $\ell$, unit-normalize each vector $\hat{u}_{\ell,n} = h_{\ell,n} / \|h_{\ell,n}\|_2 \in \mathbb{S}^{895}$, stack $X_{u,\ell} \in \mathbb{R}^{N_{\text{dev}} \times 896}$, and compute the uncentered Singular Value Decomposition $X_{u,\ell} = U_\ell \Sigma_\ell V_\ell^\top$. We **freeze** $B_\ell = V_{\ell,[:, 1:k]} \in \mathbb{R}^{896 \times k}$ ($k \in \{128, 256\}$).
2. **Selective Projection Rescue:** During test evaluation on `UNSEEN_OOD_BATTERY`, each perturbed semantic hidden state $h_{\ell}^{\text{coma}}$ is decomposed into $h_{\ell,\parallel} = (h_{\ell}^{\text{coma}} B_\ell) B_\ell^\top$ and $h_{\ell,\perp} = h_{\ell}^{\text{coma}} - h_{\ell,\parallel}$. Only $h_{\ell,\parallel}$ ($14.3\%$ of hidden space dimensions for $k=128$) is rescaled to the online target norm $\|h_{\ell,\text{in}}\|_2 \cdot \hat{g}_{\text{online}}$, while the remaining $85.7\%$ ($768/896$) orthogonal hidden dimensions $h_{\ell,\perp}$ remain untouched in coma ($\alpha=0.05$).
3. **Cross-Domain Cone Invariance:** Comparing the subspace extracted from scientific dev prompts (`SEEN_BATTERY`) vs. 10 completely unrelated everyday/culinary/sports/programming sentences (`EXTERNAL_UNRELATED_CORPUS`) reveals that the first singular vector aligns with the mean carrier cone axis $\mu_\ell = \mathbb{E}[\hat{u}_\ell] / \|\mathbb{E}[\hat{u}_\ell]\|_2$ at $\cos \in [0.9991, 0.9999]$, and the mean cone axis between the scientific dev set and the unrelated everyday corpus has cosine similarity **$0.9082$ (`L12`), $0.9074$ (`L16`), $0.9332$ (`L18`), and $0.9465$ (`L21`)**, with Grassmannian $k=128$ subspace overlap $\|B_{\text{dev}}^\top B_{\text{ext}}\|_F^2 / 128 \in [0.263, 0.433]$ (vs. $128/896 = 0.143$ random baseline).

### 17.2 Out-of-Sample Frozen Subspace Transfer on Held-Out `UNSEEN_OOD_BATTERY` ($M_{\text{test}}=10$ Prompts)

| Condition on Held-Out `UNSEEN_OOD_BATTERY` (Zero Leakage) | Hidden Space Dims Restored | NLL `[95% CI]` (Clustered CI) | Top-1 `[95% CI]` | Top-5 | On-Manifold Reach ($L_{12}\to L_{21}$) | Isotropic Reach / $\text{PCI}_{\text{dir}}$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **1. Intact Awake Baseline (OOD)** | $896 / 896$ ($100\%$) | **$1.69$** `[1.05, 2.43]` (`[0.64, 2.75]`) | **$59.8\%$** `[45.1%, 74.3%]` | **$81.7\%$** | **$0.8555$** | $0.4892$ / $0.5278$ |
| **2. Deep Coma Baseline ($\alpha=0.05$, OOD)** | $0 / 896$ ($0\%$) | $23.16$ `[22.36, 23.82]` (`[22.41, 23.91]`) | $0.0\%$ | $0.0\%$ | $0.0692$ | $0.0435$ / $0.8569$ *(noise)* |
| **3. Full-Rank Autonomous Homeostasis (OOD)** | $896 / 896$ ($100\%$) | **$2.22$** `[1.71, 2.75]` (`[1.62, 2.83]`) | **$55.6\%$** `[43.9%, 67.1%]` | **$81.1\%$** | **$0.7405$** | $0.4340$ / $0.5505$ |
| **4a. Frozen Dev-10 Subspace ($k=128$, $N=220$ toks)** | **$128 / 896$ ($14.3\%$)** | **$6.86$** `[5.21, 8.53]` (`[4.56, 9.16]`) | **$21.9\%$** `[13.7%, 30.8%]` | **$35.1\%$** | **$0.3219$** | $0.0494$ / $0.0000^*$ |
| **4b. Frozen Dev-25 Subspace ($k=128$, $N=560$ toks)** | **$128 / 896$ ($14.3\%$)** | **$6.80$** `[5.18, 8.44]` | **$25.3\%$** | **$35.8\%$** | **$0.3412$** | $0.0527$ / $0.0000^*$ |
| **4c. Frozen Dev-25 Subspace ($k=256$, $N=560$ toks)** | **$256 / 896$ ($28.6\%$)** | **$5.95$** `[4.41, 7.52]` | **$31.8\%$** | **$40.6\%$** | **$0.4615$** | $0.0835$ / $0.0000^*$ |
| **5. Frozen External Everyday/Code Corpus ($k=128$)** | **$128 / 896$ ($14.3\%$)** | **$7.81$** `[6.67, 9.07]` (`[6.82, 8.80]`) | **$15.8\%$** `[9.8%, 22.8%]` | **$29.1\%$** | **$0.3003$** | $0.0481$ / $0.0000^*$ |
| **6. Control: Frozen Mean-Centered PCA ($k=128$)** | $128 / 896$ (no cone axis) | $8.82$ `[7.42, 10.19]` | $5.1\%$ `[1.7%, 9.2%]` | $11.1\%$ | $1.0003$ | $0.6120$ / $0.3810$ |
| **7. Control: Frozen Orthogonal Null-Space ($k=128$)** | $128 / 896$ (bottom-128) | $15.06$ `[13.72, 16.36]` | **$0.0\%$** | $0.7\%$ | $1.6007$ *(noise)* | $1.1353$ / $0.4348$ |
| **8. Control: Frozen Scramble-State Subspace ($k=128$)** | $128 / 896$ (from Type C) | $14.36$ `[13.60, 15.09]` | **$0.0\%$** | $0.0\%$ | $2.7525$ *(chaotic)* | $1.4210$ / $0.5120$ |
| **9. Control: Random Orthonormal PCA ($k=128$, 3 seeds)** | $128 / 896$ (Haar QR) | $15.75\text{--}17.47$ | **$0.0\%$** (all 3 seeds) | $0.0\%$ | $2.29\text{--}2.48$ | $1.18\text{--}1.31$ |

*(\*Anisotropic filtering property: under frozen low-rank subspace rescue, on-manifold semantic perturbations propagate with `Reach = 0.32–0.46`, whereas isotropic off-manifold Gaussian impulses have $85.7\%$ of their energy in the unrescued orthogonal complement and are filtered out below the Casali noise floor).*

* **Separating Generalizable Subspace Rescue from In-Sample Adaptation:** Comparing `EXP-15` (in-sample $k=128$ SVD: $\text{NLL}=3.33, \text{Top-1}=35.1\%$) against `EXP-16` (strictly frozen out-of-sample $k=128$ SVD: $\text{NLL}=6.80, \text{Top-1}=25.3\%, \text{Top-5}=35.8\%$ on `Dev-25`; $\text{NLL}=7.81, \text{Top-1}=15.8\%, \text{Top-5}=29.1\%$ on the unrelated everyday/code corpus) demonstrates two things transparently:
  1. Roughly $9.8\text{ pp}$ of Top-1 and $3.47\text{ NLL}$ points in `EXP-15` arose from in-sample adaptation to the evaluation prompts.
  2. Nevertheless, **even under strict zero-leakage out-of-sample transfer (including from a completely unrelated everyday/code corpus), the frozen $k=128$ causal cone subspace reduces NLL by $66.3\%\text{--}76.2\%$ ($23.16 \to 6.80\text{--}7.81$) and recovers $15.8\%\text{--}25.3\%$ Top-1 ($29.1\%\text{--}35.8\%$ Top-5)**, whereas **every matched $k=128$ control (3 random orthonormal seeds, null-space, and scrambled-state subspace) achieves exactly $0.0\%$ Top-1 ($\text{NLL}=14.36\text{--}17.47$)**.

### 17.3 Transfer of the Frozen `Dev-10` ($k=128$) Subspace Across Shifted Depths & Perturbation Distributions

| Perturbation Regime on Held-Out `UNSEEN_OOD_BATTERY` | Unrescued Coma (`NLL` / `Top-1`) | Frozen Dev $k=128$ Rescue (`NLL` / `Top-1` / `Reach`) | Frozen Null $k=128$ Control (`NLL` / `Top-1`) |
| :--- | :---: | :---: | :---: |
| **1. Shifted Mid-Layer Attenuation ($L_8\dots L_{19}, \alpha=0.05$)** | $12.58$ / $0.0\%$ | **$7.06$ / $15.9\%$ / $0.7172$** | $12.44$ / $0.7\%$ |
| **2. Distributed Graded Attenuation ($L_{10}\dots L_{23}, \alpha_\ell \in [0.03, 0.12]$)** | $20.77$ / $0.0\%$ | **$7.06$ / $21.6\%$ / $0.4529$** | $14.72$ / $0.0\%$ |
| **3. Noisy Multiplicative-Additive Coma ($L_{12}\dots L_{23}, \alpha=0.05 + \sigma$)** | $22.81$ / $0.0\%$ | **$6.83$ / $25.1\%$ / $0.3222$** | $15.19$ / $0.0\%$ |

### 17.4 Complete 4-Cell $2\times 2$ Factorial Design (Magnitude $\times$ Direction) & Formal Interaction Contrast

We define the two binary experimental factors across $L_{12}\dots L_{23}$ ($M=20$ prompts):
- **Factor A (Magnitude / L2 Norm):** `0` = Collapsed Coma Norm ($\alpha=0.05$ per layer); `1` = Restored Homeostatic Norm (`AutonomousHomeostaticHook`).
- **Factor B (Directional Continuity):** `0` = Altered / Scrambled Direction (`NormPreservingComaHook` on $L_{12}\dots L_{21}$); `1` = Preserved Clean Direction.

| Factorial Cell | Factor A (`Norm`) | Factor B (`Direction`) | NLL `[Standard 95% CI]` (`[Domain-Clustered CI]`) | Top-1 `[Standard 95% CI]` (`[Domain-Clustered CI]`) | Top-5 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Cell `[0, 0]` (`Coma + Scramble`)** | `0` (Collapsed) | `0` (Altered) | $23.58$ `[23.08, 24.00]` (`[22.97, 24.09]`) | **$0.0\%$** `[0.0%, 0.0%]` (`[0.0%, 0.0%]`) | $0.0\%$ |
| **Cell `[0, 1]` (`Coma Norm + Clean Dir`)** | `0` (Collapsed) | `1` (Preserved) | $22.41$ `[21.65, 23.18]` (`[21.46, 23.38]`) | **$0.0\%$** `[0.0%, 0.0%]` (`[0.0%, 0.0%]`) | $0.4\%$ |
| **Cell `[1, 0]` (`Restored Norm + Scramble`)** | `1` (Restored) | `0` (Altered) | $15.39$ `[14.30, 16.32]` (`[13.87, 16.51]`) | **$0.0\%$** `[0.0%, 0.0%]` (`[0.0%, 0.0%]`) | $0.6\%$ |
| **Cell `[1, 1]` (`Restored Norm + Preserved Dir`)** | `1` (Restored) | `1` (Preserved) | **$2.76$** `[2.19, 3.41]` (`[2.16, 3.31]`) | **$46.6\%$** `[36.2%, 57.5%]` (`[37.8%, 56.8%]`) | **$70.9\%$** |
| **Reference (`Intact Model`)** | Intact | Intact | **$2.16$** `[1.61, 2.77]` (`[1.64, 2.66]`) | **$52.4\%$** `[41.0%, 63.6%]` (`[42.2%, 63.7%]`) | **$77.2\%$** |

* **Formal $2\times 2$ Interaction Contrast $\Delta_{\text{int}}(Y) = (Y_{1,1} - Y_{1,0}) - (Y_{0,1} - Y_{0,0})$:**
  - **Main effect of Norm alone at `Dir = 0` ($Y_{1,0} - Y_{0,0}$):** $\Delta\text{Top-1} = \mathbf{0.0\text{ pp}}$, $\Delta\text{NLL} = -8.19$.
  - **Main effect of Direction alone at `Norm = 0` ($Y_{0,1} - Y_{0,0}$):** $\Delta\text{Top-1} = \mathbf{0.0\text{ pp}}$, $\Delta\text{NLL} = -1.17$.
  - **Synergistic $2\times 2$ Interaction ($\Delta_{\text{int}}$):** **$\Delta_{\text{int}}\text{Top-1} = \mathbf{+46.6\text{ pp}}$** (Standard 95% CI: `[+36.2 pp, +57.5 pp]`; Domain-Clustered 95% CI: `[+37.8 pp, +56.8 pp]`) and **$\Delta_{\text{int}}\text{NLL} = \mathbf{-11.45}$** (Standard 95% CI: `[-12.65, -10.21]`; Domain-Clustered 95% CI: `[-12.79, -10.05]`). This statistically confirms a non-additive synergistic interaction: neither factor produces any Top-1 accuracy on its own ($0.0\%$), and functional recovery emerges exclusively when both carrier norm and directional structure are present simultaneously.









