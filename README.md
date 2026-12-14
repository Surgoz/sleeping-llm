# Project Sleeping LLM 🧠💤

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23536600.svg)](https://doi.org/10.5281/zenodo.23536600)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/epilefelipe/sleeping-llm/blob/main/notebooks/comabench_colab.ipynb)

> **In-Silico Modeling of Comatose States, Cognitive Re-ignition Dynamics, and Self-Locating Epistemology in Deep Neural Networks**

> [!WARNING]
> **Draft v0.6 — several results below are under correction.** Experiments 17–23 found the following:
> - **The PCI measurement (EXP-17).** The perturbational contrast of experiments 03/04 includes the lesion effect itself (PR #1). With the corrected, paired measurement PCI *rises* under residual damping.
> - **The PCI interpretation (metric reframe).** The adapted PCI is a *descriptive* Lempel-Ziv complexity of the paired impulse-evoked (layer × token) pattern, **not** a validated information-integration or consciousness/coma index. The faithful pipeline (full hidden states + per-layer bootstrap) reverses the hypothesised direction on GPT-2, Qwen2.5-0.5B and Qwen2.5-1.5B. See [docs/METRIC_REFRAME.md](docs/METRIC_REFRAME.md).
> - **Autonomous recovery (EXP-18).** The "autonomous homeostatic recovery" cancels the damping factor by construction and does not recover lesions that change activation direction.
> - **Activation patching.** The "97.5%" patching result used the healthy model's states (oracle).
>
> Read [docs/REPORT_EXP17_23.md](docs/REPORT_EXP17_23.md), the generated tables in [docs/RESULTS_EXP17_23.md](docs/RESULTS_EXP17_23.md), figures in [docs/figures/](docs/figures/) and the [ComaBench leaderboard](leaderboard/LEADERBOARD.md). Tools: model-agnostic lesions ([`src/coma/adapter.py`](src/coma/adapter.py), [`src/coma/hooks.py`](src/coma/hooks.py)), paired PCI ([`src/metrics/evoked.py`](src/metrics/evoked.py)), larger models ([docs/RUNNING_LARGER_MODELS.md](docs/RUNNING_LARGER_MODELS.md)), EEG comparison ([docs/CLINICAL_PIPELINE.md](docs/CLINICAL_PIPELINE.md)).

---

> 🗺️ **Navigating the code?** Start at [`map/AGENTS.md`](map/AGENTS.md) — a System map of the nouns (types/modules) and verbs (movements), with a change-impact index. It cites `src/` and never replaces it.

## 🤝 Contributing / Help wanted

Outside researchers are welcome, especially neuroscientists and interpretability researchers. Read [CONTRIBUTING.md](CONTRIBUTING.md) for setup, tests and research standards. Good places to start:

- [Good first issues](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3A%22good+first+issue%22) · [Help wanted](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3A%22help+wanted%22) · [Research questions](https://github.com/epilefelipe/sleeping-llm/issues?q=is%3Aissue+is%3Aopen+label%3Aresearch)
- Contributors: Haoyang Su (Fudan University), [PR #1](https://github.com/epilefelipe/sleeping-llm/pull/1), paired perturbation baselines under active interventions.

---

## 📌 Executive Summary

Disorders of Consciousness (DoC)—such as traumatic coma, unresponsive wakefulness syndrome (UWS), and minimally conscious states (MCS)—remain one of the most tragic and unsolved mysteries in modern clinical medicine. Because invasive experimentation on living human brains is ethically restricted, we lack a comprehensive understanding of the physical and informational mechanisms of **cortical awakening (ignition)**.

**Project Sleeping LLM** introduces a novel computational paradigm: using modern autoregressive Transformer architectures (LLMs) as **in-silico model organisms** for cortical disconnection.

1. **Inducing Artificial Coma:** We model functional analogues of coma etiologies (residual stream damping, attention entropy collapse, and latent attractor clamping).
2. **Measuring Perturbation-Response Complexity In-Silico:** We compute a reproducible Lempel-Ziv complexity of the paired impulse-evoked response over layer × token patterns ($\text{PCI}_{\text{LLM}}$), following Casali et al. (2013). This is a **descriptive perturbation statistic, not a validated information-integration or consciousness index**; see [docs/METRIC_REFRAME.md](docs/METRIC_REFRAME.md).
3. **Discovering Awakening Interventions:** We systematically test in-silico Deep Brain Stimulation (DBS via representation steering vectors), critical stochastic resonance, and recurrent feedback loops to trigger cognitive re-ignition.
4. **Epistemic Self-Location:** We integrate the **Sleeping Beauty Dilemma** to evaluate how a stateless cognitive network re-calibrates temporal priors and subjective probability upon awakening.

---

## 🧭 Epistemological Stance: The Map is Not the Territory

> *"We cannot treat the programming and the hypothesis in the same way. The code is merely a computational telescope; the hypothesis is the biological mystery of the mind."*  
> — **Project Sleeping LLM Foundational Principle**

We explicitly reject **computational reductionism**. The software in this repository does **not** claim that a Large Language Model is a human brain, nor do we claim machine sentience. 

Instead, the codebase serves strictly as an **in-silico laboratory instrument** (analogous to a particle accelerator in physics): a controlled, reproducible testbed to explore non-linear perturbation dynamics and generate rigorous mathematical hypotheses before translating them to clinical neuroscience.

---

The project is structured across six interdisciplinary pillars, establishing clear boundaries between **LLM Engineering**, **Scientific Theory**, and the dynamics of **Sleeping & Awakening**:

| # | Pillar | Primary Domain | Research Focus & Objective |
| :---: | :--- | :--- | :--- |
| **1** | **Decoupling Architecture** | LLM Engineering + Sleeping | Designing surgical PyTorch hooks to clamp the residual stream, ablate attention heads, and simulate pharmacological/structural coma etiologies without destructive weight overwriting. |
| **2** | **Perturbation-Response Complexity** | Scientists + LLM Engineering | Characterizing the Lempel-Ziv compressibility of paired perturbation responses over layer × token patterns (**PCI_LLM**), with any consciousness-proxy interpretation explicitly withheld until a graded, model-robust validation exists ([METRIC_REFRAME.md](docs/METRIC_REFRAME.md)). |
| **3** | **Re-ignition Physics & Criticality** | Sleeping + Scientists | Treating the collapsed model as a non-linear dynamical system in a low-energy attractor; evaluating **stochastic resonance** (critical noise thresholds) and recurrent feedback to trigger state phase transitions. |
| **4** | **Representation Steering (In-Silico DBS)** | LLM Engineering + Sleeping | Leveraging **Representation Engineering** to discover directional steering vectors in activation space, acting as mathematical deep brain stimulation to restore reasoning coherence. |
| **5** | **Biomedical & Clinical Translation** | Scientists + Sleeping | Mapping artificial activation matrices against high-density clinical EEG datasets from comatose patients to formulate translational non-invasive stimulation protocols (tACS/tDCS/tFUS). |
| **6** | **The Sleeping Beauty Epistemology** | Epistemology + Sleeping + Scientists | Investigating self-locating belief (*self-locating credence*), temporal amnesia, and uncertainty calibration when a stateless network is re-awakened from dormant intervals. |

---

## 🔬 Theoretical Foundations

- **Global Neuronal Workspace Theory (GNWT):** Modeled via multi-head attention broadcasting and the residual stream highway.
- **Integrated Information Theory (IIT) & PCI:** Evaluating the algorithmic compressibility (Lempel-Ziv) of internal hidden state trajectories following localized tensor perturbations.
- **Mechanistic Interpretability:** Utilizing representation engineering to discover directional steering vectors that restore coherence to collapsed attractors.
- **Decision Theory & Self-Locating Credence:** Addressing the **Sleeping Beauty Problem** within artificial intelligence: how does a network lacking continuous episodic memory establish orientation and calibrate credence upon re-ignition?

---

## 📂 Repository Structure

```
sleeping-llm/
├── docs/
│   ├── whitepaper.pdf              # Official working paper (Zenodo DOI: 10.5281/zenodo.23536600)
│   ├── EXPERIMENT_06_REPORT.md     # ComaBench v0.5 (EXP-06 to EXP-16) full technical report
│   ├── EXPERIMENT_04_REPORT.md     # ComaBench v0.3 technical research report
│   ├── EXPERIMENT_04_REPORT.pdf    # Academic research report (ComaBench v0.3)
│   ├── EXPERIMENT_03_REPORT.md     # ComaBench v3 preliminary report
│   └── ROADMAP_AND_ISSUES.md       # Completed milestones & prioritized backlog
├── src/
│   ├── coma/                       # Pillar 1: Protocols for inducing artificial comatose states
│   │   ├── __init__.py
│   │   └── hooks.py                # PyTorch forward hooks for residual stream / homeostatic regulation
│   ├── metrics/                    # Pillar 2: Complexity, criticality & consciousness metrics
│   │   ├── __init__.py
│   │   ├── pci.py                  # Perturbational Complexity Index (PCI) & Lempel-Ziv implementation
│   │   └── criticality.py          # Pillar 3: Branching ratios (σ), criticality index (κ), stability
│   ├── awakening/                  # Pillars 3 & 4: Algorithmic interventions & re-ignition protocols
│   │   ├── __init__.py
│   │   ├── steering.py             # Representation steering & activation injection
│   │   └── criticality.py          # CriticalityLayer: Homeostatic gain & stochastic resonance
│   └── epistemology/               # Pillar 6: The Sleeping Beauty problem & self-locating credence
│       ├── __init__.py
│       └── beauty_experiment.py    # Self-locating prior evaluation in stateless re-awakening
├── experiments/                    # Benchmark scripts and ablation runs (EXP-01 to EXP-16)
│   ├── 01_coma_and_steering_benchmark.py
│   ├── 02_pci_validation_and_correlation.py
│   ├── 03_real_llm_coma_experiment.py
│   ├── 04_rigorous_comabench_suite.py                        # ComaBench v0.3 multi-model suite
│   ├── 05_causal_rescue_and_attractors.py                    # Causal rescue & mechanistic diagnostics
│   ├── 06_qwen_scaling_benchmark.py                          # Qwen2.5-0.5B scaling & dose-response
│   ├── 07_peer_review_controls_qwen.py                       # Norm-preserving, random-layer & sublayer controls
│   ├── 08_true_recovery_mechanisms.py                        # Intrinsic homeostatic recovery mechanisms
│   ├── 09_multi_arch_snr_and_hardware_ceiling.py             # 4-model universality & attention sink profile
│   ├── 10_peer_review_validation_controls.py                 # Ablation, calibration-free autonomous hook & OOD
│   ├── 11_cross_arch_autonomous_and_tuned_baselines.py       # Cross-arch autonomous recovery & tuned baselines
│   ├── 12_functional_recovery_vs_information_integration.py  # Functional output vs. internal CKA/coherence/PR
│   ├── 13_causal_integration_and_perturbational_complexity.py# Causal reach, cross-token broadcast & PCI_dir
│   ├── 14_causal_integration_topology_and_necessity.py       # 2D causal topology M_ij & selective interventions
│   ├── 15_causal_mediation_and_selective_rescue.py           # Norm-locked selective rescue & subspace specificity
│   ├── 16_subspace_generalization_and_causal_transfer.py     # Out-of-sample frozen k=128 subspace transfer & 2x2
│   └── results/                                              # Machine-readable JSON execution logs
├── tests/                          # 100% passing unit test suite (unittest)
├── quickstart_demo.py              # Minimal simulation script demonstrating the 3 states
├── requirements.txt
├── LICENSE                         # MIT License
└── README.md
```

---

## 🚀 Getting Started

### Installation

```bash
# Clone the repository
git clone https://github.com/epilefelipe/sleeping-llm.git
cd sleeping-llm

# Create and activate isolated environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Run the initial simulation
python quickstart_demo.py
```

---

## 📊 Empirical Benchmark Results (ComaBench v0.3: Multi-Architecture Empirical Suite)

We evaluate in-silico coma induction, data-driven 2D Spatiotemporal Casali PCI ($PCI_{2D}$), autoregressive perplexity ($PPL$), and next-token accuracy ($Acc$) across **two distinct architectures**:
1. **OpenAI GPT-2** (124M parameters, 12 layers, absolute positional embeddings)
2. **EleutherAI Pythia-160M** (160M parameters, 12 layers, rotary position embeddings / RoPE)

Evaluations span a **10-level fine-grained dose-response sweep** ($\alpha \in [1.0, 0.0]$), $N=3$ random seeds, anatomical controls (Early L0–5 vs Late L6–11 damping), and neuromodulatory re-ignition controls (Difference-in-Means vs Isotropic Sham).

- **Full Scientific Report:** [docs/EXPERIMENT_04_REPORT.md](docs/EXPERIMENT_04_REPORT.md) | [PDF Version (Academic)](docs/EXPERIMENT_04_REPORT.pdf)
- **Official Run UUID:** `460042a9-9d73-4e24-9477-d0fba789c705` (`2026-10-29T23:06:32-03:00`)
- **Raw Data Artifact:** [JSON Payload](experiments/results/run_comabench_v03_460042a9-9d73-4e24-9477-d0fba789c705.json)
- **Execution Script:** [`experiments/04_rigorous_comabench_suite.py`](experiments/04_rigorous_comabench_suite.py)

### 1. Fine-Grained Dose-Response Curves (Pythia-160M)

| Attenuation $\alpha$ | Clinical Analogue | Mean $PCI_{2D} \pm \text{std}$ | Perplexity ($PPL$) | Next-Token Acc | Branching $\bar{\sigma}$ | Qualitative Output |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1.00** | Intact Waking | **$0.6830 \pm 0.0748$** | **53.3** | **0.349** | **1.010** | Coherent semantic discourse |
| **0.85** | Sub-clinical Fatigue | $0.7154 \pm 0.0901$ | 84.3 | 0.304 | 1.070 | Coherent phrase structures |
| **0.70** | Mild Sedation | $0.6075 \pm 0.1178$ | 215.0 | 0.244 | 1.148 | Preserved syntax |
| **0.55** | Moderate Sedation / MCS | $0.5065 \pm 0.1058$ | 1,007.1 | 0.212 | 1.220 | Partial word degradation |
| **0.40** | Stupor / Delirium | $0.6125 \pm 0.1533$ | 8,212.8 | 0.032 | 1.296 | Severe agrammatism |
| **0.30** | Light Coma / UWS | $0.5708 \pm 0.1146$ | 25,894.1 | **0.000** | 1.338 | Punctuation loops |
| **0.20** | Moderate Coma | $0.5012 \pm 0.0851$ | 31,826.3 | 0.015 | 1.382 | Fragmentation |
| **0.10** | Severe Coma | $0.3814 \pm 0.0525$ | 25,071.8 | **0.000** | 1.446 | Syntactic collapse |
| **0.05** | Deep Catatonic Freeze | **$0.3474 \pm 0.0282$** | 24,476.6 | 0.015 | 1.466 | **Casali Clinical Cutoff ($PCI^* \approx 0.31$)** |
| **0.00** | Complete Severance | $0.4192 \pm 0.0761$ | 12,712.8 | 0.080 | 1.851 | Static lexical attractor |

### 2. Anatomical Double Dissociation & The Limits of DBS Re-ignition

- **Early (L0–5) vs Late (L6–11) Lesioning:** Early lesioning disrupts perceptual/lexical input (perplexity explodes, agrammatic word salad), but token generation continues. Late lesioning cuts off recurrent semantic integration, collapsing the system into a catatonic dash attractor (`---`) or clinical $PCI$ threshold ($0.3119$).
- **Honest Demarcation of DBS Re-ignition:** Single-site activation steering at Layer 4 (difference-in-means) perturbs latent activations but **fails** to restore grammatical coherence or semantic reasoning after a 6-layer lesion. Project Sleeping LLM strictly reports this recovery limitation rather than claiming to "cure" artificial coma.
- **Criticality Layer Dynamics:** Homeostatic gain in Layer 5 restores branching ratio toward the edge of chaos ($\bar{\sigma} \approx 1$), serving as a physical/dynamical stabilizer that elevates spatiotemporal reverberation.

### 3. Mechanistic Diagnostics & Causal Rescue (Experiment 05)

- **State vs. Update Damping (Intervention A vs. B):** Attenuating only sublayer update branches $F_\ell$ (attention/MLP contributions) allows lexical English syntax to survive ($\text{NLL} = 6.14$ at $\alpha=0.20$), whereas attenuating the full accumulated residual state $h$ destroys the carrier highway and triggers the hyphen attractor ($\text{NLL} = 20.85$).
- **The Hyphen Attractor is NOT a Greedy Artifact:** Step-by-step logit tracking demonstrates that the hyphen attractor persists identically under stochastic temperature sampling ($T=0.7$, 100% hyphens) due to severe unembedding logit margin bias.
- **Dynamic Causal Patching:** Restoring dynamic awake activations across severed layers 6..11 drops NLL from $22.45$ to $7.75$ and breaks the hyphen freeze, suggesting that multi-layer lesions require dynamic causal replenishment rather than static unipolar steering vectors. While NLL partially recovers, full semantic coherence remains an open research question.
- **Reproducible Script & Artifact:** [`experiments/05_causal_rescue_and_attractors.py`](https://github.com/epilefelipe/sleeping-llm/blob/v0.3-comabench/experiments/05_causal_rescue_and_attractors.py) | [Raw JSON Data](https://github.com/epilefelipe/sleeping-llm/blob/v0.3-comabench/experiments/results/run_exp05_causal_rescue_5178fec1-cffc-4cea-a087-8c968ab5c4e5.json)
- **Official Benchmark Release:** [Release `v0.3-comabench`](https://github.com/epilefelipe/sleeping-llm/releases/tag/v0.3-comabench)

### 4. ComaBench v0.4: Modern Architecture Scaling (`Qwen/Qwen2.5-0.5B`) & Peer-Review Controls (Experiments 06 & 07)

To verify whether these mechanistic dynamics generalize beyond early 12-layer Transformers, we scaled the benchmark to **`Qwen/Qwen2.5-0.5B`** (494M parameters, 24 layers, $d_{\text{model}}=896$, Grouped-Query Attention, SwiGLU MLP, and RMSNorm) and executed a comprehensive battery of methodological controls:

- **Norm-Preserving Control vs. Scale Attenuation (`NormPreservingComaHook`):** Scrambling directional features in $L_{12}\dots L_{23}$ while strictly preserving the token-wise L2/RMS norm (Type C) produces high-entropy non-repeating token salad ($\text{TTR} = 0.93$, $\Delta\text{NLL} = +13.77$). In contrast, attenuating the state norm (Type A) collapses generation into a periodic fixed-point attractor (`$m`, $\text{TTR} = 0.07$, $\text{Rep}_2 = 92.9\%$), while attenuating only additive update branches (Type B) preserves the identity skip-connection and coherent English syntax (`" the ability to handle both "`, $\Delta\text{NLL} = +1.71$).
- **Anatomical Specificity vs. Random Subsets & Sublayer Dissociation:** Contiguous late-layer damping ($L_{12}\dots L_{23}$, $\text{NLL} = 23.78$ at $\alpha=0.20$) exceeds $N=5$ random 12-layer subsets ($15.25 \pm 2.48$) by $+3.44\sigma$. Isolating sublayers reveals that late SwiGLU MLP damping ($\Delta\text{NLL} = +3.46$) degrades lexical calibration more severely than late Attention-only damping ($\Delta\text{NLL} = +2.49$, which retains domain terminology `" long-term potentiation.2"`).
- **Multi-Task Statistical Generalization ($M=10$ Prompts across 5 Task Families, $S=5$ Seeds):** Across Neuroscience, Physics, CS/Mathematics, Causal Reasoning, and Encyclopedic History, state attenuation causes uniform predictive collapse ($\text{NLL} = 23.91 \pm 1.00$, $\Delta\text{NLL} = +21.27 \pm 1.64$), static boundary steering at $L_{11}$ yields $0\%$ recovery ($\text{NLL} = 23.91 \pm 0.92$), and multi-layer dynamic activation patching across $L_{12}\dots L_{23}$ recovers $97.5\%$ of the lost log-likelihood ($\text{NLL} = 3.16 \pm 1.35$, $\Delta\text{NLL} = +0.53 \pm 0.37$, Top-1 accuracy $35.2\%$).
- **Technical Reports & Artifacts:** [docs/EXPERIMENT_06_REPORT.md](docs/EXPERIMENT_06_REPORT.md) | [`experiments/06_qwen_scaling_benchmark.py`](experiments/06_qwen_scaling_benchmark.py) | [`experiments/07_peer_review_controls_qwen.py`](experiments/07_peer_review_controls_qwen.py) | [Scaling JSON](experiments/results/run_qwen05b_scaling_da6b40c5-755f-4475-96dd-a419e3bb001f.json) | [Controls JSON](experiments/results/run_exp07_controls_qwen05b_9d8051f1-e730-412d-a744-b058058662ed.json)

### 5. ComaBench v0.5 (EXP-08 to EXP-16): Causal Integration Topology, Autonomous Homeostasis & Out-of-Sample Subspace Transfer

Extending the benchmark across **three architectural families** (`EleutherAI/pythia-70m`, `EleutherAI/pythia-160m`, `gpt2` 124M, and `Qwen/Qwen2.5-0.5B` 494M), `ComaBench v0.5` establishes three core mechanistic findings documented in [docs/EXPERIMENT_06_REPORT.md](docs/EXPERIMENT_06_REPORT.md):

1. **Functional Recovery and Causal Integration Are Not Equivalent (`EXP-12` to `EXP-14`):**
   - Using localized directional perturbations on the unit hypersphere ($\hat{u} = h / \|h\|_2$), 2D layer-to-layer causal influence matrices ($M_{ij}$), and counterfactual sublayer blockades, we demonstrate that maximal geometric similarity ($\text{CKA} = 1.000$, stepwise cosine coherence $= 1.000$ in a passive identity-freeze control) can coexist with near-zero cross-token causal broadcast ($\text{Broadcast} = 0.0038$ vs. $0.0448$ intact) and zero directional perturbational complexity ($\text{PCI}_{\text{dir}} = 0.0000$).
   - Conversely, restoring internal layers $L_{12}\dots L_{21}$ of `Qwen2.5-0.5B` while keeping terminal layers $L_{22}\dots L_{23}$ attenuated preserves **$93.5\%$ Frobenius similarity (`FrobSim = 0.9354`)** of the internal causal submatrix relative to the intact model while external next-token accuracy drops to **$\text{Top-1} = 0.0\%$** ($\text{NLL} = 15.74$).
2. **Recovery Depends Synergistically on Both Activation Magnitude and Directional Continuity (`EXP-10`, `EXP-11`, `EXP-15`, `EXP-16`):**
   - `AutonomousHomeostaticHook` estimates per-layer semantic activation growth online from upstream unperturbed layers during the same forward pass—requiring **zero prior calibration on an intact run**—and reduces NLL across all four models: from **$7.88 \to 3.38$ in `Pythia-70M`**, **$9.69 \to 3.22$ in `Pythia-160M`**, **$16.01 \to 3.09$ in `GPT-2`**, and **$23.53 \to 2.76$ in `Qwen2.5-0.5B`** ($\text{Pearson } r = 0.9814$ and $\text{FrobSim} = 94.05\%$ on the longitudinal causal matrix $M_{ij}$).
   - On `Qwen2.5-0.5B`, a complete 4-cell $2\times 2$ factorial design (Magnitude $\times$ Direction) reveals a strong non-additive interaction ($\Delta_{\text{int}}\text{Top-1} = +46.6\text{ pp}$, domain-clustered 95% CI: `[37.8%, 56.8%]`): neither norm restoration with scrambled direction ($\text{Top-1} = 0.0\%$) nor preserved direction at collapsed coma norms ($\text{Top-1} = 0.0\%$) recovers function in isolation.
   - Holding layer-by-layer and token-by-token L2 norm distributions strictly invariant (`L16 SemNorm` $= 24.71 \pm 1.85$, `L18 SemNorm` $= 29.09 \pm 2.32$), interrupting and selectively rescuing ($50\%$ and $100\%$) cross-token attention (`Top-1`: $33.7\% \to 43.9\% \to 46.6\%$) or deep MLP transformations (`Rep2`: $35.7\% \to 21.4\% \to 8.9\%$) in $L_{14}\dots L_{18}$ produces progressive, dissociable functional recovery.
3. **Low-Rank ($k=128$) Subspace Identification with Out-of-Sample Causal Transfer (`EXP-15` & `EXP-16`):**
   - In `Qwen2.5-0.5B` ($d_{\text{model}}=896$), we identify a $k=128$ subspace ($14.3\%$ of hidden space dimensions) using exclusively development data (`SEEN_BATTERY`), freeze its orientation matrices $B_\ell \in \mathbb{R}^{896\times 128}$, and apply it **without re-computation** to $10$ held-out OOD prompts (`UNSEEN_OOD_BATTERY`) while leaving the remaining $85.7\%$ of hidden dimensions in deep coma ($\alpha=0.05$).
   - Out-of-sample NLL improves from **$23.16 \to 6.86$** with **$\text{Top-1} = 21.9\%$** and **$\text{Top-5} = 35.1\%$** (and $\text{NLL} = 6.80, \text{Top-1} = 25.3\%$ with 25 disjoint dev prompts; $\text{NLL} = 5.95, \text{Top-1} = 31.8\%, \text{Top-5} = 40.6\%$ at $k=256$).
   - Matched controls of identical dimension ($k=128$) and identical restored L2 norm fail to reproduce the rescue: Haar-random orthonormal subspaces (3 seeds: $\text{NLL} = 15.75\text{--}17.47$), the orthogonal null-space ($\text{NLL} = 15.06$), and the scrambled-state subspace ($\text{NLL} = 14.36$) all yield **$\text{Top-1} = 0.0\%$**. Moreover, the frozen $k=128$ subspace retains rescue capacity across shifted lesion depths ($L_8\dots L_{19}$) and graded/noisy perturbation distributions.
   - **Scripts & Raw JSON Artifacts:** [`10_peer_review_validation_controls.py`](experiments/10_peer_review_validation_controls.py) ([JSON](experiments/results/run_exp10_peer_review_validation_0cd3a32b-78b9-4639-9d47-0e62116eae14.json)) | [`11_cross_arch_autonomous_and_tuned_baselines.py`](experiments/11_cross_arch_autonomous_and_tuned_baselines.py) ([JSON](experiments/results/run_exp11_autonomous_cross_arch_390d8bb0-329c-49cb-9175-b6ebf208ac10.json)) | [`12_functional_recovery_vs_information_integration.py`](experiments/12_functional_recovery_vs_information_integration.py) ([JSON](experiments/results/run_exp12_integration_vs_function_04f05296-e7e2-4691-ac4e-13eb2aee46b8.json)) | [`13_causal_integration_and_perturbational_complexity.py`](experiments/13_causal_integration_and_perturbational_complexity.py) ([JSON](experiments/results/run_exp13_causal_integration_pci_1c2be2f7-f7c5-42c6-97d3-eb0cbf8e0411.json)) | [`14_causal_integration_topology_and_necessity.py`](experiments/14_causal_integration_topology_and_necessity.py) ([JSON](experiments/results/run_exp14_causal_topology_necessity_79d499cc-62bd-4154-baaf-ebd51643df97.json)) | [`15_causal_mediation_and_selective_rescue.py`](experiments/15_causal_mediation_and_selective_rescue.py) ([JSON](experiments/results/run_exp15_causal_mediation_rescue_b6200209-e2ec-4359-ba72-1b1208a892c6.json)) | [`16_subspace_generalization_and_causal_transfer.py`](experiments/16_subspace_generalization_and_causal_transfer.py) ([JSON](experiments/results/run_exp16_subspace_transfer_71d50818-7456-475c-9aa6-7ad1dd7df2c9.json))

---

## 📄 Working Paper Citation

If you use this framework or theoretical architecture in your research, please cite:

```bibtex
@article{abarzua2026sleepingllm,
  title={Project Sleeping LLM: Modeling Disorders of Consciousness via In-Silico Coma Induction and Reawakening Dynamics in Large Language Models},
  author={Abarzua Herrera, Felipe Antonio},
  note={ORCID: 0009-0009-2060-8287},
  year={2026},
  publisher={Zenodo},
  doi={10.5281/zenodo.23536600},
  url={https://doi.org/10.5281/zenodo.23536600}
}
```

---

## 🤝 Contributing & Collaboration

We are in **Phase 0** and actively seeking collaborators across computational neuroscience, machine learning, and neurology. 

- **How to contribute:** Read our [CONTRIBUTING.md](CONTRIBUTING.md) guide for setup, priorities, and co-authorship policy.
- **Open tasks & roadmap:** Check [docs/ROADMAP_AND_ISSUES.md](docs/ROADMAP_AND_ISSUES.md) for prioritized issues.
- **Project Lead:** Felipe Antonio Abarzua Herrera
- **Zenodo Record:** [10.5281/zenodo.23536600](https://doi.org/10.5281/zenodo.23536600)
- **GitHub:** [https://github.com/epilefelipe/sleeping-llm](https://github.com/epilefelipe/sleeping-llm)

## Maintainer

Maintained by Felipe Abarzua ([@epilefelipe](https://github.com/epilefelipe), ORCID [0009-0009-2060-8287](https://orcid.org/0009-0009-2060-8287)).
