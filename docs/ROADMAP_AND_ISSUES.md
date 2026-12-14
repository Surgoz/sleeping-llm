# Project Sleeping LLM: GitHub Issues & Task Roadmap 📋

This document outlines completed scientific milestones and ready-to-open GitHub Issues for contributors and collaborators.

---

## 🏆 Completed Scientific Milestones (ComaBench v0.3 – v0.5)

- [x] **Casali 2D Spatiotemporal PCI Algorithm** (`src/metrics/pci.py`): Full spatial-temporal normalization $C \times T$ with non-parametric empirical noise thresholding ($\theta_{p99}$).
- [x] **Dose-Response $\alpha$-Sweep**: 10-point fine-grained ablation ($\alpha \in [1.0, 0.0]$) mapping $PCI(\alpha)$, $PPL(\alpha)$, and $Acc(\alpha)$.
- [x] **Cross-Architecture Validation**: Validated on OpenAI GPT-2 (124M), EleutherAI Pythia-70M, Pythia-160M, and Qwen2.5-0.5B (494M).
- [x] **Anatomical Controls**: Early vs. Late damping double dissociation and random-subset controls.
- [x] **Neuromodulatory & Re-ignition Demarcation**: Difference-in-means steering vs. isotropic sham control, clearly delineating the limits of static in-silico DBS.
- [x] **MIT License Declaration & Release Tag `v0.3-comabench`**.
- [x] **Modern Architecture Scaling (`Qwen/Qwen2.5-0.5B`) & Causal Rescue (`v0.4`)**: Validated 24-layer SwiGLU/RMSNorm scaling, Intervention Type A vs. Type B carrier preservation, stochastic attractor stability, and multi-domain dynamic activation patching (`experiments/06_qwen_scaling_benchmark.py`, `experiments/07_peer_review_controls_qwen.py`).
- [x] **Autonomous Homeostatic Regulation, 2D Causal Topology ($M_{ij}$) & Out-of-Sample Low-Rank ($k=128$) Subspace Transfer (`v0.5`, `EXP-08` to `EXP-16`)**: Demonstrated calibration-free online recovery across 3 architectural families, dissociation between internal causal topology (`FrobSim = 93.5%`) and terminal linguistic readout (`Top-1 = 0%`), $2\times 2$ synergistic interaction between norm and direction (`+46.6 pp` Top-1), norm-locked selective sublayer rescue, and out-of-sample transfer of a frozen $k=128$ ($14.3\%$ hidden dims) subspace (`docs/EXPERIMENT_06_REPORT.md`).

---

## 🚀 Active Roadmap Issues

### Issue #1: [Pillar 6 / Epistemology] Sleeping Beauty Credence Benchmark
* **Labels:** `epistemology`, `decision theory`, `Pillar 6`
* **Description:**  
  Evaluate output logits and perplexity of an LLM prompted with self-locating temporal queries after dormant context sessions.  
  **Deliverable:** Quantify whether the model exhibits Halfer ($P=1/2$) or Thirder ($P=1/3$) credences under stateless amnesic re-awakening.
* **Target files:** `src/epistemology/beauty_experiment.py`.

---

### Issue #2: [Engineering] Interactive Google Colab Notebook
* **Labels:** `documentation`, `onboarding`, `good first issue`
* **Description:**  
  Create an end-to-end interactive Jupyter Notebook (`tutorials/01_quickstart_colab.ipynb`) with an "Open in Colab" badge in `README.md`. Allows researchers to run ComaBench v0.3 on a free T4 GPU in their browser.
