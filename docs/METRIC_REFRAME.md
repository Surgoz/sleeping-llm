# Metric reframe: what `PCI_LLM` may and may not be claimed to measure

> **Status (2026-12-09).** This document records an empirical retraction of the
> strongest interpretation of the in-silico PCI and replaces it with the narrower claim
> the artifacts actually support. It supersedes the "Measuring Consciousness In-Silico"
> framing in the README and in the pillar table.

## The claim being retracted

The project previously presented the adapted Perturbational Complexity Index
(`PCI_LLM`, `src/metrics/pci.py`) as a measure of *internal information integration*
in a transformer, and read the intact model (α=1) as "conscious" and the damped model
(α→0) as "comatose", mirroring clinical Casali PCI. The operational test of that
reading is:

> **H:** `PCI_LLM` is high when integration is intact (α=1) and decreases monotonically
> as the residual stream is damped (α→0), i.e. `Spearman(α, PCI) > 0` and
> `PCI(1) − PCI(0.05) > 0`.

## What was measured

Two corrections were applied before testing H, so that the test is not confounded:

1. **Paired contrast (PR #1).** The evoked response is
   `H(α, pulse) − H(α, no pulse)`, measured under the same active hooks. The legacy
   `H(α, pulse) − H(1, no pulse)` mixed the lesion effect into the score (see
   `docs/PAIRED_RESPONSE_CONTROLS.md`).
2. **Faithful Casali binarization.** Full hidden states `[layers, tokens, d_model]` are
   captured; the baseline is an embedding-jitter null; the threshold per layer is the
   99th percentile of the per-layer *bootstrap max-statistic* over baseline
   realizations (Casali's rule), not one global scalar. Normalization is
   `PCI = LZ·log2(L) / (L·H)` with the ≤1.5% occupancy zero-rule, unchanged.

Both the repository's current binarization (global p99) and the faithful one were run on
the same pipelines. Models that fit the local 4 GB GPU were tested end to end
(`faithful_pci_test.py`):

| model | faithful `Spearman(α, PCI)` | faithful `gap = PCI(1)−PCI(0.05)` | repo global `Spearman` |
|---|---:|---:|---:|
| GPT-2 | −0.57 | −0.012 | −0.63 |
| Qwen2.5-0.5B | −0.83 | −0.192 | −0.92 |
| Qwen2.5-1.5B | −0.97 | −0.299 | −1.00 |

**Every model moves the wrong way**: the score *increases* as integration is damped, and
the reversal strengthens with scale. The earlier GPT-2 (ρ≈−0.96) and Qwen2.5-0.5B
(ρ≈−0.99) results under the repo metric are consistent with this.

The one positive-direction number (Qwen3-4B, per-layer threshold, ρ=+0.58) comes from the
PR's **aggregated** `[layers, tokens]` norm artifacts under a different threshold — not
from the full-hidden-state faithful pipeline — and its curve is a cliff (≈0.5 flat, then
0 at α≤0.2), not a graded index. Qwen3-4B fp16 (~8 GB) does not fit the local GPU, so it
could not be re-run through the faithful pipeline. It is treated as a confounded outlier,
not as evidence of a scale turnaround.

## The claim that replaces it

`PCI_LLM`, as implemented, is a **descriptive, reproducible complexity statistic of a
controlled perturbation response over the (layer × token) pattern**. Concretely it
measures how compressible the statistically significant part of an impulse-evoked
response is, after a fixed amplitude and timing, under a fixed damping setting.

It is **not** claimed to be, and these data do not support calling it:

- a measure of information integration, Φ, or the Global Neuronal Workspace;
- a marker of "consciousness" or a coma/awakening discriminator;
- monotone in residual-stream integration (the measured slope is negative);
- validated at clinical scale (matrix is 36×14 cells vs ~100 sources × hundreds of samples).

These are distinctions of *interpretation*, not of implementation: the code and the paired
contrast are unchanged and correct; only the consciousness/integration reading is withdrawn.

## What remains valid and useful

- **Paired evoked-response measurement** (`src/metrics/evoked.py`) — corrects a real bug;
  verified (`matched_zero == 0`, 90/90 records).
- **Model-agnostic lesion/impulse/pulse instrumentation** (`src/coma/`) — a reusable
  testbed for controlled perturbation-response experiments.
- **A dose–response harness** that can rank binarizations and normalize complexity; the
  open question of which threshold (if any) yields a graded, model-robust, clinically
  meaningful index is now an explicit, well-posed empirical question rather than an
  assumed result.

## Recommended wording (drop-in replacements)

- Executive summary, item 2, replace
  "adapt PCI to measure internal information integration ($\text{PCI}_\text{LLM}$)"
  with
  "compute a reproducible Lempel-Ziv complexity of the paired impulse-evoked response
  over layer × token patterns (a descriptive perturbation statistic, **not** a validated
  integration or consciousness index; see `docs/METRIC_REFRAME.md`)."

- Pillar table, Pillar 2, replace
  "Adapting the Perturbational Complexity Index (PCI_LLM) ... over internal latent
  trajectories"
  with
  "Characterizing the compressibility of paired perturbation responses over layer × token
  patterns, with its interpretation as a consciousness proxy explicitly withheld until a
  graded, model-robust validation exists."

## How the strong claim could be revived (future work)

A defensible consciousness-proxy claim would need, at minimum: (i) full hidden states and
a real pre-stimulus baseline (not computational jitter); (ii) a binarization whose output
is graded, not a cliff; (iii) the hypothesised direction reproduced across several model
families *and* scales with pre-registered analysis; and (iv) a positive control in which
an independent integration measure co-varies with the score. None of these holds today.
