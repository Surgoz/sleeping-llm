---
type: object
cluster: metrics
universe: live
status: verified
entity: src/metrics/
---

# Metric families — how "consciousness" and capability are measured

Every measurement the project reports: perturbational complexity (PCI), information integration (`phi_wms`), attention ignition, the paired/corrected evoked PCI, dynamical criticality, and behavioural benchmarks.

## Why this shape

Each metric is a pure function over hidden-state trajectories or text, so it can be applied identically to a lesioned transformer and to clinical EEG. The **paired** evoked measurement exists specifically to remove the lesion effect that the pre-EXP-17 PCI mixed in.

## Shape

- PCI: `lempel_ziv_76`, `compute_casali_pci` (2D spatiotemporal), `compute_pci` (`src/metrics/pci.py:14`, `:99`, `:162`).
- Evoked/paired (corrected): `Impulse`, `paired_evoked_response`, `paired_pci`, `intact_hidden_states` (`src/metrics/evoked.py:36`, `:121`, `:170`, `:147`).
- Integration: `phi_wms`, `phi_wms_for_layer` (`src/metrics/integration.py:56`, `:87`).
- Ignition: `record_head_writes`, `attention_ignition` (`src/metrics/ignition.py:35`, `:68`).
- Criticality: `compute_criticality_index`, `classify_dynamical_regime`, `avalanche_sizes` (`src/metrics/criticality.py:72`, `:95`, `:157`).
- Behaviour: `run_benchmarks` (lambada/hellaswag/arc/wikitext), `run_reasoning` (mmlu/gsm8k) (`src/metrics/benchmarks.py:156`, `src/metrics/reasoning.py:85`).

## Connected to

- **owns:** the numbers that enter run records and the leaderboard columns.
- **owned-by:** [models card](../models/models-and-architectures.md) (needs hidden states).
- **joins:** [measure-benchmark process](../../processes/measure-benchmark.md), [clinical bridge](../clinical/eeg-bridge.md) (shares `activation_metrics`/`paired_effect`), [epistemology](../epistemology/sleeping-beauty.md) (uses `option_probabilities`).
- **looks-like-but-is-not:** the clinical `eeg_metrics` (different input: real EEG). `PCI` (clinical Casali) vs `PCI_LLM` (adapted); the corrected paired variant lives in `evoked.py`, not in `pci.py`.

## If you change this

- **Hits:** every `experiments/*.py` that reports metrics; `scripts/make_figures.py` (plot columns); `scripts/build_leaderboard.py` (column semantics, `:32`); `tests/test_pci.py`, `test_new_metrics.py`, `test_criticality.py`, `test_evoked.py`, `test_benchmarks.py`.
- **Does not hit:** hook mechanics (`src/coma/`) — they only shape activations; run-record *shape* (`records.py`) unless you add/rename a result key.

## Surfaces

| Surface | Role |
|---|---|
| experiments | compute + save into run records |
| leaderboard builder | reads named result keys |
| figures script | reads result keys |

## See

- Source: `src/metrics/`
- Tests: `tests/test_pci.py`, `tests/test_evoked.py`, `tests/test_benchmarks.py`

Verified 2026-12-09 against `6dc0e23`.
