---
type: process
status: verified
consumes: ["../objects/metrics/metric-families.md", "../objects/comabench/run-records.md"]
produces: ["../objects/comabench/run-records.md"]
---

# measure-benchmark

Turn a (possibly lesioned) model into metrics plus one saved, provenance-stamped run record.

## Input → Movement → Output

Input: a loaded model, tokenizer, and a condition set. Movement: load the benchmark data once, run behaviour/reasoning/PCI/phi/criticality per condition, assemble a `record`. Output: `save_run(...)` writes `experiments/results/run_<prefix>_<uuid>.json`.

## Why this shape

Results are only trustworthy if the config, seeds, git HEAD and environment travel *with* them. `new_run`/`save_run` make provenance structural instead of a forgotten step; a later leaderboard or figure can then be rebuilt from files alone.

## Steps

1. Load data once: `load_benchmarks(...)`, reasoning sets (`src/metrics/benchmarks.py:45`, `src/metrics/reasoning.py`).
2. Open a record with all config incl. seeds: `new_run(experiment, __file__, {...})` (`src/comabench/records.py:59`); e.g. `experiments/21_…py:171`.
3. Per condition: apply lesion (see [induce-lesion](induce-lesion.md)), then run `run_benchmarks`, `run_reasoning`, `paired_pci`/`compute_casali_pci`, `phi_wms`, `compute_criticality_index` (`src/metrics/benchmarks.py:156`, `src/metrics/evoked.py:170`, `src/metrics/integration.py:56`, `src/metrics/criticality.py:72`).
4. Write results into `record["results"][condition]`; free memory between models (`free_memory`, `src/comabench/models.py:25`).
5. `save_run(record, prefix)` writes one JSON, never overwriting (`src/comabench/records.py:72`).

## If you change this

- **Hits:** `scripts/build_leaderboard.py` (reads exp18 keys), `scripts/make_figures.py` (reads keys), `scripts/summarize_results.py`, `tests/*` that assert result keys.
- **Does not hit:** hook mechanics; the architecture adapter.

## Surfaces

| Surface | Role |
|---|---|
| experiments | run the sequence |
| leaderboard / figures | consume the JSON |

## See

- Objects: [metrics](../objects/metrics/metric-families.md), [comabench](../objects/comabench/run-records.md), [models](../objects/models/models-and-architectures.md)
- Source: `src/comabench/records.py`, `experiments/21_metrics_benchmarks_phi_criticality.py`

Verified 2026-12-09 against `6dc0e23`.
