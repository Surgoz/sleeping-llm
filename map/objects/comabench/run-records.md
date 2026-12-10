---
type: object
cluster: comabench
universe: live
status: verified
entity: src/comabench/
---

# ComaBench harness — run records, model loading, stimulation

The benchmark plumbing: model loading (`LoadedModel`), provenance-carrying run records, the shared language battery, and the non-invasive stimulation hooks (tDCS/tACS/tFUS).

## Why this shape

Every number in `experiments/results/` must be reproducible: `new_run` stamps git HEAD, dirty-worktree flag, environment and config (including seeds); `save_run` writes one JSON per UUID and never overwrites. This is what makes the leaderboard auditable.

## Shape

- Records: `new_run` (header with git/env/config), `save_run` (one `run_<prefix>_<uuid>.json`), `environment`, `_git_state` (`src/comabench/records.py:59`, `:72`, `:29`, `:18`).
- Models: `LoadedModel`, `load_model`, `free_memory` (`src/comabench/models.py:17`, `:40`, `:25`).
- Language: `continuation_metrics`, `battery_metrics`, `bootstrap_ci`, `greedy_sample` (`src/comabench/language.py:10`, `:26`, `:36`, `:47`).
- Stimulation: `TDCSHook`, `TACSHook`, `TFUSHook`, `random_direction` (`src/coma/stimulation.py:52`, `:63`, `:74`, `:92`).

## Connected to

- **owns:** the on-disk run-record schema (`experiments/results/*.json`) and the stimulation operators.
- **owned-by:** [models card](../models/models-and-architectures.md) (loading).
- **joins:** every experiment (calls `new_run`/`save_run`), [build-leaderboard process](../../processes/build-leaderboard.md) (consumes exp18 records), [run-jobs process](../../processes/run-jobs.md).
- **looks-like-but-is-not:** the metrics themselves; records store results, they do not compute them.

## If you change this

- **Hits:** **every** `experiments/*.py` (import `new_run`/`save_run`/`load_model`), `scripts/build_leaderboard.py:32` `validate()`, `scripts/summarize_results.py`, `leaderboard/leaderboard.json`, `tests/test_new_metrics.py` (records round-trip), the Colab notebook.
- **Does not hit:** hook semantics and metric math; those produce the values, records only persist them.

## Surfaces

| Surface | Role |
|---|---|
| experiments | write run records |
| leaderboard builder | reads exp18 records |
| summarize/figure scripts | read records |

## See

- Source: `src/comabench/`, `src/coma/stimulation.py`
- Tests: `tests/test_new_metrics.py`, `tests/test_clinical_and_stimulation.py`

Verified 2026-12-09 against `6dc0e23`.
