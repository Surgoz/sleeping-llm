---
type: object
cluster: stress
universe: live
status: verified
entity: src/coma/stress.py
---

# Stress etiologies — clinical-stress inducers

A second lesion family that models mechanism-specific stresses (thalamic gain loss, low-rank bottleneck, axonal shear, burst suppression) rather than a generic residual gain, applied through `induce_stress`.

## Why this shape

Generic damping does not distinguish *which* mechanism fails. Modelling named clinical stresses lets experiments (e.g. EXP-24/25) test whether a recovery operator generalizes across etiologies instead of one tuned factor.

## Shape

- `AThalamicGainHook`: attenuates input drive (thalamic gain).
- `LowRankHook` + `fit_lowrank_bases`: projects hidden state through a rank-k bottleneck.
- `AxonalShearHook`: directional interference of the activation.
- `BurstSuppressionHook` + `burst_schedule`: alternates suppress/burst windows.
- `induce_stress(model, layers, kind, level, seed=42, …)` context manager.

Citations: `src/coma/stress.py:69`, `src/coma/stress.py:89`, `src/coma/stress.py:111`, `src/coma/stress.py:141`, `src/coma/stress.py:168`, `src/coma/stress.py:133`, `src/coma/stress.py:212`

## Connected to

- **owns:** the `stress` `kind` vocabulary (`thalamic_gain`, `lowrank`, `axonal_shear`, `burst_suppression`).
- **owned-by:** [models card](../models/models-and-architectures.md).
- **joins:** [recovery operators](../awakening/recovery-operators.md) and [stimulation](../comabench/run-records.md) in the awakening scorecard.
- **looks-like-but-is-not:** the simpler lesions in `src/coma/hooks.py`; same `layers` concept, different namespace and knobs.

## If you change this

- **Hits:** `experiments/24_stress_conditions_validity.py`, `experiments/25_awakening_scorecard.py` (`induce_stress` at `:107`), `tests/test_stress_validity.py`.
- **Does not hit:** `src/metrics/` (measures outputs), the ComaBench leaderboard (built only from exp18 generic lesions).

## Surfaces

| Surface | Role |
|---|---|
| experiments 24, 25 | call `induce_stress` |
| validity | wraps the closure |

## See

- Source: `src/coma/stress.py`
- Tests: `tests/test_stress_validity.py`

Verified 2026-12-09 against `6dc0e23`.
