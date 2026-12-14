---
type: process
status: verified
consumes: ["../objects/lesions/lesion-hooks.md", "../objects/awakening/recovery-operators.md"]
produces: ["../objects/metrics/metric-families.md"]
---

# apply-recovery

Attach a recovery operator to a lesioned model and measure whether the metrics come back — compared against a `sham`.

## Input → Movement → Output

Input: a model + a lesion condition. Movement: inside the lesion block, attach one intervention (regulator / resonance / recurrence / steering / tfus) and run the same metrics. Output: restored-condition metrics beside the lesioned baseline in a run record.

## Why this shape

A recovery only means something relative to the lesion that caused the loss and to a `sham` that does nothing. Requiring both, and scoring on train→test, prevents the "recovery" that merely cancels a damping factor by construction (the ghost flagged in `README.md:11`).

## Steps

1. Establish the intact reference and train/test batteries (`experiments/25_awakening_scorecard.py:181`).
2. Grid each intervention on TRAIN NLL, pick the best setting (`:203`).
3. Inside `induce_coma(...)` (`:104`) / `induce_stress(...)` (`:107`), attach the operator: `recurrent_feedback` (`:129`), `AdditiveSteeringHook` via `diff_in_means` (`:131`), `StochasticResonanceHook`, `AutonomousHomeostaticHook`.
4. Score the best setting on TEST against `sham` (`INTERVENTIONS`, `:75`).
5. Save via `new_run`/`save_run` (`:57`); figure: `scripts/make_figures.py:81` (`fig_exp18`).

## If you change this

- **Hits:** `experiments/08..19`, 22, 25; leaderboard regulator-gain column (`scripts/build_leaderboard.py` `DIRECTION_LESIONS`); `tests/test_awakening_pillars.py`.
- **Does not hit:** the pure lesion definitions, the metric math.

## Surfaces

| Surface | Role |
|---|---|
| EXP-25 scorecard | grids operators over lesions |
| leaderboard | reads regulator gain for direction lesions |

## See

- Objects: [awakening](../objects/awakening/recovery-operators.md), [lesions](../objects/lesions/lesion-hooks.md), [stress](../objects/stress/stress-etiologies.md)
- Correction: `docs/REPORT_EXP17_23.md`
- Source: `experiments/25_awakening_scorecard.py`

Verified 2026-12-09 against `6dc0e23`.
