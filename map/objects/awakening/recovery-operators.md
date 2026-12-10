---
type: object
cluster: awakening
universe: live
status: verified
entity: src/awakening/
---

# Recovery operators — "re-ignition" interventions

The interventions a lesioned model can be wrapped with: homeostatic regulators, feedback/recurrence, stochastic resonance, criticality, and representation steering (in-silico DBS). They are operators, not claims — see the ghost note below.

## Why this shape

Each recovery idea is an independent attachable operator behind the same hook pattern, so the awakening scorecard (EXP-25) can grid-search them over lesion types and compare fairly against a `sham`.

## Shape

- Homeostasis: `AutonomousHomeostaticHook`, `AdaptiveAutonomousHomeostaticHook`, `BlindHomeostaticNormHook`, `CalibratedHomeostaticHook`, `InternalResidualBypassBridge`, `calibrate_layer_norm_ratios`.
- Dynamics: `CriticalityLayer` (nn.Module, `src/awakening/criticality.py:22`), `recurrent_feedback` (context manager, `src/awakening/recurrence.py:37`), `StochasticResonanceHook` (`src/awakening/resonance.py:34`).
- Steering/DBS: `SteeringVector`, `ActivationSteeringHook`, `diff_in_means`, `caa_vectors`, `AdditiveSteeringHook`, `PatchingHook`, `attach_hooks`/`detach_hooks`, `GPT2ResidSAE`, `sae_diff_vector`.
- All re-exported from `src/coma/hooks.py` for backward compatibility with experiments 08–16.

Citations: `src/awakening/homeostasis.py:100`, `src/awakening/homeostasis.py:138`, `src/awakening/homeostasis.py:227`, `src/awakening/steering_methods.py:57`, `src/awakening/steering_methods.py:99`, `src/awakening/steering_methods.py:138`

## Connected to

- **owns:** the `INTERVENTIONS` vocabulary used by EXP-25 (`sham, regulator, resonance, recurrence, steering, tfus`).
- **owned-by:** [models card](../models/models-and-architectures.md), [lesion hooks](../lesions/lesion-hooks.md) (wrap them).
- **joins:** [apply-recovery process](../../processes/apply-recovery.md), stimulation hooks in `src/coma/stimulation.py`.
- **looks-like-but-is-not:** a proven cure. **Ghost:** the repo's `README.md:11` warns the "autonomous homeostatic recovery" cancels residual damping *by construction* and does not recover direction-changing lesions; the "97.5%" patching result used oracle healthy states. Cite `docs/REPORT_EXP17_23.md`, not the old headline.

## If you change this

- **Hits:** `experiments/08..19_*.py`, `experiments/25_awakening_scorecard.py` (imports at `:47`–`:50`), `experiments/22_tdcs_tacs_stimulation.py`, `tests/test_awakening_pillars.py`, `tests/test_steering.py`.
- **Does not hit:** core lesion hooks (they are wrapped, not modified), the leaderboard (exp18 uses the regulator but through condition strings).

## Surfaces

| Surface | Role |
|---|---|
| awakening scorecard (EXP-25) | grids operators |
| steering experiments | read/add/apply vectors |
| lesion experiments 08–19 | attach as context managers |

## See

- Source: `src/awakening/`
- Correction: `docs/REPORT_EXP17_23.md`
- Tests: `tests/test_awakening_pillars.py`, `tests/test_steering.py`

Verified 2026-12-09 against `6dc0e23`.
