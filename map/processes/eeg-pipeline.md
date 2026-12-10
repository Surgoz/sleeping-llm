---
type: process
status: verified
consumes: ["../objects/clinical/eeg-bridge.md", "../objects/metrics/metric-families.md"]
produces: ["../objects/clinical/eeg-bridge.md"]
---

# eeg-pipeline

Put real propofol EEG and lesioned-transformer states on the same axes, then compare them with one paired-effect function.

## Input → Movement → Output

Input: an EEGLAB `.set` recording and a model. Movement: segment the EEG and compute EEG metrics; compute the same activation metrics on model layer states; subtract baselines with `paired_effect`. Output: a comparison report + figure, saved as an EXP-23 run record.

## Why this shape

The translational claim needs the two domains measured identically. Sharing `activation_metrics`/`paired_effect` between `src/clinical/eeg.py` and the model path removes the place where clinical and in-silico numbers could quietly diverge.

## Steps

1. Load recordings: `load_eeglab_set(path)` → `Recording` (`src/clinical/eeg.py:60`; call at `experiments/23_eeg_comparison_propofol.py:65`).
2. Clinical metrics: `eeg_metrics(rec, n_segments=…)` — LZ complexity, spectral slope, PR (`src/clinical/eeg.py:116`).
3. Model-side metrics: `activation_metrics(per_prompt_states, projector)` per layer (`src/clinical/eeg.py:140`, `:102`–`:108`).
4. Paired comparison vs baseline and vs intact: `paired_effect` (`src/clinical/eeg.py:158`, `:82`, `:109`).
5. Save: `new_run`/`save_run` (`experiments/23_…py:143`, `:160`, `:166`); figure `scripts/make_figures.py:221`.

## If you change this

- **Hits:** `experiments/23_eeg_comparison_propofol.py`, `docs/CLINICAL_PIPELINE.md`, `tests/test_clinical_and_stimulation.py`, EXP-23 figure.
- **Does not hit:** the ComaBench leaderboard (EEG is not scored there), lesion/spec code.

## Surfaces

| Surface | Role |
|---|---|
| EXP-23 | runs the comparison |
| clinical pipeline doc | protocol |

## See

- Objects: [clinical](../objects/clinical/eeg-bridge.md), [metrics](../objects/metrics/metric-families.md)
- Protocol: `docs/CLINICAL_PIPELINE.md`
- Source: `experiments/23_eeg_comparison_propofol.py`, `src/clinical/eeg.py`

Verified 2026-12-09 against `6dc0e23`.
