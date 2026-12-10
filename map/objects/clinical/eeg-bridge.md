---
type: object
cluster: clinical
universe: live
status: verified
entity: src/clinical/eeg.py
---

# EEG bridge — the clinical↔model comparison layer

Loads real EEGLAB recordings, computes EEG-domain metrics (Lempel-Ziv complexity, spectral slope, participation ratio) and the same activation metrics on model states, so clinical and in-silico conditions are compared with one paired-effect function.

## Why this shape

The project's claim is only as good as its ability to put a comatose patient's EEG and a lesioned transformer on the *same* axis. One module owns both sides and one `paired_effect` computes the shared comparison, so the two domains cannot silently drift apart.

## Shape

- `Recording` (label + channel data); `load_eeglab_set` / `_load_eeglab_v73` (reads `.set`, incl. v7.3).
- `lzc_schartner`, `spectral_slope`, `participation_ratio`, `segment`, `eeg_metrics`.
- `activation_metrics` (model states), `paired_effect`, `effect_direction`.

Citations: `src/clinical/eeg.py:37`, `src/clinical/eeg.py:60`, `src/clinical/eeg.py:84`, `src/clinical/eeg.py:94`, `src/clinical/eeg.py:116`, `src/clinical/eeg.py:140`, `src/clinical/eeg.py:158`

## Connected to

- **owns:** the EEG-domain metric definitions and the paired clinical-vs-model comparison.
- **owned-by:** none.
- **joins:** [metrics card](../metrics/metric-families.md) (shares the PCA projector / paired logic), [eeg-pipeline process](../../processes/eeg-pipeline.md).
- **looks-like-but-is-not:** `src/metrics/` — those operate on transformer trajectories only; this adds the clinical input path.

## If you change this

- **Hits:** `experiments/23_eeg_comparison_propofol.py` (imports at `:37`), `tests/test_clinical_and_stimulation.py`, `docs/CLINICAL_PIPELINE.md`.
- **Does not hit:** transformer-only metrics, the ComaBench leaderboard (EEG is not on it), lesion/spec code.

## Surfaces

| Surface | Role |
|---|---|
| EXP-23 | loads recordings, computes paired effects |
| clinical pipeline doc | describes the protocol |

## See

- Source: `src/clinical/eeg.py`
- Protocol: `docs/CLINICAL_PIPELINE.md`
- Tests: `tests/test_clinical_and_stimulation.py`

Verified 2026-12-09 against `6dc0e23`.
