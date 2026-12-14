# Pillar 5 pipeline: EEG comparison and stimulation analogues

## Scope and limits

This pipeline compares *how the same metrics change* in human EEG and in lesioned transformers.
It does not map EEG channels onto model dimensions, does not claim that a lesioned model is in
a clinical state, and does not derive stimulation parameters for patients. Treat every
correspondence as an operational analogy.

## Data

### Disorders of consciousness (UWS / MCS): blocker
No openly downloadable high-density EEG dataset of UWS/MCS patients was found:
- Chennu et al. 2014 states that access restrictions apply.
- For Chennu et al. 2017 (Brain), only the paper is in the Cambridge repository.
- The Paris/Shanghai/Toulouse cohorts (Communications Biology 2025) list no open download.
- Zenodo record 806176 (Massimini & Laureys, wakefulness/anaesthesia/sleep EEG) has restricted access.

Obtaining patient data needs a data-sharing agreement with a clinical group.

### Used instead: propofol sedation in healthy volunteers
- Chennu, O'Connor, Adapa, Menon & Bekinschtein (2016), PLoS Comput Biol 12:e1004669.
- Dataset: "Research data supporting 'Brain connectivity during propofol sedation'", University of
  Cambridge repository, doi:10.17863/CAM.68959, licence CC BY 2.0 UK.
- 20 volunteers, 91-channel resting EEG at 250 Hz, levels 1 baseline / 2 mild / 3 moderate / 4 recovery
  (`datainfo.mat` column 2). The `.set` files are MATLAB v7.3 (HDF5), read with `h5py`.

Download (≈3.7 GB, kept outside the repository):
```bash
mkdir -p ~/sleeping-llm-data/chennu2016_propofol && cd ~/sleeping-llm-data/chennu2016_propofol
curl -L -o sedation-restingstate.zip \
  "https://api.repository.cam.ac.uk/server/api/core/bitstreams/e94a6722-da5b-4e53-8673-5e8ec106e0f7/content"
unzip -q sedation-restingstate.zip -x "__MACOSX/*" "*.DS_Store"
```

## Metrics (`src/clinical/eeg.py`)
| Metric | EEG | Transformer |
|---|---|---|
| Lempel-Ziv complexity (Schartner et al. 2015) | 1–40 Hz, 2-s segments, 32 evenly spaced channels, 2x decimation | top-64 intact PCs x tokens, one segment per prompt |
| Spectral slope | Welch, 1–40 Hz, all channels | Welch over tokens (cycles/token) |
| Participation ratio | channel covariance | PC covariance |
| Phi_WMS | top-6 PCs, 4x decimated | top-6 PCs over tokens |

Effects are paired `d_z` (same subjects / same prompts). Only the sign and size of a change are
compared; the substrates and units differ. Results: `experiments/23_eeg_comparison_propofol.py`,
tables in `docs/RESULTS_EXP17_23.md`.

To plug in a patient dataset, build `Recording` objects (`data` [channels, samples], `srate`) and
reuse `eeg_metrics` and `paired_effect`; `tests/test_clinical_and_stimulation.py` shows the
synthetic-data path.

## Stimulation analogues (`src/coma/stimulation.py`, experiment 22)
- **tDCS:** constant offset `±a * mean||h|| * u`.
- **tACS:** sinusoidal offset over token position, `a * mean||h|| * sin(2π f t) * u`.

Both are applied at the first lesioned block or at all of them, with `u` random or the
intact-minus-lesioned mean direction. Selection uses the TRAIN prompts and evaluation the TEST prompts.
