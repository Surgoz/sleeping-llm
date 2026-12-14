# Objects — the nouns

One card per cluster. Each card covers the cluster's key type(s), cites the owning file, and gives a first-order change waterfall. Open the cluster you need; do not read all of them.

| Cluster | Card | Holds |
|---|---|---|
| models | [models-and-architectures.md](models/models-and-architectures.md) | `ArchitectureSpec`, `resolve_architecture`, `LoadedModel`, `load_model` |
| lesions | [lesion-hooks.md](lesions/lesion-hooks.md) | `ComaHook`, `SublayerDampingHook`, `AttentionHeadClampHook`, `NormPreservingComaHook`, noise/quant, `induce_coma` |
| stress | [stress-etiologies.md](stress/stress-etiologies.md) | `AThalamicGainHook`, `LowRankHook`, `AxonalShearHook`, `BurstSuppressionHook`, `induce_stress` |
| awakening | [recovery-operators.md](awakening/recovery-operators.md) | homeostasis hooks, `CriticalityLayer`, `recurrent_feedback`, `StochasticResonanceHook`, steering/SAE |
| metrics | [metric-families.md](metrics/metric-families.md) | PCI, integration (`phi_wms`), ignition, evoked (paired PCI), criticality, benchmarks, reasoning |
| clinical | [eeg-bridge.md](clinical/eeg-bridge.md) | `Recording`, `load_eeglab_set`, `eeg_metrics`, `activation_metrics`, `paired_effect` |
| epistemology | [sleeping-beauty.md](epistemology/sleeping-beauty.md) | `SleepingBeautyExperiment`, credence/calibration |
| comabench | [run-records.md](comabench/run-records.md) | `new_run`/`save_run`/`environment`, language battery, stimulation hooks |

Each cluster's `_index.md` is generated: `python -I _tools/index.py objects/<cluster>`.
