# Effects — change-impact index

A catalog, not a waterfall copy. "If you are changing X, open these cards." If this index and a card disagree, fix the card.

## Inside the tree

| If you change… | Open |
|---|---|
| the architecture contract (`ArchitectureSpec`, `resolve_architecture`) | [models card](../objects/models/models-and-architectures.md) → then [induce-lesion](../processes/induce-lesion.md) and [apply-recovery](../processes/apply-recovery.md) |
| a lesion hook signature or `induce_coma(kind=...)` | [lesions card](../objects/lesions/lesion-hooks.md) → [apply-recovery](../processes/apply-recovery.md), every `experiments/*` that passes `--conditions` |
| a metric definition (`pci`, `evoked`, `integration`, `criticality`) | [metrics card](../objects/metrics/metric-families.md) → [measure-benchmark](../processes/measure-benchmark.md) → [build-leaderboard](../processes/build-leaderboard.md) (column meaning) |
| `new_run`/`save_run` record shape | [comabench card](../objects/comabench/run-records.md) → **every** `experiments/*.py` and `scripts/build_leaderboard.py:32` validate() |
| a recovery operator in `src/awakening/` | [awakening card](../objects/awakening/recovery-operators.md) → [apply-recovery](../processes/apply-recovery.md) |
| the jobs runner / GPU gating | [run-jobs](../processes/run-jobs.md) → every `jobs.json` |
| the EEG loader or clinical metrics | [clinical card](../objects/clinical/eeg-bridge.md) → [eeg-pipeline](../processes/eeg-pipeline.md) |
| the credence/scoring logic | [epistemology card](../objects/epistemology/sleeping-beauty.md) → experiments 20 and 26 |

## Pointing INTO the tree from outside (ask the owner, not visible here)

The map cannot see these; nothing in the tree references them. Confirm before moving/renaming:
- the Colab notebook `notebooks/comabench_colab.ipynb` (pins code paths by string),
- the Zenodo DOI / `docs/whitepaper.pdf` (public artifact referencing results),
- any local `jobs.json` outside the repo,
- CI or scheduled runs that call `scripts/run_jobs.py` by absolute path.
