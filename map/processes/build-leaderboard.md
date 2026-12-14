---
type: process
status: verified
consumes: ["../objects/comabench/run-records.md", "../objects/metrics/metric-families.md"]
produces: ["../objects/comabench/run-records.md"]
---

# build-leaderboard

Rebuild the ComaBench leaderboard from experiment-18 run files, computing every column from the JSON.

## Input → Movement → Output

Input: `experiments/results/run_exp18_core_*.json` (+ `leaderboard/submissions/*.json`). Movement: validate each record has the required conditions and numeric fields, then compute retained top-1, robustness and regulator gain. Output: `leaderboard/leaderboard.json` and `leaderboard/LEADERBOARD.md`.

## Why this shape

The table must be reproducible from files, so it is generated, never hand-edited. Restricting to EXP-18 and to named conditions keeps the score well-defined and prevents mixing in the pre-correction PCI or oracle-patching numbers.

## Steps

1. Glob EXP-18 run files + submissions (`scripts/build_leaderboard.py`).
2. `validate()`: must be `EXP-18`, must contain `intact` + the four robustness lesions + the three direction-lesion `+regulator` rows, all numeric (`:32`).
3. `row_for()`: compute intact NLL/top-1, retained top-1 per lesion, robustness = mean over `ROBUSTNESS_LESIONS`, regulator gain over `DIRECTION_LESIONS` (`:44`).
4. Write `leaderboard.json` + regenerate `LEADERBOARD.md` (`:72`, header: "do not edit by hand").

## If you change this

- **Hits:** `leaderboard/LEADERBOARD.md`, `leaderboard/leaderboard.json`, the README badge/table.
- **Does not hit:** the experiments (they only *produce* records); metric definitions (columns are derived, not recomputed from raw activations).

## Surfaces

| Surface | Role |
|---|---|
| README / report | read the generated table |
| submissions folder | feeds extra records |

## See

- Objects: [comabench](../objects/comabench/run-records.md), [metrics](../objects/metrics/metric-families.md)
- Source: `scripts/build_leaderboard.py`

Verified 2026-12-09 against `6dc0e23`.
