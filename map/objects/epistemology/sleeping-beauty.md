---
type: object
cluster: epistemology
universe: live
status: verified
entity: src/epistemology/
---

# Sleeping Beauty — self-locating credence

The Pillar-6 epistemology harness: prompts a stateless model with Sleeping-Beauty / temporal-memory / calibration items and scores its probability assignments (Halfer vs Thirder, calibration error) upon "re-awakening".

## Why this shape

Self-locating belief is a decision-theory question, not a capability one, so it gets its own module and its own item sets rather than reusing behavioural benchmarks. Probabilities are read from letter-token logits, so the score is well-defined and comparable across models.

## Shape

- `SleepingBeautyExperiment` (orchestrator).
- `MCItem`; `sleeping_beauty_items`, `temporal_memory_items`, `calibration_items`.
- `letter_token_ids`, `option_probabilities` (softmax over A/B/C letters), `calibration_summary` (binned reliability).
- Used by experiments 20 (`sleeping_beauty_credence`) and 26 (`reawakening_credence`).

Citations: `src/epistemology/beauty_experiment.py:11`, `src/epistemology/credence.py:30`, `src/epistemology/credence.py:43`, `src/epistemology/credence.py:151`, `src/epistemology/credence.py:177`

## Connected to

- **owns:** the credence item sets and the calibration scoring.
- **owned-by:** [models card](../models/models-and-architectures.md).
- **joins:** [metrics card](../metrics/metric-families.md) (shares logit/scoring conventions), [measure-benchmark process](../../processes/measure-benchmark.md).
- **looks-like-but-is-not:** the project name "Sleeping LLM"; that is the whole repo, this is the decision-theory pillar.

## If you change this

- **Hits:** `experiments/20_sleeping_beauty_credence.py`, `experiments/26_reawakening_credence.py`, `tests/test_beauty.py`.
- **Does not hit:** lesion/recovery hooks (operate on activations only), the ComaBench leaderboard (credence is not on it).

## Surfaces

| Surface | Role |
|---|---|
| EXP-20, EXP-26 | build items, score credences |
| figures script | plots credence distributions |

## See

- Source: `src/epistemology/`
- Theory: `brain/theories/sleeping_beauty.md`
- Tests: `tests/test_beauty.py`

Verified 2026-12-09 against `6dc0e23`.
