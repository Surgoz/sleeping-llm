# Claim ledger

Each scientific claim, its evidence, and its current status. Update when a claim is
reproduced, retracted, or superseded. Status: **supported** / **historical** / **retracted** / **open**.

| Claim | Evidence | Status | Note |
|---|---|---|---|
| Paired contrast `H_{a,0} - H_{a,d}` isolates the impulse response | PR #1, 90 records, recomputed from `.npz` | supported | `matched_zero == 0`; see handoff `verify_records.py` |
| Old contrast `H_{a,d} - H_{1,0}` mixes lesion effect into "complexity" | PR #1 `summary.csv` (α<1 gives nonzero `unmatched_zero`) | supported | corrected by PR #1 |
| `compute_casali_pci` detects real perturbations at this scale | Qwen3-4B intact pulse → `complexity == 0` (9/9) | **retracted / open** | metric not validated; see issue "validate compute_casali_pci sensitivity / threshold" |
| README dose-response PCI table (Pythia-160M, "Casali cutoff") | generated with old contrast | **historical** | regenerate or label; tag `v0.3-comabench` |
| Adapted PCI (`PCI_LLM`) measures information integration / consciousness and is high when intact, low in "coma" | faithful pipeline (paired contrast + per-source bootstrap, full hidden states) on GPT-2, Qwen2.5-0.5B, Qwen2.5-1.5B: `Spearman(α,PCI)` = −0.57 / −0.83 / −0.97; `gap(1−0.05)` < 0 in all three | **retracted** | direction reverses; score *increases* under damping. See `docs/METRIC_REFRAME.md` |
| `PCI_LLM` is a descriptive Lempel-Ziv complexity of the paired evoked (layer × token) pattern | same runs; Casali normalization unchanged; Qwen3-4B per-layer outlier is confounded | **supported (descriptive only)** | reframed claim; no integration/consciousness interpretation |
| In-silico coma induction reproduces clinical PCI threshold | depends on the retracted claim above | **retracted** | the metric does not move in the clinical direction |
