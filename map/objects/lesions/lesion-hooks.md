---
type: object
cluster: lesions
universe: live
status: verified
entity: src/coma/hooks.py
---

# Lesion hooks — the "coma" inducers

Forward hooks that degrade a model's residual stream in distinct, named ways, plus `induce_coma`, the context manager that applies and guarantees removal of any of them.

## Why this shape

Each etiology is a separate hook with one knob, so "residual damping" vs "attention-head clamping" vs "direction scramble" stay comparable and composable. `induce_coma` is the single entry point so experiments never manage hook lifetimes by hand.

## Shape

- `ComaHook` (aka `ResidualDampingHook`): `h_out = alpha*h_out (+ noise)`.
- `SublayerDampingHook` (`update`): scales attention/MLP out, skips the residual path.
- `AttentionHeadClampHook` (`heads`): scales selected heads at the attention-out projection (0 = ablation).
- `NormPreservingComaHook` (`scramble`): permutes features, restores per-token norm (direction lesion, norm intact).
- `RelativeDirectionalNoiseHook` (`noise`), `UniformActivationQuantizationHook` (`quant`).
- `induce_coma(model, layers, kind, alpha=…, heads=…, …)` applies via the adapter as a context manager.

Citations: `src/coma/hooks.py:69`, `src/coma/hooks.py:91`, `src/coma/hooks.py:103`, `src/coma/hooks.py:140`, `src/coma/hooks.py:163`, `src/coma/hooks.py:184`, `src/coma/hooks.py:236`

## Connected to

- **owns:** the `kind` vocabulary used by every experiment's `--conditions` / lesion argument.
- **owned-by:** [models card](../models/models-and-architectures.md) (consumes `ArchitectureSpec`).
- **joins:** recovery operators in `src/awakening/` (they wrap a lesioned model), stimulation (`src/coma/stimulation.py`), validity (`src/coma/validity.py`).
- **looks-like-but-is-not:** `src/coma/stress.py` is a *separate* family of clinical etiologies (thalamic gain, low-rank, axonal shear, burst suppression) — see [stress card](../stress/stress-etiologies.md); do not conflate the `kind` namespaces.

## If you change this

- **Hits:** `experiments/*.py` that pass `kind=`, `--conditions`, `--lesions`; the [apply-recovery process](../../processes/apply-recovery.md); `tests/test_coma_hooks.py`; `src/coma/validity.py` (wraps a lesion closure).
- **Does not hit:** metric math (`src/metrics/`) — it measures outputs regardless of lesion kind; the leaderboard logic (reads condition *strings* from exp18 records).

## Surfaces

| Surface | Role |
|---|---|
| experiments | call `induce_coma(...)` |
| recovery hooks | attach alongside a lesion |
| validity checks | wrap a lesion closure |

## See

- Source: `src/coma/hooks.py`
- Tests: `tests/test_coma_hooks.py`

Verified 2026-12-09 against `6dc0e23`.
