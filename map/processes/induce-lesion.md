---
type: process
status: verified
consumes: ["../objects/models/models-and-architectures.md"]
produces: ["../objects/lesions/lesion-hooks.md"]
---

# induce-lesion

Wrap a loaded model in a lesion hook for the duration of one forward pass, then guarantee removal.

## Input → Movement → Output

Input: a HuggingFace model plus a spec. Movement: `induce_coma` resolves the architecture, builds the requested hooks on the named layers, registers them, and yields. Output: the model runs under the lesion; on exit every hook is removed.

## Why this shape

Hooks are stateful and leak if not removed; a wrong or overlapping hook silently corrupts every later measurement. The context-manager contract makes "lesion applied only inside this block" the only way to use it, and removal automatic on exception.

## Steps

1. Resolve the hookable parts once: `resolve_architecture(model)` → `ArchitectureSpec` (`src/coma/adapter.py:79`).
2. Choose the lesion kind: `residual`, `update`, `heads`, `scramble`, `noise`, `quant` (`src/coma/hooks.py:14`–`:37`).
3. `induce_coma(model, layers, kind=…, alpha=…, heads=…, noise_std=…)` builds the matching hook via `_build_lesion_hooks` (`src/coma/hooks.py:236`, `:205`).
4. Inside the `with`, run the forward pass / metric. Experiments cite it e.g. `experiments/21_metrics_benchmarks_phi_criticality.py:132`.
5. On block exit, all hooks remove themselves (`_ForwardHook.remove`, `src/coma/hooks.py:61`).

## If you change this

- **Hits:** every experiment that passes `kind=`/`--conditions`; the validity wrapper (`src/coma/validity.py:91`); `tests/test_coma_hooks.py`.
- **Does not hit:** the metric definitions (they only see the output), run-record shape.

## Surfaces

| Surface | Role |
|---|---|
| experiments | enter the `with` block |
| validity checks | wrap the closure |
| recovery operators | attach inside/around the block |

## See

- Objects: [models](../objects/models/models-and-architectures.md), [lesions](../objects/lesions/lesion-hooks.md), [stress](../objects/stress/stress-etiologies.md)
- Source: `src/coma/hooks.py`

Verified 2026-12-09 against `6dc0e23`.
