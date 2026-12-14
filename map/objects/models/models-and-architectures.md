---
type: object
cluster: models
universe: live
status: verified
entity: src/coma/adapter.py
---

# Models & architectures — `ArchitectureSpec`, `resolve_architecture`, `LoadedModel`

The layer that turns *any* HuggingFace causal LM into a fixed set of hookable parts (decoder blocks, attention, MLP, attention-out projection, final norm, embedding), plus model loading with an explicit GPU→CPU / dtype fallback.

## Why this shape

Hooks must not know model families. One adapter isolates every architecture difference (GPT-2, GPT-NeoX/Pythia, Llama/Qwen/Mistral/Gemma, OPT) so supporting a new family is one entry in `_BLOCK_PATHS`, not edits across every hook and experiment.

## Shape

- `ArchitectureSpec` (read-only dataclass): `family, blocks, attn_modules, mlp_modules, attn_out_projs, final_norm, embedding, n_layers, d_model, n_heads, head_dim`.
- `_BLOCK_PATHS` maps dotted paths → family label; `_ATTN_NAMES`, `_MLP_NAMES`, `_ATTN_OUT_NAMES`, `_FINAL_NORM_PATHS` are fallback probes.
- `LoadedModel(model_id, device, dtype, n_params, load_note)` records what actually loaded.
- `load_model(prefer="auto")` tries CUDA in `gpu_dtype`, probe-forwards, falls back to CPU fp32.

Citations: `src/coma/adapter.py:55`, `src/coma/adapter.py:79`, `src/coma/adapter.py:21`, `src/comabench/models.py:17`, `src/comabench/models.py:40`

## Connected to

- **owns:** the resolution of blocks/attention/final-norm that every hook consumes.
- **owned-by:** none (top of the dependency chain).
- **joins:** all lesion hooks (`src/coma/hooks.py`), all recovery hooks (`src/awakening/`), `induce_coma`/`induce_stress`, and `load_model` in the ComaBench harness.
- **looks-like-but-is-not:** `get_sublayer_modules` (`src/coma/adapter.py:128`) is a backward-compatible accessor experiments 05–16 use *instead of* `ArchitectureSpec`; new code should use the spec.

## If you change this

- **Hits:** every class in `src/coma/`, `src/awakening/`, `src/coma/stimulation.py`, `induce_coma`/`induce_stress`, `tests/test_adapter.py`, and any experiment importing them.
- **Does not hit:** metric definitions (`src/metrics/`) — they consume hidden-state outputs, not the adapter; run records (`src/comabench/records.py`) — they record `LoadedModel`, not the spec.

## Surfaces

| Surface | Role |
|---|---|
| lesion/recovery hooks | read the spec |
| experiments (`experiments/*.py`) | call `resolve_architecture`, `load_model` |
| ComaBench models | writes `LoadedModel` |

## See

- Source: `src/coma/adapter.py`, `src/comabench/models.py`
- Tests: `tests/test_adapter.py`

Verified 2026-12-09 against `6dc0e23`.
