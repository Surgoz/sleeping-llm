# Running ComaBench on larger models

All experiments from 17 on go through `src/coma/adapter.py`, so any Hugging Face causal LM whose
decoder blocks live at `model.layers`, `transformer.h`, `gpt_neox.layers` or `model.decoder.layers`
works unchanged. The adapter is tested on tiny random models of GPT-2, GPT-NeoX, Llama, Qwen2,
Mistral, Gemma, Gemma-2 and OPT (`tests/test_adapter.py`).

## What fits where

On the project's local machine (GTX 1650 4 GB, 30 GB RAM, i5-10300H), these were measured
(`src/comabench/models.py` loads in GPU fp16, probes a forward pass, and falls back to CPU fp32 on OOM):

| Model | GPU fp16 (4 GB) | CPU fp32 | EXP-18 wall time |
|---|---|---|---|
| gpt2, pythia-160m | yes | yes | ~40 s (GPU) |
| Qwen2.5-0.5B | yes | yes | ~107 s (GPU) |
| Qwen2.5-1.5B | yes: 2.95 GB allocated, 3.04 GB peak with a 256-token probe | yes | 174 s (GPU), 1009 s (CPU, with other jobs running) |
| Qwen2.5-3B | no (≈6.2 GB of fp16 weights) | yes (≈12.4 GB RAM) | see the EXP-18 run file |
| Llama-3.2-1B / 3B | not tested: **gated** (HTTP 401 without a Hugging Face token and accepted licence) | — | — |
| Gemma-2-2B | not tested: **gated** (HTTP 401); also does not fit 4 GB in fp16 | — | — |

The wall times come from the `duration_seconds` field of each run file.

Known numeric issue: on Qwen2.5-1.5B in fp16, the relative-noise lesion produced a non-finite NLL
(overflow on the massive pos-0 activation). The same configuration in CPU fp32 is finite. Both run
files are kept, and the leaderboard shows the device and dtype of each row.

4-bit/8-bit weight quantization is deliberately not offered as a way to fit larger models: it changes
the activations that the experiments measure, and experiment 09 showed INT4 activation quantization
alone collapses Qwen2.5-0.5B.

## Colab (T4, 16 GB)

Use `notebooks/comabench_colab.ipynb`. It clones the repository, installs `requirements.txt`, and runs
experiments 17, 18 and (optionally) 21 for any model id. In fp16 a T4 holds Qwen2.5-3B, Llama-3.2-3B and
Gemma-2-2B. For gated models, accept the licence on the model page and run `notebook_login()`. Gemma-2
is known to be unstable in fp16; if its intact NLL is not finite, run with `--prefer cpu` or use a
bf16-capable GPU.

The notebook clones the public GitHub repository, so it only works after the new code is pushed.

## CPU

`python experiments/18_comabench_core_scaling.py --model Qwen/Qwen2.5-3B --prefer cpu`

The perturbation-heavy experiments (21: one paired pulse per odd token for 20 prompts and 7 conditions)
are much slower on CPU; run them on Colab for 3B+.
