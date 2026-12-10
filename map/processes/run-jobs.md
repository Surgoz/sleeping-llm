---
type: process
status: verified
consumes: ["../objects/comabench/run-records.md"]
produces: ["../objects/comabench/run-records.md"]
---

# run-jobs

Run many experiment jobs one at a time, sized for a small GPU laptop, resuming and retrying without losing hours.

## Input → Movement → Output

Input: a `jobs.json` list of `{name, device, threads, cmd}`. Movement: for each job cap threads, gate on free GPU memory, run the command as a low-priority subprocess, record wall time / RAM / GPU / CPU. Output: per-job logs plus (via the job) run JSONs; completed jobs are skipped on re-run.

## Why this shape

A crash on a 4 GB GPU must cost minutes, not a whole sweep. Sequential single-job execution + a state file + GPU-free gating turn a fragile long run into restartable units; capturing resource peaks makes hardware ceilings (EXP-09/21) measurable rather than guessed.

## Steps

1. Parse and validate `jobs.json`; each job names a `device` (`scripts/run_jobs.py:89`, `:98`).
2. Cap parallelism: `OMP/MKL/OPENBLAS_NUM_THREADS`, disable tokenizer parallelism (`:54`).
3. GPU jobs wait for `min_free_gpu_mb` via `nvidia-smi`; CPU jobs get `CUDA_VISIBLE_DEVICES=""` (`:44`, `:33`).
4. Run as subprocess, sampling resources every 5 s; log to `--log-dir` (`:64`).
5. Skip jobs already marked done in the state file; retry failed ones.

## If you change this

- **Hits:** every `jobs.json` you keep; the hardware-ceiling experiments (09, 21) that rely on the recorded peaks.
- **Does not hit:** experiment logic or metrics — jobs only invoke the scripts by command line.

## Surfaces

| Surface | Role |
|---|---|
| owner / scheduler | supplies `jobs.json` |
| experiments | are the job payloads |

## See

- Objects: [comabench](../objects/comabench/run-records.md), [models](../objects/models/models-and-architectures.md)
- Source: `scripts/run_jobs.py`

Verified 2026-12-09 against `6dc0e23`.
