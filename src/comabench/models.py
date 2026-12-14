"""Model loading with an explicit GPU (fp16 or bf16) -> CPU fp32 fallback, recorded in the run.

GPU dtype note (GTX 1650, measured 27 Nov 2026 with Qwen2.5-1.5B, 256 tokens): bf16 forward 0.52 s vs
fp16 2.35 s, and bf16 does not overflow under the relative-noise lesion where fp16 gives NaN.
bf16 keeps fp32's exponent range with fewer mantissa bits, so results differ slightly from fp16 runs."""

import gc
import sys
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass(frozen=True)
class LoadedModel:
    model_id: str
    device: str
    dtype: str
    n_params: int
    load_note: str


def free_memory() -> None:
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _probe_forward(model, tokenizer, device: str, probe_tokens: int) -> None:
    ids = tokenizer("probe " * probe_tokens, return_tensors="pt").input_ids[:, :probe_tokens].to(device)
    with torch.no_grad():
        model(input_ids=ids)


GPU_DTYPES = ("float16", "bfloat16", "float32")  # float32 on GPU: precision reference for small models


def load_model(model_id: str, prefer: str = "auto", probe_tokens: int = 128,
               local_files_only: bool = False, gpu_dtype: str = "float16") -> Tuple[object, object, LoadedModel]:
    """
    prefer='auto': try CUDA in `gpu_dtype` and run a probe forward of `probe_tokens` tokens;
    on OOM fall back to CPU fp32. prefer='cpu' forces CPU fp32, 'cuda' forces the GPU (raises on OOM).
    """
    if gpu_dtype not in GPU_DTYPES:
        raise ValueError(f"gpu_dtype must be one of {GPU_DTYPES}, got {gpu_dtype!r}")
    short = {"float16": "fp16", "bfloat16": "bf16", "float32": "fp32"}[gpu_dtype]
    tokenizer = AutoTokenizer.from_pretrained(model_id, local_files_only=local_files_only)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    note = ""
    if prefer in ("auto", "cuda") and torch.cuda.is_available():
        model: Optional[object] = None
        oom_message = None
        try:
            model = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=getattr(torch, gpu_dtype), local_files_only=local_files_only).to("cuda").eval()
            _probe_forward(model, tokenizer, "cuda", probe_tokens)
            info = LoadedModel(model_id, "cuda", gpu_dtype, sum(p.numel() for p in model.parameters()),
                               f"GPU {short} OK (probe {probe_tokens} tokens)")
            return model, tokenizer, info
        except (torch.cuda.OutOfMemoryError, RuntimeError) as err:
            if "out of memory" not in str(err).lower():
                raise
            oom_message = str(err).splitlines()[0][:160]
        # Free GPU memory only AFTER leaving the except block: the active exception's traceback
        # keeps the model alive, so freeing inside it left the weights resident on the GPU.
        model = None
        free_memory()
        resident_mb = torch.cuda.memory_allocated() / 2 ** 20
        note = f"GPU {short} OOM ({oom_message}); GPU memory still allocated after release: {resident_mb:.0f} MB; "
        print(f"[load_model] WARNING: {model_id} did not fit on the GPU in {short} -> "
              f"{'raising' if prefer == 'cuda' else 'falling back to CPU fp32'} ({oom_message})",
              file=sys.stderr, flush=True)
        if prefer == "cuda":
            raise RuntimeError(f"{model_id}: GPU {short} out of memory and prefer='cuda' ({oom_message})")
    model = AutoModelForCausalLM.from_pretrained(
        model_id, dtype=torch.float32, local_files_only=local_files_only).eval()
    info = LoadedModel(model_id, "cpu", "float32", sum(p.numel() for p in model.parameters()),
                       note + "CPU fp32")
    return model, tokenizer, info
