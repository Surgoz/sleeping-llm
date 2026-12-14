"""
Pillar 2: zero-shot task recovery (foundational whitepaper, section 5, criterion 3: "GSM8K,
ARC-Challenge, MMLU") for judging whether an awakening intervention restores function.

- ARC-Challenge (allenai/ai2_arc, test): same scoring as ARC-Easy in src/metrics/benchmarks.py
  (choice log-likelihood, acc and acc_norm).
- MMLU (cais/mmlu, 'all', test): zero-shot letter format "...\\nA. ..\\nB. ..\\nC. ..\\nD. ..\\nAnswer:",
  prediction = the letter (" A".." D") with the highest next-token log-probability.
- GSM8K (openai/gsm8k, 'main', test): N_SHOT worked examples from the train split, greedy
  generation up to `max_new_tokens`, cut at the next "Question:"; correct if the last number
  generated equals the reference answer (after '####'). GSM8K is the "few-shot" exception: the
  whitepaper says zero-shot, but small base models do not follow the answer format without examples.

Items are sampled once with a fixed seed and are the same in every condition. Lightweight
re-implementation; not directly comparable with published leaderboards.
"""

import re
from typing import Dict, List

import numpy as np
import torch

from src.metrics.benchmarks import _device, _sample, eval_arc

LETTERS = ("A", "B", "C", "D")
N_SHOT = 4
_NUMBER = re.compile(r"-?\d[\d,]*\.?\d*")


def load_reasoning(n_arc: int = 200, n_mmlu: int = 200, n_gsm8k: int = 40, seed: int = 0) -> Dict[str, List]:
    from datasets import load_dataset
    out = {"arc_challenge": _sample(load_dataset("allenai/ai2_arc", "ARC-Challenge", split="test"), n_arc, seed),
           "mmlu": _sample(load_dataset("cais/mmlu", "all", split="test"), n_mmlu, seed)}
    if n_gsm8k > 0:
        out["gsm8k"] = _sample(load_dataset("openai/gsm8k", "main", split="test"), n_gsm8k, seed)
        out["gsm8k_shots"] = _sample(load_dataset("openai/gsm8k", "main", split="train"), N_SHOT, seed)
    return out


def eval_mmlu(model, tokenizer, items) -> Dict[str, float]:
    letter_ids = [tokenizer(" " + l).input_ids[-1] for l in LETTERS]
    correct = []
    for it in items:
        options = "\n".join(f"{l}. {c}" for l, c in zip(LETTERS, it["choices"]))
        prompt = f"{it['question'].strip()}\n{options}\nAnswer:"
        ids = tokenizer(prompt, return_tensors="pt").to(_device(model))
        with torch.no_grad():
            logits = model(**ids).logits[0, -1].float()
        correct.append(int(int(torch.argmax(logits[letter_ids])) == int(it["answer"])))
    return {"accuracy": float(np.mean(correct)), "n_items": len(items), "chance": 0.25,
            "per_item_correct": correct}


def _gsm8k_answer(text: str) -> str:
    return text.split("####")[-1].strip().replace(",", "")


def _last_number(text: str):
    found = _NUMBER.findall(text.replace(",", ""))
    return found[-1].rstrip(".") if found else None


def eval_gsm8k(model, tokenizer, items, shots, max_new_tokens: int = 160, use_cache: bool = True) -> Dict[str, float]:
    header = "".join(f"Question: {s['question']}\nAnswer: {s['answer']}\n\n" for s in shots)
    correct, outputs = [], []
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id
    for it in items:
        ids = tokenizer(header + f"Question: {it['question']}\nAnswer:", return_tensors="pt").to(_device(model))
        with torch.no_grad():
            gen = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=pad,
                                 use_cache=use_cache)
        text = tokenizer.decode(gen[0, ids["input_ids"].shape[1]:], skip_special_tokens=True).split("Question:")[0]
        pred = _last_number(text)
        try:
            ok = pred is not None and abs(float(pred) - float(_gsm8k_answer(it["answer"]))) < 1e-6
        except ValueError:
            ok = False
        correct.append(int(ok))
        outputs.append(text[:200])
    return {"accuracy": float(np.mean(correct)), "n_items": len(items), "n_shot": len(shots),
            "max_new_tokens": max_new_tokens, "per_item_correct": correct, "outputs_first_200_chars": outputs[:5]}


def run_reasoning(model, tokenizer, data, use_cache: bool = True) -> Dict[str, Dict[str, float]]:
    out = {"arc_challenge": eval_arc(model, tokenizer, data["arc_challenge"]),
           "mmlu": eval_mmlu(model, tokenizer, data["mmlu"])}
    if "gsm8k" in data:
        out["gsm8k"] = eval_gsm8k(model, tokenizer, data["gsm8k"], data["gsm8k_shots"], use_cache=use_cache)
    return out
