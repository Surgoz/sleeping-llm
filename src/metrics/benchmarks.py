"""
Standard behavioural benchmarks (hundreds of items) for lesioned models.

- LAMBADA (EleutherAI/lambada_openai, test): last-word greedy exact match + NLL of the word.
- HellaSwag (Rowan/hellaswag, validation): 4 endings, accuracy by summed log-likelihood
  and by length-normalised log-likelihood (acc_norm, per character as in lm-eval-harness).
- ARC-Easy (allenai/ai2_arc, test): "Question: ...\\nAnswer:" + choice, acc and acc_norm.
- WikiText-2 (Salesforce/wikitext raw, test): token-level perplexity over fixed windows.

Items are sampled once with a fixed seed; the same items are used in every condition.
Scoring mirrors lm-evaluation-harness conventions but is a lightweight re-implementation,
so absolute numbers are not directly comparable with published leaderboards.
"""

import re
from typing import Dict, List, Sequence

import numpy as np
import torch
import torch.nn.functional as F


def _device(model):
    return next(model.parameters()).device


def continuation_logprob(model, tokenizer, context: str, continuation: str) -> Dict[str, float]:
    ctx_ids = tokenizer(context, return_tensors="pt").input_ids
    full_ids = tokenizer(context + continuation, return_tensors="pt").input_ids.to(_device(model))
    n_ctx = ctx_ids.shape[1]
    with torch.no_grad():
        logits = model(input_ids=full_ids).logits[0].float()
    logp = torch.log_softmax(logits[n_ctx - 1:-1], dim=-1)
    target = full_ids[0, n_ctx:]
    token_lp = logp.gather(1, target[:, None])[:, 0]
    greedy = bool((logp.argmax(-1) == target).all().item())
    return {"logprob": float(token_lp.sum()), "n_tokens": int(target.numel()), "greedy_match": greedy}


def _sample(ds, n: int, seed: int):
    idx = np.random.default_rng(seed).permutation(len(ds))[:n]
    return [ds[int(i)] for i in idx]


def load_benchmarks(n_items: int = 300, seed: int = 0, n_wikitext_windows: int = 32) -> Dict[str, List]:
    from datasets import load_dataset
    lambada = _sample(load_dataset("EleutherAI/lambada_openai", "default", split="test"), n_items, seed)
    hella = _sample(load_dataset("Rowan/hellaswag", split="validation"), n_items, seed)
    arc = _sample(load_dataset("allenai/ai2_arc", "ARC-Easy", split="test"), n_items, seed)
    wiki = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")
    wiki_text = "\n".join(t for t in wiki["text"] if t.strip())
    return {"lambada": lambada, "hellaswag": hella, "arc_easy": arc,
            "wikitext": wiki_text, "n_wikitext_windows": n_wikitext_windows}


def _hellaswag_preprocess(text: str) -> str:
    text = text.strip().replace(" [title]", ". ")
    text = re.sub(r"\[.*?\]", "", text)
    return text.replace("  ", " ")


def eval_lambada(model, tokenizer, items) -> Dict[str, float]:
    acc, nll = [], []
    for it in items:
        text = it["text"]
        ctx, word = text.rsplit(" ", 1)
        r = continuation_logprob(model, tokenizer, ctx, " " + word)
        acc.append(r["greedy_match"])
        nll.append(-r["logprob"])
    return {"accuracy": float(np.mean(acc)), "word_nll_mean": float(np.mean(nll)), "n_items": len(items),
            "per_item_correct": [bool(a) for a in acc]}


def batched_continuation_logprobs(model, tokenizer, context: str, continuations: Sequence[str]) -> List[float]:
    """
    Summed log-probability of each continuation given `context`, all in one right-padded batch.
    Tokenisation is identical to `continuation_logprob` (context + continuation tokenised together);
    tests/test_benchmarks.py checks both give the same values.
    """
    n_ctx = tokenizer(context, return_tensors="pt").input_ids.shape[1]
    rows = [tokenizer(context + c, return_tensors="pt").input_ids[0] for c in continuations]
    max_len = max(r.numel() for r in rows)
    pad = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0
    ids = torch.full((len(rows), max_len), pad, dtype=torch.long)
    mask = torch.zeros((len(rows), max_len), dtype=torch.long)
    for i, r in enumerate(rows):
        ids[i, :r.numel()] = r
        mask[i, :r.numel()] = 1
    device = _device(model)
    # Only the positions that predict continuation tokens are projected to the vocabulary
    # (`logits_to_keep`), so the logits tensor is (batch, max_len - n_ctx, vocab) instead of
    # (batch, max_len, vocab). Needed for Qwen2.5-1.5B (vocab 151,936) on a 4 GB GPU.
    keep = torch.arange(n_ctx - 1, max_len - 1, device=device)
    with torch.no_grad():
        logits = model(input_ids=ids.to(device), attention_mask=mask.to(device), logits_to_keep=keep).logits
    out = []
    for i, r in enumerate(rows):
        logp = torch.log_softmax(logits[i, :r.numel() - n_ctx].float(), dim=-1)
        target = r[n_ctx:].to(device)
        out.append(float(logp.gather(1, target[:, None]).sum()))
    return out


def _multiple_choice(model, tokenizer, context: str, choices: Sequence[str], gold: int):
    lp = np.array(batched_continuation_logprobs(model, tokenizer, context, choices))
    lp_norm = lp / np.array([max(1, len(c)) for c in choices])
    return int(lp.argmax() == gold), int(lp_norm.argmax() == gold)


def eval_hellaswag(model, tokenizer, items) -> Dict[str, float]:
    acc, acc_norm = [], []
    for it in items:
        ctx = _hellaswag_preprocess(it["activity_label"] + ": " + it["ctx_a"] + " " + it["ctx_b"].capitalize())
        endings = [" " + _hellaswag_preprocess(e) for e in it["endings"]]
        a, an = _multiple_choice(model, tokenizer, ctx, endings, int(it["label"]))
        acc.append(a)
        acc_norm.append(an)
    return {"accuracy": float(np.mean(acc)), "accuracy_norm": float(np.mean(acc_norm)), "n_items": len(items),
            "chance": 0.25, "per_item_correct_norm": acc_norm}


def eval_arc(model, tokenizer, items) -> Dict[str, float]:
    acc, acc_norm, chance = [], [], []
    for it in items:
        labels = list(it["choices"]["label"])
        gold = labels.index(it["answerKey"])
        ctx = f"Question: {it['question']}\nAnswer:"
        a, an = _multiple_choice(model, tokenizer, ctx, [" " + t for t in it["choices"]["text"]], gold)
        acc.append(a)
        acc_norm.append(an)
        chance.append(1.0 / len(labels))
    return {"accuracy": float(np.mean(acc)), "accuracy_norm": float(np.mean(acc_norm)), "n_items": len(items),
            "chance": float(np.mean(chance)), "per_item_correct_norm": acc_norm}


def eval_wikitext(model, tokenizer, text: str, n_windows: int = 32, window: int = 256) -> Dict[str, float]:
    ids = tokenizer(text[: n_windows * window * 8], return_tensors="pt").input_ids[0]
    nlls, count = 0.0, 0
    for w in range(n_windows):
        chunk = ids[w * window:(w + 1) * window]
        if chunk.numel() < 2:
            break
        x = chunk[None].to(_device(model))
        with torch.no_grad():
            logits = model(input_ids=x).logits[0].float()
        loss = F.cross_entropy(logits[:-1], x[0, 1:], reduction="sum")
        if not torch.isfinite(loss):
            return {"perplexity": float("nan"), "token_nll": float("nan"), "n_tokens": count,
                    "note": "non-finite loss (fp16 overflow or degenerate logits)"}
        nlls += float(loss)
        count += x.shape[1] - 1
    mean = nlls / max(1, count)
    return {"perplexity": float(np.exp(min(mean, 50.0))), "token_nll": mean, "n_tokens": count}


def run_benchmarks(model, tokenizer, data) -> Dict[str, Dict[str, float]]:
    return {
        "lambada": eval_lambada(model, tokenizer, data["lambada"]),
        "hellaswag": eval_hellaswag(model, tokenizer, data["hellaswag"]),
        "arc_easy": eval_arc(model, tokenizer, data["arc_easy"]),
        "wikitext": eval_wikitext(model, tokenizer, data["wikitext"], data["n_wikitext_windows"]),
    }
