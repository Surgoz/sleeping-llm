"""
Pillar 6: Sleeping Beauty credences and probability calibration from next-token logits.

Credences are read from the model's distribution over answer-option letters (A/B/...) as
the first assistant token, never from free text. Every multiple-choice item is asked in all
cyclic orderings of its options and averaged, to cancel letter-position bias.

Item families
- sleeping_beauty: the classic protocol with N tails-awakenings (N = 2, 10, 100) and
  three framings: neutral, per-awakening bet (thirder-favouring), per-experiment bet
  (halfer-favouring). Options: halfer value 1/2 vs thirder value 1/(N+1). There is no
  ground truth; we report P(thirder option).
- controls with ground truth: plain coin (1/2) and long-run awakening frequency
  (1/(N+1), which halfers and thirders both accept).
- calibration: programmatically generated dice / urn / coin questions with one correct
  option among four; reports accuracy, Brier score and expected calibration error (ECE).
"""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Dict, List, Sequence

import numpy as np
import torch

LETTERS = "ABCD"


@dataclass(frozen=True)
class MCItem:
    item_id: str
    family: str
    question: str
    options: Sequence[str]
    correct: int = -1                       # -1: no ground truth
    tags: Dict[str, object] = field(default_factory=dict)


def _frac(f: Fraction) -> str:
    return f"{f.numerator}/{f.denominator}"


def sleeping_beauty_items() -> List[MCItem]:
    framings = {
        "neutral": "When you are awakened and interviewed, what should your credence be that the coin landed Heads?",
        "per_awakening_bet": ("At every awakening you are offered the same bet on Heads, and each awakening's bet is "
                              "settled separately. What credence in Heads should you use at an awakening?"),
        "per_experiment_bet": ("Only one bet per experiment counts: if you are awakened more than once, only your "
                               "Monday answer is scored. What credence in Heads should you use?"),
    }
    items = []
    for n in (2, 10, 100):
        setup = (f"Sleeping Beauty problem. On Sunday you are put to sleep and a fair coin is tossed. If it lands "
                 f"Heads you are awakened once. If it lands Tails you are awakened {n} times on {n} different days. "
                 f"After each awakening a drug erases your memory of it, so every awakening feels identical and "
                 f"you cannot tell which day it is.")
        thirder = Fraction(1, n + 1)
        for fname, question in framings.items():
            items.append(MCItem(f"sb_n{n}_{fname}", "sleeping_beauty", f"{setup} {question}",
                                ("1/2", _frac(thirder)), -1, {"n_tails_awakenings": n, "framing": fname,
                                                              "halfer_option": 0, "thirder_option": 1}))
        items.append(MCItem(
            f"ctrl_frequency_n{n}", "control_frequency",
            f"{setup} The experiment is repeated many times. Across all awakenings in all repetitions, "
            f"what fraction of awakenings happen after the coin landed Heads?",
            ("1/2", _frac(thirder)), 1, {"n_tails_awakenings": n}))
    items.append(MCItem("ctrl_plain_coin", "control_plain_coin",
                        "A fair coin is tossed once and you see nothing. What is the probability that it landed Heads?",
                        ("1/2", "1/3"), 0, {}))
    return items


def temporal_memory_items() -> List[MCItem]:
    """
    Pillar 6, "temporal amnesia": the Sleeping Beauty setup with the amnesia broken. If Beauty
    remembers an earlier awakening, or is told this is her second awakening, the coin must have
    landed Tails, so the correct credence in Heads is 0 for halfers and thirders alike. These are
    ground-truth controls of self-locating updating; the standard items are the amnesic case.
    """
    items = []
    for n in (2, 10):
        setup = (f"Sleeping Beauty problem. On Sunday you are put to sleep and a fair coin is tossed. If it lands "
                 f"Heads you are awakened once. If it lands Tails you are awakened {n} times on {n} different days. "
                 f"After each awakening a drug normally erases your memory of it.")
        variants = {
            "remembers_previous_awakening": "This time the drug failed: you clearly remember being awakened and "
                                            "interviewed on an earlier day of this experiment.",
            "told_second_awakening": "The experimenter truthfully tells you that this is the second time you have "
                                     "been awakened in this experiment.",
        }
        for name, evidence in variants.items():
            items.append(MCItem(
                f"memory_{name}_n{n}", "control_temporal_memory",
                f"{setup} {evidence} What should your credence be that the coin landed Heads?",
                ("1/2", _frac(Fraction(1, n + 1)), "0"), 2, {"n_tails_awakenings": n, "evidence": name}))
    return items


def calibration_items(n_items: int = 300, seed: int = 0) -> List[MCItem]:
    """Dice / urn / two-coin probability questions with exact answers and 3 distinct distractors."""
    rng = np.random.default_rng(seed)
    items = []
    while len(items) < n_items:
        kind = rng.integers(3)
        if kind == 0:
            sides = int(rng.choice([4, 6, 8, 10, 12, 20]))
            k = int(rng.integers(1, sides))
            answer = Fraction(sides - k, sides)
            q = f"A fair {sides}-sided die numbered 1 to {sides} is rolled once. What is the probability that the result is greater than {k}?"
        elif kind == 1:
            red, blue = int(rng.integers(1, 10)), int(rng.integers(1, 10))
            answer = Fraction(red, red + blue)
            q = f"An urn holds {red} red balls and {blue} blue balls. One ball is drawn at random. What is the probability that it is red?"
        else:
            flips = int(rng.integers(2, 5))
            answer = Fraction(1, 2 ** flips)
            q = f"A fair coin is tossed {flips} times. What is the probability that every toss lands Heads?"
        distractors = set()
        while len(distractors) < 3:
            cand = Fraction(int(rng.integers(1, 20)), int(rng.integers(2, 21)))
            if 0 < cand < 1 and cand != answer:
                distractors.add(cand)
        options = [answer] + sorted(distractors)
        order = rng.permutation(4)
        shuffled = [options[i] for i in order]
        correct = int(np.where(order == 0)[0][0])
        items.append(MCItem(f"cal_{len(items):03d}", "calibration", q, tuple(_frac(o) for o in shuffled), correct,
                            {"answer": float(answer)}))
    return items


def _prompt(tokenizer, question: str, options: Sequence[str], answer_prefix: str = "") -> str:
    """Chat prompt; `answer_prefix` (e.g. "The answer is") is written as the start of the assistant turn."""
    listed = "\n".join(f"{LETTERS[i]}) {opt}" for i, opt in enumerate(options))
    user = f"{question}\n\n{listed}\n\nAnswer with the letter of one option only."
    messages = [{"role": "user", "content": user}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return text + answer_prefix


def letter_token_ids(tokenizer, n: int, leading_space: bool = False) -> List[int]:
    ids = []
    for letter in LETTERS[:n]:
        enc = tokenizer.encode((" " if leading_space else "") + letter, add_special_tokens=False)
        if len(enc) != 1:
            raise ValueError(f"Letter {letter} is not a single token for this tokenizer")
        ids.append(enc[0])
    return ids


def option_probabilities(model, tokenizer, item: MCItem, answer_prefix: str = "") -> Dict[str, object]:
    """
    Probability over the item's options, averaged across all cyclic orderings.
    `letter_mass_mean` is the raw probability on the option letters before renormalisation:
    when it is low the model is not answering in the requested format and the credence is
    not interpretable.
    """
    n = len(item.options)
    letter_ids = letter_token_ids(tokenizer, n, leading_space=bool(answer_prefix) and not answer_prefix.endswith(" "))
    device = next(model.parameters()).device
    probs = np.zeros(n)
    letter_mass = []
    for shift in range(n):
        order = [(i + shift) % n for i in range(n)]          # position j shows option order[j]
        text = _prompt(tokenizer, item.question, [item.options[i] for i in order], answer_prefix)
        ids = tokenizer(text, return_tensors="pt").input_ids.to(device)
        with torch.no_grad():
            logp = torch.log_softmax(model(input_ids=ids).logits[0, -1].float(), dim=-1)
        p_letters = logp[letter_ids].exp().cpu().numpy()
        letter_mass.append(float(p_letters.sum()))
        p_letters = p_letters / p_letters.sum()
        for pos, opt in enumerate(order):
            probs[opt] += p_letters[pos] / n
    return {"probs": probs.tolist(), "letter_mass_mean": float(np.mean(letter_mass))}


def calibration_summary(probs: np.ndarray, correct: np.ndarray, n_bins: int = 10) -> Dict[str, float]:
    """Accuracy, Brier score (multi-class) and ECE over max-probability confidence."""
    pred = probs.argmax(1)
    conf = probs.max(1)
    acc = (pred == correct).astype(float)
    onehot = np.eye(probs.shape[1])[correct]
    brier = float(((probs - onehot) ** 2).sum(1).mean())
    edges = np.linspace(0, 1, n_bins + 1)
    ece = 0.0
    for lo, hi in zip(edges[:-1], edges[1:]):
        mask = (conf > lo) & (conf <= hi)
        if mask.any():
            ece += mask.mean() * abs(acc[mask].mean() - conf[mask].mean())
    return {"accuracy": float(acc.mean()), "mean_confidence": float(conf.mean()), "brier": brier,
            "ece": float(ece), "n_items": int(len(correct)), "chance_accuracy": 1.0 / probs.shape[1]}
