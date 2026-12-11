"""How Martelo-1's and S5-nano's answers come from their logits.

The model reads every option code once per order the options were shown in (one row of logits per order). At a
temperature T, each order's logits become probabilities by a softmax of logits / T, and the orders' probabilities are
averaged. The answer is:

- for a choice or yes/no question, the most probable option;
- for a score question (ASSIN 2 STS, B2W), the lower median of that distribution over the levels.

An answer is right when it is one of the item's accepted answers; when an ASSIN 2 STS gold falls halfway between two
levels, both levels are accepted, as for every other model and classifier.

The tables read each test set at the temperature fitted on its development split (by negative log-likelihood); the
server uses one temperature per question type; "temperature 1" is no calibration. The three functions below are the
three places the evaluation code computed an answer, each with its own floating-point arithmetic, kept as written so that
near-ties fall the same way.
"""
from __future__ import annotations

import math


def tables_answer(item: dict, t: float) -> str:
    """The answer the tables report: the averaged softmax's top option, or a score's lower median."""
    if item["type"] == "score":
        return lower_median(item["options"], item["logits"], t)
    per_order = []
    for row in item["logits"]:
        scaled = [x / t for x in row]
        top = max(scaled)
        exps = [math.exp(x - top) for x in scaled]
        per_order.append([e / sum(exps) for e in exps])
    probs = [sum(col) / len(per_order) for col in zip(*per_order)]
    best = max(range(len(probs)), key=probs.__getitem__)
    return item["options"][best]


def lower_median(options: list[str], logits: list[list[float]], t: float) -> str:
    """The lower median of the averaged distribution over the levels (options are the levels, as numbers)."""
    probs = [0.0] * len(options)
    for row in logits:
        m = max(row)
        e = [math.exp((x - m) / t) for x in row]
        s = sum(e)
        probs = [p + w / s / len(logits) for p, w in zip(probs, e)]
    acc = 0.0
    for o, w in sorted(zip(options, probs), key=lambda ow: int(ow[0])):
        acc += w
        if acc >= 0.5:
            return o
    return sorted(options, key=int)[-1]


def reading_answer(item: dict, t: float) -> str:
    """The answer at temperature t as the ranking's check computed it (the server's rule: the lower median for a score)."""
    rows = item["logits"]
    if item["type"] == "score":
        return lower_median(item["options"], rows, t)
    probs = [0.0] * len(item["options"])
    for row in rows:
        m = max(row)
        e = [math.exp((x - m) / t) for x in row]
        s = sum(e)
        probs = [p + w / s / len(rows) for p, w in zip(probs, e)]
    return item["options"][max(range(len(probs)), key=lambda i: probs[i])]


def most_probable(item: dict) -> str:
    """The most probable option at any temperature when the item was read in one order (scores are)."""
    if len(item["logits"]) != 1:
        raise ValueError(f"{item['id']}: read in {len(item['logits'])} orders")
    row = item["logits"][0]
    return item["options"][max(range(len(row)), key=row.__getitem__)]
