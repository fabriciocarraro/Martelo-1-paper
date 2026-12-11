"""Accuracy, skill and the paired, clustered bootstrap behind every interval in the paper.

The bootstrap follows the evaluation code step by step, with the same random draws, so that each interval comes out
identical to the paper's (`reproduce.py` checks that it does):

- Every item belongs to a cluster: the text it asks about (two questions about one text share it, and so does a pair of
  sentences that two tasks ask about), or, on the November acts, a group of near-duplicate acts.
- One draw resamples clusters with replacement and takes every item of each cluster drawn, the same clusters for the two
  systems compared. The statistic is the mean over tasks, each task weighing the same.
- Clusters are drawn within each task, or, with `joint`, once for every task of the comparison, so that a cluster that two
  tasks share moves as one.
- 1,000 draws from Python's `random.Random(0)`; the interval is the 2.5th and 97.5th percentiles (the 25th and the 975th
  of the sorted draws).

An item is a dict with at least `id`, `family`, `key` (its cluster), `correct`, `n_options` and `n_accepted`.
"""
from __future__ import annotations

import random
from collections import defaultdict
from typing import Callable, Sequence

Fn = Callable[[Sequence[dict]], float]


def accuracy(items: Sequence[dict]) -> float:
    """Share of items answered right."""
    return sum(float(p["correct"] or 0) for p in items) / len(items)


def chance(items: Sequence[dict]) -> float:
    """Expected accuracy of a uniform guess: the mean over items of accepted answers / options."""
    return sum(p["n_accepted"] / p["n_options"] for p in items) / len(items)


def skill(items: Sequence[dict]) -> float:
    """(accuracy - chance) / (1 - chance): 0 is guessing, 1 is perfect."""
    c = chance(items)
    return (accuracy(items) - c) / (1 - c) if c < 1 else 0.0


def clusters(items: Sequence[dict]) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for p in items:
        out[p["key"]].append(p)
    return out


def interval(values: list[float]) -> tuple[float, float]:
    """The 2.5th and 97.5th percentiles of the draws."""
    values = sorted(values)
    n = len(values)
    return values[int(0.025 * n)], values[int(0.975 * n) - 1]


def mean_samples(runs: Sequence[dict[str, list[dict]]], fn: Fn, reps: int, seed: int,
                 joint: bool = False) -> list[list[float]]:
    """Bootstrap draws of the equal-weight mean over tasks for several systems on the same items (paired)."""
    families = sorted(runs[0])
    rng = random.Random(seed)
    grouped = [{f: clusters(run[f]) for f in families} for run in runs]
    keys = {f: sorted(grouped[0][f]) for f in families}
    every = sorted({k for f in families for k in keys[f]})
    out: list[list[float]] = [[] for _ in runs]
    for _ in range(reps):
        if joint:
            counts: dict[str, int] = defaultdict(int)
            for _ in every:
                counts[rng.choice(every)] += 1
            drawn = {f: [k for k in keys[f] for _ in range(counts.get(k, 0))] for f in families}
        else:
            drawn = {f: [rng.choice(keys[f]) for _ in keys[f]] for f in families}
        for r, run in enumerate(grouped):
            values = []
            for f in families:
                sample = [q for k in drawn[f] for q in run[f].get(k, ())]
                values.append(fn(sample) if sample else 0.0)
            out[r].append(sum(values) / len(values))
    return out


def paired_difference(a: Sequence[dict], b: Sequence[dict], fn: Fn = skill, reps: int = 1000, seed: int = 0,
                      joint: bool = False) -> dict:
    """b minus a on the equal-weight mean over tasks, with its paired 95 % interval, and the same for each task.

    Items are paired by id; a's clusters cluster both sides. Items without a result on either side are left out.
    """
    by_id = {p["id"]: p for p in b}
    pairs = [(p, by_id[p["id"]]) for p in a
             if p["id"] in by_id and p["correct"] is not None and by_id[p["id"]]["correct"] is not None]
    fam_a: dict[str, list[dict]] = defaultdict(list)
    fam_b: dict[str, list[dict]] = defaultdict(list)
    for pa, pb in pairs:
        fam_a[pa["family"]].append(pa)
        fam_b[pa["family"]].append(dict(pb, family=pa["family"], key=pa["key"]))
    families = sorted(fam_a)
    samples_a, samples_b = mean_samples([fam_a, fam_b], fn, reps, seed, joint)
    diffs = [y - x for x, y in zip(samples_a, samples_b)]
    per_family = {}
    for f in families:
        ga, gb = clusters(fam_a[f]), clusters(fam_b[f])
        keys = sorted(ga)
        rng = random.Random(seed)
        vals = []
        for _ in range(reps):
            drawn = [rng.choice(keys) for _ in keys]
            vals.append(fn([q for k in drawn for q in gb[k]]) - fn([q for k in drawn for q in ga[k]]))
        per_family[f] = {"a": fn(fam_a[f]), "b": fn(fam_b[f]), "difference": fn(fam_b[f]) - fn(fam_a[f]),
                         "ci95": list(interval(vals)), "items": len(fam_a[f])}
    mean_a = sum(fn(fam_a[f]) for f in families) / len(families)
    mean_b = sum(fn(fam_b[f]) for f in families) / len(families)
    return {"items": len(pairs), "families": len(families), "a": mean_a, "b": mean_b, "difference": mean_b - mean_a,
            "ci95": list(interval(diffs)), "per_family": per_family}


def compare(a: dict[str, dict], b: dict[str, dict], families: set[str] | None = None, groups: bool = False,
            joint: bool = False, reps: int = 1000) -> dict:
    """System b minus system a in skill, paired on the items both answered (each a dict id -> item).

    `groups`: an item that belongs to a group of near-duplicates (the November acts) is clustered by its group, any other
    item by its text. `families`: only these tasks.
    """
    shared = sorted(k for k in set(a) & set(b) if not a[k]["unsupported"] and not b[k]["unsupported"]
                    and (families is None or a[k]["family"] in families))
    if not shared:
        raise ValueError("no items in common")

    def keyed(p: dict) -> dict:
        return dict(p, key=p["group"] if groups and p.get("group") else p["cluster"])

    return paired_difference([keyed(a[k]) for k in shared], [keyed(b[k]) for k in shared], skill, reps, 0, joint)
