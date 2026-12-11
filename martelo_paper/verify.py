"""Every number the paper derives from the test items, recomputed from results/ and compared with what the paper used.

    python -m martelo_paper.verify [--workers N]

The code repeats the evaluation's arithmetic and random draws, so values are compared exactly (rounded values at the
precision they were stored with). The work is split into independent units run in parallel (N worker processes; by
default one per CPU, at most 6). Each check prints how many values it compared; any difference is listed at the end and
makes the run fail.
"""
from __future__ import annotations

import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

from . import data, scoring, stats

SCORE = {"similarity/assin2_sts", "rating/b2w"}
NOVEMBER = {"records/dou_body", "records/dou_act_type"}
LADDER = {"B": "s5-nano", "N": "naive", "NW": "naive-plus-base", "F1": "full-data-seed", "F6": "full-data-soup",
          "AF": "both-soups", "F6W": "full-data-soup-plus-base", "M": "martelo-1"}


class Unit:
    """One piece of work: it counts the values it compared and keeps those that differ."""

    def __init__(self) -> None:
        self.n, self.failures = 0, []

    def same(self, label: str, got, want, values: int = 1) -> None:
        self.n += values
        if got != want:
            self.failures.append(f"{label}: recomputed {got!r}, the paper used {want!r}")

    def result(self) -> tuple[int, list[str]]:
        return self.n, self.failures


def by_family(items) -> dict[str, list[dict]]:
    out: dict[str, list[dict]] = defaultdict(list)
    for p in items:
        out[p["family"]].append(p)
    return out


def pt(d: dict) -> dict:
    """A difference in skill as the summaries store it, in points."""
    return {"difference": 100 * d["difference"], "ci95": [100 * x for x in d["ci95"]]}


def fitted_accuracy(rows: list[dict], family: str) -> float:
    """A task's accuracy in % as the summaries computed it (a score task by counting the median's right answers)."""
    if family in SCORE:
        return 100 * sum(bool(p["correct"]) for p in rows) / len(rows)
    return 100 * stats.accuracy(rows)


def eleven_rows(model: str) -> dict[str, float]:
    acc = {}
    for part, fams in data.ELEVEN.items():
        fam = by_family(p for p in data.items(part, model) if not p["unsupported"])
        for f in fams:
            acc[f] = fitted_accuracy(fam[f], f)
    acc["mean11"] = sum(v for k, v in acc.items()) / 11
    return acc


# ------------------------------------------------------------------------------------------------------------ units
def answers(model: str, part: str):
    """Martelo-1's or S5-nano's answers on one part, from their logits at each set's fitted temperature."""
    u = Unit()
    cal = data.temperatures()[model][part]
    fam_t, type_t = cal["family_temperatures"], cal.get("type_temperatures") or {}
    for p in data.items(part, model):
        t = fam_t.get(p["family"], type_t.get(p["type"], 1.0))
        a = scoring.tables_answer(p, t)
        u.same(f"{model} {part} {p['id']}", [t, a, a in p["accepted"]], [p["temperature"], p["answer"], p["correct"]], 3)
    return u.result()


def rows(part: str):
    """The accuracy of every model on one part's test sets (Tables 2 and 9)."""
    u = Unit()
    card = data.inputs("card_data.json")["rows"]
    for model in card["hatebr"]:
        fam = by_family(p for p in data.items(part, model) if not p["unsupported"])
        for f in data.ELEVEN[part]:
            ours = model in ("martelo-1", "s5-nano") and f in SCORE
            acc = fitted_accuracy(fam[f], f) if ours else 100 * stats.accuracy(fam[f])
            u.same(f"row {data.ROW[f]} {model}", round(acc, 1), card[data.ROW[f]][model])
    return u.result()


def counts(part: str):
    """The exact counts every mean is taken over: each model's items and right answers on one part's test sets."""
    u = Unit()
    want = data.inputs("counts.json")["eleven"]
    for model in data.inputs("card_data.json")["rows"]["hatebr"]:
        fam = by_family(p for p in data.items(part, model) if not p["unsupported"])
        for f in data.ELEVEN[part]:
            e = want[data.ROW[f]]
            u.same(f"count {data.ROW[f]} {model}", [len(fam[f]), sum(bool(p["correct"]) for p in fam[f])],
                   [e["items"], e["correct"][model]], 2)
    return u.result()


def hosted_counts():
    """The hosted half's counts: each is the only count of its set's items that rounds to the published percentage."""
    u = Unit()
    rows = data.inputs("card_data.json")["hosted_half"]["rows"]
    for k, e in data.inputs("counts.json")["hosted_half"].items():
        n = e["items"]
        for s, c in e["correct"].items():
            u.same(f"hosted half {k} {s}", [x for x in range(n + 1) if round(100 * x / n, 1) == rows[k][s]], [c])
    return u.result()


def class_test(model: str, part: str):
    """Martelo-1 minus one open model on one group of sets (Table 11)."""
    u = Unit()
    want = data.inputs("class_tests_full.json")[model][part]
    d = stats.compare(data.run(part, "martelo-1"), data.run(part, model), joint=True)
    u.same(f"Table 11: {model} {part}",
           {"difference": -100 * d["difference"], "ci95": [-100 * d["ci95"][1], -100 * d["ci95"][0]]},
           {"difference": want["difference"], "ci95": want["ci95"]}, 3)
    return u.result()


def pairs():
    """Martelo-1 minus the 27B model on the DOU's ministry; Martelo-1 minus its base on the two knowledge sets."""
    u = Unit()
    want = data.inputs("compare_dou_body_pplx-decider-v1.3.json")["skill_difference"]
    d = stats.compare(data.run("records", "martelo-1"), data.run("records", "pplx-decider-v1.3"),
                      families={"records/dou_body"})
    u.same("DOU ministry, pplx-decider-v1.3", [d["difference"], d["ci95"]], [want["difference"], want["ci95"]], 3)
    want = data.inputs("compare_knowledge_s5-nano.json")["skill_difference"]
    d = stats.compare(data.run("knowledge", "s5-nano"), data.run("knowledge", "martelo-1"))
    u.same("knowledge, the base", [d["difference"], d["ci95"]], [want["difference"], want["ci95"]], 3)
    for f, w in want["per_family"].items():
        u.same(f"knowledge {f}", d["per_family"][f], w, 6)
    return u.result()


def ranking_reading(model: str, reading: str) -> list[dict]:
    """Martelo-1 or S5-nano on the 11 sets at each set's fitted temperature ("set"), the server's ("served") or 1."""
    served, out = data.temperatures()["served"], []
    for part, fams in data.ELEVEN.items():
        temps = data.temperatures()[model][part]["family_temperatures"]
        for p in data.items(part, model):
            if p["family"] in fams and not p["unsupported"]:
                t = {"set": temps[p["family"]], "served": served[p["type"]], "one": 1.0}[reading]
                a = scoring.reading_answer(p, t)
                out.append(dict(p, correct=a in p["accepted"], key=p["cluster"]))
    return out


def eleven_accuracy(preds: list[dict]) -> dict[str, float]:
    fam = by_family(preds)
    return {f: round(100 * stats.accuracy(fam[f]), 3) for fams in data.ELEVEN.values() for f in fams}


def ranking_paired(a: list[dict], b: list[dict], reps: int = 1000, seed: int = 0) -> dict:
    """a minus b on the equal-weight mean accuracy over the 11 sets, a text drawn once for every set that asks about it."""
    by_id = {p["id"]: p for p in b}
    fam_a: dict[str, list[dict]] = defaultdict(list)
    fam_b: dict[str, list[dict]] = defaultdict(list)
    for pa in a:
        pb = by_id.get(pa["id"])
        if pb is None or pb.get("correct") is None:
            continue
        fam_a[pa["family"]].append(pa)
        fam_b[pa["family"]].append(dict(pb, family=pa["family"], key=pa["key"]))
    eleven = [f for fams in data.ELEVEN.values() for f in fams]
    sa, sb = stats.mean_samples([fam_a, fam_b], stats.accuracy, reps, seed, joint=True)
    diffs = sorted(100 * (x - y) for x, y in zip(sa, sb))
    point = 100 * sum(stats.accuracy(fam_a[f]) - stats.accuracy(fam_b[f]) for f in eleven) / len(eleven)
    return {"difference": round(point, 3),
            "ci95": [round(diffs[int(0.025 * reps)], 3), round(diffs[int(0.975 * reps) - 1], 3)],
            "items": sum(len(v) for v in fam_a.values())}


def ranking_ours(model: str, reading: str):
    """Martelo-1's or S5-nano's accuracy on the 11 sets read one of three ways."""
    u = Unit()
    want = data.inputs("ranking_checks.json")["models"][model]
    acc = eleven_accuracy(ranking_reading(model, reading))
    u.same(f"ranking {model} {reading}", acc, want["accuracy"][reading], len(acc))
    u.same(f"ranking {model} {reading} mean", round(sum(acc.values()) / len(acc), 3), want["mean"][reading])
    return u.result()


def ranking_other(model: str):
    """A model ranked beside Martelo-1: its accuracies, and Martelo-1 minus it on the mean accuracy."""
    u = Unit()
    want = data.inputs("ranking_checks.json")["models"][model]
    theirs = [dict(p, key=p["cluster"]) for part in data.ELEVEN for p in data.items(part, model)
              if p["family"] in data.ELEVEN[part] and not p["unsupported"]]
    acc = eleven_accuracy(theirs)
    u.same(f"ranking {model}", acc, want["accuracy"], len(acc))
    u.same(f"ranking {model} mean", round(sum(acc.values()) / len(acc), 3), want["mean"])
    got = ranking_paired(ranking_reading("martelo-1", "set"), theirs)
    u.same(f"ranking: Martelo-1 minus {model}", got, {k: want["martelo_minus_model"][k] for k in got}, 4)
    return u.result()


def naive_accuracy():
    """The naive control's, the base's and Martelo-1's accuracies on the 11 sets, and the naive control's share."""
    u = Unit()
    s = data.inputs("naive/summary.json")
    acc = {m: eleven_rows(m) for m in ("s5-nano", "naive", "martelo-1")}
    for m in acc:
        u.same(f"naive summary: {m}", acc[m], s["accuracy"][m], 12)
    share = (acc["naive"]["mean11"] - acc["s5-nano"]["mean11"]) / (acc["martelo-1"]["mean11"] - acc["s5-nano"]["mean11"])
    u.same("naive control's share of the gain", share, s["naive_share_of_gain_mean11"])
    return u.result()


def naive_pair(part: str, x: str, y: str):
    """y minus x, the naive control against the base or Martelo-1 against the naive control."""
    u = Unit()
    s = data.inputs("naive/summary.json")
    d = stats.compare(data.run(part, x), data.run(part, y), joint=True)
    u.same(f"naive: {y} minus {x}, {part}", pt(d), s["skill_differences"][f"{y}-minus-{x}:{part}"], 3)
    w = data.inputs(f"naive/compare-{data.RUN[x]}-vs-{data.RUN[y]}-{part}.json")["skill_difference"]
    u.same(f"naive: {y} minus {x}, {part}, every task", d, {k: w[k] for k in d}, 3 + 6 * len(w["per_family"]))
    return u.result()


def decomposition_checkpoint(key: str):
    """One checkpoint of the decomposition: its accuracies on the 11 sets and their mean."""
    u = Unit()
    want = data.inputs("decomp/summary.json")["systems"][key]
    acc = eleven_rows(LADDER[key])
    u.same(f"decomposition {key} mean", acc["mean11"], want["mean11"])
    u.same(f"decomposition {key}", {f: acc[f] for f in want["accuracy"]}, want["accuracy"], len(want["accuracy"]))
    return u.result()


def decomposition_step(name: str, part: str):
    """One step of the decomposition, the later checkpoint minus the earlier, on one group of sets."""
    u = Unit()
    c = data.inputs("decomp/summary.json")["contrasts"][name]
    d = stats.compare(data.run(part, LADDER[c["earlier"]]), data.run(part, LADDER[c["later"]]), joint=True)
    u.same(f"decomposition {name} {part}", pt(d), c[part], 3)
    return u.result()


def november_vs(model: str, families=frozenset(NOVEMBER), joint: bool = False) -> dict:
    return pt(stats.compare(data.run("november", model), data.run("november", "martelo-1"), families=set(families),
                            groups=True, joint=joint))


def november(model: str):
    """Martelo-1 minus one model on the November acts, as the comparisons were fixed and with the joint draw."""
    u = Unit()
    s = data.inputs("post/summary.json")
    if model == "s5-nano":
        u.same("November C1", november_vs(model), s["C1_martelo1_minus_s5nano"], 3)
        u.same("November C1, joint draw", november_vs(model, joint=True), s["C1_across"], 3)
        want = data.inputs("post/compare_body_s5-nano.json")["skill_difference"]
        d = stats.compare(data.run("november", "s5-nano"), data.run("november", "martelo-1"),
                          families={"records/dou_body"}, groups=True)
        u.same("November ministry, the base", [d["difference"], d["ci95"]], [want["difference"], want["ci95"]], 3)
    elif model == "naive":
        u.same("November naive", november_vs(model), s["naive_minus_martelo1_reversed"], 3)
        u.same("November naive, joint draw", november_vs(model, joint=True), s["naive_across"], 3)
    else:
        if model in s["C2_martelo1_minus_each_small_model"]:
            u.same(f"November C2 {model}", november_vs(model), s["C2_martelo1_minus_each_small_model"][model], 3)
            u.same(f"November C2 {model}, joint draw", november_vs(model, joint=True), s["C2_across"][model], 3)
        c3 = s["C3_martelo1_minus_best_other_on_the_ministry"]
        if model == c3["model"]:
            got = november_vs(model, families={"records/dou_body"})
            u.same("November C3", got, {k: c3[k] for k in got}, 3)
    if model in s["accuracy"]:
        fam = by_family(data.items("november", model))
        want = s["accuracy"][model]
        u.same(f"November accuracy {model}", {f: 100 * stats.accuracy(fam[f]) for f in want}, want, len(want))
    return u.result()


def score_rule():
    """Martelo-1 on the two score sets by the median (the tables) and by the most probable level."""
    u = Unit()
    want = data.inputs("score_rule.json")["martelo-1"]
    fam = by_family(data.items("public", "martelo-1"))
    for f, w in want.items():
        rows_ = fam[f]
        median = round(100 * sum(bool(p["correct"]) for p in rows_) / len(rows_), 2)
        probable = round(100 * sum(scoring.most_probable(p) in p["accepted"] for p in rows_) / len(rows_), 2)
        u.same(f"score rule {f}", {"median": median, "most_probable": probable}, w, 2)
    return u.result()


def plan() -> list[tuple[str, str, tuple]]:
    """(check, unit function's name, its arguments), in the order the checks are reported."""
    units = []
    for model in ("martelo-1", "s5-nano"):
        for part in data.PARTS:
            units.append(("answers from the logits", "answers", (model, part)))
    for part in data.ELEVEN:
        units.append(("accuracy of every model on the 11 sets", "rows", (part,)))
    for part in data.ELEVEN:
        units.append(("the exact counts behind the means", "counts", (part,)))
    units.append(("the exact counts behind the means", "hosted_counts", ()))
    for model, groups in data.inputs("class_tests_full.json").items():
        for part in groups:
            units.append(("Table 11's paired tests", "class_test", (model, part)))
    units.append(("the DOU's ministry and the knowledge sets", "pairs", ()))
    for model in ("martelo-1", "s5-nano"):
        for reading in ("set", "served", "one"):
            units.append(("the ranking's readings and intervals", "ranking_ours", (model, reading)))
    for model in data.inputs("ranking_checks.json")["models"]:
        if model not in ("martelo-1", "s5-nano"):
            units.append(("the ranking's readings and intervals", "ranking_other", (model,)))
    units.append(("the naive control", "naive_accuracy", ()))
    for part in data.ELEVEN:
        for x, y in (("s5-nano", "naive"), ("naive", "martelo-1")):
            units.append(("the naive control", "naive_pair", (part, x, y)))
    for key in LADDER:
        units.append(("where the gain comes from", "decomposition_checkpoint", (key,)))
    for name in data.inputs("decomp/summary.json")["contrasts"]:
        for part in data.ELEVEN:
            units.append(("where the gain comes from", "decomposition_step", (name, part)))
    for model in data.models("november"):
        units.append(("the November acts", "november", (model,)))
    units.append(("the score rule", "score_rule", ()))
    return units


def run_unit(name: str, args: tuple) -> tuple[int, list[str]]:
    try:
        return globals()[name](*args)
    finally:
        data.items.cache_clear()   # a worker keeps only what its current unit reads


def sts_readings() -> None:
    """ASSIN 2 STS read four ways, for the record (the paper reports the first)."""
    print("ASSIN 2 STS, accuracy in %:")
    for model in ("martelo-1", "s5-nano"):
        rows_ = [p for p in data.items("public", model) if p["family"] == "similarity/assin2_sts"]
        tables = 100 * sum(bool(p["correct"]) for p in rows_) / len(rows_)
        probable = 100 * sum(scoring.most_probable(p) in p["accepted"] for p in rows_) / len(rows_)
        one = 100 * sum(scoring.lower_median(p["options"], p["logits"], 1.0) in p["accepted"] for p in rows_) / len(rows_)
        rounded = 100 * sum(p["answer"] == p["gold"] for p in rows_) / len(rows_)
        halfway = sum(len(p["accepted"]) > 1 for p in rows_)
        print(f"  {model}: {tables:.1f} by the paper's rule (the median at the fitted temperature, either level of a gold"
              f" halfway between two: {halfway} of {len(rows_)} pairs) | {probable:.1f} by the most probable level |"
              f" {one:.1f} by the median at temperature 1 | {rounded:.1f} by the median, right only at the rounded gold")


def main(workers: int | None = None) -> int:
    if sys.version_info < (3, 12):   # Python 3.12's sum() of floats (compensated) is the one the evaluation ran with
        print("Python 3.12 or later is needed: earlier versions add floats differently, and the values would agree only"
              " to about 1e-13")
        return 1
    units = plan()
    workers = workers or min(6, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(run_unit, [u[1] for u in units], [u[2] for u in units]))
    totals: dict[str, list] = {}
    for (check, _, _), (n, failures) in zip(units, results):
        t = totals.setdefault(check, [0, []])
        t[0] += n
        t[1].extend(failures)
    every = []
    for check, (n, failures) in totals.items():
        print(f"  {'ok' if not failures else 'DIFFERS'}  {check}: {n:,} values")
        every.extend(failures)
    sts_readings()
    if every:
        print(f"\n{len(every)} values differ:")
        for line in every[:40]:
            print("  " + line)
        return 1
    print("every recomputed value equals the paper's")
    return 0


if __name__ == "__main__":
    n = int(sys.argv[sys.argv.index("--workers") + 1]) if "--workers" in sys.argv else None
    sys.exit(main(n))
