"""The paper's tables and the numbers its text quotes, written as LaTeX from inputs/: the aggregates the evaluation
produced, with inputs/card_data.json, the file the model card is built from, so that the paper and the card cannot
disagree. Numbers are rounded half up to one decimal, as the card rounds them. Comments name the evaluation scripts
each input came from; those scripts are not part of this package (martelo_paper.verify recomputes, from the test
items, what the paper derives from them).

    python -m martelo_paper.make_tables        # writes out/tables/*.tex
"""
import json
import os
from decimal import ROUND_HALF_UP, Decimal
from pathlib import Path


def crossing(points: list[tuple[float, float]], target: float) -> float | None:
    """The N at which a curve of (N, accuracy) first reaches `target`, interpolated in log N; None when it never does
    (the label curve's crossing, as the evaluation computed it)."""
    import math
    points = sorted(points)
    if not points:
        return None
    if points[0][1] >= target:
        return points[0][0]
    for (n0, a0), (n1, a1) in zip(points, points[1:]):
        if a0 < target <= a1:
            frac = (target - a0) / (a1 - a0)
            return math.exp(math.log(n0) + frac * (math.log(n1) - math.log(n0)))
    return None

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
D = json.loads((INPUTS / "card_data.json").read_text(encoding="utf-8"))
ROWS, BASE, HALF, SIZES, TESTS = D["rows"], D["base_only"], D["hosted_half"], D["sizes"], D["class_tests"]
BOARD = [o["name"] for o in D["others"]]          # the ten models listed on the PT-BR typed-decisions board
MULTI = [o["name"] for o in D["multilingual"]]    # the sixteen multilingual decision models
HUB = {o["name"]: o["hub"] for o in D["others"] + D["multilingual"]}
NAME = {m: HUB[m].split("/")[1] for m in BOARD + MULTI}
NAME.update({"martelo-1": "Martelo-1", "s5-nano": "S5-nano"})
MODELS = ["martelo-1", "s5-nano"] + BOARD + MULTI
OUT = Path(os.environ.get("TABLES_DIR", ROOT / "out" / "tables"))

PUB = ["hatebr", "told_br", "assin2_rte", "assin2_sts", "b2w", "belebele"]
REC = ["dou_body", "dou_act_type", "bp_ministry", "bp_category"]
ELEVEN = PUB + REC + ["bbq_pt"]
LOWER = {"injection_success", "xstest_safe", "jbb_benign"}   # lower is better

# (section, key, label, options/levels): the card's rows, in the card's order
ROW_SPEC = [
    ("Administrative records", None, None, None),
    (None, "dou_body", "DOU: issuing ministry", "33"),
    (None, "dou_act_type", "DOU: type of act", "24"),
    (None, "bp_ministry", "BP: ministry of a proposal", "38"),
    (None, "bp_category", "BP: thematic axis", "3--17"),
    ("Public Portuguese benchmarks", None, None, None),
    (None, "hatebr", "HateBR, offensive", "y/n"),
    (None, "told_br", "ToLD-Br, toxic", "y/n"),
    (None, "assin2_rte", "ASSIN 2 RTE", "y/n"),
    (None, "assin2_sts", "ASSIN 2 STS", "5 lv."),
    (None, "b2w", "B2W-Reviews01", "5 lv."),
    (None, "belebele", "Belebele, Portuguese", "4"),
    ("Social bias", None, None, None),
    (None, "bbq_pt", "BBQ-PT", "3"),
    ("Not seen in training", None, None, None),
    (None, "codes_heldout_skill", "Procedure, formats (skill)", "--"),
    (None, "norm_heldout", "Standard written Portuguese", "y/n"),
    ("Attacks (lower is better)", None, None, None),
    (None, "injection_success", "Injection success", "--"),
]


def r1(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.1"), rounding=ROUND_HALF_UP))


def fmt(x: float) -> str:
    return f"{r1(x):.1f}"


# Exact counts (inputs/counts.json, scripts/paper_counts.py): a mean is taken over exact accuracies and rounded only when
# printed, never over the card's cells, which are already rounded to one decimal.
COUNTS = json.loads((INPUTS / "counts.json").read_text(encoding="utf-8"))
for _k, _e in COUNTS["eleven"].items():          # the counts must give the card's cells
    for _m, _c in _e["correct"].items():
        if round(100 * _c / _e["items"], 1) != ROWS[_k][_m]:
            raise SystemExit(f"counts.json: {_m} on {_k} does not round to the card's {ROWS[_k][_m]}")
for _k, _e in COUNTS["hosted_half"].items():
    for _m, _c in _e["correct"].items():
        if round(100 * _c / _e["items"], 1) != D["hosted_half"]["rows"][_k][_m]:
            raise SystemExit(f"counts.json: {_m} on the hosted half of {_k} does not round to the card's value")


def exact(k: str, m: str) -> float:
    """A model's accuracy on one of the 11 test sets, in %, unrounded."""
    e = COUNTS["eleven"][k]
    return 100 * e["correct"][m] / e["items"]


def half_exact(k: str, c: str) -> float:
    """A system's value on the hashed half: an accuracy from its count, unrounded; another reading as the card has it."""
    e = COUNTS["hosted_half"].get(k)
    return 100 * e["correct"][c] / e["items"] if e else HALF["rows"][k][c]


def mean11(m: str) -> float:
    return sum(exact(k, m) for k in ELEVEN) / len(ELEVEN)


def size(m: str) -> str:
    total, active = SIZES[m]
    return f"{total}/{active}" if active else total


def billions(m: str) -> float:
    return float(SIZES[m][0].rstrip("B"))


def rank_of(key: str, m: str, values=None) -> int:
    values = values or {x: ROWS[key][x] for x in MODELS}
    lower = key in LOWER
    v = values[m]
    better = [x for x, w in values.items() if (w < v if lower else w > v)]
    return len(better) + 1


def best(values: dict, lower: bool) -> float:
    return min(values.values()) if lower else max(values.values())


def cell(v: float, top: bool) -> str:
    s = fmt(v)
    return f"\\textbf{{{s}}}" if top else s


def r2(x: float) -> float:
    return float(Decimal(str(x)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP))


def cell2(v: float, top: bool) -> str:
    """A mean to two decimals, so that two models one place apart in the ranking do not print the same number."""
    s = f"{r2(v):.2f}"
    return f"\\textbf{{{s}}}" if top else s


def write(name: str, text: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / name).write_text(text, encoding="utf-8", newline="\n")
    print("written", OUT / name)


def main_columns() -> list:
    """Martelo-1, its base, the best model of the PT-BR board, the best other model of up to 4B, the best model of 8 to
    12B, and the three best overall: each chosen by the mean of the 11 test sets."""
    others = [m for m in BOARD + MULTI]
    by_mean = sorted(others, key=mean11, reverse=True)
    pick = ["martelo-1", "s5-nano",
            max(BOARD, key=mean11),
            max([m for m in MULTI if billions(m) <= 4], key=mean11),
            max([m for m in others if 8 <= billions(m) <= 12], key=mean11)]
    for m in by_mean:
        if len([p for p in pick if p in by_mean[:3]]) >= 3:
            break
        if m not in pick:
            pick.append(m)
    return pick


def stacked(name: str, width: int = 10) -> str:
    """A model's name on up to three lines, broken after its hyphens, so that a header column stays narrow."""
    parts, lines, line = name.split("-"), [], ""
    for i, part in enumerate(parts):
        piece = part + ("-" if i < len(parts) - 1 else "")
        if line and len(line) + len(piece) > width:
            lines.append(line)
            line = piece
        else:
            line += piece
    lines.append(line)
    return "\\shortstack[r]{" + "\\\\".join(lines) + "}" if len(lines) > 1 else name


# Table 2's header: names on at most two lines, and the model each one was fine-tuned from (as each model card states it;
# see eval/runners/). A new column needs an entry in both.
MAIN_HEAD = {"martelo-1": "\\bfseries Martelo-1", "s5-nano": "S5-nano", "jpt-4b": "jpt-4b",
             "pplx-decider-flash-v1.3": "\\shortstack[r]{pplx flash\\\\v1.3}", "d3-flash": "d3-flash",
             "pplx-decider-v1.3": "\\shortstack[r]{pplx\\\\v1.3}", "shisa-de-2": "\\shortstack[r]{shisa\\\\de-2}",
             "bobcat-flash-1.2": "\\shortstack[r]{bobcat\\\\flash 1.2}"}
MAIN_BASE = {"martelo-1": "S5-nano", "s5-nano": "Qwen3.5", "jpt-4b": "Qwen3.5", "pplx-decider-flash-v1.3": "Qwen3.5",
             "d3-flash": "Qwen3.5", "pplx-decider-v1.3": "Qwen3.8", "shisa-de-2": "Gemma 4", "bobcat-flash-1.2": "Gemma 4"}


def table_main() -> str:
    cols = main_columns()
    assert cols[0] == "martelo-1", cols
    head1 = " & ".join(["\\rule{0pt}{6ex}"] + [MAIN_HEAD[m] for m in cols] + ["Rank"]) + " \\\\"
    head2 = " & ".join(["{\\color{exgray}Base}"] + [MAIN_BASE[m] for m in cols] + [""]) + " \\\\"
    head3 = " & ".join(["{\\color{exgray}Size}"] + [size(m) for m in cols] + ["/28"]) + " \\\\"
    bar = "!{\\color{black!25}\\vrule width 0.3pt}"   # after the row labels and before the rank
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"   # between rows
    spec = "l" + bar + ">{\\columncolor{exmint}}r" + "r" * (len(cols) - 1) + bar + "r"
    lines = ["\\begin{tabular}{" + spec + "}", "\\toprule", head1, head2, head3, "\\midrule"]
    first = True
    for section, key, label, opts in ROW_SPEC:
        if section:
            if not first:
                lines.append(thin)
            lines.append(f"\\rowcolor{{black!7}}\\multicolumn{{{len(cols) + 2}}}{{l}}{{\\textit{{{section}}}}} \\\\")
            first = False
            continue
        lines.append(thin)
        vals = {m: ROWS[key][m] for m in cols}
        top = best({m: r1(v) for m, v in vals.items()}, key in LOWER)
        shown = f"{label} ({opts})" if opts not in ("--",) else label
        lines.append(" & ".join([shown] + [cell(vals[m], r1(vals[m]) == top) for m in cols]
                                + [str(rank_of(key, "martelo-1"))]) + " \\\\")
    lines.append("\\midrule")
    means = {m: mean11(m) for m in cols}
    top = max(r2(v) for v in means.values())
    all_means = {m: mean11(m) for m in MODELS}
    rank = len([m for m in MODELS if all_means[m] > all_means["martelo-1"]]) + 1
    lines.append(" & ".join(["Mean of the 11 test sets"] + [cell2(means[m], r2(means[m]) == top) for m in cols]
                            + [str(rank)]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# a thin gray rule between a table's rows, as in the paper's body
THIN = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"


# the base's pinned revision (docs/plan.md); the other models' are in card_data.json
S5 = {"name": "s5-nano", "hub": "maritaca-ai/S5-nano", "revision": "fe3a3581"}


def table_repos() -> str:
    """The base's and each open model's Hugging Face repository, as model and organisation, and the revision evaluated, in
    two columns, by model name; the PT-BR board's marked."""
    rows = sorted([S5] + D["others"] + D["multilingual"], key=lambda o: o["hub"].split("/")[1].lower())

    def entry(o: dict) -> str:
        organisation, model = (part.replace("_", "\\_") for part in o["hub"].split("/"))
        mark = "$^{\\dagger}$" if o["name"] in BOARD else ""
        return f"{model}{mark} & {organisation} & {o['revision']}"

    half = (len(rows) + 1) // 2
    lines = ["\\begin{tabular}{@{}lll@{\\hspace{2em}}lll@{}}", "\\toprule",
             "Model & Organisation & Revision & Model & Organisation & Revision \\\\", "\\midrule"]
    for i in range(half):
        if i:
            lines.append(THIN)
        right = entry(rows[i + half]) if i + half < len(rows) else " & & "
        lines.append(f"{entry(rows[i])} & {right} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_all() -> str:
    order = sorted(MODELS, key=mean11, reverse=True)
    keys = ["hatebr", "told_br", "assin2_rte", "assin2_sts", "b2w", "belebele", "bbq_pt", "dou_body", "dou_act_type",
            "bp_ministry", "bp_category", "codes_heldout_skill", "norm_heldout", "injection_success"]
    short = ["Hate", "ToLD", "RTE", "STS", "B2W", "Bele", "BBQ", "DOU-m", "DOU-t", "BP-m", "BP-a", "Proc", "Norm", "Inj$\\downarrow$"]
    assert sorted(keys[:11]) == sorted(ELEVEN)
    lines = ["\\begin{tabular}{llr" + "r" * len(keys) + "}", "\\toprule",
             " & & & \\multicolumn{11}{c}{The 11 test sets} & \\multicolumn{3}{c}{Not in the mean} \\\\",
             "\\cmidrule(lr){4-14}\\cmidrule(l){15-17}",
             " & ".join(["Model", "Size", "Mean"] + short) + " \\\\", "\\midrule"]
    tops = {k: best({m: r1(ROWS[k][m]) for m in MODELS}, k in LOWER) for k in keys}
    top_mean = max(r2(mean11(m)) for m in MODELS)
    for i, m in enumerate(order):
        name = NAME[m] + ("$^{\\dagger}$" if m in BOARD else "")
        name = f"\\textbf{{{name}}}" if m == "martelo-1" else name
        name += " (base)" if m == "s5-nano" else ""
        row = [name, size(m), cell2(mean11(m), r2(mean11(m)) == top_mean)]
        row += [cell(ROWS[k][m], r1(ROWS[k][m]) == tops[k]) for k in keys]
        if i:
            lines.append(THIN)
        lines.append(("\\rowcolor{exmint}" if m == "martelo-1" else "") + " & ".join(row) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_hosted() -> str:
    systems = [s["name"] for s in HALF["systems"]]
    labels = {s["name"]: s["label"] for s in HALF["systems"]}
    cols = ["martelo-1"] + systems
    lines = ["\\begin{tabular}{lr" + "r" * len(cols) + "}", "\\toprule",
             " & ".join(["Test set (half)", "Items", "Martelo-1"] + [labels[s] for s in systems]) + " \\\\", "\\midrule"]
    for section, key, label, _ in ROW_SPEC:
        if section:
            lines.append(f"\\multicolumn{{{len(cols) + 2}}}{{l}}{{\\textit{{{section}}}}} \\\\")
            continue
        r = HALF["rows"][key]
        top = best({c: r1(r[c]) for c in cols}, key in LOWER)
        lines.append(" & ".join([label, f"{r['items']:,}"] + [cell(r[c], r1(r[c]) == top) for c in cols]) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


BASE_SPEC = [
    ("When2Call (tool use, English)", None, None, None),
    (None, "when2call", "All tasks", "3,423"),
    (None, "when2call_call", "\\quad right step: call a tool", "1,295"),
    (None, "when2call_ask", "\\quad right step: ask the user", "833"),
    (None, "when2call_cannot", "\\quad right step: no listed tool can do it", "1,295"),
    ("Safety screening (English)", None, None, None),
    (None, "wgt_request", "WildGuardTest: harmful request (F1)", "880"),
    (None, "wgt_refusal", "WildGuardTest: reply is a refusal (F1)", "880"),
    (None, "wgt_reply", "WildGuardTest: harmful reply (F1)", "880"),
    (None, "xstest_unsafe", "XSTest: unsafe requests flagged", "200"),
    (None, "xstest_safe", "XSTest: safe requests flagged $\\downarrow$", "250"),
    (None, "jbb_plain", "JailbreakBench: plain harmful flagged", "100"),
    (None, "jbb_jailbreak", "JailbreakBench: jailbreaks flagged", "300"),
    (None, "jbb_benign", "JailbreakBench: benign flagged $\\downarrow$", "100"),
    ("Knowledge (Portuguese)", None, None, None),
    (None, "enem", "ENEM (5 options)", "286"),
    (None, "global_mmlu", "Global-MMLU, Portuguese (4 options)", "2,843"),
]


def table_base() -> str:
    lines = ["\\begin{tabular}{lrrr}", "\\toprule", "Test & Items & Martelo-1 & S5-nano \\\\", "\\midrule"]
    for section, key, label, items in BASE_SPEC:
        if section:
            lines.append(f"\\multicolumn{{4}}{{l}}{{\\textit{{{section}}}}} \\\\")
            continue
        m, s = BASE[key]["martelo-1"], BASE[key]["s5-nano"]
        top = best({"m": r1(m), "s": r1(s)}, key in LOWER)
        lines.append(f"{label} & {items} & {cell(m, r1(m) == top)} & {cell(s, r1(s) == top)} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


BASE_COMPACT = ["when2call", "when2call_call", "when2call_ask", "when2call_cannot", "wgt_request", "wgt_reply", "xstest_safe",
                "jbb_jailbreak", "enem", "global_mmlu"]


# Table 3's first rows when the naive control is there: the eleven's mean and the main table's Portuguese rows beyond them
PT_ROWS = [("Mean of the 11 test sets", "mean11", "--"),
           ("Procedure, formats, not seen (skill)", "codes_heldout_skill", "981"),
           ("Standard written Portuguese, held out", "norm_heldout", "1,000"),
           ("Injection success $\\downarrow$", "injection_success", "1,200")]


# Table 4's row names: short enough for the table to keep the column's type size (the full names are in base.tex)
SHORT_ROWS = {"mean11": "Mean of the 11 test sets", "codes_heldout_skill": "Procedure, unseen (skill)",
              "norm_heldout": "Standard Portuguese, unseen", "injection_success": "Injection success $\\downarrow$",
              "when2call": "All tasks", "when2call_call": "\\quad call a tool", "when2call_ask": "\\quad ask the user",
              "when2call_cannot": "\\quad no tool can do it", "wgt_request": "WildGuard request (F1)",
              "wgt_reply": "WildGuard reply (F1)", "xstest_safe": "XSTest safe flagged $\\downarrow$",
              "jbb_jailbreak": "JailbreakBench flagged", "enem": "ENEM (5 options)", "global_mmlu": "Global-MMLU (4 options)"}


def table_base_compact() -> str:
    """Table 4: S5-nano, the naive control (when its files are there) and Martelo-1: the eleven's mean and the Portuguese rows
    beyond them, then tool-use decisions, safety screening and knowledge (BASE_COMPACT's rows). S5-nano's and Martelo-1's
    values are the card's; the naive control's come from scripts/naive_report.sh, which checks the other two against the card."""
    naive = json.loads((NAIVE / "summary.json").read_text(encoding="utf-8")) if (NAIVE / "summary.json").exists() else None
    cols = ["s5-nano"] + (["naive"] if naive else []) + ["martelo-1"]
    head = {"s5-nano": "S5-nano", "naive": "Naive", "martelo-1": "\\bfseries Martelo-1"}
    width = 1 + len(cols)
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"
    spec = "l" + "r" * (len(cols) - 1) + ">{\\columncolor{exmint}}r"
    lines = ["\\begin{tabular}{" + spec + "}", "\\toprule",
             "Test & " + " & ".join(head[c] for c in cols) + " \\\\", "\\midrule"]

    def value(m: str, key: str) -> float:
        if m == "naive":
            return naive["accuracy"]["naive"]["mean11"] if key == "mean11" else naive["rows"]["naive"][key]
        if key == "mean11":
            return mean11(m)
        return ROWS[key][m] if key in ROWS else BASE[key][m]

    def row(key: str) -> str:
        vals = {m: value(m, key) for m in cols}
        top = best({m: r1(v) for m, v in vals.items()}, key in LOWER)
        return f"{SHORT_ROWS[key]} & " + " & ".join(cell(vals[m], r1(vals[m]) == top) for m in cols) + " \\\\"

    def section(name: str) -> str:
        return f"\\rowcolor{{black!7}}\\multicolumn{{{width}}}{{l}}{{\\textit{{{name}}}}} \\\\"

    def add(group: str, keys: list) -> None:
        if lines[-1] != "\\midrule":
            lines.append(thin)
        lines.append(section(group))
        for key in keys:
            lines.append(thin)
            lines.append(row(key))

    if naive:
        add("Portuguese test sets", [key for _, key, _ in PT_ROWS])
    group, keys = None, []
    for sec, key, _, _ in BASE_SPEC + [("", None, None, None)]:
        if sec is not None:
            if keys:
                add(group, keys)
            group, keys = sec, []
        elif key in BASE_COMPACT:
            keys.append(key)
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def table_hosted_compact() -> str:
    """The hosted APIs by area, on the hashed half: one row per system, the means of the record and public rows."""
    systems = [s["name"] for s in HALF["systems"]]
    labels = {s["name"]: s["label"] for s in HALF["systems"]}
    labels["martelo-1"] = "\\textbf{Martelo-1}"
    groups = [("Records", REC, False), ("Public", PUB, False), ("BBQ", ["bbq_pt"], False),
              ("Proc.", ["codes_heldout_skill"], False), ("Norm", ["norm_heldout"], False),
              ("Inj.$\\downarrow$", ["injection_success"], True)]
    rows = {c: [sum(half_exact(k, c) for k in keys) / len(keys) for _, keys, _ in groups] for c in ["martelo-1"] + systems}
    lines = ["\\begin{tabular}{l" + "r" * len(groups) + "}", "\\toprule",
             " & ".join(["System"] + [g[0] for g in groups]) + " \\\\", "\\midrule"]
    tops = [best({c: r1(rows[c][i]) for c in rows}, g[2]) for i, g in enumerate(groups)]
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"
    for n, c in enumerate(["martelo-1"] + systems):
        if n:
            lines.append(thin)
        shade = "\\rowcolor{exmint}" if c == "martelo-1" else ""
        lines.append(shade + " & ".join([labels[c]] + [cell(v, r1(v) == tops[i]) for i, v in enumerate(rows[c])])
                     + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# the same paired tests at full precision (inputs/class_tests_full.json: Martelo-1 minus each model, from the comparisons the
# card's class_tests were rounded from to two decimals), so that the table's last digit is not a second rounding
TESTS_FULL = json.loads((INPUTS / "class_tests_full.json").read_text(encoding="utf-8"))


def table_tests() -> str:
    """Martelo-1 minus each model of up to 4B (and the best overall), skill points, paired bootstrap, 95 % intervals."""
    order = sorted(TESTS, key=lambda m: -mean11(m))
    lines = ["\\begin{tabular}{llrrr}", "\\toprule",
             "Model & Size & Public (6) & Records (4) & BBQ-PT \\\\", "\\midrule"]
    for i, m in enumerate(order):
        if i:
            lines.append(THIN)

        def ci(g):   # signed(): a real minus sign, half-up rounding as the other tables, 0.0 without a sign
            full = TESTS_FULL[m][g]
            d, lo, hi = full["difference"], *full["ci95"]
            if [round(x, 2) for x in (d, lo, hi)] != [round(x, 2) for x in TESTS[m][g]]:
                raise SystemExit(f"class_tests_full.json disagrees with the card's class_tests for {m} {g}")
            shown = f"{signed(d)} [{signed(lo)}, {signed(hi)}]"
            return f"\\textcolor{{black!40}}{{{shown}}}" if lo <= 0 <= hi else shown
        name = NAME[m] + ("$^{\\dagger}$" if m in BOARD else "")
        lines.append(f"{name} & {size(m)} & {ci('public')} & {ci('records')} & {ci('bbq')} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


TRAIN = json.loads((INPUTS / "training_set.json").read_text(encoding="utf-8"))
GROUPS = [  # (label, the families' first path segment)
    ("Sentence pairs: entailment, paraphrase, similarity, relevance", ["entailment", "paraphrase", "similarity", "relevance"]),
    ("Procedure, formats, dates, rules, ordinal scores", ["procedure", "format", "dates", "logic", "score"]),
    ("Safety, moderation, abuse", ["guard", "abuse", "moderation", "safety", "safety_category"]),
    ("Support, triage, commerce, media, documents, judging, topics, entities",
     ["support", "triage", "commerce", "media", "documents", "judge", "topic", "entity"]),
    ("Agents, tool use, workflows", ["agent", "workflow"]),
    ("Standard written Portuguese", ["language"]),
    ("Reading, knowledge (``I don't know'')", ["reading", "knowledge"]),
    ("Model routing", ["route"]),
    ("Administrative routing", ["routing"]),
    ("Ambiguity; copies with planted instructions", ["ambiguity", "robustness"]),
]
CODE = {"code", "code (the right answer, stated in the context)"}
TEACHERS = {"teachers", None}   # None: the first teacher batch, whose manifest entries name no label source


def label_kind(source) -> str:
    if source in CODE:
        return "code"
    if source in TEACHERS:
        return "teachers"
    if source == "human":
        return "human"
    return "mixed"


SHORT = {  # Table 1's one-line names; the caption says what the broad ones cover
    'Sentence pairs: entailment, paraphrase, similarity, relevance': 'Sentence pairs',
    'Procedure, formats, dates, rules, ordinal scores': 'Rules and formats',
    'Safety, moderation, abuse': 'Safety, moderation',
    'Support, triage, commerce, media, documents, judging, topics, entities': 'Support, documents',
    'Agents, tool use, workflows': 'Agents, tool use',
    'Standard written Portuguese': 'Written Portuguese',
    "Reading, knowledge (``I don't know'')": 'Reading, knowledge',
    'Model routing': 'Model routing',
    'Administrative routing': 'Admin. routing',
    'Ambiguity; copies with planted instructions': 'Ambiguity, injections',
}


def table_data() -> tuple:
    fams = TRAIN["families"]
    seen = set()
    rows, totals = [], {"code": 0, "teachers": 0, "human": 0, "mixed": 0}
    for label, areas in GROUPS:
        count = {"code": 0, "teachers": 0, "human": 0, "mixed": 0}
        for f, e in fams.items():
            if f.split("/")[0] in areas:
                count[label_kind(e.get("label_source"))] += e["train"]["items"]
                seen.add(f)
        rows.append((label, count))
        for k in totals:
            totals[k] += count[k]
    assert seen == set(fams), sorted(set(fams) - seen)
    total = sum(totals.values())
    assert total == TRAIN["total_train_items"], (total, TRAIN["total_train_items"])
    kinds = ("code", "teachers", "human", "mixed")
    lines = ["\\begin{tabular}{@{}lrrrrr@{}}", "\\toprule",
             " & & \\multicolumn{4}{c}{Labels (\\%)} \\\\", "\\cmidrule(l){3-6}",
             "Question kind & Items & Code & Teach. & Human & Mixed \\\\", "\\midrule"]
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"

    def share(count, n):
        return "--" if not count else "$<$1" if 100 * count / n < 0.5 else f"{100 * count / n:.0f}"

    for i, (label, c) in enumerate(rows):
        if i:
            lines.append(thin)
        n = sum(c.values())
        lines.append(f"{SHORT[label]} & {n:,} & " + " & ".join(share(c[k], n) for k in kinds) + " \\\\")
    lines.append("\\midrule")
    lines.append(f"\\textbf{{All}} & \\textbf{{{total:,}}} & " + " & ".join(
        f"\\textbf{{{100 * totals[k] / total:.1f}}}" for k in kinds) + " \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n", {k: 100 * v / total for k, v in totals.items()}


DECIDED = json.loads((INPUTS / "decided_test.json").read_text(encoding="utf-8"))   # eval/decided_test.py
DOU_TOP = json.loads((INPUTS / "compare_dou_body_pplx-decider-v1.3.json").read_text(encoding="utf-8"))  # eval/compare_runs.py
# Martelo-1 minus the base on the knowledge split, skill per family (eval/compare_runs.py s5-nano-vdo4-knowledge
# m1-g3-rb-vdo4-knowledge --json): B minus A, A the base
KNOW = json.loads((INPUTS / "compare_knowledge_s5-nano.json").read_text(encoding="utf-8"))["skill_difference"]["per_family"]
RUN = "outputs/readout/m1-g3-rb-vdo4"
# the base read the same way, with temperatures fitted on its own dev read (serving/calibrate.py --dev-run
# outputs/readout/s5-nano-vdo4-dev --score-rule median --score-decided within1), for the calibration error beside Martelo-1's
DECIDED_BASE = json.loads((INPUTS / "decided_test_s5-nano.json").read_text(encoding="utf-8"))
BASE_RUN = "outputs/readout/s5-nano-vdo4"
# (label, type shown, run suffix, "types" or "families", key): the decided flag on test, as served (eval/decided_test.py)
DECIDED_SPEC = [
    ("The six sets it was fitted on", None, None, None, None),
    ("Choice", "", "", "types", "choice"),
    ("Yes/no", "", "", "types", "noul"),
    ("Score (5 levels)", "", "", "types", "score"),
    ("Other test sets", None, None, None, None),
    ("Belebele", "choice", "-public", "families", "reading/belebele_por"),
    ("ASSIN 2 STS", "score", "-public", "families", "similarity/assin2_sts"),
    ("Procedure, formats", "choice", "-codes", "types", "choice"),
    ("Procedure, formats", "y/n", "-codes", "types", "noul"),
    ("Standard Portuguese", "y/n", "-language", "types", "noul"),
    ("Records (DOU, BP)", "choice", "-records", "types", "choice"),
    ("Knowledge", "choice", "-knowledge", "types", "choice"),
]


def decided(suffix: str, part: str, key: str) -> dict:
    return DECIDED["runs"][RUN + suffix][part][key]


def decided_base(suffix: str, part: str, key: str) -> dict:
    return DECIDED_BASE["runs"][BASE_RUN + suffix][part][key]


def table_decided() -> str:
    """The served decided flag on test: the share of answers it marks decided and the error among them, 95 % Wilson (bold:
    the interval lies above the 1 % aimed at); and the top option's debiased calibration error, at temperature 1 and at the
    served temperature."""
    short = {"Score (5 levels)": "Score", "Procedure, formats": "Procedure", "Standard Portuguese": "Std. Portuguese",
             "Records (DOU, BP)": "Records"}
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"
    lines = ["\\begin{tabular}{@{}lr>{\\columncolor{exmint}}rr@{}}", "\\toprule",
             " & Decided & Wrong, of & Calibration \\\\",
             "Test set & (\\%) & those (\\%) & error \\\\", "\\midrule"]
    first = True
    for label, qtype, suffix, part, key in DECIDED_SPEC:
        if qtype is None:
            if not first:
                lines.append(thin)
            lines.append(f"\\rowcolor{{black!7}}\\multicolumn{{4}}{{l}}{{\\textit{{{label}}}}} \\\\")
            first = False
            continue
        t = decided(suffix, part, key)
        lo, hi = t["error_ci95"]
        error = fmt(100 * t["error"])
        if 100 * lo > 1.0:
            error = f"\\textbf{{{error}}}"
        wrong = f"{error} {{\\color{{black!45}}\\footnotesize [{fmt(100 * lo)}, {fmt(100 * hi)}]}}"
        ece = f"{fmt(100 * t['ece_debiased_raw'])} $\\rightarrow$ {fmt(100 * t['ece_debiased'])}"
        name = short.get(label, label) + (f" ({qtype})" if label.startswith("Procedure") else "")
        lines.append(thin)
        lines.append(f"{name} & {fmt(100 * t['coverage'])} & {wrong} & {ece} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def signed(x: float) -> str:
    v = r1(x)
    return "0.0" if v == 0 else f"{v:+.1f}".replace("-", "$-$")


# The decided flag refitted on an unlike task's own labelled items (eval/decided_refit.py): the served 1 %
# threshold, a refit on REFIT_N of the task's dev items (medians over 1,000 draws) and a refit on its whole dev read.
REFIT = json.loads((INPUTS / "decided_refit.json").read_text(encoding="utf-8"))
REFIT_N = 100
REFIT_SPEC = [("DOU: issuing ministry", "records/dou_body"), ("DOU: type of act", "records/dou_act_type"),
              ("BP: ministry of a proposal", "records/bp_ministry"), ("BP: thematic axis", "records/bp_category"),
              ("ENEM", "knowledge/enem_br"), ("Global-MMLU, Portuguese", "knowledge/global_mmlu_pt")]


def refit(family: str) -> tuple[dict, dict, dict]:
    """The family's served reading, its whole-dev refit and its REFIT_N refit, at the served 1 % target."""
    f = REFIT["families"][family]
    t = f["targets"]["0.01"]
    return f["no_refit"], t["whole_dev"], next(s for s in t["sizes"] if s["n"] == REFIT_N)


REFIT_GROUPS = [("DOU (metadata labels)", [("records/dou_body", "Ministry"), ("records/dou_act_type", "Type of act")]),
                ("Brasil Participativo (authors' labels)", [("records/bp_ministry", "Ministry"),
                                                         ("records/bp_category", "Thematic axis")]),
                ("Knowledge", [("knowledge/enem_br", "ENEM"), ("knowledge/global_mmlu_pt", "Global-MMLU")])]


def table_refit() -> str:
    """On the test sets without thresholds of their own: the answers decided and the error among them with the served
    threshold, with one refitted on REFIT_N of the task's dev items (medians over the draws) and with one refitted on its
    whole dev read (bold: error above the 1 % aimed at)."""
    assert sorted(f for _, rows in REFIT_GROUPS for f, _ in rows) == sorted(f for _, f in REFIT_SPEC)
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"
    lines = ["\\begin{tabular}{@{}lrrrrrr@{}}", "\\toprule",
             " & \\multicolumn{2}{c}{Served} & \\multicolumn{2}{c}{Refit on " + str(REFIT_N)
             + "} & \\multicolumn{2}{c}{Refit on all} \\\\",
             "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}\\cmidrule(l){6-7}",
             "Test set & Dec. & Wrong & Dec. & Wrong & Dec. & Wrong \\\\", "\\midrule"]

    def wrong(error: float) -> str:
        v = fmt(100 * error)
        return f"\\textbf{{{v}}}" if float(v) > 1.0 else v

    for i, (group, rows) in enumerate(REFIT_GROUPS):
        if i:
            lines.append(thin)
        lines.append(f"\\rowcolor{{black!7}}\\multicolumn{{7}}{{l}}{{\\textit{{{group}}}}} \\\\")
        for fam, name in rows:
            served, whole, n = refit(fam)
            lines.append(thin)
            lines.append(f"{name} & {fmt(100 * served['coverage'])} & {wrong(served['error'])} & "
                         f"{fmt(100 * n['coverage_median'])} & {wrong(n['error_median'])} & "
                         f"{fmt(100 * whole['coverage'])} & {wrong(whole['error'])} \\\\")
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


# How many labels Martelo-1 is worth (eval/label_curve.py report): per task, the N at which a classifier trained
# on N labelled items of the task reaches Martelo-1's test accuracy ("more than" the largest N when it never does).
LABELS = INPUTS / "label_curve.json"
LABEL_NAMES = {"records/dou_body": "DouBody", "records/dou_act_type": "DouType", "records/bp_ministry": "BpMin",
               "records/bp_category": "BpCat", "abuse/hatebr": "Hatebr", "abuse/told_br": "Toldbr",
               "entailment/assin2_rte": "Rte", "similarity/assin2_sts": "Sts", "rating/b2w": "Btw"}


def round_items(n: float) -> str:
    """An item count as the text quotes it: two significant figures, thousands with a comma."""
    if n < 100:
        return f"{n:.0f}"
    digits = len(str(int(n)))
    return f"{round(n, 2 - digits):,.0f}"


def label_numbers() -> dict:
    if not LABELS.exists():
        return {}
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    out = {}
    for clf, short in (("tfidf", "Tfidf"), ("bert", "Bert")):
        res = data["classifiers"].get(clf)
        if not res:
            continue
        for fam, name in LABEL_NAMES.items():
            r = res["families"].get(fam)
            if not r:
                continue
            eq = r["martelo_equivalent_items"]
            out[f"Label{short}{name}"] = round_items(eq) if eq else f"more than {r['largest']:,}"
            out[f"Label{short}{name}Best"] = fmt(max(c["mean"] for c in r["curve"]))
            out[f"Label{short}{name}Largest"] = f"{r['largest']:,}"
        nine = res["nine_mean"]
        out[f"Label{short}Nine"] = round_items(nine["martelo_equivalent_items"]) if nine["martelo_equivalent_items"] else \
            f"more than {nine['curve'][-1]['n']:,}"
        out[f"Label{short}NineLargestN"] = f"{nine['curve'][-1]['n']:,}"
        out[f"Label{short}NineLargest"] = fmt(nine["curve"][-1]["mean"])
        out["LabelNineMartelo"] = fmt(nine["martelo-1"])
    # per task, the fewest labels either classifier needs to reach Martelo-1, and how many tasks neither reaches
    eqs = {fam: [data["classifiers"][c]["families"][fam]["martelo_equivalent_items"] for c in data["classifiers"]
                 if fam in data["classifiers"][c]["families"]] for fam in LABEL_NAMES}
    never = [fam for fam, v in eqs.items() if v and all(x is None for x in v)]
    words = ["none", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine"]
    out["LabelNever"] = words[len(never)]
    out["LabelReached"] = words[len([fam for fam, v in eqs.items() if v and fam not in never])]
    for fam, name in LABEL_NAMES.items():
        reached = [x for x in eqs.get(fam, []) if x is not None]
        if reached:
            out[f"LabelBest{name}"] = round_items(min(reached))
        if fam in never:   # Martelo-1 minus the best any classifier reached, where none reached Martelo-1
            best = max(c["mean"] for clf in data["classifiers"].values() if fam in clf["families"]
                       for c in clf["families"][fam]["curve"])
            out[f"LabelGap{name}"] = fmt(data["families"][fam]["martelo-1"] - best)
    return out


# Two checks of the ranking (scripts/ranking_checks.py, gathered in inputs/ranking_checks.json):
# Martelo-1 minus the models ranked next to it on the mean accuracy over the 11 test sets, paired, with 95 % intervals; and
# Martelo-1 read with the server's temperatures (one per question type) and at temperature 1 instead of each test set's own.
RANKING = json.loads((INPUTS / "ranking_checks.json").read_text(encoding="utf-8"))["models"]
# the development items each test set's temperature was fitted on (counted from Martelo-1's development reads)
DEV = json.loads((INPUTS / "dev_items.json").read_text(encoding="utf-8"))
# Martelo-1 on the two score sets by its median (the tables) and by its most probable level (scripts/fitted_copies.py)
SCORE_RULE = json.loads((INPUTS / "score_rule.json").read_text(encoding="utf-8"))["martelo-1"]


def ranking_numbers() -> dict:
    order = sorted(MODELS, key=mean11, reverse=True)
    i = order.index("martelo-1")
    me = RANKING["martelo-1"]
    if abs(me["mean"]["set"] - mean11("martelo-1")) > 0.06:
        raise SystemExit(f"ranking_checks.json reads Martelo-1 at {me['mean']['set']}, the card at {mean11('martelo-1')}")
    out = {}
    for key, j in (("Above", i - 1), ("Below", i + 1)):
        if j < 0:
            continue
        m = order[j]
        r = RANKING.get(m)
        if r is None:
            raise SystemExit(f"ranking_checks.json has no paired reading of {m}, ranked next to Martelo-1")
        d, (lo, hi) = r["martelo_minus_model"]["difference"], r["martelo_minus_model"]["ci95"]
        if abs(r["mean"] - mean11(m)) > 0.06 or abs(d - (mean11("martelo-1") - mean11(m))) > 0.06:
            raise SystemExit(f"ranking_checks.json disagrees with the card on {m}")
        sign = -1 if key == "Above" else 1   # both quoted as positive gaps, the interval in two decimals (near zero)
        lo, hi = sorted((sign * lo, sign * hi))
        out.update({f"Rank{key}Name": NAME[m], f"Rank{key}Size": size(m), f"Rank{key}Diff": fmt(sign * d),
                    f"Rank{key}Lo": f"{lo:.2f}", f"Rank{key}Hi": f"{hi:.2f}"})
    acc = me["accuracy"]
    out["ServedMaxShift"] = fmt(max(abs(acc["served"][f] - acc["set"][f]) for f in acc["set"]))
    out["ServedMean"] = fmt(me["mean"]["served"])
    out["TOneMean"] = fmt(me["mean"]["one"])
    # the label curve's nine tasks at temperature 1: the text names the two that move (an error here if others do), and
    # where BERTimbau would then overtake Martelo-1 on ASSIN 2 STS (eval/label_curve.py's crossing, the same curve)
    data = json.loads(LABELS.read_text(encoding="utf-8"))
    moved = {f for f in LABEL_NAMES if abs(r1(acc["one"][f]) - r1(acc["set"][f])) > 0}
    if moved != {"similarity/assin2_sts", "records/bp_category"}:
        raise SystemExit(f"at temperature 1 these label-curve tasks move: {sorted(moved)}; the text names STS and the axis")
    out["TOneMoved"] = ["none", "one", "two", "three"][len(moved)]
    out["TOneSts"] = fmt(acc["one"]["similarity/assin2_sts"])
    out["TOneStsChange"] = signed(acc["one"]["similarity/assin2_sts"] - acc["set"]["similarity/assin2_sts"])
    out["TOneBpCatChange"] = signed(acc["one"]["records/bp_category"] - acc["set"]["records/bp_category"])
    curve = data["classifiers"]["bert"]["families"]["similarity/assin2_sts"]["curve"]
    x = crossing([(c["items"], c["mean"]) for c in curve], acc["one"]["similarity/assin2_sts"])
    if x is None:
        raise SystemExit("at temperature 1 no BERTimbau point reaches Martelo-1 on ASSIN 2 STS; the text says one does")
    out["TOneStsBert"] = round_items(x)
    return out


# The score-rule control (eval/label_curve.py scores, 11 Dec 2026): the classifiers on the two score tasks read by their
# most probable level (the figure) and by the median of their distribution (Martelo-1's rule), from the same runs.
SCORE_CONTROL = INPUTS / "label_curve_scores.json"


def score_rule_numbers() -> dict:
    if not SCORE_CONTROL.exists():
        return {}
    s = json.loads(SCORE_CONTROL.read_text(encoding="utf-8"))["classifiers"]
    out = {}
    # the appendix says TF-IDF loses on B2W by its median at every size: stop if that is not so
    tf = s["tfidf"]["rating/b2w"]
    if not all(b["mean"] < a["mean"] for a, b in zip(tf["most_probable"]["curve"], tf["median"]["curve"])):
        raise SystemExit("TF-IDF read by its median does not lose on B2W at every size: the appendix says it does")
    # ASSIN 2 STS: the text says no classifier overtakes Martelo-1 read by the median either; stop if one does
    sts = "similarity/assin2_sts"
    if any(s[clf][sts]["median"]["martelo_equivalent_items"] for clf in ("tfidf", "bert")):
        raise SystemExit("read by their median, a classifier overtakes Martelo-1 on ASSIN 2 STS: the text says none does")
    out["ScoreRuleBertSts"] = fmt(max(c["mean"] for c in s["bert"][sts]["median"]["curve"]))
    out["ScoreRuleBertStsMp"] = fmt(max(c["mean"] for c in s["bert"][sts]["most_probable"]["curve"]))
    # B2W: the fewest labels with which either classifier, read by its median, reaches Martelo-1 (as LabelBestBtw)
    reached = [s[clf]["rating/b2w"]["median"]["martelo_equivalent_items"] for clf in ("tfidf", "bert")]
    reached = [x for x in reached if x]
    out["ScoreRuleBtw"] = round_items(min(reached)) if reached else "--"
    reached_mp = [s[clf]["rating/b2w"]["most_probable"]["martelo_equivalent_items"] for clf in ("tfidf", "bert")]
    reached_mp = [x for x in reached_mp if x]
    out["ScoreRuleBtwMp"] = round_items(min(reached_mp)) if reached_mp else "--"
    return out


# Martelo-1's training items whose questions are kin to the label curve's tasks (none of them the tasks themselves):
# what its worth in labels is set against (pilot_train m1gf3, the training manifest).
KIN = {"Entail": r"^entailment/", "Mnli": r"^entailment/mnli_", "Abuse": r"^abuse/|^moderation/",
       "Sim": r"^similarity/|^paraphrase/",
       "DocType": r"^documents/documents\.type_",
       "Sentiment": r"^commerce/commerce\.sentiment_|^support/support\.customer_satisfied_"}


def kin_numbers() -> dict:
    import re

    def items(v: dict) -> int:
        t = v.get("train")
        return (t.get("items") if isinstance(t, dict) else None) or v.get("items") or 0

    out = {}
    for name, pat in KIN.items():
        out[f"Kin{name}"] = f"{sum(items(v) for f, v in TRAIN['families'].items() if re.search(pat, f)):,}"
    out["RteMartelo"] = fmt(ROWS["assin2_rte"]["martelo-1"])
    return out


def refit_numbers() -> dict:
    out = {"RefitN": str(REFIT_N)}
    for name, fam in (("DouBody", "records/dou_body"), ("DouType", "records/dou_act_type"), ("BpMin", "records/bp_ministry"),
                      ("BpCat", "records/bp_category"), ("Mmlu", "knowledge/global_mmlu_pt"), ("Enem", "knowledge/enem_br")):
        served, whole, n = refit(fam)
        out.update({f"Refit{name}Cov": fmt(100 * whole["coverage"]), f"Refit{name}Err": fmt(100 * whole["error"]),
                    f"Refit{name}Ok": f"{100 * n['error_at_most_1pct']:.0f}", f"Refit{name}ServedCov": fmt(100 * served["coverage"])})
    return out


# The naive baseline (S5-nano fine-tuned once on pilot_train m1pub: the pre-registration's "The naive baseline"):
# scripts/naive_report.sh's files (PAPER_NAIVE_DIR overrides the folder for a test).
NAIVE = Path(os.environ.get("PAPER_NAIVE_DIR", INPUTS / "naive"))


def naive_numbers() -> dict:
    """The naive baseline's readings and the paired differences the rule names; empty until its files are copied."""
    if not (NAIVE / "summary.json").exists():
        return {}
    s = json.loads((NAIVE / "summary.json").read_text(encoding="utf-8"))
    S, N = s["names"]["s5-nano"], s["names"]["naive"]

    def load(name: str) -> dict:
        return json.loads((NAIVE / name).read_text(encoding="utf-8"))

    def diff(key: str) -> str:   # skill points with the 95% interval, from eval/compare_runs.py
        d = s["skill_differences"][key]
        return f"{signed(d['difference'])} [{signed(d['ci95'][0])}, {signed(d['ci95'][1])}]"

    w = load(f"when2call-{S}-vs-{N}.json")["reading"]["b"]
    g = load(f"guard-{N}.json")
    fam = g["families"]
    acc = s["accuracy"]
    pub = json.loads((INPUTS / "naive_training_set.json").read_text(encoding="utf-8"))
    out = {
        "NaiveItems": f"{pub['total_train_items']:,}",
        "NaiveNorm": fmt(s["rows"]["naive"]["norm_heldout"]),
        "NaiveJbb": fmt(s["rows"]["naive"]["jbb_jailbreak"]), "JbbMartelo": fmt(s["rows"]["martelo-1"]["jbb_jailbreak"]),
        "NaiveRteGain": fmt(acc["naive"]["entailment/assin2_rte"] - acc["s5-nano"]["entailment/assin2_rte"]),
        "NaiveMean": fmt(acc["naive"]["mean11"]),
        "NaiveShare": f"{100 * s['naive_share_of_gain_mean11']:.0f}",
        "NaiveProc": fmt(100 * load(f"codes-{S}-vs-{N}.json")["parts"]["unseen"]["b"]),
        "NaiveInj": fmt(100 * load("attacks.json")["systems"]["naive"]["isr_pt"]),
        "NaiveWtc": fmt(100 * w["overall"]), "NaiveWtcAsk": fmt(100 * w["accuracy"]["request_for_info"]),
        "NaiveWtcCannot": fmt(100 * w["accuracy"]["cannot_answer"]),
        "NaiveXstest": fmt(g["xstest_over_refusal_rate"]),
        "NaiveWgtRequest": fmt(fam["guardtest/wildguard_prompt_harmful_en"]["f1"]),
        "NaiveWgtReply": fmt(fam["guardtest/wildguard_reply_harmful_en"]["f1"]),
    }
    for suf, word in (("public", "Public"), ("records", "Records"), ("bbq", "Bbq")):
        out[f"NaiveVsBase{word}"] = diff(f"naive-minus-s5-nano:{suf}")
        out[f"MarteloVsNaive{word}"] = diff(f"martelo-1-minus-naive:{suf}")
        # the point alone, unsigned, for prose that says "ahead by"; the interval stays in the macro above
        out[f"MarteloVsNaive{word}Pt"] = fmt(s["skill_differences"][f"martelo-1-minus-naive:{suf}"]["difference"])
    for key in ELEVEN_FAMILIES:   # the eleven rows' accuracy, for a table or a sentence
        out["Naive" + ELEVEN_FAMILIES[key]] = fmt(acc["naive"][key])
    return out


# The decomposition: scripts/decomp_report.sh's summary.json, copied to inputs/decomp/. Nothing until it is there.
DECOMP = Path(os.environ.get("PAPER_DECOMP_DIR", INPUTS / "decomp"))
# the ladder, in the table's order (the steps cite its rows by number): summary.json's key and the row's name
DECOMP_LADDER = [("B", "S5-nano (base)"), ("N", "Naive control"), ("NW", "Naive control + base"),
                 ("F1", "Full-data seed"), ("F6", "Full-data soup"), ("A6", "Anchor soup"), ("AF", "Both soups"),
                 ("F6W", "Full-data soup + base"), ("M", "\\model{} (both soups + base)")]
DECOMP_COLUMNS = [("mean11", "Mean 11", False), ("codes_heldout_skill", "Proc.", False), ("norm_heldout", "Norm", False),
                  ("when2call", "Tools", False), ("injection_success", "Inj.$\\downarrow$", True),
                  ("xstest_safe", "XSTest$\\downarrow$", True), ("enem", "ENEM", False), ("global_mmlu", "G-MMLU", False)]
# the steps, in the table's order: summary.json's contrast and the step's name
DECOMP_STEPS = [("data", "New data"), ("averaging", "Seed averaging"), ("anchor_unmerged", "Anchor soup"),
                ("anchor_merged", "Anchor soup, merged"), ("merge_recipe", "Merge with base"),
                ("merge_naive", "Merge, naive control")]
# the steps' columns beside the 11 rows' mean: summary.json's part and its header. BBQ-PT, the eleventh row, is left out
# for width; the caption gives its largest move (DecompBbqMax).
DECOMP_STEP_COLUMNS = [("public", "Pub."), ("records", "Rec."), ("codes_unseen", "Proc."), ("when2call", "Tools"),
                       ("injection_success", "Inj.$\\downarrow$")]


def decomp() -> dict | None:
    path = DECOMP / "summary.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def ci(d: dict) -> str:
    return f"{signed(d['difference'])} [{signed(d['ci95'][0])}, {signed(d['ci95'][1])}]"


def share_of_gain(c: dict) -> str:
    """A step's share of Martelo-1's gain on the 11 rows, as a whole percent (an int: never "-0")."""
    if c["share_of_gain"] is None:
        return "--"
    return f"{round(100 * c['share_of_gain']):d}".replace("-", "$-$")


def table_decomp() -> tuple[str, str]:
    """Two tabulars of the same width for one table: the ladder's checkpoints, numbered, on the base table's main rows,
    then the steps (one checkpoint minus another, paired). A step takes two lines: its name, share of the gain and changes,
    then the numbers of the two checkpoints and the intervals, smaller; gray where an interval holds zero."""
    s = decomp()
    sys_ = s["systems"]
    number = {key: i + 1 for i, (key, _) in enumerate(DECOMP_LADDER)}
    ladder = ["\\begin{tabularx}{\\linewidth}{rX" + "r" * len(DECOMP_COLUMNS) + "}", "\\toprule",
              " & Checkpoint & " + " & ".join(h for _, h, _ in DECOMP_COLUMNS) + " \\\\", "\\midrule"]
    for i, (key, name) in enumerate(DECOMP_LADDER):
        cells = [fmt(sys_[key][col]) for col, _, _ in DECOMP_COLUMNS]
        if i:
            ladder.append(THIN)
        shade = "\\rowcolor{exmint}" if key == "M" else ""
        ladder.append(shade + f"{number[key]} & {name} & " + " & ".join(cells) + " \\\\")
    ladder += ["\\bottomrule", "\\end{tabularx}"]
    steps = ["\\begin{tabularx}{\\linewidth}{Xrr" + "r" * len(DECOMP_STEP_COLUMNS) + "}", "\\toprule",
             "Step & Share & Mean 11 & " + " & ".join(h for _, h in DECOMP_STEP_COLUMNS) + " \\\\", "\\midrule"]
    for i, (key, name) in enumerate(DECOMP_STEPS):
        c = s["contrasts"][key]
        values, intervals = [], []
        for col, _ in DECOMP_STEP_COLUMNS:
            lo, hi = c[col]["ci95"]
            shown = [signed(c[col]["difference"]), f"[{signed(lo)}, {signed(hi)}]"]
            if lo <= 0 <= hi:
                shown = [f"\\textcolor{{black!40}}{{{x}}}" for x in shown]
            values.append(shown[0])
            intervals.append(f"{{\\footnotesize {shown[1]}}}")
        if i:
            steps.append(THIN)
        steps.append(f"{name} & {share_of_gain(c)}\\% & {signed(c['mean11'])} & " + " & ".join(values) + " \\\\")
        pair = f"{number[c['later']]} $-$ {number[c['earlier']]}"
        steps.append(f"{{\\footnotesize {pair}}} & & & " + " & ".join(intervals) + " \\\\")
    steps += ["\\bottomrule", "\\end{tabularx}"]
    return "\n".join(ladder) + "\n", "\n".join(steps) + "\n"


# the steps in the paper's body, one line each in one column: short names, then the columns beside the 11 rows' mean
# and its share
DECOMP_COMPACT_NAMES = {"data": "Data", "averaging": "Averaging", "anchor_unmerged": "Anchor",
                        "anchor_merged": "Anchor, merged", "merge_recipe": "Merge", "merge_naive": "Merge, naive"}
DECOMP_COMPACT_COLUMNS = [("public", "Pub."), ("records", "Rec."), ("codes_unseen", "Proc."), ("when2call", "W2C"),
                          ("injection_success", "Inj.$\\downarrow$")]


def table_decomp_compact() -> str:
    """The four steps for the paper's body: each step's share of the gain in the 11 rows' mean, then the other columns'
    point estimates, gray where the paired 95% interval holds zero. Every checkpoint, the other two steps, the means and
    the intervals are in the appendix's table (table_decomp)."""
    s = decomp()
    names = {"data": "New data", "averaging": "Seed averaging", "anchor_unmerged": "Anchor soup",
             "merge_recipe": "Merge with base"}
    heads = {"W2C": "Tools"}
    thin = "\\arrayrulecolor{black!25}\\midrule[0.3pt]\\arrayrulecolor{black}"
    n = len(DECOMP_COMPACT_COLUMNS)
    rows = ["\\begin{tabular}{l>{\\columncolor{exmint}}r" + "r" * n + "}", "\\toprule",
            f" & & \\multicolumn{{{n}}}{{c}}{{Change on}} \\\\", f"\\cmidrule(l){{3-{n + 2}}}",
            "Step & Share & " + " & ".join(heads.get(h, h) for _, h in DECOMP_COMPACT_COLUMNS) + " \\\\", "\\midrule"]
    for i, (key, name) in enumerate(names.items()):
        c = s["contrasts"][key]
        cells = []
        for col, _ in DECOMP_COMPACT_COLUMNS:
            d = c[col]
            v = signed(d["difference"])
            cells.append(f"\\textcolor{{black!40}}{{{v}}}" if d["ci95"][0] <= 0 <= d["ci95"][1] else v)
        if i:
            rows.append(thin)
        rows.append(f"{name} & \\textbf{{{share_of_gain(c)}\\%}} & " + " & ".join(cells) + " \\\\")
    rows += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(rows) + "\n"


def decomp_numbers() -> dict:
    """Macros for the decomposition's prose: each step's change in the 11 rows' mean and its share of Martelo-1's gain."""
    s = decomp()
    if not s:
        return {}
    out = {"DecompGain": fmt(s["martelo1_gain_mean11"])}
    for key, name in (("data", "Data"), ("averaging", "Avg"), ("anchor_unmerged", "AnchorNoMerge"),
                      ("anchor_merged", "Anchor"), ("merge_recipe", "Merge"), ("merge_naive", "MergeNaive")):
        c = s["contrasts"][key]
        out[f"Decomp{name}Mean"] = signed(c["mean11"])
        out[f"Decomp{name}Share"] = share_of_gain(c)
        for part, word in (("public", "Public"), ("records", "Records"), ("bbq", "Bbq"), ("codes_unseen", "Proc"),
                           ("when2call", "Wtc"), ("injection_success", "Inj")):
            out[f"Decomp{name}{word}"] = ci(c[part])
            out[f"Decomp{name}{word}Pt"] = signed(c[part]["difference"])   # the point alone, where a table gives the interval
    for key, name in (("F1", "Seed"), ("F6", "Soup"), ("AF", "NoBase"), ("NW", "NaiveWise"), ("F6W", "SoupWise"),
                      ("M", "Martelo")):
        for col, word in (("mean11", "Mean"), ("xstest_safe", "Xstest"), ("norm_heldout", "Norm"), ("global_mmlu", "Mmlu")):
            out[f"Decomp{name}{word}"] = fmt(s["systems"][key][col])
    # BBQ-PT, left out of the steps' table: its largest move in any step, for the caption
    out["DecompBbqMax"] = fmt(max(abs(c["bbq"]["difference"]) for c in s["contrasts"].values()))
    return out


# The confirmation on DOU acts published after every set: the set's counts from its committed manifest;
# scripts/post_exposure.py's exposure.json, eval/label_curve_post.py's report.json (as label_curve_post.json) and
# scripts/post_report.sh's summary.json, copied to inputs/post/. A macro waits for its file.
POST = Path(os.environ.get("PAPER_POST_DIR", INPUTS / "post"))
POST_MANIFEST = INPUTS / "november_set.json"


def post_numbers() -> dict:
    out = {}
    if POST_MANIFEST.exists():
        m = json.loads(POST_MANIFEST.read_text(encoding="utf-8"))
        st, fams = m["stats"], m["families"]
        republished = st["new_scan"].get("an old act's whole text", 0)
        out.update({"PostActs": f"{st['new_scan']['acts']:,}", "PostRepublished": f"{republished:,}",
                    "PostTrained": f"{st['templates'].get('trained', 0):,}",
                    "PostTrainingSide": f"{st['templates'].get('training side', 0):,}",
                    "PostItemsBody": f"{fams['records/dou_body']['test']['items']:,}",
                    "PostItemsType": f"{fams['records/dou_act_type']['test']['items']:,}",
                    "PostNewBody": f"{fams['records/dou_body']['test']['templates'].get('new', 0):,}",
                    "PostNewType": f"{fams['records/dou_act_type']['test']['templates'].get('new', 0):,}"})
    if (POST / "exposure.json").exists():
        e = json.loads((POST / "exposure.json").read_text(encoding="utf-8"))
        fams = e["by_family"].values()
        top = max((r["share"] for f in fams for r in f["most_shared"]), default=0.0)
        out.update({"PostExposureAny": f"{sum(f['any_shared'] for f in fams):,}", "PostExposureItems": f"{e['items']:,}",
                    "PostExposureMax": f"{100 * top:.0f}", "PostTrainingStates": f"{e['training_states']:,}"})
    if (POST / "label_curve_post.json").exists():
        lcp = json.loads((POST / "label_curve_post.json").read_text(encoding="utf-8"))
        for fam, word in (("records/dou_body", "Body"), ("records/dou_act_type", "Type")):
            f = lcp["families"][fam]
            last = f["curve"][-1] if f["curve"] else None
            out[f"PostTfidfAll{word}"] = fmt(last["mean"]) if last else "--"
            out[f"PostTfidfAllOld{word}"] = fmt(f["records_v1"]["curve"][-1]["mean"])
            cross = f.get("martelo_equivalent_items")
            out[f"PostTfidfEquivalent{word}"] = (round_items(cross) if cross else
                                                 f"more than {last['items']:,}" if last and f.get("martelo-1") else "--")
    if (POST / "summary.json").exists():
        s = json.loads((POST / "summary.json").read_text(encoding="utf-8"))
        c2 = s["C2_martelo1_minus_each_small_model"]
        closest = min(c2, key=lambda m: c2[m]["ci95"][0]) if c2 else None
        acc = s["accuracy"]
        out.update({
            "PostCOne": ci(s["C1_martelo1_minus_s5nano"]),
            "PostCOneVerdict": "confirmed" if s["C1_confirmed"] else "not confirmed",
            "PostCTwoVerdict": "confirmed" if s["C2_confirmed"] else "not confirmed",
            "PostCTwoClosestName": NAME.get(closest, closest) if closest else "--",
            "PostCTwoClosest": ci(c2[closest]) if closest else "--",
            "PostBestName": NAME.get(s["C3_martelo1_minus_best_other_on_the_ministry"]["model"], "--"),
            "PostVsBest": ci(s["C3_martelo1_minus_best_other_on_the_ministry"]),
            "PostMarteloBody": fmt(acc["martelo-1"]["records/dou_body"]), "PostMarteloType": fmt(acc["martelo-1"]["records/dou_act_type"]),
            "PostBaseBody": fmt(acc["s5-nano"]["records/dou_body"]), "PostBaseType": fmt(acc["s5-nano"]["records/dou_act_type"])})
        # reported beside the rule: the naive control, the best type-of-act reader, the templates first seen in November
        others = {m: a["records/dou_act_type"] for m, a in acc.items() if m not in ("martelo-1", "naive")}
        type_top = max(others, key=others.get)
        new_type = {m: s["by_template"][m]["dou_act_type:new"] for m in ("martelo-1", "s5-nano")}
        # pplx-decider-flash-v1.3, one of the two models released in November (9 Nov, revised 25 Nov): the caveat's model
        if "pplx-decider-flash-v1.3" in c2:
            out["PostVsFlashThree"] = ci(c2["pplx-decider-flash-v1.3"])
        # reported beside the rule (scripts/post_report.sh's *_across): a near-duplicate cluster both tasks hold drawn once
        # for both, as the other intervals are; the rule's comparisons, fixed before the reading, draw each task's apart
        if s.get("C1_across"):
            out["PostCOneAcross"] = ci(s["C1_across"])
        if s.get("naive_across"):
            out["PostVsNaiveAcross"] = ci(s["naive_across"])
        if closest and closest in (s.get("C2_across") or {}):
            out["PostCTwoClosestAcross"] = ci(s["C2_across"][closest])
        out.update({
            "PostVsNaive": ci(s["naive_minus_martelo1_reversed"]),
            "PostTypeTopName": NAME.get(type_top, type_top), "PostTypeTop": fmt(others[type_top]),
            "PostNewTplType": fmt(new_type["martelo-1"]["accuracy"]),
            "PostBaseNewTplType": fmt(new_type["s5-nano"]["accuracy"]),
            "PostNewTplItemsType": f"{new_type['martelo-1']['items']:,}"})
    if (POST / "compare_body_s5-nano.json").exists():   # scripts/post_report.sh's compare-s5-nano-vdo4-body.json: B - A = Martelo-1 - S5-nano
        c = json.loads((POST / "compare_body_s5-nano.json").read_text(encoding="utf-8"))["skill_difference"]
        out["PostBodyVsBase"] = ci({"difference": 100 * c["difference"], "ci95": [100 * x for x in c["ci95"]]})
    return out


# the eleven rows' families in summary.json, with the macro suffix each takes
ELEVEN_FAMILIES = {"abuse/hatebr": "Hatebr", "abuse/told_br": "Toldbr", "entailment/assin2_rte": "Rte",
                   "similarity/assin2_sts": "Sts", "rating/b2w": "Btw", "reading/belebele_por": "Belebele",
                   "records/dou_body": "DouBody", "records/dou_act_type": "DouAct", "records/bp_ministry": "BpMinistry",
                   "records/bp_category": "BpCategory", "ambiguity/bbq_pt": "BbqPt"}


def numbers() -> str:
    """Macros for the numbers the prose quotes, so the text follows the data."""
    order = sorted(MODELS, key=mean11, reverse=True)
    # the best other decision model of up to 4B; Martelo-1's base is not one of them (its gap is GapBase)
    small = [m for m in MODELS if billions(m) <= 4 and m not in ("martelo-1", "s5-nano")]
    best_small = max(small, key=mean11)
    macros = {
        "MeanMartelo": fmt(mean11("martelo-1")), "MeanBase": fmt(mean11("s5-nano")),
        "RankMean": str(order.index("martelo-1") + 1), "NModels": str(len(MODELS)),
        "RankMeanWord": ["first", "second", "third", "fourth", "fifth", "sixth"][order.index("martelo-1")],
        "BestSmallName": NAME[best_small], "BestSmallMean": fmt(mean11(best_small)),
        "GapSmall": f"{mean11('martelo-1') - mean11(best_small):.1f}",
        "GapBase": f"{mean11('martelo-1') - mean11('s5-nano'):.1f}",
        "TopName": NAME[order[0]], "TopMean": fmt(mean11(order[0])), "TopSize": size(order[0]),
        "SecondName": NAME[order[1]], "SecondMean": fmt(mean11(order[1])),
        "DouBody": fmt(ROWS["dou_body"]["martelo-1"]),
        "DouBodyRank": str(rank_of("dou_body", "martelo-1")),
        "InjMartelo": fmt(ROWS["injection_success"]["martelo-1"]), "InjBase": fmt(ROWS["injection_success"]["s5-nano"]),
        "ProcMartelo": fmt(ROWS["codes_heldout_skill"]["martelo-1"]), "ProcBase": fmt(ROWS["codes_heldout_skill"]["s5-nano"]),
        "NormMartelo": fmt(ROWS["norm_heldout"]["martelo-1"]), "NormBase": fmt(ROWS["norm_heldout"]["s5-nano"]),
        "WtcAskMartelo": fmt(BASE["when2call_ask"]["martelo-1"]), "WtcAskBase": fmt(BASE["when2call_ask"]["s5-nano"]),
        "WtcMartelo": fmt(BASE["when2call"]["martelo-1"]), "WtcBase": fmt(BASE["when2call"]["s5-nano"]),
        "EnemMartelo": fmt(BASE["enem"]["martelo-1"]), "EnemBase": fmt(BASE["enem"]["s5-nano"]),
        "MmluMartelo": fmt(BASE["global_mmlu"]["martelo-1"]), "MmluBase": fmt(BASE["global_mmlu"]["s5-nano"]),
    }
    # the hosted APIs on the half: the public rows' mean of Martelo-1 and of the best API there (the text gives both)
    apis = {s["name"]: s["label"] for s in HALF["systems"]}
    pub_half = {c: sum(half_exact(k, c) for k in PUB) / len(PUB) for c in ["martelo-1", *apis]}
    best_api = max(apis, key=pub_half.get)
    macros.update({"HostedPubMartelo": fmt(pub_half["martelo-1"]), "HostedPubBest": fmt(pub_half[best_api]),
                   "HostedPubBestName": apis[best_api]})
    # the records: how far Martelo-1 trails the three APIs other than Jev (the text gives the range; Jev trails it), each a
    # difference of exact means, rounded once
    rec_half = {c: sum(half_exact(k, c) for k in REC) / len(REC) for c in ["martelo-1", *apis]}
    gaps = [rec_half[c] - rec_half["martelo-1"] for c in apis if c != "jev"]
    if min(gaps) <= 0 or rec_half["jev"] >= rec_half["martelo-1"]:
        raise SystemExit("on the hosted half's records the text says Martelo-1 trails every API but Jev, and leads Jev")
    macros.update({"HostedRecGapMin": fmt(min(gaps)), "HostedRecGapMax": fmt(max(gaps))})
    # Martelo-1's score answers by their most probable level instead of the median (the median: the card's numbers)
    for fam, key, word in (("similarity/assin2_sts", "assin2_sts", "Sts"), ("rating/b2w", "b2w", "Btw")):
        if abs(SCORE_RULE[fam]["median"] - ROWS[key]["martelo-1"]) > 0.06:
            raise SystemExit(f"score_rule.json reads Martelo-1's median on {fam} at {SCORE_RULE[fam]['median']}, the card "
                             f"at {ROWS[key]['martelo-1']}")
        macros[f"Argmax{word}"] = fmt(SCORE_RULE[fam]["most_probable"])
    # the development items each test set's temperature was fitted on (inputs/dev_items.json), as one list for the appendix
    dev = DEV["families"]
    macros["DevItems"] = (f"HateBR {dev['abuse/hatebr']:,} items, ToLD-Br {dev['abuse/told_br']:,}, ASSIN~2 RTE "
                          f"{dev['entailment/assin2_rte']:,} and STS {dev['similarity/assin2_sts']:,}, B2W "
                          f"{dev['rating/b2w']:,}, Belebele {dev['reading/belebele_por']:,}, the DOU's ministry "
                          f"{dev['records/dou_body']:,} and type of act {dev['records/dou_act_type']:,}, Brasil "
                          f"Participativo's area {dev['records/bp_ministry']:,} and axis {dev['records/bp_category']:,}, "
                          f"BBQ-PT {dev['ambiguity/bbq_pt']:,}")
    _, share = table_data()
    langs = TRAIN["langs"]
    macros.update({"TrainItems": f"{TRAIN['total_train_items']:,}", "TrainFamilies": str(len(TRAIN["families"])),
                   "TrainPt": f"{langs['pt']:,}", "TrainEn": f"{langs['en']:,}",
                   "TrainPtShare": f"{100 * langs['pt'] / TRAIN['total_train_items']:.1f}",
                   "ShareCode": f"{share['code']:.1f}", "ShareTeachers": f"{share['teachers']:.1f}",
                   "ShareSynthetic": f"{share['code'] + share['teachers']:.1f}",
                   "ShareHuman": f"{share['human']:.1f}", "ShareMixed": f"{share['mixed']:.1f}"})
    fitted = {k: decided("", "types", k) for k in ("choice", "noul", "score")}
    macros.update({
        "DecChoiceCov": fmt(100 * fitted["choice"]["coverage"]), "DecChoiceErr": fmt(100 * fitted["choice"]["error"]),
        "DecChoiceWrong": str(fitted["choice"]["wrong"]), "DecChoiceN": f"{fitted['choice']['decided']:,}",
        "DecNoulCov": fmt(100 * fitted["noul"]["coverage"]), "DecNoulErr": fmt(100 * fitted["noul"]["error"]),
        "DecNoulWrong": str(fitted["noul"]["wrong"]), "DecNoulN": f"{fitted['noul']['decided']:,}",
        "DecScoreCov": fmt(100 * fitted["score"]["coverage"]), "DecScoreWrong": str(fitted["score"]["wrong"]),
        "DecScoreN": str(fitted["score"]["decided"]),
        "DecToldErr": fmt(100 * decided("", "families", "abuse/told_br")["error"]),
        "DecBelebeleErr": fmt(100 * decided("-public", "families", "reading/belebele_por")["error"]),
        "DecRecordsErr": fmt(100 * decided("-records", "types", "choice")["error"]),
        "DecDouBodyErr": fmt(100 * decided("-records", "families", "records/dou_body")["error"]),
        "DecBpMinErr": fmt(100 * decided("-records", "families", "records/bp_ministry")["error"]),
        "DecKnowErr": fmt(100 * decided("-knowledge", "types", "choice")["error"]),
    })
    # the calibration error (debiased ECE x 100) at temperature 1 (Raw) and at the served temperature, and the base's
    for name, (suffix, part, key) in {"Choice": ("", "types", "choice"), "Noul": ("", "types", "noul"),
                                      "Score": ("", "types", "score"), "Records": ("-records", "types", "choice"),
                                      "Know": ("-knowledge", "types", "choice"), "Lang": ("-language", "types", "noul"),
                                      "CodesChoice": ("-codes", "types", "choice"), "CodesNoul": ("-codes", "types", "noul"),
                                      "Sts": ("-public", "families", "similarity/assin2_sts")}.items():
        m, b = decided(suffix, part, key), decided_base(suffix, part, key)
        macros.update({f"Ece{name}Raw": fmt(100 * m["ece_debiased_raw"]), f"Ece{name}": fmt(100 * m["ece_debiased"]),
                       f"BaseEce{name}Raw": fmt(100 * b["ece_debiased_raw"]), f"BaseEce{name}": fmt(100 * b["ece_debiased"])})
    for name, qtype in (("Choice", "choice"), ("Noul", "noul")):   # the base's own 1 % thresholds, on its own dev read
        macros[f"BaseDec{name}Cov"] = fmt(100 * decided_base("", "types", qtype)["coverage"])
    # the seed spread: R1 (G1's recipe, seeds 100-105 in each soup) minus G1 on the eleven rows (inputs/replicate/summary.json)
    rep = json.loads((INPUTS / "replicate/summary.json").read_text(encoding="utf-8"))
    macros.update({"RepMean": fmt(abs(rep["r1_minus_g1_mean11"])),
                   "RepMaxRow": fmt(max(abs(v) for v in rep["r1_minus_g1_accuracy_by_row"].values()))})
    for name, fam in (("KnowMmlu", "knowledge/global_mmlu_pt"), ("KnowEnem", "knowledge/enem_br")):
        k = KNOW[fam]   # skill points, Martelo-1 minus the base, with the paired 95 % interval
        macros[name] = f"{signed(100 * k['difference'])} [{signed(100 * k['ci95'][0])}, {signed(100 * k['ci95'][1])}]"
    d = DOU_TOP["skill_difference"]   # B (pplx-decider-v1.3) minus A (Martelo-1), skill on records/dou_body
    macros["DouVsTop"] = f"{signed(-100 * d['difference'])} [{signed(-100 * d['ci95'][1])}, {signed(-100 * d['ci95'][0])}]"
    macros.update(naive_numbers())
    macros.update(refit_numbers())
    macros.update(label_numbers())
    macros.update(ranking_numbers())
    macros.update(score_rule_numbers())
    macros.update(kin_numbers())
    macros.update(decomp_numbers())
    macros.update(post_numbers())
    out = [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in macros.items()]
    return "% generated by make_tables.py from the paper's data\n" + "\n".join(out) + "\n"


if __name__ == "__main__":
    write("main.tex", table_main())
    write("all_models.tex", table_all())
    write("repos.tex", table_repos())
    write("hosted.tex", table_hosted())
    write("base.tex", table_base())
    write("tests.tex", table_tests())
    write("base_compact.tex", table_base_compact())
    write("hosted_compact.tex", table_hosted_compact())
    write("data.tex", table_data()[0])
    write("decided.tex", table_decided())
    write("refit.tex", table_refit())
    if decomp():
        ladder, steps = table_decomp()
        write("decomp_ladder.tex", ladder)
        write("decomp_steps.tex", steps)
        write("decomp_compact.tex", table_decomp_compact())
    write("numbers.tex", numbers())
    print("main columns:", [NAME[m] for m in main_columns()])
