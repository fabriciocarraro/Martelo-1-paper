"""The paper's figures, as vector PDFs:
- size_vs_score.pdf, from inputs/card_data.json: every model read (Martelo-1, its base and the 26 open decision models),
  the mean accuracy over the 11 Portuguese test sets against total parameters;
- label_curve.pdf, from inputs/label_curve.json (the label curve's report): per task, classifiers trained on
  N labelled items of the task against Martelo-1 and its base, which saw none of them.

    python -m martelo_paper.make_paper_figures      # writes out/figures/size_vs_score.pdf and label_curve.pdf
"""
import json
import math
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ROOT / "inputs"
D = json.loads((INPUTS / "card_data.json").read_text(encoding="utf-8"))
ROWS, SIZES = D["rows"], D["sizes"]
BOARD = [o["name"] for o in D["others"]]
MULTI = [o["name"] for o in D["multilingual"]]
HUB = {o["name"]: o["hub"] for o in D["others"] + D["multilingual"]}
NAME = {m: HUB[m].split("/")[1] for m in BOARD + MULTI}
NAME.update({"martelo-1": "Martelo-1", "s5-nano": "S5-nano"})
ELEVEN = ["hatebr", "told_br", "assin2_rte", "assin2_sts", "b2w", "belebele", "dou_body", "dou_act_type", "bp_ministry",
          "bp_category", "bbq_pt"]
GREEN, INK, GRAY = "#0A4A30", "#222222", "#8C8C8C"


COUNTS = json.loads((INPUTS / "counts.json").read_text(encoding="utf-8"))["eleven"]


def mean11(m):
    """The mean over the 11 test sets of the exact accuracies (data/counts.json), as the tables take it."""
    return sum(100 * COUNTS[k]["correct"][m] / COUNTS[k]["items"] for k in ELEVEN) / len(ELEVEN)


FLOOR = 62.0   # Figure 2's axis; the models below it are named in a note


def main():
    """Every model by mean accuracy against size. Models of one size sit side by side (a small swarm), so that each can be
    counted; the dashed line is at Martelo-1's score and the arrow is what training added to its base."""
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 8, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(3.3, 2.9))
    ax = fig.add_axes((0.125, 0.135, 0.86, 0.735))
    ax.set_xscale("log")
    ax.set_xlim(2.3, 38)
    ax.set_ylim(FLOOR, 78.6)
    light = "#9A9A9A"
    models = ["martelo-1", "s5-nano"] + BOARD + MULTI
    shown = [m for m in models if mean11(m) >= FLOOR]
    fig.canvas.draw()
    placed, where = [], {}
    first = ["martelo-1", "s5-nano"]
    for m in first + sorted((m for m in shown if m not in first), key=mean11, reverse=True):
        size = float(SIZES[m][0].rstrip("B"))
        for step in [0, 1, -1, 2, -2, 3, -3, 4, -4]:
            at = size * 10 ** (0.026 * step)
            px, py = ax.transData.transform((at, mean11(m)))
            if all(math.hypot(px - qx, py - qy) > 0.052 * fig.dpi for qx, qy in placed):
                break
        placed.append((px, py))
        where[m] = (at, mean11(m))

    ax.axhline(mean11("martelo-1"), color=GREEN, linewidth=0.7, linestyle=(0, (4, 3)), alpha=0.7, zorder=1)
    for m in shown:
        x, y = where[m]
        moe = SIZES[m][1] is not None
        if m == "martelo-1":
            ax.scatter(x, y, s=120, marker="*", color=GREEN, zorder=6, linewidths=0)
        elif m == "s5-nano":
            ax.scatter(x, y, s=28, marker="s", facecolor="white", edgecolor=GREEN, linewidths=1.1, zorder=5)
        else:
            marker = "^" if m in BOARD else "o"
            ax.scatter(x, y, s=22, marker=marker, facecolor="white" if moe else light, edgecolor=light, linewidths=0.9,
                       zorder=3)
    (x0, y0), (x1, y1) = where["s5-nano"], where["martelo-1"]
    ax.annotate("", xy=(x1, y1 - 0.45), xytext=(x0, y0 + 0.35),
                arrowprops={"arrowstyle": "-|>", "color": GREEN, "lw": 1.0, "mutation_scale": 7}, zorder=4)
    ax.text(x1 / 1.04, (y0 + y1) / 2, f"+{y1 - y0:.1f}", ha="right", va="center", fontsize=7, color=GREEN)

    labels = [("martelo-1", "Martelo-1", -8, 5, "right"), ("s5-nano", "S5-nano\n(its base)", -7, -2, "right"),
              ("pplx-decider-v1.3", "pplx-decider-v1.3", -7, 0, "right"), ("shisa-de-2", "shisa-de-2", -7, 5, "right"),
              ("bobcat-flash-1.2", "bobcat-flash-1.2", -7, -7, "right"), ("d3-flash", "d3-flash", -6, 1, "right"),
              ("pplx-decider-flash-v1.3", "pplx flash v1.3", 6, 1, "left")]
    for m, text, dx, dy, ha in labels:
        ax.annotate(text, where[m], xytext=(dx, dy), textcoords="offset points", ha=ha, va="center", fontsize=7,
                    color=GREEN if m in ("martelo-1", "s5-nano") else INK,
                    fontweight="bold" if m == "martelo-1" else "normal", zorder=7)
    ax.set_xticks([3, 4, 9, 12, 27])
    ax.set_xticklabels(["3B", "4B", "9B", "12B", "27B"])
    ax.xaxis.set_minor_locator(matplotlib.ticker.NullLocator())
    ax.set_yticks([64, 68, 72, 76])
    ax.set_xlabel("total parameters (log scale)")
    ax.set_ylabel("mean accuracy, 11 test sets (%)")
    ax.grid(True, axis="y", color="#E8E8E8", linewidth=0.5)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    low = [f"{NAME[m]} {mean11(m):.1f}" for m in sorted(models, key=mean11, reverse=True) if mean11(m) < FLOOR]
    if low:
        note = "below the axis: " + low[0] + (",\n" + ", ".join(low[1:]) if low[1:] else "")
        ax.text(0.99, 0.015, note, transform=ax.transAxes, ha="right", va="bottom", fontsize=5.8, color="#777777")
    handles = [plt.Line2D([], [], marker="^", color=light, linestyle="", markersize=5, label="PT-BR board"),
               plt.Line2D([], [], marker="o", color=light, linestyle="", markersize=5, label="multilingual"),
               plt.Line2D([], [], marker="o", markerfacecolor="white", markeredgecolor=light, linestyle="", markersize=5,
                          label="mixture of experts")]
    fig.legend(handles=handles, loc="upper center", ncol=3, fontsize=7, frameon=False, bbox_to_anchor=(0.54, 1.0),
               handletextpad=0.2, columnspacing=1.0)
    out = ROOT / "out" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "size_vs_score.pdf")
    fig.savefig(out / "size_vs_score.png", dpi=300)
    print("written", out / "size_vs_score.pdf")


# the tasks where a classifier overtakes Martelo-1, by the labels it needs, then those where none does
CURVE_PANELS = [("records/dou_act_type", "DOU: type of act"), ("rating/b2w", "B2W-Reviews01"),
                ("similarity/assin2_sts", "ASSIN 2 STS"), ("records/dou_body", "DOU: issuing ministry"),
                ("abuse/told_br", "ToLD-Br"), ("abuse/hatebr", "HateBR"), ("entailment/assin2_rte", "ASSIN 2 RTE"),
                ("records/bp_ministry", "BP: ministry"), ("records/bp_category", "BP: thematic axis")]
MINT = "#EEF5F1"


def short(n):
    """An item count in two significant figures, as the text gives it."""
    if n < 100:
        return f"{n:.0f}"
    step = 10 ** (len(str(int(n))) - 2)
    return f"{round(n / step) * step:,.0f}"


def label_curve():
    """Accuracy of per-task classifiers trained on N labelled items of the task against Martelo-1 and its base, which saw
    none of them (the label curve's report, inputs/label_curve.json). A circle marks where the
    first classifier overtakes Martelo-1; a green ground, a task where none does."""
    path = INPUTS / "label_curve.json"
    if not path.exists():
        print("no", path)
        return
    data = json.loads(path.read_text(encoding="utf-8"))
    light = "#9A9A9A"
    styles = {"tfidf": (light, "o"), "bert": (INK, "s")}
    plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
                         "font.size": 7, "axes.linewidth": 0.6, "pdf.fonttype": 42})
    fig, axes = plt.subplots(3, 3, figsize=(6.3, 4.4))
    for ax, (family, title) in zip(axes.flat, CURVE_PANELS):
        values = data["families"][family]
        martelo, nano = values["martelo-1"], values["s5-nano"]
        lows, highs, xmax, crossing = [martelo, nano], [martelo], 10, []
        for name, (color, marker) in styles.items():
            res = data["classifiers"][name]["families"][family]
            curve = res["curve"]
            xs = [c["items"] for c in curve]
            ax.fill_between(xs, [c["min"] for c in curve], [c["max"] for c in curve], color=color, alpha=0.15, linewidth=0)
            ax.plot(xs, [c["mean"] for c in curve], color=color, marker=marker, markersize=2.4, linewidth=1.0, zorder=3)
            lows += [c["mean"] for c in curve]
            highs += [c["max"] for c in curve]
            xmax = max(xmax, max(xs))
            if res["martelo_equivalent_items"]:
                crossing.append(res["martelo_equivalent_items"])
        ax.axhline(martelo, color=GREEN, linewidth=1.4, zorder=2)
        ax.axhline(nano, color=GREEN, linewidth=0.7, linestyle=(0, (3, 2)), zorder=2)
        ax.set_xscale("log")
        ax.set_xlim(8, xmax * 1.3)
        ticks = [t for t in (10, 100, 1000, 10000) if t <= xmax * 1.3]
        ax.set_xticks(ticks)
        ax.set_xticklabels([{10: "10", 100: "100", 1000: "1k", 10000: "10k"}[t] for t in ticks])
        ax.xaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        low, high = max(0, min(lows) - 3), min(100, max(highs) + 3)
        low -= 0.14 * (high - low)   # room under the curves for the verdict
        ax.set_ylim(low, high)
        if crossing:
            at = min(crossing)
            ax.plot([at, at], [low, martelo], color=GREEN, linewidth=0.8, linestyle=(0, (1, 1.5)), zorder=2)
            ax.scatter(at, martelo, s=22, facecolor="white", edgecolor=GREEN, linewidths=1.1, zorder=5)
            verdict, color, face = f"overtaken at ≈{short(at)} labels", INK, "white"
        else:
            ax.set_facecolor(MINT)
            verdict, color, face = "not overtaken", GREEN, MINT
        ax.set_title(title, fontsize=7.8, pad=3)
        ax.text(0.97, 0.045, verdict, transform=ax.transAxes, ha="right", va="bottom", fontsize=7, color=color,
                fontweight="bold", bbox={"facecolor": face, "edgecolor": "none", "pad": 1.2, "alpha": 0.9}, zorder=6)
        ax.grid(True, which="major", color="#E3E3E3", linewidth=0.5)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.tick_params(labelsize=6, length=2)
    for ax in axes[-1]:
        ax.set_xlabel("labelled items of the task (log)", fontsize=6.5)
    for ax in axes[:, 0]:
        ax.set_ylabel("accuracy (%)", fontsize=6.5)
    handles = [plt.Line2D([], [], color=GREEN, linewidth=1.4, label="Martelo-1 (not fine-tuned on the task)"),
               plt.Line2D([], [], color=GREEN, linewidth=0.7, linestyle=(0, (3, 2)), label="S5-nano (base)"),
               plt.Line2D([], [], color=INK, marker="s", markersize=2.4, linewidth=1.0, label="BERTimbau, fine-tuned"),
               plt.Line2D([], [], color=light, marker="o", markersize=2.4, linewidth=1.0,
                          label="TF-IDF + logistic regression")]
    fig.legend(handles=handles, loc="upper center", ncol=4, fontsize=6.8, frameon=False, bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout(pad=0.4, rect=(0, 0, 1, 0.955))
    out = ROOT / "out" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    fig.savefig(out / "label_curve.pdf")
    fig.savefig(out / "label_curve.png", dpi=300)
    print("written", out / "label_curve.pdf")


if __name__ == "__main__":
    main()
    label_curve()
