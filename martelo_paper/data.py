"""Reading the package's files.

results/<part>/<model>.jsonl.gz: one line per test item, in the order the evaluation wrote them, with
    id, family (the task), type (choice, noul = yes/no, score), cluster (the text it asks about),
    group (the November acts only: its group of near-duplicate acts), n_options, n_accepted, correct, unsupported;
Martelo-1's and S5-nano's lines also hold options, accepted, gold, logits (one row per order the options were read in),
temperature (the one the tables use) and answer (the tables' answer).
results/temperatures.json: Martelo-1's and S5-nano's temperatures by part (fitted on each set's development split) and
the server's, by question type.
inputs/: the aggregate files the paper's tables read. paper/tables/: the tables as published.
"""
from __future__ import annotations

import gzip
import json
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS, INPUTS, PAPER = ROOT / "results", ROOT / "inputs", ROOT / "paper"

PARTS = ("public", "records", "bbq", "knowledge", "november")
PUBLIC = ["abuse/hatebr", "abuse/told_br", "entailment/assin2_rte", "similarity/assin2_sts", "rating/b2w",
          "reading/belebele_por"]
RECORDS = ["records/dou_body", "records/dou_act_type", "records/bp_ministry", "records/bp_category"]
BBQ = ["ambiguity/bbq_pt"]
ELEVEN = {"public": PUBLIC, "records": RECORDS, "bbq": BBQ}
ROW = {"abuse/hatebr": "hatebr", "abuse/told_br": "told_br", "entailment/assin2_rte": "assin2_rte",
       "similarity/assin2_sts": "assin2_sts", "rating/b2w": "b2w", "reading/belebele_por": "belebele",
       "records/dou_body": "dou_body", "records/dou_act_type": "dou_act_type", "records/bp_ministry": "bp_ministry",
       "records/bp_category": "bp_category", "ambiguity/bbq_pt": "bbq_pt"}
# the evaluation's names of the runs, as the inputs name them
RUN = {"martelo-1": "m1-g3-rb-vdo4", "s5-nano": "s5-nano-vdo4", "naive": "m1-naive-rb-vdo4",
       "naive-plus-base": "m1-naive-wise-rb-vdo4", "full-data-seed": "m1-gf3-rb-s0-vdo4",
       "full-data-soup": "m1-gf3-rb-vdo4", "both-soups": "m1-g3-nobase-rb-vdo4",
       "full-data-soup-plus-base": "m1-gf3-wise-rb-vdo4"}


@lru_cache(maxsize=None)
def items(part: str, model: str) -> tuple[dict, ...]:
    """A model's items on one part, in the evaluation's order."""
    path = RESULTS / part / f"{model}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return tuple(json.loads(line) for line in fh if line.strip())


def run(part: str, model: str) -> dict[str, dict]:
    """id -> item."""
    return {p["id"]: p for p in items(part, model)}


def models(part: str) -> list[str]:
    return sorted(p.name[: -len(".jsonl.gz")] for p in (RESULTS / part).glob("*.jsonl.gz"))


@lru_cache(maxsize=None)
def temperatures() -> dict:
    return json.loads((RESULTS / "temperatures.json").read_text(encoding="utf-8"))


def inputs(name: str):
    return json.loads((INPUTS / name).read_text(encoding="utf-8"))
