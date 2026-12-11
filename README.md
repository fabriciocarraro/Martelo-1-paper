# Martelo-1: the paper's numbers, from the test items

This repository holds what is needed to check the numbers in the paper *Martelo-1: A Small Decision Model for Brazilian
Portuguese* against the evaluation's results:

- the result of every model on every test item, without the items' texts;
- the code that turns those results into the paper's accuracies, paired differences and bootstrap intervals;
- the generator of the paper's tables and of the numbers its text quotes.

The model itself, its calibration and its inference server are on Hugging Face:
[fabriciocarraro/Martelo-1](https://huggingface.co/fabriciocarraro/Martelo-1).

## Reproduce

```
python reproduce.py
```

This needs Python 3.12 or later and nothing else (the figures also need matplotlib). From 3.12 on, Python adds floats
with compensated summation, as the evaluation did; an earlier version agrees only to about 1e-13. It runs two steps:

1. It recomputes from `results/` every value the paper derives from the test items, and stops if one differs from the
   value the paper used. The code repeats the evaluation's arithmetic and its random draws, so the values are compared
   exactly: about 110,000 answers and 1,100 accuracies, differences and interval bounds. The bootstraps are 1,000
   draws each in plain Python, run in parallel; the step takes about four minutes on six cores.
2. It runs the paper's table generator on `inputs/` and checks that each file it writes is identical, byte for byte, to
   the tables in `paper/tables/`.

`python reproduce.py --tables` runs only the second step (a few seconds). `--figures` also draws the paper's two plots
into `out/figures/` with the paper's own code.

## What is here

| Path | What it holds |
|---|---|
| `results/<part>/<model>.jsonl.gz` | One line per test item: `id`, `family` (the task), `type` (choice, `noul` = yes/no, score), `cluster` (the text the item asks about), `n_options`, `n_accepted`, `correct`, `unsupported`. On the November acts, also `group`, the item's group of near-duplicate acts. |
| `results/<part>/martelo-1.jsonl.gz`, `s5-nano.jsonl.gz` | Also `options`, `accepted`, `gold`, the `logits` of every order the options were read in, the `temperature` the tables use and the tables' `answer`. |
| `results/temperatures.json` | Martelo-1's and S5-nano's temperatures, fitted on each set's development split, and the server's, by question type. |
| `inputs/` | The aggregate files the tables read (below). |
| `paper/tables/` | The tables as published. |
| `martelo_paper/` | `stats.py` (accuracy, skill, the paired bootstrap), `scoring.py` (answers from logits), `data.py`, `verify.py`, and the paper's generators `make_tables.py` and `make_paper_figures.py`. |

The parts are the six public benchmarks (`public`: HateBR, ToLD-Br, ASSIN 2 RTE and STS, B2W-Reviews01, Belebele), the
administrative records (`records`: the DOU's issuing ministry and type of act, Brasil Participativo's ministry and thematic
axis), `bbq` (BBQ-PT), the two knowledge sets (`knowledge`: ENEM and Global-MMLU) and the DOU acts published after the
training-data cutoff (`november`). The models are Martelo-1, its base S5-nano, the 26 open decision models the paper
compares, and the checkpoints of the paper's decomposition:

| Package name | Paper's name | Evaluation's run name (in `inputs/`) |
|---|---|---|
| `martelo-1` | Martelo-1 (both soups + base) | `m1-g3-rb-vdo4` |
| `s5-nano` | S5-nano (base) | `s5-nano-vdo4` |
| `naive` | Naive control | `m1-naive-rb-vdo4` |
| `naive-plus-base` | Naive control + base | `m1-naive-wise-rb-vdo4` |
| `full-data-seed` | Full-data seed | `m1-gf3-rb-s0-vdo4` |
| `full-data-soup` | Full-data soup | `m1-gf3-rb-vdo4` |
| `both-soups` | Both soups | `m1-g3-nobase-rb-vdo4` |
| `full-data-soup-plus-base` | Full-data soup + base | `m1-gf3-wise-rb-vdo4` |

## What is recomputed, and what is carried

Recomputed from the test items by `martelo_paper.verify`:

- Martelo-1's and S5-nano's answer on every test item, from their logits: the most probable option, or for a score the
  lower median, at the temperature fitted on the set's development split;
- the accuracy of every model on the 11 test sets (Tables 2 and 9);
- Martelo-1 minus every open model of up to 4B and the best model overall (Table 11), and minus the models ranked beside
  it on the mean accuracy;
- the naive control's accuracies and its paired differences with the base and with Martelo-1 (Table 4 and Section 5.3);
- the decomposition: each checkpoint's accuracies and the paired steps on the public sets, the records and BBQ-PT
  (Tables 5 and 7);
- the comparisons on the November acts, as they were fixed before the reading (each task's clusters drawn apart) and with
  a cluster that both tasks hold drawn once for both;
- the DOU's ministry against the 27B model, the knowledge sets against the base, and the score rule (the median against
  the most probable level).

Carried as aggregates in `inputs/`, from the evaluation code, which this repository does not include:

- the decided flag, its refit and the calibration error (`decided_test*.json`, `decided_refit.json`);
- the label curve: classifiers trained on the tasks' own labelled data (`label_curve*.json`, `post/label_curve_post.json`);
- the procedure items, the injection attacks, When2Call, the safety tests and standard written Portuguese, which have
  measures of their own (the `rows` of `card_data.json`, `naive/` and `decomp/summary.json`);
- the four hosted decision APIs: their aggregates only, as their terms allow;
- the training set's composition (`training_set.json`), the November set's construction (`november_set.json`,
  `post/exposure.json`), the development items (`dev_items.json`) and the seed replicate (`replicate/`).

Comments in `make_tables.py` name the evaluation script each input came from.

## The hidden test

The records, BBQ-PT and the November acts are kept as a hidden test, so that no model can be trained on them. Their items
appear here as ranks within each task (`records-dou_body-00042`), which keep the order the bootstrap sorts them in and
say nothing about the items, and their option labels as positions (`o0`, `o1`, ...). Every cluster key is likewise a
rank (`s000123` for a text, `t00042` for a group of near-duplicate acts). The public benchmarks and the knowledge sets keep
the evaluation's item ids. No file holds an item's text or a model's
generated text.

## The bootstrap

Every interval in the paper is a paired, clustered bootstrap (`martelo_paper/stats.py`). A draw resamples the clusters
(the text an item asks about; on the November acts, a group of near-duplicate acts) with replacement and takes every item
of each cluster drawn, the same clusters for the two systems compared. The statistic is the mean over tasks, each task
weighing the same. A text that two tasks ask about (ASSIN 2's pairs are both RTE's and STS's; 64 DOU acts are asked both
their ministry and their type) is drawn once for both, except in the two comparisons fixed before the November reading,
which draw each task's clusters apart, as they were defined. 1,000 draws from `random.Random(0)`; the interval is the 2.5th
and 97.5th percentiles.

## ASSIN 2 STS

The paper reports Martelo-1 at 68.4% on ASSIN 2 STS: the lower median of its distribution over the five levels, at the
temperature fitted on the development split, right when it is one of the item's accepted levels. When a pair's gold
similarity falls halfway between two levels (273 of the 1,688 pairs), both levels are accepted, as for every other model
and classifier. `reproduce.py` prints STS read four ways: by that rule; by the most probable level (64.4); by the median
at temperature 1 (66.1); and by the median counted right only at the rounded gold (58.7), the rule that the model card
applied to Martelo-1 and S5-nano alone until 11 December 2026.

## Licence

Apache 2.0.
