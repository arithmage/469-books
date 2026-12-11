"""Stage 2, experiments: one step per run.

A run trains one model on 9 of the 10 folds of one corpus and scores it on
the held-out fold. The plan lists every run in the order they are done:
all n-gram orders first, then the GRUs, one seed at a time so that each
seed finishes a full comparison before the next one starts.
"""

import random

from .. import corpus, library, models, pr
from ..paths import RUNS, SUMMARY, WRITTEN

NGRAM_ORDERS = range(1, 13)
GRU_HIDDEN = (32, 64, 128)
GRU_SEEDS = (0, 1, 2)


def plan():
    """Every run, in the order they are done.

    Runs 1-1470 cover the seven original corpora. The calculator corpora came
    later and are appended after them, in the same order, so that the earlier
    run numbers never change.
    """
    specs = [{"model": "ngram", "order": o} for o in NGRAM_ORDERS]
    specs += [{"model": "gru", "hidden": h, "seed": s} for s in GRU_SEEDS for h in GRU_HIDDEN]
    return [{**spec, "corpus": c, "fold": f}
            for corpora in (corpus.BASE_CORPORA, corpus.CALC_CORPORA)
            for spec in specs for c in corpora for f in range(corpus.N_FOLDS)]


def split(run):
    books = corpus.corpus(run["corpus"])
    test = set(corpus.folds()[run["fold"]])
    return ([b for i, b in enumerate(books) if i not in test],
            [b for i, b in enumerate(books) if i in test])


def execute(run):
    """Train and score one run; return (result row, trained model)."""
    train, test = split(run)
    model = models.make(run).fit(train)
    bits, digits = model.bits(test)
    row = {**run, "name": models.name(run), "train_digits": sum(map(len, train)),
           "test_digits": digits, "bits": round(bits, 4),
           "bits_per_digit": round(bits / digits, 4)}
    if run["model"] == "gru":
        row["epochs"] = model.epochs
    return row, model


def step():
    done = library.runs()
    runs = plan()
    if len(done) >= len(runs):
        return None
    index = len(done) + 1
    row, model = execute(runs[index - 1])
    row = {"run": index, **row}
    library.append_line(RUNS, row)
    book = library.write_book(model, random.Random(f"b469-run-{index}"),
                              model=row["name"], corpus=row["corpus"], run=index)
    from ..summary import write
    write()
    return pr.experiment(row, book, len(runs), files=[RUNS, WRITTEN, SUMMARY])


def rebuild(n):
    """Redo runs 1..n from scratch."""
    RUNS.unlink(missing_ok=True)
    for _ in range(n):
        step()
