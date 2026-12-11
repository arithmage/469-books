"""Stage 3, the calculator test: do the books know the calculator before any training?

A model that has read nothing but four numbers scores the 70 books. The four
numbers are those of the calculator hypothesis (1, tan, sin, dms, ln) or one
of three kinds of rivals:

- `random`: four random 33-digit numbers (1000 seeded sets);
- `keys`: every other sequence of 4 keys among tan, sin, cos, dms, ln and log
  after typing 1, which asks whether this recipe stands out among the recipes
  someone searching a calculator could have tried;
- `start`: the same 4 keys after typing 2, 3, ..., 100.

Each candidate is scored by the share of book digits inside a piece of 4, 6 or
8+ digits found in its numbers, and by the bits per digit of an order-6 n-gram
trained only on its numbers. The p-value of each rival kind is
(1 + rivals scoring at least as well) / (1 + rivals).
"""

import itertools
import random

from .. import library
from ..corpus import calculator, texts
from ..models import NGram
from ..paths import CALC_CANDIDATES, CALC_TEST

N_RANDOM = 1000
STARTS = range(2, 101)
PIECES = (4, 6, 8)
ORDER = 6


def candidates():
    """Every candidate, the hypothesis first, as {'kind', 'label', 'numbers'}."""
    out = [{"kind": "hypothesis", "label": "1 tan sin dms ln", "numbers": calculator.numbers()}]
    rng = random.Random("b469-calculator-random")
    for i in range(N_RANDOM):
        out.append({"kind": "random", "label": f"random set {i + 1}",
                    "numbers": tuple("".join(rng.choice("0123456789") for _ in range(33))
                                     for _ in range(4))})
    for keys in itertools.product(calculator.KEYS, repeat=4):
        shown = calculator.run(keys)
        if keys != calculator.RECIPE and shown is not None:
            out.append({"kind": "keys", "label": "1 " + " ".join(keys), "numbers": shown})
    for start in STARTS:
        shown = calculator.run(calculator.RECIPE, start)
        if shown is not None:
            out.append({"kind": "start", "label": f"{start} tan sin dms ln", "numbers": shown})
    return out


def score(numbers, books):
    row = {}
    total = sum(map(len, books))
    for k in PIECES:
        row[f"covered_{k}"] = round(sum(sum(calculator.covered(t, numbers, k)) for t in books)
                                    / total, 4)
    bits, n = NGram(ORDER).fit(list(numbers)).bits(books)
    row["bits_per_digit"] = round(bits / n, 4)
    return row


def run():
    """Score every candidate, write the results and return the test summary."""
    books = texts()
    rows = [{**c, "numbers": list(c["numbers"]), **score(c["numbers"], books)}
            for c in candidates()]
    CALC_CANDIDATES.unlink(missing_ok=True)
    for r in rows:
        library.append_line(CALC_CANDIDATES, r)
    hyp = rows[0]
    metrics = [f"covered_{k}" for k in PIECES] + ["bits_per_digit"]
    better = {m: (lambda a, b, m=m: a >= b if m.startswith("covered") else a <= b)
              for m in metrics}
    test = {"hypothesis": {m: hyp[m] for m in metrics}, "rivals": {}}
    for kind in ("random", "keys", "start"):
        rivals = [r for r in rows if r["kind"] == kind]
        entry = {"n": len(rivals)}
        for m in metrics:
            values = [r[m] for r in rivals]
            beat = sum(better[m](v, hyp[m]) for v in values)
            best = max(values) if m.startswith("covered") else min(values)
            entry[m] = {"best": best, "mean": round(sum(values) / len(values), 4),
                        "at_least_as_good": beat, "p": round((1 + beat) / (1 + len(values)), 4)}
        key = "covered_8"
        entry["top"] = [{"label": r["label"], key: r[key], "bits_per_digit": r["bits_per_digit"]}
                        for r in sorted(rivals, key=lambda r: -r[key])[:5]]
        test["rivals"][kind] = entry
    library.write_json(CALC_TEST, test)
    return test
