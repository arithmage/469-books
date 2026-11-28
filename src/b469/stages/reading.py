"""Stage 1, reading: one step per Hellgate book, 70 steps.

The model starts knowing nothing. Step n scores book n *before* reading it
(prequential evaluation: how well the n-1 books read so far predict the next
one), then reads it and writes one new book with what it has learned. The
same scoring is done on the shuffled control, which has the same digits but
no order, so the curve shows how much reading helps beyond digit counts.
"""

import random

from .. import corpus, library, pr
from ..models import NGram
from ..paths import CURVE, READ, SUMMARY, WRITTEN

ORDER = 6
MODEL = f"ngram-{ORDER}"
CONTROLS = ("real", "shuffled")


def score(n):
    """The curve row for book n (1-based), given the rows for books 1..n-1."""
    previous = library.curve()
    row = {"book": n, "title": corpus.hellgate()[n - 1]["title"],
           "digits": len(corpus.texts()[n - 1]), "model": MODEL}
    for name in CONTROLS:
        books = corpus.corpus(name)
        bits, digits = NGram(ORDER).fit(books[:n - 1]).bits([books[n - 1]])
        total_bits = sum(r[name]["bits"] for r in previous) + bits
        total_digits = sum(r["digits"] for r in previous) + digits
        row[name] = {"bits": round(bits, 4), "bits_per_digit": round(bits / digits, 4),
                     "cumulative_bits_per_digit": round(total_bits / total_digits, 4)}
    return row


def step():
    n = len(library.books_read()) + 1
    row = score(n)
    library.append_line(CURVE, row)
    source = library.add_read(n)
    model = NGram(ORDER).fit(corpus.texts()[:n])
    book = library.write_book(model, random.Random(f"b469-read-{n}"),
                              model=MODEL, corpus="real", books_read=n)
    from ..summary import write
    write()
    return pr.reading(row, source, book, files=[READ, WRITTEN, CURVE, SUMMARY])


def rebuild(n):
    """Redo steps 1..n from scratch."""
    for path in (READ, CURVE):
        path.unlink(missing_ok=True)
    for _ in range(n):
        step()
