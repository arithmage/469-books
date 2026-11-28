"""Reading and writing the project files: the library and the results.

Results are append-only: a step adds lines and entries, it never edits one.
"""

import json

from . import corpus
from .paths import CURVE, READ, RUNS, WRITTEN


def read_json(path, default):
    return json.loads(path.read_text()) if path.exists() else default


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def read_lines(path):
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text().splitlines() if line]


def append_line(path, row):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as f:
        f.write(json.dumps(row) + "\n")


def books_read():
    return read_json(READ, [])


def curve():
    return read_lines(CURVE)


def runs():
    return read_lines(RUNS)


def written():
    return read_json(WRITTEN, [])


def add_read(n):
    """Append Hellgate book n (1-based) to library/read.json and return it."""
    books = books_read()
    src = corpus.hellgate()[n - 1]
    entry = {"id": n, "title": src["title"], "text": src["text"], "digits": len(src["text"])}
    books.append(entry)
    write_json(READ, books)
    return entry


def write_book(writer, rng, **about):
    """Let `writer` (a trained model) write one book, store it in library/written.json and return it.

    The length is that of a Hellgate book picked at random; the title is a new
    10-digit number, like the titles of the Hellgate books.
    """
    books = written()
    taken = {b["title"] for b in books} | {b["title"] for b in corpus.hellgate()}
    length = len(rng.choice(corpus.texts()))
    text = writer.sample(rng, length)
    title = str(rng.randint(10**9, 10**10 - 1))
    while title in taken:
        title = str(rng.randint(10**9, 10**10 - 1))
    entry = {"id": len(books) + 1, "title": title, "text": text, "digits": len(text), **about}
    books.append(entry)
    write_json(WRITTEN, books)
    return entry
