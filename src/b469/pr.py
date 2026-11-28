"""The pull request every step makes: one new book, and what the model knew."""

from . import corpus, library
from .models import CHANCE
from .paths import ROOT

FOOTER = ("---\n"
          "Generated books imitate the statistics of the text the model was trained on. "
          "They are not translations and carry no known meaning. "
          "This step was run by an automated runner; see `docs/method.md`.")


def _book(book, heading):
    preview = book["text"][:80] + ("..." if book["digits"] > 80 else "")
    return (f"## {heading} {book['title']}\n\n"
            f"> {preview}\n\n"
            f"{book['digits']} digits · full text in `library/written.json` (#{book['id']})")


def _files(paths, notes):
    lines = []
    for path in paths:
        rel = path.relative_to(ROOT).as_posix()
        lines.append(f"- `{rel}`" + (f": {notes[rel]}" if rel in notes else ""))
    return "\n".join(lines)


def _table(rows):
    return ("| | bits per digit |\n|---|---|\n"
            + "\n".join(f"| {label} | {value:.4f} |" for label, value in rows))


def reading(row, source, book, files):
    n = row["book"]
    known = f"{n - 1} of the 70 Hellgate books" if n > 1 else "nothing"
    body = "\n\n".join([
        _book(book, "New book"),
        f"Written by `{book['model']}` after reading {n} of the 70 Hellgate books.",
        "## What the model knew when it wrote this",
        f"Before reading it, the model scored Hellgate book {n} (\"{source['title']}\", "
        f"{source['digits']} digits) knowing {known}.",
        _table([("Hellgate books", row["real"]["bits_per_digit"]),
                ("shuffled control", row["shuffled"]["bits_per_digit"]),
                ("random guessing", CHANCE)]),
        f"Over all {n} books read so far: {row['real']['cumulative_bits_per_digit']:.4f} "
        f"(shuffled: {row['shuffled']['cumulative_bits_per_digit']:.4f}). "
        "Lower means the model predicts the next digit better.",
        "## What changed in this PR",
        _files(files, {
            "library/read.json": f"added Hellgate book {n}, \"{source['title']}\"",
            "library/written.json": f"added book {book['title']}",
            "results/reading/curve.jsonl": "one new line",
            "results/SUMMARY.md": "regenerated",
        }),
        "## Reproduce\n\n    uv run b469 rebuild",
        FOOTER,
    ])
    return {"title": f"Read book {n}/70, write book {book['title']}",
            "body": body, "branch": f"read/{n:02d}-{source['title']}"}


def experiment(row, book, total, files):
    name, corp, fold = row["name"], row["corpus"], row["fold"] + 1
    control = corp != "real"
    same = [r for r in library.runs() if r["name"] == name and r["corpus"] == corp]
    mean = sum(r["bits"] for r in same) / sum(r["test_digits"] for r in same)
    intro = (f"Written by `{name}` after training on 9 of the 10 folds of the `{corp}` corpus "
             f"({row['train_digits']} digits).")
    if control:
        intro += (f"\n\nThis is a control book. The `{corp}` corpus is "
                  f"{corpus.DESCRIPTIONS[corp]}. Compare it with the books written "
                  "from the real corpus.")
    rows = [(f"this run (fold {fold}, {row['test_digits']} unseen digits)", row["bits_per_digit"]),
            (f"`{name}` on `{corp}`, mean of the {len(same)} fold(s) done", round(mean, 4)),
            ("random guessing", CHANCE)]
    epochs = f"\n\nTraining stopped after {row['epochs']} epochs." if "epochs" in row else ""
    body = "\n\n".join([
        _book(book, "Control book" if control else "New book"),
        intro,
        "## What the model knew when it wrote this",
        _table(rows) + epochs,
        "Lower means the model predicts the next digit better.",
        "## What changed in this PR",
        _files(files, {
            "results/runs/runs.jsonl": f"run {row['run']} of {total}",
            "library/written.json": f"added book {book['title']}",
            "results/SUMMARY.md": "regenerated",
        }),
        f"## Reproduce\n\n    uv run b469 run {row['run']}",
        FOOTER,
    ])
    return {"title": f"Run {row['run']}: {name} on {corp}, fold {fold}/10",
            "body": body,
            "branch": f"run/{row['run']:04d}-{name}-{corp}-f{fold}"}
