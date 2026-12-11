# 469-books

Can a model that knows nothing learn to write 469, the bonelord language of Tibia, from the
70 books of the Hellgate Library alone?

469 is written only in digits, with no spaces or punctuation. The Hellgate books, under
Ab'Dendriel, are the only long texts in it, and no one has shown a reading of them. This
repository does not try to decode them. It lets models read the books, measures how well they
predict text they have not seen, and has them write new books in what they learned. Every model
also runs on control texts (shuffled digits, random digits, English and German written as digits), so each
number can be read against something.

**Where the digits come from.** On 10/12/2026 a post on r/TibiaMMO by
[u/001745506493](https://www.reddit.com/user/001745506493/) showed that most of the
digits are pieces of four numbers from a scientific calculator: type 1 and press tan, sin, dms
and ln in degree mode. Stage 3 tests that hypothesis against random numbers and other calculator
recipes, and asks what is left in the books once the calculator is taken out.

**Current results: [`results/SUMMARY.md`](results/SUMMARY.md).**

## What a score means

Models are scored in **bits per digit** on text they were not trained on: the average number of
yes/no questions needed to guess each next digit. Random guessing needs log2(10) = 3.32. Lower
means the model predicts the text better.

A low score says the text is predictable. It does not say the text has meaning: a text full of
repeated blocks is also very predictable. The controls are there to tell these apart.

## The two stages

1. **Reading** (70 steps). The model starts empty and reads one Hellgate book per step. Each book
   is scored *before* the model reads it, so the curve shows how much each new book was already
   predictable from the ones before. After reading, the model writes one new book.
2. **Experiments** (1890 runs). Each run trains one model (n-gram orders 1 to 12, or a small GRU)
   on 9 of 10 folds of one corpus and scores it on the held-out fold. Each run writes one book.
3. **Calculator test.** A model that has read only the four calculator numbers scores the books,
   against 1000 sets of random numbers, every other 4-key recipe and 99 other starting numbers.
   Two more corpora go through stage 2: `residual` (the books without the calculator pieces) and
   `collage` (the calculator pieces swapped for random ones).
4. **Calculator search.** Looks for the source of the other 35% on the same calculator: millions
   of numbers along chains of keys, hand edits of the four numbers, and short pieces of them,
   each against random controls, with the rules written before the search.
5. **Assembly.** Cuts each book into calculator pieces and leftover runs, and asks how they are
   put together: order, inventory, a second vocabulary, position, other endings.

Details: [`docs/method.md`](docs/method.md).

## Layout

```
data/        fixed inputs: the 70 Hellgate books and the English and German control texts
library/     read.json: Hellgate books read so far; written.json: books the models wrote
results/     reading/curve.jsonl, runs/runs.jsonl (append only), calculator/, search/, assembly/ and SUMMARY.md (generated)
docs/        method.md
src/b469/    corpus/ (books, controls, calculator, folds), models/ (n-gram, GRU), stages/ (reading, experiments, calculator, search, assembly)
tests/
```

## Reproduce

Needs [uv](https://docs.astral.sh/uv/).

```sh
uv sync --extra neural      # torch (CPU) is only needed for the GRU runs
uv run b469 status
uv run b469 rebuild         # redo every step done so far; the files come out identical
uv run b469 run 341         # redo one experiment and print its score
uv run b469 calculator      # redo the calculator test (a few minutes)
uv run --extra search b469 search   # redo the calculator search (about 8 minutes)
uv run b469 assembly        # redo the assembly tests (a few seconds)
uv run pytest
```

Each step is made by `uv run b469 next`, which does the work, updates the files and prints the
pull request it makes. Steps are run one pull request at a time by an automated runner.

## Generated books

Books in `library/written.json` imitate the statistics of the text their model was trained on.
They are not translations and carry no known meaning. Each entry records the model that wrote it
and what it had read:

```json
{"id": 9, "title": "5666074557", "text": "1911865128...", "digits": 170,
 "model": "ngram-6", "corpus": "real", "books_read": 9}
```

## License

Code under the MIT license. The Hellgate texts come from
[TibiaWiki](https://tibia.fandom.com/wiki/Hellgate_Library); Tibia is a game by CipSoft.
