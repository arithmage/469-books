# Method

## Question

How much of the Hellgate books can a model learn from the books alone, and what kind of
structure is it learning?

## Metric

Bits per digit on held-out text: the cross-entropy, in bits, of the model's prediction of each
digit given the ones before it in the same book. Random guessing scores log2(10) = 3.3219. A
model that has seen nothing scores exactly that, because every model falls back to a uniform
guess.

## Corpora

Every model runs on seven corpora, each with one text per Hellgate book.

| corpus | what it is | what it tells |
|---|---|---|
| `real` | the Hellgate books | the score being explained |
| `shuffled` | each book's digits in random order | how much comes from digit counts alone |
| `reversed` | each book read backwards | a sanity check: order structure, reversed, should score like `real` |
| `dice` | uniform random digits, same lengths | the floor: nothing to learn |
| `dedup` | `real` minus every block of 40+ digits already seen in an earlier book | how much of the score is copying of long blocks |
| `english` | English (Alice, chapters I-II) as a=1 ... z=26, no separators, cut to the same lengths | what a real language in this alphabet scores |
| `german` | the same chapters in German, written the same way (ä, ö, ü, ß as ae, oe, ue, ss) | whether that score holds for a second language |

All random choices are seeded, so every corpus is the same on every machine.

## Models

- **n-gram** (orders 1 to 12): interpolated Witten-Bell smoothing,
  `P_k(d | h) = (c(h, d) + T(h) P_{k-1}(d | h')) / (c(h) + T(h))`, where `c` counts what followed
  the context `h` in training and `T(h)` is how many different digits followed it. Pure Python.
- **GRU** (hidden sizes 32, 64, 128; seeds 0, 1, 2): one GRU layer over 16-dimensional digit
  embeddings, trained with Adam on windows of 64 digits, early stopping on two training books.
  Torch, CPU, one thread, deterministic algorithms.

## Stage 1: reading

Step *n* scores Hellgate book *n* with an order-6 n-gram trained on books 1 to *n*-1
(prequential evaluation), on `real` and on `shuffled`. The model then reads book *n* and writes
one book. The curve is in `results/reading/curve.jsonl`; `cumulative_bits_per_digit` is the
score over all books read so far, each scored before it was read.

With few books, high-order n-grams can score worse than random guessing on unfamiliar text:
they trust contexts seen only once or twice. This is visible on `shuffled` early in the curve.

## Stage 2: experiments

The 70 books are split once into 10 fixed folds of 7 books. A run trains one model on 9 folds of
one corpus and scores the 10th. The plan (`b469.stages.experiments.plan`) lists all
12 + 9 model settings × 7 corpora × 10 folds = 1470 runs: every n-gram order first, then the
GRUs one seed at a time. Each run appends one line to `results/runs/runs.jsonl`.

## Generated books

After each step the trained model writes one book of a length drawn from the Hellgate book
lengths, digit by digit, sampling from its own predictions. A book written by a model trained on
a control corpus is a control book. The title is a random 10-digit number, like the Hellgate
titles. Generated books imitate statistics; they are not translations.

## Reproducibility

Every step is deterministic. `uv run b469 rebuild` redoes all steps done so far from the
inputs in `data/`, and `tests/test_stages.py` checks that the files come out byte for byte the
same. GRU numbers are reproducible on the same machine and torch version; other CPUs may differ
in the last decimals.

## Automation

Steps are made one pull request at a time by an automated runner that calls `b469 next`. The
code that produces every number is in this repository.
