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

Every model runs on seven corpora, each with one text per Hellgate book, and on the two
calculator corpora of stage 3.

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
GRUs one seed at a time. The two calculator corpora of stage 3 add 21 × 2 × 10 = 420 runs in
the same order, numbered 1471 to 1890. Each run appends one line to `results/runs/runs.jsonl`.

## Stage 3: the calculator hypothesis

On 10/12/2026 a post on r/TibiaMMO by [u/001745506493](https://www.reddit.com/user/001745506493/) showed where many of the digits come from: a scientific
calculator in degree mode. Type 1 and press tan, sin, dms and ln; the four numbers on screen, at
33 significant digits, appear in pieces all over the books. `b469.corpus.calculator` computes
those numbers in pure Python (`decimal`), rounding to 33 digits after every key as a display
does:

```
tan  174550649282175857651288952197278
sin  304648349434350816709042159561145
dms  109673405796366294015255177442012
ln   911800364672435345275601996847709
```

A digit of a book is *covered* when it lies inside a piece of 4+ digits found in these numbers.

### Test 1: what the books already share with the calculator (`b469 calculator`)

A model that has read nothing but four numbers scores the 70 books. The candidates are the
hypothesis and three kinds of rival: 1000 sets of four random 33-digit numbers; every other
sequence of 4 keys among tan, sin, cos, dms, ln and log after typing 1 (the recipes someone
searching a calculator could have tried); and the same 4 keys after typing 2 to 100. Each
candidate gets the share of book digits covered by pieces of 4, 6 and 8+ digits, and the bits
per digit of an order-6 n-gram trained only on its numbers. Results:
`results/calculator/test.json` and, one line per candidate, `results/calculator/candidates.jsonl`.

### Test 2: two more corpora in stage 2 (runs 1471-1890)

| corpus | what it is | what it tells |
|---|---|---|
| `residual` | `real` minus every covered digit | whether anything learnable is left once the calculator is removed |
| `collage` | `real` with each covered stretch refilled, at the same length, by random 4-12 digit pieces of the four numbers | whether the choice and order of the pieces is itself predictable |

Every model of stage 2 runs on both, on the same 10 folds. They are appended after run 1470,
so the earlier run numbers do not change.

### Predictions, written before any of these runs

1. Test 1: the hypothesis covers more of the books, at every piece length, than all 1000
   random sets and all 99 other starting numbers (p = 1/1001 and 1/100). Among the other key
   recipes, the ones that beat it or come close share three of its four numbers (for example
   1 tan sin dms log).
2. `residual`: if the calculator explains all the structure, the best model on `residual`
   scores about what `ngram-1` scores on it (digit frequencies only). We expect it **not** to:
   blocks such as `56114519`, in 31 books and absent from the four numbers, should keep it well
   below `ngram-1`. That would point to a second source, not to a message.
3. `collage`: the books reuse the same pieces in the same order, so `real` should score clearly
   better than `collage`. That would show the copying has an order, not that the order means
   anything.

None of these tests can show that the books carry a message, or that they do not. They measure
where the digits come from and how much order is left.

### Results

The numbers are in `results/SUMMARY.md`; this is how each prediction came out.

1. **Held.** No rival matched the hypothesis on any measure: 64.8% of the digits covered by
   pieces of 4+ (best random set 14.1%, best other recipe 44.0%, best other start 11.0%) and
   17.4% by pieces of 8+ (0.9%, 10.9%, 0.0%). The p-values are the smallest each test allows:
   1/1001, 1/828 and 1/89 (11 of the 99 other starts hit an error key, such as ln of a negative
   number). The closest recipes are `1 tan sin dms` followed by any fifth key, which share three
   of the four numbers.
2. **Held: something is left.** On `residual` (3961 digits, 35% of the books) the best model,
   `ngram-6`, scores 1.06 bits per digit against 2.95 for `ngram-1`. Its most repeated blocks,
   such as `1451988997` and `0584521765`, are in 13-14 books and not in the four numbers.
3. **Held.** `real` scores 0.57 (`ngram-9`) and `collage` at best 2.24 (GRU): the order in
   which the pieces were pasted is far more predictable than random pasting.

## Stage 4: searching the calculator for the rest

About 35% of the digits (the `residual`) are not in the four numbers, and stage 2 shows they are
far from random. Stage 4 asks whether the same calculator explains them too. It is a search, so
it is easy to find something by chance; these rules were written, and committed, before the
search below was run. A rough prototype had already been run (forward chains of up to 5 keys
after typing 1, with no 10-digit piece found in the uncovered stretches; and the near-match count
of test B on stretches that were not grouped), so the predictions below are informed by it.

Terms. A *stretch* is a maximal run of uncovered digits inside one book. Two stretches of 10+
digits that share a piece of 10 digits are the same *block*; each block counts once, through its
longest stretch, so a block repeated in 14 books does not weigh 14 times.

### Test A: other numbers on the same calculator (`b469 search`)

Every number the calculator can show along a chain of keys: 19 keys (sin, cos, tan, their
inverses, sinh, cosh, tanh, ln, log, e^x, 10^x, x², x³, √x, 1/x, dms and its inverse) in degree,
radian and grad mode, rounded to a display of 32 or 33 digits after every key; chains of up to
5 keys after typing 1 and of up to 3 keys after typing 0 to 100. A number *finds* uncovered digits
when a piece of 12+ of its digits appears in a book and covers digits the four numbers do not.
The control is the same number of random numbers of the same lengths.

A number counts as a source only if all three hold: it finds 8+ uncovered digits; it finds
uncovered digits both in the odd-numbered and in the even-numbered books (the same search,
confirmed on books it was not required to fit); and it finds more than every number of the
random control. Numbers that pass are listed; none is chosen by hand.

### Test B: hand edits of the four numbers

For each block, the closest pair of 10-digit windows, one from the block and one from the four
numbers, by number of different digits (Hamming distance). Count the blocks within 4 changes.
Controls: 1000 sets of four random 33-digit numbers and 1000 shuffles of the four numbers'
digits (same digit counts), each scored the same way; p = (1 + sets at least as good) / 1001.

Then the kind of change, over those near matches: the share of changed digits that are
neighbours on a calculator keypad (7 8 9 / 4 5 6 / 1 2 3 / 0, horizontally or vertically) and the
share that differ by 1. The same shares over the near matches of the random sets are the baseline.

### Test C: short pieces

The share of uncovered digits inside a piece of 3 digits found in the four numbers, against the
same 1000 random sets and 1000 shuffles. Stretches are scored one by one, not joined. The test is
biased against the four numbers, since by construction no stretch holds 4 of their digits in a
row.

### Predictions

1. Test A: no number passes. The rest of the books does not come from another number of this
   calculator along short chains.
2. Test B: more blocks lie within 4 changes of the four numbers than in any random set or shuffle
   (p ≤ 0.01). The changes are not typing slips: the keypad-neighbour and off-by-one shares are
   no higher than in the random near matches.
3. Test C: no clear excess of 3-digit pieces (p > 0.05).

If 2 holds, much of the rest is the four numbers altered on purpose, digit by digit. If 1 fails,
the passing numbers are a second source and the coverage test of stage 3 is repeated with them.

### Results

The numbers are in `results/SUMMARY.md` and `results/search/`. One prediction held, two did not.

1. **Held.** Of 11,813,315 numbers, 7 find uncovered digits, the best 10, in 9 books. All 7 are
   variants of the tan number itself (the same leading digits, a different tail), and they find
   only digits next to it. Among the same number of random numbers, one found 72 digits by
   chance, so none of the 7 passes. On these chains, the calculator shows no second source.
2. **Failed.** Once repeats are counted once, the 90 uncovered stretches of 10+ digits are 22
   blocks, and only 1 lies within 4 changes of the four numbers; random sets give 1.18 on
   average (p = 0.69). Most blocks are 5 to 6 changes away, which is what chance gives. The
   prototype's excess of near matches came from counting the same blocks many times. The kind
   of change could not be measured on one near match.
3. **Failed.** 38.3% of the uncovered digits sit in 3-digit pieces of the four numbers, more
   than every random set (best 35.3%) and every shuffle (best 37.9%), p = 0.001. A check made
   after the results, so only exploratory: the excess sits at the edges of the stretches, next
   to the calculator pieces. Without the outer 1 to 4 digits of each stretch, it shrinks to
   p = 0.03 to 0.11 against shuffles. The likely reading is that pieces of the four numbers run
   on for 1 to 3 digits past where pieces of 4+ can see them, not that the rest is built from
   short pieces.

What this leaves: about two thirds of the books are pieces of the four numbers. The rest is
22 blocks, repeated across books, that are not near those numbers, not other numbers of this
calculator along short chains of keys, and not hand edits of the four numbers that this test
can detect. Where they come from is still open.

## Stage 5: how the books are assembled

Stages 3 and 4 ask where the digits come from. Stage 5 asks how they are put together. These
rules were committed before the tests below were run. Before writing them, one look at the data
was taken: the tokenization below on all books (1262 calculator pieces, 146 distinct, lengths 4
to 19, cut points concentrated at a few places of each number), and the book titles, which are
always the first 10 or 11 digits of the book, so the only metadata left is the reading order.

Terms. Each book is cut into *tokens* from left to right: at each place the longest piece of 4+
digits found in the four numbers (ties: tan, sin, dms, ln, then the earliest place in the
number) is a *calculator token*; the digits between two calculator tokens form one *raw token*.

### Test A: is there an order in the tokens? (`b469 assembly`)

The token stream of each book, scored with the 10 folds of stage 2: a unigram and a bigram
model over tokens (interpolated Witten-Bell, unseen tokens priced at the share of tokens seen
once in training). Control: the same tokens shuffled inside each book.

### Test B: could the tokens be letters?

If each calculator token stood for a letter, a few dozen tokens would make up almost all of the
stream. Measured: how many distinct tokens cover 90% of the token occurrences, and the unigram
entropy in bits per token (English letters: 26 and about 4.2 bits).

### Test C: a second vocabulary

The *repeated pieces* of the rest are the pieces of 4+ digits found in the uncovered stretches
of at least two books. Measured: the share of uncovered digits inside a repeated piece, scoring
each stretch on its own. Control: the uncovered digits of each book shuffled and put back into
stretches of the same lengths (100 seeds).

### Test D: where the calculator is, inside and across books

The calculator share of each book against its place in the reading order (Spearman rank
correlation), and the calculator share in the first, middle and last third of every book.

### Test E: other tails (descriptive)

For each of the four numbers, every place where a book holds a piece of 10+ of its digits that
stops before the number ends, and the 6 digits that follow there in the book. Continuations seen
in 3+ places that differ from the number are listed: they would be other endings of the same
number, such as those a real calculator with another precision would show.

### Predictions

1. Test A: the bigram scores better than the unigram by 0.5+ bits per token on the books, and
   by less than 0.1 on the control. The pieces follow each other in a fixed order.
2. Test B: more than 40 distinct tokens are needed for 90% of the stream, so the tokens are not
   a plain letter substitution (with this cutting rule).
3. Test C: repeated pieces cover 60%+ of the uncovered digits, against 10% or less in the
   control. The rest is also a collage, from a source not found.
4. Test D: no trend along the reading order (|rho| < 0.3) and no third of the books with a
   calculator share more than 5 points from the others.

### Results

The numbers are in `results/SUMMARY.md` and `results/assembly/assembly.json`.

1. **Held.** The bigram scores 2.14 bits per token against 7.34 for the unigram, a gain of 5.2
   bits, while the shuffled tokens lose 0.49. Part of this is the copying of long blocks
   between books (stage 2, `dedup`). An exploratory check, made after the results, on the tokens
   of `dedup` still gives a gain of 2.1 bits, so the order is not only whole-block copying.
2. **Held.** 360 distinct tokens (146 calculator pieces, 214 raw runs), 174 of them for 90% of
   the stream, and 7.6 bits per token, against 26 and 4.2 for English letters. With this
   cutting rule the pieces do not behave as a letter substitution. A different cutting rule
   could still give a smaller alphabet, so this does not rule out every cipher.
3. **Half held.** Repeated pieces cover 76.2% of the uncovered digits, but the control covers
   37.3% on average (best 41.6%), not 10%: 4-digit pieces repeat across books often by chance.
   The excess over the control is large, so the rest looks like a collage too.
4. **Held.** rho = 0.08 along the reading order; the calculator share is 64.7%, 66.2% and 63.5%
   in the first, middle and last third of the books.

Test E: the only continuations seen in 3+ places are joins to another piece. For example, ln
stops after `9118003646` and the book goes on with `889521`, a piece of tan, in 16 places. The
same holds for the tan variants of stage 4. No number shows another ending, so the data give no
sign of a calculator with a different precision.

What this leaves: the books are pieces cut from the four numbers and from a second set of
repeated blocks, pasted in an order that repeats across books. That order is the only part
that could carry a message, and the tests here cannot say whether it does.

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

Runs 1 to 1470 were made one pull request at a time by an automated runner that calls
`b469 next`. Stage 3 and runs 1471 to 1890 were made in a single pull request. The
code that produces every number is in this repository.
