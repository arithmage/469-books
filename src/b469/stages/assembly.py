"""Stage 5: how the books are assembled from pieces.

The rules are in docs/method.md, written before these tests were run.
"""

import math
import random
from collections import Counter, defaultdict

from .. import library
from ..corpus import calculator, folds, texts
from ..paths import ASSEMBLY
from .search import stretches

NAMES = ("tan", "sin", "dms", "ln")
REPEAT_MIN = 4       # shortest repeated piece (test C)
N_SHUFFLES = 100     # seeds of the control of test C
TAIL_MIN, TAIL_NEXT, TAIL_SEEN = 10, 6, 3


def tokens(text):
    """The book cut into calculator tokens ('tan 16 4' and so on) and raw tokens ('raw 0968')."""
    pool, out, raw, i = calculator.numbers(), [], "", 0
    while i < len(text):
        best = None
        for n, number in enumerate(pool):
            for length in range(min(len(number), len(text) - i), calculator.MATCH_MIN - 1, -1):
                if best and length <= best[2]:
                    break
                at = number.find(text[i:i + length])
                if at >= 0:
                    best = (n, at, length)
                    break
        if best is None:
            raw += text[i]
            i += 1
            continue
        if raw:
            out.append(f"raw {raw}")
            raw = ""
        out.append(f"{NAMES[best[0]]} {best[1]} {best[2]}")
        i += best[2]
    if raw:
        out.append(f"raw {raw}")
    return out


def detokenize(toks):
    pool = dict(zip(NAMES, calculator.numbers()))
    out = []
    for t in toks:
        kind, *rest = t.split()
        if kind == "raw":
            out.append(rest[0])
        else:
            at, length = map(int, rest)
            out.append(pool[kind][at:at + length])
    return "".join(out)


# ---------------------------------------------------------------- test A: order

class TokenModel:
    """Unigram or bigram over tokens, interpolated Witten-Bell; unseen tokens share one class."""

    UNSEEN, START = "<unseen>", "<start>"

    def __init__(self, order):
        self.order = order

    def fit(self, streams):
        self.uni = Counter(t for s in streams for t in s)
        self.n = sum(self.uni.values())
        once = sum(1 for c in self.uni.values() if c == 1)
        self.p_unseen = max(once, 1) / (self.n + max(once, 1))
        self.follow = defaultdict(Counter)
        for s in streams:
            for h, t in zip([self.START] + s, s):
                self.follow[h][t] += 1
        return self

    def p_uni(self, t):
        if t not in self.uni:
            return self.p_unseen
        return (1 - self.p_unseen) * self.uni[t] / self.n

    def p(self, h, t):
        base = self.p_uni(t)
        if self.order == 1 or h not in self.follow:
            return base
        seen = self.follow[h]
        count, types = sum(seen.values()), len(seen)
        return (seen[t] + types * base) / (count + types)

    def bits(self, streams):
        total, n = 0.0, 0
        for s in streams:
            for h, t in zip([self.START] + s, s):
                total -= math.log2(self.p(h, t))
                n += 1
        return total, n


def order_test(streams):
    out = {}
    for order in (1, 2):
        total, n = 0.0, 0
        for fold in folds():
            train = [s for i, s in enumerate(streams) if i not in fold]
            test = [streams[i] for i in fold]
            b, k = TokenModel(order).fit(train).bits(test)
            total, n = total + b, n + k
        out[f"order_{order}"] = round(total / n, 4)
    out["gain"] = round(out["order_1"] - out["order_2"], 4)
    return out


# ---------------------------------------------------------------- test B: letters?

def inventory(streams):
    counts = Counter(t for s in streams for t in s)
    n = sum(counts.values())
    running, needed = 0, 0
    for _, c in counts.most_common():
        running += c
        needed += 1
        if running >= 0.9 * n:
            break
    calc = Counter(t for t in counts.elements() if not t.startswith("raw"))
    lengths = Counter(int(t.split()[2]) for t in calc.elements())
    cuts = {name: Counter(int(t.split()[1]) for t in calc.elements() if t.startswith(name + " "))
            for name in NAMES}
    return {
        "tokens": n, "distinct": len(counts),
        "calculator_tokens": sum(calc.values()), "calculator_distinct": len(calc),
        "raw_distinct": len(counts) - len(calc),
        "distinct_for_90_percent": needed,
        "entropy_bits": round(-sum(c / n * math.log2(c / n) for c in counts.values()), 4),
        "calculator_lengths": dict(sorted(lengths.items())),
        "cut_points": {k: dict(sorted(v.items())) for k, v in cuts.items()},
        "top": [{"token": t, "count": c} for t, c in counts.most_common(30)],
    }


# ---------------------------------------------------------------- test C: second vocabulary

def repeated_share(parts):
    """parts: per book, its uncovered stretches. Share of digits inside a repeated piece."""
    where = defaultdict(set)
    for b, book in enumerate(parts):
        for s in book:
            for i in range(len(s) - REPEAT_MIN + 1):
                where[s[i:i + REPEAT_MIN]].add(b)
    repeated = {g for g, books in where.items() if len(books) >= 2}
    covered = total = 0
    for book in parts:
        for s in book:
            mask = [False] * len(s)
            for i in range(len(s) - REPEAT_MIN + 1):
                if s[i:i + REPEAT_MIN] in repeated:
                    mask[i:i + REPEAT_MIN] = [True] * REPEAT_MIN
            covered += sum(mask)
            total += len(s)
    return covered / total


def vocabulary_test():
    parts = [[] for _ in texts()]
    for b, _, s in stretches(min_len=1):
        parts[b].append(s)
    real = repeated_share(parts)
    rng, values = random.Random("b469-assembly-vocabulary"), []
    for _ in range(N_SHUFFLES):
        shuffled = []
        for book in parts:
            digits = list("".join(book))
            rng.shuffle(digits)
            pos, rebuilt = 0, []
            for s in book:
                rebuilt.append("".join(digits[pos:pos + len(s)]))
                pos += len(s)
            shuffled.append(rebuilt)
        values.append(repeated_share(shuffled))
    return {"share": round(real, 4),
            "control": {"best": round(max(values), 4), "mean": round(sum(values) / len(values), 4)}}


# ---------------------------------------------------------------- test D: position

def _ranks(xs):
    order = sorted(range(len(xs)), key=lambda i: xs[i])
    ranks = [0.0] * len(xs)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and xs[order[j + 1]] == xs[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2
        i = j + 1
    return ranks


def spearman(xs, ys):
    rx, ry = _ranks(xs), _ranks(ys)
    mx, my = sum(rx) / len(rx), sum(ry) / len(ry)
    cov = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    return cov / math.sqrt(sum((a - mx) ** 2 for a in rx) * sum((b - my) ** 2 for b in ry))


def position_test():
    pool, shares, thirds = calculator.numbers(), [], [[0, 0], [0, 0], [0, 0]]
    for t in texts():
        mask = calculator.covered(t, pool)
        shares.append(sum(mask) / len(mask))
        for i, c in enumerate(mask):
            part = thirds[min(3 * i // len(mask), 2)]
            part[0] += c
            part[1] += 1
    return {"rho_reading_order": round(spearman(list(range(len(shares))), shares), 4),
            "share_by_book": [round(s, 4) for s in shares],
            "share_by_third": [round(c / n, 4) for c, n in thirds]}


# ---------------------------------------------------------------- test E: tails

def tails():
    """Where a piece of 10+ digits of a number stops early in a book, and what follows there."""
    out = {}
    for name, number in zip(NAMES, calculator.numbers()):
        stops = {}
        for b, t in enumerate(texts()):
            for start in range(len(number) - TAIL_MIN + 1):
                for end in range(start + TAIL_MIN, len(number)):
                    piece = number[start:end]
                    at = t.find(piece)
                    while at >= 0:
                        stop = at + len(piece)
                        nxt = t[stop:stop + TAIL_NEXT]
                        if nxt and nxt[0] != number[end]:
                            stops[(b, stop)] = (end, nxt)   # one entry per place in a book
                        at = t.find(piece, at + 1)
        found = Counter(stops.values())
        out[name] = [{"stops_after": end, "number_goes_on": number[end:end + TAIL_NEXT],
                      "book_goes_on": nxt, "places": c}
                     for (end, nxt), c in found.most_common() if c >= TAIL_SEEN]
    return out


def run():
    streams = [tokens(t) for t in texts()]
    rng = random.Random("b469-assembly-order")
    shuffled = []
    for s in streams:
        s = list(s)
        rng.shuffle(s)
        shuffled.append(s)
    result = {
        "order": {"books": order_test(streams), "control": order_test(shuffled)},
        "inventory": inventory(streams),
        "vocabulary": vocabulary_test(),
        "position": position_test(),
        "tails": tails(),
    }
    library.write_json(ASSEMBLY, result)
    return result
