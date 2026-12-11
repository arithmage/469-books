"""Stage 4: search the calculator for the digits the four numbers do not explain.

The rules are in docs/method.md, written before this search was run.

- Test A (`forward`): every number shown along short chains of keys, scored by
  the uncovered digits its pieces of 12+ digits find, against random numbers.
- Test B (`edits`): how close each block of uncovered digits lies to the four
  numbers, and what kind of digit changes separate them.
- Test C (`pieces`): how many uncovered digits sit in 3-digit pieces of the four numbers.

Test A needs mpmath (`uv run --extra search b469 search`).
"""

import random

from .. import library
from ..corpus import calculator, texts
from ..paths import SEARCH_EDITS, SEARCH_FORWARD, SEARCH_PIECES

FIND_MIN = 12          # shortest piece that counts as found (test A)
GAIN_MIN = 8           # uncovered digits a source must find (test A)
DISPLAYS = (32, 33)
MODES = ("deg", "rad", "grad")
LONG_START, LONG_DEPTH = 1, 5
STARTS, SHORT_DEPTH = range(0, 101), 3
BLOCK = 10             # window of tests B and C, and the piece that joins stretches into blocks
NEAR = 4               # changes allowed in a near match (test B)
N_CONTROL = 1000
KEYPAD = ("789", "456", "123", "0")


# ---------------------------------------------------------------- stretches and blocks

def uncovered_masks(books=None):
    """For each book, which digits the four numbers do not cover."""
    pool = calculator.numbers()
    return [[not c for c in calculator.covered(t, pool)] for t in (books or texts())]


def stretches(books=None, min_len=BLOCK):
    """Maximal runs of uncovered digits of min_len+, as (book index, start, digits)."""
    books = books or texts()
    out = []
    for b, (t, mask) in enumerate(zip(books, uncovered_masks(books))):
        i = 0
        while i < len(t):
            if not mask[i]:
                i += 1
                continue
            j = i
            while j < len(t) and mask[j]:
                j += 1
            if j - i >= min_len:
                out.append((b, i, t[i:j]))
            i = j
    return out


def blocks(books=None):
    """One stretch per block: stretches sharing a 10-digit piece are joined, the longest kept."""
    items = [s for _, _, s in stretches(books)]
    parent = list(range(len(items)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, s in enumerate(items):
        for k in range(len(s) - BLOCK + 1):
            g = s[k:k + BLOCK]
            if g in first:
                parent[find(i)] = find(first[g])
            else:
                first[g] = i
    groups = {}
    for i, s in enumerate(items):
        r = find(i)
        if r not in groups or len(s) > len(groups[r]):
            groups[r] = s
    return [groups[r] for r in sorted(groups)]


# ---------------------------------------------------------------- test A: forward search

def _keys(mode):
    from mpmath import acos, asin, atan, cos, cosh, floor, ln, log10, mpf, pi, sin, sinh, sqrt
    from mpmath import exp, tan, tanh

    unit = {"deg": pi / 180, "rad": mpf(1), "grad": pi / 200}[mode]

    def dms(x):
        s, x = (-1 if x < 0 else 1), abs(x)
        d = floor(x)
        m = floor((x - d) * 60)
        return s * (d + m / 100 + ((x - d) * 60 - m) * 60 / 10000)

    def deg(x):
        s, x = (-1 if x < 0 else 1), abs(x)
        d = floor(x)
        r = (x - d) * 100
        m = floor(r)
        return s * (d + m / 60 + (r - m) * 100 / 3600)

    return {
        "sin": lambda x: sin(x * unit), "cos": lambda x: cos(x * unit),
        "tan": lambda x: tan(x * unit), "asin": lambda x: asin(x) / unit,
        "acos": lambda x: acos(x) / unit, "atan": lambda x: atan(x) / unit,
        "sinh": sinh, "cosh": cosh, "tanh": tanh, "ln": ln, "log": log10, "e^x": exp,
        "10^x": lambda x: mpf(10) ** x, "x^2": lambda x: x * x, "x^3": lambda x: x ** 3,
        "sqrt": sqrt, "1/x": lambda x: 1 / x, "dms": dms, "deg": deg,
    }


def _digits(x, display):
    """The digits on screen: the mantissa at `display` significant digits, no trailing zeros."""
    from mpmath import nstr
    mantissa = nstr(abs(x), display, min_fixed=1, max_fixed=0).split("e")[0]
    return mantissa.replace(".", "").rstrip("0") or "0"


def chains(start, depth, mode, display):
    """Every (keys, digits) shown along chains of up to `depth` keys after typing `start`."""
    from mpmath import mp, mpc, mpf, nstr
    mp.dps = 60
    keys = _keys(mode)
    frontier = [((), mpf(start))]
    for _ in range(depth):
        nxt = []
        for path, x in frontier:
            for name, f in keys.items():
                try:
                    y = f(x)
                except (ValueError, ZeroDivisionError, OverflowError):
                    continue
                if isinstance(y, mpc) or not mp.isfinite(y) or y == 0 or abs(y) > mpf(10) ** 99:
                    continue
                y = mpf(nstr(y, display))
                yield path + (name,), _digits(y, display)
                nxt.append((path + (name,), y))
        frontier = nxt


class Finder:
    """Scores a number by the uncovered digits its pieces of FIND_MIN+ digits find."""

    def __init__(self, books=None):
        self.books = books or texts()
        self.masks = uncovered_masks(self.books)
        self.grams = set()
        for t in self.books:
            self.grams.update(t[i:i + FIND_MIN] for i in range(len(t) - FIND_MIN + 1))

    def quick(self, digits):
        return any(digits[i:i + FIND_MIN] in self.grams for i in range(len(digits) - FIND_MIN + 1))

    def score(self, digits):
        """(uncovered digits found, in odd books, in even books, books touched)."""
        gain, halves, touched = 0, [0, 0], 0
        for b, (t, mask) in enumerate(zip(self.books, self.masks)):
            found = calculator.covered(t, [digits], FIND_MIN)
            g = sum(f and m for f, m in zip(found, mask))
            gain += g
            halves[b % 2] += g   # b % 2 == 0 is book 1, 3, 5...: the odd-numbered books
            touched += g > 0
        return gain, halves[0], halves[1], touched


def forward():
    finder = Finder()
    plans = [(LONG_START, LONG_DEPTH)] + [(s, SHORT_DEPTH) for s in STARTS if s != LONG_START]
    n, hits, lengths = 0, {}, []
    for display in DISPLAYS:
        for mode in MODES:
            for start, depth in plans:
                for path, digits in chains(start, depth, mode, display):
                    n += 1
                    lengths.append(len(digits))
                    if digits in hits or not finder.quick(digits):
                        continue
                    hits[digits] = {"chain": f"{start} {' '.join(path)} ({mode}, {display} digits)",
                                    "digits": digits}
    rows = []
    for h in hits.values():
        gain, odd, even, books = finder.score(h["digits"])
        if gain:
            rows.append({**h, "uncovered_found": gain, "odd_books": odd, "even_books": even,
                         "books": books})
    rng, control_best, control_hits = random.Random("b469-search-control"), 0, 0
    for length in lengths:
        digits = "".join(rng.choice("0123456789") for _ in range(length))
        if finder.quick(digits):
            gain = finder.score(digits)[0]
            control_hits += gain > 0
            control_best = max(control_best, gain)
    sources = [r for r in rows if r["uncovered_found"] >= GAIN_MIN and r["odd_books"]
               and r["even_books"] and r["uncovered_found"] > control_best]
    rows.sort(key=lambda r: -r["uncovered_found"])
    return {"numbers": n, "distinct_hits": len(rows), "top": rows[:20],
            "control": {"numbers": len(lengths), "hits": control_hits, "best": control_best},
            "sources": sources}


# ---------------------------------------------------------------- test B: near matches

def _windows(pool):
    return sorted({n[i:i + BLOCK] for n in pool for i in range(len(n) - BLOCK + 1)})


def nearest(block, windows):
    """(changes, block window, number window) of the closest pair of 10-digit windows."""
    best = (BLOCK + 1, None, None)
    for i in range(len(block) - BLOCK + 1):
        a = block[i:i + BLOCK]
        for w in windows:
            d = sum(x != y for x, y in zip(a, w))
            if d < best[0]:
                best = (d, a, w)
                if d == 0:
                    return best
    return best


def _neighbours():
    pos = {d: (r, c) for r, row in enumerate(KEYPAD) for c, d in enumerate(row)}
    return {(a, b) for a in pos for b in pos
            if abs(pos[a][0] - pos[b][0]) + abs(pos[a][1] - pos[b][1]) == 1}


NEIGHBOURS = _neighbours()


def _changes(matches):
    pairs = [(x, y) for _, a, w in matches for x, y in zip(w, a) if x != y]
    n = len(pairs)
    return {"changes": n,
            "keypad_neighbours": round(sum(p in NEIGHBOURS for p in pairs) / n, 4) if n else None,
            "off_by_one": round(sum((int(x) - int(y)) % 10 in (1, 9) for x, y in pairs) / n, 4)
            if n else None}


def _random_sets(rng, n=N_CONTROL):
    return [tuple("".join(rng.choice("0123456789") for _ in range(33)) for _ in range(4))
            for _ in range(n)]


def _shuffles(rng, n=N_CONTROL):
    digits, out = list("".join(calculator.numbers())), []
    for _ in range(n):
        rng.shuffle(digits)
        s = "".join(digits)
        out.append(tuple(s[i * 33:(i + 1) * 33] for i in range(4)))
    return out


def edits():
    bl = blocks()
    rng = random.Random("b469-search-edits")
    controls = {"random": _random_sets(rng), "shuffled": _shuffles(rng)}

    def near(pool):
        w = _windows(pool)
        return [m for m in (nearest(b, w) for b in bl) if m[0] <= NEAR]

    hyp = near(calculator.numbers())
    out = {"blocks": len(bl), "near": len(hyp),
           "distances": [nearest(b, _windows(calculator.numbers()))[0] for b in bl],
           "changes": _changes(hyp),
           "examples": [{"block": a, "number": w, "changes": d} for d, a, w in hyp[:15]],
           "controls": {}}
    for kind, sets in controls.items():
        results = [near(pool) for pool in sets]
        counts = [len(r) for r in results]
        out["controls"][kind] = {
            "best": max(counts), "mean": round(sum(counts) / len(counts), 2),
            "p": round((1 + sum(c >= len(hyp) for c in counts)) / (1 + len(counts)), 4),
            "changes": _changes([m for r in results for m in r])}
    return out


# ---------------------------------------------------------------- test C: short pieces

def pieces():
    parts = [s for _, _, s in stretches(min_len=1)]
    total = sum(map(len, parts))

    def share(pool):
        return sum(sum(calculator.covered(s, pool, 3)) for s in parts) / total

    rng = random.Random("b469-search-pieces")
    hyp = share(calculator.numbers())
    out = {"digits": total, "share": round(hyp, 4), "controls": {}}
    for kind, sets in (("random", _random_sets(rng)), ("shuffled", _shuffles(rng))):
        values = [share(pool) for pool in sets]
        out["controls"][kind] = {
            "best": round(max(values), 4), "mean": round(sum(values) / len(values), 4),
            "p": round((1 + sum(v >= hyp for v in values)) / (1 + len(values)), 4)}
    return out


def run(tests=("pieces", "edits", "forward")):
    """Run the tests of stage 4, write their results and return them."""
    files = {"forward": SEARCH_FORWARD, "edits": SEARCH_EDITS, "pieces": SEARCH_PIECES}
    funcs = {"forward": forward, "edits": edits, "pieces": pieces}
    out = {}
    for t in tests:
        out[t] = funcs[t]()
        library.write_json(files[t], out[t])
    return out
