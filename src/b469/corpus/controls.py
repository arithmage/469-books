"""The corpora every model is compared on.

Every corpus has one text per Hellgate book. All but `dedup` keep the exact
book lengths, so a model sees the same amount of text whichever corpus it
runs on.
"""

import random
from functools import cache

from ..paths import DATA
from .hellgate import texts

DEDUP_MIN = 40

DESCRIPTIONS = {
    "real": "the Hellgate books as published",
    "shuffled": "the digits of each book in random order: same digit counts, no order to learn",
    "reversed": "each book read backwards: same structure, so it should score like real",
    "dice": "uniform random digits: nothing to learn",
    "dedup": f"the Hellgate books minus every block of {DEDUP_MIN}+ digits already seen "
             "in an earlier book: what is left once copying is removed",
    "positive": "English (Alice, chapters I-II) written as a=1 ... z=26 with no separators: "
                "a real language in the same alphabet",
}
CORPORA = tuple(DESCRIPTIONS)


def _rng(name):
    return random.Random(f"b469-{name}")


def _shuffled():
    rng, out = _rng("shuffled"), []
    for t in texts():
        digits = list(t)
        rng.shuffle(digits)
        out.append("".join(digits))
    return out


def _dice():
    rng = _rng("dice")
    return ["".join(rng.choice("0123456789") for _ in t) for t in texts()]


def _dedup():
    seen, out = "", []
    for t in texts():
        kept, i = [], 0
        while i < len(t):
            if i + DEDUP_MIN <= len(t) and t[i:i + DEDUP_MIN] in seen:
                j = i + DEDUP_MIN
                while j < len(t) and t[i:j + 1] in seen:
                    j += 1
                i = j
            else:
                kept.append(t[i])
                i += 1
        out.append("".join(kept))
        seen += "|" + t
    return out


def _positive():
    raw = (DATA / "alice-chapter-1-2.txt").read_text()
    digits = "".join(str(ord(c) - 96) for c in raw.lower() if "a" <= c <= "z")
    out, pos = [], 0
    for t in texts():
        out.append(digits[pos:pos + len(t)])
        pos += len(t)
    return out


_BUILDERS = {
    "real": lambda: list(texts()),
    "shuffled": _shuffled,
    "reversed": lambda: [t[::-1] for t in texts()],
    "dice": _dice,
    "dedup": _dedup,
    "positive": _positive,
}


@cache
def corpus(name):
    """The 70 texts of one corpus, as a tuple of digit strings."""
    return tuple(_BUILDERS[name]())
