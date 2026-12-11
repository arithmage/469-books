"""The corpora every model is compared on.

Every corpus has one text per Hellgate book. All but `dedup` and `residual` keep the exact
book lengths, so a model sees the same amount of text whichever corpus it
runs on.
"""

import random
import unicodedata
from functools import cache

from ..paths import DATA
from . import calculator
from .hellgate import texts

DEDUP_MIN = 40

DESCRIPTIONS = {
    "real": "the Hellgate books as published",
    "shuffled": "the digits of each book in random order: same digit counts, no order to learn",
    "reversed": "each book read backwards: same structure, so it should score like real",
    "dice": "uniform random digits: nothing to learn",
    "dedup": f"the Hellgate books minus every block of {DEDUP_MIN}+ digits already seen "
             "in an earlier book: what is left once copying is removed",
    "english": "English (Alice, chapters I-II) written as a=1 ... z=26 with no separators: "
               "a real language in the same alphabet",
    "german": "the same two chapters in German (ae, oe, ue, ss for the umlauts and eszett), "
              "written the same way: a second real language",
    "residual": "the Hellgate books minus every digit inside a piece of 4+ digits found in "
                "the four calculator numbers (1, tan, sin, dms, ln): what the calculator "
                "does not explain",
    "collage": "the Hellgate books with every calculator piece swapped for a random piece "
               "of the same numbers: the calculator digits without the choice and order "
               "of the pieces",
}
CORPORA = tuple(DESCRIPTIONS)
BASE_CORPORA = CORPORA[:7]  # stage 2, runs 1-1470
CALC_CORPORA = CORPORA[7:]  # stage 2, runs 1471 on: the calculator hypothesis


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


UMLAUTS = {"ä": "ae", "ö": "oe", "ü": "ue", "ß": "ss"}


def letters_as_digits(text):
    """Write a text as digits, a=1 ... z=26, dropping everything but letters.

    German umlauts and eszett become ae, oe, ue and ss; other accents are dropped.
    """
    text = text.lower()
    for letter, spelled in UMLAUTS.items():
        text = text.replace(letter, spelled)
    text = unicodedata.normalize("NFKD", text)
    return "".join(str(ord(c) - 96) for c in text if "a" <= c <= "z")


def _language(filename):
    digits = letters_as_digits((DATA / filename).read_text())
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
    "english": lambda: _language("alice-chapter-1-2.txt"),
    "german": lambda: _language("alice-german-chapter-1-2.txt"),
    "residual": lambda: calculator.residual(),
    "collage": lambda: calculator.collage(),
}


@cache
def corpus(name):
    """The 70 texts of one corpus, as a tuple of digit strings."""
    return tuple(_BUILDERS[name]())
