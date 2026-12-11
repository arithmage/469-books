"""The calculator hypothesis and the corpora built from it.

Found by u/001745506493 on r/TibiaMMO (10/12/2026): put a scientific calculator in degree mode,
type 1 and press tan, sin, dms, ln. The four numbers it shows, at 33
significant digits, turn up in pieces all over the Hellgate books.

The calculator is computed here, in pure Python with `decimal`, not copied
from a screenshot. Each key acts on the number shown on screen, rounded to
33 significant digits, as a calculator display does.
"""

import random
from decimal import Decimal, localcontext
from functools import cache

from .hellgate import texts

DISPLAY = 33     # significant digits on screen
WORK = 90        # working precision of each key
MATCH_MIN = 4    # shortest piece counted as copied from the calculator
RECIPE = ("tan", "sin", "dms", "ln")
KEYS = ("tan", "sin", "cos", "dms", "ln", "log")


@cache
def _pi():
    """pi by Machin's formula, 16 atan(1/5) - 4 atan(1/239)."""
    def atan_inv(n):
        x, total, k, sign = Decimal(1) / n, Decimal(0), 1, 1
        n2 = n * n
        while True:
            term = x / k
            if term == 0:
                return total
            total += sign * term
            x /= n2
            k += 2
            sign = -sign
    with localcontext() as ctx:
        ctx.prec = WORK + 10
        return 16 * atan_inv(5) - 4 * atan_inv(239)


def _sin_cos(x):
    """sin and cos of x radians, by Taylor series after reducing x to [-pi, pi]."""
    two_pi = 2 * _pi()
    x = x - two_pi * (x / two_pi).to_integral_value()
    s, c, term, k = Decimal(0), Decimal(0), Decimal(1), 0
    while True:
        part = term if k % 4 in (0, 1) else -term
        if k % 2 == 0:
            c += part
        else:
            s += part
        k += 1
        term = term * x / k
        if term == 0 or abs(term) < Decimal(10) ** -(WORK + 5):
            return s, c


def _dms(x):
    """Decimal degrees to the d.mmss... format of the calculator's dms key."""
    sign = -1 if x < 0 else 1
    x = abs(x)
    d = x.to_integral_value(rounding="ROUND_FLOOR")
    minutes = ((x - d) * 60)
    m = minutes.to_integral_value(rounding="ROUND_FLOOR")
    seconds = (minutes - m) * 60
    return sign * (d + m / 100 + seconds / 10000)


def press(key, x):
    """The number on screen after pressing `key` with `x` on screen, or None on an error."""
    with localcontext() as ctx:
        ctx.prec = WORK
        if key in ("tan", "sin", "cos"):
            s, c = _sin_cos(x * _pi() / 180)
            if key == "sin":
                y = s
            elif key == "cos":
                y = c
            elif abs(c) < Decimal(10) ** -(WORK // 2):
                return None
            else:
                y = s / c
        elif key == "dms":
            y = _dms(x)
        elif x <= 0:
            return None
        else:
            y = x.ln() if key == "ln" else x.log10()
    with localcontext() as ctx:
        ctx.prec = DISPLAY
        return +y


def screen(x):
    """The digits a calculator shows for x, without sign, point or leading zeros."""
    with localcontext() as ctx:
        ctx.prec = DISPLAY
        shown = (+x).normalize()  # a display drops trailing zeros
        digits, exponent = shown.as_tuple().digits, shown.as_tuple().exponent
    text = "".join(map(str, digits)).lstrip("0")
    return text + "0" * max(exponent, 0) if text else "0"


def run(keys, start=1):
    """The numbers shown on screen while pressing `keys` after typing `start`, or None on an error."""
    x, shown = Decimal(start), []
    for key in keys:
        x = press(key, x)
        if x is None:
            return None
        shown.append(screen(x))
    return tuple(shown)


@cache
def numbers():
    """The four numbers of the calculator hypothesis."""
    return run(RECIPE)


def covered(text, pool, k=MATCH_MIN):
    """For each digit of `text`, whether it lies inside a piece of k+ digits found in `pool`."""
    grams = {p[i:i + k] for p in pool for i in range(len(p) - k + 1)}
    mask = [False] * len(text)
    for i in range(len(text) - k + 1):
        if text[i:i + k] in grams:
            mask[i:i + k] = [True] * k
    return mask


def _runs(mask):
    """Maximal runs of equal values in mask, as (value, start, end)."""
    out, start = [], 0
    for i in range(1, len(mask) + 1):
        if i == len(mask) or mask[i] != mask[start]:
            out.append((mask[start], start, i))
            start = i
    return out


def residual():
    """Each Hellgate book minus every digit covered by a calculator piece."""
    pool = numbers()
    return [''.join(d for d, c in zip(t, covered(t, pool)) if not c) for t in texts()]


def _piece(rng, pool, length):
    n = rng.choice(pool)
    length = min(length, len(n))
    start = rng.randrange(len(n) - length + 1)
    return n[start:start + length]


def collage():
    """Each Hellgate book with its calculator pieces swapped for random calculator pieces.

    The digits not covered by the calculator stay where they are. Each covered
    stretch is refilled, at the same length, with pieces of 4 to 12 digits cut
    at random from the four numbers. What is lost is only the choice and the
    order of the pieces, so `real` scoring better than `collage` means that
    choice and order are themselves predictable.
    """
    rng, pool, out = random.Random("b469-collage"), numbers(), []
    for t in texts():
        parts = []
        for is_calc, a, b in _runs(covered(t, pool)):
            if not is_calc:
                parts.append(t[a:b])
                continue
            left = b - a
            while left:
                size = rng.randint(MATCH_MIN, 12)
                if left - size < MATCH_MIN:
                    size = left
                piece = _piece(rng, pool, size)
                parts.append(piece)
                left -= len(piece)
        out.append("".join(parts))
    return out
