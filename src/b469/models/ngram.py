"""Interpolated Witten-Bell n-gram model over the ten digits.

P_k(d | h) = (c(h, d) + T(h) * P_{k-1}(d | h')) / (c(h) + T(h))

where h is the last k digits, h' the last k-1, c counts what followed h in
training and T(h) is how many distinct digits followed it. P_0 is uniform, so
a model that has seen nothing scores exactly log2(10) = 3.32 bits per digit.
"""

import math
from collections import defaultdict

DIGITS = "0123456789"


class NGram:
    def __init__(self, order):
        self.order = order
        self.counts = defaultdict(lambda: defaultdict(int))

    def fit(self, books):
        for t in books:
            for i, d in enumerate(t):
                for k in range(self.order + 1):
                    if k > i:
                        break
                    self.counts[t[i - k:i]][d] += 1
        return self

    def probs(self, history):
        """Distribution of the next digit after `history`, as {digit: p}."""
        p = {d: 1 / 10 for d in DIGITS}
        h = history[-self.order:] if self.order else ""
        for k in range(0, len(h) + 1):
            ctx = h[len(h) - k:]
            c = self.counts.get(ctx)
            if not c:
                break
            total, types = sum(c.values()), len(c)
            p = {d: (c.get(d, 0) + types * p[d]) / (total + types) for d in DIGITS}
        return p

    def bits(self, books):
        """Total bits and digit count needed to encode `books`."""
        total, n = 0.0, 0
        for t in books:
            for i, d in enumerate(t):
                total -= math.log2(self.probs(t[:i])[d])
                n += 1
        return total, n

    def sample(self, rng, length):
        out = ""
        for _ in range(length):
            p = self.probs(out)
            out += rng.choices(DIGITS, weights=[p[d] for d in DIGITS])[0]
        return out
