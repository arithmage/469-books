"""Fixed split of the 70 books into 10 cross-validation folds of 7 books."""

import random
from functools import cache

N_FOLDS = 10


@cache
def folds(n_books=70, k=N_FOLDS):
    """Sorted book indices of each fold. The shuffle is seeded, so it never changes."""
    order = list(range(n_books))
    random.Random("b469-folds").shuffle(order)
    return tuple(tuple(sorted(order[f::k])) for f in range(k))
