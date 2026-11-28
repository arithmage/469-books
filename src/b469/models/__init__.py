"""Language models over the ten digits. Models never read or write files."""

from .ngram import NGram

CHANCE = 3.3219  # log2(10): bits per digit of uniform guessing


def make(spec):
    """Build an untrained model from a spec: {'model': 'ngram', 'order'} or {'model': 'gru', 'hidden', 'seed'}."""
    if spec["model"] == "ngram":
        return NGram(spec["order"])
    from .gru import GRU
    return GRU(spec["hidden"], spec["seed"])


def name(spec):
    if spec["model"] == "ngram":
        return f"ngram-{spec['order']}"
    return f"gru-{spec['hidden']}-s{spec['seed']}"


__all__ = ["CHANCE", "NGram", "make", "name"]
