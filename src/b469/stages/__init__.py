"""The stages of the project. Each step of stages 1 and 2 returns the PR it makes."""

from . import assembly, calculator, experiments, reading, search
from .. import corpus, library


def next_step():
    """Do the next step of the project; return its PR as a dict, or None when all are done."""
    if len(library.books_read()) < len(corpus.hellgate()):
        return reading.step()
    return experiments.step()


__all__ = ["assembly", "calculator", "experiments", "next_step", "reading", "search"]
