"""The Hellgate books, the control corpora and the cross-validation folds."""

from .controls import CORPORA, DESCRIPTIONS, corpus
from .folds import N_FOLDS, folds
from .hellgate import hellgate, texts

__all__ = ["CORPORA", "DESCRIPTIONS", "N_FOLDS", "corpus", "folds", "hellgate", "texts"]
