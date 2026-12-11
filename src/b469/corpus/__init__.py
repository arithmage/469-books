"""The Hellgate books, the control corpora and the cross-validation folds."""

from . import calculator
from .controls import BASE_CORPORA, CALC_CORPORA, CORPORA, DESCRIPTIONS, corpus
from .folds import N_FOLDS, folds
from .hellgate import hellgate, texts

__all__ = ["BASE_CORPORA", "CALC_CORPORA", "CORPORA", "calculator", "DESCRIPTIONS", "N_FOLDS", "corpus", "folds", "hellgate", "texts"]
