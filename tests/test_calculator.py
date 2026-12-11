from decimal import Decimal

from b469 import corpus
from b469.corpus import calculator


def test_the_four_numbers_of_the_hypothesis():
    assert calculator.numbers() == (
        "174550649282175857651288952197278",
        "304648349434350816709042159561145",
        "109673405796366294015255177442012",
        "911800364672435345275601996847709",
    )


def test_keys_agree_with_known_values():
    assert calculator.screen(calculator.press("sin", Decimal(30))) == "5"
    assert calculator.screen(calculator.press("cos", Decimal(60))) == "5"
    assert calculator.screen(calculator.press("tan", Decimal(45))) == "1"
    assert calculator.screen(calculator.press("log", Decimal(1000))) == "3"
    assert calculator.press("dms", Decimal("1.5")) == Decimal("1.3")
    assert calculator.press("ln", Decimal(-1)) is None
    assert calculator.press("tan", Decimal(90)) is None


def test_covered_marks_pieces_of_the_minimum_length():
    assert calculator.covered("99123499", ["01234"], 4) == [False, False, True, True, True,
                                                            True, False, False]
    assert not any(calculator.covered("1239", ["01234"], 4))


def test_about_two_thirds_of_the_books_are_covered():
    texts = corpus.texts()
    share = sum(sum(calculator.covered(t, calculator.numbers())) for t in texts) / 11263
    assert 0.64 < share < 0.66


def test_residual_keeps_only_uncovered_digits():
    for real, rest in zip(corpus.texts(), corpus.corpus("residual")):
        mask = calculator.covered(real, calculator.numbers())
        assert rest == "".join(d for d, c in zip(real, mask) if not c)


def test_collage_keeps_lengths_and_uncovered_digits():
    pool = calculator.numbers()
    for real, fake in zip(corpus.texts(), corpus.corpus("collage")):
        assert len(fake) == len(real)
        for d, f, c in zip(real, fake, calculator.covered(real, pool)):
            if not c:
                assert d == f
