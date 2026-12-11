import pytest

from b469.corpus import calculator, texts
from b469.stages import search


def test_blocks_count_each_repeated_stretch_once():
    stretches = search.stretches()
    blocks = search.blocks()
    assert len(blocks) < len(stretches)
    assert all(len(b) >= search.BLOCK for b in blocks)
    grams = [{b[i:i + search.BLOCK] for i in range(len(b) - search.BLOCK + 1)} for b in blocks]
    for i in range(len(grams)):
        for j in range(i + 1, len(grams)):
            assert not grams[i] & grams[j]


def test_stretches_hold_only_uncovered_digits():
    books = texts()
    pool = calculator.numbers()
    for b, start, digits in search.stretches(min_len=1):
        assert books[b][start:start + len(digits)] == digits
        assert not any(calculator.covered(digits, pool))


def test_nearest_counts_changed_digits():
    assert search.nearest("xx0123456789", ["0123456780"]) == (1, "0123456789", "0123456780")


def test_keypad_neighbours():
    assert ("5", "8") in search.NEIGHBOURS and ("0", "1") in search.NEIGHBOURS
    assert ("1", "9") not in search.NEIGHBOURS and ("5", "5") not in search.NEIGHBOURS


def test_chains_reproduce_the_four_numbers():
    pytest.importorskip("mpmath")
    shown = dict(search.chains(1, 4, "deg", 33))
    path = ()
    for key, number in zip(calculator.RECIPE, calculator.numbers()):
        path += (key,)
        assert shown[path] == number


def test_a_number_finds_nothing_already_covered():
    finder = search.Finder()
    for number in calculator.numbers():
        assert finder.score(number)[0] == 0
