from b469.corpus import texts
from b469.stages import assembly


def test_tokens_rebuild_every_book():
    for t in texts():
        assert assembly.detokenize(assembly.tokens(t)) == t


def test_tokens_take_the_longest_calculator_piece():
    assert assembly.tokens("009118003646") == ["raw 00", "ln 0 10"]


def test_bigram_beats_unigram_on_a_fixed_order():
    streams = [["a", "b", "c", "d"] * 5 for _ in range(10)]
    uni = assembly.TokenModel(1).fit(streams).bits(streams)
    bi = assembly.TokenModel(2).fit(streams).bits(streams)
    assert bi[0] < uni[0] and bi[1] == uni[1]


def test_spearman():
    assert assembly.spearman([1, 2, 3], [10, 20, 30]) == 1
    assert assembly.spearman([1, 2, 3], [3, 2, 1]) == -1
