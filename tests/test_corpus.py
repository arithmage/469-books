from b469 import corpus


def test_hellgate_has_70_books_of_digits():
    books = corpus.hellgate()
    assert len(books) == 70
    assert sum(len(b["text"]) for b in books) == 11263
    assert all(b["text"].isdigit() for b in books)


def test_controls_keep_book_lengths():
    lengths = [len(t) for t in corpus.texts()]
    for name in corpus.CORPORA:
        texts = corpus.corpus(name)
        assert len(texts) == 70
        assert all(t == "" or t.isdigit() for t in texts)
        if name not in ("dedup", "residual"):
            assert [len(t) for t in texts] == lengths, name


def test_shuffled_keeps_digit_counts():
    for real, shuffled in zip(corpus.texts(), corpus.corpus("shuffled")):
        assert sorted(real) == sorted(shuffled)


def test_dedup_only_removes_text():
    dedup = corpus.corpus("dedup")
    assert dedup[0] == corpus.texts()[0]
    assert sum(map(len, dedup)) < 11263


def test_folds_cover_every_book_once():
    folds = corpus.folds()
    assert len(folds) == corpus.N_FOLDS
    assert sorted(i for f in folds for i in f) == list(range(70))


def test_letters_as_digits_spells_out_umlauts():
    from b469.corpus.controls import letters_as_digits
    assert letters_as_digits("Abc, z!") == "12326"
    assert letters_as_digits("Grüße") == letters_as_digits("Gruesse")
    assert letters_as_digits("Café") == letters_as_digits("Cafe")


def test_english_and_german_differ():
    assert corpus.corpus("english") != corpus.corpus("german")
