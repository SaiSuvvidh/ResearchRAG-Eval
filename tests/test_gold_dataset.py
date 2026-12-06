from eval.make_gold import good, locate, windows


def test_windows_are_page_text_spans():
    text = " ".join(
        f"Sentence {index} explains retrieval methods and evidence." for index in range(20)
    )
    spans = windows(text, lo=100, hi=250)

    assert spans
    for start, end in spans:
        assert 100 <= end - start <= 250
        assert text[start:end].strip()


def test_evidence_locator_returns_exact_span():
    text = "A method uses the ﬁne-grained representations for retrieval."
    located = locate(
        text,
        "A method uses the fine-grained representations for retrieval.",
        0,
        len(text),
    )

    assert located is not None
    expected = 0, len(text) - 1
    assert located == expected


def test_passage_filter_rejects_reference_heavy_text():
    assert good("A method retrieves relevant passages using a learned encoder.")
    assert not good("References 2021 arXiv 2022 et al. Proceedings 2023")
