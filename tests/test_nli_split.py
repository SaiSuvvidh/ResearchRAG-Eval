"""Sentence and citation association is the basis of citation verification metrics."""

from rag.verification import nli
from rag.verification.nli import split_sentences


def test_split_sentences():
    output = split_sentences(
        "Recall rose to 0.5 on BEIR [1]. Two variants exist [2][3]. "
        "Third claim. [1]"
    )

    assert [citations for _, citations in output] == [[1], [2, 3], [1]]
    assert output[0][0] == "Recall rose to 0.5 on BEIR."


def test_verify_metrics_without_loading_model(monkeypatch):
    observed_pairs = []

    def fake_entail_probs(pairs):
        observed_pairs.extend(pairs)
        return [0.8]

    monkeypatch.setattr(nli, "entail_probs", fake_entail_probs)
    result = {
        "answer": "Supported claim [1]. Invalid source claim [9]. Uncited claim.",
        "no_answer": False,
        "sources": [{"n": 1, "text": "Premise supports the claim."}],
    }

    verified = nli.verify(result)

    assert verified["n_sentences"] == 3
    assert verified["n_cited"] == 1
    assert verified["n_supported"] == 1
    assert verified["citation_rate"] == 1 / 3
    assert verified["citation_accuracy"] == 1.0
    assert verified["grounded_rate"] == 1 / 3
    assert observed_pairs == [("Premise supports the claim.", "Supported claim.")]
    assert verified["sentences"][0]["best_evidence"]["text"] == (
        "Premise supports the claim."
    )


def test_premise_windows_include_adjacent_sentences_and_whole_source():
    source = "First evidence sentence. Second evidence sentence. Third sentence."

    windows = nli._premise_windows(source, 2)

    assert [window["text"] for window in windows] == [
        "First evidence sentence. Second evidence sentence.",
        "Second evidence sentence. Third sentence.",
        source,
    ]
    assert windows[0]["source_numbers"] == [2]
    assert source[windows[0]["start"]:windows[0]["end"]] == windows[0]["text"]
    assert windows[-1]["whole_source"] is True


def test_verify_uses_best_entailing_evidence_window(monkeypatch):
    observed_pairs = []

    def fake_entail_probs(pairs):
        observed_pairs.extend(pairs)
        return [0.2, 0.9, 0.4]

    monkeypatch.setattr(nli, "entail_probs", fake_entail_probs)
    result = {
        "answer": "The second claim is supported [1].",
        "no_answer": False,
        "sources": [
            {
                "n": 1,
                "text": "First unrelated sentence. The second claim is supported. "
                "Third unrelated sentence.",
            }
        ],
    }

    verified = nli.verify(result)

    assert len(observed_pairs) == 3
    assert verified["sentences"][0]["supported"] is True
    assert verified["sentences"][0]["best_evidence"]["text"] == (
        "The second claim is supported. Third unrelated sentence."
    )
