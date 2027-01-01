import numpy as np
import pytest
import torch
from fakes import VOCAB, make_detector
from inference import LSTM_TOKENS, LSTMModel, clean_text, encode, load_detector, to_result


def test_cleaning_lowers_case_and_joins_whitespace():
    assert clean_text("Hello\n\nWORLD \t again") == "hello world again"


def test_short_text_is_padded_at_the_end():
    assert encode("Hello world", VOCAB, max_len=5) == [2, 3, 0, 0, 0]


def test_long_text_is_cut():
    assert encode("hello " * 9, VOCAB, max_len=4) == [2, 2, 2, 2]
    assert len(encode("hello " * 1000, VOCAB)) == LSTM_TOKENS


def test_words_outside_the_vocabulary_become_unknown():
    assert encode("hello there", VOCAB, max_len=3) == [2, 1, 0]


@pytest.mark.parametrize(
    ("probabilities", "expected"),
    [
        ([0.2, 0.8], {"label": "AI", "confidence": 0.8}),
        ([0.7, 0.3], {"label": "Human", "confidence": 0.7}),
        ([0.5, 0.5], {"label": "Human", "confidence": 0.5}),
    ],
)
def test_second_probability_is_ai(probabilities, expected):
    assert to_result(probabilities) == expected


def test_all_three_models_answer():
    detector = make_detector()
    results = detector.predict_all("Hello World")
    assert results["lr"] == {"label": "AI", "confidence": 0.8}
    assert results["bert"]["label"] == "Human"
    assert set(results) == {"lr", "lstm", "bert"}
    assert detector.tfidf.texts == ["hello world"]
    assert detector.tokenizer.options["max_length"] == 512


def test_probabilities_add_up_to_one():
    detector = make_detector()
    for probabilities in detector.models.values():
        rows = probabilities(["hello", "world"])
        assert rows.shape == (2, 2)
        np.testing.assert_allclose(rows.sum(axis=1), 1, atol=1e-6)


def test_explanation_is_a_page():
    assert "<html" in make_detector().explain("hello world hello", "lr")


def test_model_files_that_contain_code_are_refused(tmp_path):
    torch.save(LSTMModel(4, 4, 4), tmp_path / "vocab.pth")
    with pytest.raises(Exception, match="[Ww]eights.only"):
        load_detector(tmp_path)
