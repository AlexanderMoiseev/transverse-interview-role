from speech_service.metrics.wer import normalize_wer_text, score_wer


def test_log_normalization_lowercase_and_punctuation_strip():
    assert normalize_wer_text("Hello, WORLD!") == "hello world"


def test_wer_perfect_match():
    result = score_wer("Hello, world!", "hello world")
    assert result["wer"] == 0.0
