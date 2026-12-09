from fakenews.preprocess import clean_text


def test_removes_agency_dateline():
    text = "Senate passes bill. WASHINGTON (Reuters) - The Senate voted on Monday."
    cleaned = clean_text(text)
    assert "Reuters" not in cleaned
    assert cleaned == "Senate passes bill. The Senate voted on Monday."


def test_keeps_dateline_when_disabled():
    assert "(Reuters)" in clean_text("LONDON (Reuters) - Hello there", strip_leaks=False)


def test_removes_urls_and_extra_whitespace():
    cleaned = clean_text("See   https://example.com/x   and pic.twitter.com/abc  now")
    assert cleaned == "See and now"


def test_non_string_input_returns_empty():
    assert clean_text(None) == ""
