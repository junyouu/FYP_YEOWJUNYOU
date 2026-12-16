"""Unit tests: English preprocessing (src/preprocessing/english.py, report 3.5.1.4-3.5.1.5)."""
from src.preprocessing import english


def test_clean_text_removes_html_urls_digits_and_punctuation():
    """Text with an HTML tag, a URL, digits and '!!'. Expected: 'breaking the senate voted at in'."""
    out = english.clean_text("Breaking: The <b>Senate</b> voted at http://x.com in 2024!!")
    assert out == "breaking the senate voted at in"


def test_clean_text_lowercases_and_collapses_whitespace():
    """Mixed case with newlines and tabs. Expected: 'hello world'."""
    assert english.clean_text("  Hello \n\n   WORLD\t ") == "hello world"


def test_clean_text_handles_non_string_input():
    """None and an integer. Expected: converted to text without crashing ('none', '')."""
    assert english.clean_text(None) == "none"
    assert english.clean_text(12345) == ""


def test_normalize_removes_stopwords_and_lemmatises():
    """'children are playing games'. Expected: stopword 'are' removed, plurals lemmatised -> 'child playing game'."""
    assert english.normalize_text("children are playing games") == "child playing game"


def test_preprocess_is_clean_then_normalize():
    """Full preprocessing of a raw sentence. Expected: same as clean_text then normalize_text -> 'senator running washington'."""
    raw = "The Senators were running to <i>Washington</i>!"
    assert english.preprocess(raw) == english.normalize_text(english.clean_text(raw))
    assert english.preprocess(raw) == "senator running washington"


def test_preprocess_empty_and_stopword_only_text():
    """Empty text and stopwords only. Expected: empty string."""
    assert english.preprocess("") == ""
    assert english.preprocess("the and of is") == ""


def test_preprocess_is_deterministic():
    """Same sentence twice. Expected: identical output (training and inference see the same text)."""
    text = "Officials said the vaccines were tested on thousands of volunteers."
    assert english.preprocess(text) == english.preprocess(text)


# ---------------------------------------------------------------- style-removed model (v2, notebook 10)
import pytest  # noqa: E402

from src.preprocessing.english import preprocess, preprocess_styleless, remove_source_style  # noqa: E402


@pytest.mark.parametrize("raw, removed", [
    ("WASHINGTON (Reuters) - The Senate passed a bill.", "(Reuters)"),
    ("The Senate passed a bill. (Reporting by Jane Doe; Editing by John Roe)", "Reporting by"),
    ("He spoke on Monday. Featured image via Getty Images", "Featured image"),
    ("Watch this pic.twitter.com/x1y2z3 now", "pic.twitter.com"),
    ("Hillary caught again [VIDEO]", "[VIDEO]"),
    ("Story text. Follow Jane Doe on Twitter @jdoe", "Follow Jane Doe"),
])
def test_remove_source_style_strips_wire_and_blog_boilerplate(raw, removed):
    """Raw English text with one formatting marker (dateline, wire trailer, image credit, tweet link, blog tag,
    author trailer). Expected: the marker is gone and the sentence content stays."""
    out = remove_source_style(raw)
    assert removed not in out
    assert out and set(out.split()) <= set(raw.split())


def test_remove_source_style_keeps_cited_publishers():
    """An article that cites a publisher as a source of information. Expected: the citation is content and stays."""
    text = "The New York Times and Breitbart reported that the bill passed."
    assert remove_source_style(text) == text


def test_styleless_preprocessing_differs_only_by_the_removal():
    """preprocess_styleless on text with a dateline. Expected: equals preprocess(remove_source_style(text)), and
    the original preprocess() still keeps 'reuters' (the original model is unchanged)."""
    raw = "KUALA LUMPUR (Reuters) - Officials confirmed the new policy on Monday."
    assert preprocess_styleless(raw) == preprocess(remove_source_style(raw))
    assert "reuters" in preprocess(raw).split() and "reuters" not in preprocess_styleless(raw).split()
