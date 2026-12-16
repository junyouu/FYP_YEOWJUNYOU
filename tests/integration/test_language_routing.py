"""Integration: language detection -> content classifier routing (real detector, real EN/MS models)."""
import pandas as pd
import pytest

from src.classifier.predictor import ContentClassifier
from src.config import ROOT
from src.language.detector import detect_language

pytestmark = pytest.mark.slow

ID_ARTICLE = ("Pemerintah Indonesia mengumumkan bahwa harga bahan bakar minyak akan naik mulai pekan depan karena "
              "subsidi terus membengkak. Menteri Keuangan mengatakan kenaikan itu bisa menghemat uang negara hingga "
              "puluhan triliun rupiah. Pemerintah provinsi dan kabupaten diminta menyiapkan bantuan untuk warga miskin "
              "yang terdampak, sementara polisi akan menjaga stasiun pengisian bahan bakar di seluruh daerah.")
ZH_ARTICLE = ("政府今天宣布，从下个月开始燃油价格将上涨百分之十。财政部长表示，由于国际油价持续上涨，政府必须减少补贴。"
              "他说，低收入家庭将获得现金援助，以减轻生活成本的压力。反对党批评这一决定，认为它会加重人民的负担。" * 2)


@pytest.fixture(scope="module")
def classifier():
    return ContentClassifier()


@pytest.fixture(scope="module")
def e2e():
    df = pd.read_csv(ROOT / "data" / "eval" / "evaluation_articles.csv").fillna({"title": ""}).set_index("id")
    return lambda i: f"{df.at[i, 'title']}\n{df.at[i, 'text']}".strip()


@pytest.mark.parametrize("article_id, lang", [("en-news-14", "en"), ("pf-fake-56", "en"),
                                              ("ms-news-14", "ms"), ("ms-hoax-04", "ms")])
def test_article_routed_to_model_of_detected_language(classifier, e2e, record, article_id, lang):
    """Real detector + real classifiers on English and Malay test-set articles.
    Expected: detected language matches, that language's classifier gives P in [0, 1], and its preprocessing ran."""
    text = e2e(article_id)
    detected = detect_language(text)
    assert detected.lang == lang
    result = classifier.predict(text, detected.lang)
    assert result is not None and result.lang == lang
    assert 0.0 <= result.p_real <= 1.0
    assert result.processed_text
    record(article=article_id, detected=detected.lang, method=detected.method, p_real=result.p_real)


@pytest.mark.parametrize("text, name", [(ID_ARTICLE, "Indonesian article"), (ZH_ARTICLE, "Chinese article")])
def test_unsupported_language_article_gets_no_classifier(classifier, record, text, name):
    """Indonesian and Chinese news articles.
    Expected: detected as 'other' (Malay-relatives check / script check), so no classifier is used."""
    detected = detect_language(text)
    assert detected.lang == "other"
    assert classifier.predict(text, detected.lang) is None
    record(article=name, detected=detected.lang, method=detected.method, p_real=None)


def test_both_language_models_are_available(classifier):
    """Saved model files. Expected: English and Malay classifiers available."""
    assert set(classifier.available_languages()) == {"en", "ms"}


def test_each_language_uses_its_own_preprocessing(classifier):
    """English and Malay sentence. Expected: WordNet lemmatisation for English, Sastrawi stemming for Malay."""
    en = classifier.predict("The children were playing games", "en")
    ms = classifier.predict("Kerajaan menaikkan harga minyak", "ms")
    assert en.processed_text == "child playing game"
    assert ms.processed_text == "raja naik harga minyak"
