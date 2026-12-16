"""Unit tests: claim extraction from full-length articles (src/claims/extractor.py)."""
from src.claims.extractor import extract_claims, split_sentences, strip_dateline

EN_ARTICLE = """Bank Negara keeps overnight policy rate at 3.00 per cent
KUALA LUMPUR: Bank Negara Malaysia kept the overnight policy rate unchanged at 3.00 per cent on Thursday. \
The central bank said the current stance remains supportive of the economy. Mr. Lee, an economist at U.S. \
bank Citi, said he expects no change this year. Do you think rates will fall? I believe the ringgit will \
strengthen. Malaysia's economy grew 5.1 per cent in 2024, according to the Department of Statistics."""

MS_ARTICLE = """Kerajaan umum cuti umum tambahan pada 15 Mac
PUTRAJAYA: Kerajaan mengumumkan cuti umum tambahan pada 15 Mac sempena kemenangan pasukan badminton negara. \
Perdana Menteri Datuk Seri Anwar Ibrahim berkata keputusan itu dibuat dalam mesyuarat Kabinet semalam. \
Saya rasa ini langkah yang baik. Adakah anda setuju dengan keputusan ini?"""


def test_line_break_ends_a_headline_sentence():
    """Headline on its own line without a full stop.
    Expected: the headline is a separate sentence from the first body sentence."""
    sents = split_sentences(EN_ARTICLE)
    assert sents[0] == "Bank Negara keeps overnight policy rate at 3.00 per cent"
    assert sents[1].startswith("KUALA LUMPUR: Bank Negara Malaysia kept")


def test_abbreviations_and_decimals_do_not_split_sentences():
    """'Mr. Lee', 'U.S. bank' and '3.00' inside sentences.
    Expected: none of them starts a new sentence (7 sentences in total)."""
    sents = split_sentences(EN_ARTICLE)
    assert "Mr. Lee, an economist at U.S. bank Citi, said he expects no change this year." in sents
    assert len(sents) == 7


def test_dateline_removed_but_normal_colons_kept():
    """Datelines 'KUALA LUMPUR:', 'WASHINGTON (Reuters) -', 'PUTRAJAYA, 3 Mac --' and a normal colon.
    Expected: datelines stripped from the start; a colon inside a sentence is kept."""
    assert strip_dateline("KUALA LUMPUR: Bank Negara kept rates.") == "Bank Negara kept rates."
    assert strip_dateline("WASHINGTON (Reuters) - The Senate passed it.") == "The Senate passed it."
    assert strip_dateline("PUTRAJAYA, 3 Mac -- Kerajaan umum.") == "Kerajaan umum."
    assert strip_dateline("The CEO said: we grow.") == "The CEO said: we grow."


def test_english_claims_prefer_factual_sentences():
    """English article with a lead, statistics, a question and an opinion.
    Expected: the headline or lead (the main claim) ranks first; the question and the opinion are never chosen."""
    claims = extract_claims(EN_ARTICLE, "en", k=3)
    texts = [c.text for c in claims]
    assert claims[0].position <= 1 and "overnight policy rate" in texts[0]
    assert not any(t.endswith("?") for t in texts)
    assert not any(t.startswith("I believe") for t in texts)
    assert any("5.1 per cent" in t for t in texts)


def test_malay_claims_use_malay_cues():
    """Malay article with a lead, a statement by the PM, an opinion ('Saya rasa') and a question.
    Expected: the headline or lead and the PM's statement are chosen; the opinion and the question are not."""
    claims = extract_claims(MS_ARTICLE, "ms", k=3)
    texts = [c.text for c in claims]
    assert claims[0].position <= 1 and "cuti umum tambahan" in texts[0]
    assert any(t.startswith("Perdana Menteri") for t in texts)
    assert not any(t.startswith("Saya rasa") or t.endswith("?") for t in texts)


def test_near_duplicate_headline_and_lead_not_both_chosen():
    """Headline that repeats the lead sentence.
    Expected: only one of the two is chosen, so the claims cover different facts."""
    texts = [c.text for c in extract_claims(EN_ARTICLE, "en", k=3)]
    assert sum("overnight policy rate" in t for t in texts) == 1


def test_k_limits_the_number_of_claims_and_order_is_by_score():
    """k = 1 and k = 2. Expected: at most k claims, sorted by check-worthiness score (highest first)."""
    assert len(extract_claims(EN_ARTICLE, "en", k=1)) == 1
    two = extract_claims(EN_ARTICLE, "en", k=2)
    assert len(two) == 2 and two[0].score >= two[1].score


def test_too_short_or_too_long_sentences_skipped():
    """A 3-word sentence and a 60-word sentence. Expected: neither becomes a claim."""
    long_sentence = "The minister said " + " ".join(["officials"] * 57) + " in 2024."
    article = f"Prices rose sharply.\n{long_sentence}"
    assert extract_claims(article, "en", k=3) == []


def test_empty_article_gives_no_claims():
    """Empty and whitespace-only text. Expected: no sentences and no claims (no crash)."""
    assert split_sentences("   ") == []
    assert extract_claims("", "en") == []


def test_claims_record_position_and_reasons():
    """Every claim records where it was in the article and why it scored.
    Expected: position is an index into the sentence list; reasons is non-empty."""
    sents = split_sentences(EN_ARTICLE)
    for c in extract_claims(EN_ARTICLE, "en", k=3):
        assert 0 <= c.position < len(sents) and c.reasons


def test_attributed_claims_count_as_checkable():
    """Hoax-style article whose body sentences pass on claims ('mendakwa', 'didakwa', 'dikatakan').
    Expected: three claims are found, not only the headline/lead, and the reason includes the claim verb."""
    article = ("Hujan asid akan turun esok, orang ramai diminta duduk di rumah\n"
               "Orang ramai di Lembah Klang diminta tidak keluar rumah esok kerana hujan asid akan turun akibat jerebu. "
               "Mesej itu mendakwa hujan tersebut boleh menyebabkan kulit melecur dan rambut gugur. "
               "Bahan kimia itu dikatakan berbahaya kepada kanak-kanak dan warga emas.")
    claims = extract_claims(article, "ms", k=3)
    assert len(claims) == 3
    assert any("mendakwa" in c.text and "reporting/factual verb" in c.reasons for c in claims)
