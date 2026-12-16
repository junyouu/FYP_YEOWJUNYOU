"""Unit tests: semantic evidence matching [C] (src/matching/semantic.py) with a stub encoder."""
import numpy as np
import pytest

from src.matching.semantic import SemanticMatcher, split_passages


def test_split_passages_groups_sentences_up_to_limit():
    """Three sentences with a 6-word limit. Expected: two passages."""
    text = "One two three. Four five six. Seven eight nine ten."
    assert split_passages(text, max_words=6) == ["One two three. Four five six.", "Seven eight nine ten."]


def test_split_passages_cuts_overlong_sentence_and_handles_empty():
    """A 100-word sentence with a 10-word limit, empty text and None. Expected: one 10-word passage; empty lists."""
    assert split_passages("w " * 100, max_words=10) == ["w " * 9 + "w"]
    assert split_passages("") == [] and split_passages(None) == []


def test_encode_returns_unit_vectors(stub_encoder):
    """Embeddings. Expected: unit length for text, zero vector for empty text."""
    emb = SemanticMatcher(encoder=stub_encoder).encode(["hello world", "another text here", ""])
    norms = np.linalg.norm(emb, axis=1)
    assert np.allclose(norms[:2], 1) and norms[2] == 0          # empty text stays a zero vector


def test_rank_orders_by_similarity_and_applies_threshold(stub_encoder, make_evidence):
    """One irrelevant and two relevant passages, threshold 0.3. Expected: irrelevant one dropped, rest sorted by similarity."""
    ev = [make_evidence("Cats are popular pets", url="u1"),
          make_evidence("Eiffel Tower is in Paris France", url="u2"),
          make_evidence("Eiffel Tower Paris", url="u3")]
    m = SemanticMatcher(encoder=stub_encoder).rank("Eiffel Tower is in Paris", ev, top_k=5, min_similarity=0.3)
    assert [x.evidence.url for x in m] == ["u2", "u3"]          # irrelevant cat passage filtered out
    assert m[0].similarity >= m[1].similarity


def test_rank_keeps_best_passage_per_evidence_and_top_k(stub_encoder, make_evidence):
    """Seven evidence items, top_k = 3. Expected: 3 passages from 3 different items."""
    long_doc = make_evidence("Unrelated heading", "Bananas grow in warm places. The Eiffel Tower is in Paris.", url="u1")
    others = [make_evidence(f"Eiffel Tower Paris fact {i}", url=f"o{i}") for i in range(6)]
    m = SemanticMatcher(encoder=stub_encoder).rank("The Eiffel Tower is in Paris", [long_doc] + others,
                                                   top_k=3, min_similarity=0.0)
    assert len(m) == 3
    assert len({x.evidence.url for x in m}) == 3                 # one passage per evidence item


def test_rank_with_no_evidence(stub_encoder):
    """No evidence. Expected: empty list."""
    assert SemanticMatcher(encoder=stub_encoder).rank("claim", []) == []


@pytest.mark.slow
def test_real_multilingual_model_matches_across_languages():
    """Real multilingual model on an EN/MS paraphrase and an unrelated MS sentence. Expected: paraphrase > 0.6 > unrelated."""
    m = SemanticMatcher()
    same = m.similarity("The government raised fuel prices", "Kerajaan menaikkan harga minyak")
    unrelated = m.similarity("The government raised fuel prices", "Kucing itu tidur di atas sofa")
    assert same > 0.6 > unrelated
