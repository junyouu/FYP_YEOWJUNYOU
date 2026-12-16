"""Semantic evidence matching [C]: keep only the evidence passages that talk about the claim.

Claim and passages are embedded with a multilingual sentence-transformer, so an English
claim can be matched with Malay evidence and vice versa. Passages are ranked by cosine
similarity; the best passage per evidence item is kept (source diversity), then the
top-k above a similarity threshold go to NLI.
"""
import re
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config import EMBEDDING_MODEL, MATCH_MIN_SIMILARITY, MATCH_TOP_K
from src.retrieval.base import Evidence

SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])")


def split_passages(text: str, max_words: int = 60) -> list[str]:
    """Split text into sentence groups of at most ``max_words`` words."""
    text = re.sub(r"\s+", " ", str(text or "")).strip()
    if not text:
        return []
    passages, current = [], []
    for sent in SENTENCE_END.split(text):
        words = sent.split()
        if len(words) > max_words:                     # one very long sentence: cut it
            words = words[:max_words]
        if current and len(current) + len(words) > max_words:
            passages.append(" ".join(current))
            current = []
        current.extend(words)
    if current:
        passages.append(" ".join(current))
    return passages


@dataclass
class MatchedEvidence:
    evidence: Evidence
    passage: str
    similarity: float


class SemanticMatcher:
    def __init__(self, model_name: str = EMBEDDING_MODEL, encoder: Callable[[list[str]], np.ndarray] | None = None):
        self.model_name = model_name
        self._encoder = encoder
        self._model = None

    def encode(self, texts: list[str]) -> np.ndarray:
        if self._encoder is not None:
            emb = np.asarray(self._encoder(texts), dtype=float)
        else:
            if self._model is None:
                from sentence_transformers import SentenceTransformer
                self._model = SentenceTransformer(self.model_name, device="cpu")
            emb = self._model.encode(texts, batch_size=32, convert_to_numpy=True, show_progress_bar=False)
        norms = np.linalg.norm(emb, axis=1, keepdims=True)
        return emb / np.where(norms == 0, 1, norms)

    def similarity(self, a: str, b: str) -> float:
        e = self.encode([a, b])
        return float(e[0] @ e[1])

    def rank(self, claim: str, evidence: list[Evidence], top_k: int = MATCH_TOP_K,
             min_similarity: float = MATCH_MIN_SIMILARITY) -> list[MatchedEvidence]:
        passages, owners = [], []
        for i, ev in enumerate(evidence):
            for p in split_passages(ev.text()):
                passages.append(p)
                owners.append(i)
        if not passages:
            return []
        emb = self.encode([claim] + passages)
        sims = emb[1:] @ emb[0]

        best = {}                                     # evidence index -> (similarity, passage)
        for sim, owner, passage in zip(sims, owners, passages):
            if owner not in best or sim > best[owner][0]:
                best[owner] = (float(sim), passage)
        ranked = sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)
        return [MatchedEvidence(evidence[i], passage, round(sim, 4))
                for i, (sim, passage) in ranked if sim >= min_similarity][:top_k]
