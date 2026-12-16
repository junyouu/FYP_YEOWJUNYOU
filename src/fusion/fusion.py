"""Weighted decision fusion [F] (report Section 3):  Final = w1 * P + w2 * E,  w1 + w2 = 1.

P  = content classifier's probability that the claim is real, in [0, 1].
E  = credibility-weighted NLI evidence score, rescaled to [0, 1]:
       raw = sum(s_i * C_i * sim_i) / sum(C_i * sim_i)      s_i = P(entail) - P(contradict)
       E   = (raw + 1) / 2
     so evidence from credible, closely matching sources counts most (the report's N x C term).

For an article, several claims are checked; their evidence is combined by
article_evidence_score() (pool / mean / min) before fusion.

Fallbacks:
- no relevant evidence      -> Final = P, and the verdict needs a very confident classifier
- no classifier (language)  -> Final = E
- neither                   -> Uncertain
"""
from dataclasses import dataclass, field

from src.config import (CLAIM_AGGREGATION, EVIDENCE_MIN_SIMILARITY, FALSE_THRESHOLD, FUSION_W1, FUSION_W2,
                        NO_EVIDENCE_MARGIN, SIMILARITY_POWER, TRUE_THRESHOLD)

TRUE, FALSE, UNCERTAIN = "True", "False", "Uncertain"


@dataclass
class EvidenceSignal:
    support: float        # s_i  in [-1, 1]
    credibility: float    # C_i  in [0, 1]
    similarity: float     # sim_i in [0, 1]


@dataclass
class FusionResult:
    verdict: str
    final_score: float
    confidence: float
    p_real: float | None
    evidence_score: float | None      # E in [0, 1]
    evidence_raw: float | None        # in [-1, 1]
    w1: float
    w2: float
    n_evidence: int
    notes: list = field(default_factory=list)


AGGREGATIONS = ("pool", "mean", "min")


def evidence_score(signals: list[EvidenceSignal], min_similarity: float = EVIDENCE_MIN_SIMILARITY,
                   similarity_power: float = SIMILARITY_POWER) -> float | None:
    """Raw credibility- and similarity-weighted support in [-1, 1]; None if nothing usable.

    Passages below min_similarity are ignored. similarity_power > 1 makes closely matching passages count
    much more than loosely related ones (an NLI model often calls a related but different fact a
    "contradiction", and such passages usually match the claim less closely)."""
    signals = [s for s in signals if s.similarity >= min_similarity]
    weights = [max(s.credibility, 0) * max(s.similarity, 0) ** similarity_power for s in signals]
    total = sum(weights)
    if not signals or total == 0:
        return None
    return sum(s.support * w for s, w in zip(signals, weights)) / total


def _as_groups(signals) -> list[list[EvidenceSignal]]:
    """Accept one flat list (one claim) or a list of per-claim lists."""
    if signals and all(isinstance(s, EvidenceSignal) for s in signals):
        return [list(signals)]
    return [list(g) for g in (signals or [])]


def article_evidence_score(claim_signals, aggregation: str = CLAIM_AGGREGATION,
                           min_similarity: float = EVIDENCE_MIN_SIMILARITY,
                           similarity_power: float = SIMILARITY_POWER) -> float | None:
    """Combine the evidence of several claims from one article into a raw score in [-1, 1].

    pool: every passage of every claim weighted together (claims with more evidence count more)
    mean: each claim's score counts equally
    min:  the most refuted claim decides (one false core claim makes the article false)
    Claims without usable evidence are ignored; None if no claim has any.
    """
    if aggregation not in AGGREGATIONS:
        raise ValueError(f"aggregation must be one of {AGGREGATIONS}")
    groups = _as_groups(claim_signals)
    kw = dict(min_similarity=min_similarity, similarity_power=similarity_power)
    if aggregation == "pool":
        return evidence_score([s for g in groups for s in g], **kw)
    per_claim = [x for x in (evidence_score(g, **kw) for g in groups) if x is not None]
    if not per_claim:
        return None
    return sum(per_claim) / len(per_claim) if aggregation == "mean" else min(per_claim)


def fuse(p_real: float | None, signals, w1: float = FUSION_W1, w2: float = FUSION_W2,
         true_threshold: float = TRUE_THRESHOLD, false_threshold: float = FALSE_THRESHOLD,
         no_evidence_margin: float = NO_EVIDENCE_MARGIN, aggregation: str = CLAIM_AGGREGATION,
         min_similarity: float = EVIDENCE_MIN_SIMILARITY, similarity_power: float = SIMILARITY_POWER) -> FusionResult:
    """signals: a list of EvidenceSignal (one claim) or a list of such lists (one per claim of an article)."""
    if abs(w1 + w2 - 1) > 1e-9 or min(w1, w2) < 0:
        raise ValueError("weights must be non-negative and sum to 1")
    if not false_threshold < 0.5 < true_threshold:
        raise ValueError("thresholds must satisfy false < 0.5 < true")
    if p_real is not None and not 0 <= p_real <= 1:
        raise ValueError("p_real must be in [0, 1]")

    groups = _as_groups(signals)
    signals = [s for g in groups for s in g]
    raw = article_evidence_score(groups, aggregation, min_similarity, similarity_power)
    e = None if raw is None else (raw + 1) / 2
    notes = []

    if p_real is None and e is None:
        return FusionResult(UNCERTAIN, 0.5, 0.0, None, None, None, 0.0, 0.0, 0,
                            ["no classifier for this language and no relevant evidence"])
    if e is None:
        final, used_w1, used_w2 = p_real, 1.0, 0.0
        notes.append("no relevant evidence: classifier only")
        if final >= no_evidence_margin:
            verdict = TRUE
        elif final <= 1 - no_evidence_margin:
            verdict = FALSE
        else:
            verdict = UNCERTAIN
        confidence = abs(final - 0.5) * 2 * 0.5          # halved: a single, article-trained signal
    else:
        if p_real is None:
            final, used_w1, used_w2 = e, 0.0, 1.0
            notes.append("no classifier for this language: evidence only")
        else:
            final, used_w1, used_w2 = w1 * p_real + w2 * e, w1, w2
            if (p_real - 0.5) * (e - 0.5) < 0:
                notes.append("classifier and evidence disagree")
        final = round(final, 9)                      # avoid 0.6499999... at an exact threshold
        verdict = TRUE if final >= true_threshold else FALSE if final <= false_threshold else UNCERTAIN
        confidence = abs(final - 0.5) * 2
    return FusionResult(verdict, round(final, 4), round(confidence, 4), p_real,
                        None if e is None else round(e, 4), None if raw is None else round(raw, 4),
                        used_w1, used_w2, len(signals), notes)
