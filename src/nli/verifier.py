"""NLI verification [D]: does the evidence entail, contradict, or say nothing about the claim?

Model: XLM-RoBERTa-Large fine-tuned on MNLI + XNLI (15 languages), so English and Malay
evidence can be compared with claims in either language.
Premise = evidence passage, hypothesis = claim.
Support score per passage: s = P(entailment) - P(contradiction), in [-1, 1].
"""
from dataclasses import dataclass
from typing import Callable

import numpy as np

from src.config import NLI_MODEL, NLI_TOKENIZER

LABELS = ("entailment", "neutral", "contradiction")


@dataclass
class NLIResult:
    label: str
    entailment: float
    neutral: float
    contradiction: float

    @property
    def support(self) -> float:
        return round(self.entailment - self.contradiction, 4)


class NLIVerifier:
    def __init__(self, model_name: str = NLI_MODEL, tokenizer_name: str = NLI_TOKENIZER, max_length: int = 256,
                 batch_size: int = 8, predictor: Callable[[list[str], list[str]], np.ndarray] | None = None):
        """predictor (for tests): returns an (n, 3) array of probabilities in LABELS order."""
        self.model_name, self.tokenizer_name = model_name, tokenizer_name
        self.max_length, self.batch_size = max_length, batch_size
        self._predictor = predictor
        self._tok = self._model = self._order = None

    def _load(self):
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        self._torch = torch
        self._tok = AutoTokenizer.from_pretrained(self.tokenizer_name)
        self._model = AutoModelForSequenceClassification.from_pretrained(self.model_name).eval()
        if self._model.dtype != torch.float32:
            # some checkpoints (mDeBERTa) are stored in float16, which is very slow on a CPU; XLM-R is float32
            self._model = self._model.float()
        # DeBERTa checkpoints pad the embedding table to a round size (250,102 tokens, 251,000 rows), so a
        # small surplus is allowed; a tokenizer larger than the table, or far smaller, is the wrong one.
        surplus = self._model.config.vocab_size - len(self._tok)
        if not 0 <= surplus <= 1024:
            raise ValueError(f"tokenizer {self.tokenizer_name} does not match model {self.model_name}")
        id2label = {int(i): l.lower() for i, l in self._model.config.id2label.items()}
        label2id = {l: i for i, l in id2label.items()}
        missing = [l for l in LABELS if l not in label2id]
        if missing:
            raise ValueError(f"NLI model labels {id2label} do not include {missing}")
        self._order = [label2id[l] for l in LABELS]          # read from config, never assumed

    def _predict(self, premises: list[str], hypotheses: list[str]) -> np.ndarray:
        if self._predictor is not None:
            return np.asarray(self._predictor(premises, hypotheses), dtype=float)
        if self._model is None:
            self._load()
        out = []
        with self._torch.no_grad():
            for i in range(0, len(premises), self.batch_size):
                enc = self._tok(premises[i:i + self.batch_size], hypotheses[i:i + self.batch_size],
                                truncation="only_first", max_length=self.max_length,
                                padding=True, return_tensors="pt")
                probs = self._model(**enc).logits.softmax(-1).numpy()
                out.append(probs[:, self._order])
        return np.vstack(out)

    def verify(self, claim: str, premises: list[str]) -> list[NLIResult]:
        if not premises:
            return []
        probs = self._predict(list(premises), [claim] * len(premises))
        return [NLIResult(LABELS[int(np.argmax(p))], *(round(float(x), 4) for x in p)) for p in probs]

    def verify_reversed(self, claim: str, passages: list[str]) -> list[NLIResult]:
        """The other direction: premise = claim, hypothesis = passage (does the claim imply the passage?)."""
        if not passages:
            return []
        probs = self._predict([claim] * len(passages), list(passages))
        return [NLIResult(LABELS[int(np.argmax(p))], *(round(float(x), 4) for x in p)) for p in probs]


# How a passage was read (NLI_VERSIONS["clauses"]); "claim" is the only reading of the other NLI versions.
READINGS = {"claim": "passage → claim", "main_clause": "passage → main clause of the claim",
            "reversed": "claim → passage"}
READING_TIE = 0.05


def verify_readings(verifier: NLIVerifier, claim: str, premises: list[str], lang: str, use_main_clause: bool = True,
                    both_directions: bool = True) -> list[tuple[NLIResult, str, str]]:
    """Experimental NLI option (NLI_VERSIONS["clauses"]): read each passage up to three ways and keep the least
    neutral reading, so "neutral" is used only when no reading takes a side.
      claim        passage → the whole claim (the other versions' only reading)
      main_clause  passage → the claim's main clause (src/nli/clauses.py), when it differs from the claim
      reversed     the claim → passage: a short headline is often implied by a longer claim
    Returns (result, reading, hypothesis or premise text used) per passage. Near ties (neutral within
    READING_TIE of the least neutral) keep the earlier, simpler reading, which is easier to explain."""
    from src.nli.clauses import main_clause
    if not premises:
        return []
    options = [("claim", claim, verifier.verify(claim, premises))]
    if use_main_clause:
        mc = main_clause(claim, lang)
        if mc != claim:
            options.append(("main_clause", mc, verifier.verify(mc, premises)))
    if both_directions:
        options.append(("reversed", claim, verifier.verify_reversed(claim, premises)))
    out = []
    for i in range(len(premises)):
        least = min(o[2][i].neutral for o in options)
        name, text, results = next(o for o in options if o[2][i].neutral <= least + READING_TIE)
        out.append((results[i], name, text))
    return out


# Sources whose job is to check claims: their contradictions are deliberate verdicts on the claim.
FACT_CHECK_SOURCES = ("sebenarnya", "google_factcheck")


def weighted_support(result: NLIResult, source: str, contradiction_weight: float = 1.0) -> float:
    """Support with contradictions from general sources (news, Wikipedia) down-weighted (NLI v2).

    A news headline or encyclopedia passage about a related but different event (another year, another
    office holder) is often labelled "contradiction" although it does not refute the claim. Fact-check
    sources address the claim itself, so their contradictions keep full weight. contradiction_weight = 1
    gives the original support s = P(entail) - P(contradict)."""
    w = 1.0 if source in FACT_CHECK_SOURCES else contradiction_weight
    return round(result.entailment - w * result.contradiction, 4)


def factcheck_support(verifier: "NLIVerifier", claim: str, claim_reviewed: str, sign: int) -> float | None:
    """Rating-aware support for a ClaimReview (NLI v2): is the fact-checked claim the same as ours, and how
    was it rated? support = sign(rating) * max(P(claim_reviewed entails claim), P(claim entails claim_reviewed)).
    Both directions are used because an article's claim usually carries extra detail (a date, who said it), so
    the short fact-checked claim rarely entails it, while the article's claim does entail the fact-checked one.

    The v1 path asks NLI whether "It is false that X" contradicts the claim; XLM-R often answers "neutral" to
    such negated templates even when X is the claim itself. Matching the claims first and then applying the
    fact-checkers' verdict is the approach used for previously fact-checked claims (Shaar et al., 2020).
    None when the rating has no direction or the reviewed claim is unknown (the passage NLI is used instead)."""
    if not sign or not claim_reviewed:
        return None
    forward = verifier.verify(claim, [claim_reviewed])[0].entailment       # premise: the fact-checked claim
    backward = verifier.verify(claim_reviewed, [claim])[0].entailment      # premise: the article's claim
    return round(sign * max(forward, backward), 4)
