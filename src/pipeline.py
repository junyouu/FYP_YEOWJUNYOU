"""End-to-end article verification: connects all components.

    article -> language detection -> content classifier (EN or MS model, whole article)   -> P
            -> claim extraction (the most check-worthy sentences)
               for each claim: evidence retrieval -> semantic matching -> NLI  ┐
                                                  -> source credibility ───────┴-> claim evidence
            -> combine claims -> evidence E
            -> weighted fusion (Final = w1*P + w2*E) -> verdict + explanation

Scope: full-length online news articles (at least MIN_ARTICLE_WORDS words), the kind of
text the content classifiers were trained on.

Every component is passed in (or built lazily with its defaults), so each one can be
replaced by a stub in tests.

Versions (config.SYSTEM_VERSIONS; the default is config.SYSTEM_VERSION = "final"):
  v1     the original system: original classifiers, retrieval v1, XLM-R NLI, fusion tuned in notebook 09
  v2     the fallback: style-removed English and cleaned-corpus Malay classifiers, retrieval v2 (Malay evidence),
         NLI with fewer false contradictions, fusion re-tuned (notebooks 12 and 15; test 72.3%)
  v3     v2's components with a Malay classifier also trained on Sebenarnya.my hoaxes and official statements,
         fusion tuned on dev (notebook 16; test 74.0%, notebook 17). Final system 2026-12-08 to 2026-12-13.
  final  the final system (notebooks 24-27; test 75.7%): v3 with clause-level NLI, English claims also searched
         in Malay, the figure check (V2), fusion tuned on dev.
(Removed 2026-12-14, see archive/removed_versions_2026-12-14/: notebook 15's "final" candidate and the experiments
malay_hoax_clauses, malay_hoax_fulltext and malay_hoax_fulltext_wide.)

Command line:  python -m src.pipeline "Article text ..."     or     python -m src.pipeline --file article.txt
"""
import json
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass, field, replace

from src.claims.extractor import extract_claims, split_sentences
from src.classifier.predictor import ContentClassifier
from src.config import (CLAIMS_PER_ARTICLE, FALSE_THRESHOLD, MAX_ARTICLE_WORDS, MIN_ARTICLE_WORDS, NLI_VERSIONS,
                        SUPPORTED_LANGUAGES,
                        SYSTEM_VERSION, SYSTEM_VERSIONS)
from src.credibility.scorer import CredibilityScorer
from src.fusion.fusion import FALSE, UNCERTAIN, EvidenceSignal, evidence_score, fuse
from src.language.detector import detect_language
from src.matching.semantic import SemanticMatcher
from src.nli.figures import check as check_figures
from src.nli.verifier import NLIVerifier, factcheck_support, verify_readings, weighted_support
from src.retrieval.sources import rating_sign
from src.retrieval.fulltext import FullTextFetcher
from src.retrieval.retriever import EvidenceRetriever

UNSUPPORTED = "Unsupported language"
WORD = re.compile(r"[^\W_]+", re.UNICODE)
CJK = re.compile(r"[\u3040-\u30ff\u3400-\u4dbf\u4e00-\u9fff\uac00-\ud7af]")   # scripts written without spaces


@dataclass
class VerificationResult:
    article: str
    language: str
    language_confidence: float
    verdict: str
    final_score: float
    confidence: float
    classifier: dict | None = None
    claims: list = field(default_factory=list)       # each: text, position, score, query, evidence_raw, n_evidence
    evidence: list = field(default_factory=list)     # every matched passage, tagged with its claim
    fusion: dict = field(default_factory=dict)
    source_status: dict = field(default_factory=dict)
    explanation: str = ""
    timings_s: dict = field(default_factory=dict)
    figure_check: dict | None = None                 # versions with a figure check (final)

    def to_dict(self):
        return asdict(self)


def count_words(text: str) -> int:
    """Words in space-separated scripts; Chinese/Japanese/Korean characters count as about 2 per word."""
    return len(WORD.findall(CJK.sub(" ", text))) + len(CJK.findall(text)) // 2


class MisinformationPipeline:
    def __init__(self, detector=None, classifier=None, retriever=None, matcher=None, verifier=None,
                 scorer=None, fusion_params: dict | None = None, claims_per_article: int = CLAIMS_PER_ARTICLE,
                 min_words: int = MIN_ARTICLE_WORDS, max_words: int = MAX_ARTICLE_WORDS,
                 version: str = SYSTEM_VERSION, fulltext_fetcher=None):
        """version selects the default classifier, retrieval, NLI and fusion settings (v1, v2, v3 or final); components
        and fusion_params passed in explicitly take precedence."""
        if version not in SYSTEM_VERSIONS:
            raise ValueError(f"version must be one of {list(SYSTEM_VERSIONS)}")
        self.version, self.spec = version, SYSTEM_VERSIONS[version]
        self.nli_spec = NLI_VERSIONS[self.spec["nli"]]
        self.detector = detector or detect_language
        self._classifier, self._retriever, self._matcher = classifier, retriever, matcher
        self._verifier, self._scorer = verifier, scorer
        self._fulltext_fetcher = fulltext_fetcher
        self.fusion_params = dict(self.spec["fusion"]) if fusion_params is None else dict(fusion_params)
        self._false_threshold = self.fusion_params.get("false_threshold", FALSE_THRESHOLD)   # fuse()'s default
        fc = self.spec.get("figure_check")
        if fc and not (0 < fc["precision"] <= 1 and 0.5 * (1 - fc["precision"]) <= self._false_threshold):
            raise ValueError("figure check: precision must be in (0, 1], so that a conflict's score 0.5 x (1 - s) is "
                             "at or below the False threshold")
        self.claims_per_article = claims_per_article
        self.min_words, self.max_words = min_words, max_words

    # lazy defaults: heavy models are only loaded when first needed
    @property
    def classifier(self):
        self._classifier = self._classifier or ContentClassifier(version=self.spec["classifier"])
        return self._classifier

    @property
    def retriever(self):
        self._retriever = self._retriever or EvidenceRetriever(strategy=self.spec["retrieval"],
                                                               both_ways=self.spec.get("retrieval_both_ways", False))
        return self._retriever

    @property
    def matcher(self):
        self._matcher = self._matcher or SemanticMatcher()
        return self._matcher

    @property
    def verifier(self):
        self._verifier = self._verifier or NLIVerifier(self.nli_spec["model"], self.nli_spec["tokenizer"])
        return self._verifier

    @property
    def scorer(self):
        self._scorer = self._scorer or CredibilityScorer()
        return self._scorer

    def validate(self, article) -> str:
        """Normalise spaces inside lines (line breaks mark the headline and paragraphs) and check the length."""
        if not isinstance(article, str) or not article.strip():
            raise ValueError("article must be a non-empty string")
        lines = [" ".join(line.split()) for line in article.strip().splitlines()]
        article = "\n".join(line for line in lines if line)
        n = count_words(article)
        if n < self.min_words:
            raise ValueError(f"article has {n} words; the system verifies full news articles of at least "
                             f"{self.min_words} words")
        if n > self.max_words:
            raise ValueError(f"article has {n} words; the maximum is {self.max_words}")
        return article

    def verify(self, article: str) -> VerificationResult:
        article = self.validate(article)
        timings, t = {}, time.perf_counter()

        def lap(name):
            nonlocal t
            now = time.perf_counter()
            timings[name] = round(now - t, 3)
            t = now

        lang = self.detector(article)
        lap("language_detection")
        if lang.lang not in SUPPORTED_LANGUAGES:
            return VerificationResult(article, lang.lang, lang.confidence, UNSUPPORTED, 0.5, 0.0,
                                      explanation="The article is not in English or Malay, which are the "
                                                  "languages this system supports.", timings_s=timings)

        clf = self.classifier.predict(article, lang.lang)
        lap("classifier")

        claims = extract_claims(article, lang.lang, k=self.claims_per_article)
        lap("claim_extraction")

        # Retrieval is network-bound, so claims are searched in parallel; models then run one claim at a time.
        retrieved = []
        if claims:
            with ThreadPoolExecutor(max_workers=len(claims)) as pool:
                retrieved = list(pool.map(lambda c: self.retriever.retrieve(c.text, lang.lang), claims))
        lap("retrieval")

        claim_rows, all_evidence, claim_signals, source_status = [], [], [], {}
        matched = [self.matcher.rank(c.text, r.evidence) for c, r in zip(claims, retrieved)]
        lap("semantic_matching")

        # figure check against the pages of credible close matches (SYSTEM_VERSIONS[...]["figure_check"])
        figures = self._figure_check(article, matched, self.spec["figure_check"]) if self.spec.get("figure_check") else None
        if figures is not None:
            lap("figure_check")

        readings = self.nli_spec.get("main_clause") or self.nli_spec.get("both_directions")
        if readings:      # "clauses" NLI option (final): least neutral of up to three readings
            nli = [verify_readings(self.verifier, c.text, [m.passage for m in ms], lang.lang,
                                   self.nli_spec.get("main_clause", False), self.nli_spec.get("both_directions", False))
                   for c, ms in zip(claims, matched)]
        else:
            nli = [[(n, "claim", c.text) for n in self.verifier.verify(c.text, [m.passage for m in ms])]
                   for c, ms in zip(claims, matched)]
        lap("nli")
        for c, r, ms, ns in zip(claims, retrieved, matched, nli):
            signals, evidence = [], []
            for m, (n, reading, read_text) in zip(ms, ns):
                cred = self.scorer.score(m.evidence.domain or m.evidence.url)
                support = weighted_support(n, m.evidence.source, self.nli_spec["contradiction_weight"])
                if self.nli_spec.get("rating_aware") and m.evidence.source == "google_factcheck":
                    fc = factcheck_support(self.verifier, c.text, m.evidence.claim_reviewed, rating_sign(m.evidence.rating))
                    support = support if fc is None else fc
                signals.append(EvidenceSignal(support, cred.score, m.similarity))
                evidence.append({**m.evidence.to_dict(), "claim": c.text, "passage": m.passage,
                                 "similarity": m.similarity, "nli_label": n.label,
                                 "nli_scores": {"entailment": n.entailment, "neutral": n.neutral,
                                                "contradiction": n.contradiction},
                                 **({"nli_reading": reading, "nli_text": read_text} if readings else {}),
                                 "support": support, "credibility": cred.score,
                                 "credibility_category": cred.category, "credibility_reason": cred.reason})
            kw = {k: self.fusion_params[k] for k in ("min_similarity", "similarity_power") if k in self.fusion_params}
            raw = evidence_score(signals, **kw)
            claim_rows.append({"text": c.text, "position": c.position, "checkworthiness": c.score,
                               "reasons": c.reasons, "query": r.query, "translated": r.translated_claim,
                               "query_en": r.query_en, "query_ms": r.query_ms, "n_retrieved": len(r.evidence),
                               "n_evidence": len(evidence), "evidence_raw": None if raw is None else round(raw, 4)})
            claim_signals.append(signals)
            all_evidence.extend(evidence)
            for name, status in r.source_status.items():
                source_status.setdefault(name, []).append(status)
        source_status = {name: "; ".join(v) for name, v in source_status.items()}   # one entry per claim
        lap("credibility")

        fused = fuse(clf.p_real if clf else None, claim_signals, **self.fusion_params)
        fusion = asdict(fused)
        if figures and figures["conflicts"]:
            # Decision: a credible source states the same sentence with other figures, so the article is False.
            # Confidence: s = 1 - (1 - p)^k, p = the check's measured precision (targeted test, notebook 26), k = the
            # number of different sources that conflict (noisy-OR over independent sources); score = 0.5 x (1 - s),
            # so the confidence |score - 0.5| x 2 is s. __init__ checks p, so the score is always on the False side.
            p, k = self.spec["figure_check"]["precision"], len({c["domain"] for c in figures["conflicts"]})
            strength = round(1 - (1 - p) ** k, 4)
            score = round(0.5 * (1 - strength), 4)
            fusion["override"] = {"rule": "figure_check", "score_before": fused.final_score, "precision": p,
                                  "sources": k, "strength": strength, "score_after": score}
            fused = replace(fused, verdict=FALSE, final_score=score, confidence=round(abs(score - 0.5) * 2, 4),
                            notes=fused.notes + [f"figure check: {k} credible source(s) give different figures for "
                                                 f"{len(figures['conflicts'])} sentence(s), so False; confidence "
                                                 f"1 - (1 - {p:.2f})^{k} = {strength:.2f}; score 0.5 x (1 - "
                                                 f"{strength:.2f}) = {score:.2f} (was {fused.final_score:.2f})"])
            fusion.update(verdict=fused.verdict, final_score=fused.final_score, confidence=fused.confidence,
                          notes=fused.notes)
        lap("fusion")
        timings["total"] = round(sum(timings.values()), 3)

        return VerificationResult(
            article=article, language=lang.lang, language_confidence=lang.confidence, verdict=fused.verdict,
            final_score=fused.final_score, confidence=fused.confidence,
            classifier=None if clf is None else {"p_real": clf.p_real, "label": clf.label, "top_terms": clf.top_terms},
            claims=claim_rows, evidence=all_evidence, fusion=fusion, source_status=source_status,
            explanation=explain(fused, clf, claim_rows, all_evidence, figures), timings_s=timings,
            figure_check=figures)

    def _figure_check(self, article: str, matched, spec: dict) -> dict:
        """Fetch the pages of the closest credible matches and compare the article's figures with them
        (src/nli/figures.py check())."""
        cands = [{"url": m.evidence.url, "similarity": m.similarity, "domain": m.evidence.domain,
                  "source": m.evidence.source, "title": m.evidence.title} for ms in matched for m in ms]
        if self._fulltext_fetcher is not None:            # injected (tests)
            fetcher = self._fulltext_fetcher
        else:
            ext = spec.get("page_extractor", "v1")
            self._figure_fetchers = getattr(self, "_figure_fetchers", {})
            fetcher = self._figure_fetchers.setdefault(ext, FullTextFetcher(extractor=ext))
        return check_figures(split_sentences(article), cands, fetcher.fetch, self.matcher.encode,
                             lambda d: self.scorer.score(d).score, spec)


def explain(fused, clf, claims: list[dict], evidence: list[dict], figures: dict | None = None) -> str:
    parts = []
    if figures and figures["conflicts"]:
        c = figures["conflicts"][0]
        parts.append(f"Figure check: {c['domain']} (credibility {c['credibility']:.2f}) carries the same sentence with "
                     f"different figures ({', '.join(c['source_numbers'])} instead of the article's "
                     f"{', '.join(c['article_numbers'])}), so the article is marked False.")
    if clf is not None:
        parts.append(f"The {'English' if clf.lang == 'en' else 'Malay'} language model rates the article's wording "
                     f"{clf.p_real:.2f} likely to be real news.")
    if not claims:
        parts.append("No sentence was suitable for fact-checking, so no evidence was searched.")
    elif not evidence:
        parts.append(f"{len(claims)} key claim(s) were checked, but no closely matching evidence was found "
                     f"({sum(c['n_retrieved'] for c in claims)} items retrieved).")
    else:
        by_label = {k: sum(e["nli_label"] == k for e in evidence) for k in ("entailment", "contradiction", "neutral")}
        parts.append(f"{len(claims)} key claim(s) were checked against {len(evidence)} relevant evidence passages: "
                     f"{by_label['entailment']} support, {by_label['contradiction']} contradict and "
                     f"{by_label['neutral']} are neutral.")
        strongest = max(evidence, key=lambda e: abs(e["support"]) * e["credibility"] * e["similarity"])
        if strongest["nli_label"] != "neutral":
            verb = "supports" if strongest["support"] > 0 else "contradicts"
            parts.append(f"Strongest evidence: {strongest['domain'] or strongest['source']} "
                         f"(credibility {strongest['credibility']:.2f}) {verb} the claim \"{strongest['claim'][:120]}\": "
                         f"\"{strongest['passage'][:160]}\"")
        low = [e for e in evidence if e["credibility_category"] == "low_credibility"]
        if low:
            parts.append(f"{len(low)} source(s) are listed as low-credibility and count for little.")
    if figures and not figures["conflicts"] and figures["matches"]:
        doms = sorted({m["domain"] for m in figures["matches"]})
        parts.append(f"Figure check: {len(figures['matches'])} sentence(s) with figures match {', '.join(doms)}.")
    if fused.notes:
        parts.append("Note: " + "; ".join(fused.notes) + ".")
    if fused.verdict == UNCERTAIN:
        parts.append("The signals are not strong enough for a True/False verdict; please check the evidence.")
    return " ".join(parts)


if __name__ == "__main__":
    if len(sys.argv) > 2 and sys.argv[1] == "--file":
        text = open(sys.argv[2], encoding="utf-8").read()
    else:
        text = " ".join(sys.argv[1:])
    if not text:
        sys.exit('usage: python -m src.pipeline "article text"   or   python -m src.pipeline --file article.txt')
    print(json.dumps(MisinformationPipeline().verify(text).to_dict(), indent=2, ensure_ascii=False))
