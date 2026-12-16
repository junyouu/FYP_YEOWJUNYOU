"""Figure check of the final system (2026-12-13; V2 2026-12-14).

NLI is weak at numbers (Naik et al. 2018; EQUATE, Ravichander et al. 2019; QuanTemp, Venktesh et al. 2024): "Over 30%
of US imports ... in 1900" and "Over 65% of US imports ... in 2026" are read as neutral or even as support, and an
article copied from a trusted outlet with its figures changed still came out True. When a credible source carries the
same story, the pipeline fetches its page (src/retrieval/fulltext.py) and this module looks for each of the article's
sentences with figures on that page:

* a page sentence that says the same thing once every figure is masked (sentence-encoder similarity of the masked
  sentences >= masked_similarity, and most words shared) is the same statement;
* if the two sentences have different figures (each has a figure the other lacks) it is a figure CONFLICT;
* if every figure of the article sentence is in the page sentence it is a figure MATCH.

To keep false alarms down, figures are compared as follows:

* scale words are applied, so "1.2 million", "RM1.2mil", "1.2 juta" and "1,200,000" are the same value;
* two values within `tolerance` (default 5%) of each other are the same (rounding: 49.7 vs 50);
* years and dates ("2026", "Nov 30", "30 November", "30/11/2026") are ignored when both sentences have other figures,
  and then compared exactly (a story's date often changes between versions of it).

The pipeline turns any conflict into a False verdict (src/pipeline.py); matches are reported only.

Options added 2026-12-14 (all off by default, so FIGURE_CHECK_PARAMS_V1 behaves exactly as before; switched on in
FIGURE_CHECK_PARAMS):
* multiset: figures are paired one to one, so a figure repeated on one side only counts ("Mass Rapid Transit 5
  (MRT3)" vs "Mass Rapid Transit 3 (MRT3)" is a conflict; as sets, the 3 of "MRT3" hid the change);
* split_glued: sentences glued together without a space ("Ahad.Suruhanjaya") are split before comparing;
* in check(): news_only (only news pages are read, not Wikipedia), syndication (a page republished by an aggregator
  counts with the credibility of the outlet it names as provider).
"""
import re
from dataclasses import asdict, dataclass

import numpy as np

SCALES = {"thousand": 1e3, "ribu": 1e3, "million": 1e6, "mil": 1e6, "mln": 1e6, "juta": 1e6,
          "billion": 1e9, "bil": 1e9, "bn": 1e9, "bilion": 1e9, "trillion": 1e12, "trilion": 1e12}
NUMBER = re.compile(r"(?<![\d.])(\d+(?:,\d{3})*(?:\.\d+)?)(?:\s?(" + "|".join(SCALES) + r")(?![^\W\d_]))?",
                    re.IGNORECASE)
_MONTHS = ("January|February|March|April|May|June|July|August|September|October|November|December|"
           "Jan|Feb|Mar|Apr|Jun|Jul|Aug|Sept|Sep|Oct|Nov|Dec|"
           "Januari|Februari|Mac|Mei|Julai|Ogos|Oktober|Disember")      # Malay; capitalised, so "may" is not a month
DATE = re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+(?:of\s+)?(?:{_MONTHS})\b\.?"
                  rf"|\b(?:{_MONTHS})\.?\s+\d{{1,2}}(?:st|nd|rd|th)?\b"
                  rf"|\b\d{{1,2}}[/.-]\d{{1,2}}[/.-]\d{{2,4}}\b")
CURRENCY = re.compile(r"(?:RM|USD|US\$|S\$|\$|€|£)\s?$")
WORDS = re.compile(r"[^\W\d_]+", re.UNICODE)
MASKED_SIMILARITY = 0.9
MIN_OVERLAP = 0.6
TOLERANCE = 0.05


@dataclass(frozen=True)
class Figure:
    text: str           # as written, e.g. "RM1.2 billion"
    value: float        # 1.2e9
    is_date: bool       # a year or part of a date


def figures(text: str) -> list[Figure]:
    """Figures in text, in order. A four-digit whole number from 1800 to 2100 counts as a year unless it is a
    percentage or an amount of money."""
    text = text or ""
    date_spans = [m.span() for m in DATE.finditer(text)]
    out = []
    for m in NUMBER.finditer(text):
        raw, scale = m.group(1), m.group(2)
        try:
            value = float(raw.replace(",", "")) * (SCALES[scale.lower()] if scale else 1.0)
        except ValueError:
            continue
        in_date = any(a <= m.start() < b for a, b in date_spans)
        year = (not scale and re.fullmatch(r"\d{4}", raw) is not None and 1800 <= value <= 2100
                and not text[m.end():m.end() + 9].lstrip().lower().startswith(("%", "per"))
                and not CURRENCY.search(text[max(0, m.start() - 4):m.start()]))
        out.append(Figure(m.group(0), value, in_date or year))
    return out


def numbers(text: str) -> list[float]:
    """Numeric values in text, in order ("1,200" -> 1200.0, "49.7%" -> 49.7, "1.2 million" -> 1200000.0)."""
    return [f.value for f in figures(text)]


def mask(text: str) -> str:
    return NUMBER.sub("#", text or "")


def word_overlap(a: str, b: str) -> float:
    """Jaccard overlap of the words (numbers ignored)."""
    wa, wb = set(WORDS.findall(a.lower())), set(WORDS.findall(b.lower()))
    return len(wa & wb) / len(wa | wb) if wa and wb else 0.0


def same_value(a: Figure, b: Figure, tolerance: float = TOLERANCE) -> bool:
    if a.is_date or b.is_date:
        return a.value == b.value
    return abs(a.value - b.value) <= tolerance * max(abs(a.value), abs(b.value))


def compared(a: list[Figure], b: list[Figure]) -> tuple[list[Figure], list[Figure]]:
    """The figures two sentences are compared on: years and dates are left out when both have other figures."""
    pa, pb = [f for f in a if not f.is_date], [f for f in b if not f.is_date]
    return (pa, pb) if pa and pb else (a, b)


def classify(a: list[Figure], b: list[Figure], tolerance: float = TOLERANCE, multiset: bool = False) -> str | None:
    """"conflict" if each side has a figure the other lacks, "match" if every figure of a is in b, else None.
    multiset: figures are paired one to one (a repeated figure must be repeated on the other side too)."""
    a, b = compared(a, b)
    if multiset:
        free, a_extra = list(b), []
        for x in a:
            j = next((j for j, y in enumerate(free) if same_value(x, y, tolerance)), None)
            if j is None:
                a_extra.append(x)
            else:
                free.pop(j)
        b_extra = free
    else:
        a_extra = [x for x in a if not any(same_value(x, y, tolerance) for y in b)]
        b_extra = [y for y in b if not any(same_value(x, y, tolerance) for x in a)]
    return "conflict" if a_extra and b_extra else "match" if not a_extra else None


GLUED = re.compile(r"(?<=[a-z]{2}[.!?])(?=[A-Z\"“‘])|(?<=[a-z]{2}[.!?][\"”’])(?=[A-Z\"“‘])")


def unglue(sentences: list[str]) -> list[str]:
    """Split sentences glued together without a space after the full stop ("Ahad.Suruhanjaya")."""
    return [x.strip() for s in sentences for x in GLUED.split(s) if x.strip()]


@dataclass
class FigureFinding:
    kind: str                     # "conflict" or "match"
    article_sentence: str
    article_numbers: list         # the figures compared, as written
    source_sentence: str
    source_numbers: list
    domain: str
    url: str
    credibility: float
    similarity: float             # of the number-masked sentences

    def to_dict(self):
        return asdict(self)


def compare(article_sentences: list[str], pages: list[tuple], encode, masked_similarity: float = MASKED_SIMILARITY,
            min_overlap: float = MIN_OVERLAP, tolerance: float = TOLERANCE, multiset: bool = False,
            split_glued: bool = False) -> list[FigureFinding]:
    """pages: (sentences, domain, url, credibility) per fetched page. encode: list[str] -> L2-normalised embeddings.
    Each article sentence with figures is compared with its closest same-statement page sentence (if any)."""
    if split_glued:
        article_sentences = unglue(article_sentences)
        pages = [(unglue(sents), dom, url, cred) for sents, dom, url, cred in pages]
    arts = [(s, figures(s)) for s in dict.fromkeys(article_sentences)]
    arts = [(s, f) for s, f in arts if f]
    cands = [(s, figures(s), dom, url, cred) for sents, dom, url, cred in pages for s in dict.fromkeys(sents)]
    cands = [c for c in cands if c[1]]
    if not arts or not cands:
        return []
    ea, ec = encode([mask(s) for s, _ in arts]), encode([mask(c[0]) for c in cands])
    sims = np.asarray(ea) @ np.asarray(ec).T
    out = []
    for i, (sent, figs) in enumerate(arts):
        for j in np.argsort(-sims[i]):
            if sims[i, j] < masked_similarity:
                break
            src, src_figs, dom, url, cred = cands[j]
            if word_overlap(sent, src) < min_overlap:
                continue
            kind = classify(figs, src_figs, tolerance, multiset)
            if kind:
                a, b = compared(figs, src_figs)
                out.append(FigureFinding(kind, sent, [f.text for f in a], src, [f.text for f in b], dom, url,
                                         round(float(cred), 3), round(float(sims[i, j]), 4)))
            break                              # only the closest same-statement sentence counts
    return out


NEWS_SOURCES = ("google_news",)


def check(article_sentences: list[str], candidates: list[dict], fetch, encode, credibility_of, params: dict) -> dict:
    """Stages 1-3 of the figure check (used by src/pipeline.py and scripts/evaluation/figure_check_rerun.py).

    candidates: matched evidence as dicts with url, similarity, domain, source, title. fetch(url) -> Page
    (src/retrieval/fulltext.py); credibility_of(domain or url) -> float. Stage 1 picks up to max_pages pages of
    candidates with similarity >= min_similarity and credibility >= min_credibility (news_only: Google News items
    only; syndication: an aggregator's item is fetched whatever its own credibility, and then counts with the
    credibility of the outlet it names as provider). Stages 2-3: compare()."""
    from concurrent.futures import ThreadPoolExecutor
    from src.retrieval.fulltext import AGGREGATORS
    from urllib.parse import urlsplit

    def aggregator(c):
        host = (c.get("domain") or urlsplit(c["url"]).netloc).lower()
        return any(host == a or host.endswith("." + a) for a in AGGREGATORS)

    best = {}                                    # url -> (similarity, candidate, credibility)
    for c in candidates:
        if not c.get("url") or c["similarity"] < params["min_similarity"]:
            continue
        if params.get("news_only") and c.get("source") not in NEWS_SOURCES:
            continue
        cred = credibility_of(c.get("domain") or c["url"])
        ok = cred >= params["min_credibility"] or (params.get("syndication") and aggregator(c))
        if ok and (c["url"] not in best or c["similarity"] > best[c["url"]][0]):
            best[c["url"]] = (c["similarity"], c, cred)
    top = sorted(best.items(), key=lambda kv: -kv[1][0])[:params["max_pages"]]
    pages = []
    if top:
        with ThreadPoolExecutor(max_workers=len(top)) as pool:
            pages = list(pool.map(fetch, [u for u, _ in top]))
    inputs, sources = [], []
    for (u, (sim, c, cred)), p in zip(top, pages):
        dom, via = c.get("domain") or c.get("source"), ""
        if params.get("syndication") and getattr(p, "provider_url", ""):
            via, dom, cred = dom, urlsplit(p.provider_url).netloc.removeprefix("www."), credibility_of(p.provider_url)
        sources.append({"domain": dom, "title": c.get("title", ""), "similarity": round(sim, 4), "credibility": cred,
                        **({"via": via} if via else {})})
        if cred >= params["min_credibility"] and not p.error and (p.description or p.sentences):
            inputs.append((([p.description] if p.description else []) + p.sentences, dom, p.url or u, cred))
    found = compare(article_sentences, inputs, encode, params["masked_similarity"], params["min_overlap"],
                    params.get("tolerance", TOLERANCE), params.get("multiset", False), params.get("split_glued", False))
    conflicts = [f.to_dict() for f in found if f.kind == "conflict"]
    matches = [f.to_dict() for f in found if f.kind == "match"]
    status = ("conflict" if conflicts else "match" if matches else "no_comparable_sentence" if inputs
              else "no_page" if top else "no_source")
    return {"status": status, "pages_tried": len(top), "pages_read": len(inputs), "sources": sources,
            "conflicts": conflicts, "matches": matches}
