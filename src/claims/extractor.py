"""Claim extraction: picks the few sentences of an article that are worth fact-checking.

The system verifies full-length news articles, but evidence search and NLI work on single
statements: a search API needs a short query, and an NLI model compares one premise with
one hypothesis sentence. The article is therefore split into sentences and the most
check-worthy ones are verified individually.

Check-worthiness is scored with the cues used by ClaimBuster (Hassan et al., 2017) and
the CLEF CheckThat! labs: factual statements usually contain numbers, named entities
and reporting verbs, while questions and opinions are rarely checkable. Attribution verbs
("X claims that ...", "didakwa", "dikatakan") also count, because rumours are usually
passed on as something someone claimed. News is written
as an inverted pyramid, so the headline and lead sentence carry the main claim and get a
position bonus. Near-duplicate sentences are skipped so the chosen claims cover
different parts of the article.
"""
import re
from dataclasses import dataclass, field

from src.config import CLAIMS_PER_ARTICLE

ABBREVIATIONS = {
    "mr", "mrs", "ms", "dr", "prof", "st", "jr", "sr", "no", "vs", "inc", "ltd", "co", "corp", "gov", "gen",
    "sen", "rep", "u.s", "u.k", "e.g", "i.e", "etc", "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep",
    "sept", "oct", "nov", "dec", "sdn", "bhd", "hj", "dll", "dsb", "kpt", "tel",
}
SENTENCE_BREAK = re.compile(r"(?<=[.!?])[\"'”’)]*\s+(?=[\"'“‘(]?[A-Z0-9])")
WORD = re.compile(r"[^\W_]+(?:[-'.][^\W_]+)*", re.UNICODE)
NUMBER = re.compile(r"\d")
# "KUALA LUMPUR:", "WASHINGTON (Reuters) -", "PUTRAJAYA, 3 Mac --": place names in capitals before the story
DATELINE = re.compile(r"^[A-Z][A-Z .,'-]{2,40}(?:\s*\([^)]{1,30}\))?(?:,\s*[\w ]{1,20})?\s*(?::|-{1,2}|–|—)\s+")

REPORTING_CUES = {
    "en": {"said", "says", "announced", "confirmed", "reported", "according", "revealed", "stated", "found",
           "showed", "percent", "per", "million", "billion", "killed", "died", "arrested", "approved", "banned",
           "launched", "increase", "increased", "decrease", "fell", "rose",
           # attributed / hearsay claims: the typical form of a rumour ("X claims that ...")
           "claim", "claims", "claimed", "alleged", "allegedly", "reportedly", "warned", "warns", "warning"},
    "ms": {"berkata", "kata", "mengumumkan", "diumumkan", "mengesahkan", "disahkan", "melaporkan", "dilaporkan",
           "menurut", "mendedahkan", "menyatakan", "peratus", "juta", "bilion", "maut", "meninggal", "ditahan",
           "diluluskan", "diharamkan", "dilancarkan", "meningkat", "menurun", "naik", "turun",
           "didakwa", "mendakwa", "dakwaan", "dikatakan", "tular", "amaran", "memberi"},
}
OPINION_CUES = {
    "en": {"i", "we", "you", "think", "believe", "opinion", "should", "must", "hope", "feel", "maybe", "perhaps"},
    "ms": {"saya", "kami", "anda", "rasa", "percaya", "pendapat", "harus", "patut", "mungkin", "semoga", "harap"},
}


@dataclass
class Claim:
    text: str
    position: int                         # sentence index in the article (0 = headline or first sentence)
    score: float
    reasons: list = field(default_factory=list)


def split_sentences(text: str) -> list[str]:
    """Sentences of an article. A line break always ends a sentence (headlines rarely end with a full stop)."""
    sentences = []
    for line in str(text or "").splitlines():
        line = " ".join(line.split())
        if not line:
            continue
        start = 0
        for m in SENTENCE_BREAK.finditer(line):
            before = line[start:m.start()].rstrip(".!?\"'”’)").split()
            last = before[-1].lower().rstrip(".") if before else ""
            if last in ABBREVIATIONS or (len(last) == 1 and last.isalpha()):   # "Mr. Lee", "J. Smith"
                continue
            sentences.append(line[start:m.start()].strip())
            start = m.end()
        sentences.append(line[start:].strip())
    return [s for s in sentences if s]


def strip_dateline(sentence: str) -> str:
    return DATELINE.sub("", sentence, count=1).strip()


def _score(sentence: str, position: int, lang: str) -> tuple[float, list]:
    words = WORD.findall(sentence)
    lower = [w.lower() for w in words]
    score, reasons = 0.0, []
    if position == 0:
        score += 1.0
        reasons.append("headline/lead")
    elif position <= 2:
        score += 0.4
        reasons.append("early in article")
    n_numbers = len(NUMBER.findall(sentence))
    if n_numbers:
        score += min(0.5 * n_numbers, 1.0)
        reasons.append("numbers")
    names = sum(w[0].isupper() for i, w in enumerate(words) if i > 0)      # capitalised, not sentence-initial
    if names:
        score += min(0.3 * names, 1.2)
        reasons.append("named entities")
    cues = REPORTING_CUES.get(lang, set())
    if any(w in cues for w in lower):
        score += 0.5
        reasons.append("reporting/factual verb")
    if sentence.rstrip().endswith("?"):
        score -= 1.5
        reasons.append("question")
    opinion = OPINION_CUES.get(lang, set())
    if any(w in opinion for w in lower):
        score -= 0.7
        reasons.append("opinion words")
    return round(score, 3), reasons


def _overlap(a: str, b: str) -> float:
    wa, wb = set(WORD.findall(a.lower())), set(WORD.findall(b.lower()))
    return len(wa & wb) / max(1, min(len(wa), len(wb)))


def extract_claims(article: str, lang: str, k: int = CLAIMS_PER_ARTICLE, min_words: int = 6,
                   max_words: int = 45, max_overlap: float = 0.6, min_score: float = 0.5) -> list[Claim]:
    """Up to k check-worthy sentences, best first.

    Skipped: sentences outside [min_words, max_words] (too short to be a claim, or too long for a search
    query and NLI hypothesis) and sentences scoring below min_score (no check-worthy cue at all)."""
    candidates = []
    for pos, sent in enumerate(split_sentences(article)):
        sent = strip_dateline(sent)
        n = len(WORD.findall(sent))
        if min_words <= n <= max_words:
            score, reasons = _score(sent, pos, lang)
            if score >= min_score:
                candidates.append(Claim(sent, pos, score, reasons))
    candidates.sort(key=lambda c: (-c.score, c.position))
    chosen = []
    for c in candidates:
        if len(chosen) == k:
            break
        if all(_overlap(c.text, o.text) <= max_overlap for o in chosen):
            chosen.append(c)
    return chosen
