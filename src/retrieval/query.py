"""Turn a claim into a short keyword query.

Search APIs (Wikipedia, WordPress, news search) match on terms, and long natural-language
queries often return nothing. Function words are removed and, if too many terms remain,
names and numbers are kept first because they identify *what* the claim is about.
"""
import re
from functools import lru_cache

from src.language.detector import EN_FUNCTION_WORDS, LEXICON_DIR, MS_FUNCTION_WORDS

EXTRA_STOP = {
    "en": {"claim", "claims", "reportedly", "allegedly", "viral", "says", "said", "according", "people",
           "news", "true", "fake", "real", "really", "will", "now", "today", "yesterday", "one"},
    "ms": {"tular", "dakwaan", "didakwa", "kononnya", "benar", "palsu", "berita", "hari", "kini",
           "orang", "dikatakan", "katanya", "akan", "telah"},
}
# Retrieval v2: reporting / attribution words. Hoax articles wrap their claims in "the message claims ...",
# "menurut mesej tersebut ..." and these words filled the 6-term queries (notebook 12, Malay evidence).
REPORTING_WORDS = {
    "en": {"alleged", "allegedly", "claimed", "claiming", "message", "messages", "post", "posts", "posted",
           "shared", "circulating", "rumour", "rumor", "supposedly", "purportedly", "stated", "reported",
           "according", "told", "added", "noted", "warned", "notice"},
    "ms": {"mendakwa", "didakwa", "dakwa", "dakwaan", "menurut", "mesej", "pesanan", "notis", "tersebut",
           "dikatakan", "katanya", "kononnya", "tular", "ditularkan", "hantaran", "perkongsian", "berkongsi",
           "laporan", "dilaporkan", "memaklumkan", "dimaklumkan", "difahamkan", "turut", "itu", "ini",
           "berkata", "menyatakan", "dipercayai", "khabar", "angin", "media", "sosial"},
}
WORD = re.compile(r"[^\W_]+(?:[-'][^\W_]+)*", re.UNICODE)


def keywords(claim: str, lang: str, strip_reporting: bool = False) -> list[str]:
    """Content words of a claim. strip_reporting (retrieval v2) also drops attribution words."""
    stop = (MS_FUNCTION_WORDS if lang == "ms" else EN_FUNCTION_WORDS) | EXTRA_STOP.get(lang, set())
    if strip_reporting:
        stop = stop | REPORTING_WORDS.get(lang, set())
    seen, out = set(), []
    for w in WORD.findall(str(claim)):
        lw = w.lower()
        if lw in stop or lw in seen or (len(lw) <= 2 and not lw.isdigit()):
            continue
        seen.add(lw)
        out.append(w)
    return out


@lru_cache(maxsize=None)
def frequency_rank(lang: str) -> dict:
    """word -> rank in the language's frequency-ordered lexicon (0 = most common). Empty if missing."""
    path = LEXICON_DIR / f"{lang}.txt"
    if not path.exists():
        return {}
    return {w: i for i, w in enumerate(path.read_text(encoding="utf-8").split())}


def build_query(claim: str, lang: str, max_terms: int = 6, version: str = "v1") -> str:
    """v1: names/numbers first, then longer words. v2: attribution words dropped, names/numbers first, then
    the RAREST words (frequency rank in the lexicon, an IDF-like measure of how specific a word is)."""
    if version not in ("v1", "v2"):
        raise ValueError("version must be v1 or v2")
    words = keywords(claim, lang, strip_reporting=version == "v2")
    if len(words) > max_terms:
        is_name = [w[0].isupper() or w.isdigit() for w in words]
        if version == "v2":
            ranks = frequency_rank(lang)
            unseen = len(ranks) + 1                         # words not in the lexicon are rare
            specificity = [-ranks.get(w.lower(), unseen) for w in words]
            # a capital at the start of the sentence does not make a name ("Kajian ...", "Makan ...")
            first = words[0]
            if str(claim).lstrip().startswith(first) and first.lower() in ranks and not any(ch.isdigit() for ch in first)                     and not first.isupper():
                is_name[0] = False
        else:
            specificity = [-len(w) for w in words]
        # rank: names / acronyms / numbers first, then the more specific words; keep claim order
        ranked = sorted(range(len(words)), key=lambda i: (not is_name[i], specificity[i], i))
        keep = set(ranked[:max_terms])
        words = [w for i, w in enumerate(words) if i in keep]
    return " ".join(words)
