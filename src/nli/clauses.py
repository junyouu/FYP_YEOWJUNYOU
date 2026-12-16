"""Main clause of a claim for NLI (experimental option, NLI_VERSIONS["clauses"]).

An extracted claim is a whole news sentence. Evidence (often a headline) usually restates only its main point, and
NLI says "neutral" whenever the claim holds anything the passage does not state, such as a "but ..." clause or
"..., X Research said". main_clause() keeps the main point:
  1. drop a trailing attribution segment   "..., PublicInvest Research said."  /  "..., katanya."
  2. drop a leading "According to X," / "Menurut X," prefix
  3. cut at the first contrast or relative marker (", but", " while", ", which", " tetapi", " manakala", ...)
The claim itself is returned unchanged when nothing applies or the main clause would be shorter than MIN_WORDS.
Reported speech at the start ("The minister said ...") is kept: who said it is part of such a claim.
"""
import re

MIN_WORDS = 5
ATTRIBUTION_MAX_WORDS = 12

_ATTRIB = {
    "en": r"\b(?:said|says|say|told|added|stated|noted|explained|claimed|reported|wrote|according to)\b",
    "ms": r"\b(?:katanya|kata|menurut|menurutnya|jelasnya|jelas|ujarnya|ujar|tambahnya|tambah|dakwanya|"
          r"kata beliau|jelas beliau|tambah beliau|menurut beliau|lapor|melaporkan)\b",
}
_PREFIX = {"en": r"^\s*according to [^,]{1,80},\s*", "ms": r"^\s*menurut [^,]{1,80},\s*"}
_MARKERS = {
    "en": r",?\s+\b(?:but|while|whereas|which|although|though)\b\s+",
    "ms": r",?\s+\b(?:tetapi|tapi|namun|manakala|sementara|sedangkan|walaupun|walhal|meskipun)\b\s+",
}


def _words(text: str) -> int:
    return len(text.split())


def main_clause(claim: str, lang: str) -> str:
    lang = lang if lang in _ATTRIB else "en"
    text = claim.strip()

    # 1. trailing attribution: the last comma segment names a source ("..., PublicInvest Research said.")
    head, sep, tail = text.rpartition(",")
    if sep and _words(tail) <= ATTRIBUTION_MAX_WORDS and re.search(_ATTRIB[lang], tail, re.I):
        text = head.strip()

    # 2. leading "According to X," prefix
    text = re.sub(_PREFIX[lang], "", text, count=1, flags=re.I)

    # 3. the first contrast / relative clause marker after the start
    m = re.search(_MARKERS[lang], text, re.I)
    if m and m.start() > 0:
        text = text[:m.start()]

    text = text.strip().rstrip(".,;:").strip()
    return text if _words(text) >= MIN_WORDS and text != claim.strip().rstrip(".") else claim
