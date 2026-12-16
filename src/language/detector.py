"""Language detection: decides whether an article goes to the English or the Malay pipeline.

Core rules for a piece of text (see notebooks/07_language_detection.ipynb for the comparison):

1. ``langdetect`` (character n-gram Naive Bayes, a port of Google's language-detection
   library). It has no Malay profile, so Malay text is reported as Indonesian ("id"),
   which is mapped to "ms" here. It is unreliable on very short text.
2. Function-word counts for English and Malay ("the", "is" / "yang", "di", "telah").
3. Vocabulary votes: words found in only one of the two training-corpus word lists
   (src/language/lexicons/, built by scripts/preprocessing/build_language_lexicons.py from
   the training splits).

Added for full-length articles (notebook 07, Section 3):

4. Script check: text written mostly in a non-Latin script (Chinese, Tamil, Arabic ...) is
   "other", even if it contains a few English names or terms in brackets.
5. Window voting: an article of 40+ words is split into 20-word windows, each window is
   detected with the core rules, and the language covering most words wins. An English
   article quoting a Malay passage (or the reverse) goes to its main language.
6. Malay-relatives check: Indonesian, Javanese and Sundanese look like Malay to the core
   rules. A text is only accepted as Malay if enough of its words are in the Malay
   training vocabulary (rejects Javanese / Sundanese) and it does not use more
   Indonesian-only spellings than Malay-only ones ("karena", "uang", "Juli",
   "universitas" vs "kerana", "wang", "Julai", "universiti").
"""
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from langdetect import DetectorFactory, LangDetectException, detect_langs

DetectorFactory.seed = 0          # langdetect is randomised; fix it for repeatable results

EN, MS, OTHER = "en", "ms", "other"
LANGDETECT_MAP = {"en": EN, "ms": MS, "id": MS}   # Malay and Indonesian share most vocabulary

EN_FUNCTION_WORDS = frozenset("""
the of and to in is was are were for on that with as by at from has have had it its this
these those be been being will would not an a he she they we you i said says but or who
which what when after about more than his her their our can could should may might new
over into also just there been do does did no yes all any some such only very
""".split())

MS_FUNCTION_WORDS = frozenset("""
yang di ke dari pada dan atau ini itu untuk dengan dalam adalah akan telah tidak juga
sebagai oleh kerana sudah ada bagi dia mereka kita kami saya anda kamu tetapi kepada
seperti hingga sehingga selepas sebelum antara semua setiap beberapa lagi masih boleh mahu
dapat perlu harus jika kalau bahawa apabila ialah iaitu ia beliau bukan belum pun lah
sebuah seorang mengenai tentang menurut berkata kata para satu lebih baharu baru tersebut
sedang turut bagaimana kenapa mengapa siapa apa bila mana sini sana telahpun manakala
""".split())

LATIN_WORD = re.compile(r"[a-zA-Z]+")
LEXICON_DIR = Path(__file__).parent / "lexicons"


@lru_cache(maxsize=1)
def exclusive_lexicons() -> tuple[frozenset, frozenset]:
    """(English-only words, Malay-only words). Empty sets if the lexicon files are missing."""
    try:
        en = set((LEXICON_DIR / "en.txt").read_text(encoding="utf-8").split())
        ms = set((LEXICON_DIR / "ms.txt").read_text(encoding="utf-8").split())
    except FileNotFoundError:
        return frozenset(), frozenset()
    return frozenset(en - ms), frozenset(ms - en)


def lexicon_counts(text: str) -> tuple[int, int]:
    en_only, ms_only = exclusive_lexicons()
    words = [w.lower() for w in LATIN_WORD.findall(text)]
    return sum(w in en_only for w in words), sum(w in ms_only for w in words)


@dataclass
class LanguageResult:
    lang: str                     # "en", "ms" or "other"
    confidence: float             # 0-1
    method: str                   # which rule decided
    raw: dict = field(default_factory=dict)   # langdetect probabilities, word counts


def _langdetect_probs(text: str) -> dict:
    try:
        return {l.lang: l.prob for l in detect_langs(text)}
    except LangDetectException:   # no usable characters (empty, digits only, emoji ...)
        return {}


def function_word_counts(text: str) -> tuple[int, int, int]:
    """(English hits, Malay hits, number of Latin-script words)."""
    words = [w.lower() for w in LATIN_WORD.findall(text)]
    return (sum(w in EN_FUNCTION_WORDS for w in words),
            sum(w in MS_FUNCTION_WORDS for w in words), len(words))


def detect_langdetect_only(text: str) -> LanguageResult:
    """Baseline: langdetect alone (used for comparison in notebook 07)."""
    probs = _langdetect_probs(text)
    if not probs:
        return LanguageResult(OTHER, 0.0, "langdetect", {"langdetect": probs})
    top, p = max(probs.items(), key=lambda kv: kv[1])
    return LanguageResult(LANGDETECT_MAP.get(top, OTHER), round(p, 4), "langdetect", {"langdetect": probs})


def _detect_core(text: str, confident: float = 0.90, use_lexicon: bool = True) -> LanguageResult:
    """Core rules 1-3 for one piece of text (a short claim or one window of an article)."""
    text = str(text or "").strip()
    en_hits, ms_hits, n_words = function_word_counts(text)
    en_lex, ms_lex = lexicon_counts(text) if use_lexicon else (0, 0)
    probs = _langdetect_probs(text)
    raw = {"langdetect": {k: round(v, 4) for k, v in probs.items()},
           "en_function_words": en_hits, "ms_function_words": ms_hits,
           "en_lexicon_words": en_lex, "ms_lexicon_words": ms_lex, "latin_words": n_words}

    if not text or (not probs and n_words == 0):
        return LanguageResult(OTHER, 0.0, "empty", raw)

    top, top_p = max(probs.items(), key=lambda kv: kv[1]) if probs else (None, 0.0)
    top_mapped = LANGDETECT_MAP.get(top, OTHER)
    if n_words == 0:                                   # non-Latin script (Chinese, Tamil, Arabic ...)
        return LanguageResult(top_mapped, round(top_p, 4), "langdetect", raw)

    en_votes, ms_votes = en_hits + en_lex, ms_hits + ms_lex
    vote_ratio = max(en_lex + en_hits, ms_lex + ms_hits) / n_words

    # 1. Long enough text and langdetect is sure -> trust it
    if top_mapped in (EN, MS) and top_p >= confident and n_words >= 6:
        return LanguageResult(top_mapped, round(top_p, 4), "langdetect", raw)

    # 2. langdetect is sure it is some OTHER language, on enough text, and few EN/MS words appear
    if top_mapped == OTHER and top_p >= confident and n_words >= 6 and vote_ratio < 0.3:
        return LanguageResult(OTHER, round(top_p, 4), "langdetect", raw)

    # 3. Word votes (function words + exclusive vocabulary) -> the language with more votes wins.
    #    A single vote is too weak to overrule langdetect when langdetect points to EN or MS.
    if en_votes + ms_votes <= 1 and top_mapped in (EN, MS):
        return LanguageResult(top_mapped, round(top_p, 4), "langdetect_low_confidence", raw)
    if en_votes != ms_votes:
        lang = EN if en_votes > ms_votes else MS
        return LanguageResult(lang, round(max(en_votes, ms_votes) / (en_votes + ms_votes), 4), "word_votes", raw)

    # 4. Tie on function words: fall back to langdetect if it points to EN or MS
    if top_mapped in (EN, MS):
        return LanguageResult(top_mapped, round(top_p, 4), "langdetect_low_confidence", raw)
    return LanguageResult(OTHER, round(top_p, 4), "undetermined", raw)


# ---------------------------------------------------------------- additions for full articles
MS_ONLY_WORDS = frozenset("""
kerana bahawa boleh wang kerajaan selepas sahaja percuma kereta peratus isnin khamis jumaat ahad ogos mac
disember bilion syarikat pejabat cukai memberitahu apabila semalam esok iaitu kakitangan kenderaan beliau
tersebut sebarang manakala bagaimanapun jabatan negeri encik filem muzik julai inggeris jepun elektrik
telefon parti sukan kos kelab nombor bandar
""".split())
ID_ONLY_WORDS = frozenset("""
bahwa karena bisa uang pemerintah mobil persen senin kamis jumat agustus maret desember miliar perusahaan
kantor pajak kemarin besok yaitu provinsi kabupaten kecamatan rupiah nggak gak banget juni juli inggris
jepang tiongkok listrik telepon partai pemilu biaya olahraga serikat bandara rilis dirilis nomor
""".split())
MIN_MALAY_COVERAGE = 0.6        # share of words found in the Malay training vocabulary
MIN_INDONESIAN_WORDS = 2        # one Indonesian-looking word is not enough evidence
WINDOW_WORDS = 20
MIN_WORDS_FOR_WINDOWS = 40
MAX_WINDOWS = 40


@lru_cache(maxsize=1)
def malay_vocabulary() -> frozenset:
    try:
        return frozenset((LEXICON_DIR / "ms.txt").read_text(encoding="utf-8").split())
    except FileNotFoundError:
        return frozenset()


def latin_share(text: str) -> float:
    """Share of letters that are Latin script (basic + accented); 1.0 for text without letters."""
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 1.0
    return sum(c.isascii() or "\u00c0" <= c <= "\u024f" for c in letters) / len(letters)


def malay_relative_signals(text: str) -> dict:
    words = [w.lower() for w in LATIN_WORD.findall(text)]
    vocab = malay_vocabulary()
    ms_only = sum(w in MS_ONLY_WORDS or (len(w) > 5 and w.endswith("iti")) for w in words)
    id_only = sum(w in ID_ONLY_WORDS or (len(w) > 5 and w.endswith("itas")) for w in words)
    coverage = sum(w in vocab for w in words) / len(words) if words and vocab else 1.0
    return {"malay_only_words": ms_only, "indonesian_only_words": id_only, "malay_vocabulary_coverage": round(coverage, 3)}


def _window_vote(text: str, **core_kw) -> LanguageResult:
    words = text.split()
    windows = [words[i:i + WINDOW_WORDS] for i in range(0, len(words), WINDOW_WORDS)]
    if len(windows) > 1 and len(windows[-1]) < WINDOW_WORDS // 2:      # fold a short tail into the last window
        windows[-2].extend(windows.pop())
    if len(windows) > MAX_WINDOWS:                                    # long article: evenly spaced sample
        step = len(windows) / MAX_WINDOWS
        windows = [windows[int(i * step)] for i in range(MAX_WINDOWS)]
    votes = {}
    for w in windows:
        lang = _detect_core(" ".join(w), **core_kw).lang
        votes[lang] = votes.get(lang, 0) + len(w)
    lang, n = max(votes.items(), key=lambda kv: kv[1])
    return LanguageResult(lang, round(n / sum(votes.values()), 4), "window_vote", {"window_votes": votes})


def detect_language(text: str, confident: float = 0.90, use_lexicon: bool = True, script_check: bool = True,
                    windows: bool = True, malay_relatives_check: bool = True) -> LanguageResult:
    """Detector used by the system. With the three switches off it is the original short-claim detector."""
    text = str(text or "").strip()
    if script_check and text and latin_share(text) < 0.5:
        probs = _langdetect_probs(text)
        top = max(probs, key=probs.get) if probs else None
        return LanguageResult(OTHER, round(probs.get(top, 0.0), 4), "non_latin_script",
                              {"langdetect": probs, "latin_share": round(latin_share(text), 3)})

    result = _detect_core(text, confident=confident, use_lexicon=use_lexicon)
    # Window voting only decides between English and Malay: if the whole article is confidently another
    # language (e.g. Dutch, Vietnamese), a few windows that look English must not overrule it.
    if windows and len(text.split()) >= MIN_WORDS_FOR_WINDOWS and not (
            result.lang == OTHER and result.method == "langdetect"):
        result = _window_vote(text, confident=confident, use_lexicon=use_lexicon)

    if malay_relatives_check and result.lang == MS:
        sig = malay_relative_signals(text)
        result.raw.update(sig)
        if sig["malay_vocabulary_coverage"] < MIN_MALAY_COVERAGE:
            return LanguageResult(OTHER, result.confidence, result.method + "+low_malay_coverage", result.raw)
        if sig["indonesian_only_words"] >= MIN_INDONESIAN_WORDS and sig["indonesian_only_words"] > sig["malay_only_words"]:
            return LanguageResult(OTHER, result.confidence, result.method + "+indonesian_spelling", result.raw)
    return result


def detect_language_original(text: str) -> LanguageResult:
    """The detector before the article additions (kept for the comparison in notebook 07)."""
    return detect_language(text, script_check=False, windows=False, malay_relatives_check=False)
