"""Project-wide paths and constants."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

DATA_RAW = ROOT / "data" / "raw"
DATA_PROCESSED = ROOT / "data" / "processed"
MODELS = ROOT / "models"
FIGURES = ROOT / "reports" / "figures"

# Label convention used across the WHOLE project: 1 = real, 0 = fake.
# Raw WELFake uses the opposite (1 = fake) and is remapped on load.
LABEL_REAL = 1
LABEL_FAKE = 0

RANDOM_STATE = 42
TEST_SIZE = 0.2

TFIDF_PARAMS = dict(max_features=5000, ngram_range=(1, 2), min_df=5, max_df=0.9)

# ---------------------------------------------------------------- system components
# Scope: the system verifies full-length online news articles (the classifiers were trained on articles).
MIN_ARTICLE_WORDS = 50
MAX_ARTICLE_WORDS = 5000
CLAIMS_PER_ARTICLE = 3          # check-worthy sentences verified against evidence

SUPPORTED_LANGUAGES = ("en", "ms")          # languages with a trained content classifier
CLASSIFIER_FILES = {"en": MODELS / "welfake_lr_pipeline.joblib",          # original models
                    "ms": MODELS / "malay_lr_pipeline.joblib"}
# Both classifier versions are kept so they can be compared (notebook 12): language -> (model file, preprocessing)
CLASSIFIER_VERSIONS = {
    "original": {"en": (CLASSIFIER_FILES["en"], "en"), "ms": (CLASSIFIER_FILES["ms"], "ms")},
    # en: trained without wire/blog formatting (notebook 10); ms: trained on the cleaned corpus (notebook 11)
    "improved": {"en": (MODELS / "welfake_lr_styleless_pipeline.joblib", "en_styleless"),
                 "ms": (MODELS / "malay_lr_clean_pipeline.joblib", "ms_clean")},
    # candidate (notebook 16): Version 2's English model; Malay model also trained on 1,542 Sebenarnya.my items
    # (935 PALSU hoaxes, 607 official explanations/statements, evaluation items held out). To undo: see notebook 16.
    "malay_hoax": {"en": (MODELS / "welfake_lr_styleless_pipeline.joblib", "en_styleless"),
                   "ms": (MODELS / "malay_lr_hoax_pipeline.joblib", "ms_clean")},
}
CLASSIFIER_VERSION = "original"

EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-mpnet-base-v2"
NLI_MODEL = "joeddav/xlm-roberta-large-xnli"     # XLM-RoBERTa-Large fine-tuned on XNLI
# The NLI checkpoint ships only a SentencePiece tokenizer file; the fast tokenizer of its base model
# (identical 250,002-token vocabulary, checked at load time) avoids the sentencepiece dependency.
NLI_TOKENIZER = "FacebookAI/xlm-roberta-large"
# Improved NLI (notebook 12): mDeBERTa-v3 trained on XNLI plus 2.7M machine-translated NLI pairs from MNLI, ANLI,
# FEVER-NLI, LingNLI and WANLI in 27 languages. FEVER-NLI pairs are claim-vs-evidence pairs from fact checking.
NLI_MODEL_V2 = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"

IFFY_CSV = DATA_PROCESSED / "iffy_news_preprocessed.csv"
TRUSTED_DOMAINS_CSV = ROOT / "src" / "credibility" / "trusted_domains.csv"
EVIDENCE_CACHE = ROOT / "data" / "cache" / "evidence_cache.json"

HTTP_USER_AGENT = "FYP-Misinformation-Checker/0.1 (academic project; non-commercial)"
HTTP_TIMEOUT_S = 8
HTTP_MIN_INTERVAL_S = 1.0         # polite spacing between requests to the same host
HTTP_MAX_RETRIES = 2              # retries after HTTP 429 / 503

# Retrieval / matching / NLI
RETRIEVAL_STRATEGY = "v1"       # v1 original | v2 improved Malay evidence (src/retrieval/retriever.py)
TRANSLATION_MODEL = "facebook/nllb-200-distilled-600M"   # retrieval v2: Malay claims also searched in English
TRANSLATION_CACHE = ROOT / "data" / "cache" / "translation_cache.json"
FULLTEXT_CACHE = ROOT / "data" / "cache" / "fulltext_cache.json"     # experiment: src/retrieval/fulltext.py
MAX_RESULTS_PER_SOURCE = 5
MATCH_TOP_K = 5                 # evidence passages passed to NLI
MATCH_MIN_SIMILARITY = 0.35     # cosine similarity threshold for "relevant" evidence

# Credibility
UNKNOWN_DOMAIN_SCORE = 0.5

# Decision fusion: Final = w1 * P + w2 * E   (w1 + w2 = 1), report Section 3.
# Tuned on the dev half of the end-to-end set (notebook 09, reports/e2e/fusion_params.json).
# Values before tuning: w1 0.4 / w2 0.6, True >= 0.65, False <= 0.35, margin 0.85, power 1.
FUSION_W1 = 0.3                 # content classifier
FUSION_W2 = 0.7                 # credibility-weighted NLI evidence
TRUE_THRESHOLD = 0.51
FALSE_THRESHOLD = 0.49
NO_EVIDENCE_MARGIN = 0.51       # without evidence, the classifier alone decides at this margin
CLAIM_AGGREGATION = "pool"      # how per-claim evidence is combined into one article score: pool | mean | min
EVIDENCE_MIN_SIMILARITY = 0.35  # passages below this similarity are ignored by fusion
SIMILARITY_POWER = 4.0          # weight = credibility * similarity ** power (close matches count much more)

# ---------------------------------------------------------------- system versions
# Four versions (2026-12-14): v1 the original, v2 the fallback, v3 the Malay-hoax classifier (final 2026-12-08 to
# 2026-12-13), final the final system. MisinformationPipeline(version=...) picks one.
NLI_VERSIONS = {
    "v1": {"model": NLI_MODEL, "tokenizer": NLI_TOKENIZER, "contradiction_weight": 1.0, "rating_aware": False},
    "v2": {"model": NLI_MODEL, "tokenizer": NLI_TOKENIZER, "contradiction_weight": 0.5, "rating_aware": False},
    # used by the final system: v2 plus fewer "neutral" labels, each passage read three ways (whole claim, main
    # clause, reversed) and the least neutral reading kept (src/nli/verifier.py verify_readings; notebook 21)
    "clauses": {"model": NLI_MODEL, "tokenizer": NLI_TOKENIZER, "contradiction_weight": 0.5, "rating_aware": False,
                "main_clause": True, "both_directions": True},
}
FUSION_PARAMS_V1 = dict(w1=FUSION_W1, w2=FUSION_W2, true_threshold=TRUE_THRESHOLD, false_threshold=FALSE_THRESHOLD,
                        no_evidence_margin=NO_EVIDENCE_MARGIN, aggregation=CLAIM_AGGREGATION,
                        min_similarity=EVIDENCE_MIN_SIMILARITY, similarity_power=SIMILARITY_POWER)
# Version 2 fusion: tuned on the dev set in notebook 12 (reports/improvements/fusion_params_v2.json).
# FALLBACK SYSTEM (test 72.3%, notebook 15): do not change these values or Version 2's model files.
# reports/fallback/v2_fallback.json records them; tests/unit/test_v2_fallback.py checks them.
FUSION_PARAMS_V2 = dict(w1=0.1, w2=0.9, true_threshold=0.500001, false_threshold=0.499999,
                        no_evidence_margin=0.51, aggregation="pool", min_similarity=0.55,
                        similarity_power=1.0)
# v3 (named "malay_hoax" until 2026-12-14; the final system 2026-12-08 to 2026-12-13): Version 2's components with
# the Malay hoax-trained classifier (notebook 16),
# fusion tuned on the dev set only, test set scored once in notebook 17: 128/173 = 74.0% (reports/v5/candidate_params.json).
FUSION_PARAMS_MALAY_HOAX = dict(w1=0.65, w2=0.35, true_threshold=0.51, false_threshold=0.49,
                                no_evidence_margin=0.65, aggregation="pool", min_similarity=0.35,
                                similarity_power=4.0)
# Figure check V1 of the final system (src/nli/figures.py), revised 2026-12-13 (b). The pages of the closest
# credible matches (similarity >= 0.75, credibility >= 0.7) are fetched. Decision: an article sentence that such a page
# states with different figures (beyond `tolerance`; years and dates ignored when other figures exist) makes the
# article False. Confidence: s = 1 - (1 - precision)^k for k conflicting sources; score = 0.5 x (1 - s).
# `precision` = the check's measured precision on the targeted test (notebook 26, reports/v11/
# figure_check_targeted_summary.json), Laplace-smoothed so it is never 0 or 1: (right flags + 1) / (all flags + 2) =
# (3 + 1) / (3 + 2) = 0.8 (3 of 3 flags right, 0 false alarms on 20 unchanged articles; recall 3/20). The rules were
# frozen before that test; only this number comes from it.
FIGURE_CHECK_PARAMS_V1 = dict(min_similarity=0.75, min_credibility=0.7, max_pages=4, masked_similarity=0.9,
                              min_overlap=0.6, tolerance=0.05, precision=0.8)
# Figure check v2 (2026-12-14, notebook 27), the one the final system uses. Same decision and score as V1; finds and
# reads more source pages: pages chosen at similarity >= 0.6 (a long claim rarely scores 0.75 against a short
# headline), news pages only (no Wikipedia), a page an aggregator (Yahoo, MSN) republishes counts with the
# credibility of the outlet it names (schema.org provider), page extractor v2 (NSTP article JSON, glued sentences,
# HTML entities), figures paired one to one (multiset), glued article sentences split.
# `precision` re-measured on a fresh targeted test (notebook 27, reports/v12/figure_check_targeted_summary.json) with
# these rules frozen beforehand: 15 of 15 flags right, 0 false alarms on 20 unchanged articles, recall 15/20;
# (15 + 1) / (15 + 2) = 0.9412. On dev the rules read pages for 60 articles (V1: 27) and flag one real article
# (en-news-18: an older Star article gives a lower running total), so dev is 140/172 (V1: 141).
# TO UNDO: use FIGURE_CHECK_PARAMS_V1 in SYSTEM_VERSIONS["final"] (every v2 option is off there).
FIGURE_CHECK_PARAMS = dict(FIGURE_CHECK_PARAMS_V1, min_similarity=0.6, news_only=True, syndication=True,
                           page_extractor="v2", multiset=True, split_glued=True, precision=0.9412)
# Fusion of the final system (named "malay_hoax_clauses_plus" until 2026-12-14), tuned on the 172 dev articles in
# notebook 24 (reports/v10/summary.json): dev 141/172 (v3 139), resampled 80.8% vs 79.3%. Frozen before the test set was scored (notebook 25).
FUSION_PARAMS_CLAUSES_PLUS = dict(w1=0.45, w2=0.55, true_threshold=0.500001, false_threshold=0.499999,
                                  no_evidence_margin=0.51, aggregation="mean", min_similarity=0.35, similarity_power=4.0)
SYSTEM_VERSIONS = {
    "v1": {"classifier": "original", "retrieval": "v1", "nli": "v1", "fusion": FUSION_PARAMS_V1},
    # the fallback (test 72.3%, notebook 15); pinned by tests/unit/test_v2_fallback.py
    "v2": {"classifier": "improved", "retrieval": "v2", "nli": "v2", "fusion": FUSION_PARAMS_V2},
    # named "malay_hoax" until 2026-12-14; the final system 2026-12-08 to 2026-12-13 (notebook 16; test 74.0%, notebook 17)
    "v3": {"classifier": "malay_hoax", "retrieval": "v2", "nli": "v2", "fusion": FUSION_PARAMS_MALAY_HOAX},
    # THE FINAL SYSTEM (named "malay_hoax_clauses_plus" until 2026-12-14): v3 plus clause-level NLI, English claims also
    # searched in Malay (retriever both_ways) and the figure check (V2), fusion tuned on dev (notebook 24); test 131/173
    # = 75.7% (notebooks 25 and 27).
    "final": {"classifier": "malay_hoax", "retrieval": "v2", "retrieval_both_ways": True,
              "nli": "clauses", "fusion": FUSION_PARAMS_CLAUSES_PLUS, "figure_check": FIGURE_CHECK_PARAMS},
}
SYSTEM_VERSION = "final"   # the final system; "v3" was final until 2026-12-13, "v2" = the fallback, "v1" = the original
