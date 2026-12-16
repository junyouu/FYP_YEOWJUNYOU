"""Build the Sebenarnya.my training data for the Malay classifier (notebook 16).

    python scripts/preprocessing/build_sebenarnya_training.py     # needs data/raw/sebenarnya_posts.json

Output: data/processed/sebenarnya_training.csv (label 1 = real, 0 = fake) and
        data/processed/sebenarnya_training_excluded.csv (every candidate left out, with the reason).

Why: the Malay training corpus is translated English news, so the Malay classifier has never seen Malaysian
misinformation. Notebook 15 found it catches 2 of 12 Malay hoaxes on the test set. This adds genuine Malaysian
hoaxes, as Sebenarnya.my (MCMC) recorded them, plus real official statements from the same years, to its training data.

FAKE  every post with a "PALSU:" section (2001-2020): the hoax headline plus the PALSU section, built and cleaned by
      the same function as the evaluation hoaxes (build_evaluation_set.hoax_item: framing words removed, the
      official correction never included). Scam/impersonation warnings are excluded, as in the evaluation dataset.
REAL  official explanations from the same years, so the two classes differ in truthfulness and not in era or topic:
      - "PENJELASAN:" posts (2013-2020): the agency's explanation, without the fact-checker's opening line
        ("X memperjelaskan dakwaan bahawa ... sepertimana yang tular") and without the post title (the title is the
        rumour, written as a question);
      - plain official statements (build_evaluation_set.fact_item) dated up to 2020. Later statements are left out:
        all hoaxes are from 2020 or earlier, and 425 of the 506 statements are from 2025-2026, so including them would
        teach the model that recent topics are real.
      The leading "Menurut kenyataan <agency>:" line (the site's republishing frame) is removed, and each real item
      is cut to its first 40 words (the hoaxes have a median of 25 words, 90% at most 39), so length and framing do
      not separate the classes. Items whose first 40 words contain debunk wording (DEBUNK_WORDS: "palsu",
      "tidak benar", "dakwaan", ...) are left out, so the model cannot learn "denial words = real".

Held out (never trained on):
  1. the 49 Sebenarnya.my items of the evaluation dataset (dev AND test), by post;
  2. near-duplicates of ANY Malay evaluation article (124, dev and test): TF-IDF cosine similarity >= 0.25 between
     the texts, or >= 0.45 between the post title and the article title. Recycled hoaxes are re-posted with new
     wording (e.g. the IMEI-monitoring hoax appears in 5 posts), and a PENJELASAN post can be the correction of an
     evaluation hoax; the thresholds were set by reading the closest pairs, before any model was trained.
Also: at least 10 words; detected language Malay; near-duplicates inside the training data (similarity >= 0.8) are
reduced to the earliest post, so cross-validation folds do not share copies.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.build_evaluation_set import (  # noqa: E402
    DEBUNK_WORDS, META, SCAM, SNAPSHOT, fact_item, hoax_item, post_text, slug)
from src.language.detector import detect_language  # noqa: E402
from src.pipeline import count_words  # noqa: E402

EVAL = ROOT / "data" / "eval" / "evaluation_articles.csv"
OUT = ROOT / "data" / "processed" / "sebenarnya_training.csv"
OUT_EXCLUDED = ROOT / "data" / "processed" / "sebenarnya_training_excluded.csv"

MIN_WORDS = 10
REAL_WORDS = 40              # real items are cut to their first 40 words
LAST_YEAR = "2020"           # the last year with PALSU hoaxes
EVAL_TEXT_SIM = 0.25         # held out if this similar to any Malay evaluation article ...
EVAL_TITLE_SIM = 0.45        # ... or if the post title is this similar to its title
DUP_SIM = 0.8                # near-duplicates inside the training data

LEAD_LINE = re.compile(r"(?i)^(Menurut|Merujuk)\b[^\n]{0,120}:$")
LEAD_PHRASE = re.compile(r"(?i)^(Menurut|Merujuk)( kepada)? (kenyataan|kenytaan)( media| rasmi)?[^,:\n]{0,100}[,:]\s*")
FRAME_LINE = re.compile(r"(?i)memperjelas|menjelaskan|penjelasan")


def first_words(text, n):
    return " ".join(text.split()[:n])


def explanation_item(post):
    """The official explanation of a PENJELASAN post (without the fact-checker's opening line), or None."""
    m = re.match(r"(?is)^\s*PENJELASAN\s*:\s*(.*)$", post_text(post["html"]))
    if not m:
        return None
    body = re.sub(r"(?is)\n\s*SUMBER\s*:.*$", "", m.group(1))
    paras = [x.strip() for x in body.split("\n") if x.strip()]
    if not paras or not FRAME_LINE.search(paras[0]):
        return None
    rest = [LEAD_PHRASE.sub("", x) for x in paras[1:] if not META.fullmatch(x) and not LEAD_LINE.fullmatch(x)]
    return {"title": "", "text": "\n".join(x for x in rest if x)}


def statement_item(post):
    """A plain official statement (fact_item) without the 'Menurut kenyataan <agency>:' line, or None."""
    item = fact_item(post)
    if item is None:
        return None
    lines = [x.strip() for x in item["text"].split("\n") if x.strip()]
    lines = [LEAD_PHRASE.sub("", x) for x in lines if not LEAD_LINE.fullmatch(x)]
    return {"title": "", "text": "\n".join(x for x in lines if x)}


def candidates(posts):
    rows = []
    for p in posts:
        year = p["date"][:4]
        for kind, label, fn in [("hoax", 0, hoax_item), ("explanation", 1, explanation_item),
                                ("statement", 1, statement_item)]:
            item = fn(p)
            if item is None:
                continue
            text = f"{item['title']}\n{item['text']}".strip() if label == 0 else first_words(item["text"], REAL_WORDS)
            reason = ""
            if label == 0 and SCAM.search(text):
                reason = "scam / impersonation warning"
            elif label == 1 and year > LAST_YEAR:
                reason = f"statement after {LAST_YEAR} (no hoaxes from these years)"
            elif label == 1 and DEBUNK_WORDS.search(text):
                reason = "debunk wording in the first 40 words"
            elif count_words(text) < MIN_WORDS:
                reason = f"fewer than {MIN_WORDS} words"
            rows.append({"slug": slug(p["link"]), "date": p["date"][:10], "kind": kind, "label": label,
                         "post_title": p["title"], "text": text, "n_words": count_words(text), "reason": reason})
    return pd.DataFrame(rows)


def similarity(a, b, vec):
    return (vec.transform(a) @ vec.transform(b).T).toarray()


def main():
    posts = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    df = candidates(posts)
    ev = pd.read_csv(EVAL).fillna({"title": "", "url": ""})
    ms = ev[ev.lang == "ms"]
    eval_posts = set(ms.url[ms.url != ""].map(slug))

    # 1. the evaluation items themselves
    df.loc[df.slug.isin(eval_posts) & (df.reason == ""), "reason"] = "evaluation item (held out)"
    # 2. near-duplicates of any Malay evaluation article (dev and test)
    ms_text = (ms.title + "\n" + ms.text).tolist()
    vec = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True).fit(df.text.tolist() + ms_text)
    s_text = similarity(df.text, ms_text, vec)
    s_title = similarity(df.post_title, ms.title.tolist(), vec)
    df["eval_text_sim"], df["eval_title_sim"] = s_text.max(1).round(3), s_title.max(1).round(3)
    df["nearest_eval_id"] = ms.id.values[s_text.argmax(1)]
    near = (df.eval_text_sim >= EVAL_TEXT_SIM) | (df.eval_title_sim >= EVAL_TITLE_SIM)
    df.loc[near & (df.reason == ""), "reason"] = "near-duplicate of an evaluation article (held out)"
    # 3. language
    keep = df.reason == ""
    df.loc[keep, "lang"] = [detect_language(t).lang for t in df.text[keep]]
    df.loc[keep & (df.lang != "ms"), "reason"] = "not detected as Malay"
    # 4. near-duplicates inside the training data: keep the earliest post
    for label in (0, 1):
        idx = df.index[(df.reason == "") & (df.label == label)]
        idx = df.loc[idx].sort_values("date").index
        sim = similarity(df.text[idx], df.text[idx], vec)
        np.fill_diagonal(sim, 0)
        for j in range(len(idx)):
            if (sim[j, :j] >= DUP_SIM).any() and (df.loc[idx[:j][sim[j, :j] >= DUP_SIM], "reason"] == "").any():
                df.loc[idx[j], "reason"] = "near-duplicate of an earlier training post"

    train = df[df.reason == ""][["slug", "date", "kind", "label", "text", "n_words", "eval_text_sim"]]
    excluded = df[df.reason != ""][["slug", "date", "kind", "label", "reason", "eval_text_sim", "eval_title_sim",
                                    "nearest_eval_id", "post_title", "text"]]
    assert not train.slug.isin(eval_posts).any()
    assert (train.eval_text_sim < EVAL_TEXT_SIM).all()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    train.to_csv(OUT, index=False)
    excluded.to_csv(OUT_EXCLUDED, index=False)
    print(f"saved {OUT}: {len(train)} items")
    print(train.groupby(["label", "kind"]).agg(items=("text", "size"), median_words=("n_words", "median"),
                                                first=("date", "min"), last=("date", "max")))
    print("\nexcluded:")
    print(excluded.groupby(["kind", "reason"]).size().to_string())


if __name__ == "__main__":
    main()
