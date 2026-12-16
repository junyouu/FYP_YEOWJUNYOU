"""Build the evaluation dataset (data/eval/evaluation_articles.csv): 345 published articles, split into dev and test.

    python scripts/evaluation/build_evaluation_set.py            # needs data/raw/sebenarnya_posts.json
    python scripts/evaluation/fetch_sebenarnya.py                # (downloads that snapshot first)

Version 3 evaluated 345 articles, 100 of which were written for the evaluation. This set replaces those 100 with
published text, so every article comes from a real outlet or fact-checker:

  the 245 published articles of data/eval/real_world_articles.csv, unchanged (same ids, same dev/test split)
    politifact   120 English articles (60 real, 60 fake), FakeNewsNet / PolitiFact
    my_en_news    50 real English news articles from Malaysian outlets
    my_ms_news    75 real Malay news articles from Malaysian outlets
  + 51 more PolitiFact articles (25 real, 26 fake), not used before
  + 49 Malay items from Sebenarnya.my, the Malaysian government's fact-checking portal (MCMC):
    sebenarnya   24 FAKE: hoaxes that Sebenarnya.my rated PALSU (false). Its older posts (2014-2020) begin with a
                 "PALSU:" section that describes, and often quotes, the viral message, then a "SEBENARNYA:" section
                 with the official explanation. The item is the hoax headline plus the PALSU section; the
                 explanation is never included.
                 25 REAL: plain official statements that Sebenarnya.my republished (e.g. "Menurut JPJ: ...").

Why Sebenarnya.my: no published full-text Malay fake *articles* exist. Malay misinformation in Malaysia spreads as
WhatsApp messages, posters and videos, and fact-checkers publish the rebuttal, not the hoax. AFP's Malay site
(semakanfakta.afp.com) refuses automated access, MyCheck has no public archive, and the Malaya "fake news" corpus
is translated from English (the source of the training corpus) or contains only the 11-word headlines.

Cleaning of the hoax items (mechanical, listed here so it can be checked): metadata lines ("Sumber gambar: ...",
"Versi Terkini. Tular: ...", "Gambar hiasan") are removed; the fact-checker's opening frame ("Tular di media sosial
dakwaan bahawa ...", "Tersebar luas sebuah mesej ...") and the words "kononnya"/"kononya" ("supposedly") are
removed, because they announce that a claim is disputed; the trailing "?" of the headline is dropped. The claim
itself is not reworded. Items that are impersonation/scam warnings rather than claims are excluded, and the
remaining candidates were screened by hand (MANUAL_EXCLUDE, with the reason).

Filters: PolitiFact as before (80-1,500 words). Sebenarnya.my items: at least 50 words (the system's own minimum,
MIN_ARTICLE_WORDS; the written articles they replace had 50-100 words), statements at most 150 words so both classes
have a similar length; detected language must be Malay. New items are split dev / test 50/50, stratified by subset
and label (seed 42).
"""
import html
import json
import re
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from scripts.evaluation.build_real_world_set import JUNK, POLITIFACT, clean, key, usable  # noqa: E402
from src.config import MIN_ARTICLE_WORDS, RANDOM_STATE  # noqa: E402
from src.language.detector import detect_language  # noqa: E402
from src.pipeline import count_words  # noqa: E402

PUBLISHED = ROOT / "data" / "eval" / "real_world_articles.csv"
SNAPSHOT = ROOT / "data" / "raw" / "sebenarnya_posts.json"
OUT = ROOT / "data" / "eval" / "evaluation_articles.csv"
N_NEW = {"politifact": (25, 26), "sebenarnya": (25, 24)}   # (real, fake); only 24 hoaxes pass the screening
MAX_WORDS = 1500

META = re.compile(r"(?im)^\s*(Versi (Terkini|Terdahulu).*|Sumber( gambar)?\s*:.*|Gambar hiasan.*|Tular\s*:.*|"
                  r"Gambar (sekadar )?hiasan.*)$")
FRAME = re.compile(
    r"(?i)^(Tular|Tersebar( luas)?|Viral|Hangat diperkatakan|Heboh|Terdapat)\b[^.:]{0,140}?"
    r"\b(dakwaan|mesej|hantaran|berita|video|gambar|audio|poster|laporan|kenyataan|artikel|maklumat|infografik|surat)\b"
    r"[^.:]{0,80}?\b(kononnya|kononya|bahawa|mendakwa|menyatakan|berkenaan|mengenai|yang)\b\s*((kononnya|kononya|"
    r"bahawa)\s*)*[,:]?\s*")
RECYCLED = re.compile(r"(?i)^((Dikitar semula|Hangat diperkatakan|Tular|Tersebar( luas)?)( dan ditokok tambah)?"
                      r"( di (media|laman) sosial)?,?\s*((yang mendakwa|dakwaan|berkenaan)\s*)?(bahawa\s*)?)")
LEADS = re.compile(r"(?i)\b((Kandungan|Isi) (mesej|hantaran)( yang tular)?( tersebut| itu)?( adalah)? (seperti|berbunyi)"
                   r"( (berikut|di bawah))?\s*:?|Mesej (tular )?(tersebut|itu) (berbunyi|adalah seperti berikut)\s*:?)\s*")
SUPPOSEDLY = re.compile(r"(?i)\b(kononnya|kononya)\s*")
SCAM = re.compile(r"(?i)menggunakan nama|penipuan|akaun palsu|menyamar|laman sesawang palsu|e-?mel palsu|pancingan|"
                  r"phishing|tawaran (kerja|jawatan)|iklan jawatan|scam")
DEBUNK_WORDS = re.compile(r"(?i)palsu|tidak benar|dakwaan|dakwa|tular|mengelirukan|penipuan|menafikan|\bnafi|waspada|"
                          r"berhati-hati|scam|menyamar|kononnya|kononya|memperjelas|penjelasan|sebenarnya|viral|"
                          r"tersebar")
# Hand screening of the hoax candidates (link slug -> reason), done once after reading all 39 candidates and before
# any system result was seen. Rules: one post per recycled hoax (the first), no post whose PALSU section already
# contains the official correction, no leftover fact-checker scaffolding, no scam/impersonation.
_RECYCLED = "same hoax as an earlier post (recycled); the first post is kept"
MANUAL_EXCLUDE = {
    "nombor-imei-serta-perbualan-media-sosial-rakyat-malaysia-dipantau-pihak-berkuasa": _RECYCLED,
    "mcmc-dan-kdn-merakam-serta-memantau-semua-panggilan-telefon-dan-perbualan-media-sosial-rakyat-malaysia": _RECYCLED,
    "pihak-berkuasa-merakam-dan-memantau-panggilan-telefon-perbualan-media-sosial-dan-nombor-imei-rakyat-malaysia":
        _RECYCLED,
    "pihak-berkuasa-rakam-dan-pantau-panggilan-telefon-perbualan-media-sosial-dan-nombor-imei-rakyat-malaysia":
        _RECYCLED,
    "terdapat-peraturan-komunikasi-baharu-oleh-kerajaan": _RECYCLED,
    "kkm-nasihat-nestle-malaysia-tarik-balik-produk-mi-segera-maggi-di-pasaran": _RECYCLED,
    "penolong-ketua-urus-setia-kpn-bukit-aman-keluarkan-amaran-berkenaan-kes-penjualan-organ-manusia-dan-perogol-"
    "bersiri": _RECYCLED,
    "terdapat-amaran-dikeluarkan-oleh-penolong-ketua-urus-setia-kpn-berkenaan-kes-penjualan-organ-manusia-dan-"
    "perogol-bersiri": _RECYCLED,
    "empat-bandar-di-malaysia-tersenarai-antara-10-bandar-berbahaya-di-rantau-asia": _RECYCLED,
    "banjir-di-perlis-kerana-semua-pintu-empangan-timah-tasoh-dibuka-sekaligus":
        "the PALSU section already quotes the official correction",
    "sekumpulan-lelaki-serang-jemaah-sebuah-masjid-di-taman-permai-berhubung-isu-azan-subuh":
        "leftover fact-checker text ('Versi 1: Versi 2: ...', the message versions were images)",
    "mesej-derma-tabung-bencana-gempa-bumi-nadma-yang-dikeluarkan-oleh-pihak-nadma-boleh-disalurkan-kepada-akaun-"
    "bank-kerjasama-rakyat-malaysia-berhad-dan-dikecualikan-cukai": "donation scam, not a news claim",
    "biupa-melantik-individu-bagi-menguruskan-pencalonan-dan-pengurniaan-dkbp-persekutuan":
        "impersonation of an appointment process (scam), not a news claim",
}


def post_text(raw_html):
    t = re.sub(r"<br\s*/?>|</p>|</div>|</li>|</h\d>", "\n", raw_html)
    t = html.unescape(re.sub(r"<[^>]+>", "", t))
    return re.sub(r"\n\s*\n+", "\n", re.sub(r"[ \t\xa0]+", " ", t)).strip()


def hoax_item(post):
    """The hoax as the fact-checker recorded it (headline + PALSU section, framing removed), or None."""
    m = re.search(r"(?is)^\s*PALSU\s*:?\s*\n?(.*?)\n\s*SEBENARNYA\s*:", post_text(post["html"]))
    if not m:
        return None
    sec = re.sub(r"\n+", "\n", META.sub("", m.group(1))).strip()
    sec = LEADS.sub("", SUPPOSEDLY.sub("", RECYCLED.sub("", FRAME.sub("", sec, count=1), count=1))).strip()
    sec = sec[:1].upper() + sec[1:]
    title = html.unescape(post["title"]).strip().rstrip("?").strip()
    return {"title": title, "text": sec}


def fact_item(post):
    """A plain official statement (no debunk wording), or None."""
    title = html.unescape(post["title"]).strip()
    if title.endswith("?"):
        return None
    body = re.sub(r"(?is)\n\s*SUMBER\s*:.*$", "", post_text(post["html"]))
    body = re.sub(r"(?im)^\s*(Gambar hiasan.*|Sumber( gambar)?\s*:.*)$", "", body)
    body = re.sub(r"(?i)^\s*(PENJELASAN|SEBENARNYA|MAKLUMAN)\s*:\s*", "", body.strip()).strip()
    title = re.sub(r"(?i)^Makluman\s*:\s*", "", title)
    if DEBUNK_WORDS.search(f"{title} {body}"):
        return None
    return {"title": title, "text": re.sub(r"\n+", "\n", body)}


def slug(link):
    return link.rstrip("/").rsplit("/", 1)[-1]


def sebenarnya_candidates():
    posts = json.loads(SNAPSHOT.read_text(encoding="utf-8"))
    fakes, facts = [], []
    for p in posts:
        for kind, fn, bucket in [("fake", hoax_item, fakes), ("real", fact_item, facts)]:
            item = fn(p)
            if item is None:
                continue
            full = f"{item['title']}\n{item['text']}"
            n = count_words(full)
            if kind == "fake" and SCAM.search(full):
                continue
            if n < MIN_ARTICLE_WORDS or n > (150 if kind == "real" else MAX_WORDS) or JUNK.search(full[:600]) \
                    or detect_language(full).lang != "ms":
                continue
            bucket.append({**item, "n_words": n, "url": p["link"], "slug": slug(p["link"]), "date": p["date"][:10]})
    return pd.DataFrame(fakes), pd.DataFrame(facts)


def main(show=False):
    base = pd.read_csv(PUBLISHED).fillna({"title": "", "url": ""})
    used = set(base.text.map(key))
    rows = []

    # PolitiFact: 25 real + 25 fake not used before (same filters as build_real_world_set.py)
    pf = pd.concat([pd.read_parquet(f, columns=["text", "label"]) for f in sorted(POLITIFACT.glob("*.parquet"))])
    pf["label"] = 1 - pf["label"]
    pf["text"] = pf.text.map(clean)
    pf = pf[~pf.text.map(key).duplicated()]
    pf = pf[~pf.text.map(key).isin(used)]
    ok = pf.text.map(lambda t: usable("", t, "en"))
    pf = pf[ok.str[0]].assign(n_words=ok[ok.str[0]].str[1])
    n_real, n_fake = N_NEW["politifact"]
    for label, n in [(1, n_real), (0, n_fake)]:
        part = pf[pf.label == label].sample(n, random_state=RANDOM_STATE + 1)
        start = int((base.subset == "politifact").sum() / 2)
        for i, r in enumerate(part.itertuples(), start + 1):
            rows.append({"id": f"pf-{'real' if label else 'fake'}-{i:02d}", "subset": "politifact", "lang": "en",
                         "label": label, "title": "", "text": r.text, "n_words": r.n_words,
                         "source": "PolitiFact via FakeNewsNet", "url": "",
                         "basis": f"PolitiFact fact-check label ({'real' if label else 'fake'}), FakeNewsNet dataset"})

    # Sebenarnya.my: 25 hoaxes + 25 official statements
    fakes, facts = sebenarnya_candidates()
    if show:
        for r in fakes.sort_values("date").itertuples():
            print(f"\n== {r.slug} ({r.date}, {r.n_words} w)\n{r.title}\n{r.text}")
        print(f"\n{len(fakes)} hoax candidates, {len(facts)} statement candidates")
        return
    fakes = fakes[~fakes.slug.isin(MANUAL_EXCLUDE)]
    n_real, n_fake = N_NEW["sebenarnya"]
    fake_part = fakes.sample(n_fake, random_state=RANDOM_STATE)
    old_facts = facts[facts.date < "2025"]                       # closest in time to the hoaxes (2014-2020)
    fact_part = old_facts.sample(min(n_real, len(old_facts)), random_state=RANDOM_STATE)
    if len(fact_part) < n_real:
        fact_part = pd.concat([fact_part, facts[facts.date >= "2025"].sample(n_real - len(fact_part),
                                                                              random_state=RANDOM_STATE)])
    for label, part, tag in [(0, fake_part, "hoax"), (1, fact_part, "fact")]:
        for i, r in enumerate(part.sort_values("date").itertuples(), 1):
            rows.append({"id": f"ms-{tag}-{i:02d}", "subset": "sebenarnya", "lang": "ms", "label": label,
                         "title": r.title, "text": r.text, "n_words": r.n_words, "source": "sebenarnya.my", "url": r.url,
                         "basis": (f"rated PALSU (false) by Sebenarnya.my ({r.date})" if label == 0 else
                                   f"official statement republished by Sebenarnya.my ({r.date})")})

    new = pd.DataFrame(rows)
    new["split"] = "test"
    for _, g in new.groupby(["subset", "label"]):
        new.loc[g.sample(frac=0.5, random_state=RANDOM_STATE).index, "split"] = "dev"
    df = pd.concat([base, new], ignore_index=True)
    df = df[["id", "subset", "lang", "label", "split", "title", "text", "n_words", "source", "url", "basis"]]
    assert df.id.is_unique and len(df) == 345
    OUT.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"saved {OUT}: {len(df)} articles")
    print(df.groupby(["subset", "lang", "label", "split"]).size().unstack())


if __name__ == "__main__":
    main(show="--show" in sys.argv)
