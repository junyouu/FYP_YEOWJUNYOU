# Bilingual Misinformation Detection (English and Malay)

A system that checks whether an online news article in English or Malay is likely **real** or **fake**. It combines:

1. a **content classifier**, which judges how the article is written, and
2. **evidence checking**, which searches trusted sources for the article's key claims and tests whether they support or contradict them.

The result is a verdict (True / False / Uncertain) with an explanation and the evidence behind it, shown in a web dashboard.

Live demo with four saved examples: https://fyp-misinfo-demo.vercel.app
The demo shows saved results only. To check new articles, run the full system locally (see below).

---

## How it works

```
article ─► language detection (EN / MS)
        ─► content classifier (English or Malay model)                        ─► P  (probability real)
        ─► claim extraction (3 most check-worthy sentences)
             each claim ─► evidence retrieval (news search, fact-checkers, Malay search)
                        ─► semantic matching ─► NLI (supports / contradicts / neutral)
                        ─► source credibility
                        ─► figure check (numbers in the claim vs the source)
           combine claims                                                     ─► E  (evidence score)
        ─► fusion: Final = 0.45·P + 0.55·E  ─► verdict + explanation
```

Main models (downloaded from Hugging Face on first run):

| Job | Model |
|---|---|
| NLI | `joeddav/xlm-roberta-large-xnli` |
| Translation | `facebook/nllb-200-distilled-600M` |
| Semantic matching | `sentence-transformers/paraphrase-multilingual-mpnet-base-v2` |
| Content classifiers | TF-IDF + logistic regression (`models/*.joblib`) |

## Results

The test half of the evaluation set has 173 published articles (111 English, 62 Malay), scored once per system.

| System | Test accuracy | Notes |
|---|---|---|
| v1 | — | original system |
| v2 | 72.3% | fallback |
| v3 | 74.0% (128/173) | Malay classifier also trained on Sebenarnya.my hoaxes |
| **final** | **75.7% (131/173)** | v3 + clause-level NLI, English claims also searched in Malay, figure check |

**Ablation of the final system on test** ([reports/v13/](reports/v13/)), with exact McNemar tests against the full system:

| System | Accuracy | McNemar p |
|---|---|---|
| Full final system | 75.7% | — |
| Classifier only | 74.0% | 0.51 |
| Evidence only | 57.2% | 0.0003 |

Evidence adds a small, non-significant gain over the classifier. Its main value is explainability: it shows the sources behind each verdict.

---

## Requirements

- Python 3.14 (tested). Packages are in `requirements.txt`; `scikit-learn==1.8.0` is pinned because the saved models were fitted with it.
- About 8 GB of free RAM and about 6 GB of disk space for the models. A GPU isn't needed.
- An internet connection, used for evidence search.
- Optional: a Google Fact Check Tools API key in the environment variable `GOOGLE_FACTCHECK_API_KEY`. Without it, that one source is skipped.

```bash
pip install -r requirements.txt
```

## Running

**Dashboard (recommended)**

```bash
python -m uvicorn api.main:app --port 8000
```

Open http://localhost:8000, paste an article (50–5,000 words, with the headline on the first line), or pick one of the examples. The first start takes a few minutes while the models download and load. Checking one article usually takes under a minute.

To run an older version, set `FYP_SYSTEM_VERSION` to `v1`, `v2` or `v3` before starting the dashboard. The default is `final`.

**API endpoints**

| Method | Path | Purpose |
|---|---|---|
| POST | `/verify` | `{"article": "..."}` → verdict, scores, explanation, evidence |
| GET | `/system` | active version and settings |
| GET | `/stats` | counts of past requests (stored in `logs/requests.sqlite3`) |
| GET | `/health` | health check |

**Command line**

```bash
python -m src.pipeline --file article.txt
```

**Tests**

```bash
pytest -m "not slow and not network"   # fast unit tests
pytest                                   # everything (loads models, needs internet)
```

---

## Project layout

```
api/            FastAPI app and the dashboard (static/)
src/            the system
  config.py       all settings and system versions (v1, v2, v3, final)
  pipeline.py     connects all components
  language/  classifier/  claims/  retrieval/  matching/  nli/  credibility/  fusion/
  preprocessing/  training/
models/         trained content classifiers (.joblib)
data/           raw, processed and evaluation data, plus the retrieval cache
notebooks/      01–27: data, training, tuning and evaluation, in order
scripts/        preprocessing, data understanding and evaluation scripts
reports/        results and figures from the notebooks and scripts (v3 … v13 follow the versions)
tests/          unit and integration tests
deploy/         static Vercel demo (build_vercel_demo.py builds deploy/vercel_demo/)
logs/           request log of the dashboard
```

### Notebooks

| Notebooks | Topic |
|---|---|
| 01–03 | English (WELFake) classifier: baseline, validation, tuning |
| 04–06 | Malay classifier: baseline, validation, tuning |
| 07–09 | language detection, evidence pipeline, end-to-end evaluation |
| 10–11 | removing source style (English) and cleaning the Malay corpus |
| 12–15 | system improvements, Version 2 and 3 evaluations |
| 16–17 | Malay hoax-trained classifier (v3): dev, then test |
| 18–21 | follow-up experiments: v3 dataset, per-language fusion, retrieval analysis, NLI |
| 24–27 | final system: clause-level NLI and figure check, dev then test |

Notebooks 13, 14 and 18–19 are experiments that weren't adopted. Some cells in notebook 15 need code from the removed `archive/` folder, so those cells can't be re-run; their saved outputs are still valid.

## Data

`data/raw/` and `data/processed/` (about 1.5 GB) are not in this repository because they exceed GitHub's file limits. The system runs without them, because the trained classifiers are in `models/`. You only need them to re-run preprocessing or training (notebooks 01–06, 10–11 and 16):

- `data/raw/WELFake_Dataset.csv`: the WELFake dataset (Kaggle)
- `data/raw/Malay.csv`: the Malay fake-news corpus
- `data/raw/politifact/`: the PolitiFact parquet files

Running the preprocessing scripts in `scripts/preprocessing/` rebuilds `data/processed/`. The evaluation set (`data/eval/`) and the evidence cache (`data/cache/`) are included.

## Evaluation protocol

- **Training set**: used to fit the classifiers, with cross-validation folds (validation) for model selection.
- **Evaluation set** (`data/eval/evaluation_articles.csv`): split into a **dev** half, used for all tuning, and a **test** half, used only to report final results.
- Every test-set result was run once, after the version had been frozen on dev.

Label convention: `1` = real, `0` = fake.

## Limitations

- Designed for full news articles; short posts or single claims aren't supported (minimum 50 words).
- Only English and Malay.
- Evidence search depends on live websites, so results can change slightly between runs.
- The full system needs about 8 GB of RAM, so free hosting can't run it. That's why the online demo shows saved results only.
