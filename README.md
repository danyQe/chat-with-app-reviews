



# Product feedback insights pipeline

https://github.com/user-attachments/assets/03a3435e-1f1a-46af-bd2c-de106feaf9cc

Turns app reviews into themes, trends and cited summaries, using Python, PostgreSQL and an LLM.
Covers Workday, DoorDash Dasher and Okta Verify, with a dashboard and a chat for each.

**Main finding:** from August 2023 to November 2024, 51% of low-rated Workday reviews mention
logging in, against 11% of high-rated ones. Reviews about pay average 3.27 stars, but 1.68 when they
also mention logging in. Themes are assigned by models, so these are estimates. See
[insights](reports/insights.md), [how the models were tested](reports/evaluation.md) and
[data quality](reports/data_quality.md).

![Dashboard: share of low and high-rated reviews per theme](docs/dashboard.png)

## Run it

Needs Python 3.11+ and Docker.

```
docker compose up -d --wait
pip install -r requirements.txt
python src/load.py data/workday-okta-dasher-reviews-2023plus.csv --source google_play
python src/quality_report.py
python -m pytest
```

Put the CSV in `data/` first. To use your own PostgreSQL (with pgvector) instead of Docker,
set `DATABASE_URL`, e.g. `postgresql://user:password@localhost:5432/feedback`.

## Label, analyse and summarise

```
python src/classify.py
python src/insights.py
python src/summarise.py login_access --dry-run
python src/summarise.py login_access --start 2023-08-01 --end 2024-11-30
python src/ask.py "How do users react to login problems?" --dry-run
python src/ask.py "What goes wrong with navigation?" --product "DoorDash - Dasher"
```

`classify.py` needs the labelled corpus in `data/` and stores themes and embeddings for
every app. `insights.py`
writes `reports/insights.md` from SQL alone. `summarise.py` sends up to 10 reviews to an LLM hosted
by NVIDIA, so it needs an `NVIDIA_API_KEY` (free at build.nvidia.com); `--dry-run` prints the prompt without calling it. Every number in a
summary comes from SQL, and a finding that cites a review it was not given is rejected, as is any
percentage or review count the LLM gives itself. Summaries are cached. Set `SUMMARY_MODEL` to change the model, and
`LLM_BASE_URL` to use another service with an OpenAI-style API.

## Dashboard

```
streamlit run src/app.py
```

Choose an app to see its themes, trends, reviews and summaries. Run `classify.py` first. You can also
search the reviews and download them as CSV. The chat and new summaries need an `NVIDIA_API_KEY`.
Saved summaries open without one.

### How the chat finds its answer

1. The LLM turns the question into themes, search words, a rating filter and dates.
2. Reviews are searched twice: among those the classifier gave each theme, and among all reviews,
   because the classifier misses some. Each search combines meaning (embeddings) and words.
3. SQL counts the themes. The LLM sees the classifier's labels and these figures, but may not state
   any figure. The app shows them in a table instead.
4. The LLM answers from up to 12 reviews. An answer that cites a review it was not given is rejected.

## Evaluate the classifiers

```
python src/evaluate.py
```

Compares TF-IDF with sentence embeddings, scores the keyword rules and writes
`reports/evaluation.md`. It needs the labelled corpus and `data/labels/`, but no database. The
first run downloads the embedding model (about 90 MB) and embeds locally. Later runs reuse the
cached embeddings. Add `--skip-embeddings` to run without the model; that report goes to
`reports/evaluation_tfidf_only.md`. Each run also writes `reports/theme_quality.json`, which the
dashboard uses to say how reliable each theme is.

## Tests

`python -m pytest` uses invented reviews. The database tests create and replace a database called
`feedback_test` on the same server, and are skipped if no server is running.

## How it works

| File | Purpose |
| --- | --- |
| `sql/schema.sql` | Tables, constraints and the `monthly_ratings` view |
| `src/adapters.py` | Converts each source to one shared set of columns |
| `src/cleaning.py` | Checks and cleans rows, and creates review IDs |
| `src/load.py` | Loads a file in one transaction; reruns add nothing |
| `src/quality_report.py` | Writes `reports/data_quality.md` |
| `src/classify.py` | Labels reviews and stores themes and embeddings |
| `src/insights.py` | Writes `reports/insights.md` |
| `src/summarise.py` | Cited, cached LLM summary of one theme |
| `src/app.py` | Streamlit dashboard |
| `src/products.py` | Themes, default period and example questions of each app |
| `src/ask.py` | The chat: plans a search, finds reviews, answers with citations |
| `src/llm.py` | Calls the LLM and checks its answers |
| `src/themes.py` | Text normalisation and keyword rules for the app-specific themes |
| `src/baseline.py` | First TF-IDF baseline |
| `src/evaluate.py` | Compares the classifiers on held-out Workday and Dasher reviews |

- Rows with a bad date, bad rating or missing product go to `quarantine` with every reason.
- Emails and phone numbers are masked. Names are not detected.
- Reviews of five words or fewer are kept for ratings and flagged `is_low_detail`.
- The source has no review ID, so one is built from product, date, rating and text.

## Data

Filtered from [Play Market 2025 – 1M Reviews, 500+ Titles](https://www.kaggle.com/datasets/dmytrobuhai/play-market-2025-1m-reviews-500-titles)
by Dmytro Buhai (MIT; not intended for commercial use). The review text is not included here.

## Limitations

- The keyword rules for Dasher and Okta Verify are untested, and so is every label on Okta Verify: no
  hand-labelled reviews exist for them. The dashboard says so next to each theme.
- The general labels are weaker on Dasher than on Workday, above all ease of use (F1 0.52 against 0.80).
- Review volume jumps sharply for some products, so rating trends may reflect how reviews were
  collected. The quality report lists the affected months.
- Language is declared per source, not detected. A few reviews are not in English.
- The data ends in April 2025.
