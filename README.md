# Personalized Nearby Restaurant Ranking with Learned Models and Review Text

CS 412 Machine Learning course project — Kareem Muftee (NetID `kmuft3`), working alone.

People sort nearby restaurants by star rating, which ignores personal taste. Given a
user's past Yelp reviews, this project ranks the restaurants near where they usually
eat and checks whether the restaurant they actually visit next and rate highly appears
near the top.

## Task setup

- **Data**: [Yelp Open Dataset](https://www.yelp.com/dataset), restaurants in one city.
- **Split**: by date, no future leakage. Train queries from 2018-07-01 to 2019-01-01,
  test queries from 2019-01-01 to 2019-07-01. Every feature for a split is computed
  only from reviews written strictly before that split's period start.
- **Query**: one eligible user (>= 5 prior restaurant reviews). Candidates are all
  restaurants with at least one pre-period review within 3 km of the median location
  of the user's history, minus the ones they already reviewed.
- **Positive**: the user's first review in the period with >= 4 stars at a restaurant
  they had not reviewed before. Exactly one positive per query.
- **Metrics**: Hit@10, NDCG@10, MRR, with a tie-aware rank
  (`1 + #strictly better + 0.5 * #tied`).

## Models

1. **Star rating baseline** — mean pre-cutoff rating, tie-broken by review count.
2. **Matrix factorization** — biased MF (`mu + b_u + b_i + p_u . q_i`), 32 factors,
   written from scratch in numpy and trained with minibatch SGD.
3. **LightGBM LambdaRank** — distance, recomputed rating/popularity, price fit and
   cuisine match with the user's history.
4. **LightGBM + DistilBERT review embeddings** — *remaining work for the final report.*

## Running it

```bash
python3.12 -m venv .venv && .venv/bin/pip install -r requirements.txt
# macOS also needs libomp for LightGBM: brew install libomp

# Extract only business.json and review.json from the download (~4 GB archive,
# ~5.3 GB review file), so a disk-constrained machine can cope:
.venv/bin/python src/extract_dataset.py ~/Downloads/yelp_dataset.tar --out ~/yelp_dataset

.venv/bin/python src/prepare_data.py --data-dir ~/yelp_dataset
.venv/bin/python src/run_all.py --sample-frac 0.1 --tag quick   # fast smoke run
.venv/bin/python src/run_all.py                                  # full run
.venv/bin/python src/make_report.py
cd report && tectonic -X compile report.tex --outdir .
```

## Layout

```
src/prepare_data.py   filter one city's restaurants, stream the 5 GB review file to parquet
src/features.py       build queries/candidate sets (step 2) and features (step 3)
src/models.py         star baselines, biased MF, LightGBM LambdaRank
src/evaluate.py       tie-aware rank, Hit@K / NDCG@K / MRR, analytic random baseline
src/run_all.py        orchestration, sanity checks, figures
src/make_report.py    generates report.tex and report.md from results/*.json
results/              metrics.csv, metrics.json, dataset_stats.json, split_stats.json, figures
report/               report.tex (ACM acmart sigconf), report.md, report.pdf
data/                 gitignored — Yelp data is licensed and is never committed
```

Every number in the report is read out of `results/*.json` by `src/make_report.py`,
so the report cannot drift from the run that produced it. The prose that interprets
the results lives in `report/narrative.json`.

## Leakage precautions

`business.json` is a 2022 snapshot, so its `stars`, `review_count` and `is_open`
fields describe the restaurant years after the evaluation period. They are **not
used**; ratings and review counts are recomputed from pre-cutoff reviews. `price`
and `categories` are taken from the snapshot as static attributes — a small,
deliberately stated leakage risk. `src/run_all.py` runs assertions for all of this
on every run and writes them to `results/metrics.json` under `sanity_checks`.
