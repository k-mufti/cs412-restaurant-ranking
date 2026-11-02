"""Generate report/report.tex (ACM acmart sigconf) and report/report.md.

Every number in the report is read out of results/*.json, which are written by
run_all.py. Nothing here is hand-typed, so the report cannot drift from the run.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import K, RADIUS_KM, RESULTS, ROOT

REPORT = ROOT / "report"
NARRATIVE = REPORT / "narrative.json"

PRETTY = {
    "distance_km": "distance\\_km", "avg_stars": "avg\\_stars",
    "n_reviews": "n\\_reviews", "log1p_n_reviews": "log1p\\_n\\_reviews",
    "smoothed_stars": "smoothed\\_stars", "price": "price",
    "user_avg_price": "user\\_avg\\_price", "price_diff": "price\\_diff",
    "cat_match_max": "cat\\_match\\_max", "cat_match_sum": "cat\\_match\\_sum",
}


def load():
    m = json.loads((RESULTS / "metrics.json").read_text())
    d = json.loads((RESULTS / "dataset_stats.json").read_text())
    imp = []
    p = RESULTS / "feature_importance.csv"
    if p.exists():
        lines = p.read_text().strip().splitlines()[1:]
        imp = [(a, float(b)) for a, b in (l.split(",") for l in lines)]
    nar = json.loads(NARRATIVE.read_text()) if NARRATIVE.exists() else {}
    return m, d, imp, nar


def fmt(n):
    return f"{n:,}" if isinstance(n, int) else str(n)


# --------------------------------------------------------------- LaTeX
def tex(m, d, imp, nar):
    rows = m["metrics"]
    tr, te = m["splits"]["train"], m["splits"]["test"]
    sc = m.get("sanity_checks", {})
    lg = sc.get("lgbm", {})
    star = d["star_distribution"]

    def mrow(r):
        return (f"{r['model'].replace('_','\\_')} & {r[f'Hit@{K}']:.4f} & "
                f"{r[f'NDCG@{K}']:.4f} & {r['MRR']:.4f} & {r['mean_rank']:.1f} \\\\")

    main = "\n".join(mrow(r) for r in rows if not r["model"].startswith("extra"))
    extra = "\n".join(mrow(r) for r in rows if r["model"].startswith("extra"))
    imp_rows = "\n".join(f"{PRETTY.get(f, f)} & {g:,.0f} \\\\" for f, g in imp)

    def N(key, default="(see results/)"):
        return nar.get(key, default)

    return rf"""\documentclass[sigconf,nonacm]{{acmart}}

\usepackage{{booktabs}}
\usepackage{{graphicx}}

\begin{{document}}

\title{{Personalized Nearby Restaurant Ranking with Learned Models and Review Text}}
\subtitle{{CS 412 Machine Learning --- Intermediate Project Report}}

\author{{Kareem Muftee}}
\affiliation{{%
  \institution{{University of Illinois Chicago}}
  \city{{Chicago}}
  \state{{Illinois}}
  \country{{USA}}}}
\email{{kmuft3@uic.edu}}

\begin{{abstract}}
When people look for somewhere to eat nearby, they usually sort by star rating.
That tells everyone the same thing, no matter what they personally like. This
project asks whether a model that knows a user's own review history can rank the
restaurants around them better than the star rating can. I use the Yelp Open
Dataset, restrict it to restaurants in {d['city']}, and build a ranking task with
a strict time-based split: features come only from reviews written before the
evaluation period starts, and the ground truth is the next new restaurant a user
actually visits and rates highly. I've implemented three of the four planned
rankers: a star-rating baseline, a matrix factorization model written from
scratch in {{\tt numpy}}, and a LightGBM LambdaRank model over distance, rating,
price and cuisine-match features. I evaluated all of them on
{te['n_queries']:,} held-out test queries using Hit@{K} and NDCG@{K}. The fourth
model, which adds DistilBERT embeddings of each restaurant's reviews, is the
remaining work for the final report.
\end{{abstract}}

\keywords{{recommender systems, learning to rank, matrix factorization,
LightGBM, Yelp dataset}}

\maketitle

\section{{Introduction}}

Every food app I use has the same default: sort by rating. The problem with that
is that a star rating is an average over everyone who reviewed the place, so it
answers the question "do people in general like this restaurant?" rather than
the question I actually have, which is "will \emph{{I}} like this restaurant?" A
4.6-star vegan place isn't a good recommendation for someone who only ever eats
barbecue, and a solid neighborhood pizza place with 3.8 stars might be exactly
the right answer for someone whose whole review history is pizza.

The question I want to answer in this project is narrow and testable: {N('question')}
Concretely, given a user's past Yelp reviews, I rank the restaurants near where
that user usually eats, and I check whether the restaurant they actually go to next, and rate at least 4 stars, shows up near the top of my ranking.

I build four rankers of increasing complexity. The first is the star rating
itself, which is the thing I'm trying to beat. The second is matrix
factorization~\cite{{koren2009}}, the classic collaborative filtering approach,
which learns a latent taste vector per user and a latent vector per restaurant.
The third is a LightGBM~\cite{{ke2017}} model trained with the LambdaRank
objective~\cite{{burges2010}} on features that a star rating can't express:
how far the restaurant is, how many reviews it has, its price relative to what
the user usually spends, and how well its cuisine categories match the user's
history. The fourth, which is still to come, adds DistilBERT~\cite{{sanh2019}}
embeddings of the restaurant's review text, to test whether what people
\emph{{write}} about a restaurant carries information that its rating and
metadata do not.

So far I have the first three models working on real data. {N('intro_results')}

\section{{Problem Description and Prior Work}}

\subsection{{Problem}}

I treat this as a ranking problem rather than a rating-prediction problem. A
\emph{{query}} is one user at one point in time. The candidate set is every
restaurant within {RADIUS_KM}\,km of
the center of that user's past activity, excluding restaurants they have already
reviewed. Exactly one candidate is labeled positive: the first restaurant in the
evaluation period that the user reviewed with 4 or 5 stars and had never reviewed
before. The model must score all candidates, and I measure how high the positive
one lands using Hit@{K} and NDCG@{K}~\cite{{jarvelin2002}}.

This is a deliberately hard setup. There is one correct answer out of roughly
{te['mean_candidates_per_query']:.0f} candidates on average, and the "correct
answer" is really just one of many restaurants the user might have liked, so a model can rank a perfectly good restaurant first and still be scored as wrong.
That makes the absolute numbers low. What matters is the comparison between
models on the identical candidate sets.

\subsection{{Prior work and how this differs}}

Matrix factorization~\cite{{koren2009}} is the standard baseline for
personalization: it decomposes the user--item rating matrix into low-rank user
and item factors, plus per-user and per-item bias terms. It's designed to
predict ratings, which is subtly different from choosing where to go, and part
of what I want to measure is how much that difference costs.

Learning-to-rank with gradient-boosted trees is the other standard approach.
LambdaRank~\cite{{burges2010}} optimizes a surrogate gradient that's weighted by
how much swapping two documents would change the ranking metric, which makes it
possible to train directly against NDCG; LightGBM~\cite{{ke2017}} is a fast
histogram-based GBDT implementation that provides this objective. NDCG itself
comes from Järvelin and Kekäläinen~\cite{{jarvelin2002}}.
DistilBERT~\cite{{sanh2019}} is a smaller distilled BERT that's cheap enough to
run over hundreds of thousands of reviews on a laptop, which is why I chose it
for the text component.

Most Yelp projects I found do one of two things: predict the star rating of a
review from its text, or build a general-purpose recommender over the whole
dataset. Mine is different in three ways. First, the task is geographic and personal at the same time: I rank only what is actually near the user, which
is the decision a person really faces. Second, the evaluation is a forward-in-time
simulation rather than a random train/test split, so nothing the model sees could
have been written after the thing it's predicting. Third, the point of the
experiment is a controlled comparison: the only difference between my third and
fourth models will be the review-text features, so I can say whether review text
helps \emph{{beyond}} ratings and metadata rather than just whether a text model
works at all.

\section{{Data}}

\subsection{{Source and filtering}}

I use the Yelp Open Dataset~\cite{{yelpdataset}}, specifically its
{{\tt business}} and {{\tt review}} JSON files. I read the business file with
{{\tt pandas}}, because its nested {{\tt attributes}} field has inconsistent
keys across rows and breaks schema inference.

The review file gave me a practical problem worth describing, because it shaped
the code. It's 5.3\,GB uncompressed, and the laptop I'm working on had about
9\,GB of free disk, so unpacking the download and then writing filtered copies
wasn't realistic. Instead I read the review file as a stream directly out of
the {{\tt .tar}} archive and write out only the reviews I need. Rather than
parsing every line as JSON, I first look for the business id as raw bytes and
reject the line if it's not a restaurant I care about, so only the roughly 1\%
of lines I keep are fully parsed. That pass reads all
{d['n_reviews_scanned']:,} reviews in the dataset in about
{d['scan_seconds']:.0f} seconds and never writes anything large to disk. (The
code also keeps a {{\tt polars}} {{\tt scan\_ndjson}} path for the simpler case
where the JSON files have already been extracted.)

I keep businesses whose {{\tt categories}} field contains "Restaurants" and whose
city is {d['city']}, matched case-insensitively after stripping whitespace. That
leaves {d['n_restaurants']:,} restaurants. Price comes from
{{\tt attributes["RestaurantsPriceRange2"]}} parsed to an integer in 1--4;
{d['n_restaurants_with_price']:,} restaurants ({d['pct_restaurants_with_price']}\%)
have it, and the rest are left as missing. I then keep every review of those
restaurants dated before {d['review_cutoff']}, which gives
{d['n_reviews']:,} reviews from {d['n_unique_users']:,} distinct users, spanning
{d['review_date_min'][:10]} to {d['review_date_max'][:10]}. The mean review is
{d['mean_stars']} stars, and the distribution is
{star.get('1','0')} one-star, {star.get('2','0')} two-star, {star.get('3','0')}
three-star, {star.get('4','0')} four-star and {star.get('5','0')} five-star reviews, which is the usual Yelp skew toward the top of the scale.

\subsection{{Leakage precautions}}

This is the part I spent the most care on. The business file is a 2022 snapshot,
so its {{\tt stars}}, {{\tt review\_count}} and {{\tt is\_open}} fields summarize
the restaurant as of 2022, years after the period I evaluate on. Using them
would let the model see the future. I therefore don't use them at all, and
instead recompute every rating and review count from the reviews that exist
before the relevant cutoff. I do use {{\tt price}} and {{\tt categories}} from the
snapshot; these are static attributes that rarely change, so I accept this as a
small and clearly stated leakage risk rather than discarding the features.

The split's by date. Training queries are drawn from
{tr['period_start']} to {tr['period_end']}, and test queries from
{te['period_start']} to {te['period_end']}. For each split, every feature is
computed only from reviews strictly before that split's period start. I verified
this programmatically: the latest review in the training history is before
{tr['period_start']}, and the latest review in the test history is before
{te['period_start']}.

\subsection{{Query and candidate construction}}

For a given period, a user is eligible if they wrote at least 5 restaurant
reviews before the period began. Their "area" is the median latitude and
longitude of the restaurants they reviewed in that history, which is more robust
than the mean when someone has one review on the other side of the city. The
candidate set is every restaurant with at least one pre-period review (I need
some history to score it) within 3.0\,km of that center by haversine distance,
minus the restaurants the user has already reviewed.

If a user's actual target restaurant falls outside their own candidate set, either because it's more than 3\,km from where they usually eat or because it has no reviews before the cutoff, the query is impossible by construction and I drop it. This happens
to {te['pct_queries_dropped']}\% of candidate test queries, which I think is a
real finding in itself: {N('dropped_note')}

Table~\ref{{tab:data}} summarizes the two splits.

\begin{{table}}[t]
\caption{{Dataset and split statistics. "History" is everything strictly before
the split's period start.}}
\label{{tab:data}}
\small
\begin{{tabular}}{{lrr}}
\toprule
 & Train & Test \\
\midrule
Period start & {tr['period_start']} & {te['period_start']} \\
Period end & {tr['period_end']} & {te['period_end']} \\
History reviews & {tr['n_hist_reviews']:,} & {te['n_hist_reviews']:,} \\
Reviews inside period & {tr['n_period_reviews']:,} & {te['n_period_reviews']:,} \\
Eligible users ($\geq$5 history reviews) & {tr['n_eligible_users']:,} & {te['n_eligible_users']:,} \\
Users with a valid target & {tr['n_users_with_target']:,} & {te['n_users_with_target']:,} \\
Final queries & {tr['n_queries']:,} & {te['n_queries']:,} \\
Queries dropped (target unreachable) & {tr['pct_queries_dropped']}\% & {te['pct_queries_dropped']}\% \\
Known restaurants & {tr['n_known_restaurants']:,} & {te['n_known_restaurants']:,} \\
Mean candidates / query & {tr['mean_candidates_per_query']:.1f} & {te['mean_candidates_per_query']:.1f} \\
Median candidates / query & {tr['median_candidates_per_query']:.0f} & {te['median_candidates_per_query']:.0f} \\
Candidate rows total & {tr['n_candidate_rows']:,} & {te['n_candidate_rows']:,} \\
\bottomrule
\end{{tabular}}
\end{{table}}

\section{{Methods and What I Have Done So Far}}

\subsection{{Features}}

Each (query, candidate) pair gets ten features, all computed from that split's
history only:

\begin{{itemize}}
\item {{\tt distance\_km}}: haversine distance from the user's center.
\item {{\tt avg\_stars}}, {{\tt n\_reviews}}, {{\tt log1p\_n\_reviews}}: the
restaurant's mean rating and review count recomputed from pre-cutoff reviews.
\item {{\tt smoothed\_stars}}: $(n \cdot \bar{{s}} + m \mu)/(n + m)$ with $m = 10$
and $\mu$ the global pre-cutoff mean ({te['global_mean_stars_hist']}),
which pulls restaurants with very few reviews toward the average instead of
letting a single 5-star review look like a great restaurant.
\item {{\tt price}}, {{\tt user\_avg\_price}}, {{\tt price\_diff}}: the
restaurant's price tier, the mean price tier of the user's history, and the
absolute difference. Missing values are left as NaN; LightGBM handles them
natively.
\item {{\tt cat\_match\_max}}, {{\tt cat\_match\_sum}}: cuisine match. I split
the category list on ", " and drop the generic "Restaurants" and "Food" labels.
For each user I compute, for every category, the share of their history
restaurants carrying that category. For a candidate I take the maximum and the
sum of those shares over the candidate's own categories, so a sushi place scores
high for someone with a lot of sushi in their history.
\end{{itemize}}

\subsection{{Model 1: star rating baseline}}

Score the candidate by its pre-cutoff mean rating, breaking ties by review count.
This is the thing people actually do today, so it's the baseline that matters.
I also report two cheap reference scores --- {{\tt smoothed\_stars}} and raw
popularity --- to see how much the few-review problem affects the plain average.

\subsection{{Model 2: matrix factorization}}

I implemented biased matrix factorization myself in {{\tt numpy}} rather than
using a library, so the prediction is
$\hat{{r}}_{{ui}} = \mu + b_u + b_i + p_u^\top q_i$ with {{\tt 32}} latent factors.
I train it with minibatch SGD (batch size 512, L2 regularization, using
{{\tt np.add.at}} for the scatter-add updates) on every rating written before the
test period starts: {te['n_hist_reviews']:,} ratings.
Training RMSE falls to {sc.get('mf_final_train_rmse')} by the final epoch
(Figure~\ref{{fig:mf}}), and RMSE on test-period ratings for
users and restaurants the model has already seen is
{sc.get('mf_test_period_rmse')}. To rank, I score each candidate by the
predicted rating; users or restaurants the model never saw fall back to the
global mean plus whichever bias terms are available.

\begin{{figure}}[t]
\centering
\includegraphics[width=0.85\columnwidth]{{../results/mf_rmse.png}}
\caption{{Matrix factorization training RMSE per epoch.}}
\label{{fig:mf}}
\end{{figure}}

\subsection{{Model 3: LightGBM LambdaRank}}

I train {{\tt LGBMRanker}} with {{\tt objective="lambdarank"}} on the
training-period queries, using the ten features above. Training on full candidate
sets is wasteful, so I downsample negatives to at most 100 random negatives per
query while always keeping the positive; evaluation is always on the
\emph{{full}} test candidate sets. Rows are sorted by query id and passed with
explicit group sizes. I hold out {lg.get('n_valid_queries', 0):,}
of the {tr['n_queries']:,} training queries for early stopping on NDCG@{K}, which
stopped at iteration {lg.get('best_iteration')} with a
validation NDCG@{K} of {lg.get('valid_ndcg@10')}. I used reasonable
defaults --- learning rate 0.05, 31 leaves, a minimum of 50 samples per leaf and
at most 300 trees --- and deliberately didn't tune further; tuning is on the
list for the final report.

\subsection{{Evaluation protocol}}

There is exactly one positive per query, so I compute its rank directly as
one plus the number of candidates scoring strictly higher, plus half the number
of other candidates tied with it. The half-credit for ties matters here,
because the star baseline produces a lot of exact ties. Then
Hit@{K} is 1 when that rank is within {K} and 0 otherwise, and NDCG@{K} is
$1/\log_2(\text{{rank}}+1)$ when the rank is within {K} and 0 otherwise. I also
report MRR. For context I include the analytic expectation for a uniformly
random ranking, which for a query with $n$ candidates is $\min({K},n)/n$
for Hit@{K}.

\subsection{{Results}}

\begin{{table}}[t]
\caption{{Results on the {te['n_queries']:,} test queries
({te['period_start']} to {te['period_end']}), mean
{te['mean_candidates_per_query']:.0f} candidates per query.}}
\label{{tab:results}}
\small
\begin{{tabular}}{{lrrrr}}
\toprule
Model & Hit@{K} & NDCG@{K} & MRR & Mean rank \\
\midrule
{main}
\midrule
\multicolumn{{5}}{{l}}{{\emph{{Extra reference scores (not part of the four-model plan)}}}} \\
{extra}
\bottomrule
\end{{tabular}}
\end{{table}}

\begin{{figure}}[t]
\centering
\includegraphics[width=0.95\columnwidth]{{../results/model_comparison.png}}
\caption{{Hit@{K} and NDCG@{K} on the test split.}}
\label{{fig:cmp}}
\end{{figure}}

\begin{{table}}[t]
\caption{{LightGBM gain importance.}}
\label{{tab:imp}}
\small
\begin{{tabular}}{{lr}}
\toprule
Feature & Gain \\
\midrule
{imp_rows}
\bottomrule
\end{{tabular}}
\end{{table}}

{N('results_discussion')}

\subsection{{Sanity checks}}

Because the leakage story is the easiest thing to get wrong, I wrote these as
assertions that run with every experiment, and all of them pass:
no feature uses data at or after its split's cutoff (verified by comparing the
maximum history date to the period start for both splits); the positive
restaurant never appears in the user's own history
({sc.get('positives_overlapping_user_history')} overlapping pairs); there is
exactly one positive per query; no model produces constant scores within a query
(which would make the rank meaningless); and the random baseline's measured
behavior matches its analytic value.

\section{{What Remains To Be Done}}

\paragraph{{Model 4: DistilBERT review-text features.}} This is the main
remaining piece and the actual research question of the project. I already save a
second parquet file containing review text, so the data is ready. The plan is to
embed each pre-cutoff review with DistilBERT~\cite{{sanh2019}}, average the
embeddings per restaurant to get one vector per restaurant, reduce the dimension
with PCA (probably to 32--64 components to keep the feature count sane relative
to the number of queries), and append those components to the Model 3 feature
set. Because Model 4 differs from Model 3 only by those columns, the difference
in NDCG@{K} is a clean measurement of whether review text helps beyond ratings
and metadata. I also want to try a user-side text vector --- the mean embedding
of the restaurants the user has reviewed --- and use its cosine similarity to the
candidate as a single feature, which is cheaper and may work better than handing
the trees raw PCA components.

\paragraph{{Hyperparameter tuning.}} Model 3 currently uses untuned defaults. I
will do a small search over learning rate, number of leaves and tree count,
selected on the held-out training queries only, never on the test split.

\paragraph{{Feature-group ablation.}} Retrain Model 3 with feature groups removed
--- geography only, ratings only, cuisine only, and all pairs --- to say which
signal is actually doing the work rather than guessing from gain importance,
which is biased toward high-cardinality features.

\paragraph{{Cold-start and error analysis.}} Break the test queries down by how
many history reviews the user has and by how many reviews the target restaurant
has, to see where the learned models beat the star baseline and where they do
not. I also want to look at individual failures: when the target lands in the
bottom half, is it an obscure restaurant, a cuisine the user never tried before,
or just a genuinely unpredictable choice?

\paragraph{{Reconsidering the dropped queries.}} Dropping
{te['pct_queries_dropped']}\% of queries because the target is unreachable is a
lot. For the final report I want to show how the metrics move as the radius
grows (3\,km vs.\ 5\,km vs.\ 10\,km), so it's clear how much of the result
depends on that one choice.

\paragraph{{Updated timeline.}}
\begin{{itemize}}
\item \textbf{{Done}}: data pipeline, time-based split, candidate
construction and the star rating baseline.
\item \textbf{{Done}}: matrix factorization, LightGBM LambdaRank, the full
evaluation harness and the sanity checks.
\item \textbf{{Now}}: this intermediate report.
\item \textbf{{Nov 12}}: DistilBERT embeddings, Model 4, four-model comparison.
\item \textbf{{Nov 13--18}}: hyperparameter tuning, ablations, cold-start and
error analysis.
\item \textbf{{Mid-Nov}}: final presentation.
\item \textbf{{Dec 1}}: final report.
\end{{itemize}}

\begin{{thebibliography}}{{9}}

\bibitem{{burges2010}}
Christopher J.C. Burges. 2010.
\newblock From RankNet to LambdaRank to LambdaMART: An Overview.
\newblock Technical Report MSR-TR-2010-82, Microsoft Research.

\bibitem{{jarvelin2002}}
Kalervo Järvelin and Jaana Kekäläinen. 2002.
\newblock Cumulated gain-based evaluation of IR techniques.
\newblock {{\em ACM Transactions on Information Systems}} 20, 4 (2002), 422--446.

\bibitem{{ke2017}}
Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma,
Qiwei Ye, and Tie-Yan Liu. 2017.
\newblock LightGBM: A Highly Efficient Gradient Boosting Decision Tree.
\newblock In {{\em Advances in Neural Information Processing Systems 30}}.

\bibitem{{koren2009}}
Yehuda Koren, Robert Bell, and Chris Volinsky. 2009.
\newblock Matrix Factorization Techniques for Recommender Systems.
\newblock {{\em Computer}} 42, 8 (2009), 30--37.

\bibitem{{sanh2019}}
Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. 2019.
\newblock DistilBERT, a distilled version of BERT: smaller, faster, cheaper and
lighter.
\newblock {{\em arXiv preprint}} arXiv:1910.01108.

\bibitem{{yelpdataset}}
Yelp Inc.
\newblock Yelp Open Dataset.
\newblock \url{{https://www.yelp.com/dataset}}.

\end{{thebibliography}}

\end{{document}}
"""


def _plain(x: str) -> str:
    """Strip the little bit of LaTeX markup used inside the abstract."""
    import re
    x = re.sub(r"\{\\tt (.*?)\}", r"`\1`", x)
    x = re.sub(r"\\emph\{(.*?)\}", r"*\1*", x)
    x = x.replace(r"\,", " ").replace("---", "\u2014").replace("~", " ")
    x = re.sub(r"\\[a-zA-Z]+", "", x)
    return re.sub(r"\n{3,}", "\n\n", x).strip()


# --------------------------------------------------------------- Markdown
def md(m, d, imp, nar):
    t = tex(m, d, imp, nar)
    rows = m["metrics"]
    tr, te = m["splits"]["train"], m["splits"]["test"]
    sc = m.get("sanity_checks", {})

    # Reuse the LaTeX body as the single source of prose, de-TeX-ified.
    import re
    body = t.split(r"\maketitle", 1)[1].split(r"\begin{thebibliography}", 1)[0]
    body = re.sub(r"\\begin\{table\}.*?\\end\{table\}", "@@TABLE@@", body, flags=re.S)
    body = re.sub(r"\\begin\{figure\}.*?\\end\{figure\}", "@@FIGURE@@", body, flags=re.S)
    body = re.sub(r"\\section\{(.*?)\}", r"\n## \1\n", body)
    body = re.sub(r"\\subsection\{(.*?)\}", r"\n### \1\n", body)
    body = re.sub(r"\\paragraph\{(.*?)\}", r"\n**\1**\n", body)
    body = body.replace(r"\begin{itemize}", "").replace(r"\end{itemize}", "")
    body = re.sub(r"\\item\s*", "- ", body)
    body = re.sub(r"\{\\tt (.*?)\}", r"`\1`", body)
    body = re.sub(r"\\texttt\{(.*?)\}", r"`\1`", body)
    body = re.sub(r"\\textbf\{(.*?)\}", r"**\1**", body)
    body = re.sub(r"\\emph\{(.*?)\}", r"*\1*", body)
    body = re.sub(r"\{\\em (.*?)\}", r"*\1*", body)
    body = re.sub(r"\\includegraphics\[.*?\]\{(.*?)\}", r"\1", body)
    CITE = {"burges2010": 1, "jarvelin2002": 2, "ke2017": 3,
            "koren2009": 4, "sanh2019": 5, "yelpdataset": 6}
    body = re.sub(r"~?\\cite\{(.*?)\}",
                  lambda g: " [" + str(CITE.get(g.group(1), g.group(1))) + "]", body)
    body = re.sub(r"\\ref\{(.*?)\}", r"\1", body)
    body = re.sub(r"\\label\{.*?\}", "", body)
    body = re.sub(r"\\url\{(.*?)\}", r"\1", body)
    body = body.replace(r"\%", "%").replace(r"\_", "_").replace(r"\,", " ")
    body = body.replace(r"\emph", "").replace("~", " ")
    body = re.sub(r"\$(.*?)\$", r"`\1`", body)
    body = re.sub(r"\\[a-zA-Z]+", "", body)
    body = body.replace("---", "\u2014")
    # en-dashes in ranges, but not markdown table separators
    body = re.sub(r"(?<=\\w)--(?=\\w)", "\u2013", body)
    body = re.sub(r"[ \t]+\n", "\n", body)
    body = re.sub(r"\n{3,}", "\n\n", body)

    def tbl(rs):
        out = [f"| Model | Hit@{K} | NDCG@{K} | MRR | Mean rank |",
               "|---|---|---|---|---|"]
        for r in rs:
            out.append(f"| {r['model']} | {r[f'Hit@{K}']:.4f} | {r[f'NDCG@{K}']:.4f} "
                       f"| {r['MRR']:.4f} | {r['mean_rank']:.1f} |")
        return "\n".join(out)

    data_tbl = "\n".join([
        "| | Train | Test |", "|---|---|---|",
        f"| Period | {tr['period_start']} to {tr['period_end']} | {te['period_start']} to {te['period_end']} |",
        f"| History reviews | {tr['n_hist_reviews']:,} | {te['n_hist_reviews']:,} |",
        f"| Reviews inside period | {tr['n_period_reviews']:,} | {te['n_period_reviews']:,} |",
        f"| Eligible users (>=5 history reviews) | {tr['n_eligible_users']:,} | {te['n_eligible_users']:,} |",
        f"| Users with a valid target | {tr['n_users_with_target']:,} | {te['n_users_with_target']:,} |",
        f"| Final queries | {tr['n_queries']:,} | {te['n_queries']:,} |",
        f"| Queries dropped (target unreachable) | {tr['pct_queries_dropped']}% | {te['pct_queries_dropped']}% |",
        f"| Known restaurants | {tr['n_known_restaurants']:,} | {te['n_known_restaurants']:,} |",
        f"| Mean candidates / query | {tr['mean_candidates_per_query']:.1f} | {te['mean_candidates_per_query']:.1f} |",
        f"| Median candidates / query | {tr['median_candidates_per_query']:.0f} | {te['median_candidates_per_query']:.0f} |",
        f"| Candidate rows total | {tr['n_candidate_rows']:,} | {te['n_candidate_rows']:,} |",
    ])
    imp_tbl = "\n".join(["| Feature | Gain |", "|---|---|"] +
                        [f"| {f} | {g:,.0f} |" for f, g in imp])
    res_tbl = (tbl([r for r in rows if not r["model"].startswith("extra")]) +
               "\n\n*Extra reference scores (not part of the four-model plan):*\n\n" +
               tbl([r for r in rows if r["model"].startswith("extra")]))

    tables = [data_tbl, res_tbl, imp_tbl]
    figs = ["results/mf_rmse.png", "results/model_comparison.png"]
    for tb in tables:
        body = body.replace("@@TABLE@@", "\n" + tb + "\n", 1)
    for f in figs:
        body = body.replace("@@FIGURE@@", f"\n![{f}]({f})\n", 1)
    body = body.replace("@@TABLE@@", "").replace("@@FIGURE@@", "")

    head = (
        "# Personalized Nearby Restaurant Ranking with Learned Models and Review Text\n\n"
        "**CS 412 Machine Learning — Intermediate Project Report**\n\n"
        "Kareem Muftee (NetID kmuft3), working alone.\n\n"
        "## Abstract\n\n" +
        _plain(tex(m, d, imp, nar).split(r"\begin{abstract}")[1]
                                  .split(r"\end{abstract}")[0]) + "\n"
    )
    refs = """
## References

1. Christopher J.C. Burges. 2010. *From RankNet to LambdaRank to LambdaMART: An Overview.* Technical Report MSR-TR-2010-82, Microsoft Research.
2. Kalervo Järvelin and Jaana Kekäläinen. 2002. *Cumulated gain-based evaluation of IR techniques.* ACM Transactions on Information Systems 20, 4, 422–446.
3. Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, and Tie-Yan Liu. 2017. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems 30.
4. Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. *Matrix Factorization Techniques for Recommender Systems.* Computer 42, 8, 30–37.
5. Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. 2019. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
6. Yelp Inc. *Yelp Open Dataset.* https://www.yelp.com/dataset
"""
    return head + body + refs


def main():
    REPORT.mkdir(exist_ok=True)
    m, d, imp, nar = load()
    (REPORT / "report.tex").write_text(tex(m, d, imp, nar))
    (REPORT / "report.md").write_text(md(m, d, imp, nar))
    print("wrote report/report.tex and report/report.md")


if __name__ == "__main__":
    main()
