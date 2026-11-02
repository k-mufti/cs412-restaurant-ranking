# Personalized Nearby Restaurant Ranking with Learned Models and Review Text

**CS 412 Machine Learning — Intermediate Project Report**

Kareem Muftee (NetID kmuft3), working alone.

## Abstract

When people look for somewhere to eat nearby, they usually sort by star rating.
That tells everyone the same thing, no matter what they personally like. This
project asks whether a model that knows a user's own review history can rank the
restaurants around them better than the star rating can. I use the Yelp Open
Dataset, restrict it to restaurants in Philadelphia, and build a ranking task with
a strict time-based split: features come only from reviews written before the
evaluation period starts, and the ground truth is the next new restaurant a user
actually visits and rates highly. I have implemented three of the four planned
rankers — a star-rating baseline, a matrix factorization model written from
scratch in `numpy`, and a LightGBM LambdaRank model over distance, rating,
price and cuisine-match features — and evaluated all of them on
1,681 held-out test queries using Hit@10 and NDCG@10. The fourth
model, which adds DistilBERT embeddings of each restaurant's reviews, is the
remaining work for the final report.


## Introduction

Every food app I use has the same default: sort by rating. The problem with that
is that a star rating is an average over everyone who reviewed the place, so it
answers the question "do people in general like this restaurant?" rather than
the question I actually have, which is "will *I* like this restaurant?" A
4.6-star vegan place is not a good recommendation for someone who only ever eats
barbecue, and a solid neighborhood pizza place with 3.8 stars might be exactly
the right answer for someone whose whole review history is pizza.

The question I want to answer in this project is narrow and testable: can a model that knows what one particular user has liked before put the restaurant they are actually about to visit higher in a nearby list than the star rating does?
Concretely, given a user's past Yelp reviews, I rank the restaurants near where
that user usually eats, and I check whether the restaurant they actually go to
next — and rate at least 4 stars — shows up near the top of my ranking.

I build four rankers of increasing complexity. The first is the star rating
itself, which is the thing I am trying to beat. The second is matrix
factorization [4], the classic collaborative filtering approach,
which learns a latent taste vector per user and a latent vector per restaurant.
The third is a LightGBM [3] model trained with the LambdaRank
objective [1] on features that a star rating cannot express:
how far the restaurant is, how many reviews it has, its price relative to what
the user usually spends, and how well its cuisine categories match the user's
history. The fourth, which is still to come, adds DistilBERT [5]
embeddings of the restaurant's review text, to test whether what people
*write* about a restaurant carries information that its rating and
metadata do not.

So far I have the first three models working on real data. On 1,681 held-out test queries the LightGBM ranker reaches Hit@10 of 0.0589 and NDCG@10 of 0.0288, against 0.0083 and 0.0031 for the star rating and 0.0061 and 0.0028 for a random ordering. So the learned ranker is about seven times better than sorting by stars and nearly ten times better than chance, which I take as a yes to the question above. The bigger surprise is how badly the star rating does on its own, and that a plain popularity count beats both the star baseline and matrix factorization. I dig into why below, because I think the reason is interesting rather than just a bug.

## Problem Description and Prior Work

### Problem

I treat this as a ranking problem rather than a rating-prediction problem. A
*query* is one user at one point in time. The candidate set is every
restaurant within 3.0 km of
the center of that user's past activity, excluding restaurants they have already
reviewed. Exactly one candidate is labeled positive: the first restaurant in the
evaluation period that the user reviewed with 4 or 5 stars and had never reviewed
before. The model must score all candidates, and I measure how high the positive
one lands using Hit@10 and NDCG@10 [2].

This is a deliberately hard setup. There is one correct answer out of roughly
2451 candidates on average, and the "correct
answer" is really just one of many restaurants the user might have liked — a
model can rank a perfectly good restaurant first and still be scored as wrong.
That makes the absolute numbers low. What matters is the comparison between
models on the identical candidate sets.

### Prior work and how this differs

Matrix factorization [4] is the standard baseline for
personalization: it decomposes the user--item rating matrix into low-rank user
and item factors, plus per-user and per-item bias terms. It is designed to
predict ratings, which is subtly different from choosing where to go, and part
of what I want to measure is how much that difference costs.

Learning-to-rank with gradient-boosted trees is the other standard approach.
LambdaRank [1] optimizes a surrogate gradient that is weighted by
how much swapping two documents would change the ranking metric, which makes it
possible to train directly against NDCG; LightGBM [3] is a fast
histogram-based GBDT implementation that provides this objective. NDCG itself
comes from Järvelin and Kekäläinen [2].
DistilBERT [5] is a smaller distilled BERT that is cheap enough to
run over hundreds of thousands of reviews on a laptop, which is why I chose it
for the text component.

Most Yelp projects I found do one of two things: predict the star rating of a
review from its text, or build a general-purpose recommender over the whole
dataset. Mine is different in three ways. First, the task is geographic and
personal at the same time — I rank only what is actually near the user, which
is the decision a person really faces. Second, the evaluation is a forward-in-time
simulation rather than a random train/test split, so nothing the model sees could
have been written after the thing it is predicting. Third, the point of the
experiment is a controlled comparison: the only difference between my third and
fourth models will be the review-text features, so I can say whether review text
helps *beyond* ratings and metadata rather than just whether a text model
works at all.

## Data

### Source and filtering

I use the Yelp Open Dataset [6], specifically its
`business` and `review` JSON files. I read the business file with
`pandas`, because its nested `attributes` field has inconsistent
keys across rows and breaks schema inference.

The review file gave me a practical problem worth describing, because it shaped
the code. It is 5.3 GB uncompressed, and the laptop I am working on had about
9 GB of free disk, so unpacking the download and then writing filtered copies
was not realistic. Instead I read the review file as a stream directly out of
the `.tar` archive and write out only the reviews I need. Rather than
parsing every line as JSON, I first look for the business id as raw bytes and
reject the line if it is not a restaurant I care about, so only the roughly 1%
of lines I keep are fully parsed. That pass reads all
6,990,280 reviews in the dataset in about
20 seconds and never writes anything large to disk. (The
code also keeps a `polars` `scan_ndjson` path for the simpler case
where the JSON files have already been extracted.)

I keep businesses whose `categories` field contains "Restaurants" and whose
city is Philadelphia, matched case-insensitively after stripping whitespace. That
leaves 5,855 restaurants. Price comes from
`attributes["RestaurantsPriceRange2"]` parsed to an integer in 1--4;
4,941 restaurants (84.39%)
have it, and the rest are left as missing. I then keep every review of those
restaurants dated before 2019-07-01, which gives
578,705 reviews from 173,937 distinct users, spanning
2005-02-16 to 2019-06-30. The mean review is
3.7965 stars, and the distribution is
52857 one-star, 49985 two-star, 81194
three-star, 172720 four-star and 221949 five-star
reviews — the usual Yelp skew toward the top of the scale.

### Leakage precautions

This is the part I spent the most care on. The business file is a 2022 snapshot,
so its `stars`, `review_count` and `is_open` fields summarize
the restaurant as of 2022 — years after the period I evaluate on. Using them
would let the model see the future. I therefore do not use them at all, and
instead recompute every rating and review count from the reviews that exist
before the relevant cutoff. I do use `price` and `categories` from the
snapshot; these are static attributes that rarely change, so I accept this as a
small and clearly stated leakage risk rather than discarding the features.

The split is by date. Training queries are drawn from
2018-07-01 to 2019-01-01, and test queries from
2019-01-01 to 2019-07-01. For each split, every feature is
computed only from reviews strictly before that split's period start. I verified
this programmatically: the latest review in the training history is before
2018-07-01, and the latest review in the test history is before
2019-01-01.

### Query and candidate construction

For a given period, a user is eligible if they wrote at least 5 restaurant
reviews before the period began. Their "area" is the median latitude and
longitude of the restaurants they reviewed in that history, which is more robust
than the mean when someone has one review on the other side of the city. The
candidate set is every restaurant with at least one pre-period review (I need
some history to score it) within 3.0 km of that center by haversine distance,
minus the restaurants the user has already reviewed.

If a user's actual target restaurant falls outside their own candidate set — it
is more than 3 km from where they usually eat, or it has no reviews before the
cutoff — the query is impossible by construction and I drop it. This happens
to 36.76% of candidate test queries, which I think is a
real finding in itself: the restaurant someone goes to next is often not near where they usually eat at all. A third of the time people are eating outside their own 3 km bubble, which is a real limit on how well any geographically restricted recommender can do, and it is worth remembering that the numbers below are conditioned on the easier two thirds.

Table tab:data summarizes the two splits.


| | Train | Test |
|---|---|---|
| Period | 2018-07-01 to 2019-01-01 | 2019-01-01 to 2019-07-01 |
| History reviews | 505,322 | 541,757 |
| Reviews inside period | 36,435 | 36,948 |
| Eligible users (>=5 history reviews) | 20,107 | 21,436 |
| Users with a valid target | 2,538 | 2,658 |
| Final queries | 1,611 | 1,681 |
| Queries dropped (target unreachable) | 36.52% | 36.76% |
| Known restaurants | 5,055 | 5,217 |
| Mean candidates / query | 2373.1 | 2451.4 |
| Median candidates / query | 2556 | 2645 |
| Candidate rows total | 3,823,050 | 4,120,871 |


## Methods and What I Have Done So Far

### Features

Each (query, candidate) pair gets ten features, all computed from that split's
history only:

- `distance_km`: haversine distance from the user's center.
- `avg_stars`, `n_reviews`, `log1p_n_reviews`: the
restaurant's mean rating and review count recomputed from pre-cutoff reviews.
- `smoothed_stars`: `(n  {s} + m )/(n + m)` with `m = 10`
and `` the global pre-cutoff mean (3.7898),
which pulls restaurants with very few reviews toward the average instead of
letting a single 5-star review look like a great restaurant.
- `price`, `user_avg_price`, `price_diff`: the
restaurant's price tier, the mean price tier of the user's history, and the
absolute difference. Missing values are left as NaN; LightGBM handles them
natively.
- `cat_match_max`, `cat_match_sum`: cuisine match. I split
the category list on ", " and drop the generic "Restaurants" and "Food" labels.
For each user I compute, for every category, the share of their history
restaurants carrying that category. For a candidate I take the maximum and the
sum of those shares over the candidate's own categories, so a sushi place scores
high for someone with a lot of sushi in their history.

### Model 1: star rating baseline

Score the candidate by its pre-cutoff mean rating, breaking ties by review count.
This is the thing people actually do today, so it is the baseline that matters.
I also report two cheap reference scores — `smoothed_stars` and raw
popularity — to see how much the few-review problem affects the plain average.

### Model 2: matrix factorization

I implemented biased matrix factorization myself in `numpy` rather than
using a library, so the prediction is
`{r}_{ui} =  + b_u + b_i + p_u^ q_i` with `32` latent factors.
I train it with minibatch SGD (batch size 512, L2 regularization, using
`np.add.at` for the scatter-add updates) on every rating written before the
test period starts: 541,757 ratings.
Training RMSE falls to 0.8539 by the final epoch
(Figure fig:mf), and RMSE on test-period ratings for
users and restaurants the model has already seen is
1.15. To rank, I score each candidate by the
predicted rating; users or restaurants the model never saw fall back to the
global mean plus whichever bias terms are available.


![results/mf_rmse.png](results/mf_rmse.png)


### Model 3: LightGBM LambdaRank

I train `LGBMRanker` with `objective="lambdarank"` on the
training-period queries, using the ten features above. Training on full candidate
sets is wasteful, so I downsample negatives to at most 100 random negatives per
query while always keeping the positive; evaluation is always on the
*full* test candidate sets. Rows are sorted by query id and passed with
explicit group sizes. I hold out 241
of the 1,611 training queries for early stopping on NDCG@10, which
stopped at iteration 22 with a
validation NDCG@10 of 0.2527. I used reasonable
defaults — learning rate 0.05, 31 leaves, a minimum of 50 samples per leaf and
at most 300 trees — and deliberately did not tune further; tuning is on the
list for the final report.

### Evaluation protocol

There is exactly one positive per query, so I compute its rank directly as
one plus the number of candidates scoring strictly higher, plus half the number
of other candidates tied with it. The half-credit for ties matters here,
because the star baseline produces a lot of exact ties. Then
Hit@10 is 1 when that rank is within 10 and 0 otherwise, and NDCG@10 is
`1/_2({rank}+1)` when the rank is within 10 and 0 otherwise. I also
report MRR. For context I include the analytic expectation for a uniformly
random ranking, which for a query with `n` candidates is `(10,n)/n`
for Hit@10.

### Results


| Model | Hit@10 | NDCG@10 | MRR | Mean rank |
|---|---|---|---|---|
| Random (analytic) | 0.0061 | 0.0028 | 0.0045 | 1226.2 |
| Model 1: star rating (avg stars) | 0.0083 | 0.0031 | 0.0063 | 717.3 |
| Model 2: matrix factorization | 0.0167 | 0.0066 | 0.0091 | 717.9 |
| Model 3: LightGBM LambdaRank | 0.0589 | 0.0288 | 0.0287 | 473.8 |

*Extra reference scores (not part of the four-model plan):*

| Model | Hit@10 | NDCG@10 | MRR | Mean rank |
|---|---|---|---|---|
| extra: smoothed stars | 0.0244 | 0.0105 | 0.0128 | 684.3 |
| extra: popularity (review count) | 0.0434 | 0.0198 | 0.0198 | 699.4 |



![results/model_comparison.png](results/model_comparison.png)



| Feature | Gain |
|---|---|
| n_reviews | 9,575 |
| smoothed_stars | 6,801 |
| avg_stars | 5,211 |
| distance_km | 2,427 |
| cat_match_sum | 2,335 |
| price_diff | 1,734 |
| user_avg_price | 1,465 |
| cat_match_max | 1,099 |
| price | 597 |
| log1p_n_reviews | 0 |


The headline is that Model 3 wins clearly. It gets Hit@10 of 0.0589 versus 0.0083 for the star baseline, and its mean rank for the correct restaurant is 473.8 out of about 2,451 candidates, compared with 717.3 for stars and 1,226.2 for random. Being able to combine distance, popularity and cuisine match is worth a lot more than any one of those signals alone.

The more interesting result is that the star rating is almost useless here. At Hit@10 of 0.0083 it is barely above the random baseline's 0.0061. I did not expect that, so I checked it, and the cause is the one the smoothing feature was built for: there are 5,217 restaurants with at least one pre-cutoff review, and a lot of them have very few. A place with a single five-star review outranks a well-liked restaurant with four hundred reviews averaging 4.5. The evidence is that `smoothed_stars`, which is the same signal with a prior pulling low-count restaurants toward the global mean, scores 0.0244 — about three times the raw average — while changing nothing else. That is a satisfying confirmation that the diagnosis is right, and it is also a warning that the baseline people actually use in apps is weaker than it looks once you stop letting review count hide behind the average.

Popularity is a surprisingly strong signal. Ranking purely by pre-cutoff review count gives Hit@10 of 0.0434, which beats both the star baseline and matrix factorization. On reflection this makes sense: busy restaurants are busy because lots of people choose them, so review count is a direct measure of how likely a random person is to walk in. It is not personalized at all, which is a little deflating for a project about personalization, but it is an honest baseline and I would rather report it than leave it out. It also explains the feature importances, where `n_reviews` has the highest gain of any single feature.

Matrix factorization underperformed, at Hit@10 of 0.0167. I think there are two reasons and they point in different directions. The first is conceptual: MF is trained to predict what rating you would give a restaurant if you went, and that is not the same question as which restaurant you will choose. It will happily put a superb restaurant across town at the top of the list, which is correct as a rating prediction and useless as a recommendation. The second reason is plain overfitting: training RMSE falls all the way to 0.8539 while RMSE on test-period ratings for users and restaurants the model has already seen is 1.15. With 161,464 users and only 541,757 ratings, the average user has very few ratings to pin down a 32-dimensional taste vector, so the factors are largely memorizing. I deliberately did not tune this, and I expect stronger regularization, fewer factors or early stopping to help; that is on the list for the final report.

One small thing I noticed in the importances: `log1p_n_reviews` has exactly zero gain. That is not a bug. It is a monotone transform of `n_reviews`, and decision trees split on order rather than on magnitude, so it can never buy anything that `n_reviews` does not already provide. It would matter for a linear model and does nothing here, which is a useful reminder that feature engineering has to be matched to the model class. I am leaving it in for now so the comparison with the final feature set stays honest, but it is dead weight.

I also want to be clear about what these absolute numbers are not. A Hit@10 of 0.05 sounds terrible out of context. But there is exactly one restaurant labeled correct out of roughly 2,451, and the user would probably have been happy with dozens of them, so almost every miss is a restaurant that may well have been a fine suggestion. The quantity I trust is the comparison between models on identical candidate sets, not the level.

One practical note on reproducibility. My first few runs gave slightly different numbers for Model 3 each time, which worried me. The cause was not the model: Polars does not guarantee the row order coming out of a join, so my query ids were being assigned in a different order on every run, and that changed both which negatives got sampled for training and which queries went into the early-stopping holdout. Sorting the queries by user id before assigning ids, and turning off LightGBM's multithreaded histogram building, made the whole pipeline reproducible: three consecutive runs now give identical metrics to four decimal places. I am noting it because it is the kind of thing that would quietly invalidate an ablation study later, when the differences I am trying to measure are smaller than the run-to-run noise.

### Sanity checks

Because the leakage story is the easiest thing to get wrong, I wrote these as
assertions that run with every experiment, and all of them pass:
no feature uses data at or after its split's cutoff (verified by comparing the
maximum history date to the period start for both splits); the positive
restaurant never appears in the user's own history
(0 overlapping pairs); there is
exactly one positive per query; no model produces constant scores within a query
(which would make the rank meaningless); and the random baseline's measured
behavior matches its analytic value.

## What Remains To Be Done

**Model 4: DistilBERT review-text features.**
 This is the main
remaining piece and the actual research question of the project. I already save a
second parquet file containing review text, so the data is ready. The plan is to
embed each pre-cutoff review with DistilBERT [5], average the
embeddings per restaurant to get one vector per restaurant, reduce the dimension
with PCA (probably to 32--64 components to keep the feature count sane relative
to the number of queries), and append those components to the Model 3 feature
set. Because Model 4 differs from Model 3 only by those columns, the difference
in NDCG@10 is a clean measurement of whether review text helps beyond ratings
and metadata. I also want to try a user-side text vector — the mean embedding
of the restaurants the user has reviewed — and use its cosine similarity to the
candidate as a single feature, which is cheaper and may work better than handing
the trees raw PCA components.

**Hyperparameter tuning.**
 Model 3 currently uses untuned defaults. I
will do a small search over learning rate, number of leaves and tree count,
selected on the held-out training queries only, never on the test split.

**Feature-group ablation.**
 Retrain Model 3 with feature groups removed
— geography only, ratings only, cuisine only, and all pairs — to say which
signal is actually doing the work rather than guessing from gain importance,
which is biased toward high-cardinality features.

**Cold-start and error analysis.**
 Break the test queries down by how
many history reviews the user has and by how many reviews the target restaurant
has, to see where the learned models beat the star baseline and where they do
not. I also want to look at individual failures: when the target lands in the
bottom half, is it an obscure restaurant, a cuisine the user never tried before,
or just a genuinely unpredictable choice?

**Reconsidering the dropped queries.**
 Dropping
36.76% of queries because the target is unreachable is a
lot. For the final report I want to show how the metrics move as the radius
grows (3 km vs.\ 5 km vs.\ 10 km), so it is clear how much of the result
depends on that one choice.

**Updated timeline.**

- **Done (Oct 20)**: data pipeline, time-based split, candidate
construction, star baseline.
- **Done (Oct 31)**: matrix factorization, LightGBM LambdaRank, full
evaluation harness and sanity checks.
- **Nov 1**: this intermediate report.
- **Nov 12**: DistilBERT embeddings, Model 4, four-model comparison.
- **Nov 13--18**: hyperparameter tuning, ablations, cold-start and
error analysis.
- **Mid-Nov**: final presentation.
- **Dec 1**: final report.


## References

1. Christopher J.C. Burges. 2010. *From RankNet to LambdaRank to LambdaMART: An Overview.* Technical Report MSR-TR-2010-82, Microsoft Research.
2. Kalervo Järvelin and Jaana Kekäläinen. 2002. *Cumulated gain-based evaluation of IR techniques.* ACM Transactions on Information Systems 20, 4, 422–446.
3. Guolin Ke, Qi Meng, Thomas Finley, Taifeng Wang, Wei Chen, Weidong Ma, Qiwei Ye, and Tie-Yan Liu. 2017. *LightGBM: A Highly Efficient Gradient Boosting Decision Tree.* Advances in Neural Information Processing Systems 30.
4. Yehuda Koren, Robert Bell, and Chris Volinsky. 2009. *Matrix Factorization Techniques for Recommender Systems.* Computer 42, 8, 30–37.
5. Victor Sanh, Lysandre Debut, Julien Chaumond, and Thomas Wolf. 2019. *DistilBERT, a distilled version of BERT: smaller, faster, cheaper and lighter.* arXiv:1910.01108.
6. Yelp Inc. *Yelp Open Dataset.* https://www.yelp.com/dataset
