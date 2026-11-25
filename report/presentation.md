# CS 412 Final Presentation — speaking script
**Personalized Restaurant Ranking** · Kareem Muftee · 10 min + 2 min Q&A

Each slide has the text that goes **on the slide** (keep it short) and a
**Say** block, which is roughly what you say out loud. Every number here comes
from `results/`.

---

## 1 · Title

**On slide**
> Personalized Restaurant Ranking
> Can a model beat the star rating for one specific person?
> CS 412 Final Project · Kareem Muftee

**Say:** "This project started from something that annoys me. Every food app
sorts by star rating. I wanted to know whether a model that knows what *you*
have liked before can do better than that."

---

## 2 · The problem

**On slide**
> A star rating answers: *do people like this place?*
> I want: *will I like this place?*
> 4.6-star vegan spot ≠ good pick for someone who only eats barbecue

**Say:** "A star rating is an average over everybody who reviewed the place, so
everyone sees the same list. That is the wrong question. A 4.6-star vegan
restaurant is a bad recommendation for someone whose whole history is barbecue,
and a 3.8-star pizza place might be exactly right for someone who always eats
pizza."

---

## 3 · How I set it up

**On slide**
> **Query** — one user, one moment in time, 5+ past reviews
> **Candidates** — ~2,451 places within 3 km of where they usually eat
> **Positive** — the next new place they visit and rate 4+. Exactly one.
> **Metrics** — Hit@10, NDCG@10, ties get half credit

**Say:** "I turned this into a ranking problem. A query is one user at one point
in time. The candidates are every restaurant near where they normally eat,
minus the ones they have already been to. Exactly one candidate is correct: the
next new place they actually went to and rated four or five stars. The model
scores all of them and I check where the right one lands."

---

## 4 · No peeking at the future

**On slide**
> Train: features before Jul 2018 → targets Jul–Dec 2018
> Test: features before Jan 2019 → targets Jan–Jun 2019
> 5,855 restaurants · 578,705 reviews · 1,681 test queries
> Yelp's own star counts are from 2022, so I ignore them and recompute

**Say:** "The split is by date, not random. Everything a model sees was written
before the period it is predicting. The one trap here is that the Yelp business
file is a 2022 snapshot, so its star ratings and review counts describe the
restaurant years after the window I am testing on. Using them would be leakage,
so I throw them away and recompute both from reviews before the cutoff. I run
that as an assertion on every experiment."

---

## 5 · Four rankers

**On slide**
> **1 · Stars** — mean pre-cutoff rating. What apps do today.
> **2 · Matrix factorization** — 32 latent factors, NumPy + SGD
> **3 · LightGBM LambdaRank** — distance, rating, popularity, price, cuisine
> **4 · + DistilBERT** — same as 3, plus review text

**Say:** "Four rankers, each adding one idea. Model one is the star rating,
which is what I am trying to beat. Model two is matrix factorization, written
from scratch, which learns a hidden taste vector per user. Model three is
gradient-boosted trees trained with LambdaRank, so it optimizes the ranking
metric directly. Model four is model three plus DistilBERT embeddings of each
restaurant's reviews — the only thing that changes is the text, so the gap
measures exactly what text adds."

---

## 6 · Results

**On slide**

| Model | Hit@10 | NDCG@10 | Mean rank |
|---|---|---|---|
| Random | 0.0061 | 0.0028 | 1226 |
| 1 · Stars | 0.0083 | 0.0031 | 717 |
| 2 · MF | 0.0167 | 0.0066 | 718 |
| **3 · LightGBM** | **0.0589** | **0.0288** | 474 |
| 4 · + text | 0.0577 | 0.0270 | **427** |

**Say:** "LightGBM is about seven times better than the star rating and about
ten times better than chance. The absolute numbers look terrible, and I want to
be honest about why: there is exactly one right answer out of roughly 2,451
candidates, and plenty of the ones I count as wrong would have been perfectly
good suggestions. So read these as a comparison between models, not as a hit
rate."

---

## 7 · Three surprises in the baselines

**On slide**
> **Raw stars ≈ random** (0.0083 vs 0.0061)
> One 5-star review outranks 400 reviews at 4.5. Smoothing triples it → 0.0244
> **Popularity beats MF** (0.0434 vs 0.0167)
> Busy places are busy because people pick them
> **MF predicts ratings, not choices**
> Overfits badly: train RMSE 0.85, test 1.15

**Say:** "Three things surprised me. First, the raw star rating is barely better
than random. The reason is few-review restaurants — one five-star review beats
four hundred reviews averaging 4.5. When I smooth toward the global mean, the
same signal triples. Second, ranking purely by review count beats matrix
factorization. That is a little deflating for a personalization project, but it
is honest. Third, MF underperforms because it is trained to predict what rating
you would give, which is not the same as which place you will choose — and with
161,000 users it mostly memorizes."

---

## 8 · Does review text help? No.

**On slide**
> 105,552 reviews → DistilBERT → mean per restaurant → PCA to 32 dims
> Hit@10: 0.0589 → 0.0577. That is 99 hits vs 97 out of 1,681.
> But mean rank improves 474 → 427
> Text takes 45% of model gain; validation NDCG rises, test does not

**Say:** "This was the actual research question, and the answer is no. Text does
not improve the top ten — the difference is two queries out of 1,681, which is
noise. But it is not nothing: mean rank improves about 10%, so text pushes the
right place up the list, just not into the top ten. The trees clearly wanted it,
since the text columns take 45% of total gain and validation NDCG went up while
test stayed flat. That pattern is overfitting 32 extra dimensions on 1,370
training queries."

---

## 9 · So what is actually doing the work?

**On slide**
> Remove **ratings** → 0.0589 drops to **0.0250**
> Remove **cuisine match** → 0.0589 drops to **0.0577**
> Target has 200+ reviews: LightGBM **0.1059**, stars 0.0000
> Target has <10 reviews: LightGBM 0.0308, stars **0.1231**

**Say:** "I ran an ablation, and the answer is not what I expected. Taking out
the rating features costs more than half the performance. Taking out cuisine
match — the only genuinely personalized feature I have — costs about two
percent. And more user history actually makes results slightly worse. The
cold-start breakdown explains it: the model has learned to recommend popular
places. When the target has 200 or more reviews it gets 0.1059, and when the
target is obscure the plain star baseline beats it. So the seven-times number is
real, but the mechanism is better use of popularity, smoothed ratings and
distance, not personal taste."

---

## 10 · How much does the 3 km radius matter?

**On slide**
> 37% of next visits fall outside the user's 3 km area — dropped as impossible
> | Radius | Dropped | LightGBM | Stars |
> | 3 km | 36.8% | 0.0589 | 0.0083 |
> | 5 km | 25.2% | 0.0453 | 0.0010 |
> | 10 km | 17.4% | 0.0569 | 0.0005 |

**Say:** "One caveat I want to state plainly. About 37% of the time the place
someone goes next is outside their own 3 km area, and I drop those queries
because no local recommender could get them. So everything you have seen is on
the easier two-thirds. I swept the radius to check how much that choice
matters, and the learned model holds up at 5 and 10 km while the star baseline
collapses to almost nothing. So the comparison gets *more* favourable as the
problem gets harder, not less."

---

## 11 · What's left, and thank you

**On slide**
> All four models and all planned analyses are done
> Remaining: the final report, due Dec 1
> Honest next step: test personalization properly — it is the weak part
> Kareem Muftee · kmuft3@uic.edu · github.com/k-mufti/cs412-restaurant-ranking

**Say:** "All four models are built and all the analyses I planned are done, so
what is left is the write-up. If I kept going, the thing I would attack is
personalization, because the ablation says that is the part that is not pulling
its weight yet. Happy to take questions."

---

## Likely questions

**"Is 0.0589 vs 0.0083 significant?"**
99 queries hit versus 14, out of 1,681. Not a close call.

**"How do you know there's no leakage?"**
Five assertions run on every experiment: history dates are before the cutoff,
the positive is never in the user's history, exactly one positive per query, no
model produces constant scores, and the random baseline matches its analytic
value.

**"Why is your Hit@10 so low?"**
One correct answer out of ~2,451, and most misses are restaurants the user
would probably have liked. The comparison is the result, not the level.

**"Did tuning help?"**
No. A 3×3 grid selected on held-out *training* queries picked a config scoring
0.0523 on test, slightly worse than the untuned default's 0.0589. With 241
validation queries the selection is noisy, and I did not want to pick the best
test row because that would be selecting on test.
