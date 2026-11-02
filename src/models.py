"""Step 4: the rankers. Model 1 = star baselines, Model 2 = biased MF
(plain numpy + minibatch SGD), Model 3 = LightGBM LambdaRank."""
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import FEATURES, NEG_PER_QUERY_TRAIN, SEED


# ----------------------------------------------------------------- Model 1
def star_scores(df: pl.DataFrame):
    """avg_stars, tie-broken by review count. Plus two extra reference scores."""
    av = df["avg_stars"].fill_null(0.0).to_numpy()
    n = df["n_reviews"].fill_null(0).to_numpy().astype(float)
    sm = df["smoothed_stars"].fill_null(0.0).to_numpy()
    return {
        "Model 1: star rating (avg stars)": av + 1e-6 * np.log1p(n),
        "extra: smoothed stars": sm,
        "extra: popularity (review count)": n,
    }


# ----------------------------------------------------------------- Model 2
class BiasedMF:
    """pred = mu + b_u + b_i + p_u . q_i, minibatch SGD with L2."""

    def __init__(self, n_factors=32, epochs=20, lr=0.01, reg=0.05,
                 batch_size=512, seed=SEED):
        self.k, self.epochs, self.lr = n_factors, epochs, lr
        self.reg, self.bs, self.seed = reg, batch_size, seed
        self.history = []

    def fit(self, users, items, ratings, n_users, n_items):
        rng = np.random.default_rng(self.seed)
        self.mu = float(np.mean(ratings))
        self.bu = np.zeros(n_users)
        self.bi = np.zeros(n_items)
        self.P = 0.05 * rng.standard_normal((n_users, self.k))
        self.Q = 0.05 * rng.standard_normal((n_items, self.k))
        n = len(ratings)
        for ep in range(self.epochs):
            perm = rng.permutation(n)
            for s in range(0, n, self.bs):
                idx = perm[s:s + self.bs]
                u, i, r = users[idx], items[idx], ratings[idx]
                pu, qi = self.P[u], self.Q[i]
                err = r - (self.mu + self.bu[u] + self.bi[i] + np.einsum("ij,ij->i", pu, qi))
                e = err[:, None]
                np.add.at(self.bu, u, self.lr * (err - self.reg * self.bu[u]))
                np.add.at(self.bi, i, self.lr * (err - self.reg * self.bi[i]))
                np.add.at(self.P, u, self.lr * (e * qi - self.reg * pu))
                np.add.at(self.Q, i, self.lr * (e * pu - self.reg * qi))
            rmse = self.rmse(users, items, ratings)
            self.history.append(rmse)
            print(f"[mf] epoch {ep + 1:02d}/{self.epochs}  train RMSE={rmse:.4f}")
        return self

    def predict(self, users, items):
        u = np.asarray(users); i = np.asarray(items)
        out = np.full(len(u), self.mu)
        ku = u >= 0; ki = i >= 0
        out[ku] += self.bu[u[ku]]
        out[ki] += self.bi[i[ki]]
        both = ku & ki
        out[both] += np.einsum("ij,ij->i", self.P[u[both]], self.Q[i[both]])
        return out

    def rmse(self, users, items, ratings):
        p = np.clip(self.predict(users, items), 1.0, 5.0)
        return float(np.sqrt(np.mean((ratings - p) ** 2)))


def fit_mf(hist: pl.DataFrame, **kw):
    """Train MF on every rating available before the test period starts."""
    users = sorted(hist["user_id"].unique().to_list())
    items = sorted(hist["business_id"].unique().to_list())
    u_ix = {u: i for i, u in enumerate(users)}
    i_ix = {b: i for i, b in enumerate(items)}
    uu = np.fromiter((u_ix[u] for u in hist["user_id"].to_list()), dtype=np.int64, count=hist.height)
    ii = np.fromiter((i_ix[b] for b in hist["business_id"].to_list()), dtype=np.int64, count=hist.height)
    rr = hist["stars"].to_numpy().astype(np.float64)
    print(f"[mf] training on {hist.height:,} ratings, {len(users):,} users, {len(items):,} items")
    mf = BiasedMF(**kw).fit(uu, ii, rr, len(users), len(items))
    return mf, u_ix, i_ix


def mf_scores(mf, u_ix, i_ix, df: pl.DataFrame):
    u = np.fromiter((u_ix.get(x, -1) for x in df["user_id"].to_list()), dtype=np.int64, count=df.height)
    i = np.fromiter((i_ix.get(x, -1) for x in df["business_id"].to_list()), dtype=np.int64, count=df.height)
    return mf.predict(u, i)


# ----------------------------------------------------------------- Model 3
def downsample_negatives(df: pl.DataFrame, n_neg=NEG_PER_QUERY_TRAIN, seed=SEED):
    """Keep the positive plus up to n_neg random negatives per query."""
    rng = np.random.default_rng(seed)
    df = df.with_columns(r=pl.Series(rng.random(df.height)))
    pos = df.filter(pl.col("label") == 1)
    neg = (df.filter(pl.col("label") == 0).sort(["qid", "r"])
             .group_by("qid", maintain_order=True).head(n_neg))
    return pl.concat([pos, neg]).drop("r").sort(["qid", "business_id"])


def _xy(df: pl.DataFrame):
    X = df.select(FEATURES).to_numpy().astype(np.float32)
    y = df["label"].to_numpy().astype(int)
    grp = df.group_by("qid", maintain_order=True).agg(pl.len().alias("n"))["n"].to_numpy()
    return X, y, grp


def fit_lgbm(train_df: pl.DataFrame, holdout_frac=0.15, seed=SEED, **kw):
    qids = np.array(sorted(train_df["qid"].unique().to_list()))
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    n_hold = max(1, int(holdout_frac * len(qids)))
    hold = set(qids[:n_hold].tolist())

    tr = train_df.filter(~pl.col("qid").is_in(list(hold))).sort(["qid", "business_id"])
    va = train_df.filter(pl.col("qid").is_in(list(hold))).sort(["qid", "business_id"])
    Xtr, ytr, gtr = _xy(tr)
    Xva, yva, gva = _xy(va)
    print(f"[lgbm] train queries={len(gtr):,} rows={len(ytr):,} | "
          f"valid queries={len(gva):,} rows={len(yva):,}")

    params = dict(objective="lambdarank", metric="ndcg", n_estimators=300,
                  learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  random_state=seed, n_jobs=-1, verbose=-1)
    params.update(kw)
    model = lgb.LGBMRanker(**params)
    model.fit(Xtr, ytr, group=gtr, eval_at=[10],
              eval_set=[(Xva, yva)], eval_group=[gva],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)])
    best = model.best_score_.get("valid_0", {}).get("ndcg@10")
    print(f"[lgbm] best iteration={model.best_iteration_}  valid NDCG@10={best}")
    imp = (pl.DataFrame({"feature": FEATURES,
                         "gain": model.booster_.feature_importance("gain")})
             .sort("gain", descending=True))
    return model, imp, {"best_iteration": int(model.best_iteration_ or params["n_estimators"]),
                        "valid_ndcg@10": None if best is None else round(float(best), 4),
                        "n_train_queries": int(len(gtr)), "n_valid_queries": int(len(gva))}


def lgbm_scores(model, df: pl.DataFrame):
    X = df.select(FEATURES).to_numpy().astype(np.float32)
    return model.predict(X)
