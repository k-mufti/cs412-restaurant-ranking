"""Step 4: the rankers. Model 1 = star baselines, Model 2 = biased MF
(plain numpy + minibatch SGD), Model 3 = LightGBM LambdaRank.

All frames use the integer user/restaurant codes produced by features.encode.
"""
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
    av = df["avg_stars"].fill_null(0.0).to_numpy().astype(np.float64)
    n = df["n_reviews"].fill_null(0).to_numpy().astype(np.float64)
    sm = df["smoothed_stars"].fill_null(0.0).to_numpy().astype(np.float64)
    return {
        "Model 1: star rating (avg stars)": av + 1e-6 * np.log1p(n),
        "extra: smoothed stars": sm,
        "extra: popularity (review count)": n,
    }


# ----------------------------------------------------------------- Model 2
class BiasedMF:
    """pred = mu + b_u + b_i + p_u . q_i, minibatch SGD with L2.

    Users and restaurants that never appear in training keep no factors: they
    fall back to the global mean plus whichever bias terms exist.
    """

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
        self.seen_u = np.zeros(n_users, dtype=bool); self.seen_u[users] = True
        self.seen_i = np.zeros(n_items, dtype=bool); self.seen_i[items] = True
        # untrained rows must not contribute a random dot product
        self.P[~self.seen_u] = 0.0
        self.Q[~self.seen_i] = 0.0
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
            print(f"[mf] epoch {ep + 1:02d}/{self.epochs}  train RMSE={rmse:.4f}", flush=True)
        return self

    def predict(self, users, items):
        u = np.asarray(users, dtype=np.int64)
        i = np.asarray(items, dtype=np.int64)
        out = np.full(len(u), self.mu)
        ku = (u >= 0) & (u < len(self.bu))
        ki = (i >= 0) & (i < len(self.bi))
        ku[ku] &= self.seen_u[u[ku]]
        ki[ki] &= self.seen_i[i[ki]]
        out[ku] += self.bu[u[ku]]
        out[ki] += self.bi[i[ki]]
        both = ku & ki
        out[both] += np.einsum("ij,ij->i", self.P[u[both]], self.Q[i[both]])
        return out

    def rmse(self, users, items, ratings):
        p = np.clip(self.predict(users, items), 1.0, 5.0)
        return float(np.sqrt(np.mean((ratings - p) ** 2)))


def fit_mf(hist: pl.DataFrame, n_users: int, n_items: int, **kw):
    """Train on every rating available before the evaluation period starts."""
    uu = hist["u_i"].to_numpy().astype(np.int64)
    ii = hist["b_i"].to_numpy().astype(np.int64)
    rr = hist["stars"].to_numpy().astype(np.float64)
    print(f"[mf] training on {hist.height:,} ratings, "
          f"{len(np.unique(uu)):,} users, {len(np.unique(ii)):,} items")
    return BiasedMF(**kw).fit(uu, ii, rr, n_users, n_items)


def mf_scores(mf, df: pl.DataFrame):
    return mf.predict(df["u_i"].to_numpy(), df["b_i"].to_numpy())


# ----------------------------------------------------------------- Model 3
def downsample_negatives(df: pl.DataFrame, n_neg=NEG_PER_QUERY_TRAIN, seed=SEED):
    """Keep the positive plus up to n_neg random negatives per query."""
    rng = np.random.default_rng(seed)
    df = df.with_columns(r=pl.Series(rng.random(df.height).astype(np.float32)))
    pos = df.filter(pl.col("label") == 1)
    neg = (df.filter(pl.col("label") == 0).sort(["qid", "r"])
             .group_by("qid", maintain_order=True).head(n_neg))
    return pl.concat([pos, neg]).drop("r").sort(["qid", "b_i"])


def _X(df: pl.DataFrame, features=None):
    """Cast to float32 inside Polars; .to_numpy().astype() would build a
    float64 copy of the whole matrix first."""
    return df.select([pl.col(f).cast(pl.Float32)
                      for f in (features or FEATURES)]).to_numpy()


def _xy(df: pl.DataFrame, features=None):
    X = _X(df, features)
    y = df["label"].to_numpy().astype(int)
    grp = df.group_by("qid", maintain_order=True).agg(pl.len().alias("n"))["n"].to_numpy()
    return X, y, grp


def fit_lgbm(train_df: pl.DataFrame, holdout_frac=0.15, seed=SEED,
             features=None, **kw):
    features = features or FEATURES
    qids = np.array(sorted(train_df["qid"].unique().to_list()))
    rng = np.random.default_rng(seed)
    rng.shuffle(qids)
    n_hold = max(1, int(holdout_frac * len(qids)))
    hold = pl.Series(qids[:n_hold]).implode()

    tr = train_df.filter(~pl.col("qid").is_in(hold)).sort(["qid", "b_i"])
    va = train_df.filter(pl.col("qid").is_in(hold)).sort(["qid", "b_i"])
    Xtr, ytr, gtr = _xy(tr, features)
    Xva, yva, gva = _xy(va, features)
    print(f"[lgbm] train queries={len(gtr):,} rows={len(ytr):,} | "
          f"valid queries={len(gva):,} rows={len(yva):,}")

    # single-threaded + deterministic: LightGBM's multithreaded histogram
    # building is not reproducible, and the report quotes these numbers.
    params = dict(objective="lambdarank", metric="ndcg", n_estimators=300,
                  learning_rate=0.05, num_leaves=31, min_child_samples=50,
                  random_state=seed, n_jobs=1, deterministic=True,
                  force_row_wise=True, verbose=-1)
    params.update(kw)
    model = lgb.LGBMRanker(**params)
    model.fit(Xtr, ytr, group=gtr, eval_at=[10],
              eval_set=[(Xva, yva)], eval_group=[gva],
              callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(50)])
    best = model.best_score_.get("valid_0", {}).get("ndcg@10")
    print(f"[lgbm] best iteration={model.best_iteration_}  valid NDCG@10={best}")
    imp = (pl.DataFrame({"feature": features,
                         "gain": model.booster_.feature_importance("gain")})
             .sort("gain", descending=True))
    return model, imp, {"best_iteration": int(model.best_iteration_ or params["n_estimators"]),
                        "valid_ndcg@10": None if best is None else round(float(best), 4),
                        "n_train_queries": int(len(gtr)), "n_valid_queries": int(len(gva))}


def lgbm_scores(model, df: pl.DataFrame, features=None):
    return model.predict(_X(df, features))
