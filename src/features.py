"""Steps 2 and 3: build ranking queries and their features.

Everything a query sees is computed from reviews strictly BEFORE that split's
period start, so no feature can look into the future.
"""
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import polars as pl
import scipy.sparse as sp

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import MIN_HIST_REVIEWS, RADIUS_KM, SMOOTHING_M

EARTH_R_KM = 6371.0088
GENERIC_CATS = {"restaurants", "food"}


def haversine_km(lat1, lon1, lat2, lon2):
    p1, p2 = np.radians(lat1), np.radians(lat2)
    dp = p2 - p1
    dl = np.radians(lon2) - np.radians(lon1)
    a = np.sin(dp / 2.0) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2.0) ** 2
    return 2.0 * EARTH_R_KM * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def split_cats(s: str):
    out = []
    for c in (s or "").split(", "):
        c = c.strip()
        if c and c.lower() not in GENERIC_CATS:
            out.append(c)
    return out


def _dt(s):
    return pl.lit(s).str.to_datetime("%Y-%m-%d")


def build_queries(reviews: pl.DataFrame, rest: pl.DataFrame, period_start: str,
                  period_end: str, radius_km: float = RADIUS_KM,
                  min_hist: int = MIN_HIST_REVIEWS, sample_frac: float | None = None,
                  seed: int = 412, name: str = "split"):
    """One query per eligible user: rank nearby restaurants, the one positive
    is the first new restaurant in the period that the user rated >= 4.

    Returns (long_table, stats, hist_reviews).
    """
    hist = reviews.filter(pl.col("date") < _dt(period_start))
    period = reviews.filter(
        (pl.col("date") >= _dt(period_start)) & (pl.col("date") < _dt(period_end))
    )
    print(f"[{name}] hist reviews={hist.height:,}  period reviews={period.height:,}")

    # --- eligible users: >= min_hist restaurant reviews before the period ---
    hc = hist.group_by("user_id").agg(pl.len().alias("n_hist"))
    eligible = hc.filter(pl.col("n_hist") >= min_hist).select("user_id")
    if sample_frac:
        eligible = eligible.sample(fraction=sample_frac, seed=seed)
    n_eligible = eligible.height
    print(f"[{name}] eligible users={n_eligible:,}")

    hist_e = hist.join(eligible, on="user_id", how="inner")
    seen_pairs = hist_e.select(["user_id", "business_id"]).unique()

    # --- target: first NEW restaurant in the period rated >= 4 ---
    cand_targets = (period.join(eligible, on="user_id", how="inner")
                          .filter(pl.col("stars") >= 4)
                          .join(seen_pairs, on=["user_id", "business_id"], how="anti")
                          .sort("date"))
    targets = cand_targets.group_by("user_id").first().select(
        ["user_id", "business_id", "stars", "date"]
    ).rename({"business_id": "target_business_id"})
    print(f"[{name}] users with a valid target={targets.height:,}")

    # --- user centre = median lat/lon of the restaurants they already rated ---
    coords = rest.select(["business_id", "latitude", "longitude"])
    centers = (hist_e.select(["user_id", "business_id"]).unique()
                     .join(coords, on="business_id", how="inner")
                     .group_by("user_id")
                     .agg(pl.col("latitude").median().alias("c_lat"),
                          pl.col("longitude").median().alias("c_lon")))

    # --- "known" restaurants: at least one review before the period ---
    known = (hist.group_by("business_id")
                 .agg(pl.len().alias("n_reviews"), pl.col("stars").mean().alias("avg_stars"))
                 .join(coords, on="business_id", how="inner"))
    kb = known["business_id"].to_list()
    kidx = {b: i for i, b in enumerate(kb)}
    kb_lat = known["latitude"].to_numpy().astype(np.float64)
    kb_lon = known["longitude"].to_numpy().astype(np.float64)
    print(f"[{name}] known restaurants={len(kb):,}")

    q = targets.join(centers, on="user_id", how="inner").drop_nulls(["c_lat", "c_lon"])
    q_user = q["user_id"].to_list()
    q_lat = q["c_lat"].to_numpy().astype(np.float64)
    q_lon = q["c_lon"].to_numpy().astype(np.float64)
    q_tgt = np.array([kidx.get(b, -1) for b in q["target_business_id"].to_list()], dtype=np.int64)
    nq = len(q_user)

    # per-user history as known-index arrays, for exclusion
    hb = (hist_e.select(["user_id", "business_id"]).unique()
                .group_by("user_id").agg(pl.col("business_id")))
    hist_map = {r["user_id"]: r["business_id"] for r in hb.to_dicts()}
    hist_kidx = [
        np.array([kidx[b] for b in hist_map.get(u, []) if b in kidx], dtype=np.int64)
        for u in q_user
    ]

    rows_q, rows_b, rows_d = [], [], []
    kept = np.zeros(nq, dtype=bool)
    CH = 400
    for s in range(0, nq, CH):
        e = min(s + CH, nq)
        d = haversine_km(q_lat[s:e, None], q_lon[s:e, None], kb_lat[None, :], kb_lon[None, :])
        mask = d <= radius_km
        for i in range(e - s):
            mask[i, hist_kidx[s + i]] = False
            t = q_tgt[s + i]
            if t >= 0 and mask[i, t]:
                kept[s + i] = True
            else:
                mask[i, :] = False
        ri, rj = np.nonzero(mask)
        if ri.size:
            rows_q.append(ri + s)
            rows_b.append(rj)
            rows_d.append(d[ri, rj])

    if not rows_q:
        raise RuntimeError(f"[{name}] no candidate rows produced")
    rq = np.concatenate(rows_q)
    rb = np.concatenate(rows_b)
    rd = np.concatenate(rows_d)

    # renumber surviving queries 0..n-1
    new_id = -np.ones(nq, dtype=np.int64)
    new_id[kept] = np.arange(kept.sum())
    qid = new_id[rq]
    users = np.array(q_user, dtype=object)[rq]
    biz = np.array(kb, dtype=object)[rb]
    label = (rb == q_tgt[rq]).astype(np.int8)

    long = pl.DataFrame({
        "qid": qid, "user_id": list(users), "business_id": list(biz),
        "label": label, "distance_km": rd,
    }).sort(["qid", "business_id"])

    per_q = long.group_by("qid").agg(pl.len().alias("n_cand"))
    n_dropped = int(nq - kept.sum())
    stats = {
        "split": name,
        "period_start": period_start,
        "period_end": period_end,
        "n_hist_reviews": int(hist.height),
        "n_period_reviews": int(period.height),
        "n_eligible_users": int(n_eligible),
        "n_users_with_target": int(targets.height),
        "n_queries": int(kept.sum()),
        "n_queries_dropped_target_not_in_candidates": n_dropped,
        "pct_queries_dropped": round(100.0 * n_dropped / max(nq, 1), 2),
        "n_known_restaurants": int(len(kb)),
        "mean_candidates_per_query": round(float(per_q["n_cand"].mean()), 1),
        "median_candidates_per_query": float(per_q["n_cand"].median()),
        "min_candidates_per_query": int(per_q["n_cand"].min()),
        "max_candidates_per_query": int(per_q["n_cand"].max()),
        "n_candidate_rows": int(long.height),
    }
    print(f"[{name}] queries={stats['n_queries']:,} "
          f"dropped={n_dropped:,} ({stats['pct_queries_dropped']}%) "
          f"mean candidates={stats['mean_candidates_per_query']}")
    return long, stats, hist


def build_features(long: pl.DataFrame, hist: pl.DataFrame, rest: pl.DataFrame):
    """Attach features computed only from `hist` (pre-period reviews)."""
    # --- restaurant popularity / quality from hist ---
    global_mean = float(hist["stars"].mean())
    bstats = hist.group_by("business_id").agg(
        pl.col("stars").mean().alias("avg_stars"),
        pl.len().alias("n_reviews"),
    ).with_columns(
        pl.col("n_reviews").cast(pl.Float64).log1p().alias("log1p_n_reviews"),
        ((pl.col("n_reviews") * pl.col("avg_stars") + SMOOTHING_M * global_mean)
         / (pl.col("n_reviews") + SMOOTHING_M)).alias("smoothed_stars"),
    )

    df = long.join(bstats, on="business_id", how="left")
    df = df.join(rest.select(["business_id", "price", "categories"]), on="business_id", how="left")

    # --- user price preference from hist ---
    uprice = (hist.select(["user_id", "business_id"]).unique()
                  .join(rest.select(["business_id", "price"]), on="business_id", how="inner")
                  .drop_nulls("price")
                  .group_by("user_id")
                  .agg(pl.col("price").mean().alias("user_avg_price")))
    df = df.join(uprice, on="user_id", how="left")
    df = df.with_columns((pl.col("price") - pl.col("user_avg_price")).abs().alias("price_diff"))

    # --- cuisine match, via sparse user-category / business-category matrices ---
    cat_of = {r["business_id"]: split_cats(r["categories"])
              for r in rest.select(["business_id", "categories"]).to_dicts()}
    cats = sorted({c for v in cat_of.values() for c in v})
    cat_ix = {c: i for i, c in enumerate(cats)}

    hist_ub = hist.select(["user_id", "business_id"]).unique()
    users = sorted(df["user_id"].unique().to_list())
    u_ix = {u: i for i, u in enumerate(users)}
    per_user = {}
    for r in hist_ub.group_by("user_id").agg(pl.col("business_id")).to_dicts():
        if r["user_id"] in u_ix:
            per_user[r["user_id"]] = r["business_id"]

    ur, uc, uv = [], [], []
    for u, bids in per_user.items():
        cnt = Counter()
        for b in bids:
            for c in cat_of.get(b, ()):
                cnt[c] += 1
        n = max(len(bids), 1)
        i = u_ix[u]
        for c, k in cnt.items():
            ur.append(i); uc.append(cat_ix[c]); uv.append(k / n)
    U = sp.csr_matrix((uv, (ur, uc)), shape=(len(users), len(cats)))

    bizs = sorted(df["business_id"].unique().to_list())
    b_ix = {b: i for i, b in enumerate(bizs)}
    br, bc = [], []
    for b, i in b_ix.items():
        for c in cat_of.get(b, ()):
            br.append(i); bc.append(cat_ix[c])
    B = sp.csr_matrix((np.ones(len(br)), (br, bc)), shape=(len(bizs), len(cats)))

    ui = np.array([u_ix[u] for u in df["user_id"].to_list()], dtype=np.int64)
    bi = np.array([b_ix[b] for b in df["business_id"].to_list()], dtype=np.int64)
    cm_max = np.zeros(len(ui)); cm_sum = np.zeros(len(ui))
    CH = 500_000
    for s in range(0, len(ui), CH):
        e = min(s + CH, len(ui))
        prod = U[ui[s:e]].multiply(B[bi[s:e]])
        cm_sum[s:e] = np.asarray(prod.sum(axis=1)).ravel()
        cm_max[s:e] = np.asarray(prod.max(axis=1).todense()).ravel()

    df = df.with_columns(
        cat_match_max=pl.Series(cm_max),
        cat_match_sum=pl.Series(cm_sum),
        price=pl.col("price").cast(pl.Float64),
    )
    return df.sort(["qid", "business_id"]), {"global_mean_stars_hist": round(global_mean, 4),
                                             "n_categories": len(cats)}
