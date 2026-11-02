"""Steps 2 and 3: build ranking queries and their features.

Everything a query sees is computed from reviews strictly BEFORE that split's
period start, so no feature can look into the future.

Users and restaurants are carried as small integer codes (``u_i``, ``b_i``)
rather than Yelp's 22-character id strings. At ~20M candidate rows the string
columns alone cost several GB once they are joined a few times, which does not
fit on a 16 GB laptop.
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


def encode(reviews: pl.DataFrame, rest: pl.DataFrame):
    """Replace the id strings with integer codes once, up front.

    Returns (reviews_coded, rest_coded, user_map, biz_map) where the maps are
    small frames kept for later work that needs the original ids.
    """
    biz_map = rest.select("business_id").with_row_index("b_i")
    user_map = reviews.select("user_id").unique().sort("user_id").with_row_index("u_i")
    rv = (reviews.join(biz_map, on="business_id", how="inner")
                 .join(user_map, on="user_id", how="inner")
                 .select(["u_i", "b_i", "stars", "date"]))
    rc = (rest.join(biz_map, on="business_id", how="inner")
              .select(["b_i", "latitude", "longitude", "price", "categories"]))
    return rv, rc, user_map, biz_map


def build_queries(reviews: pl.DataFrame, rest: pl.DataFrame, period_start: str,
                  period_end: str, radius_km: float = RADIUS_KM,
                  min_hist: int = MIN_HIST_REVIEWS, sample_frac: float | None = None,
                  seed: int = 412, name: str = "split"):
    """One query per eligible user: rank nearby restaurants, where the single
    positive is the first new restaurant in the period the user rated >= 4.

    `reviews` and `rest` must already be integer-coded by `encode`.
    Returns (long_table, stats, hist_reviews).
    """
    hist = reviews.filter(pl.col("date") < _dt(period_start))
    period = reviews.filter(
        (pl.col("date") >= _dt(period_start)) & (pl.col("date") < _dt(period_end))
    )
    print(f"[{name}] hist reviews={hist.height:,}  period reviews={period.height:,}")

    # --- eligible users: >= min_hist restaurant reviews before the period ---
    hc = hist.group_by("u_i").agg(pl.len().alias("n_hist"))
    eligible = hc.filter(pl.col("n_hist") >= min_hist).select("u_i")
    if sample_frac:
        eligible = eligible.sample(fraction=sample_frac, seed=seed)
    n_eligible = eligible.height
    print(f"[{name}] eligible users={n_eligible:,}")

    hist_e = hist.join(eligible, on="u_i", how="inner")
    seen_pairs = hist_e.select(["u_i", "b_i"]).unique()

    # --- target: first NEW restaurant in the period rated >= 4 ---
    targets = (period.join(eligible, on="u_i", how="inner")
                     .filter(pl.col("stars") >= 4)
                     .join(seen_pairs, on=["u_i", "b_i"], how="anti")
                     .sort(["date", "b_i"])      # b_i breaks ties on identical timestamps
                     .group_by("u_i", maintain_order=True).first()
                     .select(["u_i", "b_i", "date"])
                     .rename({"b_i": "target_b_i"}))
    print(f"[{name}] users with a valid target={targets.height:,}")

    # --- user centre = median lat/lon of the restaurants they already rated ---
    coords = rest.select(["b_i", "latitude", "longitude"])
    centers = (hist_e.select(["u_i", "b_i"]).unique()
                     .join(coords, on="b_i", how="inner")
                     .group_by("u_i")
                     .agg(pl.col("latitude").median().alias("c_lat"),
                          pl.col("longitude").median().alias("c_lon")))

    # --- "known" restaurants: at least one review before the period ---
    known = (hist.group_by("b_i").agg(pl.len().alias("n"))
                 .join(coords, on="b_i", how="inner")
                 .sort("b_i"))
    kb = known["b_i"].to_numpy()                     # known index -> b_i
    k_of_b = -np.ones(int(rest["b_i"].max()) + 1, dtype=np.int64)
    k_of_b[kb] = np.arange(len(kb))                  # b_i -> known index
    kb_lat = known["latitude"].to_numpy().astype(np.float64)
    kb_lon = known["longitude"].to_numpy().astype(np.float64)
    print(f"[{name}] known restaurants={len(kb):,}")

    # Polars does not guarantee join output order. Without this sort the query
    # ids get assigned differently between runs, which changes both the negative
    # sampling and the early-stopping holdout, and the reported numbers move.
    q = (targets.join(centers, on="u_i", how="inner")
                .drop_nulls(["c_lat", "c_lon"])
                .sort("u_i"))
    q_u = q["u_i"].to_numpy()
    q_lat = q["c_lat"].to_numpy().astype(np.float64)
    q_lon = q["c_lon"].to_numpy().astype(np.float64)
    q_tgt = k_of_b[q["target_b_i"].to_numpy()]       # known index of the target
    nq = len(q_u)

    # per-user history as known-index arrays, for exclusion from candidates
    hb = hist_e.select(["u_i", "b_i"]).unique().sort(["u_i", "b_i"])
    hb_u = hb["u_i"].to_numpy()
    hb_b = k_of_b[hb["b_i"].to_numpy()]
    order = np.argsort(hb_u, kind="stable")
    hb_u, hb_b = hb_u[order], hb_b[order]
    starts = np.searchsorted(hb_u, q_u, side="left")
    ends = np.searchsorted(hb_u, q_u, side="right")

    rows_q, rows_b, rows_d = [], [], []
    kept = np.zeros(nq, dtype=bool)
    CH = 400
    for s in range(0, nq, CH):
        e = min(s + CH, nq)
        d = haversine_km(q_lat[s:e, None], q_lon[s:e, None], kb_lat[None, :], kb_lon[None, :])
        mask = d <= radius_km
        for i in range(e - s):
            j = s + i
            mask[i, hb_b[starts[j]:ends[j]]] = False
            t = q_tgt[j]
            if t >= 0 and mask[i, t]:
                kept[j] = True
            else:
                mask[i, :] = False
        ri, rj = np.nonzero(mask)
        if ri.size:
            rows_q.append((ri + s).astype(np.int32))
            rows_b.append(rj.astype(np.int32))
            rows_d.append(d[ri, rj].astype(np.float32))
        del d, mask

    if not rows_q:
        raise RuntimeError(f"[{name}] no candidate rows produced")
    rq = np.concatenate(rows_q); rows_q.clear()
    rb = np.concatenate(rows_b); rows_b.clear()
    rd = np.concatenate(rows_d); rows_d.clear()

    # renumber the surviving queries 0..n-1
    new_id = -np.ones(nq, dtype=np.int32)
    new_id[kept] = np.arange(kept.sum(), dtype=np.int32)

    long = pl.DataFrame({
        "qid": new_id[rq],
        "u_i": q_u[rq].astype(np.uint32),
        "b_i": kb[rb].astype(np.uint32),
        "label": (rb == q_tgt[rq]).astype(np.int8),
        "distance_km": rd,
    }).sort(["qid", "b_i"])
    del rq, rb, rd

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
    global_mean = float(hist["stars"].mean())
    bstats = hist.group_by("b_i").agg(
        pl.col("stars").mean().alias("avg_stars"),
        pl.len().alias("n_reviews"),
    ).with_columns(
        pl.col("n_reviews").cast(pl.Float32).log1p().alias("log1p_n_reviews"),
        ((pl.col("n_reviews") * pl.col("avg_stars") + SMOOTHING_M * global_mean)
         / (pl.col("n_reviews") + SMOOTHING_M)).alias("smoothed_stars"),
    ).with_columns(pl.col("avg_stars").cast(pl.Float32),
                   pl.col("smoothed_stars").cast(pl.Float32),
                   pl.col("n_reviews").cast(pl.UInt32))

    df = long.join(bstats, on="b_i", how="left", maintain_order="left")
    df = df.join(rest.select(["b_i", "price"]), on="b_i", how="left", maintain_order="left")

    # --- user price preference from hist ---
    uprice = (hist.select(["u_i", "b_i"]).unique()
                  .join(rest.select(["b_i", "price"]), on="b_i", how="inner")
                  .drop_nulls("price")
                  .group_by("u_i")
                  .agg(pl.col("price").mean().cast(pl.Float32).alias("user_avg_price")))
    df = df.join(uprice, on="u_i", how="left", maintain_order="left")
    df = df.with_columns(
        pl.col("price").cast(pl.Float32),
        (pl.col("price") - pl.col("user_avg_price")).abs().cast(pl.Float32).alias("price_diff"),
    )

    # --- cuisine match, via sparse user-category / business-category matrices ---
    n_b = int(rest["b_i"].max()) + 1
    cat_rows = rest.select(["b_i", "categories"]).to_dicts()
    cat_of = {r["b_i"]: split_cats(r["categories"]) for r in cat_rows}
    cats = sorted({c for v in cat_of.values() for c in v})
    cat_ix = {c: i for i, c in enumerate(cats)}

    br, bc = [], []
    for b, cs in cat_of.items():
        for c in cs:
            br.append(b); bc.append(cat_ix[c])
    B = sp.csr_matrix((np.ones(len(br), dtype=np.float32), (br, bc)),
                      shape=(n_b, len(cats)))

    n_u = int(long["u_i"].max()) + 1
    hist_ub = (hist.select(["u_i", "b_i"]).unique()
                   .group_by("u_i").agg(pl.col("b_i")))
    ur, uc, uv = [], [], []
    for r in hist_ub.to_dicts():
        u = r["u_i"]
        if u >= n_u:
            continue
        bids = r["b_i"]
        cnt = Counter()
        for b in bids:
            for c in cat_of.get(b, ()):
                cnt[c] += 1
        n = max(len(bids), 1)
        for c, k in cnt.items():
            ur.append(u); uc.append(cat_ix[c]); uv.append(k / n)
    U = sp.csr_matrix((np.array(uv, dtype=np.float32), (ur, uc)), shape=(n_u, len(cats)))
    del ur, uc, uv, br, bc

    ui = df["u_i"].to_numpy()
    bi = df["b_i"].to_numpy()
    cm_max = np.zeros(len(ui), dtype=np.float32)
    cm_sum = np.zeros(len(ui), dtype=np.float32)
    CH = 1_000_000
    for s in range(0, len(ui), CH):
        e = min(s + CH, len(ui))
        prod = U[ui[s:e]].multiply(B[bi[s:e]])
        cm_sum[s:e] = np.asarray(prod.sum(axis=1)).ravel()
        cm_max[s:e] = np.asarray(prod.max(axis=1).todense()).ravel()
        del prod

    df = df.with_columns(cat_match_max=pl.Series(cm_max),
                         cat_match_sum=pl.Series(cm_sum))
    return df.sort(["qid", "b_i"]), {"global_mean_stars_hist": round(global_mean, 4),
                                     "n_categories": len(cats)}
