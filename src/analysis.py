"""Follow-up analyses promised in the intermediate report:
tuning, feature-group ablation, cold-start/error breakdown, and a radius sweep.

Everything selects on held-out TRAINING queries; the test split is only ever
scored, never used to choose anything.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (DATA, FEATURES, K, RESULTS, SEED, TEST_END, TEST_START,
                    TRAIN_END, TRAIN_START)
import evaluate as ev
import features as ft
import models as md

GROUPS = {
    "geography": ["distance_km"],
    "ratings": ["avg_stars", "n_reviews", "log1p_n_reviews", "smoothed_stars"],
    "price": ["price", "user_avg_price", "price_diff"],
    "cuisine": ["cat_match_max", "cat_match_sum"],
}


def load():
    rv, rest, _, biz_map = ft.encode(pl.read_parquet(DATA / "reviews.parquet"),
                                     pl.read_parquet(DATA / "restaurants.parquet"))
    return rv, rest, biz_map


def build(rv, rest, radius):
    tr_long, tr_s, tr_hist = ft.build_queries(rv, rest, TRAIN_START, TRAIN_END,
                                              radius_km=radius, name=f"train r={radius}")
    tr_df, _ = ft.build_features(tr_long, tr_hist, rest)
    tr_small = md.downsample_negatives(tr_df)
    del tr_df, tr_long
    te_long, te_s, te_hist = ft.build_queries(rv, rest, TEST_START, TEST_END,
                                              radius_km=radius, name=f"test r={radius}")
    te_df, _ = ft.build_features(te_long, te_hist, rest)
    del te_long
    return tr_small, te_df, te_hist, tr_s, te_s


def _score(tr_small, te_df, features=None, **kw):
    model, imp, info = md.fit_lgbm(tr_small, features=features, **kw)
    s = md.lgbm_scores(model, te_df, features=features)
    return s, info, model


# ------------------------------------------------------------------ tuning
def tuning(tr_small, te_df, qid, lab):
    grid = [dict(learning_rate=lr, num_leaves=nl, n_estimators=600)
            for lr in (0.03, 0.05, 0.1) for nl in (15, 31, 63)]
    rows = []
    for g in grid:
        s, info, _ = _score(tr_small, te_df, **g)
        m = ev.metrics(qid, lab, s, model="tuned")
        rows.append({**g, "valid_ndcg@10": info["valid_ndcg@10"],
                     "best_iteration": info["best_iteration"],
                     f"test_Hit@{K}": m[f"Hit@{K}"], f"test_NDCG@{K}": m[f"NDCG@{K}"]})
        print(f"[tune] lr={g['learning_rate']} leaves={g['num_leaves']} "
              f"valid={info['valid_ndcg@10']} test Hit@{K}={m[f'Hit@{K}']}")
    best = max(rows, key=lambda r: r["valid_ndcg@10"] or 0)
    print(f"[tune] selected on VALIDATION: {best}")
    return rows, best


# --------------------------------------------------------------- ablation
def ablation(tr_small, te_df, qid, lab):
    rows = []
    s, _, _ = _score(tr_small, te_df)
    base = ev.metrics(qid, lab, s, model="all features")
    rows.append({"setting": "all features", "n_features": len(FEATURES),
                 f"Hit@{K}": base[f"Hit@{K}"], f"NDCG@{K}": base[f"NDCG@{K}"],
                 "mean_rank": base["mean_rank"]})
    for name, cols in GROUPS.items():
        for mode in ("only", "without"):
            feats = cols if mode == "only" else [f for f in FEATURES if f not in cols]
            if not feats:
                continue
            s, _, _ = _score(tr_small, te_df, features=feats)
            m = ev.metrics(qid, lab, s, model=name)
            rows.append({"setting": f"{mode} {name}", "n_features": len(feats),
                         f"Hit@{K}": m[f"Hit@{K}"], f"NDCG@{K}": m[f"NDCG@{K}"],
                         "mean_rank": m["mean_rank"]})
            print(f"[ablate] {mode:7s} {name:10s} ({len(feats):2d} feats)  "
                  f"Hit@{K}={m[f'Hit@{K}']:.4f}  NDCG@{K}={m[f'NDCG@{K}']:.4f}")
    return rows


# ------------------------------------------------------- cold start / error
def cold_start(te_df, te_hist, qid, lab, scores: dict):
    """Break the test queries down by user experience and target popularity."""
    hist_n = (te_hist.group_by("u_i").agg(pl.len().alias("user_hist"))
                     .rename({"u_i": "u_i"}))
    pos = (te_df.filter(pl.col("label") == 1)
                .select(["qid", "u_i", "n_reviews"])
                .rename({"n_reviews": "target_n_reviews"})
                .join(hist_n, on="u_i", how="left")
                .sort("qid"))
    ranks = {n: ev.rank_of_positive(qid, lab, s)[0] for n, s in scores.items()}

    def bucketize(vals, edges, labels):
        out = np.full(len(vals), labels[-1], dtype=object)
        for lo, lab_ in zip(edges[::-1], labels[-2::-1]):
            out[vals < lo] = lab_
        return out

    uh = pos["user_hist"].fill_null(0).to_numpy()
    tn = pos["target_n_reviews"].fill_null(0).to_numpy()
    dims = {
        "user_history_reviews": bucketize(uh, [10, 25, 100], ["5-9", "10-24", "25-99", "100+"]),
        "target_review_count": bucketize(tn, [10, 50, 200], ["<10", "10-49", "50-199", "200+"]),
    }
    rows = []
    for dim, buckets in dims.items():
        for b in sorted(set(buckets), key=str):
            sel = buckets == b
            if sel.sum() == 0:
                continue
            row = {"dimension": dim, "bucket": b, "n_queries": int(sel.sum())}
            for n, r in ranks.items():
                row[f"{n} Hit@{K}"] = round(float((r[sel] <= K).mean()), 4)
                row[f"{n} mean_rank"] = round(float(r[sel].mean()), 1)
            rows.append(row)
            print(f"[cold] {dim:22s} {str(b):8s} n={int(sel.sum()):5d}  " +
                  "  ".join(f"{n}:{row[f'{n} Hit@{K}']:.4f}" for n in ranks))
    return rows


# ----------------------------------------------------------- radius sweep
def radius_sweep(rv, rest, radii):
    rows = []
    for r in radii:
        tr_small, te_df, te_hist, tr_s, te_s = build(rv, rest, r)
        qid, lab = te_df["qid"].to_numpy(), te_df["label"].to_numpy()
        out = {"radius_km": r, "n_test_queries": te_s["n_queries"],
               "pct_dropped": te_s["pct_queries_dropped"],
               "mean_candidates": te_s["mean_candidates_per_query"]}
        out["random " + f"Hit@{K}"] = ev.random_baseline(qid, lab)[f"Hit@{K}"]
        st = md.star_scores(te_df)["Model 1: star rating (avg stars)"]
        out["stars " + f"Hit@{K}"] = ev.metrics(qid, lab, st)[f"Hit@{K}"]
        s, _, _ = _score(tr_small, te_df)
        m = ev.metrics(qid, lab, s)
        out["lgbm " + f"Hit@{K}"] = m[f"Hit@{K}"]
        out["lgbm " + f"NDCG@{K}"] = m[f"NDCG@{K}"]
        out["lgbm mean_rank"] = m["mean_rank"]
        rows.append(out)
        print(f"[radius] {r} km -> {out}")
        del tr_small, te_df, te_hist
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--radii", default="3,5,10")
    ap.add_argument("--skip", default="", help="comma list: tuning,ablation,coldstart,radius")
    args = ap.parse_args()
    skip = set(x.strip() for x in args.skip.split(",") if x.strip())

    rv, rest, _ = load()
    tr_small, te_df, te_hist, tr_s, te_s = build(rv, rest, 3.0)
    qid, lab = te_df["qid"].to_numpy(), te_df["label"].to_numpy()
    out = {}

    if "ablation" not in skip:
        rows = ablation(tr_small, te_df, qid, lab)
        pl.DataFrame(rows).write_csv(RESULTS / "analysis_ablation.csv"); out["ablation"] = rows
    if "tuning" not in skip:
        rows, best = tuning(tr_small, te_df, qid, lab)
        pl.DataFrame(rows).write_csv(RESULTS / "analysis_tuning.csv")
        out["tuning"] = {"grid": rows, "selected_on_validation": best}
    if "coldstart" not in skip:
        base, _, _ = _score(tr_small, te_df)
        sc = {"stars": md.star_scores(te_df)["Model 1: star rating (avg stars)"],
              "lgbm": base}
        rows = cold_start(te_df, te_hist, qid, lab, sc)
        pl.DataFrame(rows).write_csv(RESULTS / "analysis_coldstart.csv"); out["coldstart"] = rows
    if "radius" not in skip:
        del tr_small, te_df, te_hist
        rows = radius_sweep(rv, rest, [float(x) for x in args.radii.split(",")])
        pl.DataFrame(rows).write_csv(RESULTS / "analysis_radius.csv"); out["radius"] = rows

    (RESULTS / "analysis.json").write_text(json.dumps(out, indent=2, default=str))
    print("\n[analysis] wrote results/analysis*.csv and results/analysis.json")


if __name__ == "__main__":
    main()
