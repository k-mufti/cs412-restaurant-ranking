"""Orchestrate the whole experiment: queries -> features -> models -> metrics."""
import argparse
import gc
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import (DATA, FEATURES, K, RESULTS, TEST_END, TEST_START,
                    TRAIN_END, TRAIN_START)
import evaluate as ev
import features as ft
import models as md


def sanity_checks(test_df, train_hist, test_hist, scores):
    """The checks the report claims were run. Returns a dict of their results."""
    out = {}
    out["train_hist_max_date_before_train_start"] = str(train_hist["date"].max()) < TRAIN_START
    out["test_hist_max_date_before_test_start"] = str(test_hist["date"].max()) < TEST_START
    # the positive must never be a restaurant the user already reviewed
    hist_pairs = test_hist.select(["u_i", "b_i"]).unique()
    pos = test_df.filter(pl.col("label") == 1).select(["u_i", "b_i"])
    out["positives_overlapping_user_history"] = int(
        pos.join(hist_pairs, on=["u_i", "b_i"], how="inner").height)
    out["exactly_one_positive_per_query"] = bool(
        test_df.group_by("qid").agg(pl.col("label").sum().alias("s"))["s"].unique().to_list() == [1]
    )
    const = {}
    for name, sc in scores.items():
        d = test_df.select("qid").with_columns(s=pl.Series(sc))
        nun = d.group_by("qid").agg(pl.col("s").n_unique().alias("u"))["u"].to_numpy()
        const[name] = int(np.sum(nun == 1))
    out["queries_with_constant_scores_per_model"] = const
    out["no_feature_columns_missing"] = [f for f in FEATURES if f not in test_df.columns] == []
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sample-frac", type=float, default=None,
                    help="sample this fraction of eligible users (quick debug run)")
    ap.add_argument("--tag", default="full")
    ap.add_argument("--mf-epochs", type=int, default=20)
    ap.add_argument("--with-text", action="store_true",
                    help="also train Model 4 (Model 3 + DistilBERT review text)")
    ap.add_argument("--text-dims", type=int, default=32)
    ap.add_argument("--text-per-biz", type=int, default=20)
    args = ap.parse_args()

    RESULTS.mkdir(exist_ok=True)
    rest_raw = pl.read_parquet(DATA / "restaurants.parquet")
    rv_raw = pl.read_parquet(DATA / "reviews.parquet")
    print(f"[run] restaurants={rest_raw.height:,} reviews={rv_raw.height:,}")

    rv, rest, user_map, biz_map = ft.encode(rv_raw, rest_raw)
    user_map.write_parquet(DATA / "user_map.parquet")
    biz_map.write_parquet(DATA / "biz_map.parquet")
    n_users, n_items = user_map.height, biz_map.height
    del rv_raw, rest_raw
    gc.collect()

    # ---------------- Steps 2 and 3: queries and features, both splits -------
    tr_long, tr_stats, tr_hist = ft.build_queries(
        rv, rest, TRAIN_START, TRAIN_END, sample_frac=args.sample_frac, name="train")
    tr_df, tr_fstats = ft.build_features(tr_long, tr_hist, rest)
    del tr_long
    gc.collect()
    tr_small = md.downsample_negatives(tr_df)
    print(f"[lgbm] training rows after negative downsampling: {tr_small.height:,}")
    del tr_df                      # the full train candidate set is no longer needed
    gc.collect()

    te_long, te_stats, te_hist = ft.build_queries(
        rv, rest, TEST_START, TEST_END, sample_frac=args.sample_frac, name="test")
    te_df, te_fstats = ft.build_features(te_long, te_hist, rest)
    del te_long
    gc.collect()
    te_df.write_parquet(DATA / "test_features.parquet")
    tr_small.write_parquet(DATA / "train_features_downsampled.parquet")

    split_stats = {"train": {**tr_stats, **tr_fstats}, "test": {**te_stats, **te_fstats}}
    (RESULTS / "split_stats.json").write_text(json.dumps(split_stats, indent=2))
    print(json.dumps(split_stats, indent=2))

    qid = te_df["qid"].to_numpy()
    lab = te_df["label"].to_numpy()
    rows, scores = [], {}

    # ---------------- Random reference ----------------
    rows.append(ev.random_baseline(qid, lab))

    # ---------------- Model 1 ----------------
    for name, sc in md.star_scores(te_df).items():
        scores[name] = sc
        rows.append(ev.metrics(qid, lab, sc, model=name))
    _save(rows, split_stats)
    print("[run] model 1 done, metrics saved")

    # ---------------- Model 2: matrix factorization ----------------
    mf = md.fit_mf(te_hist, n_users, n_items, epochs=args.mf_epochs)
    period = rv.filter((pl.col("date") >= pl.lit(TEST_START).str.to_datetime("%Y-%m-%d")) &
                       (pl.col("date") < pl.lit(TEST_END).str.to_datetime("%Y-%m-%d")))
    pu = period["u_i"].to_numpy().astype(np.int64)
    pi = period["b_i"].to_numpy().astype(np.int64)
    seen = mf.seen_u[pu] & mf.seen_i[pi]
    mf_rmse_test = None
    if seen.any():
        mf_rmse_test = round(mf.rmse(pu[seen], pi[seen],
                                     period["stars"].to_numpy().astype(float)[seen]), 4)
        print(f"[mf] test-period RMSE (seen users+items, n={int(seen.sum()):,}) = {mf_rmse_test}")

    sc = md.mf_scores(mf, te_df)
    scores["Model 2: matrix factorization"] = sc
    rows.append(ev.metrics(qid, lab, sc, model="Model 2: matrix factorization"))

    plt.figure(figsize=(5, 3.2))
    plt.plot(range(1, len(mf.history) + 1), mf.history, marker="o", ms=3)
    plt.xlabel("epoch"); plt.ylabel("train RMSE")
    plt.title("Matrix factorization training RMSE")
    plt.tight_layout(); plt.savefig(RESULTS / "mf_rmse.png", dpi=160); plt.close()
    _save(rows, split_stats)
    print("[run] model 2 done, metrics saved")

    # ---------------- Model 3: LightGBM LambdaRank ----------------
    lgbm, imp, lgbm_info = md.fit_lgbm(tr_small)
    sc = md.lgbm_scores(lgbm, te_df)
    scores["Model 3: LightGBM LambdaRank"] = sc
    rows.append(ev.metrics(qid, lab, sc, model="Model 3: LightGBM LambdaRank"))

    imp.write_csv(RESULTS / "feature_importance.csv")
    plt.figure(figsize=(6, 3.6))
    plt.barh(imp["feature"].to_list()[::-1], imp["gain"].to_numpy()[::-1], color="#4477aa")
    plt.xlabel("LightGBM gain"); plt.title("Feature importance (Model 3)")
    plt.tight_layout(); plt.savefig(RESULTS / "feature_importance.png", dpi=160); plt.close()

    # ---------------- Model 4: Model 3 plus DistilBERT review text ----------
    text_info = None
    if args.with_text:
        import text_features as tf
        tr_txt, te_txt, text_info = tf.build(
            biz_map, TRAIN_START, TEST_START,
            n_components=args.text_dims, per_biz=args.text_per_biz)
        cols = tf.txt_cols(args.text_dims)
        feats4 = FEATURES + cols
        tr4 = (tr_small.join(tr_txt, on="b_i", how="left", maintain_order="left")
                       .sort(["qid", "b_i"]))
        te4 = (te_df.join(te_txt, on="b_i", how="left", maintain_order="left")
                    .sort(["qid", "b_i"]))
        lgbm4, imp4, info4 = md.fit_lgbm(tr4, features=feats4)
        sc = md.lgbm_scores(lgbm4, te4, features=feats4)
        name4 = "Model 4: LightGBM + DistilBERT text"
        scores[name4] = sc
        rows.append(ev.metrics(qid, lab, sc, model=name4))
        imp4.write_csv(RESULTS / "feature_importance_model4.csv")
        text_info["lgbm"] = info4
        # how much of the model's attention the text actually got
        txt_gain = float(imp4.filter(pl.col("feature").str.starts_with("txt_"))["gain"].sum())
        tot_gain = float(imp4["gain"].sum())
        text_info["text_share_of_gain"] = round(txt_gain / max(tot_gain, 1e-9), 4)
        print(f"[text] text features take {text_info['text_share_of_gain']:.1%} of total gain")
        _save(rows, split_stats)

    # ---------------- Figures, sanity checks, save ----------------
    main_models = [r for r in rows if not r["model"].startswith("extra")]
    plt.figure(figsize=(7, 3.6))
    names = [r["model"].replace("Model ", "M").split(" (")[0] for r in main_models]
    x = np.arange(len(names))
    plt.bar(x - 0.2, [r[f"Hit@{K}"] for r in main_models], 0.4, label=f"Hit@{K}")
    plt.bar(x + 0.2, [r[f"NDCG@{K}"] for r in main_models], 0.4, label=f"NDCG@{K}")
    plt.xticks(x, names, rotation=20, ha="right", fontsize=8)
    plt.ylabel("score"); plt.legend(); plt.title("Test-split ranking quality")
    plt.tight_layout(); plt.savefig(RESULTS / "model_comparison.png", dpi=160); plt.close()

    checks = sanity_checks(te_df, tr_hist, te_hist, scores)
    checks["mf_test_period_rmse"] = mf_rmse_test
    checks["mf_final_train_rmse"] = round(mf.history[-1], 4) if mf.history else None
    checks["lgbm"] = lgbm_info
    checks["model4_text"] = text_info
    _save(rows, split_stats, checks)
    print("\n[run] sanity checks:\n" + json.dumps(checks, indent=2))
    print("\n[run] final metrics:")
    with pl.Config(tbl_rows=20, fmt_str_lengths=40, tbl_width_chars=160):
        print(pl.DataFrame(rows))


def _save(rows, split_stats, checks=None):
    pl.DataFrame(rows).write_csv(RESULTS / "metrics.csv")
    payload = {"metrics": rows, "splits": split_stats}
    if checks is not None:
        payload["sanity_checks"] = checks
    (RESULTS / "metrics.json").write_text(json.dumps(payload, indent=2, default=str))


if __name__ == "__main__":
    main()
