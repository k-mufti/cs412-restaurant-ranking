"""Step 1: filter the Yelp Open Dataset down to restaurants in one city.

business.json is read with pandas because the nested `attributes` field has
inconsistent keys across rows, which breaks Polars' schema inference.
review.json (~5 GB) is never fully loaded: it is scanned lazily with Polars
and streamed to parquet.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import CITY, DATA, RESULTS, TEST_END

REVIEW_SCHEMA = {
    "review_id": pl.String,
    "user_id": pl.String,
    "business_id": pl.String,
    "stars": pl.Float64,
    "useful": pl.Int64,
    "funny": pl.Int64,
    "cool": pl.Int64,
    "text": pl.String,
    "date": pl.String,
}


def parse_price(attrs):
    """attributes["RestaurantsPriceRange2"] -> int 1..4, else None."""
    if not isinstance(attrs, dict):
        return None
    raw = attrs.get("RestaurantsPriceRange2")
    if raw is None:
        return None
    s = str(raw).strip().strip('"').strip("'")
    try:
        v = int(float(s))
    except (ValueError, TypeError):
        return None
    return v if 1 <= v <= 4 else None


def load_restaurants(data_dir: Path, city: str):
    """Return (restaurants_df, chosen_city). Falls back to the city with the
    most restaurants if the requested one is nearly empty in this dump."""
    path = data_dir / "yelp_academic_dataset_business.json"
    print(f"[prepare] reading {path}")
    biz = pd.read_json(path, lines=True)
    print(f"[prepare] {len(biz):,} businesses in dump")

    cats = biz["categories"].fillna("")
    is_rest = cats.str.contains("Restaurants", case=False, regex=False)
    rest = biz[is_rest].copy()
    rest["city_key"] = rest["city"].fillna("").str.strip().str.lower()

    counts = rest["city_key"].value_counts()
    want = city.strip().lower()
    chosen, note = city, ""
    if counts.get(want, 0) < 200:
        top = counts.index[0]
        chosen = rest.loc[rest["city_key"] == top, "city"].iloc[0]
        note = (f"requested city {city!r} had only {int(counts.get(want, 0))} "
                f"restaurants; using {chosen!r} ({int(counts.iloc[0])}) instead")
        print(f"[prepare] {note}")
        want = top

    sel = rest[rest["city_key"] == want].copy()
    sel["price"] = sel["attributes"].apply(parse_price)
    out = pd.DataFrame({
        "business_id": sel["business_id"].astype(str),
        "name": sel["name"].astype(str),
        "latitude": pd.to_numeric(sel["latitude"], errors="coerce"),
        "longitude": pd.to_numeric(sel["longitude"], errors="coerce"),
        "price": pd.to_numeric(sel["price"], errors="coerce"),
        "categories": sel["categories"].fillna("").astype(str),
    })
    out = out.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    return out, chosen, note


def stream_reviews(data_dir: Path, business_ids, cutoff: str):
    """Scan the big review file lazily and stream two parquet files out."""
    path = data_dir / "yelp_academic_dataset_review.json"
    print(f"[prepare] streaming {path}")
    ids = pl.Series("business_id", list(business_ids), dtype=pl.String)

    lazy = (
        pl.scan_ndjson(path, schema=REVIEW_SCHEMA, low_memory=True)
        .select(["review_id", "user_id", "business_id", "stars", "text", "date"])
        .with_columns(pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False))
        .filter(pl.col("business_id").is_in(ids.implode()))
        .filter(pl.col("date").is_not_null() & (pl.col("date") < pl.lit(cutoff).str.to_datetime("%Y-%m-%d")))
    )

    with_text = DATA / "reviews_with_text.parquet"
    lazy.sink_parquet(with_text, engine="streaming")
    print(f"[prepare] wrote {with_text}")

    # Light table (no text) is what every model actually reads.
    slim = DATA / "reviews.parquet"
    (pl.scan_parquet(with_text)
       .select(["user_id", "business_id", "stars", "date"])
       .sink_parquet(slim, engine="streaming"))
    print(f"[prepare] wrote {slim}")
    return slim


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--city", default=CITY)
    args = ap.parse_args()

    data_dir = Path(args.data_dir).expanduser()
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    rest, chosen_city, city_note = load_restaurants(data_dir, args.city)
    rest_path = DATA / "restaurants.parquet"
    pl.from_pandas(rest).write_parquet(rest_path)
    print(f"[prepare] {len(rest):,} restaurants in {chosen_city}")

    slim = stream_reviews(data_dir, rest["business_id"].tolist(), TEST_END)
    rv = pl.read_parquet(slim)

    star_dist = (rv.group_by("stars").agg(pl.len().alias("n"))
                   .sort("stars").to_dicts())
    stats = {
        "city": chosen_city,
        "city_note": city_note,
        "n_restaurants": int(len(rest)),
        "n_restaurants_with_price": int(rest["price"].notna().sum()),
        "pct_restaurants_with_price": round(100 * float(rest["price"].notna().mean()), 2),
        "n_reviews": int(rv.height),
        "n_unique_users": int(rv["user_id"].n_unique()),
        "n_restaurants_reviewed": int(rv["business_id"].n_unique()),
        "review_date_min": str(rv["date"].min()),
        "review_date_max": str(rv["date"].max()),
        "mean_stars": round(float(rv["stars"].mean()), 4),
        "star_distribution": {str(int(d["stars"])): int(d["n"]) for d in star_dist},
        "review_cutoff": TEST_END,
    }
    (RESULTS / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
