"""Step 1: filter the Yelp Open Dataset down to restaurants in one city.

business.json is read with pandas because the nested `attributes` field has
inconsistent keys across rows, which breaks Polars' schema inference.
review.json (~5 GB) is never fully loaded: it is scanned lazily with Polars
and streamed to parquet.
"""
import argparse
import json
import sys
import tarfile
import time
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


def load_restaurants(source, city: str):
    """Return (restaurants_df, chosen_city, note). `source` is either a
    directory holding the extracted JSON, or a .tar archive to read from.

    Falls back to the city with the most restaurants if the requested one is
    nearly empty in this dump."""
    if source.is_dir():
        path = source / "yelp_academic_dataset_business.json"
        print(f"[prepare] reading {path}")
        biz = pd.read_json(path, lines=True)
    else:
        print(f"[prepare] reading yelp_academic_dataset_business.json from {source.name}")
        tar, fh, _ = _open_member(source, "yelp_academic_dataset_business.json")
        try:
            biz = pd.read_json(fh, lines=True)
        finally:
            fh.close(); tar.close()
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
    return slim, {"review_read_mode": "polars scan_ndjson over the extracted file",
                  "n_reviews_scanned": None, "scan_seconds": None}



def _open_member(tar_path: Path, filename: str):
    """Return a streaming file object for one member of the tar, without
    extracting it to disk."""
    t = tarfile.open(tar_path)
    for m in t.getmembers():
        if Path(m.name).name == filename:
            f = t.extractfile(m)
            if f is None:
                break
            return t, f, m.size
    t.close()
    raise FileNotFoundError(f"{filename} not found inside {tar_path}")


def stream_reviews_from_tar(tar_path: Path, business_ids, cutoff: str):
    """Filter the 5.3 GB review file while reading it straight out of the
    archive, so neither the archive nor the extracted file is ever unpacked.

    Most lines are rejected by locating the business_id with a byte-level
    search; only the ~1% of lines we keep are handed to json.loads.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq

    ids = set(business_ids)
    KEY = b'"business_id":"'
    KLEN = len(KEY)
    cutoff_b = cutoff.encode()

    schema = pa.schema([("review_id", pa.string()), ("user_id", pa.string()),
                        ("business_id", pa.string()), ("stars", pa.float64()),
                        ("text", pa.string()), ("date", pa.timestamp("us"))])
    slim_schema = pa.schema([f for f in schema if f.name != "text"])

    with_text = DATA / "reviews_with_text.parquet"
    slim = DATA / "reviews.parquet"
    w_full = pq.ParquetWriter(with_text, schema, compression="zstd")
    w_slim = pq.ParquetWriter(slim, slim_schema, compression="zstd")

    tar, fh, size = _open_member(tar_path, "yelp_academic_dataset_review.json")
    print(f"[prepare] streaming yelp_academic_dataset_review.json "
          f"({size / 1e9:.2f} GB) out of {tar_path.name}")

    buf = {k: [] for k in ("review_id", "user_id", "business_id", "stars", "text", "date")}
    n_seen = n_kept = 0
    t0 = time.time()
    BATCH = 250_000

    def flush():
        if not buf["review_id"]:
            return
        df = pl.DataFrame(buf).with_columns(
            pl.col("date").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False))
        tbl = df.to_arrow().cast(schema)
        w_full.write_table(tbl)
        w_slim.write_table(tbl.drop_columns(["text"]).cast(slim_schema))
        for v in buf.values():
            v.clear()

    try:
        for line in fh:
            n_seen += 1
            i = line.find(KEY)
            if i < 0:
                continue
            bid = line[i + KLEN:i + KLEN + 22].decode("ascii", "ignore")
            if bid not in ids:
                continue
            j = line.find(b'"date":"')
            if j >= 0 and line[j + 8:j + 8 + 10] >= cutoff_b:
                continue                      # dates sort lexicographically
            r = json.loads(line)
            if r.get("date", "")[:10] >= cutoff:
                continue
            buf["review_id"].append(r.get("review_id"))
            buf["user_id"].append(r.get("user_id"))
            buf["business_id"].append(r.get("business_id"))
            buf["stars"].append(float(r.get("stars", 0.0)))
            buf["text"].append(r.get("text") or "")
            buf["date"].append(r.get("date"))
            n_kept += 1
            if len(buf["review_id"]) >= BATCH:
                flush()
            if n_seen % 1_000_000 == 0:
                print(f"[prepare]   {n_seen:,} lines scanned, {n_kept:,} kept "
                      f"({time.time() - t0:.0f}s)", flush=True)
        flush()
    finally:
        w_full.close()
        w_slim.close()
        fh.close()
        tar.close()

    secs = time.time() - t0
    print(f"[prepare] scanned {n_seen:,} reviews, kept {n_kept:,} in {secs:.0f}s")
    print(f"[prepare] wrote {with_text}")
    print(f"[prepare] wrote {slim}")
    return slim, {"review_read_mode": "streamed from the .tar archive",
                  "n_reviews_scanned": n_seen, "scan_seconds": round(secs, 1)}


def main():
    ap = argparse.ArgumentParser()
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-dir", help="directory with the extracted JSON files")
    src.add_argument("--tar", help="read straight out of yelp_dataset.tar "
                                   "(nothing large is written to disk)")
    ap.add_argument("--city", default=CITY)
    args = ap.parse_args()

    source = Path(args.data_dir or args.tar).expanduser()
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    rest, chosen_city, city_note = load_restaurants(source, args.city)
    rest_path = DATA / "restaurants.parquet"
    pl.from_pandas(rest).write_parquet(rest_path)
    print(f"[prepare] {len(rest):,} restaurants in {chosen_city}")

    if source.is_dir():
        slim, read_info = stream_reviews(source, rest["business_id"].tolist(), TEST_END)
    else:
        slim, read_info = stream_reviews_from_tar(source, rest["business_id"].tolist(), TEST_END)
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
        **read_info,
    }
    (RESULTS / "dataset_stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
