"""Model 4: DistilBERT embeddings of each restaurant's pre-cutoff reviews.

Leakage rules, same as every other feature in this project:
  * a split's restaurant vector averages only reviews written strictly before
    that split's period start;
  * the PCA basis is fitted on the TRAIN split's vectors only and then applied
    to the test split, so nothing about the test period shapes the projection.

Each review is embedded once even when both splits select it.
"""
import sys
import time
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import DATA

MODEL_NAME = "distilbert-base-uncased"
TXT_PREFIX = "txt_"


def txt_cols(n):
    return [f"{TXT_PREFIX}{i}" for i in range(n)]


def _device():
    import torch
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def select_reviews(cutoff: str, biz_map: pl.DataFrame, per_biz: int):
    """The `per_biz` most recent reviews of each restaurant before `cutoff`."""
    return (pl.scan_parquet(DATA / "reviews_with_text.parquet")
              .select(["review_id", "business_id", "date"])
              .filter(pl.col("date") < pl.lit(cutoff).str.to_datetime("%Y-%m-%d"))
              .join(biz_map.lazy(), on="business_id", how="inner")
              .sort("date", descending=True)
              .group_by("b_i", maintain_order=True).head(per_biz)
              .select(["review_id", "b_i"])
              .collect())


def embed_reviews(review_ids: pl.Series, batch_size=64, max_length=128):
    """Mean-pooled DistilBERT vector per review. Returns (ids, matrix)."""
    import torch
    from transformers import AutoModel, AutoTokenizer

    wanted = review_ids.unique()
    rows = (pl.scan_parquet(DATA / "reviews_with_text.parquet")
              .select(["review_id", "text"])
              .filter(pl.col("review_id").is_in(wanted.implode()))
              .collect())
    ids = rows["review_id"].to_list()
    texts = rows["text"].to_list()

    dev = _device()
    print(f"[text] embedding {len(texts):,} reviews with {MODEL_NAME} on {dev}")
    tok = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(dev).eval()

    out = np.zeros((len(texts), model.config.dim), dtype=np.float32)
    t0 = time.time()
    with torch.no_grad():
        for s in range(0, len(texts), batch_size):
            batch = texts[s:s + batch_size]
            enc = tok(batch, padding=True, truncation=True,
                      max_length=max_length, return_tensors="pt").to(dev)
            hid = model(**enc).last_hidden_state          # [B, T, H]
            mask = enc["attention_mask"].unsqueeze(-1).float()
            vec = (hid * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out[s:s + len(batch)] = vec.float().cpu().numpy()
            if s and s % (batch_size * 100) == 0:
                done, rate = s + len(batch), (s + len(batch)) / (time.time() - t0)
                print(f"[text]   {done:,}/{len(texts):,}  {rate:.0f}/s  "
                      f"eta {(len(texts) - done) / max(rate, 1):.0f}s", flush=True)
    print(f"[text] embedded in {time.time() - t0:.0f}s")
    return ids, out


def restaurant_vectors(sel: pl.DataFrame, id_to_row: dict, emb: np.ndarray, n_b: int):
    """Average the selected reviews' vectors per restaurant."""
    mat = np.zeros((n_b, emb.shape[1]), dtype=np.float32)
    cnt = np.zeros(n_b, dtype=np.int32)
    rid = sel["review_id"].to_list()
    bi = sel["b_i"].to_numpy()
    rowix = np.fromiter((id_to_row[r] for r in rid), dtype=np.int64, count=len(rid))
    np.add.at(mat, bi, emb[rowix])
    np.add.at(cnt, bi, 1)
    seen = cnt > 0
    mat[seen] /= cnt[seen, None]
    return mat, seen


def build(biz_map: pl.DataFrame, train_cutoff: str, test_cutoff: str,
          n_components=32, per_biz=20, seed=412):
    """Returns (train_df, test_df, info) keyed by b_i with `n_components` columns."""
    from sklearn.decomposition import PCA

    n_b = biz_map.height
    tr_sel = select_reviews(train_cutoff, biz_map, per_biz)
    te_sel = select_reviews(test_cutoff, biz_map, per_biz)
    print(f"[text] selected {tr_sel.height:,} train / {te_sel.height:,} test reviews "
          f"(cap {per_biz} per restaurant)")

    all_ids = pl.concat([tr_sel["review_id"], te_sel["review_id"]])
    ids, emb = embed_reviews(all_ids)
    id_to_row = {r: i for i, r in enumerate(ids)}

    tr_mat, tr_seen = restaurant_vectors(tr_sel, id_to_row, emb, n_b)
    te_mat, te_seen = restaurant_vectors(te_sel, id_to_row, emb, n_b)

    # PCA fitted on the TRAIN split only
    pca = PCA(n_components=n_components, random_state=seed).fit(tr_mat[tr_seen])
    cols = txt_cols(n_components)

    def frame(mat, seen):
        p = pca.transform(mat).astype(np.float32)
        p[~seen] = np.nan              # no pre-cutoff text -> missing, not zero
        return pl.DataFrame({"b_i": np.arange(n_b, dtype=np.uint32),
                             **{c: p[:, i] for i, c in enumerate(cols)}})

    info = {
        "model": MODEL_NAME, "per_biz_cap": per_biz,
        "n_reviews_embedded": int(len(ids)),
        "n_components": n_components,
        "pca_explained_variance": round(float(pca.explained_variance_ratio_.sum()), 4),
        "train_restaurants_with_text": int(tr_seen.sum()),
        "test_restaurants_with_text": int(te_seen.sum()),
    }
    print(f"[text] PCA keeps {info['pca_explained_variance']:.1%} of variance "
          f"in {n_components} dims")
    return frame(tr_mat, tr_seen), frame(te_mat, te_seen), info
