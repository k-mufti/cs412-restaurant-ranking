"""Step 5: ranking metrics. Exactly one positive per query."""
import sys
from pathlib import Path

import numpy as np
import polars as pl

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import K


def rank_of_positive(qid: np.ndarray, label: np.ndarray, score: np.ndarray):
    """Tie-aware rank: 1 + #strictly better + 0.5 * #tied (excluding itself)."""
    order = np.argsort(qid, kind="stable")
    qid, label, score = qid[order], label[order], score[order]
    bounds = np.r_[0, np.flatnonzero(np.diff(qid)) + 1, len(qid)]
    ranks, sizes = [], []
    for s, e in zip(bounds[:-1], bounds[1:]):
        sc, lb = score[s:e], label[s:e]
        pos = np.flatnonzero(lb == 1)
        if pos.size != 1:
            continue
        p = sc[pos[0]]
        better = int(np.sum(sc > p))
        tied = int(np.sum(sc == p)) - 1
        ranks.append(1.0 + better + 0.5 * tied)
        sizes.append(e - s)
    return np.array(ranks), np.array(sizes)


def metrics(qid, label, score, k: int = K, model: str = "model"):
    ranks, sizes = rank_of_positive(np.asarray(qid), np.asarray(label), np.asarray(score))
    hit = (ranks <= k).astype(float)
    ndcg = np.where(ranks <= k, 1.0 / np.log2(ranks + 1.0), 0.0)
    return {
        "model": model,
        f"Hit@{k}": round(float(hit.mean()), 4),
        f"NDCG@{k}": round(float(ndcg.mean()), 4),
        "MRR": round(float((1.0 / ranks).mean()), 4),
        "mean_rank": round(float(ranks.mean()), 1),
        "n_queries": int(len(ranks)),
        "mean_candidates": round(float(sizes.mean()), 1),
    }


def random_baseline(qid, label, k: int = K):
    """Analytic expected Hit@k and NDCG@k for a uniformly random ranking."""
    df = pl.DataFrame({"qid": np.asarray(qid), "label": np.asarray(label)})
    n = df.group_by("qid").agg(pl.len().alias("n"))["n"].to_numpy().astype(float)
    hit = np.minimum(k, n) / n
    # E[NDCG@k] = (1/n) * sum_{r=1..min(k,n)} 1/log2(r+1)
    ndcg = np.array([np.sum(1.0 / np.log2(np.arange(1, int(min(k, m)) + 1) + 1.0)) / m for m in n])
    mrr = np.array([np.sum(1.0 / np.arange(1, int(m) + 1)) / m for m in n])
    return {
        "model": "Random (analytic)",
        f"Hit@{k}": round(float(hit.mean()), 4),
        f"NDCG@{k}": round(float(ndcg.mean()), 4),
        "MRR": round(float(mrr.mean()), 4),
        "mean_rank": round(float(((n + 1) / 2).mean()), 1),
        "n_queries": int(len(n)),
        "mean_candidates": round(float(n.mean()), 1),
    }
