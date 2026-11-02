"""Shared constants for the restaurant ranking project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RESULTS = ROOT / "results"

# Time-based split (no future leakage).
TRAIN_START = "2018-07-01"
TRAIN_END = "2019-01-01"
TEST_START = "2019-01-01"
TEST_END = "2019-07-01"

CITY = "Philadelphia"
RADIUS_KM = 3.0
MIN_HIST_REVIEWS = 5
SMOOTHING_M = 10.0          # prior weight for smoothed_stars
NEG_PER_QUERY_TRAIN = 100   # negative downsampling for LightGBM training
K = 10                      # cutoff for Hit@K / NDCG@K
SEED = 412

FEATURES = [
    "distance_km",
    "avg_stars",
    "n_reviews",
    "log1p_n_reviews",
    "smoothed_stars",
    "price",
    "user_avg_price",
    "price_diff",
    "cat_match_max",
    "cat_match_sum",
]
