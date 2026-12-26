"""Shared constants matching MDQ_card_classifier_v17_clean.ipynb."""

from __future__ import annotations

RANDOM_STATE = 42

DEFAULT_BUSINESS_FILE = "business_cards_MDQ.parquet"
DEFAULT_CONSUMER_FILE = "consumer_cards_MDQ.parquet"
DEFAULT_MERCHANTS_FILE = "merchants_reference.parquet"

# Reference averages observed on business cards for proxy-precision heuristics.
REF_UNIQUE_MCC = 14.85
REF_CONCENTRATION_INDEX = 7.71

NUMERIC_FEATURES = [
    "mcc_nunique",
    "mcc_hhi",
    "concentration_index",
    "avg_amount",
    "online_share",
    "night_share",
    "weekend_share",
    "unique_merchants_ratio",
    "mismatch_ratio",
]
CAT_FEATURE = "dominant_mcc"
ALL_FEATURES = NUMERIC_FEATURES + [CAT_FEATURE]

# Subset selected via VIF and forward selection in the reference notebook.
CLEAN_FEATURES = [
    "concentration_index",
    "mcc_hhi",
    "mcc_nunique",
    "avg_amount",
    "online_share",
    "night_share",
    "weekend_share",
    CAT_FEATURE,
]
CLEAN_NUM = [f for f in CLEAN_FEATURES if f != CAT_FEATURE]

N_BAGS = 30
MAIN_PU_COL = "pu_proba"
TARGET_HIDDEN_CARDS = 100

B2B_MCC = frozenset(
    {
        "7311",
        "7372",
        "7392",
        "7399",
        "5045",
        "5085",
        "5099",
        "5111",
        "5172",
        "5199",
        "4816",
        "5816",
        "5968",
        "4215",
        "5921",
        "7375",
        "7379",
        "8911",
        "2741",
        "5965",
    }
)

BASE_EXPORT_COLS = ["card_number", MAIN_PU_COL, "ordinary_proba", "plausible_business"]
OPTIONAL_EXPORT_COLS = ["dominant_mcc", "concentration_index", "avg_amount", "weekend_share"]
