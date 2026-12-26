"""Transaction preprocessing, card-level feature engineering, and leakage-free splitting."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .constants import ALL_FEATURES, RANDOM_STATE


@dataclass
class DatasetBundle:
    """Leakage-free train/val/test splits and card-level aggregations."""

    full_df: pd.DataFrame
    agg_bus: pd.DataFrame
    agg_con: pd.DataFrame
    X_train: pd.DataFrame
    X_val: pd.DataFrame
    X_test: pd.DataFrame
    y_train: pd.Series
    y_val: pd.Series
    y_test: pd.Series
    train_card_numbers: set[Any]
    agg_params: dict[str, Any]
    bus_avg_amount_q25: float


def load_merchant_lookup(path: str | Path) -> dict[Any, Any]:
    """Load merchant_id -> merchant_country mapping from a Parquet file."""
    ref = pd.read_parquet(path, columns=["merchant_id", "merchant_country"])
    return ref.set_index("merchant_id")["merchant_country"].to_dict()


def add_transaction_signals(
    df: pd.DataFrame,
    merchant_lookup: dict[Any, Any],
) -> pd.DataFrame:
    """Add binary transaction-level behavioral signals prior to card aggregation."""
    out = df.copy()
    ts = pd.to_datetime(out["transaction_timestamp"], errors="coerce")
    hour = ts.dt.hour
    dow = ts.dt.day_of_week  # Mon=0 .. Sun=6

    out["is_night"] = ((hour >= 23) | (hour < 7)).astype("int8")
    out["is_weekend"] = (dow >= 5).astype("int8")
    out["is_online"] = (out["channel"] == "online").astype("int8")

    merch_country = out["merchant_id"].map(merchant_lookup)
    out["country_mismatch"] = (
        out["country"].astype(str) != merch_country.astype(str)
    ).astype("int8")
    return out


def preprocess_transactions(
    path: str | Path,
    merchant_lookup: dict[Any, Any],
) -> pd.DataFrame:
    """Read transaction Parquet file and attach transaction-level signals."""
    df = pd.read_parquet(path)
    return add_transaction_signals(df, merchant_lookup)


def herfindahl_index(series: pd.Series) -> float:
    """Herfindahl-Hirschman Index (HHI) across MCC categories for a card."""
    probs = series.value_counts(normalize=True)
    return float((probs**2).sum())


def safe_mode(series: pd.Series) -> Any:
    """Return the most frequent value in a Series, or NaN if empty."""
    modes = series.mode()
    return modes.iloc[0] if not modes.empty else np.nan


def compute_agg_params(
    df: pd.DataFrame,
    mcc_rare_thresh: float = 0.01,
) -> dict[str, Any]:
    """Compute winsorization bounds and rare MCC set on train transactions only."""
    amounts = df["transaction_amount_kzt"].dropna()
    if amounts.empty:
        raise ValueError("Cannot compute aggregation parameters on empty transaction amounts.")
    mcc_str = df["mcc"].astype(str)
    mcc_freq = mcc_str.value_counts(normalize=True)
    return {
        "win_low": float(np.percentile(amounts, 1)),
        "win_high": float(np.percentile(amounts, 99)),
        "rare_mcc": set(mcc_freq[mcc_freq < mcc_rare_thresh].index),
    }


def aggregate_cards(
    df: pd.DataFrame,
    agg_params: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Aggregate transactions to card-level behavioral features."""
    work = df.copy()
    params = agg_params if agg_params is not None else compute_agg_params(work)

    work["mcc_str"] = work["mcc"].astype(str)
    work["amount_w"] = work["transaction_amount_kzt"].clip(
        lower=params["win_low"],
        upper=params["win_high"],
    )
    work["mcc_grouped"] = work["mcc_str"].mask(
        work["mcc_str"].isin(params["rare_mcc"]),
        other="other",
    )

    grouped = work.groupby("card_number", sort=False)
    out = pd.DataFrame(
        {
            "mcc_nunique": grouped["mcc_str"].nunique(),
            "mcc_hhi": grouped["mcc_str"].apply(herfindahl_index),
            "dominant_mcc": grouped["mcc_grouped"].apply(safe_mode),
            "txn_count": grouped["mcc_str"].count(),
            "unique_merchants": grouped["merchant_id"].nunique(),
            "avg_amount": grouped["amount_w"].mean(),
            "online_share": grouped["is_online"].mean(),
            "night_share": grouped["is_night"].mean(),
            "weekend_share": grouped["is_weekend"].mean(),
            "mismatch_ratio": grouped["country_mismatch"].mean(),
        }
    )
    out["concentration_index"] = out["txn_count"] / out["unique_merchants"]
    out["unique_merchants_ratio"] = out["unique_merchants"] / out["txn_count"]
    return out


def build_leakage_free_dataset(
    business_df: pd.DataFrame,
    consumer_df: pd.DataFrame,
    *,
    test_size: float = 0.40,
    val_fraction_of_temp: float = 0.50,
    random_state: int = RANDOM_STATE,
    mcc_rare_thresh: float = 0.01,
) -> DatasetBundle:
    """Build card-level features and 60/20/20 splits using train-only aggregation bounds."""
    # Step 1: Identify card IDs per class in deterministic order for stratified split.
    bus_cards = pd.DataFrame(
        {"card_number": business_df["card_number"].drop_duplicates().to_numpy(), "target": 1}
    )
    con_cards = pd.DataFrame(
        {"card_number": consumer_df["card_number"].drop_duplicates().to_numpy(), "target": 0}
    )
    card_index = pd.concat([bus_cards, con_cards], ignore_index=True)

    train_idx, _ = train_test_split(
        card_index.index,
        test_size=test_size,
        random_state=random_state,
        stratify=card_index["target"],
    )
    train_card_numbers = set(card_index.loc[train_idx, "card_number"])

    # Step 2: Fit winsorization bounds and rare MCC set on train transactions only.
    train_txns = pd.concat(
        [
            business_df[business_df["card_number"].isin(train_card_numbers)],
            consumer_df[consumer_df["card_number"].isin(train_card_numbers)],
        ],
        ignore_index=True,
    )
    agg_params = compute_agg_params(train_txns, mcc_rare_thresh=mcc_rare_thresh)

    # Step 3: Aggregate all cards using train-only parameters.
    agg_bus = aggregate_cards(business_df, agg_params=agg_params)
    agg_bus["target"] = 1
    agg_con = aggregate_cards(consumer_df, agg_params=agg_params)
    agg_con["target"] = 0

    full_df = pd.concat([agg_bus, agg_con]).reset_index()

    bus_avg_amount_q25 = float(
        agg_bus.loc[agg_bus.index.isin(train_card_numbers), "avg_amount"].quantile(0.25)
    )

    # Step 4: Repeat stratified split with the same random_state and card order.
    X = full_df[ALL_FEATURES]
    y = full_df["target"]
    X_train, X_temp, y_train, y_temp = train_test_split(
        X,
        y,
        test_size=test_size,
        random_state=random_state,
        stratify=y,
    )
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp,
        y_temp,
        test_size=val_fraction_of_temp,
        random_state=random_state,
        stratify=y_temp,
    )

    return DatasetBundle(
        full_df=full_df,
        agg_bus=agg_bus,
        agg_con=agg_con,
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=y_train,
        y_val=y_val,
        y_test=y_test,
        train_card_numbers=train_card_numbers,
        agg_params=agg_params,
        bus_avg_amount_q25=bus_avg_amount_q25,
    )
