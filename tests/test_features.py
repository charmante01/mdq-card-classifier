"""Unit tests for transaction preprocessing, aggregation, and leakage-free splitting."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from mdq_card_classifier.constants import ALL_FEATURES
from mdq_card_classifier.features import (
    add_transaction_signals,
    aggregate_cards,
    build_leakage_free_dataset,
    compute_agg_params,
    herfindahl_index,
    safe_mode,
)


def test_herfindahl_index_and_safe_mode():
    assert herfindahl_index(pd.Series(["7372", "7372", "7372"])) == pytest.approx(1.0)
    assert herfindahl_index(pd.Series(["7372", "5411"])) == pytest.approx(0.5)
    assert safe_mode(pd.Series(["a", "b", "a"])) == "a"
    assert pd.isna(safe_mode(pd.Series([], dtype="object")))


def test_add_transaction_signals():
    df = pd.DataFrame(
        {
            "card_number": ["c1", "c1"],
            "transaction_timestamp": ["2025-10-04 02:30:00", "2025-10-06 14:00:00"],  # Sat night, Mon day
            "transaction_amount_kzt": [1000.0, 5000.0],
            "mcc": ["5411", "7372"],
            "merchant_id": ["M1", "M2"],
            "channel": ["online", "pos"],
            "country": ["KZ", "KZ"],
        }
    )
    out = add_transaction_signals(df, {"M1": "US", "M2": "KZ"})
    assert list(out["is_night"]) == [1, 0]
    assert list(out["is_weekend"]) == [1, 0]
    assert list(out["is_online"]) == [1, 0]
    assert list(out["country_mismatch"]) == [1, 0]


def test_compute_agg_params_and_leakage_free_bounds():
    rng = np.random.default_rng(7)
    rows_bus = []
    rows_con = []
    for i in range(40):
        card = f"B{i:03d}"
        for t in range(6):
            rows_bus.append(
                {
                    "card_number": card,
                    "transaction_amount_kzt": float(rng.uniform(100_000, 200_000)),
                    "mcc": "7372" if t % 2 == 0 else "7311",
                    "merchant_id": f"MB{t % 2}",
                    "is_online": 1,
                    "is_night": 0,
                    "is_weekend": 0,
                    "country_mismatch": 0,
                }
            )
    for i in range(80):
        card = f"C{i:03d}"
        for t in range(6):
            rows_con.append(
                {
                    "card_number": card,
                    "transaction_amount_kzt": float(rng.uniform(2_000, 15_000)),
                    "mcc": "5411" if t % 2 == 0 else "5812",
                    "merchant_id": f"MC{t}",
                    "is_online": 0,
                    "is_night": 1 if t == 0 else 0,
                    "is_weekend": 1 if t < 3 else 0,
                    "country_mismatch": 0,
                }
            )

    bus_df = pd.DataFrame(rows_bus)
    con_df = pd.DataFrame(rows_con)
    bundle = build_leakage_free_dataset(bus_df, con_df, random_state=42)

    assert set(ALL_FEATURES).issubset(bundle.X_train.columns)
    assert len(bundle.X_train) == 72  # 60% of 120
    assert len(bundle.X_val) == 24    # 20% of 120
    assert len(bundle.X_test) == 24   # 20% of 120

    # Verify agg_params match strictly train transactions, not all transactions
    train_txns = pd.concat(
        [
            bus_df[bus_df["card_number"].isin(bundle.train_card_numbers)],
            con_df[con_df["card_number"].isin(bundle.train_card_numbers)],
        ]
    )
    expected_params = compute_agg_params(train_txns)
    assert bundle.agg_params["win_low"] == pytest.approx(expected_params["win_low"])
    assert bundle.agg_params["win_high"] == pytest.approx(expected_params["win_high"])
    assert bundle.agg_params["rare_mcc"] == expected_params["rare_mcc"]

    # Aggregate helper computes concentration_index and unique_merchants_ratio consistently
    agg = aggregate_cards(bus_df, agg_params=expected_params)
    assert (agg["concentration_index"] * agg["unique_merchants_ratio"]).to_numpy() == pytest.approx(1.0)
