"""Unit and end-to-end synthetic smoke tests for models, pipeline, and CLI."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mdq_card_classifier.cli import main as cli_main
from mdq_card_classifier.constants import B2B_MCC, MAIN_PU_COL
from mdq_card_classifier.models import best_f1_threshold, looks_like_business
from mdq_card_classifier.pipeline import run_pipeline


def _write_synthetic_parquet_dataset(tmp_path: Path) -> tuple[Path, Path, Path, set[str]]:
    """Create a small synthetic Parquet dataset with known business, consumer, and hidden-business cards."""
    rng = np.random.default_rng(123)

    merchants = pd.DataFrame(
        {
            "merchant_id": [f"MB_{i}" for i in range(6)] + [f"MC_{i}" for i in range(30)],
            "merchant_country": ["US", "US", "KZ", "KZ", "US", "KZ"] + ["KZ"] * 30,
        }
    )

    def make_business_txns(card_id: str, n_txns: int = 16) -> list[dict]:
        rows = []
        for t in range(n_txns):
            day = 1 + (t % 5)  # weekdays (2025-10-01..03, 06..07 -> adjust to Mon-Fri)
            weekday_dates = ["2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07"]
            date_str = weekday_dates[t % len(weekday_dates)]
            hour = int(rng.integers(9, 18))
            rows.append(
                {
                    "card_number": card_id,
                    "transaction_timestamp": f"{date_str} {hour:02d}:15:00",
                    "transaction_amount_kzt": float(rng.uniform(150_000, 320_000)),
                    "mcc": str(rng.choice(["7372", "7311", "5045"])),
                    "merchant_id": f"MB_{t % 2}",  # high concentration (16 / 2 = 8.0)
                    "channel": "online" if rng.random() < 0.9 else "pos",
                    "country": "KZ",
                }
            )
        return rows

    def make_consumer_txns(card_id: str, n_txns: int = 12) -> list[dict]:
        rows = []
        dates = ["2025-10-04", "2025-10-05", "2025-10-06", "2025-10-11", "2025-10-12"]
        for t in range(n_txns):
            date_str = dates[t % len(dates)]
            hour = int(rng.choice([1, 2, 13, 19, 23]))
            rows.append(
                {
                    "card_number": card_id,
                    "transaction_timestamp": f"{date_str} {hour:02d}:30:00",
                    "transaction_amount_kzt": float(rng.uniform(1_500, 18_000)),
                    "mcc": str(rng.choice(["5411", "5812", "5912", "4121", "5541"])),
                    "merchant_id": f"MC_{t % 10}",  # low concentration
                    "channel": "pos" if rng.random() < 0.85 else "online",
                    "country": "KZ",
                }
            )
        return rows

    business_rows: list[dict] = []
    for i in range(40):
        business_rows.extend(make_business_txns(f"BUS_{i:03d}"))

    consumer_rows: list[dict] = []
    hidden_ids: set[str] = set()
    for i in range(110):
        consumer_rows.extend(make_consumer_txns(f"CON_{i:03d}"))
    # Inject 10 hidden business cards into the consumer pool
    for i in range(10):
        cid = f"HID_{i:03d}"
        hidden_ids.add(cid)
        consumer_rows.extend(make_business_txns(cid))

    bus_path = tmp_path / "business.parquet"
    con_path = tmp_path / "consumer.parquet"
    mer_path = tmp_path / "merchants.parquet"
    pd.DataFrame(business_rows).to_parquet(bus_path, index=False)
    pd.DataFrame(consumer_rows).to_parquet(con_path, index=False)
    merchants.to_parquet(mer_path, index=False)
    return bus_path, con_path, mer_path, hidden_ids


def test_best_f1_threshold_and_looks_like_business():
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_proba = np.array([0.05, 0.15, 0.25, 0.75, 0.85, 0.95])
    thr, f1 = best_f1_threshold(y_true, y_proba)
    assert 0.25 <= thr <= 0.75
    assert f1 == pytest.approx(1.0)

    b2b_row = pd.Series(
        {
            "concentration_index": 8.0,
            "avg_amount": 200_000.0,
            "weekend_share": 0.05,
            "dominant_mcc": next(iter(B2B_MCC)),
        }
    )
    assert looks_like_business(b2b_row, bus_avg_amount_q25=120_000.0) is True

    consumer_row = pd.Series(
        {
            "concentration_index": 1.5,
            "avg_amount": 10_000.0,
            "weekend_share": 0.45,
            "dominant_mcc": "5411",
        }
    )
    assert looks_like_business(consumer_row, bus_avg_amount_q25=120_000.0) is False


def test_pipeline_end_to_end_smoke(tmp_path: Path):
    bus_path, con_path, mer_path, hidden_ids = _write_synthetic_parquet_dataset(tmp_path)
    out_dir = tmp_path / "out"

    result = run_pipeline(
        business_path=bus_path,
        consumer_path=con_path,
        merchants_path=mer_path,
        output_dir=out_dir,
        n_bags=4,
        top_n=10,
        lgbm_n_estimators=50,
        pu_n_estimators=30,
        random_state=42,
    )

    assert (out_dir / "hidden_entrepreneurs.csv").is_file()
    assert (out_dir / "pu_feature_importance.csv").is_file()
    assert (out_dir / "metrics.json").is_file()

    assert len(result.candidates) == 10
    assert (result.candidates[MAIN_PU_COL] >= 0.0).all()
    assert (result.candidates[MAIN_PU_COL] <= 1.0).all()

    # Injected hidden business cards should dominate the top-10 PU candidates.
    found_hidden = set(result.candidates["card_number"]) & hidden_ids
    assert len(found_hidden) >= 7, f"Expected most hidden cards in top-10, found {found_hidden}"

    for model_key in ("logistic_regression", "naive_lightgbm", "pu_bagging"):
        assert result.metrics["models"][model_key]["roc_auc"] > 0.90


def test_cli_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    bus_path, con_path, mer_path, _ = _write_synthetic_parquet_dataset(tmp_path)
    out_dir = tmp_path / "cli_out"

    exit_code = cli_main(
        [
            "--business",
            str(bus_path),
            "--consumer",
            str(con_path),
            "--merchants",
            str(mer_path),
            "--output-dir",
            str(out_dir),
            "--n-bags",
            "3",
            "--top-n",
            "5",
            "--pu-n-estimators",
            "20",
            "--lgbm-n-estimators",
            "40",
        ]
    )
    assert exit_code == 0
    captured = json.loads(capsys.readouterr().out)
    assert captured["candidates"]["top_n"] == 5
    assert (out_dir / "hidden_entrepreneurs.csv").is_file()
