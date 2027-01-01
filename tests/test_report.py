"""Tests for offline HTML report generation, HTML escaping, CLI --report, and docs/index.html."""

from __future__ import annotations

import json
import re
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mdq_card_classifier.cli import main as cli_main
from mdq_card_classifier.report import (
    generate_report,
    load_report_artifacts,
    main as report_main,
    render_html_report,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DOCS_INDEX = REPO_ROOT / "docs" / "index.html"
GITATTRIBUTES = REPO_ROOT / ".gitattributes"

VOID_HTML_TAGS = frozenset(
    {
        "area",
        "base",
        "br",
        "col",
        "embed",
        "hr",
        "img",
        "input",
        "link",
        "meta",
        "param",
        "source",
        "track",
        "wbr",
    }
)


class _StrictHTMLValidator(HTMLParser):
    """Lightweight HTML structure validator checking balanced tags and external assets."""

    def __init__(self) -> None:
        super().__init__(convert_charrefs=False)
        self.stack: list[str] = []
        self.errors: list[str] = []
        self.external_asset_urls: list[str] = []
        self.script_blocks: dict[str, str] = {}
        self._current_script_id: str | None = None
        self._current_script_chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        attr_map = dict(attrs)
        if tag in ("script", "img", "iframe") and attr_map.get("src"):
            src = attr_map["src"] or ""
            if src.startswith(("http://", "https://", "//")):
                self.external_asset_urls.append(src)
        if tag == "link" and attr_map.get("href"):
            href = attr_map["href"] or ""
            if href.startswith(("http://", "https://", "//")):
                self.external_asset_urls.append(href)
        if tag == "script":
            self._current_script_id = attr_map.get("id") or f"script_{len(self.script_blocks)}"
            self._current_script_chunks = []
        if tag not in VOID_HTML_TAGS:
            self.stack.append(tag)

    def handle_endtag(self, tag: str) -> None:
        if tag == "script" and self._current_script_id is not None:
            self.script_blocks[self._current_script_id] = "".join(self._current_script_chunks)
            self._current_script_id = None
            self._current_script_chunks = []
        if tag in VOID_HTML_TAGS:
            return
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(
                f"Mismatched closing tag </{tag}>; open stack tail={self.stack[-3:]}"
            )
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        if self._current_script_id is not None:
            self._current_script_chunks.append(data)


def _validate_offline_html(html_text: str) -> _StrictHTMLValidator:
    assert html_text.lstrip().startswith("<!DOCTYPE html>")
    parser = _StrictHTMLValidator()
    parser.feed(html_text)
    parser.close()
    assert not parser.errors, f"HTML tag balance errors: {parser.errors}"
    assert not parser.stack, f"Unclosed HTML tags: {parser.stack}"
    assert not parser.external_asset_urls, f"External CDN/asset URLs found: {parser.external_asset_urls}"
    # Guard against CSS @import or external font URLs in inline styles
    lowered = html_text.lower()
    for banned in ("fonts.googleapis.com", "cdn.jsdelivr.net", "unpkg.com", "cdnjs.cloudflare.com", "@import"):
        assert banned not in lowered, f"Unexpected external dependency reference: {banned}"
    return parser


def _write_synthetic_dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Build a compact synthetic Parquet dataset for CLI report integration tests."""
    rng = np.random.default_rng(77)
    merchants = pd.DataFrame(
        {
            "merchant_id": [f"MB_{i}" for i in range(6)] + [f"MC_{i}" for i in range(25)],
            "merchant_country": ["US", "US", "KZ", "KZ", "US", "KZ"] + ["KZ"] * 25,
        }
    )

    def make_bus(card_id: str) -> list[dict]:
        weekdays = ["2025-10-01", "2025-10-02", "2025-10-03", "2025-10-06", "2025-10-07"]
        return [
            {
                "card_number": card_id,
                "transaction_timestamp": f"{weekdays[t % 5]} {int(rng.integers(9, 18)):02d}:10:00",
                "transaction_amount_kzt": float(rng.uniform(160_000, 310_000)),
                "mcc": str(rng.choice(["7372", "7311", "5045"])),
                "merchant_id": f"MB_{t % 2}",
                "channel": "online" if rng.random() < 0.9 else "pos",
                "country": "KZ",
            }
            for t in range(14)
        ]

    def make_con(card_id: str) -> list[dict]:
        dates = ["2025-10-04", "2025-10-05", "2025-10-06", "2025-10-11", "2025-10-12"]
        return [
            {
                "card_number": card_id,
                "transaction_timestamp": f"{dates[t % 5]} {int(rng.choice([1, 2, 14, 20, 23])):02d}:20:00",
                "transaction_amount_kzt": float(rng.uniform(1_500, 16_000)),
                "mcc": str(rng.choice(["5411", "5812", "5912", "4121", "5541"])),
                "merchant_id": f"MC_{t % 8}",
                "channel": "pos" if rng.random() < 0.85 else "online",
                "country": "KZ",
            }
            for t in range(10)
        ]

    bus_rows: list[dict] = []
    for i in range(45):
        bus_rows.extend(make_bus(f"BUS_{i:03d}"))

    con_rows: list[dict] = []
    for i in range(110):
        con_rows.extend(make_con(f"CON_{i:03d}"))
    for i in range(10):
        con_rows.extend(make_bus(f"HID_{i:03d}"))

    bus_path = tmp_path / "business.parquet"
    con_path = tmp_path / "consumer.parquet"
    mer_path = tmp_path / "merchants.parquet"
    pd.DataFrame(bus_rows).to_parquet(bus_path, index=False)
    pd.DataFrame(con_rows).to_parquet(con_path, index=False)
    merchants.to_parquet(mer_path, index=False)
    return bus_path, con_path, mer_path


def test_cli_report_generation_default_and_custom_path(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
):
    bus_path, con_path, mer_path = _write_synthetic_dataset(tmp_path)
    out_dir = tmp_path / "cli_report_out"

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
            "8",
            "--pu-n-estimators",
            "20",
            "--lgbm-n-estimators",
            "30",
            "--report",
        ]
    )
    assert exit_code == 0
    metrics_stdout = json.loads(capsys.readouterr().out)
    assert metrics_stdout["candidates"]["top_n"] == 8
    assert metrics_stdout["training"]["n_bags"] == 3

    default_report = out_dir / "report.html"
    assert default_report.is_file()
    html_text = default_report.read_text(encoding="utf-8")
    validator = _validate_offline_html(html_text)

    # Required sections, 3 models, interactive controls, stability, and caveats
    for required_text in (
        "Logistic Regression",
        "Naive LightGBM",
        "PU Bagging (3-bag)",
        "topn-slider",
        "thresh-slider",
        "importance-svg",
        "Feature importance stability across 3 PU bags",
        "CV (std / mean)",
        "Limitations &amp; Caveats",
        "Synthetic competition dataset",
        "No ground truth for unlabeled consumer cards",
        "Heuristic and feature-subset sensitivity",
        "In-sample consumer pool scoring",
    ):
        assert required_text in html_text, f"Missing expected report content: {required_text}"

    # Verify embedded JSON payload
    payload = json.loads(validator.script_blocks["report-data"])
    assert payload["n_bags"] == 3
    assert len(payload["candidates"]) == 8
    assert len(payload["feature_importance"]) == 8
    assert set(payload["models"]) == {"logistic_regression", "naive_lightgbm", "pu_bagging"}

    # Custom output path via --report PATH and standalone report CLI
    custom_report = tmp_path / "nested" / "custom_report.html"
    exit_code_2 = cli_main(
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
            "2",
            "--top-n",
            "5",
            "--pu-n-estimators",
            "15",
            "--lgbm-n-estimators",
            "25",
            "--report",
            str(custom_report),
        ]
    )
    assert exit_code_2 == 0
    capsys.readouterr()
    assert custom_report.is_file()

    standalone_report = tmp_path / "standalone.html"
    assert report_main(["--input-dir", str(out_dir), "--output", str(standalone_report)]) == 0
    assert standalone_report.is_file()


def test_html_escaping_prevents_script_and_tag_injection(tmp_path: Path):
    metrics = {
        "dataset": {
            "business_transactions": 100,
            "consumer_transactions": 300,
            "business_cards": 10,
            "consumer_cards": 30,
            "train_cards": 24,
            "val_cards": 8,
            "test_cards": 8,
        },
        "models": {
            "logistic_regression": {
                "roc_auc": 0.98,
                "accuracy": 0.95,
                "f1_binary": 0.94,
                "f1_macro": 0.95,
                "precision": 0.95,
                "recall": 0.93,
                "threshold": 0.50,
            },
            "naive_lightgbm": {
                "roc_auc": 0.99,
                "accuracy": 0.97,
                "f1_binary": 0.96,
                "f1_macro": 0.97,
                "precision": 0.97,
                "recall": 0.95,
                "threshold": 0.42,
            },
            "pu_bagging": {
                "roc_auc": 0.995,
                "accuracy": 0.98,
                "f1_binary": 0.97,
                "f1_macro": 0.98,
                "precision": 0.96,
                "recall": 0.98,
                "threshold": 0.55,
            },
        },
        "candidates": {
            "top_n": 2,
            "dynamic_threshold": 0.65,
            "plausible_business_count": 1,
            "proxy_precision": 0.5,
            "bus_avg_amount_q25": 120000.0,
        },
        "training": {"n_bags": 30},
    }
    (tmp_path / "metrics.json").write_text(json.dumps(metrics), encoding="utf-8")

    malicious_card = '<script>alert("xss-card")</script>'
    malicious_mcc = '"><img src=x onerror=alert(1)>'
    malicious_feature = "</script><svg onload=alert(2)>"
    malicious_title = 'Report <script>alert("title")</script> & "Quotes"'

    pd.DataFrame(
        [
            {
                "card_number": malicious_card,
                "pu_proba": 0.92,
                "ordinary_proba": 0.41,
                "plausible_business": True,
                "dominant_mcc": malicious_mcc,
                "concentration_index": 9.1,
                "avg_amount": 210000.0,
                "weekend_share": 0.12,
            },
            {
                "card_number": "CARD_SAFE_02",
                "pu_proba": 0.65,
                "ordinary_proba": 0.15,
                "plausible_business": False,
                "dominant_mcc": "7311",
                "concentration_index": 5.8,
                "avg_amount": 135000.0,
                "weekend_share": 0.25,
            },
        ]
    ).to_csv(tmp_path / "hidden_entrepreneurs.csv", index=False)

    pd.DataFrame(
        [
            {
                "feature": malicious_feature,
                "mean_importance": 512.5,
                "std_importance": 24.0,
                "min_importance": 460.0,
                "max_importance": 560.0,
                "cv": 0.047,
            }
        ]
    ).to_csv(tmp_path / "pu_feature_importance.csv", index=False)

    report_path = generate_report(tmp_path, title=malicious_title)
    html_text = report_path.read_text(encoding="utf-8")

    # Raw unescaped tags must never appear anywhere in HTML or embedded JSON script
    assert '<script>alert("xss-card")</script>' not in html_text
    assert '<script>alert("title")</script>' not in html_text
    assert "<img src=x onerror=alert(1)>" not in html_text
    assert "</script><svg onload=alert(2)>" not in html_text

    # Escaped forms are present and HTML remains completely well-formed
    assert "&lt;script&gt;alert(&quot;title&quot;)&lt;/script&gt;" in html_text
    assert "&lt;script&gt;alert(&quot;xss-card&quot;)&lt;/script&gt;" in html_text
    assert "\\u003c/script\\u003e\\u003csvg onload=alert(2)\\u003e" in html_text

    validator = _validate_offline_html(html_text)
    parsed_payload = json.loads(validator.script_blocks["report-data"])
    assert parsed_payload["candidates"][0]["card_number"] == malicious_card
    assert parsed_payload["candidates"][0]["dominant_mcc"] == malicious_mcc
    assert parsed_payload["feature_importance"][0]["feature"] == malicious_feature


def test_report_error_handling_and_empty_candidates(tmp_path: Path):
    with pytest.raises(FileNotFoundError):
        load_report_artifacts(tmp_path)

    (tmp_path / "metrics.json").write_text(json.dumps({"dataset": {}, "models": {}, "candidates": {}}), encoding="utf-8")
    pd.DataFrame(columns=["card_number"]).to_csv(tmp_path / "hidden_entrepreneurs.csv", index=False)
    pd.DataFrame(columns=["feature"]).to_csv(tmp_path / "pu_feature_importance.csv", index=False)

    with pytest.raises(ValueError, match="hidden_entrepreneurs.csv"):
        load_report_artifacts(tmp_path)

    # Valid empty candidates CSV should still render cleanly without crashing
    pd.DataFrame(
        columns=["card_number", "pu_proba", "ordinary_proba", "plausible_business"]
    ).to_csv(tmp_path / "hidden_entrepreneurs.csv", index=False)
    pd.DataFrame(
        columns=["feature", "mean_importance", "std_importance", "min_importance", "max_importance", "cv"]
    ).to_csv(tmp_path / "pu_feature_importance.csv", index=False)

    payload = load_report_artifacts(tmp_path)
    html_text = render_html_report(payload)
    _validate_offline_html(html_text)


def test_docs_index_html_validity_and_verified_notebook_metrics():
    assert DOCS_INDEX.is_file(), "docs/index.html must exist for GitHub Pages / Netlify showcase"
    html_text = DOCS_INDEX.read_text(encoding="utf-8")
    validator = _validate_offline_html(html_text)

    # Required case-study sections and mandatory caveats
    for snippet in (
        "Three-model comparison on the held-out test set",
        "Interactive unlabeled consumer pool explorer (80,000 cards)",
        "Feature importance stability across 30 PU bags",
        "Feature-subset ablation and hyperparameter sensitivity",
        "Limitations &amp; Caveats",
        "Synthetic competition dataset",
        "No ground truth for unlabeled consumer cards",
        "Heuristic sensitivity",
        "MDQ_card_classifier_v17_clean.ipynb",
    ):
        assert snippet in html_text, f"docs/index.html missing expected section/caveat: {snippet}"

    data = json.loads(validator.script_blocks["case-study-data"])

    # Verify exact recorded test-set metrics (Notebook Cell 46)
    assert data["models"]["logistic_regression"]["roc_auc"] == pytest.approx(0.9999)
    assert data["models"]["logistic_regression"]["recall"] == pytest.approx(0.9948)
    assert data["models"]["logistic_regression"]["threshold"] == pytest.approx(0.530)

    assert data["models"]["naive_lightgbm"]["roc_auc"] == pytest.approx(1.0000)
    assert data["models"]["naive_lightgbm"]["accuracy"] == pytest.approx(0.9989)
    assert data["models"]["naive_lightgbm"]["threshold"] == pytest.approx(0.180)

    assert data["models"]["pu_bagging"]["roc_auc"] == pytest.approx(1.0000)
    assert data["models"]["pu_bagging"]["accuracy"] == pytest.approx(0.9988)
    assert data["models"]["pu_bagging"]["recall"] == pytest.approx(0.9984)
    assert data["models"]["pu_bagging"]["threshold"] == pytest.approx(0.600)

    # Verify exact 7 recorded threshold checkpoints (Notebook Cell 50)
    expected_thresholds = [
        (0.30, 28, 140),
        (0.40, 25, 118),
        (0.50, 21, 93),
        (0.60, 18, 75),
        (0.70, 18, 49),
        (0.80, 17, 28),
        (0.90, 13, 21),
    ]
    actual_thresholds = [(row["threshold"], row["lgbm"], row["pu"]) for row in data["threshold_checkpoints"]]
    assert actual_thresholds == expected_thresholds

    # Verify exact Top-K checkpoints (Notebook Cells 31, 33, 35, 39)
    topk_by_k = {row["k"]: row for row in data["topk_checkpoints"]}
    assert topk_by_k[20]["score"] == pytest.approx(0.9179)
    assert topk_by_k[50]["score"] == pytest.approx(0.6964)
    assert topk_by_k[50]["prec"] == pytest.approx(0.22)
    assert topk_by_k[100]["score"] == pytest.approx(0.4780)
    assert topk_by_k[100]["prec"] == pytest.approx(0.25)
    assert topk_by_k[200]["prec"] == pytest.approx(0.265)

    # Verify all 8 PU feature importances match Notebook Cell 37
    assert len(data["pu_feature_importance"]) == 8
    imp_by_name = {row["feature"]: row for row in data["pu_feature_importance"]}
    assert imp_by_name["night_share"]["mean_importance"] == pytest.approx(953.100)
    assert imp_by_name["night_share"]["cv"] == pytest.approx(0.059)
    assert imp_by_name["mcc_nunique"]["mean_importance"] == pytest.approx(410.933)
    assert imp_by_name["mcc_nunique"]["cv"] == pytest.approx(0.148)

    # Verify feature-selection ablation (Notebook Cell 39)
    top3 = [row for row in data["ablations"] if row["n_features"] == 3][0]
    assert top3["rank_corr"] == pytest.approx(0.6822)
    assert top3["prec100"] == pytest.approx(0.81)

    # Verify Top-10 exported preview matches Notebook Cell 52
    assert len(data["top10_preview"]) == 10
    assert data["top10_preview"][0]["card_number"] == "5201491354169846"
    assert sum(1 for r in data["top10_preview"] if r["plausible_business"]) == 5


def test_gitattributes_excludes_notebook_and_docs_from_linguist():
    assert GITATTRIBUTES.is_file()
    content = GITATTRIBUTES.read_text(encoding="utf-8")
    assert "MDQ_card_classifier_v17_clean.ipynb" in content
    assert re.search(r"linguist-(documentation|detectable=false)", content)
    assert "docs/**" in content
