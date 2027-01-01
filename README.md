# MDQ Card Classifier — Detecting Hidden Entrepreneurs with PU Learning

Detecting business-like activity on consumer bank cards using **Positive-Unlabeled (PU) Bagging Learning**, built for the MDQ Case Competition (fintech track).

## Problem

Banks issue consumer cards with spending and product restrictions. Some cardholders use consumer cards for business operations, creating product-terms and regulatory risk. Because these cards carry a consumer label rather than a business label, standard binary classification treats them as confirmed negatives and penalizes models for flagging them.

## Approach

Instead of treating consumer cards as clean negatives, this project frames the task as **Positive-Unlabeled (PU) Learning** and compares three models built on leakage-free card-level transaction aggregations:

| Model | Role | Formulation |
|-------|------|-------------|
| **Logistic Regression** | Interpretable baseline | WOE encoding + `StandardScaler` on 8 selected features (`CLEAN_FEATURES`) |
| **Naive LightGBM** | Supervised benchmark | Binary LightGBM with early stopping on validation AUC (all 10 features) |
| **PU Bagging** (Mordelet & Vert, 2014) | Primary model | 30-bag ensemble of LightGBM pipelines, each trained on all positive business cards (`P`) plus a random subset of `|P|` unlabeled consumer cards (`U_i`) with per-bag WOE encoding |

### Key Design Decisions

- **Leakage-free feature engineering:** Amount winsorization bounds (1st–99th percentiles) and the rare-MCC grouping threshold (`< 1%` mapped to `"other"`) are fit strictly on training-card transactions before aggregating all cards and repeating the 60/20/20 stratified split.
- **Operational top-N selection:** Rather than picking an arbitrary probability cutoff, candidates are ranked by PU score to select the top `N` cards (`TARGET_HIDDEN_CARDS = 100`) matching analyst review capacity.
- **Behavioral proxy evaluation:** Because ground truth is unavailable for unlabeled consumer cards, candidate quality is monitored with a 4-rule B2B heuristic (`concentration_index >= 0.7 * 7.71`, `avg_amount >= train business Q25`, `weekend_share <= 0.20`, `dominant_mcc in B2B_MCC`).

## Recorded Notebook Results

The reference notebook (`MDQ_card_classifier_v17_clean.ipynb`) was run on the competition dataset (**2,997,593 business transactions across 25,000 cards** and **9,832,487 consumer transactions across 80,000 cards**; 63,000 train / 21,000 val / 21,000 test cards).

### Labeled Test Set (21,000 cards)

| Model | ROC-AUC | Accuracy | F1 (binary) | F1 (macro) | Precision | Recall | Val Threshold |
|-------|---------|----------|-------------|------------|-----------|--------|---------------|
| Logistic Regression | 0.9999 | 0.9978 | 0.9953 | 0.9969 | 0.9958 | 0.9948 | 0.530 |
| Naive LightGBM | 1.0000 | 0.9989 | 0.9976 | 0.9984 | 0.9974 | 0.9978 | 0.180 |
| PU Bagging (30 bags, 8 features) | 1.0000 | 0.9988 | 0.9975 | 0.9984 | 0.9966 | 0.9984 | 0.600 |

### Unlabeled Consumer Pool Scoring (80,000 cards)

- **Score separation:** At probability `> 0.50`, PU Bagging flags **93** consumer cards compared to **21** for Naive LightGBM (at `> 0.30`: **140** vs **28**).
- **Dynamic top-100 threshold:** `pu_proba >= 0.4780` (rank 20: `0.9179`, rank 50: `0.6964`, rank 100: `0.4780`).
- **B2B proxy-precision (baseline 8-feature PU):** `25 / 100` (**25.0%**) of top-100 candidates satisfy all four strict B2B heuristic rules simultaneously (`prec@50 = 0.22`, `prec@200 = 0.265`).
- **Feature stability:** Across 30 bags, `night_share`, `online_share`, `weekend_share`, `mcc_hhi`, and `avg_amount` had the highest mean split importance with low variance across bags (`CV` between `0.059` and `0.105`).

### Limitations and Caveats

- **No ground truth for unlabeled cards:** `proxy_precision` measures agreement with a hand-crafted B2B heuristic, not confirmed business status. In notebook ablations, dropping features (e.g., keeping only the top 3 time/channel shares) increased heuristic `prec@100` to `0.81`, while lowering Spearman rank correlation with the 8-feature model to `0.6822`—showing that heuristic precision is sensitive to feature choice and should not be treated as true precision without manual/KYC validation.
- **Synthetic competition data:** Near-perfect ROC-AUC on labeled classes reflects clean separation in the synthetic competition dataset rather than expected real-world bank accuracy.
- **Original data not bundled:** Competition Parquet files are excluded due to competition terms; the repository's automated tests verify the full pipeline end-to-end on small generated synthetic Parquet data.
- **In-sample consumer scoring:** Consistent with the original notebook, consumer-pool scoring scores all consumer cards, including those used as unlabeled samples during PU bagging; labeled metrics are reported strictly on the held-out 20% test split.

## Repository Structure

```text
.
├── docs/
│   └── index.html          # Static offline case-study showcase (GitHub Pages / Netlify ready)
├── src/mdq_card_classifier/
│   ├── __init__.py
│   ├── __main__.py
│   ├── cli.py              # CLI entry point (mdq-classifier, including --report)
│   ├── constants.py        # Feature lists, B2B MCC codes, defaults
│   ├── features.py         # Transaction signals, card aggregation, leakage-free split
│   ├── models.py           # LogReg, Naive LightGBM, PU Bagging, proxy heuristics
│   ├── pipeline.py         # End-to-end orchestration and CSV/JSON export
│   └── report.py           # Standalone offline interactive HTML report generator
├── tests/
│   ├── test_features.py    # Unit tests for signals, aggregation, leakage-free split
│   ├── test_pipeline.py    # Unit tests + end-to-end synthetic Parquet & CLI smoke tests
│   └── test_report.py      # Report generation, HTML escaping, and docs/index.html validation
├── MDQ_card_classifier_v17_clean.ipynb  # Original exploratory notebook with saved outputs
├── .gitattributes                       # Excludes notebook and docs/ from GitHub language stats
├── .github/workflows/ci.yml             # GitHub Actions pytest & static showcase CI
├── pyproject.toml
├── requirements.txt
├── LICENSE
└── README.md
```

## Static Interactive Case Study (`docs/index.html`)

A self-contained, zero-CDN interactive showcase is published in [`docs/index.html`](docs/index.html) using only the recorded metrics and checkpoints from `MDQ_card_classifier_v17_clean.ipynb` (held-out 3-model comparison, 7 recorded probability threshold checkpoints across 80,000 consumer cards, Top-K checkpoints, recorded Top-10 candidate preview, 30-bag feature importance stability with mean ± std and CV, feature-subset ablations, and Limitations & Caveats).

- **Offline preview:** open `docs/index.html` directly in any browser (no external scripts, fonts, or CDNs required).
- **GitHub Pages:** enable Pages in repository settings with source `main` / `/docs`.
- **Netlify:** set the publish directory to `docs` (no build command needed).

## Installation and Usage

Requires **Python >= 3.10**.

```bash
pip install -e ".[dev]"
```

### Run Automated Tests

```bash
pytest -v
```

### Run the Reproducible Pipeline CLI

When you have the competition Parquet files (`business_cards_MDQ.parquet`, `consumer_cards_MDQ.parquet`, `merchants_reference.parquet`) locally:

```bash
mdq-classifier \
  --business path/to/business_cards_MDQ.parquet \
  --consumer path/to/consumer_cards_MDQ.parquet \
  --merchants path/to/merchants_reference.parquet \
  --output-dir outputs \
  --report
```

This writes:
- `outputs/hidden_entrepreneurs.csv` — top-N ranked consumer candidates with `pu_proba`, `ordinary_proba`, and `plausible_business`
- `outputs/pu_feature_importance.csv` — mean/std/min/max split importance and CV across PU bags
- `outputs/metrics.json` — dataset counts, held-out test metrics for all three models, training bag config, and candidate summary
- `outputs/report.html` — standalone offline interactive HTML report when `--report` is passed (pass `--report path/to/custom.html` for a custom location)

You can also regenerate an interactive report from an existing artifact directory without retraining:

```bash
python -m mdq_card_classifier.report --input-dir outputs --output outputs/report.html
```

## License

[MIT](LICENSE)
