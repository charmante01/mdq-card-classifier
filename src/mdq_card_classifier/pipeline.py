"""End-to-end reproducible training, evaluation, and candidate export pipeline."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from .constants import (
    ALL_FEATURES,
    BASE_EXPORT_COLS,
    CLEAN_FEATURES,
    MAIN_PU_COL,
    N_BAGS,
    OPTIONAL_EXPORT_COLS,
    RANDOM_STATE,
    REF_CONCENTRATION_INDEX,
    TARGET_HIDDEN_CARDS,
)
from .features import (
    build_leakage_free_dataset,
    load_merchant_lookup,
    preprocess_transactions,
)
from .models import (
    apply_woe_encoder,
    best_f1_threshold,
    evaluate_predictions,
    extract_bag_importances,
    predict_bagging_pu,
    select_hidden_candidates,
    train_bagging_pu,
    train_logistic_regression,
    train_naive_lgbm,
)


@dataclass
class PipelineResult:
    """Outputs produced by a full pipeline run."""

    metrics: dict[str, Any]
    candidates: pd.DataFrame
    feature_importance: pd.DataFrame
    output_dir: Path


def run_pipeline(
    business_path: str | Path,
    consumer_path: str | Path,
    merchants_path: str | Path,
    output_dir: str | Path = "outputs",
    *,
    n_bags: int = N_BAGS,
    top_n: int = TARGET_HIDDEN_CARDS,
    lgbm_n_estimators: int = 1000,
    pu_n_estimators: int = 200,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    random_state: int = RANDOM_STATE,
    ref_concentration_index: float = REF_CONCENTRATION_INDEX,
) -> PipelineResult:
    """Run transaction preprocessing, leakage-free splitting, 3 models, and export results."""
    merchant_lookup = load_merchant_lookup(merchants_path)
    business_df = preprocess_transactions(business_path, merchant_lookup)
    consumer_df = preprocess_transactions(consumer_path, merchant_lookup)

    bundle = build_leakage_free_dataset(
        business_df,
        consumer_df,
        random_state=random_state,
    )

    # 1. Logistic Regression baseline
    lr_pipe, lr_thr, _ = train_logistic_regression(
        bundle.X_train,
        bundle.y_train,
        bundle.X_val,
        bundle.y_val,
        features=CLEAN_FEATURES,
        random_state=random_state,
    )
    lr_test_proba = lr_pipe.predict_proba(bundle.X_test[CLEAN_FEATURES])[:, 1]
    lr_metrics = evaluate_predictions(bundle.y_test, lr_test_proba, lr_thr)

    # 2. Naive LightGBM
    lgb_clf, woe_encoder, lgb_thr, _ = train_naive_lgbm(
        bundle.X_train,
        bundle.y_train,
        bundle.X_val,
        bundle.y_val,
        features=ALL_FEATURES,
        random_state=random_state,
        n_estimators=lgbm_n_estimators,
        learning_rate=learning_rate,
        num_leaves=num_leaves,
    )
    lgb_test_proba = lgb_clf.predict_proba(
        apply_woe_encoder(bundle.X_test, woe_encoder, ALL_FEATURES)
    )[:, 1]
    lgb_metrics = evaluate_predictions(bundle.y_test, lgb_test_proba, lgb_thr)

    # 3. PU Bagging Learning
    X_pos_pu = bundle.agg_bus[bundle.agg_bus.index.isin(bundle.train_card_numbers)].copy()
    X_unl_pu = bundle.agg_con[bundle.agg_con.index.isin(bundle.train_card_numbers)].copy()

    pu_models = train_bagging_pu(
        X_pos=X_pos_pu,
        X_unl=X_unl_pu,
        features=CLEAN_FEATURES,
        n_bags=n_bags,
        random_state=random_state,
        n_estimators=pu_n_estimators,
        num_leaves=num_leaves,
        learning_rate=learning_rate,
    )
    pu_val_proba = predict_bagging_pu(pu_models, bundle.X_val, CLEAN_FEATURES)
    pu_test_proba = predict_bagging_pu(pu_models, bundle.X_test, CLEAN_FEATURES)
    pu_thr, _ = best_f1_threshold(bundle.y_val, pu_val_proba)
    pu_metrics = evaluate_predictions(bundle.y_test, pu_test_proba, pu_thr)

    # Score all consumer cards and select top-N candidates
    agg_con_reset = bundle.agg_con.reset_index()
    pu_probas_con = predict_bagging_pu(pu_models, agg_con_reset, CLEAN_FEATURES)
    ordinary_probas_con = lgb_clf.predict_proba(
        apply_woe_encoder(agg_con_reset, woe_encoder, ALL_FEATURES)
    )[:, 1]

    candidates, pu_top_threshold, proxy_precision = select_hidden_candidates(
        agg_con_reset,
        pu_probas_con,
        ordinary_probas_con,
        bus_avg_amount_q25=bundle.bus_avg_amount_q25,
        top_n=top_n,
        ref_concentration_index=ref_concentration_index,
    )

    export_cols = [c for c in BASE_EXPORT_COLS + OPTIONAL_EXPORT_COLS if c in candidates.columns]
    export_df = candidates[export_cols].copy()
    export_df[MAIN_PU_COL] = export_df[MAIN_PU_COL].round(4)
    export_df["ordinary_proba"] = export_df["ordinary_proba"].round(4)

    feat_imp = extract_bag_importances(pu_models, CLEAN_FEATURES)

    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    export_df.to_csv(out_path / "hidden_entrepreneurs.csv", index=False)
    feat_imp.to_csv(out_path / "pu_feature_importance.csv", index=False)

    metrics: dict[str, Any] = {
        "dataset": {
            "business_transactions": int(len(business_df)),
            "consumer_transactions": int(len(consumer_df)),
            "business_cards": int(len(bundle.agg_bus)),
            "consumer_cards": int(len(bundle.agg_con)),
            "train_cards": int(len(bundle.X_train)),
            "val_cards": int(len(bundle.X_val)),
            "test_cards": int(len(bundle.X_test)),
        },
        "models": {
            "logistic_regression": lr_metrics,
            "naive_lightgbm": lgb_metrics,
            "pu_bagging": pu_metrics,
        },
        "candidates": {
            "top_n": int(len(export_df)),
            "dynamic_threshold": round(pu_top_threshold, 6),
            "plausible_business_count": int(candidates["plausible_business"].sum()),
            "proxy_precision": round(proxy_precision, 6),
            "bus_avg_amount_q25": round(bundle.bus_avg_amount_q25, 2),
        },
        "training": {
            "n_bags": int(n_bags),
            "pu_n_estimators": int(pu_n_estimators),
            "lgbm_n_estimators": int(lgbm_n_estimators),
            "random_state": int(random_state),
        },
    }
    (out_path / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")

    return PipelineResult(
        metrics=metrics,
        candidates=export_df,
        feature_importance=feat_imp,
        output_dir=out_path,
    )
